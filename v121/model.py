"""Local V12.1 policies. No production engine or persisted account state."""

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from v12.model import CORE, TILT, invest, weight_lookup
from v12.model import Allocation as Prior
from v121 import OUT

SPLIT, STABLE, HISTORY, TRIM = 1, 2, 4, 8
PARTS = ("split", "stable", "history", "trim")
BASE, FULL = "base", "full"
MODELS = {
    BASE
    if f == 0
    else FULL
    if f == 15
    else "_".join(k for i, k in enumerate(PARTS) if f & (1 << i)): f
    for f in sorted(range(16), key=lambda f: (f.bit_count(), f))
}


def persistence(rank, valid):
    score = rank.copy()
    for i in range(63, len(rank)):
        rows = slice(i - 63, i + 1, 21)
        z = rank[rows].astype(float)
        ok = valid[rows].all(axis=0) & np.isfinite(z).all(axis=0)
        score[i, ok] = 0.6 * z[-1, ok] + 0.4 * (
            z[:, ok].mean(axis=0) - 0.5 * z[:, ok].std(axis=0)
        )
    return score


def symbol(ticker, date):
    name = re.sub(r"-\d{6}$", "", ticker)
    if name == "META" and date < "20220609":
        return "FB"
    return {"BRK-B": "BRKB", "BF-B": "BFB"}.get(name, name)


class Weights:
    def __init__(self, p):
        self.panel = p
        self.old = weight_lookup(p)
        data = pd.read_csv(
            OUT / "weights.csv", dtype={"asof": str}, keep_default_na=False
        )
        self.files = {}
        data["ticker"] = data.ticker.str.rstrip("*")
        for key, g in data.groupby("asof"):
            clean = g[~g.ticker.duplicated(keep=False) & (g.weight > 0)]
            self.files[pd.Timestamp(key)] = dict(zip(clean.ticker, clean.weight))
        self.dates = pd.DatetimeIndex(sorted(self.files))

    @lru_cache(maxsize=256)  # noqa: B019 - one panel per isolated worker
    def at(self, i):
        p = self.panel
        dt = p.dates[i]
        k = self.dates.searchsorted(dt - pd.Timedelta(days=30), side="right") - 1
        result = self.old(i).copy()
        known = np.zeros(len(result), bool)
        if k < 0 or (dt - self.dates[k]).days > 100:
            return result, known, ""
        day = self.dates[k]
        key = day.strftime("%Y%m%d")
        stocks = self.files[day]
        names = {}
        for j in np.flatnonzero(p.member[i]):
            sym = symbol(p.names[j], key)
            names[sym] = None if sym in names else j
        for sym, j in names.items():
            if j is not None and sym in stocks:
                result[j] = stocks[sym]
                known[j] = True
        return result, known, key

    def __call__(self, i):
        return self.at(i)[0]


class Allocation(Prior):
    def __init__(self, p, s, profile, flags, weights):
        super().__init__(
            p, s, profile, CORE | TILT, weights if flags & HISTORY else weights.old
        )
        self.experiment = flags
        self.pending = {}
        self.adjusted = 0

    def allocate(self, targets, spy, protected, satellite, i):
        if self.experiment & HISTORY:
            before = targets.copy()
            actual = self.weights
            self.weights = actual.old
            super().allocate(before, spy, protected, satellite, i)
            self.weights = actual
            self.reviews.pop()
            self.audit.pop()
        super().allocate(targets, spy, protected, satellite, i)
        if self.experiment & HISTORY:
            self.adjusted += sum(
                j != spy and abs(before[j][0] - w) > 1e-10
                for j, (w, _) in targets.items()
            )


def take_profit(p, i, j, h):
    mark = h["mark"]
    if (
        h["stage"] >= 2
        or mark <= h["entry"]
        or h["peak"] < 1.1 * h["entry"]
        or not np.isfinite(p.vol[i, j])
    ):
        return 0
    dd = 1 - mark / h["peak"]
    weak = mark < p.ma50[i, j]
    fading = p.rs[i, j] < 65
    if h["stage"] == 0 and (weak or fading) and dd >= max(0.05, 2 * p.vol[i, j]):
        return 1 / 3
    if h["stage"] == 1 and weak and fading and dd >= max(0.08, 3 * p.vol[i, j]):
        return 0.5
    return 0


def tranches(p, i, state, policy, r):
    orders = state["queue"][-1]
    held = state["held"]
    pending = policy.pending
    risk, cap, sector, _ = policy.limits
    for j, (qty, distance, left, due) in list(pending.items()):
        if i < due:
            continue
        del pending[j]
        h = held.get(j)
        if (
            not h
            or j in orders
            or j in state["cool"]
            or not p.valid[i, j]
            or not p.c[i, j] > p.ma[i, j]
        ):
            continue
        eq = state["equity"]
        group = sum(
            z["qty"] * z["mark"]
            for k, z in held.items()
            if k != p.spy and p.groups[i, k] == p.groups[i, j]
        )
        group += sum(
            q * float(p.c[i, k])
            for b in state["queue"]
            for k, (q, _, _) in b.items()
            if q > 0 and k != p.spy and p.groups[i, k] == p.groups[i, j]
        )
        limit = min(
            cap, risk / max(distance, float(np.clip(4 * p.vol[i, j], 0.05, 0.18)))
        )
        room = min(limit * eq - h["qty"] * h["mark"], sector * eq - group)
        size = min(qty, room / h["mark"])
        if size * h["mark"] <= 1:
            continue
        orders[j] = (size, "entry slice", distance)
        if left > 1:
            pending[j] = (qty, distance, left - 1, i + r.delay)
    for j, (qty, why, dist) in list(orders.items()):
        if why == "leaders" and qty > 0:
            orders[j] = (qty * 0.5, why, dist)
            pending[j] = (qty * 0.25, dist, 2, i + r.delay)


def manage(p, i, state, r, stage, trades):
    policy = p.patient_policy
    flags = policy.experiment
    orders = state["queue"][-1]
    if stage or state["pause"] or state["emergency"]:
        policy.pending.clear()
    else:
        if flags & SPLIT:
            fills = {
                p.names.index(t["ticker"])
                for t in trades
                if t["reason"] in ("leaders", "entry slice")
            }
            for j, (_, _, _, due) in list(policy.pending.items()):
                if i >= due and j not in fills:
                    del policy.pending[j]
            tranches(p, i, state, policy, r)
        if flags & TRIM:
            for j, h in state["held"].items():
                if j == p.spy or h["missing"] or any(j in b for b in state["queue"]):
                    continue
                fraction = take_profit(p, i, j, h)
                if fraction:
                    orders[j] = (-fraction * h["qty"], "partial profit", 0.0)
    if policy.pending:
        # Do not let automatic SPY or pyramid purchases consume reserved slices.
        orders_copy = list(orders.items())
        for j, (_, why, _) in orders_copy:
            if why.startswith("pyramid ") or (
                j == p.spy and why == "invest excess cash"
            ):
                del orders[j]
        # The original core target was already sized for the unsplit orders.
        return
    invest(p, i, state, r, stage)
