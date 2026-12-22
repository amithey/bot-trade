"""Isolated policies built on V9.3 band + recovery."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from v8.adaptive.model import transition
from v8.extension.rank import dated, pct
from v9.exposure.model import BAND, RECOVER, adjust
from v9.exposure.model import Allocation as Prior

TREND, GROWTH, CONFIRM, COST = 1, 2, 4, 8
PARTS = ("trend", "growth", "confirm", "cost")
FACTORS = ("income", "strength", "flow")
MODELS = {
    (
        "base"
        if not f
        else "full"
        if f == 15
        else "_".join(name for i, name in enumerate(PARTS) if f & (1 << i))
    ): f
    for f in sorted(range(16), key=lambda f: (f.bit_count(), f))
}


def quality_events(reports):
    q = reports.sort_values(["symbol", "end"]).copy()
    if q.duplicated(["symbol", "end"]).any():
        raise ValueError("duplicate quarter")
    g = q.groupby("symbol")
    seq = (
        (q.end - g.end.shift()).dt.days.between(75, 105)
        & (g.filed.shift() < q.filed)
        & ((q.q - g.q.shift()) % 4 == 1)
    )
    consecutive = seq.groupby(q.symbol).transform(lambda x: x.rolling(3).sum()).eq(3)
    valid = (
        (q.end - g.end.shift(4)).dt.days.between(350, 380)
        & (q.q == g.q.shift(4))
        & (g.filed.shift(4) < q.filed)
    )
    growth = (q.income > g.income.shift(4)) & (q.income > 0)
    q["income_score"] = 100 * growth.astype(float).where(valid).groupby(
        q.symbol
    ).transform(lambda x: x.rolling(4).mean()).where(consecutive)
    totals = g[["income", "cashflow"]].rolling(4).sum().droplevel(0).reindex(q.index)
    q["flow_score"] = (
        (100 * totals.cashflow / totals.income.where(totals.income > 0) / 1.5)
        .clip(0, 100)
        .where(totals.income > 0, 0.0)
        .where(consecutive)
    )
    return q.rename(columns={"filed": "date"})


def momentum(p):
    strength = np.zeros_like(p.c, dtype="float32")
    for n in (63, 126, 252):
        ret = np.full_like(strength, np.nan)
        ret[n:] = p.c[n:] / p.c[:-n] - 1
        strength += pct(ret, p.valid & np.isfinite(ret)) / 3
    return strength


def factors(p, q):
    reports = quality_events(q)

    def timed(name):
        return dated(
            p, reports[["symbol", "date", name]].rename(columns={name: "score"}), 95, 1
        )

    return timed("income_score"), momentum(p), timed("flow_score")


def score(base, extras, mask):
    if not mask:
        return base
    result = base.copy()
    for k, extra in enumerate(extras):
        if mask & (1 << k):
            result += 0.1 * np.where(np.isfinite(extra), extra - base, 0.0)
    return result


def confirmed(p, normal):
    a = normal.copy()
    j = p.spy
    vol = pd.Series(p.returns[:, j]).rolling(20).std().to_numpy()
    streak = 0
    on = False
    for i in range(63, len(normal)):
        price = p.c[i, j]
        if not normal[i] or price < p.ma50[i, j]:
            on = False
            streak = 0
            continue
        ok = (
            price > p.ma50[i, j]
            and price >= 1.02 * p.c[i - 21, j]
            and (price > p.ma[i, j] or p.breadth[i] - p.breadth[i - 21] >= 0.10)
            and p.breadth[i] >= 0.45
            and vol[i] <= 1.2 * p.vol[i, j]
        )
        streak = streak + 1 if ok else 0
        on = on or streak >= 2
        if on:
            a[i] -= 1
    return a


def sustained(p, rising):
    j = p.spy
    duration = pd.Series(p.c[:, j] > p.ma[:, j]).rolling(42).sum().to_numpy()
    ok = rising & (duration >= 40)
    ok[:63] = False
    ok[63:] &= p.c[63:, j] > p.c[:-63, j]
    return ok


@dataclass
class Signals:
    rank: np.ndarray
    growth: np.ndarray
    leaders: np.ndarray
    rising: np.ndarray
    normal: np.ndarray
    early: np.ndarray
    confirmed: np.ndarray
    sustained: np.ndarray


class Allocation(Prior):
    def __init__(self, signals, flags):
        super().__init__(signals, BAND | RECOVER)
        self.options = flags
        if flags & CONFIRM:
            self.stages = signals.confirmed


def manage(p, i, state, cost, policy):
    j = p.spy
    queue = state["queue"]
    orders = queue[-1]
    if (
        state["pause"]
        or state["emergency"]
        or state.get("restore")
        or j in state["cool"]
        or any(j in b for b in queue[:-1])
    ):
        return
    original = orders.get(j)
    if original and original[1] not in ("core", "invest excess cash"):
        return
    efficient = policy.options & COST
    trending = policy.options & TREND and policy.signals.sustained[i]
    if not efficient and (not trending or (original and original[0] < 0)):
        adjust(p, i, state, cost, policy)
        return
    eq = state["equity"]
    px = float(p.c[i, j])
    buy = (1 + cost * 0.001) * (1 + cost * 0.0005)
    sell = (1 - cost * 0.001) * (1 - cost * 0.0005)
    available = state["cash"] - sum(
        q * float(p.c[i, k]) * buy
        for b in queue
        for k, (q, _, _) in b.items()
        if k != j and q > 0
    )
    if not np.isfinite(available) or not np.isfinite(px) or px <= 0:
        return
    if original and original[0] < 0:
        need = max(0.0, 0.005 * eq - available) / (px * sell)
        if need < -original[0]:
            policy.reduced += 1
            if need > 1e-10:
                orders[j] = (-need, "core", 0.0)
            else:
                del orders[j]
        return
    room = (available - 0.005 * eq) / buy
    if trending and room >= 0.01 * eq and (not original or room > original[0] * px):
        orders[j] = (room / px, "sustained market", 0.05)
    minimum = 0.04 if efficient else 0.015 * cost
    if (
        j in orders
        and (efficient or orders[j][1] != "sustained market")
        and 0 < orders[j][0] * px < minimum * eq
    ):
        del orders[j]
        policy.skipped += 1


def advance(p, i, state, r, ledger, stage):
    prior = state.get("level", 0)
    trades = transition(p, i, state, r, ledger, stage)
    if not stage and not prior:
        manage(p, i, state, r.cost, p.patient_policy)
    return trades
