"""Price-only V8.3 core plus opt-in V8.4 filters and overlays."""

from copy import copy
from dataclasses import replace

import numpy as np

from v8.engine import PROFILES, step
from v8.extension.replay import PLAIN
from v8.panel import SECTORS
from v8.patient.model import Policy

SECTOR = 1
ADD = 2
SWEEP = 4
FULL = 7
NAMES = (
    "Dynamic price",
    "Sectors",
    "Pyramid",
    "Sectors + pyramid",
    "Sweep",
    "Sectors + sweep",
    "Pyramid + sweep",
    "V8.4",
)
LEVELS = (0.1, 0.2, 0.35)


def leaders(p):
    result = np.zeros((len(p.dates), len(p.labels)), bool)
    if not set(SECTORS).issubset(p.labels):
        return result
    ids = [p.labels.index(s) for s in SECTORS]
    prices = p.c[:, [p.names.index(s) for s in SECTORS]]
    score = 0.5 * (prices[126:] / prices[63:-63] + prices[126:] / prices[:-126]) - 1
    good = np.isfinite(score).all(axis=1)
    top = np.argsort(-score[good], axis=1, kind="stable")[:, :4]
    result[(np.flatnonzero(good) + 126)[:, None], np.array(ids)[top]] = True
    return result


def setup(panel, flags, sector_mask, cost=1, delay=1, recovery=0.9):
    p = copy(panel)
    p.patient_policy = Policy(0)
    if flags & SECTOR:
        p.sector_leaders = sector_mask
    return p, replace(PLAIN, cost=cost, delay=delay, recovery=recovery)


def overlays(p, i, state, r, flags):
    if state["pause"] or state["emergency"] or not flags & (ADD | SWEEP):
        return
    orders = state["queue"][-1]
    pending = {j for batch in state["queue"] for j in batch}
    equity = state["equity"]
    holdings = state["held"]
    cost = (1 + 0.0005 * r.cost) * (1 + 0.001 * r.cost)
    # No pre-spending expected sale proceeds, even with delayed fills.
    buys = {
        j: qty * p.c[i, j] / equity
        for batch in state["queue"]
        for j, (qty, _, _) in batch.items()
        if qty > 0
    }
    room = (state["cash"] / equity - 0.02) / cost - sum(buys.values())
    if not np.isfinite(room) or room <= 0:
        return
    spy = p.spy
    if flags & ADD and i > 0 and p.dates[i].month != p.dates[i - 1].month:
        risk, cap, sector, _ = PROFILES[r.profile]
        weights = {
            j: h["mark"] * h["qty"] / equity for j, h in holdings.items() if j != spy
        }
        for j, w in buys.items():
            if j != spy:
                weights[j] = weights.get(j, 0) + w
        for j in sorted(
            holdings, key=lambda j: -p.rs[i, j] if np.isfinite(p.rs[i, j]) else 0
        ):
            h = holdings[j]
            n = h["adds"]
            if (
                j == spy
                or j in pending
                or n >= len(LEVELS)
                or not p.valid[i, j]
                or j in state["cool"]
            ):
                continue
            if not (
                p.rs[i, j] >= 80
                and p.c[i, j] > p.ma50[i, j] > p.ma[i, j]
                and h["mark"] >= h["initial"] * (1 + LEVELS[n])
            ):
                continue
            group = sum(
                w for k, w in weights.items() if p.groups[i, k] == p.groups[i, j]
            )
            headroom = 0.98 * (1 - state["core_fraction"]) - sum(weights.values())
            distance = max(h["distance"], float(np.clip(4 * p.vol[i, j], 0.05, 0.18)))
            add = min(
                0.01,
                room,
                headroom,
                sector - group,
                min(cap, risk / distance) - weights[j],
            )
            if add >= 0.0025 and add * equity > 1:
                orders[j] = (add * equity / h["mark"], f"pyramid {n + 1}", distance)
                weights[j] += add
                room -= add
    if (
        flags & SWEEP
        and room >= 0.02
        and spy not in pending
        and spy not in state["cool"]
        and p.c[i, spy] > p.ma[i, spy]
        and p.breadth[i] > 0.5
    ):
        orders[spy] = (room * equity / float(p.c[i, spy]), "invest excess cash", 0.05)


def advance(p, i, state, r, flags, ledger=None):
    policy = p.patient_policy
    before = len(policy.reviews)
    trades = step(p, i, state, r, settlements=ledger)
    if flags & ADD:
        if len(policy.reviews) > before:
            state["core_fraction"] = policy.core(p, i)
        for trade in trades:
            if trade["action"] == "BUY":
                h = state["held"][p.names.index(trade["ticker"])]
                h.setdefault("initial", h["entry"])
                h.setdefault("adds", 0)
                if trade["reason"].startswith("pyramid "):
                    h["adds"] += 1
    overlays(p, i, state, r, flags)
    return trades
