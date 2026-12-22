"""V9.3 overlays on V9.2 tilt. All orders use the current close or earlier."""

from dataclasses import dataclass

import numpy as np

from v8.adaptive.model import transition
from v8.patient.model import Policy

CASH, BAND, STEPS, RECOVER = 1, 2, 4, 8
PARTS = ("cash", "band", "steps", "recover")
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


@dataclass
class Signals:
    rank: np.ndarray
    leaders: np.ndarray
    rising: np.ndarray
    strong: np.ndarray
    positive: np.ndarray
    normal: np.ndarray
    early: np.ndarray


def recovery(p, normal):
    """Ease by one step only. Never accumulate relief across weeks."""
    early = normal.copy()
    j = p.spy
    streak = 0
    active = False
    for i in range(21, len(normal)):
        price = p.c[i, j]
        if not normal[i] or price < p.ma50[i, j]:
            active = False
            streak = 0
            continue
        ok = (
            price > p.ma50[i, j]
            and price > p.c[i - 21, j]
            and (price > p.ma[i, j] or p.breadth[i] - p.breadth[i - 21] >= 0.10)
        )
        streak = streak + 1 if ok else 0
        active = active or streak >= 2
        if active:
            early[i] = normal[i] - 1
    return early


def regimes(p, rank, leaders, rising, normal):
    j = p.spy
    strong = rising & (p.breadth >= 0.65)
    strong[:63] = False
    strong[63:] &= (p.c[63:, j] > p.c[:-63, j]) & (p.ma50[63:, j] > p.ma50[42:-21, j])
    positive = (
        (p.c[:, j] > p.ma[:, j]) & (p.c[:, j] > p.ma50[:, j]) & (p.breadth >= 0.50)
    )
    return Signals(rank, leaders, rising, strong, positive, normal, recovery(p, normal))


class Allocation(Policy):
    def __init__(self, signals, flags):
        super().__init__(0.7)
        self.signals = signals
        self.flags = flags
        self.stages = signals.early if flags & RECOVER else signals.normal
        self.reduced = 0
        self.skipped = 0

    def core(self, p, i):
        if self.stages[i] or not self.signals.rising[i]:
            return 0.70
        if self.flags & STEPS and self.signals.strong[i]:
            return 0.50
        return 0.60


def adjust(p, i, state, cost, policy):
    orders = state["queue"][-1]
    j = p.spy
    if (
        state["pause"]
        or state["emergency"]
        or state.get("restore")
        or j in state["cool"]
        or any(j in b for b in state["queue"][:-1])
    ):
        return
    original = orders.get(j)
    if original and original[1] not in ("core", "invest excess cash"):
        return
    cash = policy.flags & CASH and policy.signals.positive[i]
    band = policy.flags & BAND
    if not band and not cash:
        return
    eq = state["equity"]
    px = float(p.c[i, j])
    buy = (1 + cost * 0.001) * (1 + cost * 0.0005)
    sell = (1 - cost * 0.001) * (1 - cost * 0.0005)
    reserved = sum(
        q * float(p.c[i, k]) * buy
        for b in state["queue"]
        for k, (q, _, _) in b.items()
        if k != j and q > 0
    )
    free = state["cash"] - reserved
    if not np.isfinite(free) or not np.isfinite(px) or px <= 0:
        return
    if original and original[0] < 0:
        if band:
            need = max(0.0, 0.02 * eq - free) / (px * sell)
            if need < -original[0]:
                policy.reduced += 1
                if need > 1e-10:
                    orders[j] = (-need, "core", 0.0)
                else:
                    del orders[j]
        return
    if cash:
        room = (free - 0.01 * eq) / buy
        if room >= 0.0075 * eq and (not original or room > original[0] * px):
            orders[j] = (room / px, "cash reserve", 0.05)
    if band and j in orders and 0 < orders[j][0] * px < 0.015 * cost * eq:
        del orders[j]
        policy.skipped += 1


def advance(p, i, state, r, ledger, stage):
    prior = state.get("level", 0)
    trades = transition(p, i, state, r, ledger, stage)
    if not stage and not prior and p.patient_policy.flags & (BAND | CASH):
        adjust(p, i, state, r.cost, p.patient_policy)
    return trades
