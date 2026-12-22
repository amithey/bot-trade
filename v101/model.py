"""Four independent overlays on the V9.3 band and recovery policy."""

import numpy as np
import pandas as pd

from v9.exposure.model import BAND, RECOVER
from v9.exposure.model import Allocation as Prior
from v9.exposure.model import advance as previous
from v10.model import offset

FAST, CASH, TRADE, CRISIS = 1, 2, 4, 8
PARTS = ("fast", "cash", "trade", "crisis")
MODELS = {
    (
        "base"
        if f == 0
        else "full"
        if f == 15
        else "_".join(k for i, k in enumerate(PARTS) if f & 1 << i)
    ): f
    for f in sorted(range(16), key=lambda f: (f.bit_count(), f))
}


def regimes(p, s):
    price = pd.Series(p.c[:, p.spy], dtype=float)
    high = price.rolling(252).max().to_numpy()
    ma20 = price.rolling(20).mean().to_numpy()
    c = price.to_numpy()
    s.mild = (c > 0.90 * high) & (p.breadth >= 0.40)
    s.severe = (
        (c <= 0.80 * high)
        & (c < p.ma50[:, p.spy])
        & (c < p.ma[:, p.spy])
        & (p.breadth < 0.35)
    )
    s.invest = (c > p.ma[:, p.spy]) & (c > price.shift(21).to_numpy())
    confirm = (
        (c > ma20)
        & (c >= 1.03 * price.shift(10).to_numpy())
        & (pd.Series(p.breadth, dtype=float).diff(10).to_numpy() >= 0.05)
    )
    s.fast = np.zeros(len(c), dtype=bool)
    for i in range(1, len(c)):
        if s.early[i] and c[i] > ma20[i]:
            s.fast[i] = s.fast[i - 1] or (
                s.early[i - 1] and confirm[i - 1] and confirm[i]
            )
    return s


def stages(s, flags):
    out = s.early.copy()
    if flags & CRISIS:
        out[(s.early == 1) & s.mild] = 0
    if flags & FAST:
        out[s.fast & (out > 0)] -= 1
    if flags & CRISIS:
        out[s.severe] = 3
    return out


class Allocation(Prior):
    def __init__(self, signals, flags):
        super().__init__(signals, BAND | RECOVER)
        self.options = flags
        self.stages = stages(signals, flags)
        self.last_sale = -100
        self.offsets = 0
        self.filtered = 0


def routine(p, i, state, cost, policy):
    j = p.spy
    if (
        state["pause"]
        or state["emergency"]
        or state.get("restore")
        or j in state["cool"]
        or any(j in b for b in state["queue"][:-1])
    ):
        return
    orders = state["queue"][-1]
    old = orders.get(j)
    if old and old[1] not in ("core", "invest excess cash"):
        return
    flags = policy.options
    if old and old[0] < 0:
        if flags & TRADE:
            policy.offsets += int(offset(p, i, state))
        return
    eq = state["equity"]
    px = float(p.c[i, j])
    if not np.isfinite(px) or px <= 0:
        return
    if flags & CASH and policy.signals.invest[i]:
        reserved = sum(
            q * float(p.c[i, k])
            for b in state["queue"]
            for k, (q, _, _) in b.items()
            if k != j and q > 0
        )
        buy = (1 + 0.001 * cost) * (1 + 0.0005 * cost)
        room = (state["cash"] - 0.005 * eq) / buy - reserved
        if np.isfinite(room) and room >= 0.01 * eq and (not old or room > old[0] * px):
            orders[j] = (room / px, "positive cash", 0.05)
    if flags & TRADE and j in orders:
        minimum = 0.05 if i - policy.last_sale < 5 else 0.03
        if 0 < orders[j][0] * px < minimum * eq:
            del orders[j]
            policy.filtered += 1


def advance(p, i, state, r, ledger, stage):
    prior = state.get("level", 0)
    trades = previous(p, i, state, r, ledger, stage)
    policy = p.patient_policy
    if any(t["ticker"] == "SPY" and t["action"] == "SELL" for t in trades):
        policy.last_sale = i
    if not prior and not stage and policy.options & (CASH | TRADE):
        routine(p, i, state, r.cost, policy)
    return trades
