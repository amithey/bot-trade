"""V12 research overlays, isolated from the active accounts."""

from functools import lru_cache

import numpy as np

from v11.model import FOCUS
from v11.model import Allocation as Prior

CORE, TILT, HOLD, TREND = 1, 2, 4, 8
PARTS = ("core", "tilt", "hold", "trend")
BASE, FULL = "base", "full"
MODELS = {
    BASE
    if f == 0
    else FULL
    if f == 15
    else "_".join(k for i, k in enumerate(PARTS) if f & (1 << i)): f
    for f in sorted(range(16), key=lambda x: (x.bit_count(), x))
}


def long_trend(p, severe):
    j = p.spy
    slow = p.ma[:, j]
    weakening = np.zeros(len(slow), dtype=bool)
    weakening[21:] = slow[21:] < slow[:-21]
    votes = np.sum(
        [p.c[:, j] < slow, p.ma50[:, j] < slow, weakening, p.breadth < 0.4], axis=0
    )
    weeks = p.dates.to_period("W-FRI")
    stage = np.zeros(len(votes), dtype=np.int8)
    for i in range(252, len(votes)):
        level = stage[i - 1]
        if severe[i]:
            level = 3
        elif weeks[i] != weeks[i - 1]:
            goal = (
                2
                if votes[i] == 4
                else 1
                if votes[i] == 3
                else level
                if votes[i] == 2
                else 0
            )
            level += int(goal > level) - int(goal < level)
        stage[i] = level
    return stage, votes


def estimate(p, i):
    """Point-in-time tracking weights. Missing values have zero centered return."""
    if i < 251:
        raise ValueError("insufficient lookback")
    members = np.flatnonzero(p.member[i])
    sample = p.returns[i - 251 : i + 1]
    x = sample[:, members].astype(float)
    good = np.isfinite(x).sum(axis=0) >= 126
    members = members[good]
    x = x[:, good]
    x = np.nan_to_num(x - np.nanmean(x, axis=0))
    y = sample[:, p.spy].astype(float)
    penalty = 20 * np.median((x * x).sum(axis=0))
    if not np.isfinite(y).all() or not penalty > 0:
        raise ValueError("invalid tracking inputs")
    # Dual form solves a 252 by 252 system regardless of index size.
    z = x.T @ np.linalg.solve(x @ x.T + np.eye(len(x)) * penalty, y - y.mean())
    z = np.maximum(0, z)
    if not z.sum() > 0:
        raise ValueError("invalid weights")
    out = np.zeros(len(p.names))
    out[members] = z / z.sum()
    return out


def weight_lookup(panel):
    @lru_cache(maxsize=256)
    def weights(i):
        return estimate(panel, i)

    return weights


def invest(p, i, state, r, stage):
    j = p.spy
    if (
        stage
        or state["pause"]
        or state["emergency"]
        or j in state["cool"]
        or not (p.c[i, j] > p.ma[i, j] and p.ma50[i, j] > p.ma[i, j])
        or any(j in b for b in state["queue"][:-1])
    ):
        return
    orders = state["queue"][-1]
    price = float(p.c[i, j])
    qty = orders.get(j, (0,))[0]
    if qty < 0:
        return
    cost = (1 + 0.001 * r.cost) * (1 + 0.0005 * r.cost)
    booked = sum(
        q * float(p.c[i, k])
        for b in state["queue"]
        for k, (q, _, _) in b.items()
        if k != j and q > 0
    )
    room = (state["cash"] - 0.01 * state["equity"]) / cost - booked
    if np.isfinite(room) and room >= 0.01 * state["equity"] and room > qty * price:
        orders[j] = (room / price, "continuous core", 0.05)


class Allocation(Prior):
    def __init__(self, p, s, profile, flags, weights):
        super().__init__(p, s, FOCUS, profile)
        self.changes = flags
        self.weights = weights
        self.audit = []
        if flags & TREND:
            self.stages = s.trend

    def keep(self, p, i, j, h):
        return bool(
            self.changes & HOLD
            and j != p.spy
            and p.valid[i, j]
            and h["mark"] >= 1.1 * h["entry"]
            and p.rs[i, j] >= 65
            and p.c[i, j] > p.ma[i, j]
        )

    def allocate(self, targets, spy, protected, satellite, i):
        super().allocate(targets, spy, protected, satellite, i)
        p = self.panel
        raised = 0
        initial, why = targets[spy]
        core = initial
        if self.changes & TILT and not self.stages[i]:
            risk, cap, sector, _ = self.limits
            for j, (w, reason) in list(targets.items()):
                if not (
                    reason == "leaders"
                    and w > 0
                    and self.signals.rank[i, j] >= 80
                    and p.rs[i, j] >= 80
                ):
                    continue
                benchmark = self.weights(i)[j]
                group = sum(
                    x
                    for k, (x, _) in targets.items()
                    if k != spy and p.groups[i, k] == p.groups[i, j]
                )
                distance = float(np.clip(4 * p.vol[i, j], 0.05, 0.18))
                target = max(1.25 * w, benchmark * (1 - initial) + 0.02)
                delta = min(
                    target - w, cap - w, sector - group, risk / distance - w, core - 0.5
                )
                if delta > 1e-10:
                    targets[j] = (w + delta, reason)
                    core -= delta
                    raised += 1
            targets[spy] = (core, why)
        count = sum(j != spy and w > 0 for j, (w, _) in targets.items())
        kept = sum(j in protected and w > 0 for j, (w, _) in targets.items())
        self.audit.append([str(p.dates[i].date()), count, kept, raised, initial, core])
