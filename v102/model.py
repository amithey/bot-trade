"""V9.3 with the V10.1 crisis policy and four independently selectable changes."""

import numpy as np
import pandas as pd

from v9.exposure.model import BAND, RECOVER
from v9.exposure.model import Allocation as Prior
from v9.trend.model import factors
from v101.model import CRISIS
from v101.model import regimes as crisis_inputs
from v101.model import stages as crisis_stages

SPLIT, REBOUND, LADDER, RANK = 1, 2, 4, 8
PARTS = ("split", "rebound", "ladder", "rank")
MODELS = {
    (
        "base"
        if not f
        else "full"
        if f == 15
        else "_".join(k for i, k in enumerate(PARTS) if f & (1 << i))
    ): f
    for f in sorted(range(16), key=lambda f: (f.bit_count(), f))
}


def blend(base, income, flow, momentum):
    known = (
        np.isfinite(income)
        & np.isfinite(flow)
        & np.isfinite(momentum)
        & np.isfinite(base)
    )
    score = base.astype(float, copy=True)
    composite = np.cbrt(income[known] * flow[known] * momentum[known])
    score[known] = 0.75 * base[known] + 0.25 * composite
    return score, known


def rank(p, s, reports):
    income, strength, flow = factors(p, reports)
    s.blend, known = blend(s.rank, income, flow, strength)
    s.covered = (known & p.valid).sum(axis=1)
    s.valid = p.valid.sum(axis=1)


def leadership(p):
    result = np.zeros(len(p.c), dtype=bool)
    for i in range(10, len(result)):
        group = p.valid[i - 10] & (p.rs[i - 10] >= 80) & p.valid[i]
        count = group.sum()
        if count >= 10:
            result[i] = (
                2 * (group & (p.c[i] > p.ma50[i]) & (p.c[i] > p.c[i - 10])).sum()
                >= count
            )
    return result


def regimes(p, s):
    s.reference = crisis_stages(crisis_inputs(p, s), CRISIS)
    j = p.spy
    price = pd.Series(p.c[:, j], dtype=float)
    c = price.to_numpy()
    high = price.rolling(252).max().to_numpy()
    slow = pd.Series(p.ma[:, j], dtype=float)
    s.correction = (
        (c > 0.85 * high)
        & (slow.to_numpy() > slow.shift(21).to_numpy())
        & (p.breadth >= 0.4)
    )
    s.crash = (
        (c <= 0.85 * high) & (c < p.ma50[:, j]) & (c < p.ma[:, j]) & (p.breadth < 0.3)
    )
    s.strong_rally = (
        (c > p.ma50[:, j]) & (c > price.shift(21).to_numpy()) & (p.breadth >= 0.5)
    )
    above = c > price.rolling(20).mean().to_numpy()
    s.confirm = (
        above
        & leadership(p)
        & (c >= 1.03 * price.shift(10).to_numpy())
        & (pd.Series(p.breadth, dtype=float).diff(10).to_numpy() >= 0.05)
    )
    s.above = above
    return s


def gradual(target, strong):
    out = target.copy()
    streak = 0
    for i in range(1, len(out)):
        if target[i] >= out[i - 1]:
            streak = 0
            continue
        streak += 1
        if strong[i] or streak >= 3:
            out[i] = out[i - 1] - 1
            streak = 0
        else:
            out[i] = out[i - 1]
    return out


def stages(s, flags):
    target = s.reference.copy()
    floor = np.where(s.severe, 3, 0)
    if flags & SPLIT:
        target[s.correction] = np.minimum(1, target[s.correction])
        floor[s.crash & ~s.severe] = 2
        target = np.maximum(target, floor)
    if flags & REBOUND:
        active = False
        consecutive = 0
        for i in range(len(target)):
            if not target[i] or not s.above[i] or floor[i]:
                active = False
                consecutive = 0
                continue
            consecutive = consecutive + 1 if s.confirm[i] else 0
            active = active or consecutive >= 2
            if active:
                target[i] -= 1
    return gradual(target, s.strong_rally) if flags & LADDER else target


class Allocation(Prior):
    def __init__(self, signals, flags):
        super().__init__(signals, BAND | RECOVER)
        self.stages = stages(signals, flags)
