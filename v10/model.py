"""Adaptive Market Leaders, an offline extension of V9.3."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from v8.adaptive.model import LIMITS
from v8.resilient.model import protect
from v9.exposure.model import BAND, RECOVER
from v9.exposure.model import Allocation as Prior
from v9.exposure.model import advance as previous


@dataclass(frozen=True)
class Case:
    core: int = 0
    momentum: bool = False
    vol: bool = False

    @property
    def key(self):
        if self == Case(70, True, True):
            return "full"
        root = {0: "base", 100: "index"}.get(self.core, f"c{self.core}")
        return root + ("_mom" if self.momentum else "") + ("_vol" if self.vol else "")


MODELS = {
    c.key: c
    for core in (0, 80, 70, 60, 100)
    for mom in (False, True)
    if not (mom and core == 100)
    for vol in (False, True)
    for c in [Case(core, mom, vol)]
}


def limit(sigma, current):
    if sigma > 0.40:
        return 0.40
    if sigma > 0.30:
        return 0.60
    if sigma > 0.22:
        return 0.80
    return 0.98 if sigma < 0.18 else current


class Allocation(Prior):
    def __init__(self, signals, case):
        super().__init__(signals, BAND | RECOVER)
        self.case = case
        self.ceiling = 0.98
        self.returns = deque(maxlen=20)
        self.offsets = 0

    def core(self, p, i):
        return self.case.core / 100 if self.case.core else super().core(p, i)

    def allocate(self, targets, spy, protected, satellite, i):
        if self.case.core == 100:
            if satellite != 0:
                raise ValueError("Unexpected stock budget")
            for j in list(targets):
                if j != spy:
                    del targets[j]
        super().allocate(targets, spy, protected, satellite, i)

    def observe(self, p, i, ret):
        self.returns.append(ret)
        if len(self.returns) == 20 and p.dates[i].weekday() <= p.dates[i - 1].weekday():
            self.ceiling = limit(
                np.std(self.returns, ddof=1) * np.sqrt(252), self.ceiling
            )


def offset(p, i, state):
    orders = state["queue"][-1]
    j = p.spy
    if j not in orders or orders[j][1] != "core" or orders[j][0] >= 0:
        return False
    px = float(p.c[i, j])
    value = sum(
        -qty * float(p.c[i, k])
        for k, (qty, _, _) in orders.items()
        if k != j and qty < 0
    )
    if not np.isfinite(value + px) or value <= 0 or px <= 0:
        return False
    qty, reason, dist = orders[j]
    qty += 0.90 * value / px
    if qty >= -1e-10:
        del orders[j]
    else:
        orders[j] = (qty, reason, dist)
    return True


def advance(p, i, state, r, ledger, stage):
    before = state["equity"]
    prior = state.get("level", 0)
    trades = previous(p, i, state, r, ledger, stage)
    policy = p.patient_policy
    if policy.case.vol:
        policy.observe(p, i, state["equity"] / before - 1)
        if policy.ceiling < LIMITS[stage]:
            protect(p, i, state, policy.ceiling)
            return trades
    if (
        policy.case.core in (80, 70, 60)
        and not stage
        and not prior
        and not state["pause"]
        and not state["emergency"]
        and not state.get("restore")
        and p.spy not in state["cool"]
        and not any(p.spy in b for b in state["queue"][:-1])
    ):
        policy.offsets += int(offset(p, i, state))
    return trades
