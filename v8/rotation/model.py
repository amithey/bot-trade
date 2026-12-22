"""V8.7 research-only allocation rules using the V8.4 book and V8.6 brake."""

from dataclasses import dataclass

import numpy as np

from v8.adaptive.model import transition
from v8.engine import PROFILES
from v8.panel import SECTORS
from v8.patient.model import Policy


@dataclass(frozen=True)
class Case:
    core: int
    quality: bool = True
    sectors: bool = True
    buffer: bool = True
    tilt: bool = True
    cost: int = 2
    delay: int = 1
    stress: bool = False


def sector_candidates(p, i, ids):
    if i < 200 or len(ids) != len(SECTORS):
        return []
    cols = [*ids, p.spy]
    price = p.c[i, cols]
    score = 0.5 * (price / p.c[i - 63, cols] + price / p.c[i - 126, cols]) - 1
    if not np.isfinite(score).all():
        return []
    return [
        ids[k]
        for k in np.argsort(-score[:-1], kind="stable")[:2]
        if score[k] > max(score[-1], 0) and price[k] > p.ma[i, ids[k]]
    ]


class Allocation(Policy):
    def __init__(self, p, spec, state, stages, ids):
        super().__init__(0)
        self.p = p
        self.spec = spec
        self.state = state
        self.stages = stages
        self.ids = ids
        self.limits = PROFILES["Balanced"]
        self.tilts = 0

    def core(self, p, i):
        return self.spec.core / 100

    def keep(self, p, i, j, h):
        return (
            self.spec.buffer
            and j != p.spy
            and j not in self.ids
            and p.valid[i, j]
            and p.rs[i, j] >= 50
            and p.extension_score[i, j] >= 55
            and h["mark"] > p.ma[i, j]
        )

    def allocate(self, targets, spy, protected, satellite, i):
        p = self.p
        risk, cap, sector, _ = self.limits
        funds = {}
        if self.spec.sectors and not self.stages[i]:
            for j in sector_candidates(p, i, self.ids):
                if (
                    j in self.state["cool"]
                    or j in targets
                    or not np.isfinite(p.vol[i, j])
                ):
                    continue
                limit = risk / float(np.clip(4 * p.vol[i, j], 0.05, 0.18))
                funds[j] = (min(satellite / 8, cap, limit), "sector rotation")
        room = satellite - sum(w for w, _ in funds.values())
        super().allocate(targets, spy, protected, room, i)
        # Enforce combined sector limits, including the direct fund.
        for j, (w, why) in funds.items():
            same = [
                k
                for k, (weight, _) in targets.items()
                if k != spy and weight > 0 and p.groups[i, j] == p.groups[i, k]
            ]
            total = sum(targets[k][0] for k in same)
            if total > sector - w:
                for k in same:
                    targets[k] = (targets[k][0] * (sector - w) / total, targets[k][1])
            targets[j] = (w, why)
        if not self.spec.tilt or self.stages[i]:
            return
        new = [j for j, (w, reason) in targets.items() if w > 0 and reason == "leaders"]
        winners = [
            j
            for j in new
            if p.extension_score[i, j] > 80
            and p.rs[i, j] >= 80
            and p.c[i, j] > p.ma50[i, j] > p.ma[i, j]
        ]
        donors = [j for j in new if j not in winners]
        pool = sum(targets[j][0] for j in donors)
        if pool <= 0 or not winners:
            return
        remaining = 0.25 * pool
        for j in sorted(winners, key=lambda k: -p.extension_score[i, k]):
            w, reason = targets[j]
            group = sum(
                x
                for k, (x, _) in targets.items()
                if k != spy and p.groups[i, j] == p.groups[i, k]
            )
            limit = min(cap, risk / float(np.clip(4 * p.vol[i, j], 0.05, 0.18)))
            extra = min(0.5 * w, remaining, sector - group, limit - w)
            if extra > 1e-8:
                targets[j] = (w + extra, reason)
                remaining -= extra
                self.tilts += 1
        scale = 0.75 + remaining / pool
        for j in donors:
            targets[j] = (targets[j][0] * scale, targets[j][1])


def reduce_turnover(p, i, state):
    orders = state["queue"][-1]
    for j, (qty, reason, _) in list(orders.items()):
        if reason == "invest excess cash" and qty * p.c[i, j] < 0.05 * state["equity"]:
            del orders[j]
        elif reason in ("core", "sector rotation") and j in state["held"]:
            h = state["held"][j]
            if qty + h["qty"] > 1e-10 and abs(qty) * h["mark"] < 0.03 * state["equity"]:
                del orders[j]


def advance(p, i, state, r, ledger, stage):
    trades = transition(p, i, state, r, ledger, stage)
    if p.patient_policy.spec.buffer and not stage:
        reduce_turnover(p, i, state)
    return trades
