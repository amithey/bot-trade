"""V8.6 policy on the unchanged V8.4 simulator."""

import numpy as np
import pandas as pd

from v8.dynamic.model import FULL, advance
from v8.engine import PROFILES
from v8.patient.model import Policy
from v8.resilient.model import protect, restore

LIMITS = (0.98, 0.80, 0.60, 0.40)


def levels(p, early):
    signals = np.zeros(len(p.dates), dtype=np.int8)
    high = pd.Series(p.c[:, p.spy]).rolling(252).max().to_numpy()
    weeks = p.dates.to_period("W-FRI")
    stage = confirm = 0
    recovering = False
    for i in range(252, len(signals)):
        j = p.spy
        price = p.c[i, j]
        fast = p.ma50[i, j]
        slow = p.ma[i, j]
        if price < fast:
            recovering = False
        rally = False
        if (
            early
            and price > fast
            and price > p.c[i - 21, j]
            and p.breadth[i] - p.breadth[i - 21] >= 0.1
        ):
            good = p.valid[i] & np.isfinite(p.c[i - 21])
            rally = bool(
                good.any()
                and (p.c[i, good] / p.c[i - 21, good] > price / p.c[i - 21, j]).mean()
                >= 0.5
            )
        confirm = confirm + 1 if rally else 0
        if early and stage and (price > slow or confirm >= 2):
            stage = 0
            recovering = True
        elif weeks[i] != weeks[i - 1]:
            goal = 0
            if (
                not recovering
                and price < slow < p.ma[i - 21, j]
                and fast < slow
                and price < p.c[i - 126, j]
            ):
                goal = 1
                if price < p.c[i - 252, j]:
                    goal = 2
                    if price <= 0.8 * high[i] and p.breadth[i] < 0.35:
                        goal = 3
            stage += int(goal > stage) - int(goal < stage)
        signals[i] = stage
    return signals


class Leaders(Policy):
    def __init__(self, p, quality, profile, stages):
        super().__init__(0)
        self.panel = p
        self.quality = quality
        self.stages = stages
        self.limits = PROFILES[profile]
        self.tilts = []

    def allocate(self, targets, spy, protected, satellite, i):
        super().allocate(targets, spy, protected, satellite, i)
        if self.stages[i]:
            return
        p = self.panel
        risk, cap, group_cap, _ = self.limits
        new = [j for j, (w, reason) in targets.items() if reason == "leaders" and w > 0]
        winners = [
            j
            for j in new
            if self.quality[i, j] >= 65
            and p.rs[i, j] >= 80
            and p.c[i, j] > p.ma50[i, j] > p.ma[i, j]
        ]
        donors = [j for j in new if j not in winners]
        pool = sum(targets[j][0] for j in donors)
        if not winners or pool <= 0:
            return
        remaining = pool * 0.25
        for j in winners:
            w, reason = targets[j]
            group = sum(
                x
                for k, (x, _) in targets.items()
                if k != spy and p.groups[i, j] == p.groups[i, k]
            )
            limit = min(cap, risk / float(np.clip(4 * p.vol[i, j], 0.05, 0.18)))
            extra = min(0.5 * w, remaining, group_cap - group, limit - w)
            if extra > 1e-8:
                targets[j] = (w + extra, reason)
                remaining -= extra
                self.tilts.append((i, j, w, extra))
        scale = 1 - (pool * 0.25 - remaining) / pool
        for j in donors:
            targets[j] = (targets[j][0] * scale, targets[j][1])


def transition(p, i, state, r, ledger, stage):
    opening = not state["day"]
    trades = advance(p, i, state, r, FULL, ledger)
    previous = state.get("level", 0)
    state["level"] = stage
    if not stage:
        if previous:
            state["restore"] = True
        if state.get("restore"):
            restore(p, i, state, r)
        return trades
    target = LIMITS[stage]
    protect(p, i, state, target)
    if previous != stage:
        state["refill"] = previous > stage or opening
    # When a new window starts in a crisis, the book is all cash. Buy
    # only the permitted index sleeve. Do not refill falling prices daily.
    if (
        not state.get("refill")
        or state["pause"]
        or state["emergency"]
        or p.spy in state["cool"]
    ):
        return trades
    if any(p.spy in b for b in state["queue"]):
        return trades
    cost = (1 + 0.001 * r.cost) * (1 + 0.0005 * r.cost)
    pending = sum(
        q * p.c[i, j] for b in state["queue"] for j, (q, _, _) in b.items() if q > 0
    )
    room = (state["cash"] - (1 - target) * state["equity"]) / cost - pending
    if room > 0.02 * state["equity"]:
        state["queue"][-1][p.spy] = (
            room / float(p.c[i, p.spy]),
            "staged recovery",
            0.05,
        )
    state["refill"] = False
    return trades
