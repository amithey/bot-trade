"""Small, independent V14 overlays on V13's breakout-only path."""

import numpy as np

from v123.model import RETRY, SWAP, Execution, booked, reserve

BULL, QUIET, FILLS, QUALITY = 1, 2, 4, 8
PARTS = ("bull", "quiet", "fills", "quality")
BASE, FULL, WALK = "base", "full", "walk"
MODELS = {
    BASE
    if f == 0
    else FULL
    if f == 15
    else "_".join(k for i, k in enumerate(PARTS) if f & (1 << i)): f
    for f in sorted(range(16), key=lambda f: (f.bit_count(), f))
}
PATHS = (*MODELS, WALK)


def rank(raw, arrays, flags):
    score = raw + arrays["breakout"]
    if np.isscalar(flags):
        if flags & QUALITY:
            score += arrays["quality"]
    else:
        score += arrays["quality"] * ((flags & QUALITY) != 0)[:, None]
    return np.maximum(score, 0, out=score)


def turnover(p, i, state):
    orders = state["queue"][-1]
    equity = state["equity"]
    risk, cap, sector, _ = p.patient_policy.limits
    dropped = 0
    for j, (qty, reason, _) in list(orders.items()):
        if reason != "rebalance" or qty >= 0 or j == p.spy:
            continue
        h = state["held"][j]
        weight = h["mark"] * h["qty"] / equity
        limit = min(cap, risk / np.clip(4 * p.vol[i, j], 0.05, 0.18))
        if weight > limit or -qty * h["mark"] > 0.03 * equity or -qty >= h["qty"]:
            continue
        group = p.groups[i, j]
        exposure = sum(
            z["qty"] * z["mark"]
            for k, z in state["held"].items()
            if k != p.spy and p.groups[i, k] == group
        )
        exposure += sum(
            q * p.c[i, k]
            for b in state["queue"]
            for k, (q, _, _) in b.items()
            if q > 0 and k != p.spy and p.groups[i, k] == group
        )
        if exposure <= sector * equity:
            del orders[j]
            dropped += 1
    return dropped


def top_up(p, i, state, r):
    j = p.spy
    orders = state["queue"][-1]
    qty = orders.get(j, (0,))[0]
    if qty < 0 or j in state["cool"] or any(j in b for b in state["queue"][:-1]):
        return
    factor = (1 + r.cost * 0.001) * (1 + r.cost * 0.0005)
    px = p.c[i, j]
    room = (state["cash"] - 0.0025 * state["equity"]) / factor - booked(p, i, state, j)
    if np.isfinite(room) and room >= 0.005 * state["equity"] and room > qty * px:
        orders[j] = (room / float(px), "bull core", 0.05)


class Manager(Execution):
    def __init__(self, signals, bull):
        super().__init__(SWAP, signals.forecast, signals.gaps)
        self.raw = signals.rank
        self.bull = bull
        self.skipped = 0
        self.config = 0

    def configure(self, flags):
        self.config = flags
        self.flags = SWAP | (RETRY if flags & FILLS else 0)
        if not flags & FILLS:
            self.waiting.clear()

    def plan(self, p, i, state, r, stage):
        active = not (stage or state["pause"] or state["emergency"])
        orders = state["queue"][-1]
        if active and self.config & QUIET and orders:
            self.skipped += turnover(p, i, state)
        # Temporarily use the original calibrated score for the controlled swap.
        # Retry eligibility continues to read the enhanced policy.signals.rank.
        score = p.extension_score
        p.extension_score = self.raw
        try:
            if active and self.waiting:
                self.savings += reserve(p, i, state, r, 99, self.waiting)
            links = super().plan(p, i, state, r, stage)
        finally:
            p.extension_score = score
        if active and self.config & BULL and self.bull[i]:
            top_up(p, i, state, r)
        if active and self.waiting:
            self.savings += reserve(p, i, state, r, 99, self.waiting)
        if active and self.config & QUIET and p.spy in orders:
            q, why, _ = orders[p.spy]
            if (
                why in ("continuous core", "invest excess cash", "bull core")
                and 0 < q * p.c[i, p.spy] < 0.025 * state["equity"]
            ):
                del orders[p.spy]
                self.skipped += 1
        return links
