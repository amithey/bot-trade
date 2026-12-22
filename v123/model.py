"""Decision rules only. Reads the current close, past observations and session dates."""

import numpy as np

from v9.leaders.model import worth_switching
from v12.model import invest

RESERVE, RETRY, SWAP = 1, 2, 4
PARTS = ("reserve", "retry", "swap")
BASE, FULL = "base", "full"
MODELS = {
    BASE
    if not f
    else FULL
    if f == 7
    else "_".join(k for i, k in enumerate(PARTS) if f & (1 << i)): f
    for f in sorted(range(8), key=lambda f: (f.bit_count(), f))
}


def calendar(dates):
    days = np.full(len(dates), 99)
    q = dates.to_period("Q")
    for i in np.flatnonzero(q[1:] != q[:-1]) + 1:
        for gap in range(6):
            if i >= gap:
                days[i - gap] = gap
    return days


def diversified(p, i, j, others):
    if not others:
        return True
    x = p.returns[i - 62 : i + 1, j]
    y = p.returns[i - 62 : i + 1, list(others)]
    corr = (x - x.mean()) @ y / (63 * p.vol[i, j] * p.vol[i, list(others)])
    return bool(np.isfinite(corr).all() and (corr <= 0.85).all())


def switch(p, i, state, r, forecast, audit):
    orders = state["queue"][-1]
    held = state["held"]
    old = [
        j
        for j, (qty, why, _) in orders.items()
        if j != p.spy
        and why == "rotation"
        and qty < 0
        and p.valid[i, j]
        and p.rs[i, j] >= 40
        and p.c[i, j] > p.ma[i, j]
    ]
    new = [j for j, (qty, why, _) in orders.items() if why == "leaders" and qty > 0]
    if not old or not new:
        return
    score = p.extension_score[i]
    expected = forecast[p.dates[i].year]

    def edge(j):
        return (
            expected[int(np.clip(score[j] // 5, 0, 19))]
            if np.isfinite(score[j])
            else np.nan
        )

    old.sort(key=lambda j: score[j])
    new.sort(key=lambda j: -score[j])
    _, cap, sector, _ = p.patient_policy.limits
    # Match the weakest proposed buys first to the strongest eligible incumbents.
    for a, b in zip(reversed(old), reversed(new)):
        result = "replace"
        if not worth_switching(edge(b), edge(a), r.cost or 2):
            group = 0
            others = []
            for k in (held.keys() | orders.keys()) - {a, b, p.spy}:
                qty = held.get(k, {}).get("qty", 0) + orders.get(k, (0,))[0]
                if qty <= 1e-10:
                    continue
                others.append(k)
                if p.groups[i, k] == p.groups[i, a]:
                    group += qty * p.c[i, k] / state["equity"]
            w = held[a]["qty"] * held[a]["mark"] / state["equity"]
            if w <= cap and w + group <= sector and diversified(p, i, a, others):
                del orders[a], orders[b]
                result = "retain"
            else:
                result = "constraint"
        audit.append(
            [
                str(p.dates[i].date()),
                p.names[a],
                p.names[b],
                float(edge(a)),
                float(edge(b)),
                result,
            ]
        )


def booked(p, i, state, exclude=None):
    return sum(
        q * float(p.c[i, j])
        for b in state["queue"]
        for j, (q, _, _) in b.items()
        if q > 0 and j != exclude
    )


def reserve(p, i, state, r, gap, waiting):
    j = p.spy
    orders = state["queue"][-1]
    if j in state["cool"] or any(j in b for b in state["queue"][:-1]):
        return False
    qty = orders.get(j, (0,))[0]
    if qty < 0:
        return False
    px = float(p.c[i, j])
    eq = state["equity"]
    cash = state["cash"]
    free_slots = 8 - sum(k != j for k in state["held"])
    buffer = 0.01 + (0.05 * min(2, max(0, free_slots)) if 0 < gap <= 5 else 0)
    factor = (1 + 0.001 * r.cost) * (1 + 0.0005 * r.cost)
    needs = booked(p, i, state, j) + sum(
        q * float(p.c[i, k]) for k, (q, _, _) in waiting.items()
    )
    if gap > 5 and needs == 0:
        return False
    room = (cash - buffer * eq) / factor - needs
    if not np.isfinite(room):
        return False
    if gap == 3 and buffer > 0.01 and room < -0.01 * eq and j in state["held"]:
        cut = min(-room / px, state["held"][j]["qty"] - 0.5 * eq / px)
        if cut > 0:
            orders[j] = (-cut, "reserve cash", 0.0)
            return True
    if qty > 0 and room < qty * px:
        if room > 1:
            orders[j] = (room / px, *orders[j][1:])
        else:
            del orders[j]
        return True
    return False


def eligible(p, i, j):
    s = p.patient_policy.signals
    q = s.quality[i, j]
    return bool(
        p.valid[i, j]
        and p.member[i, j]
        and p.c[i, j] > p.ma[i, j]
        and p.mom[i, j] > 0
        and p.rs[i, j] >= 70
        and s.rank[i, j] >= 70
        and (not np.isfinite(q) or q >= 50)
        and (not s.rotated[i].any() or s.rotated[i, p.groups[i, j]])
    )


def retry(p, i, state, r, waiting, links):
    orders = state["queue"][-1]
    held = state["held"]
    risk, cap, sector, _ = p.patient_policy.limits
    factor = (1 + 0.001 * r.cost) * (1 + 0.0005 * r.cost)
    eq = state["equity"]
    for j, (qty, deadline, origin) in list(waiting.items()):
        batches = state["queue"]
        if (
            i > deadline
            or j in state["cool"]
            or any(j in b and b[j][0] < 0 for b in batches)
            or not eligible(p, i, j)
        ):
            del waiting[j]
            continue
        if any(j in b for b in batches):
            continue
        weights = {k: z["mark"] * z["qty"] / eq for k, z in held.items() if k != p.spy}
        for b in batches:
            for k, (q, _, _) in b.items():
                if q > 0 and k != p.spy:
                    weights[k] = weights.get(k, 0) + q * p.c[i, k] / eq
        if j not in weights and len(weights) >= 8:
            continue
        group = sum(w for k, w in weights.items() if p.groups[i, k] == p.groups[i, j])
        distance = float(np.clip(4 * p.vol[i, j], 0.05, 0.18))
        room = min(cap, risk / distance) - weights.get(j, 0)
        free = state["cash"] / factor - booked(p, i, state)
        px = float(p.c[i, j])
        size = min(qty * px, room * eq, (sector - group) * eq, free)
        if (
            not np.isfinite(size)
            or size <= 1
            or not diversified(p, i, j, weights.keys() - {j})
        ):
            continue
        orders[j] = (size / px, "retry add" if j in held else "retry entry", distance)
        links[j] = origin
        del waiting[j]


class Execution:
    def __init__(self, flags, forecast, gaps):
        self.flags = flags
        self.forecast = forecast
        self.gaps = gaps
        self.waiting = {}
        self.swaps = []
        self.intents = []
        self.savings = 0

    def shortfall(self, j, origin, filled, day):
        intent = self.intents[origin]
        intent["filled"] = filled
        left = intent["requested"] - filled
        if self.flags & RETRY and left > 1e-8:
            self.waiting[j] = (left, day + 5, origin)

    def plan(self, p, i, state, r, stage):
        orders = state["queue"][-1]
        links = {}
        active = not (stage or state["pause"] or state["emergency"])
        if not active:
            self.waiting.clear()
        if active and self.flags & SWAP and orders:
            switch(p, i, state, r, self.forecast, self.swaps)
        for j, (qty, why, _) in orders.items():
            if why == "leaders" and qty > 0:
                self.waiting.pop(j, None)
                links[j] = len(self.intents)
                self.intents.append(
                    {
                        "origin": links[j],
                        "signal": str(p.dates[i].date()),
                        "ticker": p.names[j],
                        "requested": qty,
                        "filled": 0.0,
                        "retried": 0.0,
                        "retry_order": 0.0,
                        "retry_signal": "",
                    }
                )
        if active and self.flags & RESERVE and self.waiting:
            self.savings += reserve(p, i, state, r, self.gaps[i], self.waiting)
        if active and self.waiting:
            retry(p, i, state, r, self.waiting, links)
        for j, origin in links.items():
            if orders[j][1].startswith("retry"):
                self.intents[origin].update(
                    retry_order=orders[j][0], retry_signal=str(p.dates[i].date())
                )
        invest(p, i, state, r, stage)
        if active and self.flags & RESERVE:
            self.savings += reserve(p, i, state, r, self.gaps[i], self.waiting)
        return links
