"""Local V16 policies. Submitted orders remain immutable across regime changes."""

import numpy as np

from v15.model import SCALE, WIN
from v15.model import Manager as Prior
from v123.model import booked

STABLE, BUDGET, GUARD, PLAN = 1, 2, 4, 8
PARTS = ("stable", "budget", "guard", "plan")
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


class Priority:
    """Only the ordering used at a review changes, never the raw quality filter."""

    def __init__(self, signals, p, state):
        self.raw = signals.score
        self.valid = p.valid
        self.state = state
        self.enabled = False

    def __getitem__(self, i):
        now = self.raw[i]
        if not self.enabled or i < 4:
            return now
        use = self.valid[i - 4 : i + 1].all(axis=0) & (now >= 60)
        use[list(self.state["held"])] = False
        out = now.copy()
        out[use] = np.maximum(
            60, 0.5 * (now[use] + self.raw[i - 4 : i + 1, use].mean(axis=0))
        )
        return out


def unsafe(state, vol):
    return (
        state["equity"] <= 0.9 * state["peak"]
        or vol > 0.015
        or any(q < 0 for b in state["queue"] for q, _, _ in b.values())
    )


def slice_size(h, px, factor):
    return max(0, min(0.2 * h["budget"], h["balance"])) / (px * factor)


class Manager(Prior):
    def __init__(self, signals):
        super().__init__(signals)
        self.mode = SCALE | WIN
        self.config16 = 0
        self.records = {}
        self.audit16 = []

    def bought16(self, i, j, reason, h, origin, signal, cost):
        self.bought(i, j, reason, h, origin)
        if reason in ("leaders", "retry entry"):
            start, anchor, dollars, flags = self.records[origin]
            if flags & PLAN:
                h.update(anchor16=anchor, last_slice=start, deadline=start + 21)
            if flags & BUDGET:
                h.update(budget=dollars, balance=dollars)
        if reason == "stage add" and "anchor16" in h:
            h["last_slice"] = signal
        if "balance" in h:
            h["balance"] -= cost

    def plan(self, p, i, state, r, stage):
        active = not (stage or state["pause"] or state["emergency"])
        f = self.config16
        held = state["held"]
        factor = (1 + r.cost * 0.001) * (1 + r.cost * 0.0005)
        # Use the saved signal price for eligibility only, never for marking or fills.
        restore = {}
        locked = {}
        for j, h in held.items():
            if "anchor16" in h:
                restore[j] = h["initial"]
                h["initial"] = h["anchor16"]
            px = p.c[i, j]
            if (
                "balance" in h
                and h.get("slice", 2) < 2
                and i <= h["deadline"]
                and np.isfinite(px)
            ):
                h["unit"] = slice_size(h, px, factor)
                locked[j] = max(
                    0, min(h["balance"], (2 - h["slice"]) * 0.2 * h["budget"])
                )
        before = len(self.events)
        try:
            links = super().plan(p, i, state, r, stage)
        finally:
            for j, initial in restore.items():
                held[j]["initial"] = initial
        orders = state["queue"][-1]
        for j, idx in links.items():
            q, why, _ = orders[j]
            if why == "leaders":
                px = float(p.c[i, j])
                self.records[idx] = (i, px, q * px / 0.60, f)
                self.intents[idx].update(
                    plan_day=i, anchor=px, budget=q * px / 0.60, policy=f
                )
        if not active:
            return links
        risk = bool(f & GUARD) and unsafe(state, p.vol[i, p.spy])
        # Remaining dollar commitments exclude slices already booked for purchase.
        for b in state["queue"]:
            for j, (q, why, _) in b.items():
                if j in locked and q > 0 and why in ("stage add", "retry add"):
                    locked[j] = max(0, locked[j] - q * p.c[i, j] * factor)
        reserve = sum(locked.values())
        removed = set()
        for j, (q, why, _) in list(orders.items()):
            if why != "winner add" and not why.startswith("pyramid "):
                continue
            constrained = (
                reserve > 0 and state["cash"] - booked(p, i, state) * factor < reserve
            )
            if risk or constrained:
                del orders[j]
                removed.add(p.names[j])
                self.audit16.append(
                    [
                        state["day"],
                        p.names[j],
                        why,
                        "guard" if risk else "budget",
                        reserve,
                    ]
                )
        if removed:
            self.events[before:] = [
                z for z in self.events[before:] if z[1] not in removed
            ]
        return links
