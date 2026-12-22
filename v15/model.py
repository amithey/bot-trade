"""V14 fills plus four independent, signal-close overlays."""

import numpy as np

from v14.model import FILLS
from v14.model import Manager as Prior
from v123.model import reserve, retry

SCALE, WIN, EXIT, BUFFER = 1, 2, 4, 8
PARTS = ("scale", "win", "exit", "buffer")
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


def fraction(flags, vol):
    return (0.60 if flags & SCALE else 1.0) / (
        1 + np.clip(1.5 * vol, 0.01, 0.08) if flags & BUFFER else 1.0
    )


def confirm_stop(p, i, j, h):
    price = p.c[i, j]
    return (
        not h.get("pending_stop")
        and p.valid[i, j]
        and p.member[i, j]
        and h["stop"] * 0.98 <= price <= h["stop"]
        and price > h["initial"]
        and price > p.ma[i, j]
        and p.rs[i, j] >= 50
    )


def stage_due(i, h, price):
    n = h["slice"]
    return (
        n < 2
        and i - h["last_slice"] >= 5
        and price >= h["initial"] * (1.02 if n == 0 else 1.05)
    )


def winner(p, i, j, h):
    n = h.get("bonus", 0)
    return (
        n < 2
        and p.rs[i, j] >= 85
        and p.c[i, j] > p.ma50[i, j] > p.ma[i, j]
        and p.c[i, j] >= h["initial"] * (1.10 if n == 0 else 1.20)
    )


class Manager(Prior):
    def __init__(self, signals):
        super().__init__(signals, None)
        super().configure(FILLS)
        self.mode = 0
        self.events = []
        self.openings = {}
        self.scaled = 0
        self.buffered = 0

    def bought(self, i, j, reason, h, origin):
        if (
            reason in ("leaders", "retry entry")
            and origin in self.openings
            and self.mode & SCALE
        ):
            h.update(slice=0, unit=self.openings[origin], last_slice=i, deadline=i + 21)
        # A submitted slice can settle after defense, expiry or a policy change
        # cancelled the remaining plan. Never reopen a cancelled plan.
        if reason == "stage add" and "slice" in h:
            h["slice"] += 1
            h["last_slice"] = i
        if reason == "winner add":
            h["bonus"] = h.get("bonus", 0) + 1

    def plan(self, p, i, state, r, stage):
        f = self.mode
        active = not (stage or state["pause"] or state["emergency"])
        orders = state["queue"][-1]
        held = state["held"]
        if f & EXIT or f & (SCALE | WIN):
            for j, h in held.items():
                if j == p.spy:
                    continue
                if p.c[i, j] > h["stop"]:
                    h.pop("pending_stop", None)
                if (
                    active
                    and f & EXIT
                    and orders.get(j, (0, None))[1] == "trailing close"
                    and not (
                        p.patient_policy.audit
                        and p.patient_policy.audit[-1][0] == state["day"]
                    )
                    and confirm_stop(p, i, j, h)
                ):
                    del orders[j]
                    h["pending_stop"] = True
                    self.events.append(
                        [
                            state["day"],
                            p.names[j],
                            "deferred stop",
                            p.c[i, j],
                            h["stop"],
                            h["initial"],
                            0,
                        ]
                    )
        links = super().plan(p, i, state, r, stage)
        if f & (SCALE | BUFFER):
            for j, idx in links.items():
                q, why, d = orders[j]
                if why != "leaders":
                    continue
                size = q * fraction(f, p.vol[i, j])
                if f & SCALE:
                    self.openings[idx] = size / 3
                    self.scaled += 1
                self.buffered += int(bool(f & BUFFER))
                orders[j] = (size, why, d)
                self.intents[idx]["requested"] = size
        if not (f & (SCALE | WIN)) and not self.openings:
            return links
        pending = {}
        offers = {}
        week = (
            i > 0
            and (p.dates[i].toordinal() - 1) // 7
            != (p.dates[i - 1].toordinal() - 1) // 7
        )
        for j, h in held.items():
            if j == p.spy:
                continue
            if not active or not f & SCALE or i > h.get("deadline", -1):
                h.pop("slice", None)
            if (
                not active
                or j in self.waiting
                or h.get("pending_stop")
                or any(j in b for b in state["queue"])
            ):
                continue
            px = p.c[i, j]
            if not np.isfinite(px) or px <= h["stop"]:
                continue
            if h.get("slice", 2) < 2:
                pending[j] = (h["unit"] * (2 - h["slice"]), h["deadline"], None)
                if stage_due(i, h, px):
                    offers[j] = (h["unit"], i, "stage add")
            elif f & WIN and week and winner(p, i, j, h):
                offers[j] = (0.01 * state["equity"] / px, i, "winner add")
        # This trims positive index orders only. Do not pre-spend unfilled sales.
        if pending or offers:
            reserve(p, i, state, r, 99, offers | pending)
        if offers:
            released = {}
            retry(p, i, state, r, offers, released)
            for j, why in released.items():
                q, _, d = orders[j]
                h = held[j]
                # Allow for a wider stop inherited from the initial purchase.
                risk = p.patient_policy.limits[0]
                limit = (
                    state["equity"] * risk / max(h["distance"], d) / p.c[i, j]
                    - h["qty"]
                )
                q = min(q, limit)
                if q * p.c[i, j] <= 1:
                    del orders[j]
                    continue
                orders[j] = (q, why, d)
                self.events.append(
                    [
                        state["day"],
                        p.names[j],
                        why,
                        p.c[i, j],
                        h["stop"],
                        h["initial"],
                        q,
                    ]
                )
        return links
