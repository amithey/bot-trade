"""Independent switches on V11 rotation and focus. Inputs end at the signal close."""

import numpy as np

from v8.extension.rank import dated
from v8.patient.model import Policy
from v11.model import Allocation as Focus
from v111.model import combine

DYNAMIC, WEIGHT, GUARD, DATA = 1, 2, 4, 8
PARTS = ("dynamic", "weight", "guard", "data")
BASE = "base"
FULL = "full"
MODELS = {
    BASE
    if f == 0
    else FULL
    if f == 15
    else "_".join(k for i, k in enumerate(PARTS) if f & (1 << i)): f
    for f in sorted(range(16), key=lambda f: (f.bit_count(), f))
}


def supplement(p, old, complete, partial):
    blank = np.full_like(old, np.nan)
    full = combine(p, complete, blank)
    backup = dated(p, partial, 95, 1)
    return np.where(np.isfinite(old), old, np.where(np.isfinite(full), full, backup))


def strikes(returns):
    """Equal-weight volatility and mean off-diagonal correlation on complete columns."""
    if len(returns) < 63 or returns.shape[1] < 3:
        return False
    x = returns[-63:]
    x = x[:, np.isfinite(x).all(axis=0)]
    if x.shape[1] < 3:
        return False

    def measures(a):
        z = a - a.mean(axis=0)
        length = np.sqrt((z * z).sum(axis=0))
        if (length <= 1e-12).any():
            return np.nan, np.nan
        n = len(length)
        u = (z / length).sum(axis=1)
        return np.linalg.norm(z.mean(axis=1)) / np.sqrt(len(a) - 1), (u @ u - n) / (
            n * (n - 1)
        )

    short, recent = measures(x[-20:])
    long, normal = measures(x)
    return bool(
        long > 0 and short >= 1.2 * long and recent >= 0.50 and recent >= normal + 0.10
    )


class Guard:
    def __init__(self):
        self.remaining = 0
        self.trimmed = set()
        self.episodes = 0

    def apply(self, p, i, state):
        stocks = [j for j in state["held"] if j != p.spy]
        hit = (
            len(stocks) >= 3
            and i >= 62
            and strikes(p.returns[i - 62 : i + 1, stocks].astype(float))
        )
        if hit:
            if not self.remaining:
                self.episodes += 1
                self.trimmed.clear()
            self.remaining = 5
        elif self.remaining:
            self.remaining -= 1
        if not self.remaining:
            return hit
        orders = state["queue"][-1]
        for j in list(orders):
            if j != p.spy and orders[j][0] > 0:
                del orders[j]
        pending = {j for batch in state["queue"][:-1] for j in batch}
        for j in stocks:
            if j in pending:
                continue
            h = state["held"][j]
            key = (j, h["opened"])
            if key in self.trimmed or not p.valid[i, j]:
                continue
            qty = -h["qty"] / 3
            if orders.get(j, (0,))[0] > qty:
                orders[j] = (qty, "correlation trim", 0.0)
            self.trimmed.add(key)
        return hit


def eligible(p, s, i, j):
    q = s.quality[i, j]
    return s.rank[i, j] >= 70 and p.rs[i, j] >= 70 and (not np.isfinite(q) or q >= 50)


def resize(p, s, i, targets, spy, limits):
    names = [
        j
        for j, (w, reason) in targets.items()
        if j != spy and reason == "leaders" and w > 0
    ]
    if len(names) < 2:
        return 0
    q = s.quality[i, names]
    value = (
        0.3 * s.rank[i, names]
        + 0.3 * p.rs[i, names]
        + 0.4 * np.where(np.isfinite(q), q, 50.0)
    )
    weights = np.array([targets[j][0] for j in names])
    adjusted = weights * np.clip(1 + (value - value.mean()) / 50, 0.75, 1.25)
    adjusted *= weights.sum() / adjusted.sum()
    risk, cap, sector, _ = limits
    groups = {}
    for j, (w, _) in targets.items():
        if j != spy and j not in names:
            group = p.groups[i, j]
            groups[group] = groups.get(group, 0) + w
    changed = 0
    for j, w in zip(names, adjusted):
        distance = float(np.clip(4 * p.vol[i, j], 0.05, 0.18))
        group = p.groups[i, j]
        w = min(w, cap, risk / distance, max(0, sector - groups.get(group, 0)))
        changed += int(abs(w - targets[j][0]) > 1e-9)
        targets[j] = (float(w), "leaders")
        groups[group] = groups.get(group, 0) + w
    return changed


class Allocation(Focus):
    def __init__(self, p, s, profile, flags):
        super().__init__(p, s, 0, profile)
        self.changes = flags
        self.audit = []
        self.rejected = 0

    def allocate(self, targets, spy, protected, satellite, i):
        p = self.panel
        s = self.signals
        risk, cap, sector, _ = self.limits
        leaders = sum(
            1
            for j, (w, _) in targets.items()
            if j != spy
            and w > 0
            and eligible(p, s, i, j)
            and s.rank[i, j] >= 80
            and p.rs[i, j] >= 80
            and p.c[i, j] > p.ma50[i, j]
        )
        slots = (
            5
            if self.changes & DYNAMIC
            and not self.stages[i]
            and s.rising[i]
            and leaders >= 5
            else 8
        )
        groups = {}
        count = 0
        for j, (weight, reason) in list(targets.items()):
            if j == spy or weight <= 0:
                continue
            if count >= slots:
                del targets[j]
                continue
            group = p.groups[i, j]
            if reason == "leaders":
                if not eligible(p, s, i, j):
                    self.rejected += int(
                        s.quality[i, j] < 50 and s.rank[i, j] >= 70 and p.rs[i, j] >= 70
                    )
                    del targets[j]
                    continue
                distance = float(np.clip(4 * p.vol[i, j], 0.05, 0.18))
                weight = min(
                    satellite / slots,
                    cap,
                    risk / distance,
                    max(0, sector - groups.get(group, 0)),
                )
                if weight <= 0:
                    del targets[j]
                    continue
                targets[j] = (weight, reason)
            groups[group] = groups.get(group, 0) + weight
            count += 1
        changed = (
            resize(p, s, i, targets, spy, self.limits) if self.changes & WEIGHT else 0
        )
        Policy.allocate(self, targets, spy, protected, satellite, i)
        self.audit.append([str(p.dates[i].date()), int(leaders), slots, count, changed])
