"""Four isolated research policies with the original V9.3 stock scores."""

import numpy as np
import pandas as pd

from v8.engine import PROFILES
from v8.panel import SECTORS
from v8.resilient.model import filings
from v8.treasury import OUT as TREASURY
from v9.exposure.model import BAND, RECOVER
from v9.exposure.model import Allocation as Prior
from v101.model import CRISIS
from v101.model import regimes as inputs
from v101.model import stages as crisis_stages

CORE, ROTATE, FOCUS, BONDS = 1, 2, 4, 8
PARTS = ("core", "rotate", "focus", "bonds")
MODELS = {
    (
        "base"
        if f == 0
        else "full"
        if f == 15
        else "_".join(k for i, k in enumerate(PARTS) if f & (1 << i))
    ): f
    for f in sorted(range(16), key=lambda f: (f.bit_count(), f))
}
QUOTES = TREASURY / "treasuries.parquet"


def rotation(p, baseline):
    mask = baseline.copy()
    available = np.zeros(len(p.c), dtype=bool)
    if not set(SECTORS).issubset(p.labels):
        return mask, available
    ids = np.array([p.labels.index(name) for name in SECTORS])
    funds = pd.DataFrame(p.c[:, [p.names.index(name) for name in SECTORS]])
    breadth = np.full(funds.shape, np.nan)
    above = p.c > p.ma50
    for k, group in enumerate(ids):
        members = (p.groups == group) & p.valid & np.isfinite(p.ma50)
        total = members.sum(axis=1)
        np.divide(
            (members & above).sum(axis=1), total, out=breadth[:, k], where=total >= 10
        )
    score = (
        0.4 * funds.pct_change(63, fill_method=None).rank(axis=1, pct=True)
        + 0.3 * funds.pct_change(126, fill_method=None).rank(axis=1, pct=True)
        + 0.3 * pd.DataFrame(breadth).rank(axis=1, pct=True)
    ).to_numpy()
    available = np.isfinite(score).sum(axis=1) >= 3
    score[~np.isfinite(score)] = -np.inf
    top = np.argsort(-score[available], axis=1, kind="stable")[:, :3]
    mask[available] = False
    mask[np.flatnonzero(available)[:, None], ids[top]] = True
    return mask, available


def regimes(p, s, reports, short=False):
    s.reference = crisis_stages(inputs(p, s), CRISIS)
    s.rotated, s.available = rotation(p, s.leaders)
    s.quality = filings(p, reports)
    s.quotes = pd.read_parquet(QUOTES).SHY.reindex(p.dates).to_numpy(copy=True)
    if short:
        s.quotes[:] = np.nan
    return s


class Allocation(Prior):
    def __init__(self, p, s, flags, profile):
        super().__init__(s, BAND | RECOVER)
        self.stages = (
            np.where(s.reference == 1, 0, s.reference) if flags & CORE else s.reference
        )
        self.panel = p
        self.options = flags
        self.limits = PROFILES[profile]

    def core(self, p, i):
        return 0.8 if self.options & CORE else super().core(p, i)

    def allocate(self, targets, spy, protected, satellite, i):
        if self.options & FOCUS:
            risk, cap, sector, _ = self.limits
            p = self.panel
            groups = {}
            count = 0
            for j, (weight, reason) in list(targets.items()):
                if j == spy or weight <= 0:
                    continue
                if count >= 8:
                    del targets[j]
                    continue
                group = p.groups[i, j]
                if reason == "leaders":
                    q = self.signals.quality[i, j]
                    if not (self.signals.rank[i, j] >= 70 and p.rs[i, j] >= 70) or (
                        np.isfinite(q) and q < 50
                    ):
                        del targets[j]
                        continue
                    distance = float(np.clip(4 * p.vol[i, j], 0.05, 0.18))
                    weight = min(
                        satellite / 8,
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
        super().allocate(targets, spy, protected, satellite, i)
