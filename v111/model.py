"""Offline variants of V11 rotation and focus. No connection to live execution."""

from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd

from v8.extension.rank import dated
from v8.patient.fundamentals import TAGS
from v8.patient.model import Policy
from v9.leaders.model import SWAP, Leaders
from v11.model import Allocation as Focus

DATA, COST, STABLE = 1, 2, 4
PARTS = ("data", "cost", "stable")
SIZES = ((8, 8), (5, 5), (12, 12), (5, 8), (12, 8))


@dataclass(frozen=True)
class Spec:
    slots: int = 8
    divisor: int = 8
    flags: int = 0

    @property
    def name(self):
        return f"s{self.slots}w{self.divisor}f{self.flags}"


MODELS = {v.name: v for (n, w), f in product(SIZES, range(8)) if (v := Spec(n, w, f))}
BASE = Spec().name
FULL = Spec(5, 5, 7).name


def financials(raw):
    """First filed year-to-date values, keeping all three fields on the same accession."""
    d = raw[raw.item.isin(TAGS)].copy()
    for key in ("filed", "start", "end"):
        d[key] = pd.to_datetime(d[key], errors="coerce")
    d["q"] = d.fp.map({"Q1": 1, "Q2": 2, "Q3": 3, "FY": 4})
    duration = (d.end - d.start).dt.days + 1
    d = d[
        ((duration - 91.3 * d.q).abs() <= 16)
        & (d.filed - d.end).dt.days.between(1, 120)
        & np.isfinite(d.value)
        & ((d.form.eq("10-Q") & d.q.lt(4)) | (d.form.eq("10-K") & d.q.eq(4)))
    ].copy()
    d["field"] = d.item.map(TAGS)
    d["order"] = d.item.map({k: i for i, k in enumerate(TAGS)})
    keys = ["symbol", "q", "end"]
    d = d.sort_values(["filed", "order", "accn"]).drop_duplicates(keys + ["field"])
    fields = ["sales", "income", "cashflow"]
    d = (
        d.pivot(
            index=keys + ["filed", "start", "accn"], columns="field", values="value"
        )
        .reindex(columns=fields)
        .dropna()
        .reset_index()
    )
    d = d[d.sales > 0].sort_values(keys)
    g = d.groupby(["symbol", "q"])
    valid = (d.end - g.end.shift()).dt.days.between(350, 380) & (
        g.filed.shift() < d.filed
    )
    for k in fields:
        prev = g[k].shift()
        d[k + "_growth"] = (
            (d[k] - prev) / prev.abs().clip(lower=0.05 * g.sales.shift())
        ).clip(-1, 1)
    growth = d[[k + "_growth" for k in fields]].mean(axis=1)
    d["score"] = (
        0.6 * (50 + 100 * growth).clip(0, 100)
        + 20 * d.income.gt(0)
        + 20 * d.cashflow.gt(0)
    )
    return d[valid].dropna(subset=["score"]).rename(columns={"filed": "date"})


def combine(p, events, old):
    annual = dated(p, events[events.q == 4], 252, 1)
    quarterly = dated(p, events[events.q != 4], 95, 1)
    # Use the newest available observation even during the overlap just after a 10-K.
    latest = dated(p, events, 95, 1)
    extra = np.where(np.isfinite(quarterly), latest, annual)
    return np.where(
        np.isfinite(old) & np.isfinite(extra),
        (old + extra) / 2,
        np.where(np.isfinite(old), old, extra),
    )


def smooth(p, raw):
    rank = pd.DataFrame(raw).rolling(5, min_periods=5).mean().to_numpy()
    good = p.valid & (p.rs >= 70) & (p.c > p.ma) & (raw >= 70)
    steady = np.zeros_like(good)
    steady[2:] = good[2:] & good[1:-1] & good[:-2]
    return rank, steady


class Allocation(Focus):
    def __init__(self, p, s, state, r, spec):
        super().__init__(p, s, 0, r.profile)
        self.spec = spec
        self.swap = Leaders(p, state, r, SimpleNamespace(estimates=[s.expected]), SWAP)
        self.unstable = 0
        self.rejected = 0

    def allocate(self, targets, spy, protected, satellite, i):
        spec = self.spec
        risk, cap, sector, _ = self.limits
        p = self.panel
        groups = {}
        count = 0
        for j, (weight, reason) in list(targets.items()):
            if j == spy or weight <= 0:
                continue
            if count >= spec.slots:
                del targets[j]
                continue
            group = p.groups[i, j]
            if reason == "leaders":
                q = self.signals.quality[i, j]
                if not (self.signals.rank[i, j] >= 70 and p.rs[i, j] >= 70):
                    del targets[j]
                    continue
                if np.isfinite(q) and q < 50:
                    self.rejected += 1
                    del targets[j]
                    continue
                if spec.flags & STABLE and not self.signals.steady[i, j]:
                    self.unstable += 1
                    del targets[j]
                    continue
                distance = float(np.clip(4 * p.vol[i, j], 0.05, 0.18))
                weight = min(
                    satellite / spec.divisor,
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
        if spec.flags & COST and not self.stages[i]:
            self.swap.restore(targets, protected, i)
        Policy.allocate(self, targets, spy, protected, satellite, i)
