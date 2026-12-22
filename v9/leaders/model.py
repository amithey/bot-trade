"""Four independent V9.2 switches, applied to the V9.1 peers policy."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from v8.engine import PROFILES
from v8.extension.rank import dated
from v8.patient.model import Policy

SWAP, WIN, TILT, DATA = 1, 2, 4, 8
PARTS = ("swap", "win", "tilt", "data")
MODELS = {
    (
        "base"
        if not f
        else "full"
        if f == 15
        else "_".join(name for i, name in enumerate(PARTS) if f & (1 << i))
    ): f
    for f in sorted(range(16), key=lambda f: (f.bit_count(), f))
}


def cumulative(raw):
    """First filed, comparable year-to-date operating cash and profit."""
    d = raw[
        raw.item.isin(["NetIncomeLoss", "NetCashProvidedByUsedInOperatingActivities"])
    ].copy()
    for key in ["start", "end", "filed"]:
        d[key] = pd.to_datetime(d[key], errors="coerce")
    d["period"] = d.fp.map({"Q1": 1, "Q2": 2, "Q3": 3, "FY": 4})
    length = (d.end - d.start).dt.days + 1
    d = d[
        ((length - 91.3 * d.period).abs() <= 16)
        & (d.filed - d.end).dt.days.between(1, 120)
        & np.isfinite(d.value)
        & ((d.form.eq("10-K") & d.period.eq(4)) | (d.form.eq("10-Q") & d.period.lt(4)))
    ].copy()
    d["field"] = np.where(d.item.eq("NetIncomeLoss"), "profit", "cash")
    keys = ["symbol", "period", "end"]
    d = d.sort_values("filed", kind="stable").drop_duplicates(keys + ["field"])
    d = (
        d.pivot(index=keys + ["filed", "accn"], columns="field", values="value")
        .reindex(columns=["profit", "cash"])
        .dropna()
        .reset_index()
    )
    d = d.sort_values(keys)
    g = d.groupby(["symbol", "period"])
    ok = (d.end - g.end.shift()).dt.days.between(350, 380) & (g.filed.shift() < d.filed)
    scores = []
    for k in ("profit", "cash"):
        prev = g[k].shift()
        scale = np.maximum(prev.abs(), d[k].abs()).replace(0, np.nan)
        change = ((d[k] - prev) / scale).clip(-1, 1)
        scores.append(25 + 50 * d[k].gt(0) + 25 * change)
    d["score"] = (scores[0] + scores[1]) / 2
    return d[ok].dropna(subset=["score"]).rename(columns={"filed": "date"})


def annual_score(annual, quality):
    a = annual.rename(columns={"filed": "date"}).copy()
    a["score"] = (
        sum((50 + 250 * a[k] / a.assets).clip(0, 100) for k in ("cashflow", "income"))
        / 2
    )
    keys = ["symbol", "end", "date", "accn"]
    # Merge only the same filing. Do not backfill with later statements.
    t = a[keys + ["score"]].merge(
        quality[keys + ["score"]], how="outer", on=keys, validate="one_to_one"
    )
    t["score"] = t[["score_x", "score_y"]].mean(axis=1)
    return (
        t.dropna(subset=["score"])
        .sort_values("date")
        .drop_duplicates(["symbol", "end"])
    )


def enrich(p, rank, quarterly, ytd, annual):
    q = quarterly.rename(columns={"filed": "date"}).copy()
    q["score"] = (
        (q.income > 0) & (q.cashflow > 0) & (q.sales_growth > 0) & (q.income_growth > 0)
    ).astype(float)
    supports = dated(p, q, 95, 1) == 1
    extra = np.zeros_like(p.valid)
    enhanced = rank.copy()
    for events, life in ((ytd, 95), (annual, 252)):
        score = dated(p, events, life, 1)
        ok = np.isfinite(score)
        extra |= ok
        enhanced += 0.06 * np.where(ok, score - rank, 0)
    return enhanced, extra, supports


@dataclass
class Signals:
    ranks: tuple
    stages: np.ndarray
    leaders: np.ndarray
    rising: np.ndarray
    supports: np.ndarray
    estimates: tuple
    peer_seen: np.ndarray
    extra_seen: np.ndarray


def worth_switching(new, old, cost):
    return bool(
        np.isfinite(new) and np.isfinite(old) and new - old > 0.003 * cost + 1e-12
    )


class Leaders(Policy):
    def __init__(self, panel, state, rules, signals, flags):
        super().__init__(0.7)
        self.p, self.state, self.rules, self.signals, self.flags = (
            panel,
            state,
            rules,
            signals,
            flags,
        )
        self.audit = []
        self.winners = 0

    def core(self, p, i):
        if self.flags & TILT and self.signals.rising[i] and not self.signals.stages[i]:
            return 0.60
        return 0.70

    def keep(self, p, i, j, h):
        return bool(
            self.flags & WIN
            and j != p.spy
            and p.valid[i, j]
            and self.signals.supports[i, j]
            and h["mark"] >= 1.10 * h["entry"]
            and p.rs[i, j] >= 65
            and h["mark"] > p.ma[i, j]
            and p.ma50[i, j] > p.ma[i, j]
        )

    def restore(self, targets, protected, i):
        p = self.p
        state = self.state
        held = state["held"]
        score = p.extension_score[i]
        # Exits with an explicit reason are already in targets and never vetoed.
        outgoing = [
            j
            for j in held
            if j != p.spy
            and j not in targets
            and p.valid[i, j]
            and p.c[i, j] > p.ma[i, j]
            and p.rs[i, j] >= 40
            and np.isfinite(score[j])
        ]
        incoming = [
            j
            for j, (w, why) in targets.items()
            if why == "leaders" and w > 0 and j not in held
        ]
        if not outgoing or not incoming:
            return
        expected = self.signals.estimates[int(bool(self.flags & DATA))][p.dates[i].year]

        def edge(j):
            return expected[int(np.clip(score[j] // 5, 0, 19))]

        def order(j):
            return (np.nan_to_num(edge(j), nan=-np.inf), score[j])

        incoming.sort(key=order, reverse=True)
        outgoing.sort(key=order)
        _, cap, sector, _ = PROFILES[self.rules.profile]
        for old, new in zip(outgoing, incoming):
            keep = not worth_switching(edge(new), edge(old), self.rules.cost)
            result = "replace"
            if keep:
                others = [
                    k
                    for k, (w, _) in targets.items()
                    if k not in (new, p.spy) and w > 0
                ]
                group = sum(
                    targets[k][0] for k in others if p.groups[i, k] == p.groups[i, old]
                )
                x = p.returns[i - 62 : i + 1, old]
                y = p.returns[i - 62 : i + 1, others]
                corr = (x - x.mean()) @ y / (63 * p.vol[i, old] * p.vol[i, others])
                h = held[old]
                size = min(h["mark"] * h["qty"] / state["equity"], cap, sector - group)
                if size > 0 and np.isfinite(corr).all() and not np.any(corr > 0.85):
                    del targets[new]
                    targets[old] = (size, "retain on costs")
                    protected.add(old)
                    result = "retain"
                else:
                    result = "constraint"
            self.audit.append(
                (
                    str(p.dates[i].date()),
                    p.names[old],
                    p.names[new],
                    edge(old),
                    edge(new),
                    result,
                )
            )

    def allocate(self, targets, spy, protected, satellite, i):
        self.winners += len(protected.intersection(targets))
        if self.flags & SWAP and not self.signals.stages[i]:
            self.restore(targets, protected, i)
        super().allocate(targets, spy, protected, satellite, i)
