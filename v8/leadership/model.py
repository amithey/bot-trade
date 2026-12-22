"""V8.9 point-in-time scores. Never change the legacy engine or its panel."""

import numpy as np
import pandas as pd

from v8.extension.rank import dated, pct
from v8.panel import SECTORS
from v8.patient.model import Policy


class IndexOnly(Policy):
    """Same book and staged risk limits. No stock sleeve."""

    def __init__(self):
        super().__init__(0.7)

    def core(self, p, i):
        return 1.0

    def allocate(self, targets, spy, protected, satellite, i):
        if satellite != 0:
            raise ValueError("unexpected stock budget")
        for j in list(targets):
            if j != spy:
                del targets[j]
        super().allocate(targets, spy, protected, satellite, i)


def changes(reports):
    d = reports.sort_values(["symbol", "end"]).copy()
    if d.duplicated(["symbol", "end"]).any():
        raise ValueError("duplicate quarter")
    g = d.groupby("symbol")
    sequence = (
        (d.end - g.end.shift()).dt.days.between(75, 105)
        & ((d.q - g.q.shift()) % 4 == 1)
        & (g.filed.shift() < d.filed)
        & (d.filed > d.end)
    )
    valid = sequence.groupby(d.symbol).transform(lambda a: a.rolling(8).sum()).eq(8)
    totals = (
        d[["sales", "income", "cashflow"]]
        .groupby(d.symbol)
        .rolling(4)
        .sum()
        .droplevel(0)
        .reindex(d.index)
    )
    prev = totals.groupby(d.symbol).shift(4)
    result = d[["symbol", "filed", "end"]].rename(columns={"filed": "date"})
    for field in ("sales", "income"):
        growth = (
            (totals[field] - prev[field])
            / prev[field].abs().clip(lower=0.05 * prev.sales)
        ).clip(-2, 2)
        result[field + "_accel"] = growth.groupby(d.symbol).diff()
    for field in ("income", "cashflow"):
        result[field + "_margin"] = (
            totals[field] / totals.sales - prev[field] / prev.sales
        )
    return result.loc[valid].replace([np.inf, -np.inf], np.nan).dropna()


def business(p, events):
    total = np.zeros_like(p.c, dtype="float32")
    for field in ("sales_accel", "income_accel", "income_margin", "cashflow_margin"):
        raw = dated(p, events.rename(columns={field: "score"}), 95, 1)
        eligible = p.valid & np.isfinite(raw)
        total += 0.25 * pct(raw, eligible)
    return total


def leadership(p):
    out = np.full_like(p.c, np.nan, dtype="float32")
    if not set(SECTORS).issubset(p.labels):
        return out
    ids = [p.names.index(s) for s in SECTORS]
    prices = pd.DataFrame(p.c[:, ids])
    momentum = prices.pct_change(126, fill_method=None).to_numpy()
    breadth = np.full_like(momentum, np.nan)
    for k, s in enumerate(SECTORS):
        ok = p.valid & (p.groups == p.labels.index(s)) & np.isfinite(p.rs)
        n = ok.sum(axis=1)
        usable = (n >= 10) & np.isfinite(momentum[:, k])
        share = (ok & (p.c > p.ma)).sum(axis=1) / np.maximum(1, n)
        breadth[usable, k] = share[usable]
        rows, cols = np.where(ok & usable[:, None])
        ranks = pd.Series(p.rs[rows, cols]).groupby(rows).rank(pct=True)
        out[rows, cols] = 100 * ranks.to_numpy()
    usable = np.isfinite(breadth)
    group_score = pct(momentum, usable) + pct(breadth, usable)
    group_score[usable.sum(axis=1) < 5, :] = np.nan
    for k, s in enumerate(SECTORS):
        rows, cols = np.where((p.groups == p.labels.index(s)) & p.valid)
        out[rows, cols] = (out[rows, cols] + group_score[rows, k]) / 3
    return out


def combine(base, finance, sector):
    result = base.copy()
    for factor, weight in ((finance, 0.20), (sector, 0.15)):
        if factor is not None:
            result += weight * np.where(np.isfinite(factor), factor - base, 0)
    return result
