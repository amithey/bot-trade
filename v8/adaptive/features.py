"""Supplement missing reports and train year-by-year on matured monthly outcomes."""

import numpy as np
import pandas as pd

from v8.extension.rank import dated
from v8.patient import OUT as ARCHIVE
from v8.patient.fundamentals import TAGS
from v8.resilient.model import filings, selection


def annual(raw):
    d = raw[raw.form.eq("10-K")].copy()
    for k in ("start", "end", "filed"):
        d[k] = pd.to_datetime(d[k])
    d = d[
        (d.end - d.start).dt.days.between(345, 380)
        & (d.filed - d.end).dt.days.between(1, 120)
    ].copy()
    d["field"] = d["item"].map(TAGS)
    d["priority"] = d["item"].map({k: i for i, k in enumerate(TAGS)})
    d = d.sort_values(["filed", "priority"], kind="stable").drop_duplicates(
        ["symbol", "end", "field"]
    )
    return d.pivot(
        index=["symbol", "end", "filed", "accn"], columns="field", values="value"
    ).reset_index()


def margins(frame):
    d = frame.dropna(subset=["income", "sales"]).copy()
    d = d[d.sales > 0].copy()
    net = (50 + 200 * d.income / d.sales).clip(0, 100)
    cash = (50 + 150 * d.cashflow / d.sales).clip(0, 100)
    d["score"] = (net + cash.fillna(net)) / 2
    return d.rename(columns={"filed": "date"})


def features(p):
    q = pd.read_parquet(ARCHIVE / "quarterly.parquet")
    y = annual(pd.read_parquet(ARCHIVE / "asfiled.parquet"))
    original, technical, seen = selection(p, q)
    old = filings(p, q)
    short = dated(p, margins(q), 95, 1)
    long = dated(p, margins(y), 252, 1)
    coverage = np.select(
        [seen, np.isfinite(short), np.isfinite(long)], [1, 2, 3], default=0
    ).astype("uint8")
    business = np.where(seen, old, np.where(np.isfinite(short), short, long))
    extended = np.where(coverage > 1, 0.85 * technical + 0.15 * business, original)
    data = {
        "base": original,
        "technical": technical,
        "extended": extended,
        "business": business,
        "old": old,
        "coverage": coverage,
    }
    for key, quality in [("base", old), ("extended", business)]:
        data["learn_" + key], data["audit_" + key] = walk(
            p, data[key], quality, technical
        )
    return data


def outcomes(path):
    # Endpoint after 63 sessions. Penalize missing endpoints using only
    # marks available inside this training label, including delisted names.
    end = path[-1].copy()
    missing = ~np.isfinite(end)
    if missing.any():
        rev = path[::-1, missing]
        end[missing] = (
            0.9 * rev[np.argmax(np.isfinite(rev), axis=0), np.arange(rev.shape[1])]
        )
    return pd.Series(end / path[0]).rank(pct=True).to_numpy()


def walk(p, base, quality, technical):
    result = base.copy()
    audit = []
    dates = p.dates
    observations = []
    fields = ["relative", "technical", "setup", "quality", "low_volatility"]

    def design(i):
        raw = np.column_stack(
            [
                p.rs[i],
                technical[i],
                p.tech[i],
                quality[i],
                np.clip(100 - 2000 * p.vol[i], 0, 100),
            ]
        )
        return np.nan_to_num(raw.astype(float), nan=50) / 100 - 0.5

    for i in range(252, len(dates) - 64):
        if dates[i].month == dates[i - 1].month:
            continue
        good = p.valid[i] & np.isfinite(base[i]) & np.isfinite(p.c[i + 1])
        if good.sum() < 20:
            continue
        x = design(i)[good]
        x -= x.mean(axis=0)
        y = outcomes(p.c[i + 1 : i + 65, good])
        observations.append((i, x.T @ x, x.T @ (y - y.mean()), len(x)))
    for year in dates.year.unique():
        rows = np.flatnonzero(dates.year == year)
        usable = [
            v
            for v in observations
            if dates[v[0]].year >= year - 5 and v[0] + 64 < rows[0]
        ]
        if len(usable) < 36:
            continue
        gram = sum(v[1] for v in usable) + 100 * np.eye(len(fields))
        coef = np.linalg.solve(gram, sum(v[2] for v in usable))
        audit.append(
            {
                "year": year,
                "first_signal": dates[usable[0][0]],
                "last_label": dates[usable[-1][0] + 64],
                "predict_from": dates[rows[0]],
                "months": len(usable),
                "samples": sum(v[3] for v in usable),
                **dict(zip(fields, coef)),
            }
        )
        for i in rows:
            eligible = p.valid[i] & np.isfinite(base[i])
            preds = pd.Series((design(i) @ coef)[eligible]).rank(pct=True).to_numpy()
            result[i, eligible] = 0.8 * base[i, eligible] + 20 * preds
    return result, pd.DataFrame(audit)
