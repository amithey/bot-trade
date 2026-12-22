"""Frozen price score and optional event and expanding-window overlays."""

import numpy as np
import pandas as pd

from v8.extension import OUT


def pct(values, valid):
    return (
        pd.DataFrame(values)
        .where(valid)
        .rank(axis=1, pct=True)
        .to_numpy(dtype="float32")
        * 100
    )


def technical(p):
    c = pd.DataFrame(p.c)
    ret = pd.DataFrame(p.returns)
    momentum = (c.shift(21) / c.shift(252) - 1) / ret.rolling(60).std().replace(
        0, np.nan
    )
    stability = -ret.clip(upper=0).pow(2).rolling(126).mean().pow(0.5)
    return {
        "relative": p.rs,
        "momentum": pct(momentum, p.valid),
        "stability": pct(stability, p.valid),
        "high": pct(c / c.rolling(252).max(), p.valid),
    }


def price(features):
    return (
        0.4 * features["relative"]
        + 0.25 * features["momentum"]
        + 0.2 * features["stability"]
        + 0.15 * features["high"]
    )


def dated(p, events, life, lag):
    if lag < 1 or life < 1:
        raise ValueError("invalid event lifetime")
    a = np.full(p.c.shape, np.nan, dtype="float32")
    d = events[events.symbol.isin(p.names)].dropna(subset=["date", "score"]).copy()
    d["date"] = pd.to_datetime(d.date, utc=True).dt.tz_localize(None).dt.normalize()
    d = d[d.date >= p.dates[0]].sort_values("date", kind="stable")
    d["i"] = p.dates.searchsorted(d.date, side="right") + lag - 1
    names = {s: i for i, s in enumerate(p.names)}
    for row in d.itertuples():
        j = names[row.symbol]
        if row.i < len(a) and p.member[row.i, j]:
            a[row.i : row.i + life, j] = row.score
    a[~p.valid] = np.nan
    return a


def sources(p):
    fin = pd.read_parquet(OUT / "financial.parquet").rename(
        columns={"filed": "date", "quality": "score"}
    )
    d = pd.read_parquet(OUT / "news.parquet")
    n = d.groupby(["symbol", "date"], as_index=False).impact.mean()
    n["score"] = 50 + 40 * n.impact
    calls = pd.read_parquet(OUT / "calls.parquet")
    q = calls[
        (calls.prepared + calls.qa > 500) & (calls.cik_is_predecessor == False)
    ].copy()
    # Never let a release with unknown publication time affect this score.
    q["score"] = (
        50
        + 35 * q.guidance
        + 10 * np.tanh((q.positive - q.risk) / 5)
        - 5 * np.tanh(q.qa_risk / 4)
    )
    result = {
        "financial": dated(p, fin, 95, 1),
        "news": dated(p, n, 10, 1),
        "calls": dated(p, q, 63, 2),
    }
    print(
        "observations",
        [(k, int(np.isfinite(v).sum())) for k, v in result.items()],
        flush=True,
    )
    if any(not np.isfinite(a).any() for a in result.values()):
        raise ValueError("no usable events")
    return result


def enrich(base, extras):
    out = base.copy()
    for k, v in extras.items():
        out += {"financial": 0.2, "news": 0.05, "calls": 0.05}[k] * np.where(
            np.isfinite(v), v - base, 0
        )
    return out


def learn(p, fields, base):
    """Annual ridge, label horizon 63 sessions after next close. Skip immature labels."""
    audit = []
    result = base.copy()
    count = 0
    width = len(fields)
    gram = np.eye(width) * 100
    target = np.zeros(width)
    i = 252
    latest = None

    def design(rows):
        return np.stack(
            [
                np.nan_to_num(v[rows].astype("float32"), nan=50) / 100 - 0.5
                for v in fields.values()
            ],
            axis=-1,
        )

    for year in p.dates.year.unique():
        rows = np.flatnonzero(p.dates.year == year)
        while i + 64 < rows[0]:
            valid = p.valid[i] & np.isfinite(base[i]) & np.isfinite(p.c[i + 1])
            if valid.any():
                path = p.c[i + 1 : i + 65, valid]
                end = path[-1].copy()
                missing = ~np.isfinite(end)
                if missing.any():
                    last = path[::-1, missing]
                    end[missing] = (
                        0.9
                        * last[
                            np.argmax(np.isfinite(last), axis=0),
                            np.arange(last.shape[1]),
                        ]
                    )
                y = pd.Series(end / path[0]).rank(pct=True).to_numpy()
                x = design(i)[valid].astype(float)
                x -= x.mean(axis=0)
                gram += x.T @ x
                target += x.T @ (y - y.mean())
                count += len(x)
                latest = p.dates[i + 64]
            i += 21
        if count < 10000:
            continue
        coef = np.linalg.solve(gram, target)
        pred = design(rows) @ coef
        result[rows] = 0.8 * base[rows] + 0.2 * pct(
            pred, p.valid[rows] & np.isfinite(base[rows])
        )
        audit.append(
            {
                "first_prediction": p.dates[rows[0]],
                "latest_label": latest,
                "samples": count,
                **dict(zip(fields, coef)),
            }
        )
    return result, pd.DataFrame(audit)
