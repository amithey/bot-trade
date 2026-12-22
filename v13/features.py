"""Past-only technical features and annually refit probability scores."""

import numpy as np
import pandas as pd

from v8 import ROOT
from v13 import OUT

HORIZONS = (21, 63, 126)
ARRAYS = ("breakout", "level", "peer", "prob")


def volumes(p):
    df = pd.read_parquet(
        ROOT / "prices.parquet",
        columns=["date", "ticker", "volume", "source"],
        filters=[
            ("date", ">=", p.dates[0]),
            ("date", "<=", p.dates[-1]),
            ("ticker", "in", p.names),
        ],
    )
    df = df[(df.source != "carried-patch") & (df.volume > 0)]
    return (
        df.pivot(index="date", columns="ticker", values="volume")
        .reindex(index=p.dates, columns=p.names)
        .astype("float32")
    )


def technical(p, volume):
    c = pd.DataFrame(p.c)
    high = c.rolling(252).max().shift().to_numpy(dtype="float32")
    tight = (
        pd.DataFrame(p.returns).rolling(20).std().shift().to_numpy()
        < 0.8 * pd.DataFrame(p.vol).shift().to_numpy()
    )
    typical = volume.rolling(20).median().shift().to_numpy()
    known = np.isfinite(typical) & np.isfinite(volume.to_numpy())
    loud = volume.to_numpy() >= 1.5 * typical
    event = (p.c > high) & p.valid
    bonus = np.zeros_like(p.c)
    wait = np.zeros_like(p.c)
    level = np.zeros(len(p.names))
    points = np.zeros(len(p.names))
    last = np.full(len(p.names), -100)
    touched = np.zeros(len(p.names), bool)
    tested = touched.copy()
    for i, px in enumerate(p.c):
        if i:
            tested |= touched & (px >= level) & (px > p.c[i - 1])
        touched |= np.abs(px - level) <= 0.02 * level
        new = event[i]
        level[new] = high[i, new]
        points[new] = 2 + 3 * tight[i, new] + 3 * loud[i, new]
        last[new] = i
        touched[new] = False
        tested[new] = False
        live = (i - last < 10) & (px >= level) & p.valid[i]
        bonus[i] = np.where(live, points, 0)
        wait[i] = np.where(live & ~tested, level, 0)
    return bonus, wait, known, event


def months(dates):
    m = dates.to_period("M")
    return np.r_[0, np.flatnonzero(m[1:] != m[:-1]) + 1]


def peer_score(p):
    score = np.zeros_like(p.c)
    c = pd.DataFrame(p.c)
    mom = (
        0.5 * (c.pct_change(63, fill_method=None) + c.pct_change(126, fill_method=None))
    ).to_numpy()
    starts = months(p.dates)
    for i, end in zip(starts, np.r_[starts[1:], len(p.dates)]):
        if i < 126:
            continue
        for g, label in enumerate(p.labels[1:], 1):
            a = np.flatnonzero(p.valid[i] & (p.groups[i] == g))
            if len(a) < 4:
                continue
            corr = np.corrcoef(p.returns[i - 125 : i + 1, a].T)
            np.fill_diagonal(corr, -np.inf)
            neighbors = a[
                np.argsort(-corr, axis=1, kind="stable")[
                    :, : 10 if len(a) > 10 else len(a) - 1
                ]
            ]
            days = np.arange(i, end)[:, None, None]
            valid = p.valid[days, neighbors]
            peer = mom[days, neighbors]
            own = mom[i:end, a]
            n = valid.sum(axis=2)
            fraction = (
                ((own[:, :, None] > peer) & valid).sum(axis=2)
                + 0.5 * ((own[:, :, None] == peer) & valid).sum(axis=2)
            ) / np.maximum(n, 1)
            gap = own - mom[i:end, p.names.index(label), None]
            ok = (
                (n >= 3)
                & np.isfinite(gap)
                & p.valid[i:end, a]
                & (p.groups[i:end, a] == g)
            )
            score[i:end, a] = np.where(
                ok, 8 * (fraction - 0.5) + 4 * np.clip(gap / 0.20, -1, 1), 0
            )
    return score


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def fit(x, y):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1
    z = np.column_stack([np.ones(len(x)), np.clip((x - mean) / scale, -5, 5)])
    beta = np.zeros(z.shape[1])
    penalty = np.eye(len(beta)) * 100
    penalty[0, 0] = 0
    for _ in range(12):
        q = sigmoid(z @ beta)
        delta = np.linalg.solve(
            z.T @ ((q * (1 - q))[:, None] * z) + penalty, z.T @ (y - q) - penalty @ beta
        )
        beta += delta
        if np.max(np.abs(delta)) < 1e-8:
            break

    def predict(test):
        return sigmoid(beta[0] + np.clip((test - mean) / scale, -5, 5) @ beta[1:])

    return predict


def features(p, s, i, j):
    price = p.c[i, j]
    return np.column_stack(
        [
            s.rank[i, j],
            p.rs[i, j],
            p.vol[i, j],
            price / p.ma[i, j] - 1,
            *[
                price / p.c[i - h, j] - p.c[i, p.spy] / p.c[i - h, p.spy]
                for h in HORIZONS
            ],
            np.nan_to_num(s.quality[i, j], nan=50.0),
            np.isfinite(s.quality[i, j]),
        ]
    ).astype(float)


def mature(i, h, start):
    return i + 1 + h < start


def walk(p, s):
    starts = months(p.dates)
    m, j = np.nonzero(p.valid[starts])
    i = starts[m]
    x = features(p, s, i, j)
    valid = np.isfinite(x).all(axis=1)
    i, j, x = i[valid], j[valid], x[valid]
    score = np.zeros_like(p.c)
    rows = []
    for yr in range(2000, p.dates[-1].year + 1):
        begin, stop, end = p.dates.searchsorted(
            pd.to_datetime([f"{yr}-01-01", f"{yr + 1}-01-01", f"{yr - 5}-01-01"])
        )
        days, assets = np.nonzero(p.valid[begin:stop])
        current = features(p, s, days + begin, assets)
        probabilities = []
        for h in HORIZONS:
            train = (i >= end) & mature(i, h, begin)
            test = (i >= begin) & (i < stop) & mature(i, h, len(p.dates))
            usable = train | test
            a = i[usable] + 1
            k = j[usable]
            excess = p.c[a + h, k] / p.c[a, k] - p.c[a + h, p.spy] / p.c[a, p.spy]
            y = np.full(len(i), np.nan)
            y[usable] = np.where(np.isfinite(excess), excess > 0, np.nan)
            missing = int((train & ~np.isfinite(y)).sum())
            skipped = int((test & ~np.isfinite(y)).sum())
            train &= np.isfinite(y)
            test &= np.isfinite(y)
            n = len(np.unique(i[train]))
            row = {
                "year": yr,
                "horizon": h,
                "months": n,
                "train": train.sum(),
                "missing_train": missing,
                "missing_test": skipped,
                "last_label": p.dates[i[train].max() + 1 + h] if n else None,
                "first_test": p.dates[begin],
                "tested": 0,
                "active": n >= 24,
            }
            if n >= 24:
                model = fit(x[train], y[train])
                probabilities.append(model(current))
                if test.any():
                    q = model(x[test])
                    row.update(
                        tested=test.sum(),
                        brier=np.mean((q - y[test]) ** 2),
                        constant=np.mean((y[train].mean() - y[test]) ** 2),
                        predicted=q.mean(),
                        actual=y[test].mean(),
                    )
            rows.append(row)
        if len(probabilities) == 3:
            blend = np.full((stop - begin, len(p.names)), np.nan)
            blend[days, assets] = np.mean(probabilities, axis=0)
            score[begin:stop] = 16 * (
                pd.DataFrame(blend).rank(pct=True, axis=1).fillna(0.5).to_numpy() - 0.5
            )
    return score, pd.DataFrame(rows)


def prepare(p, s):
    bonus, level, known, event = technical(p, volumes(p))
    records = []
    for y in (2000, 2015):
        mask = p.valid & (p.dates.year.to_numpy()[:, None] >= y)
        records.append(
            {
                "start": y,
                "eligible": mask.sum(),
                "volume": (mask & known).sum(),
                "events": (mask & event).sum(),
                "priced": (mask & event & known).sum(),
                "confirmed": (mask & event & (bonus == 8)).sum(),
            }
        )
    pd.DataFrame(records).to_csv(OUT / "coverage.csv", index=False)
    np.save(OUT / "breakout.npy", bonus)
    np.save(OUT / "level.npy", level)
    np.save(OUT / "peer.npy", peer_score(p))
    prob, audit = walk(p, s)
    np.save(OUT / "prob.npy", prob)
    audit.to_csv(OUT / "walk.csv", index=False)


def load():
    return {k: np.load(OUT / f"{k}.npy", mmap_mode="r") for k in ARRAYS}
