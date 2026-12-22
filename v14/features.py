"""Point-in-time breakout assessment. Outcomes mature strictly before each refit."""

import numpy as np
import pandas as pd

from v13 import OUT as PREVIOUS
from v13.features import technical, volumes
from v14 import OUT

ARRAYS = ("breakout", "quality", "bull")


def bull(p):
    j = p.spy
    trend = (p.c[:, j] > p.ma50[:, j]) & (p.breadth >= 0.55)
    trend[:21] = False
    trend[21:] &= p.ma50[21:, j] > p.ma50[:-21, j]
    return trend


def calibrate(group, wins, months):
    n = np.bincount(group, minlength=12)
    good = np.bincount(group, weights=wins, minlength=12)
    prior = wins.mean() if len(wins) else 0.5
    posterior = (good + 200 * prior) / (n + 200)
    delta = np.where(
        (n >= 100) & (months >= 24), np.clip(100 * (posterior - prior), -6, 6), 0
    )
    return n, prior, posterior, delta


def learn(p, volume, bonus, known, event):
    high = pd.DataFrame(p.c).rolling(252).max().shift().to_numpy(dtype="float32")
    i, j = np.nonzero(event[:-1])
    day = i + 1
    typical = volume.rolling(20).median().shift().to_numpy()
    loud = volume.to_numpy()[i, j] >= 1.5 * typical[i, j]
    tight = bonus[i, j] >= 5 + 3 * loud
    confirmed = p.c[day, j] >= high[i, j]
    group = 4 * np.where(known[i, j], loud.astype(int), 2) + 2 * tight + confirmed
    outcome = day + 22
    excess = np.full(len(i), np.nan)
    mask = outcome < len(p.c)
    a = day[mask] + 1
    k = j[mask]
    excess[mask] = p.c[a + 21, k] / p.c[a, k] - p.c[a + 21, p.spy] / p.c[a, p.spy]
    audit = []
    score = np.zeros_like(p.c)
    effects = {}
    for year in sorted(set(p.dates.year)):
        before, start = p.dates.searchsorted(
            pd.to_datetime([f"{year - 5}-01-01", f"{year}-01-01"])
        )
        sample = (i >= before) & (outcome < start) & np.isfinite(p.c[day, j])
        train = sample & np.isfinite(excess)
        months = p.dates[i[train]].to_period("M").nunique()
        n, prior, post, delta = calibrate(group[train], excess[train] > 0, months)
        effects[year] = delta
        last = p.dates[outcome[train].max()] if train.any() else None
        for g in range(12):
            audit.append(
                [
                    year,
                    g,
                    months,
                    n[g],
                    prior,
                    post[g],
                    delta[g],
                    last,
                    int(((group == g) & sample & ~train).sum()),
                ]
            )
    latest = np.full(p.c.shape[1], -1)
    for t, year in enumerate(p.dates.year):
        lo, hi = np.searchsorted(day, [t, t + 1])
        latest[j[lo:hi]] = group[lo:hi]
        latest[event[t]] = -1
        live = (bonus[t] > 0) & (latest >= 0)
        score[t, live] = effects[year][latest[live]]
    return score, pd.DataFrame(
        audit,
        columns=[
            "year",
            "group",
            "months",
            "count",
            "prior",
            "posterior",
            "delta",
            "last_label",
            "missing",
        ],
    )


def prepare(p):
    v = volumes(p)
    bonus, _, known, event = technical(p, v)
    np.testing.assert_array_equal(
        bonus, np.load(PREVIOUS / "breakout.npy", mmap_mode="r")
    )
    quality, audit = learn(p, v, bonus, known, event)
    audit.to_csv(OUT / "training.csv", index=False)
    for name, a in zip(ARRAYS, [bonus, quality, bull(p)]):
        np.save(OUT / f"{name}.npy", a)


def load():
    return {k: np.load(OUT / f"{k}.npy", mmap_mode="r") for k in ARRAYS}
