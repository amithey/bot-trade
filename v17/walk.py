"""Select a policy using only the last five complete calendar years."""

import numpy as np
import pandas as pd

from v17 import OUT
from v17.model import BASE, MODELS, WALK


def choose(curves, year):
    start = pd.Timestamp(year - 5, 1, 1)
    data = curves.loc[curves.index < pd.Timestamp(year, 1, 1)]
    data = data.iloc[max(0, data.index.searchsorted(start) - 1) :]
    if (
        not len(data)
        or data.index[0].year > year - 5
        or data.index[-1].year != year - 1
    ):
        raise ValueError("incomplete training history")
    power = 365.25 / (data.index[-1] - data.index[0]).days
    growth = 100 * ((data.iloc[-1] / data.iloc[0]) ** power - 1)
    risk = 100 * (1 - data / data.cummax()).max()
    scores = {}
    for k in MODELS:
        clocks = [k + "_2x", k + "_late", k + "_sell"]
        scores[k] = (growth[clocks].min() - growth.SPY, risk[clocks].max())
    ok = [k for k, (edge, dd) in scores.items() if dd < 40]
    best = max(ok, key=lambda k: scores[k][0], default=BASE)
    return [year, best, data.index[0], data.index[-1], *scores[best], len(ok)]


def select(curves):
    return pd.DataFrame(
        [choose(curves, y) for y in range(2005, curves.index[-1].year + 1)],
        columns=[
            "year",
            "model",
            "first_train",
            "last_train",
            "min_edge",
            "max_drawdown",
            "eligible",
        ],
    )


def fit_schedule(control):
    curves = {"SPY": control.SPY}
    for k in MODELS:
        for clock in ("2x", "late", "sell"):
            name = k + "_" + clock
            curves[name] = pd.read_parquet(
                OUT / f"daily-2000-{name}.parquet", columns=["equity"]
            ).equity
    select(pd.DataFrame(curves)).to_csv(OUT / "schedule.csv", index=False)


def settings(model, dates):
    if model != WALK:
        return MODELS[model]
    lookup = pd.read_csv(OUT / "schedule.csv").set_index("year").model.to_dict()
    return np.array(
        [MODELS[lookup[y]] if y >= 2005 else 0 for y in dates.year], dtype=np.uint8
    )
