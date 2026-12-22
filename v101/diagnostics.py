"""Retrospective measures only, kept outside the simulator."""

import numpy as np
import pandas as pd

from v101 import OUT
from v101.model import MODELS


def repeat_buys(dates, trades):
    spy = trades[trades.ticker == "SPY"]
    sold = dates.get_indexer(spy.loc[spy.action == "SELL", "date"])
    bought = dates.get_indexer(spy.loc[spy.action == "BUY", "date"])
    if not len(sold):
        return 0
    before = sold.searchsorted(bought) - 1
    return int(((before >= 0) & (bought - sold[before] <= 5)).sum())


def measure(grid):
    rows = []
    intervals = []
    for year in (2000, 2015):
        e = grid[year][0]
        r = e.SPY.pct_change().fillna(0)
        for model in MODELS:
            for scenario in ("2x", "late"):
                key = f"{model}_{scenario}"
                d = pd.read_parquet(OUT / f"daily-{year}-{key}.parquet")
                t = pd.read_csv(OUT / f"trades-{year}-{key}.csv", parse_dates=["date"])
                exposure = 1 - (d.cash / d.equity).shift().fillna(1)
                # Exact log excess from prior close exposure, no overlapping windows.
                drag = np.log1p(exposure * r) - np.log1p(r)
                years = (d.index[-1] - d.index[0]).days / 365.25
                active = d.stage.gt(0)
                # Attribute next-day returns to the latest known stage and exposure.
                during = active.shift(fill_value=False)
                for _, block in drag[during].groupby((~during).cumsum()[during]):
                    a, b = block.index[0], block.index[-1]
                    intervals.append(
                        {
                            "year": year,
                            "model": model,
                            "scenario": scenario,
                            "first_return": a,
                            "last_return": b,
                            "sessions": len(block),
                            "mean_exposure": 100 * exposure.loc[a:b].mean(),
                            "spy_return": 100 * ((1 + r.loc[a:b]).prod() - 1),
                            "log_gap": 100 * block.sum(),
                        }
                    )
                # Start on signal day. Carry status into the following day's return.
                recent = active.rolling(21, min_periods=1).max().astype(bool)
                groups = {
                    "defensive": active,
                    "reentry": recent & ~active,
                    "ordinary": ~recent,
                }
                costs = d.costs / d.equity.shift().fillna(10000)
                effects = {}
                for name, mask in groups.items():
                    subset = mask.shift(fill_value=False)
                    effects[name] = float(100 * drag[subset].sum() / years)
                np.testing.assert_allclose(
                    sum(effects.values()), 100 * drag.sum() / years, atol=1e-9
                )
                rows.append(
                    {
                        "year": year,
                        "model": model,
                        "scenario": scenario,
                        "repeat_buys": repeat_buys(e.index, t),
                        "annual_cost": float(100 * costs.sum() / years),
                        **effects,
                    }
                )
    result = pd.DataFrame(rows)
    periods = pd.DataFrame(intervals)
    check = periods.groupby(["year", "model", "scenario"]).log_gap.sum()
    for row in result.itertuples():
        dates = grid[row.year][0].index
        duration = (dates[-1] - dates[0]).days / 365.25
        np.testing.assert_allclose(
            check.get((row.year, row.model, row.scenario), 0) / duration,
            row.defensive,
            atol=1e-9,
        )
    periods.to_csv(OUT / "defensive-periods.csv", index=False)
    result.to_csv(OUT / "diagnostics.csv", index=False)
    return result
