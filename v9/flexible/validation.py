"""Evaluate overlapping and disjoint five-year paths."""

import pandas as pd

from v9.flexible.replay import MODELS


def evaluate(e):
    # Five full calendar years with actual prior year-end capital. Include
    # the initial session to measure losses immediately after a local peak.
    rows = []
    for start in range(2000, 2022):
        j = max(0, e.index.searchsorted(pd.Timestamp(start, 1, 1)) - 1)
        end = e.index.searchsorted(pd.Timestamp(start + 5, 1, 1))
        path = e.iloc[j:end]
        years = (path.index[-1] - path.index[0]).days / 365.25
        growth = 100 * ((path.iloc[-1] / path.iloc[0]) ** (1 / years) - 1)
        dd = 100 * (path / path.cummax() - 1).min()
        for model in MODELS:
            key = model + "_2x"
            edge = growth[key] - growth.SPY
            rows.append(
                [
                    start,
                    start + 4,
                    start % 5 == 0,
                    model,
                    growth.SPY,
                    growth[key],
                    edge,
                    dd[key],
                    edge >= 1 and dd[key] > -40,
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "start",
            "end",
            "disjoint",
            "model",
            "SPY",
            "cagr",
            "edge",
            "drawdown",
            "passed",
        ],
    )


def stability(blocks):
    disjoint = blocks[blocks.disjoint]
    stats = disjoint.groupby("model").passed.sum().to_frame("passed_5")
    stats["passed_recent"] = (
        disjoint[disjoint.start >= 2010].groupby("model").passed.sum()
    )
    stats["stable"] = (stats.passed_5 >= 3) & (stats.passed_recent >= 1)
    stats["passed_22"] = blocks.groupby("model").passed.sum()
    stats["median_edge"] = blocks.groupby("model").edge.median()
    return stats
