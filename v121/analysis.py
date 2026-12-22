"""Paired comparisons, never used to trade."""

import pandas as pd

from v121 import OUT
from v121.model import MODELS, PARTS
from v121.replay import SCENARIOS


def contrasts():
    names = {v: k for k, v in MODELS.items()}
    for k, v in MODELS.items():
        for i, part in enumerate(PARTS):
            if not v & (1 << i):
                yield part, k, names[v | (1 << i)]


def pairs(grid):
    rows = []
    for year, (_, m) in grid.items():
        for scenario in SCENARIOS:
            for part, k, other in contrasts():
                a, b = [m.loc[x + "_" + scenario] for x in (k, other)]
                rows.append(
                    [
                        year,
                        scenario,
                        part,
                        k,
                        other,
                        b.cagr - a.cagr,
                        b.drawdown - a.drawdown,
                        b.orders - a.orders,
                        b.costs_pp - a.costs_pp,
                    ]
                )
    result = pd.DataFrame(
        rows,
        columns=[
            "year",
            "scenario",
            "change",
            "off",
            "on",
            "delta",
            "dd_gain",
            "orders_delta",
            "annual_cost_effect",
        ],
    )
    result.to_csv(OUT / "pairs.csv", index=False)
    summary = result.groupby(["year", "scenario", "change"]).delta.agg(
        ["mean", "size", lambda a: (a > 1e-9).sum(), lambda a: (a.abs() <= 1e-9).sum()]
    )
    summary.columns = ["mean", "n", "better", "ties"]
    summary.to_csv(OUT / "effects.csv")
    return summary.reset_index()
