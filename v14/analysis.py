"""Paired comparisons, never used to trade."""

import numpy as np
import pandas as pd

from v8.panel import read
from v14 import OUT
from v14.model import MODELS, PARTS, PATHS
from v14.replay import SCENARIOS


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


def selections(p, intents):
    x = intents.copy()
    i = p.dates.get_indexer(x.signal)
    j = pd.Index(p.names).get_indexer(x.ticker)
    if (i < 0).any() or (j < 0).any():
        raise ValueError("unknown selection")
    usable = i + 22 < len(p.dates)
    edge = np.full(len(x), np.nan)
    day = i[usable] + 1
    asset = j[usable]
    edge[usable] = 100 * (
        p.c[day + 21, asset].astype(float) / p.c[day, asset]
        - p.c[day + 21, p.spy].astype(float) / p.c[day, p.spy]
    )
    x["excess_21d"] = edge
    x["fill_pct"] = 100 * (x.filled + x.retried) / x.requested
    return x


def execution_gap(grid):
    p = read("continuous")
    rows = []
    for y, (_, m) in grid.items():
        for k in PATHS:
            gross = m.loc[k + "_gross", "cagr"]
            normal = m.loc[k + "_2x", "cagr"]
            for scenario in SCENARIOS:
                name = k + "_" + scenario
                intents = pd.read_csv(
                    OUT / f"intents-{y}-{name}.csv", parse_dates=["signal"]
                )
                x = selections(p, intents)
                x.to_csv(OUT / f"selection-{y}-{name}.csv", index=False)
                cagr = m.loc[name, "cagr"]
                stats = {
                    "frictionless": gross,
                    "implementation_gap": cagr - gross,
                    "priced": x.excess_21d.count(),
                    "picked_21d": x.excess_21d.mean(),
                    "filled_21d": x.loc[x.fill_pct > 0, "excess_21d"].mean(),
                    "missed_21d": x.loc[x.fill_pct == 0, "excess_21d"].mean(),
                }
                for key, value in stats.items():
                    m.loc[name, key] = value
                rows.append(
                    dict(
                        start=y,
                        model=name,
                        **stats,
                        net=cagr,
                        normal_cost_and_changes=normal - gross,
                        scenario_change=cagr - normal,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "execution.csv", index=False)
