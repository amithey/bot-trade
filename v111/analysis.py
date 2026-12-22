"""Paired comparisons and point-in-time coverage checks, never used to trade."""

from dataclasses import replace

import numpy as np
import pandas as pd

from v8.panel import read
from v111 import OUT
from v111.model import BASE, MODELS, PARTS, Spec
from v111.replay import SCENARIOS, YEARS, load_signals


def contrasts():
    for k, v in MODELS.items():
        for i, part in enumerate(PARTS):
            if not (v.flags & (1 << i)):
                yield part, k, replace(v, flags=v.flags | (1 << i)).name
    for f in range(8):
        for n in (5, 12):
            base = Spec(8, 8, f).name
            fixed = Spec(n, 8, f).name
            sized = Spec(n, n, f).name
            yield f"count{n}", base, fixed
            yield f"weight{n}", fixed, sized
            yield f"total{n}", base, sized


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


def coverage():
    panel = read("continuous")
    symbols = pd.Index(panel.names)
    signals = load_signals()
    rows = []
    for year in YEARS:
        for scenario in SCENARIOS:
            t = pd.read_csv(OUT / f"trades-{year}-{BASE}_{scenario}.csv")
            new = t[t.reason == "leaders"].copy()
            i = panel.dates.get_indexer(pd.to_datetime(new.signal))
            j = symbols.get_indexer(new.ticker)
            q, extra = (signals[k].quality[i, j] for k in (0, 1))
            np.testing.assert_allclose(q, new.quality, atol=1e-5)
            if (np.isfinite(q) & ~np.isfinite(extra)).any():
                raise ValueError("coverage lost")
            rows.append(
                [
                    year,
                    scenario,
                    len(i),
                    np.isfinite(q).sum(),
                    np.isfinite(extra).sum(),
                    (extra < 50).sum(),
                ]
            )
    result = pd.DataFrame(
        rows,
        columns=[
            "year",
            "scenario",
            "same_entries",
            "prior",
            "expanded",
            "below_screen",
        ],
    )
    result.to_csv(OUT / "coverage.csv", index=False)
    return result
