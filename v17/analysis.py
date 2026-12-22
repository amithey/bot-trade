"""Paired comparisons, never used to trade."""

import numpy as np
import pandas as pd

from v8.panel import read
from v17 import OUT
from v17.model import MODELS, PARTS, PATHS
from v17.replay import SCENARIOS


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


def repricing(p, t):
    """Reprice executed quantities one session later. Pure retrospective attribution."""
    x = t.copy()
    i = p.dates.get_indexer(pd.to_datetime(t.date))
    j = pd.Index(p.names).get_indexer(t.ticker)
    if (i < 0).any() or (j < 0).any():
        raise ValueError("unknown trade")
    later = p.c[np.minimum(i + 1, len(p.c) - 1), j].astype(float)
    valid = (
        (i + 1 < len(p.c))
        & np.isfinite(later)
        & (later > 0)
        & (t.reason != "missing settlement")
    )
    side = np.where(t.action == "BUY", 1.0, -1.0)
    alt = later * (1 + side * 0.001)
    x["repriced"] = valid
    x["new_fill"] = np.where(valid, alt, t.fill)
    x["cash_delta"] = -(side + 0.002) * t.qty * (x.new_fill - t.fill)
    return x


def delay_study(grid):
    drawdown_sources(grid)
    p = read("continuous")
    rows = []
    stops = []
    for year, (e, m) in grid.items():
        power = 365.25 / (e.index[-1] - e.index[0]).days
        for k in PATHS:
            regular = m.loc[k + "_2x"]
            late = m.loc[k + "_late"]
            t = pd.read_csv(OUT / f"trades-{year}-{k}_2x.csv", parse_dates=["date"])
            x = repricing(p, t)
            x.to_csv(OUT / f"reprice-{year}-{k}.csv", index=False)
            delta = x.cash_delta.sum()
            final = regular.final + delta
            if final <= 0:
                raise ValueError("invalid hypothetical value")
            hypothetical = 100 * ((final / 10000) ** power - 1)
            decisions = [
                pd.read_csv(OUT / f"intents-{year}-{k}_{clock}.csv")
                for clock in ("2x", "late")
            ]
            common = decisions[0].merge(
                decisions[1], on=["ticker", "signal"], validate="one_to_one"
            )
            rows.append(
                [
                    year,
                    k,
                    int(x.repriced.sum()),
                    int((~x.repriced).sum()),
                    delta,
                    regular.cagr,
                    hypothetical,
                    late.cagr,
                    hypothetical - regular.cagr,
                    late.cagr - hypothetical,
                    len(decisions[0]),
                    len(decisions[1]),
                    len(common),
                ]
            )
            for clock in ("2x", "late"):
                fills = (
                    t
                    if clock == "2x"
                    else pd.read_csv(
                        OUT / f"trades-{year}-{k}_late.csv", parse_dates=["date"]
                    )
                )
                z = fills[fills.reason == "trailing close"]
                i = p.dates.get_indexer(z.date)
                j = pd.Index(p.names).get_indexer(z.ticker)
                valid = i + 21 < len(p.dates)
                i, j = i[valid], j[valid]
                ret = p.c[i + 21, j].astype(float) / p.c[i, j] - 1
                spy = p.c[i + 21, p.spy].astype(float) / p.c[i, p.spy] - 1
                valid = np.isfinite(ret)
                stops.append(
                    [
                        year,
                        k,
                        clock,
                        len(z),
                        int(valid.sum()),
                        int((ret[valid] > 0).sum()),
                        int((ret[valid] > spy[valid]).sum()),
                        100 * np.mean(ret[valid] - spy[valid]),
                    ]
                )
    df = pd.DataFrame(
        rows,
        columns=[
            "start",
            "model",
            "repriced",
            "unchanged",
            "cash_delta",
            "regular",
            "hypothetical",
            "late",
            "price_pp",
            "path_pp",
            "regular_signals",
            "late_signals",
            "common",
        ],
    )
    np.testing.assert_allclose(
        df.price_pp + df.path_pp, df.late - df.regular, atol=1e-10
    )
    df.to_csv(OUT / "attribution.csv", index=False)
    pd.DataFrame(
        stops,
        columns=[
            "start",
            "model",
            "scenario",
            "exits",
            "priced",
            "up",
            "beat_spy",
            "mean_excess",
        ],
    ).to_csv(OUT / "exits.csv", index=False)


def drawdown_sources(grid):
    """Exact close-to-close attribution in percentage points of peak capital."""
    rows = []
    for year, (e, _) in grid.items():
        returns = e.SPY.pct_change()
        for model in PATHS:
            for clock in ("2x", "late", "sell", "buy"):
                name = model + "_" + clock
                d = pd.read_parquet(OUT / f"daily-{year}-{name}.parquet")
                trough = (d.equity / d.equity.cummax()).idxmin()
                peak = d.equity.loc[:trough].idxmax()
                mask = (d.index > peak) & (d.index <= trough)
                start = d.equity.at[peak]
                change = d.equity.at[trough] - start
                core = (d.spy.shift() * returns).loc[mask].sum()
                costs = d.costs.loc[mask].sum()
                income = d.interest.loc[mask].sum()
                stock_change = change - core + costs - income
                # Cross-check the residual from the stock balance and trades at mid.
                t = pd.read_csv(OUT / f"trades-{year}-{name}.csv", parse_dates=["date"])
                t = t[(t.date > peak) & (t.date <= trough) & (t.ticker != "SPY")]
                side = np.where(t.action == "BUY", 1.0, -1.0)
                flow = (side * t.qty * t.fill / (1 + 0.001 * side)).sum()
                np.testing.assert_allclose(
                    stock_change,
                    d.stocks.at[trough] - d.stocks.at[peak] - flow,
                    atol=1e-5,
                )
                rows.append(
                    [
                        year,
                        model,
                        clock,
                        peak,
                        trough,
                        int(mask.sum()),
                        *[
                            100 * z / start
                            for z in (core, stock_change, -costs, income, change)
                        ],
                    ]
                )
    pd.DataFrame(
        rows,
        columns=[
            "start",
            "model",
            "scenario",
            "peak",
            "trough",
            "sessions",
            "spy_pp",
            "stocks_pp",
            "costs_pp",
            "interest_pp",
            "total_pp",
        ],
    ).to_csv(OUT / "drawdowns.csv", index=False)
