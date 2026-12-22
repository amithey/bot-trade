"""Independently check the ledger, thresholds, and fixed five-year paths."""

import numpy as np
import pandas as pd

from v8.extension.settlement import Ledger
from v8.panel import read
from v8.rotation.report import gate
from v9.flexible.validation import stability
from v10.early import early
from v10.reconcile import additions
from v11 import OUT
from v11.model import BONDS, CORE, MODELS, QUOTES
from v11.replay import PANES, PREV, SCENARIOS, settlements, snapshot
from v101.validation import criteria


def verify(y, terms):
    e = pd.read_csv(OUT / f"equity-{y}.csv", index_col=0, parse_dates=True)
    m = pd.read_csv(OUT / f"metrics-{y}.csv", index_col=0)
    if (
        not e.index.is_unique
        or not e.index.is_monotonic_increasing
        or not np.isfinite(e.values).all()
        or e.min().min() <= 0
        or m.unpriced.sum() != 0
    ):
        raise ValueError("invalid path or unresolved settlement")
    years = (e.index[-1] - e.index[0]).days / 365.25
    np.testing.assert_allclose(e.iloc[0], 10000)
    np.testing.assert_allclose(e.iloc[-1], m.final)
    np.testing.assert_allclose(100 * (e / e.cummax() - 1).min(), m.drawdown, atol=1e-5)
    power = 1 if y == "dec" else 1 / years
    target = "net" if y == "dec" else "cagr"
    np.testing.assert_allclose(
        100 * ((e.iloc[-1] / 10000) ** power - 1), m[target], atol=1e-5
    )
    prior = pd.read_csv(PREV / f"equity-{y}.csv", index_col=0, parse_dates=True)
    pd.testing.assert_index_equal(e.index, prior.index, check_names=False)
    np.testing.assert_allclose(e.SPY, prior.SPY, rtol=1e-10)
    if list(e.columns) != ["SPY"] + [f"{k}_{s}" for k in MODELS for s in SCENARIOS]:
        raise ValueError("incomplete grid")
    prices = pd.read_parquet(QUOTES).SHY.reindex(e.index)
    panel = read(next(k for k, starts in PANES.items() if y in starts))
    symbols = pd.Index(panel.names)
    if y == "dec":
        prices = prices * float("nan")
    stages = {}
    actions = pd.read_csv(OUT / f"actions-{y}.csv")
    if not set(actions.model) <= set(e.columns) - {"SPY"}:
        raise ValueError("unknown settlement book")
    for model in MODELS:
        for scenario, (cost, delay, stress) in SCENARIOS.items():
            name = model + "_" + scenario
            a = m.loc[name]
            if y != "dec" and gate(e[name], e.SPY) != a.passed:
                raise ValueError("gate mismatch")
            d = pd.read_parquet(OUT / f"daily-{y}-{name}.parquet")
            t = pd.read_csv(OUT / f"trades-{y}-{name}.csv", parse_dates=["date"])
            pd.testing.assert_index_equal(e.index, d.index, check_names=False)
            flags = MODELS[model]
            expected = (
                d.reference.mask(d.reference == 1, 0) if flags & CORE else d.reference
            )
            np.testing.assert_array_equal(d.stage, expected)
            np.testing.assert_array_equal(
                d.reference, stages.setdefault("base", d.reference)
            )
            if (d.stage < d.reference).sum() != a.earlier or (
                d.stage > d.reference
            ).sum() != a.deeper:
                raise ValueError("stage counters")
            if t.date.min() < e.index[delay] or len(t) != a.orders:
                raise ValueError("invalid timing or transaction count")
            buys = t[t.action == "BUY"]
            np.testing.assert_array_equal(
                pd.to_datetime(buys.signal).to_numpy(),
                e.index[e.index.get_indexer(buys.date) - delay].to_numpy(),
            )
            stock = buys[(buys.ticker != "SPY") & (buys.group != "Treasury")]
            if len(stock) and d.stage.loc[pd.to_datetime(stock.signal)].gt(0).any():
                raise ValueError("stock bought on defensive signal")
            signed = t.qty.where(t.action == "BUY", -t.qty)
            flow = (-signed * t.fill - t.fee).groupby(t.date).sum()
            np.testing.assert_allclose(
                d.cash,
                10000 + flow.reindex(d.index, fill_value=0).cumsum(),
                atol=1e-5,
                rtol=0,
            )
            np.testing.assert_allclose(t.fee, t.qty * t.fill * 0.001 * cost, atol=1e-9)
            mark = t.fill / (1 + np.sign(signed) * cost * 0.0005)
            fund = t.group.eq("Treasury")
            if fund.sum() != a.bond_orders or (fund.any() and not flags & BONDS):
                raise ValueError("unexpected reserve orders")
            signals = pd.to_datetime(t.loc[fund, "signal"])
            np.testing.assert_array_equal(
                signals.to_numpy(),
                e.index[e.index.get_indexer(t.date[fund]) - delay].to_numpy(),
            )
            if (d.stage.loc[signals[t.action[fund] == "BUY"]] == 0).any():
                raise ValueError("reserve purchase outside defense")
            np.testing.assert_allclose(mark[fund], prices.loc[t.date[fund]])
            units = (
                signed[fund]
                .groupby(t.date[fund])
                .sum()
                .reindex(d.index, fill_value=0)
                .cumsum()
            )
            if (
                units.min() < -1e-8
                or (prices.isna() & units.abs().gt(1e-8)).any()
                or d.cash.min() < -1e-5
            ):
                raise ValueError("invalid reserve or cash balance")
            np.testing.assert_allclose(units * prices.fillna(0), d.treasury, atol=1e-6)
            np.testing.assert_allclose(
                units.shift().fillna(0) * prices.diff().fillna(0),
                d.bond_gain,
                atol=1e-6,
            )
            fees = (t.fee[fund] + t.slippage[fund]).sum()
            np.testing.assert_allclose(
                [fees, d.bond_gain.sum() - fees], [a.bond_cost, a.bond_pnl], atol=1e-6
            )
            events = actions[actions.model == name]
            closed = t.reason == "missing settlement"
            direct = ~closed & ~fund
            i = panel.dates.get_indexer(t.date[direct])
            j = symbols.get_indexer(t.ticker[direct])
            if (i < 0).any() or (j < 0).any():
                raise ValueError("unknown equity quote")
            np.testing.assert_allclose(mark[direct], panel.c[i, j])
            np.testing.assert_array_equal(t.ticker[closed], events.ticker)
            np.testing.assert_array_equal(t.date[closed], pd.to_datetime(events.date))
            np.testing.assert_allclose(mark[closed], events.price.astype(float))
            ledger = Ledger(terms, haircut=0.05 if stress else 0)
            for event in events.itertuples():
                price = ledger(event.ticker, event.date, event.mark, float("nan"))
                if (
                    not np.isclose(price, event.price)
                    or ledger.rows[-1]["method"] != event.method
                ):
                    raise ValueError(f"unverified settlement {event.ticker}")
            np.testing.assert_allclose(
                t.slippage, t.qty * abs(mark - t.fill), atol=1e-8
            )
            friction = (
                (t.fee + t.slippage)
                .groupby(t.date)
                .sum()
                .reindex(d.index, fill_value=0)
            )
            np.testing.assert_allclose(d.costs, friction, atol=1e-8)
            np.testing.assert_allclose(friction.sum(), a.costs, atol=2e-5)
            np.testing.assert_allclose(d.equity, e[name])
            np.testing.assert_allclose(d.spy + d.stocks + d.cash + d.treasury, e[name])
            alt = (1 - (d.cash + d.treasury) / d.equity).shift().fillna(
                0
            ) * e.SPY.pct_change().fillna(0) - friction / d.equity.shift().fillna(10000)
            np.testing.assert_allclose(10000 * (1 + alt).cumprod(), d.without_bonds)
            alt += d.bond_gain / d.equity.shift().fillna(10000)
            np.testing.assert_allclose(10000 * (1 + alt).cumprod(), d.matched)
            np.testing.assert_allclose(
                100 * ((d.matched.iloc[-1] / 10000) ** power - 1), a.matched, atol=1e-5
            )
            if model == "base":
                np.testing.assert_allclose(
                    e[name], prior["crisis_" + scenario], rtol=1e-10
                )

    if y != "dec":
        # Keep the saved simulator metrics for audit, gate on the unrounded paths.
        m["cagr"] = 100 * ((e.iloc[-1] / 10000) ** power - 1)
        m["drawdown"] = 100 * (e / e.cummax() - 1).min()
        m["edge"] = m.cagr - m.loc["SPY", "cagr"]
        m["passed"] = (m.edge >= 1) & (m.drawdown > -40)
        m["selection"] = m.cagr - m.matched
    print(y, "verified", len(e), "sessions", flush=True)
    return e, m


def evaluate(e, scenario="2x"):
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
            key = model + "_" + scenario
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


def joint(grid):
    rows = []
    for model in MODELS:
        for scenario in SCENARIOS:
            key = f"{model}_{scenario}"
            a, b = [grid[y][1].loc[key] for y in (2000, 2015)]
            rows.append(
                [
                    model,
                    scenario,
                    a.cagr,
                    a.edge,
                    a.drawdown,
                    a.passed,
                    b.cagr,
                    b.edge,
                    b.drawdown,
                    b.passed,
                    bool(a.passed and b.passed),
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "model",
            "scenario",
            "annual_2000",
            "edge_2000",
            "dd_2000",
            "pass_2000",
            "annual_2015",
            "edge_2015",
            "dd_2015",
            "pass_2015",
            "pass_both",
        ],
    )


def validate():
    if snapshot() != (OUT / "inputs.txt").read_text(encoding="utf8"):
        raise ValueError("inputs changed since replay")
    terms = settlements() | additions() | early()
    grid = {y: verify(y, terms) for starts in PANES.values() for y in starts}
    criteria(joint(grid)).to_csv(OUT / "criteria.csv")
    joint(grid).to_csv(OUT / "joint.csv", index=False)
    blocks = pd.concat(
        {s: evaluate(grid[2000][0], s) for s in SCENARIOS}, names=["scenario", "row"]
    ).reset_index(level=0)
    blocks.to_csv(OUT / "five-year.csv", index=False)
    summary = pd.concat(
        {s: stability(blocks[blocks.scenario == s]) for s in SCENARIOS},
        names=["scenario", "model"],
    )
    summary.to_csv(OUT / "stability.csv")
    stable = summary.loc["2x"]
    combined = pd.concat({k: v[1] for k, v in grid.items()}, names=["start", "model"])
    combined.to_csv(OUT / "all-results.csv")
    return grid, stable


if __name__ == "__main__":
    validate()
