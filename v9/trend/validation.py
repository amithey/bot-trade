"""Independently check the ledger, thresholds, and fixed five-year paths."""

import numpy as np
import pandas as pd

from v8.rotation.report import gate
from v9.flexible.validation import stability
from v9.trend import OUT
from v9.trend.model import CONFIRM, MODELS, TREND
from v9.trend.replay import PANES, PREV, SCENARIOS, snapshot


def verify(y):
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
    stages = {}
    for model in MODELS:
        for scenario, (cost, delay, _) in SCENARIOS.items():
            name = model + "_" + scenario
            a = m.loc[name]
            if y != "dec" and gate(e[name], e.SPY) != a.passed:
                raise ValueError("gate mismatch")
            d = pd.read_parquet(OUT / f"daily-{y}-{name}.parquet")
            t = pd.read_csv(OUT / f"trades-{y}-{name}.csv", parse_dates=["date"])
            pd.testing.assert_index_equal(e.index, d.index, check_names=False)
            flag = MODELS[model]
            ref = stages.setdefault(flag & CONFIRM, d.stage)
            np.testing.assert_array_equal(d.stage, ref)
            if (
                not (d.stage - stages[0]).isin([0, 1]).all()
                or not flag & TREND
                and a.cash_fills
            ):
                raise ValueError("invalid recovery or investment")
            if not flag & CONFIRM:
                base_relief = a.relief_days
            elif (d.stage - stages[0]).sum() != base_relief - a.relief_days:
                raise ValueError("mismatched relief count")
            if t.date.min() < e.index[delay] or len(t) != a.orders:
                raise ValueError("invalid timing or transaction count")
            buys = t[t.action == "BUY"]
            np.testing.assert_array_equal(
                pd.to_datetime(buys.signal).to_numpy(),
                e.index[e.index.get_indexer(buys.date) - delay].to_numpy(),
            )
            stock = buys[buys.ticker != "SPY"]
            reserve = buys[buys.reason == "sustained market"]
            if len(reserve) != a.cash_fills or (
                len(reserve) and d.stage.loc[pd.to_datetime(reserve.signal)].gt(0).any()
            ):
                raise ValueError("cash investment during protection")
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
            np.testing.assert_allclose(d.spy + d.stocks + d.cash, e[name])
            alt = (1 - d.cash / d.equity).shift().fillna(0) * e.SPY.pct_change().fillna(
                0
            ) - friction / d.equity.shift().fillna(10000)
            np.testing.assert_allclose(10000 * (1 + alt).cumprod(), d.matched)
            np.testing.assert_allclose(
                100 * ((d.matched.iloc[-1] / 10000) ** power - 1), a.matched, atol=1e-5
            )
            if model == "base":
                np.testing.assert_allclose(
                    e[name], prior["band_recover_" + scenario], rtol=1e-10
                )

    print(y, "verified", len(e), "sessions", flush=True)
    return e, m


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


def criteria(table):
    regular = table[table.scenario == "2x"].set_index("model")
    late = table[table.scenario == "late"].set_index("model")
    out = regular.drop(columns=["scenario"]).join(
        late.drop(columns=["scenario"]).add_prefix("late_"), validate="one_to_one"
    )
    for y in [2000, 2015]:
        out[f"safe_{y}"] = (out[f"dd_{y}"] > -40) & (out[f"late_dd_{y}"] > -40)
        out[f"gate_{y}"] = out[f"pass_{y}"] & out[f"safe_{y}"]
    out["requested"] = out.gate_2000 & out.gate_2015
    out["strict"] = out.requested & out.late_pass_both
    return out


def verify_factors(grid):
    for year in (2000, 2015):
        e = grid[year][0]
        paths = pd.read_csv(
            OUT / f"factor-equity-{year}.csv", index_col=0, parse_dates=True
        )
        m = pd.read_csv(OUT / f"factors-{year}.csv").set_index("factors")
        pd.testing.assert_index_equal(e.index, paths.index, check_names=False)
        if len(m) != 8 or sorted(m["mask"]) != list(range(8)):
            raise ValueError("incomplete factor test")
        np.testing.assert_allclose(paths.base, e.base_2x)
        np.testing.assert_allclose(paths.income_strength_flow, e.growth_2x)
        np.testing.assert_allclose(paths.SPY, e.SPY)
        v = paths[m.index]
        power = 365.25 / (e.index[-1] - e.index[0]).days
        np.testing.assert_allclose(
            100 * ((v.iloc[-1] / 10000) ** power - 1), m.cagr, atol=1e-5
        )
        np.testing.assert_allclose(
            100 * (v / v.cummax() - 1).min(), m.drawdown, atol=1e-5
        )


def validate():
    if snapshot() != (OUT / "inputs.txt").read_text(encoding="utf8"):
        raise ValueError("inputs changed since replay")
    grid = {y: verify(y) for starts in PANES.values() for y in starts}
    verify_factors(grid)
    criteria(joint(grid)).to_csv(OUT / "criteria.csv")
    joint(grid).to_csv(OUT / "joint.csv", index=False)
    blocks = evaluate(grid[2000][0])
    blocks.to_csv(OUT / "five-year.csv", index=False)
    stable = stability(blocks)
    stable.to_csv(OUT / "stability.csv")
    combined = pd.concat({k: v[1] for k, v in grid.items()}, names=["start", "model"])
    combined.to_csv(OUT / "all-results.csv")
    return grid, stable


if __name__ == "__main__":
    validate()
