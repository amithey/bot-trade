"""Check individual fills and cash flows before aggregating the offline grid."""

import json

import numpy as np
import pandas as pd

from v8.extension.settlement import Ledger
from v8.panel import read
from v8.research import stats
from v8.rotation.report import gate
from v9.flexible.validation import stability
from v101.validation import criteria
from v112 import OUT
from v112.model import BASE, DATA, DYNAMIC, GUARD, MODELS, WEIGHT
from v112.replay import PREV, SCENARIOS, YEARS, load_signals, snapshot, terms


def verify(y, terms):
    prior = pd.read_csv(PREV / f"equity-{y}.csv", index_col=0, parse_dates=True)
    e = prior[["SPY"]].copy()
    curves = {"SPY": e.SPY}
    metrics = {"SPY": stats(e.SPY, e.SPY)}
    actions = []
    audit = []
    panel = read("continuous")
    symbols = pd.Index(panel.names)
    signals = load_signals()
    ix = panel.dates.get_indexer(e.index)
    assert (ix >= 0).all()
    np.testing.assert_allclose(
        e.SPY,
        10000 * panel.c[ix, panel.spy].astype(float) / panel.c[ix[0], panel.spy],
        rtol=1e-10,
    )
    power = 365.25 / (e.index[-1] - e.index[0]).days

    def annual(curve):
        return 100 * ((curve.iloc[-1] / 10000) ** power - 1)

    for model, flags in MODELS.items():
        signal = signals[flags & DATA]
        for scenario, (cost, delay, stress) in SCENARIOS.items():
            name = f"{model}_{scenario}"
            record = json.loads(
                (OUT / f"run-{y}-{name}.json").read_text(encoding="utf8")
            )
            a = pd.Series(record["metrics"])
            events = pd.DataFrame(
                record["events"],
                columns=["ticker", "date", "mark", "price", "method", "source"],
            )
            actions.extend({"model": name, **row} for row in record["events"])
            if a.unpriced != 0:
                raise ValueError(
                    f"missing settlement {name} {events[events.method == 'fallback']}"
                )
            if (
                len(record["audit"]) != a.reviews
                or sum(row[2] == 5 for row in record["audit"]) != a.concentrated
                or sum(row[4] for row in record["audit"]) != a.resized
            ):
                raise ValueError("review totals")
            for day, leaders, slots, count, changed in record["audit"]:
                ix_day = panel.dates.get_loc(day)
                small = (
                    flags & DYNAMIC
                    and signal.rising[ix_day]
                    and not signal.reference[ix_day]
                    and leaders >= 5
                )
                if (
                    slots != (5 if small else 8)
                    or count > slots
                    or changed > count
                    or (changed and not flags & WEIGHT)
                ):
                    raise ValueError("invalid review")
                audit.append([name, day, leaders, slots, count, changed])
            d = pd.read_parquet(OUT / f"daily-{y}-{name}.parquet")
            t = pd.read_csv(OUT / f"trades-{y}-{name}.csv", parse_dates=["date"])
            pd.testing.assert_index_equal(e.index, d.index, check_names=False)
            if (
                d.cash.min() < -1e-5
                or not np.isfinite(d.to_numpy(dtype=float)).all()
                or d.equity.min() <= 0
            ):
                raise ValueError("invalid book")
            np.testing.assert_array_equal(d.stage, signal.reference[ix])
            new = t[t.reason == "leaders"]
            i = panel.dates.get_indexer(pd.to_datetime(new.signal))
            j = symbols.get_indexer(new.ticker)
            if (i < 0).any() or (j < 0).any():
                raise ValueError("unknown signal")
            q = signal.quality[i, j]
            np.testing.assert_allclose(q, new.quality, atol=1e-5)
            np.testing.assert_allclose(signal.rank[i, j], new.score, atol=1e-5)
            if (
                len(i) != a.entries
                or np.isfinite(q).sum() != a.reports
                or (q < 50).any()
                or not (panel.rs[i, j] >= 70).all()
                or not (signal.rank[i, j] >= 70).all()
            ):
                raise ValueError("entry filter")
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
            active = d.hit.rolling(5, min_periods=1).max().astype(bool)
            np.testing.assert_array_equal(active, d.guard)
            trims = t[t.reason == "correlation trim"]
            if (
                (active.any() and not flags & GUARD)
                or a.trims != len(trims)
                or active.sum() != a.guard_days
                or (active & ~active.shift(fill_value=False)).sum() != a.episodes
            ):
                raise ValueError("guard totals")
            if active.loc[pd.to_datetime(stock.signal)].any():
                raise ValueError("entry during guard")
            if len(trims):
                signals_at = e.index[e.index.get_indexer(trims.date) - delay]
                np.testing.assert_array_equal(
                    signals_at.to_numpy(), pd.to_datetime(trims.signal).to_numpy()
                )
                if (
                    not active.loc[signals_at].all()
                    or (trims.action != "SELL").any()
                    or (trims.ticker == "SPY").any()
                ):
                    raise ValueError("invalid trim")
            signed = t.qty.where(t.action == "BUY", -t.qty)
            stock_fills = t.ticker != "SPY"
            changes = (
                signed[stock_fills]
                .groupby([t.date, t.ticker])
                .sum()
                .unstack(fill_value=0)
            )
            positions = changes.reindex(e.index, fill_value=0).cumsum()
            np.testing.assert_array_equal((positions > 1e-9).sum(axis=1), d.positions)
            if len(trims):
                units = positions.to_numpy()[
                    positions.index.get_indexer(signals_at),
                    positions.columns.get_indexer(trims.ticker),
                ]
                np.testing.assert_allclose(units / 3, trims.qty, atol=1e-8)
            flow = (-signed * t.fill - t.fee).groupby(t.date).sum()
            np.testing.assert_allclose(
                d.cash,
                10000 + flow.reindex(d.index, fill_value=0).cumsum(),
                atol=1e-5,
                rtol=0,
            )
            np.testing.assert_allclose(t.fee, t.qty * t.fill * 0.001 * cost, atol=1e-9)
            mark = t.fill / (1 + np.sign(signed) * cost * 0.0005)
            closed = t.reason == "missing settlement"
            direct = ~closed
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
            np.testing.assert_allclose(d.spy + d.stocks + d.cash, d.equity)
            np.testing.assert_allclose(
                [
                    d.equity.iloc[0],
                    annual(d.equity),
                    100 * (d.equity / d.equity.cummax() - 1).min(),
                ],
                [10000, a.cagr, a.drawdown],
                atol=1e-5,
            )
            alt = (1 - d.cash / d.equity).shift().fillna(0) * e.SPY.pct_change().fillna(
                0
            )
            np.testing.assert_allclose(10000 * (1 + alt).cumprod(), d.gross)
            alt -= friction / d.equity.shift().fillna(10000)
            np.testing.assert_allclose(10000 * (1 + alt).cumprod(), d.matched)
            if model == BASE:
                np.testing.assert_allclose(
                    d.equity, prior["rotate_focus_" + scenario], rtol=1e-10
                )
            curves[name] = d.equity
            metrics[name] = {
                **a.to_dict(),
                "matched": annual(d.matched),
                "gross": annual(d.gross),
                "coverage": 100 * a.reports / max(1, a.entries),
            }
    e = pd.DataFrame(curves)
    m = pd.DataFrame(metrics).T
    m["final"] = e.iloc[-1]
    m["cagr"] = 100 * ((e.iloc[-1] / 10000) ** power - 1)
    m["drawdown"] = 100 * (e / e.cummax() - 1).min()
    m["edge"] = m.cagr - m.at["SPY", "cagr"]
    m["passed"] = (m.edge >= 1) & (m.drawdown > -40)
    m["selection"] = m.cagr - m.matched
    m["exposure_pp"] = m.gross - m.at["SPY", "cagr"]
    m["costs_pp"] = m.matched - m.gross
    for k in e:
        if gate(e[k], e.SPY) != m.at[k, "passed"]:
            raise ValueError("unrounded gate")
    e.to_csv(OUT / f"equity-{y}.csv", index_label="date")
    m.to_csv(OUT / f"metrics-{y}.csv", index_label="model")
    pd.DataFrame(actions).to_csv(OUT / f"actions-{y}.csv", index=False)
    pd.DataFrame(
        audit, columns=["model", "date", "leaders", "slots", "targets", "resized"]
    ).to_csv(OUT / f"reviews-{y}.csv", index=False)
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
    signals = load_signals()
    known = np.isfinite(signals[0].quality)
    np.testing.assert_array_equal(
        signals[0].quality[known], signals[DATA].quality[known]
    )
    grid = {y: verify(y, terms()) for y in YEARS}
    check = criteria(joint(grid))
    check["requested"] = check.strict
    check.to_csv(OUT / "criteria.csv")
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
