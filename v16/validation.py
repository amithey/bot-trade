"""Check individual fills and cash flows before aggregating the offline grid."""

import json
from copy import copy

import numpy as np
import pandas as pd

from v8.extension.settlement import Ledger
from v8.panel import read
from v8.research import stats
from v8.rotation.report import gate
from v9.flexible.validation import stability
from v12.model import weight_lookup
from v16 import OUT
from v16.model import BASE, BUDGET, GUARD, PATHS, PLAN, WALK
from v16.replay import (
    CONTROL,
    DATA,
    PREV,
    SCENARIOS,
    YEARS,
    load_signals,
    snapshot,
    terms,
)
from v16.walk import select, settings
from v101.validation import criteria
from v123.model import RETRY
from v123.validation import validate_orders


def check_events(y, name, p, d, t, a, intents):
    events = pd.read_csv(OUT / f"events-{y}-{name}.csv", parse_dates=["signal"])
    guard = pd.read_csv(OUT / f"guard-{y}-{name}.csv", parse_dates=["signal"])
    assert (
        guard.reason.eq("guard").sum() == a.guarded
        and guard.reason.eq("budget").sum() == a.ringfenced
    )
    assert (
        (d.config.loc[guard.loc[guard.reason == "guard", "signal"]] & GUARD) > 0
    ).all()
    assert guard.loc[guard.reason == "budget", "reserved"].gt(0).all()
    s = p.dates.get_indexer(intents.signal)
    j = pd.Index(p.names).get_indexer(intents.ticker)
    np.testing.assert_array_equal(intents.plan_day, s)
    np.testing.assert_array_equal(intents.policy, d.config.loc[intents.signal])
    np.testing.assert_allclose(intents.anchor, p.c[s, j])
    np.testing.assert_allclose(intents.budget, intents.anchor * intents.requested / 0.6)
    openings = t[t.reason.isin(["leaders", "retry entry"])][
        ["ticker", "opened", "origin", "date"]
    ].copy()
    openings["origin"] = openings.origin.astype(int)
    plans = openings.merge(
        intents[["origin", "policy", "budget", "anchor", "plan_day"]],
        on="origin",
        validate="one_to_one",
    )
    if len(events):
        times = p.dates.get_indexer(events.signal)
        assets = pd.Index(p.names).get_indexer(events.ticker)
        np.testing.assert_allclose(events.price, p.c[times, assets], rtol=1e-6)
        assert d.stage.loc[events.signal].eq(0).all()
        assert events.qty.gt(0).all()
        assert (
            events.price
            >= events.initial * np.where(events.reason == "stage add", 1.02, 1.1) - 1e-6
        ).all()
    for kind, count in [("stage add", a.staged), ("winner add", a.winners)]:
        adds = t[t.reason == kind].copy()
        assert len(adds) == count
        if not len(adds):
            continue
        adds["signal"] = pd.to_datetime(adds.signal)
        assert adds.action.eq("BUY").all()
        assert adds.groupby(["ticker", "opened"]).size().max() <= 2
        placed = adds.merge(
            events[events.reason == kind],
            on=["signal", "ticker"],
            validate="one_to_one",
        ).merge(plans, on=["ticker", "opened"], validate="many_to_one")
        assert len(placed) == count
        np.testing.assert_allclose(placed.qty_y, placed.requested_qty)
        anchored = (placed.policy & PLAN) > 0
        np.testing.assert_allclose(
            placed.initial[anchored], placed.anchor[anchored], rtol=1e-6
        )
        if kind == "stage add":
            start = np.where(
                anchored,
                placed.plan_day,
                p.dates.get_indexer(pd.to_datetime(placed.opened)),
            )
            age = p.dates.get_indexer(placed.signal) - start
            assert ((age >= 5) & (age <= 21)).all()
            limited = placed[(placed.policy & BUDGET) > 0]
            # The event CSV prints float32 quotes with fewer decimals. Use
            # the original panel quote to check the actual sizing limit.
            price = p.c[
                p.dates.get_indexer(limited.signal),
                pd.Index(p.names).get_indexer(limited.ticker),
            ].astype(float)
            assert (limited.requested_qty * price <= 0.2 * limited.budget + 1e-8).all()
        else:
            dates = placed.signal
            enabled = (d.config.loc[dates] & GUARD).to_numpy() > 0
            equity = d.equity
            assert (
                equity.loc[dates[enabled]] > 0.9 * equity.cummax().loc[dates[enabled]]
            ).all()
            assert (p.vol[p.dates.get_indexer(dates[enabled]), p.spy] <= 0.015).all()


def walk_check(grid):
    schedule = pd.read_csv(
        OUT / "schedule.csv", parse_dates=["first_train", "last_train"]
    )
    assert (schedule.last_train.dt.year < schedule.year).all()
    pd.testing.assert_frame_equal(
        schedule, select(grid[2000][0]), rtol=1e-10, atol=1e-10
    )
    summaries = []
    yearly = []
    for start, (e, _) in grid.items():
        for s in SCENARIOS:
            key = WALK + "_" + s
            first = max(2005, start)
            offset = max(0, e.index.searchsorted(pd.Timestamp(first, 1, 1)) - 1)
            path = e.iloc[offset:][[key, "SPY"]]
            growth = 100 * (
                (path.iloc[-1] / path.iloc[0])
                ** (365.25 / (path.index[-1] - path.index[0]).days)
                - 1
            )
            dd = 100 * (1 - path[key] / path[key].cummax()).max()
            summaries.append(
                [
                    first,
                    s,
                    growth[key],
                    growth.SPY,
                    growth[key] - growth.SPY,
                    dd,
                    growth[key] - growth.SPY >= 1 and dd < 40,
                ]
            )
            for row in schedule[schedule.year >= first].itertuples():
                a = max(0, e.index.searchsorted(pd.Timestamp(row.year, 1, 1)) - 1)
                b = e.index.searchsorted(pd.Timestamp(row.year + 1, 1, 1))
                curve = e.iloc[a:b][[key, "SPY"]]
                net = 100 * (curve.iloc[-1] / curve.iloc[0] - 1)
                yearly.append(
                    [
                        start,
                        s,
                        row.year,
                        row.model,
                        net[key],
                        net.SPY,
                        net[key] - net.SPY,
                        100 * (1 - curve[key] / curve[key].cummax()).max(),
                    ]
                )
    pd.DataFrame(
        summaries, columns=["first", "scenario", "cagr", "spy", "edge", "dd", "passed"]
    ).to_csv(OUT / "walk-summary.csv", index=False)
    pd.DataFrame(
        yearly,
        columns=["start", "scenario", "year", "model", "net", "spy", "edge", "dd"],
    ).to_csv(OUT / "walk.csv", index=False)


def verify(y, terms):
    prior = pd.read_csv(PREV / f"equity-{y}.csv", index_col=0, parse_dates=True)
    e = prior[["SPY"]].copy()
    curves = {"SPY": e.SPY}
    metrics = {"SPY": stats(e.SPY, e.SPY)}
    actions = []
    audit = []
    panel = read("continuous")
    symbols = pd.Index(panel.names)
    signal = load_signals()
    weights = weight_lookup(panel)
    control = pd.read_csv(CONTROL / f"equity-{y}.csv", index_col=0, parse_dates=True)
    pd.testing.assert_index_equal(e.index, control.index, check_names=False)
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

    rank = signal.rank + np.load(DATA / "breakout.npy", mmap_mode="r")
    for model in PATHS:
        flags = settings(model, panel.dates)
        used = np.full(len(e), flags) if model != WALK else flags[ix]

        for scenario, (cost, delay, sell, stress) in SCENARIOS.items():
            name = f"{model}_{scenario}"
            record = json.loads(
                (OUT / f"run-{y}-{name}.json").read_text(encoding="utf8")
            )
            a = pd.Series(record["metrics"])
            if (
                len(record["expired"]) != a.expired
                or sum(
                    cash <= 1.01 and quoted and not paused
                    for _, _, cash, quoted, paused in record["expired"]
                )
                != a["empty"]
            ):
                raise ValueError("unfilled order count")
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
                or sum(row[2] for row in record["audit"]) != a.kept
                or sum(row[3] for row in record["audit"]) != a.raised
            ):
                raise ValueError("review totals")
            for day, count, kept, raised, initial, core in record["audit"]:
                if (
                    count > 8
                    or kept > count
                    or raised > count
                    or kept
                    or not 0.5 <= core <= initial
                    or (bool(raised) != (initial > core))
                    or (pd.Timestamp(day).month - 1) % 3
                ):
                    raise ValueError("review schedule or budget")
                audit.append([name, day, count, kept, raised, initial, core])
            d = pd.read_parquet(OUT / f"daily-{y}-{name}.parquet")
            t = pd.read_csv(OUT / f"trades-{y}-{name}.csv", parse_dates=["date"])
            placed = t[t.reason != "missing settlement"]
            if (
                placed.qty > placed.requested_qty + 1e-8
            ).any() or placed.signal.isna().any():
                raise ValueError("invalid order size or missing date")
            pd.testing.assert_index_equal(e.index, d.index, check_names=False)
            if (
                d.cash.min() < -1e-5
                or not np.isfinite(d.to_numpy(dtype=float)).all()
                or d.equity.min() <= 0
            ):
                raise ValueError("invalid book")
            np.testing.assert_array_equal(d.reference, signal.reference[ix])
            np.testing.assert_array_equal(d.stage, d.reference)
            if (d.stage[signal.severe[ix]] != 3).any() or d.stage.gt(
                0
            ).sum() != a.defensive:
                raise ValueError("crash or duration mismatch")
            new = t[t.reason.isin(["leaders", "retry entry"])]
            intents = pd.read_csv(
                OUT / f"intents-{y}-{name}.csv", parse_dates=["signal", "retry_signal"]
            )
            swaps = pd.read_csv(OUT / f"swaps-{y}-{name}.csv")
            if (
                len(swaps) != a.swaps
                or swaps.outcome.eq("retain").sum() != a.retained
                or a.scaled != len(intents)
                or a.buffered
                or a.deferred
            ):
                raise ValueError("invalid switches")
            np.testing.assert_array_equal(used, d.config)
            active = copy(signal)
            active.rank = rank
            validate_orders(intents, t, panel, active, delay, RETRY, a)
            check_events(y, name, panel, d, t, a, intents)
            i = panel.dates.get_indexer(pd.to_datetime(new.signal))
            j = symbols.get_indexer(new.ticker)
            if (i < 0).any() or (j < 0).any():
                raise ValueError("unknown signal")
            q = signal.quality[i, j]
            np.testing.assert_allclose(q, new.quality, atol=1e-5)
            np.testing.assert_allclose(rank[i, j], new.score, atol=1e-5)
            if (
                len(i) != a.entries
                or np.isfinite(q).sum() != a.reports
                or (q < 50).any()
                or not (panel.rs[i, j] >= 70).all()
                or not (rank[i, j] >= 70).all()
            ):
                raise ValueError("entry filter")
            if t.date.min() < e.index[min(delay, sell)] or len(t) != a.orders:
                raise ValueError("invalid timing or transaction count")
            buys = t[t.action == "BUY"]
            np.testing.assert_array_equal(
                pd.to_datetime(buys.signal).to_numpy(),
                e.index[e.index.get_indexer(buys.date) - delay].to_numpy(),
            )
            stock = buys[(buys.ticker != "SPY") & (buys.group != "Treasury")]
            if len(stock) and d.stage.loc[pd.to_datetime(stock.signal)].gt(0).any():
                raise ValueError("stock bought on defensive signal")
            refills = t[t.reason == "continuous core"]
            at = panel.dates.get_indexer(pd.to_datetime(refills.signal))
            if (
                len(refills) != a.refills
                or not (refills.ticker == "SPY").all()
                or not (refills.action == "BUY").all()
                or not (
                    (panel.c[at, panel.spy] > panel.ma[at, panel.spy])
                    & (panel.ma50[at, panel.spy] > panel.ma[at, panel.spy])
                ).all()
                or d.stage.loc[pd.to_datetime(refills.signal)].gt(0).any()
            ):
                raise ValueError("continuous core rules")
            if d.positions.max() > 8 or (scenario != "sell" and a.blocked):
                raise ValueError("invalid count or skipped order")
            sold = t[(t.action == "SELL") & (t.reason != "missing settlement")]
            np.testing.assert_array_equal(
                pd.to_datetime(sold.signal).to_numpy(),
                e.index[e.index.get_indexer(sold.date) - sell].to_numpy(),
            )
            est = np.array([weights(day)[symbol] for day, symbol in zip(i, j)])
            np.testing.assert_allclose(est, new.estimated_index, atol=1e-10)
            direct = (
                new.qty.to_numpy()
                * panel.c[i + delay, j]
                / d.equity.loc[new.date].to_numpy()
            )
            np.testing.assert_allclose(direct, new.direct, atol=1e-9)
            excess = direct - est * (1 - (d.spy / d.equity).loc[new.date].to_numpy())
            np.testing.assert_allclose(excess, new.active, atol=1e-9)
            leaders = (new.score.to_numpy() >= 80) & (panel.rs[i, j] >= 80)
            if (
                leaders.sum() != a.leaders
                or (leaders & (excess > 0)).sum() != a.overweight
            ):
                raise ValueError("weight audit")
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
                    d.equity, control["scale_win_" + scenario], rtol=1e-10
                )
            curves[name] = d.equity
            metrics[name] = {
                **a.to_dict(),
                "partial_entries": int((new.qty < new.requested_qty - 1e-6).sum()),
                "mean_fill_pct": 100 * (new.qty / new.requested_qty).mean(),
                "mean_entry_pct": 100 * new.direct.mean(),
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
        audit,
        columns=[
            "model",
            "date",
            "targets",
            "kept",
            "raised",
            "initial_core",
            "final_core",
        ],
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
        for model in PATHS:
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
    for model in PATHS:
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
    f = pd.read_csv(OUT / "forecast.csv", parse_dates=["latest_label"])
    assert (f.latest_label.isna() | (f.latest_label.dt.year < f.year)).all()
    assert f.loc[f.expected_excess.notna(), "months"].ge(24).all()
    grid = {y: verify(y, terms()) for y in YEARS}
    from v16.analysis import execution_gap

    walk_check(grid)
    execution_gap(grid)
    check = criteria(joint(grid))
    check["requested"] = check.strict
    check["all_clocks"] = check.strict.copy()
    clocks = []
    for year, (_, m) in grid.items():
        for model in PATHS:
            a, b, c, d = [m.loc[model + "_" + s] for s in ("2x", "buy", "sell", "late")]
            if not (b.passed and c.passed):
                check.loc[model, "all_clocks"] = False
            clocks.append(
                [
                    year,
                    model,
                    a.cagr,
                    b.cagr,
                    c.cagr,
                    d.cagr,
                    b.cagr - a.cagr,
                    c.cagr - a.cagr,
                    d.cagr - b.cagr - c.cagr + a.cagr,
                    d.cagr - a.cagr,
                    c.blocked,
                    c.entries,
                    c.expired,
                    c["empty"],
                ]
            )
    pd.DataFrame(
        clocks,
        columns=[
            "start",
            "model",
            "regular",
            "buy",
            "sell",
            "late",
            "buy_change",
            "sell_change",
            "interaction",
            "both_change",
            "blocked_sell",
            "filled_sell_clock",
            "unfilled_sell_clock",
            "cash_depleted_sell_clock",
        ],
    ).to_csv(OUT / "timing.csv", index=False)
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
