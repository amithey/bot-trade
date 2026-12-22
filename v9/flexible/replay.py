"""V9.1 70/30 factorial and independent all-index control."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from v8 import ROOT
from v8.adaptive.model import levels
from v8.adaptive.replay import merger_estimates
from v8.dynamic.model import FULL, leaders, setup
from v8.engine import book
from v8.extension import OUT as ARCHIVE
from v8.extension.settlement import Ledger
from v8.leadership import OUT as PREV
from v8.leadership.model import IndexOnly
from v8.leadership.replay import early_terms
from v8.panel import read
from v8.patient import OUT as HISTORY
from v8.patient.model import Policy
from v8.research import stats
from v8.resilient.model import selection
from v8.resilient.replay import additional_terms, spread_interval
from v9.flexible import OUT
from v9.flexible.model import FLEX, PEERS, Flexible, advance, peer_score
from v9.model import bull, estimate

FLAGS = {
    "base": 0,
    "peers": 1,
    "flex": 2,
    "exposure": 4,
    "peers_flex": 3,
    "peers_exposure": 5,
    "flex_exposure": 6,
    "full": 7,
    "guard": 0,
}
MODELS = tuple(FLAGS)
SCENARIOS = {
    "1x": (1, 1, False),
    "2x": (2, 1, False),
    "late": (2, 2, False),
    "stress": (2, 1, True),
}
WINDOWS = (2000, 2015, 2024, 1996, 1994, 1990, "dec")


def prepare(p, tag):
    reports = pd.read_parquet(HISTORY / "quarterly.parquet")
    base, _, seen = selection(p, reports)
    rank, source = peer_score(p, base, reports)
    forecast = []
    for k, v in enumerate((base, rank)):
        label = "1990" if tag == OUT / "early" else Path(tag).name
        path = OUT / f"forecast-{label}-{k}.csv"
        if Path(tag).name == "dec":
            audit = pd.read_csv(OUT / f"forecast-continuous-{k}.csv")
            audit = audit[audit.year == 2026]
            values = {2026: audit.expected_excess.to_numpy()}
        else:
            values, audit = estimate(p, v)
        audit.to_csv(path, index=False)
        forecast.append(values)
    return (base, rank), levels(p, False), leaders(p), seen, source, forecast, bull(p)


def simulate(panel, idx, rank, stage, mask, terms, model, spec, spy, forecast, rising):
    cost, delay, stress = spec
    p, r = setup(panel, FULL, mask, cost, delay, 0 if stress else 0.9)
    flags = FLAGS[model]
    state = book()
    p.patient_policy = (
        IndexOnly()
        if model == "guard"
        else Flexible(state)
        if flags & FLEX
        else Policy(0.7)
    )
    p.extension_score = rank.copy() if flags & FLEX else rank
    ledger = Ledger(terms, haircut=0.05 if stress else 0)
    trades = []
    days = {i: str(p.dates[i - r.delay].date()) for i in idx}
    rows = []
    for i in idx:
        fills = advance(
            p, i, state, r, ledger, int(stage[i]), flags, rank, forecast, rising
        )
        if spy.index[0] == pd.Timestamp("2026-11-30") and any(
            p.names[j] in ("AES", "TECH", "SNDK")
            for batch in state["queue"]
            for j in batch
        ):
            raise ValueError("missing December execution quote")
        for trade in fills:
            if trade["action"] == "BUY":
                signal = days[i]
                trade["signal"] = signal
                if flags & FLEX and trade["ticker"] != "SPY":
                    code = state["approvals"][(signal, trade["ticker"])]
                    if not code:
                        raise ValueError("denied entry")
                    trade["approval"] = {
                        1: "positive",
                        2: "insufficient",
                        3: "marginal",
                    }[code]
        trades.extend(fills)
        core = stocks = 0.0
        for j, h in state["held"].items():
            if j == p.spy:
                core += h["qty"] * h["mark"]
            else:
                stocks += h["qty"] * h["mark"]
        costs = sum(t["fee"] + t["slippage"] for t in fills)
        rows.append((state["equity"], state["cash"], core, stocks, costs, stage[i]))
    d = pd.DataFrame(
        rows,
        index=spy.index,
        columns=["equity", "cash", "spy", "stocks", "costs", "stage"],
    )
    pnl = sum(t["pnl"] for t in trades) + sum(
        h["qty"] * (h["mark"] - h["entry"]) for h in state["held"].values()
    )
    np.testing.assert_allclose(10000 + pnl, d.equity.iloc[-1], rtol=0, atol=1e-5)
    if d.cash.min() < -1e-5 or not np.isfinite(d.values).all():
        raise ValueError("invalid book")
    prior = d.equity.shift().fillna(10000)
    exposure = (d.spy + d.stocks).shift().fillna(0)
    d["matched"] = (
        10000
        * (1 + (exposure * spy.pct_change().fillna(0) - d.costs) / prior).cumprod()
    )
    if model == "guard":
        np.testing.assert_allclose(d.matched, d.equity, rtol=1e-9)
        if any(t["ticker"] != "SPY" for t in trades):
            raise ValueError("control contains stocks")
    return d, trades, ledger.rows


def run(tag, starts, terms):
    panel = read(tag)
    scores, stage, mask, seen, source, forecasts, rising = prepare(panel, tag)
    for start in starts:
        short = start == "dec"
        day = (
            "2026-11-30"
            if short
            else "1994-03-01"
            if start == 1994
            else f"{start}-01-01"
        )
        idx = np.flatnonzero(panel.dates >= day)
        spy = pd.Series(panel.c[idx, panel.spy].astype(float), index=panel.dates[idx])
        spy = spy / spy.iloc[0] * 10000
        prior = None
        if start != 1990:
            prior = pd.read_csv(
                PREV / f"equity-{start}.csv", index_col=0, parse_dates=True
            )
            pd.testing.assert_index_equal(spy.index, prior.index, check_names=False)
            np.testing.assert_allclose(spy, prior.SPY, rtol=1e-10)
        curves = {"SPY": spy}
        metrics = {"SPY": stats(spy, spy)}
        events = []
        coverage = (
            100
            * np.array(
                [
                    seen[idx].sum(),
                    source[idx].sum(),
                ]
            )
            / panel.valid[idx].sum()
        )
        print(start, "coverage", coverage, flush=True)
        for model in MODELS:
            for scenario, spec in SCENARIOS.items():
                name = f"{model}_{scenario}"
                d, trades, actions = simulate(
                    panel,
                    idx,
                    scores[FLAGS[model] & PEERS],
                    stage,
                    mask,
                    terms,
                    model,
                    spec,
                    spy,
                    forecasts[FLAGS[model] & PEERS],
                    rising,
                )
                if prior is not None and model in ("base", "guard"):
                    np.testing.assert_allclose(d.equity, prior[name], rtol=1e-10)
                s = stats(d.equity, spy, trades, d)
                matched = stats(d.matched, spy)
                target = "net" if short else "cagr"
                s.update(
                    costs=d.costs.sum(),
                    orders=len(trades),
                    unpriced=sum(x["method"] == "fallback" for x in actions),
                    matched=matched[target],
                    selection=s[target] - matched[target],
                    stock_avg=100 * (d.stocks / d.equity).mean(),
                    valuation_days=len(d),
                    base_coverage=coverage[0],
                    finance_coverage=coverage[1],
                    bull_entries=sum(t["reason"] == "bull entry" for t in trades),
                    buys_recent=sum(
                        t["action"] == "BUY"
                        and t["ticker"] != "SPY"
                        and t["date"] >= "2009-01-01"
                        for t in trades
                    ),
                    **{
                        k: sum(t.get("approval") == k for t in trades)
                        for k in ("positive", "insufficient", "marginal")
                    },
                    bull_days=rising[idx].sum(),
                    bull_exposure=100 * (1 - d.cash / d.equity)[rising[idx]].mean(),
                    bull_buys=sum(t["reason"] == "bull refill" for t in trades),
                    stock_buys=sum(
                        t["action"] == "BUY" and t["ticker"] != "SPY" for t in trades
                    ),
                )
                if not short and scenario == "2x":
                    s["lo"], s["median"], s["hi"] = spread_interval(d.equity, spy)
                d.to_parquet(OUT / f"daily-{start}-{name}.parquet")
                pd.DataFrame(trades).to_csv(
                    OUT / f"trades-{start}-{name}.csv", index=False
                )
                events.extend({"model": name, **x} for x in actions)
                metrics[name] = s
                curves[name] = d.equity
                print(
                    start,
                    name,
                    *(
                        round(s[k], 4)
                        for k in (target, "drawdown", "selection", "unpriced")
                    ),
                    flush=True,
                )
        m = pd.DataFrame(metrics).T
        e = pd.DataFrame(curves)
        m["final"] = e.iloc[-1]
        m["edge"] = m[target] - m.loc["SPY", target]
        if short:
            m = m.drop(columns=["cagr", "alpha", "sharpe", "sortino", "turnover"])
        else:
            m["win252"] = (
                100
                * e.pct_change(252)
                .dropna()
                .gt(spy.pct_change(252).dropna(), axis=0)
                .mean()
            )
            m["passed"] = (m.edge >= 1) & (m.drawdown > -40)
        m.to_csv(OUT / f"metrics-{start}.csv", index_label="model")
        e.to_csv(OUT / f"equity-{start}.csv", index_label="date")
        pd.DataFrame(
            events,
            columns=["model", "ticker", "date", "mark", "price", "method", "source"],
        ).to_csv(OUT / f"actions-{start}.csv", index=False)


def snapshot():
    code = Path(__file__).parent
    paths = [
        HISTORY / "quarterly.parquet",
        ARCHIVE / "reconciliation.csv",
        ROOT / "prices.parquet",
        OUT / "SP500TR.parquet",
        code.parent / "model.py",
        code.parents[1] / "docs" / "v91-protocol.md",
        *sorted(PREV.glob("equity-*.csv")),
        *(code / (k + ".py") for k in ("windows", "model", "replay", "__init__")),
        *(
            code.parents[1] / "v8" / s
            for s in [
                "leadership/model.py",
                "leadership/replay.py",
                "panel.py",
                "engine.py",
                "dynamic/model.py",
                "adaptive/model.py",
                "adaptive/features.py",
                "resilient/model.py",
                "patient/model.py",
                "extension/rank.py",
                "extension/settlement.py",
                "extension/replay.py",
                "resilient/replay.py",
                "adaptive/replay.py",
                "research.py",
                "../v7/research.py",
            ]
        ),
    ]
    for path in [
        OUT / "early",
        PREV / "early",
        PREV / "dec",
        ROOT / "continuous",
        ROOT / "holdout",
    ]:
        paths.extend(sorted(path.glob("*.npy")))
    return "".join(
        f"{sha256(path.read_bytes()).hexdigest()} {path.resolve().relative_to(ROOT.parents[1])}\n"
        for path in paths
    )


if __name__ == "__main__":
    (OUT / "inputs.txt").write_text(snapshot(), encoding="utf8")
    terms = (
        pd.read_csv(
            ARCHIVE / "reconciliation.csv", parse_dates=["mark_date", "last_date"]
        )
        .set_index("ticker")
        .to_dict("index")
    )
    terms.update(additional_terms())
    terms.update(merger_estimates())
    terms.update(early_terms())
    # First post-merger close in original units from the archived CRSP series.
    terms["PVN-200509"] = {
        "last": 17.68,
        "last_date": pd.Timestamp("2005-09-30"),
        "mark_date": pd.Timestamp("2005-10-03"),
        "value": 2 + 0.4005 * 39.12,
        "method": "mixed",
        "usable": True,
        "source": "https://www.sec.gov/Archives/edgar/data/933136/000110465906053228/a06-17516_110ka.htm",
    }
    run("continuous", [2000, 2015, 2024], terms)
    run("holdout", [1996], terms)
    run(PREV.relative_to(ROOT) / "early", [1994], terms)
    run(PREV.relative_to(ROOT) / "dec", ["dec"], terms)
    run(OUT / "early", [1990], terms)
