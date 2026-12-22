"""Isolated V9.2 grid with reconstructed V9.1 peer control."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from v8 import ROOT
from v8.adaptive.model import levels, transition
from v8.adaptive.replay import merger_estimates
from v8.dynamic.model import FULL, leaders, setup
from v8.engine import book
from v8.extension import OUT as ARCHIVE
from v8.extension.settlement import Ledger
from v8.leadership import OUT as PANELS
from v8.leadership.replay import early_terms
from v8.panel import read
from v8.patient import OUT as HISTORY
from v8.research import stats
from v8.resilient.model import selection
from v8.resilient.replay import additional_terms, spread_interval
from v8.rotation import OUT as QUALITY
from v9 import OUT as V9
from v9.flexible import OUT as PREV
from v9.flexible.model import peer_score
from v9.flexible.reconcile import SOURCE as USBC_SOURCE
from v9.flexible.replay import SCENARIOS
from v9.flexible.replay import snapshot as prior_snapshot
from v9.leaders import OUT
from v9.leaders.model import (
    DATA,
    MODELS,
    Leaders,
    Signals,
    annual_score,
    cumulative,
    enrich,
)
from v9.model import bull, estimate

FILES = [
    HISTORY / "asfiled.parquet",
    V9 / "annual.parquet",
    QUALITY / "annual-quality.parquet",
]
PANES = {
    "continuous": [2000, 2015, 2024],
    "holdout": [1996],
    PANELS / "early": [1994],
    PREV / "early": [1990],
    PANELS / "dec": ["dec"],
}


def snapshot():
    code = Path(__file__).parent
    paths = [
        *FILES,
        *sorted(PREV.glob("equity-*.csv")),
        code / "model.py",
        code / "replay.py",
        code.parents[1] / "docs/v92-protocol.md",
        code.parent / "flexible/reconcile.py",
    ]
    return prior_snapshot() + "".join(
        f"{sha256(path.read_bytes()).hexdigest()} {path.relative_to(ROOT.parents[1])}\n"
        for path in paths
    )


def settlements():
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
    mark = pd.Timestamp("1997-08-04")
    quote = pd.read_parquet(
        ROOT / "prices.parquet",
        filters=[("ticker", "==", "USB-200102"), ("date", "==", mark)],
    ).close.item()
    terms["USBC-199708"] = {
        "last": 65.40625,
        "last_date": pd.Timestamp("1997-08-01"),
        "mark_date": mark,
        "value": quote * 0.755,
        "method": "stock",
        "usable": True,
        "source": USBC_SOURCE,
    }
    return terms


def prepare(p, label, ytd, annual):
    q = pd.read_parquet(HISTORY / "quarterly.parquet")
    base, _, _ = selection(p, q)
    rank, covered = peer_score(p, base, q)
    enhanced, extra, supports = enrich(p, rank, q, ytd, annual)
    forecasts = []
    for k, v in enumerate([rank, enhanced]):
        if label == "dec":
            audit = pd.read_csv(OUT / f"forecast-2000-{k}.csv")
            audit = audit[audit.year == 2026]
            values = {2026: audit.expected_excess.to_numpy()}
        else:
            values, audit = estimate(p, v)
        audit.to_csv(OUT / f"forecast-{label}-{k}.csv", index=False)
        forecasts.append(values)
    return Signals(
        (rank, enhanced),
        levels(p, False),
        leaders(p),
        bull(p),
        supports,
        tuple(forecasts),
        covered,
        extra,
    )


def simulate(panel, idx, s, terms, flags, spec, spy):
    cost, delay, stress = spec
    p, r = setup(panel, FULL, s.leaders, cost, delay, 0 if stress else 0.9)
    state = book()
    stage = s.stages
    p.extension_score = s.ranks[int(bool(flags & DATA))]
    policy = p.patient_policy = Leaders(p, state, r, s, flags)
    ledger = Ledger(terms, haircut=0.05 if stress else 0)
    trades = []
    days = {i: str(p.dates[i - r.delay].date()) for i in idx}
    rows = []
    for i in idx:
        fills = transition(p, i, state, r, ledger, int(stage[i]))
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

    return d, trades, ledger.rows, policy


def run(tag, starts, terms, ytd, annual):
    panel = read(tag)
    signals = prepare(panel, starts[0], ytd, annual)
    for start in starts:
        short = start == "dec"
        prior = pd.read_csv(PREV / f"equity-{start}.csv", index_col=0, parse_dates=True)
        idx = np.flatnonzero(panel.dates >= prior.index[0])
        spy = pd.Series(panel.c[idx, panel.spy].astype(float), index=panel.dates[idx])
        spy = 10000 * (spy / spy.iloc[0])
        pd.testing.assert_index_equal(spy.index, prior.index, check_names=False)
        np.testing.assert_allclose(spy, prior.SPY, rtol=1e-10)
        curves = {"SPY": spy}
        metrics = {"SPY": stats(spy, spy)}
        events = []
        target = "net" if short else "cagr"
        coverage = [
            100 * m[idx].sum() / panel.valid[idx].sum()
            for m in (signals.peer_seen, signals.peer_seen | signals.extra_seen)
        ]
        print(start, "coverage", coverage, flush=True)
        for model, flags in MODELS.items():
            for scenario, spec in SCENARIOS.items():
                name = f"{model}_{scenario}"
                d, trades, actions, policy = simulate(
                    panel, idx, signals, terms, flags, spec, spy
                )
                if not flags:
                    np.testing.assert_allclose(
                        d.equity, prior["peers_" + scenario], rtol=1e-10
                    )
                s = stats(d.equity, spy, trades, d)
                matched = stats(d.matched, spy)[target]
                audit = pd.DataFrame(
                    policy.audit,
                    columns=["date", "old", "new", "old_edge", "new_edge", "decision"],
                )
                stock = pd.DataFrame(
                    [t for t in trades if t["ticker"] != "SPY" and t["closed"]],
                    columns=["date", "opened", "total_pnl"],
                )
                days = (
                    pd.to_datetime(stock.date) - pd.to_datetime(stock.opened)
                ).dt.days
                s.update(
                    costs=d.costs.sum(),
                    orders=len(trades),
                    unpriced=sum(x["method"] == "fallback" for x in actions),
                    matched=matched,
                    selection=s[target] - matched,
                    stock_avg=100 * (d.stocks / d.equity).mean(),
                    finance_coverage=coverage[int(bool(flags & DATA))],
                    rotations=sum(t["reason"] == "rotation" for t in trades),
                    retained=audit.decision.eq("retain").sum(),
                    comparisons=len(audit),
                    protected=policy.winners,
                    tilts=sum(core < 0.65 for _, core, _, _ in policy.reviews),
                    winner_days=days[stock.total_pnl > 0].mean(),
                    bull_stock=100 * (d.stocks / d.equity)[signals.rising[idx]].mean(),
                )
                if not short and scenario == "2x":
                    s["lo"], s["median"], s["hi"] = spread_interval(d.equity, spy)
                d.to_parquet(OUT / f"daily-{start}-{name}.parquet")
                pd.DataFrame(trades).to_csv(
                    OUT / f"trades-{start}-{name}.csv", index=False
                )
                if len(audit):
                    audit.to_csv(OUT / f"switch-{start}-{name}.csv", index=False)
                events.extend({"model": name, **x} for x in actions)
                metrics[name] = s
                curves[name] = d.equity
                print(start, name, s[target], s["drawdown"], s["unpriced"], flush=True)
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


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "inputs.txt").write_text(snapshot(), encoding="utf8")
    terms = settlements()
    ytd = cumulative(pd.read_parquet(FILES[0]))
    annual = annual_score(*[pd.read_parquet(f) for f in FILES[1:]])
    ytd.to_parquet(OUT / "ytd.parquet", index=False)
    annual.to_parquet(OUT / "annual.parquet", index=False)
    for tag, starts in PANES.items():
        run(tag, starts, terms, ytd, annual)
