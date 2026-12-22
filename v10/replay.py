"""Local V10 grid with two SPY-only controls."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from v8 import ROOT
from v8.dynamic.model import FULL, setup
from v8.engine import book
from v8.extension.settlement import Ledger
from v8.panel import read
from v8.research import stats
from v8.resilient.replay import spread_interval
from v9.exposure import OUT as PREV
from v9.exposure.replay import prepare
from v9.exposure.replay import snapshot as previous
from v9.flexible.replay import SCENARIOS
from v9.leaders.replay import PANES, settlements
from v9.trend.model import momentum
from v10 import OUT
from v10.model import MODELS, Allocation, advance


def snapshot():
    code = Path(__file__).parent
    paths = [
        *sorted(PREV.glob("equity-*.csv")),
        code / "model.py",
        code / "replay.py",
        code.parent / "docs/v10-protocol.md",
        code.parent / "v9/trend/model.py",
    ]
    return previous() + "".join(
        f"{sha256(path.read_bytes()).hexdigest()} {path.relative_to(ROOT.parents[1])}\n"
        for path in paths
    )


def simulate(panel, idx, s, terms, flags, spec, spy):
    cost, delay, stress = spec
    p, r = setup(panel, FULL, s.leaders, cost, delay, 0 if stress else 0.9)
    state = book()
    p.extension_score = s.mom_rank if flags.momentum else s.rank
    policy = p.patient_policy = Allocation(s, flags)
    stage = policy.stages
    ledger = Ledger(terms, haircut=0.05 if stress else 0)
    trades = []
    days = {i: str(p.dates[i - r.delay].date()) for i in idx}
    rows = []
    for i in idx:
        fills = advance(p, i, state, r, ledger, int(stage[i]))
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
        rows.append(
            (
                state["equity"],
                state["cash"],
                core,
                stocks,
                costs,
                stage[i],
                policy.ceiling,
            )
        )
    d = pd.DataFrame(
        rows,
        index=spy.index,
        columns=["equity", "cash", "spy", "stocks", "costs", "stage", "ceiling"],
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


def run(tag, starts, terms):
    panel = read(tag)
    signals = prepare(panel)
    signals.mom_rank = momentum(panel)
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
        for model, flags in MODELS.items():
            for scenario, spec in SCENARIOS.items():
                name = f"{model}_{scenario}"
                d, trades, actions, policy = simulate(
                    panel, idx, signals, terms, flags, spec, spy
                )
                if model == "base":
                    np.testing.assert_allclose(
                        d.equity, prior["band_recover_" + scenario], rtol=1e-10
                    )
                s = stats(d.equity, spy, trades, d)
                matched = stats(d.matched, spy)[target]
                s.update(
                    costs=d.costs.sum(),
                    orders=len(trades),
                    unpriced=sum(x["method"] == "fallback" for x in actions),
                    matched=matched,
                    selection=s[target] - matched,
                    stock_avg=100 * (d.stocks / d.equity).mean(),
                    core_actions=sum(t["ticker"] == "SPY" for t in trades),
                    core_cost=sum(
                        t["fee"] + t["slippage"] for t in trades if t["ticker"] == "SPY"
                    ),
                    offsets=policy.offsets,
                    vol_days=int((d.ceiling < 0.98).sum()),
                    core_sales=sum(
                        t["ticker"] == "SPY" and t["action"] == "SELL" for t in trades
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
    # https://www.sec.gov/Archives/edgar/data/1385187/000122520815002208/xslF345X03/doc4.xml
    # First post-close trading session, $75.26 per MDT share, also in prices.parquet.
    terms["COV-201501"] = {
        "last": 106.71,
        "last_date": pd.Timestamp("2015-01-26"),
        "mark_date": pd.Timestamp("2015-01-27"),
        "value": 35.19 + 0.956 * 75.26,
        "method": "mixed",
        "usable": True,
        "source": "https://www.sec.gov/Archives/edgar/data/1613103/000119312515021837/d859367dex991.htm",
    }

    for tag, starts in PANES.items():
        run(tag, starts, terms)
