"""Replay four V9.4 switches against the frozen V9.3 band_recover path."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from v8 import ROOT
from v8.adaptive.model import levels
from v8.dynamic.model import FULL, leaders, setup
from v8.engine import book
from v8.extension.settlement import Ledger
from v8.panel import read
from v8.patient import OUT as HISTORY
from v8.research import stats
from v8.resilient.model import selection
from v8.resilient.replay import spread_interval
from v9.exposure import OUT as PREV
from v9.exposure.model import recovery
from v9.exposure.replay import snapshot as previous
from v9.flexible.model import peer_score
from v9.flexible.replay import SCENARIOS
from v9.leaders.replay import PANES, settlements
from v9.model import bull
from v9.trend import OUT
from v9.trend.model import (
    FACTORS,
    GROWTH,
    MODELS,
    Allocation,
    Signals,
    advance,
    confirmed,
    factors,
    score,
    sustained,
)


def snapshot():
    code = Path(__file__).parent
    paths = [
        *sorted(PREV.glob("equity-*.csv")),
        code / "model.py",
        code / "replay.py",
        code.parents[1] / "docs/v94-protocol.md",
    ]
    return previous() + "".join(
        f"{sha256(path.read_bytes()).hexdigest()} {path.relative_to(ROOT.parents[1])}\n"
        for path in paths
    )


def prepare(p):
    reports = pd.read_parquet(HISTORY / "quarterly.parquet")
    base, _, _ = selection(p, reports)
    rank, _ = peer_score(p, base, reports)
    rising = bull(p)
    normal = levels(p, False)
    extra = factors(p, reports)
    signals = Signals(
        rank,
        score(rank, extra, 7),
        leaders(p),
        rising,
        normal,
        recovery(p, normal),
        confirmed(p, normal),
        sustained(p, rising),
    )
    return signals, extra


def recovery_log(p, idx, s, start):
    # This ex-post diagnostic never feeds signals or positions.
    early = s.early if not str(start).endswith("-confirmed") else s.confirmed
    active = early < s.normal
    rows = []
    for i in idx:
        if not active[i] or (i and active[i - 1]):
            continue
        j = p.spy
        complete = i + 21 <= idx[-1]
        prices = p.c[i + 1 : i + 22, j]
        rows.append(
            [
                p.dates[i],
                s.normal[i],
                early[i],
                complete,
                bool((prices < p.ma50[i + 1 : i + 22, j]).any()) if complete else None,
                100 * (prices[-1] / p.c[i, j] - 1) if complete else None,
            ]
        )
    pd.DataFrame(
        rows, columns=["date", "normal", "early", "complete", "lost_50", "spy_next_21"]
    ).to_csv(OUT / f"recovery-{start}.csv", index=False)


def simulate(panel, idx, s, terms, flags, spec, spy):
    cost, delay, stress = spec
    p, r = setup(panel, FULL, s.leaders, cost, delay, 0 if stress else 0.9)
    state = book()
    p.extension_score = s.growth if flags & GROWTH else s.rank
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


def component_test(panel, idx, signals, extras, terms, spy, start, curves):
    import dataclasses

    results = []
    paths = {"SPY": spy}
    for mask in range(8):
        name = "_".join(f for k, f in enumerate(FACTORS) if mask & (1 << k)) or "base"
        if mask in (0, 7):
            x = curves["base_2x" if not mask else "growth_2x"]
        else:
            adjusted = dataclasses.replace(
                signals, growth=score(signals.rank, extras, mask)
            )
            d, trades, actions, _ = simulate(
                panel, idx, adjusted, terms, GROWTH, SCENARIOS["2x"], spy
            )
            if any(a["method"] == "fallback" for a in actions):
                raise ValueError("unresolved factor settlement", actions)
            x = d.equity
            pd.DataFrame(trades).to_csv(
                OUT / f"factor-trades-{start}-{name}.csv", index=False
            )
        paths[name] = x
        m = stats(x, spy)
        results.append(
            [mask, name, m["cagr"], m["drawdown"], m["cagr"] - stats(spy, spy)["cagr"]]
        )
    pd.DataFrame(
        results, columns=["mask", "factors", "cagr", "drawdown", "edge"]
    ).to_csv(OUT / f"factors-{start}.csv", index=False)
    pd.DataFrame(paths).to_csv(OUT / f"factor-equity-{start}.csv")
    print(start, "factors complete", flush=True)


def run(tag, starts, terms):
    panel = read(tag)
    signals, extras = prepare(panel)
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
        recovery_log(panel, idx, signals, start)
        recovery_log(panel, idx, signals, f"{start}-confirmed")
        target = "net" if short else "cagr"
        for model, flags in MODELS.items():
            for scenario, spec in SCENARIOS.items():
                name = f"{model}_{scenario}"
                d, trades, actions, policy = simulate(
                    panel, idx, signals, terms, flags, spec, spy
                )
                if not flags:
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
                    cash_fills=sum(t["reason"] == "sustained market" for t in trades),
                    skipped=policy.skipped,
                    reduced=policy.reduced,
                    trend_days=int(signals.sustained[idx].sum()),
                    relief_days=int((policy.stages[idx] < signals.normal[idx]).sum()),
                    bull_stock=100 * (d.stocks / d.equity)[signals.rising[idx]].mean(),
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
        if start in (2000, 2015):
            component_test(panel, idx, signals, extras, terms, spy, start, curves)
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
