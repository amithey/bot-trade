"""Full factorial tests of the four V8.8 changes on the fixed 70/30 control."""

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from v8.adaptive.model import levels
from v8.adaptive.replay import merger_estimates
from v8.dynamic.model import FULL, leaders, setup
from v8.engine import book
from v8.extension import OUT as ARCHIVE
from v8.extension.settlement import Ledger
from v8.panel import read
from v8.patient import OUT as HISTORY
from v8.research import stats
from v8.resilient.model import selection
from v8.resilient.replay import additional_terms, spread_interval
from v8.rotation import OUT as PREV
from v8.treasury import OUT
from v8.treasury.model import (
    ALL,
    BONDS,
    KEEP_ONLY,
    TRAIL_ONLY,
    VOL,
    Patient70,
    Reserve,
    adjusted_stages,
    advance,
    volatility,
)


@dataclass(frozen=True)
class Case:
    flags: int = ALL
    cost: int = 2
    symbol: str = "SHY"
    delay: int = 1
    stress: bool = False


def cases():
    a = Case()
    return {
        **{f"{k:02d}_{cost}x": Case(k, cost) for k in range(16) for cost in (2, 1)},
        "BIL": replace(a, symbol="BIL"),
        "BIL_only": Case(1, symbol="BIL"),
        "late": replace(a, delay=2),
        "stress": replace(a, stress=True),
        "base_late": Case(0, delay=2),
        "keep_only": Case(KEEP_ONLY),
        "trail_only": Case(TRAIL_ONLY),
    }


def data(p):
    base, _, _ = selection(p, pd.read_parquet(HISTORY / "quarterly.parquet"))
    sigma = volatility(p)
    slow = levels(p, False)
    bonds = pd.read_parquet(OUT / "treasuries.parquet").reindex(p.dates)
    return {
        "mask": leaders(p),
        "rank": base,
        "sigma": sigma,
        "slow": slow,
        "adjusted": adjusted_stages(p, slow, sigma),
        **{s: bonds[s].to_numpy() for s in bonds},
    }


def simulate(panel, idx, info, terms, spec):
    p, r = setup(
        panel, FULL, info["mask"], spec.cost, spec.delay, 0 if spec.stress else 0.9
    )
    p.patient_policy = Patient70(spec.flags)
    p.extension_score = info["rank"]
    stages = info["adjusted" if spec.flags & VOL else "slow"]
    quotes = info[spec.symbol]
    ledger = Ledger(terms, haircut=0.05 if spec.stress else 0)
    state = book()
    fund = Reserve(spec.symbol)
    pending = [0.0] * r.delay
    rows = []
    trades = []
    for i in idx:
        stage = int(stages[i])
        previous = state.get("level", 0)
        if spec.flags & BONDS:
            trades.extend(
                fund.fill(state, r, quotes[i], str(p.dates[i].date()), pending.pop(0))
            )
            if (
                fund.qty
                and len(state["queue"]) >= r.delay
                and any(q > 0 for q, _, _ in state["queue"][0].values())
            ):
                raise ValueError("attempt to spend locked principal")
        fills = advance(p, i, state, r, ledger, spec.flags, stage, info["sigma"][i])
        trades.extend(fills)
        if spec.flags & BONDS:
            pending.append(fund.plan(state, r, quotes[i], stage, previous, pending))
        equity = state["equity"]
        h = state["held"].get(p.spy)
        core = h["qty"] * h["mark"] if h else 0.0
        rows.append(
            (
                equity,
                state["cash"] - fund.value,
                fund.value,
                core,
                equity - state["cash"] - core,
                stage,
                info["sigma"][i],
            )
        )
    df = pd.DataFrame(
        rows,
        index=p.dates[idx],
        columns=["equity", "cash", "treasury", "spy", "stocks", "stage", "sigma"],
    )
    pnl = sum(t["pnl"] for t in trades) + sum(
        h["qty"] * (h["mark"] - h["entry"]) for h in state["held"].values()
    )
    if fund.qty:
        pnl += fund.value - fund.basis
    np.testing.assert_allclose(pnl + 10000, state["equity"], atol=1e-5, rtol=0)
    if df.cash.min() < -1e-5 or not np.isfinite(df.values).all():
        raise ValueError("invalid book")
    return df, trades, ledger.rows, state.get("skipped", 0)


def run(tag, starts):
    p = read(tag)
    info = data(p)
    terms = (
        pd.read_csv(
            ARCHIVE / "reconciliation.csv", parse_dates=["mark_date", "last_date"]
        )
        .set_index("ticker")
        .to_dict("index")
    )
    terms.update(additional_terms())
    terms.update(merger_estimates())
    for start in starts:
        idx = np.flatnonzero(p.dates.year >= start)
        spy = pd.Series(p.c[idx, p.spy].astype(float), index=p.dates[idx])
        spy = spy / spy.iloc[0] * 10000
        prev = pd.read_csv(PREV / f"equity-{start}.csv", index_col=0, parse_dates=True)
        pd.testing.assert_index_equal(spy.index, prev.index, check_names=False)
        np.testing.assert_allclose(spy, prev.SPY, rtol=1e-10)
        curves = {"SPY": spy}
        metrics = {"SPY": stats(spy, spy)}
        actions = []
        for name, spec in cases().items():
            df, trades, events, skipped = simulate(p, idx, info, terms, spec)
            if name == "00_2x":
                np.testing.assert_allclose(df.equity, prev["70_base"], rtol=1e-10)
            s = stats(df.equity, spy, trades, df)
            funds = [t for t in trades if t["group"] == "Treasury"]
            closed = [
                t
                for t in trades
                if t["closed"] and t["ticker"] != "SPY" and t["group"] != "Treasury"
            ]
            for label, subset in [
                ("stock", closed),
                ("winner", [t for t in closed if t["total_pnl"] > 0]),
            ]:
                s[label + "_days"] = (
                    np.mean(
                        [
                            (pd.Timestamp(t["date"]) - pd.Timestamp(t["opened"])).days
                            for t in subset
                        ]
                    )
                    if subset
                    else np.nan
                )
            s.update(
                costs=s["fees"] + s["slippage"],
                unpriced=sum(t["method"] == "fallback" for t in events),
                fund_trades=len(funds),
                fund_fees=sum(t["fee"] + t["slippage"] for t in funds),
                fund_gain=sum(t["pnl"] for t in funds),
                skipped=skipped,
                guard_days=(df.stage > 0).sum(),
                trades_count=len(trades),
            )
            for k in ["cash", "treasury", "spy", "stocks"]:
                s[k + "_avg"] = 100 * (df[k] / df.equity).mean()
            if df.treasury.iloc[-1]:
                last = funds[-1]
                s["fund_gain"] += (
                    df.treasury.iloc[-1] - last["qty"] * last["fill"] - last["fee"]
                )
            if name in ("15_2x", "00_2x"):
                s["lo"], s["median"], s["hi"] = spread_interval(df.equity, spy)
            df.to_parquet(OUT / f"daily-{start}-{name}.parquet")
            pd.DataFrame(trades).to_csv(OUT / f"trades-{start}-{name}.csv", index=False)
            curves[name] = df.equity
            metrics[name] = s
            actions.extend({"model": name, **t} for t in events)
            print(
                start,
                name,
                *(
                    round(s[k], 3)
                    for k in ["cagr", "drawdown", "unpriced", "fund_gain", "skipped"]
                ),
                flush=True,
            )
        e = pd.DataFrame(curves)
        m = pd.DataFrame(metrics).T
        m["final"] = e.iloc[-1]
        m["edge"] = m.cagr - m.loc["SPY", "cagr"]
        m["win252"] = (
            100
            * e.pct_change(252).dropna().gt(spy.pct_change(252).dropna(), axis=0).mean()
        )
        m["passed"] = (m.edge >= 1) & (m.drawdown > -40)
        m.to_csv(OUT / f"metrics-{start}.csv", index_label="model")
        e.to_csv(OUT / f"equity-{start}.csv", index_label="date")
        pd.DataFrame(
            actions,
            columns=["model", "ticker", "date", "mark", "price", "method", "source"],
        ).to_csv(OUT / f"actions-{start}.csv", index=False)


if __name__ == "__main__":
    run("continuous", [2000, 2015, 2024])
    run("holdout", [1996])
    with (OUT / "inputs.txt").open("w", encoding="utf-8") as f:
        for path in [
            OUT / "treasuries.parquet",
            HISTORY / "quarterly.parquet",
            ARCHIVE / "reconciliation.csv",
            OUT.parent / "prices.parquet",
            *sorted(PREV.glob("equity-*.csv")),
            *sorted((OUT.parent / "continuous").glob("*.npy")),
            *sorted((OUT.parent / "holdout").glob("*.npy")),
            *(
                Path(__file__).with_name(n + ".py")
                for n in ("__init__", "model", "prices", "replay")
            ),
        ]:
            print(
                sha256(path.read_bytes()).hexdigest(),
                path.relative_to(OUT.parents[2]),
                file=f,
            )
