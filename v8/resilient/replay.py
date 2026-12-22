"""Reproducible paired V8.5 comparisons. Run with python -m v8.resilient.replay."""

from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np
import pandas as pd

from v8.dynamic import OUT as BASE
from v8.dynamic.model import FULL, leaders, setup
from v8.engine import book
from v8.extension import OUT as ARCHIVE
from v8.extension.settlement import Ledger
from v8.panel import read
from v8.patient import OUT as PREV
from v8.patient.replay import control
from v8.research import stats
from v8.resilient import OUT
from v8.resilient.model import persistent, regimes, selection, transition


def additional_terms():
    """Supplement the historical ledger locally, leaving V8.4 inputs untouched."""
    specs = [
        (
            "GWF-199707",
            "WAMUQ-201203",
            "1997-07-01",
            0.9,
            "https://www.latimes.com/archives/la-xpm-1997-06-14-mn-3159-story.html",
        ),
        (
            "AIT-199910",
            "T",
            "1999-10-08",
            1.316,
            "https://investors.att.com/stockholder-services/cost-basis-guide/calculate/ameritech-corporation",
        ),
        (
            "PHA-200304",
            "PFE",
            "2003-04-16",
            1.4,
            "https://www.sec.gov/Archives/edgar/data/78003/000095012303011348/y90438e8vk.txt",
        ),
    ]
    result = {}
    for firm, buyer, day, ratio, source in specs:
        d = pd.read_parquet(
            OUT.parent / "prices.parquet",
            columns=["ticker", "date", "close", "adj_close", "stock_splits", "source"],
            filters=[
                ("ticker", "in", [firm, buyer]),
                ("date", ">=", pd.Timestamp(day) - pd.Timedelta(days=7)),
            ],
        )
        today = d[d.date == day].set_index("ticker")
        last = (
            d[(d.ticker == firm) & (d.date <= day) & (d.source != "carried-patch")]
            .sort_values("date")
            .iloc[-1]
        )
        quote = today.loc[buyer]
        price = quote.close
        if quote.source == "yahoo":
            later = d[(d.ticker == buyer) & (d.date > day) & (d.stock_splits > 0)]
            price *= later.stock_splits.prod()
        value = price * ratio * last.adj_close / last.close
        if not 0.85 <= value / last.adj_close <= 1.15:
            raise ValueError(f"check merger units for {firm}")
        result[firm] = {
            "usable": True,
            "mark_date": pd.Timestamp(day),
            "last_date": last.date,
            "last": last.adj_close,
            "value": value,
            "method": "stock",
            "source": source,
        }
    return result


@dataclass(frozen=True)
class Case:
    rank: str = "full"
    guard: str = "trend"
    cost: int = 2
    delay: int = 1
    target: float = 0.25
    stress: bool = False


def cases():
    main = Case()
    tests = {}
    for cost in (1, 2):
        for name, rank, guard in [
            ("V8.4", "old", "off"),
            ("Selection", "full", "off"),
            ("Protection", "old", "trend"),
            ("V8.5", "full", "trend"),
        ]:
            tests[name + (" 2x" if cost == 2 else "")] = Case(rank, guard, cost)
    return {
        **tests,
        "No reports 2x": replace(main, rank="technical"),
        "Delayed 2x": replace(main, delay=2),
        "Haircut 2x": replace(main, stress=True),
        "Half 2x": replace(main, target=0.5),
        "Simple 2x": replace(main, guard="simple"),
        "Exploratory 2x": replace(main, guard="persistent"),
        "Exploratory delayed 2x": replace(main, guard="persistent", delay=2),
        "Exploratory old rank 2x": replace(main, guard="persistent", rank="old"),
    }


def simulate(panel, idx, mask, ranks, states, terms, case):
    p, r = setup(panel, FULL, mask, case.cost, case.delay, 0 if case.stress else 0.9)
    if case.rank != "old":
        p.extension_score = ranks[case.rank]
    ledger = Ledger(terms, haircut=0.05 if case.stress else 0)
    account = book()
    trades = []
    rows = []
    for i in idx:
        defensive = bool(states[case.guard][i])
        fills = transition(p, i, account, r, ledger, defensive, case.target)
        trades.extend(fills)
        held = account["held"]
        equity = account["equity"]
        spy = held.get(p.spy)
        core = spy["mark"] * spy["qty"] / equity if spy else 0
        rows.append((equity, account["cash"], core, defensive, len(held)))
    pnl = sum(t["pnl"] for t in trades) + sum(
        h["qty"] * (h["mark"] - h["entry"]) for h in account["held"].values()
    )
    np.testing.assert_allclose(10000 + pnl, equity, atol=1e-5, rtol=0)
    df = pd.DataFrame(
        rows,
        index=p.dates[idx],
        columns=["equity", "cash", "core", "defensive", "positions"],
    )
    df["weight"] = 1 - df.cash / df.equity
    if df.cash.min() < -1e-5 or not np.isfinite(df.values.astype(float)).all():
        raise ValueError("invalid account")
    return df, trades, ledger.rows


def spread_interval(curve, spy, seed=850):
    # Compare geometric returns in matched 20-session circular blocks.
    x = np.diff(np.log(np.column_stack((curve, spy))), axis=0)
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    rng = np.random.default_rng(seed)
    starts = rng.integers(len(x), size=(1000, (len(x) + 19) // 20))
    blocks = ((starts[:, :, None] + np.arange(20)) % len(x)).reshape(1000, -1)
    samples = np.array([x[ids[: len(x)]].sum(axis=0) for ids in blocks])
    a, b = np.expm1(samples / years).T
    return np.percentile(100 * (a - b), [5, 50, 95])


def run(tag, starts):
    p = read(tag)
    mask = leaders(p)
    states = {
        "trend": regimes(p),
        "simple": regimes(p, True),
        "persistent": persistent(p),
        "off": np.zeros(len(p.dates), bool),
    }
    reports = pd.read_parquet(PREV / "quarterly.parquet")
    full, tech, coverage = selection(p, reports)
    ranks = {"full": full, "technical": tech}
    terms = (
        pd.read_csv(
            ARCHIVE / "reconciliation.csv", parse_dates=["mark_date", "last_date"]
        )
        .set_index("ticker")
        .to_dict("index")
    )
    OUT.mkdir(exist_ok=True, parents=True)
    terms.update(additional_terms())
    for start in starts:
        idx = np.flatnonzero(p.dates.year >= start)
        spy = pd.Series(p.c[idx, p.spy].astype(float), index=p.dates[idx])
        spy = spy / spy.iloc[0] * 10000
        baseline = pd.read_csv(
            BASE / f"equity-{start}.csv", index_col=0, parse_dates=True
        )
        pd.testing.assert_index_equal(spy.index, baseline.index, check_names=False)
        np.testing.assert_allclose(spy, baseline.SPY, rtol=1e-10)
        curves = {"SPY": spy}
        metrics = {"SPY": stats(spy, spy)}
        actions = []
        for name, case in cases().items():
            df, trades, rows = simulate(p, idx, mask, ranks, states, terms, case)
            if name in ("V8.4", "V8.4 2x"):
                np.testing.assert_allclose(df.equity, baseline[name], rtol=1e-10)
            actions.extend({"model": name, **row} for row in rows)
            s = stats(df.equity, spy, trades, df)
            s["costs"] = s["fees"] + s["slippage"]
            s["unpriced"] = sum(row["method"] == "fallback" for row in rows)
            s["defensive_days"] = int(df.defensive.sum())
            s["trims"] = sum(t["reason"] == "crisis trim" for t in trades)
            s["coverage"] = 100 * coverage[idx].sum() / p.valid[idx].sum()
            metrics[name] = s
            curves[name] = df.equity
            if name in ("V8.5", "V8.5 2x"):
                suffix = "-2x" if case.cost == 2 else ""
                df.to_csv(OUT / f"daily-{start}{suffix}.csv", index_label="date")
                pd.DataFrame(trades).to_csv(
                    OUT / f"trades-{start}{suffix}.csv", index=False
                )
                ref = control(spy, df.weight)
                key = "Matched" + (" 2x" if case.cost == 2 else "")
                curves[key] = ref
                metrics[key] = stats(ref, spy)
                s["lo"], s["median"], s["hi"] = spread_interval(df.equity, spy)
            print(
                start,
                name,
                *(round(s[k], 2) for k in ["net", "cagr", "drawdown"]),
                s["unpriced"],
                flush=True,
            )
        equity = pd.DataFrame(curves)
        results = pd.DataFrame(metrics).T
        results["final"] = equity.iloc[-1]
        results["edge"] = results.cagr - results.loc["SPY", "cagr"]
        annual = equity.pct_change(252).dropna()
        results["win252"] = 100 * annual.gt(annual.SPY, axis=0).mean()
        results.to_csv(OUT / f"metrics-{start}.csv", index_label="model")
        equity.to_csv(OUT / f"equity-{start}.csv", index_label="date")
        pd.DataFrame(
            actions,
            columns=["model", "ticker", "date", "mark", "price", "method", "source"],
        ).to_csv(OUT / f"actions-{start}.csv", index=False)


if __name__ == "__main__":
    run("continuous", [2000, 2015, 2024])
    run("holdout", [1996])
    with (OUT / "inputs.txt").open("w", encoding="utf-8") as record:
        for path in [
            PREV / "quarterly.parquet",
            ARCHIVE / "reconciliation.csv",
            OUT.parent / "prices.parquet",
            *sorted((OUT.parent / "continuous").glob("*.npy")),
            *sorted((OUT.parent / "holdout").glob("*.npy")),
        ]:
            print(
                sha256(path.read_bytes()).hexdigest(),
                path.relative_to(OUT.parent),
                file=record,
            )
