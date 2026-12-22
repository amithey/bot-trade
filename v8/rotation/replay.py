"""V8.7 split comparisons and stock P&L attribution."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from v8.adaptive import OUT as PREVIOUS
from v8.adaptive.model import levels
from v8.adaptive.replay import merger_estimates
from v8.dynamic.model import FULL, leaders, setup
from v8.engine import book
from v8.extension import OUT as ARCHIVE
from v8.extension.rank import dated
from v8.extension.settlement import Ledger
from v8.panel import SECTORS, read
from v8.patient import OUT as HISTORY
from v8.research import stats
from v8.resilient.model import selection
from v8.resilient.replay import additional_terms, spread_interval
from v8.rotation import OUT
from v8.rotation.model import Allocation, Case, advance

SPLITS = (70, 60, 50)
PARTS = ("spy", "sector", "stock")


def cases():
    tests = {}
    for split in SPLITS:
        a = Case(split)
        for key, spec in {
            "full": a,
            "normal": replace(a, cost=1),
            "stocks": replace(a, sectors=False),
            "stocks_normal": replace(a, sectors=False, cost=1),
            "no_quality": replace(a, quality=False),
            "no_buffer": replace(a, buffer=False),
            "no_tilt": replace(a, tilt=False),
            "late": replace(a, delay=2),
            "stress": replace(a, stress=True),
            "base": Case(split, False, False, False, False),
        }.items():
            tests[f"{split}_{key}"] = spec
    return tests


def inputs(p):
    annual = pd.read_parquet(OUT / "annual-quality.parquet")
    quality = dated(p, annual, 252, 1)
    base, _, _ = selection(p, pd.read_parquet(HISTORY / "quarterly.parquet"))
    ids = []
    if set(SECTORS).issubset(p.labels):
        ids = [p.names.index(s) for s in SECTORS]
        # Funds have dedicated quarterly targets. They must never compete
        # for stock slots or be marked as firms leaving the index.
        p.member = p.member.copy()
        p.groups = p.groups.copy()
        p.member[:, ids] = True
        p.groups[:, ids] = [p.labels.index(s) for s in SECTORS]
        if p.valid[:, ids].any():
            raise ValueError("ETF leakage into stock candidates")
    names = {
        s: "spy" if s == "SPY" else "sector" if s in SECTORS else "stock"
        for s in p.names
    }
    return {
        "mask": leaders(p),
        "stage": levels(p, False),
        "base": base,
        "rank": np.where(np.isfinite(quality), 0.8 * base + 0.2 * quality, base),
        "seen": np.isfinite(quality),
        "ids": ids,
        "names": names,
    }


def attribution(d, spy):
    prev = d.equity.shift().fillna(10000)
    market = spy.pct_change().fillna(0)
    total = 0
    for part in PARTS:
        start = d[part].shift().fillna(0)
        gain = d[part] - start + d[part + "_flow"]
        d[part + "_pnl"] = gain
        d[part + "_excess"] = gain - start * market
        total = total + gain
    np.testing.assert_allclose(total, d.equity - prev, rtol=0, atol=1e-6)
    d["cash_drag"] = -d.cash.shift().fillna(10000) * market
    excess = sum(d[k + "_excess"] for k in PARTS) + d.cash_drag
    np.testing.assert_allclose(
        excess, d.equity - prev - prev * market, rtol=0, atol=1e-6
    )
    d["matched"] = (
        10000 * (1 + (total - d.stock_excess - d.stock_cost) / prev).cumprod()
    )
    # Difference in terminal dollars vs SPY. Compound each day's excess
    # through the benchmark to make the attribution add up exactly.
    for part in PARTS:
        d[part + "_linked"] = d[part + "_excess"] * spy.iloc[-1] / spy
    d["cash_linked"] = d.cash_drag * spy.iloc[-1] / spy
    np.testing.assert_allclose(
        sum(d[k + "_linked"].sum() for k in (*PARTS, "cash")),
        d.equity.iloc[-1] - spy.iloc[-1],
        rtol=0,
        atol=1e-5,
    )
    return d


def simulate(panel, idx, info, terms, spec, spy):
    p, r = setup(
        panel, FULL, info["mask"], spec.cost, spec.delay, 0 if spec.stress else 0.9
    )
    p.extension_score = info["rank" if spec.quality else "base"]
    state = book()
    policy = Allocation(p, spec, state, info["stage"], info["ids"])
    p.patient_policy = policy
    ledger = Ledger(terms, haircut=0.05 if spec.stress else 0)
    rows = []
    trades = []
    names = info["names"]
    for i in idx:
        stage = int(info["stage"][i])
        fills = advance(p, i, state, r, ledger, stage)
        values = dict.fromkeys(PARTS, 0.0)
        flow = values.copy()
        costs = values.copy()
        for t in fills:
            k = names[t["ticker"]]
            flow[k] += (
                t["qty"] * t["fill"] * (-1 if t["action"] == "BUY" else 1) - t["fee"]
            )
            costs[k] += t["fee"] + t["slippage"]
        trades.extend(fills)
        for j, h in state["held"].items():
            values[names[p.names[j]]] += h["qty"] * h["mark"]
        rows.append(
            (
                state["equity"],
                state["cash"],
                stage,
                *values.values(),
                *flow.values(),
                *costs.values(),
            )
        )
    df = pd.DataFrame(
        rows,
        index=p.dates[idx],
        columns=[
            "equity",
            "cash",
            "stage",
            *PARTS,
            *(k + "_flow" for k in PARTS),
            *(k + "_cost" for k in PARTS),
        ],
    )
    pnl = sum(t["pnl"] for t in trades) + sum(
        h["qty"] * (h["mark"] - h["entry"]) for h in state["held"].values()
    )
    np.testing.assert_allclose(pnl + 10000, state["equity"], atol=1e-5, rtol=0)
    if df.cash.min() < -1e-5 or not np.isfinite(df.values).all():
        raise ValueError("invalid book")
    return attribution(df, spy), trades, ledger.rows, policy.tilts


def run(tag, starts):
    p = read(tag)
    info = inputs(p)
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
        prior = pd.read_csv(
            PREVIOUS / f"equity-{start}.csv", index_col=0, parse_dates=True
        )
        pd.testing.assert_index_equal(spy.index, prior.index, check_names=False)
        np.testing.assert_allclose(spy, prior.SPY, rtol=1e-10)
        curves = {k: prior[k] for k in ("SPY", "Stages", "V8.4 2x", "V8.6 2x")}
        metrics = {k: stats(v, spy) for k, v in curves.items()}
        actions = []
        coverage = 100 * info["seen"][idx].sum() / p.valid[idx].sum()
        print("coverage", start, coverage, flush=True)
        for name, spec in cases().items():
            df, trades, events, tilts = simulate(p, idx, info, terms, spec, spy)
            s = stats(df.equity, spy, trades, df)
            s.update(
                costs=s["fees"] + s["slippage"],
                coverage=coverage,
                tilts=tilts,
                unpriced=sum(t["method"] == "fallback" for t in events),
                matched=stats(df.matched, spy)["cagr"],
            )
            for k in (*PARTS, "cash"):
                s[k + "_avg"] = 100 * (df[k] / df.equity).mean()
                s[k + "_linked"] = df[k + "_linked"].sum()
                if k != "cash":
                    s[k + "_pnl"] = df[k + "_pnl"].sum()
                    s[k + "_cost"] = df[k + "_cost"].sum()
            if name.split("_", 1)[1] in ("full", "normal", "stocks", "stocks_normal"):
                df.to_csv(OUT / f"daily-{start}-{name}.csv", index_label="date")
                pd.DataFrame(trades).to_csv(
                    OUT / f"trades-{start}-{name}.csv", index=False
                )
                if name.endswith("_full"):
                    s["lo"], s["median"], s["hi"] = spread_interval(df.equity, spy)
            curves[name] = df.equity
            metrics[name] = s
            actions.extend({"model": name, **row} for row in events)
            print(
                start,
                name,
                *(
                    round(s[k], 3)
                    for k in ["cagr", "drawdown", "stock_avg", "sector_avg", "unpriced"]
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
            OUT / "annual-quality.parquet",
            HISTORY / "quarterly.parquet",
            ARCHIVE / "reconciliation.csv",
            OUT.parent / "prices.parquet",
            *sorted(PREVIOUS.glob("equity-*.csv")),
            *sorted((OUT.parent / "continuous").glob("*.npy")),
            *sorted((OUT.parent / "holdout").glob("*.npy")),
            *sorted(Path(__file__).parent.glob("*.py")),
        ]:
            print(
                sha256(path.read_bytes()).hexdigest(),
                path.relative_to(OUT.parents[2]),
                file=f,
            )
