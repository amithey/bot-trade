"""Offline V8.6 factorial controls and paired annual simulations."""

from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np
import pandas as pd

from v8.adaptive import OUT
from v8.adaptive.features import features
from v8.adaptive.model import Leaders, levels, transition
from v8.dynamic.model import FULL, leaders, setup
from v8.engine import book
from v8.extension import OUT as ARCHIVE
from v8.extension.settlement import Ledger
from v8.panel import read
from v8.patient import OUT as PREV
from v8.patient.replay import control
from v8.research import stats
from v8.resilient import OUT as BASE
from v8.resilient.replay import additional_terms, spread_interval


@dataclass(frozen=True)
class Case:
    rank: str = "learn_extended"
    guard: str = "early"
    tilt: bool = True
    cost: int = 2
    delay: int = 1
    stress: bool = False


def cases():
    a = Case()
    b = Case("base", "off", False)
    return {
        "Selection": replace(b, cost=1),
        "Selection 2x": b,
        "Stages": replace(b, guard="slow"),
        "Recovery": replace(b, guard="early"),
        "Reports": replace(b, rank="extended"),
        "Leaders": replace(b, tilt=True),
        "Walk": replace(b, rank="learn_base"),
        "No guard": replace(a, guard="off"),
        "Slow": replace(a, guard="slow"),
        "Original reports": replace(a, rank="learn_base"),
        "Equal": replace(a, tilt=False),
        "Static": replace(a, rank="extended"),
        "V8.6": replace(a, cost=1),
        "V8.6 2x": a,
        "Delayed": replace(a, delay=2),
        "Haircut": replace(a, stress=True),
    }


def simulate(panel, idx, mask, data, regimes, terms, spec):
    p, r = setup(panel, FULL, mask, spec.cost, spec.delay, 0 if spec.stress else 0.9)
    p.extension_score = data[spec.rank]
    stages = regimes[spec.guard]
    if spec.tilt:
        quality = data["business" if spec.rank.endswith("extended") else "old"]
        p.patient_policy = Leaders(p, quality, r.profile, stages)
    ledger = Ledger(terms, haircut=0.05 if spec.stress else 0)
    state = book()
    trades = []
    rows = []
    for i in idx:
        trades.extend(transition(p, i, state, r, ledger, int(stages[i])))
        h = state["held"].get(p.spy)
        core = h["qty"] * h["mark"] / state["equity"] if h else 0
        rows.append(
            (state["equity"], state["cash"], core, int(stages[i]), len(state["held"]))
        )
    pnl = sum(t["pnl"] for t in trades) + sum(
        h["qty"] * (h["mark"] - h["entry"]) for h in state["held"].values()
    )
    np.testing.assert_allclose(pnl + 10000, state["equity"], atol=1e-5, rtol=0)
    df = pd.DataFrame(
        rows,
        index=p.dates[idx],
        columns=["equity", "cash", "core", "stage", "positions"],
    )
    df["weight"] = 1 - df.cash / df.equity
    if df.cash.min() < -1e-5 or not np.isfinite(df.to_numpy()).all():
        raise ValueError("invalid portfolio")
    tilts = [
        (p.dates[i], p.names[j], w, extra)
        for i, j, w, extra in getattr(p.patient_policy, "tilts", [])
    ]
    return df, trades, ledger.rows, tilts


def merger_estimates():
    # Standard Forest election using the filing's cash-in-lieu reference
    # price. Broadcom uses the cash choice, subject to possible proration.
    rows = [
        (
            "FRX-201406",
            "2014-06-30",
            "2014-07-01",
            99.0,
            26.04 + 0.3306 * 219,
            "https://www.sec.gov/Archives/edgar/data/1578845/000119312514259548/d750228d8k.htm",
        ),
        (
            "BRCM-201601",
            "2016-01-29",
            "2016-02-01",
            54.67,
            54.50,
            "https://www.sec.gov/Archives/edgar/data/1054374/000105437416000152/edgar.xml",
        ),
    ]
    return {
        ticker: {
            "usable": True,
            "last_date": pd.Timestamp(last_day),
            "mark_date": pd.Timestamp(day),
            "last": price,
            "value": value,
            "method": "election estimate",
            "source": source,
        }
        for ticker, last_day, day, price, value, source in rows
    }


def run(tag, starts):
    OUT.mkdir(exist_ok=True, parents=True)
    p = read(tag)
    data = features(p)
    for key in ["base", "extended"]:
        audit = data["audit_" + key]
        if not audit.empty:
            if not (audit.last_label < audit.predict_from).all():
                raise ValueError("future outcomes in training")
            audit.to_csv(OUT / f"training-{tag}-{key}.csv", index=False)
    mask = leaders(p)
    regimes = {
        "off": np.zeros(len(p.dates), int),
        "early": levels(p, True),
        "slow": levels(p, False),
    }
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
        prev = pd.read_csv(BASE / f"equity-{start}.csv", index_col=0, parse_dates=True)
        pd.testing.assert_index_equal(spy.index, prev.index, check_names=False)
        np.testing.assert_allclose(spy, prev.SPY, rtol=1e-10)
        curves = {"SPY": spy, "V8.4 2x": prev["V8.4 2x"], "V8.5 2x": prev["V8.5 2x"]}
        metrics = {k: stats(v, spy) for k, v in curves.items()}
        actions = []
        coverage = data["coverage"][idx]
        counts = (
            100 * np.bincount(coverage[p.valid[idx]], minlength=4) / p.valid[idx].sum()
        )
        print("coverage", start, counts, flush=True)
        for name, spec in cases().items():
            df, trades, rows, tilts = simulate(p, idx, mask, data, regimes, terms, spec)
            if name.startswith("Selection"):
                np.testing.assert_allclose(df.equity, prev[name], rtol=1e-10)
            actions.extend({"model": name, **row} for row in rows)
            s = stats(df.equity, spy, trades, df)
            s.update(
                costs=s["fees"] + s["slippage"],
                unpriced=sum(x["method"] == "fallback" for x in rows),
                trims=sum(t["reason"] == "crisis trim" for t in trades),
                tilts=len(tilts),
                old=counts[1],
                quarter=counts[2],
                annual=counts[3],
                guard_days=int((df.stage > 0).sum()),
            )
            curves[name] = df.equity
            metrics[name] = s
            if name in ("V8.6", "V8.6 2x"):
                suffix = "-2x" if spec.cost == 2 else ""
                df.to_csv(OUT / f"daily-{start}{suffix}.csv", index_label="date")
                pd.DataFrame(trades).to_csv(
                    OUT / f"trades-{start}{suffix}.csv", index=False
                )
                pd.DataFrame(
                    tilts, columns=["date", "ticker", "before", "extra"]
                ).to_csv(OUT / f"tilts-{start}{suffix}.csv", index=False)
                key = "Matched" + (" 2x" if spec.cost == 2 else "")
                curves[key] = control(spy, df.weight)
                metrics[key] = stats(curves[key], spy)
                s["lo"], s["median"], s["hi"] = spread_interval(df.equity, spy)
            print(
                start,
                name,
                *(
                    round(s[k], 3)
                    for k in [
                        "net",
                        "cagr",
                        "drawdown",
                        "unpriced",
                        "tilts",
                        "guard_days",
                    ]
                ),
                flush=True,
            )
        e = pd.DataFrame(curves)
        m = pd.DataFrame(metrics).T
        m["final"] = e.iloc[-1]
        m["edge"] = m.cagr - m.loc["SPY", "cagr"]
        annual = e.pct_change(252).dropna()
        m["win252"] = 100 * annual.gt(annual.SPY, axis=0).mean()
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
            PREV / "quarterly.parquet",
            PREV / "asfiled.parquet",
            ARCHIVE / "reconciliation.csv",
            OUT.parent / "prices.parquet",
            *sorted(BASE.glob("equity-*.csv")),
            *sorted((OUT.parent / "continuous").glob("*.npy")),
            *sorted((OUT.parent / "holdout").glob("*.npy")),
        ]:
            print(
                sha256(path.read_bytes()).hexdigest(),
                path.relative_to(OUT.parent),
                file=f,
            )
