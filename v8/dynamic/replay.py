"""Factorial V8.4 comparisons, identical execution assumptions for each run."""

from itertools import product

import numpy as np
import pandas as pd

from v7.research import uncertainty
from v8.dynamic import OUT
from v8.dynamic.model import FULL, NAMES, advance, leaders, setup
from v8.engine import book
from v8.extension import OUT as ARCHIVE
from v8.extension.settlement import Ledger
from v8.panel import read
from v8.patient import OUT as PREV
from v8.patient.replay import beta, control
from v8.research import stats


def simulation(panel, idx, mask, betas, terms, flags, cost, delay=1, recovery=0.9):
    p, r = setup(panel, flags, mask, cost, delay, recovery)
    state = book()
    ledger = Ledger(terms)
    trades = []
    rows = []
    for i in idx:
        trades.extend(advance(p, i, state, r, flags, ledger))
        equity = state["equity"]
        risk = core = 0.0
        for j, h in state["held"].items():
            weight = h["mark"] * h["qty"] / equity
            risk += weight * betas[i, j]
            if j == p.spy:
                core = weight
        rows.append((equity, state["cash"], risk, core))
    pnl = sum(t["pnl"] for t in trades) + sum(
        h["qty"] * (h["mark"] - h["entry"]) for h in state["held"].values()
    )
    if not np.isclose(pnl + 10000, state["equity"], atol=0.00001, rtol=0):
        raise ValueError("inconsistent book")
    df = pd.DataFrame(
        rows, index=p.dates[idx], columns=["equity", "cash", "risk", "core"]
    )
    df["weight"] = 1 - df.cash / df.equity
    return df, trades, ledger.rows


def run(tag):
    p = read(tag)
    mask = leaders(p)
    betas = beta(p)
    terms = (
        pd.read_csv(
            ARCHIVE / "reconciliation.csv", parse_dates=["mark_date", "last_date"]
        )
        .set_index("ticker")
        .to_dict("index")
    )
    OUT.mkdir(exist_ok=True, parents=True)
    for start in [1996] if tag == "holdout" else [2000, 2015, 2024]:
        idx = np.flatnonzero(p.dates.year >= start)
        spy = pd.Series(p.c[idx, p.spy].astype(float), index=p.dates[idx])
        spy = spy / spy.iloc[0] * 10000
        curves = {"SPY": spy}
        summary = {"SPY": stats(spy, spy)}
        actions = []
        cases = {
            NAMES[k] + (" 2x" if cost == 2 else ""): (k, cost)
            for k, cost in product(range(8), [1, 2])
        }
        cases.update(
            {
                "V8.4 late": (FULL, 1, 2),
                "V8.4 late 2x": (FULL, 2, 2),
                "V8.4 free": (FULL, 0),
                "V8.4 zero": (FULL, 1, 1, 0),
                "V8.4 mark": (FULL, 1, 1, 1),
            }
        )
        for name, spec in cases.items():
            if tag == "holdout" and spec[0] & 1 and name.startswith("Sectors"):
                continue
            df, trades, rows = simulation(p, idx, mask, betas, terms, *spec)
            actions.extend({"model": name, **r} for r in rows)
            curves[name] = df.equity
            s = stats(df.equity, spy, trades, df)
            s["adds"] = sum(t["reason"].startswith("pyramid") for t in trades)
            s["sweeps"] = sum(t["reason"] == "invest excess cash" for t in trades)
            s["costs"] = s["fees"] + s["slippage"]
            s["core"] = 100 * df.core.mean()
            s["unpriced"] = sum(t["method"] == "fallback" for t in rows)
            for key, label in [("weight", "Exposure"), ("risk", "Beta")]:
                ref = control(spy, df[key])
                s["vs_" + key] = (df.equity.iloc[-1] - ref.iloc[-1]) / 100
                if name in ("V8.4", "V8.4 2x"):
                    bench = label + name[4:]
                    summary[bench] = stats(ref, spy)
                    curves[bench] = ref
            if name in ("V8.4", "V8.4 2x"):
                suffix = "-2x" if name.endswith("2x") else ""
                df.to_csv(OUT / f"daily-{start}{suffix}.csv", index_label="date")
                pd.DataFrame(trades).to_csv(
                    OUT / f"trades-{start}{suffix}.csv", index=False
                )
                lo, _, hi = uncertainty(df.equity, spy)[
                    "annual_mean_spread_p05_p50_p95"
                ]
                s.update(lo=lo, hi=hi)
            summary[name] = s
            print(
                start,
                name,
                round(s["net"], 2),
                s["unpriced"],
                s["adds"],
                s["sweeps"],
                flush=True,
            )
        equity = pd.DataFrame(curves)
        metrics = pd.DataFrame(summary).T
        metrics["final"] = equity.iloc[-1]
        rolling = equity.pct_change(252).dropna()
        metrics["win252"] = rolling.gt(rolling.SPY, axis=0).mean() * 100
        prev = pd.read_csv(PREV / f"metrics-{start}.csv", index_col=0)
        for key in ("SPY", "Dynamic price", "Dynamic price 2x"):
            np.testing.assert_allclose(
                metrics.loc[key, "net"], prev.loc[key, "net"], atol=0.00001, rtol=0
            )
        metrics.to_csv(OUT / f"metrics-{start}.csv", index_label="model")
        equity.to_csv(OUT / f"equity-{start}.csv", index_label="date")
        pd.DataFrame(actions).to_csv(OUT / f"actions-{start}.csv", index=False)


if __name__ == "__main__":
    run("continuous")
    run("holdout")
