"""V8.3. Isolated simulation with lagged index controls."""

from copy import copy
from dataclasses import replace

import numpy as np
import pandas as pd

from v7.research import uncertainty
from v8.engine import book, scores, step
from v8.extension import OUT as ARCHIVE
from v8.extension.rank import dated, enrich
from v8.extension.replay import PATIENT, PLAIN
from v8.extension.settlement import Ledger
from v8.panel import read
from v8.patient import OUT
from v8.patient.model import Policy
from v8.research import stats


def beta(p):
    r = pd.DataFrame(p.returns)
    spy = r[p.spy]
    cov = r.rolling(126, min_periods=100).cov(spy)
    return (
        cov.div(spy.rolling(126, min_periods=100).var(), axis=0)
        .fillna(1)
        .to_numpy(dtype="float32")
    )


def control(spy, weight):
    # Replicate last night's stock exposure or portfolio beta. No fees for control.
    w = weight.shift(1).fillna(0)
    return 10000 * (1 + spy.pct_change().fillna(0) * w).cumprod()


def inputs(p):
    q = (
        pd.read_parquet(OUT / "quarterly.parquet")
        .dropna(subset=["score"])
        .rename(columns={"filed": "date"})
    )
    n = pd.read_parquet(OUT / "guidance.parquet").dropna(subset=["score"])
    if p.dates[-1].year >= 2000:
        for dataset, events, life in [("reports", q, 95), ("events", n, 42)]:
            rows = events[events.symbol.isin(p.names)].copy()
            rows["i"] = p.dates.searchsorted(rows.date, side="right")
            rows = rows[(rows.i > 0) & (rows.i < len(p.dates))].copy()
            rows["effective"] = p.dates[rows.i]
            columns = {s: j for j, s in enumerate(p.names)}
            rows["eligible"] = p.valid[rows.i, rows.symbol.map(columns)]
            rows["expires"] = p.dates[np.minimum(rows.i + life - 1, len(p.dates) - 1)]
            rows.to_parquet(OUT / (dataset + "-audit.parquet"), index=False)
    n = n.groupby(["symbol", "date"], as_index=False).score.mean()
    growth = dated(p, q, 95, 1)
    strength = dated(p, q.assign(score=q.strength), 95, 1)
    events = dated(p, n, 42, 1)
    price = np.array(
        [scores(p, i, PLAIN) for i in range(len(p.dates))], dtype="float32"
    )
    financial = enrich(price, {"financial": growth})
    news = enrich(price, {"news": events})
    full = enrich(price, {"financial": growth, "news": events})
    return financial, news, full, strength, growth, events


def configurations(p):
    financial, news, full, strength, growth, events = inputs(p)
    cases = {
        "Patient": (PATIENT, None, None, None),
        "Patient price": (PLAIN, None, None, None),
    }
    for pct in (0.7, 0.8, 0.9):
        cases[f"Core {pct:.0%}"] = (PLAIN, pct, None, None)
    cases["Growth"] = (PLAIN, 0.8, financial, None)
    cases["Winners"] = (PLAIN, 0.8, None, strength)
    cases["News"] = (PLAIN, 0.8, news, None)
    cases["Growth + winners"] = (PLAIN, 0.8, financial, strength)
    cases["Growth + news"] = (PLAIN, 0.8, full, None)
    for name, pct in [
        ("V8.3", 0.8),
        ("V8.3 70%", 0.7),
        ("V8.3 90%", 0.9),
        ("V8.3 dynamic", 0),
    ]:
        cases[name] = (PLAIN, pct, full, strength)
    cases["Dynamic price"] = (PLAIN, 0, None, None)
    for name in (
        "V8.3",
        "Patient",
        "V8.3 dynamic",
        "Dynamic price",
        "V8.3 70%",
        "V8.3 90%",
    ):
        r, pct, sc, w = cases[name]
        cases[name + " 2x"] = (replace(r, cost=2), pct, sc, w)
    for k, r in [
        ("late", replace(PLAIN, delay=2)),
        ("zero", replace(PLAIN, recovery=0)),
        ("mark", replace(PLAIN, recovery=1)),
        ("free", replace(PLAIN, cost=0)),
    ]:
        cases["V8.3 " + k] = (r, 0.8, full, strength)
        if k in ("free", "late"):
            cases["V8.3 dynamic " + k] = (r, 0, full, strength)
    return cases, growth, events


def simulate(panel, idx, terms, betas, spec):
    rules, core, score, strength = spec
    p = copy(panel)
    policy = Policy(core, strength) if core is not None else None
    if policy is not None:
        p.patient_policy = policy
    if score is not None:
        p.extension_score = score
    state = book()
    ledger = Ledger(terms)
    trades = []
    data = []
    for i in idx:
        trades.extend(step(p, i, state, rules, settlements=ledger))
        equity = state["equity"]
        risk = 0.0
        index = 0.0
        for j, h in state["held"].items():
            w = h["mark"] * h["qty"] / equity
            risk += betas[i, j] * w
            if j == p.spy:
                index = w
        data.append((equity, state["cash"], 1 - state["cash"] / equity, risk, index))
    pnl = sum(t["pnl"] for t in trades) + sum(
        h["qty"] * (h["mark"] - h["entry"]) for h in state["held"].values()
    )
    if abs(10000 + pnl - state["equity"]) > 1e-5:
        raise ValueError("P&L mismatch")
    df = pd.DataFrame(
        data, index=p.dates[idx], columns=["equity", "cash", "weight", "risk", "core"]
    )
    return df, trades, ledger.rows, policy.reviews if policy else []


def evaluate(p, start, cases, terms, betas):
    idx = np.flatnonzero(p.dates.year >= start)
    spy = pd.Series(p.c[idx, p.spy].astype(float), index=p.dates[idx])
    spy = 10000 * spy / spy.iloc[0]
    summary = {"SPY": stats(spy, spy)}
    curves = {"SPY": spy}
    actions = []
    for name, spec in cases.items():
        df, trades, rows, reviews = simulate(p, idx, terms, betas, spec)
        s = stats(df.equity, spy, trades, df)
        s["costs"] = s["fees"] + s["slippage"]
        s["core"] = 100 * df.core.mean()
        s["unpriced"] = sum(x["method"] == "fallback" for x in rows)
        s["kept"] = sum(x[-1] for x in reviews)
        actions.extend({"model": name, **row} for row in rows)
        curves[name] = df.equity
        prefix = "dynamic-" if name == "V8.3 dynamic" else ""
        for col, label in [("weight", "Exposure"), ("risk", "Beta")]:
            ref = control(spy, df[col])
            s["vs_" + col] = 100 * (df.equity.iloc[-1] - ref.iloc[-1]) / 10000
            if name in ("V8.3", "V8.3 dynamic"):
                curves[prefix + label] = ref
                summary[prefix + label] = stats(ref, spy)
                s["avg_" + col] = df[col].mean()
                df[label] = ref
        if name in ("V8.3", "V8.3 dynamic"):
            for bench in ("SPY", "Exposure", "Beta"):
                lo, _, hi = uncertainty(
                    df.equity, spy if bench == "SPY" else df[bench]
                )["annual_mean_spread_p05_p50_p95"]
                s[bench + "_lo"] = lo
                s[bench + "_hi"] = hi
            df.to_csv(OUT / f"{prefix}daily-{start}.csv", index_label="date")
            pd.DataFrame(trades).to_csv(
                OUT / f"{prefix}trades-{start}.csv", index=False
            )
            pd.DataFrame(
                reviews, columns=["i", "index_target", "eligible", "kept"]
            ).assign(date=lambda t: p.dates[t.i]).to_csv(
                OUT / f"{prefix}reviews-{start}.csv", index=False
            )
        summary[name] = s
        print(
            start,
            name,
            round(s["net"], 2),
            round(s["drawdown"], 2),
            s["unpriced"],
            s["kept"],
            flush=True,
        )
    frame = pd.DataFrame(curves)
    table = pd.DataFrame(summary).T
    table["final"] = frame.iloc[-1]
    rolling = frame.pct_change(252).dropna()
    table["win252"] = rolling.gt(rolling.SPY, axis=0).mean() * 100
    frame.to_csv(OUT / f"equity-{start}.csv", index_label="date")
    table.to_csv(OUT / f"metrics-{start}.csv", index_label="model")
    pd.DataFrame(actions).to_csv(OUT / f"actions-{start}.csv", index=False)
    return table


def run(tag):
    OUT.mkdir(exist_ok=True, parents=True)
    p = read(tag)
    terms = (
        pd.read_csv(
            ARCHIVE / "reconciliation.csv", parse_dates=["last_date", "mark_date"]
        )
        .set_index("ticker")
        .to_dict("index")
    )
    cases, growth, events = configurations(p)
    betas = beta(p)
    if tag == "continuous":
        coverage = []
        for year in range(2000, 2027):
            sel = p.dates.year == year
            coverage.append(
                (
                    year,
                    p.valid[sel].sum(),
                    np.isfinite(growth[sel]).sum(),
                    np.isfinite(events[sel]).sum(),
                )
            )
        pd.DataFrame(coverage, columns=["year", "eligible", "growth", "events"]).to_csv(
            OUT / "coverage.csv", index=False
        )
    for start in [1996] if tag == "holdout" else [2000, 2015, 2024]:
        result = evaluate(p, start, cases, terms, betas)
        prev = pd.read_csv(ARCHIVE / f"metrics-{start}.csv", index_col=0)
        for name in ("SPY", "Patient", "Patient price"):
            if name in prev.index:
                np.testing.assert_allclose(
                    result.loc[name, "net"], prev.loc[name, "net"], atol=1e-4
                )


if __name__ == "__main__":
    run("holdout")
    run("continuous")
