"""Isolated local runs. Workers only read shared memory-mapped input arrays."""

import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from v8.dynamic.model import FULL, setup
from v8.engine import book
from v8.extension.settlement import Ledger
from v8.panel import read
from v8.patient import OUT as HISTORY
from v8.research import stats
from v9.exposure.model import advance
from v9.exposure.replay import prepare
from v9.flexible.replay import SCENARIOS
from v9.leaders.model import cumulative
from v9.leaders.replay import settlements
from v10.early import early
from v10.reconcile import additions
from v11 import OUT as PREV
from v11.model import regimes
from v11.replay import snapshot as prior_snapshot
from v111.model import financials
from v112 import OUT
from v112.model import BASE, DATA, GUARD, MODELS, Allocation, Guard, supplement

YEARS = (2000, 2015)
FACTS = HISTORY / "asfiled.parquet"


def snapshot():
    code = Path(__file__).parent
    return prior_snapshot() + "".join(
        f"{sha256(p.read_bytes()).hexdigest()} {p.relative_to(code.parent)}\n"
        for p in [
            code / "model.py",
            code / "replay.py",
            code.parent / "docs/v112-protocol.md",
            FACTS,
            code.parent / "v9/leaders/model.py",
            code.parent / "v111/model.py",
            code.parent / "v8/patient/fundamentals.py",
            *[PREV / f"equity-{y}.csv" for y in YEARS],
        ]
    )


def features():
    panel = read("continuous")
    s = regimes(panel, prepare(panel), pd.read_parquet(HISTORY / "quarterly.parquet"))
    for key in ["early", "reference", "rising", "rotated", "rank"]:
        np.save(OUT / key, getattr(s, key))
    raw = pd.read_parquet(FACTS)
    filings = financials(raw)
    partial = cumulative(raw)
    np.save(OUT / "quality0", s.quality)
    np.save(OUT / f"quality{DATA}", supplement(panel, s.quality, filings, partial))
    print("Features ready", len(filings), len(partial), flush=True)


def terms():
    return settlements() | early() | additions()


def load_signals():
    def load(key):
        return np.load(OUT / f"{key}.npy", mmap_mode="r")

    common = {
        key: load(key) for key in ["early", "reference", "rising", "rotated", "rank"]
    }
    return {
        k: SimpleNamespace(**common, quality=load(f"quality{k}")) for k in [0, DATA]
    }


def inputs():
    global panel, signals, actions, controls
    panel = read("continuous")
    signals = load_signals()
    actions = terms()
    controls = {
        y: pd.read_csv(PREV / f"equity-{y}.csv", index_col=0, parse_dates=True)
        for y in YEARS
    }


def simulate(year, model, scenario):
    name = f"{model}_{scenario}"
    flags = MODELS[model]
    cost, delay, stress = SCENARIOS[scenario]
    s = signals[flags & DATA]
    p, r = setup(panel, FULL, s.rotated, cost, delay, 0 if stress else 0.9)
    p.extension_score = s.rank
    state = book()
    policy = p.patient_policy = Allocation(p, s, r.profile, flags)
    guard = Guard()
    ledger = Ledger(actions, haircut=0.05 if stress else 0)
    prior = controls[year]
    idx = np.flatnonzero(p.dates >= prior.index[0])
    dates = p.dates[idx]
    spy = pd.Series(p.c[idx, p.spy].astype(float), index=dates)
    spy = 10000 * (spy / spy.iloc[0])
    np.testing.assert_allclose(spy, prior.SPY, rtol=1e-10)
    trades = []
    rows = []
    for i in idx:
        daily = advance(p, i, state, r, ledger, int(s.reference[i]))
        hit = guard.apply(p, i, state) if flags & GUARD else False
        for t in daily:
            if t["action"] == "BUY" or t["reason"] == "correlation trim":
                t["signal"] = str(p.dates[i - delay].date())
                if t["reason"] == "leaders":
                    j = p.names.index(t["ticker"])
                    t["quality"] = s.quality[i - delay, j]
                    t["score"] = s.rank[i - delay, j]
        trades.extend(daily)
        core = stocks = 0.0
        for j, h in state["held"].items():
            if j == p.spy:
                core += h["qty"] * h["mark"]
            else:
                stocks += h["qty"] * h["mark"]
        rows.append(
            (
                state["equity"],
                state["cash"],
                core,
                stocks,
                sum(t["fee"] + t["slippage"] for t in daily),
                s.reference[i],
                hit,
                guard.remaining > 0,
                len(state["held"]) - int(p.spy in state["held"]),
            )
        )
    d = pd.DataFrame(
        rows,
        index=dates,
        columns=[
            "equity",
            "cash",
            "spy",
            "stocks",
            "costs",
            "stage",
            "hit",
            "guard",
            "positions",
        ],
    )
    pnl = sum(t["pnl"] for t in trades) + sum(
        h["qty"] * (h["mark"] - h["entry"]) for h in state["held"].values()
    )
    np.testing.assert_allclose(10000 + pnl, d.equity.iloc[-1], atol=1e-5, rtol=0)
    if model == BASE:
        np.testing.assert_allclose(
            d.equity, prior["rotate_focus_" + scenario], rtol=1e-10
        )
    previous = d.equity.shift().fillna(10000)
    gross = (d.spy + d.stocks).shift().fillna(0) * spy.pct_change().fillna(0)
    d["matched"] = 10000 * (1 + (gross - d.costs) / previous).cumprod()
    d["gross"] = 10000 * (1 + gross / previous).cumprod()
    d.to_parquet(OUT / f"daily-{year}-{name}.parquet")
    t = pd.DataFrame(trades)
    t.to_csv(OUT / f"trades-{year}-{name}.csv", index=False)
    entries = t[t.reason == "leaders"]
    a = stats(d.equity, spy, trades, d)
    a.update(
        costs=d.costs.sum(),
        orders=len(t),
        positions=d.positions.mean(),
        max_positions=d.positions.max(),
        stock_avg=100 * (d.stocks / d.equity).mean(),
        entries=len(entries),
        reports=entries.quality.count() if len(entries) else 0,
        rejected=policy.rejected,
        concentrated=sum(row[2] == 5 for row in policy.audit),
        reviews=len(policy.audit),
        resized=sum(row[4] for row in policy.audit),
        guard_days=int(d.guard.sum()),
        episodes=guard.episodes,
        trims=sum(t["reason"] == "correlation trim" for t in trades),
        unpriced=sum(row["method"] == "fallback" for row in ledger.rows),
    )
    result = {"metrics": a, "events": ledger.rows, "audit": policy.audit}
    (OUT / f"run-{year}-{name}.json").write_text(
        json.dumps(
            result, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)
        ),
        encoding="utf8",
    )
    return year, name, a["cagr"], a["drawdown"], a["unpriced"]


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "inputs.txt").write_text(snapshot(), encoding="utf8")
    features()
    with ProcessPoolExecutor(max_workers=3, initializer=inputs) as pool:
        jobs = [
            pool.submit(simulate, y, k, s)
            for k in MODELS
            for y in YEARS
            for s in ("2x", "late", "1x", "stress")
        ]
        for job in jobs:
            print(*job.result(), flush=True)


if __name__ == "__main__":
    run()
