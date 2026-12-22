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
from v9.leaders.replay import settlements
from v9.model import estimate
from v10.early import early
from v10.reconcile import additions
from v11 import OUT as PREV
from v11.model import regimes
from v11.replay import snapshot as prior_snapshot
from v111 import OUT
from v111.model import (
    BASE,
    DATA,
    MODELS,
    STABLE,
    Allocation,
    combine,
    financials,
    smooth,
)

YEARS = (2000, 2015)
FACTS = HISTORY / "asfiled.parquet"


def snapshot():
    code = Path(__file__).parent
    return prior_snapshot() + "".join(
        f"{sha256(p.read_bytes()).hexdigest()} {p.relative_to(code.parent)}\n"
        for p in [
            code / "model.py",
            code / "replay.py",
            code.parent / "docs/v111-protocol.md",
            FACTS,
            code.parent / "v9/leaders/model.py",
            code.parent / "v9/model.py",
            code.parent / "v8/patient/fundamentals.py",
            *[PREV / f"equity-{y}.csv" for y in YEARS],
        ]
    )


def features():
    panel = read("continuous")
    s = regimes(panel, prepare(panel), pd.read_parquet(HISTORY / "quarterly.parquet"))
    for key in ["early", "reference", "rising", "rotated"]:
        np.save(OUT / key, getattr(s, key))
    filings = financials(pd.read_parquet(FACTS))
    filings.to_parquet(OUT / "reports.parquet", index=False)
    for flag, q in [(0, s.quality), (DATA, combine(panel, filings, s.quality))]:
        np.save(OUT / f"quality{flag}", q)
        raw = (
            np.where(np.isfinite(q), 0.85 * s.rank + 0.15 * q, s.rank)
            if flag
            else s.rank
        )
        stable, steady = smooth(panel, raw)
        np.save(OUT / f"steady{flag}", steady)
        for k, rank in [(flag, raw), (flag | STABLE, stable)]:
            np.save(OUT / f"rank{k}", rank)
            _, audit = estimate(panel, rank)
            audit.to_csv(OUT / f"estimate{k}.csv", index=False)
    print("Features ready", len(filings), flush=True)


def terms():
    return settlements() | early() | additions()


def load_signals():
    def load(key):
        return np.load(OUT / f"{key}.npy", mmap_mode="r")

    common = {key: load(key) for key in ["early", "reference", "rising", "rotated"]}
    result = {}
    for k in (0, DATA, STABLE, DATA | STABLE):
        d = pd.read_csv(OUT / f"estimate{k}.csv")
        result[k] = SimpleNamespace(
            **common,
            rank=load(f"rank{k}"),
            steady=load(f"steady{k & DATA}"),
            quality=load(f"quality{k & DATA}"),
            expected={y: b.expected_excess.to_numpy() for y, b in d.groupby("year")},
        )
    return result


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
    spec = MODELS[model]
    cost, delay, stress = SCENARIOS[scenario]
    s = signals[spec.flags & (DATA | STABLE)]
    p, r = setup(panel, FULL, s.rotated, cost, delay, 0 if stress else 0.9)
    p.extension_score = s.rank
    state = book()
    policy = p.patient_policy = Allocation(p, s, state, r, spec)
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
        for t in daily:
            if t["action"] == "BUY":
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
                len(state["held"]) - int(p.spy in state["held"]),
            )
        )
    d = pd.DataFrame(
        rows,
        index=dates,
        columns=["equity", "cash", "spy", "stocks", "costs", "stage", "positions"],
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
        unstable=policy.unstable,
        retained=sum(row[-1] == "retain" for row in policy.swap.audit),
        unpriced=sum(row["method"] == "fallback" for row in ledger.rows),
    )
    result = {"metrics": a, "events": ledger.rows, "audit": policy.swap.audit}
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
