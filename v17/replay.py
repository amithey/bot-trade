"""Isolated local runs. Workers only read shared memory-mapped input arrays."""

import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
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
from v9.exposure.model import advance
from v9.model import estimate
from v12 import OUT as PREV
from v12.model import CORE, TILT, Allocation, weight_lookup
from v12.replay import FIELDS, load_signals, terms
from v12.replay import snapshot as prior_snapshot
from v14 import OUT as DATA
from v15 import OUT as CONTROL
from v15.model import SCALE, WIN, Manager
from v17 import OUT
from v17.model import (
    BASE,
    CARRY,
    MODELS,
    RATES,
    WALK,
    Recovery,
    cash_base,
    data,
    freeze,
    overlay,
)
from v17.walk import fit_schedule, settings
from v122.model import enforce_slots, schedule
from v122.replay import SCENARIOS as CLOCKS
from v123.model import calendar

SCENARIOS = CLOCKS | {"gross": (0, 1, 1, False)}
YEARS = (2000, 2015)


def snapshot():
    code = Path(__file__).parent
    return prior_snapshot() + "".join(
        f"{sha256(p.read_bytes()).hexdigest()} {p.relative_to(code.parent)}\n"
        for p in [
            code / "model.py",
            RATES,
            code.parent / "v15/model.py",
            code.parent / "v14/model.py",
            code.parent / "v123/model.py",
            ROOT / "prices.parquet",
            code / "walk.py",
            code.parent / "v13/features.py",
            DATA / "breakout.npy",
            code.parent / "v122/model.py",
            code.parent / "v122/replay.py",
            code.parent / "v9/model.py",
            code.parent / "v9/leaders/model.py",
            *[CONTROL / f"equity-{y}.csv" for y in YEARS],
            *[PREV / f"{key}.npy" for key in FIELDS],
            code / "replay.py",
            code.parent / "docs/v17-protocol.md",
            code.parent / "v8/engine.py",
            code.parent / "v8/dynamic/model.py",
            code.parent / "v8/resilient/model.py",
            code.parent / "v11/model.py",
            code.parent / "v12/model.py",
            OUT / "forecast.csv",
            code.parent / "v8/adaptive/model.py",
            code.parent / "v9/exposure/model.py",
            *[PREV / f"equity-{y}.csv" for y in YEARS],
        ]
    )


def inputs():
    global rates, sigma, panel, signals, actions, controls, weights
    panel = read("continuous")
    rates, sigma = data(panel)
    signals = load_signals()
    signals.score = signals.rank + np.load(DATA / "breakout.npy", mmap_mode="r")
    signals.gaps = calendar(panel.dates)
    signals.forecast = {
        int(y): z.expected_excess.to_numpy()
        for y, z in pd.read_csv(OUT / "forecast.csv").groupby("year")
    }
    weights = weight_lookup(panel)
    actions = terms()
    controls = {
        y: pd.read_csv(CONTROL / f"equity-{y}.csv", index_col=0, parse_dates=True)
        for y in YEARS
    }


def simulate(year, model, scenario):
    name = f"{model}_{scenario}"
    flags = settings(model, panel.dates)
    cost, delay, sell, stress = SCENARIOS[scenario]
    s = copy(signals)
    execution = Manager(signals)
    s.rank = signals.score
    p, r = setup(panel, FULL, s.rotated, cost, max(delay, sell), 0 if stress else 0.9)
    state = book()
    p.extension_score = s.rank
    execution.mode = SCALE | WIN
    recovery = Recovery()
    free = 0.0
    policy = p.patient_policy = Allocation(p, s, r.profile, CORE | TILT, weights)
    ledger = Ledger(actions, haircut=0.05 if stress else 0)
    prior = controls[year]
    idx = np.flatnonzero(p.dates >= prior.index[0])
    dates = p.dates[idx]
    spy = pd.Series(p.c[idx, p.spy].astype(float), index=dates)
    spy = 10000 * (spy / spy.iloc[0])
    np.testing.assert_allclose(spy, prior.SPY, rtol=1e-10)
    trades = []
    rows = []
    blocked = 0
    capacity = 0
    tickets = {}
    origins = {}
    expired = []
    for i in idx:
        config = int(flags[i]) if model == WALK else flags
        interest = free * rates[i]
        state["cash"] += interest
        stage = int(policy.stages[i])
        queue = state["queue"]
        if len(queue) == r.delay and queue[0]:
            for j in enforce_slots(state, queue[0], p.spy, p.o[i]):
                ticket = tickets.pop((i, j))
                if ticket[2] == "leaders":
                    execution.shortfall(j, origins.pop((i, j)), 0.0, i)
                capacity += 1
        due = queue[0].copy() if len(queue) == r.delay else {}
        daily = advance(p, i, state, r, ledger, stage)
        for t in daily:
            if t["reason"] == "missing settlement":
                continue
            j = p.names.index(t["ticker"])
            signal, qty, why = tickets.pop((i, j))
            if why != t["reason"] or (qty > 0) != (t["action"] == "BUY"):
                raise ValueError("order mismatch")
            due.pop(j)
            t["signal"] = str(p.dates[signal].date())
            t["requested_qty"] = abs(qty)
            if (i, j) in origins:
                origin = origins.pop((i, j))
                t["origin"] = origin
                if why == "leaders":
                    execution.shortfall(j, origin, t["qty"], i)
                else:
                    execution.intents[origin]["retried"] = t["qty"]
            if t["action"] == "BUY" and j != p.spy:
                execution.bought(i, j, why, state["held"][j], t.get("origin"))
            if t["action"] == "BUY" and t["reason"] in (
                "leaders",
                "retry entry",
                "retry add",
            ):
                t["quality"] = s.quality[i - delay, j]
                t["score"] = s.rank[i - delay, j]
                proxy = policy.weights(i - delay)[j]
                h = state["held"][j]
                spy_h = state["held"].get(p.spy)
                index_value = spy_h["mark"] * spy_h["qty"] if spy_h else 0.0
                t["estimated_index"] = proxy
                t["direct"] = h["qty"] * h["mark"] / state["equity"]
                t["active"] = t["direct"] - proxy * (1 - index_value / state["equity"])
                t["leader"] = bool(t["score"] >= 80 and p.rs[i - delay, j] >= 80)
        for j in due:
            signal, qty, why = tickets.pop((i, j))
            origin = origins.pop((i, j), None)
            if why == "leaders":
                execution.shortfall(j, origin, 0.0, i)
                expired.append(
                    [
                        str(p.dates[i].date()),
                        p.names[j],
                        state["cash"],
                        bool(np.isfinite(p.o[i, j])),
                        bool(
                            state["pause"] or state["emergency"] or j in state["cool"]
                        ),
                    ]
                )
        links = execution.plan(p, i, state, r, stage)
        cap, limit, slow, adjusted = overlay(
            p, i, state, config, stage, sigma[i], recovery
        )
        new = state["queue"][-1].copy()
        blocked += schedule(state, p.spy, delay, sell)
        for j, (qty, why, _) in new.items():
            if any(j in batch for batch in state["queue"]):
                key = (i + (delay if qty > 0 else sell), j)
                tickets[key] = (i, qty, why)
                if j in links:
                    origins[key] = links[j]
            elif why == "leaders":
                execution.shortfall(j, links[j], 0.0, i + delay)
        free = cash_base(p, i, state, cost) if config & CARRY else 0.0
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
                stage,
                s.reference[i],
                config,
                interest,
                free,
                cap,
                limit,
                slow,
                int(adjusted),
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
            "reference",
            "config",
            "interest",
            "free",
            "core_cap",
            "total_cap",
            "ramp",
            "adjusted",
            "positions",
        ],
    )
    pnl = sum(t["pnl"] for t in trades) + sum(
        h["qty"] * (h["mark"] - h["entry"]) for h in state["held"].values()
    )
    np.testing.assert_allclose(
        10000 + pnl + d.interest.sum(), d.equity.iloc[-1], atol=1e-5, rtol=0
    )
    if model == BASE:
        np.testing.assert_allclose(d.equity, prior["scale_win_" + scenario], rtol=1e-10)
    previous = d.equity.shift().fillna(10000)
    gross = (d.spy + d.stocks).shift().fillna(0) * spy.pct_change().fillna(0)
    gross += d.interest
    d["matched"] = 10000 * (1 + (gross - d.costs) / previous).cumprod()
    d["gross"] = 10000 * (1 + gross / previous).cumprod()
    d.to_parquet(OUT / f"daily-{year}-{name}.parquet")
    t = pd.DataFrame(trades)
    t.to_csv(OUT / f"trades-{year}-{name}.csv", index=False)
    entries = t[t.reason.isin(["leaders", "retry entry"])]
    intents = pd.DataFrame(execution.intents)
    intents.to_csv(OUT / f"intents-{year}-{name}.csv", index=False)
    pd.DataFrame(
        execution.swaps,
        columns=["date", "old", "new", "old_edge", "new_edge", "outcome"],
    ).to_csv(OUT / f"swaps-{year}-{name}.csv", index=False)
    pd.DataFrame(
        execution.events,
        columns=["signal", "ticker", "reason", "price", "stop", "initial", "qty"],
    ).to_csv(OUT / f"events-{year}-{name}.csv", index=False)
    a = stats(d.equity, spy, trades, d)
    a.update(
        interest=d.interest.sum(),
        limited=d.adjusted.sum(),
        ramp_days=d.ramp.lt(1).sum(),
        breaches=int(
            (
                (d.spy > d.equity * (d.core_cap + 0.02))
                | ((d.spy + d.stocks) > d.equity * (d.total_cap + 0.02))
            ).sum()
        ),
        scaled=execution.scaled,
        buffered=execution.buffered,
        staged=int((t.reason == "stage add").sum()),
        winners=int((t.reason == "winner add").sum()),
        deferred=sum(row[2] == "deferred stop" for row in execution.events),
        traded_pct=100
        * (t.qty * t.fill).sum()
        / d.equity.mean()
        / ((dates[-1] - dates[0]).days / 365.25),
        costs=d.costs.sum(),
        orders=len(t),
        positions=d.positions.mean(),
        max_positions=d.positions.max(),
        stock_avg=100 * (d.stocks / d.equity).mean(),
        entries=len(entries),
        blocked=blocked,
        capacity=capacity,
        expired=len(expired),
        empty=sum(
            cash <= 1.01 and quoted and not paused
            for _, _, cash, quoted, paused in expired
        ),
        decisions=len(intents),
        retried=int((intents.retried > 0).sum()),
        recovered=int(((intents.filled == 0) & (intents.retried > 0)).sum()),
        missed=int(((intents.filled + intents.retried) == 0).sum()),
        order_fill=100
        * ((intents.filled + intents.retried) / intents.requested).mean(),
        reserved=execution.savings,
        swaps=len(execution.swaps),
        retained=sum(z[-1] == "retain" for z in execution.swaps),
        reports=entries.quality.count() if len(entries) else 0,
        reviews=len(policy.audit),
        kept=sum(row[2] for row in policy.audit),
        raised=sum(row[3] for row in policy.audit),
        defensive=int((d.stage > 0).sum()),
        refills=sum(t["reason"] == "continuous core" for t in trades),
        core_avg=100 * (d.spy / d.equity).mean(),
        leaders=int(entries.leader.eq(True).sum()),
        overweight=int((entries.leader.eq(True) & entries.active.gt(0)).sum()),
        exits=int(t.closed.sum()),
        unpriced=sum(row["method"] == "fallback" for row in ledger.rows),
    )
    result = {
        "metrics": a,
        "events": ledger.rows,
        "audit": policy.audit,
        "expired": expired,
    }
    (OUT / f"run-{year}-{name}.json").write_text(
        json.dumps(
            result, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)
        ),
        encoding="utf8",
    )
    return year, name, a["cagr"], a["drawdown"], a["unpriced"]


def run():
    OUT.mkdir(parents=True, exist_ok=True)

    freeze(read("continuous").dates)
    _, forecast = estimate(read("continuous"), load_signals().rank)
    forecast.to_csv(OUT / "forecast.csv", index=False)
    (OUT / "inputs.txt").write_text(snapshot(), encoding="utf8")
    with ProcessPoolExecutor(max_workers=3, initializer=inputs) as pool:
        for variants in [[BASE], [k for k in MODELS if k != BASE]]:
            jobs = [
                pool.submit(simulate, y, k, s)
                for k in variants
                for y in YEARS
                for s in SCENARIOS
            ]
            for job in jobs:
                print(*job.result(), flush=True)
        fit_schedule(
            pd.read_csv(CONTROL / "equity-2000.csv", index_col=0, parse_dates=True)
        )
        for job in [
            pool.submit(simulate, y, WALK, s) for y in YEARS for s in SCENARIOS
        ]:
            print(*job.result(), flush=True)


if __name__ == "__main__":
    run()
