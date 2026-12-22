"""Post-hoc sensitivity. Charge 2x but keep the regular 1.5% buy threshold."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from v8.dynamic.model import FULL, setup
from v8.engine import book
from v8.extension.settlement import Ledger
from v8.panel import read
from v8.research import stats
from v8.rotation.report import gate
from v9.exposure import OUT, model, replay
from v9.exposure.model import BAND, MODELS


def fixed_adjust(p, i, state, cost, policy):
    # Apply the regular minimum after fee-aware sizing, all other rules intact.
    if not policy.flags & BAND:
        return model.adjust(p, i, state, cost, policy)
    orders = state["queue"][-1]
    if (
        state["pause"]
        or state["emergency"]
        or state.get("restore")
        or p.spy in state["cool"]
        or any(p.spy in b for b in state["queue"][:-1])
    ):
        return
    old = orders.get(p.spy)
    if old and old[1] not in ("core", "invest excess cash"):
        return
    if old and old[0] < 0:
        return model.adjust(p, i, state, cost, policy)
    flags = policy.flags
    try:
        policy.flags = flags & ~BAND
        model.adjust(p, i, state, cost, policy)
    finally:
        policy.flags = flags
    q = orders.get(p.spy, (0,))[0]
    if 0 < q * p.c[i, p.spy] < 0.015 * state["equity"]:
        del orders[p.spy]
        policy.skipped += 1


def advance(p, i, state, r, ledger, stage):
    prior = state.get("level", 0)
    trades = model.transition(p, i, state, r, ledger, stage)
    if not stage and not prior and p.patient_policy.flags & (BAND | model.CASH):
        fixed_adjust(p, i, state, r.cost, p.patient_policy)
    return trades


def simulate(panel, idx, signals, terms, flags, spy):
    p, r = setup(panel, FULL, signals.leaders, cost=2)
    p.extension_score = signals.rank
    policy = p.patient_policy = model.Allocation(signals, flags)
    state = book()
    ledger = Ledger(terms)
    values = []
    trades = []
    for i in idx:
        trades.extend(advance(p, i, state, r, ledger, int(policy.stages[i])))
        values.append(state["equity"])
    return pd.Series(values, index=spy.index), trades, ledger.rows


def control():
    if replay.snapshot() != (OUT / "inputs.txt").read_text(encoding="utf8"):
        raise ValueError("inputs changed")
    p = read("continuous")
    signals = replay.prepare(p)
    terms = replay.settlements()
    terms["COV-201501"] = {
        "last": 106.71,
        "last_date": pd.Timestamp("2015-01-26"),
        "mark_date": pd.Timestamp("2015-01-27"),
        "value": 35.19 + 0.956 * 75.26,
        "method": "mixed",
        "usable": True,
        "source": "https://www.sec.gov/Archives/edgar/data/1613103/000119312515021837/d859367dex991.htm",
    }
    rows = []
    for year in (2015, 2000):
        paths = pd.read_csv(OUT / f"equity-{year}.csv", index_col=0, parse_dates=True)
        idx = np.flatnonzero(p.dates >= paths.index[0])
        spy = paths.SPY
        out = {"SPY": spy}
        for name, flags in MODELS.items():
            if flags & BAND or not flags:
                equity, trades, actions = simulate(p, idx, signals, terms, flags, spy)
                if any(a["method"] == "fallback" for a in actions):
                    raise ValueError("missing settlement")
                if not flags:
                    np.testing.assert_allclose(equity, paths.base_2x, rtol=1e-10)
                out[name] = equity
                pd.DataFrame(trades).to_csv(
                    OUT / f"fixed-trades-{year}-{name}.csv", index=False
                )
            else:
                out[name] = paths[name + "_2x"]
            result = stats(out[name], spy)
            rows.append(
                [
                    year,
                    name,
                    result["cagr"],
                    result["cagr"] - stats(spy, spy)["cagr"],
                    result["drawdown"],
                    gate(out[name], spy),
                ]
            )
            print(*rows[-1], flush=True)
        pd.DataFrame(out).to_csv(OUT / f"fixed-equity-{year}.csv")
    pd.DataFrame(
        rows, columns=["year", "model", "annual", "edge", "drawdown", "passed"]
    ).to_csv(OUT / "fixed.csv", index=False)
    (OUT / "control.sha256").write_text(sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == "__main__":
    control()
