"""No network, legacy accounts, actual paper database or cached data required."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from v8.account import ledger, xirr
from v8.engine import PRO, Rules, book, plan, scores, step
from v8.evidence import classify, dated, surprise
from v8.panel import membership, regime
from v8.paper import INITIAL, change, history, restore, transition, writer


def market():
    n = 90
    shape = (n, 4)

    def full(x):
        return np.full(shape, x, dtype=float)

    return SimpleNamespace(
        dates=pd.bdate_range("2020-01-01", periods=n),
        names=["A", "B", "SPY", "QQQ"],
        spy=2,
        qqq=3,
        groups=np.tile([0, 1, 2, 2], (n, 1)),
        labels=["x", "y", "core"],
        budget=np.ones(n),
        member=np.tile([True, True, False, False], (n, 1)),
        valid=np.tile([True, True, False, False], (n, 1)),
        tech=full(100).astype("uint8"),
        growth=full(100),
        quality=full(100),
        value=full(100),
        rs=full(100),
        news=full(100),
        earnings=full(np.nan),
        liq=full(100),
        sector=full(100),
        vol=full(0.02),
        returns=np.random.default_rng(7).normal(0, 0.02, shape),
        ma=full(90),
        mom=full(0.12),
        o=full(100),
        c=full(100),
    )


def test_packed_scores_no_overflow_or_missing_penalty():
    p = market()
    assert np.allclose(scores(p, 70, PRO), 100)
    p.tech[:] = 65
    assert np.allclose(scores(p, 70, PRO), 94.75)
    p.news[:] = np.nan
    assert scores(p, 70, PRO)[0] == pytest.approx((7000 + 975) / 85)
    p.quality[71:] = 0
    assert scores(p, 70, PRO)[0] == pytest.approx((7000 + 975) / 85)


def test_execution_next_session_costs_and_reconciliation():
    p = market()
    s = book()
    assert not step(p, 65, s, PRO)
    assert s["equity"] == 10000 and s["queue"][0]
    p.o[66, 0] = 105
    trades = step(p, 66, s, PRO)
    fill = next(t for t in trades if t["ticker"] == "A")
    assert fill["fill"] == pytest.approx(105 * 1.0005)
    assert s["cash"] >= 0
    s["emergency"] = True
    step(p, 67, s, PRO)
    trades += step(p, 68, s, PRO)
    assert not s["held"]
    assert s["cash"] == pytest.approx(10000 + sum(x["pnl"] for x in trades))
    assert all(t["fee"] > 0 and t["slippage"] > 0 for t in trades)
    with pytest.raises(ValueError):
        step(p, 68, s, PRO)
    with pytest.raises(ValueError):
        step(p, 70, s, PRO)


def test_pause_preserves_positions_and_exit_protection():
    p = market()
    s = book()
    step(p, 65, s, PRO)
    step(p, 66, s, PRO)
    s["pause"] = 4
    assert not plan(p, 67, s, PRO, True)
    s["held"][0]["mark"] = 70
    assert plan(p, 67, s, PRO, True) == {0: (0.0, "trailing close")}


def test_stop_only_rises_and_missing_recovery():
    p = market()
    s = book()
    step(p, 65, s, PRO)
    p.c[66, 0] = 125
    step(p, 66, s, PRO)
    stop = s["held"][0]["stop"]
    p.c[67, 0] = 122
    step(p, 67, s, PRO)
    assert s["held"][0]["stop"] >= stop
    p.c[68:, 0] = np.nan
    p.o[68:, 0] = np.nan
    for i in range(68, 73):
        log = step(p, i, s, PRO)
    assert 0 not in s["held"]
    assert any(
        t["reason"] == "missing settlement"
        and t["fill"] == pytest.approx(122 * 0.9 * 0.9995)
        for t in log
    )


def test_membership_exclusive_end_and_entry_lag():
    p = market()
    d = pd.DataFrame({"ticker": ["A"], "start": [p.dates[65]], "end": [p.dates[67]]})
    m = membership(d, p.dates, p.names)
    assert np.where(m[:, 0])[0].tolist() == [65, 66]
    df = pd.DataFrame({"symbol": ["A"], "available": [p.dates[65]], "score": [7]})
    values = dated(df, p.dates, p.names, "score", 1)
    assert np.isnan(values[64, 0]) and values[65, 0] == 7 and np.isnan(values[68, 0])


def test_gates_budget_and_delayed_order():
    p = market()
    r = replace(PRO, delay=2)
    s = book()
    step(p, 65, s, r)
    step(p, 66, s, r, True)
    assert not s["held"] and not s["queue"][1]
    step(p, 67, s, r)
    assert len(s["held"]) == 3
    p.budget[68] = 0
    step(p, 68, s, r)
    assert all(x[0] < 0 for x in s["queue"][-1].values())


def test_regime_confirmation_and_shock():
    c = pd.DataFrame(100.0, index=range(300), columns=["SPY", "IWM", "QQQ", "DIA"])
    c.iloc[-4:-1] = 104
    c.iloc[-1] = 75
    budgets = regime(c, c.rolling(200).mean(), np.ones(len(c)))
    assert np.allclose(budgets[-4:], [0.6, 0.6, 1.0, 0.0])


def test_news():
    assert classify("Firm raises annual guidance but misses earnings") == {
        "guidance": 1,
        "results": -1,
    }
    assert not classify("Analyst cuts rating after weak outlook")
    assert not classify("Could it beat estimates?")
    assert surprise(-0.8, -1) > 0 and surprise(0.8, 1) < 0
    assert surprise(1, 0) == 0


def test_no_unrequested_account_overwrite(tmp_path):
    db = tmp_path / "only-test.sqlite3"
    with writer(db) as cn:
        cn.execute(
            "INSERT INTO sessions VALUES (?,?)",
            ("2020-01-01", json.dumps({"day": "2020-01-01"})),
        )
    change("Patient", PRO, "new", 0, "2020-01-01", db)
    with pytest.raises(ValueError):
        change("Patient", PRO, "new", 0, "2020-01-01", db)
    assert len(history(db)[1]) == 1
    assert history(db)[0] == [{"day": "2020-01-01"}]


@pytest.mark.parametrize("policy", ["new", "gradual", "flat", "rebalance"])
def test_policy_change_no_immediate_trading(policy):
    p = market()
    s = book()
    step(p, 88, s, PRO)
    s = restore(s)
    config = {
        "name": "example",
        "version": 1,
        "policy": policy,
        "rules": asdict(replace(PRO, core=0.5)),
    }
    fills, applied = transition(p, s, config, INITIAL)
    assert fills and applied["version"] == int(policy != "flat")
    assert s["held"][2]["qty"] == pytest.approx(30)
    if policy == "new":
        assert not s["queue"][-1]
    if policy == "gradual":
        assert s["ramp"] == 2


def test_flows():
    def row(day, v, flow):
        return {
            "day": day,
            "state": {"cash": v, "equity": v},
            "flow": flow,
            "benchmark": {},
        }

    d = ledger(
        [
            row("2021-01-01", 100, 0),
            row("2022-01-01", 210, 100),
            row("2023-01-01", 231, 0),
        ]
    )
    assert d.profit.iloc[-1] == 31
    assert d.growth.iloc[-1] == pytest.approx(1.21)
    assert xirr(d) == pytest.approx(10, abs=0.02)


@pytest.mark.parametrize(
    "kwargs", [{"core": 1}, {"cost": -1}, {"profile": "other"}, {"weights": (0,) * 8}]
)
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        Rules(**kwargs)
