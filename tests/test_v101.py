from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from v101.diagnostics import repeat_buys
from v101.model import (
    CASH,
    CRISIS,
    FAST,
    MODELS,
    TRADE,
    Allocation,
    regimes,
    routine,
    stages,
)
from v101.validation import criteria


def test_all_masks():
    assert set(MODELS.values()) == set(range(16))
    assert MODELS["full"] == FAST | CASH | TRADE | CRISIS
    assert MODELS["base"] == 0


def signals(n=270):
    c = np.full((n, 2), 100.0)
    p = SimpleNamespace(
        spy=0,
        c=c,
        ma=np.full_like(c, 99.0),
        ma50=np.full_like(c, 98.0),
        breadth=np.full(n, 0.4),
    )
    return p, SimpleNamespace(early=np.ones(n, dtype=np.int8))


def test_fast_confirmation_hysteresis_and_causal_history():
    p, s = signals()
    p.c[252:256, 0] = 104.0
    p.breadth[252:256] = 0.50
    regimes(p, s)
    assert not s.fast[252] and s.fast[253] and s.fast[255] and not s.fast[256]
    assert s.invest[252] and not s.invest[256]
    old = stages(s, FAST | CRISIS)
    p.c[255:] = 12.0
    p.breadth[255:] = 0.2
    regimes(p, s)
    np.testing.assert_array_equal(stages(s, FAST | CRISIS)[:255], old[:255])


def test_severe_has_priority():
    p, s = signals()
    p.c[252:, 0] = 80
    p.breadth[252:] = 0.34
    regimes(p, s)
    s.fast[:] = True
    s.early[253] = 2
    assert stages(s, 0)[252] == 1
    assert stages(s, FAST)[253] == 1
    assert stages(s, FAST | CRISIS)[252] == 3
    assert stages(s, CRISIS)[251] == 0
    assert stages(s, CRISIS)[250] == 1
    assert s.early[251] == 1


def make_book(flags, amount=1000):
    p, s = signals()
    s.invest = np.ones_like(s.early, dtype=bool)
    orders = {}
    state = {
        "cash": amount,
        "equity": 10000.0,
        "queue": [orders],
        "pause": 0,
        "emergency": False,
        "cool": {},
    }
    return p, Allocation(s, flags), state, orders


def test_cash_reserves_pending_and_slippage():
    p, policy, state, orders = make_book(CASH)
    state["queue"].insert(0, {1: (3, "leaders", 0.05)})
    routine(p, 1, state, 2, policy)
    assert orders[0][1] == "positive cash"
    assert (orders[0][0] + 3) * 100 * 1.002 * 1.001 == pytest.approx(950)
    assert state["cash"] == 1000


@pytest.mark.parametrize("flag", ["pause", "emergency", "restore"])
def test_cash_never_overrules_protection(flag):
    p, policy, state, orders = make_book(CASH | TRADE)
    state[flag] = True
    routine(p, 1, state, 2, policy)
    assert not orders


def test_cash_obeys_signal_and_prior_queue():
    p, policy, state, orders = make_book(CASH)
    policy.signals.invest[1] = False
    routine(p, 1, state, 2, policy)
    assert not orders
    state["queue"].insert(0, {0: (-3, "core", 0)})
    routine(p, 2, state, 2, policy)
    assert not orders


@pytest.mark.parametrize("cost", [1, 2])
def test_minimum_including_recent_sales(cost):
    p, policy, state, orders = make_book(TRADE | CASH, 450)
    policy.last_sale = 0
    routine(p, 4, state, cost, policy)
    assert not orders and policy.filtered == 1
    routine(p, 5, state, cost, policy)
    assert 3 < orders[0][0] < 5
    orders.clear()
    state["cash"] = 250
    routine(p, 6, state, cost, policy)
    assert not orders


def test_netting_leaves_exits_unchanged():
    p, policy, state, orders = make_book(TRADE)
    orders.update({0: (-2, "crisis trim", 0), 1: (-1, "trend lost", 0)})
    routine(p, 0, state, 2, policy)
    assert orders[0][0] == -2
    orders[0] = (-2, "core", 0)
    routine(p, 0, state, 2, policy)
    assert orders[0][0] == pytest.approx(-1.1) and orders[1][0] == -1
    assert policy.offsets == 1


def test_repeat_actions_use_trading_days():
    dates = pd.bdate_range("2020-01-01", periods=9)
    t = pd.DataFrame(
        {
            "ticker": ["SPY", "SPY", "SPY", "SPY", "ABC"],
            "date": dates[[0, 1, 6, 7, 7]],
            "action": ["BUY", "SELL", "BUY", "BUY", "SELL"],
        }
    )
    assert repeat_buys(dates, t) == 1


def test_both_late_return_and_drawdown_must_pass():
    a = {
        "model": "full",
        "pass_both": True,
        "pass_2000": True,
        "pass_2015": True,
        "dd_2000": -39.99,
        "dd_2015": -39,
    }
    b = {**a, "scenario": "late", "pass_2015": False, "pass_both": False}
    table = pd.DataFrame([{**a, "scenario": "2x"}, b])
    assert criteria(table).loc["full", "requested"]
    assert not criteria(table).loc["full", "strict"]
    table.loc[1, "dd_2000"] = -40
    assert not criteria(table).loc["full", "requested"]
