from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from v8.rotation.report import gate
from v9.exposure.control import fixed_adjust
from v9.exposure.model import (
    BAND,
    CASH,
    MODELS,
    RECOVER,
    STEPS,
    Allocation,
    adjust,
    advance,
    recovery,
    regimes,
)
from v9.exposure.replay import SCENARIOS
from v9.exposure.validation import joint


def sample(flags):
    prices = np.full((90, 3), 100.0)
    p = NS(c=prices, spy=0, ma=prices - 10, ma50=prices - 5, breadth=np.full(90, 0.70))
    rises = np.ones(90, bool)
    s = regimes(p, None, None, rises, np.zeros(90, int))
    policy = p.patient_policy = Allocation(s, flags)
    state = {
        "cash": 1000,
        "equity": 10000,
        "pause": 0,
        "emergency": False,
        "cool": {},
        "queue": [{}],
    }
    return p, policy, state


def test_full_grid():
    assert sorted(MODELS.values()) == list(range(16))
    assert MODELS["full"] == CASH | BAND | STEPS | RECOVER


def test_cash_reserved_for_pending_buys_not_sales():
    p, a, s = sample(CASH)
    s["queue"] = [{1: (5, "leaders", 0.05)}, {2: (-20, "rotation", 0)}]
    adjust(p, 70, s, 2, a)
    q, why, _ = s["queue"][-1][0]
    assert why == "cash reserve"
    assert (q + 5) * 100 * 1.002 * 1.001 == pytest.approx(900)
    assert s["queue"][-1][2][0] == -20


@pytest.mark.parametrize("lock", ["restore", "pause", "emergency", "cool", "pending"])
def test_cash_locked(lock):
    p, a, s = sample(CASH | BAND)
    if lock == "cool":
        s["cool"][0] = 3
    elif lock == "pending":
        s["queue"].insert(0, {0: (1, "core", 0.05)})
    else:
        s[lock] = True
    adjust(p, 70, s, 2, a)
    assert not s["queue"][-1]


def test_cash_requires_trend():
    p, a, s = sample(CASH)
    a.signals.positive[70] = False
    adjust(p, 70, s, 2, a)
    assert not s["queue"][-1]


def test_band_sizes_funding_and_preserves_exits():
    p, a, s = sample(BAND)
    orders = s["queue"][-1]
    orders.update(
        {0: (-15, "core", 0), 1: (10, "leaders", 0.1), 2: (-4, "trend lost", 0)}
    )
    adjust(p, 70, s, 2, a)
    assert orders[2] == (-4, "trend lost", 0)
    assert -orders[0][0] * 100 * 0.998 * 0.999 == pytest.approx(
        200 + 1000 * 1.002 * 1.001 - 1000
    )
    assert a.reduced == 1
    orders[0] = (-15, "crisis trim", 0)
    adjust(p, 70, s, 2, a)
    assert orders[0][0] == -15


@pytest.mark.parametrize("cost,skip", [(1, False), (2, True)])
def test_cost_dependent_band(cost, skip):
    p, a, s = sample(BAND)
    s["queue"][-1][0] = (2.5, "invest excess cash", 0.05)
    adjust(p, 70, s, cost, a)
    assert (0 not in s["queue"][-1]) == skip


def test_band_also_applies_to_cash():
    p, a, s = sample(BAND | CASH)
    s["cash"] = 350
    adjust(p, 70, s, 2, a)
    assert not s["queue"][-1] and a.skipped == 1


def test_fixed_sensitivity_changes_only_minimum():
    p, a, s = sample(BAND | CASH)
    s["cash"] = 350
    fixed_adjust(p, 70, s, 2, a)
    q = s["queue"][-1][0][0]
    assert q * 100 * 1.001 * 1.002 == pytest.approx(250)
    assert a.flags == BAND | CASH
    s["queue"] = [{0: (-10, "crisis trim", 0)}]
    fixed_adjust(p, 70, s, 2, a)
    assert s["queue"][-1][0][0] == -10


def test_core_three_levels():
    p, a, _s = sample(STEPS)
    a.signals.rising[60] = False
    assert a.core(p, 60) == 0.7
    assert a.core(p, 69) == 0.6
    p.c[70, 0] = 103
    p.ma50[70, 0] = 98
    signal = regimes(p, None, None, a.signals.rising, a.stages)
    assert Allocation(signal, STEPS).core(p, 70) == 0.5
    assert Allocation(signal, 0).core(p, 70) == 0.6
    signal.normal[70] = 2
    assert Allocation(signal, STEPS).core(p, 70) == 0.7


def test_early_requires_two_sessions_then_resets_without_lookahead():
    p, _a, _s = sample(RECOVER)
    normal = np.zeros(90, int)
    normal[65:72] = 3
    p.c[65:72, 0] = 104
    p.c[68, 0] = 90
    before = recovery(p, normal)
    assert before[65:73].tolist() == [3, 2, 2, 3, 3, 2, 2, 0]
    p.c[68:, 0] = 105
    np.testing.assert_array_equal(recovery(p, normal)[:68], before[:68])
    assert np.max(normal - recovery(p, normal)) == 1


def test_breadth_signal_below_slow_average():
    p, _a, _s = sample(RECOVER)
    p.ma[:, 0] = 110
    p.breadth[:60] = 0.5
    p.c[65:67, 0] = 104
    normal = np.ones(90, int)
    assert recovery(p, normal)[66] == 0
    p.breadth[45] = 0.69
    assert recovery(p, normal)[66] == 1


@pytest.mark.parametrize("stage,prior", [(1, 0), (0, 1), (2, 2)])
def test_defensive_days_exempt(monkeypatch, stage, prior):
    p, _a, s = sample(CASH | BAND)
    s["level"] = prior
    monkeypatch.setattr("v9.exposure.model.transition", lambda *args: [])
    advance(p, 70, s, NS(cost=2), None, stage)
    assert not s["queue"][-1]


def test_both_windows_required_and_strict_drawdown():
    dates = pd.date_range("2022-01-01", periods=3, freq="365D")
    assert not gate(
        pd.Series([100, 60, 110], index=dates), pd.Series(100.0, index=dates)
    )
    idx = [m + "_" + s for m in MODELS for s in SCENARIOS]
    a = pd.DataFrame(
        {"cagr": 10.0, "edge": 1.1, "drawdown": -38.0, "passed": True}, index=idx
    )
    b = a.copy()
    b.loc["full_2x", "passed"] = False
    table = joint({2000: (None, a), 2015: (None, b)})
    assert table.pass_both.sum() == 63
