from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from v9.trend.model import (
    CONFIRM,
    COST,
    GROWTH,
    MODELS,
    TREND,
    Allocation,
    advance,
    confirmed,
    manage,
    momentum,
    quality_events,
    score,
    sustained,
)
from v9.trend.validation import criteria


def sample(flags):
    prices = np.full((90, 3), 100.0)
    p = NS(
        c=prices,
        spy=0,
        ma=prices - 10,
        ma50=prices - 5,
        breadth=np.full(90, 0.70),
        vol=prices * 0.0002,
        returns=prices * 0,
    )
    s = NS(
        sustained=np.ones(90, bool),
        rising=np.ones(90, bool),
        early=np.zeros(90, int),
        confirmed=np.ones(90, int),
    )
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


def test_grid_and_baseline():
    assert sorted(MODELS.values()) == list(range(16))
    assert MODELS["full"] == TREND | GROWTH | CONFIRM | COST
    p, a, _ = sample(0)
    assert a.core(p, 72) == 0.6 and a.stages[72] == 0
    p, a, _ = sample(CONFIRM)
    assert a.core(p, 72) == 0.7 and a.stages[72] == 1


def test_sustained_persistence_and_causality():
    p, a, _ = sample(TREND)
    p.c[70, 0] = 105
    p.c[39:41, 0] = 79
    assert sustained(p, a.signals.rising)[70]
    p.c[41, 0] = 79
    assert not sustained(p, a.signals.rising)[70]
    p.c[71:] = 120
    assert not sustained(p, a.signals.rising)[70]


def test_buy_does_not_prespend_exits():
    p, a, state = sample(TREND)
    state["queue"] = [{1: (4, "leaders", 0.1)}, {2: (-10, "trend lost", 0)}]
    manage(p, 70, state, 2, a)
    n, reason, _ = state["queue"][-1][0]
    assert (n + 4) * 100 * 1.002 * 1.001 == pytest.approx(950)
    assert reason == "sustained market"
    assert state["queue"][-1][2][0] == -10


@pytest.mark.parametrize("cost", [1, 2])
def test_fixed_threshold(cost):
    p, a, state = sample(COST)
    state["queue"][-1][0] = (3.8, "core", 0.05)
    manage(p, 65, state, cost, a)
    assert not state["queue"][-1]
    state["queue"][-1][0] = (4, "core", 0.05)
    manage(p, 65, state, cost, a)
    assert 0 in state["queue"][-1]


@pytest.mark.parametrize(
    "flags,allowed", [(TREND, True), (COST | TREND, False), (0, False)]
)
def test_new_sweep(flags, allowed):
    p, a, state = sample(flags)
    state["cash"] = 350
    manage(p, 65, state, 2, a)
    assert (0 in state["queue"][-1]) == allowed


def test_efficient_funding_and_risk_exempt():
    p, a, state = sample(COST)
    orders = state["queue"][-1]
    orders[0] = (-15, "core", 0)
    orders[1] = (10, "leaders", 0.1)
    manage(p, 70, state, 2, a)
    assert -orders[0][0] * 100 * 0.998 * 0.999 == pytest.approx(
        50 + 1000 * 1.002 * 1.001 - 1000
    )
    for reason in ("crisis trim", "restore core", "staged recovery"):
        orders[0] = (-15, reason, 0)
        manage(p, 70, state, 2, a)
        assert orders[0][0] == -15


@pytest.mark.parametrize("lock", ["pause", "cool", "emergency", "restore", "pending"])
def test_pauses_and_reservations(lock):
    p, a, state = sample(TREND | COST)
    if lock == "cool":
        state["cool"][0] = 2
    elif lock == "pending":
        state["queue"].insert(0, {0: (1, "core", 0.05)})
    else:
        state[lock] = True
    manage(p, 65, state, 2, a)
    assert not state["queue"][-1]


def test_no_adjustment_on_defensive_days(monkeypatch):
    p, _, state = sample(TREND | COST)
    monkeypatch.setattr("v9.trend.model.transition", lambda *args: [])
    for old, new in ((1, 0), (1, 1), (0, 1)):
        state["level"] = old
        advance(p, 65, state, NS(cost=2), None, new)
        assert not state["queue"][-1]


def test_rally_requires_strength_breadth_and_vol():
    p, _, _ = sample(CONFIRM)
    normal = np.full(90, 2)
    p.c[65:70, 0] = 104
    p.c[70, 0] = 80
    x = confirmed(p, normal)
    assert x[65:71].tolist() == [2, 1, 1, 1, 1, 2]
    p.breadth[65:67] = 0.44
    assert confirmed(p, normal)[66] == 2
    p.breadth[:] = 0.7
    p.returns[65, 0] = 0.3
    assert confirmed(p, normal)[66] == 2
    p.returns[:] = 0
    p.c[65:70, 0] = 101
    assert confirmed(p, normal)[66] == 2


def test_growth_requires_matched_quarters_and_no_retroactive_updates():
    ends = pd.date_range("2020-03-31", periods=9, freq=pd.offsets.QuarterEnd())
    q = pd.DataFrame(
        {
            "symbol": "A",
            "end": ends,
            "filed": ends + pd.Timedelta(days=20),
            "q": ends.quarter,
            "income": [1, 2, 3, 4, 2, 2, 4, 6, 10],
            "cashflow": [5] * 9,
        }
    )
    a = quality_events(q)
    assert a.income_score.iloc[:7].isna().all()
    assert a.income_score.iloc[7] == 75
    assert a.flow_score.iloc[7] == pytest.approx(100 * 20 / 14 / 1.5)
    q.loc[8, "income"] = 9999
    assert quality_events(q).income_score.iloc[7] == 75
    assert pd.isna(quality_events(q.drop(5)).flow_score.iloc[-1])


def test_momentum_and_missing_score_weight():
    a = np.ones((260, 2)) * 10
    a[252, 1] = 20
    rank = momentum(NS(c=a, valid=a > 0))
    assert rank[252].tolist() == pytest.approx([50, 100])
    base = np.array([40.0, 70.0])
    extra = [np.array([100.0, np.nan]), np.array([0.0, 20.0]), np.array([np.nan, 80.0])]
    np.testing.assert_allclose(score(base, extra, 7), [42, 66])
    np.testing.assert_allclose(score(base, extra, 1), [46, 70])
    np.testing.assert_allclose(base, [40, 70])


def test_gate_separates_drawdown_and_delayed_return():
    d = pd.DataFrame(
        [
            {
                "model": "x",
                "scenario": k,
                "dd_2000": -39.99,
                "dd_2015": -33,
                "pass_2000": k == "2x",
                "pass_2015": True,
                "pass_both": k == "2x",
            }
            for k in ("2x", "late")
        ]
    )
    assert criteria(d).requested.item() and not criteria(d).strict.item()
    d.loc[1, "dd_2000"] = -40
    assert not criteria(d).requested.item()
