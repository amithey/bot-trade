from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from v8.treasury.model import (
    KEEP_ONLY,
    TRAIL_ONLY,
    WINNERS,
    Patient70,
    Reserve,
    adjusted_stages,
    guard_winners,
    suppress,
    volatility,
)
from v8.treasury.replay import cases


def test_factorial():
    c = cases()
    for cost in (1, 2):
        for flags in range(16):
            s = c[f"{flags:02d}_{cost}x"]
            assert (s.flags, s.cost, s.delay, s.symbol, s.stress) == (
                flags,
                cost,
                1,
                "SHY",
                False,
            )
    assert c["keep_only"].flags == KEEP_ONLY
    assert c["trail_only"].flags == TRAIL_ONLY


def test_reserve_round_trip():
    state = {
        "cash": 5000,
        "equity": 10000,
        "pause": False,
        "emergency": False,
        "queue": [{}],
    }
    r = NS(cost=2)
    f = Reserve("SHY")
    for price, stage in [(np.nan, 1), (0, 2), (100, 0)]:
        assert not f.plan(state, r, price, stage, 0, [])
    q = f.plan(state, r, 100, 1, 0, [])
    assert q == pytest.approx(4500 / (100 * 1.001 * 1.002))
    assert f.value == 0
    assert not f.plan(state, r, 100, 1, 1, [q])
    assert f.plan(state, r, 100, 0, 1, [q]) == -1
    f.fill(state, r, 100, "d1", q)
    assert state["cash"] - f.value == pytest.approx(500)
    with pytest.raises(ValueError):
        f.fill(state, r, np.nan, "d2", 0)
    with pytest.raises(ValueError):
        f.fill(state, r, 100, "d2", q)
    f.fill(state, r, 103, "d2", 0)
    assert state["cash"] - f.value == pytest.approx(500)
    assert not f.plan(state, r, 103, 2, 2, [])
    assert f.plan(state, r, 103, 1, 2, []) == -1
    state["queue"] = [{0: (1, "staged recovery", 0)}]
    assert f.plan(state, r, 103, 2, 2, []) == -1
    assert not f.plan(state, r, 103, 2, 2, [-1])
    (sale,) = f.fill(state, r, 102, "d3", -1)
    assert state["cash"] == pytest.approx(500 + q * 102 * 0.999 * 0.998)
    assert sale["pnl"] == pytest.approx(state["cash"] - 5000)
    assert f.value == 0


def test_reserve_blocked():
    s = {
        "cash": 1499,
        "equity": 10000,
        "pause": False,
        "emergency": False,
        "queue": [{}],
    }
    f = Reserve("BIL")
    r = NS(cost=1)
    assert f.plan(s, r, 101, 2, 2, []) == 0
    s.update(cash=6000, pause=True)
    assert f.plan(s, r, 101, 2, 2, []) == 0
    s.update(pause=False, queue=[{0: (3, "core", 0)}])
    assert f.plan(s, r, 101, 2, 2, []) == 0


def test_vol_weekly_and_causal():
    p = NS(
        spy=0,
        dates=pd.bdate_range("2020-01-01", periods=300),
        returns=np.zeros((300, 1)),
        c=np.ones((300, 1)),
        ma=np.full((300, 1), 2.0),
    )
    a = volatility(p)
    p.returns[281:] = 1
    np.testing.assert_allclose(a[:281], volatility(p)[:281])
    base = np.full(300, 2)
    x = adjusted_stages(p, base, np.full(300, 0.4))
    assert x.max() == 3 and np.abs(np.diff(x)).max() == 1
    assert (p.dates[1:][np.diff(x) != 0].dayofweek == 0).all()
    assert adjusted_stages(p, base, a).max() == 1
    assert adjusted_stages(p, base * 0, np.full(300, 0.4)).max() == 1


def test_priority_and_trail():
    p = NS(
        spy=0,
        valid=np.array([[True, True]]),
        rs=np.array([[80, 60]]),
        ma50=np.array([[0, 110]]),
        ma=np.array([[0, 105]]),
        vol=np.array([[0, 0.02]]),
    )
    h = {"entry": 100, "mark": 125, "peak": 125, "stop": 80, "qty": 4, "missing": 0}
    s = {"held": {1: h}, "queue": [{}]}
    assert Patient70(WINNERS).keep(p, 0, 1, h)
    assert not Patient70(TRAIL_ONLY).keep(p, 0, 1, h)
    guard_winners(p, 0, s)
    assert h["stop"] == pytest.approx(110)
    assert s["queue"] == [{}]
    h["mark"] = 108
    p.vol[0, 1] = 0.05
    guard_winners(p, 0, s)
    assert h["stop"] == pytest.approx(110)
    assert s["queue"][-1][1][0] == -4
    s["queue"] = [{1: (-4, "emergency", 0)}]
    guard_winners(p, 0, s)
    assert s["queue"][-1][1][1] == "emergency"


@pytest.mark.parametrize(
    "reason,qty,cost,skip",
    [
        ("core", -3, 1, False),
        ("core", -3, 2, True),
        ("core", -4, 2, False),
        ("core", -2, 2, False),
        ("emergency", -1, 2, False),
        ("staged recovery", 1, 2, False),
        ("invest excess cash", 1, 2, True),
    ],
)
def test_cost_filter(reason, qty, cost, skip):
    p = NS(spy=0, c=np.array([[100.0]]))
    s = {
        "equity": 10000,
        "held": {0: {"qty": 2 if qty == -2 else 20}},
        "queue": [{0: (qty, reason, 0)}],
    }
    assert suppress(p, 0, s, cost, 0.30) == skip
    assert bool(s["queue"][-1]) != skip
