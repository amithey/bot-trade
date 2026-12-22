from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from v112.analysis import contrasts
from v112.model import (
    BASE,
    DATA,
    DYNAMIC,
    FULL,
    GUARD,
    MODELS,
    WEIGHT,
    Allocation,
    Guard,
    strikes,
    supplement,
)
from v112.report import label


def test_each_contrast_changes_one_switch():
    assert MODELS[BASE] == 0 and MODELS[FULL] == DYNAMIC | WEIGHT | GUARD | DATA
    assert len({label(f) for f in MODELS.values()}) == 16
    pairs = list(contrasts())
    assert len(set(pairs)) == 32
    for _, a, b in pairs:
        assert (MODELS[a] ^ MODELS[b]).bit_count() == 1 and MODELS[a] < MODELS[b]


def market():
    a = np.full((80, 12), 85.0)
    p = NS(
        spy=0,
        names=[str(i) for i in range(12)],
        dates=pd.bdate_range("2020-01-01", periods=80),
        groups=np.tile(np.arange(12) % 5, (80, 1)),
        member=a > 0,
        valid=a > 0,
        c=a,
        ma50=a - 1,
        rs=a.copy(),
        vol=a * 0.0001,
    )
    s = NS(
        rank=a.copy(),
        quality=a.copy(),
        early=np.zeros(80),
        rising=np.ones(80, bool),
        reference=np.zeros(80),
    )
    return p, s


@pytest.mark.parametrize(
    "rising,leaders,stage,expected",
    [(True, 5, 0, 5), (False, 7, 0, 8), (True, 4, 0, 8), (True, 7, 1, 8)],
)
def test_dynamic_limit(rising, leaders, stage, expected):
    p, s = market()
    s.rising[0] = rising
    s.rank[0, leaders + 1 :] = 75
    s.reference[0] = stage
    a = Allocation(p, s, "Balanced", DYNAMIC)
    t = {
        0: (0.6, "core"),
        **{j: (0.02, "leaders") for j in range(1, 11)},
        11: (0, "trailing close"),
    }
    a.allocate(t, 0, set(), 0.4, 0)
    assert a.audit[0][2:4] == [expected, expected]
    assert t[1][0] == pytest.approx(0.4 / expected)
    assert t[11] == (0, "trailing close")


def test_weight_improves_strong_entry_without_growing_budget():
    p, s = market()
    s.quality[0, 1:4] = [100, 60, np.nan]
    a = Allocation(p, s, "Balanced", WEIGHT)
    t = {
        0: (0.6, "core"),
        1: (0.02, "leaders"),
        2: (0.02, "leaders"),
        3: (0.02, "leaders"),
        4: (0.05, "rebalance"),
    }
    a.allocate(t, 0, set(), 0.4, 0)
    assert t[1][0] > t[2][0] > t[3][0]
    assert sum(w for w, _ in t.values()) == pytest.approx(0.8)
    assert t[4] == (0.05, "rebalance")


def test_reports_preserve_known_and_use_next_session():
    p, s = market()
    s.quality[:] = np.nan
    s.quality[4, 1] = 40.0
    frame = pd.DataFrame(
        {"symbol": ["1"], "date": [p.dates[3]], "q": [4], "score": [81.0]}
    )
    partial = pd.DataFrame(
        {"symbol": ["1", "2"], "date": [p.dates[2], p.dates[3]], "score": [61.0, 72.0]}
    )
    q = supplement(p, s.quality, frame, partial)
    assert np.isnan(q[2, 1]) and q[3, 1] == 61 and q[4, 1] == 40 and q[5, 1] == 81
    assert np.isnan(q[3, 2]) and q[4, 2] == 72


def shocked():
    rng = np.random.default_rng(422)
    a = rng.normal(0, 0.01, (63, 4))
    a[-20:] = rng.normal(0, 0.02, (20, 1))
    return a


def test_vol_and_correlation_require_joint_rise():
    x = shocked()
    assert strikes(x)
    assert not strikes(x[:62]) and not strikes(x[:, :2])
    assert not strikes(np.repeat(x[:, 0:1], 4, axis=1))
    x[-20:] *= 0.01
    assert not strikes(x)


def test_guard_respects_sells_pending_orders_and_does_not_repeat():
    p, _ = market()
    p.returns = np.zeros_like(p.c)
    p.returns[:63, 1:5] = shocked()
    guard = Guard()
    state = {
        "held": {j: {"opened": "2020-01-02", "qty": 9} for j in range(5)},
        "queue": [
            {3: (-1, "rebalance", 0)},
            {1: (-9, "trend lost", 0), 0: (1, "core", 0), 2: (1, "pyramid", 0)},
        ],
    }
    assert guard.apply(p, 62, state)
    orders = state["queue"][-1]
    assert orders[1][0] == -9 and orders[0][0] == 1 and 3 not in orders
    assert orders[2][0] == orders[4][0] == -3
    p.returns[:] = 0
    for i in range(63, 68):
        state["queue"] = [{5: (1, "leaders", 0)}]
        assert not guard.apply(p, i, state)
        assert (5 in state["queue"][0]) == (i == 67)
        assert (3 in state["queue"][0]) == (i == 63)
        assert 2 not in state["queue"][0]
    assert not guard.remaining and guard.episodes == 1
