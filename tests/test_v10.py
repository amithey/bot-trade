from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from v9.trend.model import momentum
from v10.model import MODELS, Allocation, Case, limit, offset
from v10.validation import criteria, evaluate


def test_grid():
    assert len(MODELS) == 18
    assert MODELS["full"] == Case(70, True, True)
    assert MODELS["base"] == Case()
    assert sum(case.core == 100 for case in MODELS.values()) == 2
    for core in (0, 80, 70, 60):
        assert sum(case.core == core for case in MODELS.values()) == 4


def test_allocation():
    s = SimpleNamespace(early=[0, 2], rising=[True, True])
    for core in (0, 60, 70, 80):
        policy = Allocation(s, Case(core))
        assert policy.core(None, 0) == (core or 60) / 100
        assert policy.core(None, 1) == (core or 70) / 100
    policy = Allocation(s, Case(100))
    targets = {0: (0.98, "core"), 1: (0.02, "leaders")}
    policy.allocate(targets, 0, set(), 0, 0)
    assert list(targets) == [0]


@pytest.mark.parametrize(
    "sigma,expected",
    [
        (0.17, 0.98),
        (0.18, 0.6),
        (0.22, 0.6),
        (0.23, 0.8),
        (0.3, 0.8),
        (0.31, 0.6),
        (0.4, 0.6),
        (0.41, 0.4),
    ],
)
def test_limits(sigma, expected):
    assert limit(sigma, 0.60) == expected


def test_vol_weekly_only():
    p = SimpleNamespace(dates=pd.bdate_range("2020-01-06", periods=46))
    policy = Allocation(SimpleNamespace(early=[]), Case(vol=True))
    for i in range(20):
        policy.observe(p, i, 0.04 * (-1) ** i)
        assert policy.ceiling == 0.98
    policy.observe(p, 20, 0)
    assert policy.ceiling == 0.4
    for i in range(21, 25):
        policy.observe(p, i, 0)
        assert policy.ceiling == 0.4
    for i in range(25, 41):
        policy.observe(p, i, 0)
    assert policy.ceiling == 0.98


def test_offset():
    p = SimpleNamespace(spy=0, c=np.array([[100.0, 50.0, 60.0]]))
    orders = {0: (-1, "core", 0), 1: (-2, "exit", 0), 2: (1, "leaders", 0.05)}
    prior = {1: (-2, "exit", 0)}
    state = {"queue": [prior, orders], "cash": 4.0}
    assert offset(p, 0, state)
    assert orders[0][0] == pytest.approx(-0.1)
    assert orders[1] == prior[1] and orders[2][0] == 1 and state["cash"] == 4.0
    orders[0] = (-1, "crisis trim", 0)
    assert not offset(p, 0, state)
    orders[0] = (-0.5, "core", 0)
    assert offset(p, 0, state) and 0 not in orders


def test_rank_has_no_future_or_missing_history():
    c = np.ones((260, 4))
    c[252] = [1, 2, 3, 4]
    c[0, 2] = np.nan
    p = SimpleNamespace(c=c, valid=np.ones_like(c, dtype=bool))
    p.valid[252, 3] = False
    rank = momentum(p)
    assert np.isnan(rank[:252]).all()
    assert np.isnan(rank[252, 2:]).all()
    assert rank[252, 0] < rank[252, 1]
    p.c[253:] = 42
    np.testing.assert_equal(momentum(p)[:253], rank[:253])


def test_joint_gate():
    rows = []
    for s in ("2x", "late"):
        rows.append(
            {
                "model": "full",
                "scenario": s,
                "pass_both": s == "2x",
                "pass_2000": True,
                "pass_2015": True,
                "dd_2000": -39.9,
                "dd_2015": -22.0,
            }
        )
    result = criteria(pd.DataFrame(rows)).loc["full"]
    assert result.requested and not result.strict
    rows[1]["dd_2000"] = -40.0
    assert not criteria(pd.DataFrame(rows)).loc["full"].requested


def test_rolling_delayed_scenario():
    dates = pd.date_range("2000-01-01", "2025-12-31", freq="MS")
    e = pd.DataFrame(
        {"SPY": 1.0, **{m + "_late": np.linspace(1, 3, len(dates)) for m in MODELS}},
        index=dates,
    )
    blocks = evaluate(e, "late")
    assert len(blocks) == 22 * len(MODELS)
    assert blocks.disjoint.sum() == 5 * len(MODELS)
    assert blocks.passed.all()
