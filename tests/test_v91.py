from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from v9.flexible.model import (
    DENIED,
    MARGINAL,
    QUALIFIED,
    UNKNOWN,
    Flexible,
    classify,
    relative,
    reserve,
)
from v9.flexible.replay import FLAGS
from v9.flexible.validation import stability


def test_gate():
    x = classify(
        np.array([-0.01, np.nan, np.nan, 0.001, 0.001, 0.009, 0.006]),
        np.array([99, 79, 80, 89, 90, 50, 85]),
        np.ones(7, bool),
        2,
    )
    assert x.tolist() == [DENIED, DENIED, UNKNOWN, DENIED, MARGINAL, QUALIFIED, DENIED]
    assert (
        classify(np.array([0.006]), np.array([81]), np.ones(1, bool), 1)[0] == QUALIFIED
    )
    assert (
        classify(np.array([np.nan]), np.array([99]), np.zeros(1, bool), 2)[0] == DENIED
    )
    assert sorted(x for k, x in FLAGS.items() if k != "guard") == list(range(8))


def test_peer_quorum_and_same_day_rank():
    x = np.tile(np.arange(29.0), (2, 1))
    groups = np.tile(np.repeat([1, 2, 3], [10, 10, 9]), (2, 1))
    x[1] = x[1, ::-1]
    a = relative(x, np.ones_like(x, bool), groups)
    assert a[0, 9] == pytest.approx(50 * (1 + 10 / 29))
    assert np.isnan(a[:, 20:]).all()
    assert a[0, 9] > a[0, 10]
    assert a[1, 9] < a[1, 10]


def test_unknown_half_size_only_at_entry():
    policy = Flexible({"held": {2: {}}})
    policy.reasons = np.array([0, UNKNOWN, UNKNOWN])
    target = {0: (0.686, "core"), 1: (0.08, "leaders"), 2: (0.08, "rebalance")}
    policy.allocate(target, 0, set(), 0.294, 0)
    assert target[1][0] == 0.04
    assert target[2][0] == 0.08
    assert sum(a for a, _ in target.values()) == pytest.approx(0.98)


def test_opportunities_cap_and_no_presale_funding():
    x = np.full((65, 6), 100.0)
    p = NS(
        spy=0,
        c=x,
        ma50=x - 10,
        ma=x - 20,
        mom=x,
        rs=x,
        groups=np.ones(x.shape, int),
        valid=x > 0,
        setup=np.ones_like(x),
        sector_leaders=np.ones((65, 2), bool),
        vol=x * 0.0002,
        returns=np.zeros_like(x),
    )
    s = {"queue": [{}], "equity": 10000, "cash": 1000, "held": {}, "cool": {}}
    r = NS(profile="Balanced", cost=2)
    reserve(
        p,
        64,
        s,
        r,
        x[-1],
        np.array([0, DENIED, UNKNOWN, QUALIFIED, QUALIFIED, QUALIFIED]),
    )
    assert set(s["queue"][0]) == {2, 3}
    assert s["queue"][0][2][0] == pytest.approx(1)
    assert s["queue"][0][3][0] == pytest.approx(2)
    s.update(cash=200, queue=[{0: (-10, "core", 0)}])
    reserve(p, 64, s, r, x[-1], None)
    assert list(s["queue"][0]) == [0]


def test_stability_gate_requires_distinct_windows():
    b = pd.DataFrame(
        {
            "model": ["A"] * 6,
            "start": [2000, 2005, 2010, 2015, 2020, 2002],
            "disjoint": [True] * 5 + [False],
            "passed": [True, True, False, False, False, True],
            "edge": [1, 2, 0, 0, 0, 3],
        }
    )
    assert not stability(b).loc["A", "stable"]
    b.loc[2, "passed"] = True
    assert stability(b).loc["A", "stable"]
