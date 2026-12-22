from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from v8.extension.rank import dated
from v102.coverage import entries
from v102.model import (
    LADDER,
    MODELS,
    RANK,
    REBOUND,
    SPLIT,
    blend,
    gradual,
    leadership,
    regimes,
    stages,
)
from v102.validation import criteria


def market():
    c = np.full((280, 12), 100.0)
    valid = np.ones_like(c, dtype=bool)
    valid[:, 0] = False
    return SimpleNamespace(
        c=c,
        spy=0,
        ma=np.full_like(c, 99.0),
        ma50=np.full_like(c, 98.0),
        breadth=np.full(len(c), 0.42),
        valid=valid,
        rs=np.full_like(c, 90.0),
    )


def signals(p):
    return regimes(p, SimpleNamespace(early=np.full(len(p.c), 2, dtype=np.int8)))


def test_grid():
    assert len(MODELS) == 16
    assert set(MODELS.values()) == set(range(16))
    assert MODELS["full"] == SPLIT | REBOUND | LADDER | RANK
    s = signals(market())
    np.testing.assert_equal(stages(s, 0), s.reference)
    for flags in range(8):
        np.testing.assert_equal(stages(s, flags), stages(s, flags | RANK))


def test_crash_priority_and_correction():
    p = market()
    p.ma[252:, 0] = 100
    p.c[253:255, 0] = [85, 80]
    p.breadth[253:255] = 0.25
    s = signals(p)
    assert s.correction[252] and not s.correction[253]
    assert s.crash[253] and not s.severe[253] and s.severe[254]
    s.reference[253] = 0
    s.confirm[:] = True
    s.above[:] = True
    assert stages(s, SPLIT)[252] == 1
    for mask in range(16):
        a = stages(s, mask)
        assert a[254] == 3
        if mask & SPLIT:
            assert a[253] >= 2


def test_prior_leaders_require_ten_and_half_recaptured():
    p = market()
    p.valid[0, 11] = False
    p.c[10, 1:6] = 101
    p.rs[10] = 0
    assert leadership(p)[10]
    p.c[10, 5] = 100
    assert not leadership(p)[10]
    p.c[10, 5] = 101
    p.valid[10, 9] = False
    assert not leadership(p)[10]


def test_two_day_confirmation_and_reset():
    p = market()
    p.breadth[253:256] = 0.55
    p.c[253:256] = 105
    s = signals(p)
    assert s.confirm[253] and s.confirm[254]
    a = stages(s, REBOUND)
    np.testing.assert_equal(a[253:257], [2, 1, 1, 2])


def test_no_future_signals():
    p = market()
    a = signals(p)
    p.c[256:] = 45
    p.breadth[256:] = 0.10
    b = signals(p)
    for mask in MODELS.values():
        np.testing.assert_equal(stages(a, mask)[:256], stages(b, mask)[:256])


@pytest.mark.parametrize(
    "strong,want",
    [(True, [3, 2, 1, 0, 0, 3, 2, 1, 0]), (False, [3, 3, 3, 2, 2, 3, 3, 3, 2])],
)
def test_ladder_does_not_delay_crash(strong, want):
    target = np.array([3, 0, 0, 0, 0, 3, 0, 0, 0])
    np.testing.assert_equal(gradual(target, np.full(len(target), strong)), want)


def test_ranking_requires_all_factors():
    base = np.full(5, 80.0)
    out, known = blend(
        base,
        np.array([100, 0, np.nan, 100, 100]),
        np.array([100, 100, 100, np.nan, 100]),
        np.array([100, 100, 100, 100, np.nan]),
    )
    np.testing.assert_equal(known, [True, True, False, False, False])
    np.testing.assert_allclose(out, [85, 60, 80, 80, 80])
    np.testing.assert_equal(base, np.full(5, 80.0))


def test_filing_lag_and_expiry():
    panel = SimpleNamespace(
        names=["A"],
        dates=pd.bdate_range("2020-01-01", periods=102),
        valid=np.ones((102, 1), bool),
        member=np.ones((102, 1), bool),
        c=np.ones((102, 1)),
    )
    events = pd.DataFrame([{"symbol": "A", "date": panel.dates[2], "score": 65}])
    scores = dated(panel, events, 95, 1)
    np.testing.assert_equal(np.flatnonzero(np.isfinite(scores[:, 0])), np.arange(3, 98))


def test_entry_count_removes_pyramids_and_spy():
    data = pd.DataFrame(
        [
            ["A", "BUY", "leaders", "2020-01-01"],
            ["SPY", "BUY", "core", "2020-01-01"],
            ["A", "BUY", "pyramid 1", "2020-02-01"],
        ],
        columns=["ticker", "action", "reason", "signal"],
    )
    assert entries(data) == {("2020-01-01", "A")}


def test_delayed_pass_is_required():
    a = {
        "model": "test",
        "pass_both": True,
        "pass_2000": True,
        "pass_2015": True,
        "dd_2000": -39.99,
        "dd_2015": -39,
    }
    b = {**a, "scenario": "late", "pass_2015": False, "pass_both": False}
    table = pd.DataFrame([{**a, "scenario": "2x"}, b])
    assert criteria(table).loc["test", "requested"]
    assert not criteria(table).loc["test", "strict"]
    table.loc[1, "dd_2000"] = -40
    assert not criteria(table).loc["test", "requested"]
