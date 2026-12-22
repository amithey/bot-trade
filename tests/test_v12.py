from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from v12.analysis import contrasts
from v12.model import (
    BASE,
    CORE,
    FULL,
    HOLD,
    MODELS,
    TILT,
    TREND,
    Allocation,
    estimate,
    invest,
    long_trend,
)
from v12.report import label


def test_grid():
    assert MODELS[BASE] == 0 and MODELS[FULL] == CORE | TILT | HOLD | TREND
    assert len({label(v) for v in MODELS.values()}) == 16
    pairs = list(contrasts())
    assert len(set(pairs)) == 32
    for _, a, b in pairs:
        assert (MODELS[a] ^ MODELS[b]).bit_count() == 1 and MODELS[a] < MODELS[b]


def market():
    a = np.full((320, 12), 85.0)
    p = NS(
        spy=0,
        names=[str(i) for i in range(12)],
        dates=pd.bdate_range("2020-01-06", periods=320),
        groups=np.tile(np.arange(12) % 5, (320, 1)),
        member=a > 0,
        valid=a > 0,
        c=a,
        ma50=a - 1,
        ma=a - 2,
        rs=a.copy(),
        vol=a * 0.0001,
        breadth=np.full(320, 0.65),
    )
    s = NS(
        rank=a.copy(),
        quality=a.copy(),
        early=np.zeros(320),
        rising=np.ones(320, bool),
        reference=np.zeros(320),
        trend=np.ones(320),
    )
    return p, s


def test_index_estimates_are_long_only_and_causal():
    p, _ = market()
    p.returns = np.random.default_rng(7).normal(0, 0.02, p.c.shape)
    p.returns[:, 0] = 0.8 * p.returns[:, 1] + 0.2 * p.returns[:, 2]
    p.member[:, [0, 4]] = False
    p.returns[:200, 3] = np.nan
    x = estimate(p, 260)
    assert x.sum() == pytest.approx(1)
    assert x[1] > x[2] > 0 and np.min(x) >= 0 and x[0] == x[4] == x[3] == 0
    p.returns[261:] = 1e5
    np.testing.assert_array_equal(x, estimate(p, 260))
    with pytest.raises(ValueError):
        estimate(p, 250)


def test_tilt_budget_and_risk_caps():
    p, s = market()
    p.rs[0, 2] = 77
    p.vol[0, 3] = 0.07
    a = Allocation(p, s, "Balanced", TILT, lambda i: np.full(12, 0.02))
    t = {0: (0.588, "core"), **{i: (0.02, "leaders") for i in range(1, 10)}}
    a.allocate(t, 0, set(), 0.392, 0)
    assert len(t) == 9 and sum(w for w, _ in t.values()) <= 0.980001
    assert t[1][0] == pytest.approx(0.392 / 8 * 1.25)
    assert t[2][0] == pytest.approx(0.392 / 8)
    assert t[3][0] <= 0.0075 / 0.18
    assert 0.5 <= t[0][0] < 0.588
    assert a.audit[0][3] == 6


def test_winner_filter():
    p, s = market()
    a = Allocation(p, s, "Balanced", HOLD, None)
    h = {"entry": 70, "mark": 80}
    assert a.keep(p, 0, 1, h)
    assert not a.keep(p, 0, 0, h)
    assert not a.keep(p, 0, 1, {"entry": 79, "mark": 80})
    p.rs[0, 1] = 64
    assert not a.keep(p, 0, 1, h)


def test_weekly_steps_and_daily_crash():
    p, _ = market()
    severe = np.zeros(len(p.c), bool)
    p.ma[:, 0] = np.linspace(125, 95, len(p.c))
    p.breadth[:] = 0.2
    severe[261] = True
    stages, votes = long_trend(p, severe)
    assert votes[255] == 4
    assert (
        stages[254] == 0 and stages[255] == 1 and stages[260] == 2 and stages[261] == 3
    )
    p.ma[265:, 0] = 80
    p.breadth[265:] = 0.6
    later, _ = long_trend(p, severe)
    np.testing.assert_array_equal(stages[:265], later[:265])
    assert later[265] == 2 and later[270] == 1 and later[275] == 0


@pytest.mark.parametrize(
    "case", ["normal", "pending", "pause", "cool", "selling", "defense", "below"]
)
def test_core_only_uses_free_cash(case):
    p, _ = market()
    state = {
        "queue": [{1: (2.0, "leaders", 0.05)}, {}],
        "cool": set(),
        "pause": 0,
        "emergency": False,
        "equity": 10000,
        "cash": 1000,
    }
    if case == "pending":
        state["queue"][0][0] = (1.0, "core", 0.05)
    if case == "pause":
        state["pause"] = 1
    if case == "cool":
        state["cool"].add(0)
    if case == "selling":
        state["queue"][-1][0] = (-1.0, "core", 0)
    if case == "below":
        p.ma[0, 0] = 86
    invest(p, 0, state, NS(cost=2), int(case == "defense"))
    qty = state["queue"][-1].get(0, (0,))[0]
    if case == "normal":
        assert (qty + 2) * 85 * 1.001 * 1.002 == pytest.approx(900)
    else:
        assert qty == (-1 if case == "selling" else 0)
