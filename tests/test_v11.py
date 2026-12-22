from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from v8.panel import SECTORS
from v8.treasury.model import Reserve
from v11.model import BONDS, CORE, FOCUS, MODELS, ROTATE, Allocation, rotation
from v11.validation import criteria, gate


def policy(flags):
    fields = np.full((4, 16), 70.0)
    p = NS(
        rs=fields.copy(),
        vol=fields * 0.00025,
        groups=np.tile(np.arange(16) % 3, (4, 1)),
    )
    s = NS(
        reference=np.arange(4),
        early=np.arange(4),
        rising=np.ones(4, bool),
        rank=fields.copy(),
        quality=fields.copy(),
    )
    return Allocation(p, s, flags, "Balanced")


def test_grid_and_crisis_floor():
    assert MODELS["full"] == CORE | ROTATE | FOCUS | BONDS
    assert sorted(MODELS.values()) == list(range(16))
    for flags in MODELS.values():
        a = policy(flags)
        np.testing.assert_array_equal(a.stages, [0, 0 if flags & CORE else 1, 2, 3])
        assert a.core(None, 0) == (0.8 if flags & CORE else 0.6)
        assert a.core(None, 3) == (0.8 if flags & CORE else 0.7)


def test_focus_filter_and_sizing():
    a = policy(FOCUS)
    a.signals.rank[0, 1] = 69
    a.panel.rs[0, 2] = 69
    a.signals.quality[0, 3:6] = [49, np.nan, 50]
    a.panel.vol[0, 6] = 0.1
    t = {0: (0.6, "core"), **{i: (0.01, "leaders") for i in range(1, 16)}}
    a.allocate(t, 0, set(), 0.4, 0)
    assert list(t) == [0, *range(4, 12)]
    assert t[6][0] == pytest.approx(0.0075 / 0.18)
    assert t[4][0] == t[5][0] == 0.05
    assert sum(x[0] for x in t.values()) <= 1


def test_focus_keeps_exits_and_existing_weights():
    a = policy(FOCUS)
    a.panel.groups[:] = 1
    a.signals.rank[0, 1] = 10
    t = {
        0: (0.6, "core"),
        1: (0.08, "rebalance"),
        2: (0, "trend lost"),
        **{i: (0.01, "leaders") for i in range(3, 15)},
    }
    a.allocate(t, 0, set(), 0.4, 0)
    assert t[2] == (0, "trend lost")
    assert t[1][0] == 0.08
    assert sum(w for i, (w, _) in t.items() if i) != 0
    assert sum(w for i, (w, _) in t.items() if i) == pytest.approx(0.25)


def test_sector_breadth_and_timing():
    n = len(SECTORS)
    c = np.ones((150, n * 11))
    c[:, :n] += np.arange(150)[:, None] * np.arange(n)[None, :] * 0.01
    valid = np.ones_like(c, dtype=bool)
    valid[:, :n] = False
    p = NS(
        c=c,
        valid=valid,
        ma50=c * 0.9,
        groups=np.tile(np.arange(n) + 1, (150, 11)),
        names=SECTORS,
        labels=["unknown"] + SECTORS,
    )
    old = np.zeros((150, n + 1), bool)
    old[:, 1:5] = True
    mask, ok = rotation(p, old)
    assert ok[126:].all() and not ok[:126].any()
    np.testing.assert_array_equal(mask[:126], old[:126])
    np.testing.assert_array_equal(np.flatnonzero(mask[126]), [7, 8, 9])
    p.c[127:, 0] = 1e6
    p.valid[127:, n : 2 * n] = False
    after, ok = rotation(p, old)
    np.testing.assert_array_equal(after[:127], mask[:127])
    np.testing.assert_array_equal(after[127:], old[127:])
    assert not ok[127:].any()


@pytest.mark.parametrize("cost", [1, 2])
@pytest.mark.parametrize("delay", [1, 2])
def test_defensive_fund(cost, delay):
    r = NS(cost=cost)
    f = Reserve("SHY")
    state = {
        "cash": 4000,
        "equity": 10000,
        "queue": [],
        "pause": False,
        "emergency": False,
    }
    assert f.plan(state, r, np.nan, 1, 0, []) == 0
    assert f.plan(state, r, 100, 0, 0, []) == 0
    orders = [0.0] * delay
    trades = []
    for i in range(2 * delay + 1):
        trades += f.fill(state, r, 100 + i, str(i), orders.pop(0))
        if i == delay:
            state["queue"] = [{0: (1.0, "core", 0.05)}]
        orders.append(f.plan(state, r, 100 + i, 2, 2, orders))
    assert [t["date"] for t in trades] == [str(delay), str(2 * delay)]
    assert f.value == 0
    assert state["cash"] == pytest.approx(4000 + trades[1]["pnl"])
    assert trades[1]["pnl"] == pytest.approx(
        delay * trades[0]["qty"] - sum(t["fee"] + t["slippage"] for t in trades)
    )
    state["queue"] = []
    assert f.plan(state, r, 100, 2, 2, []) == 0


def test_strict_includes_delayed_edge_and_strict_drawdown():
    idx = pd.date_range("2016-01-01", periods=3, freq="2YS")
    spy = pd.Series([100.0, 100.0, 100.0], index=idx)
    assert not gate(pd.Series([100.0, 60.0, 120.0], index=idx), spy)
    assert gate(pd.Series([100.0, 60.0001, 120.0], index=idx), spy)
    grid = pd.DataFrame(
        [
            {
                "model": "full",
                "scenario": sc,
                "dd_2000": -39,
                "dd_2015": -39,
                "pass_2000": True,
                "pass_2015": sc == "2x",
                "pass_both": sc == "2x",
            }
            for sc in ("2x", "late")
        ]
    )
    assert not criteria(grid).loc["full", "strict"]
