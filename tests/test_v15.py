from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from v15.analysis import contrasts, repricing
from v15.model import (
    BUFFER,
    MODELS,
    SCALE,
    Manager,
    confirm_stop,
    fraction,
    stage_due,
    winner,
)
from v15.walk import choose


def test_grid():
    assert sorted(MODELS.values()) == list(range(16))
    pairs = list(contrasts())
    assert len(pairs) == 32
    assert all((MODELS[a] ^ MODELS[b]).bit_count() == 1 for _, a, b in pairs)


def test_sizing():
    assert fraction(0, 0.03) == 1
    assert fraction(SCALE, 0.03) == 0.6
    assert fraction(SCALE | BUFFER, 0.2) == pytest.approx(0.6 / 1.08)
    assert fraction(BUFFER, 0.001) == pytest.approx(1 / 1.01)


def test_stage_expired_order_does_not_reopen():
    m = Manager(SimpleNamespace(rank=None, forecast={}, gaps=None))
    m.mode = SCALE
    m.openings[1] = 2.0
    h = {"initial": 100.0}
    m.bought(0, 1, "leaders", h, 1)
    assert not stage_due(4, h, 109)
    assert not stage_due(6, h, 101)
    assert stage_due(5, h, 102)
    m.bought(6, 1, "stage add", h, None)
    assert not stage_due(11, h, 104)
    assert stage_due(11, h, 105)
    h.pop("slice")
    m.bought(12, 1, "stage add", h, None)
    assert "slice" not in h


def test_confirmation():
    p = SimpleNamespace(
        valid=np.array([[True]]),
        member=np.array([[True]]),
        rs=np.array([[90]]),
        c=np.array([[119.0]]),
        ma=np.array([[100.0]]),
        ma50=np.array([[112.0]]),
    )
    h = {"initial": 95, "stop": 120}
    assert confirm_stop(p, 0, 0, h)
    h["pending_stop"] = True
    assert not confirm_stop(p, 0, 0, h)
    h["pending_stop"] = False
    p.c[0, 0] = 117.0
    assert not confirm_stop(p, 0, 0, h)
    assert winner(p, 0, 0, h)
    h["bonus"] = 2
    assert not winner(p, 0, 0, h)


def test_constant_quantity_repricing():
    p = SimpleNamespace(
        dates=pd.bdate_range("2015-01-02", periods=3),
        names=["A"],
        c=np.array([[10], [12], [11]]),
    )
    t = pd.DataFrame(
        {
            "date": p.dates,
            "ticker": ["A"] * 3,
            "action": ["BUY", "SELL", "BUY"],
            "reason": ["leaders", "rotation", "leaders"],
            "qty": [3, 1, 2],
            "fill": [10.01, 12 * 0.999, 11 * 1.001],
        }
    )
    x = repricing(p, t)
    np.testing.assert_allclose(x.cash_delta, [-6 * 1.001 * 1.002, -0.999 * 0.998, 0])
    assert x.repriced.tolist() == [True, True, False]


def test_selection_ignores_future_and_checks_both_clocks():
    dates = pd.bdate_range("2000-01-01", "2006-12-31")
    curves = pd.DataFrame(
        100.0,
        index=dates,
        columns=["SPY"] + [k + "_" + s for k in MODELS for s in ("2x", "late")],
    )
    curves.loc["2004":, ["scale_2x", "scale_late"]] = 130
    curves.loc["2004":, ["win_2x", "win_late"]] = 160
    curves.loc["2002", "win_late"] = 60
    assert choose(curves, 2005)[1] == "scale"
    curves.loc["2005":, "scale_2x"] = 5
    assert choose(curves, 2005)[1] == "scale"
    assert choose(curves, 2006)[1] == "base"
