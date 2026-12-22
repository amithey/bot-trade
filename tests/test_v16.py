from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from v16.analysis import contrasts
from v16.model import BUDGET, MODELS, PLAN, Manager, Priority, slice_size, unsafe
from v16.walk import choose


def test_stable_ordering_keeps_eligibility_and_incumbents():
    scores = np.full((7, 4), 75.0)
    scores[4] = [95, 90, 58, 85]
    valid = np.ones_like(scores, bool)
    valid[0, 3] = False
    view = Priority(
        SimpleNamespace(score=scores), SimpleNamespace(valid=valid), {"held": {1: {}}}
    )
    np.testing.assert_array_equal(view[4], scores[4])
    view.enabled = True
    np.testing.assert_array_equal(view[4], [87, 90, 58, 85])
    scores[5:] = 0
    np.testing.assert_array_equal(view[4], [87, 90, 58, 85])


def test_risk():
    state = {"peak": 100, "equity": 91, "queue": [{}, {1: (2, "buy", 0)}]}
    assert not unsafe(state, 0.015)
    assert unsafe(state, 0.016)
    state["equity"] = 90
    assert unsafe(state, 0.01)
    state["equity"] = 100
    state["queue"][0][2] = (-1, "sell", 0)
    assert unsafe(state, 0.01)


def test_slice_size():
    assert slice_size({"budget": 100, "balance": 40}, 10, 1.01) == pytest.approx(
        20 / 10.1
    )
    assert slice_size({"budget": 100, "balance": 9}, 10, 1.01) == pytest.approx(
        9 / 10.1
    )
    assert slice_size({"budget": 100, "balance": -1}, 10, 1) == 0


def test_anchored_plan_survives_switch():
    m = Manager(SimpleNamespace(rank=None, forecast={}, gaps=None))
    m.records[1] = (100, 50.0, 500.0, PLAN | BUDGET)
    m.openings[1] = 2
    m.config16 = 0
    h = {"initial": 52.0}
    m.bought16(104, 3, "retry entry", h, 1, 102, 312.0)
    assert h["initial"] == 52 and h["anchor16"] == 50
    assert h["last_slice"] == 100 and h["deadline"] == 121
    m.bought16(111, 3, "stage add", h, None, 109, 100.0)
    assert h["balance"] == 88 and h["last_slice"] == 109 and h["slice"] == 1


def test_grid():
    assert sorted(MODELS.values()) == list(range(16))
    pairs = list(contrasts())
    assert len(pairs) == 32
    assert all((MODELS[a] ^ MODELS[b]).bit_count() == 1 for _, a, b in pairs)


def test_selection_ignores_future_and_checks_both_clocks():
    dates = pd.bdate_range("2000-01-01", "2006-12-31")
    curves = pd.DataFrame(
        100.0,
        index=dates,
        columns=["SPY"] + [k + "_" + s for k in MODELS for s in ("2x", "late")],
    )
    curves.loc["2004":, ["stable_2x", "stable_late"]] = 130
    curves.loc["2004":, ["guard_2x", "guard_late"]] = 160
    curves.loc["2002", "guard_late"] = 60
    assert choose(curves, 2005)[1] == "stable"
    curves.loc["2005":, "stable_2x"] = 5
    assert choose(curves, 2005)[1] == "stable"
    assert choose(curves, 2006)[1] == "base"
