from types import SimpleNamespace

import numpy as np
import pandas as pd

from v14.analysis import contrasts
from v14.features import calibrate, learn
from v14.model import BULL, FILLS, MODELS, QUALITY, QUIET, Manager, rank, turnover
from v14.walk import choose


def test_grid():
    assert sorted(MODELS.values()) == list(range(16))
    comparisons = list(contrasts())
    assert len(comparisons) == 32
    for _, a, b in comparisons:
        assert (MODELS[a] ^ MODELS[b]).bit_count() == 1


def test_scores_apply_to_correct_sessions():
    base = np.full((3, 2), 80.0)
    arrays = {"breakout": np.full_like(base, 5.0), "quality": np.full_like(base, -2.0)}
    flags = np.array([BULL, FILLS | QUALITY, QUIET])
    assert rank(base, arrays, flags)[:, 0].tolist() == [85, 83, 85]
    assert (base == 80).all()


def test_breakout_minimum_and_bound():
    g = np.repeat([0, 1, 2], [100, 100, 99])
    wins = g > 0
    assert not calibrate(g, wins, 23)[-1].any()
    delta = calibrate(g, wins, 24)[-1]
    assert delta[0] == -6 and delta[1] == 6 and delta[2] == 0


def test_label_causality():
    dates = pd.bdate_range("2000-01-01", "2005-12-31")
    n = len(dates)
    p = SimpleNamespace(c=np.ones((n, 3)), dates=dates, spy=2)
    i = np.arange(260, n - 3, 4)
    p.c[i, 0] = 1.02
    p.c[i, 1] = 1.03
    p.c[i + 1, 0] = 1.025
    p.c[i + 2, 1] = 1.01
    p.c[i + 3, 0] = 1.015
    v = pd.DataFrame(np.ones_like(p.c))
    v.iloc[i, 1] = 3
    events = np.zeros_like(p.c, bool)
    events[i, :2] = True
    bonus = np.zeros_like(p.c)
    bonus[i, 0] = 2
    bonus[i, 1] = 5
    bonus[i + 1, 0] = 2
    known = np.ones_like(p.c, bool)
    q, a = learn(p, v, bonus, known, events)
    assert (a.last_label.dropna().dt.year < a.loc[a.last_label.notna(), "year"]).all()
    assert not q[events].any()
    assert (q != 0).any()
    p.c[-70:, 0] *= 1.5
    changed, b = learn(p, v, bonus, known, events)
    pd.testing.assert_frame_equal(a, b)
    np.testing.assert_array_equal(q[:-70], changed[:-70])


def test_walk_uses_only_past_and_rejects_drawdown():
    d = pd.bdate_range("2000-01-01", "2006-12-31")
    a = np.ones(len(d)) * 100
    x = {"SPY": a}
    for name in MODELS:
        for clock in ("2x", "late"):
            x[name + "_" + clock] = a.copy()
    e = pd.DataFrame(x, index=d)
    e.loc["2004":, ["bull_2x", "bull_late"]] = 120.0
    e.loc["2004":, ["quiet_2x", "quiet_late"]] = 170.0
    e.loc["2002", "quiet_late"] = 55.0
    assert choose(e, 2005)[1] == "bull"
    e.loc["2005":, "bull_late"] = 10
    assert choose(e, 2005)[1] == "bull"
    assert choose(e, 2006)[1] == "base"


def test_turnover_never_skips_exits_or_cap():
    p = SimpleNamespace(
        spy=0,
        patient_policy=SimpleNamespace(limits=(0.0075, 0.10, 0.25, 15)),
        vol=np.full((1, 4), 0.01),
        groups=np.array([[0, 1, 2, 3]]),
    )
    orders = {
        1: (-1, "rebalance", 0),
        2: (-1, "trailing close", 0),
        3: (-1, "rebalance", 0),
    }
    state = {
        "equity": 1000,
        "queue": [orders],
        "held": {k: {"qty": q, "mark": 10} for k, q in [(1, 8), (2, 1), (3, 11)]},
    }
    assert turnover(p, 0, state) == 1
    assert set(orders) == {2, 3}


def test_manager_bull_and_defense():
    p = SimpleNamespace(
        spy=0,
        c=np.array([[100.0]]),
        ma=np.array([[110.0]]),
        ma50=np.array([[99.0]]),
        extension_score=None,
    )
    s = SimpleNamespace(rank=None, forecast={}, gaps=None)
    manager = Manager(s, [True])
    state = {
        "queue": [{}],
        "equity": 1000,
        "cash": 500,
        "pause": 0,
        "emergency": False,
        "cool": {},
    }
    manager.configure(BULL | FILLS)
    r = SimpleNamespace(cost=2)
    manager.plan(p, 0, state, r, 1)
    assert not state["queue"][-1]
    manager.plan(p, 0, state, r, 0)
    q, why, _ = state["queue"][-1][0]
    assert why == "bull core" and q * 100 * 1.002 * 1.001 <= 497.500001
    manager.waiting[1] = (3, 5, 2)
    manager.configure(QUIET)
    assert not manager.waiting
