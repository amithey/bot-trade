from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

from v123.analysis import contrasts, selections
from v123.model import MODELS, RETRY, Execution, calendar, reserve, retry, switch


def market():
    shape = (68, 4)
    signals = NS(
        rank=np.full(shape, 86.0),
        quality=np.full(shape, np.nan),
        rotated=np.ones((68, 2), bool),
    )
    panel = NS(
        spy=0,
        dates=pd.bdate_range("2024-01-02", periods=68),
        names=["SPY", "A", "B", "C"],
        member=np.ones(shape, bool),
        c=np.full(shape, 100.0),
        ma=np.full(shape, 85.0),
        ma50=np.full(shape, 95.0),
        mom=np.ones(shape),
        vol=np.full(shape, 0.02),
        valid=np.ones(shape, bool),
        rs=np.full(shape, 80.0),
        groups=np.ones(shape, int),
        returns=np.zeros(shape),
        extension_score=signals.rank,
        patient_policy=NS(signals=signals, limits=(0.0075, 0.1, 0.25, 15)),
    )
    state = {
        "queue": [{}],
        "cash": 750.0,
        "equity": 10000.0,
        "held": {0: {"qty": 70.0, "mark": 100.0}},
        "cool": {},
        "pause": 0,
        "emergency": False,
    }
    return panel, state, NS(cost=2)


def test_grid_and_calendar():
    assert set(MODELS.values()) == set(range(8))
    assert len(list(contrasts())) == 12
    dates = pd.bdate_range("2024-03-21", periods=10)
    gaps = calendar(dates)
    assert gaps[dates.get_loc("2024-04-01")] == 0
    assert gaps[dates.get_loc("2024-03-27")] == 3


def test_reserve_and_floor():
    p, s, r = market()
    s["held"][0]["qty"] = 51.0
    assert reserve(p, 65, s, r, 3, {})
    assert s["queue"][-1][0] == (-1.0, "reserve cash", 0.0)
    s["queue"] = [{0: (6, "core", 0.05), 1: (4, "leaders", 0.06)}]
    assert reserve(p, 65, s, r, 0, {})
    assert 0 < s["queue"][-1][0][0] < 2.5
    assert s["queue"][-1][1][0] == 4


def test_single_retry_after_partial():
    p, s, r = market()
    e = Execution(RETRY, {}, np.full(68, 99))
    s["queue"] = [{1: (5.0, "leaders", 0.08)}]
    assert e.plan(p, 63, s, r, 0) == {1: 0}
    e.shortfall(1, 0, 2.0, 64)
    s["queue"] = [{}]
    s["held"][1] = {"qty": 2.0, "mark": 100.0}
    assert e.plan(p, 64, s, r, 0) == {1: 0}
    assert s["queue"][-1][1] == (3.0, "retry add", 0.08)
    assert not e.waiting
    s["queue"] = [{}]
    assert not e.plan(p, 65, s, r, 0)


def test_wait_for_actual_cash():
    p, s, r = market()
    waiting = {2: (4.0, 67, 0)}
    s["cash"] = 0
    s["queue"] = [{0: (-7, "core", 0)}, {}]
    retry(p, 64, s, r, waiting, {})
    assert waiting and not s["queue"][-1]
    s["cash"] = 300
    s["queue"] = [{}]
    retry(p, 65, s, r, waiting, {})
    assert not waiting and 2.9 < s["queue"][-1][2][0] < 3


def test_cancel_on_expiry_failure_or_protection():
    for case in ["stop", "stale", "rank", "sell", "pause", "cool", "sector"]:
        p, s, r = market()
        e = Execution(RETRY, {}, np.full(68, 99))
        e.waiting[1] = (2.0, 63 if case == "stale" else 67, 0)
        if case == "sell":
            s["queue"][-1][1] = (-4.0, "trailing close", 0.0)
        if case == "rank":
            p.extension_score[65, 1] = 65
        if case == "pause":
            s["pause"] = 1
        if case == "cool":
            s["cool"][1] = 10
        if case == "sector":
            p.patient_policy.signals.rotated[65, 1] = False
        assert not e.plan(p, 65, s, r, int(case == "stop"))
        assert not e.waiting


def test_swap_accept_reject_and_stop():
    for diff, why, keep in [
        (0.005, "rotation", True),
        (0.007, "rotation", False),
        (0.001, "trailing close", False),
    ]:
        p, s, r = market()
        p.extension_score[65, 1] = 75
        s["held"][1] = {"qty": 4.0, "mark": 100.0}
        orders = {1: (-4.0, why, 0), 2: (4.0, "leaders", 0.05)}
        s["queue"] = [orders]
        edge = np.zeros(20)
        edge[17] = diff
        switch(p, 65, s, r, {2024: edge}, [])
        assert (not orders) == keep


def test_independent_measurement_uses_next_close_and_complete_horizon():
    p, _, _ = market()
    x = pd.DataFrame(
        {
            "ticker": ["A", "B"],
            "signal": p.dates[[1, 66]],
            "requested": [10.0, 10.0],
            "filled": [1.0, 0.0],
            "retried": [3.0, 0.0],
        }
    )
    p.c[1, 1] = 50
    p.c[23, 1] = 110
    p.c[23, 0] = 102
    result = selections(p, x)
    np.testing.assert_allclose(result.excess_21d.iloc[0], 8.0)
    assert np.isnan(result.excess_21d.iloc[1])
    assert result.fill_pct.tolist() == [40.0, 0.0]
    assert "excess_21d" not in x
