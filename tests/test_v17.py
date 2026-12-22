from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from v17.analysis import contrasts
from v17.model import (
    CORE_LIMIT,
    MODELS,
    RISK,
    Recovery,
    accrual,
    cash_base,
    constrain,
    limits,
)
from v17.walk import choose


def test_grid():
    assert sorted(MODELS.values()) == list(range(16))
    assert len(list(contrasts())) == 32
    assert all((MODELS[a] ^ MODELS[b]).bit_count() == 1 for _, a, b in contrasts())


def test_rates_known_before_allocation():
    dates = pd.bdate_range("2021-01-04", periods=10)
    rates = pd.Series(3.90, index=dates)
    x = accrual(dates, rates)
    assert x[5] == pytest.approx(0.0003)
    rates.iloc[4:] = 0.0
    y = accrual(dates, rates)
    np.testing.assert_array_equal(x[:6], y[:6])
    assert not y[6:].any()


def test_cash_excludes_pending_orders():
    p = SimpleNamespace(c=np.array([[120.0, 8.0]]))
    s = {"cash": 100.0, "queue": [{1: (4, "leaders", 0), 0: (-1, "sell", 0)}]}
    assert cash_base(p, 0, s, 2) == pytest.approx(100 - 32 * 1.001 * 1.002)
    s["cash"] = 10.0
    assert cash_base(p, 0, s, 2) == 0


def test_recovery_wait_and_reset():
    r = Recovery()
    assert r.cap(True, False, True) == 1.0
    assert r.cap(True, True, False) == 1.0
    assert [r.cap(True, False, True) for _ in range(5)] == [0.6] * 5
    assert r.cap(True, False, False) == 0.6
    assert [r.cap(True, False, True) for _ in range(11)] == [0.75] * 5 + [0.9] * 5 + [
        1.0
    ]
    r.cap(True, True, False)
    assert r.cap(False, False, True) == 1.0


def test_limits():
    p = SimpleNamespace(
        spy=0,
        c=np.full((22, 1), 90.0),
        ma50=np.full((22, 1), 96.0),
        ma=np.full((22, 1), 100.0),
        breadth=np.full(22, 0.3),
    )
    p.ma[0] = 105.0
    s = {"equity": 850.0, "peak": 1000.0}
    assert limits(p, 21, s, CORE_LIMIT | RISK, 0.3) == (0.1, 0.4)
    assert limits(p, 21, s, RISK, 0.2) == (1.0, 0.65)
    assert limits(p, 21, s, 0, 0.4) == (1.0, 1.0)


def test_never_weaken_existing_sale_or_duplicate():
    p = SimpleNamespace(spy=0, c=np.array([[100.0, 50.0]]))
    s = {
        "equity": 1000.0,
        "held": {0: {"qty": 7, "mark": 100}, 1: {"qty": 3, "mark": 50}},
        "queue": [{}],
    }
    assert constrain(p, 0, s, 1.0, 0.6)
    assert s["queue"][0][0][0] == pytest.approx(-2.5)
    assert not constrain(p, 0, s, 1.0, 0.75)
    s["queue"].append({})
    assert not constrain(p, 0, s, 0.1, 0.35)
    assert not s["queue"][-1]


def test_walk_includes_sell_clock_and_past_only():
    dates = pd.bdate_range("2000-01-01", "2006-12-31")
    curves = pd.DataFrame(
        100.0,
        index=dates,
        columns=["SPY"] + [k + "_" + s for k in MODELS for s in ("2x", "late", "sell")],
    )
    for k, v in [("core", 140), ("carry", 125)]:
        curves.loc["2004":, [k + "_" + s for s in ("2x", "late", "sell")]] = v
    curves.loc["2002", "core_sell"] = 60
    assert choose(curves, 2005)[1] == "carry"
    curves.loc["2005":, "carry_2x"] = 5
    assert choose(curves, 2005)[1] == "carry"
    assert choose(curves, 2006)[1] == "base"
    curves.loc["2002"] = 50.0
    assert choose(curves, 2005)[-1] == 0
