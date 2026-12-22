from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from v9.filings import annual
from v9.model import Selective, bins, bull, estimate, qualify, refill
from v9.replay import FLAGS


def test_first_filing_no_restatement_or_annual_sales_required():
    rows = []
    for filed, inc in [("2012-02-01", 10), ("2012-03-01", 99)]:
        for tag, value in [
            ("Assets", 100),
            ("NetIncomeLoss", inc),
            ("NetCashProvidedByUsedInOperatingActivities", 12),
        ]:
            rows.append(
                ["A", filed, "2011-01-01", "2011-12-31", tag, value, "10-K", filed]
            )
    data = pd.DataFrame(
        rows,
        columns=["symbol", "filed", "start", "end", "item", "value", "form", "accn"],
    )
    x = annual(data.iloc[::-1])
    assert x.income.tolist() == [10]
    assert x.assets.iloc[0] == 100


def test_factorial():
    assert sorted(n for k, n in FLAGS.items() if k != "guard") == list(range(8))
    assert FLAGS["full"] == 7


def test_bins_and_gate():
    a = np.array([65.0, 72.0, 79.0, 80.0, 86.0, 100.0])
    np.testing.assert_array_equal(bins(a), [13, 14, 15, 16, 17, 19])
    f = np.full(20, np.nan)
    f[13:18] = [0.006, 0.009, 0.004, 0.003, 0.001]
    s, enter = qualify(a, {2001: f}, 2001, 2, {2: True, 3: True})
    np.testing.assert_array_equal(enter, [False, True, False, False, False, False])
    np.testing.assert_array_equal(
        np.isfinite(s), [False, True, True, False, False, False]
    )
    assert qualify(a, {2001: f}, 2001, 1, {})[1][0]


def test_no_future_labels():
    dates = pd.bdate_range("2010-01-01", "2016-12-31")
    size = (len(dates), 12)
    p = NS(
        dates=dates,
        spy=0,
        valid=np.ones(size, bool),
        ma=np.ones(size),
        mom=np.ones(size),
        c=np.full(size, 100.0),
    )
    p.valid[:, 0] = False
    p.c[:, 1:] = 100 * np.exp(np.arange(len(dates))[:, None] * 0.001)
    rank = np.full(size, 77.0)
    values, audit = estimate(p, rank)
    assert np.isnan(values[2012]).all()
    assert values[2015][15] == pytest.approx(0.5 * np.expm1(0.063))
    a = audit.dropna(subset=["latest_label"])
    assert (a.latest_label.dt.year < a.year).all()
    p.c[dates.year >= 2015, 1:] = 10.0
    np.testing.assert_allclose(estimate(p, rank)[0][2015], values[2015])


def test_unused_allocation_goes_to_core():
    policy = Selective(0.7)
    targets = {0: (0.686, "core"), 1: (0.10, "leaders")}
    policy.allocate(targets, 0, set(), 0.294, 0)
    assert targets[0][0] == pytest.approx(0.88)
    assert sum(v[0] for v in targets.values()) == pytest.approx(0.98)


def test_bull_signal_requires_trend_and_breadth():
    p = NS(
        spy=0,
        c=np.full((25, 1), 150.0),
        ma50=np.full((25, 1), 120.0),
        ma=np.arange(25)[:, None] + 90.0,
        breadth=np.full(25, 0.6),
    )
    p.breadth[22] = 0.50
    p.c[23] = 119
    assert np.flatnonzero(bull(p)).tolist() == [21, 24]


def state():
    return {
        "queue": [{}],
        "cash": 1000,
        "equity": 10000,
        "emergency": False,
        "pause": 0,
        "cool": {},
    }


def test_refill_reserves_capital_and_ignores_sale_proceeds():
    p = NS(spy=0, c=np.array([[100.0, 50.0, 10.0]]))
    s = state()
    s["queue"] = [{1: (8, "leaders", 0.1), 2: (-20, "rotation", 0)}]
    refill(p, 0, s, 2)
    qty, reason, _ = s["queue"][-1][0]
    assert reason == "bull refill"
    assert (qty * 100 + 400) * 1.001 * 1.002 == pytest.approx(800)


@pytest.mark.parametrize("field", ["pause", "restore", "emergency"])
def test_refill_never_overrides_protection(field):
    p = NS(spy=0, c=np.array([[100.0]]))
    s = state()
    s[field] = True
    refill(p, 0, s, 2)
    assert s["queue"] == [{}]


def test_skip_pending_core_and_emergency():
    p = NS(spy=0, c=np.array([[100.0]]))
    s = state()
    s["queue"] = [{0: (2, "core", 0.05)}, {}]
    refill(p, 0, s, 2)
    assert not s["queue"][-1]
    s["queue"] = [{0: (-10, "risk brake", 0)}]
    refill(p, 0, s, 2)
    assert s["queue"][-1][0][0] == -10
