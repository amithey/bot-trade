from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

from v122.analysis import contrasts
from v122.diagnostics import shift_orders
from v122.extract import surprise
from v122.model import MODELS, blend, business, excess, releases, schedule


def test_paired_grid():
    assert len(MODELS) == 8 and len(list(contrasts())) == 12
    orig = np.array([95.0, 60.0])
    data = {
        "business": np.array([np.nan, 100]),
        "event": np.array([np.nan, 80]),
        "excess": np.array([np.nan, 30]),
    }
    np.testing.assert_allclose(blend(orig, data, 7), [95, 62])
    np.testing.assert_allclose(orig, [95, 60])


def test_sides_and_reservations():
    buy = (2, "leaders", 0.05)
    sell = (-1, "core", 0)
    s = {"held": {0: {}}, "queue": [{1: buy, 0: sell}]}
    assert schedule(s, 0, 2, 1) == 0
    assert s["queue"] == [{0: sell}, {1: buy}]
    s = {"held": {i: {} for i in range(1, 9)}, "queue": [{1: sell, 9: buy, 0: buy}]}
    assert schedule(s, 0, 1, 2) == 1
    assert s["queue"] == [{0: buy}, {1: sell}]


def test_same_delay_changes_nothing():
    s = {"queue": [{0: (1, "core", 0.05)}]}
    assert schedule(s, 0, 2, 2) == 0 and len(s["queue"]) == 1


def test_actual_surprise_only():
    assert surprise("Q1 Adjusted EPS $1.25 Beats $1.10 Estimate") == (1.25, 1.1)
    assert surprise("Q1 EPS $0.25 Misses $0.30 Est.") == (0.25, 0.3)
    assert surprise("Q3 EPS $0.25 Beats $0.30 Est.") is None
    assert surprise("Sees Q4 EPS $0.40 Beats $0.30 Estimate") is None


def test_no_backfill_before_snapshot():
    c = pd.DataFrame(
        {
            "symbol": ["A"],
            "report_date": ["2024-04-12"],
            "fiscal_quarter_ending": ["2024-03-31"],
        }
    )
    x = pd.DataFrame(
        {
            "symbol": ["A"],
            "report_date": ["2024-04-29"],
            "quarter": ["2024-03-31"],
            "eps_actual": [2],
            "eps_estimate": [1.9],
        }
    )
    assert releases(x, c).date.iloc[0] == pd.Timestamp("2024-04-29")
    assert releases(x.assign(report_date="2024-04-01"), c).empty
    assert releases(x, pd.concat([c, c])).empty


def test_sector_score_no_future_and_missing():
    r = np.random.default_rng(1202).normal(0, 0.02, (161, 5))
    p = NS(
        returns=r,
        groups=np.tile([0, 0, 1, 1, 0], (161, 1)),
        labels=["Unknown", "XLF"],
        names=["SPY", "XLF", "a", "b", "c"],
        spy=0,
        valid=np.ones_like(r, bool),
    )
    a = excess(p)
    assert np.isnan(a[:, 4]).all() and np.isfinite(a[-1, 2])
    p.returns[150:] *= 4
    np.testing.assert_allclose(excess(p)[:150], a[:150])


def test_fiscal_growth_uses_comparatives_on_same_filing():
    rows = []
    for q, end, filing, values in [
        (1, "03-31", "2021-04-29", [110, 11, 1.1]),
        (2, "06-30", "2021-07-31", [125, 15, 1.4]),
    ]:
        for yr, v in [(2020, [100, 10, 1.0]), (2021, values)]:
            for k, n in zip(
                ["Revenues", "NetIncomeLoss", "EarningsPerShareDiluted"], v
            ):
                rows.append(
                    [
                        "S",
                        str(q),
                        filing,
                        "10-Q",
                        f"Q{q}",
                        f"{yr}-01-01",
                        f"{yr}-{end}",
                        k,
                        "USD" if k != "EarningsPerShareDiluted" else "USD/shares",
                        n,
                    ]
                )
    d = pd.DataFrame(
        rows,
        columns=[
            "symbol",
            "accn",
            "filed",
            "form",
            "fp",
            "start",
            "end",
            "item",
            "unit_type",
            "value",
        ],
    )
    z = business(d)
    assert len(z) == 1
    np.testing.assert_allclose(
        z[["sales_accel", "eps_accel", "margin_change"]].iloc[0], [0.15, 0.3, 0.02]
    )
    assert business(d.assign(filed="2021-07-31")).empty


def test_fixed_orders_sign_and_missing():
    p = NS(
        dates=pd.date_range("2016-01-01", periods=2),
        names=["A"],
        c=np.array([[100], [101]]),
    )
    t = pd.DataFrame(
        {
            "date": p.dates[[0, 0, 1]],
            "ticker": "A",
            "action": ["BUY", "SELL", "SELL"],
            "qty": 1,
            "fill": [100.1, 99.9, 100],
            "reason": "core",
        }
    )
    a = shift_orders(p, t)
    assert a.change.iloc[0] < 0 < a.change.iloc[1]
    assert np.isnan(a.change.iloc[2])


def test_no_ninth_position_before_settlement():
    from v122.model import enforce_slots

    state = {"held": {j: {"qty": 2} for j in range(9)}}
    due = {1: (-2, "membership exit", 0), 9: (2, "leaders", 0.1)}
    quotes = np.ones(10)
    original = due.copy()
    assert not enforce_slots(state, due, 0, quotes)
    assert due == original
    quotes[1] = np.nan
    assert enforce_slots(state, due, 0, quotes) == [9]
    assert set(due) == {1}
    due = {1: (-1, "rebalance", 0), 9: (2, "leaders", 0.1)}
    assert enforce_slots(state, due, 0, np.ones(10)) == [9]
