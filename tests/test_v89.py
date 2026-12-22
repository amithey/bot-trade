from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from v8.leadership.model import IndexOnly, business, changes, combine, leadership
from v8.leadership.replay import MODELS, SCENARIOS
from v8.leadership.validation import evaluate
from v8.panel import SECTORS


def reports(n=10):
    q = np.arange(n)
    end = pd.date_range("2014-03-31", periods=n, freq=pd.offsets.QuarterEnd())
    return pd.DataFrame(
        {
            "symbol": "A",
            "end": end,
            "filed": end + pd.Timedelta(days=30),
            "q": 1 + q % 4,
            "income": 20.0 + q,
            "sales": 100.0 + q,
            "cashflow": 30.0 + q,
        }
    )


def test_ttm_and_growth():
    d = reports()
    r = changes(d)
    assert len(r) == 2
    assert r.iloc[0].sales_accel == pytest.approx(16 / 410 - 16 / 406)
    assert r.iloc[0].income_margin == pytest.approx(106 / 426 - 90 / 410)
    assert r.iloc[0].cashflow_margin == pytest.approx(146 / 426 - 130 / 410)
    d.loc[9, "income"] = 1e12
    pd.testing.assert_series_equal(changes(d).iloc[0], r.iloc[0])


def test_missing_or_out_of_order_quarter():
    d = reports()
    assert changes(d.drop(4)).empty
    d.loc[5, "filed"] = d.loc[7, "filed"]
    assert changes(d).empty
    with pytest.raises(ValueError):
        changes(pd.concat([d, d.iloc[:1]]))


def test_score_activates_after_filing_and_expires():
    e = changes(reports(9))
    p = SimpleNamespace(
        c=np.ones((100, 1)),
        member=np.ones((100, 1), bool),
        valid=np.ones((100, 1), bool),
        names=["A"],
        dates=pd.bdate_range(e.date.iloc[0] - pd.Timedelta(days=2), periods=100),
    )
    scores = business(p, e)
    first = p.dates.searchsorted(e.date.iloc[0], side="right")
    assert np.isnan(scores[:first]).all()
    assert (scores[first : first + 95] == 100).all()
    assert np.isnan(scores[first + 95 :]).all()


def test_missing_weights_go_back_to_base():
    base = np.full(4, 60.0)
    a = np.array([100.0, np.nan, 100.0, np.nan])
    b = np.array([0.0, 0.0, np.nan, np.nan])
    np.testing.assert_allclose(combine(base, a, b), [59, 51, 68, 60])
    np.testing.assert_allclose(base, 60)


def test_leadership_uses_breadth_momentum_and_peers():
    shape = (130, 99)
    p = SimpleNamespace(
        c=np.full(shape, 100.0),
        ma=np.full(shape, 99.0),
        names=[*SECTORS, *map(str, range(90))],
        labels=["Unknown", *SECTORS],
        rs=np.broadcast_to(np.arange(99), shape),
        groups=np.broadcast_to(
            np.r_[np.zeros(9), np.repeat(np.arange(1, 10), 10)], shape
        ),
        valid=np.ones(shape, bool),
    )
    p.valid[:, :9] = False
    p.c[126:, :9] += np.arange(9)
    p.c[:, 9:19] = 95
    out = leadership(p)
    assert np.isnan(out[:126]).all()
    assert out[126, 98] > out[126, 97] > out[126, 18]
    p.c[129, :] = 123
    np.testing.assert_allclose(leadership(p)[:129], out[:129])
    p.valid[:, 49:] = False
    assert np.isnan(leadership(p)).all()


def test_index_control_is_exclusive():
    policy = IndexOnly()
    targets = {0: (0.98, "core"), 1: (0.1, "leaders")}
    assert policy.core(None, 0) == 1
    policy.allocate(targets, 0, set(), 0, 0)
    assert targets == {0: (0.98, "core")}
    with pytest.raises(ValueError):
        policy.allocate(targets, 0, set(), 0.30, 0)


def test_all_controls_run_at_same_cost_and_delay():
    assert set(MODELS) == {"base", "guard", "business", "sectors", "full"}
    assert SCENARIOS == {
        "1x": (1, 1, False),
        "2x": (2, 1, False),
        "late": (2, 2, False),
        "stress": (2, 1, True),
    }


def test_disjoint_windows_and_strict_drawdown():
    idx = pd.date_range("2000-01-01", "2026-01-01", freq="MS")
    e = pd.DataFrame(100.0, index=idx, columns=["SPY", *(k + "_2x" for k in MODELS)])
    e.loc["2000-02-01", "full_2x"] = 60.0
    e.loc["2001-01-01":, "full_2x"] = 150.0
    result = evaluate(e)
    a = result[result.model == "full"]
    assert len(a) == 22 and a.disjoint.sum() == 5
    assert a.iloc[0].edge > 1 and not a.iloc[0].passed
