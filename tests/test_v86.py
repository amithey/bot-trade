from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from v8.adaptive.features import annual, margins, outcomes, walk
from v8.adaptive.model import Leaders, levels, transition
from v8.adaptive.replay import cases, merger_estimates
from v8.engine import book
from v8.extension.replay import PLAIN
from v8.extension.settlement import Ledger


def panel(n=400):
    dates = pd.bdate_range("2000-01-03", periods=n)
    c = np.full((n, 25), 100.0)
    return SimpleNamespace(
        dates=dates,
        c=c,
        spy=0,
        ma=c.copy(),
        ma50=c.copy(),
        breadth=np.full(n, 0.3),
        valid=c > 0,
        rs=c * 0.9,
        tech=c * 0.65,
        vol=c * 0.0002,
        groups=np.zeros_like(c),
    )


def test_step_down_and_early_recovery():
    p = panel()
    p.c[252:, 0] = 70
    p.ma[252:, 0] = np.linspace(98, 90, len(p.c) - 252)
    p.ma50[252:, 0] = 80
    p.c[310:, 0] = 85
    p.c[310:, 1:] = 140
    p.breadth[310:] = 0.6
    slow = levels(p, False)
    fast = levels(p, True)
    assert np.diff(slow).max() == 1
    assert set(slow) == {0, 1, 2, 3}
    assert slow[311] > 0 and fast[310] > 0 and fast[311] == 0
    assert not fast[311:].any()
    p.c[312:] = 1
    np.testing.assert_array_equal(fast[:312], levels(p, True)[:312])


@pytest.mark.parametrize("weak", ["rs", "quality", "stage", "trend"])
def test_tilt_requires_confirmation(weak):
    p = panel()
    p.ma50[:] = 95
    p.ma[:] = 90
    quality = np.zeros_like(p.c)
    quality[0, 1] = 80
    stages = np.zeros(len(p.c))
    policy = Leaders(p, quality, "Balanced", stages)
    original = {0: (0.7, "core"), 1: (0.04, "leaders"), 2: (0.04, "leaders")}
    changed = original.copy()
    policy.allocate(changed, 0, set(), 0.1, 0)
    assert changed[1][0] == pytest.approx(0.05)
    assert changed[2][0] == pytest.approx(0.03)
    assert sum(v[0] for v in changed.values()) == pytest.approx(0.78)
    if weak == "stage":
        stages[0] = 1
    elif weak == "rs":
        p.rs[0, 1] = 40
    elif weak == "trend":
        p.ma[0, 1] = 101
    else:
        quality[0, 1] = np.nan
    unchanged = original.copy()
    policy.allocate(unchanged, 0, set(), 0.1, 0)
    assert unchanged == original


def test_tilt_obeys_group_constraint():
    p = panel()
    p.ma50[:] = 95
    p.ma[:] = 90
    quality = np.zeros_like(p.c)
    quality[0, 1] = 80
    policy = Leaders(p, quality, "Balanced", np.zeros(len(p.c)))
    targets = {
        0: (0.7, "core"),
        1: (0.04, "leaders"),
        2: (0.04, "leaders"),
        3: (0.17, "retain winner"),
    }
    policy.allocate(targets, 0, set(), 0.28, 0)
    assert targets[1][0] == 0.04


def test_training_embargo_and_future_independence():
    p = panel(2200)
    rng = np.random.default_rng(42)
    p.c = np.exp(np.cumsum(rng.normal(0, 0.02, p.c.shape), axis=0))
    p.rs[:] = rng.uniform(0, 100, p.c.shape)
    result, audit = walk(p, p.rs, p.tech, p.rs)
    assert len(audit) >= 2 and (audit.last_label < audit.predict_from).all()
    assert (audit.first_signal.dt.year >= audit.year - 5).all()
    assert audit.months.min() >= 36
    cutoff = audit.iloc[0].predict_from
    p.c[p.dates >= cutoff] *= rng.uniform(0.1, 10, p.c[p.dates >= cutoff].shape)
    other, new = walk(p, p.rs, p.tech, p.rs)
    pd.testing.assert_series_equal(audit.iloc[0], new.iloc[0])
    np.testing.assert_allclose(
        result[p.dates.year == cutoff.year], other[p.dates.year == cutoff.year]
    )
    np.testing.assert_allclose(result[p.dates < cutoff], p.rs[p.dates < cutoff])


def test_missing_label_uses_last_mark():
    np.testing.assert_allclose(
        outcomes(np.array([[10.0, 10.0], [11.0, 10.0], [np.nan, 10.0]])), [0.5, 1.0]
    )


def test_annual_first_filing_and_no_late_restatement():
    items = ["NetIncomeLoss", "Revenues", "NetCashProvidedByUsedInOperatingActivities"]
    data = pd.DataFrame(
        [
            {
                "symbol": "A",
                "start": "2019-01-01",
                "end": "2019-12-31",
                "form": "10-K",
                "accn": day,
                "filed": day,
                "item": k,
                "value": amount * scale if k != "Revenues" else amount,
            }
            for day, scale in [("2020-02-01", 1), ("2020-03-10", 5)]
            for k, amount in zip(items, [10, 100, 20])
        ]
    )
    f = margins(annual(data))
    assert len(f) == 1 and f.iloc[0].score == 75
    assert f.iloc[0].date == pd.Timestamp("2020-02-01")


def test_cash_rich_book_does_not_buy_on_crisis_entry(monkeypatch):
    p = panel()
    s = book()
    s["day"] = "prior"
    s["queue"] = [{1: (1, "leaders", 0.1)}]
    monkeypatch.setattr("v8.adaptive.model.advance", lambda *args: [])
    transition(p, 0, s, PLAIN, None, 1)
    assert not s["queue"][-1]
    s["level"] = 2
    transition(p, 1, s, PLAIN, None, 1)
    assert s["queue"][-1][0][1] == "staged recovery"
    assert s["queue"][-1][0][0] * 100 * 1.001 * 1.0005 == pytest.approx(8000)


def test_ledger_and_case_controls():
    ledger = Ledger(merger_estimates())
    assert ledger("FRX-201406", "2014-07-08", 99, 0.9) == pytest.approx(
        26.04 + 219 * 0.3306
    )
    assert cases()["V8.6 2x"].cost == 2
    assert cases()["Static"].rank == "extended"
    assert cases()["Selection 2x"].guard == "off"
