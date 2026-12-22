from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from v8.engine import book
from v8.extension.replay import PLAIN
from v8.resilient.model import filings, persistent, protect, regimes, restore, selection
from v8.resilient.replay import cases, spread_interval
from v8.resilient.report import KEYS, crises


def market():
    c = np.full((350, 3), 100.0)
    valid = np.ones(c.shape, bool)
    valid[:, 0] = False
    return SimpleNamespace(
        dates=pd.bdate_range("2000-01-03", periods=len(c)),
        spy=0,
        names=["SPY", "A", "B"],
        c=c,
        ma=c.copy(),
        ma50=c.copy(),
        valid=valid,
        member=valid.copy(),
        returns=c * 0,
        rs=c * 0.7,
        tech=c * 0.6,
        sector=c * 0.5,
        liq=c * 0.6,
        news=c * 0,
        breadth=np.full(len(c), 0.4),
    )


def reports(p):
    return pd.DataFrame(
        [
            {
                "symbol": "A",
                "filed": p.dates[253],
                "score": 100,
                "income": 1,
                "cashflow": 1,
            }
        ]
    )


def test_first_use_after_filing_and_expiry():
    p = market()
    a = filings(p, reports(p))
    assert np.isnan(a[:254]).all()
    assert (a[254:349, 1] == 100).all()
    assert np.isnan(a[349:]).all()
    assert np.isnan(a[:, 2]).all()


def test_future_and_ineligible_prices_have_no_vote():
    p = market()
    p.c[:, 1] += np.arange(len(p.c))
    p.valid[:, 2] = False
    combined, technical, coverage = selection(p, reports(p))
    assert combined[254, 1] > technical[254, 1]
    assert not coverage[253, 1]
    assert combined[253, 1] == technical[253, 1]
    p.c[:, 2] *= 10000
    p.c[270:] *= 0.5
    np.testing.assert_allclose(selection(p, reports(p))[0][:270, 1], combined[:270, 1])


def test_monthly_switch_and_daily_alternative():
    p = market()
    i = next(i for i in range(253, 300) if p.dates[i].month != p.dates[i - 1].month)
    p.c[i:, 0] = 70
    p.ma[i:, 0] = 90
    p.ma50[i:, 0] = 75
    p.c[i + 1 :, 0] = 80
    p.breadth[i + 1 :] = 0.6
    assert regimes(p)[i : i + 10].all()
    assert not regimes(p)[:i].any()
    assert persistent(p)[i : i + 5].all()
    assert not persistent(p)[i + 5]
    p.c[i + 10 :, 0] = 120
    assert not regimes(p)[i + 32]
    assert regimes(p)[i + 10]


def test_flat_average_does_not_trigger_main_rule():
    p = market()
    p.c[250:, 0] = 70
    assert regimes(p, True).any()
    assert not regimes(p).any()


def positions():
    s = book()
    s.update(
        cash=1000,
        held={0: {"qty": 80, "mark": 100}, 1: {"qty": 10, "mark": 100}},
        queue=[{}],
    )
    return s


def test_crisis_prevents_buys_but_preserves_stops():
    s = positions()
    s["queue"][-1] = {1: (-10, "stop", 0), 2: (1, "leaders", 0.1), 0: (-2, "core", 0)}
    protect(market(), 0, s, 0.25)
    assert s["queue"][-1] == {0: (-55, "crisis trim", 0), 1: (-10, "stop", 0)}


def test_pending_sale_does_not_trigger_second_trim():
    s = positions()
    s["queue"].insert(0, {0: (-65, "crisis trim", 0)})
    protect(market(), 0, s, 0.25)
    assert not s["queue"][-1]


@pytest.mark.parametrize("brake", ["pause", "emergency", "cool"])
def test_return_to_market_obeys_brakes(brake):
    s = positions()
    s[brake] = {0: 1} if brake == "cool" else 1
    restore(market(), 0, s, PLAIN)
    assert not s["queue"][-1]


def test_restore_budget_reserves_pending_orders():
    s = positions()
    s["queue"][-1][1] = (2, "leaders", 0.1)
    restore(market(), 0, s, PLAIN)
    assert (s["queue"][-1][0][0] + 2) * 100 * 1.001 * 1.0005 == pytest.approx(800)


def test_paired_control_and_spec():
    x = pd.Series(
        np.linspace(10000, 12000, 252), index=pd.bdate_range("2000-01-01", periods=252)
    )
    np.testing.assert_allclose(spread_interval(x, x), 0)
    assert cases()["V8.5 2x"].cost == 2
    assert cases()["V8.5 2x"].guard == "trend"


def test_crisis_dates_are_shared_and_incomplete_recovery_is_missing():
    x = np.full(80, 100.0)
    x[1:4] = [82, 75, 110]
    x[-1] = 70
    e = pd.DataFrame(
        {k: x.copy() for k in KEYS}, index=pd.bdate_range("2000-01-03", periods=len(x))
    )
    e.loc[e.index[2], "V8.5 2x"] = 90
    c = crises(e)
    assert len(c) == 2 * len(KEYS)
    assert c.iloc[0]["drop"] == -25
    assert c.iloc[3]["drop"] == pytest.approx(-10)
    assert c.iloc[3].rebound == pytest.approx(100 * (100 / 90 - 1))
    assert c.tail(4).rebound.isna().all()
