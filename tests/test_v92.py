from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from v8.rotation.report import gate
from v9.flexible.validation import stability
from v9.leaders.model import (
    DATA,
    MODELS,
    SWAP,
    TILT,
    WIN,
    Leaders,
    annual_score,
    cumulative,
    enrich,
    worth_switching,
)
from v9.leaders.validation import evaluate


def test_all_subsets():
    assert sorted(MODELS.values()) == list(range(16))
    assert MODELS["base"] == 0 and MODELS["full"] == SWAP | WIN | TILT | DATA


def test_round_trip():
    assert not worth_switching(0.01, 0.004, 2)
    assert worth_switching(0.01, 0.004, 1)
    assert not worth_switching(np.nan, -0.018, 1)
    assert not worth_switching(0.018, np.nan, 1)


def test_comparable_ytd_ignores_later_restatements_and_single_quarter():
    rows = []
    for year, multiple in [(2020, 1), (2021, 2), (2023, 1)]:
        for k in ("NetIncomeLoss", "NetCashProvidedByUsedInOperatingActivities"):
            for start, pub, v in [
                ("01-01", "07-22", 10 * multiple),
                ("01-01", "08-15", 100),
                ("04-01", "07-18", 1),
            ]:
                rows.append(
                    {
                        "symbol": "X",
                        "fp": "Q2",
                        "item": k,
                        "form": "10-Q",
                        "filed": f"{year}-{pub}",
                        "start": f"{year}-{start}",
                        "end": f"{year}-06-30",
                        "accn": f"{year}-{pub}",
                        "value": v,
                    }
                )
    out = cumulative(pd.DataFrame(rows))
    assert len(out) == 1 and out.score.item() == 87.5
    assert out.date.item() == pd.Timestamp("2021-07-22")


def test_annual_no_future_merge():
    a = {"symbol": "X", "end": "2020-12-31"}
    annual = pd.DataFrame(
        [
            {
                **a,
                "filed": "2021-01-21",
                "assets": 100,
                "income": 0,
                "cashflow": 0,
                "accn": "a",
            }
        ]
    )
    later = pd.DataFrame([{**a, "date": "2021-01-25", "score": 100, "accn": "b"}])
    assert annual_score(annual, later).score.item() == 50


def sample(flags):
    v = np.full((70, 4), 100.0)
    p = NS(
        spy=0,
        names=["SPY", "OLD", "NEW", "Y"],
        dates=pd.bdate_range("2020-01-01", periods=len(v)),
        valid=v > 0,
        member=v > 0,
        ma=v - 20,
        ma50=v - 10,
        c=v,
        rs=v - 20,
        vol=v * 0.0002,
        returns=v * 0,
        groups=np.ones_like(v, int),
        extension_score=v - 20,
    )
    e = np.full(20, np.nan)
    s = NS(
        stages=np.zeros(len(v), int),
        rising=np.ones(len(v), bool),
        estimates=({2020: e}, {2020: e}),
        supports=v > 0,
    )
    state = {"held": {1: {"qty": 3, "mark": 100, "entry": 80}}, "equity": 10000}
    return Leaders(p, state, NS(profile="Balanced", cost=2), s, flags)


def test_next_session_and_no_data_fallback():
    p = sample(0).p
    d = pd.DataFrame([{"symbol": "OLD", "date": p.dates[0], "score": 100}])
    q = pd.DataFrame(
        [
            {
                "symbol": "OLD",
                "filed": p.dates[0],
                "income": 1,
                "cashflow": 2,
                "sales_growth": 0.1,
                "income_growth": 0.1,
            }
        ]
    )
    improved, extra, support = enrich(p, p.extension_score, q, d, d)
    assert not extra[0].any() and support[1, 1] and not support[0, 1]
    assert improved[1, 1] == pytest.approx(82.4)
    assert improved[1, 2] == improved[0, 1] == 80


def test_protection_overrides_bull():
    a = sample(TILT)
    assert a.core(a.p, 65) == 0.60
    a.signals.stages[65] = 1
    assert a.core(a.p, 65) == 0.70
    a.signals.rising[64] = False
    assert a.core(a.p, 64) == 0.70
    assert sample(WIN).core(a.p, 63) == 0.70


def test_winners_require_all_conditions():
    a = sample(WIN)
    h = a.state["held"][1]
    assert a.keep(a.p, 65, 1, h)
    assert not a.keep(a.p, 65, 0, h)
    assert not a.keep(a.p, 65, 1, {**h, "entry": 95})
    a.signals.supports[65, 1] = False
    assert not a.keep(a.p, 65, 1, h)
    a.p.rs[64, 1] = 55
    assert not a.keep(a.p, 64, 1, h)


@pytest.mark.parametrize("reason", ["membership exit", "trailing close", "trend lost"])
def test_no_veto_of_risk_sales(reason):
    a = sample(SWAP | WIN)
    targets = {0: (0.686, "core"), 1: (0, reason), 2: (0.03, "leaders")}
    a.allocate(targets, 0, set(), 0.294, 65)
    assert targets[1] == (0, reason) and 2 in targets and not a.audit


def test_switching_veto_or_replace():
    a = sample(SWAP)
    targets = {0: (0.686, "core"), 2: (0.03, "leaders")}
    a.allocate(targets, 0, set(), 0.294, 65)
    assert targets[1][0] == 0.03 and 2 not in targets
    a.signals.estimates[0][2020][16] = 0
    a.signals.estimates[0][2020][17] = 0.007
    a.p.extension_score[65, 2] = 85
    targets = {0: (0.686, "core"), 2: (0.03, "leaders")}
    a.allocate(targets, 0, set(), 0.294, 65)
    assert 2 in targets and 1 not in targets and a.audit[-1][-1] == "replace"


def test_gate_and_blocks():
    dates = pd.bdate_range("2000-01-03", "2026-11-30")
    e = pd.DataFrame(
        {k + "_2x": np.geomspace(10000.0, 20000.0, len(dates)) for k in MODELS},
        index=dates,
    )
    e["SPY"] = 10000.0
    s = stability(evaluate(e))
    assert s.passed_5.eq(5).all() and s.passed_22.eq(22).all()
    assert gate(e.full_2x, e.SPY)
    e.iloc[1, e.columns.get_loc("full_2x")] = 6000
    assert not gate(e.full_2x, e.SPY)
