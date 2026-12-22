from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from v111.analysis import contrasts
from v111.model import (
    BASE,
    COST,
    DATA,
    FULL,
    MODELS,
    SIZES,
    STABLE,
    Allocation,
    Spec,
    combine,
    financials,
    smooth,
)
from v111.report import label


def test_grid_and_paired_experiments():
    assert len(MODELS) == len({label(s) for s in MODELS.values()}) == 40
    assert MODELS[BASE] == Spec(8, 8, 0)
    assert MODELS[FULL] == Spec(5, 5, DATA | COST | STABLE)
    pairs = list(contrasts())
    assert len(set(pairs)) == 108
    for change, a, b in pairs:
        x, y = MODELS[a], MODELS[b]
        if change.startswith("weight"):
            assert x.flags == y.flags and x.slots == y.slots and x.divisor == 8
        elif change.startswith("count"):
            assert x.flags == y.flags and x.divisor == y.divisor == 8
        elif not change.startswith("total"):
            assert x.flags ^ y.flags in (1, 2, 4)
            assert x.divisor == y.divisor and x.slots == y.slots


def facts():
    rows = []
    for year in [2019, 2020]:
        for item, value in [
            ("NetIncomeLoss", 10),
            ("Revenues", 100),
            ("NetCashProvidedByUsedInOperatingActivities", 20),
        ]:
            rows.append(
                [
                    "X",
                    "Q1",
                    "10-Q",
                    f"{year}-01-01",
                    f"{year}-03-31",
                    f"{year}-04-20",
                    str(year),
                    item,
                    value,
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "symbol",
            "fp",
            "form",
            "start",
            "end",
            "filed",
            "accn",
            "item",
            "value",
        ],
    )


def test_first_filing_and_matching_year():
    f = facts()
    later = f.iloc[3:].assign(filed="2020-04-22", value=-100, accn="2020-revised")
    a = financials(pd.concat([later, f]))
    assert a.score.tolist() == [70]
    assert a.date.iloc[0] == pd.Timestamp("2020-04-20")
    f.loc[5, "accn"] = "other"
    assert financials(f).empty
    f = facts()
    f.loc[5, "start"] = "2019-01-01"
    assert financials(f).empty


def test_newest_report_annual_fallback_and_expiration():
    dates = pd.bdate_range("2020-01-01", periods=300)
    p = NS(
        dates=dates,
        names=["X"],
        c=np.ones((300, 1)),
        valid=np.ones((300, 1), bool),
        member=np.ones((300, 1), bool),
    )
    events = pd.DataFrame(
        {
            "symbol": ["X"] * 3,
            "date": dates[[1, 25, 40]],
            "q": [3, 4, 1],
            "score": [40, 90, 70],
        }
    )
    old = np.full_like(p.c, np.nan)
    old[43] = 50
    scores = combine(p, events, old)[:, 0]
    assert np.isnan(scores[1])
    assert scores[[2, 25, 26, 40, 41, 43, 135, 136, 277]].tolist() == [
        40,
        40,
        90,
        90,
        70,
        60,
        70,
        90,
        90,
    ]
    assert np.isnan(scores[278])


def test_confirmation_is_causal():
    raw = np.full((12, 2), 85.0)
    p = NS(valid=raw > 0, rs=raw.copy(), c=raw.copy(), ma=raw - 10)
    p.rs[5, 0] = 69
    r, ok = smooth(p, raw)
    assert np.isnan(r[:4]).all()
    assert not ok[5:8, 0].any() and ok[8, 0]
    raw[9:] = 0
    later, steady = smooth(p, raw)
    np.testing.assert_equal(later[:9], r[:9])
    np.testing.assert_equal(steady[:9], ok[:9])


def policy(spec):
    a = np.full((64, 16), 80.0)
    p = NS(
        spy=0,
        names=[str(i) for i in range(16)],
        dates=pd.bdate_range("2020-01-01", periods=64),
        groups=np.tile(np.arange(16) % 5, (64, 1)),
        valid=a > 0,
        c=a,
        ma=a - 1,
        rs=a,
        vol=a * 0.0001,
        extension_score=a.copy(),
        returns=np.zeros_like(a),
    )
    s = NS(
        rank=p.extension_score,
        steady=a > 0,
        quality=a.copy(),
        expected={2020: np.full(20, np.nan)},
        early=np.zeros(64),
        reference=np.zeros(64),
    )
    state = {"held": {}, "equity": 10000}
    return Allocation(p, s, state, NS(profile="Balanced", cost=2), spec)


@pytest.mark.parametrize("slots,divisor", SIZES)
def test_count_and_size(slots, divisor):
    a = policy(Spec(slots, divisor))
    t = {0: (0.6, "core"), **{i: (0.02, "leaders") for i in range(1, 16)}}
    a.allocate(t, 0, set(), 0.4, 63)
    assert len(t) == slots + 1
    assert t[1][0] == pytest.approx(0.4 / max(slots, divisor))
    assert sum(x[0] for x in t.values()) <= 1.000001


def test_entry_screens_keep_risk_exits():
    a = policy(MODELS[FULL])
    a.signals.steady[63, 1] = False
    a.signals.quality[63, 2:5] = [49, 50, np.nan]
    t = {
        0: (0.6, "core"),
        **{i: (0.02, "leaders") for i in range(1, 5)},
        5: (0, "trailing close"),
    }
    a.allocate(t, 0, set(), 0.4, 63)
    assert list(t) == [0, 3, 4, 5]
    assert a.rejected == a.unstable == 1
    assert t[5] == (0, "trailing close")


@pytest.mark.parametrize("edge,kept", [(0.006, True), (0.0061, False), (np.nan, True)])
def test_replacement_is_net_of_cost(edge, kept):
    a = policy(Spec(8, 8, COST))
    a.panel.extension_score[63, 1] = 75
    a.signals.expected[2020][15:17] = [0, edge]
    a.swap.state["held"][1] = {"mark": 80, "qty": 5}
    t = {0: (0.6, "core"), 2: (0.02, "leaders")}
    a.allocate(t, 0, set(), 0.4, 63)
    assert (1 in t) == kept
    assert (2 in t) != kept
    assert len(a.swap.audit) == 1
