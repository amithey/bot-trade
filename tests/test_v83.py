from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from v8.engine import book, plan
from v8.extension.replay import PLAIN
from v8.patient.events import comparisons, parse
from v8.patient.fundamentals import acceleration, quarters
from v8.patient.model import Policy
from v8.patient.replay import control


def test_numeric_guidance():
    date = pd.Timestamp("2019-04-15")
    got = list(
        parse(
            "Example sees FY19 Adj. EPS $4.00-$4.50 vs $4.10 Est., revenue $4B-$5B vs $4.2B Est.",
            date,
        )
    )
    assert got == [(2019, "adj_eps", 4, 4.5, 4.1), (2019, "sales", 4e9, 5e9, 4.2e9)]
    assert not list(parse("Q1 EPS $4 vs $3 Est. Reaffirms FY19 guidance", date))
    assert not list(parse("Analyst raises FY19 EPS $4 vs $3 Est.", date))
    assert not list(parse("Sees FY20 EPS $4.00-$3.00 vs $3 Est.", date))
    assert not list(parse("Sees FY20 EPS $4.00 vs $3 Est. and FY19 EPS $2.00", date))


def test_compatible_vintages_only():
    x = pd.DataFrame(
        {
            "symbol": "T",
            "date": pd.date_range("2020-01-01", periods=5),
            "basis": ["eps", "sales", "eps", "eps", "adj_eps"],
            "target": [2020, 2020, 2020, 2021, 2021],
            "low": [5, 10, 6, 7, 8],
            "high": [5, 10, 6, 7, 8],
            "estimate": np.nan,
        }
    )
    a = comparisons(x)
    assert a.revision.count() == 1
    assert a.revision.dropna().iloc[0] == pytest.approx(0.2)
    assert np.isnan(a.iloc[0].score)
    wrong = x.iloc[[2]].assign(low=4, high=4)
    assert comparisons(pd.concat([x, wrong])).revision.count() == 0


def test_cumulative_quarters_and_no_restatement():
    rows = []
    for q, end in enumerate(["03-31", "06-30", "09-30", "12-31"], 1):
        for tag in (
            "Revenues",
            "NetIncomeLoss",
            "NetCashProvidedByUsedInOperatingActivities",
        ):
            rows.append(
                {
                    "symbol": "A",
                    "end": "2020-" + end,
                    "start": "2020-01-01",
                    "fp": f"Q{q}" if q < 4 else "FY",
                    "accn": str(q),
                    "filed": pd.Timestamp("2020-" + end) + pd.Timedelta(days=25),
                    "item": tag,
                    "value": q * (q + 1) / 2,
                }
            )
    rows.append({**rows[0], "value": 90, "filed": pd.Timestamp("2020-05-01")})
    df = quarters(pd.DataFrame(rows))
    assert df.sales.tolist() == [1, 2, 3, 4]
    assert df.cashflow.tolist() == [1, 2, 3, 4]


def test_acceleration_needs_consecutive_quarters():
    d = pd.DataFrame(
        {
            "symbol": "ABC",
            "end": pd.date_range("2019-03-31", periods=6, freq=pd.offsets.QuarterEnd()),
            "q": [1, 2, 3, 4, 1, 2],
        }
    )
    d["filed"] = d.end + pd.Timedelta(days=30)
    d["sales"] = d["income"] = d["cashflow"] = [100, 100, 100, 100, 110, 130]
    x = acceleration(d)
    assert x.score.count() == 1
    assert x.iloc[-1].cashflow_accel == pytest.approx(0.20)
    assert x.iloc[-1].strength > 60
    assert acceleration(d.drop(index=3)).score.count() == 0


def test_controls_lag_weights():
    curve = control(pd.Series([10.0, 11.0, 22.0]), pd.Series([0.0, 0.5, 0.0]))
    assert curve.tolist() == [10000, 10000, 15000]


def test_fiscal_quarters_can_share_calendar_quarter():
    rows = []
    for fp, end, start in [
        ("Q1", "2023-07-01", "2023-04-02"),
        ("Q2", "2023-09-30", "2023-07-02"),
    ]:
        for item in (
            "Revenues",
            "NetIncomeLoss",
            "NetCashProvidedByUsedInOperatingActivities",
        ):
            rows.append(
                {
                    "symbol": "A",
                    "end": end,
                    "start": start,
                    "fp": fp,
                    "accn": fp,
                    "filed": pd.Timestamp(end) + pd.Timedelta(days=20),
                    "item": item,
                    "value": 100,
                }
            )
    assert len(quarters(pd.DataFrame(rows))) == 2


def test_dynamic_core_and_prioritization():
    p = SimpleNamespace(
        c=np.array([[2], [0.5], [2]]),
        ma=np.ones((3, 1)),
        spy=0,
        breadth=[0.8, 0.75, 0.5],
    )
    policy = Policy(0)
    assert [policy.core(p, i) for i in range(3)] == [0.7, 0.9, 0.8]
    targets = {0: (0.8, "core"), 1: (0.08, "retain"), 2: (0.2, "buy")}
    policy.allocate(targets, 0, {1}, 0.18, 1)
    assert targets[1][0] == 0.08
    assert targets[2][0] == pytest.approx(0.10)
    assert sum(x[0] for x in targets.values()) == pytest.approx(0.98)


def test_winner_cannot_override_stop():
    p = SimpleNamespace(
        spy=0,
        dates=pd.DatetimeIndex(["2023-03-05"]),
        member=np.ones((1, 2), bool),
        valid=np.ones((1, 2), bool),
        rs=np.full((1, 2), 90),
        ma=np.full((1, 2), 100),
        patient_policy=Policy(0.8, np.full((1, 2), 85)),
    )
    h = {"mark": 120, "entry": 100, "stop": 121}
    s = book()
    s.update(day="2023-03-04", budget=0.98, held={1: h})
    assert p.patient_policy.keep(p, 0, 1, h)
    assert plan(p, 0, s, PLAIN)[1] == (0.0, "trailing close")
    p.patient_policy.business = None
    assert not p.patient_policy.keep(p, 0, 1, h)
