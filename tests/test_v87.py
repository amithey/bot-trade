from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from v8.engine import book
from v8.extension.rank import dated
from v8.rotation.model import Allocation, Case, reduce_turnover, sector_candidates
from v8.rotation.quality import score
from v8.rotation.replay import SPLITS, attribution, cases


def market():
    c = np.full((300, 12), 100.0)
    c[252:, 1:4] = [120, 140, 110]
    c[252:, 0] = 105
    valid = np.zeros_like(c, bool)
    valid[:, 10:] = True
    groups = np.tile(np.arange(12), (300, 1))
    return SimpleNamespace(
        c=c,
        ma=c * 0.8,
        ma50=c * 0.9,
        vol=c * 0 + 0.02,
        rs=c * 0.9,
        spy=0,
        valid=valid,
        member=valid,
        names=list("ABCDEFGHIJKL"),
        dates=pd.bdate_range("2018-01-01", periods=300),
        extension_score=c * 0.85,
        groups=groups,
    )


def test_ranking_requires_relative_strength_and_complete_history():
    p = market()
    ids = list(range(1, 10))
    assert sector_candidates(p, 252, ids) == [2, 1]
    p.c[253:] = 10000
    assert sector_candidates(p, 252, ids) == [2, 1]
    p.c[252, 0] = 130
    assert sector_candidates(p, 252, ids) == [2]
    p.c[252, 6] = np.nan
    assert not sector_candidates(p, 252, ids)


@pytest.mark.parametrize("split", SPLITS)
def test_split_budget_and_sector_group_cap(split):
    p = market()
    p.groups[252, 10] = 2
    policy = Allocation(p, Case(split), book(), np.zeros(300), list(range(1, 10)))
    fraction = policy.core(p, 252)
    assert fraction == split / 100
    active = 0.98 * (1 - fraction)
    targets = {
        0: (0.98 * fraction, "core"),
        10: (0.24, "rebalance"),
        11: (0.08, "leaders"),
    }
    policy.allocate(targets, 0, set(), active, 252)
    assert targets[2][1] == "sector rotation"
    assert targets[2][0] + targets[10][0] <= 0.25 + 1e-12
    assert targets[2][0] + targets[1][0] <= active / 4 + 1e-12
    assert sum(v[0] for v in targets.values()) <= 0.98 + 1e-12


def test_stop_or_cooldown_never_replaced_by_sector_buy():
    p = market()
    state = book()
    state["cool"] = {1: 1}
    policy = Allocation(p, Case(60), state, np.zeros(300), list(range(1, 10)))
    targets = {0: (0.58, "core"), 2: (0, "trailing close")}
    policy.allocate(targets, 0, set(), 0.4, 252)
    assert 1 not in targets and targets[2] == (0, "trailing close")


def test_tilt_funded_from_new_orders_only():
    p = market()
    p.extension_score[252, 11] = 65
    policy = Allocation(p, Case(60), book(), np.zeros(300), [])
    orders = {0: (0.58, "core"), 10: (0.04, "leaders"), 11: (0.04, "leaders")}
    policy.allocate(orders, 0, set(), 0.4, 252)
    assert orders[10][0] == pytest.approx(0.05)
    assert orders[11][0] == pytest.approx(0.03)
    assert orders[0][0] == 0.58


def test_small_adjustments_never_override_exits_or_protection():
    p = market()
    s = book()
    s["held"] = {j: {"qty": 1, "mark": 100} for j in (0, 1, 2, 3)}
    s["queue"] = [
        {
            0: (-0.5, "core", 0),
            1: (-1, "sector rotation", 0),
            2: (-0.1, "crisis trim", 0),
            3: (-1, "trailing close", 0),
        }
    ]
    reduce_turnover(p, 252, s)
    assert set(s["queue"][0]) == {1, 2, 3}


def test_quality_lag_first_filing_and_negative_equity():
    p = market()
    rows = []
    for day in (p.dates[2], p.dates[5]):
        for tag, value in [
            ("NetIncomeLoss", 10 if day == p.dates[2] else 90),
            ("NetCashProvidedByUsedInOperatingActivities", 25),
            ("PaymentsToAcquirePropertyPlantAndEquipment", 5),
            ("Assets", 200),
            ("StockholdersEquity", -10),
            ("LongTermDebtNoncurrent", 30),
            ("Revenues", 100),
        ]:
            rows.append(
                {
                    "form": "10-K",
                    "start": "2017-01-01",
                    "end": "2017-12-31",
                    "filed": day,
                    "item": tag,
                    "value": value,
                    "symbol": "K",
                    "accn": str(day),
                }
            )
    q = score(pd.DataFrame(rows))
    assert len(q) == 1 and q.iloc[0].available == 3
    assert np.isnan(q.iloc[0].roe)
    assert q.iloc[0].fcf_margin == pytest.approx(0.2)
    assert q.iloc[0].margin == 0.1
    seen = dated(p, q, 252, 1)
    assert (
        np.isnan(seen[2, 10]) and np.isfinite(seen[3, 10]) and np.isnan(seen[255, 10])
    )


def test_attribution_preserves_same_fees_and_cash():
    d = pd.DataFrame(
        {
            "cash": [10000.0, 4990.0, 4990.0],
            "stock": [0.0, 5000.0, 5500.0],
            "stock_flow": [0.0, -5010.0, 0.0],
            "stock_cost": [0.0, 10.0, 0.0],
            "equity": [10000.0, 9990.0, 10490.0],
        }
    )
    for k in ["spy", "sector"]:
        d[k] = 0.0
        d[k + "_flow"] = 0.0
    d = attribution(d, pd.Series([10000.0, 10000.0, 10500.0]))
    assert d.stock_pnl.sum() == pytest.approx(490)
    assert d.matched.iloc[-1] == pytest.approx(10240)
    assert d.stock_linked.sum() + d.cash_linked.sum() == pytest.approx(-10)


def test_configurations_use_both_costs():
    all_cases = cases()
    assert len(all_cases) == 30
    for split in SPLITS:
        assert all_cases[f"{split}_normal"].cost == 1
        assert all_cases[f"{split}_full"].cost == 2
        assert not all_cases[f"{split}_stocks"].sectors
