from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from v8.extension.extract import management
from v8.extension.macro import overlay
from v8.extension.rank import dated, enrich, learn, price, technical
from v8.extension.replay import gate
from v8.extension.settlement import Ledger


def test_guidance():
    signal, ranges = management(
        "We are raising our guidance for revenue to $10 to $12 billion."
    )
    assert signal == 1
    assert ranges == [["revenue", 10, 12, "billion"]]
    assert (
        management("We are not raising our guidance. Are you lowering guidance?")[0]
        == 0
    )
    assert management("We lowered our outlook. We raised our forecast.")[0] == 0
    assert management("We are withdrawing our guidance.")[0] == -1


def test_dates_and_no_imputation():
    dates = pd.bdate_range("2020-01-01", periods=6)
    mask = np.ones((6, 1), bool)
    p = SimpleNamespace(dates=dates, names=["A"], member=mask, valid=mask, c=mask)
    x = pd.DataFrame(
        {"symbol": ["A", "A-201901"], "date": [dates[0]] * 2, "score": [75, 5]}
    )
    f = dated(p, x, 2, 2)
    np.testing.assert_allclose(f[:, 0], [np.nan, np.nan, 75, 75, np.nan, np.nan])
    np.testing.assert_allclose(
        enrich(np.full((6, 1), 50.0), {"financial": f})[:, 0], [50, 50, 55, 55, 50, 50]
    )
    with pytest.raises(ValueError):
        dated(p, x, 1, 0)


def test_lagged_macro(tmp_path, monkeypatch):
    monkeypatch.setattr("v8.extension.macro.OUT", tmp_path)
    dates = pd.bdate_range("2020-01-01", periods=5)
    for key, values in {
        "DGS10": [1] * 5,
        "DGS2": [2] * 5,
        "VIXCLS": [15, 40, 20, 25, 20],
    }.items():
        pd.DataFrame({key: values}, index=dates).to_csv(tmp_path / (key + ".csv"))
    assert overlay(dates).stress.tolist() == [False, False, False, True, False]


def test_no_future_price_or_model_label():
    rng = np.random.default_rng(23)
    dates = pd.bdate_range("2000-01-03", periods=1450)
    returns = rng.normal(0, 0.02, (len(dates), 365))
    p = SimpleNamespace(
        dates=dates,
        c=np.cumprod(1 + returns, axis=0),
        returns=returns,
        valid=np.ones_like(returns, bool),
        rs=rng.uniform(0, 100, returns.shape),
    )

    def run():
        f = technical(p)
        return learn(p, f, price(f))

    result, audit = run()
    assert len(audit) > 0 and (audit.latest_label < audit.first_prediction).all()
    p.c[1350:] *= 2
    p.returns[1350:] = 0
    modified, _ = run()
    np.testing.assert_allclose(result[:1350], modified[:1350], equal_nan=True)


def test_no_early_or_recycled_settlement():
    row = {
        "usable": True,
        "mark_date": pd.Timestamp("2019-01-05"),
        "last_date": pd.Timestamp("2019-01-03"),
        "last": 100,
        "value": 105,
        "method": "mixed",
    }
    ledger = Ledger({"A": row}, haircut=0.05)
    assert ledger("A", "2019-01-04", 100, 0.9) == 90
    assert ledger("A", "2019-01-08", 100, 0.9) == pytest.approx(99.75)
    assert ledger("A", "2019-01-08", 80, 0) == 0
    assert ledger("A", "2024-01-08", 100, 0.9) == 90
    assert ledger("B", "2019-01-08", 100, 1) == 100


def test_pass_requires_both_costs_and_drawdown():
    table = pd.DataFrame(
        {"net": [5, 6, 7, 5, 6], "drawdown": [-10] * 5},
        index=["SPY", "Patient", "Rank", "Patient 2x", "Rank 2x"],
    )
    assert gate(table)
    table.loc["Rank 2x", "net"] = 5
    assert not gate(table)
    table.loc["Rank 2x", "net"] = 7
    table.loc["Rank", "drawdown"] = -11
    assert not gate(table)
