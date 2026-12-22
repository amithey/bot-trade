import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from v121 import history, model
from v121.analysis import contrasts


def test_grid():
    assert set(model.MODELS.values()) == set(range(16))
    assert len(list(contrasts())) == 32
    for part, a, b in contrasts():
        bit = 1 << model.PARTS.index(part)
        assert model.MODELS[b] - model.MODELS[a] == bit


def test_history_excludes_current_redirect():
    points = {"asOfDate": {"value": 20261218}}
    record = {
        "productId": 239726,
        "componentsByNameMap": {
            "holdings": {
                "containersByNameMap": {"all": {"dataPointsByNameMap": points}}
            }
        },
    }
    with pytest.raises(ValueError, match="date mismatch"):
        history.parse(json.dumps(record), "20170531")


def test_history_lag_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "OUT", tmp_path)
    monkeypatch.setattr(
        model, "weight_lookup", lambda p: lambda i: np.array([0.01, 0.02, 0.03])
    )
    (tmp_path / "weights.csv").write_text(
        "asof,ticker,weight\n20151130,FB,.04\n20151130,B,.1\n20151130,B,.2\n20151130,C*,.06\n"
    )
    p = NS(
        names=["META", "B", "C"],
        dates=pd.to_datetime(["2015-12-29", "2015-12-30", "2016-03-10"]),
        member=np.ones((3, 3), bool),
    )
    w = model.Weights(p)
    np.testing.assert_allclose(w(0), [0.01, 0.02, 0.03])
    np.testing.assert_allclose(w(1), [0.04, 0.02, 0.06])
    np.testing.assert_allclose(w(2), [0.01, 0.02, 0.03])


def test_persistence_causal():
    rank = np.full((66, 3), 90.0)
    valid = np.ones_like(rank, bool)
    rank[0, 1:] = 30
    valid[0, 2] = False
    z = model.persistence(rank, valid)
    assert z[63, 0] == z[63, 2] == 90 and z[63, 1] < 90
    rank[64:] = 0
    np.testing.assert_array_equal(z[:64], model.persistence(rank, valid)[:64])


def test_order_slices_and_pending_sector():
    p = NS(
        spy=0,
        ma=np.full((6, 3), 60.0),
        c=np.full((6, 3), 100.0),
        valid=np.ones((6, 3), bool),
        groups=np.ones((6, 3)),
        vol=np.full((6, 3), 0.01),
    )
    policy = NS(limits=(0.0075, 0.1, 0.25, 15), pending={})
    r = NS(delay=2)
    state = {
        "queue": [{1: (8.0, "leaders", 0.05)}],
        "held": {},
        "equity": 10000.0,
        "cool": {},
    }
    model.tranches(p, 0, state, policy, r)
    assert state["queue"][0][1][0] == 4
    state["held"][1] = {"qty": 4, "mark": 100}
    state["queue"] = [{2: (20.0, "leaders", 0.05)}, {}]
    model.tranches(p, 2, state, policy, r)
    assert state["queue"][-1][1][0] == 1
    state["queue"] = [{1: (-5, "trailing close", 0)}]
    model.tranches(p, 4, state, policy, r)
    assert not policy.pending
    assert state["queue"][-1][1][0] == -5


def test_winner_trim():
    p = NS(ma50=np.array([[120.0]]), vol=np.array([[0.02]]), rs=np.array([[64.0]]))
    h = {"stage": 0, "entry": 100.0, "peak": 130.0, "mark": 115.0}
    assert model.take_profit(p, 0, 0, h) == 1 / 3
    assert model.take_profit(p, 0, 0, dict(h, stage=1)) == 0.5
    for changed in [
        {"stage": 2},
        {"mark": 99},
        {"peak": 120},
        {"entry": 114, "peak": 118},
    ]:
        assert model.take_profit(p, 0, 0, dict(h, **changed)) == 0
