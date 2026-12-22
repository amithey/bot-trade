import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from v8.dynamic.forward import restore, save, schedule, verify
from v8.dynamic.model import ADD, FULL, SWEEP, leaders, overlays
from v8.engine import book
from v8.extension.replay import PLAIN
from v8.panel import SECTORS


def example():
    arr = np.array([[110.0, 120.0], [111.0, 122.0]])
    p = SimpleNamespace(
        dates=pd.to_datetime(["2025-01-31", "2025-02-03"]),
        c=arr,
        ma50=arr * 0.9,
        ma=arr * 0.8,
        breadth=[0.6, 0.6],
        spy=0,
        valid=arr > 0,
        rs=arr * 0.8,
        groups=np.zeros((2, 2)),
        vol=np.full((2, 2), 0.02),
    )
    s = book()
    s.update(
        core_fraction=0.8,
        queue=[{}],
        cash=900.0,
        held={
            1: {"adds": 0, "initial": 100.0, "mark": 122.0, "qty": 1, "distance": 0.08}
        },
    )
    return p, s


def test_sector_ranking_no_future():
    prices = np.ones((130, 9))
    prices[126:] = np.arange(1, 10)
    p = SimpleNamespace(
        labels=["Unknown", *SECTORS], names=SECTORS, c=prices, dates=range(130)
    )
    assert not leaders(p)[:126].any()
    assert np.flatnonzero(leaders(p)[126]).tolist() == [6, 7, 8, 9]
    prices[127:] = 1000
    assert np.flatnonzero(leaders(p)[126]).tolist() == [6, 7, 8, 9]
    prices[0, 0] = np.nan
    assert not leaders(p)[126].any()


def test_sweep_reserves_cash_and_costs_after_add():
    p, s = example()
    overlays(p, 1, s, PLAIN, FULL)
    assert s["queue"][0][1][1] == "pyramid 1"
    assert s["queue"][0][0][1] == "invest excess cash"
    total = sum(
        p.c[1, j] * order[0] * 1.001 * 1.0005 for j, order in s["queue"][0].items()
    )
    assert total == pytest.approx(700)


@pytest.mark.parametrize("block", ["pause", "emergency"])
def test_brake_prevents_all_buys(block):
    p, s = example()
    s[block] = 1
    overlays(p, 1, s, PLAIN, FULL)
    assert not s["queue"][0]


def test_pending_exit_and_buy_excluded():
    p, s = example()
    s["queue"].insert(0, {1: (-1, "stop", 0), 0: (3, "core", 0.05)})
    overlays(p, 1, s, PLAIN, FULL)
    assert not s["queue"][-1]


def test_no_add_when_gain_or_risk_fail():
    p, s = example()
    s["held"][1]["adds"] = 2
    overlays(p, 1, s, PLAIN, ADD)
    assert not s["queue"][0]
    s["held"][1]["adds"] = 0
    s["held"][1]["qty"] = 10
    overlays(p, 1, s, PLAIN, ADD)
    assert not s["queue"][0]


def test_sweep_weak_market():
    p, s = example()
    p.breadth[1] = 0.49
    overlays(p, 1, s, PLAIN, SWEEP)
    assert not s["queue"][0]


def test_journal_tamper_and_replay(tmp_path):
    state = book()
    state["queue"] = [{11: (2, "buy", 0.1), 2: (3, "buy", 0.1)}]
    data = {"day": "2026-12-16", "previous": None, "results": {"test": {"book": state}}}
    save(tmp_path, data)
    entry = verify(tmp_path)
    assert 11 in restore(entry["payload"]["results"]["test"]["book"])["queue"][0]
    with pytest.raises(FileExistsError):
        save(tmp_path, data)
    path = next(tmp_path.glob("*.json"))
    obj = json.loads(path.read_text())
    obj["payload"]["results"]["test"]["book"]["cash"] = 55
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        verify(tmp_path)


def test_journal_does_not_accept_unconfirmed_close():
    dates, deadline = schedule(pd.Timestamp("2026-12-17 20:45:00Z"))
    assert str(dates[-1].date()) == "2026-12-16"
    assert deadline == pd.Timestamp("2026-12-17 21:00:00Z")
    with pytest.raises(ValueError):
        schedule(pd.Timestamp("2026-12-17 21:05:00Z"))
