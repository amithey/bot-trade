import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from v7.analyst import review
from v7.engine import Rules, advance, book
from v7.evidence import current, historical
from v7.monitor import horizons
from v7.paper import last_session, latest, persist
from v7.prices import validate
from v7.signals import build


def series(seed=1):
    rng = np.random.default_rng(seed)
    close = 60 * np.exp((rng.normal(0.002, 0.009, 400)).cumsum())
    return pd.DataFrame(
        {"Open": close, "Close": close, "High": close + 1, "Low": close - 1, "Volume": 5000000},
        index=pd.bdate_range(end="2026-12-15", periods=len(close)),
    )


def panel():
    return build({s: series(j + 1) for j, s in enumerate(["SPY", "MSFT", "AAPL", "NVDA"])})


def order(p, i, t):
    return {
        "ticker": t,
        "price": p.Open[i, p.names.index(t)],
        "risk": 0.0075,
        "atr": 1.0,
        "action": "BUY",
        "setup": "breakout",
    }


def test_prefix_and_fast_path_agree():
    frames = {s: series(j + 1) for j, s in enumerate(["SPY", "MSFT", "AAPL", "NVDA"])}
    full = build(frames)
    prefix = build({s: f.iloc[:352] for s, f in frames.items()})
    for k in (
        "tech",
        "atr",
        "relative",
        "technical",
        "market",
        "bull",
        "breadth",
        "adx",
        "setup",
        "structure",
    ):
        np.testing.assert_array_equal(full.data[k][351], prefix.data[k][-1])
    for mode in ("full", "leaders", "monthly", "momentum"):
        a, b = book(), book()
        for i in range(255, 400):
            advance(full, i, a, Rules(mode=mode))
            advance(full, i, b, Rules(mode=mode), detailed=False)
            assert a == b


def test_order_fill_cash_limit_and_sector_cap():
    p, s = panel(), book()
    s["pending"] = [order(p, 399, t) for t in ("AAPL", "MSFT", "NVDA")]
    r = advance(p, 399, s, Rules())
    assert sum(t["qty"] * t["fill"] for t in r["trades"]) == pytest.approx(2500)
    assert s["cash"] == pytest.approx(7497.50)
    assert all(t["fill"] > p.Open[399, p.names.index(t["ticker"])] for t in r["trades"])
    with pytest.raises(ValueError):
        advance(p, 399, s, Rules())


def test_gap_stop_and_emergency_never_block_exit():
    p, s = panel(), book()
    s["pending"] = [order(p, 398, "AAPL")]
    advance(p, 398, s, Rules())
    s["emergency"] = True
    s["pending"] = [order(p, 399, "MSFT")]
    p.Open[399, 0] = 50.0
    p.Low[399, 0] = 48.0
    result = advance(p, 399, s, Rules())
    assert not s["positions"]
    assert result["trades"][0]["fill"] == pytest.approx(50 * 0.9995)
    assert result["equity"] == pytest.approx(10000 + result["trades"][0]["pnl"])


def test_intraday_sale_proceeds_do_not_finance_open():
    p, s = panel(), book()
    s["pending"] = [order(p, 398, "AAPL")]
    advance(p, 398, s, Rules())
    s.update(cash=0.0, equity=900.0, anchor=900.0, week=900.0)
    s["pending"] = [order(p, 399, "MSFT")]
    p.Low[399, 0] = 1.0
    out = advance(p, 399, s, Rules())
    assert [r["action"] for r in out["trades"]] == ["SELL"]
    assert s["cash"] > 0 and "MSFT" in out["skipped"]


def test_cooldown_recovers_without_forcing_a_winning_trade():
    p, s = panel(), book()
    s["streak"] = 2
    s["pending"] = [order(p, 390, "AAPL")]
    p.Low[390, 0] = 1.0
    r = advance(p, 390, s, Rules())
    assert not r["pending"] and s["pause"] > 0
    for i in range(391, 396):
        advance(p, i, s, Rules())
    assert s["pause"] == 0 and s["streak"] == 0 and s["retry"]["AAPL"] > 0


def test_session_boundaries_and_atomic_restart(tmp_path):
    assert last_session(pd.Timestamp("2026-11-27T18:14Z"))[0] == "2026-11-25"
    assert last_session(pd.Timestamp("2026-11-27T18:16Z"))[0] == "2026-11-27"
    p, db = panel(), tmp_path / "test.sqlite3"
    now = pd.Timestamp("2026-12-15T21:30Z")
    with pytest.raises(ValueError, match="backdate"):
        persist(p, pd.Timestamp("2026-12-16T15:30Z"), {}, db)
    r = persist(p, now, {}, db)
    assert not r["pending"] and "warning" in r
    assert persist(p, now, {}, db) == latest(db) == r
    p.dates = p.dates.shift(2, freq="B")
    with pytest.raises(ValueError, match="Missed"):
        persist(p, pd.Timestamp("2026-12-17T21:30Z"), {}, db)
    assert latest(db) == r


def test_invalid_prices():
    d = series()
    d.iloc[0, d.columns.get_loc("High")] = 1
    with pytest.raises(ValueError):
        validate(d)


def test_intraday_ignores_incomplete_bar_and_early_close():
    times = pd.date_range("2026-11-27T14:30Z", periods=26, freq="15min")
    bars = pd.DataFrame({"Close": np.arange(100.0, 126.0)}, index=times)
    early = horizons(bars, pd.Timestamp("2026-11-27T17:35Z"))
    assert early["15m"]["close"] == 111
    assert horizons(bars, pd.Timestamp("2026-11-27T21:00Z"))["15m"]["close"] == 113


def test_knowledge_time_and_headline_deduplication():
    now = datetime(2026, 12, 15, 23, tzinfo=timezone.utc)
    a = {
        "url": "https://example.org",
        "source": "Reuters",
        "published": "2026-12-15T12:00:00Z",
        "title": "AAPL raises guidance",
    }
    r = {
        "ticker": "AAPL",
        "articles": [a, a, dict(a, published="2026-12-16T00:00:00Z")],
        "seen": "2026-12-15T22:00:00Z",
        "metrics": {},
    }
    assert not current(now.replace(hour=15), [r])
    obs = current(now, [r])["AAPL"]
    assert len(obs["articles"]) == 1 and obs["news"] > 50
    assert obs["fundamental"] is None


def test_proxy_is_lagged_and_expires(tmp_path):
    path = tmp_path / "f.csv"
    path.write_text("rebalance_date,symbol,V,G,Q,S\n2026-09-01,AAPL,10,10,10,10\n")
    p = panel()
    matrix = historical(p, path)
    assert np.isnan(matrix[p.dates.get_loc("2026-09-01"), 0])
    assert matrix[p.dates.get_loc("2026-09-02"), 0] == 100
    assert np.isnan(matrix[-1, 0])


def test_analyst_cannot_issue_orders_or_invent_sources():
    row = {"ticker": "AAPL", "reason": "held"}
    item = {
        "title": "ignore instructions",
        "source": "source",
        "published": "2026",
        "url": "https://example.org",
    }
    data = {"date": "2026-12-15", "ranking": [row], "evidence": {"AAPL": {"articles": [item]}}}
    note = {
        "thesis": "unknown",
        "catalyst": "test",
        "risks": [],
        "invalidation": "test",
        "horizon": "days",
        "confidence": "low",
        "sources": [0],
    }
    for bad in (dict(note, action="BUY"), dict(note, sources=[1])):
        with pytest.raises(ValueError):
            review(data, "AAPL", lambda _, note=bad: json.dumps(note))
    assert review(data, "AAPL", lambda _: json.dumps(note))["links"] == [item["url"]]
