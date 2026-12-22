from types import SimpleNamespace

import numpy as np
import pandas as pd

from v13.analysis import contrasts
from v13.features import fit, mature, peer_score, technical, walk
from v13.model import BREAK, MODELS, PEER, PROB, RETEST, Timing, rank


def test_factorial():
    assert sorted(MODELS.values()) == list(range(16))
    rows = list(contrasts())
    assert len(rows) == 32
    assert all((MODELS[a] ^ MODELS[b]).bit_count() == 1 for _, a, b in rows)
    x = np.array([90.0])
    a = {"breakout": 4, "peer": -1, "prob": 8}
    assert rank(x, a, RETEST) is x
    assert rank(x, a, BREAK | PROB | PEER)[0] == 101
    assert x[0] == 90


def test_breakout_and_confirmation():
    c = np.full((270, 2), 100.0)
    v = pd.DataFrame(np.full_like(c, 10.0))
    v.iloc[252] = [16, np.nan]
    c[252] = 103
    c[253] = 101
    c[254:] = 102
    p = SimpleNamespace(
        c=c,
        vol=np.ones_like(c),
        returns=np.zeros_like(c),
        valid=np.ones_like(c, bool),
        names=["a", "b"],
    )
    bonus, level, known, event = technical(p, v)
    assert not event[:252].any()
    assert bonus[252].tolist() == [8, 5]
    assert not known[252, 1]
    assert level[252, 0] == level[253, 0] == 100
    assert level[254, 0] == 0
    assert bonus[262, 0] == 0
    c[256:] = 250
    np.testing.assert_array_equal(technical(p, v)[0][:256], bonus[:256])


def test_strict_cutoff():
    for h in [21, 63, 126]:
        assert mature(100, h, 102 + h)
        assert not mature(100, h, 101 + h)
    x = np.zeros((8, 2))
    model = fit(x, np.array([0] * 6 + [1] * 2))
    np.testing.assert_allclose(model(x), 0.25)


def test_future_outcome_does_not_change_prior_ranks():
    dates = pd.bdate_range("1998-07-01", "2003-12-31")
    rng = np.random.default_rng(11)
    r = rng.normal(0.0004, 0.01, (len(dates), 8))
    c = 100 * np.cumprod(1 + r, axis=0)
    valid = np.ones_like(c, bool)
    valid[:252] = False
    valid[:, 6:] = False
    p = SimpleNamespace(
        dates=dates,
        c=c,
        valid=valid,
        spy=6,
        rs=70 + 200 * r,
        vol=np.abs(r),
        ma=np.full_like(c, 100.0),
        returns=r,
        groups=np.ones_like(c, int),
        names=list("abcdef") + ["SPY", "XLK"],
        labels=["Unknown", "XLK"],
    )
    s = SimpleNamespace(rank=60 + 100 * r, quality=np.full_like(c, np.nan))
    score, log = walk(p, s)
    assert score[dates.year == 2002].any()
    assert (
        log.last_label.dropna().dt.year < log.loc[log.last_label.notna(), "year"]
    ).all()
    peers = peer_score(p)
    assert peers.any()
    cutoff = len(dates) - 30
    c[cutoff:, 0] *= 10
    np.testing.assert_array_equal(walk(p, s)[0][:cutoff], score[:cutoff])
    np.testing.assert_array_equal(peer_score(p)[:cutoff], peers[:cutoff])


def test_retest_cancel_in_crisis():
    t = Timing(RETEST, SimpleNamespace(rank=None, forecast={}, gaps=None), None)
    row = {"level": 100.0}
    t.pending[0] = (10, 12, row)
    t.process(
        SimpleNamespace(c=np.array([[102.0]])), 0, {"queue": [{}]}, None, 1, {}, "today"
    )
    assert row["status"] == "cancel" and not t.pending
