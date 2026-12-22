"""Computed only from sessions up to the row being scored."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategy.committee_evidence import chart_features
from strategy.trend_scanner import _atr
from v7 import SECTOR


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    names: list
    data: dict
    groups: np.ndarray

    def __getattr__(self, name):
        if name in self.__dict__.get("data", {}):
            return self.data[name]
        raise AttributeError(name)


def patterns(d):
    c, h, low = d.Close, d.High, d.Low
    chart = chart_features(d)
    ma = {n: c.rolling(n).mean() for n in (20, 50, 100, 200)}
    atr = _atr(d)
    vol = d.Volume / d.Volume.shift().rolling(20).mean().replace(0, np.nan)
    fast = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    change = c.diff()
    rsi = 50 + 50 * change.ewm(alpha=1 / 14).mean() / change.abs().ewm(alpha=1 / 14).mean()
    rising = (ma[50] > ma[50].shift(10)) & (c > ma[50])
    high = h.rolling(20).max().shift()
    floor = low.rolling(20).min().shift()
    width = (high - floor) / c.shift()
    compression = (width < 0.12) & (width < width.shift(20))
    pullback = rising & (low <= ma[20]) & (c > ma[20]) & (c > d.Open)
    breakout = chart.breakout & (vol >= 1.1)
    flag = (c.shift(15) > 1.15 * c.shift(75)) & (width < 0.14) & breakout
    triangle = (
        breakout & (low.shift().rolling(10).min() > floor) & ((high / high.shift(10) - 1).abs() < 0.02)
    )
    bottom = ((floor / floor.shift(30) - 1).abs() < 0.025) & breakout & (high > 1.06 * floor)
    cup = (
        (c.shift(60) > 1.1 * low.shift(10).rolling(50).min())
        & ((high / c.shift(60) - 1).abs() < 0.04)
        & (low.shift().rolling(7).min() > 0.9 * high)
        & breakout
    )
    trend = (c > ma[200]) & (ma[50] > ma[200]) & rising
    momentum = 0.25 * c.pct_change(63) + 0.35 * c.pct_change(126) + 0.4 * c.pct_change(252)
    liquid = (c * d.Volume).rolling(20).median()
    valid = (liquid >= 10e6) & (c >= 5) & (d.Volume > 0) & (atr > 0) & momentum.notna()
    setup = np.select(
        [
            chart.failed_breakout,
            chart.breakout_retest,
            flag,
            triangle,
            cup,
            bottom,
            compression & breakout,
            breakout,
            pullback,
            chart.failed_breakdown & rising,
            trend & (c > ma[20]) & (rsi < 75),
        ],
        [
            "failed",
            "retest",
            "flag",
            "triangle",
            "cup",
            "double bottom",
            "contraction",
            "breakout",
            "pullback",
            "reversal",
            "continuation",
        ],
        "none",
    )
    # Score groups, so correlated indicators do not each cast a separate vote.
    tech = (
        25 * trend
        + 15 * (ma[20] > ma[50])
        + 10 * (ma[100] > ma[200])
        + 15 * ((chart.adx >= 20) & (chart.di_spread > 0))
        + 10 * (chart.structure == "RISING")
        + 10 * (fast > fast.ewm(span=9).mean())
        + 15 * (vol >= 1.1)
    )
    quality = 50 * (liquid > 50e6) + 25 * (atr / c < 0.04) + 25 * (atr / c < 0.025)
    return d.assign(
        atr=atr,
        trend=trend,
        valid=valid,
        setup=setup,
        tech=tech,
        risk=quality,
        momentum=momentum,
        vol60=c.pct_change().rolling(60).std(),
        ma50=ma[50],
        ma200=ma[200],
        efficiency=chart.efficiency,
        adx=chart.adx,
        exit_signal=(c < ma[50]) & (c.shift() < ma[50].shift()),
        structure=chart.structure,
        ret=c.pct_change(),
        volume_ratio=vol,
        rsi=rsi,
    )


def build(frames):
    dates = frames["SPY"].index
    names = sorted(frames)
    groups = np.array([SECTOR[t] for t in names])
    rows = [patterns(frames[s]).reindex(dates) for s in names]
    data = {k: np.column_stack([r[k].to_numpy() for r in rows]) for k in rows[0].columns}
    for k in ("valid", "trend", "exit_signal"):
        data[k] = np.column_stack([r[k].fillna(False).to_numpy(bool) for r in rows])
    out = Panel(dates, names, data, groups)
    spy = names.index("SPY")
    mom = pd.DataFrame(out.momentum, columns=names).where(out.valid)
    by_sector = mom.T.groupby(groups).mean().T
    sector = by_sector[groups].to_numpy()
    ranks = mom.rank(axis=1, pct=True).to_numpy()
    data["relative"] = (
        60 * ranks + 20 * (out.momentum > sector) + 20 * (out.momentum > out.momentum[:, [spy]])
    )
    data["strength"] = mom.div(out.vol60).rank(axis=1, pct=True).to_numpy() * 100
    breadth = (out.trend & out.valid).sum(axis=1) / np.maximum(out.valid.sum(axis=1), 1)
    ratio = out.Close[:, spy] / out.ma200[:, spy]
    # Two consecutive closes outside a 1% band before switching regimes.
    up = pd.Series((ratio > 1.01) & (breadth >= 0.40)).rolling(2).sum().eq(2)
    down = pd.Series((ratio < 0.99) | (breadth < 0.25)).rolling(2).sum().eq(2)
    bull = pd.Series(np.select([up, down], [1.0, 0.0], np.nan)).ffill().fillna(0).to_numpy(bool)
    stress = (out.vol60[:, spy] > 0.022) | (ratio < 0.90)
    data["bull"], data["breadth"], data["stress"] = bull, breadth, stress
    data["market"] = 60 * bull[:, None] + 40 * (sector > out.momentum[:, [spy]])
    data["technical"] = (0.25 * out.tech + 0.15 * out.relative + 0.1 * out.market + 0.1 * out.risk) / 0.6
    return out
