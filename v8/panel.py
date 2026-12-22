"""Point-in-time eligibility and features, shared by replay and paper decisions."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from v7 import ETFS, SECTOR
from v7 import ROOT as V7
from v7.prices import load
from v8 import END, ROOT
from v8.evidence import evidence

SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
FUNDS = SECTORS + ["SPY", "QQQ", "DIA", "IWM"]


def membership(intervals, dates, names):
    mask = np.zeros((len(dates), len(names)), bool)
    for row in intervals.itertuples():
        if row.ticker in names:
            hi = len(dates) if pd.isna(row.end) else dates.searchsorted(row.end)
            mask[dates.searchsorted(row.start) : hi, names.index(row.ticker)] = True
    return mask


def history(start, end):
    intervals = pd.read_parquet(ROOT / "membership_intervals.parquet")
    intervals = intervals[
        (intervals.start <= end) & (intervals.end.isna() | (intervals.end > start))
    ]
    names = sorted(set(intervals.ticker) | set(FUNDS))
    since = pd.Timestamp(start) - pd.Timedelta(days=550)
    raw = pd.read_parquet(
        ROOT / "prices.parquet",
        columns=["date", "ticker", "adj_close", "source"],
        filters=[
            ("date", ">=", since),
            ("date", "<=", pd.Timestamp(end)),
            ("ticker", "in", names),
        ],
    )
    raw.loc[raw.source == "carried-patch", "adj_close"] = np.nan
    close = (
        raw.pivot(index="date", columns="ticker", values="adj_close")
        .reindex(columns=names)
        .astype("float32")
    )
    close = close.loc[close.SPY.notna()].sort_index()
    if (close <= 0).any().any() or close.QQQ.loc[
        max(start, "2000-01-01") :
    ].isna().any():
        raise ValueError("bad history")
    eligible = membership(intervals, close.index, names)
    # Price-only universe includes firms with close-only archives. Give every
    # member exactly the same filters and execution convention, even survivors.
    return close, close, eligible, None


def frozen(snapshot=None):
    report = json.loads((V7 / "research" / END / "report.json").read_text())
    frames = load(END) if snapshot is None else snapshot
    frames = {k: frames[k] for k in report["symbols"]}
    c = pd.DataFrame({k: x.Close for k, x in frames.items()})
    o = pd.DataFrame({k: x.Open for k, x in frames.items()})
    volume = pd.DataFrame({k: x.Volume for k, x in frames.items()})
    liquid = (c * volume).rolling(20).median()
    return (
        c,
        o,
        np.broadcast_to([s not in ("SPY", "QQQ") for s in c], c.shape).copy(),
        liquid,
    )


def regime(c, ma, breadth):
    ratio = c.SPY / ma.SPY
    fast = c.SPY.rolling(50).mean()
    confirmation = (c[["IWM", "QQQ", "DIA"]] > ma[["IWM", "QQQ", "DIA"]]).sum(axis=1)
    shock = (c.SPY / c.SPY.rolling(63).max() < 0.87) | (
        c.SPY.pct_change().rolling(20).std() > 0.032
    )
    raw = np.select(
        [
            shock,
            (ratio > 1.02) & (breadth > 0.65) & (confirmation >= 2),
            (ratio > 1.02) & (breadth > 0.5),
            (ratio < 0.98) & (c.SPY > fast) & (breadth > 0.4),
            (ratio < 0.98) & (c.SPY < fast),
            (breadth < 0.42),
        ],
        [0, 1, 0.9, 0.7, 0.2, 0.4],
        default=0.6,
    )
    stable = pd.Series(raw)
    changed = (stable == stable.shift()) & (stable == stable.shift(2))
    return stable.where(changed | shock.to_numpy()).ffill().fillna(0.4).to_numpy()


def prepare(tag, start, end, snapshot=None):
    modern = tag == "fixed" or snapshot is not None
    c, o, member, liquid = frozen(snapshot) if modern else history(start, end)
    build_panel(tag, start, c, o, member, liquid, modern, snapshot is None)


def build_panel(tag, start, c, o, member, liquid, modern, with_evidence):
    folder = ROOT / tag
    folder.mkdir(exist_ok=True, parents=True)
    names = list(c.columns)
    dates = c.index

    def save(key, arr):
        a = np.asarray(arr)
        if a.dtype.kind == "f":
            a = a.astype("float32")
        np.save(folder / (key + ".npy"), a, allow_pickle=False)

    save("c", c)
    save("o", o)
    save("member", member)
    save("dates", dates.to_numpy(dtype="datetime64[D]"))
    save("names", names)
    ret = c.pct_change(fill_method=None)
    save("returns", ret)
    ma = c.rolling(200).mean()
    ma50 = c.rolling(50).mean()
    ma20 = c.rolling(20).mean()
    vol = ret.rolling(63).std().astype("float32")
    high = c.rolling(252).max()
    valid = member & high.notna().to_numpy() & (vol.to_numpy() > 0.001)
    if liquid is not None:
        valid &= liquid.to_numpy() > 10e6
    save("valid", valid)
    save("vol", vol)
    save("ma", ma)
    save("ma50", ma50)
    above = (c > ma).to_numpy()
    breadth = (above & valid).sum(axis=1) / np.maximum(1, valid.sum(axis=1))
    save("breadth", breadth)
    save("budget", regime(c, ma, breadth))
    mom = (
        0.25 * c.pct_change(63, fill_method=None)
        + 0.35 * c.pct_change(126, fill_method=None)
        + 0.4 * c.pct_change(252, fill_method=None)
    )

    def rank(d):
        return d.where(valid).rank(axis=1, pct=True).to_numpy(dtype="float32") * 100

    rs = (
        rank(mom) * 0.2
        + rank(mom / vol) * 0.2
        + rank(c.shift(21) / c.shift(252) - 1) * 0.25
    )
    for n, w in (
        (5, 0.02),
        (21, 0.05),
        (63, 0.08),
        (126, 0.08),
        (189, 0.06),
        (252, 0.06),
    ):
        rs += rank(c.pct_change(n, fill_method=None)) * w
    save("mom", mom)
    save("rs", rs)
    trend = (c > ma) & (ma50 > ma) & (ma > ma.shift(20))
    compression = (ret.rolling(10).std() < vol * 0.75) & (c > ma20)
    newhigh = c > c.shift().rolling(55).max()
    pullback = (c > ma20) & (c.shift() <= ma20.shift()) & trend
    tech = (
        30 * trend
        + 15 * (c > ma50)
        + 15 * (ma20 > ma50)
        + 20 * (c > 0.9 * high)
        + 10 * compression
        + 10 * (newhigh | pullback)
    )
    save("tech", tech.to_numpy(dtype="uint8"))
    save(
        "setup",
        np.select([newhigh, pullback, compression, trend], [1, 2, 3, 4], 0).astype(
            "uint8"
        ),
    )
    save("liq", rank(liquid) if modern else np.full(c.shape, np.nan, dtype="float32"))
    # Historical GICS not available. Use the closest trailing sector ETF for
    # every company instead of using today's classifications for survivors.
    best = np.full(c.shape, -2, dtype="float32")
    group = np.zeros(c.shape, dtype="uint8")
    for k, s in enumerate(SECTORS, 1):
        cross = (ret.mul(ret[s], axis=0)).rolling(126, min_periods=100).mean()
        cov = cross - ret.rolling(126, min_periods=100).mean().mul(
            ret[s].rolling(126, min_periods=100).mean(), axis=0
        )
        corr = (
            cov.div(ret.rolling(126, min_periods=100).std())
            .div(ret[s].rolling(126, min_periods=100).std(), axis=0)
            .to_numpy()
        )
        mask = corr > best
        group[mask] = k
        best[mask] = corr[mask]
    labels = ["Unknown"] + SECTORS
    if modern:
        labels = sorted(set(SECTOR.values()))
        group[:] = [labels.index(SECTOR[t]) for t in names]
    elif tag == "holdout":
        beta = ret.rolling(126).cov(ret.SPY).div(ret.SPY.rolling(126).var(), axis=0)
        group = np.clip(np.floor(beta.fillna(0).to_numpy() * 4), 0, 15).astype("uint8")
        labels = [f"Beta group {k}" for k in range(16)]
    save("groups", group)
    save("labels", labels)
    sector = np.full(c.shape, np.nan, dtype="float32")
    for k in range(len(labels)):
        selection = (group == k) & valid
        mean = mom.where(selection).mean(axis=1)
        sector[selection] = (
            50 * mom.gt(mean, axis=0).to_numpy()
            + 50 * (mean > mom.SPY).to_numpy()[:, None]
        )[selection]
    save("sector", sector)
    save("etfs", np.array([t in ETFS for t in names]))
    factors = (
        evidence(dates, names, c.to_numpy())
        if with_evidence
        else {
            k: np.full(c.shape, np.nan)
            for k in ("growth", "quality", "value", "news", "earnings")
        }
    )
    for key, arr in factors.items():
        save(key, arr)
    coverage = dates >= start
    print(
        tag,
        dates[-1],
        len(names),
        member[coverage].any(axis=0).sum(),
        member[coverage].sum(),
        (member & c.isna().to_numpy())[coverage].sum(),
        flush=True,
    )


def read(tag):
    data = {
        p.stem: np.load(p, mmap_mode="r", allow_pickle=False)
        for p in (ROOT / tag).glob("*.npy")
    }
    for key in ("names", "labels"):
        data[key] = data[key].tolist()
    data["dates"] = pd.DatetimeIndex(data["dates"]).as_unit("ns")
    return SimpleNamespace(
        **data, spy=data["names"].index("SPY"), qqq=data["names"].index("QQQ")
    )


if __name__ == "__main__":
    for args in [
        ("continuous", "2000-01-01", "2026-11-30"),
        ("fixed", "2015-01-01", END),
        ("recent", "2015-01-01", "2026-11-30"),
        ("early", "2000-01-01", "2014-12-31"),
    ]:
        prepare(*args)
