"""Create isolated panels from historical constituents and frozen adjusted closes."""

import numpy as np
import pandas as pd
import requests

from v8 import ROOT
from v8.leadership import OUT
from v8.panel import FUNDS, build_panel, membership, read


def early():
    path = OUT / "SPY-early.parquet"
    if not path.exists():
        r = requests.get(
            "https://query1.finance.yahoo.com/v8/finance/chart/SPY",
            params={"period1": 725846400, "period2": 820454400, "interval": "1d"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=30,
        )
        r.raise_for_status()
        obj = r.json()["chart"]["result"][0]
        if obj["meta"]["symbol"] != "SPY" or obj["meta"]["currency"] != "USD":
            raise ValueError("incorrect benchmark")
        dates = (
            pd.to_datetime(obj["timestamp"], unit="s", utc=True)
            .tz_convert("America/New_York")
            .tz_localize(None)
            .normalize()
        )
        s = pd.Series(
            obj["indicators"]["adjclose"][0]["adjclose"], index=dates, name="SPY"
        )
        if (
            not dates.is_unique
            or not dates.is_monotonic_increasing
            or s.isna().any()
            or (s <= 0).any()
            or s.pct_change().abs().max() > 0.15
        ):
            raise ValueError("invalid SPY history")
        s.to_frame().to_parquet(path)
    spy = pd.read_parquet(path).SPY
    intervals = pd.read_parquet(ROOT / "membership_intervals.parquet")
    a = intervals[
        (intervals.start < "1996-01-01")
        & (intervals.end.isna() | (intervals.end > "1994-03-01"))
    ]
    names = sorted(set(a.ticker) | set(FUNDS))
    raw = pd.read_parquet(
        ROOT / "prices.parquet",
        columns=["ticker", "adj_close", "date", "source"],
        filters=[
            ("date", ">=", spy.index[0]),
            ("date", "<", pd.Timestamp("1996-01-01")),
        ],
    )
    raw = raw[raw.source != "carried-patch"]
    c = raw.pivot(index="date", columns="ticker", values="adj_close").reindex(
        index=spy.index, columns=names
    )
    overlap = c.SPY.dropna()
    if len(overlap) < 240 or not overlap.index.equals(spy.loc["1995"].index):
        raise ValueError("missing 1995 sessions")
    error = (overlap.pct_change() - spy.loc[overlap.index].pct_change()).abs().max()
    print("1995 SPY overlap maximum absolute daily difference", error)
    if error > 0.002:
        raise ValueError("SPY mismatch")
    c["SPY"] = spy
    c = c.astype("float32")
    tag = OUT.relative_to(ROOT) / "early"
    build_panel(
        tag, "1994-03-01", c, c, membership(a, c.index, names), None, False, False
    )
    ret = c.pct_change(fill_method=None)
    beta = ret.rolling(126).cov(ret.SPY).div(ret.SPY.rolling(126).var(), axis=0)
    np.save(
        ROOT / tag / "groups.npy",
        np.clip(np.floor(beta.fillna(0).to_numpy() * 4), 0, 15).astype("uint8"),
    )
    np.save(ROOT / tag / "labels.npy", [f"Beta group {k}" for k in range(16)])


def december():
    path = OUT / "december.parquet"
    if not path.exists():
        files = sorted((ROOT / "dynamic84" / "quotes" / "2026-12-17").glob("*.parquet"))
        q = pd.DataFrame({f.stem: pd.read_parquet(f).adjusted for f in files})
        if (
            not q.index.equals(pd.bdate_range("2026-11-30", "2026-12-17"))
            or not np.isfinite(q.values).all()
            or (q <= 0).any().any()
        ):
            raise ValueError("incomplete December quotes")
        q.to_parquet(path)
    q = pd.read_parquet(path)
    p = read("continuous")
    names = list(q)
    members = {s for s, b in zip(p.names, p.member[-1]) if b}
    if set(names) != (members - {"TECH", "AES"}) | set(FUNDS):
        raise ValueError("unexpected constituents")
    # Retain the actual November universe for the initial decision. Missing
    # December quotes can only affect eligibility after that decision.
    base = pd.DataFrame(p.c[-550:], index=p.dates[-550:], columns=p.names)
    tail = q.div(q.iloc[0]).mul(base.iloc[-1].reindex(names))
    c = pd.concat([base, tail.iloc[1:]]).astype("float32")
    mask = np.vstack([p.member[-550:], np.tile(p.member[-1], (len(q) - 1, 1))])
    build_panel(
        OUT.relative_to(ROOT) / "dec", "2026-11-30", c, c, mask, None, False, False
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    early()
    december()
