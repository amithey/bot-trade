"""Freeze adjusted US Treasury ETF closes separately from all account snapshots."""

import numpy as np
import pandas as pd
import requests

from v8.panel import read
from v8.treasury import OUT

FUNDS = ("SHY", "BIL")


def fetch(symbol, calendar):
    start = int(pd.Timestamp("2000-01-01", tz="UTC").timestamp())
    end = int(pd.Timestamp("2026-12-01", tz="UTC").timestamp())
    r = requests.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
        params={"period1": start, "period2": end, "interval": "1d"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
    )
    r.raise_for_status()
    obj = r.json()["chart"]["result"][0]
    if obj["meta"]["symbol"] != symbol or obj["meta"]["currency"] != "USD":
        raise ValueError("wrong symbol or currency")
    dates = (
        pd.to_datetime(obj["timestamp"], unit="s", utc=True)
        .tz_convert("America/New_York")
        .tz_localize(None)
        .normalize()
    )
    s = pd.Series(
        obj["indicators"]["adjclose"][0]["adjclose"],
        index=dates,
        name=symbol,
        dtype=float,
    )
    if not dates.is_unique or not dates.is_monotonic_increasing or (s <= 0).any():
        raise ValueError("invalid quotes")
    s = s.reindex(calendar[calendar >= dates[0]])
    print(
        symbol,
        s.index[0],
        s.index[-1],
        s.isna().sum(),
        s.pct_change(fill_method=None).abs().max(),
    )
    if not np.isfinite(s).all() or s.pct_change(fill_method=None).abs().max() > 0.1:
        raise ValueError(s[s.isna()].index)
    return s


def freeze():
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "treasuries.parquet"
    if not path.exists():
        dates = read("continuous").dates
        pd.concat([fetch(s, dates) for s in FUNDS], axis=1).to_parquet(path)
    df = pd.read_parquet(path)
    print(df.count())


if __name__ == "__main__":
    freeze()
