"""Create isolated panels from historical constituents and frozen adjusted closes."""

import numpy as np
import pandas as pd
import requests

from v8 import ROOT
from v8.panel import FUNDS, build_panel, membership
from v9.flexible import OUT


def early():
    path = OUT / "SP500TR.parquet"
    if not path.exists():
        r = requests.get(
            "https://query1.finance.yahoo.com/v8/finance/chart/%5ESP500TR",
            params={"period1": 567993600, "period2": 757382400, "interval": "1d"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=30,
        )
        r.raise_for_status()
        obj = r.json()["chart"]["result"][0]
        if obj["meta"]["symbol"] != "^SP500TR" or obj["meta"]["currency"] != "USD":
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
        (intervals.start < "1994-01-01")
        & (intervals.end.isna() | (intervals.end > "1990-01-01"))
    ]
    names = sorted(set(a.ticker) | set(FUNDS))
    raw = pd.read_parquet(
        ROOT / "prices.parquet",
        columns=["ticker", "adj_close", "date", "source"],
        filters=[
            ("date", ">=", spy.index[0]),
            ("date", "<", pd.Timestamp("1994-01-01")),
        ],
    )
    raw = raw[raw.source != "carried-patch"]
    c = raw.pivot(index="date", columns="ticker", values="adj_close").reindex(
        index=spy.index, columns=names
    )
    if spy.index[0] != pd.Timestamp("1988-01-04") or spy.index[-1] != pd.Timestamp(
        "1993-12-31"
    ):
        raise ValueError("incorrect total-return series")
    # Use the SPY column as the benchmark slot, not a tradable ETF in this period.
    c["SPY"] = spy
    c = c.astype("float32")
    tag = OUT / "early"
    build_panel(
        tag, "1990-01-01", c, c, membership(a, c.index, names), None, False, False
    )
    ret = c.pct_change(fill_method=None)
    beta = ret.rolling(126).cov(ret.SPY).div(ret.SPY.rolling(126).var(), axis=0)
    np.save(
        ROOT / tag / "groups.npy",
        np.clip(np.floor(beta.fillna(0).to_numpy() * 4), 0, 15).astype("uint8"),
    )
    np.save(ROOT / tag / "labels.npy", [f"Beta group {k}" for k in range(16)])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    early()
