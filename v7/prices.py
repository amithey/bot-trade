"""Frozen adjusted daily snapshots from Yahoo. No writes to any legacy directory."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from v7 import ROOT, SYMBOLS

FIELDS = ["Open", "High", "Low", "Close", "Volume"]


def validate(frame):
    d = frame[FIELDS].astype(float)
    if (
        d.empty
        or not d.index.is_monotonic_increasing
        or not d.index.is_unique
        or d.index.hasnans
        or not np.isfinite(d.to_numpy()).all()
        or (d.iloc[:, :4] <= 0).any().any()
        or (d.Volume < 0).any()
        or (d.High + 0.0001 < d[["Close", "Open", "Low"]].max(axis=1)).any()
        or (d.Low - 0.0001 > d[["Close", "Open"]].min(axis=1)).any()
    ):
        raise ValueError("invalid OHLCV")
    return d


def prices(end, refresh=False, start="2013-01-01"):
    import yfinance as yf

    folder = ROOT / "prices" / pd.Timestamp(end).date().isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(ROOT / "cache"))

    def fetch(symbol):
        path = folder / (symbol + ".parquet")
        if path.exists() and not refresh:
            return
        for attempt in range(3):
            try:
                df = yf.Ticker(symbol).history(
                    start=start,
                    end=str((pd.Timestamp(end) + pd.Timedelta(days=1)).date()),
                    auto_adjust=True,
                    actions=False,
                    timeout=15,
                )
                df.index = df.index.tz_localize(None).normalize()
                validate(df.loc[:end]).to_parquet(path)
                return
            except Exception as exc:  # noqa: BLE001 - yfinance providers use several exception hierarchies
                if attempt == 2:
                    print(symbol, type(exc).__name__, str(exc)[:100], flush=True)
                else:
                    time.sleep(2 + attempt * 4)

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(fetch, SYMBOLS))
    print(len(list(folder.glob("*.parquet"))), "of", len(SYMBOLS), "cached", flush=True)


def load(end):
    folder = ROOT / "prices" / pd.Timestamp(end).date().isoformat()
    return {
        s: validate(pd.read_parquet(folder / f"{s}.parquet").loc[:end])
        for s in SYMBOLS
        if (folder / f"{s}.parquet").exists()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    prices(args.end)
