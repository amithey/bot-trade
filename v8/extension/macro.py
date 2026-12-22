"""Daily market observations. Never backfill a missing series from a future day."""

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from v8.extension import OUT

SERIES = ("VIXCLS", "DGS10", "DGS2", "BAMLH0A0HYM2")


def fetch():
    OUT.mkdir(parents=True, exist_ok=True)

    def get(key):
        file = OUT / (key + ".csv")
        if file.exists():
            return
        r = requests.get(
            "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
            + key
            + "&cosd=1995-01-01",
            timeout=90,
        )
        if not r.ok or key not in r.text[:100]:
            print(key, r.status_code, flush=True)
            return
        file.write_bytes(r.content)
        print(key, len(r.content), flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(get, SERIES))


def overlay(dates):
    df = pd.DataFrame(index=dates)
    for key in SERIES:
        file = OUT / (key + ".csv")
        if not file.exists():
            df[key] = float("nan")
            continue
        v = pd.read_csv(file, index_col=0, parse_dates=True)[key]
        df[key] = (
            pd.to_numeric(v, errors="coerce")
            .dropna()
            .sort_index()
            .reindex(dates, method="ffill", tolerance=pd.Timedelta(days=5))
            .shift(2)
        )
    df["curve"] = df.DGS10 - df.DGS2
    df["stress"] = (df.VIXCLS > 30) & (
        (df.BAMLH0A0HYM2 > 5) | (df.BAMLH0A0HYM2.diff(21) > 1) | (df["curve"] < 0)
    )
    return df


if __name__ == "__main__":
    fetch()
