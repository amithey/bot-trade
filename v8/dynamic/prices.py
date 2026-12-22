"""One-off read-only market snapshots. No brokerage or legacy account imports."""

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd
import requests

from v8.dynamic import OUT
from v8.panel import FUNDS, read


def universe():
    p = read("continuous")
    # Both companies left the index before the prospective observation began.
    return sorted(
        ({s for s, b in zip(p.names, p.member[-1]) if b} - {"AES", "TECH"}) | set(FUNDS)
    )


def capture(day):
    folder = OUT / "quotes" / day
    folder.mkdir(parents=True, exist_ok=True)

    def get(symbol):
        path = folder / (symbol + ".parquet")
        if path.exists():
            return True
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        start = int(pd.Timestamp("2026-11-30", tz="UTC").timestamp())
        until = int((pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=1)).timestamp())
        for k in range(3):
            try:
                r = requests.get(
                    url,
                    params={"period1": start, "period2": until, "interval": "1d"},
                    headers={"User-Agent": "Mozilla/5.0"},
                    timeout=15,
                )
                r.raise_for_status()
                data = r.json()["chart"]["result"][0]
                if (
                    data["meta"]["symbol"] != symbol
                    or data["meta"]["currency"] != "USD"
                ):
                    return False
                index = (
                    pd.to_datetime(data["timestamp"], unit="s", utc=True)
                    .tz_convert("America/New_York")
                    .tz_localize(None)
                    .normalize()
                )
                df = pd.DataFrame(
                    {
                        "adjusted": data["indicators"]["adjclose"][0]["adjclose"],
                        "close": data["indicators"]["quote"][0]["close"],
                    },
                    index=index,
                )
                if (
                    df.empty
                    or df.index[-1] != pd.Timestamp(day)
                    or not df.index.is_unique
                    or df.index[0] != pd.Timestamp("2026-11-30")
                    or not (df > 0).all().all()
                ):
                    return False
                df["seen"] = datetime.now(timezone.utc).isoformat()
                df.to_parquet(path)
                return True
            except (
                requests.RequestException,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
            ):
                time.sleep(k + 1)
        return False

    names = universe()
    with ThreadPoolExecutor(5) as pool:
        failed = [s for s, ok in zip(names, pool.map(get, names)) if not ok]
    print(day, len(names), len(failed), failed[:20], flush=True)
    return failed
