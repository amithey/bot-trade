"""Capture new, timestamped observations for the local book only."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from math import isfinite

import pandas as pd
import requests
import yfinance as yf

from market_data.news import _parse_rss_items
from v7 import ETFS
from v7 import ROOT as V7
from v7.collect import FEEDS
from v7.paper import last_session
from v7.prices import validate
from v8 import END, ROOT
from v8.panel import prepare


def profiles(folder, symbols):
    fields = [
        "revenueGrowth",
        "earningsGrowth",
        "returnOnEquity",
        "returnOnAssets",
        "profitMargins",
        "operatingMargins",
        "freeCashflow",
        "operatingCashflow",
        "debtToEquity",
        "forwardPE",
        "enterpriseToEbitda",
        "priceToBook",
        "totalAssets",
        "netExpenseRatio",
    ]

    def fetch(t):
        obj = yf.Ticker(t)
        item = {"ticker": t, "name": t, "metrics": {}, "articles": []}
        try:
            data = obj.info
            if data.get("symbol") == t:
                item["metrics"] = {
                    k: float(data[k])
                    for k in fields
                    if isinstance(data.get(k), (float, int)) and isfinite(data[k])
                }
                item["name"] = data.get("shortName") or t
                if t in ETFS:
                    item["holdings"] = {
                        k: float(v)
                        for k, v in obj.funds_data.top_holdings[
                            "Holding Percent"
                        ].items()
                        if isfinite(v)
                    }
            if t not in ETFS:
                results = obj.get_earnings_dates(limit=8)
                if results is not None:
                    for stamp, row in results.sort_index(ascending=False).iterrows():
                        actual, forecast = (
                            row.get("Reported EPS"),
                            row.get("EPS Estimate"),
                        )
                        now = datetime.now(timezone.utc)
                        if (
                            stamp.tzinfo
                            and 0 <= (now - stamp).days < 30
                            and pd.notna(actual)
                            and pd.notna(forecast)
                        ):
                            item["eps"] = [
                                stamp.isoformat(),
                                float(actual),
                                float(forecast),
                            ]
                            break
        except Exception as exc:  # noqa: BLE001 - provider failures are recorded per symbol
            item["failure"] = type(exc).__name__
        item["seen"] = datetime.now(timezone.utc).isoformat()
        return item

    with ThreadPoolExecutor(max_workers=3) as pool:
        output = list(pool.map(fetch, symbols))
    target = folder / (datetime.now(timezone.utc).strftime("%H%M%S") + ".profiles")
    target.write_text(json.dumps(output, allow_nan=False), encoding="utf8")


def capture():
    now = datetime.now(timezone.utc)
    day, _ = last_session(now)
    symbols = json.loads((V7 / "research" / END / "report.json").read_text())["symbols"]
    folder = ROOT / "forward" / day
    folder.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(ROOT / "cache"))

    def price(t):
        path = folder / (t + ".parquet")
        if path.exists():
            return
        try:
            d = yf.Ticker(t).history(
                start=str((pd.Timestamp(day) - pd.Timedelta(days=600)).date()),
                end=str((pd.Timestamp(day) + pd.Timedelta(days=1)).date()),
                actions=False,
                auto_adjust=True,
                timeout=12,
            )
            d.index = d.index.tz_localize(None).normalize()
            if len(d) >= 253 and str(d.index[-1].date()) == day:
                validate(d).to_parquet(path)
        except Exception as e:  # noqa: BLE001 - fail closed below if any provider call failed
            print(t, type(e).__name__, flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(price, symbols))
    frames = {
        t: validate(pd.read_parquet(folder / (t + ".parquet")))
        for t in symbols
        if (folder / (t + ".parquet")).exists()
    }
    missing = set(symbols) - frames.keys()
    if missing:
        raise ValueError(f"Missing quotes: {sorted(missing)}")
    if any(not x.index.equals(frames["SPY"].index) for x in frames.values()):
        raise ValueError("exchange sessions differ")
    if not list(folder.glob("*.profiles")):
        profiles(folder, symbols)
    items = []
    for source, url in FEEDS.items():
        try:
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            for hit in _parse_rss_items(r.content[:1500000], source, limit=75):
                if hit.published and hit.url.startswith("https://"):
                    items.append(
                        {
                            "source": source,
                            "title": hit.title[:300],
                            "url": hit.url,
                            "published": hit.published.isoformat(),
                        }
                    )
        except requests.RequestException:
            print("unavailable", source)
    seen = datetime.now(timezone.utc)
    (folder / (seen.strftime("%H%M%S") + ".json")).write_text(
        json.dumps({"seen": seen.isoformat(), "events": items}), encoding="utf8"
    )
    prepare("forward/" + day, day, day, frames)
    print(day, len(frames), len(items))


if __name__ == "__main__":
    capture()
