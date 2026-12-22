"""Forward-only observations. Publication and first-seen are separate clocks."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from math import isfinite
from xml.etree import ElementTree

import requests
import yfinance as yf

from market_data.news import _parse_rss_items, _parse_rss_time
from v7 import ETFS, ROOT, SYMBOLS

FEEDS = {
    "Dow Jones Markets": "https://feeds.content.dowjones.io/public/rss/RSSMarketsMain",
    "MarketWatch": "https://feeds.marketwatch.com/marketwatch/topstories/",
    "Federal Reserve": "https://www.federalreserve.gov/feeds/press_all.xml",
}


def financial_feeds():
    """Keep broad market events available even without a confirmed ticker match."""
    events, failures = [], []
    for publisher, url in FEEDS.items():
        try:
            response = requests.get(url, timeout=8)
            response.raise_for_status()
            hits = _parse_rss_items(response.content[:1500000], publisher, limit=75)
            if not hits:
                failures.append(publisher)
            for hit in hits:
                if hit.published and hit.url.startswith("https://"):
                    events.append(
                        {
                            "title": hit.title[:300],
                            "published": hit.published.isoformat(),
                            "source": publisher,
                            "url": hit.url,
                        }
                    )
        except requests.RequestException:
            failures.append(publisher)
    folder = ROOT / "feeds"
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    path = folder / now.strftime("%Y%m%dT%H%M%S%f.json")
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps({"seen": now.isoformat(), "events": events, "failures": failures}), encoding="utf8"
    )
    temp.replace(path)
    return events


def collect(symbols, fundamentals=True):
    financial_feeds()
    yf.set_tz_cache_location(str(ROOT / "cache"))
    folder = ROOT / "observations"
    folder.mkdir(parents=True, exist_ok=True)

    def snapshot(symbol):
        out = {"ticker": symbol, "articles": [], "metrics": {}, "errors": []}
        try:
            response = requests.get(
                "https://news.google.com/rss/search",
                timeout=8,
                params={"q": f"{symbol} stock when:3d", "hl": "en-US", "gl": "US", "ceid": "US:en"},
            )
            response.raise_for_status()
            for node in ElementTree.fromstring(response.content[:1500000]).iter("item"):
                stamp = _parse_rss_time(node.findtext("pubDate"))
                source = node.findtext("source") or ""
                link = node.findtext("link") or ""
                title = (node.findtext("title") or "").removesuffix(" - " + source)
                if stamp and source and title and link.startswith("https://news.google.com/"):
                    out["articles"].append(
                        {
                            "published": stamp.isoformat(),
                            "title": title[:300],
                            "source": source,
                            "url": link,
                        }
                    )
                if len(out["articles"]) == 25:
                    break
        except (requests.RequestException, ElementTree.ParseError, ValueError) as exc:
            out["errors"].append(type(exc).__name__)
        if fundamentals:
            try:
                obj = yf.Ticker(symbol)
                info = obj.info
                if info.get("symbol") != symbol:
                    raise ValueError("unexpected symbol")
                fields = [
                    "revenueGrowth",
                    "earningsGrowth",
                    "grossMargins",
                    "operatingMargins",
                    "profitMargins",
                    "returnOnEquity",
                    "returnOnAssets",
                    "freeCashflow",
                    "operatingCashflow",
                    "debtToEquity",
                    "trailingPE",
                    "forwardPE",
                    "trailingPegRatio",
                    "enterpriseToEbitda",
                    "marketCap",
                    "netExpenseRatio",
                    "totalAssets",
                    "bid",
                    "ask",
                    "trailingEps",
                    "priceToBook",
                ]
                out["metrics"] = {
                    k: float(info[k])
                    for k in fields
                    if isinstance(info.get(k), (float, int)) and isfinite(info[k])
                }
                out["name"] = info.get("shortName", symbol)
                if symbol in ETFS:
                    holdings = obj.funds_data.top_holdings
                    out["holdings"] = {
                        k: float(v) for k, v in holdings["Holding Percent"].items() if isfinite(v)
                    }
            except Exception as exc:  # noqa: BLE001 - isolate upstream provider failures by symbol
                out["errors"].append(type(exc).__name__)
        out["seen"] = datetime.now(timezone.utc).isoformat()
        return out

    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(snapshot, symbols))
    path = folder / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(records, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
    print(
        path.name,
        len(records),
        "symbols",
        sum(bool(r["metrics"]) for r in records),
        "profiles",
        sum(bool(r["articles"]) for r in records),
        "news feeds",
        flush=True,
    )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", choices=SYMBOLS, default=SYMBOLS)
    parser.add_argument("--news-only", action="store_true")
    args = parser.parse_args()
    collect(args.symbols, not args.news_only)
