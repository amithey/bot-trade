"""Read-only macro, intraday, and headline surveillance. Never posts orders."""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import BytesIO

import pandas as pd
import requests
import yfinance as yf

from v7 import ROOT
from v7.paper import latest

SERIES = ("VIXCLS", "DGS10", "FEDFUNDS", "CPIAUCSL", "UNRATE")


def macro(name):
    try:
        response = requests.get(
            "https://fred.stlouisfed.org/graph/fredgraph.csv",
            params={"id": name, "cosd": "2024-01-01"},
            timeout=20,
        )
        response.raise_for_status()
        df = pd.read_csv(BytesIO(response.content), index_col=0)
        values = pd.to_numeric(df[name], errors="coerce").dropna()
        val = float(values.iloc[-1])
        if name == "CPIAUCSL":
            val = 100 * (val / float(values.iloc[-13]) - 1)
        return {
            "series": name,
            "date": str(values.index[-1]),
            "value": round(val, 3),
            "unit": "YoY %" if name == "CPIAUCSL" else ("index" if name == "VIXCLS" else "%"),
        }
    except (requests.RequestException, KeyError, IndexError, ValueError, ZeroDivisionError):
        return {"series": name, "value": None}


def horizons(frame, now):
    import pandas_market_calendars as mc

    if frame.empty or frame.index.tz is None:
        return {}
    df = frame.tz_convert("UTC").sort_index()
    df = df.loc[~df.index.duplicated(keep="last")]
    sessions = mc.get_calendar("NYSE").schedule(df.index.min().date(), now.date())
    available = df.index + pd.Timedelta(minutes=15) <= now
    df = df.loc[available]
    result = {}
    for n, label in ((1, "15m"), (4, "1h"), (16, "4h")):
        closes = []
        for start, end in sessions.itertuples(index=False, name=None):
            grid = pd.date_range(start, end, freq="15min", inclusive="left")
            for j in range(0, len(grid) - n + 1, n):
                block = grid[j : j + n]
                if block[-1] in df.index and (n == 1 or block.isin(df.index).all()):
                    closes.append(
                        (block[-1] + pd.Timedelta(minutes=15), float(df.loc[block[-1], "Close"]))
                    )
        if len(closes) >= 10:
            last = closes[-1]
            mean = sum(p for _, p in closes[-10:]) / 10
            if math.isfinite(mean) and mean > 0:
                result[label] = {
                    "end": last[0].isoformat(),
                    "close": last[1],
                    "vs_ma10": 100 * (last[1] / mean - 1),
                }
    return result


def run(refresh_news=True):
    from v7.collect import collect
    from v7.evidence import current
    from v7.prices import load

    account = latest()
    if not account:
        raise ValueError("Run a daily paper cycle first")
    now = datetime.now(timezone.utc)
    portfolio = account["state"]["positions"]
    watch = sorted({"SPY", "QQQ", "IWM", *portfolio, *(r["ticker"] for r in account["ranking"][:10])})
    yf.set_tz_cache_location(str(ROOT / "cache"))
    if refresh_news:
        collect(watch, fundamentals=False)
    days = load(account["date"])

    def scan(symbol):
        try:
            bars = yf.Ticker(symbol).history(
                period="1mo", interval="15m", auto_adjust=True, actions=False, timeout=12
            )
            data = horizons(bars, now)
            weekly = days[symbol].Close.resample("W-FRI").last()
            weekly = weekly[weekly.index <= pd.Timestamp(account["date"])]
            if len(weekly) >= 10:
                data["week"] = {
                    "end": str(weekly.index[-1].date()),
                    "close": float(weekly.iloc[-1]),
                    "vs_ma10": float(100 * (weekly.iloc[-1] / weekly.tail(10).mean() - 1)),
                }
            return symbol, data
        except Exception as exc:  # noqa: BLE001 - isolate each market provider response
            return symbol, {"error": type(exc).__name__}

    path = ROOT / "monitor.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        context = previous.get("macro")
        if not context or previous["seen"][:10] != str(now.date()):
            context = list(pool.map(macro, SERIES))
        signals = dict(pool.map(scan, watch))
    asof = datetime.now(timezone.utc)
    evidence = current(asof)
    alerts = []
    for t, p in portfolio.items():
        quote = signals[t].get("15m")
        if not quote or asof - pd.Timestamp(quote["end"]) > pd.Timedelta(minutes=30):
            alerts.append(f"{t} no fresh completed quote")
        elif quote["close"] <= p["stop"]:
            alerts.append(f"{t} below stop on completed 15-minute bar")
        news = evidence.get(t, {}).get("news")
        if news is not None and news <= 20:
            alerts.append(f"{t} adverse headline score {news}")
    report = {"seen": asof.isoformat(), "macro": context, "symbols": signals, "alerts": alerts}
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, allow_nan=False), encoding="utf8")
    temp.replace(path)
    print(context, len(signals), "symbols", len(alerts), "alerts", flush=True)


if __name__ == "__main__":
    run()
