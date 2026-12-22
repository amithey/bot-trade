"""Forward observations never travel backwards, even when a headline is older."""

import json
import re
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from math import isfinite

import pandas as pd

from market_data.news import _classify_headline
from v7 import ETFS, ROOT, SECTOR

EVENTS = {
    "guidance": "guidance|forecast|outlook",
    "earnings": "earnings|eps|profit|revenue",
    "ratings": "upgrade|downgrade|price target",
    "legal": "lawsuit|probe|regulat|fraud",
    "deal": "contract|merger|acqui|takeover",
    "capital": "buyback|repurchase|dividend",
    "leadership": "ceo|cfo|chairman",
    "product": "launch|approval|unveil",
    "macro": "tariff|inflation|fed rate|geopolitic",
}


def fundamental(symbol, m, holdings=None):
    if symbol in ETFS:
        if not m.get("totalAssets") or m.get("netExpenseRatio") is None:
            return None
        concentration = sum((holdings or {}).values())
        return (
            35
            + 25 * (m["totalAssets"] >= 1e9)
            + 20 * (m["netExpenseRatio"] < 0.3)
            + 20 * (0 < concentration < 0.50)
        )
    bank = SECTOR[symbol] == "Financials"
    checks = {
        "revenueGrowth": 0.05,
        "earningsGrowth": 0.05,
        "returnOnEquity": 0.12,
        "returnOnAssets": 0.008 if bank else 0.04,
        "profitMargins": 0.08,
    }
    if not bank:
        checks.update(operatingMargins=0.1, freeCashflow=0, operatingCashflow=0)
    points = [m[k] > limit for k, limit in checks.items() if k in m]
    for k, cap in [("priceToBook", 3)] if bank else [("debtToEquity", 150), ("enterpriseToEbitda", 22)]:
        if k in m:
            points.append(0 < m[k] < cap)
    if "forwardPE" in m:
        points.append(0 < m["forwardPE"] < 30)
    return round(100 * sum(points) / len(points), 2) if len(points) >= 5 else None


def headlines(symbol, name, items, now):
    accepted, seen = [], []
    alias = name.split()[0].strip(",.") if name else ""
    for item in sorted(items, key=lambda x: x["published"], reverse=True):
        published = datetime.fromisoformat(item["published"])
        if not published.tzinfo or not timedelta(0) <= now - published <= timedelta(hours=72):
            continue
        title = item["title"]
        if not item.get("url", "").startswith("https://") or not item.get("source"):
            continue
        if not (
            (len(symbol) >= 2 and re.search(r"\b" + re.escape(symbol) + r"\b", title))
            or (
                len(alias) >= 4
                and symbol not in ETFS
                and re.search(r"\b" + re.escape(alias) + r"\b", title, re.IGNORECASE)
            )
        ):
            continue
        key = re.sub(r"[^a-z0-9]", "", title.lower())
        if not key or any(SequenceMatcher(None, key, k).ratio() > 0.82 for k in seen):
            continue
        seen.append(key)
        category = next(
            (k for k, rx in EVENTS.items() if re.search(rx, title, re.IGNORECASE)), "general"
        )
        sentiment = _classify_headline(title)[1]
        trust = (
            1
            if item["source"].lower()
            in {
                "reuters",
                "bloomberg",
                "the wall street journal",
                "financial times",
                "cnbc",
                "marketwatch",
                "dow jones markets",
                "federal reserve",
            }
            else 0.5
        )
        impact = sentiment * trust * (1 if category != "general" else 0.5)
        accepted.append(dict(item, event=category, impact=impact))
    return accepted[:8]


def current(asof, records=None):
    if asof.tzinfo is None:
        raise ValueError("timezone required")
    broad = []
    if records is None:
        for path in sorted((ROOT / "feeds").glob("*.json"), reverse=True):
            if path.stem[:8] < (asof - timedelta(days=3)).strftime("%Y%m%d"):
                break
            snapshot = json.loads(path.read_text(encoding="utf8"))
            if datetime.fromisoformat(snapshot["seen"]) <= asof:
                broad = snapshot["events"]
                break
        records = [
            r
            for p in sorted((ROOT / "observations").glob("*.json"))
            if p.stem[:8] >= (asof - timedelta(days=8)).strftime("%Y%m%d")
            for r in json.loads(p.read_text(encoding="utf-8"))
        ]
    combined = {}
    for r in sorted(records, key=lambda x: x["seen"]):
        age = asof - datetime.fromisoformat(r["seen"])
        if age < timedelta(0) or age > timedelta(days=7):
            continue
        s = r["ticker"]
        row = combined.setdefault(s, {"articles": [], "metrics": {}, "name": ""})
        if r["metrics"]:
            row.update({k: r.get(k) for k in ("metrics", "name", "holdings", "seen")})
        if age <= timedelta(hours=72):
            row["articles"].extend(r["articles"])
    for s, r in combined.items():
        r["fundamental"] = fundamental(s, r["metrics"], r.get("holdings"))
        r["articles"] = headlines(s, r.get("name"), r["articles"] + broad, asof)
        r["news"] = None
        if r["articles"]:
            r["news"] = max(0, min(100, 50 + 15 * sum(a["impact"] for a in r["articles"])))
    return combined


def historical(panel, path):
    """EquitAI monthly pillars, delayed one full calendar day. Restatements possible."""
    df = pd.read_csv(path, parse_dates=["rebalance_date"])
    pillars = df[["V", "G", "Q", "S"]]
    if not pillars.ge(1).all().all() or not pillars.le(10).all().all():
        raise ValueError("invalid decile")
    scores = (
        df.assign(score=(pillars.mean(axis=1) - 1) * 100 / 9)
        .pivot(index="rebalance_date", columns="symbol", values="score")
        .sort_index()
    )
    scores.index += pd.Timedelta(days=1)
    return (
        scores.reindex(index=panel.dates, method="ffill", tolerance=pd.Timedelta(days=31))
        .reindex(columns=panel.names)
        .to_numpy()
    )


def blend(technical, financial=None, news=None):
    # Missing observations carry zero weight. Forward entries additionally require coverage.
    total, weight = technical * 0.60, 0.60
    for val, w in ((financial, 0.25), (news, 0.15)):
        if val is not None and isfinite(val) and 0 <= val <= 100:
            total += val * w
            weight += w
    return float(total / weight)
