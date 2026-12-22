"""Dated research proxies and forward-only observations. No executable news text."""

import json
import re

import numpy as np
import pandas as pd

from v7 import ROOT as V7
from v8 import ROOT

PATTERNS = {
    "guidance": (
        r"rais\w*|lift\w*|boost\w*|hik\w*",
        r"cut\w*|lower\w*|slash\w*|withdraw\w*|trim\w*|warn\w*",
        r"guidance|outlook|forecast",
    ),
    "results": (
        r"beat\w*|top\w*|exceed\w*",
        r"miss\w*|below|disappoint\w*",
        r"earnings|eps|revenue|estimates|expectations",
    ),
    "material": (
        r"wins? contract|wins? approval|approved|buyback|repurchase|secures? deal",
        r"recall\w*|fraud|bankrupt\w*|investigat\w*|lawsuit|default|restat\w*|breach",
        r".+",
    ),
}


def classify(title):
    text = title.lower()[:300]
    if "?" in text or re.search(
        r"\b(could|may|might|expected to|preview|rumou?r|will it|not|doesn't)\b", text
    ):
        return {}
    output = {}
    for k, (good, bad, topic) in PATTERNS.items():
        for part in re.split(r"[,;]|\bbut\b", text):
            if k == "guidance":
                if re.search(
                    r"\b(analysts?|rating|price target|fair value|estimates?|upgrade|downgrade)\b",
                    part,
                ):
                    continue
                if not re.search(
                    r"\b("
                    + good
                    + "|"
                    + bad
                    + r")\b(?:\s+[\w.-]+){0,4}\s+\b("
                    + topic
                    + r")\b",
                    part,
                ):
                    continue
            if re.search(topic, part):
                sign = int(bool(re.search(r"\b(" + good + r")\b", part))) - int(
                    bool(re.search(r"\b(" + bad + r")\b", part))
                )
                if sign:
                    output[k] = sign
    return output


def surprise(actual, estimate):
    if not np.isfinite([actual, estimate]).all() or abs(estimate) < 0.05:
        return 0.0
    return float(np.clip((actual - estimate) / abs(estimate) / 0.15, -1, 1))


def dated(df, dates, names, key, ttl):
    matrix = df.pivot(index="available", columns="symbol", values=key).sort_index()
    return (
        matrix.reindex(index=dates, method="ffill", tolerance=pd.Timedelta(days=ttl))
        .reindex(columns=names)
        .to_numpy(dtype="float32")
    )


def quarterly(names):
    d = pd.read_parquet(ROOT / "statements_usd.parquet")
    d = d[d.symbol.isin(names) & (d.period_type == "quarterly")].copy()
    d["period"] = pd.to_datetime(d.report_date)
    calendar = pd.read_parquet(ROOT / "stock_earning_calendar.parquet")
    calendar["period"] = pd.to_datetime(calendar.fiscal_quarter_ending, errors="coerce")
    calendar["release"] = pd.to_datetime(calendar.report_date, errors="coerce")
    calendar = calendar.drop_duplicates(["symbol", "period"], keep=False)
    d = d.merge(
        calendar[["symbol", "period", "release"]], on=["symbol", "period"]
    ).sort_values(["symbol", "period"])
    d = d[(d.release > d.period) & (d.release <= d.period + pd.Timedelta(days=120))]
    d["available"] = d.release + pd.Timedelta(days=1)
    # A fiscal period end is not a publication date. Require a matched release.
    equity = d.total_assets - d.total_liabilities
    rev = d.total_revenue.where(d.total_revenue > 0)
    invested = equity + d.total_debt - d.cash_and_equivalents
    ratios = pd.DataFrame(
        {
            "gross": d.gross_profit / rev,
            "operating": d.operating_income / rev,
            "net": d.net_income / rev,
            "fcf": d.free_cash_flow / rev,
            "roa": d.net_income / d.total_assets,
            "roe": d.net_income / equity.where(equity > 0),
            "roic_proxy": d.operating_income / invested.where(invested > 0),
            "debt": -d.total_debt / d.total_assets,
            "coverage": d.operating_income / d.interest_expense.abs(),
            "conversion": d.operating_cash_flow / d.net_income.where(d.net_income > 0),
            "dilution_proxy": -d.stock_based_compensation / rev,
        }
    ).replace([np.inf, -np.inf], np.nan)

    def score(values):
        # Fixed absolute bands avoid comparing against later reporters.
        return ((values.clip(-0.5, 0.5) + 0.5) * 100).mean(axis=1)

    scales = [1, 2, 2, 2, 7, 4, 4, 1, 0.02, 0.15, 4]
    d["quality"] = score(ratios * scales).where(ratios.count(axis=1) >= 5)
    cols = ["total_revenue", "operating_income", "free_cash_flow", "net_income"]
    old = d.groupby("symbol")[cols + ["period", "available"]].shift(4)
    annual = (d[cols] - old[cols]) / old[cols].abs().replace(0, np.nan)
    valid = (d.period - old.period).dt.days.between(345, 385) & (
        old.available < d.available
    )
    annual.loc[~valid] = np.nan
    annual["acceleration"] = (
        annual.total_revenue.groupby(d.symbol)
        .diff()
        .where(d.groupby("symbol").available.diff().dt.days > 0)
    )
    d["growth"] = score(annual).where(annual.count(axis=1) >= 2)
    return d.drop_duplicates(["symbol", "available"], keep=False), calendar


def evidence(dates, names, close):
    shape = close.shape
    out = {
        k: np.full(shape, np.nan, dtype="float32")
        for k in ("growth", "quality", "value", "news", "earnings")
    }
    if dates[-1] < pd.Timestamp("2018-01-01"):
        return out
    pillars = pd.read_csv(V7 / "equitai.csv", parse_dates=["rebalance_date"])
    pillars["available"] = pillars.rebalance_date + pd.Timedelta(days=1)
    for key, field in zip(("growth", "quality", "value"), "GQV"):
        out[key] = (dated(pillars, dates, names, field, 31) - 1) * 100 / 9
    events = []
    if dates[-1] >= pd.Timestamp("2024-01-01"):
        d, cal = quarterly(names)
        for symbol, rows in d.groupby("symbol"):
            col = names.index(symbol)
            for row in rows.itertuples():
                lo, hi = dates.searchsorted(
                    [row.available, row.available + pd.Timedelta(days=120)]
                )
                for key in ("quality", "growth"):
                    out[key][lo:hi, col] = getattr(row, key)
        eps = pd.read_parquet(ROOT / "stock_earnings_history.parquet")
        eps["period"] = pd.to_datetime(eps.quarter, errors="coerce")
        eps = eps.merge(cal[["symbol", "period", "release"]], on=["symbol", "period"])
        for x in (
            eps[eps.symbol.isin(names)]
            .drop_duplicates(["symbol", "period"], keep=False)
            .itertuples()
        ):
            if (
                0 < (x.release - x.period).days <= 120
                and pd.notna(x.eps_actual)
                and pd.notna(x.eps_estimate)
            ):
                events.append(
                    (
                        x.symbol,
                        x.release,
                        "earnings",
                        surprise(float(x.eps_actual), float(x.eps_estimate)),
                    )
                )
    for a in json.loads((ROOT / "headlines.json").read_text(encoding="utf8")):
        for category, sign in classify(a["Title"]).items():
            events.append(
                (a["symbol"], pd.Timestamp(a["Publishdate"]), category, sign * 0.65)
            )
    seen = set()
    for symbol, day, category, impact in sorted(events):
        if symbol not in names or not impact or pd.isna(day):
            continue
        i = int(dates.searchsorted(day, side="right"))
        j = names.index(symbol)
        key = (symbol, day, category, np.sign(impact))
        if i == 0 or i >= len(dates) or key in seen or (dates[i] - day).days > 5:
            continue
        seen.add(key)
        reaction = close[i, j] / close[i - 1, j] - 1
        if not np.isfinite(reaction):
            continue
        # Discount an already large favourable gap, or a contradictory reaction.
        strength = 0.5 if reaction * impact < 0 or abs(reaction) > 0.08 else 1
        kind = "earnings" if category == "earnings" else "news"
        decay = 12 if kind == "earnings" else 4
        slot = out[kind][i : i + decay * 3, j]
        slot[:] = np.clip(
            np.nan_to_num(slot, nan=50)
            + impact * 50 * strength * 0.5 ** (np.arange(len(slot)) / decay),
            0,
            100,
        )
    return out
