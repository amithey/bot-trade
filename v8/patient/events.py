"""Keep only numeric forward guidance with a dated target and compatible units."""

import json
import re

import numpy as np
import pandas as pd

from v8.extension import OUT as ARCHIVE
from v8.patient import OUT

ACTION = re.compile(
    r"\b(?:sees|projects|expects|forecasts|guidance|outlook|reaffirms|raises|lowers|maintains|narrows|cuts|boosts|guides|guiding)\b",
    re.IGNORECASE,
)
TARGET = re.compile(r"\bFY\s*['’]?(?:20)?(\d{2})\b", re.IGNORECASE)
REJECT = re.compile(
    r"\b(?:analyst|withdraws|suspends|price target|prior year|yoy|rumor|could|may|Q[1-4]|[1-4]Q|quarter|negative|loss|ex[- ]FX)\b|\?",
    re.IGNORECASE,
)
NUM = r"\$?(\d+(?:\.\d+)?)\s*([MBT]?)"
GUIDANCE = re.compile(
    r"\b(eps|earnings per share|sales|revenue[s]?)\s*(?:of |at |to |in (?:a |the )?range of |: ?|guidance |outlook |~)*"
    + NUM
    + r"(?:\s*(?:-|–|to)\s*"
    + NUM
    + r")?(?![a-z0-9.%])",
    re.IGNORECASE,
)
EXPECT = re.compile(
    r"^\s*[,;]?\s*(?:vs\.?|versus)\s*(?:the |a |street |consensus |est(?:imate)?\.? |from |prior |previous(?:ly)? )*"
    + NUM
    + r"(?![a-z0-9.%])([^,;]{0,18})",
    re.IGNORECASE,
)


def number(value, unit):
    return float(value) * {"": 1, "M": 1e6, "B": 1e9, "T": 1e12}[unit.upper()]


def parse(title, date):
    if REJECT.search(title):
        return
    matches = list(TARGET.finditer(title))
    action = ACTION.search(title)
    if len(matches) != 1 or not action:
        return
    target = 2000 + int(matches[0][1])
    if not date.year - 1 <= target <= date.year + 1:
        return
    for m in GUIDANCE.finditer(title):
        if (
            m.start() < max(action.start(), matches[0].start())
            or m.start() - matches[0].end() > 120
        ):
            continue
        before = title[max(0, m.start() - 20) : m.start()]
        if re.search(
            r"(?:prior|previous|from|est\.?|vs\.?)\s*$", before, re.IGNORECASE
        ):
            continue
        metric, lo, u, hi, v = m.groups()
        eps = metric.lower() in ("eps", "earnings per share")
        if eps and (u or v or "$" not in m.group()) or not eps and not (u or v):
            continue
        low = number(lo, u or v or "")
        high = number(hi or lo, v or u or "")
        if low <= 0 or high < low or high > low * 2 or (eps and high > 1000):
            continue
        rest = title[m.end() :]
        if re.match(r"\s*(?:%|[–-]\s*\$?\d|to\s+\$?\d)", rest, re.IGNORECASE):
            continue
        basis = "sales"
        if eps:
            basis = (
                "adj_eps"
                if re.search(
                    r"\b(?:adj\.?|adjusted|non-gaap)\s*$", before, re.IGNORECASE
                )
                else (
                    "gaap_eps"
                    if re.search(r"\bgaap\s*$", before, re.IGNORECASE)
                    else "eps"
                )
            )
        estimate = np.nan
        ref = EXPECT.match(rest)
        if ref:
            phrase = ref.group()
            if (
                bool(ref[2]) != eps
                and not re.search(
                    r"\b(?:prior|previous|from|previously|prev)\b",
                    phrase,
                    re.IGNORECASE,
                )
                and re.search(
                    r"\b(?:est(?:imate)?s?|consensus|street)\b", phrase, re.IGNORECASE
                )
            ):
                estimate = number(ref[1], ref[2])
        yield target, basis, low, high, estimate


def comparisons(d):
    keys = ["symbol", "target", "basis"]
    # Syndicated duplicates count once. Skip inconsistent same-day ranges.
    d = (
        d.sort_values("date")
        .drop_duplicates([*keys, "date", "low", "high", "estimate"])
        .copy()
    )
    g = d.groupby([*keys, "date"])
    d = d[
        (g.low.transform("nunique") == 1)
        & (g.high.transform("nunique") == 1)
        & (g.estimate.transform("nunique") <= 1)
    ]
    d = d.sort_values(["date", "estimate"], na_position="last").drop_duplicates(
        [*keys, "date"]
    )
    d["mid"] = (d.low + d.high) / 2
    g = d.groupby(keys)
    d["previous"] = g.mid.shift()
    d["previous_date"] = g.date.shift()
    d["revision"] = d.mid / d.previous - 1
    d["surprise"] = d.mid / d.estimate.where(d.estimate > 0) - 1
    # Drop comparisons likely affected by split, scale or reporting changes.
    for col in ("revision", "surprise"):
        d.loc[d[col].abs() > 0.5, col] = np.nan
    scale = np.where(d.basis == "sales", 0.04, 0.10)
    d["score"] = 50 + 50 * d[["revision", "surprise"]].div(scale, axis=0).clip(
        -1, 1
    ).mean(axis=1)
    return d


def extract():
    rows = []
    with (ARCHIVE / "raw_analyst_ratings.jsonl").open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            title = row.get("headline") or ""
            if "fy" not in title.lower() or not row.get("stock") or not row.get("date"):
                continue
            date = pd.Timestamp(row["date"][:10])
            for info in parse(title, date):
                rows.append((row["stock"], date, *info, row.get("url"), title))
    d = comparisons(
        pd.DataFrame(
            rows,
            columns=[
                "symbol",
                "date",
                "target",
                "basis",
                "low",
                "high",
                "estimate",
                "url",
                "title",
            ],
        )
    )
    OUT.mkdir(exist_ok=True, parents=True)
    d.to_parquet(OUT / "guidance.parquet", index=False)
    print(
        d[["revision", "surprise", "score"]].count(),
        d.symbol.nunique(),
        d.date.min(),
        d.date.max(),
    )


if __name__ == "__main__":
    extract()
