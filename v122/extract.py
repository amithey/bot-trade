"""Offline inputs only. Keep accession, timestamp and original article references."""

import json
import re

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from v8.extension import OUT as ARCHIVE
from v8.panel import read
from v8.patient.fundamentals import GAAP, TAGS, mapping
from v122 import OUT

FACTS = ARCHIVE / GAAP[2]
NEWS = ARCHIVE / "raw_analyst_ratings.jsonl"
EPS = "EarningsPerShareDiluted"
FIELDS = {k: v for k, v in TAGS.items() if v != "cashflow"} | {EPS: "eps"}


def financial(names):
    issuers = mapping(names)
    known = set(issuers.cik)
    table = pq.ParquetFile(FACTS)
    groups = []
    for i in range(table.num_row_groups):
        stats = table.metadata.row_group(i).column(14).statistics
        if stats.min == stats.max and int(stats.min[3:13]) not in known:
            continue
        groups.append(i)
    frames = []
    tags = pa.array(list(FIELDS), type=pa.large_string())
    for block in table.iter_batches(
        140000,
        row_groups=groups,
        columns=[
            "end",
            "start",
            "accn",
            "filed",
            "form",
            "item",
            "unit_type",
            "fp",
            "val_dec",
            "source_folder",
        ],
    ):
        raw = block.filter(pc.is_in(block.column("item"), value_set=tags))
        if not len(raw):
            continue
        d = raw.to_pandas()
        d["cik"] = d.source_folder.str[3:13].astype(int)
        d = d[d.form.isin(["10-Q", "10-K"]) & d.cik.isin(known)].copy()
        d["value"] = d.val_dec.astype(float)
        frames.append(d.drop(columns=["val_dec", "source_folder"]))
    d = pd.concat(frames, ignore_index=True).merge(issuers, on="cik")
    print(d.groupby(["item", "unit_type"]).size().nlargest(12), flush=True)
    d.to_parquet(OUT / "facts.parquet", index=False)


RESULT = re.compile(
    r"\bQ[1-4]\b.{0,40}?\bEPS\s+(?:of\s+)?\$([0-9]+(?:\.[0-9]+)?)\s+(beats?|misses|missed|inline with|in line with)\s+\$([0-9]+(?:\.[0-9]+)?)\s+(?:est(?:imate)?s?|consensus)\b",
    re.IGNORECASE,
)


def surprise(title):
    m = RESULT.search(title)
    if not m or re.search(
        r"\b(?:guidance|sees|expects|outlook|forecasts?)\b",
        title[: m.start(1)],
        re.IGNORECASE,
    ):
        return None
    actual, estimate = float(m[1]), float(m[3])
    diff = actual - estimate
    if (
        estimate < 0.05
        or actual <= 0
        or abs(diff) > estimate
        or (diff and not m[2].lower().startswith("b" if diff > 0 else "m"))
    ):
        return None
    return actual, estimate


def headlines(names):
    rows = []
    for line in NEWS.open(encoding="utf8"):
        if "eps" not in line.lower():
            continue
        a = json.loads(line)
        if a.get("stock") not in names or not a.get("date"):
            continue
        vals = surprise(a.get("headline") or "")
        if vals:
            rows.append((a["stock"], pd.Timestamp(a["date"][:10]), *vals, a.get("url")))
    d = pd.DataFrame(
        rows, columns=["symbol", "date", "actual", "estimate", "url"]
    ).drop_duplicates(["symbol", "date", "actual", "estimate"])
    d = d[~d.duplicated(["symbol", "date"], keep=False)]
    d.to_parquet(OUT / "releases.parquet", index=False)
    print(len(d), d.date.min(), d.date.max(), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    symbols = read("continuous").names
    financial(symbols)
    headlines(set(symbols))
