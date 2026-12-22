"""First-filed annual income, cash generation, return on equity and debt."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from v8.extension import OUT as ARCHIVE
from v8.panel import read
from v8.patient.fundamentals import GAAP, TAGS, mapping
from v8.rotation import OUT

FIELDS = {
    **TAGS,
    "PaymentsToAcquirePropertyPlantAndEquipment": "capex",
    "StockholdersEquity": "equity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": "equity",
    "Assets": "assets",
    "LongTermDebtNoncurrent": "debt",
    "LongTermDebt": "debt",
}


def extract():
    src = pq.ParquetFile(ARCHIVE / GAAP[2])
    companies = mapping(read("continuous").names)
    ciks = set(companies.cik)
    groups = []
    for i in range(src.num_row_groups):
        stats = src.metadata.row_group(i).column(14).statistics
        if stats.min == stats.max and int(stats.min[3:13]) not in ciks:
            continue
        groups.append(i)
    frames = []
    columns = [
        "start",
        "end",
        "filed",
        "form",
        "accn",
        "unit_type",
        "source_folder",
        "item",
        "val_dec",
    ]
    for batch in src.iter_batches(100000, row_groups=groups, columns=columns):
        b = batch.filter(
            pc.and_(
                pc.is_in(
                    batch.column("item"),
                    value_set=pa.array(list(FIELDS), type=pa.large_string()),
                ),
                pc.equal(batch.column("form"), "10-K"),
            )
        )
        if not len(b):
            continue
        d = b.to_pandas()
        d["cik"] = d.source_folder.str[3:13].astype(int)
        d = d[d.cik.isin(ciks) & d.unit_type.eq("USD")].copy()
        d["value"] = d.val_dec.astype(float)
        frames.append(d.drop(columns=["val_dec", "source_folder"]))
    return pd.concat(frames, ignore_index=True).merge(companies, on="cik")


def score(raw):
    d = raw.copy()
    for k in ("start", "end", "filed"):
        d[k] = pd.to_datetime(d[k], errors="coerce")
    d["field"] = d["item"].map(FIELDS)
    d["priority"] = d["item"].map({tag: i for i, tag in enumerate(FIELDS)})
    instant = d.field.isin(["assets", "equity", "debt"])
    d = d[
        (d.filed - d.end).dt.days.between(1, 120)
        & (instant | (d.end - d.start).dt.days.between(345, 380))
        & np.isfinite(d.value)
        & (d.form == "10-K")
    ].copy()
    d = d.sort_values(["filed", "priority"], kind="stable").drop_duplicates(
        ["symbol", "end", "field"]
    )
    t = d.pivot(
        index=["symbol", "end", "filed", "accn"], columns="field", values="value"
    ).reset_index()
    t = t.reindex(
        columns=["symbol", "end", "filed", "accn", *dict.fromkeys(FIELDS.values())]
    )
    t = t[t.sales.gt(0) & t.income.notna()].copy()
    t["margin"] = t.income / t.sales
    t["fcf_margin"] = (t.cashflow - t.capex.abs()) / t.sales
    t["roe"] = t.income / t.equity.where(t.equity > 0)
    t["leverage"] = t.debt.where(t.debt >= 0) / t.assets.where(t.assets > 0)
    parts = pd.concat(
        [t.margin / 0.25, t.fcf_margin / 0.20, t.roe / 0.30, 1 - t.leverage / 0.60],
        axis=1,
    )
    t["available"] = parts.notna().sum(axis=1)
    t["score"] = parts.clip(0, 1).mean(axis=1) * 100
    return t[t.available >= 3].rename(columns={"filed": "date"})


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    annual = score(extract())
    annual.to_parquet(OUT / "annual-quality.parquet", index=False)
    print(
        annual.shape,
        annual.symbol.nunique(),
        annual.date.min(),
        annual.date.max(),
        annual.count(),
    )
