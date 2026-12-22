"""Extract first-filed fiscal quarters, including Q4 and cumulative cash flow."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from v8.extension import OUT as ARCHIVE
from v8.extension.fetch import file
from v8.panel import read
from v8.patient import OUT

GAAP = (
    "DenyTranDFW/edgar_xbrl_companyfacts",
    "e4088db1b10363c29719508935991a851587d17c",
    "Facts_UsGaap.parquet",
    "a6ab4fef2aaddaa6c9324dadccf80f057e2fcae0d80bdaadf4ed1f2483faed81",
)
TAGS = {
    "RevenueFromContractWithCustomerExcludingAssessedTax": "sales",
    "Revenues": "sales",
    "SalesRevenueNet": "sales",
    "NetIncomeLoss": "income",
    "NetCashProvidedByUsedInOperatingActivities": "cashflow",
}


def mapping(names):
    calls = pd.read_parquet(
        ARCHIVE / "calls.parquet", columns=["cik", "symbol", "cik_is_predecessor"]
    )
    calls = calls[calls.cik_is_predecessor.eq(False)]
    keys = pd.read_parquet(
        ARCHIVE / "key_metrics.parquet", columns=["cik", "ticker"]
    ).rename(columns={"ticker": "symbol"})
    companies = pd.read_parquet(
        ARCHIVE / "companies.parquet", columns=["cik", "ticker"]
    ).rename(columns={"ticker": "symbol"})
    m = pd.concat(
        [calls[["cik", "symbol"]], keys, companies], ignore_index=True
    ).dropna()
    m["cik"] = m.cik.astype(int)
    m = m[m.symbol.isin(names)].drop_duplicates()
    # Reject ambiguous symbol histories rather than link unrelated companies.
    m = m[~m.symbol.duplicated(keep=False)]
    return m


def raw():
    file(GAAP)
    table = pq.ParquetFile(ARCHIVE / GAAP[2])
    m = mapping(read("continuous").names)
    ciks = set(m.cik)
    rows = []
    for i in range(table.num_row_groups):
        stats = table.metadata.row_group(i).column(14).statistics
        if stats.min == stats.max and int(stats.min[3:13]) not in ciks:
            continue
        rows.append(i)
    cols = [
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
    ]
    frames = []
    for chunk in table.iter_batches(100000, row_groups=rows, columns=cols):
        data = chunk.filter(
            pc.is_in(
                chunk.column("item"),
                value_set=pa.array(list(TAGS), type=pa.large_string()),
            )
        )
        if not len(data):
            continue
        df = data.to_pandas()
        df["cik"] = df.source_folder.str[3:13].astype(int)
        df = df[
            df.form.isin(["10-K", "10-Q"]) & (df.unit_type == "USD") & df.cik.isin(ciks)
        ].copy()
        df["value"] = df.val_dec.astype(float)
        frames.append(df.drop(columns=["source_folder", "val_dec", "unit_type"]))
    d = pd.concat(frames, ignore_index=True).merge(m, on="cik")
    d.to_parquet(OUT / "asfiled.parquet", index=False)
    print("facts", len(d), d.cik.nunique(), flush=True)
    return d


def quarters(d):
    d = d.copy()
    for key in ("start", "end", "filed"):
        d[key] = pd.to_datetime(d[key], errors="coerce")
    d["q"] = d.fp.map({"Q1": 1, "Q2": 2, "Q3": 3, "FY": 4})
    duration = (d.end - d.start).dt.days + 1
    d["direct"] = duration.between(75, 105)
    cumulative = (duration - 91.3 * d.q).abs() <= 16
    d = d[
        (d.filed - d.end).dt.days.between(1, 120)
        & d.q.notna()
        & (d.direct | cumulative)
        & np.isfinite(d.value)
    ].copy()
    d["field"] = d["item"].map(TAGS)
    d["priority"] = d["item"].map({k: i for i, k in enumerate(TAGS)})
    # A 52/53-week issuer can report two adjacent fiscal quarters within
    # the same calendar quarter, e.g. July 1 and September 30.
    keys = ["symbol", "end", "field"]
    d = d.sort_values(["filed", "priority"]).drop_duplicates(keys + ["direct"])
    ytd = d[~d.direct | (d.q == 1)].copy()
    prior = ytd[
        ["symbol", "field", "start", "q", "value", "filed", "end", "item"]
    ].copy()
    prior["q"] += 1
    ytd = ytd.merge(
        prior, on=["symbol", "field", "start", "q", "item"], suffixes=("", "_prior")
    )
    ytd = ytd[
        (ytd.filed_prior <= ytd.filed)
        & (ytd.end - ytd.end_prior).dt.days.between(75, 105)
    ].copy()
    ytd["value"] -= ytd.value_prior
    allq = (
        pd.concat([d[d.direct], ytd])
        .sort_values(["filed", "direct"], ascending=[True, False])
        .drop_duplicates(keys)
    )
    direct = allq.pivot(
        index=["symbol", "end", "filed", "q", "accn"], columns="field", values="value"
    ).reset_index()
    direct = direct.dropna(subset=["sales", "income", "cashflow"])
    return (
        direct[direct.sales > 0].sort_values(["symbol", "end"]).reset_index(drop=True)
    )


def acceleration(d):
    d = d.sort_values(["symbol", "end"]).copy()
    g = d.groupby("symbol")
    # Match fiscal quarters even for 52/53-week years. Reject gaps or changes of fiscal year.
    valid = (
        (d.end - g.end.shift(4)).dt.days.between(350, 380)
        & (d.q == g.q.shift(4))
        & (g.filed.shift(4) < d.filed)
    )
    consecutive = (
        (d.end - g.end.shift()).dt.days.between(75, 105)
        & (g.filed.shift() < d.filed)
        & ((d.q - g.q.shift()) % 4 == 1)
    )
    scores = []
    for key in ("sales", "income", "cashflow"):
        prior = g[key].shift(4)
        denominator = prior.abs().clip(lower=0.05 * g.sales.shift(4))
        change = ((d[key] - prior) / denominator).clip(-1, 1).where(valid)
        accel = (change - change.groupby(d.symbol).shift()).where(consecutive)
        d[key + "_growth"] = change
        d[key + "_accel"] = accel
        scores.append((50 + 75 * change + 100 * accel).clip(0, 100))
    d["score"] = pd.concat(scores, axis=1).mean(axis=1, skipna=False)
    # Losing or cash-burning businesses cannot obtain the winner exemption.
    d["strength"] = d.score.where(
        (d.income > 0)
        & (d.cashflow > 0)
        & (d.sales_growth > 0)
        & (d.income_growth > 0),
        0,
    )
    return d


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    q = acceleration(quarters(raw()))
    q.to_parquet(OUT / "quarterly.parquet", index=False)
    valid = q.dropna(subset=["score"])
    print(
        len(q), len(valid), valid.symbol.nunique(), valid.filed.min(), valid.filed.max()
    )


if __name__ == "__main__":
    run()
