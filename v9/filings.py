"""Re-extract annual filings including issuers without comparable sales tags."""

import numpy as np
import pandas as pd

from v8.rotation.quality import FIELDS, extract
from v9 import OUT


def annual(raw):
    d = raw.copy()
    for col in ("start", "end", "filed"):
        d[col] = pd.to_datetime(d[col], errors="coerce")
    d["field"] = d["item"].map(FIELDS)
    d["priority"] = d["item"].map({tag: i for i, tag in enumerate(FIELDS)})
    annual = (d.end - d.start).dt.days.between(345, 380)
    d = d[
        d.form.eq("10-K")
        & (d.filed - d.end).dt.days.between(1, 120)
        & (annual | d.field.eq("assets"))
        & d.field.isin(["cashflow", "income", "assets"])
        & np.isfinite(d.value)
    ].copy()
    d = d.sort_values(["filed", "priority"], kind="stable").drop_duplicates(
        ["symbol", "end", "field"]
    )
    t = d.pivot(
        index=["symbol", "end", "filed", "accn"], columns="field", values="value"
    ).reset_index()
    return t[(t.assets > 0) & t.income.notna() & t.cashflow.notna()].copy()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    a = annual(extract())
    a.to_parquet(OUT / "annual.parquet", index=False)
    print(len(a), a.symbol.nunique(), a.filed.min(), a.filed.max())
