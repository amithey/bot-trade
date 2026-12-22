"""Rerun only 1996–99 with the documented USBC stock consideration."""

from hashlib import sha256
from pathlib import Path

import pandas as pd

from v8 import ROOT
from v9.flexible.replay import ARCHIVE, OUT, additional_terms, run, snapshot

SOURCE = "https://www.companiesmarketcap.com/us-bancorp/sec-reports-10q/0000897101-97-000911/"


def resolve():
    if snapshot() != (OUT / "inputs.txt").read_text(encoding="utf8"):
        raise ValueError("inputs changed")
    terms = (
        pd.read_csv(
            ARCHIVE / "reconciliation.csv", parse_dates=["mark_date", "last_date"]
        )
        .set_index("ticker")
        .to_dict("index")
    )
    terms.update(additional_terms())
    mark = pd.Timestamp("1997-08-04")
    quote = pd.read_parquet(
        ROOT / "prices.parquet",
        filters=[("ticker", "==", "USB-200102"), ("date", "==", mark)],
    ).close.item()
    terms["USBC-199708"] = {
        "last": 65.40625,
        "last_date": pd.Timestamp("1997-08-01"),
        "mark_date": mark,
        "value": quote * 0.755,
        "method": "stock",
        "usable": True,
        "source": SOURCE,
    }
    run("holdout", [1996], terms)
    (OUT / "settlement.sha256").write_text(
        sha256(Path(__file__).read_bytes()).hexdigest(), encoding="utf8"
    )


if __name__ == "__main__":
    resolve()
