"""Reprice the Covidien acquisition in the affected fresh 2015 portfolio."""

from hashlib import sha256
from pathlib import Path

import pandas as pd

from v9.leaders import OUT
from v9.leaders.replay import run, settlements, snapshot


def resolve():
    if snapshot() != (OUT / "inputs.txt").read_text(encoding="utf8"):
        raise ValueError("inputs changed")
    terms = settlements()
    # https://www.sec.gov/Archives/edgar/data/1385187/000122520815002208/xslF345X03/doc4.xml
    # First post-close trading session, $75.26 per MDT share, also in prices.parquet.
    terms["COV-201501"] = {
        "last": 106.71,
        "last_date": pd.Timestamp("2015-01-26"),
        "mark_date": pd.Timestamp("2015-01-27"),
        "value": 35.19 + 0.956 * 75.26,
        "method": "mixed",
        "usable": True,
        "source": "https://www.sec.gov/Archives/edgar/data/1613103/000119312515021837/d859367dex991.htm",
    }
    run(
        "continuous",
        [2015],
        terms,
        pd.read_parquet(OUT / "ytd.parquet"),
        pd.read_parquet(OUT / "annual.parquet"),
    )
    (OUT / "settlement.sha256").write_text(
        sha256(Path(__file__).read_bytes()).hexdigest(), encoding="ascii"
    )


if __name__ == "__main__":
    resolve()
