"""Estimated cash equivalents from contemporaneous merger terms and local quotes."""

import pandas as pd

from v8 import ROOT


def early():
    rows = [
        (
            "NCR-199109",
            "1991-09-19",
            108,
            "1991-09-20",
            "T-200511",
            2.839,
            "https://www.upi.com/Archives/1991/09/06/ATT-NCR-set-share-exchange-ratio/2826684129600/",
        ),
        (
            "GQ-199404",
            "1994-04-15",
            61.875,
            "1994-04-18",
            "cash",
            62,
            "https://investor.northropgrumman.com/static-files/33224c0e-0893-48a2-9a70-4abe18742ac9#page=5",
        ),
        (
            "MAI-199506",
            "1995-06-30",
            11.75,
            "1995-07-03",
            "AMP-199904",
            0.28,
            "https://www.latimes.com/archives/la-xpm-1995-03-13-fi-42309-story.html",
        ),
        (
            "BOAT-199701",
            "1997-01-07",
            64.25,
            "1997-01-08",
            "BAC",
            0.6525,
            "https://investor.bankofamerica.com/regulatory-and-other-filings/select-sec-filings/content/0000898822-96-000362/0000898822-96-000362.pdf",
        ),
        (
            "TDM-199708",
            "1997-08-29",
            34.25,
            "1997-09-02",
            "CPQ-200205",
            0.525,
            "https://www.hpalumni.org/StockDecoder-TDM",
        ),
        (
            "BNL-199806",
            "1998-06-30",
            153.1875,
            "1998-07-01",
            "HI-200303",
            3.0666,
            "https://www.sec.gov/Archives/edgar/data/48681/000095013101500247/d10k.txt",
        ),
        (
            "ATI-199906",
            "1999-06-29",
            107.65625,
            "1999-06-30",
            "mixed",
            9 + 0.5 * 199.125,
            "https://find-and-update.company-information.service.gov.uk/company/01833679/filing-history/OTcxNjk0NTZhZGlxemtjeA/document?download=0&format=pdf#page=3",
        ),
        (
            "DGN-199910",
            "1999-10-12",
            22.25,
            "1999-10-13",
            "EMC-201609",
            0.3125,
            "https://www.dell.com/en-us/dt/corporate/newsroom/announcements/1999/10/19991012-55.htm",
        ),
    ]
    prices = pd.read_parquet(
        ROOT / "prices.parquet",
        filters=[("ticker", "in", [r[4] for r in rows])],
        columns=["date", "ticker", "close", "stock_splits", "source"],
    )
    terms = {}
    for ticker, day, last, mark, buyer, ratio, source in rows:
        date = pd.Timestamp(mark)
        amount = ratio
        method = buyer
        if buyer not in ("cash", "mixed"):
            method = "stock"
            quotes = prices[prices.ticker == buyer].set_index("date")
            amount *= quotes.at[date, "close"]
            if quotes.at[date, "source"] == "yahoo":
                factors = quotes.loc[quotes.index > date, "stock_splits"]
                amount *= factors[factors > 0].prod()
        if not 0.85 < amount / last < 1.15:
            raise ValueError(ticker)
        terms[ticker] = {
            "last_date": pd.Timestamp(day),
            "last": last,
            "mark_date": date,
            "value": amount,
            "method": method,
            "source": source,
            "usable": True,
        }
    return terms
