"""Offline cash equivalents on the fifth missing close, never decision inputs."""

from pathlib import Path

import numpy as np
import pandas as pd

from v8 import ROOT
from v8.extension import OUT


def reconcile():
    terms = pd.read_csv(Path(__file__).with_name("terms.csv"), dtype={"mark_date": str})
    if (
        terms.ticker.duplicated().any()
        or not terms.source.str.startswith("https://").all()
    ):
        raise ValueError("missing source or duplicate action")
    prices = pd.read_parquet(
        ROOT / "prices.parquet",
        columns=["date", "ticker", "close", "adj_close", "source", "stock_splits"],
        filters=[("ticker", "in", sorted(set(terms.ticker) | set(terms.buyer)))],
    )
    frames = {
        t: g.set_index("date").sort_index()
        for t, g in prices[prices.source != "carried-patch"].groupby("ticker")
    }
    rows = []
    for x in terms.itertuples(index=False):
        day = pd.Timestamp(x.mark_date)
        s = frames[x.ticker]
        last = s.iloc[-1]
        buyer = frames.get(x.buyer)
        quote = 0.0
        if x.ratio:
            quote = np.nan
            if x.method == "filing_price":
                quote = 41.34
            elif x.method == "external_mark":
                quote = {"AZN": 115.54 / 2, "AEG": 35.9375 * 2 * 1.04, "BTI": 69.25}[
                    x.buyer
                ]
            elif buyer is not None and day in buyer.index:
                row = buyer.loc[day]
                quote = row.close
                # Undo split units of the vendor's historical close, never adj_close.
                if row.source == "yahoo" or (
                    x.buyer in ("MSI", "JCI") and row.source == "crsp-patch"
                ):
                    splits = buyer.loc[buyer.index > day, "stock_splits"]
                    quote *= splits[splits > 0].prod()
        value = x.cash + x.ratio * quote
        usable = bool(
            not x.method.startswith("unresolved")
            and last.name <= day
            and 0.85 <= value / last.close <= 1.15
        )
        rows.append(
            {
                **x._asdict(),
                "mark_date": day,
                "last_date": last.name,
                "last": last.adj_close,
                "buyer_price": quote,
                "value": value * last.adj_close / last.close,
                "usable": usable,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "reconciliation.csv", index=False)
    return df.set_index("ticker").to_dict("index")


class Ledger:
    def __init__(self, terms, haircut=0):
        self.terms = terms
        self.haircut = haircut
        self.rows = []

    def __call__(self, ticker, day, mark, recovery):
        t = self.terms.get(ticker, {})
        valid = (
            t.get("usable", False)
            and t["mark_date"]
            <= pd.Timestamp(day)
            <= t["last_date"] + pd.Timedelta(days=15)
            and np.isclose(mark, t["last"])
        )
        price = t["value"] if valid else mark * recovery
        if valid and t["method"] != "cash":
            price *= 1 - self.haircut
        self.rows.append(
            {
                "ticker": ticker,
                "date": day,
                "mark": mark,
                "price": price,
                "method": t["method"] if valid else "fallback",
                "source": t.get("source", ""),
            }
        )
        return price
