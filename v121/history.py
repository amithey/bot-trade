"""Collect dated IVV holdings from the issuer, independently of all trading runs."""

import json
from hashlib import sha256
from time import sleep

import pandas as pd
import requests

from v8.panel import read
from v121 import OUT

URL = "https://www.ishares.com/varnish-api/blk-one01-product-data/product-data/api/v2/get-product-data?appSubType=ISHARES&appType=PRODUCT_PAGE&component=holdings.all&locale=en_US&portfolioId=239726&targetSite=us-ishares&userType=individual&excludeContent=true&asOfDate={}&includeConfig=true"


def parse(data, requested):
    root = json.loads(data)
    assert root["productId"] == 239726
    points = root["componentsByNameMap"]["holdings"]["containersByNameMap"]["all"][
        "dataPointsByNameMap"
    ]
    day = str(points["asOfDate"]["value"])
    if day != requested:
        raise ValueError("date mismatch " + day)
    frame = pd.DataFrame(
        {
            k: points[k]["value"]
            for k in (
                "ticker",
                "assetClass",
                "unitsHeld",
                "unitPrice",
                "marketWeight",
                "cusip",
            )
        }
    )
    x = frame.loc[frame.assetClass == "Equity"].copy()
    value = x.unitsHeld * x.unitPrice
    if (
        len(x) < 475
        or len(x) > 530
        or value.isna().any()
        or value.sum() <= 0
        or value[value < 0].sum() < -0.001 * value.sum()
    ):
        raise ValueError("bad equity data")
    x["weight"] = value / value.sum()
    if x.weight.max() > 0.15:
        raise ValueError("bad concentration")
    if x.marketWeight.notna().sum() > 475:
        diff = (x.marketWeight / x.marketWeight.sum() - x.weight).abs().max()
        if diff > 0.001:
            raise ValueError("market weight mismatch")
    x["asof"] = day
    return x[["asof", "ticker", "cusip", "weight", "marketWeight"]]


def collect():
    OUT.mkdir(exist_ok=True, parents=True)
    panel = read("continuous")
    dates = panel.dates
    ends = pd.Series(dates, index=dates).groupby(dates.to_period("M")).last()
    entries = []
    files = []
    for month, day in ends.items():
        if (
            (
                month.month not in (2, 5, 8, 11)
                and str(month) not in ("2016-12", "2017-01", "2017-03", "2017-04")
            )
            or day < pd.Timestamp("2006-11-01")
            or day > pd.Timestamp("2026-08-31")
        ):
            continue
        key = day.strftime("%Y%m%d")
        path = OUT / (key + ".json")
        try:
            if not path.exists():
                sleep(0.4)
                r = requests.get(
                    URL.format(key),
                    headers={
                        "Accept": "application/json",
                        "x-application-id": "pp-ui-csr",
                    },
                    timeout=12,
                )
                r.raise_for_status()
                data = r.content
            else:
                data = path.read_bytes()
            x = parse(data, key)
            if not path.exists():
                path.write_bytes(data)
            files.append(x)
            status = sha256(data).hexdigest()
        except (ValueError, KeyError, TypeError, requests.RequestException) as err:
            status = str(err)[:65]
        print(key, len(files), status[:35], flush=True)
        entries.append([key, status, URL.format(key)])
    pd.DataFrame(entries, columns=["asof", "status", "source"]).to_csv(
        OUT / "sources.csv", index=False
    )
    pd.concat([f.astype({"marketWeight": float}) for f in files]).to_csv(
        OUT / "weights.csv", index=False
    )


if __name__ == "__main__":
    collect()
