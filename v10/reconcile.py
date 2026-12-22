"""Replay only paths with newly identified corporate actions, preserving initial inputs."""

import sys
from hashlib import sha256
from pathlib import Path

import pandas as pd

from v8 import ROOT
from v10 import OUT, replay
from v10.early import early

SEC = "https://www.sec.gov/Archives/edgar/data/"


def additions():
    # Date of last quote, final mark, valuation date, cash equivalent, method, source
    terms = {
        "APCC-200702": (
            "2007-02-14",
            30.98,
            "2007-02-14",
            31,
            "cash",
            "835910/000119312507031531/dex991.htm",
        ),
        "NVLS-201206": (
            "2012-06-04",
            40.39,
            "2012-06-04",
            40.48875,
            "filing_price",
            "707549/000119312512258810/d358975dex991.htm",
        ),
        # Mean consideration across shareholders, not a specific election.
        "PWJ-200011": (
            "2000-11-03",
            70,
            "2000-11-03",
            (6000 + 40.6 * 252.5 / 1.762) / 163.8,
            "estimate",
            "1127918/000095012300010943/y42832ex99-1.txt",
        ),
        "COV-201501": (
            "2015-01-26",
            106.71,
            "2015-01-27",
            35.19 + 0.956 * 75.26,
            "mixed",
            "1613103/000119312515021837/d859367dex991.htm",
        ),
    }
    bdx = pd.read_parquet(
        ROOT / "prices.parquet", filters=[("ticker", "==", "BDX")]
    ).set_index("date")
    day = pd.Timestamp("2017-12-29")
    splits = bdx.loc[bdx.index > day, "stock_splits"]
    quote = bdx.at[day, "close"] * splits[splits > 0].prod()
    terms["BCR-201712"] = (
        "2017-12-28",
        331.24,
        day,
        222.93 + 0.5077 * quote,
        "mixed",
        "9892/000119312517383532/d489045dex991.htm",
    )
    return {
        k: {
            "last_date": pd.Timestamp(date),
            "last": mark,
            "mark_date": pd.Timestamp(valuation),
            "value": price,
            "method": method,
            "usable": True,
            "source": SEC + source,
        }
        for k, (date, mark, valuation, price, method, source) in terms.items()
    }


def patch(year, terms):
    if (OUT / "inputs.txt").read_text(encoding="utf8") != replay.snapshot():
        raise ValueError("original run inputs changed")
    old = pd.read_csv(OUT / f"actions-{year}.csv")
    missing = old[old.method == "fallback"]
    if missing.empty:
        return
    if not set(missing.ticker) <= terms.keys():
        raise ValueError(sorted(set(missing.ticker) - terms.keys()))
    folder = OUT / f"corrections-{year}"
    folder.mkdir(exist_ok=True)
    tag = next(t for t, starts in replay.PANES.items() if year in starts)
    models = replay.MODELS
    keys = [
        k
        for k in models
        if any(k + "_" + s in set(missing.model) for s in replay.SCENARIOS)
    ]
    try:
        replay.OUT = folder
        replay.MODELS = {k: models[k] for k in keys}
        replay.run(tag, [year], terms)
    finally:
        replay.OUT = OUT
        replay.MODELS = models
    events = pd.read_csv(folder / f"actions-{year}.csv")
    if (events.method == "fallback").any():
        raise ValueError(events.loc[events.method == "fallback", "ticker"].unique())
    names = [k + "_" + s for k in keys for s in replay.SCENARIOS]
    for prefix in ("metrics", "equity"):
        name = f"{prefix}-{year}.csv"
        original = pd.read_csv(OUT / name, index_col=0, float_precision="round_trip")
        revised = pd.read_csv(folder / name, index_col=0, float_precision="round_trip")
        if prefix == "metrics":
            original.loc[names] = revised.loc[names]
        else:
            original[names] = revised[names]
        original.to_csv(OUT / name)
    for name in names:
        for f in [f"daily-{year}-{name}.parquet", f"trades-{year}-{name}.csv"]:
            (OUT / f).write_bytes((folder / f).read_bytes())
    missing.to_csv(folder / "replaced.csv", index=False)
    pd.concat([old[~old.model.isin(names)], events]).to_csv(
        OUT / f"actions-{year}.csv", index=False
    )
    (folder / "digest.txt").write_text(sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == "__main__":
    terms = replay.settlements() | additions() | early()
    for y in sys.argv[1:] or [y for starts in replay.PANES.values() for y in starts]:
        patch(int(y) if y != "dec" else y, terms)
