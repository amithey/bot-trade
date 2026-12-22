"""Compare new stock entries on identical decision dates and quantify rank coverage."""

import pandas as pd

from v102 import OUT
from v102.model import MODELS, RANK


def entries(t):
    buys = t[(t.action == "BUY") & (t.ticker != "SPY") & (t.reason == "leaders")]
    return set(zip(buys.signal, buys.ticker))


def report_coverage():
    by_flags = {v: k for k, v in MODELS.items()}
    rows = []
    covered = []
    for y in (2000, 2015, 2024):
        d = pd.read_parquet(OUT / f"daily-{y}-base_2x.parquet")
        for year, part in d.groupby(d.index.year):
            covered.append(
                [
                    y,
                    year,
                    part.covered.sum(),
                    part.valid.sum(),
                    100 * part.covered.sum() / max(1, part.valid.sum()),
                ]
            )
        for scenario in ("2x", "late"):
            for model, flags in MODELS.items():
                if flags & RANK:
                    continue
                other = by_flags[flags | RANK]
                left, right = (
                    entries(pd.read_csv(OUT / f"trades-{y}-{k}_{scenario}.csv"))
                    for k in (model, other)
                )
                rows.append(
                    [
                        y,
                        scenario,
                        model,
                        other,
                        len(left),
                        len(right),
                        len(left & right),
                        len(left - right),
                        len(right - left),
                    ]
                )
    pd.DataFrame(
        rows,
        columns=[
            "start",
            "scenario",
            "off",
            "on",
            "old_entries",
            "new_entries",
            "shared",
            "only_old",
            "only_new",
        ],
    ).to_csv(OUT / "entries.csv", index=False)
    pd.DataFrame(
        covered, columns=["start", "year", "covered", "valid", "coverage_pct"]
    ).to_csv(OUT / "coverage.csv", index=False)


if __name__ == "__main__":
    report_coverage()
