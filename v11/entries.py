"""Check financial and relative strength screens at actual stock entry signals."""

import numpy as np
import pandas as pd

from v8.panel import read
from v8.patient import OUT as HISTORY
from v8.resilient.model import filings
from v11 import OUT
from v11.model import FOCUS, MODELS


def audit():
    panel = read("continuous")
    quality = filings(panel, pd.read_parquet(HISTORY / "quarterly.parquet"))
    names = pd.Index(panel.names)
    rows = []
    for year in (2000, 2015, 2024):
        for model, flags in MODELS.items():
            for scenario in ("2x", "late"):
                t = pd.read_csv(OUT / f"trades-{year}-{model}_{scenario}.csv")
                buys = t[(t.action == "BUY") & (t.reason == "leaders")]
                i = panel.dates.get_indexer(pd.to_datetime(buys.signal))
                j = names.get_indexer(buys.ticker)
                if (i < 0).any() or (j < 0).any():
                    raise ValueError("missing entry inputs")
                q = quality[i, j]
                rs = panel.rs[i, j]
                if flags & FOCUS and ((q < 50).any() or not (rs >= 70).all()):
                    raise ValueError("focus screen violated")
                rows.append(
                    [
                        year,
                        model,
                        scenario,
                        len(i),
                        np.isfinite(q).sum(),
                        (q < 50).sum(),
                        (rs < 70).sum(),
                    ]
                )
    result = pd.DataFrame(
        rows,
        columns=[
            "start",
            "model",
            "scenario",
            "entries",
            "reported",
            "below_quality",
            "below_rs",
        ],
    )
    result.to_csv(OUT / "entries.csv", index=False)
    return result


if __name__ == "__main__":
    audit()
