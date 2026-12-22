"""Post-trade comparison only. Next-day prices never enter allocation."""

import numpy as np
import pandas as pd

from v8.panel import read
from v122 import OUT
from v122.model import MODELS


def shift_orders(p, orders):
    t = orders.loc[orders.reason != "missing settlement"].copy()
    day = p.dates.get_indexer(t.date)
    col = pd.Index(p.names).get_indexer(t.ticker)
    if min(day.min(), col.min()) < 0:
        raise ValueError("unknown order")
    buy = t.action.eq("BUY")
    sign = np.where(buy, 1, -1)
    t["initial"] = t.qty * t.fill * (1 + 0.002 * sign)
    tomorrow = day + 1
    valid = tomorrow < len(p.dates)
    next_price = np.full(len(t), np.nan)
    next_price[valid] = p.c[tomorrow[valid], col[valid]]
    t["change"] = sign * (
        t.initial - t.qty * next_price * (1 + 0.001 * sign) * (1 + 0.002 * sign)
    )
    t["sleeve"] = np.where(t.ticker == "SPY", "SPY", "stocks")
    return t


def fixed():
    p = read("continuous")
    rows = []
    for year in (2000, 2015):
        for model in MODELS:
            t = pd.read_csv(OUT / f"trades-{year}-{model}_2x.csv", parse_dates=["date"])
            moved = shift_orders(p, t)
            for side, g in moved.groupby("action"):
                for name, part in [("all", g), *g.groupby("sleeve")]:
                    good = part.dropna(subset=["change"])
                    rows.append(
                        [
                            year,
                            model,
                            side,
                            name,
                            len(good),
                            len(part) - len(good),
                            good.change.sum(),
                            10000 * good.change.sum() / good.initial.sum(),
                        ]
                    )
    pd.DataFrame(
        rows,
        columns=[
            "year",
            "model",
            "action",
            "sleeve",
            "priced",
            "unpriced",
            "change_dollars",
            "basis_points_of_traded_value",
        ],
    ).to_csv(OUT / "fixed-orders.csv", index=False)


if __name__ == "__main__":
    fixed()
