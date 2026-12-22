"""Lock the offline inputs and evaluate overlapping and disjoint five-year paths."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd

from v8.leadership import OUT
from v8.leadership.replay import MODELS, snapshot


def evaluate(e):
    # Five full calendar years with actual prior year-end capital. Include
    # the initial session to measure losses immediately after a local peak.
    rows = []
    for start in range(2000, 2022):
        j = max(0, e.index.searchsorted(pd.Timestamp(start, 1, 1)) - 1)
        end = e.index.searchsorted(pd.Timestamp(start + 5, 1, 1))
        path = e.iloc[j:end]
        years = (path.index[-1] - path.index[0]).days / 365.25
        growth = 100 * ((path.iloc[-1] / path.iloc[0]) ** (1 / years) - 1)
        dd = 100 * (path / path.cummax() - 1).min()
        for model in MODELS:
            key = model + "_2x"
            edge = growth[key] - growth.SPY
            rows.append(
                [
                    start,
                    start + 4,
                    start % 5 == 0,
                    model,
                    growth.SPY,
                    growth[key],
                    edge,
                    dd[key],
                    edge >= 1 and dd[key] > -40,
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "start",
            "end",
            "disjoint",
            "model",
            "SPY",
            "cagr",
            "edge",
            "drawdown",
            "passed",
        ],
    )


def lock():
    sources = snapshot()
    if sources != (OUT / "inputs.txt").read_text(encoding="utf8"):
        raise ValueError("unverified strategy")
    rules = {
        "last_observed": "2026-12-17",
        "earliest_signal_close": "2026-12-18",
        "models": list(MODELS),
        "scenario": "2x",
        "capital": 10000,
        "benchmark": "SPY",
        "min_annual_edge_pp": 1,
        "strict_max_drawdown_pct": 40,
        "first_full_evaluation_sessions": 252,
        "source_sha256": sha256(sources.encode()).hexdigest(),
    }
    dest = OUT / "prospective-lock.json"
    if dest.exists():
        if rules != json.loads(dest.read_text()):
            raise ValueError("frozen plan changed")
        return
    with dest.open("x", encoding="utf8") as f:
        json.dump(rules, f, indent=2)


if __name__ == "__main__":
    lock()
    e = pd.read_csv(OUT / "equity-2000.csv", index_col=0, parse_dates=True)
    result = evaluate(e)
    if not np.isfinite(result[["cagr", "edge", "drawdown"]]).all().all():
        raise ValueError("invalid five-year path")
    result.to_csv(OUT / "five-year.csv", index=False)
    for sample in [result, result[result.disjoint]]:
        print(
            sample.groupby("model").agg(
                tests=("edge", "size"),
                wins=("edge", lambda x: sum(x > 0)),
                median=("edge", "median"),
                passes=("passed", "sum"),
            )
        )
