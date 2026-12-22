"""Matched sessions for archived intraday Committee and daily V7 simulations."""

import json

import pandas as pd

from strategy.committee_replay import replay_committee
from v7 import ROOT
from v7.prices import load
from v7.research import BASE, LEADERS, metrics, replay
from v7.signals import build


def compare(end, source):
    intraday = pd.read_csv(source, index_col=0, parse_dates=True)
    times = intraday.index.tz_convert("America/New_York")
    days = times.tz_localize(None).normalize()
    sample = days.unique()
    start = sample[10]
    finish = sample[-2]  # avoid the truncated final session
    tape = intraday.loc[days <= finish]
    result = replay_committee(
        tape, enhanced=True, evaluation_start=days.searchsorted(start), adx_min=25.0
    )
    panel = build({s: f for s, f in load(end).items() if len(f) > 252})
    dates = panel.dates[(panel.dates >= start) & (panel.dates <= finish)]
    spy = pd.Series(panel.Close[:, panel.names.index("SPY")], index=panel.dates).loc[dates]
    report = {
        "start": str(start.date()),
        "end": str(finish.date()),
        "committee_spy": {k: result[k] for k in ("trades", "return_pct", "max_drawdown_pct", "fees")},
        "spy": metrics(spy, spy),
    }
    for label, rules in (("V7 price", BASE), ("leaders", LEADERS)):
        curve, trades, _ = replay(panel, dates, rules)
        report[label] = metrics(curve, spy, trades)
    print(json.dumps(report, indent=2))
    (ROOT / "research" / end / "comparison.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--end", required=True)
    parser.add_argument("--spy", required=True)
    args = parser.parse_args()
    compare(args.end, args.spy)
