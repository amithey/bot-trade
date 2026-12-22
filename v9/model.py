"""Three independent V9 switches on the unchanged 70/30 policy."""

import numpy as np
import pandas as pd

from v8.adaptive.features import margins
from v8.adaptive.model import transition
from v8.extension.rank import dated
from v8.leadership.model import business, changes
from v8.patient.model import Policy
from v8.resilient.model import selection

REPORTS, SELECT, EXPOSURE = 1, 2, 4


def expanded(p, reports, annual):
    base, _, seen = selection(p, reports)
    deep = business(p, changes(reports))
    recent = dated(p, margins(reports), 95, 1)
    a = annual.rename(columns={"filed": "date"}).copy()
    a["score"] = (
        sum((50 + 250 * a[k] / a.assets).clip(0, 100) for k in ("income", "cashflow"))
        / 2
    )
    year = dated(p, a, 252, 1)
    source = np.select(
        [np.isfinite(deep), np.isfinite(recent), np.isfinite(year)],
        [1, 2, 3],
        default=0,
    ).astype("uint8")
    extra = np.where(source == 1, deep, np.where(source == 2, recent, year))
    rank = np.where(
        source == 0, base, base + np.where(source == 1, 0.2, 0.1) * (extra - base)
    )
    return base, rank, seen, source


def bins(score):
    return np.clip(np.floor(np.nan_to_num(score, nan=0) / 5), 0, 19).astype(int)


def estimate(p, rank):
    # Each sample uses the next close and 63 further sessions. Require the
    # entire label to mature before January's model can use it.
    dates = p.dates
    samples = []
    for i in range(252, len(dates) - 64):
        if dates[i].month == dates[i - 1].month:
            continue
        good = (
            p.valid[i]
            & np.isfinite(rank[i])
            & (p.c[i] > p.ma[i])
            & (p.mom[i] > 0)
            & np.isfinite(p.c[i + 1])
        )
        if not good.any():
            continue
        path = p.c[i + 1 : i + 65, good]
        last = path[-1].copy()
        missing = ~np.isfinite(last)
        if missing.any():
            tracks = path[::-1, missing]
            last[missing] = (
                0.9
                * tracks[
                    np.argmax(np.isfinite(tracks), axis=0), np.arange(missing.sum())
                ]
            )
        diff = (last / path[0] - p.c[i + 64, p.spy] / p.c[i + 1, p.spy]).clip(
            -0.30, 0.30
        )
        b = bins(rank[i, good])
        n = np.bincount(b, minlength=20)
        means = np.bincount(b, weights=diff, minlength=20) / np.maximum(n, 1)
        samples.append((dates[i], dates[i + 64], np.where(n >= 10, means, np.nan)))
    result = {}
    audit = []
    for year in dates.year.unique():
        eligible = [a for a in samples if a[0].year >= year - 5 and a[1].year < year]
        data = np.array([a[2] for a in eligible]).reshape(-1, 20)
        counts = np.isfinite(data).sum(axis=0)
        edge = 0.5 * np.nansum(data, axis=0) / np.maximum(counts, 1)
        edge[counts < 24] = np.nan
        result[year] = edge
        for k in range(20):
            audit.append(
                (year, k * 5, counts[k], edge[k], eligible[-1][1] if eligible else None)
            )
    return result, pd.DataFrame(
        audit,
        columns=["year", "min_score", "months", "expected_excess", "latest_label"],
    )


def bull(p):
    j = p.spy
    trend = (
        (p.c[:, j] > p.ma50[:, j]) & (p.ma50[:, j] > p.ma[:, j]) & (p.breadth >= 0.55)
    )
    trend[:21] = False
    trend[21:] &= p.ma[21:, j] > p.ma[:-21, j]
    return trend


class Selective(Policy):
    def allocate(self, targets, spy, protected, satellite, i):
        super().allocate(targets, spy, protected, satellite, i)
        used = sum(w for j, (w, _) in targets.items() if j != spy)
        targets[spy] = (targets[spy][0] + max(0.0, satellite - used), "core")


def qualify(rank, forecasts, year, cost, held):
    edge = forecasts[year][bins(rank)]
    enter = edge > (0.003 * cost + 0.0025)
    retain = enter.copy()
    for j in held:
        retain[j] = edge[j] > 0.0015 * cost
    return np.where(retain, rank, -np.inf), enter


def refill(p, i, state, cost):
    if (
        state["pause"]
        or state["emergency"]
        or state.get("restore")
        or p.spy in state["cool"]
    ):
        return
    q = state["queue"]
    if any(p.spy in b for b in q[:-1]):
        return
    order = q[-1].get(p.spy)
    if order and order[1] not in ("core", "invest excess cash"):
        return
    price = float(p.c[i, p.spy])
    equity = state["equity"]
    friction = (1 + 0.001 * cost) * (1 + 0.0005 * cost)
    buys = sum(
        qty * float(p.c[i, j])
        for b in q
        for j, (qty, _, _) in b.items()
        if j != p.spy and qty > 0
    )
    room = (state["cash"] - 0.02 * equity) / friction - buys
    # A reduction can still be necessary to pay for new stock orders.
    if order and order[0] < 0:
        needed = min(0.0, room) / (price * (1 - 0.001 * cost) * (1 - 0.0005 * cost))
        if needed > order[0]:
            if needed < -1e-9:
                q[-1][p.spy] = (needed, "core", order[2])
            else:
                del q[-1][p.spy]
    if room >= 0.005 * equity and (not order or room > order[0] * price):
        q[-1][p.spy] = (room / price, "bull refill", 0.05)


def advance(p, i, state, r, ledger, stage, flags, rank, forecast, rising):
    prev = state.get("level", 0)
    if flags & SELECT:
        # Classify holdings at the start of the session. Pending orders still
        # fill under the original signal. Only new decisions read this row.
        scores, enter = qualify(
            rank[i], forecast, p.dates[i].year, r.cost, state["held"]
        )
        p.extension_score[i] = scores
    trades = transition(p, i, state, r, ledger, stage)
    if flags & SELECT:
        orders = state["queue"][-1]
        for j, (qty, _, _) in list(orders.items()):
            if j != p.spy and qty > 0 and not enter[j]:
                del orders[j]
                state["blocked_adds"] = state.get("blocked_adds", 0) + 1
    if flags & EXPOSURE and rising[i] and not prev and not stage:
        refill(p, i, state, r.cost)
    return trades
