"""V9.1 offline decision rules. All features use signal-close information."""

import numpy as np
import pandas as pd

from v8.adaptive.model import transition
from v8.engine import PROFILES
from v8.extension.rank import dated, pct
from v8.panel import SECTORS
from v9.model import Selective, bins, refill

PEERS, FLEX, BULL = 1, 2, 4
DENIED, QUALIFIED, UNKNOWN, MARGINAL = 0, 1, 2, 3


def relative(values, valid, groups):
    """Mean of cross-market and within-peer percentiles, minimum 10 peers."""
    ok = valid & np.isfinite(values) & (groups > 0)
    out = np.full(values.shape, np.nan, dtype="float32")
    market = pct(values, valid & np.isfinite(values))
    for g in np.unique(groups):
        if g == 0:
            continue
        members = ok & (groups == g)
        rows, cols = np.where(members & (members.sum(axis=1) >= 10)[:, None])
        if not len(rows):
            continue
        ranks = pd.Series(values[rows, cols]).groupby(rows).rank(pct=True)
        out[rows, cols] = (market[rows, cols] + 100 * ranks.to_numpy()) / 2
    return out


def peer_score(p, base, q):
    covered = np.zeros_like(p.valid)
    result = base.copy()
    if not set(SECTORS).issubset(p.labels):
        return result, covered
    data = q.rename(columns={"filed": "date"}).copy()
    for field in ("income", "cashflow"):
        data[field + "_margin"] = data[field] / data.sales
    for field in (
        "rs",
        "sales_growth",
        "income_growth",
        "income_margin",
        "cashflow_margin",
    ):
        raw = (
            p.rs
            if field == "rs"
            else dated(
                p,
                data[["symbol", "date", field]].rename(columns={field: "score"}),
                95,
                1,
            )
        )
        factor = relative(raw, p.valid, p.groups)
        seen = np.isfinite(factor)
        if field != "rs":
            covered |= seen
        result += (0.08 if field == "rs" else 0.03) * np.where(seen, factor - base, 0.0)
    return result, covered


def classify(edge, strength, trend, cost):
    missing = ~np.isfinite(edge)
    return np.select(
        [
            ~missing & (edge > 0.003 * cost + 0.0025),
            missing & trend & (strength >= 80),
            ~missing & (edge >= 0) & trend & (strength >= 90),
        ],
        [QUALIFIED, UNKNOWN, MARGINAL],
        default=DENIED,
    ).astype("uint8")


class Flexible(Selective):
    def __init__(self, state):
        super().__init__(0.7)
        self.state = state
        self.reasons = None

    def allocate(self, targets, spy, protected, satellite, i):
        for j, (weight, reason) in list(targets.items()):
            if j != spy and j not in self.state["held"] and self.reasons[j] == UNKNOWN:
                targets[j] = (weight * 0.5, reason)
        super().allocate(targets, spy, protected, satellite, i)


def reserve(p, i, state, r, rank, signals):
    # Remove only discretionary sweep orders while sizing stock entries.
    queue = state["queue"]
    orders = queue[-1]
    sweep = orders.get(p.spy)
    if sweep and sweep[1] == "invest excess cash":
        del orders[p.spy]
    pending = {j for batch in queue for j in batch}
    held = state["held"]
    equity = state["equity"]
    risk, cap, sector, slots = PROFILES[r.profile]
    order_value = {
        j: qty * float(p.c[i, j]) / equity
        for batch in queue
        for j, (qty, _, _) in batch.items()
        if qty > 0
    }
    room = (state["cash"] / equity - 0.02) / (
        (1 + 0.001 * r.cost) * (1 + 0.0005 * r.cost)
    ) - sum(order_value.values())
    weights = {j: h["qty"] * h["mark"] / equity for j, h in held.items() if j != p.spy}
    for j, w in order_value.items():
        if j != p.spy:
            weights[j] = weights.get(j, 0) + w
    allowed = (
        p.valid[i]
        & (rank >= 75)
        & (p.rs[i] >= 85)
        & (p.c[i] > p.ma50[i])
        & (p.ma50[i] > p.ma[i])
        & (p.mom[i] > 0)
        & np.isin(p.setup[i], [1, 2])
    )
    leaders = p.sector_leaders[i]
    if leaders.any():
        allowed &= leaders[p.groups[i]]
    added = 0
    for raw in np.argsort(-np.where(allowed, rank, -np.inf), kind="stable"):
        j = int(raw)
        if not allowed[j] or added >= 2 or len(weights) >= slots or room < 0.0025:
            break
        if j in weights or j == p.spy or j in pending or j in state["cool"]:
            continue
        if signals is not None and signals[j] == DENIED:
            continue
        if weights:
            other = list(weights)
            x = p.returns[i - 62 : i + 1, j]
            y = p.returns[i - 62 : i + 1, other]
            corr = (x - x.mean()) @ y / (63 * p.vol[i, j] * p.vol[i, other])
            if not np.isfinite(corr).all() or np.any(corr > 0.85):
                continue
        group = sum(w for k, w in weights.items() if p.groups[i, k] == p.groups[i, j])
        distance = float(np.clip(4 * p.vol[i, j], 0.05, 0.18))
        size = min(
            0.02,
            room,
            0.294 - sum(weights.values()),
            risk / distance,
            cap,
            sector - group,
        )
        if signals is not None and signals[j] == UNKNOWN:
            size *= 0.5
        if size >= 0.0025:
            orders[j] = (size * equity / float(p.c[i, j]), "bull entry", distance)
            room -= size
            weights[j] = size
            added += 1


def advance(p, i, state, r, ledger, stage, flags, rank, forecast, rising):
    previous = state.get("level", 0)
    signals = None
    day = p.dates[i]
    first = not state["day"] or state["day"][:7] != str(day.date())[:7]
    reviews = len(p.patient_policy.reviews)
    if flags & FLEX:
        edge = forecast[day.year][bins(rank[i])]
        trend = (p.c[i] > p.ma50[i]) & (p.ma50[i] > p.ma[i])
        signals = classify(edge, p.rs[i], trend, r.cost)
        p.patient_policy.reasons = signals
        ok = signals > 0
        for j in state["held"]:
            if edge[j] > 0.0015 * r.cost:
                ok[j] = True
        p.extension_score[i] = np.where(ok, rank[i], -np.inf)
    fills = transition(p, i, state, r, ledger, stage)
    orders = state["queue"][-1]
    if signals is not None:
        for j, (qty, _, _) in list(orders.items()):
            if j != p.spy and qty > 0 and signals[j] == DENIED:
                del orders[j]
    if (
        flags & BULL
        and rising[i]
        and not stage
        and not previous
        and not state["pause"]
        and not state["emergency"]
        and not state.get("restore")
        and p.spy not in state["cool"]
    ):
        if first and day.month % 3 != 1 and len(p.patient_policy.reviews) == reviews:
            reserve(p, i, state, r, rank[i], signals)
        refill(p, i, state, r.cost)
    if signals is not None:
        for j, (qty, _, _) in orders.items():
            if j != p.spy and qty > 0:
                state.setdefault("approvals", {})[(str(day.date()), p.names[j])] = int(
                    signals[j]
                )
    return fills
