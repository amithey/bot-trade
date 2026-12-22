"""Selection and monthly risk rules isolated from the V8.4 observation run."""

import numpy as np
import pandas as pd

from v8.dynamic.model import FULL, advance
from v8.engine import scores
from v8.extension.rank import dated
from v8.extension.replay import PLAIN


def filings(p, reports):
    d = reports.dropna(subset=["score", "income", "cashflow"]).copy()
    profitable = (d.income > 0).astype(float) + (d.cashflow > 0).astype(float)
    d["score"] = 0.6 * d.score + 20 * profitable
    return dated(p, d.rename(columns={"filed": "date"}), 95, 1)


def selection(p, reports):
    # A trailing year excluding the last 21 sessions. Each return belongs
    # to one block only, and all eleven blocks must be observed.
    c = pd.DataFrame(p.c)
    downside = (
        pd.DataFrame(p.returns).clip(upper=0).pow(2).rolling(231).mean().shift(21)
    )
    momentum = (c.shift(21) / c.shift(252) - 1) / np.sqrt(downside.clip(lower=1e-8))
    blocks = c / c.shift(21)
    excess = blocks.sub(blocks[p.spy], axis=0)
    wins = (excess > 0).astype(float).where(excess.notna())
    consistency = sum(wins.shift(21 * k) for k in range(1, 12))
    good = (
        p.valid & np.isfinite(momentum.to_numpy()) & np.isfinite(consistency.to_numpy())
    )

    def rank(frame):
        return frame.where(good).rank(axis=1, pct=True).to_numpy() * 100

    base = np.array([scores(p, i, PLAIN) for i in range(len(c))])
    technical = (0.40 * base + 0.25 * rank(momentum) + 0.20 * rank(consistency)) / 0.85
    technical = np.where(good, technical, base)
    quality = filings(p, reports)
    combined = np.where(
        np.isfinite(quality), 0.85 * technical + 0.15 * quality, technical
    )
    return combined, technical, np.isfinite(quality)


def regimes(p, simple=False):
    # Sample on the first close, never infer a month end from tomorrow.
    flags = np.zeros(len(p.dates), dtype=bool)
    on = False
    for i in range(200, len(flags)):
        if p.dates[i].month != p.dates[i - 1].month:
            price = p.c[i, p.spy]
            avg = p.ma[i, p.spy]
            earlier = p.c[i - 126, p.spy]
            if simple:
                on = price < avg
            elif price < avg < p.ma[i - 21, p.spy] and price < earlier:
                on = True
            elif price > avg or (price > earlier and p.breadth[i] >= 0.5):
                on = False
        flags[i] = on
    return flags


def persistent(p):
    """Exploratory only, specified after observing the 2020 recovery lag."""
    flags = np.zeros(len(p.dates), dtype=bool)
    on = False
    above = 0
    for i in range(252, len(flags)):
        price = p.c[i, p.spy]
        fast = p.ma50[i, p.spy]
        slow = p.ma[i, p.spy]
        above = above + 1 if price > fast else 0
        if price > slow or (above >= 5 and p.breadth[i] >= 0.5):
            on = False
        elif p.dates[i].month != p.dates[i - 1].month and (
            price < fast < slow < p.ma[i - 21, p.spy]
            and price < min(p.c[i - 126, p.spy], p.c[i - 252, p.spy])
        ):
            on = True
        flags[i] = on
    return flags


def protect(p, i, state, target):
    orders = state["queue"][-1]
    for j in list(orders):
        if orders[j][0] > 0:
            del orders[j]
    # Replace routine core rebalance. Exits take priority over the risk limit.
    if orders.get(p.spy, (None, None))[1] == "core":
        del orders[p.spy]
    pending = {j for batch in state["queue"] for j in batch}
    equity = state["equity"]
    held = state["held"]
    used = sum(h["qty"] * h["mark"] for h in held.values())
    if used <= (target + 0.02) * equity:
        return
    # Sell the index first. Avoid double-counting pending sales and avoid
    # liquidating stocks solely because a previous core sale is still pending.
    excess = used - target * equity
    for batch in state["queue"]:
        for j, (qty, _, _) in batch.items():
            if j in held and qty < 0:
                excess -= min(-qty, held[j]["qty"]) * held[j]["mark"]
    for j in sorted(held, key=lambda k: (k != p.spy, k)):
        if excess <= 1e-8:
            break
        if j in pending:
            continue
        h = held[j]
        qty = min(h["qty"], excess / h["mark"])
        orders[j] = (-qty, "crisis trim", 0.0)
        excess -= qty * h["mark"]


def restore(p, i, state, r):
    if state["pause"] or state["emergency"] or p.spy in state["cool"]:
        return
    if any(p.spy in batch for batch in state["queue"]):
        return
    pending = sum(
        q * p.c[i, j]
        for batch in state["queue"]
        for j, (q, _, _) in batch.items()
        if q > 0
    )
    cost = (1 + r.cost * 0.0005) * (1 + r.cost * 0.001)
    room = (state["cash"] - 0.02 * state["equity"]) / cost - pending
    if not np.isfinite(room):
        return
    if room > max(1, 0.012 * state["equity"]):
        state["queue"][-1][p.spy] = (room / float(p.c[i, p.spy]), "restore core", 0.05)
    else:
        state["restore"] = False


def transition(p, i, state, r, ledger, defensive, target=0.25):
    trades = advance(p, i, state, r, FULL, ledger)
    if defensive:
        protect(p, i, state, target)
        state["restore"] = True
    elif state.get("restore"):
        restore(p, i, state, r)
    return trades
