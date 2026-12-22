"""Opt-in research overlays. Keep the shared engine and observation signature intact."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from v8.adaptive.model import transition
from v8.patient.model import Policy

BONDS, VOL, WINNERS, COST = 1, 2, 4, 8
ALL = 15
# Diagnostic switches split the third intervention without changing the 16 cases.
KEEP_ONLY, TRAIL_ONLY = 16, 32


def volatility(p):
    return pd.Series(p.returns[:, p.spy]).rolling(21).std().to_numpy() * np.sqrt(252)


def adjusted_stages(p, base, sigma):
    result = np.zeros_like(base)
    weeks = p.dates.to_period("W-FRI")
    level = 0
    for i in range(252, len(result)):
        if weeks[i] != weeks[i - 1]:
            target = int(base[i])
            if target:
                target = min(
                    3, max(1, target + int(sigma[i] > 0.30) - int(sigma[i] < 0.15))
                )
            elif sigma[i] > 0.35 and p.c[i, p.spy] < p.ma[i, p.spy]:
                target = 1
            level += int(level < target) - int(level > target)
        result[i] = level
    return result


class Patient70(Policy):
    def __init__(self, flags):
        super().__init__(0.7)
        self.flags = flags

    def keep(self, p, i, j, h):
        return (
            bool(self.flags & (WINNERS | KEEP_ONLY))
            and j != p.spy
            and p.valid[i, j]
            and h["mark"] >= 1.15 * h["entry"]
            and p.rs[i, j] >= 60
            and h["mark"] > p.ma50[i, j] > p.ma[i, j]
        )


def guard_winners(p, i, state):
    orders = state["queue"][-1]
    for j, h in state["held"].items():
        if j == p.spy or h["missing"] or not np.isfinite(p.vol[i, j]):
            continue
        if h["peak"] >= 1.20 * h["entry"]:
            h["stop"] = max(
                h["stop"],
                1.02 * h["entry"],
                h["peak"] * (1 - float(np.clip(6 * p.vol[i, j], 0.12, 0.24))),
            )
            h["locked"] = True
        if not h.get("locked") or h["mark"] > h["stop"]:
            continue
        if any(j in batch for batch in state["queue"][:-1]):
            continue
        if j in orders and orders[j][0] <= -h["qty"] + 1e-10:
            continue
        orders[j] = (-h["qty"], "winner trail", 0.0)


def suppress(p, i, state, cost, sigma):
    order = state["queue"][-1].get(p.spy)
    if (
        not order
        or order[1] not in ("core", "invest excess cash")
        or not np.isfinite(sigma)
    ):
        return False
    qty, reason, _ = order
    h = state["held"].get(p.spy)
    if (reason == "core" and not h) or (h and h["qty"] + qty <= 1e-10):
        return False
    floor = float(np.clip(0.003 * cost / (0.5 * max(0.001, sigma)), 0.02, 0.08))
    if abs(qty) * p.c[i, p.spy] < floor * state["equity"]:
        del state["queue"][-1][p.spy]
        return True
    return False


@dataclass
class Reserve:
    symbol: str
    qty: float = 0.0
    mark: float = 0.0
    entered: bool = False
    opened: str = ""
    basis: float = 0.0

    @property
    def value(self):
        return self.mark * self.qty

    def fill(self, state, r, price, day, order):
        # The shared engine sees the entire cash-equivalent balance, marked
        # to today's close. Only a queued sale can release ETF principal.
        if self.qty:
            if not np.isfinite(price) or price <= 0:
                raise ValueError("unpriced Treasury position")
            state["cash"] += self.qty * (price - self.mark)
            self.mark = price
        if not order:
            return []
        if not np.isfinite(price) or price <= 0:
            raise ValueError("invalid Treasury fill")
        buy = order > 0
        fill = price * (1 + (0.0005 if buy else -0.0005) * r.cost)
        if buy:
            if self.qty:
                raise ValueError("duplicate reserve investment")
            qty = min(order, state["cash"] / (fill * (1 + 0.001 * r.cost)))
        else:
            qty = self.qty
        if qty <= 0:
            return []
        fee = qty * fill * 0.001 * r.cost
        slip = qty * abs(fill - price)
        state["cash"] -= fee + slip
        pnl = 0.0
        if buy:
            self.qty = qty
            self.mark = price
            self.basis = qty * fill + fee
            self.opened = day
        else:
            pnl = qty * fill - fee - self.basis
            self.qty = 0.0
        return [
            {
                "date": day,
                "ticker": self.symbol,
                "action": "BUY" if buy else "SELL",
                "qty": qty,
                "fill": fill,
                "fee": fee,
                "slippage": slip,
                "pnl": pnl,
                "reason": "reserve purchase" if buy else "reserve redemption",
                "closed": not buy,
                "total_pnl": None if buy else pnl,
                "opened": self.opened,
                "group": "Treasury",
            }
        ]

    def plan(self, state, r, price, stage, prev, future):
        if not stage:
            self.entered = False
        buying = any(q > 0 for batch in state["queue"] for q, _, _ in batch.values())
        if self.qty or any(x > 0 for x in future):
            if (stage < prev or not stage or buying) and not any(x < 0 for x in future):
                return -1.0
            return 0.0
        if (
            not stage
            or self.entered
            or buying
            or state["pause"]
            or state["emergency"]
            or not np.isfinite(price)
            or price <= 0
        ):
            return 0.0
        room = state["cash"] - 0.05 * state["equity"]
        if room < 0.10 * state["equity"]:
            return 0.0
        self.entered = True
        return room / (price * (1 + 0.0005 * r.cost) * (1 + 0.001 * r.cost))


def advance(p, i, state, r, ledger, flags, stage, sigma):
    previous = state.get("level", 0)
    trades = transition(p, i, state, r, ledger, stage)
    if flags & (WINNERS | TRAIL_ONLY):
        guard_winners(p, i, state)
    if (
        flags & COST
        and not previous
        and not stage
        and not state.get("restore")
        and suppress(p, i, state, r.cost, sigma)
    ):
        state["skipped"] = state.get("skipped", 0) + 1
    return trades
