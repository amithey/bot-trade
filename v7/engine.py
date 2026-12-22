"""One deterministic long-only book. Signals at close, fills at next session open."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from v7 import SECTOR
from v7.evidence import blend


@dataclass(frozen=True)
class Rules:
    fee: float = 0.001
    slip: float = 0.0005
    risk: float = 0.0075
    weight: float = 0.10
    sector: float = 0.25
    slots: int = 12
    threshold: float = 80.0
    trail: float = 4.0
    regime: bool = True
    mode: str = "full"
    partial: bool = False
    correlation: float = 0.85

    def __post_init__(self):
        if not (
            0 <= self.fee < 0.05
            and 0 <= self.slip < 0.05
            and 0 < self.risk <= 0.01
            and 0 < self.weight <= self.sector <= 1
            and 1 <= self.slots <= 15
            and 0 < self.trail
            and 0 <= self.threshold <= 100
            and 0 < self.correlation <= 1
            and self.mode
            in (
                "full",
                "momentum",
                "rotation",
                "breakout",
                "pullback",
                "quality",
                "earnings",
                "leaders",
                "monthly",
            )
        ):
            raise ValueError("invalid V7 policy")


def book(cash=10000.0):
    if not isfinite(cash) or cash <= 0:
        raise ValueError("invalid funding")
    return {
        "cash": cash,
        "positions": {},
        "equity": cash,
        "peak": cash,
        "anchor": cash,
        "week": cash,
        "streak": 0,
        "pause": 0,
        "retry": {},
        "pending": [],
        "session": None,
        "emergency": False,
    }


def value(state, marks):
    return state["cash"] + sum(pos["qty"] * marks[t] for t, pos in state["positions"].items())


def sell(state, symbol, price, reason, date, rules, fraction=1.0):
    pos = state["positions"][symbol]
    qty = pos["qty"] * fraction
    fill = price * (1 - rules.slip)
    fee = fill * qty * rules.fee
    pnl = (fill * (1 - rules.fee) - pos["entry"] * (1 + rules.fee)) * qty
    state["cash"] += fill * qty - fee
    pos["qty"] -= qty
    pos["profit"] += pnl
    closed = fraction == 1.0
    if closed:
        del state["positions"][symbol]
        state["retry"][symbol] = 10
        state["streak"] = state["streak"] + 1 if pos["profit"] < 0 else 0
        if state["streak"] >= 3:
            state["pause"], state["streak"] = 5, 0
    else:
        pos["trimmed"] = True
    return {
        "date": date,
        "ticker": symbol,
        "action": "SELL",
        "reason": reason,
        "fill": fill,
        "qty": qty,
        "fee": fee,
        "slippage": (price - fill) * qty,
        "pnl": pnl,
        "closed": closed,
        "total_pnl": pos["profit"] if closed else None,
        "opened": pos["opened"],
        "setup": pos["setup"],
        "mfe": pos["high"] / pos["entry"] - 1,
        "mae": pos["low"] / pos["entry"] - 1,
    }


def rank(panel, i, state, rules, evidence=None, fundamentals=None, detailed=True):
    """Latest observation per ticker at decision time, supplied by the caller."""
    positions = state["positions"]
    order, ranking = [], []
    review = rules.mode != "monthly" or i == 0 or panel.dates[i].month != panel.dates[i - 1].month
    defensive = rules.regime and (not panel.bull[i] or panel.stress[i])
    eligible = panel.valid[i].copy()
    if not detailed:
        if not review or state["pause"] or state["emergency"] or len(positions) >= rules.slots:
            return [], []
        eligible &= (panel.Close[i] > panel.ma200[i]) & (panel.momentum[i] > 0)
        if defensive:
            eligible &= panel.groups == "Defensive"
        if fundamentals is None and evidence is None and rules.mode not in ("leaders", "monthly"):
            eligible &= (panel.strength if rules.mode == "momentum" else panel.technical)[
                i
            ] >= rules.threshold - 1e-8
    for j in np.flatnonzero(eligible):
        t = panel.names[j]
        row = (evidence or {}).get(t, {})
        fin = row.get("fundamental") if fundamentals is None else fundamentals[i, j]
        if fin is not None and not isfinite(fin):
            fin = None
        news = row.get("news")
        score = blend(panel.technical[i, j], fin, news)
        setup = panel.setup[i, j]
        if rules.mode == "momentum":
            score = float(panel.strength[i, j])
        if rules.mode == "leaders":
            score = blend((panel.relative[i, j] + panel.strength[i, j]) / 2, fin, news)
        if rules.mode == "monthly":
            score = blend(panel.relative[i, j] * 0.7 + panel.strength[i, j] * 0.3, fin, news)
        reason = ""
        close, atr = panel.Close[i, j], panel.atr[i, j]
        if t in positions:
            reason = "held"
        elif state["emergency"] or state["pause"]:
            reason = "risk pause"
        elif state["retry"].get(t, 0):
            reason = "re-entry cooldown"
        elif not review:
            reason = "between monthly reviews"
        elif defensive and SECTOR[t] != "Defensive":
            reason = "defensive regime"
        elif evidence is not None and fundamentals is None and fin is None:
            reason = "missing financial profile"
        elif fin is not None and fin < 30:
            reason = "weak fundamentals"
        elif news is not None and news <= 20:
            reason = "adverse headlines"
        elif rules.mode == "quality" and (fin is None or fin < 70):
            reason = "quality filter"
        elif rules.mode == "earnings" and not any(
            a["event"] in ("earnings", "guidance") and a["impact"] > 0 for a in row.get("articles", [])
        ):
            reason = "no positive earnings event"
        elif rules.mode == "breakout" and setup not in (
            "breakout",
            "retest",
            "flag",
            "triangle",
            "cup",
            "contraction",
        ):
            reason = "no breakout"
        elif rules.mode == "pullback" and setup not in ("pullback", "reversal", "double bottom"):
            reason = "no recovery"
        elif rules.mode not in ("momentum", "rotation", "leaders", "monthly") and (
            setup in ("none", "failed") or panel.structure[i, j] == "FALLING"
        ):
            reason = "no confirmed setup"
        elif close <= panel.ma200[i, j] or panel.momentum[i, j] <= 0:
            reason = "weak trend"
        elif 3 * atr / close < 4 * (rules.fee + rules.slip):
            reason = "range vs costs"
        elif score < rules.threshold:
            reason = "watch" if score >= 70 else "low score"
        if reason and not detailed:
            continue
        ranking.append(
            {
                "ticker": t,
                "sector": SECTOR[t],
                "score": score,
                "setup": setup,
                "reason": reason,
                "tech": float(panel.tech[i, j]),
                "momentum": float(panel.relative[i, j]),
                "market": float(panel.market[i, j]),
                "liquidity": float(panel.risk[i, j]),
                "fundamental": fin,
                "news": news,
                "price": float(close),
                "atr": float(atr),
                "adx": float(panel.adx[i, j]) if isfinite(panel.adx[i, j]) else None,
            }
        )
    ranking.sort(key=lambda r: (-r["score"], r["ticker"]))
    selected = list(positions)
    for r in ranking:
        if r["reason"]:
            continue
        if len(selected) >= rules.slots:
            r["reason"] = "portfolio full"
            continue
        t = r["ticker"]
        if selected:
            idx = [panel.names.index(s) for s in selected + [t]]
            series = panel.ret[max(0, i - 59) : i + 1, idx]
            if len(series) < 60 or not np.isfinite(series).all() or (series.std(axis=0) == 0).any():
                r["reason"] = "insufficient covariance data"
                continue
            if (np.corrcoef(series.T)[-1, :-1] >= rules.correlation).any():
                r["reason"] = "correlated exposure"
                continue
        selected.append(t)
        r["reason"] = "queue buy"
        order.append(dict(r, action="BUY", risk=rules.risk * (0.5 if state["streak"] else 1.0)))
    return order, ranking


def advance(panel, i, state, rules, *, evidence=None, fundamentals=None, detailed=True):
    """One completed session. Caller owns transaction and persistence."""
    date = str(panel.dates[i].date())
    if state["session"] and (i == 0 or state["session"] != str(panel.dates[i - 1].date())):
        raise ValueError("duplicate or skipped session")
    positions = state["positions"]
    idx = {t: j for j, t in enumerate(panel.names)}
    opens = dict(zip(panel.names, panel.Open[i]))
    closes = dict(zip(panel.names, panel.Close[i]))
    for t in set(positions) | {"SPY"}:
        if t not in opens or not all(
            isfinite(x) and x > 0
            for x in (opens[t], closes[t], panel.Low[i, idx[t]], panel.High[i, idx[t]])
        ):
            raise ValueError(f"missing held or benchmark price {t} on {date}")
    if i == 0 or panel.dates[i].isocalendar()[:2] != panel.dates[i - 1].isocalendar()[:2]:
        state["week"] = state["equity"]
    trades, skipped = [], []
    pending = state["pending"]
    state["retry"] = {t: n - 1 for t, n in state["retry"].items() if n > 1}
    # Opening exits release cash. Intraday stop proceeds cannot fund opening orders.
    for t, pos in list(positions.items()):
        cmd = next((r for r in pending if r["ticker"] == t and r["action"] == "SELL"), None)
        if opens[t] <= pos["stop"]:
            pos["low"] = min(pos["low"], opens[t])
            trades.append(sell(state, t, opens[t], "gap stop", date, rules))
        elif cmd:
            trades.append(sell(state, t, opens[t], cmd["reason"], date, rules, cmd.get("fraction", 1.0)))
    equity = value(state, opens)
    for cmd in pending:
        if cmd["action"] != "BUY":
            continue
        t = cmd["ticker"]
        price = opens.get(t, np.nan)
        if (
            t in positions
            or state["pause"]
            or state["emergency"]
            or len(positions) >= rules.slots
            or not isfinite(price)
            or price <= 0
            or abs(price - cmd["price"]) > 1.5 * cmd["atr"]
            or equity < max(0.98 * state["equity"], 0.96 * state["week"], 0.85 * state["anchor"])
        ):
            skipped.append(t)
            continue
        fill = price * (1 + rules.slip)
        distance = rules.trail * cmd["atr"]
        stop = fill - distance
        # Reserve today's fills at their execution cost including slippage, not
        # the lower unadjusted opening quote. Existing positions use open marks.
        sector = sum(
            p["qty"] * (p["entry"] if p["opened"] == date else opens[k])
            for k, p in positions.items()
            if SECTOR[k] == SECTOR[t]
        )
        risk_per_share = fill * (1 + rules.fee) - stop * (1 - rules.slip) * (1 - rules.fee)
        qty = min(
            state["cash"] / (fill * (1 + rules.fee)),
            rules.weight * equity / fill,
            (rules.sector * equity - sector) / fill,
            cmd["risk"] * equity / risk_per_share,
        )
        if stop <= 0 or qty * fill < max(10, 0.01 * equity):
            skipped.append(t)
            continue
        fee = qty * fill * rules.fee
        state["cash"] = max(0.0, state["cash"] - qty * fill - fee)
        positions[t] = {
            "entry": fill,
            "stop": stop,
            "peak": fill,
            "high": fill,
            "low": fill,
            "opened": date,
            "qty": qty,
            "distance": distance,
            "setup": cmd["setup"],
            "profit": 0.0,
            "trimmed": False,
        }
        trades.append(
            {
                "date": date,
                "action": "BUY",
                "ticker": t,
                "qty": qty,
                "fill": fill,
                "fee": fee,
                "slippage": (fill - price) * qty,
                "stop": stop,
                "reason": cmd["setup"],
                "signal": cmd,
            }
        )
    exits = []
    for t, pos in list(positions.items()):
        j = idx[t]
        if panel.Low[i, j] <= pos["stop"]:
            pos["low"] = min(pos["low"], pos["stop"])
            trades.append(sell(state, t, pos["stop"], "trailing stop", date, rules))
            continue
        pos["high"] = float(max(pos["high"], panel.High[i, j]))
        pos["low"] = float(min(pos["low"], panel.Low[i, j]))
        pos["peak"] = float(max(pos["peak"], closes[t]))
        pos["stop"] = float(max(pos["stop"], pos["peak"] - rules.trail * panel.atr[i, j]))
        pos["mark"] = float(closes[t])
        obs = (evidence or {}).get(t, {})
        reason = None
        if closes[t] <= pos["stop"] or (
            rules.mode not in ("leaders", "monthly") and panel.exit_signal[i, j]
        ):
            reason = "trend broken"
        elif (
            rules.mode == "monthly"
            and panel.dates[i].month != panel.dates[i - 1].month
            and (panel.relative[i, j] < 40 or closes[t] < panel.ma200[i, j])
        ):
            reason = "monthly rotation"
        elif rules.mode == "leaders" and (panel.relative[i, j] < 25 or closes[t] < panel.ma200[i, j]):
            reason = "leadership lost"
        elif rules.regime and not panel.bull[i] and SECTOR[t] != "Defensive":
            reason = "confirmed regime change"
        elif obs.get("news") is not None and obs["news"] <= 20 and closes[t] < panel.ma50[i, j]:
            reason = "adverse news and price"
        elif obs.get("fundamental") is not None and obs["fundamental"] < 20:
            reason = "fundamental deterioration"
        elif rules.mode == "rotation" and panel.relative[i, j] < 35:
            reason = "relative weakness"
        if reason:
            exits.append({"action": "SELL", "ticker": t, "reason": reason})
        elif rules.partial and not pos["trimmed"] and closes[t] >= pos["entry"] + 2 * pos["distance"]:
            exits.append({"action": "SELL", "ticker": t, "reason": "2R trim", "fraction": 0.5})
    equity = float(value(state, closes))
    if equity < 0.98 * state["equity"] or equity < 0.96 * state["week"]:
        state["pause"] = max(state["pause"], 3)
    state.update(peak=max(state["peak"], equity), equity=equity, session=date)
    if equity < 0.85 * state["anchor"]:
        state["pause"] = max(state["pause"], 10)
        state["anchor"] = equity
    state["anchor"] = max(state["anchor"], equity)
    orders, ranking = rank(panel, i, state, rules, evidence, fundamentals, detailed)
    state["pending"] = exits + orders
    state["pause"] = max(0, state["pause"] - 1)
    return {
        "date": date,
        "equity": equity,
        "cash": float(state["cash"]),
        "trades": trades,
        "skipped": skipped,
        "drawdown": equity / state["peak"] - 1,
        "ranking": ranking,
        "pending": state["pending"],
        "breadth": float(panel.breadth[i]),
        "regime": "stress" if panel.stress[i] else ("bull" if panel.bull[i] else "defensive"),
    }
