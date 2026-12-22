"""One book, next-session fills. Same transition for simulations and local paper."""

from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

PROFILES = {
    "Conservative": (0.0035, 0.07, 0.20, 20),
    "Balanced": (0.0075, 0.10, 0.25, 15),
    "Aggressive": (0.01, 0.15, 0.35, 12),
}
WEIGHTS = (25, 15, 15, 15, 15, 5, 5, 5)
FIELDS = ("rs", "growth", "quality", "tech", "news", "value", "sector", "liq")


@dataclass(frozen=True)
class Rules:
    profile: str = "Balanced"
    core: float = 0.3
    dynamic: bool = True
    finance: bool = True
    news: bool = True
    eps: bool = True
    pyramid: bool = False
    trim: bool = False
    style: str = "leaders"
    sizing: str = "equal"
    cost: float = 1.0
    delay: int = 1
    recovery: float = 0.9
    interval: int = 1
    patient: bool = False
    threshold: float = 60.0
    weights: tuple = WEIGHTS

    def __post_init__(self):
        if not (
            self.profile in PROFILES
            and 0 <= self.core <= 0.7
            and 0 <= self.threshold <= 100
            and self.delay in (1, 2)
            and self.interval in (1, 3, 6)
            and 0 <= self.recovery <= 1
            and 0 <= self.cost <= 5
            and self.style
            in (
                "leaders",
                "quality",
                "momentum",
                "trend",
                "events",
                "sectors",
                "adaptive",
                "defensive",
            )
            and self.sizing in ("equal", "score", "vol", "risk", "minvar", "hrp")
            and len(self.weights) == 8
            and sum(self.weights) == 100
            and min(self.weights) >= 0
            and self.weights[0] > 0
        ):
            raise ValueError("invalid V8 configuration")


PRO = Rules()
PRICE = replace(PRO, core=0, finance=False, news=False, eps=False)
CASES = {
    "8.1 Leaders": replace(PRICE, dynamic=False),
    "8.2 Quality": replace(PRICE, dynamic=False, finance=True),
    "8.3 Dynamic": PRICE,
    "8.4 Core": replace(PRICE, core=0.3),
    "8.5 News": replace(PRICE, news=True),
    "8.6 Earnings": replace(PRICE, eps=True),
    "8.7 Pyramid": replace(PRICE, pyramid=True),
    "8.8 Sector": replace(PRICE, style="sectors"),
    "8.9 Adaptive": replace(PRO, style="adaptive"),
    "8.10 Pro": PRO,
    "8.11 Patient": replace(PRO, patient=True, dynamic=False, core=0.5, interval=3),
}
STYLES = {
    "Market Leaders Pro": PRO,
    "Patient": CASES["8.11 Patient"],
    "Quality Growth": replace(PRO, style="quality"),
    "Momentum": replace(PRICE, style="momentum"),
    "Trend Following": replace(PRICE, style="trend"),
    "Earnings Momentum": replace(PRO, style="events"),
    "Sector Rotation": CASES["8.8 Sector"],
    "Core / Satellite": replace(PRO, core=0.5),
    "Defensive": replace(PRO, style="defensive", profile="Conservative"),
    "Adaptive": CASES["8.9 Adaptive"],
}


def scores(p, i, r):
    if hasattr(p, "extension_score"):
        return p.extension_score[i]
    total = np.zeros(len(p.names))
    weights = total.copy()
    style = r.style
    if style == "adaptive":
        style = "momentum" if p.budget[i] >= 0.9 else "quality"
    for field, weight in zip(FIELDS, r.weights):
        if field in ("growth", "quality", "value") and not r.finance:
            continue
        a = getattr(p, field)[i]
        if field == "news":
            if not (r.news or r.eps):
                continue
            a = (
                np.where(
                    np.isfinite(p.earnings[i]), p.earnings[i], a if r.news else np.nan
                )
                if r.eps
                else a
            )
        if (
            (style == "quality" and field in ("growth", "quality"))
            or (style == "events" and field == "news")
            or (style == "trend" and field == "tech")
            or (style == "sectors" and field == "sector")
        ):
            weight *= 3
        if style == "momentum" and field == "rs":
            weight *= 4
        ok = np.isfinite(a)
        weights += weight * ok
        # Technical features are stored as uint8. Promote before multiplying.
        total += np.where(ok, a, 0).astype(float) * weight
    return np.divide(total, weights, out=np.zeros_like(total), where=weights > 0)


def book(capital=10000.0):
    if not isfinite(capital) or capital <= 0:
        raise ValueError("invalid capital")
    return {
        "cash": capital,
        "equity": capital,
        "peak": capital,
        "anchor": capital,
        "held": {},
        "queue": [],
        "cool": {},
        "pause": 0,
        "streak": 0,
        "day": "",
        "budget": 0.0,
        "emergency": False,
    }


def sizing(p, i, picks, score, method):
    if not picks:
        return []
    if method == "score":
        w = score[picks]
    elif method == "vol":
        w = 1 / p.vol[i, picks]
    elif method in ("risk", "minvar", "hrp") and len(picks) > 1:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.optimize import minimize
        from scipy.spatial.distance import squareform

        cov = (
            np.cov(p.returns[i - 62 : i + 1, picks].T) * 252 + np.eye(len(picks)) * 1e-6
        )
        w = np.ones(len(picks)) / len(picks)
        if method == "hrp":
            sigma = np.sqrt(cov.diagonal())
            dist = np.sqrt((1 - np.clip(cov / np.outer(sigma, sigma), -1, 1)) / 2)
            order = leaves_list(linkage(squareform(dist, checks=False), "single"))

            def split(ids, mass):
                if len(ids) == 1:
                    w[ids] = mass
                    return
                parts = np.array_split(ids, 2)
                risk = []
                for a in parts:
                    iv = 1 / cov.diagonal()[a]
                    iv /= iv.sum()
                    risk.append(iv @ cov[np.ix_(a, a)] @ iv)
                split(parts[0], mass * risk[1] / sum(risk))
                split(parts[1], mass * risk[0] / sum(risk))

            split(order, 1)
        else:

            def objective(x):
                rc = x * (cov @ x)
                return rc.sum() if method == "minvar" else 1e4 * rc.var()

            res = minimize(
                objective,
                w,
                bounds=[(0.0, 1.0)] * len(w),
                constraints={"type": "eq", "fun": lambda x: x.sum() - 1},
            )
            if res.success:
                w = res.x
    else:
        w = np.ones(len(picks))
    return w / w.sum()


def plan(p, i, state, r, force=False):
    held = state["held"]
    risk, cap, sector, slots = PROFILES[r.profile]
    budget = float(p.budget[i]) if r.dynamic else 0.98
    if hasattr(p, "macro_stress") and p.macro_stress[i]:
        budget *= 0.5
    if r.style == "defensive":
        budget *= 0.65
    if state["emergency"]:
        budget = 0.0
    day = p.dates[i]
    review = (
        force
        or not state["day"]
        or (
            state["day"][:7] != str(day.date())[:7]
            and (day.month - 1) % r.interval == 0
        )
        or abs(budget - state["budget"]) >= 0.25
        or (budget == 0 and bool(held))
    )
    targets = {}
    blocked = set()
    for j, h in held.items():
        if j == p.spy:
            continue
        exit_reason = None
        if not p.member[i, j]:
            exit_reason = "membership exit"
        elif h["mark"] <= h["stop"]:
            exit_reason = "trailing close"
        elif (h["mark"] < p.ma[i, j] and (not r.patient or p.rs[i, j] < 40)) or p.rs[
            i, j
        ] < 20:
            exit_reason = "trend lost"
        elif r.eps and p.earnings[i, j] < 20:
            exit_reason = "earnings miss"
        if exit_reason:
            targets[j] = (0.0, exit_reason)
            blocked.add(j)
        elif (
            r.trim
            and h["stage"] < 2
            and h["mark"] >= h["entry"] * (1 + (2 + h["stage"]) * h["distance"])
        ):
            targets[j] = (
                h["qty"] * h["mark"] / state["equity"] * 0.7,
                "partial profit",
            )
            blocked.add(j)
    if not review or (state["pause"] and budget > 0):
        return targets
    state["budget"] = budget
    if not budget:
        return {j: (0.0, "risk brake") for j in held}
    sc = scores(p, i, r)
    allowed = p.valid[i] & (p.c[i] > p.ma[i]) & (p.mom[i] > 0) & (sc >= r.threshold)
    if r.style == "trend":
        allowed &= p.tech[i] >= 65
    if r.style == "events":
        allowed &= p.earnings[i] > 55
    if r.eps:
        allowed &= ~(p.earnings[i] < 25)
    if r.finance:
        allowed &= ~((p.quality[i] < 20) & (p.growth[i] < 25))
    if r.style == "sectors":
        allowed &= p.sector[i] >= 50
    priority = sc.copy()
    policy = getattr(p, "patient_policy", None)
    if hasattr(p, "sector_leaders"):
        leaders = p.sector_leaders[i]
        if leaders.any():
            eligible = leaders[p.groups[i]].copy()
            eligible[list(held)] = True
            allowed &= eligible
    protected = set()
    for j in held:
        priority[j] += 14
        if r.patient and j != p.spy and p.valid[i, j] and sc[j] >= 45:
            priority[j] += 25
            allowed[j] = True
        if policy is not None and j not in blocked and policy.keep(p, i, j, held[j]):
            protected.add(j)
            priority[j] += 100
            allowed[j] = True
    picks = []
    group_counts = {}
    core = budget * (policy.core(p, i) if policy is not None else r.core)
    satellite = budget - core
    per_slot = min(cap, satellite / min(12, slots))
    for raw in np.argsort(-np.where(allowed, priority, -np.inf), kind="stable"):
        j = int(raw)
        if (
            not allowed[j]
            or len(picks) + len([1 for w, _ in targets.values() if w > 0]) >= slots
        ):
            break
        if j in blocked or j in state["cool"] or j == p.spy:
            continue
        group = int(p.groups[i, j])
        if group_counts.get(group, 0) * per_slot >= sector - 1e-8:
            continue
        if picks:
            x = p.returns[i - 62 : i + 1, j]
            y = p.returns[i - 62 : i + 1, picks]
            corr = (x - x.mean()) @ y / (63 * p.vol[i, j] * p.vol[i, picks])
            if np.any(corr > 0.85):
                continue
        picks.append(j)
        group_counts[group] = group_counts.get(group, 0) + 1
    if core or p.spy in held:
        targets[p.spy] = (core, "core")
    group_weights = {}
    for j, (w, _) in targets.items():
        if j != p.spy and w > 0:
            key = int(p.groups[i, j])
            group_weights[key] = group_weights.get(key, 0) + w
    reserved = sum(w for w, _ in targets.values()) - core
    for j, w in zip(picks, sizing(p, i, picks, sc, r.sizing)):
        group = int(p.groups[i, j])
        distance = float(np.clip(4 * p.vol[i, j], 0.05, 0.18))
        size = max(
            0,
            min(
                cap,
                sector - group_weights.get(group, 0),
                (satellite - reserved) * w,
                risk / distance,
            ),
        )
        h = held.get(j)
        if h and r.patient:
            weight = h["qty"] * h["mark"] / state["equity"]
            size = max(0, min(weight, cap, sector - group_weights.get(group, 0)))
        if r.pyramid:
            gain = h["mark"] / h["entry"] - 1 if h else 0
            size = min(
                size,
                [0.03, 0.05, 0.07, 0.10, 0.15][
                    sum(gain >= x for x in (0.05, 0.10, 0.15, 0.2))
                ],
            )
            if h and gain <= 0:
                size = min(size, h["mark"] * h["qty"] / state["equity"])
        if h and h["stage"]:
            size = min(size, h["mark"] * h["qty"] / state["equity"])
        group_weights[group] = group_weights.get(group, 0) + size
        targets[j] = (
            float(size),
            "retain winner" if j in protected else "leaders" if not h else "rebalance",
        )
    if policy is not None:
        policy.allocate(targets, p.spy, protected, satellite, i)
    used = sum(w for w, _ in targets.values())
    if used > budget:
        targets = {j: (w * budget / used, reason) for j, (w, reason) in targets.items()}
    for j in held:
        targets.setdefault(j, (0.0, "rotation"))
    # Avoid very small adjustments. Never suppress exits.
    return {
        j: (w, why)
        for j, (w, why) in targets.items()
        if not w
        or j not in held
        or abs(held[j]["mark"] * held[j]["qty"] / state["equity"] - w) > 0.012
    }


def step(p, i, state, r, force=False, *, settlements=None):
    day = str(p.dates[i].date())
    if state["day"] and (i == 0 or state["day"] != str(p.dates[i - 1].date())):
        raise ValueError("duplicate, stale or skipped session")
    held = state["held"]
    trades = []
    prev = state["equity"]
    state["pause"] = max(0, state["pause"] - 1)
    state["cool"] = {j: n - 1 for j, n in state["cool"].items() if n > 1}
    for j, h in held.items():
        h["missing"] = 0 if np.isfinite(p.c[i, j]) else h["missing"] + 1

    def trade(j, qty, price, reason, distance):
        buy = qty > 0
        fill = price * (1 + (0.0005 if buy else -0.0005) * r.cost)
        fee = abs(qty) * fill * 0.001 * r.cost
        cost = qty * fill + fee
        state["cash"] -= cost
        closed = False
        pnl = 0.0
        h = held.get(j)
        if buy:
            if not h:
                h = held[j] = {
                    "qty": 0.0,
                    "entry": 0.0,
                    "mark": price,
                    "peak": price,
                    "stop": price * (1 - distance),
                    "distance": distance,
                    "profit": 0.0,
                    "stage": 0,
                    "missing": 0,
                    "opened": day,
                }
            h["entry"] = (h["entry"] * h["qty"] + cost) / (h["qty"] + qty)
            h["qty"] += qty
        else:
            pnl = -cost + qty * h["entry"]
            h["profit"] += pnl
            h["qty"] += qty
            if reason == "partial profit":
                h["stage"] += 1
            if h["qty"] <= 1e-10:
                closed = True
                del held[j]
                state["cool"][j] = 10
                state["streak"] = state["streak"] + 1 if h["profit"] < 0 else 0
                if state["streak"] >= 5:
                    state.update(pause=5, streak=0)
        trades.append(
            {
                "date": day,
                "ticker": p.names[j],
                "action": "BUY" if buy else "SELL",
                "reason": reason,
                "qty": abs(qty),
                "fill": fill,
                "fee": fee,
                "slippage": abs(fill - price) * abs(qty),
                "pnl": pnl,
                "closed": closed,
                "total_pnl": h["profit"] if closed else None,
                "opened": h["opened"],
                "group": p.labels[p.groups[i - 1, j]],
            }
        )

    for j, h in list(held.items()):
        if h["missing"] >= 5:
            price = h["mark"] * r.recovery
            if settlements is not None:
                price = settlements(p.names[j], day, h["mark"], r.recovery)
                if not isfinite(price) or price < 0:
                    raise ValueError("invalid settlement price")
            trade(j, -h["qty"], price, "missing settlement", 0.0)
    due = {}
    if len(state["queue"]) >= r.delay:
        due = state["queue"].pop(0)
    # Quantities locked from signal-close capital, no use of the next bar for selection.
    for j, (qty, reason, distance) in sorted(due.items(), key=lambda item: item[1][0]):
        px = float(p.o[i, j])
        if not isfinite(px) or px <= 0:
            continue
        if qty < 0 and j in held:
            trade(j, max(qty, -held[j]["qty"]), px, reason, distance)
        elif (
            qty > 0
            and not state["pause"]
            and not state["emergency"]
            and j not in state["cool"]
        ):
            qty = min(
                qty, state["cash"] / (px * (1 + 0.0005 * r.cost) * (1 + 0.001 * r.cost))
            )
            if qty * px > 1:
                trade(j, qty, px, reason, distance)
    for j, h in held.items():
        if not h["missing"]:
            h["mark"] = float(p.c[i, j])
            h["peak"] = max(h["peak"], h["mark"])
            h["stop"] = max(
                h["stop"],
                h["peak"] * (1 - max(0.22 if r.patient else 0.12, 2 * h["distance"])),
            )
    equity = state["cash"] + sum(h["qty"] * h["mark"] for h in held.values())
    if state["cash"] < -0.00001 or not isfinite(equity) or equity <= 0:
        raise ValueError("invalid book")
    state.update(
        equity=equity,
        peak=max(state["peak"], equity),
        anchor=max(state["anchor"], equity),
    )
    if equity < 0.78 * state["anchor"] or equity < 0.92 * prev:
        state.update(pause=10, anchor=equity)
    changes = plan(p, i, state, r, force)
    orders = {}
    for j, (weight, reason) in changes.items():
        if any(j in queued for queued in state["queue"]):
            continue
        old = held.get(j, {}).get("qty", 0.0)
        if weight and not np.isfinite(p.c[i, j]):
            continue
        target = weight * equity / float(p.c[i, j]) if weight else 0.0
        qty = target - old
        if abs(qty) > 1e-10:
            orders[j] = (
                qty,
                reason,
                float(np.clip(4 * p.vol[i, j], 0.05, 0.18)) if qty > 0 else 0.0,
            )
    state["queue"].append(orders)
    state["day"] = day
    return trades
