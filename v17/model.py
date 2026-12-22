"""Causal exposure limits and a lagged three-month Treasury cash proxy."""

from io import BytesIO

import numpy as np
import pandas as pd

from v17 import OUT
from v123.model import booked

CORE_LIMIT, RECOVER, CARRY, RISK = 1, 2, 4, 8
PARTS = ("core", "recover", "carry", "risk")
BASE, FULL, WALK = "base", "full", "walk"
MODELS = {
    BASE
    if f == 0
    else FULL
    if f == 15
    else "_".join(k for i, k in enumerate(PARTS) if f & (1 << i)): f
    for f in sorted(range(16), key=lambda f: (f.bit_count(), f))
}
PATHS = (*MODELS, WALK)
SOURCE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO"
RATES = OUT / "DGS3MO.csv"


def freeze(dates):
    if not RATES.exists():
        import requests

        res = requests.get(SOURCE, timeout=30)
        res.raise_for_status()
        df = pd.read_csv(
            BytesIO(res.content),
            parse_dates=["observation_date"],
            index_col="observation_date",
        )
        series = df.DGS3MO.loc[dates[0] : dates[-1]].dropna()
        if (
            series.index[-1] < dates[-1] - pd.Timedelta(days=5)
            or not series.between(-2, 25).all()
        ):
            raise ValueError("invalid yield history")
        series.to_csv(RATES)


def accrual(dates, series):
    if not series.index.is_unique or not series.index.is_monotonic_increasing:
        raise ValueError("unordered rates")
    observed = series.reindex(
        dates, method="ffill", tolerance=pd.Timedelta(days=7)
    ).shift(2)
    if observed.iloc[3:].isna().any():
        raise ValueError("missing yield")
    gap = dates.to_series().diff().dt.days
    return ((observed - 0.25).clip(lower=0) * gap / 36500).fillna(0).to_numpy()


def data(p):
    series = pd.read_csv(RATES, index_col=0, parse_dates=True).DGS3MO
    rate = accrual(p.dates, series)
    sigma = pd.Series(p.returns[:, p.spy]).rolling(21).std().to_numpy() * np.sqrt(252)
    return rate, sigma


def cash_base(p, i, state, cost):
    return max(
        0.0,
        state["cash"] - booked(p, i, state) * (1 + cost * 0.001) * (1 + cost * 0.0005),
    )


def limits(p, i, state, flags, sigma):
    j = p.spy
    core = total = 1.0
    if flags & CORE_LIMIT and max(p.c[i, j], p.ma50[i, j]) < p.ma[i, j]:
        core = 0.10 if p.ma[i, j] < p.ma[i - 21, j] else 0.25
    if flags & RISK:
        votes = (
            int(sigma > 0.25)
            + int(p.breadth[i] < 0.40)
            + int(state["equity"] <= 0.88 * state["peak"])
        )
        total = 0.40 if votes == 3 else 0.65 if votes == 2 else 1.0
    return core, total


class Recovery:
    def __init__(self):
        self.age = None

    def cap(self, enabled, restricted, healthy):
        if not enabled:
            self.age = None
        elif restricted:
            self.age = 0
        elif self.age is not None:
            if self.age in (5, 10, 15) and not healthy:
                return (0.60, 0.75, 0.90)[self.age // 5 - 1]
            if self.age >= 15:
                self.age = None
                return 1.0
            ceiling = (0.60, 0.75, 0.90)[self.age // 5]
            self.age += 1
            return ceiling
        return 1.0


def constrain(p, i, state, core, total):
    """Only change today's index order, respecting sells and committed orders."""
    if core == total == 1:
        return False
    j = p.spy
    if any(j in b for b in state["queue"][:-1]):
        return False
    orders = state["queue"][-1]
    h = state["held"]
    eq = state["equity"]
    px = float(p.c[i, j])
    direct = sum(z["qty"] * z["mark"] for k, z in h.items() if k != j)
    for batch in state["queue"]:
        for k, (qty, _, _) in batch.items():
            if k == j:
                continue
            if qty > 0:
                direct += qty * float(p.c[i, k])
            elif k in h:
                direct -= min(-qty, h[k]["qty"]) * h[k]["mark"]
    limit = max(0, min(core * eq, total * eq - direct))
    current = h.get(j, {}).get("qty", 0.0)
    room = limit / px - current
    q = orders.get(j, (0,))[0]
    if not np.isfinite(room) or q <= room:
        return False
    if room * px < -0.02 * eq:
        orders[j] = (room, "exposure limit", 0.0)
    elif q > 0:
        if room * px > 1:
            orders[j] = (room, *orders[j][1:])
        else:
            del orders[j]
    else:
        return False
    return True


def overlay(p, i, state, config, stage, sigma, recovery):
    core, total = limits(p, i, state, config, sigma)
    slow = recovery.cap(
        config & RECOVER,
        stage > 0 or core < 1 or total < 1,
        p.c[i, p.spy] > p.ma50[i, p.spy] and p.breadth[i] >= 0.5,
    )
    limit = min(total, slow)
    changed = constrain(p, i, state, core, limit)
    return core, limit, slow, changed
