"""Net account reporting. External cash flows are booked at session end."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq


def ledger(records):
    data = []
    for r in records:
        s = r["state"]
        data.append(
            dict(
                day=pd.Timestamp(r["day"]),
                equity=s["equity"],
                cash=s["cash"],
                flow=r.get("flow", 0.0),
                **r["benchmark"],
            )
        )
    df = pd.DataFrame(data).set_index("day")
    if (
        not df.index.is_monotonic_increasing
        or not df.index.is_unique
        or (df.equity <= 0).any()
    ):
        raise ValueError("invalid ledger")
    df["profit"] = (
        df.equity
        - df.equity.iloc[0]
        - df.flow.iloc[1:].reindex(df.index, fill_value=0).cumsum()
    )
    df["growth"] = ((df.equity - df.flow) / df.equity.shift()).fillna(1).cumprod()
    df["drawdown"] = 100 * (df.growth / df.growth.cummax() - 1)
    return df


def xirr(df):
    years = (df.index - df.index[0]).days.to_numpy() / 365.25
    if years[-1] < 1:
        return None
    flows = -df.flow.to_numpy(dtype=float, copy=True)
    flows[0] = -df.equity.iloc[0]
    flows[-1] += df.equity.iloc[-1]
    if (np.diff(np.sign(flows[flows != 0])) != 0).sum() != 1:
        return None

    def pv(rate):
        return np.sum(flows / (1 + rate) ** years)

    try:
        return 100 * brentq(pv, -0.999, 100)
    except ValueError:
        return None


def positions(record):
    rows = []
    for key, h in record["state"]["held"].items():
        j = int(key)
        rows.append(
            {
                "ticker": record["names"][j],
                "opened": h["opened"],
                "qty": h["qty"],
                "cost": h["entry"],
                "price": h["mark"],
                "value": h["qty"] * h["mark"],
                "weight": 100 * h["qty"] * h["mark"] / record["state"]["equity"],
                "pnl": (h["mark"] - h["entry"]) * h["qty"],
                "stop": h["stop"] if record["names"][j] != "SPY" else None,
            }
        )
    return pd.DataFrame(rows)


def orders(record):
    rows = []
    for q in record["state"]["queue"]:
        for key, (qty, reason, distance) in q.items():
            t = record["names"][int(key)]
            price = record["marks"][t]
            rows.append(
                {
                    "ticker": t,
                    "action": "BUY" if qty > 0 else "SELL",
                    "qty": abs(qty),
                    "price": price,
                    "estimated": price * abs(qty),
                    "reason": reason,
                    "stop": price * (1 - distance) if qty > 0 and t != "SPY" else None,
                }
            )
    return pd.DataFrame(rows)
