"""Local paper worker. Atomic, serialized, one daily decision per exchange session."""

import argparse
import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from v7 import ROOT, SYMBOLS
from v7.engine import Rules, advance, book
from v7.evidence import current
from v7.prices import load, prices
from v7.signals import build

DB = ROOT / "paper.sqlite3"


def last_session(now):
    import pandas_market_calendars as mc

    if now.tzinfo is None:
        raise ValueError("timezone required")
    schedule = mc.get_calendar("NYSE").schedule(now.date() - timedelta(days=16), now.date())
    complete = schedule[schedule.market_close + pd.Timedelta(minutes=15) <= now]
    return str(complete.index[-1].date()), str(complete.index[-2].date())


def latest(path=DB):
    if not path.exists():
        return None
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as con:
        row = con.execute("SELECT payload FROM sessions ORDER BY day DESC LIMIT 1").fetchone()
        return json.loads(row[0]) if row else None


def persist(panel, now, evidence, path=DB):
    today, previous = last_session(now)
    if today != str(panel.dates[-1].date()) or previous != str(panel.dates[-2].date()):
        raise ValueError("stale or incomplete daily benchmark")
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path, timeout=15) as con:
        con.execute("BEGIN IMMEDIATE")
        con.execute("CREATE TABLE IF NOT EXISTS sessions(day TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        row = con.execute("SELECT day,payload FROM sessions ORDER BY day DESC LIMIT 1").fetchone()
        if row and row[0] == today:
            return json.loads(row[1])
        if row and row[0] != previous:
            raise ValueError("Missed session. Reconcile archived bars and observations before resuming.")
        state = json.loads(row[1])["state"] if row else book()
        rules = Rules()
        i = len(panel.dates) - 1
        # Orders are simulated at next open in a completed-bar ledger. News recorded
        # after the close is admissible only for future decisions before next open.
        # Rebase adjusted share units when the upstream history incorporates a
        # dividend or split. Keep dollar cost, stop risk and previous equity intact.
        for symbol, pos in state["positions"].items():
            if symbol not in panel.names:
                raise ValueError(f"Missing holding {symbol}")
            factor = panel.Close[i - 1, panel.names.index(symbol)] / pos["mark"]
            if not 0.1 <= factor <= 10:
                raise ValueError("Invalid adjustment factor")
            pos["qty"] /= factor
            for key in ("entry", "peak", "high", "low", "stop", "distance", "mark"):
                pos[key] *= factor
        for order in state["pending"]:
            if order["action"] == "BUY" and order["ticker"] in panel.names:
                factor = panel.Close[i - 1, panel.names.index(order["ticker"])] / order["price"]
                if not 0.1 <= factor <= 10:
                    raise ValueError("Invalid order adjustment factor")
                order["price"] *= factor
                order["atr"] *= factor
        result = advance(panel, i, state, rules, evidence=evidence)
        if not evidence or sum(r.get("fundamental") is not None for r in evidence.values()) < 0.8 * len(
            panel.names
        ):
            result["warning"] = "Insufficient financial coverage. New entries suspended."
            state["pending"] = [o for o in state["pending"] if o["action"] == "SELL"]
            result["pending"] = state["pending"]
            for r in result["ranking"]:
                if r["reason"] == "queue buy":
                    r["reason"] = "insufficient coverage"
        import pandas_market_calendars as mc

        upcoming = mc.get_calendar("NYSE").schedule(today, pd.Timestamp(today) + pd.Timedelta(days=12))
        if now >= upcoming.market_open.iloc[1]:
            raise ValueError("Next session already opened. Cannot backdate decisions.")
        result.update(
            state=state,
            seen=now.isoformat(),
            evidence=evidence,
            benchmarks={
                s: float(panel.Close[i, panel.names.index(s)])
                for s in ("SPY", "QQQ")
                if s in panel.names
            },
        )
        payload = json.dumps(result, allow_nan=False)
        con.execute("INSERT INTO sessions VALUES (?,?)", (today, payload))
        return result


def cycle(online=False):
    now = datetime.now(timezone.utc)
    day, _previous = last_session(now)
    old = latest()
    if old and old["date"] == day:
        return old
    if online:
        import pandas_market_calendars as mc

        from v7.collect import collect

        schedule = mc.get_calendar("NYSE").schedule(day, pd.Timestamp(day) + pd.Timedelta(days=12))
        if now >= schedule.market_open.iloc[1]:
            return {"date": day, "warning": "Waiting for completed session"}
        prices(day)
        collect(SYMBOLS)
    frames = load(day)
    if len(frames) < 0.95 * len(SYMBOLS) or "SPY" not in frames or "QQQ" not in frames:
        raise ValueError("Insufficient market coverage")
    panel = build(frames)
    now = datetime.now(timezone.utc)
    return persist(panel, now, current(now))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--monitor", action="store_true")
    args = parser.parse_args()
    if args.loop and not args.online:
        parser.error("loop needs --online")
    if args.monitor and not args.online:
        parser.error("monitor needs --online")
    while True:
        try:
            record = cycle(args.online)
            if args.monitor and latest():
                from v7.monitor import run

                run()
            print(
                record["date"],
                record.get("equity"),
                record.get("warning", ""),
                len(record.get("pending", [])),
                flush=True,
            )
        except Exception as exc:
            if not args.loop:
                raise
            print(datetime.now(timezone.utc), type(exc).__name__, str(exc)[:160], flush=True)
        if not args.loop:
            break
        time.sleep(600)


if __name__ == "__main__":
    main()
