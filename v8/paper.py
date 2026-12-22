"""Single-user local paper book. No web endpoint, broker or legacy state writes."""

import argparse
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from v7 import ETFS
from v7.evidence import current, headlines
from v7.paper import last_session
from v8 import ROOT
from v8.engine import PRO, Rules, book, plan, scores, step
from v8.evidence import classify, surprise
from v8.panel import read

DB = ROOT / "paper-v8.1.sqlite3"
POLICIES = ("flat", "gradual", "rebalance", "new")
INITIAL = {
    "name": "Market Leaders Pro",
    "rules": asdict(PRO),
    "policy": "flat",
    "version": 0,
}


@contextmanager
def writer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    try:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS sessions(day TEXT PRIMARY KEY, data TEXT NOT NULL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS changes(version INTEGER PRIMARY KEY, data TEXT NOT NULL)"
        )
        yield db
        db.commit()
    finally:
        db.close()


def rows(db, table):
    query = {
        "sessions": "SELECT data FROM sessions ORDER BY day",
        "changes": "SELECT data FROM changes ORDER BY version",
    }[table]
    return [json.loads(x[0]) for x in db.execute(query)]


def history(path=DB):
    if not path.exists():
        return [], []
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        db.execute("BEGIN")
        return rows(db, "sessions"), rows(db, "changes")
    finally:
        db.close()


def change(name, rules, policy, revision, day, path=DB):
    if (
        policy not in POLICIES
        or not isinstance(rules, Rules)
        or rules.delay != 1
        or rules.cost != 1
        or rules.recovery != 0.9
    ):
        raise ValueError("invalid local strategy")
    with writer(path) as db:
        revisions = rows(db, "changes")
        records = rows(db, "sessions")
        if len(revisions) != revision or not records or records[-1]["day"] != day:
            raise ValueError("stale preview")
        config = {
            "name": name,
            "rules": asdict(rules),
            "version": revision + 1,
            "policy": policy,
            "seen": datetime.now(timezone.utc).isoformat(),
        }
        db.execute(
            "INSERT INTO changes VALUES (?,?)",
            (revision + 1, json.dumps(config, allow_nan=False)),
        )
        return config


def restore(raw):
    s = json.loads(json.dumps(raw))
    for field in ("held", "cool"):
        s[field] = {int(k): v for k, v in s[field].items()}
    s["queue"] = [{int(k): v for k, v in q.items()} for q in s["queue"]]
    return s


def latest_inputs(day, now):
    p = read("forward/" + day)
    obs = current(now)
    local = [
        row
        for file in (ROOT / "forward" / day).glob("*.profiles")
        for row in json.loads(file.read_text(encoding="utf8"))
        if datetime.fromisoformat(row["seen"]) <= now
    ]
    for symbol, row in current(now, local).items():
        if row["metrics"]:
            row["articles"] += obs.get(symbol, {}).get("articles", [])
            obs[symbol] = row
    packs = [
        json.loads(t.read_text(encoding="utf8"))
        for t in (ROOT / "forward" / day).glob("*.json")
    ]
    feed = max(
        (a for a in packs if datetime.fromisoformat(a["seen"]) <= now),
        key=lambda a: a["seen"],
        default={"events": []},
    )
    arrays = {
        k: getattr(p, k).copy()
        for k in ("growth", "quality", "value", "news", "earnings")
    }
    articles = []
    for item in local:
        if item.get("eps"):
            stamp, actual, forecast = item["eps"]
            age = (now - datetime.fromisoformat(stamp)).total_seconds() / 86400
            if 0 <= age < 30:
                arrays["earnings"][-1, p.names.index(item["ticker"])] = (
                    50 + 50 * surprise(actual, forecast) * 0.5 ** (age / 12)
                )

    def points(data, checks):
        hits = [lo <= data[k] <= hi for k, lo, hi in checks if k in data]
        return np.mean(hits) * 100 if hits else np.nan

    for j, t in enumerate(p.names):
        row = obs.get(t, {})
        m = row.get("metrics", {})
        if t in ETFS:
            arrays["quality"][-1, j] = row.get("fundamental") or np.nan
        else:
            arrays["growth"][-1, j] = points(
                m, [("revenueGrowth", 0.08, 100), ("earningsGrowth", 0.1, 100)]
            )
            arrays["quality"][-1, j] = points(
                m,
                [
                    ("returnOnEquity", 0.12, 10),
                    ("profitMargins", 0.1, 1),
                    ("operatingMargins", 0.12, 1),
                    ("freeCashflow", 1, 1e15),
                    ("debtToEquity", 0, 150),
                    ("returnOnAssets", 0.04, 1),
                ],
            )
            arrays["value"][-1, j] = points(
                m,
                [
                    ("forwardPE", 0.1, 28),
                    ("enterpriseToEbitda", 0.1, 22),
                    ("priceToBook", 0.1, 5),
                ],
            )
        matched = headlines(
            t, row.get("name"), row.get("articles", []) + feed["events"], now
        )
        impact = {}
        for a in matched:
            stamp = datetime.fromisoformat(a["published"])
            categories = classify(a["title"])
            trust = (
                1
                if a["source"].lower()
                in (
                    "reuters",
                    "cnbc",
                    "bloomberg",
                    "marketwatch",
                    "dow jones markets",
                    "the wall street journal",
                )
                else 0.5
            )
            for k, v in categories.items():
                impact.setdefault(
                    (stamp.date(), k, v),
                    v * trust * 0.5 ** ((now - stamp).total_seconds() / 86400),
                )
            articles.append(
                {
                    "ticker": t,
                    "source": a["source"],
                    "title": a["title"],
                    "published": a["published"],
                    "url": a["url"],
                    "event": ", ".join(categories) or "context",
                }
            )
        if impact:
            arrays["news"][-1, j] = np.clip(50 + 25 * sum(impact.values()), 0, 100)
    for field, a in arrays.items():
        setattr(p, field, a)
    return p, articles


def ranking(p, s, r):
    sc = scores(p, -1, r)
    candidates = []
    for j in np.argsort(-sc):
        t = p.names[j]
        reason = "eligible"
        if j == p.spy:
            reason = "core"
        elif not p.valid[-1, j]:
            reason = "outside / liquidity"
        elif p.c[-1, j] <= p.ma[-1, j] or p.mom[-1, j] <= 0:
            reason = "trend"
        elif sc[j] < r.threshold:
            reason = "score"
        if j in s["held"]:
            reason = "held"
        if s["queue"] and j in s["queue"][-1]:
            reason = s["queue"][-1][j][1]
        candidates.append(
            dict(
                ticker=t,
                score=round(float(sc[j]), 2),
                price=float(p.c[-1, j]),
                sector=p.labels[p.groups[-1, j]],
                reason=reason,
                setup=["—", "breakout", "pullback", "contraction", "trend"][
                    p.setup[-1, j]
                ],
                **{
                    k: round(float(getattr(p, k)[-1, j]), 2)
                    if np.isfinite(getattr(p, k)[-1, j])
                    else None
                    for k in (
                        "rs",
                        "tech",
                        "growth",
                        "quality",
                        "value",
                        "news",
                        "earnings",
                        "liq",
                    )
                },
            )
        )
    return candidates


def transition(p, state, config, old):
    # All prior orders are processed under their originating rules.
    changed = config["version"] != old["version"]
    if (
        changed
        and config["policy"] == "flat"
        and (state["held"] or any(state["queue"]))
    ):
        config, changed = old, False
    previous = Rules(**old["rules"])
    r = Rules(**config["rules"])
    i = len(p.dates) - 1
    last_day = state["day"]
    trades = step(
        p,
        i,
        state,
        previous if changed else r,
        force=changed or bool(state.get("ramp")),
    )
    if changed:
        state.pop("ramp", None)
        if config["policy"] != "new":
            state.pop("legacy", None)
        state["day"] = last_day
        targets = plan(p, i, state, r, True)
        state["day"] = str(p.dates[i].date())
        state["queue"][-1] = {}
        for j, (weight, reason) in targets.items():
            qty = weight * state["equity"] / float(p.c[i, j]) - state["held"].get(
                j, {}
            ).get("qty", 0.0)
            if abs(qty) > 1e-10:
                state["queue"][-1][j] = (
                    qty,
                    reason,
                    float(np.clip(4 * p.vol[i, j], 0.05, 0.18)),
                )
        if config["policy"] == "new":
            for j in state["held"]:
                state.setdefault("legacy", {}).setdefault(str(j), old["rules"])
        if config["policy"] == "gradual":
            state["ramp"] = 3
    if state.get("ramp"):
        q = state["queue"][-1]
        for j, (qty, reason, distance) in q.items():
            if reason in ("leaders", "rebalance", "core", "rotation"):
                q[j] = (qty / state["ramp"], reason, distance)
        if q:
            state["ramp"] -= 1
    legacy = state.get("legacy", {})
    for key in list(legacy):
        j = int(key)
        if j not in state["held"]:
            del legacy[key]
            continue
        # Retained positions may only be reduced under their original stop/trend rules.
        h = state["held"][j]
        rule = Rules(**legacy[key])
        q = state["queue"][-1]
        q.pop(j, None)
        if (
            state["emergency"]
            or not p.member[i, j]
            and j != p.spy
            or (rule.dynamic and p.budget[i] == 0)
            or (
                j != p.spy
                and (
                    h["mark"] <= h["stop"]
                    or p.rs[i, j] < 20
                    or (h["mark"] < p.ma[i, j] and not rule.patient)
                )
            )
        ):
            q[j] = (-h["qty"], "legacy exit", 0.0)
    if r.finance and np.isfinite(p.quality[-1]).mean() < 0.8:
        state["queue"][-1] = {j: x for j, x in state["queue"][-1].items() if x[0] < 0}
        state["warning"] = "Insufficient financial coverage"
    else:
        state.pop("warning", None)
    return trades, config


def persist(now, path=DB):
    import pandas_market_calendars as mc

    day, prev = last_session(now)
    p, articles = latest_inputs(day, now)
    if str(p.dates[-1].date()) != day or str(p.dates[-2].date()) != prev:
        raise ValueError("stale prices")
    schedule = mc.get_calendar("NYSE").schedule(
        day, pd.Timestamp(day) + pd.Timedelta(days=12)
    )
    if now >= schedule.market_open.iloc[1]:
        raise ValueError("next session already open")
    with writer(path) as db:
        records = rows(db, "sessions")
        old = records[-1] if records else {}
        if old and old["day"] == day:
            return old
        s = restore(old["state"]) if old else book()
        if old:
            if old["day"] != prev or old["names"] != p.names:
                raise ValueError("missing session or symbol mapping changed")
            for j, t in enumerate(p.names):
                factor = float(p.c[-2, j]) / old["marks"][t]
                if not 0.05 <= factor <= 20:
                    raise ValueError("unverified price adjustment")
                if j in s["held"]:
                    h = s["held"][j]
                    h["qty"] /= factor
                    for key in ("entry", "mark", "peak", "stop"):
                        h[key] *= factor
                for q in s["queue"]:
                    if j in q:
                        q[j][0] /= factor
        config = (rows(db, "changes") or [INITIAL])[-1]
        trades, applied = transition(p, s, config, old.get("config", INITIAL))
        result = {
            "day": day,
            "seen": now.isoformat(),
            "state": s,
            "config": applied,
            "names": p.names,
            "marks": dict(zip(p.names, p.c[-1].astype(float).tolist())),
            "trades": trades,
            "articles": articles,
            "ranking": ranking(p, s, Rules(**applied["rules"])),
            "breadth": float(p.breadth[-1]),
            "flow": 0.0,
            "benchmark": {
                p.names[j]: old.get("benchmark", {}).get(p.names[j], 10000.0)
                * (float(p.c[-1, j] / p.c[-2, j]) if old else 1.0)
                for j in (p.spy, p.qqq)
            },
        }
        db.execute(
            "INSERT INTO sessions VALUES (?,?)",
            (day, json.dumps(result, allow_nan=False)),
        )
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    if parser.parse_args().refresh:
        from v8.refresh import capture

        capture()
    record = persist(datetime.now(timezone.utc))
    print(
        record["day"],
        record["state"]["equity"],
        len(record["trades"]),
        len(record["articles"]),
        len(record["state"]["queue"][-1]),
    )
