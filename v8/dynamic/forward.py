"""Append-only research observations. No broker, scheduling, or account access."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pandas_market_calendars as mc

from v8 import ROOT
from v8.dynamic import OUT
from v8.dynamic.model import FULL, NAMES, advance, leaders, setup
from v8.dynamic.prices import capture, universe
from v8.engine import book
from v8.panel import FUNDS, build_panel, read

JOURNAL = OUT / "observations"
# First snapshot predates the JSON key normalization fix. Its contents and
# timestamp must remain immutable. Only this exact parent may transition.
FIRST = "0967a717b2d2c223a5c2a3c69b3ce8a876ee7921ba54e7e22143c69e9fa96c39"


def digest(payload):
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def version():
    module = Path(__file__).resolve().parent
    files = [module / name for name in ("model.py", "prices.py", "forward.py")]
    files += [
        module.parent / name
        for name in ("engine.py", "panel.py", "patient/model.py", "extension/replay.py")
    ]
    files.append(module.parents[1] / "docs" / "v84-protocol.md")
    return digest([hashlib.sha256(path.read_bytes()).hexdigest() for path in files])


def verify(folder=JOURNAL):
    prev = None
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf8"))
        for result in row["payload"]["results"].values():
            restore(result["book"])
        if (
            path.stem != row["day"]
            or digest(row["payload"]) != row["hash"]
            or row["payload"]["day"] != row["day"]
        ):
            raise ValueError("observation changed")
        if row["payload"]["previous"] != (prev["hash"] if prev else None):
            raise ValueError("broken chain")
        prev = row
    return prev


def save(folder, payload):
    folder.mkdir(exist_ok=True, parents=True)
    doc = {"day": payload["day"], "payload": payload, "hash": digest(payload)}
    with (folder / (doc["day"] + ".json")).open("x", encoding="utf8") as f:
        json.dump(doc, f, allow_nan=False)


def schedule(now):
    calendar = mc.get_calendar("NYSE").schedule(
        "2026-11-30", now.date() + pd.Timedelta(days=10)
    )
    complete = calendar[calendar.market_close + pd.Timedelta(minutes=15) <= now]
    if not len(complete) or now >= calendar.market_close.iloc[len(complete)]:
        raise ValueError("wait for a confirmed close")
    return complete.index, calendar.market_close.iloc[len(complete)]


def restore(d):
    for k in ("held", "cool"):
        d[k] = {int(j): h for j, h in d[k].items()}
    d["queue"] = [{int(j): x for j, x in q.items()} for q in d["queue"]]
    return d


def observe():
    now = datetime.now(timezone.utc)
    dates, deadline = schedule(now)
    day = str(dates[-1].date())
    prev = verify()
    if prev and prev["day"] == day:
        print("Already recorded", day)
        return
    names = universe()
    signature = version()
    if prev and (
        prev["day"] != str(dates[-2].date())
        or (prev["payload"]["version"] != signature and prev["hash"] != FIRST)
        or prev["payload"]["names"] != names
    ):
        raise ValueError("missed session, changed model or universe")
    if capture(day):
        raise ValueError("incomplete latest snapshot")
    folder = OUT / "quotes" / day
    quotes = pd.DataFrame(
        {s: pd.read_parquet(folder / (s + ".parquet")).adjusted for s in names}
    )
    if (
        not quotes.index.equals(dates)
        or not np.isfinite(quotes.values).all()
        or not (quotes > 0).all().all()
    ):
        raise ValueError("invalid session alignment")
    if prev:
        # Only the new daily total return is used, even after vendor revisions.
        old = prev["payload"]["observations"]
        new = np.array(old[-1]) * (quotes.iloc[-1] / quotes.iloc[-2]).to_numpy()
        values = old + [new.tolist()]
    else:
        values = quotes.values.tolist()
    panel = read("continuous")
    cols = [panel.names.index(s) for s in names]
    base = pd.DataFrame(panel.c[-420:, cols], index=panel.dates[-420:], columns=names)
    anchor = base.iloc[-1]
    scale = anchor.fillna(pd.Series(values[0], index=names)) / np.array(values[0])
    continuation = pd.DataFrame(values, index=dates, columns=names) * scale
    # A missing anchor starts a new track with no prior eligibility.
    base.loc[:, anchor.isna()] = np.nan
    prices = pd.concat([base.iloc[:-1], continuation]).astype("float32")
    member = np.broadcast_to([s not in FUNDS for s in names], prices.shape)
    results = {}
    with TemporaryDirectory(dir=OUT) as temp:
        tag = Path(temp).relative_to(ROOT)
        build_panel(tag, day, prices, prices, member, None, False, False)
        p = read(tag)
        mask = leaders(p)
        for flags in (0, FULL):
            for cost in (1, 2):
                label = NAMES[flags] + (" 2x" if cost == 2 else "")
                state = (
                    restore(prev["payload"]["results"][label]["book"])
                    if prev
                    else book()
                )
                model, r = setup(p, flags, mask, cost)
                trades = advance(model, len(dates) + len(base) - 2, state, r, flags)
                planned = [
                    {"symbol": names[j], "units": v[0], "reason": v[1]}
                    for j, v in state["queue"][-1].items()
                ]
                results[label] = {
                    "book": state,
                    "simulated": trades,
                    "decisions": planned,
                }
                del model
        sectors = [s for s, on in zip(p.labels, mask[-1]) if on]
        del p
    seen = datetime.now(timezone.utc)
    if seen >= deadline:
        raise ValueError("decision arrived too late")
    ratio = values[-1][names.index("SPY")] / values[-2][names.index("SPY")]
    payload = {
        "previous": prev["hash"] if prev else None,
        "day": day,
        "timestamp": seen.isoformat(),
        "deadline": deadline.isoformat(),
        "version": signature,
        "names": names,
        "sectors": sectors,
        "observations": values,
        "results": results,
        "spy": prev["payload"]["spy"] * ratio if prev else 10000.0,
        "warmup": hashlib.sha256(base.to_numpy().tobytes()).hexdigest(),
    }
    if prev and prev["payload"]["warmup"] != payload["warmup"]:
        raise ValueError("warmup changed")
    save(JOURNAL, payload)
    print(
        day,
        seen,
        deadline,
        sectors,
        [(k, len(v["decisions"])) for k, v in results.items()],
    )
    verify()


if __name__ == "__main__":
    observe()
