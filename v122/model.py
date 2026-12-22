"""Causal features and a two-sided execution clock for the V12 core."""

import numpy as np
import pandas as pd

from v8 import ROOT
from v8.extension.rank import dated, pct
from v8.patient import OUT as PATIENT
from v122 import OUT
from v122.extract import FIELDS

BUSINESS, EVENT, EXCESS = 1, 2, 4
PARTS = ("business", "event", "excess")
WEIGHTS = (0.15, 0.10, 0.20)
BASE, FULL = "base", "full"
MODELS = {
    BASE
    if not f
    else FULL
    if f == 7
    else "_".join(k for b, k in enumerate(PARTS) if f & (1 << b)): f
    for f in sorted(range(8), key=lambda f: (f.bit_count(), f))
}
INPUTS = [
    OUT / "facts.parquet",
    OUT / "releases.parquet",
    PATIENT / "guidance.parquet",
    ROOT / "stock_earnings_history.parquet",
    ROOT / "stock_earning_calendar.parquet",
]


def business(d):
    d = d.copy()
    for k in ("start", "end", "filed"):
        d[k] = pd.to_datetime(d[k], errors="coerce")
    d["q"] = d.fp.map({"Q1": 1, "Q2": 2, "Q3": 3, "FY": 4})
    d["field"] = d.item.map(FIELDS)
    d["priority"] = d.item.map({x: i for i, x in enumerate(FIELDS)})
    duration = (d.end - d.start).dt.days + 1
    d = d[
        d.unit_type.eq(np.where(d.field.eq("eps"), "USD/shares", "USD"))
        & ((duration - 91.3 * d.q).abs() <= 16)
        & (d.filed - d.end).dt.days.between(1, 500)
        & np.isfinite(d.value)
        & ((d.form.eq("10-K") & d.q.eq(4)) | (d.form.eq("10-Q") & d.q.lt(4)))
    ].copy()
    keys = ["symbol", "accn", "filed", "q"]
    fields = ["sales", "income", "eps"]
    d = d.sort_values("priority").drop_duplicates(keys + ["end", "field"])
    x = (
        d.pivot(index=keys + ["end"], columns="field", values="value")
        .reindex(columns=fields)
        .reset_index()
    )
    lag = (x.filed - x.end).dt.days
    recent = x[lag <= 120]
    prior = x[lag >= 335]
    z = recent.merge(prior, on=keys, suffixes=("", "_prev"))
    z = (
        z[(z.end - z.end_prev).dt.days.between(350, 380)]
        .sort_values(["symbol", "end", "filed", "accn"])
        .drop_duplicates(["symbol", "end"])
        .copy()
    )
    for k in ("sales", "eps"):
        change = z[k] / z[k + "_prev"].where(z[k + "_prev"] > 0) - 1
        z[k + "_growth"] = change.where(change.abs() <= 3)
    g = z.groupby("symbol")
    prev = g.filed.shift()
    ok = (
        (z.end - g.end.shift()).dt.days.between(75, 105)
        & ((z.q - g.q.shift()) % 4 == 1)
        & (z.filed > prev)
    )
    z["prior_filed"] = prev.where(ok)
    z["margin_change"] = z.income / z.sales.where(
        z.sales > 0
    ) - z.income_prev / z.sales_prev.where(z.sales_prev > 0)
    for k in ("sales", "eps"):
        z[k + "_accel"] = g[k + "_growth"].diff().where(ok)
    values = (
        z[["sales_accel", "eps_accel", "margin_change"]]
        .div([0.15, 0.30, 0.05])
        .clip(-1, 1)
    )
    z["score"] = 50 + 50 * values.mean(axis=1).where(values.count(axis=1) >= 2)
    return z.dropna(subset=["score"]).rename(columns={"filed": "date"})


def releases(eps, calendar):
    fields = ["symbol", "period"]
    calendar = calendar.assign(
        period=pd.to_datetime(calendar.fiscal_quarter_ending, errors="coerce"),
        release=pd.to_datetime(calendar.report_date, errors="coerce"),
    )
    eps = eps.assign(
        period=pd.to_datetime(eps.quarter, errors="coerce"),
        snapshot=pd.to_datetime(eps.report_date, errors="coerce"),
    )
    z = eps.drop_duplicates(fields, keep=False).merge(
        calendar.drop_duplicates(fields, keep=False)[fields + ["release"]], on=fields
    )
    z["date"] = z.snapshot
    z["actual"] = pd.to_numeric(z.eps_actual, errors="coerce")
    z["estimate"] = pd.to_numeric(z.eps_estimate, errors="coerce")
    return z[
        (z.release - z.period).dt.days.between(1, 120)
        & (z.snapshot - z.release).dt.days.between(0, 41)
        & z.actual.notna()
        & (z.estimate.abs() >= 0.05)
    ].copy()


def excess(p):
    # Current sector mapped to the entire trailing window. Never use a future sector.
    sectors = np.array([p.names.index(k) if k in p.names else p.spy for k in p.labels])
    groups = sectors[p.groups]
    good = p.valid & (groups != p.spy)
    result = np.zeros_like(p.returns, dtype=np.float32)
    r = np.asarray(p.returns, dtype=np.float64)
    for window in (63, 126):
        for bench in (p.spy, None):
            score = np.full_like(result, np.nan)
            for j in (
                [bench] if bench is not None else np.unique(sectors[sectors != p.spy])
            ):
                ids = (
                    np.arange(r.shape[1])
                    if bench is not None
                    else np.flatnonzero((groups == j).any(axis=0))
                )
                diff = pd.DataFrame(r[:, ids] - r[:, [j]])
                roll = diff.rolling(window, min_periods=window)
                ratio = (roll.mean() / roll.std().replace(0, np.nan)).to_numpy()
                if bench is None:
                    ratio[groups[:, ids] != j] = np.nan
                score[:, ids] = np.where(np.isfinite(ratio), ratio, score[:, ids])
            result += pct(score, good) * 0.25
    return result


def archive(p, z, name, life):
    z = z[z.symbol.isin(p.names) & z.score.notna()].sort_values("date").copy()
    ix = p.dates.searchsorted(z.date, side="right")
    z = z[(ix > 0) & (ix < len(p.dates))].copy()
    z["available"] = p.dates[p.dates.searchsorted(z.date, side="right")]
    if not (z.available > z.date).all():
        raise ValueError("noncausal event")
    z.to_parquet(OUT / (name + ".parquet"), index=False)
    print(name, len(z), z.date.min(), z.date.max(), flush=True)
    return dated(p, z.groupby(["symbol", "date"], as_index=False).score.mean(), life, 1)


def features(p):
    d, news, guidance, eps, calendar = map(pd.read_parquet, INPUTS)
    np.save(OUT / "business.npy", archive(p, business(d), "filings", 95))
    guidance = guidance[
        guidance.previous_date.isna() | (guidance.previous_date < guidance.date)
    ].copy()
    event = archive(p, guidance, "guidance", 42)
    numbers = pd.concat([news, releases(eps, calendar)], ignore_index=True)
    numbers["score"] = 50 + 50 * (
        (numbers.actual - numbers.estimate) / numbers.estimate.abs() / 0.10
    ).clip(-1, 1)
    actual = archive(p, numbers, "surprises", 42)
    np.save(OUT / "guidance.npy", event)
    np.save(OUT / "surprises.npy", actual)
    np.save(
        OUT / "event.npy",
        np.where(
            np.isfinite(actual) & np.isfinite(event),
            (actual + event) / 2,
            np.fmax(actual, event),
        ),
    )
    np.save(OUT / "excess.npy", excess(p))


def load_features():
    return {
        k: np.load(OUT / (k + ".npy"), mmap_mode="r")
        for k in (*PARTS, "surprises", "guidance")
    }


def blend(rank, data, flags):
    if not flags:
        return rank
    result = rank.copy()
    for i, k in enumerate(PARTS):
        if flags & (1 << i):
            result += np.where(np.isfinite(data[k]), WEIGHTS[i] * (data[k] - rank), 0)
    return result


def schedule(state, spy, buy, sell):
    """Mixed lags use a 2-session queue. Promote one side to next close."""
    if buy == sell:
        return 0
    queue = state["queue"]
    if len(queue) == 1:
        queue.insert(0, {})
    early, later = queue
    blocked = 0
    open_slots = 8 - sum(j != spy for j in state["held"])
    for j, (qty, why, _) in list(later.items()):
        if (buy if qty > 0 else sell) == 2:
            continue
        if j in early:
            raise ValueError("duplicate pending order")
        if qty > 0 and j != spy and j not in state["held"]:
            if open_slots == 0:
                del later[j]
                blocked += 1
                continue
            open_slots -= 1
        early[j] = later.pop(j)
    return blocked


def enforce_slots(state, due, spy, quotes):
    """Fill-time check only. A missing sale quote leaves the holding in the book."""
    held = state["held"]
    used = sum(j != spy for j in held)
    if not any(j != spy and q > 0 and j not in held for j, (q, _, _) in due.items()):
        return []
    for j, (qty, _, _) in due.items():
        if (
            j != spy
            and j in held
            and qty <= -held[j]["qty"]
            and np.isfinite(quotes[j])
            and quotes[j] > 0
        ):
            used -= 1
    rejected = []
    for j, (qty, _, _) in sorted(due.items(), key=lambda item: item[1][0]):
        if (
            j == spy
            or qty <= 0
            or j in held
            or not np.isfinite(quotes[j])
            or quotes[j] <= 0
        ):
            continue
        if used >= 8:
            rejected.append(j)
            del due[j]
        else:
            used += 1
    return rejected
