"""Exploratory comparisons. Rolling selection uses only prior returns."""

import argparse
import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from v7 import ROOT as V7
from v7.research import metrics, uncertainty
from v8 import END, ROOT
from v8.engine import CASES, PRO, STYLES, book, scores, step
from v8.panel import read

EXTRAS = {
    "No factors": replace(PRO, finance=False),
    "No news": replace(PRO, news=False, eps=False),
    "No EPS": replace(PRO, eps=False),
    "No headlines": replace(PRO, news=False),
    "No regime": replace(PRO, dynamic=False),
    "Core 0": replace(PRO, core=0),
    "Patient last mark": replace(CASES["8.11 Patient"], recovery=1),
    "Core 70": replace(PRO, core=0.7),
    "Core 70 quarterly": replace(PRO, core=0.7, dynamic=False, interval=3),
    "Patient 2x costs": replace(CASES["8.11 Patient"], cost=2),
    "Patient total loss": replace(CASES["8.11 Patient"], recovery=0),
    "Patient price only": replace(
        CASES["8.11 Patient"], finance=False, news=False, eps=False
    ),
    "2x costs": replace(PRO, cost=2),
    "No costs": replace(PRO, cost=0),
    "1 day late": replace(PRO, delay=2),
    "Total loss": replace(PRO, recovery=0),
    "Last mark": replace(PRO, recovery=1),
    "Partial": replace(PRO, trim=True),
    "55 floor": replace(PRO, threshold=55),
    "65 floor": replace(PRO, threshold=65),
    **{k: replace(PRO, sizing=k) for k in ("vol", "score", "minvar", "risk", "hrp")},
    **{k: replace(PRO, profile=k) for k in ("Aggressive", "Conservative")},
    **{k: v for k, v in STYLES.items() if v not in CASES.values()},
}
WINDOWS = {
    "continuous": ("continuous", "2000-01-01", "2026-11-30"),
    "fixed": ("fixed", "2015-01-01", END),
    "recent": ("recent", "2015-01-01", "2026-11-30"),
    "early": ("early", "2000-01-01", "2014-12-31"),
    "factors": ("recent", "2018-01-01", "2023-12-31"),
    "control": ("fixed", "2015-01-01", "2026-11-30"),
    "late": ("recent", "2024-01-01", "2026-11-30"),
    "surprises": ("recent", "2025-07-01", "2026-07-24"),
}


def run(p, idx, r):
    state = book()
    log = []
    data = []
    for i in idx:
        log.extend(step(p, i, state, r))
        data.append(
            [state["equity"], state["cash"], state["budget"], len(state["held"])]
        )
    return (
        pd.DataFrame(
            data, index=p.dates[idx], columns=["equity", "cash", "budget", "positions"]
        ),
        log,
        state,
    )


def stats(curve, spy, trades=None, account=None):
    s = metrics(curve, spy, trades)
    underwater = curve < curve.cummax()
    s["underwater_days"] = int(underwater.groupby((~underwater).cumsum()).sum().max())
    s["excess"] = round(s["net"] - 100 * (spy.iloc[-1] / spy.iloc[0] - 1), 3)
    if account is not None:
        s["exposure"] = round(100 * (1 - account.cash / account.equity).mean(), 2)
        s["settlements"] = sum(t["reason"] == "missing settlement" for t in trades)
    return s


def deciles(p, idx):
    rows = []
    for i in idx[::21]:
        s = scores(p, i, PRO)
        valid = p.valid[i] & np.isfinite(s)
        if valid.sum() < 10:
            continue
        groups = pd.qcut(
            pd.Series(s[valid]).rank(method="first"), 10, labels=False
        ).to_numpy()
        for n in [5, 20, 60, 120]:
            if i + n + 1 > idx[-1]:
                continue
            entry = p.o[i + 1, valid]
            end = p.c[i + n + 1, valid]
            missing = ~np.isfinite(end)
            last = end.copy()
            if missing.any():
                path = p.c[i + 1 : i + n + 2, valid][:, missing]
                available = np.isfinite(path)
                offset = np.argmax(available[::-1], axis=0)
                last[missing] = path[::-1][offset, np.arange(path.shape[1])]
            ret = np.where(missing, last * PRO.recovery, end) / entry - 1
            for d in range(10):
                mask = (groups == d) & np.isfinite(entry)
                selected = ret[mask]
                if len(selected):
                    rows.append(
                        (
                            n,
                            d + 1,
                            selected.mean() * 100,
                            len(selected),
                            100 * missing[mask].mean(),
                            np.where(missing[mask], -1, selected).mean() * 100,
                        )
                    )
    return (
        pd.DataFrame(
            rows,
            columns=[
                "days",
                "decile",
                "mean_pct",
                "count",
                "missing_pct",
                "total_loss_pct",
            ],
        )
        .groupby(["days", "decile"])
        .agg(
            {
                "mean_pct": "mean",
                "count": "sum",
                "missing_pct": "mean",
                "total_loss_pct": "mean",
            }
        )
        .reset_index()
    )


def walk(p, df):
    folds = []
    for year in range(df.index[0].year + 4, df.index[-1].year + 1):
        train = df[list(CASES)].loc[str(year - 4) : str(year - 1)].pct_change().dropna()
        name = (train.mean() / train.std()).idxmax()
        block = df.loc[str(year)]
        idx = p.dates.get_indexer(block.index)
        _daily, _, s = run(p, np.r_[idx[0] - 1, idx], CASES[name])
        final = s["cash"] + (s["equity"] - s["cash"]) * 0.999 * 0.9995
        folds.append(
            {
                "year": year,
                "model": name,
                "net": (final / 10000 - 1) * 100,
                "spy": (block.SPY.iloc[-1] / df.SPY.shift().loc[block.index[0]] - 1)
                * 100,
            }
        )
    return folds


def evaluate(window):
    tag, start, end = WINDOWS[window]
    p = read(tag)
    if window == "control":
        p.o = p.c
    idx = np.flatnonzero((p.dates >= start) & (p.dates <= end))
    dates = p.dates[idx]
    folder = ROOT / "results" / window
    folder.mkdir(parents=True, exist_ok=True)
    choices = {**CASES, **EXTRAS}
    curves = {}
    for j in (p.spy, p.qqq):
        series = pd.Series(p.c[idx, j].astype(float), index=dates)
        curves[p.names[j]] = series / series.iloc[0] * 10000
    if window == "fixed":
        base = pd.read_csv(
            V7 / "research" / END / "full.csv", index_col=0, parse_dates=True
        )
        if not base.index.equals(dates) or not np.allclose(
            base.SPY, curves["SPY"], rtol=1e-5
        ):
            raise ValueError("benchmark mismatch")
        for key in ["leaders", "equal", "V7 price", "old scanner"]:
            curves[key] = base[key]
    spy = curves["SPY"]
    summary = {k: stats(s, spy) for k, s in curves.items()}
    members = p.member[idx]
    report = {
        "start": str(dates[0].date()),
        "end": str(dates[-1].date()),
        "sessions": len(dates),
        "members": int(members.any(axis=0).sum()),
        "former": int((members.any(axis=0) & ~members[-1]).sum()),
        "member_days": int(members.sum()),
        "missing": int((members & ~np.isfinite(p.c[idx])).sum()),
        "valid": int(p.valid[idx].sum()),
        "coverage": {
            k: int((p.valid[idx] & np.isfinite(getattr(p, k)[idx])).sum())
            for k in ["growth", "quality", "value", "news", "earnings"]
        },
        "cases": {k: asdict(r) for k, r in choices.items()},
        "results": summary,
    }
    for name, r in choices.items():
        account, trades, _state = run(p, idx, r)
        curves[name] = account.equity
        summary[name] = stats(account.equity, spy, trades, account)
        if name == "8.10 Pro":
            report["bootstrap"] = uncertainty(account.equity, spy)
            exposure = (1 - account.cash / account.equity).shift().fillna(0)
            match = (1 + spy.pct_change().fillna(0) * exposure).cumprod() * 10000
            curves["Matched SPY"] = match
            summary["Matched SPY"] = stats(match, spy)
            account.to_csv(folder / "account.csv")
            pd.DataFrame(trades).to_csv(folder / "trades.csv", index=False)
            report["former_traded"] = sorted(
                {
                    t["ticker"]
                    for t in trades
                    if not members[-1, p.names.index(t["ticker"])]
                    and t["ticker"] != "SPY"
                }
            )
        if name in CASES:
            print(
                window,
                name,
                summary[name]["net"],
                summary[name]["drawdown"],
                flush=True,
            )
    df = pd.DataFrame(curves)
    df.to_csv(folder / "curves.csv")
    report["walk"] = walk(p, df)
    yearly = df.resample(pd.offsets.YearEnd()).last()
    yearly = yearly.div(yearly.shift().fillna(10000)).sub(1).mul(100)
    yearly.index = yearly.index.year
    yearly.to_csv(folder / "annual.csv")
    deciles(p, idx).to_csv(folder / "deciles.csv", index=False)
    (folder / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )
    print(
        window,
        "best",
        max(summary, key=lambda k: summary[k]["net"]),
        "SPY",
        summary["SPY"]["net"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("windows", nargs="*", default=list(WINDOWS))
    for key in parser.parse_args().windows:
        evaluate(key)
