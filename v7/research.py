"""V7 costed experiments, including exploratory leaders and monthly rules."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from market_data.news import _classify_headline
from strategy.trend_scanner import ScannerConfig, simulate_portfolio
from v7 import ROOT, SYMBOLS
from v7.engine import Rules, advance, book
from v7.evidence import historical
from v7.prices import load
from v7.signals import build

BASE = Rules()
LEADERS = replace(BASE, mode="leaders", regime=False, trail=8.0, risk=0.01, threshold=70.0)
MONTHLY = replace(LEADERS, mode="monthly")
CASES = {
    "V7 price": BASE,
    "double costs": replace(BASE, fee=0.002, slip=0.001),
    "no regime": replace(BASE, regime=False),
    "momentum": replace(BASE, mode="momentum", regime=False),
    "breakout": replace(BASE, mode="breakout"),
    "pullback": replace(BASE, mode="pullback"),
    "rotation": replace(BASE, mode="rotation"),
    "partial": replace(BASE, partial=True),
    "3 ATR": replace(BASE, trail=3.0),
    "5 ATR": replace(BASE, trail=5.0),
    "threshold 75": replace(BASE, threshold=75.0),
    "threshold 85": replace(BASE, threshold=85.0),
    "leaders": LEADERS,
    "leaders stress": replace(LEADERS, fee=0.002, slip=0.001),
    "no costs": replace(BASE, fee=0.0, slip=0.0),
    "monthly": MONTHLY,
    "monthly stress": replace(MONTHLY, fee=0.002, slip=0.001),
}


def metrics(curve, spy, trades=None):
    daily = curve.pct_change().dropna()
    b = spy.pct_change().reindex(daily.index)
    beta = daily.cov(b) / b.var() if b.var() else 0
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    ratio = curve.iloc[-1] / curve.iloc[0]
    downside = np.sqrt(daily.clip(upper=0).pow(2).mean())
    r = {
        "net": 100 * (ratio - 1),
        "cagr": 100 * (ratio ** (1 / years) - 1),
        "drawdown": 100 * (curve / curve.cummax() - 1).min(),
        "beta": beta,
        "alpha": 25200 * (daily - beta * b).mean(),
        "sharpe": np.sqrt(252) * daily.mean() / daily.std() if daily.std() else 0.0,
        "sortino": np.sqrt(252) * daily.mean() / downside if downside else None,
    }
    if trades is not None:
        closed = [t["total_pnl"] for t in trades if t.get("closed")]
        wins, losses = [x for x in closed if x > 0], [x for x in closed if x < 0]
        r.update(
            trades=len(closed),
            win_rate=100 * len(wins) / len(closed) if closed else None,
            average_win=np.mean(wins) if wins else None,
            average_loss=np.mean(losses) if losses else None,
            profit_factor=-sum(wins) / sum(losses) if losses else None,
            expectancy=np.mean(closed) if closed else None,
            fees=sum(t["fee"] for t in trades),
            slippage=sum(t["slippage"] for t in trades),
            turnover=sum(t["qty"] * t["fill"] for t in trades) / curve.mean() / years,
        )
    return {k: round(float(v), 5) if v is not None and np.isfinite(v) else None for k, v in r.items()}


def archive(panel, path):
    news = {}
    for r in json.loads(path.read_text(encoding="utf8")):
        # Archive contains dates only. Defer until the next trading day's close.
        date = pd.Timestamp(r["Publishdate"])
        i = int(panel.dates.searchsorted(date, side="right"))
        if i >= len(panel.dates) or (panel.dates[i] - date).days > 3:
            continue
        record = news.setdefault(i, {}).setdefault(r["symbol"], {"news": 50})
        record["news"] = max(0, min(100, record["news"] + 15 * _classify_headline(r["Title"])[1]))
    return news


def replay(panel, dates, rules, financial=None, headlines=None, liquidate=False):
    state = book()
    trades, equity, cash = [], [], []
    for i in panel.dates.get_indexer(dates):
        if i < 0:
            raise ValueError("unknown session")
        result = advance(
            panel,
            i,
            state,
            rules,
            fundamentals=financial,
            detailed=False,
            evidence=headlines.get(i, {}) if headlines is not None else None,
        )
        equity.append(result["equity"])
        cash.append(result["cash"])
        trades.extend(result["trades"])
    if liquidate:
        equity[-1] = cash[-1] + (equity[-1] - cash[-1]) * (1 - rules.slip) * (1 - rules.fee)
    return pd.Series(equity, index=dates), trades, np.mean(1 - np.array(cash) / equity) * 100


def uncertainty(curve, spy):
    # Paired 20-session circular block bootstrap. Preserves shared market shocks.
    rng = np.random.default_rng(703)
    x = pd.concat([curve, spy], axis=1).pct_change().dropna().to_numpy()
    starts = rng.integers(0, len(x), (1000, (len(x) + 19) // 20))
    indexes = ((starts[:, :, None] + np.arange(20)) % len(x)).reshape(1000, -1)[:, : len(x)]
    spread = (x[:, 0] - x[:, 1])[indexes].mean(axis=1) * 25200
    return {
        "annual_mean_spread_p05_p50_p95": np.percentile(spread, [5, 50, 95]).tolist(),
        "positive_share": float(np.mean(spread > 0)),
    }


def run(end):
    frames = load(end)
    out = ROOT / "research" / end
    out.mkdir(exist_ok=True, parents=True)
    if len(frames) < 100 or frames["SPY"].index[-1] != pd.Timestamp(end):
        raise ValueError("incomplete research input")
    reference = frames["SPY"].index
    excluded = [
        s
        for s in SYMBOLS
        if s not in frames
        or len(frames[s]) < 253
        or not frames[s].index.equals(reference[reference >= frames[s].index[0]])
    ]
    frames = {t: f for t, f in frames.items() if t not in excluded}
    panel = build(frames)
    prices = pd.DataFrame({s: d.Close for s, d in frames.items()})
    digest = hashlib.sha256()
    for t in panel.names:
        digest.update(t.encode())
        digest.update(pd.util.hash_pandas_object(frames[t], index=True).values.tobytes())
    report = {
        "data_hash": digest.hexdigest(),
        "excluded": excluded,
        "symbols": panel.names,
        "rules": {k: asdict(v) for k, v in CASES.items()},
        "windows": {},
    }
    path = ROOT / "equitai.csv"
    pit = historical(panel, path) if path.exists() else None
    news_path = ROOT / "archive.json"
    news = archive(panel, news_path) if news_path.exists() else None
    if news is not None:
        report["headline_hash"] = hashlib.sha256(news_path.read_bytes()).hexdigest()
    if pit is not None:
        report["factor_hash"] = hashlib.sha256(path.read_bytes()).hexdigest()
    for label, start, until in [
        ("full", "2015-01-01", end),
        ("factors", "2018-01-01", "2023-12-31"),
        ("test", "2024-01-01", end),
        ("trial", "2026-09-18", end),
    ]:
        dates = panel.dates[(panel.dates >= start) & (panel.dates <= until)]
        if len(dates) < 40:
            continue
        normalized = prices.loc[dates].loc[:, prices.loc[dates[0]].notna()]
        normalized = normalized / normalized.iloc[0] * 10000
        curves = {"SPY": normalized.SPY, "QQQ": normalized.QQQ, "equal": normalized.mean(axis=1)}
        spy = curves["SPY"]
        summary = {k: metrics(c, spy) for k, c in curves.items()}
        choices = (
            dict(CASES)
            if label in ("full", "test")
            else {"V7 price": BASE, "leaders": LEADERS, "monthly": MONTHLY}
        )
        if label == "factors" and pit is not None:
            choices.update(
                {
                    "V7 proxy": BASE,
                    "quality proxy": replace(BASE, mode="quality"),
                    "leaders proxy": LEADERS,
                }
            )
            if news is not None:
                choices.update({"V7 news proxy": BASE, "leaders news proxy": LEADERS})
                report["news_symbol_days"] = sum(
                    len(v) for i, v in news.items() if panel.dates[i] in dates
                )
        for name, rules in choices.items():
            series, trades, exposure = replay(
                panel, dates, rules, pit if "proxy" in name else None, news if "news" in name else None
            )
            curves[name] = series
            summary[name] = dict(**metrics(series, spy, trades), exposure=round(exposure, 3))
            if name in ("V7 price", "leaders", "monthly") or "proxy" in name:
                for trade in trades:
                    if trade["action"] == "SELL":
                        j = panel.names.index(trade["ticker"])
                        i = int(panel.dates.get_loc(trade["date"]))
                        for horizon in (5, 20):
                            # Post-exit diagnostic only, bounded by this evaluation window.
                            if i + horizon < len(panel.dates) and panel.dates[i + horizon] <= dates[-1]:
                                trade[f"after_{horizon}d"] = float(
                                    panel.Close[i + horizon, j] / trade["fill"] - 1
                                )
                (out / f"{label}-{name}.json").write_text(
                    json.dumps(trades, allow_nan=False), encoding="utf8"
                )
            print(label, name, summary[name]["net"], summary[name]["drawdown"], flush=True)
        if label in ("full", "test", "trial"):
            # Preserve legacy rules on the same price universe. Known ordering caveat in old simulator.
            legacy, _ = simulate_portfolio(
                frames, ScannerConfig("ma_10_50", 5.0, 10), dates[0], dates[-1]
            )
            curves["old scanner"] = legacy.equity.reindex(dates)
            summary["old scanner"] = metrics(curves["old scanner"], spy)
        df = pd.DataFrame(curves)
        df.to_csv(out / f"{label}.csv", float_format="%.6f")
        report["windows"][label] = {
            "start": str(dates[0].date()),
            "end": str(dates[-1].date()),
            "sessions": len(dates),
            "results": summary,
            "bootstrap": uncertainty(curves["V7 price"], spy),
        }
        if label == "full":
            annual, folds = {}, []
            for year in range(2016, dates[-1].year + 1):
                # One continuous path; yearly windows include the previous close.
                block = df.loc[: str(year)].loc[str(year - 1) :]
                block = pd.concat([block.loc[str(year - 1)].tail(1), block.loc[str(year)]])
                annual[year] = ((block.iloc[-1] / block.iloc[0] - 1) * 100).round(3).to_dict()
                if year >= 2019:
                    # Walk-forward model selection. Benchmark and selected account
                    # restart together each year. Liquidate at fold boundary with costs.
                    candidates = ["V7 price", "breakout", "pullback", "rotation", "momentum"]
                    train = df[candidates].loc[str(year - 4) : str(year - 1)].pct_change().dropna()
                    winner = (train.mean() / train.std()).idxmax()
                    window = block.index
                    series, _, _ = replay(panel, window, CASES[winner], liquidate=True)
                    folds.append(
                        {
                            "year": year,
                            "selected": winner,
                            "net": 100 * (series.iloc[-1] / 10000 - 1),
                            "spy": annual[year]["SPY"],
                        }
                    )
            report["annual"] = annual
            report["walk_forward"] = folds
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", required=True)
    run(parser.parse_args().end)
