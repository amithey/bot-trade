"""Compare research configurations with a separate book per run."""

from copy import copy
from dataclasses import replace

import numpy as np
import pandas as pd

from v7.research import uncertainty
from v8.engine import CASES, PRO, book, scores, step
from v8.extension import OUT
from v8.extension.macro import overlay
from v8.extension.rank import enrich, learn, price, sources, technical
from v8.extension.settlement import Ledger, reconcile
from v8.panel import read
from v8.research import stats

PATIENT = CASES["8.11 Patient"]
PLAIN = replace(PATIENT, finance=False, eps=False, news=False)


def compare(panel, start, terms, variants):
    dates = panel.dates
    idx = np.flatnonzero(dates.year >= start)
    spy = pd.Series(panel.c[idx, panel.spy].astype(float), index=dates[idx])
    spy = 10000 * spy / spy.iloc[0]
    curves = {"SPY": spy}
    summary = {"SPY": stats(spy, spy)}
    actions = []
    for name, (rules, score, stress, use_terms) in variants.items():
        p = copy(panel)
        if score is not None:
            p.extension_score = score
        if stress is not None:
            p.macro_stress = stress
        ledger = Ledger(
            terms if use_terms else {}, haircut=0.05 if use_terms == "stress" else 0
        )
        state = book()
        trades = []
        data = []
        for i in idx:
            trades.extend(step(p, i, state, rules, settlements=ledger))
            data.append([state["equity"], state["cash"]])
        account = pd.DataFrame(data, index=spy.index, columns=["equity", "cash"])
        pnl = sum(t["pnl"] for t in trades) + sum(
            h["qty"] * (h["mark"] - h["entry"]) for h in state["held"].values()
        )
        if abs(10000 + pnl - state["equity"]) > 1e-5:
            raise ValueError("P&L mismatch")
        curves[name] = account.equity
        result = stats(account.equity, spy, trades, account)
        result["unresolved"] = sum(a["method"] == "fallback" for a in ledger.rows)
        result["costs"] = round(result["fees"] + result["slippage"], 2)
        result["final"] = round(state["equity"], 2)
        summary[name] = result
        print(
            start,
            name,
            round(result["net"], 2),
            round(result["drawdown"], 2),
            result["unresolved"],
            flush=True,
        )
        actions.extend({"start": start, "model": name, **a} for a in ledger.rows)
    focus = "Rank" if start == 1996 else "Full"
    summary[focus].update(
        dict(
            zip(
                ["spread05", "spread50", "spread95"],
                uncertainty(curves[focus], spy)["annual_mean_spread_p05_p50_p95"],
            )
        )
    )
    table = pd.DataFrame(summary).T.rename_axis("model")
    table.loc["SPY", "final"] = spy.iloc[-1]
    table.to_csv(OUT / f"metrics-{start}.csv")
    pd.DataFrame(curves).to_csv(OUT / f"equity-{start}.csv", index_label="date")
    pd.DataFrame(actions).to_csv(OUT / f"actions-{start}.csv", index=False)
    return table


def gate(df):
    return all(
        df.loc["Rank" + suffix, "net"]
        > max(df.loc["Patient" + suffix, "net"], df.loc["SPY", "net"])
        and df.loc["Rank" + suffix, "drawdown"] >= df.loc["SPY", "drawdown"]
        for suffix in ("", " 2x")
    )


def study(test=True):
    terms = reconcile()
    if test:
        p = read("holdout")
        score = price(technical(p))
        variants = {
            "Patient": (PATIENT, None, None, True),
            "Rank": (PLAIN, score, None, True),
        }
        variants["Rank haircut"] = (PLAIN, score, None, "stress")
        variants["Patient haircut"] = (PATIENT, None, None, "stress")
        for name, (r, s, m, t) in list(variants.items()):
            if t == "stress":
                continue
            for label, params in [
                (" 2x", {"cost": 2}),
                (" loss", {"recovery": 0}),
                (" mark", {"recovery": 1}),
            ]:
                variants[name + label] = (replace(r, **params), s, m, t)
        df = compare(p, 1996, terms, variants)
        print("Pass", gate(df), flush=True)
        return
    p = read("continuous")
    fields = technical(p)
    score = price(fields)
    extras = sources(p)
    augmented = enrich(score, extras)
    ml, audit = learn(p, {**fields, **extras}, augmented)
    audit.to_csv(OUT / "training.csv", index=False)
    macro = overlay(p.dates)
    macro.to_csv(OUT / "macro.csv", index_label="date")
    stress = macro.stress.to_numpy()
    coverage = []
    for year in range(2000, 2027):
        rows = p.dates.year == year
        coverage.append(
            {
                "year": year,
                "stress": int(stress[rows].sum()),
                "valid": int(p.valid[rows].sum()),
                **{
                    k: round(100 * np.isfinite(v[rows]).sum() / p.valid[rows].sum(), 2)
                    for k, v in extras.items()
                },
            }
        )
    pd.DataFrame(coverage).to_csv(OUT / "coverage.csv", index=False)
    variants = {
        "Pro original": (PRO, None, None, False),
        "Pro": (PRO, None, None, True),
        "Patient original": (PATIENT, None, None, False),
        "Patient": (PATIENT, None, None, True),
        "Patient price": (PLAIN, None, None, True),
        "Rank": (PLAIN, score, None, True),
        "Rank + financial": (
            PLAIN,
            enrich(score, {"financial": extras["financial"]}),
            None,
            True,
        ),
        "Rank + financial + news": (
            PLAIN,
            enrich(score, {k: extras[k] for k in ("financial", "news")}),
            None,
            True,
        ),
        "Enriched": (PLAIN, augmented, None, True),
        "Macro": (PLAIN, augmented, stress, True),
        "Ridge": (PLAIN, ml, None, True),
        "Full": (PLAIN, ml, stress, True),
    }
    for name in ("Patient", "Full", "Enriched"):
        r, s, m, t = variants[name]
        for label, params in [
            (" 2x", {"cost": 2}),
            (" loss", {"recovery": 0}),
            (" mark", {"recovery": 1}),
            (" no cost", {"cost": 0}),
        ]:
            variants[name + label] = (replace(r, **params), s, m, t)
    for name in ("Patient", "Full"):
        r, s, m, _ = variants[name]
        variants[name + " haircut"] = (r, s, m, "stress")
    # Post-hoc controls. Retain the established rank, swap evidence only.
    prior = np.array([scores(p, i, PLAIN) for i in range(len(p.dates))])
    variants["Patient + filings"] = (
        PLAIN,
        enrich(prior, {"financial": extras["financial"]}),
        None,
        True,
    )
    variants["Patient + sources"] = (PLAIN, enrich(prior, extras), None, True)
    combined = extras.copy()
    combined["news"] = np.where(
        np.isfinite(p.earnings),
        p.earnings,
        np.where(np.isfinite(p.news), p.news, extras["news"]),
    )
    combined["financial"] = np.where(
        np.isfinite(extras["financial"]),
        extras["financial"],
        (p.quality + p.growth) / 2,
    )
    variants["Patient + archives"] = (PLAIN, enrich(prior, combined), None, True)
    for start in (2000, 2015, 2024):
        compare(p, start, terms, variants)


if __name__ == "__main__":
    study()
    study(False)
