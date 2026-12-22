"""Validate every simulation, export the historical dashboard and subperiods."""

from itertools import pairwise

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from v8.dynamic import OUT
from v8.patient.report import table
from v8.patient.view import WINDOWS


def gate(d):
    return all(
        d.loc["V8.4" + s, "net"]
        > max(d.loc["SPY", "net"], d.loc["Dynamic price" + s, "net"])
        and d.loc["V8.4" + s, "drawdown"] >= d.loc["SPY", "drawdown"]
        for s in ("", " 2x")
    )


def report():
    sections = []
    for y, label in WINDOWS.items():
        e = pd.read_csv(OUT / f"equity-{y}.csv", index_col=0, parse_dates=True)
        d = pd.read_csv(OUT / f"metrics-{y}.csv", index_col=0)
        if (
            not e.index.is_unique
            or not e.index.is_monotonic_increasing
            or d.unpriced.sum()
            or not np.isfinite(e.values).all()
        ):
            raise ValueError("invalid research series")
        np.testing.assert_allclose(e.iloc[-1][d.index], d.final)
        np.testing.assert_allclose(
            (e.iloc[-1][d.index] / 10000 - 1) * 100, d.net, atol=0.00001
        )
        np.testing.assert_allclose(
            (e / e.cummax() - 1).min()[d.index] * 100, d.drawdown, atol=0.00001
        )
        for suffix, tag in [("", ""), (" 2x", "-2x")]:
            daily = pd.read_csv(
                OUT / f"daily-{y}{tag}.csv", index_col=0, parse_dates=True
            )
            np.testing.assert_allclose(daily.equity, e["V8.4" + suffix])
            for key, bench in [("weight", "Exposure"), ("risk", "Beta")]:
                np.testing.assert_allclose(
                    daily[key].shift().iloc[1:] * e.SPY.pct_change().iloc[1:],
                    e[bench + suffix].pct_change().iloc[1:],
                    atol=1e-10,
                )
            trades = pd.read_csv(OUT / f"trades-{y}{tag}.csv")
            np.testing.assert_allclose(
                trades.fee.sum() + trades.slippage.sum(),
                d.loc["V8.4" + suffix, "costs"],
                atol=0.00002,
            )
        print(y, gate(d), d.trades.count())
        selected = [
            "SPY",
            "V8.4",
            "V8.4 2x",
            "Dynamic price 2x",
            "V8.4 late 2x",
            "Beta 2x",
            "Exposure 2x",
        ]
        fig = go.Figure()
        for n, color in zip(
            selected,
            [
                "#ffbc64",
                "#49dfbc",
                "#91acf9",
                "#cdb7f9",
                "#e191a8",
                "#78c9df",
                "#a0bf70",
            ],
        ):
            fig.add_scatter(
                x=e.index,
                y=e[n],
                name=n,
                line={"color": color, "width": 2.1},
                visible=True if n in selected[:3] else "legendonly",
                hovertemplate="$%{y:,.0f}<extra>" + n + "</extra>",
            )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#10232e",
            plot_bgcolor="#10232e",
            margin={"t": 40, "b": 35, "l": 65, "r": 15},
            height=415,
            hovermode="x unified",
            legend={"orientation": "h", "y": 1.18},
            yaxis={"tickprefix": "$", "gridcolor": "#223943"},
            xaxis={"showgrid": False},
        )
        graph = fig.to_html(
            full_html=False,
            include_plotlyjs=y == 2000,
            config={"displayModeBar": False, "responsive": True},
        )
        stats = d[["net", "cagr", "drawdown", "excess", "costs", "final"]].copy()
        stats.columns = [
            "תשואה %",
            "שנתית %",
            "ירידה %",
            "פער בנקודות אחוז",
            "עלויות $",
            "שווי סופי $",
        ]
        extra = ""
        if y == 2000:
            r = e.pct_change().fillna(0)
            sub = {
                f"{a + 1}–{b}": (
                    (r[(r.index.year > a) & (r.index.year <= b)] + 1).prod() - 1
                )
                * 100
                for a, b in pairwise([1999, 2009, 2014, 2019, 2023, 2026])
            }
            periods = pd.DataFrame(sub).T
            periods.to_csv(OUT / "periods.csv")
            annual = ((r + 1).groupby(r.index.year).prod() - 1) * 100
            annual.to_csv(OUT / "annual.csv")
            extra = (
                "<h3>תקופות נפרדות מתוך אותו תיק רציף</h3>"
                + table(periods[selected[:4]])
                + "<details><summary>שנה אחרי שנה</summary>"
                + table(annual[selected[:4]])
                + "</details>"
            )
        subtitle = (
            "מחירים בלבד ללא דירוג סקטורים"
            if y == 1996
            else "סימולציה חוזרת עם התחלה במזומן"
        )
        sections.append(
            f'<section id="y{y}"><h2><bdi>{label}</bdi></h2><p>{subtitle}</p><div dir="ltr">{graph}</div>{table(stats.loc[selected])}{extra}<details><summary>כל הרכיבים ותרחישי הרגישות</summary>{table(stats)}</details></section>'
        )
    html = """<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>BotTrade • V8.4</title><style>body{margin:0;background:#07151e;color:#e9f5f8;font:16px/1.6 Arial,sans-serif}main{max-width:1120px;margin:auto;padding:4vw}header,section{background:#10232e;border-radius:18px;padding:26px;margin-bottom:24px}h1{font-size:clamp(28px,4vw,44px);line-height:1.18;margin:14px 0}h2{margin:0}p{color:#bbced7}a,b,summary{color:#49dfbc}a{display:inline-block;background:#1e3944;padding:6px 14px;border-radius:10px;text-decoration:none}summary{margin-top:18px;cursor:pointer}.scroll{overflow:auto}table{width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;border-collapse:collapse}th,td{border-bottom:1px solid #29404b;padding:10px;direction:ltr;text-align:right}tbody tr:hover{background:#1d3d48}</style>
    <main><header><b>BOTTRADE • V8.4</b><h1>האם היתרון נשמר בעלויות כפולות?</h1>
    <p>כל חלון מתחיל ב־10,000 דולר. התשואה לאחר הוצאות מדומות ולפני מס. חלונות המחקר חופפים. 2026 מסתיימת ב־30 בנובמבר. לחיצה על שמות במקרא משנה את תצוגת הגרף.</p>
    <nav><a href="#y2000">מ־2000</a> <a href="#y2015">מ־2015</a> <a href="#y2024">מ־2024</a> <a href="#y1996">1996–1999</a></nav>
    <p>Dynamic price היא בקרת הליבה המשתנה. Sectors מסננת לפי עוצמת סקטור, Pyramid מגדילה מניות ברווח ו־Sweep משקיעה מזומן פנוי במדד. 2x מכפיל עלויות מסחר לשיעור כולל של כ־0.30% בכל צד. late דוחה ביצוע בסגירה אחת.</p>
    <p>SPY מוצג ללא הוצאות מסחר. Exposure משווה לפי משקל המניות ו־Beta לפי רגישות התיק למדד, על בסיס נתוני היום הקודם וללא עלויות. סיווגי הסקטור וחלק מתמורות המיזוגים הם אומדנים. נתוני הסימולציה נפרדים מיומן המעקב העתידי.</p></header>"""
    (OUT / "V84.html").write_text(
        html + "".join(sections) + "</main></html>", encoding="utf8"
    )


if __name__ == "__main__":
    report()
