"""Cross-check all output series and build a standalone local HTML report."""

import itertools

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from v8.patient import OUT
from v8.patient.view import WINDOWS


def gate(d, name="V8.3"):
    return all(
        d.loc[name + suffix, "net"]
        > max(d.loc["Patient" + suffix, "net"], d.loc["SPY", "net"])
        and d.loc[name + suffix, "drawdown"] >= d.loc["SPY", "drawdown"]
        and d.loc[name + suffix, "vs_risk"] > 0
        and d.loc[name + suffix, "vs_weight"] > 0
        for suffix in ("", " 2x")
    )


def table(df):
    return (
        '<div class="scroll">'
        + df.to_html(
            float_format=lambda x: f"{x:,.2f}", na_rep="—", border=0, index_names=False
        )
        + "</div>"
    )


def report():
    sections = []
    for y, label in WINDOWS.items():
        d = pd.read_csv(OUT / f"metrics-{y}.csv", index_col=0)
        e = pd.read_csv(OUT / f"equity-{y}.csv", index_col=0, parse_dates=True)
        if (
            not e.index.is_unique
            or not e.index.is_monotonic_increasing
            or not np.isfinite(e.values).all()
            or set(e) != set(d.index)
        ):
            raise ValueError("invalid curves")
        np.testing.assert_allclose(e.iloc[-1][d.index], d.final)
        np.testing.assert_allclose(
            (e.iloc[-1][d.index] / 10000 - 1) * 100, d.net, atol=0.00001
        )
        np.testing.assert_allclose(
            (e / e.cummax() - 1).min()[d.index] * 100, d.drawdown, atol=0.00001
        )
        for prefix, model in [("", "V8.3"), ("dynamic-", "V8.3 dynamic")]:
            daily = pd.read_csv(
                OUT / f"{prefix}daily-{y}.csv", index_col=0, parse_dates=True
            )
            for field, key in [("weight", "Exposure"), ("risk", "Beta")]:
                expected = (
                    daily[field].iloc[:-1].values * e.SPY.pct_change().iloc[1:].values
                )
                np.testing.assert_allclose(
                    expected, e[prefix + key].pct_change().iloc[1:].values, atol=1e-10
                )
                np.testing.assert_allclose(
                    d.loc[model, "vs_" + field],
                    d.loc[model, "net"] - d.loc[prefix + key, "net"],
                    atol=0.00002,
                )
        if d.unpriced.sum() > 0:
            raise ValueError("unresolved corporate events")
        print(y, "pass", gate(d), "models", d.trades.count())
        fig = go.Figure()
        chosen = [
            "SPY",
            "Patient",
            "V8.3",
            "V8.3 dynamic",
            "Dynamic price",
            "Exposure",
            "Beta",
        ]
        for k, color in zip(
            chosen,
            [
                "#e9b75e",
                "#8daeff",
                "#3dd5b1",
                "#e788ad",
                "#c69cfe",
                "#b9d5dd",
                "#c3d674",
            ],
        ):
            fig.add_scatter(
                x=e.index,
                y=e[k],
                name=k,
                line={"width": 2, "color": color},
                visible="legendonly" if k in chosen[4:] else True,
                hovertemplate="$%{y:,.0f}<extra>" + k + "</extra>",
            )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#10212c",
            plot_bgcolor="#10212c",
            margin={"t": 28, "b": 26, "l": 62, "r": 18},
            height=410,
            hovermode="x unified",
            legend={"orientation": "h", "y": 1.18},
            yaxis={"tickprefix": "$", "gridcolor": "#253b46"},
            xaxis={"showgrid": False},
        )
        graph = fig.to_html(
            full_html=False,
            include_plotlyjs=y == 2000,
            config={"displayModeBar": False, "responsive": True},
        )
        stats = d[["net", "cagr", "drawdown", "excess", "costs", "final"]].copy()
        stats.columns = [
            "נטו %",
            "שנתית %",
            "ירידה מרבית %",
            "פער מהמדד בנקודות",
            "עלויות $",
            "שווי סופי $",
        ]
        more = ""
        if y == 2000:
            cuts = [1999, 2009, 2014, 2019, 2023, 2026]
            sub = {}
            r = e.pct_change().fillna(0)
            annual = (r + 1).groupby(r.index.year).prod().sub(1) * 100
            annual.to_csv(OUT / "annual.csv")
            for lo, hi in itertools.pairwise(cuts):
                sub[f"{lo + 1}–{hi}"] = 100 * (
                    (1 + r[(r.index.year > lo) & (r.index.year <= hi)]).prod() - 1
                )
            segments = pd.DataFrame(sub).T
            segments.to_csv(OUT / "periods.csv")
            more = "<h3>תקופות נפרדות באותו תיק רציף</h3>" + table(segments[chosen[:5]])
        title = "תקופה מוקדמת, מחירים בלבד" if y == 1996 else "תקופת מחקר חוזרת"
        sections.append(
            f'<section id="y{y}"><h2><bdi>{label}</bdi></h2><p>{title} • התחלנו בכל חלון עם 10,000 דולר</p><div dir="ltr">{graph}</div>{table(stats.loc[chosen])}{more}<details><summary>כל התרחישים, כולל עלויות כפולות ועיכוב ביצוע</summary>{table(stats)}</details></section>'
        )
    html = """<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Patient • V8.3</title><style>body{margin:0;background:#081620;color:#eef6f8;font:16px/1.6 Arial,sans-serif}main{max-width:1080px;margin:auto;padding:4vw}header,section{background:#10212c;border-radius:20px;padding:24px;margin-bottom:26px}h1{font-size:clamp(26px,4vw,43px);line-height:1.2;margin:16px 0}h2{margin:0}p{color:#bdcbd3}a,b,summary{color:#3dd5b1}a{background:#193340;display:inline-block;padding:6px 16px;border-radius:12px;text-decoration:none}summary{margin-top:20px;cursor:pointer}.scroll{overflow:auto}table{font-variant-numeric:tabular-nums;width:100%;white-space:nowrap;border-collapse:collapse}th,td{text-align:right;direction:ltr;padding:9px;border-bottom:1px solid #263f49}tbody tr:hover{background:#193340}</style>
    <main><header><b>BOTTRADE • PATIENT V8.3</b><h1>השוואת הגרסאות מול SPY</h1>
    <p>תשואה היסטורית נטו של האסטרטגיות, אחרי עלויות מסחר ולפני מס. נתוני סימולציה בלבד. חלונות המחקר חופפים. לחיצה על מקרא הגרף מציגה ומסתירה סדרות.</p>
    <nav><a href="#y2000">מ־2000</a> <a href="#y2015">מ־2015</a> <a href="#y2024">מ־2024</a> <a href="#y1996">1996–1999</a></nav>
    <p>הגרסה הראשית מקצה 80% מתקציב ההשקעה ל־SPY. הגרסה המשתנה מקצה 70%–90%. Dynamic price משמרת את הליבה המשתנה ומדרגת לפי מחירים בלבד. Exposure ו־Beta הן בקרות לגרסה הראשית לפי החשיפה והבטא ביום הקודם. הבקרות מחושבות ללא עלויות.</p>
    <p>הדוחות מספקים ציונים מיולי 2010 בכיסוי חלקי. תחזיות עם השוואה שמישה לחברות כשירות זמינות מאפריל 2011 עד יוני 2020. בחוסר מידע, המשקל נשאר בדירוג המחיר. חלק מתמורות המיזוגים הן אומדנים. 2026 מסתיימת ב־30 בנובמבר.</p></header>"""
    (OUT / "V83.html").write_text(
        html + "".join(sections) + "</main></html>", encoding="utf8"
    )


if __name__ == "__main__":
    report()
