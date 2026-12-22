"""Offline interactive report and consistency checks for the exported results."""

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from v8.extension import OUT


def report():
    sections = []
    events = set()
    for year in (2000, 2015, 2024, 1996):
        m = pd.read_csv(OUT / f"metrics-{year}.csv", index_col=0)
        e = pd.read_csv(OUT / f"equity-{year}.csv", index_col=0, parse_dates=True)
        a = pd.read_csv(OUT / f"actions-{year}.csv")
        if (
            set(m.index) != set(e)
            or not e.index.is_monotonic_increasing
            or not e.index.is_unique
        ):
            raise ValueError("table mismatch")
        np.testing.assert_allclose(e.iloc[-1][m.index], m.final, atol=0.01)
        np.testing.assert_allclose(
            (e.iloc[-1][m.index] / 10000 - 1) * 100, m.net, atol=0.00001
        )
        np.testing.assert_allclose(
            (e / e.cummax() - 1).min()[m.index] * 100, m.drawdown, atol=0.00001
        )
        verified = a[~a.model.str.endswith("original")]
        if (verified.method == "fallback").any() or verified.source.isna().any():
            raise ValueError("unpriced event")
        events.update(verified.ticker)
        focus = "Rank" if year == 1996 else "Full"
        fig = go.Figure()
        for model, color in zip(
            ["SPY", "Patient", focus, "Patient + filings", "Patient + archives"],
            ["#f1ba6b", "#87adff", "#54e7b5", "#ec96c6", "#ba94ff"],
        ):
            if model not in e:
                continue
            fig.add_scatter(
                x=e.index,
                y=e[model],
                name=model,
                line={"color": color, "width": 2},
                visible=True if model in ("SPY", "Patient", focus) else "legendonly",
                hovertemplate="$%{y:,.0f}<extra>" + model + "</extra>",
            )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#101c27",
            plot_bgcolor="#101c27",
            margin={"t": 30, "b": 28, "l": 55, "r": 15},
            height=380,
            hovermode="x unified",
            legend={"orientation": "h", "y": 1.16},
            yaxis={"tickprefix": "$", "gridcolor": "#253342"},
            xaxis={"showgrid": False},
        )
        graph = fig.to_html(
            full_html=False,
            include_plotlyjs=year == 2000,
            config={"displayModeBar": False, "responsive": True},
        )
        cols = ["net", "cagr", "drawdown", "excess", "costs", "final"]
        data = m[cols].copy()
        data.columns = [
            "תשואה %",
            "שנתית %",
            "ירידה מרבית %",
            "פער בנקודות אחוז",
            "עלויות $",
            "שווי סופי $",
        ]
        keep = [
            k
            for k in [
                "SPY",
                "Patient",
                "Patient price",
                "Patient + filings",
                "Patient + archives",
                "Rank",
                "Enriched",
                "Macro",
                "Ridge",
                "Full",
            ]
            if k in data.index
        ]

        def table(df):
            return (
                '<div class="table">'
                + df.to_html(
                    float_format=lambda v: f"{v:,.2f}",
                    na_rep="—",
                    border=0,
                    index_names=False,
                )
                + "</div>"
            )

        title = f"{e.index[0]:%d.%m.%Y} – {e.index[-1]:%d.%m.%Y}"
        sections.append(f"""<section id="y{year}"><h2><bdi>{escape(title)}</bdi></h2>
        <p>{"חלון היסטורי נוסף לבדיקת הדירוג הטכני בלבד" if year == 1996 else "מחקר חוזר עם כיסוי מידע משתנה"} • השקעה התחלתית של 10,000 דולר</p>
        <div dir="ltr">{graph}</div>{table(data.loc[keep])}<details><summary>כל התרחישים ועלויות המסחר</summary>{table(data)}</details></section>""")
    html = """<!DOCTYPE html><html lang=he dir=rtl><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>BotTrade | V8.2</title>
    <style>body{background:#09131c;color:#edf4fb;margin:0;font:16px/1.65 Arial,sans-serif}main{max-width:1080px;margin:auto;padding:4vw}section,aside{background:#101c27;padding:1.5em;border-radius:20px;margin:24px 0}h1{font-size:clamp(27px,4vw,48px);line-height:1.15}h2{margin:0}b,a,summary{color:#54e7b5}p{color:#bccbd9}nav{display:flex;flex-wrap:wrap;gap:10px}a{padding:6px 16px;background:#193042;border-radius:12px;text-decoration:none}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #253342;padding:9px;direction:ltr}tbody tr:hover{background:#203343}.table{overflow:auto}summary{cursor:pointer;margin-top:16px}</style>
    <main><b>BOTTRADE &nbsp; / &nbsp; V8.2 &nbsp; • &nbsp; מחקר מקומי</b>
    <h1>הגרסה המלאה פיגרה אחרי המדד</h1>
    <p>בבדיקה הארוכה הירידה המרבית הייתה מתונה יותר. הדירוג החדש נכשל גם בחלון הנוסף. אלה תוצאות סימולציה נטו לפני מס. הן אינן משקפות יתרה אישית או תשואה עתידית.</p>
    <nav><a href="#y2000">מ־2000</a><a href="#y2015">מ־2015</a><a href="#y2024">מ־2024</a><a href="#y1996">1996–1999</a></nav>
    <aside><b>איך לקרוא את ההשוואה</b><p>Patient היא גרסת הבסיס עם תמורות מעודכנות. Rank מחליף את דירוג המניות. Enriched משלב גם דוחות, כותרות ושיחות הנהלה. Macro ו־Ridge מוסיפים כל אחד רכיב אחד ל־Enriched. הגרסה המלאה Full כוללת את שניהם. לחיצה על שם בגרף מציגה או מסתירה אותו.</p>
    <p>גרסאות Patient עם תוספות נבדקו בדיעבד. filings מוסיפה דוחות לדירוג המחירים הוותיק. archives משלבת גם את ארכיון V8. תרחיש haircut מפחית 5% מתמורות שאינן מזומן קבוע. הכיסוי משתנה בין השנים. מחיר מניות במיזוג ובחירת מסלול התמורה הם אומדנים. SPY מחושב בהחזקה ללא עלויות.</p></aside>"""
    (OUT / "V82.html").write_text(
        html + "".join(sections) + "</main></html>", encoding="utf8"
    )
    print("verified", len(events), "events")


if __name__ == "__main__":
    report()
