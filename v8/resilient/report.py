"""Audit the stored paths and build the local interactive comparison."""

from itertools import pairwise

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from v8.resilient import OUT
from v8.resilient.replay import cases

KEYS = ["SPY", "V8.4 2x", "Selection 2x", "V8.5 2x"]
WINDOWS = [2000, 2015, 2024, 1996]


def load(year):
    m = pd.read_csv(OUT / f"metrics-{year}.csv", index_col=0)
    e = pd.read_csv(OUT / f"equity-{year}.csv", index_col=0, parse_dates=True)
    if (
        m.unpriced.sum()
        or set(e) != set(m.index)
        or not set(cases()).issubset(e)
        or not e.index.is_monotonic_increasing
        or not e.index.is_unique
        or not np.isfinite(e).all().all()
        or e.min().min() <= 0
    ):
        raise ValueError("unresolved simulation")
    years = (e.index[-1] - e.index[0]).days / 365.25
    np.testing.assert_allclose(e.iloc[0], 10000)
    np.testing.assert_allclose(e.iloc[-1], m.final)
    np.testing.assert_allclose(
        100 * ((e.iloc[-1] / 10000) ** (1 / years) - 1), m.cagr, atol=1e-5
    )
    np.testing.assert_allclose(100 * (e / e.cummax() - 1).min(), m.drawdown, atol=1e-5)
    for suffix, key in [("", ""), ("-2x", " 2x")]:
        d = pd.read_csv(
            OUT / f"daily-{year}{suffix}.csv", index_col=0, parse_dates=True
        )
        t = pd.read_csv(OUT / f"trades-{year}{suffix}.csv", parse_dates=["date"])
        name = "V8.5" + key
        np.testing.assert_allclose(d.equity, e[name])
        np.testing.assert_allclose(
            t.fee.sum() + t.slippage.sum(), m.loc[name, "costs"], atol=2e-5
        )
        np.testing.assert_allclose(
            d.weight.shift().iloc[1:] * e.SPY.pct_change().iloc[1:],
            e["Matched" + key].pct_change().iloc[1:],
            atol=1e-10,
        )
        buys = t[t.action == "BUY"]
        if d.defensive.shift(1, fill_value=False).loc[buys.date].any():
            raise ValueError("buy signal during crisis")
    return m, e


def crises(e):
    """Non-overlapping benchmark underwater episodes. Troughs are hindsight diagnostics."""
    rows = []
    peak = trough = 0
    for i in range(1, len(e)):
        if e.SPY.iloc[i] < e.SPY.iloc[trough]:
            trough = i
        if e.SPY.iloc[i] >= e.SPY.iloc[peak] or i == len(e) - 1:
            if e.SPY.iloc[trough] <= 0.85 * e.SPY.iloc[peak]:
                drop = 100 * (e.iloc[trough] / e.iloc[peak] - 1)
                bounce = (
                    100 * (e.iloc[trough + 63] / e.iloc[trough] - 1)
                    if trough + 63 < len(e)
                    else e.iloc[0] * np.nan
                )
                for key in KEYS:
                    rows.append(
                        {
                            "peak": str(e.index[peak].date()),
                            "trough": str(e.index[trough].date()),
                            "model": key,
                            "drop": drop[key],
                            "rebound": bounce[key],
                        }
                    )
            peak = trough = i
    return pd.DataFrame(rows)


def periods(e):
    rows = []
    for a, b in pairwise([2000, 2010, 2015, 2020, 2024, 2027]):
        start = max(0, e.index.searchsorted(pd.Timestamp(a, 1, 1)) - 1)
        end = e.index.searchsorted(pd.Timestamp(b, 1, 1)) - 1
        pnl = 100 * (e.iloc[end] / e.iloc[start] - 1)
        rows.append({"period": f"{a}–{b - 1}", **pnl.to_dict()})
    return pd.DataFrame(rows)


def chart(curves):
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.06,
    )
    menu = []
    for i, (year, e) in enumerate(curves.items()):
        for key, color in zip(KEYS, ["#30415b", "#ab692b", "#7c6bb1", "#007e74"]):
            values = e[key]
            for j, y in enumerate([values, 100 * (values / values.cummax() - 1)], 1):
                fig.add_trace(
                    go.Scatter(
                        x=e.index,
                        y=y,
                        name="דירוג בלבד" if key == "Selection 2x" else key,
                        visible=i == 0,
                        mode="lines",
                        showlegend=j == 1,
                        legendgroup=key,
                        line={
                            "color": color,
                            "width": 2.3 if key == "V8.5 2x" else 1.45,
                        },
                        hovertemplate=("%{y:$,.0f}" if j == 1 else "%{y:.2f}%")
                        + "<extra></extra>",
                    ),
                    row=j,
                    col=1,
                )
        menu.append(
            {
                "label": str(year) if year != 1996 else "1996–99",
                "method": "update",
                "args": [
                    {"visible": [k == i for k in range(len(curves)) for _ in range(8)]},
                    {
                        "xaxis.autorange": True,
                        "xaxis2.autorange": True,
                        "yaxis.autorange": True,
                        "yaxis2.autorange": True,
                    },
                ],
            }
        )
    fig.update_yaxes(
        type="log",
        tickprefix="$",
        tickformat=",.0f",
        tickvals=[5000, 7500, 10000, 15000, 20000, 30000, 50000, 75000, 100000],
        row=1,
        col=1,
    )
    fig.update_yaxes(ticksuffix="%", row=2, col=1)
    fig.update_yaxes(gridcolor="#e6edf2")
    fig.update_xaxes(showgrid=False)
    fig.update_layout(
        height=550,
        margin={"t": 98, "b": 32, "l": 64, "r": 18},
        font={"family": "Arial", "color": "#243651"},
        plot_bgcolor="white",
        hovermode="x unified",
        legend={
            "orientation": "h",
            "y": 1.015,
            "yanchor": "bottom",
            "x": 0.5,
            "xanchor": "center",
        },
        updatemenus=[
            {
                "buttons": menu,
                "type": "buttons",
                "direction": "right",
                "x": 0.5,
                "xanchor": "center",
                "y": 1.23,
                "yanchor": "top",
            }
        ],
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=True,
        config={"displayModeBar": False, "responsive": True},
    )


def table(frame):
    return (
        '<div class="scroll">'
        + frame.to_html(
            index=False, border=0, na_rep="—", float_format=lambda x: f"{x:,.2f}"
        )
        + "</div>"
    )


def build():
    summary, curves = {}, {}
    for year in WINDOWS:
        summary[year], curves[year] = load(year)
    m = summary[2000]
    e = curves[2000]
    stress = crises(e)
    subs = periods(e)
    stress.to_csv(OUT / "crises.csv", index=False)
    subs.to_csv(OUT / "periods.csv", index=False)
    print(stress.to_string(index=False))
    print(subs[["period", *KEYS]].to_string(index=False))

    def compare(year):
        d = summary[year]
        return {
            "מתחילת": str(year) if year != 1996 else "1996–1999",
            **{
                k: d.loc[k, "cagr"]
                for k in ["SPY", "V8.4 2x", "Selection 2x", "V8.5", "V8.5 2x"]
            },
            "פער שנתי": d.loc["V8.5 2x", "edge"],
            "ירידה מרבית": d.loc["V8.5 2x", "drawdown"],
        }

    windows = pd.DataFrame([compare(y) for y in WINDOWS]).rename(
        columns={"Selection 2x": "דירוג בלבד ×2"}
    )
    a = m.loc["V8.5 2x"]
    b = m.loc["SPY"]
    cross = stress.pivot(
        index=["peak", "trough"], columns="model", values=["drop", "rebound"]
    )
    cross = cross[
        [(x, k) for x in ["drop", "rebound"] for k in ("SPY", "V8.4 2x", "V8.5 2x")]
    ]
    cross.columns = [
        f"{k[:4]} {label}"
        for label in ("ירידה", "תיקון")
        for k in ("SPY", "V8.4", "V8.5")
    ]
    sensitivity = m.loc[
        [
            "SPY",
            "V8.4 2x",
            "Selection 2x",
            "Protection 2x",
            "V8.5 2x",
            "Matched 2x",
            "No reports 2x",
            "Delayed 2x",
            "Haircut 2x",
            "Half 2x",
            "Simple 2x",
            "Exploratory 2x",
            "Exploratory delayed 2x",
            "Exploratory old rank 2x",
        ],
        ["cagr", "edge", "drawdown", "final", "costs", "exposure"],
    ].reset_index()
    sensitivity.columns = [
        "תרחיש",
        "שנתי %",
        "פער שנתי",
        "ירידה %",
        "שווי $",
        "עלויות $",
        "חשיפה %",
    ]
    sensitivity.iloc[:, 0] = [
        "SPY",
        "V8.4",
        "דירוג חדש בלבד",
        "הגנה חדשה בלבד",
        "V8.5",
        "SPY בחשיפה תואמת",
        "ללא דוחות",
        "עוד יום לביצוע",
        "הפחתה של 5% באומדני מיזוגים",
        "הגנה ב־50%",
        "ממוצע 200 בלבד",
        "ניסוי המשך",
        "ניסוי המשך באיחור",
        "ניסוי המשך בדירוג הישן",
    ]
    html = """<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>V8.5 | השוואת אסטרטגיות</title><style>
    *{box-sizing:border-box}body{margin:0;background:#edf2f5;color:#1e3246;font:17px/1.5 Arial,sans-serif}
    main{max-width:1150px;margin:auto;padding:24px 16px}header,section{background:white;padding:24px 30px;margin-bottom:18px;border-radius:16px}
    header{background:#122d40;color:#fff}h1{font-size:clamp(23px,3vw,35px);margin:10px 0}h2{font-size:23px;margin:0 0 6px}
    p{margin:8px 0}small{color:#547082}header small{color:#9ce0d6}.stats{display:flex;flex-wrap:wrap;gap:12px;margin-top:18px}
    .stats div{flex:1;min-width:135px;border-top:1px solid #597184;padding-top:10px;color:#c6d6dc;font-size:15px}
    b{display:block;font:700 28px Arial;color:white;direction:ltr;text-align:right;margin-top:4px}
    .scroll{overflow:auto;margin:14px 0}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:16px}
    th,td{padding:9px 10px;text-align:right;border-bottom:1px solid #e1eaed;font-variant-numeric:tabular-nums}
    th{background:#def0ec}td{direction:ltr;unicode-bidi:isolate}td:first-child{font-weight:bold;unicode-bidi:plaintext}
    tr:hover{background:#f2f7f9}a{color:#006c68}summary{font-weight:bold;cursor:pointer}
    @media(max-width:640px){main{padding:9px}section,header{padding:15px 12px}th,td{font-size:14px}}
    </style><main>"""
    html += f"""<header><small>מחקר מקומי &nbsp; / &nbsp; V8.5 &nbsp; / &nbsp; ינואר 2000 עד נובמבר 2026</small>
    <h1>ההגנה צמצמה את הירידה, התשואה פיגרה אחרי המדד</h1>
    <p>בעלויות כפולות היעד היה {b.cagr + 1:.2f}% לשנה. התיק סיים עם ${a.final:,.0f} מול ${b.final:,.0f} בהחזקה רציפה של SPY.</p>
    <div class="stats"><div>תשואה שנתית מורכבת<b>{a.cagr:.2f}%</b></div><div>פער שנתי בנקודות אחוז<b>{a.edge:+.2f}</b></div>
    <div>ירידה מרבית בתיק<b>{a.drawdown:.2f}%</b></div><div>ירידה מרבית במדד<b>{b.drawdown:.2f}%</b></div></div></header>
    <section><h2>שווי השקעה של 10,000 דולר וירידה מהשיא</h2>
    <small>עלויות כפולות • גרף עליון בסולם לוגריתמי • בחירת שנת התחלה משנה את הגרף בלבד • לחיצה על המקרא מסתירה סדרה</small>
    <div dir="ltr">{chart(curves)}</div><small>מקור לכל חלון בקובצי השווי היומי {links("equity")}</small></section>
    <section><h2>האם הדירוג וההגנה משתלמים יחד?</h2><p>תשואה שנתית מורכבת באחוזים. הפער מול SPY והירידה המרבית מתייחסים ל־V8.5 בעלויות כפולות. כל חלון נפתח מחדש במזומן.</p>
    {table(windows)}<p>הדירוג לבדו שיפר את V8.4 בשני החלונות האחרונים. בחלון הארוך הוא הוריד את התשואה. בתקופה 1996–1999 חסרים סקטורים ודוחות וההגנה החודשית לא הופעלה.</p>
    <small>מדדים לפי שנת התחלה {links("metrics")}</small></section>
    <section><h2>מחיר ההגנה בהתאוששות</h2><p>כל ירידה של לפחות 15% ב־SPY מאז השיא הקודם. הירידה והתיקון נמדדים באחוזים באותם תאריכים לכולם, מהשיא לשפל של SPY וב־63 ימי המסחר שאחריו. השפל ידוע רק בדיעבד.</p>
    {table(cross.reset_index().rename(columns={"peak": "שיא", "trough": "שפל"}))}
    <p>ב־2020 ההגנה הופעלה באפריל אחרי השפל במרץ. חלק מההתאוששות התרחש בזמן שהתיק החזיק בעיקר מזומן.</p>
    <small><a href="crises.csv">נתוני משברים</a> · <a href="daily-2000-2x.csv">חשיפה יומית</a></small></section>
    <section><h2>תקופות רציפות בתיק המקורי</h2><p>תשואה מצטברת באחוזים, בעלויות כפולות. התקופה האחרונה מסתיימת בנובמבר 2026.</p>
    {table(subs[["period", *KEYS]].rename(columns={"period": "תקופה", "Selection 2x": "דירוג בלבד ×2"}))}<small><a href="periods.csv">קובץ התקופות</a></small></section>
    <section><h2>בדיקות רגישות משנת 2000 בעלויות כפולות</h2>
    {table(sensitivity)}
    <p>בקרת SPY משתמשת בחשיפה של התיק בסגירה הקודמת, ללא עלויות. שלוש השורות האחרונות נבדקו לאחר הצפייה בתוצאות עם תנאי ירידה ממושכת יותר וחזרה מהירה יותר לשוק.</p>
    <p>התיק ניצח ב־{a.win252:.1f}% מחלונות 252 הימים החופפים. בדגימה חוזרת של 1,000 סדרות בבלוקים של 20 ימי מסחר, טווח אחוזוני 5 עד 95 לפער השנתי הוא <bdi dir="ltr">{a.lo:+.2f} … {a.hi:+.2f}</bdi> נקודות אחוז. הטווח כולל אפס.</p>
    <small><a href="metrics-2000.csv">פירוט המדדים</a> · <a href="trades-2000-2x.csv">יומן עסקאות מדומות</a></small></section>
    <section><h2>איך לקרוא את הבדיקה</h2><p>הדירוג משקלל את ציון V8.4, מומנטום ביחס להפסדים, עקביות מול המדד ודוחות זמינים. כיסוי הדוחות היה {a.coverage:.1f}% מימי המניה הכשירים. בשאר הזמן הדירוג מבוסס מחיר. בדיקת ההגנה חודשית ומכוונת ל־25% חשיפה בעת מגמת ירידה מתמשכת.</p>
    <p>החלטה בסגירה וביצוע בסגירה הבאה. עמלה והחלקה יחד כ־0.15% לכל צד או 0.30% בכפולה. לפני מס, ללא ריבית למזומן, ללא מינוף. המדד פטור מעלויות בסימולציה. חלק מתמורות המיזוגים הן אומדנים. התקופות מוכרות וחופפות. אין כאן תוצאות מסחר חי או הוכחה ליתרון עתידי.</p>
    <small><a href="../manifest.json">מקור נתוני המחירים והרכב המדד</a> · <a href="actions-2000.csv">תמחור מחיקות</a> · <a href="../../../docs/v85-protocol.md">תוכנית הבדיקה</a> · <a href="../../../docs/v85-followup.md">בדיקת ההמשך</a> · <a href="inputs.txt">זיהוי הקלטים</a></small></section></main></html>"""
    (OUT / "V85.html").write_text(html, encoding="utf-8")


def links(prefix):
    return " · ".join(f'<a href="{prefix}-{y}.csv">{y}</a>' for y in WINDOWS)


if __name__ == "__main__":
    build()
