"""Local dashboard. Read-only, no broker or live account state."""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for deps in ("data/v7/deps", "data/v8/deps"):
    local = str(Path(__file__).resolve().parents[2] / deps)
    if local not in sys.path:
        sys.path.append(local)
from v8.dynamic import OUT
from v8.dynamic.forward import JOURNAL, verify
from v8.patient.view import WINDOWS

st.set_page_config(page_title="BotTrade • V8.4", layout="wide")
st.html(
    """<style>.block-container{max-width:1340px;padding-top:2rem}h1,h2,h3,[data-testid=stMarkdownContainer] p{direction:rtl}[data-testid=stMetricValue]{direction:ltr;font-variant-numeric:tabular-nums}[data-testid=stMetric]{background:#11232e;padding:16px;border-radius:14px}</style>"""
)
st.sidebar.title("BotTrade / V8.4")
page = st.sidebar.radio("תצוגה", ["תוצאות היסטוריות", "השפעת הרכיבים", "יומן עתידי"])
st.sidebar.caption("מחקר מקומי בלבד • ללא חיבור לברוקר")


def metrics(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def chart(df):
    fig = go.Figure()
    for k, c in zip(df, ["#49dfbc", "#ffbc64", "#91acf9", "#c8a5ee", "#d791a8"]):
        fig.add_scatter(
            x=df.index,
            y=df[k],
            name=k,
            line={"color": c, "width": 2},
            hovertemplate="%{y:,.2f}%<extra>" + k + "</extra>",
        )
    fig.update_layout(
        height=410,
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.16},
        margin={"t": 30, "b": 15, "l": 20, "r": 15},
        yaxis={"ticksuffix": "%", "gridcolor": "#23333e"},
    )
    st.plotly_chart(fig, width="stretch", theme=None)


if page == "יומן עתידי":
    st.title("מעקב אחרי החלטות חדשות")
    row = verify()
    if not row:
        st.info("עדיין אין תצפיות")
        st.stop()
    payload = row["payload"]
    results = payload["results"]
    days = len(list(JOURNAL.glob("*.json")))
    st.caption(
        "החלטה אחרונה לפי סגירת "
        + payload["day"]
        + " • סקטורים מובילים לפי הקרנות "
        + " · ".join(payload["sectors"])
    )
    metrics(
        [
            ("סגירות מתועדות", str(days)),
            ("V8.4", f"${results['V8.4']['book']['equity']:,.2f}"),
            ("V8.4 2x", f"${results['V8.4 2x']['book']['equity']:,.2f}"),
            ("SPY", f"${payload['spy']:,.2f}"),
        ]
    )
    if days == 1:
        st.info("נרשמה החלטת פתיחה בלבד. עדיין אין תשואה עתידית למדידה.")
    model = st.selectbox("גרסת מעקב", list(results), index=2)
    st.subheader("החלטות מדומות לסגירה הבאה")
    st.dataframe(
        pd.DataFrame(results[model]["decisions"]), hide_index=True, width="stretch"
    )
    st.caption("בדיקת שרשרת הרשומות עברה. שעת התיעוד לפי UTC")
    st.code(payload["timestamp"] + "\n" + row["hash"])
    st.stop()

label = st.sidebar.radio("תקופה", list(WINDOWS.values()))
y = next(k for k, v in WINDOWS.items() if v == label)
double = st.sidebar.toggle("עלויות כפולות", value=True)
suffix = " 2x" if double else ""
name = "V8.4" + suffix
d = pd.read_csv(OUT / f"metrics-{y}.csv", index_col=0)
e = pd.read_csv(OUT / f"equity-{y}.csv", index_col=0, parse_dates=True)
s = d.loc[name]
st.title(page + "  /  V8.4")
st.caption(
    "הון התחלתי של 10,000 דולר • ביצוע בסגירה הבאה • תשואות לאחר עלויות ולפני מס • "
    + ("כ־0.30%" if double else "כ־0.15%")
    + " לכל צד"
)
metrics(
    [
        ("שווי בסיום", f"${s.final:,.0f}"),
        ("תשואה", f"{s.net:+.2f}%"),
        ("פער מ־SPY בנקודות אחוז", f"{s.excess:+.2f}"),
        ("ירידה מרבית", f"{s.drawdown:.2f}%"),
    ]
)
if page == "תוצאות היסטוריות":
    cols = [name, "SPY", "Dynamic price" + suffix]
    if st.checkbox("הוסף השוואה בחשיפה ובבטא דומות"):
        cols += ["Exposure" + suffix, "Beta" + suffix]
    v = e[cols]
    dd = st.toggle("ירידה מהשיא")
    chart((v / (v.cummax() if dd else v.iloc[0]) - 1) * 100)
    metrics(
        [
            ("שנתית מורכבת", f"{s.cagr:.2f}%"),
            ("תשואה שנתית SPY", f"{d.loc['SPY', 'cagr']:.2f}%"),
            ("חלונות 252 יום מעל המדד", f"{s.win252:.1f}%"),
            ("עלויות מסחר", f"${s.costs:,.0f}"),
        ]
    )
    st.caption(
        "Dynamic price היא הליבה המשתנה של V8.3. SPY והבקרות מחושבים ללא עלויות. חלונות של 252 ימי מסחר חופפים."
    )
    if y == 2000:
        st.subheader("תקופות נפרדות מתוך התיק הרציף")
        st.dataframe(
            pd.read_csv(OUT / "periods.csv", index_col=0)[cols].round(2),
            width="stretch",
        )
    with st.expander("יומן עסקאות בסימולציה"):
        trades = pd.read_csv(
            OUT / ("trades-" + str(y) + ("-2x" if double else "") + ".csv")
        )
        st.dataframe(trades.iloc[::-1].round(4), hide_index=True, width="stretch")
else:
    st.caption(
        "Sectors מסנן סקטורים, Pyramid מגדיל מניות ברווח, Sweep משקיע עודפי מזומן ב־SPY. כל הגרסאות מבוססות על Dynamic price."
    )
    metrics(
        [
            ("הגדלות", int(s.adds)),
            ("השקעות מזומן", int(s.sweeps)),
            ("חשיפה ממוצעת", f"{s.exposure:.2f}%"),
            ("משקל SPY ממוצע", f"{s.core:.2f}%"),
        ]
    )
    rows = d[(d.index.str.endswith(" 2x") == double) | (d.index == "SPY")]
    st.dataframe(
        rows[
            [
                "net",
                "cagr",
                "drawdown",
                "excess",
                "vs_weight",
                "vs_risk",
                "costs",
                "adds",
                "sweeps",
                "trades",
            ]
        ].round(2),
        width="stretch",
    )
    st.caption(
        "late דוחה ביצוע ביום מסחר נוסף. פער לפי חשיפה מופיע בעמודת vs_weight ופער לפי בטא בעמודת vs_risk, בנקודות אחוז."
    )
if y == 1996:
    st.warning("בתקופה זו לא הופעל סינון סקטורים עקב כיסוי חלקי.")
st.download_button(
    "הורדת טבלת ההשוואה",
    (OUT / f"metrics-{y}.csv").read_bytes(),
    file_name=f"V84-{y}.csv",
)
