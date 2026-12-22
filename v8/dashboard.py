"""Run with streamlit run v8/dashboard.py on localhost."""

import io
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v8 import ROOT
from v8.account import ledger, orders, positions, xirr
from v8.engine import PROFILES, STYLES, Rules, plan
from v8.evidence import classify, surprise
from v8.panel import read
from v8.paper import change, history, restore
from v8.research import WINDOWS, run, stats

st.set_page_config(page_title="BotTrade • V8", page_icon="📈", layout="wide")
he = (
    st.sidebar.radio("שפה  /  Language", ["עברית", "English"], horizontal=True)
    == "עברית"
)


def tr(a, b):
    return a if he else b


st.html("""<style>
.block-container {max-width:1420px;padding-top:2rem}
div[data-testid="stMetric"] {border:1px solid #304044;border-radius:14px;padding:16px;background:linear-gradient(135deg,#1a252b,#16191e)}
div[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;direction:ltr;font-size:1.65rem}
div[data-testid="stMetricLabel"] {color:#9baeb5}
h1,h2,h3 {letter-spacing:-.025em}
[data-testid=stSidebar] {background:#121a20}
</style>""")
if he:
    st.html("""<style>
h1,h2,h3,[data-testid=stMarkdownContainer] p,[data-testid=stCaptionContainer] p,
[data-testid=stAlertContainer], [data-testid=stMetricLabel] {direction:rtl;text-align:right}
[data-testid=stSidebar] [role=radiogroup] {direction:rtl}
</style>""")


def money(x):
    return f"${x:,.2f}" if x >= 0 else f"-${abs(x):,.2f}"


def metrics(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def chart(df, percent=False):
    fig = go.Figure()
    for (k, s), color in zip(
        df.items(), ["#58dfba", "#aab7ff", "#f3b96b", "#ed8fa4", "#9fcedc", "#c594e8"]
    ):
        fig.add_scatter(
            x=df.index,
            y=s,
            name=k,
            line={"width": 2.2, "color": color},
            hovertemplate="%{y:,.2f}<extra>" + k + "</extra>",
        )
    fig.update_layout(
        hovermode="x unified",
        height=370,
        margin={"t": 10, "l": 5, "r": 15, "b": 5},
        legend={"orientation": "h", "y": 1.13},
        yaxis={"ticksuffix": "%" if percent else "", "gridcolor": "#29343d"},
        xaxis={"showgrid": False},
    )
    st.plotly_chart(fig, width="stretch", theme=None)


def grid(df, **kw):
    st.dataframe(df, hide_index=True, width="stretch", **kw)


def export(df, name):
    cols = st.columns([1, 1, 4])
    cols[0].download_button(
        "CSV",
        df.to_csv(index=False).encode("utf-8-sig"),
        name + ".csv",
        key=name + "csv",
    )
    data = io.BytesIO()
    df.to_excel(data, index=False, engine="openpyxl")
    cols[1].download_button("Excel", data.getvalue(), name + ".xlsx", key=name + "xlsx")


def report(window):
    folder = ROOT / "results" / window
    return folder, json.loads((folder / "summary.json").read_text())


records, changes = history()
st.sidebar.title("BotTrade  /  V8")
st.sidebar.caption(tr("מחקר מקומי  ·  כסף מדומה בלבד", "LOCAL RESEARCH  ·  PAPER ONLY"))
pages = [
    tr("התיק שלי", "My portfolio"),
    tr("תוצאות מול המדד", "Benchmark lab"),
    tr("שינוי אסטרטגיה", "Change strategy"),
    tr("דירוג והחלטות", "Scanner & decisions"),
    tr("חדשות ודוחות", "News & earnings"),
    tr("חשבונות קודמים", "Previous accounts"),
    tr("מעבדת V8.2", "V8.2 lab"),
    tr("מעבדת V8.3", "V8.3 lab"),
]
page = pages.index(
    st.sidebar.radio(tr("ניווט", "Navigation"), pages, label_visibility="collapsed")
)
if page == 7:
    from v8.patient.view import render

    render(st, tr, chart, grid, metrics)
    st.stop()
if page == 6:
    from v8.extension.view import render

    render(st, tr, chart, grid, metrics)
    st.stop()
if not records:
    st.info(
        tr(
            "אין עדיין תיעוד של חשבון מקומי. נדרשת הרצת v8.paper.",
            "No local decisions yet. Run v8.paper first.",
        )
    )
    st.stop()
last = records[-1]
s = last["state"]
active = last["config"]
pending = (
    changes[-1] if changes and changes[-1]["version"] > active["version"] else None
)
st.sidebar.divider()
st.sidebar.caption(tr("אסטרטגיה בהחלטה האחרונה", "Last decision"))
st.sidebar.write(active["name"] + " · " + active["rules"]["profile"])
if pending:
    st.sidebar.info(tr("ממתינה למעבר", "Pending") + " · " + pending["name"])
st.sidebar.caption(
    tr(
        "צילום מקומי בלבד. אין לולאה אוטומטית או חיבור לברוקר.",
        "Local snapshots only. No scheduler or broker.",
    )
)
st.title(pages[page])
if page in (0, 2, 3, 4):
    st.caption(
        tr("מחירי סגירה", "Close")
        + "  "
        + last["day"]
        + "   •   "
        + tr("החלטה", "Decision")
        + "  "
        + last["seen"][:16].replace("T", " ")
        + " UTC"
    )

if page == 0:
    df = ledger(records)
    held = positions(last)
    q = orders(last)
    trades = pd.DataFrame([t for row in records for t in row["trades"]])
    profit = df.profit.iloc[-1]
    unreal = held.pnl.sum() if len(held) else 0.0
    fees = trades.fee.sum() if len(trades) else 0.0
    metrics(
        [
            (tr("שווי התיק", "Equity"), money(s["equity"])),
            (tr("רווח / הפסד נטו", "Net P&L"), money(profit)),
            (
                tr("תשואה מצטברת", "Time-weighted return"),
                f"{100 * (df.growth.iloc[-1] - 1):+.2f}%",
            ),
            (tr("מזומן", "Cash"), money(s["cash"])),
        ]
    )
    metrics(
        [
            (tr("מושקע", "Invested"), money(s["equity"] - s["cash"])),
            (tr("רווח ממומש", "Realized"), money(profit - unreal)),
            (tr("רווח פתוח", "Unrealized"), money(unreal)),
            (tr("עמלות ששולמו", "Fees"), money(fees)),
        ]
    )
    if s.get("warning"):
        st.warning(s["warning"])
    if len(df) == 1:
        st.info(
            tr(
                "זה יום המדידה הראשון. אין עדיין עסקאות שבוצעו או תשואה יומית למדידה. ההוראות למטה הן תכנון בלבד.",
                "First observation. No fills or measurable daily return yet. Orders below are plans only.",
            )
        )
    else:
        periods = {"1D": 2, "1M": 22, "3M": 64, "1Y": 253, "All": len(df)}
        window = st.radio(tr("טווח", "Period"), list(periods), index=4, horizontal=True)
        curves = (
            df[["growth", "SPY", "QQQ"]]
            .tail(periods[window])
            .rename(columns={"growth": "V8"})
        )
        chart((curves / curves.iloc[0] - 1) * 100, True)
        metrics(
            [
                (
                    k,
                    f"{100 * (df.growth.iloc[-1] / df.growth.iloc[-n] - 1):+.2f}%"
                    if len(df) >= n
                    else "—",
                )
                for k, n in periods.items()
                if k != "All"
            ]
        )
    irr = xirr(df)
    st.caption(
        tr("ירידה מרבית", "Max drawdown")
        + f"  {df.drawdown.min():.2f}%   •   XIRR  "
        + (f"{irr:.2f}%" if irr is not None else "—")
        + "   •   "
        + tr("תנועות הון נטו", "Net flows")
        + "  "
        + money(df.flow.sum())
        + "   •   "
        + tr("החלקה", "Slippage")
        + "  "
        + money(trades.slippage.sum() if len(trades) else 0)
    )
    st.subheader(tr("פוזיציות פתוחות", "Positions") + f"  ·  {len(held)}")
    if held.empty:
        st.caption(tr("כל היתרה במזומן", "All cash"))
    else:
        grid(held)
        export(held, "positions")
    st.subheader(tr("הוראות ממתינות", "Pending orders") + f"  ·  {len(q)}")
    if not q.empty:
        st.caption(
            tr("שווי קניות משוער לפי הסגירה", "Planned buys at close")
            + "  "
            + money(q.loc[q.action == "BUY", "estimated"].sum())
            + "   •   "
            + tr("יעד חשיפה", "Target exposure")
            + f"  {s['budget']:.0%}"
        )
        grid(q)
        export(q, "orders")
    st.subheader(tr("היסטוריית עסקאות", "Fills"))
    if len(trades):
        grid(trades)
        export(trades, "fills")
        for field in ("ticker", "group"):
            grid(trades.groupby(field)[["pnl", "fee", "slippage"]].sum().reset_index())
    else:
        st.caption(tr("טרם נרשם ביצוע", "No fills recorded"))
    export(df.reset_index(), "ledger")

elif page == 1:
    windows = {
        "continuous": tr("תיק רציף  ·  2000–2026", "Continuous · 2000–2026"),
        "recent": tr("הרכב היסטורי  ·  2015–2026", "Historical members · 2015–2026"),
        "late": "2024–2026",
        "early": "2000–2014",
        "factors": "2018–2023",
        "surprises": "EPS · 2025–2026",
        "fixed": "V7 · 139 · Next open",
        "control": "V7 · 139 · Next close",
    }
    key = st.selectbox(
        tr("תקופת הבדיקה", "Test window"), windows.keys(), format_func=windows.get
    )
    folder, d = report(key)
    results = pd.DataFrame(d["results"]).T
    model = st.selectbox(
        tr("גרסה להשוואה", "Compare"),
        [x for x in results.index if x not in ("SPY", "QQQ")],
        index=list(results.index[2:]).index("8.10 Pro"),
    )
    selected = results.loc[model]
    st.caption(
        tr("ביצוע בסגירה הבאה", "Next close execution")
        if key != "fixed"
        else tr("ביצוע בפתיחה הבאה", "Next open execution")
    )
    st.caption(
        f"{d['start']}   →   {d['end']}    •    {d['sessions']:,} sessions   •   $10,000   •   "
        + tr("הדמיה היסטורית בלבד", "Historical simulation only")
    )
    metrics(
        [
            (model, f"{selected.net:+.2f}%"),
            ("SPY", f"{results.loc['SPY', 'net']:+.2f}%"),
            (tr("פער בנקודות אחוז", "Spread in pp"), f"{selected.excess:+.2f}"),
            (tr("ירידה מרבית", "Max drawdown"), f"{selected.drawdown:.2f}%"),
        ]
    )
    curves = pd.read_csv(folder / "curves.csv", index_col=0, parse_dates=True)
    compare = st.multiselect(
        tr("קווי השוואה", "Overlay"),
        [k for k in curves if k != model],
        default=[
            x
            for x in ["SPY", "QQQ", "8.11 Patient", "leaders"]
            if x in curves and x != model
        ],
        max_selections=5,
    )
    data = curves[[model] + compare]
    dd = st.toggle(tr("הצג ירידה מהשיא", "Drawdown"))
    chart((data / data.cummax() - 1) * 100 if dd else data, dd)
    if model in d["cases"]:
        metrics(
            [
                ("CAGR", f"{selected.cagr:.2f}%"),
                ("Sharpe", f"{selected.sharpe:.2f}"),
                (tr("חשיפה ממוצעת", "Mean exposure"), f"{selected.exposure:.1f}%"),
                (
                    tr("עמלות והחלקה", "Fees & slippage"),
                    money(selected.fees + selected.slippage),
                ),
            ]
        )
        st.caption(
            tr("מספר סגירות עם תמורה משוערת", "Estimated settlements")
            + f"  {int(selected.settlements)}"
        )
        with st.expander(tr("כללים שנבדקו", "Rules tested")):
            st.json(d["cases"][model])
    if key in ("fixed", "control"):
        st.warning(
            tr(
                "רשימת נכסים שנבחרה בדיעבד. 137 נכסים לדירוג ושתי קרנות ייחוס. קיימת הטיית שרידות.",
                "Retrospective list. 137 ranked instruments plus two benchmarks. Survivorship bias.",
            )
        )
    else:
        st.caption(
            tr("מניות שהיו במדד", "Historical members")
            + f"  {d['members']}   •   "
            + tr("מחוץ למדד בסוף החלון", "No longer in index at window end")
            + f"  {d['former']}   •   "
            + tr("ימי מניה ללא סגירה", "Missing member-days")
            + f"  {d['missing']:,}"
        )
    st.caption(
        tr(
            "עלות לכל צד 0.10% עמלה ו־0.05% החלקה. ברירת המחדל במקרה של חמישה מחירים חסרים היא 90% מהמחיר האחרון. זו הנחה. חדשות ודוחות היסטוריים חלקיים.",
            "Per side 10 bp fee and 5 bp slippage. Assumed recovery of 90% after five missing marks. Partial historical fundamentals and news.",
        )
    )
    st.subheader(tr("כל הגרסאות והעלויות", "All cases and costs"))
    grid(results.rename_axis("model").reset_index().round(3))
    export(results.rename_axis("model").reset_index(), "research-" + key)
    with st.expander(
        tr("שנים, בדיקה מתגלגלת וכיסוי מידע", "Annual, walk-forward & coverage")
    ):
        annual = pd.read_csv(folder / "annual.csv", index_col=0)
        st.dataframe(annual[data.columns].round(2))
        if d["walk"]:
            grid(pd.DataFrame(d["walk"]))
        st.json(
            {
                "Pro bootstrap": d["bootstrap"],
                "valid symbol days": d["valid"],
                "evidence days": d["coverage"],
            }
        )
        grid(pd.read_csv(folder / "deciles.csv"))
    with st.expander(tr("ייחוס ביצועים ועסקאות של Pro", "Pro trades and attribution")):
        log = pd.read_csv(folder / "trades.csv")
        field = st.selectbox(tr("קיבוץ", "Group by"), ["ticker", "group", "reason"])
        grid(
            log.groupby(field)[["pnl", "fee", "slippage"]]
            .sum()
            .sort_values("pnl", ascending=False)
            .reset_index()
        )
        grid(log)
        export(log, "pro-" + key)
elif page == 2:
    st.caption(
        tr(
            "השינויים נשמרים רק לחשבון המדומה המקומי. ההוראות הקיימות נשארות בתוקף עד להחלטה הבאה.",
            "Changes apply to local paper only. Existing orders remain in effect through the next decision.",
        )
    )
    name = st.selectbox(
        tr("אסטרטגיה מוצעת", "Proposed strategy"), list(STYLES) + ["Custom"]
    )
    base = STYLES.get(name, Rules(**active["rules"]))
    profile = st.radio(
        tr("פרופיל סיכון", "Risk profile"),
        list(PROFILES),
        index=list(PROFILES).index(base.profile),
        horizontal=True,
        key="risk" + name,
    )
    config = replace(base, profile=profile)
    if name == "Custom":
        core = st.slider("SPY %", 0, 70, int(base.core * 100), 5)
        floor = st.slider(tr("סף דירוג", "Score floor"), 40, 90, int(base.threshold))
        config = replace(
            config,
            core=core / 100,
            threshold=floor,
            dynamic=st.checkbox("Dynamic", base.dynamic),
            finance=st.checkbox("Fundamentals", base.finance),
            news=st.checkbox("Headlines", base.news),
            eps=st.checkbox("EPS", base.eps),
            trim=st.checkbox("Partial profit", base.trim),
            pyramid=st.checkbox("Pyramid", base.pyramid),
            sizing=st.selectbox(
                "Sizing", ["equal", "vol", "score", "minvar", "hrp", "risk"]
            ),
        )
    risk, cap, sector, slots = PROFILES[profile]
    metrics(
        [
            (tr("סיכון התחלתי לנייר", "Entry risk"), f"{risk:.2%}"),
            (tr("מניית לוויין", "Satellite cap"), f"{cap:.0%}"),
            (tr("סקטור לוויין", "Satellite sector"), f"{sector:.0%}"),
            (tr("ליבת SPY מהתקציב", "Core share"), f"{config.core:.0%}"),
        ]
    )
    policies = {
        "flat": tr("המתנה לתיק ריק", "Wait until flat"),
        "new": tr("שמירת הגנות קודמות להחזקות", "Keep existing protective exits"),
        "gradual": tr("מעבר הדרגתי", "Gradual rotation"),
        "rebalance": tr("איזון בהחלטה הבאה", "Rebalance at next decision"),
    }
    policy = st.selectbox(
        tr("ניהול המעבר", "Transition"), list(policies), format_func=policies.get
    )
    st.subheader(tr("תצוגה מקדימה לפי המחירים האחרונים", "Preview at latest marks"))
    preview = pd.DataFrame(last["ranking"]).set_index("ticker")
    panel = read("forward/" + last["day"])
    for k in ["growth", "quality", "news", "value", "earnings"]:
        if k not in preview:
            continue
        a = getattr(panel, k).copy()
        a[-1] = preview.loc[panel.names, k].astype(float)
        setattr(panel, k, a)
    sim = restore(s)
    targets = plan(panel, len(panel.dates) - 1, sim, config, True)
    grid(
        pd.DataFrame(
            [
                {
                    "ticker": panel.names[j],
                    "target_pct": round(100 * w, 2),
                    "reason": reason,
                }
                for j, (w, reason) in targets.items()
            ],
            columns=["ticker", "target_pct", "reason"],
        )
    )
    st.caption(
        tr(
            "היעדים מחושבים לפני מעבר, מילוי, עלויות ומגבלת מזומן. תרחיש בלבד.",
            "Targets precede transition, fills, costs and cash constraints. Scenario only.",
        )
    )
    comparison = st.selectbox(
        tr("תקופה לבדיקה", "Research period"),
        ["recent", "continuous", "early", "late", "factors"],
        format_func=lambda x: " → ".join(WINDOWS[x][1:]),
    )
    if config.style == "events" and "earnings" not in preview.dropna(axis=1, how="all"):
        st.warning(
            tr(
                "אין כעת נתוני הפתעות רווח בהחלטה השמורה. המודל יחכה לנתונים חדשים.",
                "No earnings surprises in this snapshot. Model will wait for new data.",
            )
        )
    if st.button(
        tr("בדיקה מול האסטרטגיה הנוכחית ומול SPY", "Compare to active strategy and SPY")
    ):
        tag, start, end = WINDOWS[comparison]
        p = read(tag)
        idx = p.dates.get_indexer(p.dates[(p.dates >= start) & (p.dates <= end)])
        spy = pd.Series(p.c[idx, p.spy].astype(float), index=p.dates[idx])
        lines = {"SPY": spy / spy.iloc[0] * 10000}
        for label, r in [("Active", Rules(**active["rules"])), ("Proposal", config)]:
            lines[label] = run(p, idx, r)[0].equity
        chart(pd.DataFrame(lines))
        grid(
            pd.DataFrame({k: stats(v, spy) for k, v in lines.items()})
            .T.rename_axis("model")
            .reset_index()
        )
    confirmed = st.checkbox(
        tr(
            "בדקתי את התצוגה ואני מאשר שינוי מקומי בלבד",
            "I reviewed this local-only change",
        ),
        key=str((name, config, policy, len(changes))),
    )
    if st.button(
        tr("שמירת שינוי לחשבון המדומה", "Apply to local paper"),
        disabled=not confirmed,
        type="primary",
    ):
        change(name, config, policy, len(changes), last["day"])
        st.rerun()
    with st.expander(tr("יומן גרסאות", "Revision history")):
        st.json(changes)
elif page == 3:
    ranked = pd.DataFrame(last["ranking"])
    st.caption(
        tr("רוחב השוק", "Breadth")
        + f"  {last['breadth']:.1%}   •   "
        + tr("תקציב השקעה", "Risk budget")
        + f"  {s['budget']:.0%}"
    )
    symbol = st.selectbox(tr("בדיקת נייר", "Inspect symbol"), ranked.ticker)
    selected = ranked[ranked.ticker == symbol].iloc[0]
    metrics(
        [
            (symbol, money(selected.price)),
            (tr("ציון", "Score"), f"{selected.score:.1f}"),
            (tr("תבנית", "Pattern"), selected.setup),
            (tr("החלטה", "Decision"), selected.reason),
        ]
    )
    prices = pd.read_parquet(
        ROOT / "forward" / last["day"] / (symbol + ".parquet")
    ).Close
    chart(
        pd.DataFrame(
            {
                symbol: prices,
                "MA50": prices.rolling(50).mean(),
                "MA200": prices.rolling(200).mean(),
            }
        ).tail(160)
    )
    reasons = st.multiselect(
        tr("סינון החלטה", "Decision filter"), ranked.reason.unique()
    )
    grid(ranked[ranked.reason.isin(reasons)] if reasons else ranked)
    export(ranked, "ranking")
else:
    if page == 4:
        news = pd.DataFrame(last["articles"])
        st.caption(
            tr(
                "ניתוח כותרות בלבד. סיווג מעודכן מוצג לצד הקטגוריה שנשמרה בעת ההחלטה. לא נשלחו נתונים למודל חיצוני.",
                "Title analysis only. Updated event alongside category saved at decision. No external AI calls.",
            )
        )
        if not news.empty:
            news["review"] = news.title.map(
                lambda t: ", ".join(classify(t)) or "context"
            )
            all_items = st.toggle(tr("כולל כותרות רקע", "Include context"))
            symbols = st.multiselect(
                tr("ניירות", "Symbols"), sorted(news.ticker.unique())
            )
            if not all_items:
                news = news[news.review != "context"]
            if symbols:
                news = news[news.ticker.isin(symbols)]
            grid(
                news[
                    ["ticker", "review", "event", "title", "source", "published", "url"]
                ],
                column_config={
                    "url": st.column_config.LinkColumn("Source", display_text="↗")
                },
            )
        st.subheader(tr("דוחות שנקלטו בנפרד", "Latest earnings observations"))
        files = sorted((ROOT / "forward" / last["day"]).glob("*.profiles"))
        if files:
            items = json.loads(files[-1].read_text(encoding="utf8"))
            observed = []
            for item in items:
                if item.get("eps"):
                    stamp, actual, estimate = item["eps"]
                    observed.append(
                        {
                            "ticker": item["ticker"],
                            "reported": stamp[:10],
                            "EPS": actual,
                            "estimate": estimate,
                            "surprise_pct": round(
                                100 * (actual - estimate) / abs(estimate), 2
                            )
                            if abs(estimate) >= 0.05
                            else None,
                            "impact": round(surprise(actual, estimate), 2),
                            "seen_UTC": item["seen"][:16],
                            "seen_by_decision": item["seen"] <= last["seen"],
                        }
                    )
            if observed:
                st.caption(
                    tr(
                        "מקור Yahoo Finance. תצפיות שהגיעו אחרי ההחלטה לא שינו את דירוג הבוט. ההערכה אינה בהכרח התחזית המקורית.",
                        "Yahoo Finance. Later observations do not change the saved decision. Consensus vintage unverified.",
                    )
                )
                grid(pd.DataFrame(observed))
        st.subheader(tr("כיסוי דוחות היסטוריים", "Historical earnings coverage"))
        for k in ["factors", "surprises", "late"]:
            _, d = report(k)
            st.caption(d["start"] + " → " + d["end"] + "  ·  " + str(d["coverage"]))
    else:
        st.warning(
            tr(
                "צילום ארכיוני מ־16.12.2026 בשעה 13:43 UTC. היתרות אינן מתעדכנות מהשרת ואינן חלק מתיק V8.",
                "Archived 16 Dec 2026, 13:43 UTC. Separate paper accounts, no live sync.",
            )
        )
        for title, initial, start, amount, fee in [
            ("Committee", 300000, 297797.70, 294637.21, 2156.19),
            ("Trend Scanner", 10000, 10000, 8828.75, 107.43),
        ]:
            st.subheader(title)
            metrics(
                [
                    (tr("שווי אחרון", "Last equity"), money(amount)),
                    (tr("מאז פתיחה", "Lifetime P&L"), money(amount - initial)),
                    (
                        tr("מאז 19 בספטמבר", "Since 19 Sep"),
                        f"{amount / start - 1:+.2%}",
                    ),
                    (tr("עמלות בניסוי", "Trial fees"), money(fee)),
                ]
            )
        st.caption(
            tr(
                "הנתונים נלקחו ממסמך זיכרון הניסוי. אין היסטוריה יומית מלאה לשני החשבונות.",
                "Source is the experiment log. Daily history is incomplete.",
            )
        )
