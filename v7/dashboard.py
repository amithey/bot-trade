"""Standalone, read-only V7 console. Never start a worker from Streamlit."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v7 import ROOT
from v7.paper import latest

st.set_page_config(page_title="BotTrade · V7", layout="wide")
st.title("BotTrade  /  V7")
st.caption("LOCAL PAPER ACCOUNT    •    US EQUITIES & ETFs    •    DAILY CLOSE")
record = latest()
if not record:
    st.info("No completed local paper decisions yet.")
    st.stop()

state = record["state"]
st.caption(f"Price session {record['date']}  ·  Decision recorded {record['seen'][:19]} UTC")
if record.get("warning"):
    st.warning(record["warning"])
if state["pause"] or state["emergency"]:
    st.warning(f"Risk pause · {state['pause']} sessions remaining · Emergency {state['emergency']}")
for col, label, value in zip(
    st.columns(5),
    ["Account value", "Cash", "Drawdown", "Regime", "Trend breadth"],
    [
        f"${record['equity']:,.2f}",
        f"${record['cash']:,.2f}",
        f"{record['drawdown']:.2%}",
        record["regime"].upper(),
        f"{record['breadth']:.1%}",
    ],
):
    col.metric(label, value)
research, ranking, portfolio, articles, monitor = st.tabs(
    ["Backtests", "Ranking", "Paper ledger", "Evidence", "Market monitor"]
)
with monitor:
    feeds = sorted((ROOT / "feeds").glob("*.json"))
    if feeds:
        feed = json.loads(feeds[-1].read_text(encoding="utf8"))
        with st.expander("Direct financial feeds · " + feed["seen"][:16] + " UTC"):
            if feed["failures"]:
                st.warning("Unavailable feeds · " + ", ".join(feed["failures"]))
            st.dataframe(
                pd.DataFrame(feed["events"]),
                hide_index=True,
                column_config={"url": st.column_config.LinkColumn("Source", display_text="Open")},
            )
    context = ROOT / "monitor.json"
    if context.exists():
        status = json.loads(context.read_text(encoding="utf8"))
        st.caption("Observation only · " + status["seen"] + " · FRED and Yahoo Finance")
        for message in status["alerts"]:
            st.warning(message)
        st.dataframe(pd.DataFrame(status["macro"]), hide_index=True)
        st.caption(
            "Distance from 10-bar average (%) on completed bars. Check timestamps for stale data."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {"symbol": t, "window": k, **v}
                    for t, group in status["symbols"].items()
                    for k, v in group.items()
                    if isinstance(v, dict)
                ]
            ),
            hide_index=True,
        )
    else:
        st.info("No market monitor snapshot available.")
with research:
    reports = sorted((ROOT / "research").glob("*/report.json"))
    if reports:
        path = reports[-1]
        report = json.loads(path.read_text())
        window = st.radio("Window", list(report["windows"]), horizontal=True)
        info = report["windows"][window]
        st.caption(
            f"{info['start']} — {info['end']} · Adjusted prices · Current universe, survivorship bias"
        )
        st.info(
            "Price simulations exclude today's financial profiles and news. Proxy runs use historical samples only."
        )
        frame = pd.read_csv(path.parent / f"{window}.csv", index_col=0, parse_dates=True)
        series = st.multiselect(
            "Growth of $10,000", frame.columns.tolist(), default=["SPY", "leaders", "V7 price", "QQQ"]
        )
        if series:
            st.line_chart(frame[series])
            st.caption("Decline from previous high (%)")
            st.line_chart(100 * (frame[series] / frame[series].cummax() - 1))
        st.dataframe(pd.DataFrame(info["results"]).T.round(2), width="stretch")
        with st.expander("Walk-forward · previous four years select next year's rule"):
            st.dataframe(pd.DataFrame(report["walk_forward"]).round(2), hide_index=True)
with ranking:
    table = pd.DataFrame(record["ranking"])
    st.caption(
        "Scores are not probabilities. A high score still requires an eligible setup and risk budget."
    )
    if not table.empty:
        st.bar_chart(table.groupby("sector").score.mean(), horizontal=True)
        st.dataframe(table.round(2), hide_index=True, width="stretch")
with portfolio:
    import sqlite3

    from v7.paper import DB

    with sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True) as con:
        rows = [json.loads(r[0]) for r in con.execute("SELECT payload FROM sessions ORDER BY day")]
    history = pd.DataFrame(
        [dict(date=r["date"], V7=r["equity"], **r["benchmarks"]) for r in rows]
    ).set_index("date")
    if len(history) > 1:
        st.line_chart(100 * (history / history.iloc[0] - 1))
    st.subheader("Open positions")
    if state["positions"]:
        st.dataframe(pd.DataFrame(state["positions"]).T)
    else:
        st.write("All cash")
    st.subheader("Pending for next open")
    if record["pending"]:
        st.dataframe(record["pending"])
    else:
        st.write("No orders")
    trades = [t for r in rows for t in r["trades"]]
    st.subheader("Fills")
    if trades:
        st.dataframe(pd.DataFrame(trades).drop(columns=["signal"], errors="ignore"))
    else:
        st.write("No fills")
    st.subheader("Decision log")
    st.dataframe(
        [
            {
                "date": r["date"],
                "regime": r["regime"],
                "cash": r["cash"],
                "equity": r["equity"],
                "queued": len(r["pending"]),
                "skipped": ", ".join(r["skipped"]),
            }
            for r in rows
        ]
    )
with articles:
    symbol = st.selectbox("Inspect source data", [r["ticker"] for r in record["ranking"]])
    info = record["evidence"].get(symbol, {})
    st.json({k: v for k, v in info.items() if k != "articles"}, expanded=False)
    notes = ROOT / "notes" / (record["date"] + ".json")
    if notes.exists():
        for n in json.loads(notes.read_text()):
            if n["ticker"] == symbol:
                st.json(n)
    for a in info.get("articles", []):
        st.text(a["title"])
        st.caption(f"{a['published'][:16]} · {a['source']} · {a['event']} · impact {a['impact']:+.1f}")
        st.link_button("Open source", a["url"])
