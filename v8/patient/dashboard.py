"""Standalone V8.3 research view with no account imports."""

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v8.patient.view import render

st.set_page_config(page_title="BotTrade • V8.3", layout="wide")
he = st.sidebar.radio("שפה / Language", ["עברית", "English"]) == "עברית"


def tr(a, b):
    return a if he else b


def metrics(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value, border=True)


def chart(df, percent):
    fig = go.Figure()
    for k, color in zip(df, ["#48d9b0", "#9fb6ff", "#f3b567", "#ad9bf4", "#e891ab"]):
        fig.add_scatter(
            x=df.index,
            y=df[k],
            name=k,
            line={"color": color, "width": 2},
            hovertemplate="%{y:.2f}%<extra>" + k + "</extra>",
        )
    fig.update_layout(
        height=420,
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.13},
        yaxis={"ticksuffix": "%" if percent else ""},
        margin={"t": 35, "b": 20, "l": 20, "r": 20},
    )
    st.plotly_chart(fig, width="stretch", theme=None)


def grid(frame):
    st.dataframe(frame, hide_index=True, width="stretch")


if he:
    st.html(
        "<style>h1,h2,h3,[data-testid=stMarkdownContainer] p {direction:rtl} [data-testid=stMetricValue]{direction:ltr}</style>"
    )
st.sidebar.title("BotTrade / V8.3")
st.sidebar.caption(
    tr("לקריאה בלבד • אין גישה לחשבון מסחר", "Read only • no trading account access")
)
render(st, tr, chart, grid, metrics)
