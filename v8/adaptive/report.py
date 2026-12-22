"""Audit the stored paths and build the local interactive comparison."""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from v8.adaptive import OUT
from v8.adaptive.replay import cases

KEYS = ["SPY", "V8.4 2x", "Selection 2x", "Stages", "V8.5 2x", "V8.6 2x"]
WINDOWS = [2000, 2015, 2024, 1996]


def load(year):
    m = pd.read_csv(OUT / f"metrics-{year}.csv", index_col=0)
    e = pd.read_csv(OUT / f"equity-{year}.csv", index_col=0, parse_dates=True)
    if (
        m.unpriced.sum()
        or set(e) != set(m.index)
        or not set(cases()).issubset(e)
        or not m.loc[list(cases()), "unpriced"].eq(0).all()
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
        name = "V8.6" + key
        factor = 2 if key else 1
        signed = t.qty.where(t.action == "BUY", -t.qty)
        cashflow = (-signed * t.fill - t.fee).groupby(t.date).sum()
        np.testing.assert_allclose(
            d.cash, 10000 + cashflow.reindex(d.index, fill_value=0).cumsum(), atol=1e-6
        )
        np.testing.assert_allclose(t.fee, t.qty * t.fill * 0.001 * factor, atol=1e-9)
        mark = t.fill / (1 + np.sign(signed) * factor * 0.0005)
        np.testing.assert_allclose(t.slippage, t.qty * abs(mark - t.fill), atol=1e-8)
        np.testing.assert_allclose(d.equity, e[name])
        np.testing.assert_allclose(
            t.fee.sum() + t.slippage.sum(), m.loc[name, "costs"], atol=2e-5
        )
        np.testing.assert_allclose(
            d.weight.shift().iloc[1:] * e.SPY.pct_change().iloc[1:],
            e["Matched" + key].pct_change().iloc[1:],
            atol=1e-10,
        )
        buys = t[(t.action == "BUY") & (t.reason != "staged recovery")]
        if d.stage.gt(0).shift(1, fill_value=False).loc[buys.date].any():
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
        for key, color in zip(
            KEYS, ["#30415b", "#ab692b", "#7c6bb1", "#1377c2", "#ae5274", "#007e74"]
        ):
            values = e[key]
            for j, y in enumerate([values, 100 * (values / values.cummax() - 1)], 1):
                fig.add_trace(
                    go.Scatter(
                        x=e.index,
                        y=y,
                        name="דירוג בלבד"
                        if key == "Selection 2x"
                        else "Stages 2x"
                        if key == "Stages"
                        else key,
                        visible=i == 0,
                        mode="lines",
                        showlegend=j == 1,
                        legendgroup=key,
                        line={
                            "color": color,
                            "width": 2.3 if key == "V8.6 2x" else 1.45,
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
                    {
                        "visible": [
                            k == i
                            for k in range(len(curves))
                            for _ in range(len(KEYS) * 2)
                        ]
                    },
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
    metrics, curves = {}, {}
    for y in WINDOWS:
        metrics[y], curves[y] = load(y)
    e = curves[2000]
    m = metrics[2000]
    a = m.loc["V8.6 2x"]
    ref = m.loc["SPY"]
    history = periods(e)
    history.to_csv(OUT / "periods.csv", index=False)
    years = e.groupby(e.index.year).last()
    annual = 100 * (years / years.shift().fillna(10000) - 1)
    np.testing.assert_allclose((1 + annual / 100).prod(), e.iloc[-1] / 10000)
    annual.to_csv(OUT / "annual.csv", index_label="year")
    train = pd.read_csv(
        OUT / "training-continuous-extended.csv",
        parse_dates=["last_label", "predict_from", "first_signal"],
    )
    if not (
        (train.last_label < train.predict_from)
        & (train.months >= 36)
        & (train.first_signal.dt.year >= train.year - 5)
    ).all():
        raise ValueError("invalid training horizon")
    first = int(train.year.min())
    trained = e.loc[e.index.year < first].tail(1).index[0]
    later = e.loc[trained:]
    rates = 100 * (
        (later.iloc[-1] / later.iloc[0]) ** (365.25 / (later.index[-1] - trained).days)
        - 1
    )
    print("post warmup", first, rates[["SPY", "Static", "V8.6 2x"]].to_dict())
    stress = crises(e)
    stress.to_csv(OUT / "crises.csv", index=False)
    cross = stress.pivot(
        index=["peak", "trough"], columns="model", values=["drop", "rebound"]
    )
    cross = cross[
        [(x, k) for x in ["drop", "rebound"] for k in ("SPY", "V8.5 2x", "V8.6 2x")]
    ]
    cross.columns = [
        f"{k} {label}" for label in ("ירידה", "תיקון") for k in ("SPY", "V8.5", "V8.6")
    ]
    ren = {"Selection 2x": "בסיס", "Stages": "מדרגות", "period": "תקופה", "date": "שנה"}
    comparison = pd.DataFrame(
        [
            {
                "תקופה": str(y) if y != 1996 else "1996–1999",
                **{k: d.loc[k, "cagr"] for k in KEYS},
                "פער שנתי": d.loc["V8.6 2x", "edge"],
                "ירידה מרבית": d.loc["V8.6 2x", "drawdown"],
            }
            for y, d in metrics.items()
        ]
    ).rename(columns=ren)
    names = {
        "Selection 2x": "בסיס הניסוי",
        "Stages": "בסיס והגנה מדורגת",
        "Recovery": "מדרגות וחזרה מוקדמת",
        "Reports": "בסיס והרחבת דוחות",
        "Leaders": "בסיס והגדלת מובילות",
        "Walk": "בסיס ולמידה",
        "V8.6 2x": "שילוב מלא",
        "No guard": "ללא הגנה וחזרה מוקדמת",
        "Slow": "ללא חזרה מוקדמת",
        "Original reports": "ללא הרחבת דוחות",
        "Equal": "ללא הגדלת מובילות",
        "Static": "ללא למידה",
        "Delayed": "ביצוע באיחור יום",
        "Haircut": "הפחתה באומדני מיזוגים",
        "Matched 2x": "מדד בחשיפה תואמת",
    }
    sensitivity = (
        m.loc[list(names), ["cagr", "edge", "drawdown", "exposure", "final", "costs"]]
        .rename(index=names)
        .reset_index()
    )
    sensitivity.columns = [
        "תרחיש",
        "תשואה שנתית %",
        "פער שנתי",
        "ירידה %",
        "חשיפה %",
        "שווי $",
        "עלויות $",
    ]
    links = " · ".join(f'<a href="metrics-{y}.csv">{y}</a>' for y in WINDOWS)
    page = Path(__file__).with_name("template.html").read_text(encoding="utf-8")
    parts = {
        "target": f"{ref.cagr + 1:.2f}%",
        "rate": f"{a.cagr:.2f}%",
        "edge": f"{a.edge:+.2f}",
        "drop": f"{a.drawdown:.2f}%",
        "value": f"${a.final:,.0f}",
        "coverage": f"{a.old + a.quarter + a.annual:.2f}%",
        "before": f"{a.old:.2f}%",
        "links": links,
        "periods": table(history[["period", *KEYS]].rename(columns=ren)),
        "yearly": table(annual[KEYS].iloc[::-1].reset_index().rename(columns=ren)),
        "windows": table(comparison),
        "cases": table(sensitivity),
        "crises": table(
            cross.reset_index().rename(columns={"peak": "שיא", "trough": "שפל"})
        ),
        "first": str(first),
        "regular": f"{m.loc['V8.6', 'cagr']:.2f}%",
        "post": f"{rates['V8.6 2x']:.2f}%",
        "postspy": f"{rates.SPY:.2f}%",
        "poststatic": f"{rates.Static:.2f}%",
        "chart": chart(curves),
    }
    for key, value in parts.items():
        page = page.replace("@@" + key + "@@", value)
    (OUT / "V86.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    build()
