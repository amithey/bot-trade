"""Validate decisions and linked attribution. Export a standalone Hebrew dashboard."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from v8.adaptive.report import periods, table
from v8.rotation import OUT
from v8.rotation.replay import PARTS, SPLITS, cases

WINDOWS = (2000, 2015, 2024, 1996)
MODELS = ["SPY", "70_full", "60_full", "50_full", "70_base"]
LABELS = ["SPY", "70/30", "60/40", "50/50", "70/30 בסיס"]
COLORS = ["#21364e", "#09796d", "#3574c7", "#b85430", "#8b5cb3"]


def gate(curve, spy):
    years = (spy.index[-1] - spy.index[0]).days / 365.25
    edge = 100 * (
        (curve.iloc[-1] / curve.iloc[0]) ** (1 / years)
        - (spy.iloc[-1] / spy.iloc[0]) ** (1 / years)
    )
    return edge >= 1 and (curve / curve.cummax()).min() > 0.6


def verify(y):
    e = pd.read_csv(OUT / f"equity-{y}.csv", index_col=0, parse_dates=True)
    m = pd.read_csv(OUT / f"metrics-{y}.csv", index_col=0)
    if (
        not e.index.is_unique
        or not e.index.is_monotonic_increasing
        or not m.loc[list(cases()), "unpriced"].eq(0).all()
        or not np.isfinite(e.values).all()
        or e.min().min() <= 0
    ):
        raise ValueError("invalid series or unresolved settlement")
    years = (e.index[-1] - e.index[0]).days / 365.25
    np.testing.assert_allclose(e.iloc[0], 10000)
    np.testing.assert_allclose(e.iloc[-1], m.final)
    np.testing.assert_allclose(
        100 * ((e.iloc[-1] / 10000) ** (1 / years) - 1), m.cagr, atol=1e-5
    )
    np.testing.assert_allclose(100 * (e / e.cummax() - 1).min(), m.drawdown, atol=1e-5)
    for name, spec in cases().items():
        a = m.loc[name]
        if gate(e[name], e.SPY) != a.passed:
            raise ValueError("gate mismatch")
        np.testing.assert_allclose(
            sum(a[k + "_linked"] for k in (*PARTS, "cash")),
            a.final - e.SPY.iloc[-1],
            atol=1e-5,
        )
        np.testing.assert_allclose(
            sum(a[k + "_avg"] for k in (*PARTS, "cash")), 100, atol=1e-6
        )
        if name.split("_", 1)[1] not in ("full", "normal", "stocks", "stocks_normal"):
            continue
        d = pd.read_csv(OUT / f"daily-{y}-{name}.csv", index_col=0, parse_dates=True)
        t = pd.read_csv(OUT / f"trades-{y}-{name}.csv", parse_dates=["date"])
        if (
            d.stage.gt(0)
            .shift(1, fill_value=False)
            .loc[t[(t.action == "BUY") & (t.reason != "staged recovery")].date]
            .any()
        ):
            raise ValueError("unapproved purchase during protection")
        if not spec.sectors and not d.sector.eq(0).all():
            raise ValueError("unexpected fund")
        signed = t.qty.where(t.action == "BUY", -t.qty)
        cashflow = (-signed * t.fill - t.fee).groupby(t.date).sum()
        np.testing.assert_allclose(
            d.cash, 10000 + cashflow.reindex(d.index, fill_value=0).cumsum(), atol=1e-6
        )
        np.testing.assert_allclose(t.fee, t.qty * t.fill * 0.001 * spec.cost, atol=1e-9)
        mark = t.fill / (1 + np.sign(signed) * spec.cost * 0.0005)
        np.testing.assert_allclose(t.slippage, t.qty * abs(mark - t.fill), atol=1e-8)
        np.testing.assert_allclose(t.fee.sum() + t.slippage.sum(), a.costs, atol=2e-5)
        np.testing.assert_allclose(d.equity, e[name])
        np.testing.assert_allclose(d.spy + d.stock + d.sector + d.cash, e[name])
        np.testing.assert_allclose(
            d.spy_pnl + d.sector_pnl + d.stock_pnl, d.equity.diff().fillna(0), atol=1e-6
        )
        alt = (
            d.spy_pnl
            + d.sector_pnl
            + d.stock.shift().fillna(0) * e.SPY.pct_change().fillna(0)
            - d.stock_cost
        )
        np.testing.assert_allclose(
            10000 * (1 + alt / d.equity.shift().fillna(10000)).cumprod(), d.matched
        )
    print(y, "passes", list(m[m.passed].index), flush=True)
    return e, m


def chart(curves):
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.07,
    )
    buttons = []
    for i, (y, e) in enumerate(curves.items()):
        for k, label, color in zip(MODELS, LABELS, COLORS):
            for j, s in enumerate((e[k], 100 * (e[k] / e[k].cummax() - 1)), 1):
                fig.add_trace(
                    go.Scatter(
                        x=s.index,
                        y=s,
                        name=label,
                        visible=i == 0,
                        legendgroup=k,
                        showlegend=j == 1,
                        line={
                            "color": color,
                            "width": 1.7,
                            "dash": "dot" if k == "70_base" else "solid",
                        },
                        hovertemplate=("%{y:$,.0f}" if j == 1 else "%{y:.2f}%")
                        + "<extra></extra>",
                        mode="lines",
                    ),
                    row=j,
                    col=1,
                )
        buttons.append(
            {
                "label": str(y) if y != 1996 else "1996–99",
                "method": "update",
                "args": [
                    {
                        "visible": [
                            a == i
                            for a in range(len(curves))
                            for _ in range(2 * len(MODELS))
                        ]
                    },
                    {
                        key + ".autorange": True
                        for key in ["xaxis", "xaxis2", "yaxis", "yaxis2"]
                    },
                ],
            }
        )
    fig.update_yaxes(
        type="log",
        tickformat=",.0f",
        tickvals=[5000, 7500, 10000, 15000, 20000, 30000, 50000, 75000, 100000],
        row=1,
        col=1,
    )
    fig.update_yaxes(ticksuffix="%", row=2, col=1)
    fig.update_yaxes(gridcolor="#e1e9ed")
    fig.update_xaxes(showgrid=False)
    fig.update_layout(
        height=530,
        margin={"t": 98, "b": 32, "r": 15, "l": 62},
        font={"family": "Arial", "color": "#243651"},
        plot_bgcolor="white",
        hovermode="x unified",
        legend={
            "orientation": "h",
            "x": 0.5,
            "xanchor": "center",
            "y": 1.01,
            "yanchor": "bottom",
        },
        updatemenus=[
            {
                "buttons": buttons,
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


def window(m, y):
    rows = []
    mix = []
    contrib = []
    costs = []
    for s in SPLITS:
        label = f"{s}/{100 - s}"
        a = m.loc[f"{s}_full"]
        b = m.loc[f"{s}_no_buffer"]
        rows.append(
            [
                label,
                m.loc[f"{s}_normal", "cagr"],
                a.cagr,
                a.edge,
                a.drawdown,
                a.final,
                "כן" if a.passed else "לא",
            ]
        )
        mix.append([label, a.spy_avg, a.stock_avg, a.sector_avg, a.cash_avg])
        contrib.append(
            [label, a.stock_pnl, a.sector_pnl, a.spy_pnl, a.matched, a.cagr - a.matched]
        )
        costs.append(
            [
                label,
                b.turnover,
                a.turnover,
                b.costs,
                a.costs,
                100 * (1 - a.turnover / b.turnover),
            ]
        )

    def render(rows, cols):
        return table(pd.DataFrame(rows, columns=["יעד", *cols]))

    checks = {
        "שילוב מלא": "full",
        "מניות ללא קרנות סקטור": "stocks",
        "ללא ציון איכות שנתי": "no_quality",
        "ללא צמצום תחלופה": "no_buffer",
        "ללא הגדלת מובילות": "no_tilt",
        "ביצוע באיחור יום": "late",
        "תמחור מיזוגים מחמיר": "stress",
        "בסיס ביחס קבוע": "base",
    }
    variants = [
        [label, *(m.loc[f"{s}_{k}", "cagr"] for s in SPLITS)]
        for label, k in checks.items()
    ]
    links = " · ".join(
        f'<a href="trades-{y}-{s}_full.csv">{s}/{100 - s}</a>' for s in SPLITS
    )
    ref = m.loc["SPY"]
    return f"""
    <div class="panel" id="y{y}" {"hidden" if y != 2000 else ""}>
    <p>תשואה שנתית של SPY <bdi>{ref.cagr:.2f}%</bdi> · יעד התשואה <bdi>{ref.cagr + 1:.2f}%</bdi> · ירידה מרבית במדד <bdi>{ref.drawdown:.2f}%</bdi></p>
    {render(rows, ["רגילה %", "כפולה %", "פער שנתי", "ירידה %", "שווי סופי $", "שני היעדים"])}
    <small>פער שנתי בנקודות אחוז מול SPY, ירידה, שווי ועמידה ביעדים מתייחסים לעלות כפולה.</small>
    <h3>המשקל היומי הממוצע בפועל באחוזים</h3>
    {render(mix, ["SPY", "מניות", "קרנות סקטור", "מזומן"])}
    <h3>תרומת בחירת המניות</h3>
    <p>הרווחים בדולרים כוללים עלויות ופוזיציות פתוחות. הבקרה מחליפה את המניות בתשואת SPY במשקל של אתמול, תוך שמירה על עלויות התיק. העמודה האחרונה היא פער התשואה השנתית בנקודות אחוז מול הבקרה.</p>
    {render(contrib, ["רווח מניות $", "רווח קרנות סקטור $", "רווח ליבה $", "בקרה %", "פער מול הבקרה"])}
    <h3>השפעת צמצום התחלופה</h3>
    <p>מחזור שנתי הוא שווי הקניות והמכירות יחד, חלקי שווי התיק הממוצע ומספר השנים. העלויות כוללות עמלה והחלקה לכל התקופה.</p>
    {render(costs, ["מחזור לפני", "מחזור אחרי", "עלות לפני $", "עלות אחרי $", "הפחתת מחזור %"])}
    <h3>תשואה שנתית בכל תרחיש בעלויות כפולות, באחוזים</h3>
    {table(pd.DataFrame(variants, columns=["תרחיש", "70/30", "60/40", "50/50"]))}
    <small><a href="metrics-{y}.csv">כל המדדים</a> · <a href="equity-{y}.csv">שווי יומי</a> · יומני מסחר מדומה &nbsp; {links}</small></div>"""


def build():
    frames = {}
    metrics = {}
    for y in WINDOWS:
        frames[y], metrics[y] = verify(y)
    e = frames[2000]
    sub = periods(e)
    sub.to_csv(OUT / "periods.csv", index=False)
    annual = e.groupby(e.index.year).last()
    annual = 100 * (annual / annual.shift().fillna(10000) - 1)
    annual.to_csv(OUT / "annual.csv", index_label="year")
    np.testing.assert_allclose((1 + annual / 100).prod(), e.iloc[-1] / 10000)
    summary = pd.concat(metrics, names=["start", "model"])
    summary.to_csv(OUT / "all-results.csv")
    rows = sub[["period", *MODELS]].copy()
    rows.columns = ["תקופה", *LABELS]
    page = Path(__file__).with_name("template.html").read_text(encoding="utf8")
    for k, v in {
        "windows": "".join(window(m, y) for y, m in metrics.items()),
        "periods": table(rows),
        "chart": chart(frames),
    }.items():
        page = page.replace("@@" + k + "@@", v)
    (OUT / "V87.html").write_text(page, encoding="utf8")
    for line in (OUT / "inputs.txt").read_text(encoding="utf8").splitlines():
        digest, path = line.split(" ", 1)
        if sha256((OUT.parents[2] / path).read_bytes()).hexdigest() != digest:
            raise ValueError("input changed: " + path)


if __name__ == "__main__":
    build()
