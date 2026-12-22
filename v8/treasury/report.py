from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from v8.adaptive.report import periods, table
from v8.rotation.report import gate
from v8.treasury import OUT
from v8.treasury.replay import cases

WINDOWS = (2000, 2015, 2024, 1996)
MODELS = ["SPY", "00_2x", "15_2x", "01_2x", "02_2x", "04_2x", "08_2x"]
LABELS = ["SPY", "בסיס 70/30", "V8.8", "אג״ח", "תנודתיות", "מנצחות", "עלויות"]
COLORS = ["#21364e", "#09796d", "#c34a23", "#4786c4", "#a16f00", "#8b5cb3", "#cf497e"]


def verify(y):
    e = pd.read_csv(OUT / f"equity-{y}.csv", index_col=0, parse_dates=True)
    m = pd.read_csv(OUT / f"metrics-{y}.csv", index_col=0)
    quotes = pd.read_parquet(OUT / "treasuries.parquet").reindex(e.index)
    if (
        not e.index.is_unique
        or not e.index.is_monotonic_increasing
        or not np.isfinite(e.values).all()
        or e.min().min() <= 0
        or not m.loc[list(cases()), "unpriced"].eq(0).all()
    ):
        raise ValueError("invalid path or missing settlement")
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
        d = pd.read_parquet(OUT / f"daily-{y}-{name}.parquet")
        t = pd.read_csv(OUT / f"trades-{y}-{name}.csv", parse_dates=["date"])
        pd.testing.assert_index_equal(e.index, d.index, check_names=False)
        signed = t.qty.where(t.action == "BUY", -t.qty)
        flow = (-signed * t.fill - t.fee).groupby(t.date).sum()
        np.testing.assert_allclose(
            d.cash,
            10000 + flow.reindex(d.index, fill_value=0).cumsum(),
            atol=1e-5,
            rtol=0,
        )
        np.testing.assert_allclose(t.fee, t.qty * t.fill * 0.001 * spec.cost, atol=1e-9)
        mark = t.fill / (1 + np.sign(signed) * spec.cost * 0.0005)
        np.testing.assert_allclose(t.slippage, t.qty * abs(mark - t.fill), atol=1e-8)
        np.testing.assert_allclose(t.fee.sum() + t.slippage.sum(), a.costs, atol=2e-5)
        np.testing.assert_allclose(d.equity, e[name])
        np.testing.assert_allclose(d.spy + d.stocks + d.cash + d.treasury, e[name])
        fund = t.group.eq("Treasury")
        units = (
            signed.where(fund, 0)
            .groupby(t.date)
            .sum()
            .reindex(e.index, fill_value=0)
            .cumsum()
        )
        px = quotes[spec.symbol]
        np.testing.assert_allclose(units * px.fillna(0), d.treasury, atol=1e-6)
        np.testing.assert_allclose(mark[fund], px.loc[t.date[fund]])
        signal = d.stage.shift(spec.delay).loc[t.date[fund & (signed > 0)]]
        if (
            not (signal > 0).all()
            or (d.cash < -1e-5).any()
            or (d.treasury.loc[t.date[~fund & (signed > 0)]] > 0).any()
        ):
            raise ValueError("invalid reserve or reuse of funds")
        excess = (units.shift(1) * px.diff()).sum() - (
            t.fee[fund] + t.slippage[fund]
        ).sum()
        np.testing.assert_allclose(excess, a.fund_gain, atol=1e-6)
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
                        visible=(True if k in MODELS[:3] else "legendonly")
                        if i == 0
                        else False,
                        legendgroup=k,
                        showlegend=j == 1,
                        line={
                            "color": color,
                            "width": 1.7,
                            "dash": "dot" if k == "00_2x" else "solid",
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
                            (True if j < 6 else "legendonly") if a == i else False
                            for a in range(len(curves))
                            for j in range(2 * len(MODELS))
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
        margin={"t": 125, "b": 32, "r": 15, "l": 62},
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
                "y": 1.31,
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
    def render(rows, cols):
        return table(pd.DataFrame(rows, columns=["גרסה", *cols]))

    def name(n):
        return {0: "בסיס 70/30", 15: "V8.8 מלאה"}.get(
            n, " + ".join(s for i, s in enumerate(LABELS[3:]) if n & (1 << i))
        )

    def compare(n):
        a = m.loc[f"{n:02d}_2x"]
        return [
            name(n),
            m.loc[f"{n:02d}_1x", "cagr"],
            a.cagr,
            a.edge,
            a.drawdown,
            a.final,
            "כן" if a.passed else "לא",
        ]

    cols = ["רגילה %", "כפולה %", "פער שנתי", "ירידה %", "שווי סופי $", "עמד ביעדים"]
    primary = [0, 1, 2, 4, 8, 15]
    checks = {
        "00_2x": "בסיס",
        "keep_only": "עדיפות בלבד",
        "trail_only": "סטופ חדש בלבד",
        "04_2x": "עדיפות וסטופ",
        "15_2x": "שילוב מלא",
    }
    diag = [
        [
            v,
            *m.loc[
                k,
                ["cagr", "drawdown", "stock_days", "winner_days", "turnover", "costs"],
            ],
        ]
        for k, v in checks.items()
    ]
    other = {
        "BIL_only": "רק BIL",
        "BIL": "מלא עם BIL",
        "stress": "מלא בתמחור מחמיר",
        "late": "מלא באיחור יום",
        "base_late": "בסיס באיחור יום",
    }
    sensitivity = [
        [v, *m.loc[k, ["cagr", "edge", "drawdown", "final"]]] for k, v in other.items()
    ]
    costrows = [
        [
            name(n),
            *m.loc[
                f"{n:02d}_2x",
                [
                    "spy_avg",
                    "stocks_avg",
                    "treasury_avg",
                    "cash_avg",
                    "fund_gain",
                    "costs",
                ],
            ],
        ]
        for n in primary
    ]
    ref = m.loc["SPY"]
    return f"""
    <div class="panel" id="y{y}" {"hidden" if y != 2000 else ""}>
    <p>תשואה שנתית של SPY <bdi>{ref.cagr:.2f}%</bdi> · יעד <bdi>{ref.cagr + 1:.2f}%</bdi> · ירידת המדד מהשיא <bdi>{ref.drawdown:.2f}%</bdi> · שווי סופי במדד <bdi>${ref.final:,.0f}</bdi></p>
    {render([compare(n) for n in primary], cols)}
    <small>התשואה שנתית מורכבת. הפער מול SPY בנקודות אחוז, הירידה המרבית, השווי והעמידה ביעד מחושבים בעלויות כפולות.</small>
    <details><summary>עשרת הצירופים הנוספים</summary>{render([compare(n) for n in range(16) if n not in primary], cols)}</details>
    <h3>מה קרה למניות המרוויחות?</h3>
    <p>בדיקת המשך שמפרידה בין עדיפות למניות חזקות באיזון לבין הידוק הסטופ. הממוצעים בימים קלנדריים לפוזיציות מניות שנסגרו. המחזור מציג את היקף הקניות והמכירות השנתי ביחס לשווי התיק הממוצע.</p>
    {render(diag, ["שנתי %", "ירידה %", "ימי החזקה", "ימים במרוויחות", "מחזור", "עלויות $"])}
    <details><summary>משקלים יומיים ממוצעים באחוזים ועלויות מצטברות</summary>
    {render(costrows, ["SPY", "מניות", "אג״ח", "מזומן", "רווח אג״ח נטו $", "כל העלויות $"])}</details>
    <details><summary>רגישות לקרן האג״ח, למיזוגים וליום הביצוע</summary>
    {render(sensitivity, ["שנתי %", "פער שנתי", "ירידה %", "שווי סופי $"])}</details>
    <small><a href="metrics-{y}.csv">כל המדדים</a> · <a href="equity-{y}.csv">שווי יומי</a> · <a href="trades-{y}-00_2x.csv">יומן בסיס</a> · <a href="trades-{y}-15_2x.csv">יומן V8.8</a></small></div>"""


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
        "target": f"{metrics[2000].loc['SPY', 'cagr'] + 1:.2f}%",
        "stats": "".join(
            f"<div>{label}<b>{val:.2f}%</b></div>"
            for label, val in zip(
                [
                    "שנתי במדד SPY",
                    "שנתי בבסיס 70/30",
                    "שנתי ב־V8.8",
                    "ירידה מרבית ב־V8.8",
                ],
                [
                    *metrics[2000].loc[MODELS[:3], "cagr"],
                    metrics[2000].loc["15_2x", "drawdown"],
                ],
            )
        ),
        "windows": "".join(window(m, y) for y, m in metrics.items()),
        "periods": table(rows),
        "chart": chart(frames),
    }.items():
        page = page.replace("@@" + k + "@@", v)
    (OUT / "V88.html").write_text(page, encoding="utf8")
    for line in (OUT / "inputs.txt").read_text(encoding="utf8").splitlines():
        digest, path = line.split(" ", 1)
        if sha256((OUT.parents[2] / path).read_bytes()).hexdigest() != digest:
            raise ValueError("input changed: " + path)


if __name__ == "__main__":
    build()
