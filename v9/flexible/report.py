"""Rebuild the Hebrew offline report from auditable V9.1 outputs."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from v8.adaptive.report import periods, table
from v8.rotation.report import gate
from v9.flexible import OUT
from v9.flexible.replay import MODELS as NAMES
from v9.flexible.replay import SCENARIOS, WINDOWS, snapshot
from v9.flexible.validation import evaluate, stability

MODELS = [
    "SPY",
    "base_2x",
    "full_2x",
    "guard_2x",
    "peers_2x",
    "flex_2x",
    "exposure_2x",
]
LABELS = ["SPY", "בסיס 70/30", "V9.1", "מדד עם הגנה", "ענף", "סינון", "חשיפה"]
COLORS = ["#203f62", "#4c64c5", "#008169", "#b25a21", "#783cb1", "#ba3460", "#72632a"]
YEARS = {
    2000: "2000–26",
    2015: "2015–26",
    2024: "2024–26",
    1996: "1996–99",
    1994: "1994–95",
    1990: "1990–93",
    "dec": "12/26",
}
DESCRIPTIONS = {
    "base": "בסיס 70/30",
    "guard": "מדד עם הגנה",
    "peers": "דירוג ענפי",
    "flex": "סינון מניות",
    "exposure": "חשיפה",
    "peers_flex": "ענף וסינון",
    "peers_exposure": "ענף וחשיפה",
    "flex_exposure": "סינון וחשיפה",
    "full": "V9.1 מלאה",
}


def verify(y):
    e = pd.read_csv(OUT / f"equity-{y}.csv", index_col=0, parse_dates=True)
    m = pd.read_csv(OUT / f"metrics-{y}.csv", index_col=0)
    if (
        not e.index.is_unique
        or not e.index.is_monotonic_increasing
        or not np.isfinite(e.values).all()
        or e.min().min() <= 0
        or m.unpriced.sum() != 0
    ):
        raise ValueError("invalid path or unresolved settlement")
    years = (e.index[-1] - e.index[0]).days / 365.25
    np.testing.assert_allclose(e.iloc[0], 10000)
    np.testing.assert_allclose(e.iloc[-1], m.final)
    np.testing.assert_allclose(100 * (e / e.cummax() - 1).min(), m.drawdown, atol=1e-5)
    power = 1 if y == "dec" else 1 / years
    target = "net" if y == "dec" else "cagr"
    np.testing.assert_allclose(
        100 * ((e.iloc[-1] / 10000) ** power - 1), m[target], atol=1e-5
    )
    stages = None
    for model in NAMES:
        for scenario, (cost, delay, _) in SCENARIOS.items():
            name = model + "_" + scenario
            a = m.loc[name]
            if y != "dec" and gate(e[name], e.SPY) != a.passed:
                raise ValueError("gate mismatch")
            d = pd.read_parquet(OUT / f"daily-{y}-{name}.parquet")
            t = pd.read_csv(OUT / f"trades-{y}-{name}.csv", parse_dates=["date"])
            pd.testing.assert_index_equal(e.index, d.index, check_names=False)
            if stages is None:
                stages = d.stage
            np.testing.assert_array_equal(d.stage, stages)
            if t.date.min() < e.index[delay] or (
                model == "guard" and not t.ticker.eq("SPY").all()
            ):
                raise ValueError("invalid timing or control")
            buys = t[t.action == "BUY"]
            np.testing.assert_array_equal(
                pd.to_datetime(buys.signal).to_numpy(),
                e.index[e.index.get_indexer(buys.date) - delay].to_numpy(),
            )
            stock = buys[buys.ticker != "SPY"]
            if ("flex" in model or model == "full") and (
                len(stock) != a.positive + a.marginal + a.insufficient
                or len(stock) != a.stock_buys
            ):
                raise ValueError("unclassified stock order")
            if len(stock) and d.stage.loc[pd.to_datetime(stock.signal)].gt(0).any():
                raise ValueError("stock bought on defensive signal")
            signed = t.qty.where(t.action == "BUY", -t.qty)
            flow = (-signed * t.fill - t.fee).groupby(t.date).sum()
            np.testing.assert_allclose(
                d.cash,
                10000 + flow.reindex(d.index, fill_value=0).cumsum(),
                atol=1e-5,
                rtol=0,
            )
            np.testing.assert_allclose(t.fee, t.qty * t.fill * 0.001 * cost, atol=1e-9)
            mark = t.fill / (1 + np.sign(signed) * cost * 0.0005)
            np.testing.assert_allclose(
                t.slippage, t.qty * abs(mark - t.fill), atol=1e-8
            )
            friction = (
                (t.fee + t.slippage)
                .groupby(t.date)
                .sum()
                .reindex(d.index, fill_value=0)
            )
            np.testing.assert_allclose(d.costs, friction, atol=1e-8)
            np.testing.assert_allclose(friction.sum(), a.costs, atol=2e-5)
            np.testing.assert_allclose(d.equity, e[name])
            np.testing.assert_allclose(d.spy + d.stocks + d.cash, e[name])
            alt = (1 - d.cash / d.equity).shift().fillna(0) * e.SPY.pct_change().fillna(
                0
            ) - friction / d.equity.shift().fillna(10000)
            np.testing.assert_allclose(10000 * (1 + alt).cumprod(), d.matched)
            np.testing.assert_allclose(
                100 * ((d.matched.iloc[-1] / 10000) ** power - 1), a.matched, atol=1e-5
            )
            if y in (1990, 1994, 1996) and model == "peers":
                np.testing.assert_allclose(e[name], e["base_" + scenario])
    print(y, "verified", len(e), "sessions", flush=True)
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
                        name="S&P 500 TR" if y == 1990 and label == "SPY" else label,
                        visible=(True if k in MODELS[:5] else "legendonly")
                        if i == 0
                        else False,
                        legendgroup=f"{y}-{k}",
                        showlegend=j == 1,
                        line={
                            "color": color,
                            "width": 1.7,
                            "dash": "dot" if k == "base_2x" else "solid",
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
                "label": YEARS[y],
                "method": "update",
                "args": [
                    {
                        "visible": [
                            (True if j < 10 else "legendonly") if a == i else False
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


def window(y, m):
    short = y == "dec"
    target = "net" if short else "cagr"
    ref = m.loc["SPY"]
    title = "תשואה מצטברת ל־13 ימי מסחר" if short else "תשואה שנתית מורכבת"
    note = (
        "חלון קצר להמחשה בלבד, ללא חישוב שנתי."
        if short
        else f"יעד שנתי <bdi>{ref.cagr + 1:.2f}%</bdi>"
    )
    if y in (1990, 1994, 1996):
        note += " · אין כיסוי דוחות וענפים. המסנן מתחיל ללא היסטוריית אימון מספקת."
    benchmark = "S&P 500 TR" if y == 1990 else "SPY"
    exposure = []
    rows = []
    diag = []
    stress = []
    guard = m.loc["guard_2x", target]
    for k in NAMES:
        a = m.loc[k + "_2x"]
        label = DESCRIPTIONS[k]
        passed = "—" if short else "כן" if a.passed else "לא"
        rows.append(
            [
                label,
                m.loc[k + "_1x", target],
                a[target],
                a.edge,
                a.drawdown,
                a.final,
                passed,
            ]
        )
        exposure.append(
            [
                label,
                int(a.stock_buys),
                a.stock_avg,
                a.bull_exposure,
                int(a.bull_entries),
            ]
        )
        diag.append(
            [
                label,
                a[target] - guard,
                a.matched,
                a.selection,
                a.stock_avg,
                int(a.orders),
                a.costs,
            ]
        )
        stress.append(
            [label, a[target], m.loc[k + "_late", target], m.loc[k + "_stress", target]]
        )

    def render(values, cols):
        return table(pd.DataFrame(values, columns=["גרסה", *cols]))

    return f"""
    <div class="panel" id="y{y}" {"hidden" if y != 2000 else ""}>
    <p>{title} · {benchmark} <bdi>{ref[target]:.2f}%</bdi> · {note}</p>
    {render(rows, ["רגילה %", "כפולה %", "פער מול המדד", "ירידה %", "שווי סופי $", "עמד ביעדים"])}
    <small>הפער בנקודות אחוז. הירידה המרבית, הפער, השווי והעמידה ביעד מתייחסים לעלויות כפולות. כיסוי רכיב עסקי אחד לפחות בדירוג הענפי מתוך ימי המניה הכשירים היה <bdi>{a.finance_coverage:.2f}%</bdi>.</small>
    <h3>איך הושקע הכסף?</h3>
    <p>משקל המניות הבודדות הוא ממוצע יומי. החשיפה בשוק עולה כוללת את המדד ואת המניות בימים שעמדו בהגדרת המגמה. העמודה האחרונה מונה כניסות חדשות במניות שנוספו בין איזונים במסגרת כללי השוק העולה.</p>
    {render(exposure, ["רכישות מניות", "משקל מניות %", "חשיפה בשוק עולה %", "כניסות ביניים"])}
    <details><summary>תרומת בחירת המניות ועלויות</summary>
    <p>הפער הראשון הוא מול תיק עצמאי שקונה רק SPY עם אותה הגנה. הבקרה בחשיפה זהה מחליפה את המניות ב־SPY בכל יום ושומרת על משקל המזומן ועל העלויות בפועל. תרומת הבחירה היא הפער מול הבקרה הזו בנקודות אחוז.</p>
    {render(diag, ["מול מדד עם הגנה", "בקרה %", "תרומת הבחירה", "מניות בתיק %", "פעולות", "עלויות $"])}
    </details><details><summary>השפעת עיכוב של יום ותמחור מחמיר למיזוגים</summary>
    {render(stress, ["כפולה %", "איחור %", "מיזוגים %"])}</details>
    <small><a href="metrics-{y}.csv">כל המדדים</a> · <a href="equity-{y}.csv">שווי יומי</a> · <a href="trades-{y}-base_2x.csv">עסקאות בסיס</a> · <a href="trades-{y}-full_2x.csv">עסקאות V9.1</a></small></div>"""


def build():
    if (
        sha256(Path(__file__).with_name("reconcile.py").read_bytes()).hexdigest()
        != (OUT / "settlement.sha256").read_text()
    ):
        raise ValueError("settlement changed")
    if snapshot() != (OUT / "inputs.txt").read_text(encoding="utf8"):
        raise ValueError("research inputs changed")
    for f in OUT.glob("forecast-*.csv"):
        audit = pd.read_csv(f, parse_dates=["latest_label"])
        if (pd.to_datetime(audit.latest_label).dt.year >= audit.year).any() or (
            (audit.months < 24) & audit.expected_excess.notna()
        ).any():
            raise ValueError("immature outcomes")
    curves = {}
    metrics = {}
    for y in WINDOWS:
        curves[y], metrics[y] = verify(y)
    e = curves[2000]
    d = pd.read_parquet(OUT / "daily-2000-full_2x.parquet")
    t = pd.read_csv(OUT / "trades-2000-full_2x.csv", parse_dates=["date"])
    buys = t[(t.ticker != "SPY") & (t.action == "BUY")]
    audit = pd.read_csv(OUT / "forecast-continuous-1.csv")
    eligible = audit[audit.min_score >= 60]
    years = pd.DataFrame(index=e.index.year.unique())
    years["trained_bins"] = eligible.groupby("year").expected_excess.count()
    years["max_forecast_pct"] = 100 * eligible.groupby("year").expected_excess.max()
    years["passing_bins_2x"] = (
        eligible.expected_excess.gt(0.0085).groupby(eligible.year).sum()
    )
    years["stock_purchases"] = (
        buys.groupby(buys.date.dt.year).size().reindex(years.index, fill_value=0)
    )
    years["stock_avg_pct"] = 100 * (d.stocks / d.equity).groupby(d.index.year).mean()
    for reason in ["positive", "marginal", "insufficient"]:
        years[reason] = (
            buys.approval.eq(reason)
            .groupby(buys.date.dt.year)
            .sum()
            .reindex(years.index, fill_value=0)
        )
    years.to_csv(OUT / "selection-audit.csv", index_label="year")
    blocks = evaluate(e)
    blocks.to_csv(OUT / "five-year.csv", index=False)
    summary = stability(blocks)
    summary.to_csv(OUT / "stability.csv")
    stable = (
        summary.loc[list(NAMES)]
        .rename(index=DESCRIPTIONS)
        .rename_axis("גרסה")
        .reset_index()
    )
    stable.stable = stable.stable.map({True: "כן", False: "לא"})
    stable.columns = [
        "גרסה",
        "עברו מתוך 5",
        "מהן מ־2010",
        "יציבות",
        "עברו מתוך 22",
        "פער חציוני",
    ]
    sub = periods(e)
    sub.to_csv(OUT / "periods.csv", index=False)
    annual = e.groupby(e.index.year).last()
    annual = 100 * (annual / annual.shift().fillna(10000) - 1)
    annual.to_csv(OUT / "annual.csv", index_label="year")
    np.testing.assert_allclose((1 + annual / 100).prod(), e.iloc[-1] / 10000)
    pd.concat(metrics, names=["start", "model"]).to_csv(OUT / "all-results.csv")
    rows = sub[["period", *MODELS]].copy()
    rows.columns = ["תקופה", *LABELS]
    buttons = "".join(
        f'<button data-year="{y}" aria-pressed="{str(y == 2000).lower()}">{label}</button>'
        for y, label in YEARS.items()
    )
    page = Path(__file__).with_name("template.html").read_text(encoding="utf8")
    for k, v in {
        "buttons": buttons,
        "stability": table(stable),
        "audit": table(
            years.rename_axis("שנה")
            .reset_index()
            .rename(
                columns={
                    "trained_bins": "קבוצות עם אומדן",
                    "max_forecast_pct": "יתרון מרבי חזוי %",
                    "passing_bins_2x": "קבוצות שעברו",
                    "stock_purchases": "רכישות",
                    "stock_avg_pct": "משקל מניות %",
                    "positive": "מעל הסף",
                    "marginal": "מתחת לסף",
                    "insufficient": "אין אומדן",
                }
            )
        ),
        "wins": str(blocks.loc[blocks.model == "full", "passed"].sum()),
        "median": f"{blocks.loc[blocks.model == 'full', 'edge'].median():.2f}",
        "isolated": str(
            blocks.loc[(blocks.model == "full") & blocks.disjoint, "passed"].sum()
        ),
        "windows": "".join(window(y, m) for y, m in metrics.items()),
        "periods": table(rows),
        "chart": chart(curves),
    }.items():
        page = page.replace("@@" + k + "@@", v)
    (OUT / "V91.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    build()
