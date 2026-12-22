"""Read-only offline V8.3 experiment viewer."""

import pandas as pd

from v8.patient import OUT

WINDOWS = {
    2000: "2000 – 11/2026",
    2015: "2015 – 11/2026",
    2024: "2024 – 11/2026",
    1996: "1996 – 1999",
}


def render(st, tr, chart, grid, metrics):
    st.title(tr("Patient  /  מעבדת V8.3", "Patient  /  V8.3 lab"))
    st.caption(
        tr(
            "מחקר מקומי • 10,000 דולר בתחילת כל חלון • ללא מסחר",
            "Local research • $10,000 per window • no trading",
        )
    )
    if not all((OUT / f"metrics-{y}.csv").exists() for y in WINDOWS):
        st.info(tr("יש להשלים תחילה את הסימולציה", "Run the simulation first"))
        return
    label = st.radio(tr("טווח", "Window"), list(WINDOWS.values()), horizontal=True)
    start = next(y for y, v in WINDOWS.items() if v == label)
    d = pd.read_csv(OUT / f"metrics-{start}.csv", index_col=0)
    e = pd.read_csv(OUT / f"equity-{start}.csv", index_col=0, parse_dates=True)
    dynamic = st.toggle(tr("ליבה משתנה 70%–90%", "Dynamic core 70%–90%"))
    name = "V8.3 dynamic" if dynamic else "V8.3"
    prefix = "dynamic-" if dynamic else ""
    if prefix + "Beta" not in e:
        st.info(tr("החישוב טרם הסתיים", "Evaluation in progress"))
        return
    row = d.loc[name]
    metrics(
        [
            (tr("שווי בסיום", "Final value"), f"${row.final:,.0f}"),
            (tr("נטו", "Net"), f"{row.net:+.2f}%"),
            (
                tr("יתרון על SPY בנקודות אחוז", "Excess vs SPY in pp"),
                f"{row.excess:+.2f}",
            ),
            (tr("ירידה מרבית", "Max drawdown"), f"{row.drawdown:.2f}%"),
        ]
    )
    chosen = e[[name, "Patient", "SPY", prefix + "Exposure", prefix + "Beta"]]
    dd = st.toggle(tr("ירידה מהשיא", "Drawdown"))
    chart(
        (chosen / (chosen.cummax() if dd else chosen.iloc[0]) - 1) * 100, percent=True
    )
    st.caption(
        tr(
            "Exposure משקפת את משקל המניות בתיק. Beta משקפת את הרגישות הנגררת למדד. שתיהן מבוססות על סגירת היום הקודם וללא הוצאות.",
            "Exposure matches invested capital. Beta matches trailing market sensitivity. Both use prior close weights and zero costs.",
        )
    )
    metrics(
        [
            (tr("ליבה ממוצעת", "Average core"), f"{row.core:.1f}%"),
            (tr("חלונות שנתיים מעל SPY", "Rolling 252d wins"), f"{row.win252:.1f}%"),
            (
                tr("נטו בעלות כפולה", "Net at twice cost"),
                f"{d.loc[name + ' 2x', 'net']:+.2f}%",
            ),
            (tr("עלויות מסחר", "Trading costs"), f"${row.costs:,.0f}"),
        ]
    )
    st.info(
        tr(
            "ארכיון התחזיות השמישות מכסה את 2011 עד יוני 2020. ב־1996–1999 נבדקו מחירים בלבד. החלונות חופפים.",
            "Eligible guidance covers 2011 to June 2020. Only price rules are tested in 1996–99. Windows overlap.",
        )
    )
    choice = st.radio(
        tr("פירוט", "Inspect"),
        [
            tr("כל הגרסאות", "Variants"),
            tr("עסקאות", "Trades"),
            tr("כיסוי", "Coverage"),
            tr("דוחות", "Reports"),
            tr("תחזיות", "Guidance"),
        ],
        horizontal=True,
    )
    if choice == tr("כל הגרסאות", "Variants"):
        st.caption(
            tr(
                "Growth, Winners ו־News מוסיפים כל אחד רכיב בודד ל־Core 80%. הסיומת 2x מכפילה עלויות. late דוחה ביצוע ביום נוסף.",
                "Growth, Winners and News each add one feature to Core 80%. 2x doubles costs. Late delays execution one additional session.",
            )
        )
        grid(
            d.reset_index()[
                [
                    "model",
                    "net",
                    "cagr",
                    "drawdown",
                    "excess",
                    "vs_weight",
                    "vs_risk",
                    "core",
                    "exposure",
                    "costs",
                    "trades",
                    "kept",
                    "unpriced",
                ]
            ].round(2)
        )
    elif choice == tr("עסקאות", "Trades"):
        grid(pd.read_csv(OUT / f"{prefix}trades-{start}.csv").iloc[::-1].round(4))
    elif choice == tr("כיסוי", "Coverage"):
        c = pd.read_csv(OUT / "coverage.csv")
        c["growth %"] = 100 * c.growth / c.eligible
        c["events %"] = 100 * c.events / c.eligible
        grid(c.round(2))
    else:
        kind = "reports" if choice == tr("דוחות", "Reports") else "events"
        a = pd.read_parquet(OUT / f"{kind}-audit.parquet")
        a = a[a.eligible & a.effective.between(e.index[0], e.index[-1])]
        if a.empty:
            st.caption(tr("אין תצפיות בחלון זה", "No observations in this period"))
        else:
            ticker = st.selectbox(tr("סימול", "Ticker"), sorted(a.symbol.unique()))
            grid(
                a[a.symbol == ticker]
                .sort_values("date", ascending=False)
                .drop(columns=["eligible", "i"])
                .round(4)
            )
    st.download_button(
        tr("הורדת השוואה", "Download comparison"),
        (OUT / f"metrics-{start}.csv").read_bytes(),
        file_name=f"V83-{start}.csv",
    )
