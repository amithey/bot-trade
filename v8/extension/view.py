"""Read-only V8.2 result viewer. Independent of local account state."""

import pandas as pd

from v8.extension import OUT


def render(st, tr, chart, grid, metrics):
    st.title(tr("מעבדת V8.2", "V8.2 lab"))
    st.caption(
        tr(
            "סימולציה מקומית על 10,000 דולר • ללא שינוי בתיק שלך",
            "Local simulation on $10,000 • independent of your portfolio",
        )
    )
    windows = {
        1996: "1996 – 1999",
        2000: "2000 – 11/2026",
        2015: "2015 – 11/2026",
        2024: "2024 – 11/2026",
    }
    if not all((OUT / f"metrics-{year}.csv").exists() for year in windows):
        st.info(tr("נדרשת השלמת הרצת המחקר המקומי.", "Local research run required."))
        return
    window = st.radio(
        tr("תקופת בדיקה", "Test window"),
        list(windows.values()),
        index=1,
        horizontal=True,
    )
    year = next(y for y, label in windows.items() if label == window)
    data = pd.read_csv(OUT / f"metrics-{year}.csv", index_col=0)
    costs = st.checkbox(tr("עלויות מסחר כפולות", "Double trading costs"))
    choices = [
        x
        for x in data.index
        if x != "SPY"
        and not x.endswith((" loss", " mark", " 2x", " no cost"))
        and (not costs or x + " 2x" in data.index)
    ]
    name = st.selectbox(
        tr("גרסת מחקר", "Research variant"),
        choices,
        index=choices.index("Rank" if year == 1996 else "Full"),
    )
    suffix = " 2x" if costs else ""
    model = name + suffix
    row = data.loc[model]
    metrics(
        [
            (tr("שווי בסיום", "Final value"), f"${row.final:,.0f}"),
            (tr("תשואה מצטברת", "Net return"), f"{row.net:+.2f}%"),
            (tr("פער מהמדד בנקודות אחוז", "Spread vs SPY in pp"), f"{row.excess:+.2f}"),
            (tr("ירידה מרבית", "Max drawdown"), f"{row.drawdown:.2f}%"),
        ]
    )
    curves = pd.read_csv(OUT / f"equity-{year}.csv", index_col=0, parse_dates=True)
    chosen = curves[list(dict.fromkeys([model, "Patient" + suffix, "SPY"]))]
    dd = st.toggle(tr("ירידה מהשיא", "Drawdown"))
    chart(
        100 * (chosen / (chosen.cummax() if dd else chosen.iloc[0]) - 1), percent=True
    )
    rolling = chosen.pct_change(252).dropna()
    share = (rolling[model] > rolling.SPY).mean()
    st.caption(
        tr(
            f"הגרסה הנבחרת עקפה את SPY ב־{share:.1%} מהחלונות החופפים של 252 ימי מסחר. החלונות אינם עצמאיים.",
            f"The selected variant beat SPY in {share:.1%} of overlapping 252-session windows. These are dependent observations.",
        )
    )
    if year == 1996:
        st.info(
            tr(
                "חלון נוסף לבדיקת דירוג המחירים בלבד. קבוצות בטא מחליפות קרנות סקטור. הדירוג לא עבר את תנאי ההצלחה.",
                "Additional price-only test with beta groups. The rank failed its predefined criteria.",
            )
        )
    else:
        st.caption(
            tr(
                "בדיקה חוזרת. Enriched משלב דוחות, כותרות ושיחות. Macro ו־Ridge מוסיפים כל אחד שכבה אחת. Full מפעיל את שתיהן. original מציג את הנחת ה־90% הישנה.",
                "Reused history. Enriched adds filings, headlines and calls. Macro and Ridge add one layer each. Full includes both. Original uses the legacy 90% recovery.",
            )
        )
    cols = {
        "model": tr("גרסה", "Model"),
        "net": tr("תשואה %", "Net %"),
        "cagr": tr("שנתית %", "CAGR %"),
        "drawdown": tr("ירידה %", "Drawdown %"),
        "excess": tr("פער בנקודות אחוז", "Spread pp"),
        "exposure": tr("חשיפה %", "Exposure %"),
        "costs": tr("עלויות $", "Costs $"),
        "trades": tr("סגירות", "Closes"),
        "unresolved": tr("ללא תמחור", "Fallbacks"),
    }
    grid(data.reset_index()[list(cols)].rename(columns=cols).round(2))
    st.download_button(
        tr("הורדת טבלת תוצאות", "Download metrics"),
        (OUT / f"metrics-{year}.csv").read_bytes(),
        file_name=f"V82-{year}.csv",
    )
    with st.expander(tr("פירוט מיזוגים ומחיקות", "Corporate actions")):
        st.caption(
            tr(
                "כולל אומדני מניות ובחירות תמורה. זכויות מותנות אינן מתומחרות. הזיכוי בסימולציה לאחר חמש סגירות חסרות.",
                "Includes marked shares and election estimates. Contingent rights excluded. Booked after five missing closes.",
            )
        )
        actions = pd.read_csv(OUT / f"actions-{year}.csv")
        grid(
            actions[actions.model == model][
                ["date", "ticker", "mark", "price", "method", "source"]
            ].round(3),
            column_config={
                "source": st.column_config.LinkColumn("Source", display_text="↗")
            },
        )
    if year != 1996:
        with st.expander(
            tr("כיסוי נתונים ואימון המודל", "Coverage and model training")
        ):
            st.caption(
                tr(
                    "אחוז ימי המניה הכשירים עם ציון פעיל בכל מקור. עמודת stress סופרת ימי לחץ.",
                    "Eligible stock-days with a score by source (%). Stress counts trading days.",
                )
            )
            coverage = pd.read_csv(OUT / "coverage.csv")
            grid(coverage[coverage.year >= year])
            grid(pd.read_csv(OUT / "training.csv").round(5))
        with st.expander(tr("בדיקת תחזיות הנהלה", "Inspect management guidance")):
            d = pd.read_parquet(OUT / "calls.parquet")
            conflicts = st.checkbox(
                tr("הצג רק סתירות עם הודעת החברה", "Only conflicts with the release")
            )
            if conflicts:
                d = d[d.conflict]
            symbol = st.selectbox(tr("חברה", "Company"), sorted(d.symbol.unique()))
            st.caption(
                tr(
                    "הארכיון המלא. כיוון משוער לפי דברי ההנהלה בלבד. טווחי התחזית וההשוואה להודעה משמשים לביקורת בלבד.",
                    "Full archive. Estimated direction from management only. Numeric ranges and release checks are diagnostic only.",
                )
            )
            grid(
                d[d.symbol == symbol].sort_values("date", ascending=False)[
                    [
                        "date",
                        "episode",
                        "guidance",
                        "ranges",
                        "risk",
                        "qa_risk",
                        "release_signal",
                        "conflict",
                    ]
                ]
            )
