"""Portable interactive local report with embedded charts, no CDN or remote calls."""

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from v8 import ROOT
from v8.research import WINDOWS


def render():
    html = [
        """<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>BotTrade • V8</title>
<style>
body{background:#10171c;color:#f2f5f6;font:17px/1.6 Arial;margin:auto;padding:4vw;max-width:1150px}
h1{font-size:clamp(30px,4vw,50px);line-height:1.1;margin:20px 0}h2,summary{color:#79dac5}
p{max-width:850px}small,footer{color:#a5b6c6}strong{color:#e8bc85}
.cards{display:flex;gap:12px;flex-wrap:wrap}.cards div{background:#18262e;border:1px solid #26434c;border-radius:15px;padding:15px 23px;flex:1;min-width:135px}
b{display:block;font-size:26px;direction:ltr;text-align:right}table{width:100%;text-align:right;direction:ltr;border-collapse:collapse;white-space:nowrap}
td,th{padding:8px 12px;border-bottom:1px solid #29414d}th:first-child,td:first-child{text-align:left}
th{color:#97bcdb}.scroll{overflow:auto;margin:15px 0 32px}details{margin:18px 0}summary,select{cursor:pointer}
select{background:#21313c;color:white;font:inherit;border:1px solid #375767;border-radius:10px;padding:7px 16px}
</style><small>BOTTRADE &nbsp; / &nbsp; V8 &nbsp; • &nbsp; מחקר מקומי &nbsp; • &nbsp; 17.12.2026</small>
<h1>האם ההחזקה הארוכה עקפה את המדד?</h1>
<p>בחלון שהתחיל ב־2024 היא הקדימה את SPY. בבדיקה רציפה מתחילת 2000 ובבדיקה מתחילת 2015 היא פיגרה אחריו. כל המספרים כאן הם תוצאות סימולציה. אין בדוח יתרות אישיות.</p>
<label>תקופה &nbsp; <select onchange="pick(this.value)">"""
    ]
    keys = [
        "continuous",
        "recent",
        "late",
        "early",
        "factors",
        "surprises",
        "fixed",
        "control",
    ]
    for k in keys:
        _, start, end = WINDOWS[k]
        html.append(f'<option value="{k}">{k} · {start} — {end}</option>')
    html.append("</select></label>")
    for k in keys:
        folder = ROOT / "results" / k
        d = json.loads((folder / "summary.json").read_text())
        df = pd.read_csv(folder / "curves.csv", index_col=0, parse_dates=True)
        account = pd.read_csv(folder / "account.csv", index_col=0)
        trades = pd.read_csv(folder / "trades.csv")
        assert (
            np.allclose(df["8.10 Pro"], account.equity) and account.cash.min() >= -1e-6
        )
        assert len({json.dumps(x, sort_keys=True) for x in d["cases"].values()}) == 44
        res = pd.DataFrame(d["results"]).T
        assert all(
            abs((df[n].iloc[-1] / 10000 - 1) * 100 - x.net) < 0.00002
            for n, x in res.iterrows()
        )
        assert trades.closed.sum() == res.loc["8.10 Pro", "trades"]
        assert abs(trades.fee.sum() - res.loc["8.10 Pro", "fees"]) < 1e-5
        html.append(
            f'<section id="{k}" style="display:{"block" if k == "continuous" else "none"}">'
        )
        if k in ("fixed", "control"):
            html.append(
                "<p><strong>רשימה קבועה שנבחרה בדיעבד, עם הטיית שרידות</strong></p>"
            )
        else:
            html.append(
                f"<p>{d['members']:,} ניירות בהרכב ההיסטורי, מהם {d['former']} מחוץ למדד בסוף החלון. {d['missing']} ימי מניה ללא מחיר סגירה.</p>"
            )
        html.append(
            f"<p>{d['sessions']:,} ימי מסחר מ־{d['start']} עד {d['end']}. תשואה מצטברת על הון התחלתי של $10,000.</p><div class=cards>"
        )
        primary = ["8.11 Patient", "8.10 Pro", "SPY", "QQQ"]
        if k == "fixed":
            primary.append("leaders")
        for name in primary:
            m = res.loc[name]
            html.append(
                f"<div>{name if name != 'leaders' else 'V7 Leaders'}<b>{m.net:+,.2f}%</b><small>ירידה מרבית <bdi>{m.drawdown:.2f}%</bdi></small></div>"
            )
        html.append("</div>")
        fig = go.Figure()
        for n, color in zip(
            primary, ["#51deb6", "#efac7d", "#9ab7ff", "#a387cc", "#a8bdc6"]
        ):
            fig.add_scatter(
                x=df.index, y=df[n].round(2), name=n, line={"color": color, "width": 2}
            )
        fig.update_layout(
            height=445,
            template="plotly_dark",
            paper_bgcolor="#10171c",
            plot_bgcolor="#10171c",
            hovermode="x unified",
            margin={"l": 40, "r": 10, "t": 50, "b": 25},
            legend={"orientation": "h", "y": 1.1},
            yaxis={"tickprefix": "$"},
            xaxis={"rangeslider": {"visible": True, "thickness": 0.08}},
        )
        html.append(
            '<div dir="ltr">'
            + fig.to_html(
                full_html=False,
                include_plotlyjs=k == "continuous",
                config={"displaylogo": False, "responsive": True},
            )
            + "</div>"
        )
        selected = primary + [
            "8.2 Quality",
            "Core 70 quarterly",
            "Patient price only",
            "Patient 2x costs",
            "Patient total loss",
            "Patient last mark",
            "No news",
            "No factors",
            "Matched SPY",
        ]
        cols = [
            "net",
            "cagr",
            "drawdown",
            "sharpe",
            "exposure",
            "trades",
            "fees",
            "slippage",
            "settlements",
        ]

        def table(frame):
            return (
                "<div class=scroll>"
                + frame.to_html(
                    float_format=lambda v: f"{v:,.2f}", na_rep="—", border=0
                )
                + "</div>"
            )

        html.append(
            "<h2>תוצאות נטו ובדיקות רגישות</h2><small>תשואה, תשואה שנתית, ירידה וחשיפה באחוזים. העמלות וההחלקה בדולרים. העמודה האחרונה סופרת סגירות לפי תמורה משוערת.</small>"
        )
        html.append(table(res.loc[selected, cols]))
        html.append(
            "<details><summary>כל החלופות</summary>"
            + table(res[cols].sort_values("net", ascending=False))
            + "</details>"
        )
        html.append(
            "<details><summary>תשואה שנתית</summary>"
            + table(pd.read_csv(folder / "annual.csv", index_col=0)[primary])
            + "</details>"
        )
        if d["walk"]:
            html.append(
                "<details><summary>בחירה מתגלגלת לפי ארבע השנים הקודמות</summary>"
                + table(pd.DataFrame(d["walk"]).set_index("year"))
                + "</details>"
            )
        html.append("</section>")
    html.append("""<footer>המחירים מתואמים. ביצוע בסגירה הבאה, למעט fixed שבו הביצוע בפתיחה הבאה. עלות בסיס לכל צד 0.1% עמלה ו־0.05% החלקה. המדדים ללא עלות. אחרי חמש סגירות חסרות נזקפו 90% מהשווי האחרון. חלופות הקיצון מניחות 0% או 100%. חלק מהעסקאות הן מיזוגים. כיסוי הדוחות והחדשות חלקי ומשתנה לאורך התקופה. הבדיקות חקרניות והחלונות חופפים. אין הבטחה לתשואה עתידית.</footer>
<script>function pick(k){document.querySelectorAll('section').forEach(e=>e.style.display=e.id==k?'block':'none');window.dispatchEvent(new Event('resize'))}</script></html>""")
    (ROOT / "V8.html").write_text("".join(html), encoding="utf8")


if __name__ == "__main__":
    render()
