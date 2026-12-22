"""Build a portable HTML summary from the frozen research artifacts."""

import argparse
import json

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from v7 import ROOT


def write(end):
    folder = ROOT / "research" / end
    report = json.loads((folder / "report.json").read_text(encoding="utf8"))
    choices = ["SPY", "leaders", "V7 price", "monthly", "old scanner", "QQQ", "equal"]
    colors = ["#29439f", "#008777", "#c15925", "#994381", "#8d7334", "#598fb7", "#788894"]
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.67, 0.33], vertical_spacing=0.06
    )
    frame = pd.read_csv(folder / "full.csv", index_col=0)
    for k, color in zip(choices, colors):
        for i, series in enumerate((frame[k], 100 * (frame[k] / frame[k].cummax() - 1))):
            fig.add_trace(
                go.Scatter(
                    x=frame.index,
                    y=series,
                    name=k,
                    legendgroup=k,
                    visible=True if k in choices[:3] else "legendonly",
                    showlegend=i == 0,
                    line={"color": color, "width": 2},
                    hovertemplate=k + " %{y:,.2f}<extra></extra>",
                ),
                row=i + 1,
                col=1,
            )
    fig.update_layout(
        template="plotly_white",
        height=630,
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.11},
        margin={"t": 75, "l": 75, "r": 15, "b": 40},
    )
    fig.update_yaxes(title_text="USD", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown %", row=2, col=1)
    html = """<!doctype html><html dir="rtl" lang="he"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>BotTrade V7</title>
    <style>body{font:17px/1.55 Arial;background:#f3f5f8;color:#142643;margin:0}
    main{max-width:1100px;margin:auto;padding:3vw}small{color:#006e65;font-weight:bold}
    h1{font-size:clamp(26px,4vw,44px);margin:10px 0}h2{margin-top:36px}
    .box{background:white;border-radius:12px;padding:18px;overflow:auto}
    table{border-collapse:collapse;width:100%;text-align:right;font-size:15px}
    th,td{padding:9px 12px;border-bottom:1px solid #e0e6f0;white-space:nowrap}
    th{color:#475f77}td{direction:ltr;font-variant-numeric:tabular-nums}
    tr:hover{background:#f0f7f7}p{max-width:850px}</style><main>
    <small dir="ltr">BOTTRADE / V7 &nbsp; • &nbsp; RESEARCH</small>
    <h1>תשואה וסיכון בתיק מדומה</h1>
    <p>הגרף מתחיל ב־10,000 דולר. הקו העליון בכל נקודת זמן מציג את התיק בעל השווי הגבוה ביותר.
    הגרף התחתון מודד את המרחק משיא התיק באחוזים. לחיצה על שם חלופה מציגה או מסתירה אותה.</p>"""
    html += (
        '<div dir="ltr" class="box">'
        + fig.to_html(
            full_html=False, include_plotlyjs=True, config={"displaylogo": False, "responsive": True}
        )
        + "</div>"
    )
    for label, title in (
        ("full", "כל התקופה"),
        ("test", "החל מ־2024"),
        ("trial", "תקופת הניסוי המקורי"),
        ("factors", "ציוני חברות ומדגם חדשות"),
    ):
        if label not in report["windows"]:
            continue
        window = report["windows"][label]
        html += f'<h2>{title}</h2><p dir="ltr">{window["start"]} — {window["end"]}</p>'
        if label == "factors":
            html += "<p>ציוני EquitAI כוללים אפשרות לתיקונים בדיעבד. מדגם הכותרות דל והיסטוריית החדשות חלקית.</p>"
        cols = ["net", "drawdown", "sharpe", "exposure", "trades", "fees", "slippage"]
        table = pd.DataFrame(window["results"]).T[cols].sort_values("net", ascending=False)
        table.columns = ["תשואה %", "ירידה מרבית %", "שארפ", "חשיפה %", "סגירות", "עמלות $", "החלקה $"]
        html += (
            '<div class="box">'
            + table.to_html(border=0, na_rep="—", float_format=lambda v: f"{v:,.2f}")
            + "</div>"
        )
    html += """<h2>איך לקרוא את ההשוואה</h2><p>המנוע הבסיסי מסומן V7 price.
    חלופת leaders מדרגת חוזק יחסי ומשאירה מרווח גדול יותר לסטופ. monthly מחליפה החזקות בבדיקה חודשית.
    שתיהן נוספו לאחר עיון בתוצאות הראשונות. כל חלון מתחיל מחדש במזומן.
    תשואות האסטרטגיות כוללות עלויות מדומות פרט לשורת no costs. מדדי הייחוס מוצגים ללא עלויות.
    המניות נבחרו לפי יקום מודרני ויש הטיית שרידות. התוצאות מתארות סימולציות בלבד.</p>
    <p>מקורות הנתונים הם Yahoo Finance, ציוני EquitAI Research ברישיון CC BY 4.0 ומדגם KrossKinetic.
    בתיק העתידי משמשים נתוני חברות וכותרות שנאספו בזמן אמת. השפעתם המשותפת עדיין לא אומתה.</p></main></html>"""
    (folder / "V7.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", required=True)
    write(parser.parse_args().end)
