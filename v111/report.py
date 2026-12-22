"""Standalone Hebrew dashboard for the two requested start dates."""

import json
from pathlib import Path

import pandas as pd
from plotly.offline import get_plotlyjs

from v111 import OUT
from v111.analysis import coverage, pairs
from v111.model import BASE, FULL, MODELS, Spec
from v111.validation import validate


def label(v):
    if v.name == BASE:
        return "בסיס V11 · 8 מניות"
    if v.flags == 7 and v.divisor == v.slots and v.slots != 8:
        return f"מלאה · {v.slots} מניות"
    components = [f"{v.slots} מניות"]
    if v.divisor != v.slots:
        components.append("משקל שמינית")
    for i, key in enumerate(["דוחות", "עלות החלפה", "אישור אות"]):
        if v.flags & (1 << i):
            components.append(key)
    return " + ".join(components)


def build(grid):
    labels = {k: label(v) for k, v in MODELS.items()}
    pd.DataFrame(
        [{"model": k, "label": labels[k], **vars(v)} for k, v in MODELS.items()]
    ).to_csv(OUT / "models.csv", index=False, encoding="utf-8-sig")
    paths = {}
    for y, (e, m) in grid.items():
        paths[y] = {
            "dates": e.index.strftime("%Y-%m-%d").tolist(),
            "lines": e.round(2).to_dict("list"),
            "stats": json.loads(m.to_json(orient="index")),
        }
    brief = [
        BASE,
        Spec(8, 8, 1).name,
        Spec(5, 5).name,
        Spec(12, 12).name,
        Spec(8, 8, 2).name,
        Spec(8, 8, 4).name,
        FULL,
        Spec(12, 12, 7).name,
    ]
    payload = {
        "labels": labels,
        "base": BASE,
        "full": FULL,
        "brief": brief,
        "paths": paths,
        "effects": pairs(grid).to_dict("records"),
        "coverage": coverage().to_dict("records"),
        "rolling": pd.read_csv(OUT / "stability.csv").to_dict("records"),
    }
    template = Path(__file__).with_name("template.html").read_text(encoding="utf8")
    html = template.replace(
        "@@DATA@@", json.dumps(payload, ensure_ascii=False, allow_nan=False)
    ).replace("@@PLOTLY@@", get_plotlyjs())
    (OUT / "V111.html").write_text(html, encoding="utf8")
    print("V111.html", len(html))


if __name__ == "__main__":
    build(validate()[0])
