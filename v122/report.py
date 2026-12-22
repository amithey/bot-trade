"""Standalone Hebrew dashboard for the two requested start dates."""

import json
from pathlib import Path

import pandas as pd
from plotly.offline import get_plotlyjs

from v122 import OUT
from v122.analysis import pairs
from v122.diagnostics import fixed
from v122.model import BASE, FULL, MODELS, PARTS
from v122.validation import validate


def label(v):
    if not v:
        return "בסיס V12 · ליבה ומשקל יתר"
    if v == 7:
        return "V12.2 מלאה"
    return " + ".join(
        name
        for i, name in enumerate(
            ["מומנטום עסקי", "הפתעות ותחזיות", "חוזק מותאם לסיכון"]
        )
        if v & (1 << i)
    )


def build(grid):
    fixed()
    labels = {k: label(v) for k, v in MODELS.items()}
    pd.DataFrame(
        [
            {
                "model": k,
                "label": labels[k],
                **{k: bool(v & (1 << i)) for i, k in enumerate(PARTS)},
            }
            for k, v in MODELS.items()
        ]
    ).to_csv(OUT / "models.csv", index=False, encoding="utf-8-sig")
    paths = {}
    for y, (e, m) in grid.items():
        paths[y] = {
            "dates": e.index.strftime("%Y-%m-%d").tolist(),
            "lines": e.round(2).to_dict("list"),
            "stats": json.loads(m.to_json(orient="index")),
        }
    brief = [BASE, *PARTS, FULL, *[k for k in MODELS if k not in (BASE, *PARTS, FULL)]]
    payload = {
        "labels": labels,
        "base": BASE,
        "full": FULL,
        "brief": brief,
        "paths": paths,
        "effects": pairs(grid).to_dict("records"),
        "rolling": pd.read_csv(OUT / "stability.csv").to_dict("records"),
    }
    template = Path(__file__).with_name("template.html").read_text(encoding="utf8")
    html = template.replace(
        "@@DATA@@", json.dumps(payload, ensure_ascii=False, allow_nan=False)
    ).replace("@@PLOTLY@@", get_plotlyjs())
    (OUT / "V122.html").write_text(html, encoding="utf8")
    print("V122.html", len(html))


if __name__ == "__main__":
    build(validate()[0])
