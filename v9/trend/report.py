"""Build the local, standalone, interactive research comparison."""

import json
from pathlib import Path

import pandas as pd
from plotly.offline import get_plotlyjs

from v9.trend import OUT
from v9.trend.model import MODELS, PARTS
from v9.trend.validation import validate


def build():
    grid, stable = validate()
    names = dict(zip(PARTS, ["מגמה", "צמיחה", "אישור התאוששות", "עלות"]))
    labels = {"base": "בסיס V9.3", "full": "V9.4 מלאה"}
    labels = {
        k: labels.get(k) or " + ".join(names[v] for v in k.split("_")) for k in MODELS
    }
    paths = {}
    effects = []
    attribution = []
    for year, (e, m) in grid.items():
        if year != "dec":
            power = 365.25 / (e.index[-1] - e.index[0]).days
            for model in MODELS:
                key = model + "_2x"
                d = pd.read_parquet(OUT / f"daily-{year}-{key}.parquet")
                weight = (1 - d.cash / d.equity).shift().fillna(0)
                gross = (1 + weight * e.SPY.pct_change().fillna(0)).prod()
                reference = 100 * (gross**power - 1)
                row = m.loc[key]
                attribution.append(
                    [
                        year,
                        model,
                        reference - m.loc["SPY", "cagr"],
                        row.matched - reference,
                        row.selection,
                        row.edge,
                    ]
                )
        paths[str(year)] = {
            "dates": e.index.strftime("%Y-%m-%d").tolist(),
            "lines": e.round(2).to_dict("list"),
            "stats": json.loads(m.to_json(orient="index")),
        }
        if year == "dec":
            continue
        for k in PARTS:
            for model, flags in MODELS.items():
                if flags & MODELS[k]:
                    continue
                other = next(b for b, v in MODELS.items() if v == flags | MODELS[k])
                a, b = m.loc[model + "_2x"], m.loc[other + "_2x"]
                effects.append(
                    [
                        year,
                        k,
                        model,
                        other,
                        b.cagr - a.cagr,
                        b.drawdown - a.drawdown,
                        b.costs - a.costs,
                    ]
                )
    ef = pd.DataFrame(
        effects,
        columns=[
            "year",
            "change",
            "off",
            "on",
            "delta_pp",
            "dd_change_pp",
            "delta_costs",
        ],
    )
    ef.to_csv(OUT / "pairs.csv", index=False)
    attr = pd.DataFrame(
        attribution,
        columns=["year", "model", "exposure_pp", "costs_pp", "selection_pp", "edge_pp"],
    )
    if (
        attr.exposure_pp + attr.costs_pp + attr.selection_pp - attr.edge_pp
    ).abs().max() > 1e-6:
        raise ValueError("attribution does not reconcile")
    attr.to_csv(OUT / "attribution.csv", index=False)
    detail = []
    spy = grid[2015][0].SPY.loc[:"2019"]
    power = 365.25 / (spy.index[-1] - spy.index[0]).days

    def annual(x):
        return 100 * ((x.iloc[-1] / 10000) ** power - 1)

    for model in MODELS:
        d = pd.read_parquet(OUT / f"daily-2015-{model}_2x.parquet").loc[:"2019"]
        gross = (
            10000
            * (
                1
                + (1 - d.cash / d.equity).shift().fillna(0) * spy.pct_change().fillna(0)
            ).cumprod()
        )
        detail.append(
            [
                model,
                annual(spy),
                annual(d.equity),
                annual(gross) - annual(spy),
                annual(d.matched) - annual(gross),
                annual(d.equity) - annual(d.matched),
            ]
        )
    pd.DataFrame(
        detail, columns=["model", "spy", "annual", "exposure", "costs", "selection"]
    ).to_csv(OUT / "2015-2019.csv", index=False)
    payload = {
        "factors": {
            str(y): pd.read_csv(OUT / f"factors-{y}.csv").to_dict("records")
            for y in (2000, 2015)
        },
        "paths": paths,
        "labels": labels,
        "stable": stable.to_dict("index"),
        "paired": ef[ef.year.isin([2000, 2015])].to_dict("records"),
        "attr": attr.to_dict("records"),
    }
    template = Path(__file__).with_name("template.html").read_text(encoding="utf8")
    html = template.replace(
        "@@DATA@@", json.dumps(payload, ensure_ascii=False, allow_nan=False)
    ).replace("@@PLOTLY@@", get_plotlyjs())
    (OUT / "V94.html").write_text(html, encoding="utf8")
    print("V94.html", len(html))


if __name__ == "__main__":
    build()
