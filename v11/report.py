"""Build the local, standalone, interactive research comparison."""

import json
from pathlib import Path

import pandas as pd
from plotly.offline import get_plotlyjs

from v11 import OUT
from v11.diagnostics import measure
from v11.entries import audit
from v11.model import MODELS, PARTS
from v11.validation import validate


def build():
    grid, stable = validate()
    names = dict(zip(PARTS, ["ליבת מדד", "רוטציה ענפית", "תיק ממוקד", "אג״ח קצרות"]))
    labels = {
        k: " + ".join(names[name] for i, name in enumerate(PARTS) if flags & (1 << i))
        for k, flags in MODELS.items()
    }
    labels.update(base="בסיס עם הגנת משבר", full="V11 מלאה")
    diagnostics = measure(grid)
    paths = {}
    effects = []
    attribution = []
    for year, (e, m) in grid.items():
        if year != "dec":
            power = 365.25 / (e.index[-1] - e.index[0]).days
            for model in MODELS:
                key = model + "_2x"
                d = pd.read_parquet(OUT / f"daily-{year}-{key}.parquet")
                weight = (1 - (d.cash + d.treasury) / d.equity).shift().fillna(0)
                gross = (1 + weight * e.SPY.pct_change().fillna(0)).prod()
                reference = 100 * (gross**power - 1)
                row = m.loc[key]
                before_bonds = 100 * ((d.without_bonds.iloc[-1] / 10000) ** power - 1)
                attribution.append(
                    [
                        year,
                        model,
                        reference - m.loc["SPY", "cagr"],
                        before_bonds - reference,
                        row.matched - before_bonds,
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
        by_flags = {flags: k for k, flags in MODELS.items()}
        for scenario in ("2x", "late"):
            for model, flags in MODELS.items():
                for i, k in enumerate(PARTS):
                    if flags & (1 << i):
                        continue
                    other = by_flags[flags | (1 << i)]
                    a, b = m.loc[model + "_" + scenario], m.loc[other + "_" + scenario]
                    effects.append(
                        [
                            year,
                            scenario,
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
            "scenario",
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
        columns=[
            "year",
            "model",
            "exposure_pp",
            "costs_pp",
            "bonds_pp",
            "selection_pp",
            "edge_pp",
        ],
    )
    if (
        attr.exposure_pp
        + attr.costs_pp
        + attr.bonds_pp
        + attr.selection_pp
        - attr.edge_pp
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
                + (1 - (d.cash + d.treasury) / d.equity).shift().fillna(0)
                * spy.pct_change().fillna(0)
            ).cumprod()
        )
        detail.append(
            [
                model,
                annual(spy),
                annual(d.equity),
                annual(gross) - annual(spy),
                annual(d.without_bonds) - annual(gross),
                annual(d.matched) - annual(d.without_bonds),
                annual(d.equity) - annual(d.matched),
            ]
        )
    pd.DataFrame(
        detail,
        columns=["model", "spy", "annual", "exposure", "costs", "bonds", "selection"],
    ).to_csv(OUT / "2015-2019.csv", index=False)
    payload = {
        "entries": audit().to_dict("records"),
        "rolling": pd.read_csv(OUT / "stability.csv").to_dict("records"),
        "paths": paths,
        "diagnostics": diagnostics.to_dict("records"),
        "periods": pd.read_csv(OUT / "defensive-periods.csv").to_dict("records"),
        "labels": labels,
        "stable": stable.to_dict("index"),
        "paired": ef[ef.year.isin([2000, 2015])].to_dict("records"),
        "attr": attr.to_dict("records"),
    }
    template = Path(__file__).with_name("template.html").read_text(encoding="utf8")
    html = template.replace(
        "@@DATA@@", json.dumps(payload, ensure_ascii=False, allow_nan=False)
    ).replace("@@PLOTLY@@", get_plotlyjs())
    (OUT / "V11.html").write_text(html, encoding="utf8")
    print("V11.html", len(html))


if __name__ == "__main__":
    build()
