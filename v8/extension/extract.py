"""Reduce untrusted public documents to dated, auditable features."""

import json
import re
from collections import Counter

import pandas as pd
import pyarrow.parquet as pq

from v8.extension import OUT

GUIDE = re.compile(
    r"\b(?:guidance|outlook|forecast|we expect|we anticipate|we project)\b",
    re.IGNORECASE,
)
RISE = re.compile(
    r"\b(?:rais(?:e|ed|ing)|lift(?:ed|ing)?|boost(?:ed|ing)?|increas(?:e|ed|ing))\s+(?:\w+ ){0,3}(?:outlook|guidance|forecast)\b",
    re.IGNORECASE,
)
CUT = re.compile(
    r"\b(?:lower(?:ing|ed)?|cut(?:ting)?|reduc(?:e|ed|ing)|withdraw(?:ing|n)?|suspend(?:ing|ed)?)\s+(?:\w+ ){0,3}(?:outlook|guidance|forecast)\b",
    re.IGNORECASE,
)
RANGE = re.compile(
    r"\$?\s*(\d+(?:\.\d+)?)\s*(billion|million|%)?\s*(?:to|through|and|–|-)\s*\$?\s*(\d+(?:\.\d+)?)\s*(billion|million|%)?",
    re.IGNORECASE,
)
RISK = re.compile(
    r"\b(?:headwind[s]?|uncertainty|weakness|shortfall|slowdown|deterioration|pressure[s]?)\b",
    re.IGNORECASE,
)
POS = re.compile(
    r"\b(?:tailwind[s]?|acceleration|outperform(?:ance|ed)?|record revenue|strong demand|expansion)\b",
    re.IGNORECASE,
)
IGNORE = re.compile(
    r"\b(?:not|never|would|if|might|could|prior|previously|didn't|last quarter)\b|\?",
    re.IGNORECASE,
)
NEWS = re.compile(
    r"\b(?:earnings|EPS|revenue|guidance|forecast|outlook|merger|acquisition|bankruptcy|investigation|trial|fraud|FDA|contract|dividend|buyback|recall)\b",
    re.IGNORECASE,
)
GOOD = re.compile(
    r"\b(?:beats?|above|exceeds?|wins?|awarded|approves?|approval|buyback|repurchase|raises?|increases?)\b",
    re.IGNORECASE,
)
BAD = re.compile(
    r"\b(?:miss(?:es)?|below|cuts?|lowers?|fraud|recall|bankruptcy|investigation|fails?|rejects?)\b",
    re.IGNORECASE,
)


def management(text):
    flags = set()
    values = []
    for match in GUIDE.finditer(text):
        start = max(
            text.rfind(". ", 0, match.start()),
            text.rfind("\n", 0, match.start()),
            match.start() - 100,
        )
        clause = (
            text[max(start + 1, 0) : match.end() + 180].split(". ")[0].split("\n")[0]
        )
        if IGNORE.search(clause):
            continue
        if RISE.search(clause):
            flags.add(1)
        if CUT.search(clause):
            flags.add(-1)
        for nums in RANGE.finditer(clause):
            low, u, high, v = nums.groups()
            if float(low) > float(high) or (u and v and u.lower() != v.lower()):
                continue
            before = clause[max(0, nums.start() - 70) : nums.start()]
            metric = re.findall(
                r"\b(?:revenue|sales|eps|earnings per share|operating margin|gross margin)\b",
                before,
                re.IGNORECASE,
            )
            if not metric or not (v or u or "$" in nums.group()):
                continue
            values.append(
                [metric[-1].lower(), float(low), float(high), (v or u or "USD").lower()]
            )
    return sum(flags), values[:5]


def calls():
    releases = {}
    for batch in pq.ParquetFile(OUT / "raw_press_releases.parquet").iter_batches(
        128, columns=["episode_id", "company_id", "press_release_ex991"]
    ):
        for row in batch.to_pylist():
            if row["press_release_ex991"]:
                releases[row["episode_id"]] = (
                    row["company_id"],
                    management(row["press_release_ex991"]),
                )
    output = []
    for file in sorted(OUT.glob("train-*.parquet")):
        cols = [
            "symbol",
            "date",
            "fiscal_year",
            "fiscal_quarter",
            "turns",
            "capiq_company_id",
            "cik",
            "cik_is_predecessor",
        ]
        for batch in pq.ParquetFile(file).iter_batches(100, columns=cols):
            for row in batch.to_pylist():
                speech = {"prepared": [], "qa": []}
                for turn in row.pop("turns"):
                    if turn["role"] == "management" and turn["section"] in speech:
                        speech[turn["section"]].append(turn["text"] or "")
                prepared = "\n".join(speech["prepared"])
                answers = "\n".join(speech["qa"])
                full = prepared + "\n" + answers
                signal, numbers = management(full)
                key = f"{row['symbol']}_{row['fiscal_year']}_Q{row['fiscal_quarter']}"
                issuer, release = releases.get(key, (None, (0, [])))
                matched = issuer == row["capiq_company_id"] and issuer is not None
                contradiction = bool(matched and release[0] * signal < 0)
                # Press release matching is diagnostic. No verified timestamp for that document.
                output.append(
                    {
                        **row,
                        "episode": key,
                        "guidance": signal,
                        "prepared": len(prepared),
                        "qa": len(answers),
                        "ranges": json.dumps(numbers),
                        "release": matched,
                        "release_signal": release[0] if matched else None,
                        "conflict": contradiction,
                        "positive": len(POS.findall(full)),
                        "risk": len(RISK.findall(full)),
                        "qa_risk": len(RISK.findall(answers)),
                        "guidance_mentions": len(GUIDE.findall(full)),
                    }
                )
        print(file.name, len(output), flush=True)
    df = pd.DataFrame(output)
    if len(df) != 33362:
        raise ValueError("incomplete transcript archive")
    df.to_parquet(OUT / "calls.parquet", index=False)


def news():
    output = []
    counts = Counter()
    with (OUT / "raw_analyst_ratings.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            counts["raw"] += 1
            title = row.get("headline") or ""
            if not NEWS.search(title) or IGNORE.search(title):
                continue
            impact = int(bool(GOOD.search(title))) - int(bool(BAD.search(title)))
            if not impact or not row.get("date") or not row.get("stock"):
                continue
            output.append(
                (row["stock"], row["date"][:10], impact, row.get("url"), title[:250])
            )
    d = pd.DataFrame(
        output, columns=["symbol", "date", "impact", "url", "title"]
    ).drop_duplicates(["symbol", "date", "title"])
    d["date"] = pd.to_datetime(d.date, errors="coerce")
    d = d.dropna(subset=["date"])
    print(counts, len(d), d.date.min(), d.date.max(), flush=True)
    d.to_parquet(OUT / "news.parquet", index=False)


TAGS = {
    "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
    "Revenues": "revenue",
    "SalesRevenueNet": "revenue",
    "NetIncomeLoss": "income",
    "OperatingIncomeLoss": "operating",
    "GrossProfit": "gross",
}


def financial():
    companies = pd.read_parquet(OUT / "companies.parquet").set_index("cik").ticker
    frames = []
    for file in sorted(OUT.glob("part-*.parquet")):
        d = pd.read_parquet(
            file,
            columns=[
                "cik",
                "concept",
                "unit",
                "value",
                "period_start",
                "period_end",
                "filed_at",
                "form",
                "dimensions_json",
                "accession_number",
            ],
        )
        d = d[
            d.form.isin(["10-Q", "10-K"])
            & (d.unit == "USD")
            & (d.dimensions_json == "{}")
        ].copy()
        d["tag"] = d.concept.str.split(":").str[-1]
        frames.append(d[d.tag.isin(TAGS)])
    d = pd.concat(frames, ignore_index=True)
    d["symbol"] = d.cik.map(companies)
    d["period"] = pd.to_datetime(d.period_end)
    d["filed"] = pd.to_datetime(d.filed_at)
    d["duration"] = (d.period - pd.to_datetime(d.period_start)).dt.days
    d = d[
        (d.filed - d.period).dt.days.between(1, 150) & d.duration.between(75, 105)
    ].copy()
    d["value"] = pd.to_numeric(d.value, errors="coerce")
    d["field"] = d.tag.map(TAGS)
    d["priority"] = d.tag.map({k: i for i, k in enumerate(TAGS)})
    d = d.sort_values(["filed", "priority"]).drop_duplicates(["cik", "period", "field"])
    d.to_parquet(OUT / "asfiled.parquet", index=False)
    wide = d.pivot(
        index=["symbol", "period", "filed", "accession_number"],
        columns="field",
        values="value",
    ).reset_index()
    wide = wide[wide.revenue > 0].copy()
    recent = pd.read_parquet(OUT / "key_metrics.parquet")
    recent = recent[
        (recent.form == "10-Q") & (recent.currency == "USD") & (recent.revenue > 0)
    ].copy()
    recent["period"] = pd.to_datetime(recent.period_end)
    recent["filed"] = pd.to_datetime(recent.filed_date)
    recent = recent.rename(
        columns={
            "ticker": "symbol",
            "net_income": "income",
            "operating_income": "operating",
            "gross_profit": "gross",
            "adsh": "accession_number",
        }
    )
    reports = (
        pd.concat([wide, recent[wide.columns]])
        .dropna(subset=["symbol", "income"])
        .sort_values("filed", kind="stable")
        .drop_duplicates(["symbol", "accession_number"])
        .drop_duplicates(["symbol", "period"])
    )
    old = reports[["symbol", "period", "revenue", "filed"]].copy()
    old["period"] += pd.DateOffset(years=1)
    reports = pd.merge_asof(
        reports.sort_values("period"),
        old.sort_values("period"),
        by="symbol",
        on="period",
        direction="nearest",
        tolerance=pd.Timedelta(days=10),
        suffixes=("", "_prior"),
    )
    reports["growth"] = (reports.revenue / reports.revenue_prior - 1).where(
        reports.filed_prior < reports.filed
    )
    reports["net"] = reports.income / reports.revenue
    reports["margin"] = reports.operating / reports.revenue
    reports["quality"] = (
        pd.concat(
            [
                (50 + reports.net * 200),
                (50 + reports.margin * 150),
                (50 + reports.growth * 125),
            ],
            axis=1,
        )
        .clip(0, 100)
        .mean(axis=1)
    )
    reports.to_parquet(OUT / "financial.parquet", index=False)
    print(
        len(reports),
        reports.symbol.nunique(),
        reports.filed.min(),
        reports.filed.max(),
        flush=True,
    )


if __name__ == "__main__":
    news()
    financial()
    calls()
