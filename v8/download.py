"""Pin the public history release. Never run code from the data provider."""

import hashlib
import json

import requests

from v8 import ROOT

RELEASE = "https://api.github.com/repos/Johnbrick123/sp500-data/releases/464316125"
HF = "https://huggingface.co/datasets/"
ARCHIVES = {
    "headlines.json": (
        "KrossKinetic/SP500-Financial-News-Articles-Time-Series/resolve/main/stock_data_articles.jsonl",
        "7ba95016da9e6ce3db948ded1976e44f03b99ae9cca71964785de435e0373705",
    ),
    "stock_earning_calendar.parquet": (
        "speb/financial-data/resolve/main/raw/stock_earning_calendar.parquet",
        "80a011f344f2226824f81fff3474754215afb4e554061a02f571fd299f05e2b6",
    ),
    "stock_earnings_history.parquet": (
        "speb/financial-data/resolve/main/raw/stock_earnings_history.parquet",
        "64e052066f834f3fab197e3e734cb9cb52947520cd2b8779fb85a315d8cdb1fb",
    ),
    "statements_usd.parquet": (
        "speb/financial-data/resolve/main/staging/statements_usd.parquet",
        "6bb926d9214c623605ed37522025d860ec1475784df9d4587ba5bea6d9a66d89",
    ),
}


def archives():
    for name, (src, digest) in ARCHIVES.items():
        file = ROOT / name
        if file.exists():
            content = file.read_bytes()
        else:
            response = requests.get(HF + src, timeout=120)
            response.raise_for_status()
            content = response.content
            if name == "headlines.json":
                rows = [json.loads(x) for x in content.splitlines() if x.strip()]
                content = json.dumps(
                    [
                        {k: x[k] for k in ("symbol", "Title", "Publishdate")}
                        for x in rows
                    ]
                ).encode()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"{name} has changed. Review data vintage before running.")
        if not file.exists():
            file.write_bytes(content)


def fetch():
    ROOT.mkdir(exist_ok=True, parents=True)
    response = requests.get(RELEASE, timeout=30)
    response.raise_for_status()
    manifest = {}
    for a in sorted(response.json()["assets"], key=lambda x: x["size"]):
        if a["name"] not in (
            "prices.parquet",
            "membership_intervals.parquet",
            "verification_report.txt",
        ):
            continue
        path = ROOT / a["name"]
        if not path.exists():
            tmp = path.with_suffix(".part")
            with requests.get(a["browser_download_url"], stream=True, timeout=120) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if tmp.stat().st_size != a["size"]:
                raise ValueError("incomplete download")
            tmp.replace(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if a.get("digest") and a["digest"] != "sha256:" + digest:
            raise ValueError("inconsistent release")
        manifest[a["name"]] = {"url": a["browser_download_url"], "sha256": digest}
        print(path.name, digest, flush=True)
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    fetch()
    archives()
