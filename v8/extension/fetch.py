"""Read only public data files at pinned commits. Verify LFS hashes."""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import requests

from v8.extension import OUT

DATA = [
    (
        "tchoai/sec-financials",
        "59d8ab06016f4eb5f2984860bccbc168711dd10d",
        ["data/companies/part-000.parquet"],
    ),
    (
        "zcyeee/sp500-earnings-call-turns",
        "4d654ea923810ae0de6716643d61099327d3b411",
        [f"data/train-{i:05d}-of-00004.parquet" for i in range(4)],
    ),
    (
        "RudrakshNanavaty/earnings-call-data",
        "2e1eb5d02d16385481d5dcc1fadd0c34aed483af",
        ["raw_press_releases.parquet"],
    ),
    (
        "khaihernlow/massive-stock-news-analysis-db-for-nlpbacktests",
        "3d2752ad7a2cdec1834174eb5277ea637afea5f0",
        ["data/raw_analyst_ratings.jsonl"],
    ),
    (
        "CyberMax-tools/figurewell-sec-xbrl-financials",
        "d62e58325240d9adff20e201e48d2cc75c91b1e3",
        ["data/key_metrics.parquet", "data/filings.parquet"],
    ),
]


def file(job):
    name, rev, path, digest = job
    target = OUT / (
        "companies.parquet"
        if path.startswith("data/companies/")
        else path.split("/")[-1]
    )
    if (
        target.exists()
        and hashlib.file_digest(target.open("rb"), "sha256").hexdigest() == digest
    ):
        return
    tmp = target.with_suffix(".part")
    h = hashlib.sha256()
    with requests.get(
        f"https://huggingface.co/datasets/{name}/resolve/{rev}/{path}",
        stream=True,
        timeout=120,
    ) as response:
        if response.status_code != 200:
            raise ValueError((path, response.status_code))
        with tmp.open("wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                stream.write(chunk)
                h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError("archive hash differs", path)
    tmp.replace(target)
    print(target.name, target.stat().st_size, flush=True)


def fetch():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name, rev, paths in DATA:
        meta = requests.get(
            f"https://huggingface.co/api/datasets/{name}/revision/{rev}?blobs=true",
            timeout=30,
        )
        meta.raise_for_status()
        for item in meta.json()["siblings"]:
            if item["rfilename"] in paths or (
                name == "tchoai/sec-financials"
                and item["rfilename"].startswith("data/facts/")
                and item["rfilename"].endswith(".parquet")
            ):
                jobs.append((name, rev, item["rfilename"], item["lfs"]["sha256"]))
    with ThreadPoolExecutor(3) as workers:
        list(workers.map(file, sorted(jobs, key=lambda x: "train" in x[2])))


if __name__ == "__main__":
    fetch()
