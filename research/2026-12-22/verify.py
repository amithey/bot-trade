"""Check archived outputs without starting an app, downloading inputs or writing files."""

import argparse
import csv
import hashlib
from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parent
ROOT = SNAPSHOT.parents[1]


def rows(name):
    with (SNAPSHOT / name).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def check(base, record):
    path = base / record["path"]
    if not path.is_file() or path.stat().st_size != int(record["bytes"]):
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == record["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extracted", type=Path, help="Directory containing extracted data/")
    parser.add_argument("--version", help="Check extracted details for one archive, e.g. V17")
    args = parser.parse_args()
    if args.version and not args.extracted:
        parser.error("--version requires --extracted")
    volumes = list(rows("volumes.csv"))
    locations = {row["path"].rsplit(".", 1)[0] for row in volumes}
    target = f"details/{args.version}.7z"
    if args.version and target not in locations:
        parser.error(f"Unknown archive {args.version}")
    failed = [row["path"] for row in volumes if not check(SNAPSHOT, row)]
    direct = details = 0
    for row in rows("manifest.csv"):
        location = row["location"]
        if location == "git":
            base = ROOT
            direct += 1
        elif location not in locations:
            raise SystemExit(f"Missing archive for {row['path']}")
        elif args.extracted and (not args.version or location == target):
            base = args.extracted
            details += 1
        else:
            continue
        if not check(base, row):
            failed.append(row["path"])
    if args.extracted and not details:
        parser.error("No extracted files matched")
    print(f"Checked {direct} direct files, {len(volumes)} archive volumes, "
          f"{details} extracted files. Failures: {len(failed)}")
    if failed:
        raise SystemExit("\n".join(failed[:20]))


if __name__ == "__main__":
    main()
