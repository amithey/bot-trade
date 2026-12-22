"""Run the research grid, settlement reconciliation and offline dashboard."""

from v10 import OUT
from v10.early import early
from v10.reconcile import additions
from v10.replay import PANES, run, settlements, snapshot
from v10.report import build


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "inputs.txt").write_text(snapshot(), encoding="utf8")
    terms = settlements() | additions() | early()
    for tag, starts in PANES.items():
        run(tag, starts, terms)
    build()


if __name__ == "__main__":
    main()
