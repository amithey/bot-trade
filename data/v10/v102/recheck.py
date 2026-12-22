from v102.replay import *
from concurrent.futures import ProcessPoolExecutor
def verify_parallel():
    (OUT/"inputs.txt").write_text(snapshot(),encoding="utf8")
    terms=settlements()|early()|additions()
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(run,tag,dates,terms) for tag,starts in PANES.items() for dates in (([2000],[2015,2024]) if tag=="continuous" else [starts])]
        for job in jobs:
            job.result()
if __name__=="__main__":
    verify_parallel()
