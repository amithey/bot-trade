"""Research overlays for V12 with V12.3 controlled switches."""

import numpy as np

from v123.model import SWAP, Execution, eligible, reserve, retry

BREAK, PEER, RETEST, PROB = 1, 2, 4, 8
PARTS = ("breakout", "peer", "retest", "prob")
BASE, FULL = "base", "full"
MODELS = {
    BASE
    if f == 0
    else FULL
    if f == 15
    else "_".join(k for i, k in enumerate(PARTS) if f & (1 << i)): f
    for f in sorted(range(16), key=lambda f: (f.bit_count(), f))
}


def rank(raw, arrays, flags):
    if not flags & (BREAK | PEER | PROB):
        return raw
    out = raw.copy()
    for bit, key in [(BREAK, "breakout"), (PEER, "peer"), (PROB, "prob")]:
        if flags & bit:
            out += arrays[key]
    return np.maximum(out, 0, out=out)


class Timing(Execution):
    def __init__(self, flags, signals, levels):
        super().__init__(SWAP, signals.forecast, signals.gaps)
        self.raw = signals.rank
        self.levels = levels
        self.enabled = bool(flags & RETEST)
        self.pending = {}
        self.log = []

    def plan(self, p, i, state, r, stage):
        # Keep the switch forecast calibrated to the original ranking.
        scores = p.extension_score
        p.extension_score = self.raw
        try:
            links = super().plan(p, i, state, r, stage)
        finally:
            p.extension_score = scores
        if not self.enabled:
            return links
        orders = state["queue"][-1]
        today = str(p.dates[i].date())
        for j, origin in list(links.items()):
            level = self.levels[i, j]
            if level <= 0 or stage or state["pause"] or state["emergency"]:
                continue
            # Remove the unsubmitted request from the fill log. It remains in the timing audit.
            qty = orders.pop(j)[0]
            self.intents[origin] = None
            del links[j]
            row = {
                "date": today,
                "ticker": p.names[j],
                "level": level,
                "requested": qty,
                "status": "open",
                "resolved": "",
                "touch": "",
            }
            self.pending[j] = (qty, i + 10, row)
            self.log.append(row)
        if self.pending:
            for j, origin in reversed(list(links.items())):
                self.intents[origin]["origin"] = links[j] = sum(
                    z is not None for z in self.intents[:origin]
                )
            self.intents = [z for z in self.intents if z is not None]
            self.process(p, i, state, r, stage, links, today)
        return links

    def process(self, p, i, state, r, stage, links, today):
        orders = state["queue"][-1]
        ready = {}
        for j, (qty, deadline, row) in list(self.pending.items()):
            px = p.c[i, j]
            level = row["level"]
            if (
                stage
                or state["pause"]
                or state["emergency"]
                or j in state["cool"]
                or j in state["held"]
                or not p.valid[i, j]
                or px < 0.95 * level
            ):
                status = "cancel"
            elif i > deadline:
                status = "expired"
            else:
                if (
                    row["touch"]
                    and px >= level
                    and px > p.c[i - 1, j]
                    and eligible(p, i, j)
                ):
                    ready[j] = (qty, deadline, row)
                if (
                    i > deadline - 10
                    and not row["touch"]
                    and abs(px - level) <= 0.02 * level
                ):
                    row["touch"] = today
                continue
            row.update(status=status, resolved=today)
            del self.pending[j]
        # With a large calendar gap reserve() can only trim a pending index buy.
        if self.pending:
            reserve(p, i, state, r, 99, self.pending)
        released = {}
        if ready:
            retry(p, i, state, r, ready, released)
        for j, row in released.items():
            qty, _, stop = orders[j]
            orders[j] = (qty, "leaders", stop)
            row.update(status="submitted", resolved=today)
            del self.pending[j]
            links[j] = len(self.intents)
            self.intents.append(
                {
                    "origin": links[j],
                    "signal": today,
                    "ticker": p.names[j],
                    "requested": qty,
                    "filled": 0.0,
                    "retried": 0.0,
                    "retry_order": 0.0,
                    "retry_signal": "",
                }
            )
