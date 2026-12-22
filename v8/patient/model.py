"""Opt-in research policy. All weights are fractions of the risk budget."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Policy:
    fraction: float
    business: np.ndarray | None = None
    reviews: list = field(default_factory=list)

    def __post_init__(self):
        if self.fraction not in (0.7, 0.8, 0.9, 0):
            raise ValueError("Unsupported core")

    def core(self, p, i):
        if self.fraction:
            return self.fraction
        if p.c[i, p.spy] > p.ma[i, p.spy] and p.breadth[i] > 0.60:
            return 0.70
        if p.c[i, p.spy] < p.ma[i, p.spy] or p.breadth[i] < 0.40:
            return 0.90
        return 0.80

    def keep(self, p, i, j, h):
        return (
            self.business is not None
            and j != p.spy
            and p.valid[i, j]
            and h["mark"] >= 1.10 * h["entry"]
            and p.rs[i, j] >= 65
            and h["mark"] > p.ma[i, j]
            and self.business[i, j] >= 60
        )

    def allocate(self, targets, spy, protected, satellite, i):
        # Preserve winner weights first. Never fund excess by cutting the index.
        room = satellite
        for is_winner in (True, False):
            group = [j for j in targets if j != spy and (j in protected) == is_winner]
            total = sum(targets[j][0] for j in group)
            if total > room:
                for j in group:
                    w, reason = targets[j]
                    targets[j] = (w * room / total, reason)
            room = max(0, room - total)
        self.reviews.append(
            (
                i,
                targets[spy][0],
                len(protected),
                sum(j in protected and w > 0 for j, (w, _) in targets.items()),
            )
        )
