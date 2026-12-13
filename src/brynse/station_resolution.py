"""Conservative joint partition proposal, in a single caller-owned sample grid."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from brynse.station_material import MaterialEvidence


@dataclass(frozen=True)
class JointPartition:
    start: int
    end: int
    total: int

    @property
    def intervals(self) -> tuple[tuple[int, int], ...]:
        return ((0, self.start), (self.start, self.end), (self.end, self.total))


def resolve_station(
    a: Sequence[float],
    x: Sequence[float],
    b: Sequence[float],
    evidence: MaterialEvidence,
    min_x: int,
) -> JointPartition | None:
    """Scores and evidence must use the same grid; never expand authorized X."""
    n = len(a)
    lo, hi = evidence.start, evidence.end
    if (
        evidence.verdict != "propose"
        or not math.isfinite(evidence.score)
        or evidence.score < 0.92
        or not len(x) == len(b) == n
        or type(lo) is not int
        or type(hi) is not int
        or type(min_x) is not int
        or not 0 < lo < hi < n
        or not 1 <= min_x <= hi - lo
    ):
        return None
    if not all(math.isfinite(v) for seq in (a, x, b) for v in seq):
        return None

    def prefix(seq: Sequence[float]) -> list[float]:
        p = [0.0]
        for v in seq:
            p.append(p[-1] + v)
        return p

    pa, px, pb = map(prefix, (a, x, b))
    if not all(math.isfinite(v) for seq in (pa, px, pb) for v in seq):
        return None
    best = None
    left = None
    for j in range(lo + min_x, hi + 1):
        i = j - min_x
        v = pa[i] - px[i]
        if left is None or v > left[0]:
            left = (v, i)
        score = left[0] + px[j] - pb[j] + pb[n]
        if not math.isfinite(score):
            return None
        if best is None or score > best[0]:
            best = (score, left[1], j)
    return None if best is None else JointPartition(best[1], best[2], n)
