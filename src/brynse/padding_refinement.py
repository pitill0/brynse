"""Experimental narrowing of declared uncertainty overlap."""

from __future__ import annotations

import math

from brynse.membership_observer import (
    FEATURE_SUPPORT_SECONDS,
    MembershipEvidence,
    MembershipStatus,
    ReferenceQuality,
)
from brynse.models import TemporalSplitDecision, TemporalSplitKind


def refine_padding(
    *, decision: TemporalSplitDecision, evidence: MembershipEvidence | None
) -> TemporalSplitDecision:
    """Trim only supported directional prefixes/suffixes, never create a gap."""
    if (
        decision.kind is not TemporalSplitKind.CROSSFADE
        or evidence is None
        or evidence.status is not MembershipStatus.AVAILABLE
        or evidence.outgoing_quality is not ReferenceQuality.FULL
        or evidence.incoming_quality is not ReferenceQuality.FULL
    ):
        return decision
    lo = decision.incoming_start_seconds
    hi = decision.outgoing_end_seconds
    support = FEATURE_SUPPORT_SECONDS
    frames = [
        item for item in evidence.observations if lo + support <= item.time_seconds <= hi - support
    ]
    if len(frames) < 10:
        return decision
    if frames[0].time_seconds > lo + support + 0.101:
        return decision
    if frames[-1].time_seconds < hi - support - 0.101:
        return decision
    directions: list[int] = []
    previous: float | None = None
    for item in frames:
        t = item.time_seconds
        a, b = item.outgoing_similarity, item.incoming_similarity
        if (
            not math.isfinite(t)
            or a is None
            or b is None
            or not math.isfinite(a)
            or not math.isfinite(b)
            or not -1 <= a <= 1
            or not -1 <= b <= 1
            or (previous is not None and abs(t - previous - 0.1) > 1e-6)
        ):
            return decision
        previous = t
        directions.append(
            -1 if a >= 0.8 and a - b >= 0.05 else 1 if b >= 0.8 and b - a >= 0.05 else 0
        )
    prefix = 0
    for direction in directions:
        if direction != -1:
            break
        prefix += 1
    suffix = 0
    for direction in reversed(directions):
        if direction != 1:
            break
        suffix += 1
    if prefix < 5 or suffix < 5:
        return decision
    # Reject reversals of strong directional evidence anywhere in the region.
    strong = [value for value in directions if value]
    if strong != sorted(strong):
        return decision
    start = max(lo, frames[prefix - 1].time_seconds - support)
    end = min(hi, frames[len(frames) - suffix].time_seconds + support)
    if not lo <= start < end <= hi:
        return decision
    if hi - lo - (end - start) < 0.2:
        return decision
    return TemporalSplitDecision(
        kind=TemporalSplitKind.CROSSFADE,
        incoming_start_seconds=start,
        outgoing_end_seconds=end,
    )
