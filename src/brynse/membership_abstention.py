"""Conservative experimental fallback for an unresolved metadata hard cut."""

from __future__ import annotations

import math

from brynse.membership_observer import MembershipEvidence, MembershipStatus
from brynse.models import TemporalSplitDecision, TemporalSplitKind

ABSTENTION_CUT_ORIGIN = "experimental_membership_abstention_cut"


def propose_abstention_cut(
    *,
    decision: TemporalSplitDecision,
    origin: str | None,
    evidence: MembershipEvidence,
    peak: float,
    reference: float,
    previous: float,
    following: float | None,
    available_before: float,
    available_after: float,
) -> TemporalSplitDecision | None:
    """Require independent spectral and directional evidence; never infer alienness."""
    if not all(
        math.isfinite(x)
        for x in (
            peak,
            reference,
            previous,
            available_before,
            available_after,
            decision.outgoing_end_seconds,
            decision.incoming_start_seconds,
        )
    ):
        return None
    if following is not None and not math.isfinite(following):
        return None
    if not (
        decision.kind is TemporalSplitKind.HARD_CUT
        and origin == "router:interstitial"
        and abs(decision.outgoing_end_seconds - reference) <= 0.05
        and decision.outgoing_end_seconds == decision.incoming_start_seconds
        and min(available_before, available_after) >= 41.9
        and evidence.status is MembershipStatus.AVAILABLE
        and min(evidence.outgoing_reference_frames, evidence.incoming_reference_frames) >= 30
        and 1 <= abs(peak - reference) <= 8
        and 0 <= previous < reference
        and previous + 12 < peak - 3
        and (following is None or peak + 3 < following - 12)
    ):
        return None
    for start, end, sign in ((peak - 3, peak - 0.8, -1), (peak + 0.8, peak + 3, 1)):
        margins: list[float] = []
        for item in evidence.observations:
            if start <= item.time_seconds <= end and item.margin is not None:
                if not math.isfinite(item.margin):
                    return None
                margins.append(sign * item.margin)
        if len(margins) < 10 or sum(v >= 0.05 for v in margins) / len(margins) < 0.95:
            return None
    return TemporalSplitDecision(TemporalSplitKind.HARD_CUT, peak, peak)
