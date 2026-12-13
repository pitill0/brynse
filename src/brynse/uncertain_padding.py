"""Experimental preservation of acoustically uncertain exclusions."""

from __future__ import annotations

from brynse.exclusion_assessment import (
    ExclusionAssessment,
    ExclusionStatus,
)
from brynse.models import TemporalSplitDecision, TemporalSplitKind

PADDING_ORIGIN = "uncertain_membership_pad"


def protect_exclusion(
    *,
    decision: TemporalSplitDecision,
    assessment: ExclusionAssessment | None,
    decision_origin: str,
) -> TemporalSplitDecision:
    """Preserve a questioned exclusion in both neighbouring tracks.

    The overlap is a publication policy, not evidence of an acoustic
    crossfade. Existing split geometry is reused for alignment only.
    """
    if (
        decision.kind is not TemporalSplitKind.EXCLUSION
        or decision_origin == "pcm_silence_verifier"
        or assessment is None
        or assessment.status is not ExclusionStatus.POSSIBLE_MEMBERSHIP
    ):
        return decision

    if (
        assessment.interval.start_seconds != decision.outgoing_end_seconds
        or assessment.interval.end_seconds != decision.incoming_start_seconds
    ):
        return decision

    return TemporalSplitDecision(
        kind=TemporalSplitKind.CROSSFADE,
        incoming_start_seconds=decision.outgoing_end_seconds,
        outgoing_end_seconds=decision.incoming_start_seconds,
    )
