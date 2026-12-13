"""Diagnostic membership evaluation of proposed exclusion intervals.

Local reference geometry is provisional. No result from this module
authorizes exclusion, modifies routing, or changes temporal decisions.
"""

from __future__ import annotations

import math

from brynse.exclusion_assessment import (
    ExclusionAssessment,
    assess_exclusion,
)
from brynse.membership_observer import (
    MembershipEvidence,
    MembershipInterval,
    observe_membership,
)
from brynse.models import DecodedPcm
from brynse.pcm_membership import extract_membership_features

_GUARD_SECONDS = 12.0
_MAX_ANCHOR_SECONDS = 30.0


def observe_exclusion_evidence(
    *,
    pcm: DecodedPcm,
    origin: float,
    reference: float,
    outgoing_end: float,
    incoming_start: float,
) -> tuple[ExclusionAssessment | None, MembershipEvidence | None]:
    """Observe a proposed exclusion using only available local PCM."""
    if not all(math.isfinite(value) for value in (origin, reference, outgoing_end, incoming_start)):
        return None, None

    if origin < 0 or reference < 0 or outgoing_end < origin:
        return None, None

    if pcm.sample_rate != 16000:
        return None, None

    window_end = origin + pcm.sample_count / pcm.sample_rate

    if not outgoing_end < incoming_start <= window_end:
        return None, None

    left_end = min(
        outgoing_end,
        reference - _GUARD_SECONDS,
    )

    right_start = max(
        incoming_start,
        reference + _GUARD_SECONDS,
    )

    left_start = max(
        origin,
        left_end - _MAX_ANCHOR_SECONDS,
    )

    right_end = min(
        window_end,
        right_start + _MAX_ANCHOR_SECONDS,
    )

    if not left_start < left_end < right_start < right_end:
        return None, None

    features = extract_membership_features(
        pcm=pcm,
        absolute_start_time_seconds=origin,
    )

    evidence = observe_membership(
        features=features,
        outgoing=MembershipInterval(left_start, left_end),
        observation=MembershipInterval(left_end, right_start),
        incoming=MembershipInterval(right_start, right_end),
    )

    assessment = assess_exclusion(
        interval=MembershipInterval(outgoing_end, incoming_start),
        evidence=evidence,
    )

    return assessment, evidence


def observe_exclusion_shadow(
    *,
    pcm: DecodedPcm,
    origin: float,
    reference: float,
    outgoing_end: float,
    incoming_start: float,
) -> ExclusionAssessment | None:
    assessment, _ = observe_exclusion_evidence(
        pcm=pcm,
        origin=origin,
        reference=reference,
        outgoing_end=outgoing_end,
        incoming_start=incoming_start,
    )
    return assessment
