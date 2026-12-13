"""Descriptive assessment of a proposed exclusion, independent of routing.

Neither low similarity nor missing evidence establishes foreign content.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from brynse.membership_observer import (
    FEATURE_SUPPORT_SECONDS,
    MembershipEvidence,
    MembershipInterval,
    MembershipStatus,
    ReferenceQuality,
)

_HOP_SECONDS = 0.1
_SIMILARITY_THRESHOLD = 0.8
_MIN_RUN_FRAMES = 3


class ExclusionStatus(StrEnum):
    POSSIBLE_MEMBERSHIP = "possible_membership"
    NOT_CORROBORATED = "not_corroborated"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


@dataclass(frozen=True)
class ExclusionAssessment:
    interval: MembershipInterval
    status: ExclusionStatus
    outgoing_quality: ReferenceQuality
    incoming_quality: ReferenceQuality
    usable_frames: int
    longest_outgoing_run: int
    longest_incoming_run: int
    longest_either_run: int

    @property
    def observed_fraction(self) -> float:
        """Grid coverage estimate, not proof of continuous acoustic ownership."""
        duration = self.interval.end_seconds - self.interval.start_seconds
        return min(1.0, self.usable_frames * _HOP_SECONDS / duration)


def assess_exclusion(
    *, interval: MembershipInterval, evidence: MembershipEvidence
) -> ExclusionAssessment:
    """Report membership warnings, never authorize removal or choose cuts.

    NOT_CORROBORATED describes only the usable observed subset. It does
    not imply that the entire interval was observed or is foreign.
    """
    usable = 0
    longest = [0, 0, 0]
    current = [0, 0, 0]
    previous: float | None = None
    if evidence.status is MembershipStatus.AVAILABLE:
        for item in evidence.observations:
            time = item.time_seconds
            if not math.isfinite(time) or (previous is not None and time <= previous):
                raise ValueError("membership observations must be finite and strictly ordered")
            contiguous = previous is not None and abs(time - previous - _HOP_SECONDS) < 1e-6
            previous = time
            if not contiguous:
                current = [0, 0, 0]
            a, b = item.outgoing_similarity, item.incoming_similarity
            if (
                time - FEATURE_SUPPORT_SECONDS < interval.start_seconds
                or time + FEATURE_SUPPORT_SECONDS > interval.end_seconds
                or a is None
                or b is None
                or not math.isfinite(a)
                or not math.isfinite(b)
                or not -1 <= a <= 1
                or not -1 <= b <= 1
            ):
                current = [0, 0, 0]
                continue
            usable += 1
            flags = (a >= _SIMILARITY_THRESHOLD, b >= _SIMILARITY_THRESHOLD)
            for i, flag in enumerate((*flags, any(flags))):
                current[i] = current[i] + 1 if flag else 0
                longest[i] = max(longest[i], current[i])

    qualities = (evidence.outgoing_quality, evidence.incoming_quality)
    if ReferenceQuality.INSUFFICIENT in qualities or usable < _MIN_RUN_FRAMES:
        status = ExclusionStatus.INSUFFICIENT_EVIDENCE
    elif longest[2] >= _MIN_RUN_FRAMES:
        status = ExclusionStatus.POSSIBLE_MEMBERSHIP
    elif ReferenceQuality.REDUCED in qualities:
        status = ExclusionStatus.INSUFFICIENT_EVIDENCE
    else:
        status = ExclusionStatus.NOT_CORROBORATED
    return ExclusionAssessment(interval, status, *qualities, usable, *longest)
