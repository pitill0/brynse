from __future__ import annotations

import pytest

from brynse.exclusion_assessment import ExclusionStatus, assess_exclusion
from brynse.membership_observer import (
    MembershipEvidence,
    MembershipInterval,
    MembershipObservation,
    MembershipStatus,
    ReferenceQuality,
    reference_quality,
)


@pytest.mark.parametrize(
    ("count", "quality"),
    [
        (19, ReferenceQuality.INSUFFICIENT),
        (20, ReferenceQuality.REDUCED),
        (29, ReferenceQuality.REDUCED),
        (30, ReferenceQuality.FULL),
    ],
)
def test_reference_quality(count: int, quality: ReferenceQuality) -> None:
    assert reference_quality(count) is quality


def _assess(frames: tuple[MembershipObservation, ...], count: int = 30) -> ExclusionStatus:
    return assess_exclusion(
        interval=MembershipInterval(0, 5),
        evidence=MembershipEvidence(MembershipStatus.AVAILABLE, count, 30, frames),
    ).status


def test_possible_membership_across_both_sides() -> None:
    frames = tuple(
        MembershipObservation(1 + i / 10, a, b)
        for i, (a, b) in enumerate(((0.9, 0.1), (0.1, 0.9), (0.9, 0.1)))
    )
    assert _assess(frames) is ExclusionStatus.POSSIBLE_MEMBERSHIP
    assert _assess(frames, 20) is ExclusionStatus.POSSIBLE_MEMBERSHIP
    assert _assess(frames, 19) is ExclusionStatus.INSUFFICIENT_EVIDENCE


def test_low_similarity_is_not_confirmation_of_foreign_content() -> None:
    frames = tuple(MembershipObservation(1 + i / 10, 0.2, 0.3) for i in range(10))
    assert _assess(frames) is ExclusionStatus.NOT_CORROBORATED
    assert _assess(frames, 20) is ExclusionStatus.INSUFFICIENT_EVIDENCE


def test_gaps_and_missing_values_break_runs() -> None:
    frames = tuple(
        MembershipObservation(t, a, a)
        for t, a in ((1.0, 0.9), (1.1, 0.9), (1.2, None), (1.3, 0.9), (1.5, 0.9))
    )
    assert _assess(frames) is ExclusionStatus.NOT_CORROBORATED


def test_support_outside_region_is_not_counted() -> None:
    frames = tuple(MembershipObservation(i / 10, 0.9, 0.9) for i in range(5))
    assert _assess(frames) is ExclusionStatus.INSUFFICIENT_EVIDENCE


def test_duplicate_timestamps_rejected() -> None:
    with pytest.raises(ValueError, match="strictly ordered"):
        _assess((MembershipObservation(1, 0.9, 0.9),) * 3)


def test_partial_coverage_is_reported() -> None:
    frames = tuple(MembershipObservation(1 + i / 10, 0.9, 0.2) for i in range(3))
    result = assess_exclusion(
        interval=MembershipInterval(0, 5),
        evidence=MembershipEvidence(MembershipStatus.AVAILABLE, 30, 30, frames),
    )
    assert result.observed_fraction == pytest.approx(0.06)
    assert result.longest_outgoing_run == 3
    assert result.longest_incoming_run == 0
