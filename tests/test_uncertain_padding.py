"""Uncertain padding must preserve existing split geometry."""

import pytest

from brynse.exclusion_assessment import (
    ExclusionAssessment,
    ExclusionStatus,
)
from brynse.membership_observer import (
    MembershipInterval,
    ReferenceQuality,
)
from brynse.models import TemporalSplitDecision, TemporalSplitKind
from brynse.uncertain_padding import protect_exclusion


def exclusion() -> TemporalSplitDecision:
    return TemporalSplitDecision(
        kind=TemporalSplitKind.EXCLUSION,
        incoming_start_seconds=20,
        outgoing_end_seconds=10,
    )


def assessment(
    status: ExclusionStatus,
    start: float = 10,
    end: float = 20,
) -> ExclusionAssessment:
    return ExclusionAssessment(
        interval=MembershipInterval(start, end),
        status=status,
        outgoing_quality=ReferenceQuality.FULL,
        incoming_quality=ReferenceQuality.FULL,
        usable_frames=50,
        longest_outgoing_run=10,
        longest_incoming_run=10,
        longest_either_run=20,
    )


def test_possible_membership_protects_entire_region() -> None:
    result = protect_exclusion(
        decision=exclusion(),
        assessment=assessment(ExclusionStatus.POSSIBLE_MEMBERSHIP),
        decision_origin="router:interstitial",
    )

    assert result.kind is TemporalSplitKind.CROSSFADE
    assert result.incoming_start_seconds == 10
    assert result.outgoing_end_seconds == 20


@pytest.mark.parametrize(
    "status",
    [
        ExclusionStatus.INSUFFICIENT_EVIDENCE,
        ExclusionStatus.NOT_CORROBORATED,
    ],
)
def test_uncorroborated_or_missing_evidence_preserves_decision(
    status: ExclusionStatus,
) -> None:
    original = exclusion()

    assert (
        protect_exclusion(
            decision=original,
            assessment=assessment(status),
            decision_origin="router:interstitial",
        )
        is original
    )


def test_verified_silence_is_not_padded() -> None:
    original = exclusion()

    assert (
        protect_exclusion(
            decision=original,
            assessment=assessment(ExclusionStatus.POSSIBLE_MEMBERSHIP),
            decision_origin="pcm_silence_verifier",
        )
        is original
    )


def test_missing_assessment_preserves_decision() -> None:
    original = exclusion()

    assert (
        protect_exclusion(
            decision=original,
            assessment=None,
            decision_origin="router:fade",
        )
        is original
    )


def test_mismatched_assessment_cannot_change_geometry() -> None:
    original = exclusion()

    assert (
        protect_exclusion(
            decision=original,
            assessment=assessment(
                ExclusionStatus.POSSIBLE_MEMBERSHIP,
                start=11,
            ),
            decision_origin="router:fade",
        )
        is original
    )


def test_existing_crossfade_is_unchanged() -> None:
    original = TemporalSplitDecision(
        kind=TemporalSplitKind.CROSSFADE,
        incoming_start_seconds=10,
        outgoing_end_seconds=20,
    )

    assert (
        protect_exclusion(
            decision=original,
            assessment=assessment(ExclusionStatus.POSSIBLE_MEMBERSHIP),
            decision_origin="router:fade",
        )
        is original
    )
