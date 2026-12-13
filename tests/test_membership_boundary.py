"""Membership proposals must abstain on unsafe evidence."""

from __future__ import annotations

import pytest

from brynse.membership_boundary import propose_membership_boundary
from brynse.membership_observer import (
    MembershipEvidence,
    MembershipObservation,
    MembershipStatus,
)


def make_evidence(
    directions: list[int],
    *,
    references: int = 40,
    gap: bool = False,
) -> MembershipEvidence:
    observations = []

    for index, direction in enumerate(directions):
        time = 10.0 + index * 0.1

        if gap and index >= len(directions) // 2:
            time += 1.0

        left, right = {
            -1: (0.95, 0.65),
            0: (0.90, 0.90),
            1: (0.65, 0.95),
        }[direction]

        observations.append(
            MembershipObservation(
                time_seconds=time,
                outgoing_similarity=left,
                incoming_similarity=right,
            )
        )

    return MembershipEvidence(
        status=MembershipStatus.AVAILABLE,
        outgoing_reference_frames=references,
        incoming_reference_frames=references,
        observations=tuple(observations),
    )


def test_ordered_directional_change() -> None:
    proposal = propose_membership_boundary(make_evidence([-1] * 40 + [1] * 40))

    assert proposal is not None
    assert proposal.time_seconds == pytest.approx(13.95)
    assert proposal.directional_agreement == 1.0


def test_uncertainty_contains_proposed_boundary() -> None:
    proposal = propose_membership_boundary(make_evidence([-1] * 30 + [0] * 10 + [1] * 30))

    assert proposal is not None
    assert (
        proposal.uncertainty_start_seconds
        <= proposal.time_seconds
        <= proposal.uncertainty_end_seconds
    )


@pytest.mark.parametrize(
    "directions",
    [
        [-1] * 80,
        [1] * 80,
        [0] * 80,
        [1] * 40 + [-1] * 40,
        [-1, 1] * 40,
        [-1] * 20 + [1] * 20 + [-1] * 20 + [1] * 20,
        [-1] * 2 + [1] * 40,
    ],
)
def test_ambiguous_evidence_abstains(
    directions: list[int],
) -> None:
    assert propose_membership_boundary(make_evidence(directions)) is None


def test_reduced_reference_cannot_authorize_proposal() -> None:
    assert (
        propose_membership_boundary(
            make_evidence(
                [-1] * 40 + [1] * 40,
                references=25,
            )
        )
        is None
    )


def test_missing_temporal_support_abstains() -> None:
    assert (
        propose_membership_boundary(
            make_evidence(
                [-1] * 40 + [1] * 40,
                gap=True,
            )
        )
        is None
    )


def test_invalid_configuration_rejected() -> None:
    with pytest.raises(ValueError):
        propose_membership_boundary(
            make_evidence([-1] * 40 + [1] * 40),
            min_agreement=0.1,
        )
