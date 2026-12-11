from dataclasses import replace

import pytest

from brynse.membership_boundary import MembershipBoundaryProposal
from brynse.membership_spectral import refine_spectral_proposal


def test_refine_preserves_evidence_and_updates_only_time() -> None:
    proposal = MembershipBoundaryProposal(105, 103.5, 106.5, 20, 20, 1.0, 100)
    assert refine_spectral_proposal(proposal, (0.3, 1.0, 104.7)) == replace(
        proposal, time_seconds=104.7
    )


@pytest.mark.parametrize(
    "evidence",
    [
        None,
        (0.6, 1.0, 104.4),
        (0.3, 0.97, 104.7),
        (0.3, 1.0, 103.0),
        (0.3, 1.0, float("nan")),
        (0.3, 1.1, 104.7),
    ],
)
def test_invalid_refinement_preserves_proposal(evidence):
    proposal = MembershipBoundaryProposal(105, 103.5, 106.5, 20, 20, 1.0, 100)
    assert refine_spectral_proposal(proposal, evidence) is proposal


def test_narrow_proposals_are_not_refined() -> None:
    proposal = MembershipBoundaryProposal(105, 104, 106, 20, 20, 1.0, 100)
    assert refine_spectral_proposal(proposal, (0.3, 1.0, 104.7)) is proposal
