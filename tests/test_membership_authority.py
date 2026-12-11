from dataclasses import replace

import pytest

from brynse.membership_authority import propose_exclusion_cut
from brynse.membership_boundary import MembershipBoundaryProposal
from brynse.models import TemporalSplitDecision, TemporalSplitKind


def decide(**changes):
    arguments = dict(
        decision=TemporalSplitDecision(TemporalSplitKind.EXCLUSION, 20, 10),
        origin="router:interstitial",
        proposal=MembershipBoundaryProposal(15, 14.1, 15.9, 20, 20, 1.0, 100),
        available_before=42.0,
        available_after=42.0,
    )
    arguments.update(changes)
    return propose_exclusion_cut(**arguments)


def test_interior_cut():
    result = decide()
    assert result is not None
    assert result.kind is TemporalSplitKind.HARD_CUT
    assert result.incoming_start_seconds == result.outgoing_end_seconds == 15


@pytest.mark.parametrize(
    "changes",
    [
        {"proposal": None},
        {"origin": "pcm_silence_verifier"},
        {"origin": None},
        {"available_after": 40},
        {"available_before": 40},
        {"decision": TemporalSplitDecision(TemporalSplitKind.HARD_CUT, 15, 15)},
        {"decision": TemporalSplitDecision(TemporalSplitKind.EXCLUSION, 14, 10)},
        {"decision": TemporalSplitDecision(TemporalSplitKind.EXCLUSION, 20, 14.99)},
    ],
)
def test_abstention(changes):
    assert decide(**changes) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"directional_agreement": 0.94},
        {"uncertainty_end_seconds": 16.2},
        {"time_seconds": float("nan")},
        {"incoming_frames": 4},
    ],
)
def test_weak_proposal(changes):
    proposal = MembershipBoundaryProposal(15, 14.1, 15.9, 20, 20, 1.0, 100)
    assert decide(proposal=replace(proposal, **changes)) is None
