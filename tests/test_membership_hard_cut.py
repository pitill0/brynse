from dataclasses import replace

import pytest

from brynse.membership_authority import propose_hard_cut_correction
from brynse.membership_boundary import MembershipBoundaryProposal
from brynse.models import TemporalSplitDecision, TemporalSplitKind


def decide(**changes):
    args = dict(
        decision=TemporalSplitDecision(TemporalSplitKind.HARD_CUT, 100, 100),
        origin="router:interstitial",
        proposal=MembershipBoundaryProposal(105, 104.1, 105.9, 20, 20, 1.0, 100),
        available_before=42.0,
        available_after=42.0,
        reference=105.0,
        previous=60.0,
        following=150.0,
    )
    args.update(changes)
    return propose_hard_cut_correction(**args)


def test_correction():
    result = decide()
    assert result is not None
    assert result.incoming_start_seconds == result.outgoing_end_seconds == 105


@pytest.mark.parametrize(
    "changes",
    [
        {"proposal": None},
        {"origin": "pcm_silence_verifier"},
        {"available_after": 40},
        {"previous": 94},
        {"following": 116},
        {"reference": 90},
        {"decision": TemporalSplitDecision(TemporalSplitKind.EXCLUSION, 110, 100)},
        {"decision": TemporalSplitDecision(TemporalSplitKind.HARD_CUT, 104.5, 104.5)},
        {"decision": TemporalSplitDecision(TemporalSplitKind.HARD_CUT, 90, 90)},
    ],
)
def test_abstain(changes):
    assert decide(**changes) is None


def test_uncertainty():
    proposal = MembershipBoundaryProposal(105, 104.1, 105.9, 20, 20, 1.0, 100)
    assert decide(proposal=replace(proposal, uncertainty_end_seconds=106.2)) is None


@pytest.mark.parametrize(
    "overrides, accepted",
    [
        ({}, True),
        ({"allow_long_correction": False}, False),
        ({"spectral_corroborated": False}, False),
        ({"origin": "router:fade"}, False),
        ({"previous": 90.0}, False),
        ({"following": 120.0}, False),
        ({"available_before": 40.0}, False),
        ({"decision": TemporalSplitDecision(TemporalSplitKind.HARD_CUT, 85, 85)}, False),
        ({"proposal": MembershipBoundaryProposal(119, 118, 120, 20, 20, 0.99, 100)}, False),
    ],
)
def test_long_correction_requires_strong_independent_corroboration(overrides, accepted):
    options = dict(
        decision=TemporalSplitDecision(TemporalSplitKind.HARD_CUT, 100, 100),
        proposal=MembershipBoundaryProposal(119, 118, 120, 20, 20, 1.0, 100),
        reference=119.0,
        previous=60.0,
        following=150.0,
        spectral_corroborated=True,
        allow_long_correction=True,
    )
    options.update(overrides)
    result = decide(**options)
    assert (result is not None) == accepted
