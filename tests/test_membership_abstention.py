from dataclasses import replace

import pytest

from brynse.membership_abstention import propose_abstention_cut
from brynse.membership_observer import MembershipEvidence, MembershipObservation, MembershipStatus
from brynse.models import TemporalSplitDecision, TemporalSplitKind


def options():
    observations = tuple(
        MembershipObservation(104 + i / 10, 0.9 if i < 30 else 0.1, 0.1 if i < 30 else 0.9)
        for i in range(61)
    )
    return dict(
        decision=TemporalSplitDecision(TemporalSplitKind.HARD_CUT, 100, 100),
        origin="router:interstitial",
        evidence=MembershipEvidence(MembershipStatus.AVAILABLE, 40, 40, observations),
        peak=107.0,
        reference=100.0,
        previous=40.0,
        following=170.0,
        available_before=42.0,
        available_after=42.0,
    )


def test_fallback():
    assert propose_abstention_cut(**options()) == TemporalSplitDecision(
        TemporalSplitKind.HARD_CUT, 107, 107
    )


@pytest.mark.parametrize(
    "change",
    [
        dict(origin="router:fade"),
        dict(peak=109.0),
        dict(peak=float("nan")),
        dict(available_after=41.0),
        dict(previous=95.0),
        dict(following=115.0),
        dict(decision=TemporalSplitDecision(TemporalSplitKind.EXCLUSION, 105, 100)),
        dict(decision=TemporalSplitDecision(TemporalSplitKind.HARD_CUT, 99, 99)),
    ],
)
def test_reject_geometry(change):
    assert propose_abstention_cut(**(options() | change)) is None


@pytest.mark.parametrize(
    "change",
    [
        dict(outgoing_reference_frames=29),
        dict(observations=()),
        dict(status=MembershipStatus.INSUFFICIENT_REFERENCE),
    ],
)
def test_reject_evidence(change):
    opts = options()
    opts["evidence"] = replace(opts["evidence"], **change)
    assert propose_abstention_cut(**opts) is None


def test_reject_wrong_direction():
    opts = options()
    opts["evidence"] = replace(
        opts["evidence"],
        observations=tuple(
            MembershipObservation(o.time_seconds, 0.9, 0.1) for o in opts["evidence"].observations
        ),
    )
    assert propose_abstention_cut(**opts) is None
