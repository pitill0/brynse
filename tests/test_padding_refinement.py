"""Conservative directional refinement contracts."""

import pytest

from brynse.membership_observer import (
    MembershipEvidence,
    MembershipObservation,
    MembershipStatus,
)
from brynse.models import TemporalSplitDecision, TemporalSplitKind
from brynse.padding_refinement import refine_padding


def _decision() -> TemporalSplitDecision:
    return TemporalSplitDecision(TemporalSplitKind.CROSSFADE, 10, 20)


def _evidence(mode: str = "normal") -> MembershipEvidence:
    frames = []
    for i in range(85):
        t = 10.8 + i * 0.1
        a, b = (0.95, 0.65) if t < 15 else (0.65, 0.95)
        if mode == "ambiguous":
            a = b = 0.95
        if mode == "reverse" and i == 30:
            a, b = 0.65, 0.95
        if mode == "gap" and i == 30:
            continue
        if mode == "missing" and i == 30:
            frames.append(MembershipObservation(t, None, None))
            continue
        frames.append(MembershipObservation(t, a, b))
    return MembershipEvidence(
        MembershipStatus.AVAILABLE, 20 if mode == "reduced" else 40, 40, tuple(frames)
    )


def test_refines_without_creating_a_gap() -> None:
    original = _decision()
    result = refine_padding(decision=original, evidence=_evidence())
    assert result is not original
    assert 10 < result.incoming_start_seconds < 15
    assert 15 < result.outgoing_end_seconds < 20
    assert result.kind is TemporalSplitKind.CROSSFADE


@pytest.mark.parametrize("mode", ["ambiguous", "reverse", "gap", "missing", "reduced"])
def test_uncertain_evidence_keeps_full_pad(mode: str) -> None:
    original = _decision()
    assert refine_padding(decision=original, evidence=_evidence(mode)) is original


def test_absent_evidence_keeps_full_pad() -> None:
    original = _decision()
    assert refine_padding(decision=original, evidence=None) is original
