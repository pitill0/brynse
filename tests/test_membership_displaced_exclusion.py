"""A displaced exclusion needs independent global spectral corroboration."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from brynse.buffer import EncodedAudioRingBuffer
from brynse.frames import IncrementalFrameTimeline
from brynse.integrations.radio import membership_context
from brynse.integrations.radio.membership_context import LiveMembershipContextObserver
from brynse.integrations.radio.models import TrackCandidate
from brynse.integrations.radio.orchestrator import BoundaryResolution
from brynse.membership_authority import (
    DISPLACED_EXCLUSION_CUT_ORIGIN,
    is_displaced_exclusion_candidate,
    propose_displaced_exclusion_cut,
)
from brynse.membership_boundary import MembershipBoundaryProposal
from brynse.membership_observer import MembershipStatus
from brynse.models import (
    AcousticWindow,
    DecodedPcm,
    SplitDecision,
    SplitKind,
    TemporalSplitDecision,
    TemporalSplitKind,
)

PROPOSAL = MembershipBoundaryProposal(105.0, 104.1, 106.0, 50, 40, 1.0, 120)
EXCLUSION = TemporalSplitDecision(TemporalSplitKind.EXCLUSION, 101.0, 98.0)


def options(**changes):
    args = dict(
        decision=EXCLUSION,
        origin="router:interstitial",
        proposal=PROPOSAL,
        available_before=42.0,
        available_after=42.0,
        reference=100.0,
        previous=45.0,
        following=155.0,
    )
    args.update(changes)
    return args


def decide(evidence=(0.2, 1.0, 105.2), **changes):
    return propose_displaced_exclusion_cut(spectral_evidence=evidence, **options(**changes))


def test_cut_after_exclusion():
    assert is_displaced_exclusion_candidate(**options())
    assert decide() == TemporalSplitDecision(TemporalSplitKind.HARD_CUT, 105.2, 105.2)


def test_cut_before_exclusion():
    proposal = replace(
        PROPOSAL, time_seconds=94.0, uncertainty_start_seconds=93.0, uncertainty_end_seconds=95.0
    )
    assert decide((0.2, 1.0, 93.8), proposal=proposal) == TemporalSplitDecision(
        TemporalSplitKind.HARD_CUT, 93.8, 93.8
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"origin": "pcm_silence_verifier"},
        {"origin": None},
        {"decision": TemporalSplitDecision(TemporalSplitKind.HARD_CUT, 100, 100)},
        {"decision": TemporalSplitDecision(TemporalSplitKind.CROSSFADE, 98, 101)},
        {"decision": TemporalSplitDecision(TemporalSplitKind.EXCLUSION, 108, 101)},
        {"decision": TemporalSplitDecision(TemporalSplitKind.EXCLUSION, 96, 95)},
        {"decision": TemporalSplitDecision(TemporalSplitKind.EXCLUSION, 101, 75)},
        {"available_before": 41.8},
        {"available_after": float("nan")},
        {"previous": 94.0},
        {"following": 116.0},
        {"following": float("inf")},
        {"reference": 118.0},
        {"proposal": replace(PROPOSAL, directional_agreement=0.99)},
        {"proposal": replace(PROPOSAL, incoming_frames=9)},
        {"proposal": replace(PROPOSAL, usable_frames=89)},
        {"proposal": replace(PROPOSAL, uncertainty_end_seconds=108.2)},
        {"proposal": replace(PROPOSAL, time_seconds=float("nan"))},
    ],
)
def test_precheck_rejects(changes):
    assert not is_displaced_exclusion_candidate(**options(**changes))
    assert decide(**changes) is None


@pytest.mark.parametrize(
    "evidence",
    [
        None,
        (0.6, 1, 105.6),
        (0.2, 0.97, 105.2),
        (0.2, 1.01, 105.2),
        (0.2, 1, 104.7),
        (0.2, 1, float("nan")),
        (0.2, 1, 100.0),
    ],
)
def test_spectral_rejections(evidence):
    assert decide(evidence) is None


def test_peak_must_be_inside_uncertainty_and_title_guards():
    assert (
        decide((0.2, 1, 105.2), proposal=replace(PROPOSAL, uncertainty_end_seconds=105.1)) is None
    )
    assert decide((0.2, 1, 105.2), following=117.1) is None


@pytest.mark.parametrize(
    "enabled, spectral_enabled, pad_enabled, aligned, expected",
    [
        (False, True, True, 105, False),
        (True, False, True, 105, False),
        (True, True, False, 105, False),
        (True, True, True, 100, False),
        (True, True, True, 200, False),
        (True, True, True, 105, True),
    ],
)
def test_live_authority_requires_opt_in_and_safe_alignment(
    monkeypatch, experiment, enabled, spectral_enabled, pad_enabled, aligned, expected
):
    for flag, value in (
        ("BRYNSE_DISPLACED_EXCLUSION_AUTHORITY", "1" if enabled else "0"),
        ("BRYNSE_SPECTRAL_AUTHORITY", "1" if spectral_enabled else "0"),
        ("BRYNSE_EXCLUSION_GATE", "pad" if pad_enabled else ""),
    ):
        experiment.set(flag, value)
    observer = LiveMembershipContextObserver(authority=True)
    monkeypatch.setattr(
        observer._extractor, "extract", lambda **kw: AcousticWindow(0, 200, 58, 142, b"x" * 200)
    )
    monkeypatch.setattr(
        observer._decoder, "decode", lambda window: DecodedPcm(16000, 1, 2, b"\x00" * (84 * 32000))
    )
    monkeypatch.setattr(membership_context, "extract_membership_features", Mock())
    monkeypatch.setattr(
        membership_context,
        "observe_membership",
        Mock(
            return_value=SimpleNamespace(
                status=MembershipStatus.AVAILABLE,
                outgoing_reference_frames=100,
                incoming_reference_frames=100,
            )
        ),
    )
    monkeypatch.setattr(
        membership_context, "propose_membership_boundary", Mock(return_value=PROPOSAL)
    )
    spectral = Mock(return_value=(0.2, 1.0, 105.2))
    monkeypatch.setattr(membership_context, "spectral_peak_evidence", spectral)
    aligner = Mock(return_value=SplitDecision(SplitKind.HARD_CUT, aligned, aligned))
    monkeypatch.setattr(membership_context.TemporalSplitAligner, "align", aligner)
    previous = TrackCandidate("A", 45, 45, 45, 45)
    incoming = TrackCandidate("B", 100, 100, 100, 100)
    boundary = BoundaryResolution(
        incoming,
        None,
        None,
        EXCLUSION,
        SplitDecision(SplitKind.EXCLUSION, 101, 98),
        "router:interstitial",
    )
    ring = EncodedAudioRingBuffer(200)
    ring.append(b"x" * 200)
    result = observer.observe(
        previous=previous,
        incoming=incoming,
        following=155,
        boundary=boundary,
        timeline=IncrementalFrameTimeline("mp3"),
        ring_buffer=ring,
    )
    assert (result is not boundary) == expected
    if expected:
        assert result.decision_origin == DISPLACED_EXCLUSION_CUT_ORIGIN
        assert result.temporal.outgoing_end_seconds == 105.2
    assert spectral.call_count == int(enabled and spectral_enabled and pad_enabled)
