"""B2 trial: isolate recovered ownership from the B1 publication path."""

import os
from dataclasses import replace

import pytest
from test_session import (
    _boundary,
    _ingest_event,
    _Ingestor,
    _MetadataTracker,
    _Orchestrator,
    _SplitAligner,
    _track,
)

from brynse.buffer import EncodedAudioRingBuffer
from brynse.calibration117 import selftest as calibration_selftest
from brynse.experimental_profile import ExperimentalProfile
from brynse.frames import IncrementalFrameTimeline
from brynse.integrations.radio.runner import RippingRunConfig, RippingRunError, RippingRunner
from brynse.integrations.radio.session import RippingSession
from brynse.models import SplitDecision, SplitKind, TemporalSplitDecision, TemporalSplitKind
from brynse.ownership import OwnershipDecision, OwnershipResolver, reference_geometry
from brynse.temporal114 import selftest as temporal_selftest


def test_recovered_numeric_controls():
    calibration_selftest()
    temporal_selftest()
    assert reference_geometry(origin=0, end=120, previous=0, reference=60, following=95) is not None
    assert reference_geometry(origin=0, end=120, previous=0, reference=60, following=70) is None


@pytest.mark.parametrize("abstain", [None, "insufficient support"])
def test_ownership_trial_emits_shared_cut_without_exclusion(monkeypatch, abstain):
    first, second = _track("A", 1000, 10.0), _track("B", 2000, 20.0)
    hypothesis = replace(
        _boundary(second),
        temporal=TemporalSplitDecision(
            kind=TemporalSplitKind.EXCLUSION,
            outgoing_end_seconds=18.0,
            incoming_start_seconds=21.0,
        ),
        split=SplitDecision(kind=SplitKind.EXCLUSION, outgoing_end=1800, incoming_start=2100),
    )
    calls = []

    def resolve(self, **kwargs):
        calls.append(kwargs)
        return OwnershipDecision(19.0, 8.0, 32.0, abstain)

    monkeypatch.setattr(OwnershipResolver, "resolve", resolve)
    aligner = _SplitAligner(
        SplitDecision(kind=SplitKind.HARD_CUT, outgoing_end=1900, incoming_start=1900)
    )
    session = RippingSession(
        ingestor=_Ingestor([_ingest_event("A", 1000, 10), _ingest_event("B", 2000, 20)]),
        metadata_tracker=_MetadataTracker([((), (first,)), ((), (second,))]),
        orchestrator=_Orchestrator([hypothesis]),
        split_aligner=aligner,
        transient_exclusion_policy=lambda decision: True,
        ownership_resolver=OwnershipResolver(),
    )
    assert session.feed(b"first").transitions == ()
    (transition,) = session.feed(b"second").transitions
    assert transition.outgoing == first and transition.incoming == second
    assert transition.boundary.temporal.kind is TemporalSplitKind.HARD_CUT
    assert (
        transition.boundary.split.outgoing_end == transition.boundary.split.incoming_start == 1900
    )
    expected = "ownership:abstain" if abstain else "ownership:cut"
    assert transition.boundary.decision_origin == expected
    assert calls[0]["hypothesis"] == hypothesis.temporal
    assert session._transient_exclusion_policy is None


def test_ownership_fallback_cannot_copy_exclusion():
    decision = OwnershipResolver().resolve(
        previous=0.0,
        reference=20.0,
        following=None,
        hypothesis=TemporalSplitDecision(
            kind=TemporalSplitKind.EXCLUSION,
            outgoing_end_seconds=18.0,
            incoming_start_seconds=23.0,
        ),
        timeline=IncrementalFrameTimeline("mp3"),
        ring_buffer=EncodedAudioRingBuffer(4096),
    )
    assert decision.cut == 20.0
    assert decision.abstention


def test_trial_profile_is_explicit_and_isolated(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith("BRYNSE_"):
            monkeypatch.delenv(key)
    config = RippingRunConfig(url="https://example.invalid/radio", output_directory=tmp_path)
    assert config.ownership == "legacy"
    trial = replace(config, ownership="membership")
    RippingRunner(trial)._validate_config()
    with pytest.raises(RippingRunError, match="autonomous"):
        RippingRunner(replace(trial, autonomous_boundaries=True))._validate_config()
    monkeypatch.setenv("BRYNSE_EXCLUSION_GATE", "pad")
    RippingRunner(trial)._validate_config()
    with pytest.raises(RippingRunError, match="conflicting ownership profiles"):
        RippingRunner(
            replace(
                trial,
                experimental_profile=ExperimentalProfile(settings={"BRYNSE_EXCLUSION_GATE": "pad"}),
            )
        )._validate_config()
    # The legacy profile has not been silently changed by this B2 trial.
    RippingRunner(config)._validate_config()
