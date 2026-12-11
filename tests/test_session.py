from __future__ import annotations

from dataclasses import dataclass, replace

import pytest

from brynse.integrations.radio.models import (
    BoundaryMatch,
    MetadataSemanticDecision,
    RippingIngestResult,
    TimedMetadataEvent,
    TrackCandidate,
)
from brynse.integrations.radio.orchestrator import BoundaryResolution
from brynse.integrations.radio.runner import _prepare_uncertain_publication
from brynse.integrations.radio.session import RippingSession, TrackTransition
from brynse.models import (
    AcousticBoundaryCandidate,
    BoundaryRelation,
    BoundaryRelationResult,
    SplitDecision,
    SplitKind,
    TemporalSplitDecision,
    TemporalSplitKind,
)


@dataclass
class _Frame:
    offset: int
    length: int
    time_seconds: float
    samples: int
    sample_rate: int


class _Timeline:
    def __init__(self) -> None:
        self.frames = (
            _Frame(
                offset=2900,
                length=100,
                time_seconds=29.0,
                samples=44100,
                sample_rate=44100,
            ),
        )


class _Ingestor:
    def __init__(self, results: list[RippingIngestResult]) -> None:
        self._results = list(results)
        self.timeline = _Timeline()
        self.ring_buffer = object()

    def feed(self, chunk: bytes) -> RippingIngestResult:
        return self._results.pop(0)


class _MetadataTracker:
    def __init__(
        self,
        results: list[
            tuple[
                tuple[MetadataSemanticDecision, ...],
                tuple[TrackCandidate, ...],
            ]
        ],
        confirm_tracks: tuple[TrackCandidate, ...] = (),
        confirm_results: list[tuple[TrackCandidate, ...]] | None = None,
    ) -> None:
        self._results = list(results)
        self._confirm_tracks = (
            list(confirm_results) if confirm_results is not None else [confirm_tracks]
        )

    def feed(
        self,
        event: TimedMetadataEvent,
    ) -> tuple[
        tuple[MetadataSemanticDecision, ...],
        tuple[TrackCandidate, ...],
    ]:
        return self._results.pop(0)

    def confirm_current(
        self,
        *,
        audio_offset: int,
        audio_time_seconds: float,
    ) -> tuple[TrackCandidate, ...]:
        if not self._confirm_tracks:
            return ()
        return self._confirm_tracks.pop(0)


class _Orchestrator:
    def __init__(self, resolutions: list[BoundaryResolution | None]) -> None:
        self._resolutions = list(resolutions)
        self.calls: list[dict[str, object]] = []

    def resolve_boundary(self, **kwargs: object) -> BoundaryResolution | None:
        self.calls.append(kwargs)
        return self._resolutions.pop(0)


class _SplitAligner:
    def __init__(self, decision: SplitDecision) -> None:
        self.decision = decision
        self.calls: list[dict[str, object]] = []

    def align(self, **kwargs: object) -> SplitDecision:
        self.calls.append(kwargs)
        return self.decision


def _track(title: str, start: int, time: float) -> TrackCandidate:
    return TrackCandidate(
        title=title,
        start_offset=start,
        start_time_seconds=time,
        confirmed_at_offset=start + 100,
        confirmed_at_time_seconds=time + 1.0,
    )


def _boundary(track: TrackCandidate) -> BoundaryResolution:
    acoustic = AcousticBoundaryCandidate(
        time_seconds=track.start_time_seconds,
        rms=0.05,
        relative_time_seconds=0.0,
    )
    match = BoundaryMatch(
        track=track,
        acoustic=acoustic,
        delta_seconds=0.0,
    )
    relation = BoundaryRelationResult(
        relation=BoundaryRelation.AGREEMENT,
        semantic_time_seconds=track.start_time_seconds,
        acoustic_time_seconds=track.start_time_seconds,
        signed_delta_seconds=0.0,
    )
    temporal = TemporalSplitDecision(
        kind=TemporalSplitKind.HARD_CUT,
        incoming_start_seconds=track.start_time_seconds,
        outgoing_end_seconds=track.start_time_seconds,
    )
    split = SplitDecision(
        kind=SplitKind.HARD_CUT,
        incoming_start=track.start_offset,
        outgoing_end=track.start_offset,
    )
    return BoundaryResolution(
        track=track,
        match=match,
        relation=relation,
        temporal=temporal,
        split=split,
    )


def _ingest_event(title: str, offset: int, time: float) -> RippingIngestResult:
    return RippingIngestResult(
        audio=b"",
        metadata_events=(),
        timed_metadata_events=(
            TimedMetadataEvent(
                title=title,
                audio_offset=offset,
                audio_time_seconds=time,
            ),
        ),
    )


def test_session_sets_first_confirmed_track_without_transition() -> None:
    first = _track("Artist - First", 1000, 10.0)
    session = RippingSession(
        ingestor=_Ingestor([_ingest_event(first.title, 1000, 10.0)]),
        metadata_tracker=_MetadataTracker([((), (first,))]),
        orchestrator=_Orchestrator([]),
    )

    result = session.feed(b"chunk")

    assert result.confirmed_tracks == (first,)
    assert result.transitions == ()
    assert session.current_track == first


def test_session_auto_confirms_current_track_as_audio_advances() -> None:
    first = _track("Artist - First", 1000, 10.0)
    session = RippingSession(
        ingestor=_Ingestor([_ingest_event(first.title, 1000, 10.0)]),
        metadata_tracker=_MetadataTracker(
            [((), ())],
            confirm_tracks=(first,),
        ),
        orchestrator=_Orchestrator([]),
    )

    result = session.feed(b"chunk")

    assert result.confirmed_tracks == (first,)
    assert result.transitions == ()
    assert session.current_track == first


def test_session_returns_transition_created_by_automatic_confirmation() -> None:
    first = _track("Artist - First", 1000, 10.0)
    second = _track("Artist - Second", 2000, 20.0)
    boundary = _boundary(second)

    tracker = _MetadataTracker(
        [
            ((), (first,)),
            ((), ()),
        ],
        confirm_results=[
            (),
            (second,),
        ],
    )
    session = RippingSession(
        ingestor=_Ingestor(
            [
                _ingest_event(first.title, 1000, 10.0),
                _ingest_event(second.title, 2000, 20.0),
            ]
        ),
        metadata_tracker=tracker,
        orchestrator=_Orchestrator([boundary]),
    )

    first_result = session.feed(b"one")
    second_result = session.feed(b"two")

    assert first_result.transitions == ()
    assert second_result.confirmed_tracks == (second,)
    assert len(second_result.transitions) == 1
    transition = second_result.transitions[0]
    assert transition.outgoing == first
    assert transition.incoming == second
    assert transition.boundary == boundary
    assert session.current_track == second


def test_session_emits_transition_after_resolved_second_track() -> None:
    first = _track("Artist - First", 1000, 10.0)
    second = _track("Artist - Second", 2000, 20.0)
    boundary = _boundary(second)

    session = RippingSession(
        ingestor=_Ingestor(
            [
                _ingest_event(first.title, 1000, 10.0),
                _ingest_event(second.title, 2000, 20.0),
            ]
        ),
        metadata_tracker=_MetadataTracker(
            [
                ((), (first,)),
                ((), (second,)),
            ]
        ),
        orchestrator=_Orchestrator([boundary]),
    )

    first_result = session.feed(b"one")
    second_result = session.feed(b"two")

    assert first_result.transitions == ()
    assert len(second_result.transitions) == 1
    transition = second_result.transitions[0]
    assert transition.outgoing == first
    assert transition.incoming == second
    assert transition.boundary == boundary
    assert session.current_track == second


def test_session_keeps_current_track_when_boundary_is_unresolved() -> None:
    first = _track("Artist - First", 1000, 10.0)
    second = _track("Artist - Second", 2000, 20.0)

    session = RippingSession(
        ingestor=_Ingestor(
            [
                _ingest_event(first.title, 1000, 10.0),
                _ingest_event(second.title, 2000, 20.0),
            ]
        ),
        metadata_tracker=_MetadataTracker(
            [
                ((), (first,)),
                ((), (second,)),
            ]
        ),
        orchestrator=_Orchestrator([None]),
    )

    session.feed(b"one")
    result = session.feed(b"two")

    assert result.transitions == ()
    assert session.current_track == first


def test_session_exposes_semantic_decisions() -> None:
    first = _track("Artist - First", 1000, 10.0)
    decision = MetadataSemanticDecision(
        title=first.title,
        kind=SplitKind.HARD_CUT,
        start_offset=first.start_offset,
        start_time_seconds=first.start_time_seconds,
        lifetime_seconds=9.0,
    )

    session = RippingSession(
        ingestor=_Ingestor([_ingest_event(first.title, 1000, 10.0)]),
        metadata_tracker=_MetadataTracker([((decision,), (first,))]),
        orchestrator=_Orchestrator([]),
    )

    result = session.feed(b"chunk")

    assert result.semantic_decisions == (decision,)


def test_session_converts_authorized_transient_bridge_to_exclusion() -> None:
    first = _track("Artist - First", 1000, 10.0)
    second = _track("Artist - Second", 3000, 22.0)
    transient = MetadataSemanticDecision(
        title="Short break",
        kind=SplitKind.NO_BOUNDARY,
        start_offset=2000,
        start_time_seconds=20.0,
        lifetime_seconds=2.0,
    )
    aligned = SplitDecision(
        kind=SplitKind.EXCLUSION,
        outgoing_end=2000,
        incoming_start=3000,
    )

    orchestrator = _Orchestrator([])
    aligner = _SplitAligner(aligned)
    session = RippingSession(
        ingestor=_Ingestor(
            [
                _ingest_event(first.title, 1000, 10.0),
                _ingest_event("Short break", 2000, 20.0),
                _ingest_event(second.title, 3000, 22.0),
            ]
        ),
        metadata_tracker=_MetadataTracker(
            [
                ((), (first,)),
                ((transient,), ()),
                ((), (second,)),
            ]
        ),
        orchestrator=orchestrator,
        transient_exclusion_policy=lambda decision: decision.title == "Short break",
        split_aligner=aligner,
    )

    session.feed(b"one")
    session.feed(b"two")
    result = session.feed(b"three")

    assert len(result.transitions) == 1
    transition = result.transitions[0]
    assert transition.outgoing == first
    assert transition.incoming == second
    assert transition.boundary.match is None
    assert transition.boundary.relation is None
    assert transition.boundary.temporal.kind is TemporalSplitKind.EXCLUSION
    assert transition.boundary.temporal.outgoing_end_seconds == 20.0
    assert transition.boundary.temporal.incoming_start_seconds == 22.0
    assert transition.boundary.split == aligned
    assert len(aligner.calls) == 1
    assert orchestrator.calls == []


def test_session_ignores_transient_bridge_without_exclusion_policy() -> None:
    first = _track("Artist - First", 1000, 10.0)
    second = _track("Artist - Second", 3000, 22.0)
    transient = MetadataSemanticDecision(
        title="Short break",
        kind=SplitKind.NO_BOUNDARY,
        start_offset=2000,
        start_time_seconds=20.0,
        lifetime_seconds=2.0,
    )
    regular = _boundary(second)
    orchestrator = _Orchestrator([regular])

    session = RippingSession(
        ingestor=_Ingestor(
            [
                _ingest_event(first.title, 1000, 10.0),
                _ingest_event("Short break", 2000, 20.0),
                _ingest_event(second.title, 3000, 22.0),
            ]
        ),
        metadata_tracker=_MetadataTracker(
            [
                ((), (first,)),
                ((transient,), ()),
                ((), (second,)),
            ]
        ),
        orchestrator=orchestrator,
    )

    session.feed(b"one")
    session.feed(b"two")
    result = session.feed(b"three")

    assert len(result.transitions) == 1
    assert result.transitions[0].boundary == regular
    assert len(orchestrator.calls) == 1


def test_session_defers_acoustic_boundary_until_settle_window_is_complete() -> None:
    first = _track("Artist - First", 1000, 10.0)
    second = _track("Artist - Second", 2000, 20.0)
    boundary = _boundary(second)

    ingestor = _Ingestor(
        [
            _ingest_event(first.title, 1000, 10.0),
            _ingest_event(second.title, 2000, 20.0),
            _ingest_event(second.title, 3000, 43.9),
            _ingest_event(second.title, 3100, 44.0),
        ]
    )
    orchestrator = _Orchestrator([boundary])

    session = RippingSession(
        ingestor=ingestor,
        metadata_tracker=_MetadataTracker(
            [
                ((), (first,)),
                ((), (second,)),
                ((), ()),
                ((), ()),
            ]
        ),
        orchestrator=orchestrator,
        acoustic_settle_seconds=24.0,
    )

    first_result = session.feed(b"one")
    assert first_result.transitions == ()
    assert session.current_track == first

    # second becomes semantically durable, but acoustic evidence is not mature.
    ingestor.timeline.frames = (
        _Frame(
            offset=3000,
            length=100,
            time_seconds=29.0,
            samples=44100,
            sample_rate=44100,
        ),
    )
    second_result = session.feed(b"two")

    assert second_result.confirmed_tracks == (second,)
    assert second_result.transitions == ()
    assert orchestrator.calls == []
    assert session.current_track == first

    # 23.9 s of post-anchor audio: still not mature.
    ingestor.timeline.frames = (
        _Frame(
            offset=4390,
            length=100,
            time_seconds=42.9,
            samples=44100,
            sample_rate=44100,
        ),
    )
    almost_result = session.feed(b"almost")

    assert almost_result.transitions == ()
    assert orchestrator.calls == []
    assert session.current_track == first

    # Exactly 24.0 s after the semantic anchor: resolve exactly once.
    ingestor.timeline.frames = (
        _Frame(
            offset=4400,
            length=100,
            time_seconds=43.0,
            samples=44100,
            sample_rate=44100,
        ),
    )
    ready_result = session.feed(b"ready")

    assert len(ready_result.transitions) == 1
    transition = ready_result.transitions[0]
    assert transition.outgoing == first
    assert transition.incoming == second
    assert transition.boundary == boundary

    assert len(orchestrator.calls) == 1
    assert session.current_track == second


def test_short_confirmed_track_is_not_overwritten_during_acoustic_settle() -> None:
    """A 15-second title must be emitted before its successor despite a 24s settle."""
    first = _track("Artist - A", 1000, 10.0)
    short = _track("Artist - Promo", 2000, 20.0)
    third = _track("Artist - C", 3000, 35.0)
    fourth = _track("Artist - D", 4000, 65.0)
    orchestrator = _Orchestrator([_boundary(short), _boundary(third), _boundary(fourth)])
    ingestor = _Ingestor(
        [
            _ingest_event(t.title, t.start_offset, t.start_time_seconds)
            for t in (first, short, third, fourth)
        ]
    )
    session = RippingSession(
        ingestor=ingestor,
        metadata_tracker=_MetadataTracker(
            [((), (track,)) for track in (first, short, third, fourth)]
        ),
        orchestrator=orchestrator,
        acoustic_settle_seconds=24.0,
    )

    assert session.feed(b"a").transitions == ()
    ingestor.timeline.frames = (_Frame(2500, 100, 24.0, 44100, 44100),)
    assert session.feed(b"promo").transitions == ()
    ingestor.timeline.frames = (_Frame(3500, 100, 39.0, 44100, 44100),)
    promoted = session.feed(b"c")
    assert [(item.outgoing, item.incoming) for item in promoted.transitions] == [
        (first, short),
    ]
    assert session.current_track == short
    ingestor.timeline.frames = (_Frame(6500, 100, 69.0, 44100, 44100),)
    completed = session.feed(b"d")
    assert [(item.outgoing, item.incoming) for item in completed.transitions] == [
        (short, third),
    ]
    assert session.current_track == third
    assert [call["track"] for call in orchestrator.calls] == [short, third]


def test_unresolved_queued_title_is_not_discarded() -> None:
    first = _track("Artist - A", 1000, 10.0)
    short = _track("Artist - Promo", 2000, 20.0)
    third = _track("Artist - C", 3000, 35.0)
    orchestrator = _Orchestrator([None, _boundary(short), _boundary(third)])
    ingestor = _Ingestor(
        [
            _ingest_event(t.title, t.start_offset, t.start_time_seconds)
            for t in (first, short, third)
        ]
        + [_ingest_event(third.title, 4000, 65.0)]
    )
    session = RippingSession(
        ingestor=ingestor,
        metadata_tracker=_MetadataTracker(
            [((), (track,)) for track in (first, short, third)] + [((), ())]
        ),
        orchestrator=orchestrator,
        acoustic_settle_seconds=24.0,
    )
    assert session.feed(b"a").transitions == ()
    assert session.feed(b"b").transitions == ()
    assert session.feed(b"c").transitions == ()
    ingestor.timeline.frames = (_Frame(6500, 100, 69.0, 44100, 44100),)
    completed = session.feed(b"later")
    assert [(item.outgoing, item.incoming) for item in completed.transitions] == [
        (first, short),
        (short, third),
    ]


@pytest.mark.parametrize(
    "origin", [None, "router:fade", "router:interstitial", "pcm_silence_verifier"]
)
def test_exclusion_gate_preserves_residual_aligned_exclusion(monkeypatch, origin) -> None:
    monkeypatch.setenv("BRYNSE_EXCLUSION_GATE", "pad")
    first = _track("Artist - First", 1000, 10.0)
    second = _track("Artist - Second", 3000, 22.0)
    boundary = replace(
        _boundary(second),
        temporal=TemporalSplitDecision(
            kind=TemporalSplitKind.EXCLUSION,
            outgoing_end_seconds=20.0,
            incoming_start_seconds=22.0,
        ),
        split=SplitDecision(kind=SplitKind.EXCLUSION, outgoing_end=2000, incoming_start=3000),
        decision_origin=origin,
    )
    session = RippingSession(
        ingestor=_Ingestor(
            [_ingest_event(first.title, 1000, 10.0), _ingest_event(second.title, 3000, 22.0)]
        ),
        metadata_tracker=_MetadataTracker([((), (first,)), ((), (second,))]),
        orchestrator=_Orchestrator([boundary]),
    )
    session.feed(b"one")
    logical = session.feed(b"two").transitions[0]
    assert logical.boundary is boundary
    transition = _prepare_uncertain_publication(logical, enabled=True)
    assert transition.boundary.decision_origin == "uncertain_membership_pad"
    assert transition.boundary.split == SplitDecision(
        kind=SplitKind.CROSSFADE, incoming_start=2000, outgoing_end=3000
    )
    assert transition.boundary.temporal == TemporalSplitDecision(
        kind=TemporalSplitKind.CROSSFADE, incoming_start_seconds=20.0, outgoing_end_seconds=22.0
    )
    assert boundary.split.kind is SplitKind.EXCLUSION


def test_exclusion_gate_preserves_semantic_bridge(monkeypatch) -> None:
    monkeypatch.setenv("BRYNSE_EXCLUSION_GATE", "pad")
    first = _track("Artist - First", 1000, 10.0)
    second = _track("Artist - Second", 3000, 22.0)
    transient = MetadataSemanticDecision(
        title="Short break",
        kind=SplitKind.NO_BOUNDARY,
        start_offset=2000,
        start_time_seconds=20.0,
        lifetime_seconds=2.0,
    )
    session = RippingSession(
        ingestor=_Ingestor(
            [
                _ingest_event(first.title, 1000, 10.0),
                _ingest_event("Short break", 2000, 20.0),
                _ingest_event(second.title, 3000, 22.0),
            ]
        ),
        metadata_tracker=_MetadataTracker([((), (first,)), ((transient,), ()), ((), (second,))]),
        orchestrator=_Orchestrator([]),
        transient_exclusion_policy=lambda _: True,
        split_aligner=_SplitAligner(
            SplitDecision(kind=SplitKind.EXCLUSION, outgoing_end=2000, incoming_start=3000)
        ),
    )
    session.feed(b"one")
    session.feed(b"two")
    logical = session.feed(b"three").transitions[0]
    assert logical.boundary.split.kind is SplitKind.EXCLUSION
    boundary = _prepare_uncertain_publication(logical, enabled=True).boundary
    assert boundary.split == SplitDecision(
        kind=SplitKind.CROSSFADE, incoming_start=2000, outgoing_end=3000
    )
    assert boundary.decision_origin == "uncertain_membership_pad"


@pytest.mark.parametrize("kind", [SplitKind.HARD_CUT, SplitKind.CROSSFADE])
def test_exclusion_gate_leaves_other_decisions_unchanged(monkeypatch, kind) -> None:
    monkeypatch.setenv("BRYNSE_EXCLUSION_GATE", "pad")
    track = _track("Artist - Second", 3000, 22.0)
    boundary = _boundary(track)
    if kind is SplitKind.CROSSFADE:
        boundary = replace(
            boundary,
            temporal=TemporalSplitDecision(
                kind=TemporalSplitKind.CROSSFADE,
                incoming_start_seconds=20.0,
                outgoing_end_seconds=22.0,
            ),
            split=SplitDecision(kind=kind, incoming_start=2000, outgoing_end=3000),
            decision_origin="router:fade",
        )
    else:
        boundary = replace(boundary, decision_origin="experimental_membership_cut")
    transition = TrackTransition(outgoing=track, incoming=track, boundary=boundary)
    assert _prepare_uncertain_publication(transition, enabled=True) is transition


def test_exclusion_gate_is_opt_in(monkeypatch) -> None:
    monkeypatch.delenv("BRYNSE_EXCLUSION_GATE", raising=False)
    track = _track("Artist - Second", 3000, 22.0)
    boundary = replace(
        _boundary(track),
        temporal=TemporalSplitDecision(
            kind=TemporalSplitKind.EXCLUSION, outgoing_end_seconds=20.0, incoming_start_seconds=22.0
        ),
        split=SplitDecision(kind=SplitKind.EXCLUSION, outgoing_end=2000, incoming_start=3000),
    )
    transition = TrackTransition(outgoing=track, incoming=track, boundary=boundary)
    assert _prepare_uncertain_publication(transition, enabled=False) is transition
