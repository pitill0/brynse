"""Stateful ripping session orchestration."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from brynse.integrations.radio.membership_context import LiveMembershipContextObserver
from brynse.integrations.radio.metadata import MetadataSemanticTracker
from brynse.integrations.radio.models import (
    MetadataSemanticDecision,
    RippingIngestResult,
    TrackCandidate,
)
from brynse.integrations.radio.orchestrator import (
    BoundaryResolution,
    BoundaryResolver,
    RippingOrchestrator,
)
from brynse.integrations.radio.ripping import RippingStreamIngestor
from brynse.matching import SplitAlignmentError, TemporalSplitAligner
from brynse.models import (
    Segment,
    SplitKind,
    TemporalSplitDecision,
    TemporalSplitKind,
)
from brynse.orchestrator import CandidateResolution
from brynse.ownership import OwnershipResolver


@dataclass(frozen=True)
class SegmentTransition:
    """A resolved transition between two source-agnostic logical segments."""

    outgoing: Segment
    incoming: Segment
    boundary: CandidateResolution | BoundaryResolution


@dataclass(frozen=True)
class TrackTransition:
    """A resolved transition from the current track to an incoming track."""

    outgoing: TrackCandidate
    incoming: TrackCandidate
    boundary: BoundaryResolution

    def as_segment_transition(self) -> SegmentTransition:
        """Project this radio-specific transition onto the generic segment contract."""
        return SegmentTransition(
            outgoing=self.outgoing.as_segment(),
            incoming=self.incoming.as_segment(),
            boundary=self.boundary,
        )


@dataclass(frozen=True)
class SessionFeedResult:
    """Observable result of feeding one encoded stream chunk."""

    ingest: RippingIngestResult
    semantic_decisions: tuple[MetadataSemanticDecision, ...]
    confirmed_tracks: tuple[TrackCandidate, ...]
    transitions: tuple[TrackTransition, ...]


class RippingSession:
    """Maintain semantic track state while resolving confirmed boundaries."""

    def __init__(
        self,
        *,
        ingestor: RippingStreamIngestor,
        metadata_tracker: MetadataSemanticTracker | None = None,
        orchestrator: BoundaryResolver | None = None,
        transient_exclusion_policy: Callable[[MetadataSemanticDecision], bool] | None = None,
        split_aligner: TemporalSplitAligner | None = None,
        acoustic_settle_seconds: float = 0.0,
        membership_observer: LiveMembershipContextObserver | None = None,
        station_pair_publication: bool = False,
        station_pair_hold_seconds: float = 0.0,
        ownership_resolver: OwnershipResolver | None = None,
    ) -> None:
        self._ingestor = ingestor
        self._metadata_tracker = metadata_tracker or MetadataSemanticTracker()
        self._orchestrator = orchestrator or RippingOrchestrator()
        self._ownership_resolver = ownership_resolver
        if ownership_resolver is not None and (
            membership_observer is not None or station_pair_publication
        ):
            raise ValueError("ownership trial and station authority cannot be combined")
        self._transient_exclusion_policy = (
            transient_exclusion_policy if ownership_resolver is None else None
        )
        if acoustic_settle_seconds < 0:
            raise ValueError("acoustic_settle_seconds must be non-negative")

        self._split_aligner = split_aligner or TemporalSplitAligner()
        self._acoustic_settle_seconds = acoustic_settle_seconds
        self._membership_observer = membership_observer
        self._station_pair_publication = station_pair_publication
        self._station_pair_hold_seconds = station_pair_hold_seconds
        self._current_track: TrackCandidate | None = None
        self._pending_tracks: deque[TrackCandidate] = deque()
        self._pending_exclusion: MetadataSemanticDecision | None = None

    @property
    def current_track(self) -> TrackCandidate | None:
        return self._current_track

    def _stream_end_time_seconds(self) -> float | None:
        frames = self._ingestor.timeline.frames
        if not frames:
            return None

        frame = frames[-1]
        return frame.time_seconds + frame.samples / frame.sample_rate

    def _pending_track_is_ready(
        self,
        track: TrackCandidate,
    ) -> bool:
        if self._acoustic_settle_seconds <= 0:
            return True

        stream_end = self._stream_end_time_seconds()
        if stream_end is None:
            return False

        return stream_end >= (track.start_time_seconds + self._acoustic_settle_seconds)

    def _resolve_track_boundary(
        self,
        track: TrackCandidate,
    ) -> TrackTransition | None:
        previous = self._current_track
        if previous is None:
            self._current_track = track
            return None

        boundary = self._orchestrator.resolve_boundary(
            track=track,
            timeline=self._ingestor.timeline,
            ring_buffer=self._ingestor.ring_buffer,
        )
        if self._ownership_resolver is not None:
            # Preserve the recovered resolver's policy: a shared cut, never an
            # exclusion. The existing runner remains responsible for stale cuts,
            # encoded publication and F2 provenance.
            following = (
                self._pending_tracks[1].start_time_seconds
                if len(self._pending_tracks) > 1
                else None
            )
            evidence = self._ownership_resolver.resolve(
                previous=previous.start_time_seconds,
                reference=track.start_time_seconds,
                following=following,
                hypothesis=boundary.temporal if boundary is not None else None,
                timeline=self._ingestor.timeline,
                ring_buffer=self._ingestor.ring_buffer,
            )
            temporal = TemporalSplitDecision(
                kind=TemporalSplitKind.HARD_CUT,
                outgoing_end_seconds=evidence.cut,
                incoming_start_seconds=evidence.cut,
            )
            try:
                split = self._split_aligner.align(
                    decision=temporal, timeline=self._ingestor.timeline
                )
            except SplitAlignmentError:
                logging.getLogger(__name__).warning("OWNERSHIP_ALIGNMENT_DEFERRED")
                return None
            boundary = BoundaryResolution(
                track=track,
                match=boundary.match if boundary is not None else None,
                relation=boundary.relation if boundary is not None else None,
                temporal=temporal,
                split=split,
                decision_origin="ownership:abstain" if evidence.abstention else "ownership:cut",
            )
            logging.getLogger(__name__).info(
                "OWNERSHIP reference=%s cut=%s uncertainty=%s/%s abstain=%s",
                track.start_time_seconds,
                evidence.cut,
                evidence.uncertainty_start,
                evidence.uncertainty_end,
                evidence.abstention,
            )
        if boundary is None:
            return None

        if self._membership_observer is not None:
            try:
                references = [
                    pending.start_time_seconds
                    for pending in self._pending_tracks
                    if pending.start_time_seconds > track.start_time_seconds
                ]

                latest = self._metadata_tracker.current_reference_seconds

                if latest is not None and latest > track.start_time_seconds:
                    references.append(latest)

                boundary = self._membership_observer.observe(
                    previous=previous,
                    incoming=track,
                    following=min(references) if references else None,
                    boundary=boundary,
                    timeline=self._ingestor.timeline,
                    ring_buffer=self._ingestor.ring_buffer,
                )
            except Exception:
                logging.getLogger(__name__).exception("LIVE_MEMBERSHIP_CALLBACK_ERROR")

        self._current_track = track

        return TrackTransition(
            outgoing=previous,
            incoming=track,
            boundary=boundary,
        )

    def _try_station_pair(self) -> TrackTransition | None:
        previous = self._current_track
        observer = self._membership_observer
        if previous is None or observer is None or self._pending_exclusion is not None:
            return None
        station_item, incoming = self._pending_tracks[0], self._pending_tracks[1]
        try:
            boundary = observer.resolve_station_pair(
                previous=previous,
                station_item=station_item,
                incoming=incoming,
                timeline=self._ingestor.timeline,
                ring_buffer=self._ingestor.ring_buffer,
            )
        except Exception:
            logging.getLogger(__name__).exception("STATION_PAIR_CALLBACK_ERROR")
            return None
        if boundary is None:
            return None
        self._pending_tracks.popleft()
        self._pending_tracks.popleft()
        self._current_track = incoming
        return TrackTransition(outgoing=previous, incoming=incoming, boundary=boundary)

    def _resolve_ready_pending_tracks(self) -> tuple[TrackTransition, ...]:
        """Resolve queued titles in order; a following title closes a short one."""
        transitions: list[TrackTransition] = []
        while self._pending_tracks:
            track = self._pending_tracks[0]
            if self._station_pair_publication and self._station_pair_hold_seconds > 0:
                stream_end = self._stream_end_time_seconds()
                if stream_end is None:
                    break
                # Wait in audio time, not wall time. A second title needs the
                # full right-hand acoustic window before a definitive attempt.
                delay = self._station_pair_hold_seconds
                if len(self._pending_tracks) >= 2:
                    delay = max(delay, 42.0)
                if stream_end < track.start_time_seconds + delay:
                    break
            if self._station_pair_publication and len(self._pending_tracks) >= 2:
                if not self._pending_track_is_ready(track):
                    break
                paired = self._try_station_pair()
                if paired is not None:
                    transitions.append(paired)
                    continue
            if len(self._pending_tracks) == 1 and not self._pending_track_is_ready(track):
                break
            transition = self._resolve_track_boundary(track)
            if transition is None:
                # An unresolved boundary must remain available for another attempt.
                break
            self._pending_tracks.popleft()
            transitions.append(transition)
        return tuple(transitions)

    def _handle_confirmed_track(
        self,
        track: TrackCandidate,
    ) -> tuple[TrackTransition, ...]:
        previous = self._current_track
        if previous is None:
            self._current_track = track
            return ()

        boundary = self._resolve_pending_exclusion(track)
        if boundary is not None:
            self._current_track = track
            return (
                TrackTransition(
                    outgoing=previous,
                    incoming=track,
                    boundary=boundary,
                ),
            )

        self._pending_tracks.append(track)
        return self._resolve_ready_pending_tracks()

    def _resolve_pending_exclusion(
        self,
        track: TrackCandidate,
    ) -> BoundaryResolution | None:
        pending = self._pending_exclusion
        if pending is None:
            return None

        self._pending_exclusion = None

        exclusion_end = pending.start_time_seconds + pending.lifetime_seconds
        if abs(exclusion_end - track.start_time_seconds) > 1e-6:
            return None

        temporal = TemporalSplitDecision(
            kind=TemporalSplitKind.EXCLUSION,
            outgoing_end_seconds=pending.start_time_seconds,
            incoming_start_seconds=track.start_time_seconds,
        )
        split = self._split_aligner.align(
            decision=temporal,
            timeline=self._ingestor.timeline,
        )

        return BoundaryResolution(
            track=track,
            match=None,
            relation=None,
            temporal=temporal,
            split=split,
        )

    def _remember_exclusion_candidates(
        self,
        decisions: tuple[MetadataSemanticDecision, ...],
    ) -> None:
        policy = self._transient_exclusion_policy
        if policy is None:
            return

        for decision in decisions:
            if decision.kind is SplitKind.NO_BOUNDARY and policy(decision):
                self._pending_exclusion = decision

    def _confirm_current_tracks(
        self,
    ) -> tuple[tuple[TrackCandidate, ...], tuple[TrackTransition, ...]]:
        timeline = self._ingestor.timeline
        frames = timeline.frames
        if not frames:
            return (), ()

        frame = frames[-1]
        tracks = self._metadata_tracker.confirm_current(
            audio_offset=frame.offset + frame.length,
            audio_time_seconds=(frame.time_seconds + frame.samples / frame.sample_rate),
        )

        transitions: list[TrackTransition] = []
        for track in tracks:
            transitions.extend(self._handle_confirmed_track(track))

        return tracks, tuple(transitions)

    def feed(self, chunk: bytes) -> SessionFeedResult:
        ingest = self._ingestor.feed(chunk)

        semantic_decisions: list[MetadataSemanticDecision] = []
        confirmed_tracks: list[TrackCandidate] = []
        transitions: list[TrackTransition] = []

        for event in ingest.timed_metadata_events:
            decisions, tracks = self._metadata_tracker.feed(event)
            semantic_decisions.extend(decisions)
            confirmed_tracks.extend(tracks)
            self._remember_exclusion_candidates(decisions)

            for track in tracks:
                transitions.extend(self._handle_confirmed_track(track))

        durable_tracks, durable_transitions = self._confirm_current_tracks()
        confirmed_tracks.extend(durable_tracks)
        transitions.extend(durable_transitions)

        if not confirmed_tracks:
            transitions.extend(self._resolve_ready_pending_tracks())

        return SessionFeedResult(
            ingest=ingest,
            semantic_decisions=tuple(semantic_decisions),
            confirmed_tracks=tuple(confirmed_tracks),
            transitions=tuple(transitions),
        )

    def confirm_current(self) -> tuple[TrackCandidate, ...]:
        tracks, _transitions = self._confirm_current_tracks()
        return tracks
