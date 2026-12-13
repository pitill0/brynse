"""Reusable high-level stream ripping runner."""

from __future__ import annotations

import http.client
import logging
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO, Literal

from brynse.acoustic import AcousticWindowExtractor, FfmpegAcousticDecoder
from brynse.autonomous_promotion import AutonomousBoundaryPromoter
from brynse.experimental_profile import (
    ExperimentalProfile,
    experimental_settings,
    use_experimental_profile,
)
from brynse.incoming_refinement import (
    IncomingObservationCallback,
    build_incoming_boundary_pipeline,
)
from brynse.integrations.radio.autonomous import AutonomousSegmentState
from brynse.integrations.radio.capture import RadioSessionCapture
from brynse.integrations.radio.codec_probe import probe_stream_codec
from brynse.integrations.radio.membership_context import LiveMembershipContextObserver
from brynse.integrations.radio.metadata import MetadataSemanticTracker
from brynse.integrations.radio.metadata_order import (
    MetadataOrder,
    resolve_metadata_order,
)
from brynse.integrations.radio.models import TimedMetadataEvent
from brynse.integrations.radio.orchestrator import (
    BoundaryResolver,
    CandidateBoundaryResolver,
)
from brynse.integrations.radio.ripping import RippingStreamIngestor
from brynse.integrations.radio.session import RippingSession, TrackTransition
from brynse.integrations.radio.session_output import (
    PublicationReceipt,
    SessionOutputWriter,
    WrittenSegment,
    WrittenTrack,
    WrittenUnownedRegion,
)
from brynse.integrations.radio.station_shadow import StationShadow
from brynse.integrations.radio.transient import ConservativeTransientExclusionPolicy
from brynse.live_shadow import LiveShadowBoundaryObserver
from brynse.models import (
    Segment,
    SplitDecision,
    SplitKind,
    TemporalSplitDecision,
    TemporalSplitKind,
)
from brynse.orchestrator import (
    MultiSignalAcousticCandidateResolver,
    TransitionRoutingObservation,
)
from brynse.ownership import OwnershipResolver
from brynse.recurrence_authority import RECURRENCE_INSERT_ORIGIN, recurrence_authority_enabled
from brynse.shadow import ShadowBoundaryAnalysis
from brynse.source import BinaryIOStreamSource, StreamSource
from brynse.streaming_spool import StreamingSpool, create_safe_streaming_spool
from brynse.uncertain_padding import PADDING_ORIGIN

_LOG = logging.getLogger(__name__)

_CHUNK_SIZE = 64 * 1024
_DEFAULT_RING_MAX_BYTES = 16 * 1024 * 1024
_CONTENT_TYPE_CODECS = {
    "audio/aac": "aac",
    "audio/aacp": "aac",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
}

_MULTISIGNAL_ACOUSTIC_RADIUS_SECONDS = 24.0
_AUTONOMOUS_MIN_OPEN_SECONDS = 8.0


def _finalize_terminal_publication(
    *,
    output_writer: SessionOutputWriter,
    spool: StreamingSpool,
    directory: Path,
    session_id: str,
    source_id: str,
    verify_output_identity: Callable[[], None],
) -> Path:
    """Verify complete source coverage and durably publish terminal provenance.

    Missing or invalid coverage is a hard failure. The caller retains the spool
    when this operation fails.
    """
    from brynse.publication_provenance import publish_terminal_provenance

    verify_output_identity()
    output_writer.publish_terminal_tail(
        directory=directory,
        session_id=session_id,
        spool_start=spool.start_offset,
        spool_end=spool.end_offset,
    )
    output_writer.finalize_coverage(
        spool_start=spool.start_offset,
        spool_end=spool.end_offset,
    )
    coverage = output_writer.publication_coverage
    if coverage is None:
        raise RippingRunError("missing terminal publication coverage")

    verify_output_identity()
    return publish_terminal_provenance(
        ledger=coverage,
        directory=directory,
        session_id=session_id,
        source_id=source_id,
        spool_start=spool.start_offset,
        spool_end=spool.end_offset,
        spool_paths=spool.recovery_paths,
    )


class RippingRunError(RuntimeError):
    """Raised when a ripping run cannot be started or configured."""


@dataclass(frozen=True)
class RippingRunConfig:
    """Configuration for one ripping run."""

    url: str
    output_directory: Path
    codec: str = "auto"
    ffmpeg_binary: str = "ffmpeg"
    metadata_threshold_seconds: float = 8.0
    transient_exclusion: bool = True
    ring_max_bytes: int = _DEFAULT_RING_MAX_BYTES
    autonomous_boundaries: bool = False
    session_capture_directory: Path | None = None
    metadata_order: MetadataOrder = "auto"
    ownership: Literal["legacy", "membership"] = "legacy"
    experimental_profile: ExperimentalProfile | None = None

    @property
    def effective_ownership(self) -> Literal["legacy", "membership"]:
        if self.experimental_profile is not None:
            return self.experimental_profile.ownership
        return self.ownership


@dataclass(frozen=True)
class RippingRunResult:
    """Final observable state of one completed or stopped ripping run."""

    codec: str
    metaint: int
    stopped: bool
    incomplete_track_title: str | None


StreamOpener = Callable[[str], StreamSource]
MetadataCallback = Callable[[TimedMetadataEvent], None]
TrackCallback = Callable[[WrittenTrack], None]
UnownedCallback = Callable[[WrittenUnownedRegion], None]
SegmentCallback = Callable[[WrittenSegment], None]
StartedCallback = Callable[[str, int], None]
ShadowCallback = Callable[[ShadowBoundaryAnalysis], None]
RoutingObservationCallback = Callable[[TransitionRoutingObservation], None]
ShadowObserverFactory = Callable[[str], LiveShadowBoundaryObserver]


def _can_write_semantic_transition(
    *,
    output_writer: SessionOutputWriter,
    outgoing_end: int,
    incoming_start: int,
    logical_start_offset: int | None = None,
) -> bool:
    """Require advancement of the logical title, not merely its padded bytes."""
    if logical_start_offset is not None and (
        outgoing_end <= logical_start_offset or incoming_start <= logical_start_offset
    ):
        return False
    return output_writer.can_write_transition(
        outgoing_end=outgoing_end, incoming_start=incoming_start
    )


def _logical_retained_start(transition: TrackTransition) -> int:
    """Mirror the unpadded writer's retained start, including genuine mixtures."""
    boundary = transition.boundary
    split = boundary.split
    offset = (
        split.outgoing_end
        if split.kind is SplitKind.CROSSFADE and boundary.decision_origin != PADDING_ORIGIN
        else split.incoming_start
    )
    if offset is None:
        raise ValueError("accepted logical transition requires an aligned incoming offset")
    return offset


def _prepare_uncertain_publication(
    transition: TrackTransition, *, enabled: bool
) -> TrackTransition:
    """Apply experimental PAD only to an accepted logical exclusion.

    This is a physical publication choice, not a new acoustic hypothesis.
    In particular, stale exclusions must be recovered or rejected before
    this operation so their original decision origin is never lost.
    """
    if not enabled or transition.boundary.split.kind is not SplitKind.EXCLUSION:
        return transition
    boundary = transition.boundary
    if boundary.decision_origin == RECURRENCE_INSERT_ORIGIN and recurrence_authority_enabled():
        return transition
    start = boundary.split.outgoing_end
    end = boundary.split.incoming_start
    if start is None or end is None or start >= end:
        raise ValueError("exclusion gate requires ordered aligned offsets")
    temporal = boundary.temporal
    if temporal.kind is not TemporalSplitKind.EXCLUSION:
        raise ValueError("exclusion gate requires consistent temporal decision")
    padded = replace(
        boundary,
        temporal=TemporalSplitDecision(
            kind=TemporalSplitKind.CROSSFADE,
            incoming_start_seconds=temporal.outgoing_end_seconds,
            outgoing_end_seconds=temporal.incoming_start_seconds,
        ),
        split=SplitDecision(
            kind=SplitKind.CROSSFADE,
            incoming_start=start,
            outgoing_end=end,
        ),
        decision_origin=PADDING_ORIGIN,
    )
    _LOG.info(
        "EXCLUSION_GATE_PAD original_origin=%r start=%d end=%d",
        boundary.decision_origin,
        start,
        end,
    )
    return replace(transition, boundary=padded)


def _recover_stale_semantic_transition(
    transition: TrackTransition,
    *,
    ingestor: RippingStreamIngestor,
    output_writer: SessionOutputWriter,
    logical_start_offset: int | None = None,
) -> TrackTransition | None:
    """Publish a stale acoustic decision at the next valid semantic frame.

    This explicit hard-cut fallback is less precise than a verified acoustic
    boundary, but avoids silently assigning a short outgoing title to its
    successor. The exact byte choice is recorded in the transition receipt.
    """
    frame = ingestor.timeline.frame_at_or_after_audio_offset(transition.incoming.start_offset)
    if frame is None:
        return None

    offset = frame.offset
    if not _can_write_semantic_transition(
        output_writer=output_writer,
        outgoing_end=offset,
        incoming_start=offset,
        logical_start_offset=logical_start_offset,
    ):
        return None

    semantic_time = frame.time_seconds
    boundary = replace(
        transition.boundary,
        temporal=TemporalSplitDecision(
            kind=TemporalSplitKind.HARD_CUT,
            outgoing_end_seconds=semantic_time,
            incoming_start_seconds=semantic_time,
        ),
        split=SplitDecision(
            kind=SplitKind.HARD_CUT,
            outgoing_end=offset,
            incoming_start=offset,
        ),
    )
    return replace(transition, boundary=boundary)


def normalized_content_type(headers: Mapping[str, str]) -> str:
    raw = headers.get("Content-Type", "")
    return raw.split(";", 1)[0].strip().lower()


def resolve_codec(requested: str, headers: Mapping[str, str]) -> str:
    if requested != "auto":
        if requested not in {"mp3", "aac"}:
            raise RippingRunError("codec must be 'auto', 'mp3' or 'aac'")
        return requested

    content_type = normalized_content_type(headers)
    codec = _CONTENT_TYPE_CODECS.get(content_type)
    if codec is None:
        raise RippingRunError(
            "could not detect stream codec from Content-Type "
            f"{content_type or '<missing>'!r}; use codec='mp3' or codec='aac'"
        )
    return codec


def resolve_metaint(headers: Mapping[str, str]) -> int:
    raw = headers.get("icy-metaint")
    if raw is None:
        raise RippingRunError(
            "stream did not return icy-metaint; ICY metadata is required "
            "for the current ripping pipeline"
        )

    try:
        metaint = int(raw)
    except ValueError as exc:
        raise RippingRunError(f"invalid icy-metaint header: {raw!r}") from exc

    if metaint <= 0:
        raise RippingRunError(f"invalid icy-metaint header: {raw!r}")
    return metaint


def open_stream(url: str) -> tuple[BinaryIO, Mapping[str, str]]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise RippingRunError("stream URL must use http or https")
    if not parsed.netloc:
        raise RippingRunError("stream URL must include a host")

    request = urllib.request.Request(
        url,
        headers={
            "Icy-MetaData": "1",
            "User-Agent": "Mozilla/5.0",
        },
    )

    try:
        response = urllib.request.urlopen(request, timeout=20)  # nosec B310
    except (http.client.RemoteDisconnected, urllib.error.URLError, ValueError) as exc:
        raise RippingRunError(f"could not open stream: {exc}") from exc

    return response, response.headers


def open_stream_source(url: str) -> StreamSource:
    """Open a radio stream as a StreamSource."""

    stream, headers = open_stream(url)
    return BinaryIOStreamSource(
        stream,
        metadata=headers,
    )


class RippingRunner:
    """Run the complete ripping pipeline with external stop support."""

    def __init__(
        self,
        config: RippingRunConfig,
        *,
        stream_opener: StreamOpener = open_stream_source,
        shadow_observer_factory: ShadowObserverFactory | None = None,
    ) -> None:
        self._config = config
        self._stream_opener = stream_opener
        self._shadow_observer_factory = (
            shadow_observer_factory
            if shadow_observer_factory is not None
            else lambda ffmpeg_binary: LiveShadowBoundaryObserver(ffmpeg_binary=ffmpeg_binary)
        )
        self._stop_event = threading.Event()
        self._stream: StreamSource | None = None
        self._session: RippingSession | None = None

    @property
    def current_track_title(self) -> str | None:
        session = self._session
        if session is None or session.current_track is None:
            return None
        return session.current_track.title

    def stop(self) -> None:
        """Request stop and close the active stream to unblock reads."""
        self._stop_event.set()
        stream = self._stream
        if stream is not None:
            with suppress(OSError):
                stream.close()

    def _validate_config(self) -> None:
        config = self._config
        try:
            resolve_metadata_order(config.url, config.metadata_order)
        except ValueError as exc:
            raise RippingRunError(str(exc)) from exc
        if (
            config.experimental_profile is not None
            and config.ownership == "membership"
            and config.experimental_profile.ownership != "membership"
        ):
            raise RippingRunError("conflicting ownership profiles")
        if config.ownership not in {"legacy", "membership"}:
            raise RippingRunError("invalid ownership profile")
        if config.effective_ownership == "membership":
            if config.autonomous_boundaries:
                raise RippingRunError(
                    "ownership trial and autonomous boundaries cannot be combined"
                )
            if config.experimental_profile is not None and config.experimental_profile.settings:
                raise RippingRunError("ownership trial cannot combine experimental settings")
        if config.metadata_threshold_seconds <= 0:
            raise RippingRunError("metadata threshold must be greater than zero")
        if not config.ffmpeg_binary.strip():
            raise RippingRunError("ffmpeg binary must not be empty")
        if config.ring_max_bytes <= 0:
            raise RippingRunError("ring_max_bytes must be greater than zero")

    def _build_orchestrator(
        self,
        codec: str,
        *,
        on_incoming_observation: IncomingObservationCallback | None = None,
        on_routing_observation: RoutingObservationCallback | None = None,
    ) -> BoundaryResolver:
        if codec not in {"aac", "mp3"}:
            raise RippingRunError(f"unsupported codec: {codec!r}")

        config = self._config

        return CandidateBoundaryResolver(
            MultiSignalAcousticCandidateResolver(
                window_extractor=AcousticWindowExtractor(
                    search_radius_seconds=_MULTISIGNAL_ACOUSTIC_RADIUS_SECONDS,
                ),
                decoder8=FfmpegAcousticDecoder(
                    ffmpeg_binary=config.ffmpeg_binary,
                    output_sample_rate=8000,
                ),
                decoder16=FfmpegAcousticDecoder(
                    ffmpeg_binary=config.ffmpeg_binary,
                    output_sample_rate=16000,
                ),
                incoming_refiner=build_incoming_boundary_pipeline(
                    ffmpeg_binary=config.ffmpeg_binary,
                    on_observation=on_incoming_observation,
                ),
                on_routing_observation=on_routing_observation,
            )
        )

    def run(
        self,
        *,
        on_started: StartedCallback | None = None,
        on_metadata: MetadataCallback | None = None,
        on_track_written: TrackCallback | None = None,
        on_unowned_written: UnownedCallback | None = None,
        on_segment_written: SegmentCallback | None = None,
        on_shadow_analysis: ShadowCallback | None = None,
        on_incoming_observation: IncomingObservationCallback | None = None,
        on_routing_observation: RoutingObservationCallback | None = None,
    ) -> RippingRunResult:
        """Run until EOF or stop() is requested."""
        config = self._config
        if config.experimental_profile is not None or config.effective_ownership == "membership":
            _LOG.warning(
                "EXPERIMENTAL_PROFILE ownership=%s settings=%s",
                config.effective_ownership,
                ",".join(sorted(config.experimental_profile.settings))
                if config.experimental_profile
                else "none",
            )
        with use_experimental_profile(config.experimental_profile):
            return self._run_with_profile(
                on_started=on_started,
                on_metadata=on_metadata,
                on_track_written=on_track_written,
                on_unowned_written=on_unowned_written,
                on_segment_written=on_segment_written,
                on_shadow_analysis=on_shadow_analysis,
                on_incoming_observation=on_incoming_observation,
                on_routing_observation=on_routing_observation,
            )

    def _run_with_profile(
        self,
        *,
        on_started: StartedCallback | None = None,
        on_metadata: MetadataCallback | None = None,
        on_track_written: TrackCallback | None = None,
        on_unowned_written: UnownedCallback | None = None,
        on_segment_written: SegmentCallback | None = None,
        on_shadow_analysis: ShadowCallback | None = None,
        on_incoming_observation: IncomingObservationCallback | None = None,
        on_routing_observation: RoutingObservationCallback | None = None,
    ) -> RippingRunResult:
        self._validate_config()
        config = self._config
        settings = experimental_settings()
        preserve_uncertain_exclusions = settings.get("BRYNSE_EXCLUSION_GATE") == "pad"
        if preserve_uncertain_exclusions and (
            config.autonomous_boundaries or settings.get("BRYNSE_UNCERTAIN_PAD") == "1"
        ):
            raise RippingRunError(
                "experimental exclusion gate requires semantic-only publication without legacy PAD"
            )
        station_pair_publication = settings.get("BRYNSE_STATION_PAIR_PUBLICATION") == "1"
        if station_pair_publication and (
            config.autonomous_boundaries
            or config.transient_exclusion
            or preserve_uncertain_exclusions
            or settings.get("BRYNSE_UNCERTAIN_PAD") == "1"
            or settings.get("BRYNSE_BOUNDARY_SHADOW") != "1"
            or settings.get("BRYNSE_BOUNDARY_SETTLE") != "42"
            or not settings.get("BRYNSE_STATION_SHADOW_DIR")
        ):
            raise RippingRunError("station pair publication requires isolated semantic mode")
        from brynse._recoverable_publication import (
            _ACTIVE_OUTPUT_IDENTITY,
            OutputDirectoryIdentity,
            mkdir_durably,
            preflight_publication_directory,
            reconcile_recovery_directory,
        )

        try:
            mkdir_durably(config.output_directory)
            output_identity = OutputDirectoryIdentity.capture(config.output_directory)
            check_token = _ACTIVE_OUTPUT_IDENTITY.set(output_identity)
            try:
                preflight_publication_directory(config.output_directory)
                output_identity.verify()
            finally:
                _ACTIVE_OUTPUT_IDENTITY.reset(check_token)
            reconciliation = reconcile_recovery_directory(config.output_directory)
            retained = reconciliation.retained
            if reconciliation.removed:
                _LOG.info(
                    "reconciled %d published recovery artifacts at %s",
                    len(reconciliation.removed),
                    config.output_directory / ".brynse-recovery",
                )
            if retained:
                _LOG.warning(
                    "%d retained recovery artifacts at %s; inspect before deleting: %s",
                    len(retained),
                    config.output_directory / ".brynse-recovery",
                    ", ".join(retained[:10]),
                )
            from brynse.streaming_spool import inspect_retained_spool_chunks

            retained_chunks = inspect_retained_spool_chunks(
                output_identity.resolved / ".brynse-spool"
            )
            if retained_chunks:
                _LOG.warning(
                    "%d retained spool chunks at %s; inspect before deleting: %s",
                    len(retained_chunks),
                    output_identity.resolved / ".brynse-spool",
                    ", ".join(str(p) for p in retained_chunks[:10]),
                )
        except (OSError, ValueError) as exc:
            raise RippingRunError(
                f"output storage incompatible at {config.output_directory}: {exc}; "
                "check filesystem hardlink support, recovery directory ownership "
                "and mode 0700 before recording"
            ) from exc
        self._stop_event.clear()

        source = self._stream_opener(config.url)
        self._stream = source
        identity_token = _ACTIVE_OUTPUT_IDENTITY.set(output_identity)
        spool = None
        session_capture = None
        preserve_spool = False

        try:
            prefetched_chunks: tuple[bytes, ...] = ()
            try:
                codec = resolve_codec(config.codec, source.metadata)
            except RippingRunError as exc:
                if config.codec != "auto" or "could not detect stream codec" not in str(exc):
                    raise

                metaint = resolve_metaint(source.metadata)
                detected_codec, prefetched_chunks = probe_stream_codec(
                    source,
                    metaint=metaint,
                    stop_event=self._stop_event,
                )

                if detected_codec is None:
                    if self._stop_event.is_set():
                        return RippingRunResult(
                            codec="unknown",
                            metaint=metaint,
                            stopped=True,
                            incomplete_track_title=None,
                        )
                    raise RippingRunError(
                        "could not identify MP3 or AAC from a bounded "
                        "sample of the ICY audio stream"
                    ) from exc

                codec = detected_codec
            else:
                metaint = resolve_metaint(source.metadata)

            if self._stop_event.is_set():
                return RippingRunResult(
                    codec=codec,
                    metaint=metaint,
                    stopped=True,
                    incomplete_track_title=None,
                )

            if config.session_capture_directory is not None:
                try:
                    session_capture = RadioSessionCapture(
                        directory=config.session_capture_directory,
                        codec=codec,
                        metaint=metaint,
                        metadata_threshold_seconds=(config.metadata_threshold_seconds),
                        transient_exclusion=config.transient_exclusion,
                        autonomous_boundaries=config.autonomous_boundaries,
                        source_url=config.url,
                        source_metadata=source.metadata,
                    )
                except OSError as exc:
                    raise RippingRunError(
                        "could not create session capture "
                        f"{config.session_capture_directory}: {exc}"
                    ) from exc

            ingestor = RippingStreamIngestor(
                metaint=metaint,
                codec=codec,
                ring_max_bytes=config.ring_max_bytes,
            )
            transient_policy = (
                ConservativeTransientExclusionPolicy() if config.transient_exclusion else None
            )
            membership_enabled = settings.get("BRYNSE_BOUNDARY_SHADOW") == "1"
            membership_authority = (
                membership_enabled
                and settings.get("BRYNSE_BOUNDARY_SETTLE") == "42"
                and settings.get("BRYNSE_BOUNDARY_AUTHORITY") == "1"
                and settings.get("BRYNSE_UNCERTAIN_PAD") != "1"
            )

            station_root = settings.get("BRYNSE_STATION_SHADOW_DIR")
            station_shadow = (
                StationShadow(
                    Path(station_root),
                    "sha256:" + sha256(config.url.encode()).hexdigest(),
                    config.ffmpeg_binary,
                )
                if membership_enabled and station_root
                else None
            )

            membership_settle = (
                42.0
                if membership_enabled and settings.get("BRYNSE_BOUNDARY_SETTLE") == "42"
                else _MULTISIGNAL_ACOUSTIC_RADIUS_SECONDS
            )

            if config.effective_ownership == "membership":
                membership_settle = 42.0
                transient_policy = None

            session = RippingSession(
                ingestor=ingestor,
                metadata_tracker=MetadataSemanticTracker(
                    transient_threshold_seconds=config.metadata_threshold_seconds,
                ),
                orchestrator=self._build_orchestrator(
                    codec,
                    on_incoming_observation=on_incoming_observation,
                    on_routing_observation=on_routing_observation,
                ),
                transient_exclusion_policy=transient_policy,
                acoustic_settle_seconds=membership_settle,
                ownership_resolver=(
                    OwnershipResolver(ffmpeg_binary=config.ffmpeg_binary)
                    if config.effective_ownership == "membership"
                    else None
                ),
                station_pair_publication=station_pair_publication,
                station_pair_hold_seconds=30.0 if station_pair_publication else 0.0,
                membership_observer=(
                    LiveMembershipContextObserver(
                        ffmpeg_binary=config.ffmpeg_binary,
                        authority=membership_authority,
                        station_shadow=station_shadow,
                        hard_cut_authority=membership_authority
                        and settings.get("BRYNSE_HARD_CUT_AUTHORITY") == "1",
                    )
                    if membership_enabled
                    else None
                ),
            )
            self._session = session
            output_identity.verify()
            spool = create_safe_streaming_spool(
                directory=output_identity.resolved / ".brynse-spool",
            )
            # Persist proof of each publication before writer advancement.
            # Never expose potential credentials from the station URL.
            from uuid import uuid4

            from brynse.publication_provenance import publish_provenance

            provenance_session_id = uuid4().hex
            provenance_source_id = "sha256:" + sha256(config.url.encode("utf-8")).hexdigest()

            def persist_publication(receipt: PublicationReceipt) -> None:
                output_identity.verify()
                publish_provenance(
                    receipt=receipt,
                    directory=output_identity.resolved,
                    session_id=provenance_session_id,
                    source_id=provenance_source_id,
                )

            output_writer = SessionOutputWriter(
                ingestor=ingestor,
                directory=output_identity.resolved,
                codec=codec,
                source=spool,
                metadata_order=resolve_metadata_order(config.url, config.metadata_order),
                on_unowned_written=on_unowned_written,
                on_publication_confirmed=persist_publication,
                initial_offset=getattr(spool, "start_offset", 0),
            )
            autonomous_promoter = (
                AutonomousBoundaryPromoter() if config.autonomous_boundaries else None
            )
            autonomous_state = AutonomousSegmentState() if config.autonomous_boundaries else None
            shadow_enabled = on_shadow_analysis is not None or config.autonomous_boundaries
            shadow_observer = (
                self._shadow_observer_factory(config.ffmpeg_binary) if shadow_enabled else None
            )

            if self._stop_event.is_set():
                return RippingRunResult(
                    codec=codec,
                    metaint=metaint,
                    stopped=True,
                    incomplete_track_title=None,
                )

            if on_started is not None:
                on_started(codec, metaint)

            # Track the start of the logical segment independently of retained PAD.
            # Never advance it for a skipped decision or a failed publication.
            logical_start_offset: int | None = None
            pending_chunks = iter(prefetched_chunks)
            while not self._stop_event.is_set():
                output_identity.verify()
                try:
                    chunk = next(pending_chunks, None)
                    if chunk is None:
                        chunk = source.read(_CHUNK_SIZE)
                except Exception:
                    if self._stop_event.is_set():
                        break
                    raise

                if not chunk:
                    break

                if session_capture is not None:
                    try:
                        session_capture.write_stream_chunk(chunk)
                    except OSError as exc:
                        raise RippingRunError(
                            f"could not write session stream capture: {exc}"
                        ) from exc

                result = session.feed(chunk)

                if result.ingest.audio:
                    spool.append(result.ingest.audio)

                for event in result.ingest.timed_metadata_events:
                    if session_capture is not None:
                        try:
                            session_capture.write_metadata_event(event)
                        except OSError as exc:
                            raise RippingRunError(
                                f"could not write session metadata capture: {exc}"
                            ) from exc

                    if on_metadata is not None:
                        on_metadata(event)

                for transition in result.transitions:
                    outgoing_end = transition.boundary.split.outgoing_end
                    incoming_start = transition.boundary.split.incoming_start

                    if (
                        outgoing_end is None
                        or incoming_start is None
                        or not _can_write_semantic_transition(
                            output_writer=output_writer,
                            outgoing_end=outgoing_end,
                            incoming_start=incoming_start,
                            logical_start_offset=logical_start_offset,
                        )
                    ):
                        if (
                            station_pair_publication
                            and transition.boundary.decision_origin == "station-region-pair"
                        ):
                            raise RippingRunError("station pair cannot advance publication safely")
                        recovered = (
                            _recover_stale_semantic_transition(
                                transition,
                                ingestor=ingestor,
                                output_writer=output_writer,
                                logical_start_offset=logical_start_offset,
                            )
                            if isinstance(transition, TrackTransition)
                            else None
                        )
                        if recovered is None:
                            _LOG.warning(
                                "semantic transition not published: outgoing=%r incoming=%r "
                                "outgoing_end=%r incoming_start=%r retained_start=%r",
                                getattr(getattr(transition, "outgoing", None), "title", None),
                                getattr(getattr(transition, "incoming", None), "title", None),
                                outgoing_end,
                                incoming_start,
                                output_writer.retained_start_offset,
                            )
                            continue
                        _LOG.warning(
                            "semantic transition recovered as explicit hard cut: "
                            "outgoing=%r incoming=%r rejected_outgoing_end=%r "
                            "recovered_offset=%r",
                            transition.outgoing.title,
                            transition.incoming.title,
                            outgoing_end,
                            recovered.boundary.split.outgoing_end,
                        )
                        transition = recovered

                    next_logical_start = logical_start_offset
                    recovery_only = False
                    if preserve_uncertain_exclusions:
                        next_logical_start = _logical_retained_start(transition)
                        logical_end = transition.boundary.split.outgoing_end
                        transition = _prepare_uncertain_publication(transition, enabled=True)
                        # Padding must not make a single MP3 frame publishable as a song.
                        physical_start = output_writer.retained_start_offset
                        physical_end = transition.boundary.split.outgoing_end
                        if (
                            codec == "mp3"
                            and logical_start_offset is not None
                            and logical_end is not None
                            and (
                                (
                                    physical_start is not None
                                    and physical_start < logical_start_offset
                                )
                                or (physical_end is not None and physical_end > logical_end)
                            )
                        ):
                            recovery_only = any(
                                frame.offset == logical_start_offset
                                and frame.offset + frame.length == logical_end
                                for frame in ingestor.timeline.frames
                            )

                    output_identity.verify()
                    written = (
                        output_writer.write_transition(transition, recovery_only=True)
                        if recovery_only
                        else output_writer.write_transition(transition)
                    )
                    logical_start_offset = next_logical_start

                    materialized_start = output_writer.retained_start_offset
                    if autonomous_state is not None and materialized_start is not None:
                        autonomous_state.observe_materialized_segment(
                            Segment(
                                start_offset=materialized_start,
                                start_time_seconds=(
                                    transition.boundary.temporal.incoming_start_seconds
                                ),
                                label=transition.incoming.title,
                            )
                        )

                    retained_start_offset = output_writer.retained_start_offset
                    if retained_start_offset is not None:
                        spool.discard_before(retained_start_offset)

                    if on_track_written is not None and not getattr(written, "recovered", False):
                        on_track_written(written)

                if shadow_observer is not None:
                    for analysis in shadow_observer.observe(
                        timeline=ingestor.timeline,
                        ring_buffer=ingestor.ring_buffer,
                    ):
                        if on_shadow_analysis is not None:
                            on_shadow_analysis(analysis)

                        if autonomous_promoter is None or autonomous_state is None:
                            continue

                        current_track = session.current_track
                        if current_track is not None:
                            autonomous_state.observe_known_segment(current_track.as_segment())

                        resolution = autonomous_promoter.promote(
                            analysis=analysis,
                            timeline=ingestor.timeline,
                        )
                        if resolution is None:
                            continue

                        outgoing_end = resolution.split.outgoing_end
                        incoming_start = resolution.split.incoming_start

                        if (
                            outgoing_end is None
                            or incoming_start is None
                            or not output_writer.can_write_transition(
                                outgoing_end=outgoing_end,
                                incoming_start=incoming_start,
                            )
                        ):
                            _LOG.warning(
                                "autonomous transition not published: "
                                "outgoing_end=%r incoming_start=%r retained_start=%r",
                                outgoing_end,
                                incoming_start,
                                output_writer.retained_start_offset,
                            )
                            continue

                        segment_transition = autonomous_state.transition(
                            resolution,
                            minimum_open_seconds=_AUTONOMOUS_MIN_OPEN_SECONDS,
                        )
                        if segment_transition is None:
                            continue

                        output_identity.verify()
                        written_segment = output_writer.write_segment_transition(segment_transition)

                        retained_start_offset = output_writer.retained_start_offset
                        if retained_start_offset is not None:
                            spool.discard_before(retained_start_offset)

                        if on_segment_written is not None and not getattr(
                            written_segment, "recovered", False
                        ):
                            on_segment_written(written_segment)

            # A successful EOF or requested stop may leave an open track.
            # Never discard its encoded audio simply because the run ended
            # normally. The retained spool is recoverable, not a finalized
            # or automatically published song.
            if getattr(spool, "retained_bytes", 0) > 0:
                preserve_spool = True
                spool.sync_for_recovery()

            # Confirm the whole stream's byte disposition and persist the
            # terminal record before reporting successful completion.
            # Terminal coverage is mandatory for every successful run.
            # Missing coverage must fail closed and preserve recovery data.
            _finalize_terminal_publication(
                output_writer=output_writer,
                spool=spool,
                directory=output_identity.resolved,
                session_id=provenance_session_id,
                source_id=provenance_source_id,
                verify_output_identity=output_identity.verify,
            )
            # The tail and terminal ledger are durably published.
            # Normal completion may now release the temporary spool.
            preserve_spool = False

            return RippingRunResult(
                codec=codec,
                metaint=metaint,
                stopped=self._stop_event.is_set(),
                incomplete_track_title=self.current_track_title,
            )
        except (OSError, RippingRunError) as exc:
            from brynse._recoverable_publication import PublicationDurabilityError

            # Preserve the spool instead of deleting the encoded recording on
            # an output-identity failure or a storage-related runner error.
            preserve_spool = True
            durability = "confirmed"
            if spool is not None:
                try:
                    spool.sync_for_recovery()
                except OSError as sync_exc:
                    durability = f"UNCONFIRMED ({sync_exc})"
            paths = spool.recovery_paths if spool is not None else ()
            reason = (
                "publication durability unconfirmed"
                if isinstance(exc, PublicationDurabilityError)
                else "recording interrupted"
            )
            raise RippingRunError(
                f"{reason}; retained encoded spool: {', '.join(map(str, paths))}; "
                f"recovery durability: {durability}; {exc}"
            ) from exc
        except Exception as exc:
            from brynse._recoverable_publication import PublicationDurabilityError
            from brynse.output import SegmentFileWriteError

            # Any failure after spool creation can leave unpublished audio.
            # Preserve it before propagating unexpected exceptions.
            preserve_spool = True
            durability = "confirmed"
            if spool is not None:
                try:
                    spool.sync_for_recovery()
                except OSError as sync_exc:
                    durability = f"UNCONFIRMED ({sync_exc})"
            if not isinstance(exc, (SegmentFileWriteError, PublicationDurabilityError)):
                if durability != "confirmed":
                    _LOG.warning("retained spool recovery durability %s", durability)
                raise
            paths = spool.recovery_paths if spool is not None else ()
            path_list = ", ".join(map(str, paths))
            raise RippingRunError(
                f"recording publication failed; retained encoded spool: {path_list}; "
                f"recovery durability: {durability}; {exc}"
            ) from exc
        finally:
            _ACTIVE_OUTPUT_IDENTITY.reset(identity_token)
            self._stream = None
            if spool is not None:
                if preserve_spool:
                    spool.close(preserve=True)
                else:
                    spool.close()
            if session_capture is not None:
                with suppress(OSError):
                    session_capture.close()
            with suppress(OSError):
                source.close()
