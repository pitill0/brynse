"""Write resolved session transitions to finalized track files."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from brynse.integrations.radio.metadata_order import (
    ResolvedMetadataOrder,
    filename_title,
)
from brynse.integrations.radio.ripping import RippingStreamIngestor
from brynse.integrations.radio.session import SegmentTransition, TrackTransition
from brynse.models import SegmentByteRange, SplitKind
from brynse.output import (
    EncodedByteSource,
    SegmentOutputService,
    SegmentRangePlanner,
    SegmentRemuxError,
    create_safe_segment_output_service,
)
from brynse.publication_coverage import CoverageError, PublicationCoverageLedger, RetainedTail
from brynse.uncertain_padding import PADDING_ORIGIN

_LOG = logging.getLogger(__name__)

_MULTI_SPACE = re.compile(r"\s+")
_UNSAFE_PATH_CHARS = frozenset(chr(code) for code in (47, 92, 58, 42, 63, 34, 60, 62, 124))


def safe_track_stem(title: str) -> str:
    """Return a filesystem-friendly stem while preserving readable Unicode."""
    cleaned = "".join(
        "_" if char in _UNSAFE_PATH_CHARS or unicodedata.category(char).startswith("C") else char
        for char in unicodedata.normalize("NFC", title)
    )
    stem = _MULTI_SPACE.sub(" ", cleaned).strip(" ._-")
    return stem or "track"


@dataclass(frozen=True)
class WrittenSegment:
    """A finalized outgoing segment written from one resolved transition."""

    transition: SegmentTransition
    path: Path
    recovered: bool = False


@dataclass(frozen=True)
class WrittenTrack:
    """A finalized outgoing track written from one resolved transition."""

    transition: TrackTransition
    path: Path
    recovered: bool = False


@dataclass(frozen=True)
class WrittenUnownedRegion:
    """A published excluded interval, separate from normal tracks."""

    transition: SegmentTransition
    byte_range: SegmentByteRange
    path: Path


@dataclass(frozen=True)
class PublicationReceipt:
    """Confirmed outputs and exact source-byte ranges for one transition."""

    transition: SegmentTransition
    outgoing_range: SegmentByteRange
    outgoing_path: Path
    incoming_start: int
    unowned_range: SegmentByteRange | None = None
    unowned_path: Path | None = None
    outgoing_recovered: bool = False
    unowned_recovered: bool = False


class SessionOutputWriter:
    """Convert resolved transitions into finalized outgoing track files."""

    def __init__(
        self,
        *,
        ingestor: RippingStreamIngestor,
        directory: Path,
        codec: str,
        range_planner: SegmentRangePlanner | None = None,
        output_service: SegmentOutputService | None = None,
        source: EncodedByteSource | None = None,
        metadata_order: ResolvedMetadataOrder = "preserve",
        on_unowned_written: Callable[[WrittenUnownedRegion], None] | None = None,
        on_publication_confirmed: Callable[[PublicationReceipt], None] | None = None,
        initial_offset: int | None = None,
    ) -> None:
        if codec not in {"mp3", "aac"}:
            raise ValueError("codec must be 'mp3' or 'aac'")

        self._ingestor = ingestor
        self._source = source
        self._directory = directory
        self._codec = codec
        self._metadata_order = metadata_order
        self._on_unowned_written = on_unowned_written
        self._on_publication_confirmed = on_publication_confirmed
        self._range_planner = range_planner or SegmentRangePlanner()
        self._output_service = output_service or create_safe_segment_output_service()
        self._current_start_offset: int | None = None
        self._coverage_ledger: PublicationCoverageLedger | None = (
            PublicationCoverageLedger(start_offset=initial_offset)
            if initial_offset is not None
            else None
        )
        self._pending_overlap_start: int | None = None
        self._pending_padding_end: int | None = None

    @property
    def retained_start_offset(self) -> int | None:
        """Return the earliest encoded offset still needed for the next track."""
        return self._current_start_offset

    @property
    def publication_coverage(self) -> PublicationCoverageLedger | None:
        """Inspect source-byte dispositions without mutating the ledger."""
        return self._coverage_ledger

    def publish_terminal_tail(
        self,
        *,
        directory: Path,
        session_id: str,
        spool_start: int,
        spool_end: int,
    ) -> Path | None:
        """Publish unpublished terminal bytes before declaring complete coverage."""
        from brynse.publication_provenance import publish_terminal_audio

        ledger = self._coverage_ledger
        if ledger is None:
            ledger = PublicationCoverageLedger(start_offset=0)
            self._coverage_ledger = ledger

        start = ledger.covered_end
        if start > spool_end:
            raise CoverageError("published coverage exceeds received source bytes")
        if start < spool_start:
            raise CoverageError(f"unaccounted discard [{start}, {spool_start})")
        if start == spool_end:
            return None

        if self._source is None:
            raise CoverageError("terminal audio source is unavailable")

        path = publish_terminal_audio(
            source=self._source,
            directory=directory,
            session_id=session_id,
            start_offset=start,
            end_offset=spool_end,
        )
        ledger.record_published(
            kind="unowned",
            start=start,
            end=spool_end,
            path=path,
        )
        return path

    def finalize_coverage(self, *, spool_start: int, spool_end: int) -> RetainedTail | None:
        """Account for the complete session, including the unfinalized spool tail.

        A session starts at offset zero. Never use a later first publication as
        implicit evidence that earlier source bytes did not exist.
        """
        if not 0 <= spool_start <= spool_end:
            raise ValueError("invalid retained spool offsets")

        ledger = self._coverage_ledger
        if ledger is None:
            ledger = PublicationCoverageLedger(start_offset=0)
            self._coverage_ledger = ledger
        if ledger.start_offset != 0:
            raise CoverageError(f"unaccounted initial head [0, {ledger.start_offset})")
        if spool_start > ledger.covered_end:
            raise CoverageError(f"unaccounted discard [{ledger.covered_end}, {spool_start})")
        if spool_end < ledger.covered_end:
            raise CoverageError("published coverage exceeds received source bytes")

        if spool_end > ledger.covered_end and ledger.retained_tail is None:
            ledger.declare_retained_tail(start=ledger.covered_end, end=spool_end)
        ledger.verify_complete(end_offset=spool_end)
        return ledger.retained_tail

    def can_write_boundary_at(self, incoming_start: int) -> bool:
        """Return whether a boundary advances the currently open segment."""
        if incoming_start < 0:
            raise ValueError("incoming_start must be non-negative")

        current_start = self._current_start_offset
        return current_start is None or incoming_start > current_start

    def can_write_transition(
        self,
        *,
        outgoing_end: int,
        incoming_start: int,
    ) -> bool:
        """Return whether a transition advances the currently open segment."""
        if outgoing_end < 0:
            raise ValueError("outgoing_end must be non-negative")
        if incoming_start < 0:
            raise ValueError("incoming_start must be non-negative")

        current_start = self._current_start_offset
        if current_start is None:
            return True

        return outgoing_end > current_start and incoming_start > current_start

    def _write_or_recover(
        self,
        byte_range: SegmentByteRange,
        stem: str,
        *,
        unowned: bool = False,
        recovery_only: bool = False,
    ) -> tuple[Path, bool]:
        source = self._source if self._source is not None else self._ingestor.ring_buffer
        # A titled single MP3 frame is no more independently remuxable than an
        # unowned one. Use the mapped frame geometry, not an FFmpeg diagnostic.
        single_mp3_frame = (
            not unowned
            and self._codec.strip().lower() == "mp3"
            and byte_range.end_offset - byte_range.start_offset < 4096
            and any(
                frame.offset == byte_range.start_offset
                and frame.offset + frame.length == byte_range.end_offset
                for frame in self._ingestor.timeline.frames
            )
        )
        if not recovery_only and not single_mp3_frame:
            try:
                path = self._output_service.write_segment(
                    source=source,
                    byte_range=byte_range,
                    directory=self._directory,
                    stem=stem,
                    codec=self._codec,
                    **({"preserve_short_unowned": True} if unowned else {}),
                )
            except SegmentRemuxError as exc:
                _LOG.warning("segment remux failed: %s", exc)
            else:
                return path, unowned and path.suffix == ".bin"
        from brynse.publication_provenance import publish_recovery_audio

        recovery_stem = (
            f"brynse-recovery-{byte_range.start_offset:012d}-{byte_range.end_offset:012d}"
        )
        path = publish_recovery_audio(
            source=source,
            directory=self._directory,
            stem=recovery_stem,
            start_offset=byte_range.start_offset,
            end_offset=byte_range.end_offset,
        )
        _LOG.warning(
            "segment recovered %s (padding guard=%s, single MP3 frame=%s)",
            path.name,
            recovery_only,
            single_mp3_frame,
        )
        return path, True

    def write_segment_transition(
        self,
        transition: SegmentTransition,
        *,
        recovery_only: bool = False,
    ) -> WrittenSegment:
        frames = self._ingestor.timeline.frames
        if not frames:
            raise RuntimeError("cannot write segment without timeline frames")

        last_frame = frames[-1]
        next_end_offset = last_frame.offset + last_frame.length
        ledger = self._coverage_ledger
        previous_start_offset = (
            self._current_start_offset
            if self._current_start_offset is not None
            else ledger.start_offset
            if ledger is not None
            else transition.outgoing.start_offset
        )

        crossfade_options = (
            {"crossfade_unowned": True}
            if (
                transition.boundary.split.kind is SplitKind.CROSSFADE
                and getattr(transition.boundary, "decision_origin", None) != PADDING_ORIGIN
            )
            else {}
        )
        plan = self._range_planner.plan(
            previous_start_offset=previous_start_offset,
            next_end_offset=next_end_offset,
            decision=transition.boundary.split,
            **crossfade_options,
        )

        if ledger is None:
            ledger = PublicationCoverageLedger(start_offset=plan.outgoing.start_offset)
            self._coverage_ledger = ledger

        # Reject a missing session head *before* publishing any artifact.
        if plan.outgoing.start_offset > ledger.covered_end:
            raise CoverageError(
                f"unaccounted initial head or gap "
                f"[{ledger.covered_end}, {plan.outgoing.start_offset})"
            )

        # Earlier uncertainty padding can extend past one or more short
        # titles. Only that explicitly retained interval authorizes a
        # contained publication (or an overlapping unowned publication).
        covered_before = ledger.covered_end
        pending_padding_end = getattr(self, "_pending_padding_end", None)
        authorized_padding = (
            pending_padding_end == covered_before
            and plan.outgoing.start_offset < covered_before
            and plan.outgoing.start_offset == getattr(self, "_pending_overlap_start", None)
        )
        padding_start = (
            plan.incoming.start_offset
            if (
                getattr(transition.boundary, "decision_origin", None) == PADDING_ORIGIN
                and plan.outgoing.start_offset
                < plan.incoming.start_offset
                < plan.outgoing.end_offset
            )
            else None
        )
        path, recovered = self._write_or_recover(
            plan.outgoing,
            safe_track_stem(
                filename_title(transition.outgoing.label or "segment", self._metadata_order)
            ),
            **({"recovery_only": True} if recovery_only else {}),
        )

        ledger.record_published(
            kind="recovery" if recovered else "track",
            start=plan.outgoing.start_offset,
            end=plan.outgoing.end_offset,
            path=path,
            declared_overlap=(
                plan.outgoing.start_offset < ledger.covered_end
                and plan.outgoing.start_offset == getattr(self, "_pending_overlap_start", None)
            ),
            padding_overlap=(authorized_padding and plan.outgoing.end_offset <= covered_before),
            padding_start=padding_start,
        )

        unowned_path: Path | None = None
        unowned_recovered = False
        if plan.unowned is not None:
            unowned_path, unowned_recovered = self._write_or_recover(
                plan.unowned,
                f"unowned-{plan.unowned.start_offset:012d}-{plan.unowned.end_offset:012d}",
                unowned=True,
            )
            unowned_padding_overlap = (
                authorized_padding and plan.unowned.start_offset < covered_before
            )
            ledger.record_published(
                kind="recovery" if unowned_recovered else "unowned",
                start=plan.unowned.start_offset,
                end=plan.unowned.end_offset,
                path=unowned_path,
                declared_overlap=unowned_padding_overlap,
                padding_overlap=unowned_padding_overlap,
            )
            callback = getattr(self, "_on_unowned_written", None)
            if callback is not None and not unowned_recovered:
                callback(
                    WrittenUnownedRegion(
                        transition=transition,
                        byte_range=plan.unowned,
                        path=unowned_path,
                    )
                )

        # Validate the exact source-byte disposition before allowing discard.
        expected_end = max(plan.outgoing.end_offset, plan.incoming.start_offset)
        if authorized_padding:
            expected_end = max(expected_end, covered_before)
        if ledger.covered_end != expected_end:
            raise CoverageError(
                f"coverage gap or mismatch: published through "
                f"{ledger.covered_end}, expected {expected_end}"
            )

        # A provenance failure must never authorize spool discard.
        receipt_callback = self._on_publication_confirmed
        if receipt_callback is not None:
            receipt_callback(
                PublicationReceipt(
                    transition=transition,
                    outgoing_range=plan.outgoing,
                    outgoing_path=path,
                    incoming_start=plan.incoming.start_offset,
                    unowned_range=plan.unowned,
                    unowned_path=unowned_path,
                    outgoing_recovered=recovered,
                    unowned_recovered=unowned_recovered,
                )
            )

        # Propagate padding authority across short titles, but never
        # beyond the bytes that were actually included in a padded track.
        padding_end = pending_padding_end if authorized_padding else None
        if padding_start is not None:
            padding_end = max(padding_end or 0, plan.outgoing.end_offset)
        self._pending_padding_end = (
            padding_end
            if padding_end is not None and plan.incoming.start_offset < padding_end
            else None
        )
        self._pending_overlap_start = (
            plan.incoming.start_offset
            if (
                plan.incoming.start_offset < plan.outgoing.end_offset
                or self._pending_padding_end is not None
            )
            else None
        )

        # The runner may discard spool data only after both publications succeed.
        self._current_start_offset = plan.incoming.start_offset

        return WrittenSegment(
            transition=transition,
            path=path,
            recovered=recovered,
        )

    def write_transition(
        self, transition: TrackTransition, *, recovery_only: bool = False
    ) -> WrittenTrack:
        written = self.write_segment_transition(
            transition.as_segment_transition(),
            **({"recovery_only": True} if recovery_only else {}),
        )

        return WrittenTrack(
            transition=transition,
            path=written.path,
            recovered=written.recovered,
        )
