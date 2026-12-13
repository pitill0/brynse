"""F-2: AAC and metadata exclusions use the ordinary output pipeline."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from brynse.integrations.radio.session import RippingSession
from brynse.integrations.radio.session_output import SessionOutputWriter
from brynse.models import SegmentByteRange, SplitDecision, SplitKind, TemporalSplitKind
from brynse.output import SegmentOutputService
from brynse.publication_coverage import PublicationCoverageLedger


class Source:
    def __init__(self) -> None:
        self.data = bytes(range(256)) * 4

    @property
    def end_offset(self) -> int:
        return len(self.data)

    def contains(self, start: int, end: int) -> bool:
        return 0 <= start <= end <= len(self.data)

    def read(self, start: int, end: int) -> bytes:
        return self.data[start:end]


class StreamingFinalizer:
    def finalize_stream(self, *, chunks, output_path: Path) -> None:
        with output_path.open("wb") as handle:
            for chunk in chunks:
                handle.write(chunk)


def test_short_unowned_mp3_preserves_raw_bytes_without_finalization(tmp_path: Path) -> None:
    """A one-frame exclusion must survive even when FFmpeg cannot remux it."""

    class RejectingFinalizer:
        def finalize_stream(self, **kwargs):
            raise AssertionError("short unowned audio must bypass MP3 finalization")

    source = Source()
    service = SegmentOutputService(mp3_finalizer=RejectingFinalizer())
    result = service.write_segment(
        source=source,
        byte_range=SegmentByteRange(start_offset=400, end_offset=500),
        directory=tmp_path,
        stem="unowned-000000000400-000000000500",
        codec="mp3",
        preserve_short_unowned=True,
    )

    assert result.suffix == ".bin"
    assert result.read_bytes() == source.data[400:500]


def make_writer(tmp_path: Path, codec: str) -> tuple[SessionOutputWriter, Source]:
    source = Source()
    timeline = SimpleNamespace(frames=[SimpleNamespace(offset=900, length=100)])
    ingestor = SimpleNamespace(timeline=timeline, ring_buffer=source)
    finalizer = StreamingFinalizer()
    service = SegmentOutputService(
        mp3_finalizer=finalizer,
        aac_finalizer=finalizer,
    )
    writer = SessionOutputWriter(
        ingestor=ingestor,
        directory=tmp_path,
        codec=codec,
        output_service=service,
        source=source,
    )
    return writer, source


def test_aac_unowned_uses_existing_m4a_publication(tmp_path: Path) -> None:
    writer, source = make_writer(tmp_path, "aac")
    decision = SplitDecision(
        kind=SplitKind.EXCLUSION,
        outgoing_end=400,
        incoming_start=500,
    )
    transition = SimpleNamespace(
        outgoing=SimpleNamespace(start_offset=100, label="Track A"),
        boundary=SimpleNamespace(split=decision),
    )

    written = writer.write_segment_transition(transition)

    assert written.path.suffix == ".m4a"
    assert written.path.read_bytes() == source.data[100:400]
    unowned = list(tmp_path.glob("unowned-*.m4a"))
    assert len(unowned) == 1
    assert unowned[0].read_bytes() == source.data[400:500]
    assert writer.retained_start_offset == 500


def test_metadata_only_exclusion_reaches_same_writer(tmp_path: Path) -> None:
    writer, source = make_writer(tmp_path, "mp3")
    decision = SplitDecision(
        kind=SplitKind.EXCLUSION,
        outgoing_end=400,
        incoming_start=500,
    )
    session = object.__new__(RippingSession)
    session._pending_exclusion = SimpleNamespace(
        start_time_seconds=20.0,
        lifetime_seconds=2.0,
    )
    session._ingestor = SimpleNamespace(timeline=writer._ingestor.timeline)
    expected_split = decision
    session._split_aligner = SimpleNamespace(align=lambda *, decision, timeline: expected_split)
    incoming = SimpleNamespace(start_time_seconds=22.0)

    boundary = session._resolve_pending_exclusion(incoming)

    assert boundary is not None
    assert boundary.temporal.kind is TemporalSplitKind.EXCLUSION
    assert boundary.split == decision
    assert session._pending_exclusion is None

    transition = SimpleNamespace(
        outgoing=SimpleNamespace(start_offset=100, label="Track A"),
        boundary=boundary,
    )
    written = writer.write_segment_transition(transition)

    assert written.path.read_bytes() == source.data[100:400]
    unowned = list(tmp_path.glob("unowned-*.bin"))
    assert len(unowned) == 1
    assert unowned[0].read_bytes() == source.data[400:500]
    assert writer.retained_start_offset == 500


def test_unowned_event_is_separate_from_written_track(tmp_path: Path) -> None:
    from brynse.integrations.radio.session_output import WrittenUnownedRegion

    writer, source = make_writer(tmp_path, "aac")
    events: list[WrittenUnownedRegion] = []
    writer._on_unowned_written = events.append

    decision = SplitDecision(
        kind=SplitKind.EXCLUSION,
        outgoing_end=400,
        incoming_start=500,
    )
    transition = SimpleNamespace(
        outgoing=SimpleNamespace(start_offset=100, label="Track A"),
        incoming=SimpleNamespace(label="Track B"),
        boundary=SimpleNamespace(split=decision),
    )

    track = writer.write_segment_transition(transition)

    assert len(events) == 1
    event = events[0]
    assert isinstance(event, WrittenUnownedRegion)
    assert event.transition is transition
    assert (event.byte_range.start_offset, event.byte_range.end_offset) == (400, 500)
    assert event.path.name == "unowned-000000000400-000000000500.m4a"
    assert event.path.read_bytes().endswith(source.data[400:500])
    assert track.path != event.path
    assert writer.retained_start_offset == 500


def test_hard_cut_emits_no_unowned_event(tmp_path: Path) -> None:
    writer, _ = make_writer(tmp_path, "mp3")
    events: list[object] = []
    writer._on_unowned_written = events.append

    transition = SimpleNamespace(
        outgoing=SimpleNamespace(start_offset=100, label="Track A"),
        boundary=SimpleNamespace(
            split=SplitDecision(
                kind=SplitKind.HARD_CUT,
                outgoing_end=400,
                incoming_start=400,
            )
        ),
    )

    writer.write_segment_transition(transition)
    assert events == []


def test_real_audio_publication_survives_provenance_failure(tmp_path: Path) -> None:
    """Both real outputs exist; a failed receipt cannot authorize discard."""
    writer, source = make_writer(tmp_path, "mp3")
    writer._coverage_ledger = PublicationCoverageLedger(start_offset=0)

    def fail_receipt(_receipt: object) -> None:
        raise OSError("injected durable receipt error")

    writer._on_publication_confirmed = fail_receipt
    transition = SimpleNamespace(
        outgoing=SimpleNamespace(start_offset=0, label="Track A"),
        boundary=SimpleNamespace(
            split=SplitDecision(
                kind=SplitKind.EXCLUSION,
                outgoing_end=400,
                incoming_start=500,
            )
        ),
    )
    with pytest.raises(OSError, match="injected durable receipt error"):
        writer.write_segment_transition(transition)

    assert writer.retained_start_offset is None
    assert len(list(tmp_path.glob("unowned-*.bin"))) == 1
    assert (tmp_path / "Track A.mp3").read_bytes() == source.data[:400]
    assert list(tmp_path.glob("unowned-*.bin"))[0].read_bytes() == source.data[400:500]
    assert writer.publication_coverage is not None
    assert writer.publication_coverage.covered_end == 500


def test_short_unowned_mp3_is_recorded_as_recovery(tmp_path: Path) -> None:
    import json

    from brynse.integrations.radio.session_output import PublicationReceipt
    from brynse.publication_provenance import publish_provenance

    writer, source = make_writer(tmp_path, "mp3")
    events: list[object] = []
    receipts: list[PublicationReceipt] = []
    writer._on_unowned_written = events.append
    writer._on_publication_confirmed = receipts.append
    transition = SimpleNamespace(
        outgoing=SimpleNamespace(start_offset=100, label="Track A"),
        incoming=SimpleNamespace(label="Track B"),
        boundary=SimpleNamespace(
            split=SplitDecision(kind=SplitKind.EXCLUSION, outgoing_end=400, incoming_start=500),
        ),
    )
    writer.write_segment_transition(transition)
    assert events == []
    assert len(receipts) == 1
    receipt = receipts[0]
    assert receipt.unowned_recovered and not receipt.outgoing_recovered
    assert receipt.unowned_path is not None
    assert receipt.unowned_path.suffix == ".bin"
    assert receipt.unowned_path.read_bytes() == source.data[400:500]
    record = publish_provenance(
        receipt=receipt, directory=tmp_path, session_id="a" * 32, source_id="test"
    )
    provenance = json.loads(record.read_text())
    assert provenance["unowned_recovered"] is True
    assert provenance["unowned"]["file"] == receipt.unowned_path.name
    assert writer.publication_coverage is not None
    assert [(r.kind, r.start, r.end) for r in writer.publication_coverage.published] == [
        ("track", 100, 400),
        ("recovery", 400, 500),
    ]
    assert writer.retained_start_offset == 500
