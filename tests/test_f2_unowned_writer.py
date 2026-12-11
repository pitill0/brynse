"""F-2: publishing excluded audio must precede spool advancement."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from brynse.integrations.radio.session_output import SessionOutputWriter
from brynse.models import SplitKind
from brynse.output import SegmentRangePlanner


class RecordingOutputService:
    def __init__(self, *, fail_unowned: bool = False) -> None:
        self.calls: list[tuple[str, int, int]] = []
        self.fail_unowned = fail_unowned

    def write_segment(self, *, byte_range, stem, **kwargs):
        self.calls.append((stem, byte_range.start_offset, byte_range.end_offset))
        if self.fail_unowned and stem.startswith("unowned-"):
            raise OSError("injected unowned publication failure")
        path = kwargs["directory"] / f"{stem}.mp3"
        path.write_bytes(b"simulated-published-audio")
        return path


def make_writer(service: RecordingOutputService) -> SessionOutputWriter:
    writer = object.__new__(SessionOutputWriter)
    writer._ingestor = SimpleNamespace(
        timeline=SimpleNamespace(frames=[SimpleNamespace(offset=900, length=100)]),
        ring_buffer=object(),
    )
    writer._source = object()
    writer._directory = Path("/tmp/f2-test-output")
    writer._codec = "mp3"
    writer._metadata_order = "preserve"
    writer._range_planner = SegmentRangePlanner()
    writer._output_service = service
    writer._current_start_offset = 100
    writer._coverage_ledger = None
    writer._on_publication_confirmed = None
    writer._pending_overlap_start = None
    return writer


def transition(outgoing_end: int, incoming_start: int):
    return SimpleNamespace(
        outgoing=SimpleNamespace(start_offset=100, label="Song A"),
        boundary=SimpleNamespace(
            split=SimpleNamespace(
                kind=SplitKind.HARD_CUT,
                outgoing_end=outgoing_end,
                incoming_start=incoming_start,
            )
        ),
    )


def test_exclusion_publishes_outgoing_then_unowned(tmp_path: Path) -> None:
    service = RecordingOutputService()
    writer = make_writer(service)
    writer._directory = tmp_path

    written = writer.write_segment_transition(transition(400, 500))

    assert len(service.calls) == 2
    assert service.calls[0][1:] == (100, 400)
    assert service.calls[1] == ("unowned-000000000400-000000000500", 400, 500)
    assert written.path.name.endswith(".mp3")
    assert not written.path.name.startswith("unowned-")
    assert writer.retained_start_offset == 500


def test_hard_cut_does_not_create_unowned_file(tmp_path: Path) -> None:
    service = RecordingOutputService()
    writer = make_writer(service)
    writer._directory = tmp_path

    writer.write_segment_transition(transition(400, 400))

    assert len(service.calls) == 1
    assert writer.retained_start_offset == 400


def test_radio_crossfade_publishes_mixture_once_as_unowned(tmp_path: Path) -> None:
    service = RecordingOutputService()
    writer = make_writer(service)
    writer._directory = tmp_path
    mixed = transition(500, 400)
    mixed.boundary.split.kind = SplitKind.CROSSFADE

    writer.write_segment_transition(mixed)

    assert [call[1:] for call in service.calls] == [(100, 400), (400, 500)]
    assert writer._coverage_ledger is not None
    assert [
        (entry.kind, entry.start, entry.end) for entry in writer._coverage_ledger.published
    ] == [
        ("track", 100, 400),
        ("unowned", 400, 500),
    ]
    assert writer.retained_start_offset == 500
    assert writer._coverage_ledger is not None
    writer._coverage_ledger.verify_complete(end_offset=500)


def test_unowned_failure_does_not_advance_retained_offset(tmp_path: Path) -> None:
    service = RecordingOutputService(fail_unowned=True)
    writer = make_writer(service)
    writer._directory = tmp_path

    with pytest.raises(OSError, match="injected"):
        writer.write_segment_transition(transition(400, 500))

    assert len(service.calls) == 2
    assert service.calls[0][1:] == (100, 400)
    assert service.calls[1][1:] == (400, 500)
    assert writer.retained_start_offset == 100


def test_publication_receipt_contains_exact_ranges(tmp_path: Path) -> None:
    """The writer reports both confirmed outputs before offset advancement."""
    service = RecordingOutputService()
    writer = make_writer(service)
    writer._directory = tmp_path

    receipts = []

    def record(receipt) -> None:
        assert writer.retained_start_offset == 100
        receipts.append(receipt)

    writer._on_publication_confirmed = record

    writer.write_segment_transition(transition(400, 500))

    assert len(receipts) == 1
    receipt = receipts[0]

    assert (receipt.outgoing_range.start_offset, receipt.outgoing_range.end_offset) == (
        100,
        400,
    )
    assert receipt.unowned_range is not None
    assert (receipt.unowned_range.start_offset, receipt.unowned_range.end_offset) == (
        400,
        500,
    )
    assert receipt.incoming_start == 500
    assert receipt.outgoing_path.is_file()
    assert receipt.unowned_path is not None
    assert receipt.unowned_path.is_file()
    assert writer.retained_start_offset == 500


def test_receipt_failure_blocks_spool_advancement(tmp_path: Path) -> None:
    """A failed provenance operation must not authorize source-byte discard."""
    service = RecordingOutputService()
    writer = make_writer(service)
    writer._directory = tmp_path

    def fail_receipt(_receipt) -> None:
        raise OSError("injected provenance publication failure")

    writer._on_publication_confirmed = fail_receipt

    with pytest.raises(OSError, match="injected provenance"):
        writer.write_segment_transition(transition(400, 500))

    # Audio files may already exist, but the spool cannot be discarded.
    assert len(service.calls) == 2
    assert writer.retained_start_offset == 100


def test_terminal_coverage_without_transitions(tmp_path: Path) -> None:
    """All received audio remains explicitly retained when nothing was published."""
    service = RecordingOutputService()
    writer = make_writer(service)
    writer._directory = tmp_path
    writer._current_start_offset = None

    tail = writer.finalize_coverage(spool_start=0, spool_end=1000)

    assert tail is not None
    assert (tail.start, tail.end) == (0, 1000)
    assert writer._coverage_ledger is not None
    assert writer._coverage_ledger.published == ()
    writer._coverage_ledger.verify_complete(end_offset=1000)


def test_terminal_coverage_after_confirmed_exclusion(tmp_path: Path) -> None:
    """Published track and exclusion precede the exact retained terminal tail."""
    service = RecordingOutputService()
    writer = make_writer(service)
    writer._directory = tmp_path
    writer._current_start_offset = 0

    writer.write_segment_transition(transition(400, 500))

    assert writer.retained_start_offset == 500

    tail = writer.finalize_coverage(spool_start=500, spool_end=1000)

    assert tail is not None
    assert (tail.start, tail.end) == (500, 1000)
    assert writer._coverage_ledger is not None
    assert [
        (entry.kind, entry.start, entry.end) for entry in writer._coverage_ledger.published
    ] == [
        ("track", 0, 400),
        ("unowned", 400, 500),
    ]
    writer._coverage_ledger.verify_complete(end_offset=1000)


def test_terminal_coverage_rejects_unaccounted_session_head(
    tmp_path: Path,
) -> None:
    """Starting the first publication at byte 100 cannot hide bytes [0,100)."""
    from brynse.publication_coverage import CoverageError

    service = RecordingOutputService()
    writer = make_writer(service)
    writer._directory = tmp_path

    # Existing fixture initializes the outgoing range at byte 100.
    writer.write_segment_transition(transition(400, 500))

    with pytest.raises(CoverageError, match="head|initial|unaccounted"):
        writer.finalize_coverage(spool_start=500, spool_end=1000)


def test_real_writer_rejects_initial_gap_before_any_publication(tmp_path: Path) -> None:
    """The runner's zero-based ledger refuses missing head before writing."""
    from brynse.publication_coverage import CoverageError, PublicationCoverageLedger

    service = RecordingOutputService()
    writer = make_writer(service)
    writer._directory = tmp_path
    writer._coverage_ledger = PublicationCoverageLedger(start_offset=0)
    with pytest.raises(CoverageError, match="unaccounted initial head"):
        writer.write_segment_transition(transition(400, 500))
    assert service.calls == []
    assert writer.retained_start_offset == 100


def test_first_publication_includes_unowned_metadata_head(tmp_path: Path) -> None:
    """The first delayed ICY title owns all prior received audio from zero."""
    from brynse.publication_coverage import PublicationCoverageLedger

    service = RecordingOutputService()
    writer = make_writer(service)
    writer._directory = tmp_path
    writer._current_start_offset = None
    writer._coverage_ledger = PublicationCoverageLedger(start_offset=0)

    writer.write_segment_transition(transition(400, 400))

    assert service.calls[0][1:] == (0, 400)
    assert writer.retained_start_offset == 400
    writer._coverage_ledger.verify_complete(end_offset=400)


@pytest.mark.parametrize("codec", ["mp3", "aac"])
@pytest.mark.parametrize("failed_stem", ["Song A", "unowned-"])
def test_remux_recovery_preserves_exact_bytes_and_advances(
    tmp_path: Path,
    codec: str,
    failed_stem: str,
) -> None:
    from brynse.output import SegmentRemuxError

    raw = bytes(range(250)) * 4

    class RejectingOutput(RecordingOutputService):
        def write_segment(self, *, byte_range, stem, **kwargs):
            if stem.startswith(failed_stem):
                raise SegmentRemuxError("injected remux rejection")
            return super().write_segment(byte_range=byte_range, stem=stem, **kwargs)

    writer = make_writer(RejectingOutput())
    writer._source = SimpleNamespace(read=lambda start, end: raw[start:end])
    writer._directory = tmp_path
    writer._codec = codec
    receipts = []
    writer._on_publication_confirmed = receipts.append
    written = writer.write_segment_transition(transition(400, 500))
    assert writer.retained_start_offset == 500
    ledger = writer.publication_coverage
    assert ledger is not None
    ledger.verify_complete(end_offset=500)
    recovery = next(item for item in ledger.published if item.kind == "recovery")
    assert recovery.path.suffix == ".bin"
    assert recovery.path.read_bytes() == raw[recovery.start : recovery.end]
    assert written.recovered == (failed_stem == "Song A")
    assert receipts[0].outgoing_recovered == written.recovered
    assert receipts[0].unowned_recovered == (failed_stem == "unowned-")


def test_remux_recovery_failure_blocks_advancement(tmp_path: Path) -> None:
    from brynse.output import SegmentRemuxError

    class RejectingOutput(RecordingOutputService):
        def write_segment(self, **kwargs):
            raise SegmentRemuxError("injected rejection")

    writer = make_writer(RejectingOutput())
    writer._source = SimpleNamespace(read=lambda start, end: b"")
    writer._directory = tmp_path
    with pytest.raises(OSError, match="incomplete"):
        writer.write_segment_transition(transition(400, 500))
    assert writer.retained_start_offset == 100
    assert writer.publication_coverage.covered_end == 100


def test_uncertain_padding_publishes_declared_overlap(
    tmp_path: Path,
) -> None:
    from brynse.uncertain_padding import PADDING_ORIGIN

    service = RecordingOutputService()
    writer = make_writer(service)
    writer._directory = tmp_path

    padded = transition(500, 400)
    padded.boundary.split.kind = SplitKind.CROSSFADE
    padded.boundary.decision_origin = PADDING_ORIGIN

    writer.write_segment_transition(padded)

    assert [call[1:] for call in service.calls] == [(100, 500)]

    assert writer.retained_start_offset == 400
    assert writer._pending_overlap_start == 400

    following = transition(800, 800)
    following.outgoing.label = "Song B"

    writer.write_segment_transition(following)

    assert [call[1:] for call in service.calls] == [
        (100, 500),
        (400, 800),
    ]

    ledger = writer.publication_coverage

    assert ledger is not None
    assert ledger.published[-1].declared_overlap
    assert writer.retained_start_offset == 800

    ledger.verify_complete(end_offset=800)


@pytest.mark.parametrize("gap_end", [650, 700, 750])
def test_padding_can_cover_successive_short_titles_and_exclusion(
    tmp_path: Path, gap_end: int
) -> None:
    from brynse.uncertain_padding import PADDING_ORIGIN

    service = RecordingOutputService()
    writer = make_writer(service)
    writer._directory = tmp_path
    first = transition(700, 400)
    first.boundary.split.kind = SplitKind.CROSSFADE
    first.boundary.decision_origin = PADDING_ORIGIN
    writer.write_segment_transition(first)

    second = transition(500, 500)
    second.outgoing.label = "Song B"
    writer.write_segment_transition(second)
    ledger = writer.publication_coverage
    assert ledger is not None
    assert ledger.covered_end == 700
    assert writer.retained_start_offset == 500
    assert ledger.published[-1].padding_overlap

    third = transition(600, gap_end)
    third.outgoing.label = "Song C"
    writer.write_segment_transition(third)
    assert ledger.covered_end == max(700, gap_end)
    assert writer.retained_start_offset == gap_end
    assert ledger.published[-1].kind == "unowned"
    assert ledger.published[-1].padding_overlap
    assert ledger.published[-2].padding_overlap

    fourth = transition(900, 900)
    fourth.outgoing.label = "Song D"
    writer.write_segment_transition(fourth)
    assert writer.retained_start_offset == 900
    assert writer._pending_padding_end is None
    assert ledger.published[-1].declared_overlap == (gap_end < 700)
    assert not ledger.published[-1].padding_overlap
    ledger.verify_complete(end_offset=900)
    assert [call[1:] for call in service.calls] == [
        (100, 700),
        (400, 500),
        (500, 600),
        (600, gap_end),
        (gap_end, 900),
    ]
