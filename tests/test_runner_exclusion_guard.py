"""PAD is physical retention; it must not authorize stale logical titles."""

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import brynse.integrations.radio.runner as runner_module
from brynse.integrations.radio.models import TrackCandidate
from brynse.integrations.radio.orchestrator import BoundaryResolution
from brynse.integrations.radio.runner import RippingRunConfig, RippingRunError, RippingRunner
from brynse.integrations.radio.session import TrackTransition
from brynse.integrations.radio.session_output import SessionOutputWriter
from brynse.models import SplitDecision, SplitKind, TemporalSplitDecision, TemporalSplitKind
from brynse.source import BinaryIOStreamSource
from brynse.uncertain_padding import PADDING_ORIGIN


def _track(title: str, offset: int) -> TrackCandidate:
    return TrackCandidate(title, offset, offset / 100, offset + 10, (offset + 10) / 100)


def _transition(
    outgoing: TrackCandidate,
    incoming: TrackCandidate,
    kind: SplitKind,
    left: int,
    right: int,
    origin: str = "router:fade",
) -> TrackTransition:
    return TrackTransition(
        outgoing=outgoing,
        incoming=incoming,
        boundary=BoundaryResolution(
            track=incoming,
            match=None,
            relation=None,
            temporal=TemporalSplitDecision(
                kind=TemporalSplitKind(kind.value),
                outgoing_end_seconds=left / 100,
                incoming_start_seconds=right / 100,
            ),
            split=SplitDecision(kind=kind, outgoing_end=left, incoming_start=right),
            decision_origin=origin,
        ),
    )


@pytest.mark.parametrize(
    ("kind", "left", "right", "metadata", "expected_cut"),
    [
        pytest.param(SplitKind.EXCLUSION, 650, 720, 800, 800, id="stale-exclusion"),
        pytest.param(SplitKind.EXCLUSION, 650, 690, 800, 800, id="contained-exclusion"),
        pytest.param(SplitKind.EXCLUSION, 700, 720, 800, 800, id="equal-logical-start"),
        pytest.param(SplitKind.HARD_CUT, 650, 650, 680, None, id="stale-title-skipped"),
        pytest.param(SplitKind.HARD_CUT, 650, 650, 800, 800, id="stale-hard-cut"),
        pytest.param(SplitKind.HARD_CUT, 800, 800, 800, 800, id="valid-hard-cut"),
    ],
)
def test_runner_validates_logical_cursor_before_padding(
    tmp_path: Path, monkeypatch, experiment, kind, left, right, metadata, expected_cut
) -> None:
    """Exercise the runner loop, real writer, real spool, ledger and receipts."""
    experiment.set("BRYNSE_EXCLUSION_GATE", "pad")
    experiment.unset("BRYNSE_UNCERTAIN_PAD", raising=False)
    experiment.unset("BRYNSE_BOUNDARY_SHADOW", raising=False)
    a, b, c, d = (
        _track("Song A", 0),
        _track("Short title", 700),
        _track("Song C", metadata),
        _track("Song D", 900),
    )
    transitions = (
        _transition(a, b, SplitKind.EXCLUSION, 400, 700, "router:bounded_insert"),
        _transition(b, c, kind, left, right),
        _transition(c, d, SplitKind.HARD_CUT, 900, 900),
    )
    payload = bytes(range(250)) * 4
    timeline = SimpleNamespace(
        frames=(SimpleNamespace(offset=990, length=10),),
        frame_at_or_after_audio_offset=lambda offset: SimpleNamespace(
            offset=offset, time_seconds=offset / 100
        ),
    )

    class SyntheticSession:
        current_track = d

        def feed(self, _chunk):
            return SimpleNamespace(
                ingest=SimpleNamespace(audio=payload, timed_metadata_events=()),
                transitions=transitions,
            )

    class RawTestOutput:
        def write_segment(self, *, source, byte_range, directory, stem, **_kwargs):
            path = directory / (stem + ".mp3")
            assert not path.exists()
            path.write_bytes(source.read(byte_range.start_offset, byte_range.end_offset))
            return path

    def writer_factory(**kwargs):
        return SessionOutputWriter(**kwargs, output_service=RawTestOutput())

    monkeypatch.setattr(
        runner_module,
        "RippingStreamIngestor",
        lambda **_kwargs: SimpleNamespace(timeline=timeline, ring_buffer=object()),
    )
    monkeypatch.setattr(runner_module, "RippingSession", lambda **_kwargs: SyntheticSession())
    monkeypatch.setattr(runner_module, "SessionOutputWriter", writer_factory)
    runner = RippingRunner(
        RippingRunConfig(
            experimental_profile=experiment.profile,
            url="https://example.invalid/stream",
            output_directory=tmp_path,
            codec="mp3",
        ),
        stream_opener=lambda _url: BinaryIOStreamSource(
            io.BytesIO(b"one chunk"), metadata={"Content-Type": "audio/mpeg", "icy-metaint": "1"}
        ),
    )
    written = []
    runner.run(on_track_written=written.append)
    receipts = {
        row["outgoing_label"]: row
        for row in (json.loads(p.read_text()) for p in tmp_path.glob("brynse-provenance-*.json"))
    }
    first = receipts["Song A"]
    assert first["decision_origin"] == PADDING_ORIGIN
    assert first["decision_kind"] == "crossfade"
    assert first["incoming_start_offset"] == 400
    assert first["outgoing"]["end_offset"] == 700
    assert (tmp_path / first["outgoing"]["file"]).read_bytes() == payload[:700]
    if expected_cut is None:
        assert "Short title" not in receipts
        assert receipts["Song C"]["outgoing"]["start_offset"] == 400
        assert len(written) == 2
    else:
        second = receipts["Short title"]
        assert second["decision_kind"] == "hard_cut"
        assert second["decision_origin"] == "router:fade"
        assert second["incoming_start_offset"] == expected_cut
        assert second["outgoing"]["end_offset"] == expected_cut
        assert second["outgoing"]["start_offset"] == 400
        assert (tmp_path / second["outgoing"]["file"]).read_bytes() == payload[400:expected_cut]
        assert receipts["Song C"]["outgoing"]["start_offset"] == expected_cut
        assert len(written) == 3
    assert receipts["Song C"]["outgoing"]["end_offset"] == 900
    terminal = json.loads(next(tmp_path.glob("brynse-terminal-*.json")).read_text())
    assert terminal["retained_tail"] is None
    assert terminal["source_start_offset"] == 0
    assert terminal["source_end_offset"] == len(payload)
    cursor = 0
    for artifact in terminal["published"]:
        start, end = artifact["start_offset"], artifact["end_offset"]
        assert start <= cursor < end
        assert artifact["declared_overlap"] == (start < cursor)
        assert (tmp_path / artifact["file"]).read_bytes() == payload[start:end]
        cursor = end
    assert cursor == len(payload)
    # The logical decision produced by the session is never overwritten.
    assert transitions[0].boundary.split.kind is SplitKind.EXCLUSION
    assert transitions[1].boundary.split.kind is kind


def test_logical_cursor_uses_end_of_genuine_crossfade() -> None:
    a, b = _track("A", 0), _track("B", 500)
    transition = _transition(a, b, SplitKind.CROSSFADE, 600, 400)
    assert runner_module._logical_retained_start(transition) == 600
    assert runner_module._prepare_uncertain_publication(transition, enabled=True) is transition


@pytest.mark.parametrize("autonomous", [False, True])
def test_experimental_guard_rejects_unvalidated_modes(
    tmp_path: Path, monkeypatch, experiment, autonomous
) -> None:
    experiment.set("BRYNSE_EXCLUSION_GATE", "pad")
    experiment.set("BRYNSE_UNCERTAIN_PAD", "0" if autonomous else "1")
    runner = RippingRunner(
        RippingRunConfig(
            experimental_profile=experiment.profile,
            url="https://example.invalid/stream",
            output_directory=tmp_path,
            codec="mp3",
            autonomous_boundaries=autonomous,
        ),
        stream_opener=lambda _url: pytest.fail("must reject before opening source"),
    )
    with pytest.raises(RippingRunError, match="requires semantic-only"):
        runner.run()
