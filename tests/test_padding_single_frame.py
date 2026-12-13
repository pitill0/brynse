"""PAD is physical retention; it must not authorize stale logical titles."""

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import brynse.integrations.radio.runner as runner_module
from brynse.integrations.radio.models import TrackCandidate
from brynse.integrations.radio.orchestrator import BoundaryResolution
from brynse.integrations.radio.runner import RippingRunConfig, RippingRunner
from brynse.integrations.radio.session import TrackTransition
from brynse.integrations.radio.session_output import SessionOutputWriter
from brynse.models import SplitDecision, SplitKind, TemporalSplitDecision, TemporalSplitKind
from brynse.source import BinaryIOStreamSource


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


@pytest.mark.parametrize("single", [True, False])
def test_padding_cannot_promote_single_mp3_frame(
    tmp_path: Path, monkeypatch, experiment, single
) -> None:
    core_frames = (
        (SimpleNamespace(offset=700, length=10),)
        if single
        else (SimpleNamespace(offset=700, length=5), SimpleNamespace(offset=705, length=5))
    )
    experiment.set("BRYNSE_EXCLUSION_GATE", "pad")
    experiment.unset("BRYNSE_UNCERTAIN_PAD", raising=False)
    experiment.unset("BRYNSE_BOUNDARY_SHADOW", raising=False)
    a, b, c, d = (
        _track("Song A", 0),
        _track("Short title", 700),
        _track("Song C", 850),
        _track("Song D", 900),
    )
    transitions = (
        _transition(a, b, SplitKind.EXCLUSION, 400, 700, "router:bounded_insert"),
        _transition(b, c, SplitKind.EXCLUSION, 710, 850),
        _transition(c, d, SplitKind.HARD_CUT, 900, 900),
    )
    payload = bytes(range(250)) * 4
    timeline = SimpleNamespace(
        frames=(*core_frames, SimpleNamespace(offset=990, length=10)),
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
    short = receipts["Short title"]
    assert short["outgoing"]["start_offset"] == 400
    assert short["outgoing"]["end_offset"] == 850
    assert short.get("outgoing_recovered", False) is single
    assert (tmp_path / short["outgoing"]["file"]).read_bytes() == payload[400:850]
    assert short["outgoing"]["file"].endswith(".bin" if single else ".mp3")
    assert len(written) == (2 if single else 3)
    terminal = json.loads(next(tmp_path.glob("brynse-terminal-*.json")).read_text())
    assert terminal["retained_tail"] is None
    assert terminal["source_end_offset"] == len(payload)
    cursor = 0
    for artifact in terminal["published"]:
        start, end = artifact["start_offset"], artifact["end_offset"]
        assert start <= cursor < end
        assert (tmp_path / artifact["file"]).read_bytes() == payload[start:end]
        cursor = end
    assert cursor == len(payload)
