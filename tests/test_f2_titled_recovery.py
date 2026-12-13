"""B1: a tiny titled range must not abort the remaining radio session."""

import io
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
from test_station_real_remux import packets

from brynse.frames import IncrementalFrameTimeline
from brynse.integrations.radio.models import TrackCandidate
from brynse.integrations.radio.orchestrator import BoundaryResolution
from brynse.integrations.radio.runner import RippingRunConfig, RippingRunner
from brynse.models import SplitDecision, SplitKind, TemporalSplitDecision, TemporalSplitKind
from brynse.source import BinaryIOStreamSource


@pytest.mark.parametrize("codec,reject", [("mp3", False), ("mp3", True), ("aac", True)])
def test_titled_frame_and_positive_exit_preserve_full_runner_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codec: str, reject: bool
) -> None:
    for key, value in {
        "BRYNSE_EXCLUSION_GATE": "pad",
        "BRYNSE_UNCERTAIN_PAD": "1",
        "BRYNSE_BOUNDARY_SHADOW": "1",
        "BRYNSE_STATION_PAIR_PUBLICATION": "1",
        "BRYNSE_SPEECH_AUTHORITY": "1",
        "BRYNSE_SPEECH_PYTHON": "/bin/sh",
        "BRYNSE_SPEECH_WORKER": "/not/a/worker",
    }.items():
        monkeypatch.setenv(key, value)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or shutil.which("ffprobe") is None:
        pytest.skip("FFmpeg/FFprobe unavailable")
    options = (
        ["-c:a", "libmp3lame", "-b:a", "128k", "-write_xing", "0", "-id3v2_version", "0"]
        if codec == "mp3"
        else ["-c:a", "aac", "-b:a", "128k", "-f", "adts"]
    )
    raw = tmp_path / f"input.{codec}"
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=733:sample_rate=44100:duration=66",
            *options,
            str(raw),
        ],
        check=True,
        timeout=60,
    )
    data = raw.read_bytes()
    timeline = IncrementalFrameTimeline(codec)
    timeline.feed(data)
    frames = timeline.frames
    assert frames[0].offset == 0
    cuts = {"B": frames[1], "C": min(frames, key=lambda f: abs(f.time_seconds - 25))}

    class Resolver:
        def resolve_boundary(self, *, track: TrackCandidate, timeline, ring_buffer):
            frame = cuts[track.title]
            return BoundaryResolution(
                track=track,
                match=None,
                relation=None,
                temporal=TemporalSplitDecision(
                    kind=TemporalSplitKind.HARD_CUT,
                    incoming_start_seconds=frame.time_seconds,
                    outgoing_end_seconds=frame.time_seconds,
                ),
                split=SplitDecision(
                    kind=SplitKind.HARD_CUT,
                    outgoing_end=frame.offset,
                    incoming_start=frame.offset,
                ),
                decision_origin="test:forced-mapped-boundary",
            )

    monkeypatch.setattr(RippingRunner, "_build_orchestrator", lambda *a, **kw: Resolver())
    # Exercise the actual process path with a positive exit and an arbitrary
    # diagnostic, independently of the installed FFmpeg version.
    calls = tmp_path / "ffmpeg-calls.txt"
    if reject:
        fake = tmp_path / "ffmpeg"
        fake.write_text(
            "#!/bin/sh\n"
            f"printf '%s\\n' called >> {shlex.quote(str(calls))}\n"
            "printf '%s\\n' 'Error opening input: Invalid argument' >&2\n"
            "exit 1\n"
        )
        fake.chmod(0o700)
        monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ.get('PATH', os.defpath)}")
    interval = 1024
    titles = {interval: "A", round(frames[460].offset / interval) * interval: "B"}
    titles[round(cuts["C"].offset / interval) * interval] = "C"
    wire = bytearray()
    for pos in range(0, len(data), interval):
        chunk = data[pos : pos + interval]
        wire.extend(chunk)
        if len(chunk) == interval:
            title = titles.get(pos + interval)
            if title is None:
                wire.append(0)
            else:
                metadata = f"StreamTitle='{title}';".encode()
                count = (len(metadata) + 15) // 16
                wire.append(count)
                wire.extend(metadata.ljust(count * 16, b"\0"))
    stream = io.BytesIO(wire)
    output = tmp_path / "out"
    runner = RippingRunner(
        RippingRunConfig(
            url="https://example.invalid/b1",
            output_directory=output,
            codec=codec,
        ),
        stream_opener=lambda url: BinaryIOStreamSource(
            stream,
            metadata={
                "Content-Type": "audio/mpeg" if codec == "mp3" else "audio/aac",
                "icy-metaint": str(interval),
            },
        ),
    )
    tracks = []
    result = runner.run(on_track_written=tracks.append)
    assert not result.stopped and stream.closed
    assert len(tracks) == (0 if reject else 1)
    if reject:
        assert calls.read_text().splitlines() == ["called"] * (1 if codec == "mp3" else 2)
    receipts = [json.loads(p.read_text()) for p in output.glob("brynse-provenance-*.json")]
    receipts.sort(key=lambda r: r["outgoing"]["start_offset"])
    assert [r["outgoing_label"] for r in receipts] == ["A", "B"]
    assert receipts[0]["outgoing_recovered"] is True
    assert bool(receipts[1].get("outgoing_recovered")) == reject
    terminal = list(output.glob("brynse-terminal-*.json"))
    assert len(terminal) == 1
    record = json.loads(terminal[0].read_text())
    assert record["source_end_offset"] == len(data)
    assert record["retained_tail"] is None
    assert [r["kind"] for r in record["published"]] == [
        "recovery",
        "recovery" if reject else "track",
        "unowned",
    ]
    cursor = 0
    for i, region in enumerate(record["published"]):
        start, end = region["start_offset"], region["end_offset"]
        assert start == cursor < end
        path = output / region["file"]
        if path.suffix == ".bin":
            assert path.read_bytes() == data[start:end]
        else:
            expected = tmp_path / f"expected-{i}.{codec}"
            expected.write_bytes(data[start:end])
            assert packets(path) == packets(expected)
        cursor = end
    assert cursor == len(data)
    assert not list((output / ".brynse-spool").glob("*.chunk"))
