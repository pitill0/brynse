import json
import os
from pathlib import Path

import pytest
from test_station_real_remux import packets, run

from brynse.frames import IncrementalFrameTimeline
from brynse.integrations.radio.runner import RippingRunConfig, RippingRunError, RippingRunner
from brynse.integrations.radio.station_provision import provision
from brynse.source import BinaryIOStreamSource


@pytest.mark.parametrize("codec", ["mp3", "aac"])
@pytest.mark.parametrize("termination", ["complete", "eof", "stop", "disconnect"])
def test_station_runner_stream(tmp_path, monkeypatch, experiment, codec, termination):
    url = "https://example.invalid/station164"
    root = tmp_path / "refs"
    review_dir = os.environ.get("BRYNSE_REVIEW_147")
    if not review_dir:
        pytest.skip("historical WAVs not supplied")
    review = Path(review_dir)
    provision(root, url, review / "R01.wav", (29.9, 45.8), (5, 15), "review147", reviewed=True)
    for name in (
        "BRYNSE_EXCLUSION_GATE",
        "BRYNSE_UNCERTAIN_PAD",
        "BRYNSE_BOUNDARY_AUTHORITY",
        "BRYNSE_HARD_CUT_AUTHORITY",
    ):
        experiment.unset(name, raising=False)
    for name, value in {
        "BRYNSE_BOUNDARY_SHADOW": "1",
        "BRYNSE_BOUNDARY_SETTLE": "42",
        "BRYNSE_STATION_PAIR_PUBLICATION": "1",
        "BRYNSE_STATION_SHADOW_DIR": str(root),
    }.items():
        experiment.set(name, value)
    encoded = tmp_path / f"source.{codec}"
    options = (
        ["-c:a", "libmp3lame", "-b:a", "128k", "-write_xing", "0", "-id3v2_version", "0"]
        if codec == "mp3"
        else ["-c:a", "aac", "-b:a", "128k", "-f", "adts"]
    )
    run(
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(review / "R02.wav"),
        "-ar",
        "44100",
        *options,
        str(encoded),
    )
    data = encoded.read_bytes()
    timeline = IncrementalFrameTimeline(codec)
    timeline.feed(data)
    interval = 1024

    def offset(t):
        return min(timeline.frames, key=lambda f: abs(f.time_seconds - t)).offset

    events = {
        interval: "A",
        round(offset(30) / interval) * interval: "X",
        round(offset(46.4) / interval) * interval: "B",
    }
    end = len(data) if termination == "complete" else offset(39)
    clean = data[:end]
    wire = bytearray()
    for pos in range(0, len(clean), interval):
        chunk = clean[pos : pos + interval]
        wire.extend(chunk)
        if len(chunk) == interval:
            title = events.get(pos + interval)
            if title is None:
                wire.append(0)
            else:
                block = f"StreamTitle='{title}';".encode()
                count = (len(block) + 15) // 16
                wire.append(count)
                wire.extend(block.ljust(count * 16, b"\0"))
    output = tmp_path / "out"
    metadata = []

    class Stream:
        cursor = 0
        closed = False

        def read(self, size=-1):
            if self.cursor < len(wire):
                chunk = bytes(wire[self.cursor : self.cursor + min(size, 4093)])
                self.cursor += len(chunk)
                return chunk
            if termination == "stop":
                runner.stop()
                raise OSError("requested stop")
            if termination == "disconnect":
                raise OSError("injected disconnect")
            return b""

        def close(self):
            self.closed = True

    stream = Stream()
    runner = RippingRunner(
        RippingRunConfig(
            experimental_profile=experiment.profile,
            url=url,
            output_directory=output,
            codec=codec,
            transient_exclusion=False,
        ),
        stream_opener=lambda url: BinaryIOStreamSource(
            stream,
            metadata={
                "icy-metaint": str(interval),
                "Content-Type": "audio/mpeg" if codec == "mp3" else "audio/aac",
            },
        ),
    )
    if termination == "disconnect":
        with pytest.raises(RippingRunError, match="injected disconnect"):
            runner.run(on_metadata=metadata.append)
        chunks = sorted((output / ".brynse-spool").glob("*.chunk"))
        assert chunks and b"".join(p.read_bytes() for p in chunks) == clean
        assert not list(output.glob("brynse-provenance-*.json"))
    else:
        result = runner.run(on_metadata=metadata.append)
        assert result.stopped == (termination == "stop")
        records = list(output.glob("brynse-terminal-*.json"))
        assert len(records) == 1
        record = json.loads(records[0].read_text())
        assert record["source_end_offset"] == len(clean)
        assert record["retained_tail"] is None
        cursor = 0
        for i, item in enumerate(record["published"]):
            start, end = item["start_offset"], item["end_offset"]
            assert start == cursor and end > start
            path = output / item["file"]
            if path.suffix == ".bin":
                assert path.read_bytes() == clean[start:end]
            else:
                part = tmp_path / f"part-{i}.{codec}"
                part.write_bytes(clean[start:end])
                assert packets(part) == packets(path)
            cursor = end
        assert cursor == len(clean)
        provenance = [json.loads(p.read_text()) for p in output.glob("brynse-provenance-*.json")]
        if termination == "complete":
            assert (
                len(provenance) == 1 and provenance[0]["decision_origin"] == "station-region-pair"
            )
            assert [r["kind"] for r in record["published"]] == ["track", "unowned", "unowned"]
            cuts = [
                next(f.time_seconds for f in timeline.frames if f.offset == r["end_offset"])
                for r in record["published"][:2]
            ]
            assert abs(cuts[0] - 29.9) < 1 and abs(cuts[1] - 45.8) < 1
            print("RUNNER_PAIR", codec, cuts)
        else:
            assert not provenance
            assert len(record["published"]) == 1
        assert not list((output / ".brynse-spool").glob("*.chunk"))
    assert stream.closed
    assert [m.title for m in metadata] == (
        ["A", "X", "B"] if termination == "complete" else ["A", "X"]
    )
    print("RUNNER_TERMINATION", codec, termination, len(clean))
