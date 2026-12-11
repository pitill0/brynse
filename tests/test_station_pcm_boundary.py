import hashlib
import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from test_session import _boundary, _track

from brynse.buffer import EncodedAudioRingBuffer
from brynse.frames import IncrementalFrameTimeline
from brynse.integrations.radio.session import TrackTransition
from brynse.integrations.radio.session_output import SessionOutputWriter
from brynse.integrations.radio.station_publication import project_station_region


def run(*args):
    return subprocess.check_output(args, stderr=subprocess.PIPE)


def packets(path):
    if path.suffix == ".aac":
        data = path.read_bytes()
        result = []
        pos = 0
        while pos < len(data):
            h = data[pos : pos + 7]
            assert len(h) == 7 and h[0] == 255 and h[1] & 240 == 240
            size = ((h[3] & 3) << 11) | (h[4] << 3) | (h[5] >> 5)
            header = 7 if h[1] & 1 else 9
            assert size > header and pos + size <= len(data)
            result.append("SHA256:" + hashlib.sha256(data[pos + header : pos + size]).hexdigest())
            pos += size
        return result
    return [
        p["data_hash"]
        for p in json.loads(
            run(
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_packets",
                "-show_data_hash",
                "sha256",
                "-of",
                "json",
                str(path),
            )
        )["packets"]
    ]


def pcm(path):
    return run("ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "s16le", "-")


@pytest.mark.parametrize("codec", ["mp3", "aac"])
def test_pcm_boundary_contract(tmp_path, codec):
    raw = tmp_path / ("source.mp3" if codec == "mp3" else "source.aac")
    options = (
        ["-c:a", "libmp3lame", "-b:a", "128k", "-write_xing", "0", "-id3v2_version", "0"]
        if codec == "mp3"
        else ["-c:a", "aac", "-b:a", "128k", "-f", "adts"]
    )
    run(
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=733:sample_rate=44100:duration=8",
        *options,
        str(raw),
    )
    data = raw.read_bytes()
    timeline = IncrementalFrameTimeline(codec)
    timeline.feed(data)
    ring = EncodedAudioRingBuffer(len(data))
    ring.append(data)
    frames = timeline.frames
    assert frames[0].offset == 0
    a = _track("A", 0, 0.0)
    b = _track("B", frames[160].offset, frames[160].time_seconds)
    c = _track("C", frames[240].offset, frames[240].time_seconds)
    boundary = project_station_region(
        {"status": "proposal", "edges": [1.01, 3.99]}, _boundary(b), timeline, ring
    )
    assert boundary is not None
    out = tmp_path / "out"
    out.mkdir()
    writer = SessionOutputWriter(
        ingestor=SimpleNamespace(timeline=timeline, ring_buffer=ring),
        directory=out,
        codec=codec,
        source=ring,
        initial_offset=0,
    )
    writer.write_transition(TrackTransition(a, b, boundary))
    writer.write_transition(TrackTransition(b, c, _boundary(c)))
    ledger = writer.publication_coverage
    assert ledger is not None
    ledger.verify_complete(end_offset=frames[240].offset)
    assert [r.kind for r in ledger.published] == ["track", "unowned", "track"]
    assert writer.retained_start_offset == frames[240].offset
    joined = b""
    cuts = [0]
    for i, r in enumerate(ledger.published):
        part = tmp_path / f"part-{i}.{codec}"
        part.write_bytes(data[r.start : r.end])
        # ADTS packet payloads and MP3 frames are compared without container headers.
        expected, actual = packets(part), packets(r.path)
        ref, decoded = pcm(part), pcm(r.path)
        print(
            "REMUX_SEGMENT",
            codec,
            i,
            len(expected),
            len(actual),
            "packet_equal",
            expected == actual,
            "pcm_equal",
            ref == decoded,
            "pcm_bytes",
            len(ref),
            len(decoded),
        )
        assert expected == actual
        assert ref == decoded
        joined += decoded
        cuts.append(len(joined) // 2)
    prefix = tmp_path / f"prefix.{codec}"
    prefix.write_bytes(data[: frames[240].offset])
    continuous = pcm(prefix)
    assert len(joined) == len(continuous)
    delta = np.flatnonzero(
        np.frombuffer(joined, dtype="<i2") != np.frombuffer(continuous, dtype="<i2")
    )
    print(
        "CONTINUOUS_PCM",
        codec,
        "equal",
        joined == continuous,
        "bytes",
        len(joined),
        len(continuous),
        "different_samples",
        len(delta),
        "first_last",
        [int(delta[0]), int(delta[-1])] if len(delta) else [],
    )

    import math

    ref = np.frombuffer(continuous, dtype="<i2").astype(np.int32)
    observed = np.frombuffer(joined, dtype="<i2").astype(np.int32)
    error = observed - ref
    regions = []
    for i, (start, end) in enumerate(zip(cuts, cuts[1:], strict=False)):
        d = error[start:end]
        ix = np.flatnonzero(d)
        peak = int(np.max(np.abs(d)))
        rms = float(np.sqrt(np.mean(d.astype(np.float64) ** 2)))
        regions.append(
            dict(
                segment=i,
                changed=int(len(ix)),
                first_ms=float(ix[0] * 1000 / 44100) if len(ix) else None,
                last_ms=float(ix[-1] * 1000 / 44100) if len(ix) else None,
                peak=peak,
                rms=rms,
                peak_dbfs=20 * math.log10(peak / 32768) if peak else None,
            )
        )
    print("BOUNDARY_METRICS", codec, json.dumps(regions))
    # Alternative contract: decode once, partition exact samples, encode losslessly.
    restored = b""
    for i, (start, end) in enumerate(zip(cuts, cuts[1:], strict=False)):
        part = continuous[2 * start : 2 * end]
        raw_pcm = tmp_path / f"continuous-{i}.pcm"
        raw_pcm.write_bytes(part)
        lossless = tmp_path / f"continuous-{i}.flac"
        run(
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "s16le",
            "-ar",
            "44100",
            "-ac",
            "1",
            "-i",
            str(raw_pcm),
            "-c:a",
            "flac",
            str(lossless),
        )
        decoded = pcm(lossless)
        assert decoded == part
        restored += decoded
    assert restored == continuous
    print("LOSSLESS_PCM_GATE", codec, "PASS", hashlib.sha256(restored).hexdigest())
