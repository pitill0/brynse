"""Process status, not diagnostic text, governs raw recovery eligibility."""

import shutil
import subprocess
from pathlib import Path

import pytest

from brynse.frames import parse_mp3_frames
from brynse.output import (
    Mp3SegmentFinalizer,
    SegmentFinalizeError,
    SegmentRemuxError,
    _remux_failure,
)

_REJECTED = (
    "[mp3 @ 0xabc] Failed to find two consecutive MPEG audio frames.\n"
    "[in#0 @ 0xdef] Error opening input: Invalid data found when processing input\n"
    "Error opening input file pipe:0.\n"
    "Error opening input files: Invalid data found when processing input"
)


@pytest.mark.parametrize("codec", ["MP3", "AAC"])
@pytest.mark.parametrize("code", [1, 183, 234])
@pytest.mark.parametrize(
    "diagnostic",
    [
        _REJECTED,
        "Error opening input: Invalid argument",
        "No space left on device",
        "Permission denied",
        "Unknown encoder",
        "",
        _REJECTED + "\nError writing trailer: Input/output error",
    ],
)
def test_positive_exit_permits_raw_recovery(codec: str, code: int, diagnostic: str) -> None:
    error = _remux_failure(codec, code, diagnostic)
    assert isinstance(error, SegmentRemuxError)
    assert diagnostic in str(error)


@pytest.mark.parametrize("code", [-9, -15, 0])
@pytest.mark.parametrize("diagnostic", [_REJECTED, "Error opening input: Invalid argument", ""])
def test_nonpositive_failure_is_fatal(code: int, diagnostic: str) -> None:
    assert type(_remux_failure("MP3", code, diagnostic)) is SegmentFinalizeError


def test_real_single_mp3_frame_rejection(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg unavailable")
    source = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-b:a",
            "128k",
            "-f",
            "mp3",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
        timeout=30,
    ).stdout
    frames = parse_mp3_frames(source)
    frame = frames[10]
    data = source[frame.offset : frame.offset + frame.length]
    finalizer = Mp3SegmentFinalizer(ffmpeg_binary=ffmpeg, timeout_seconds=30)
    with pytest.raises(SegmentRemuxError):
        finalizer.finalize(data)
    target = tmp_path / "single.mp3"
    with pytest.raises(SegmentRemuxError):
        finalizer.finalize_stream(chunks=iter((data,)), output_path=target)
    assert not target.exists()
    second = frames[11]
    assert finalizer.finalize(source[frame.offset : second.offset + second.length])
