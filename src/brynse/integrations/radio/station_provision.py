"""Explicit operator-reviewed station enrollment."""

from __future__ import annotations

import argparse
import hashlib
import math
import sqlite3
import tempfile
import wave
from pathlib import Path

from brynse.integrations.radio.station_shadow import resample
from brynse.station_material import RATE, fp


def provision(
    root: Path,
    url: str,
    source: Path,
    station_range: tuple[float, float],
    music_range: tuple[float, float],
    provenance: str,
    *,
    reviewed: bool = False,
    ffmpeg: str = "ffmpeg",
) -> Path:
    if not reviewed or not provenance.strip() or not url.strip():
        raise ValueError("explicit review, URL and provenance required")
    if not all(math.isfinite(v) for v in (*station_range, *music_range)):
        raise ValueError("nonfinite interval")
    ranges = [(round(a * 16000), round(b * 16000)) for a, b in (station_range, music_range)]
    with wave.open(str(source), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError("expected 16 kHz mono signed 16-bit WAV")
        for start, end in ranges:
            if not 0 <= start < end <= wav.getnframes() or not 16000 <= end - start <= 480000:
                raise ValueError("reference must contain 1–30 seconds of available audio")
        if max(ranges[0][0], ranges[1][0]) < min(ranges[0][1], ranges[1][1]):
            raise ValueError("overlapping intervals")
        raw: list[bytes] = []
        for start, end in ranges:
            wav.setpos(start)
            data = wav.readframes(end - start)
            if len(data) != (end - start) * 2:
                raise ValueError("truncated WAV")
            raw.append(data)
    if raw[0] == raw[1] or any(not any(data) for data in raw):
        raise ValueError("identical or empty reference")
    key = hashlib.sha256(url.encode()).hexdigest()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = root / key
    lock = root / (key + ".enroll-lock")
    lock.mkdir(mode=0o700)
    try:
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        with tempfile.TemporaryDirectory(dir=root, prefix=".enroll-") as temp:
            folder = Path(temp) / "station"
            folder.mkdir(mode=0o700)
            (folder / "station.pcm").write_bytes(raw[0])
            (folder / "music.pcm").write_bytes(raw[1])
            fingerprint = fp(resample(raw[0], ffmpeg), RATE)
            conn = sqlite3.connect(folder / "authority.sqlite")
            try:
                with conn:
                    conn.execute(
                        "CREATE TABLE authority(station TEXT,identity TEXT, "
                        "fingerprint TEXT,state TEXT,provenance TEXT, "
                        "PRIMARY KEY(station,identity))"
                    )
                    conn.execute(
                        "INSERT INTO authority VALUES(?,?,?,?,?)",
                        ("sha256:" + key, "station", fingerprint, "verified", provenance),
                    )
            finally:
                conn.close()
            folder.rename(target)
    finally:
        lock.rmdir()
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--station", nargs=2, type=float, required=True)
    parser.add_argument("--music", nargs=2, type=float, required=True)
    parser.add_argument("--provenance", required=True)
    parser.add_argument("--reviewed", action="store_true", required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    a = parser.parse_args()
    print(
        provision(
            a.root,
            a.url,
            a.wav,
            (a.station[0], a.station[1]),
            (a.music[0], a.music[1]),
            a.provenance,
            reviewed=a.reviewed,
            ffmpeg=a.ffmpeg,
        )
    )


if __name__ == "__main__":
    main()
