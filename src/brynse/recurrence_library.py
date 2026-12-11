"""Explicit, station-scoped enrollment of immutable PCM references."""

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from brynse.recurrence_template import match_template

_MAX_BYTES = 480000


def _station_dir(root: Path, station: str) -> Path:
    if not station.strip() or len(station) > 1024:
        raise ValueError("invalid station identifier")
    return root / hashlib.sha256(station.encode("utf-8")).hexdigest()


def enroll(root: Path, station: str, pcm: NDArray[np.int16]) -> str:
    """Store a caller-approved reference; never infer its semantic label."""
    if pcm.ndim != 1 or pcm.dtype != np.dtype(np.int16):
        raise ValueError("expected mono int16 PCM")
    if not 32000 <= len(pcm) <= 240000 or not match_template(pcm, pcm):
        raise ValueError("invalid or inactive reference")
    raw = pcm.astype("<i2", copy=False).tobytes()
    digest = hashlib.sha256(raw).hexdigest()
    directory = _station_dir(root, station)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = directory / (digest + ".pcm")
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
            try:
                os.link(temporary, target)
            except FileExistsError:
                load_reference(root, station, digest)
        finally:
            temporary.unlink(missing_ok=True)
    return digest


def load_reference(root: Path, station: str, digest: str) -> NDArray[np.int16]:
    """Load only a bounded, hash-verified reference from the requested station."""
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid reference identifier")
    path = _station_dir(root, station) / (digest + ".pcm")
    with path.open("rb") as handle:
        raw = handle.read(_MAX_BYTES + 1)
    if not 64000 <= len(raw) <= _MAX_BYTES or len(raw) % 2:
        raise ValueError("invalid stored reference size")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("stored reference checksum mismatch")
    return np.frombuffer(raw, dtype="<i2").astype(np.int16, copy=False)
