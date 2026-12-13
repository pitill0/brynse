"""Experimental station-material evidence; never changes publication decisions.

Spectral kernel ported from research iteration 135; authority contract from 129.
Inputs are explicitly resampled mono PCM at 3150 Hz by the caller.
"""

import hashlib
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np

SPEEDS = tuple(1 + k * 0.01 for k in range(-2, 3))


class SpectralHit(TypedDict):
    start: int
    end: int
    score: float
    speed: float
    raw_start: NotRequired[int]
    raw_end: NotRequired[int]


def stretch(a: np.ndarray, speed: float) -> np.ndarray:
    return np.interp(np.arange(0, len(a) - 1, speed), np.arange(len(a)), a)


def spectral_features(a: np.ndarray, rate: int) -> tuple[np.ndarray, int]:
    hop = max(1, round(0.01 * rate))
    win = max(16, round(0.08 * rate))
    if len(a) < win:
        return np.empty((0, 24)), hop
    frames = np.lib.stride_tricks.sliding_window_view(a, win)[::hop]
    frames = frames - frames.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(frames * np.hanning(win), n=512, axis=1)) ** 2
    freq = np.fft.rfftfreq(512, 1 / rate)
    edges = np.geomspace(65, min(1450, rate * 0.47), 25)
    bands = np.stack(
        [
            power[:, (freq >= lo) & (freq < hi)].sum(axis=1)
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        ],
        axis=1,
    )
    peak = bands.max(axis=1, keepdims=True)
    z = np.log1p(100 * bands / np.maximum(peak, 1e-20))
    z -= z.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    return z / np.maximum(norms, 1e-12), hop


def spectral_scores(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = len(a)
    if n == 0 or len(b) < n:
        return np.empty(0)
    size = 1 << (len(b) + n - 2).bit_length()
    c = np.fft.irfft(
        np.sum(np.fft.rfft(b, size, axis=0) * np.fft.rfft(a[::-1], size, axis=0), axis=1), size
    )[n - 1 : len(b)]
    energy = np.r_[0.0, np.cumsum(np.sum(b * b, axis=1))]
    den = np.sqrt(np.sum(a * a) * np.maximum(energy[n:] - energy[:-n], 0))
    return np.divide(c, den, out=np.zeros_like(c), where=den > 1e-9)


def scan_bank(
    a: np.ndarray, b: np.ndarray, threshold: float, rate: int, protect: bool = False
) -> list[SpectralHit]:
    bf, hop = spectral_features(b, rate)
    candidates: list[SpectralHit] = []
    for speed in SPEEDS:
        t = stretch(a, speed)
        af, _ = spectral_features(t, rate)
        scores = spectral_scores(af, bf)
        for k in np.flatnonzero(scores >= threshold):
            start = int(k) * hop
            end = start + len(t)
            if end <= len(b):
                candidates.append(
                    {"start": start, "end": end, "score": float(scores[k]), "speed": speed}
                )
    hits: list[SpectralHit] = []
    for h in sorted(candidates, key=lambda h: (-h["score"], abs(h["speed"] - 1), h["start"])):
        if any(min(h["end"], z["end"]) > max(h["start"], z["start"]) for z in hits):
            continue
        h["raw_start"], h["raw_end"] = h["start"], h["end"]
        margin = round(0.04 * rate)
        h["start"] = max(0, h["start"] - margin) if protect else h["start"] + margin
        h["end"] = min(len(b), h["end"] + margin) if protect else h["end"] - margin
        if h["start"] < h["end"]:
            hits.append(h)
    return sorted(hits, key=lambda h: h["start"])


def fp(a: np.ndarray, rate: int) -> str:
    return hashlib.sha256(
        str(rate).encode() + b":" + np.asarray(a, dtype="<f8").tobytes()
    ).hexdigest()


RATE = 3150


@dataclass(frozen=True)
class MaterialEvidence:
    start: int
    end: int
    score: float
    verdict: str


def observe_material(
    db: Path,
    station: str,
    identity: str,
    template: np.ndarray,
    pcm: np.ndarray,
    protected: tuple[tuple[int, int], ...] = (),
) -> tuple[MaterialEvidence, ...]:
    """Return diagnostics only. Missing or invalid authority never grants approval."""
    if not station or not identity:
        return ()
    for signal, maximum in ((template, 30), (pcm, 90)):
        if (
            signal.ndim != 1
            or not 1 <= len(signal) <= maximum * RATE
            or not np.isfinite(signal).all()
            or np.max(np.abs(signal.astype(float))) > 32768
        ):
            return ()
    if len(template) < RATE or len(template) > len(pcm):
        return ()
    if any(
        not all(math.isfinite(x) for x in (a, b)) or not 0 <= a < b <= len(pcm)
        for a, b in protected
    ):
        return ()
    if not db.is_file():
        return ()
    try:
        with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
            row = conn.execute(
                "SELECT fingerprint,state,provenance FROM authority WHERE station=? AND identity=?",
                (station, identity),
            ).fetchone()
    except (sqlite3.Error, OSError):
        return ()
    finally:
        if "conn" in locals():
            conn.close()
    fingerprint = fp(template, RATE)
    verdict = (
        "unknown" if row is None else "fingerprint_mismatch" if row[0] != fingerprint else row[1]
    )
    if verdict not in ("verified", "unknown", "revoked", "protected", "fingerprint_mismatch"):
        verdict = "unknown"
    if verdict == "verified" and not row[2]:
        verdict = "unknown"
    results = []
    for h in scan_bank(template.astype(float), pcm.astype(float), 0.92, RATE):
        a, b = h["start"], h["end"]
        state = verdict
        if state == "verified":
            state = "conflict" if any(min(b, v) > max(a, u) for u, v in protected) else "propose"
        results.append(MaterialEvidence(a, b, h["score"], state))
    return tuple(results)


def observe_with_music_protection(
    db: Path,
    station: str,
    identity: str,
    template: np.ndarray,
    pcm: np.ndarray,
    music_templates: tuple[np.ndarray, ...],
) -> tuple[MaterialEvidence, ...]:
    """Shadow-only: no proposals without a supplied protected reference bank."""
    if not music_templates or len(music_templates) > 32:
        return ()
    if pcm.ndim != 1 or not 1 <= len(pcm) <= 90 * RATE or not np.isfinite(pcm).all():
        return ()
    protected = []
    for music in music_templates:
        if (
            music.ndim != 1
            or not RATE <= len(music) <= min(30 * RATE, len(pcm))
            or not np.isfinite(music).all()
            or np.max(np.abs(music.astype(float))) > 32768
        ):
            return ()
        for hit in scan_bank(music.astype(float), pcm.astype(float), 0.88, RATE, protect=True):
            protected.append((hit["start"], hit["end"]))
    return observe_material(db, station, identity, template, pcm, tuple(protected))
