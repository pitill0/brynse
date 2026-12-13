"""Bounded, offline acoustic recurrence evidence; never a content classifier."""

from dataclasses import dataclass
from itertools import groupby
from math import isfinite

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class AcousticRecurrence:
    start_seconds: float
    end_seconds: float
    repeat_start_seconds: float
    repeat_end_seconds: float
    matching_windows: int


def find_acoustic_recurrences(
    samples: NDArray[np.int16], *, threshold: float = 0.90
) -> tuple[AcousticRecurrence, ...]:
    """Find repeated spectral sequences in mono 16 kHz PCM, up to 15 minutes.

    Returned intervals are approximate identity evidence, not proof of jingles,
    alienness or exact boundaries. Dense/ambiguous matching abstains.
    """
    if not isfinite(threshold) or not 0.85 <= threshold <= 1:
        raise ValueError("invalid recurrence threshold")
    if samples.ndim != 1 or samples.dtype != np.dtype(np.int16):
        raise ValueError("expected mono int16 PCM")
    if len(samples) > 900 * 16000:
        raise ValueError("recurrence window exceeds 15 minutes")
    if len(samples) < 22 * 16000:
        return ()
    frames = samples[: len(samples) // 1600 * 1600].reshape(-1, 1600)
    edges = np.unique(np.rint(np.geomspace(3, 801, 33)).astype(int))
    shapes: list[NDArray[np.float64]] = []
    energies: list[NDArray[np.float64]] = []
    for i in range(0, len(frames), 256):
        a = frames[i : i + 256].astype(np.float64) / 32768
        power = np.abs(np.fft.rfft(a * np.hanning(1600), axis=1)) ** 2
        bands = np.stack(
            [power[:, lo:hi].sum(axis=1) for lo, hi in zip(edges[:-1], edges[1:], strict=True)],
            axis=1,
        )
        z = np.log(bands + 1e-8)
        shapes.append(z - z.mean(axis=1, keepdims=True))
        energies.append(np.sqrt(np.mean(a * a, axis=1)))
    z = np.concatenate(shapes)
    rms = np.concatenate(energies)
    starts = np.arange(0, len(z) - 15, 2)
    windows = np.stack([z[s : s + 16] for s in starts])
    windows -= windows.mean(axis=1, keepdims=True)
    vectors = windows.reshape(len(windows), -1).astype(np.float32)
    norm = np.linalg.norm(vectors, axis=1)
    valid = (norm > 1e-6) & np.array([np.mean(rms[s : s + 16] > 0.003) > 0.8 for s in starts])
    vectors /= np.maximum(norm[:, None], 1e-6)
    hits: dict[int, list[int]] = {}
    count = 0
    for i in range(0, len(vectors), 128):
        scores = vectors[i : i + 128] @ vectors.T
        left, right = np.where(scores >= threshold)
        left += i
        mask = (right - left >= 100) & valid[left] & valid[right]
        count += int(mask.sum())
        if count > 100_000:
            return ()
        for lo, hi in zip(left[mask], right[mask], strict=True):
            hits.setdefault(int(hi - lo), []).append(int(lo))
    candidates: list[AcousticRecurrence] = []
    for lag, indices in hits.items():
        for _, group in groupby(enumerate(sorted(set(indices))), lambda v: v[1] - v[0]):
            run = [v for _, v in group]
            if len(run) < 3:
                continue
            start, end, shift = run[0] * 0.2, run[-1] * 0.2 + 1.6, lag * 0.2
            candidates.append(AcousticRecurrence(start, end, start + shift, end + shift, len(run)))
    candidates.sort(key=lambda c: (-c.matching_windows, c.start_seconds, c.repeat_start_seconds))
    kept: list[AcousticRecurrence] = []
    for c in candidates:
        if any(
            abs(
                (c.repeat_start_seconds - c.start_seconds)
                - (k.repeat_start_seconds - k.start_seconds)
            )
            <= 0.4
            and min(c.end_seconds, k.end_seconds) - max(c.start_seconds, k.start_seconds)
            > 0.5 * (c.end_seconds - c.start_seconds)
            for k in kept
        ):
            continue
        kept.append(c)
        if len(kept) >= 1000:
            return ()
    return tuple(kept)
