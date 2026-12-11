"""Bounded matching of explicitly enrolled acoustic fragments, not content labels."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TemplateMatch:
    start_seconds: float
    end_seconds: float
    similarity: float


def _shape(samples: NDArray[np.int16]) -> NDArray[np.float64]:
    if samples.ndim != 1 or samples.dtype != np.dtype(np.int16):
        raise ValueError("expected mono int16 PCM")
    frames = samples[: len(samples) // 1600 * 1600].reshape(-1, 1600)
    edges = np.unique(np.rint(np.geomspace(3, 801, 33)).astype(int))
    chunks: list[NDArray[np.float64]] = []
    for i in range(0, len(frames), 256):
        audio = frames[i : i + 256].astype(np.float64) / 32768
        power = np.abs(np.fft.rfft(audio * np.hanning(1600), axis=1)) ** 2
        bands = np.stack(
            [power[:, lo:hi].sum(axis=1) for lo, hi in zip(edges[:-1], edges[1:], strict=True)],
            axis=1,
        )
        shape = np.log(bands + 1e-8)
        shape -= shape.mean(axis=1, keepdims=True)
        shape[np.sqrt(np.mean(audio * audio, axis=1)) <= 0.003] = 0
        chunks.append(shape)
    if not chunks:
        return np.empty((0, len(edges) - 1), dtype=np.float64)
    return np.concatenate(chunks)


def match_template(
    template: NDArray[np.int16], samples: NDArray[np.int16], *, threshold: float = 0.90
) -> tuple[TemplateMatch, ...]:
    """Find approximate matches to a 2–15 s known fragment in up to 15 min PCM."""
    if not isfinite(threshold) or not 0.85 <= threshold <= 1:
        raise ValueError("invalid threshold")
    if not 32000 <= len(template) <= 240000 or len(samples) > 14400000:
        raise ValueError("invalid template or search duration")
    reference = _shape(template)
    search = _shape(samples)
    count = len(reference)
    if np.count_nonzero(np.linalg.norm(reference, axis=1)) < 0.8 * count:
        return ()
    vector = reference.ravel()
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-6 or len(search) < count:
        return ()
    hits: list[TemplateMatch] = []
    for i in range(len(search) - count + 1):
        block = search[i : i + count].ravel()
        denominator = norm * float(np.linalg.norm(block))
        if denominator <= 1e-6:
            continue
        score = float(np.dot(vector, block) / denominator)
        if score >= threshold:
            hits.append(TemplateMatch(i / 10, (i + count) / 10, min(1.0, score)))
            if len(hits) > 1000:
                return ()
    hits.sort(key=lambda hit: (-hit.similarity, hit.start_seconds))
    selected: list[TemplateMatch] = []
    for hit in hits:
        if any(abs(hit.start_seconds - old.start_seconds) < count / 10 for old in selected):
            continue
        selected.append(hit)
    return tuple(sorted(selected, key=lambda hit: hit.start_seconds))
