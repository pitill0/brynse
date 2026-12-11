"""Bounded PCM feature extraction for acoustic membership observation.

This module describes acoustic content without assigning transition
ownership or exercising temporal/publication authority.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from brynse.models import DecodedPcm

_SAMPLE_RATE = 16000
_FFT_SIZE = 4096
_HOP_SAMPLES = 1600
_SMOOTH_FRAMES = 10
_MEL_BANDS = 32
_CHROMA_BANDS = 12
_FEATURE_COUNT = _CHROMA_BANDS + _MEL_BANDS
_MAX_CONTEXT_SECONDS = 90.0
_BATCH_FRAMES = 128
_EPSILON = 1e-12


@dataclass(frozen=True)
class PcmMembershipFeatures:
    """Feature vectors and absolute frame-center timestamps."""

    times_seconds: np.ndarray
    vectors: np.ndarray
    energy_db: np.ndarray

    @property
    def frame_count(self) -> int:
        return int(self.times_seconds.size)


def extract_membership_features(
    *,
    pcm: DecodedPcm,
    absolute_start_time_seconds: float,
) -> PcmMembershipFeatures:
    """Extract bounded chroma and log-mel membership features.

    The extractor accepts the existing mono signed-16-bit PCM contract
    at 16 kHz. Unsupported or excessive input is rejected explicitly.

    No padding, decoding, metadata interpretation, or boundary
    decisions are performed here.
    """
    if not math.isfinite(absolute_start_time_seconds) or absolute_start_time_seconds < 0:
        raise ValueError("invalid PCM start time")

    if pcm.sample_rate != _SAMPLE_RATE:
        raise ValueError("membership features require 16 kHz PCM")

    if pcm.sample_count > _MAX_CONTEXT_SECONDS * _SAMPLE_RATE:
        raise ValueError("membership PCM context exceeds limit")

    samples = np.frombuffer(pcm.data, dtype="<i2").astype(np.float64) / 32768.0

    if samples.size < _FFT_SIZE:
        return _freeze(
            np.empty(0, dtype=np.float64),
            np.empty((0, _FEATURE_COUNT), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    frame_count = 1 + (samples.size - _FFT_SIZE) // _HOP_SAMPLES

    frequencies = np.fft.rfftfreq(
        _FFT_SIZE,
        d=1.0 / _SAMPLE_RATE,
    )

    window = np.hanning(_FFT_SIZE)

    chroma = np.zeros(
        (frame_count, _CHROMA_BANDS),
        dtype=np.float64,
    )
    logmel = np.zeros(
        (frame_count, _MEL_BANDS),
        dtype=np.float64,
    )
    energy = np.zeros(frame_count, dtype=np.float64)

    chroma_valid = (frequencies > 55) & (frequencies < 5000)

    pitch_classes = (
        np.round(12 * np.log2(frequencies[chroma_valid] / 440.0)) % _CHROMA_BANDS
    ).astype(int)

    chroma_masks = tuple(pitch_classes == index for index in range(_CHROMA_BANDS))

    low_mel = _hz_to_mel(60.0)
    high_mel = _hz_to_mel(_SAMPLE_RATE / 2.0)

    edges = 700.0 * (
        10.0
        ** (
            np.linspace(
                low_mel,
                high_mel,
                _MEL_BANDS + 2,
            )
            / 2595.0
        )
        - 1.0
    )

    mel_masks = tuple(
        (frequencies >= low) & (frequencies < high)
        for low, high in zip(edges[:-2], edges[2:], strict=True)
    )

    sample_indices = np.arange(_FFT_SIZE)

    for first in range(0, frame_count, _BATCH_FRAMES):
        last = min(first + _BATCH_FRAMES, frame_count)

        starts: np.ndarray = np.arange(first, last) * _HOP_SAMPLES

        indices = starts[:, None] + sample_indices[None, :]

        frames = samples[indices]

        power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2

        chroma_power = power[:, chroma_valid]

        for index, mask in enumerate(chroma_masks):
            chroma[first:last, index] = np.sqrt(chroma_power[:, mask].sum(axis=1))

        for index, mask in enumerate(mel_masks):
            logmel[first:last, index] = np.log10(power[:, mask].sum(axis=1) + 1e-10)

        energy[first:last] = 10.0 * np.log10(power.sum(axis=1) + _EPSILON)

    chroma = _smooth(chroma)
    logmel = _smooth(logmel)

    chroma = _normalize(chroma)

    logmel -= logmel.mean(axis=1, keepdims=True)
    logmel = _normalize(logmel)

    vectors = np.hstack((chroma, logmel)) / np.sqrt(2.0)

    # Silence must not become positive identity evidence.
    silent = energy <= -119.0
    vectors[silent] = 0.0

    times = (
        absolute_start_time_seconds
        + (np.arange(frame_count) * _HOP_SAMPLES + _FFT_SIZE / 2.0) / _SAMPLE_RATE
    )

    return _freeze(times, vectors, energy)


def _hz_to_mel(frequency: float) -> float:
    return float(2595.0 * np.log10(1.0 + frequency / 700.0))


def _normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(
        values,
        axis=1,
        keepdims=True,
    )

    return values / (norms + _EPSILON)


def _smooth(values: np.ndarray) -> np.ndarray:
    # Preserve the frame count even for very short inputs.
    width = min(_SMOOTH_FRAMES, values.shape[0])

    if width <= 1:
        return values.copy()

    kernel = np.ones(width, dtype=np.float64) / width

    numerator = np.apply_along_axis(
        lambda column: np.convolve(column, kernel, mode="same"),
        0,
        values,
    )

    weights = np.convolve(
        np.ones(values.shape[0], dtype=np.float64),
        kernel,
        mode="same",
    )

    # Do not let zero padding bias edge normalization.
    return numerator / weights[:, None]


def _freeze(
    times: np.ndarray,
    vectors: np.ndarray,
    energy: np.ndarray,
) -> PcmMembershipFeatures:
    times.setflags(write=False)
    vectors.setflags(write=False)
    energy.setflags(write=False)

    return PcmMembershipFeatures(
        times_seconds=times,
        vectors=vectors,
        energy_db=energy,
    )
