"""Autonomous contracts for acoustic membership feature extraction."""

from __future__ import annotations

import numpy as np
import pytest

from brynse.models import DecodedPcm
from brynse.pcm_membership import extract_membership_features


def _pcm(
    samples: np.ndarray,
    *,
    rate: int = 16000,
) -> DecodedPcm:
    return DecodedPcm(
        sample_rate=rate,
        channels=1,
        sample_width_bytes=2,
        data=np.asarray(samples, dtype="<i2").tobytes(),
    )


def _tone(
    frequency: float,
    *,
    seconds: float = 3.0,
    amplitude: float = 12000.0,
) -> DecodedPcm:
    times = np.arange(round(seconds * 16000)) / 16000
    return _pcm(amplitude * np.sin(2.0 * np.pi * frequency * times))


def test_feature_shapes_and_absolute_timestamps() -> None:
    result = extract_membership_features(
        pcm=_tone(440),
        absolute_start_time_seconds=123.0,
    )

    assert result.frame_count == 28
    assert result.vectors.shape == (28, 44)
    assert result.energy_db.shape == (28,)
    assert result.times_seconds[0] == pytest.approx(123.128)

    np.testing.assert_allclose(
        np.diff(result.times_seconds),
        0.1,
    )


def test_features_are_finite_and_normalized() -> None:
    result = extract_membership_features(
        pcm=_tone(440),
        absolute_start_time_seconds=0.0,
    )

    assert np.isfinite(result.vectors).all()
    assert np.isfinite(result.energy_db).all()

    norms = np.linalg.norm(result.vectors, axis=1)

    assert np.all(norms <= 1.0 + 1e-9)
    assert np.all(norms > 0.99)


def test_same_tone_has_stable_membership_features() -> None:
    result = extract_membership_features(
        pcm=_tone(440),
        absolute_start_time_seconds=0.0,
    )

    similarity = result.vectors @ result.vectors.T

    assert float(similarity.min()) > 0.95


def test_distinct_tones_have_different_membership() -> None:
    first = extract_membership_features(
        pcm=_tone(440),
        absolute_start_time_seconds=0.0,
    )

    second = extract_membership_features(
        pcm=_tone(1000),
        absolute_start_time_seconds=0.0,
    )

    similarity = first.vectors @ second.vectors.T

    assert float(similarity.max()) < 0.8


def test_silence_has_no_identity_evidence() -> None:
    result = extract_membership_features(
        pcm=_pcm(np.zeros(48000)),
        absolute_start_time_seconds=0.0,
    )

    assert result.frame_count == 28
    assert np.isfinite(result.energy_db).all()
    assert np.count_nonzero(result.vectors) == 0


@pytest.mark.parametrize("samples", [0, 1, 4095])
def test_insufficient_samples_return_empty_features(
    samples: int,
) -> None:
    result = extract_membership_features(
        pcm=_pcm(np.zeros(samples)),
        absolute_start_time_seconds=0.0,
    )

    assert result.frame_count == 0
    assert result.vectors.shape == (0, 44)
    assert result.energy_db.shape == (0,)


def test_exactly_one_frame_is_supported() -> None:
    result = extract_membership_features(
        pcm=_tone(440, seconds=4096 / 16000),
        absolute_start_time_seconds=0.0,
    )

    assert result.frame_count == 1
    assert result.vectors.shape == (1, 44)
    assert np.isfinite(result.vectors).all()


@pytest.mark.parametrize("rate", [8000, 44100, 48000])
def test_unsupported_sample_rates_are_rejected(
    rate: int,
) -> None:
    with pytest.raises(ValueError, match="16 kHz"):
        extract_membership_features(
            pcm=_pcm(np.zeros(4096), rate=rate),
            absolute_start_time_seconds=0.0,
        )


@pytest.mark.parametrize(
    "start",
    [-1.0, float("nan"), float("inf")],
)
def test_invalid_absolute_start_is_rejected(
    start: float,
) -> None:
    with pytest.raises(ValueError, match="start time"):
        extract_membership_features(
            pcm=_tone(440),
            absolute_start_time_seconds=start,
        )


def test_context_limit_is_enforced() -> None:
    with pytest.raises(ValueError, match="context exceeds"):
        extract_membership_features(
            pcm=_pcm(np.zeros(90 * 16000 + 1, dtype=np.int16)),
            absolute_start_time_seconds=0.0,
        )


def test_feature_arrays_are_read_only() -> None:
    result = extract_membership_features(
        pcm=_tone(440),
        absolute_start_time_seconds=0.0,
    )

    assert not result.times_seconds.flags.writeable
    assert not result.vectors.flags.writeable
    assert not result.energy_db.flags.writeable


def test_extraction_is_deterministic() -> None:
    pcm = _tone(440)

    first = extract_membership_features(
        pcm=pcm,
        absolute_start_time_seconds=5.0,
    )

    second = extract_membership_features(
        pcm=pcm,
        absolute_start_time_seconds=5.0,
    )

    np.testing.assert_array_equal(
        first.vectors,
        second.vectors,
    )

    np.testing.assert_array_equal(
        first.energy_db,
        second.energy_db,
    )
