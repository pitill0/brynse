"""Autonomous contracts for bounded acoustic membership evidence."""

from __future__ import annotations

import numpy as np
import pytest

from brynse.membership_observer import (
    MembershipInterval,
    MembershipStatus,
    ReferenceQuality,
    build_membership_reference,
    observe_membership,
)
from brynse.models import DecodedPcm
from brynse.pcm_membership import (
    PcmMembershipFeatures,
    extract_membership_features,
)


def _tone(
    frequency: float,
    seconds: float,
) -> np.ndarray:
    t = np.arange(round(seconds * 16000)) / 16000

    return (12000 * np.sin(2 * np.pi * frequency * t)).astype("<i2")


def _features(
    samples: np.ndarray,
    origin: float = 0.0,
) -> PcmMembershipFeatures:
    return extract_membership_features(
        pcm=DecodedPcm(
            sample_rate=16000,
            channels=1,
            sample_width_bytes=2,
            data=samples.astype("<i2").tobytes(),
        ),
        absolute_start_time_seconds=origin,
    )


def _fixture() -> PcmMembershipFeatures:
    return _features(
        np.concatenate(
            (
                _tone(440, 12),
                _tone(1000, 12),
            )
        )
    )


def test_reference_does_not_cross_interval_limits() -> None:
    features = _fixture()

    reference = build_membership_reference(
        features=features,
        interval=MembershipInterval(2, 8),
    )

    assert reference.frame_count > 30

    times = features.times_seconds

    expected = (times - 0.728 >= 2) & (times + 0.728 <= 8)

    np.testing.assert_array_equal(
        reference.vectors,
        features.vectors[expected],
    )

    assert not reference.vectors.flags.writeable


def test_observer_describes_acoustic_source_change() -> None:
    result = observe_membership(
        features=_fixture(),
        outgoing=MembershipInterval(0, 8),
        observation=MembershipInterval(8, 16),
        incoming=MembershipInterval(16, 24),
    )

    assert result.status is MembershipStatus.AVAILABLE

    outgoing = [item for item in result.observations if item.time_seconds < 11]

    incoming = [item for item in result.observations if item.time_seconds > 13]

    assert outgoing and incoming

    assert all(item.margin is not None and item.margin < 0 for item in outgoing)

    assert all(item.margin is not None and item.margin > 0 for item in incoming)


def test_observer_abstains_when_reference_is_too_short() -> None:
    result = observe_membership(
        features=_fixture(),
        outgoing=MembershipInterval(6, 8),
        observation=MembershipInterval(8, 16),
        incoming=MembershipInterval(16, 24),
    )

    assert result.status is MembershipStatus.INSUFFICIENT_REFERENCE

    assert result.observations == ()


def test_silent_reference_causes_abstention() -> None:
    features = _features(
        np.concatenate(
            (
                np.zeros(12 * 16000),
                _tone(1000, 12),
            )
        )
    )

    result = observe_membership(
        features=features,
        outgoing=MembershipInterval(0, 8),
        observation=MembershipInterval(8, 16),
        incoming=MembershipInterval(16, 24),
    )

    assert result.status is MembershipStatus.INSUFFICIENT_REFERENCE

    assert result.outgoing_reference_frames == 0


def test_silent_observation_has_no_similarity() -> None:
    features = _features(
        np.concatenate(
            (
                _tone(440, 8),
                np.zeros(8 * 16000),
                _tone(1000, 8),
            )
        )
    )

    result = observe_membership(
        features=features,
        outgoing=MembershipInterval(0, 8),
        observation=MembershipInterval(8, 16),
        incoming=MembershipInterval(16, 24),
    )

    assert result.status is MembershipStatus.INSUFFICIENT_OBSERVATION

    assert result.observations

    assert all(
        item.outgoing_similarity is None
        and item.incoming_similarity is None
        and item.margin is None
        for item in result.observations
    )


def test_insufficient_observation_geometry() -> None:
    result = observe_membership(
        features=_fixture(),
        outgoing=MembershipInterval(0, 11),
        observation=MembershipInterval(11, 12),
        incoming=MembershipInterval(12, 24),
    )

    assert result.status is MembershipStatus.INSUFFICIENT_OBSERVATION

    assert result.observations == ()


def test_same_reference_content_does_not_force_ownership() -> None:
    result = observe_membership(
        features=_features(_tone(440, 24)),
        outgoing=MembershipInterval(0, 8),
        observation=MembershipInterval(8, 16),
        incoming=MembershipInterval(16, 24),
    )

    assert result.status is MembershipStatus.AVAILABLE

    assert all(item.margin is not None and abs(item.margin) < 0.01 for item in result.observations)


def test_absolute_time_coordinates_are_preserved() -> None:
    features = _features(
        np.concatenate(
            (
                _tone(440, 12),
                _tone(1000, 12),
            )
        ),
        origin=1000,
    )

    result = observe_membership(
        features=features,
        outgoing=MembershipInterval(1000, 1008),
        observation=MembershipInterval(1008, 1016),
        incoming=MembershipInterval(1016, 1024),
    )

    assert result.status is MembershipStatus.AVAILABLE

    assert all(1008 <= item.time_seconds < 1016 for item in result.observations)


def test_reference_size_is_bounded() -> None:
    features = _features(_tone(440, 40))

    result = build_membership_reference(
        features=features,
        interval=MembershipInterval(0, 40),
    )

    assert result.frame_count == 300


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (-1, 2),
        (2, 2),
        (3, 2),
        (float("nan"), 2),
        (0, float("inf")),
    ],
)
def test_invalid_intervals_are_rejected(
    start: float,
    end: float,
) -> None:
    with pytest.raises(ValueError):
        MembershipInterval(start, end)


def test_overlapping_references_are_rejected() -> None:
    with pytest.raises(ValueError, match="overlap"):
        observe_membership(
            features=_fixture(),
            outgoing=MembershipInterval(0, 10),
            observation=MembershipInterval(8, 16),
            incoming=MembershipInterval(16, 24),
        )


def test_similarity_is_finite_and_bounded() -> None:
    result = observe_membership(
        features=_fixture(),
        outgoing=MembershipInterval(0, 8),
        observation=MembershipInterval(8, 16),
        incoming=MembershipInterval(16, 24),
    )

    for item in result.observations:
        assert item.outgoing_similarity is not None
        assert item.incoming_similarity is not None

        assert -1 <= item.outgoing_similarity <= 1
        assert -1 <= item.incoming_similarity <= 1


def test_reduced_reference_is_explicit() -> None:
    result = observe_membership(
        features=_fixture(),
        outgoing=MembershipInterval(4, 8),
        observation=MembershipInterval(8, 16),
        incoming=MembershipInterval(16, 24),
    )
    assert result.status is MembershipStatus.AVAILABLE
    assert result.outgoing_quality is ReferenceQuality.REDUCED
    assert result.incoming_quality is ReferenceQuality.FULL


def test_top_five_matches_independent_calculation() -> None:
    features = _fixture()
    outgoing = MembershipInterval(0, 8)
    incoming = MembershipInterval(16, 24)
    result = observe_membership(
        features=features,
        outgoing=outgoing,
        observation=MembershipInterval(8, 16),
        incoming=incoming,
    )
    reference = build_membership_reference(features=features, interval=outgoing)
    for item in result.observations:
        idx = int(np.argmin(np.abs(features.times_seconds - item.time_seconds)))
        scores = np.sort(features.vectors[idx] @ reference.vectors.T)
        expected = float(np.clip(scores[-5:].mean(), -1, 1))
        assert item.outgoing_similarity == pytest.approx(expected)
