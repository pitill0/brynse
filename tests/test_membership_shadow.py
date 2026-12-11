"""Contracts for diagnostic exclusion observation."""

from __future__ import annotations

import numpy as np
import pytest

from brynse.exclusion_assessment import ExclusionStatus
from brynse.membership_shadow import observe_exclusion_shadow
from brynse.models import DecodedPcm


def _pcm() -> DecodedPcm:
    times = np.arange(48 * 16000) / 16000

    frequency = np.where(times < 24, 440.0, 1000.0)

    samples = (12000 * np.sin(2 * np.pi * frequency * times)).astype("<i2")

    return DecodedPcm(
        sample_rate=16000,
        channels=1,
        sample_width_bytes=2,
        data=samples.tobytes(),
    )


def test_shadow_detects_possible_membership() -> None:
    result = observe_exclusion_shadow(
        pcm=_pcm(),
        origin=0,
        reference=24,
        outgoing_end=20,
        incoming_start=28,
    )

    assert result is not None
    assert result.status is ExclusionStatus.POSSIBLE_MEMBERSHIP
    assert result.usable_frames > 0
    assert result.longest_either_run >= 3


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (24.0, 24.0),
        (25.0, 23.0),
        (-1.0, 25.0),
        (23.0, 49.0),
        (float("nan"), 25.0),
    ],
)
def test_invalid_or_non_exclusion_geometry(
    left: float,
    right: float,
) -> None:
    assert (
        observe_exclusion_shadow(
            pcm=_pcm(),
            origin=0,
            reference=24,
            outgoing_end=left,
            incoming_start=right,
        )
        is None
    )


def test_shadow_abstains_without_reference_geometry() -> None:
    assert (
        observe_exclusion_shadow(
            pcm=_pcm(),
            origin=0,
            reference=8,
            outgoing_end=6,
            incoming_start=10,
        )
        is None
    )


def test_shadow_preserves_absolute_coordinates() -> None:
    result = observe_exclusion_shadow(
        pcm=_pcm(),
        origin=1000,
        reference=1024,
        outgoing_end=1020,
        incoming_start=1028,
    )

    assert result is not None
    assert result.interval.start_seconds == 1020
    assert result.interval.end_seconds == 1028
