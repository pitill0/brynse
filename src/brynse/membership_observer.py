"""Descriptive acoustic membership evidence from bounded PCM references.

Similarity scores are observations, not probabilities or ownership
decisions. This module has no routing or publication authority.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from brynse.pcm_membership import PcmMembershipFeatures

# Include half the FFT window and the maximum temporal reach of
# the ten-frame smoothing kernel. Round conservatively upwards.
FEATURE_SUPPORT_SECONDS = 0.728
_MIN_REFERENCE_FRAMES = 20
_FULL_REFERENCE_FRAMES = 30
_TOP_MATCHES = 5
_MAX_REFERENCE_FRAMES = 300
_MIN_VECTOR_NORM = 0.99
_ACTIVE_DYNAMIC_RANGE_DB = 40.0


class ReferenceQuality(StrEnum):
    INSUFFICIENT = "insufficient"
    REDUCED = "reduced"
    FULL = "full"


def reference_quality(frame_count: int) -> ReferenceQuality:
    if frame_count >= _FULL_REFERENCE_FRAMES:
        return ReferenceQuality.FULL
    if frame_count >= _MIN_REFERENCE_FRAMES:
        return ReferenceQuality.REDUCED
    return ReferenceQuality.INSUFFICIENT


class MembershipStatus(StrEnum):
    AVAILABLE = "available"
    INSUFFICIENT_REFERENCE = "insufficient_reference"
    INSUFFICIENT_OBSERVATION = "insufficient_observation"


@dataclass(frozen=True)
class MembershipInterval:
    """Explicit absolute-time interval with half-open semantics."""

    start_seconds: float
    end_seconds: float

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.start_seconds)
            or not math.isfinite(self.end_seconds)
            or self.start_seconds < 0
            or self.end_seconds <= self.start_seconds
        ):
            raise ValueError("invalid membership interval")


@dataclass(frozen=True)
class MembershipReference:
    """Requested reference interval and retained evidence."""

    interval: MembershipInterval
    frame_count: int
    vectors: np.ndarray


@dataclass(frozen=True)
class MembershipObservation:
    """Independent affinities for each observed frame."""

    time_seconds: float
    outgoing_similarity: float | None
    incoming_similarity: float | None

    @property
    def margin(self) -> float | None:
        if self.outgoing_similarity is None or self.incoming_similarity is None:
            return None

        return self.incoming_similarity - self.outgoing_similarity


@dataclass(frozen=True)
class MembershipEvidence:
    """Bounded observation without a selected temporal boundary."""

    status: MembershipStatus
    outgoing_reference_frames: int
    incoming_reference_frames: int
    observations: tuple[MembershipObservation, ...] = ()

    @property
    def outgoing_quality(self) -> ReferenceQuality:
        return reference_quality(self.outgoing_reference_frames)

    @property
    def incoming_quality(self) -> ReferenceQuality:
        return reference_quality(self.incoming_reference_frames)


def _contained_mask(
    features: PcmMembershipFeatures,
    interval: MembershipInterval,
) -> np.ndarray:
    times = features.times_seconds

    return (times - FEATURE_SUPPORT_SECONDS >= interval.start_seconds) & (
        times + FEATURE_SUPPORT_SECONDS <= interval.end_seconds
    )


def build_membership_reference(
    *,
    features: PcmMembershipFeatures,
    interval: MembershipInterval,
) -> MembershipReference:
    """Select active, fully supported reference frames.

    Never extend a reference across caller-supplied limits.
    The energy threshold is relative, not a dBFS threshold.
    """
    norms = np.linalg.norm(features.vectors, axis=1)

    indices = np.flatnonzero(_contained_mask(features, interval) & (norms >= _MIN_VECTOR_NORM))

    if indices.size:
        energy = features.energy_db[indices]
        indices = indices[energy >= float(energy.max()) - _ACTIVE_DYNAMIC_RANGE_DB]

    if indices.size > _MAX_REFERENCE_FRAMES:
        selected: np.ndarray = np.linspace(
            0,
            indices.size - 1,
            _MAX_REFERENCE_FRAMES,
            dtype=int,
        )
        indices = indices[selected]

    vectors = features.vectors[indices].copy()
    vectors.setflags(write=False)

    return MembershipReference(
        interval=interval,
        frame_count=int(indices.size),
        vectors=vectors,
    )


def _top_similarity(vectors: np.ndarray, reference: np.ndarray) -> np.ndarray:
    scores: np.ndarray = vectors @ reference.T
    return np.partition(scores, -_TOP_MATCHES, axis=1)[:, -_TOP_MATCHES:].mean(axis=1)


def observe_membership(
    *,
    features: PcmMembershipFeatures,
    outgoing: MembershipInterval,
    incoming: MembershipInterval,
    observation: MembershipInterval,
) -> MembershipEvidence:
    """Compare observed frames against disjoint references.

    Missing references cause abstention. Silent or otherwise
    unusable observed frames carry no identity evidence.

    No foreign-content classification or split is inferred.
    """
    if (
        outgoing.end_seconds > observation.start_seconds
        or observation.end_seconds > incoming.start_seconds
    ):
        raise ValueError("membership intervals overlap")

    left = build_membership_reference(
        features=features,
        interval=outgoing,
    )

    right = build_membership_reference(
        features=features,
        interval=incoming,
    )

    if left.frame_count < _MIN_REFERENCE_FRAMES or right.frame_count < _MIN_REFERENCE_FRAMES:
        return MembershipEvidence(
            status=MembershipStatus.INSUFFICIENT_REFERENCE,
            outgoing_reference_frames=left.frame_count,
            incoming_reference_frames=right.frame_count,
        )

    indices = np.flatnonzero(_contained_mask(features, observation))

    if not indices.size:
        return MembershipEvidence(
            status=MembershipStatus.INSUFFICIENT_OBSERVATION,
            outgoing_reference_frames=left.frame_count,
            incoming_reference_frames=right.frame_count,
        )

    vectors = features.vectors[indices]

    norms = np.linalg.norm(vectors, axis=1)

    similarity_left = _top_similarity(vectors, left.vectors)

    similarity_right = _top_similarity(vectors, right.vectors)

    observations = tuple(
        MembershipObservation(
            time_seconds=float(features.times_seconds[index]),
            outgoing_similarity=(
                float(np.clip(similarity_left[pos], -1, 1))
                if norms[pos] >= _MIN_VECTOR_NORM
                else None
            ),
            incoming_similarity=(
                float(np.clip(similarity_right[pos], -1, 1))
                if norms[pos] >= _MIN_VECTOR_NORM
                else None
            ),
        )
        for pos, index in enumerate(indices)
    )

    available = any(item.margin is not None for item in observations)

    return MembershipEvidence(
        status=(
            MembershipStatus.AVAILABLE if available else MembershipStatus.INSUFFICIENT_OBSERVATION
        ),
        outgoing_reference_frames=left.frame_count,
        incoming_reference_frames=right.frame_count,
        observations=observations,
    )
