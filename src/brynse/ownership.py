"""Ownership-first change point; router output is only a shared-cut hypothesis."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from brynse.acoustic import AcousticWindowExtractor, FfmpegAcousticDecoder
from brynse.buffer import EncodedAudioRingBuffer
from brynse.calibration117 import calibrate
from brynse.frames import IncrementalFrameTimeline
from brynse.membership_observer import (
    FEATURE_SUPPORT_SECONDS,
    MembershipInterval,
    build_membership_reference,
)
from brynse.models import TemporalSplitDecision, TemporalSplitKind
from brynse.pcm_membership import extract_membership_features
from brynse.temporal114 import temporal_cut


@dataclass(frozen=True)
class OwnershipDecision:
    cut: float
    uncertainty_start: float
    uncertainty_end: float
    abstention: str | None = None


def reference_geometry(
    *, origin: float, end: float, previous: float, reference: float, following: float | None
) -> tuple[MembershipInterval, MembershipInterval, MembershipInterval] | None:
    left_end = reference - 12.0
    right_start = reference + 12.0
    left_start = max(origin, previous + 12.0, left_end - 30.0)
    right_end = min(end, right_start + 30.0)
    if following is not None:
        right_end = min(right_end, following - 12.0)
    if not origin <= left_start < left_end < right_start < right_end <= end:
        return None
    return (
        MembershipInterval(left_start, left_end),
        MembershipInterval(left_end, right_start),
        MembershipInterval(right_start, right_end),
    )


def change_point(times: np.ndarray, margins: np.ndarray) -> float:
    """Claudio's poco objective, allowing silent gaps between active frames."""
    if times.size < 10 or times.shape != margins.shape:
        raise ValueError("observation")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(margins)):
        raise ValueError("nonfinite observation")
    if np.any(np.diff(times) <= 0):
        raise ValueError("unordered observation")
    gain = np.concatenate([[0.0], np.cumsum(margins)])
    c = min(max(int(np.argmin(gain)), 1), times.size - 1)
    return float((times[c - 1] + times[c]) / 2)


class OwnershipResolver:
    """Resolve every titled transition without an exclusion or a synthetic overlap."""

    def __init__(self, *, ffmpeg_binary: str = "ffmpeg") -> None:
        self._extractor = AcousticWindowExtractor(search_radius_seconds=42.0)
        self._decoder = FfmpegAcousticDecoder(ffmpeg_binary=ffmpeg_binary, output_sample_rate=16000)

    def resolve(
        self,
        *,
        previous: float,
        reference: float,
        following: float | None,
        hypothesis: TemporalSplitDecision | None,
        timeline: IncrementalFrameTimeline,
        ring_buffer: EncodedAudioRingBuffer,
    ) -> OwnershipDecision:
        lo, hi = max(0.0, reference - 12.0), reference + 12.0
        reason = None
        try:
            window = self._extractor.extract(
                candidate_time_seconds=reference, timeline=timeline, ring_buffer=ring_buffer
            )
            if window is None:
                raise LookupError("no_window")
            pcm = self._decoder.decode(window)
            origin = window.start_time_seconds
            end = min(window.end_time_seconds, origin + pcm.sample_count / pcm.sample_rate)
            geom = reference_geometry(
                origin=origin, end=end, previous=previous, reference=reference, following=following
            )
            if geom is None:
                raise LookupError("geometry")
            left, zone, right = geom
            features = extract_membership_features(pcm=pcm, absolute_start_time_seconds=origin)
            a = build_membership_reference(features=features, interval=left)
            b = build_membership_reference(features=features, interval=right)
            if min(a.frame_count, b.frame_count) < 20:
                raise LookupError(f"references {a.frame_count}/{b.frame_count}")
            times = features.times_seconds
            mask = (times >= zone.start_seconds) & (times <= zone.end_seconds)
            mask &= np.linalg.norm(features.vectors, axis=1) >= 0.99
            vectors = features.vectors[mask]
            sa = np.partition(vectors @ a.vectors.T, -5, axis=1)[:, -5:].mean(axis=1)
            sb = np.partition(vectors @ b.vectors.T, -5, axis=1)[:, -5:].mean(axis=1)
            zone_mask = (times >= zone.start_seconds) & (times <= zone.end_seconds)
            active = mask[zone_mask]
            margins = np.zeros(int(zone_mask.sum()))
            calibrated, center, calibration_status = calibrate(a.vectors, b.vectors, sb - sa)
            margins[active] = calibrated
            logging.getLogger(__name__).info(
                "CALIBRATION117 reference=%s center=%s status=%s",
                reference,
                center,
                calibration_status,
            )
            baseline_cut = change_point(times[mask], sb - sa)
            cut, transition_start, transition_end = temporal_cut(
                times[zone_mask],
                margins,
                features.energy_db[zone_mask],
                features.vectors[zone_mask],
                active,
            )
            logging.getLogger(__name__).info(
                "TEMPORAL114 reference=%s baseline=%s cut=%s transition=%s/%s",
                reference,
                baseline_cut,
                cut,
                transition_start,
                transition_end,
            )
            if (
                hypothesis is not None
                and hypothesis.kind is TemporalSplitKind.HARD_CUT
                and abs(hypothesis.incoming_start_seconds - cut) <= 2 * FEATURE_SUPPORT_SECONDS
            ):
                cut = hypothesis.incoming_start_seconds
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            cut = reference
            if hypothesis is not None and hypothesis.kind is TemporalSplitKind.HARD_CUT:
                cut = hypothesis.incoming_start_seconds
        # Conservative search interval, not a calibrated confidence interval.
        return OwnershipDecision(cut, min(lo, cut), max(hi, cut), reason)
