"""Local spectral corroboration of an existing membership proposal."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from brynse.membership_boundary import MembershipBoundaryProposal
from brynse.models import DecodedPcm


def spectral_peak_evidence(
    *,
    pcm: DecodedPcm,
    origin: float,
    reference: float,
    cut: float,
    window_frames: int = 25,
    local_peak: bool = False,
) -> tuple[float, float, float] | None:
    """Return peak distance, local percentile and absolute peak time, or abstain.

    The search interval is fixed at reference +/- 12 seconds.
    No truth information enters this calculation.
    """
    if not all(math.isfinite(x) for x in (origin, reference, cut)):
        return None
    if pcm.sample_rate != 16000 or pcm.channels != 1 or pcm.sample_width_bytes != 2:
        return None
    if origin < 0 or abs(cut - reference) > 12 or pcm.sample_count > 90 * 16000:
        return None
    if origin > reference - 12.6 or origin + pcm.sample_count / 16000 < reference + 12.6:
        return None
    if window_frames == 100 and (
        origin > reference - 14 or origin + pcm.sample_count / 16000 < reference + 14
    ):
        return None
    samples: NDArray[np.int16] = np.frombuffer(pcm.data, dtype="<i2")
    hop, fft, rate = 320, 1024, 16000
    starts = np.arange(0, len(samples) - fft + 1, hop)
    bins = np.fft.rfftfreq(fft, 1 / rate)
    edges = np.geomspace(60, 8001, 25)
    masks = [(bins >= a) & (bins < b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    bands: list[NDArray[np.float64]] = []
    for first in range(0, len(starts), 512):
        x = samples[starts[first : first + 512, None] + np.arange(fft)] / 32768.0
        p = abs(np.fft.rfft(x * np.hanning(fft), axis=1)) ** 2
        bands.append(np.stack([p[:, mask].sum(axis=1) for mask in masks], axis=1))
    power = np.concatenate(bands)
    times = origin + (starts + fft / 2) / rate
    if window_frames not in (25, 100):
        return None
    n = window_frames
    prefix = np.vstack([np.zeros((1, power.shape[1])), np.cumsum(power, axis=0)])
    k = np.arange(n, len(power) - n + 1)
    left = np.maximum(prefix[k] - prefix[k - n], 0) / n
    right = np.maximum(prefix[k + n] - prefix[k], 0) / n
    le, re = left.sum(axis=1), right.sum(axis=1)
    a = left / (le[:, None] + 1e-20)
    b = right / (re[:, None] + 1e-20)
    distance = np.sqrt(np.maximum(0, 1 - np.sum(np.sqrt(a * b), axis=1)))
    valid = (le > 1e-7) & (re > 1e-7) & (abs(times[k] - reference) <= 12)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return None
    near = ids[abs(times[k[ids]] - cut) <= 0.5]
    if not len(near):
        return None
    local = near[np.argmax(distance[near])]
    peak = local if local_peak else ids[np.argmax(distance[ids])]
    return (
        float(abs(times[k[peak]] - cut)),
        float(np.mean(distance[ids] <= distance[local])),
        float(times[k[peak]]),
    )


def spectral_peak_distance(
    *, pcm: DecodedPcm, origin: float, reference: float, cut: float
) -> tuple[float, float] | None:
    evidence = spectral_peak_evidence(pcm=pcm, origin=origin, reference=reference, cut=cut)
    return None if evidence is None else (evidence[0], evidence[1])


def refine_spectral_proposal(
    proposal: MembershipBoundaryProposal,
    evidence: tuple[float, float, float] | None,
) -> MembershipBoundaryProposal:
    """Refine only previously corroborated, wider membership proposals."""
    if evidence is None:
        return proposal
    distance, percentile, peak = evidence
    if not all(math.isfinite(v) for v in (distance, percentile, peak)):
        return proposal
    if not (
        0 <= distance <= 0.5
        and 0.98 <= percentile <= 1.0
        and 2.0 < proposal.uncertainty_end_seconds - proposal.uncertainty_start_seconds <= 4.0
        and proposal.uncertainty_start_seconds <= peak <= proposal.uncertainty_end_seconds
        and abs(peak - proposal.time_seconds) <= 0.5
    ):
        return proposal
    return replace(proposal, time_seconds=peak)


def corroborates_spectral_peak(
    *, pcm: DecodedPcm, origin: float, reference: float, cut: float
) -> bool:
    evidence = spectral_peak_distance(pcm=pcm, origin=origin, reference=reference, cut=cut)
    return evidence is not None and evidence[0] <= 0.5 and evidence[1] >= 0.98


def combine_local_peaks(
    proposal: MembershipBoundaryProposal,
    short: tuple[float, float, float] | None,
    long: tuple[float, float, float] | None,
) -> tuple[float, float, float] | None:
    """Corroborate a narrow membership edge at two spectral scales."""
    if short is None or long is None:
        return None
    cut = proposal.time_seconds
    lo, hi = proposal.uncertainty_start_seconds, proposal.uncertainty_end_seconds
    if not all(math.isfinite(v) for v in (*short, *long, cut, lo, hi)):
        return None
    if not (0 < hi - lo <= 2 and lo <= cut <= hi):
        return None
    for distance, percentile, peak in (short, long):
        if not (
            0 <= distance <= 0.5
            and 0.98 <= percentile <= 1
            and lo <= peak <= hi
            and math.isclose(distance, abs(peak - cut), abs_tol=1e-6, rel_tol=0)
        ):
            return None
    if abs(short[2] - long[2]) > 0.5:
        return None
    # Use the shorter scale for timing, not the average of two different estimators.
    return short
