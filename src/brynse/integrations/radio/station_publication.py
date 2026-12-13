"""Diagnostic projection of station proposals onto the existing F2 contract."""

from __future__ import annotations

import math
from dataclasses import replace

from brynse.buffer import EncodedAudioRingBuffer
from brynse.frames import IncrementalFrameTimeline
from brynse.integrations.radio.orchestrator import BoundaryResolution
from brynse.models import SplitDecision, SplitKind, TemporalSplitDecision, TemporalSplitKind


def project_station_region(
    observation: dict[str, object],
    boundary: BoundaryResolution,
    timeline: IncrementalFrameTimeline,
    ring: EncodedAudioRingBuffer,
) -> BoundaryResolution | None:
    """Shrink to complete frames; never grant publication authority here."""
    edges = observation.get("edges")
    if observation.get("status") != "proposal" or not isinstance(edges, (tuple, list)):
        return None
    if len(edges) != 2 or not all(type(x) in (float, int) for x in edges):
        return None
    start, end = map(float, edges)
    if not math.isfinite(start) or not math.isfinite(end) or start >= end:
        return None
    frames = timeline.frames
    if not frames or start < frames[0].time_seconds or end > frames[-1].time_seconds:
        return None
    left = next((f for f in frames if f.time_seconds >= start), None)
    right = next((f for f in reversed(frames) if f.time_seconds <= end), None)
    if left is None or right is None or left.offset >= right.offset:
        return None
    if not ring.contains(left.offset, right.offset + right.length):
        return None
    region = [f for f in frames if left.offset <= f.offset <= right.offset]
    if any(a.offset + a.length != b.offset for a, b in zip(region, region[1:], strict=False)):
        return None
    return replace(
        boundary,
        temporal=TemporalSplitDecision(
            kind=TemporalSplitKind.EXCLUSION,
            outgoing_end_seconds=left.time_seconds,
            incoming_start_seconds=right.time_seconds,
        ),
        split=SplitDecision(
            kind=SplitKind.EXCLUSION,
            outgoing_end=left.offset,
            incoming_start=right.offset,
        ),
        decision_origin="station-region-shadow",
    )
