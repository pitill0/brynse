"""Bounded station-scoped recurrence evidence in absolute stream time."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from brynse.recurrence_library import load_reference
from brynse.recurrence_template import match_template


@dataclass(frozen=True)
class RecurrenceEvidence:
    digest: str
    start_seconds: float
    end_seconds: float
    similarity: float


def observe_recurrences(
    *,
    root: Path,
    station: str,
    digests: tuple[str, ...],
    pcm: NDArray[np.int16],
    origin: float,
    reference: float,
    radius: float = 12.0,
) -> tuple[RecurrenceEvidence, ...]:
    """Return identities only, never semantic labels or publication decisions."""
    if pcm.ndim != 1 or pcm.dtype != np.dtype(np.int16) or len(pcm) > 90 * 16000:
        raise ValueError("invalid context PCM")
    if not all(isfinite(x) for x in (origin, reference, radius)):
        raise ValueError("invalid context geometry")
    if origin < 0 or not 0 < radius <= 24 or not origin <= reference <= origin + len(pcm) / 16000:
        raise ValueError("invalid context geometry")
    if len(digests) > 16 or len(set(digests)) != len(digests):
        raise ValueError("invalid reference set")
    found: list[RecurrenceEvidence] = []
    for digest in digests:
        template = load_reference(root, station, digest)
        for match in match_template(template, pcm):
            start = origin + match.start_seconds
            end = origin + match.end_seconds
            if start < reference + radius and end > reference - radius:
                found.append(RecurrenceEvidence(digest, start, end, match.similarity))
    return tuple(sorted(found, key=lambda x: (x.start_seconds, x.digest)))
