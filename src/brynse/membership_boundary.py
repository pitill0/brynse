"""Experimental, source-agnostic membership boundary proposals.

A proposal describes acoustic evidence. It does not authorize
exclusion or change publication.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from brynse.membership_observer import (
    MembershipEvidence,
    MembershipStatus,
)


@dataclass(frozen=True)
class MembershipBoundaryProposal:
    time_seconds: float
    uncertainty_start_seconds: float
    uncertainty_end_seconds: float
    outgoing_frames: int
    incoming_frames: int
    directional_agreement: float
    usable_frames: int


def propose_membership_boundary(
    evidence: MembershipEvidence,
    *,
    min_similarity: float = 0.80,
    min_margin: float = 0.05,
    min_directional_frames: int = 5,
    min_agreement: float = 0.85,
    support_seconds: float = 0.728,
) -> MembershipBoundaryProposal | None:
    """Propose a single directional change, or abstain."""

    if evidence.status is not MembershipStatus.AVAILABLE:
        return None

    if evidence.outgoing_reference_frames < 30 or evidence.incoming_reference_frames < 30:
        return None

    if not (
        0 <= min_similarity <= 1
        and 0 < min_margin <= 2
        and min_directional_frames >= 1
        and 0.5 < min_agreement <= 1
        and math.isfinite(support_seconds)
        and support_seconds >= 0
    ):
        raise ValueError("invalid membership boundary configuration")

    times: list[float] = []
    margins: list[float] = []
    directions: list[int] = []

    for observation in evidence.observations:
        left = observation.outgoing_similarity
        right = observation.incoming_similarity

        if left is None or right is None:
            continue

        time = observation.time_seconds

        if not all(math.isfinite(value) for value in (time, left, right)):
            return None

        if times and time <= times[-1]:
            return None

        margin = right - left

        direction = 0

        if left >= min_similarity and margin <= -min_margin:
            direction = -1
        elif right >= min_similarity and margin >= min_margin:
            direction = 1

        times.append(time)
        margins.append(margin)
        directions.append(direction)

    if len(times) < min_directional_frames * 2:
        return None

    # Missing observations must not create artificial adjacency.
    if any(later - earlier > 0.151 for earlier, later in zip(times[:-1], times[1:], strict=True)):
        return None

    direction_array = np.asarray(directions)

    outgoing = int(np.count_nonzero(direction_array == -1))
    incoming = int(np.count_nonzero(direction_array == 1))

    if min(outgoing, incoming) < min_directional_frames:
        return None

    margin_array = np.asarray(margins)

    prefix = np.concatenate((np.zeros(1), np.cumsum(margin_array)))

    # Outgoing evidence should precede incoming evidence.
    cut = int(np.argmin(prefix))

    if not 0 < cut < len(times):
        return None

    left_correct = int(np.count_nonzero(direction_array[:cut] == -1))

    right_correct = int(np.count_nonzero(direction_array[cut:] == 1))

    if min(left_correct, right_correct) < min_directional_frames:
        return None

    agreement = (left_correct + right_correct) / (outgoing + incoming)

    if agreement < min_agreement:
        return None

    # Reject isolated matches: each side must contain
    # a sustained run with the expected direction.
    def longest_run(values: list[int], expected: int) -> int:
        longest = current = 0
        for value in values:
            current = current + 1 if value == expected else 0
            longest = max(longest, current)
        return longest

    if (
        longest_run(directions[:cut], -1) < min_directional_frames
        or longest_run(directions[cut:], 1) < min_directional_frames
    ):
        return None

    last_outgoing = max(index for index in range(cut) if directions[index] == -1)

    first_incoming = min(index for index in range(cut, len(times)) if directions[index] == 1)

    estimate = (times[cut - 1] + times[cut]) / 2.0

    return MembershipBoundaryProposal(
        time_seconds=estimate,
        uncertainty_start_seconds=max(0.0, times[last_outgoing] - support_seconds),
        uncertainty_end_seconds=(times[first_incoming] + support_seconds),
        outgoing_frames=outgoing,
        incoming_frames=incoming,
        directional_agreement=agreement,
        usable_frames=len(times),
    )
