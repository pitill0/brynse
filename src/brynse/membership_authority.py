"""Experimental authority limited to the interior of a disputed exclusion."""

from __future__ import annotations

import math

from brynse.membership_boundary import MembershipBoundaryProposal
from brynse.models import TemporalSplitDecision, TemporalSplitKind

MEMBERSHIP_CUT_ORIGIN = "experimental_membership_cut"


def propose_exclusion_cut(
    *,
    decision: TemporalSplitDecision,
    origin: str | None,
    proposal: MembershipBoundaryProposal | None,
    available_before: float,
    available_after: float,
    spectral_corroborated: bool = False,
) -> TemporalSplitDecision | None:
    """Abstain outside the deliberately narrow experimental contract."""
    if (
        proposal is None
        or decision.kind is not TemporalSplitKind.EXCLUSION
        or origin not in {"router:interstitial", "router:bounded_insert", "router:fade"}
    ):
        return None
    cut = proposal.time_seconds
    lo = proposal.uncertainty_start_seconds
    hi = proposal.uncertainty_end_seconds
    if not all(
        math.isfinite(v)
        for v in (
            cut,
            lo,
            hi,
            proposal.directional_agreement,
            available_before,
            available_after,
            decision.outgoing_end_seconds,
            decision.incoming_start_seconds,
        )
    ):
        return None
    if not (
        available_before >= 41.9
        and available_after >= 41.9
        and 0 <= lo <= cut <= hi
        and 0 < hi - lo <= (4.0 if spectral_corroborated else 2.0)
        and 0.95 <= proposal.directional_agreement <= 1.0
        and min(proposal.outgoing_frames, proposal.incoming_frames) >= 5
        and decision.outgoing_end_seconds + 0.05 < cut < decision.incoming_start_seconds - 0.05
    ):
        return None
    return TemporalSplitDecision(
        kind=TemporalSplitKind.HARD_CUT,
        incoming_start_seconds=cut,
        outgoing_end_seconds=cut,
    )


HARD_CUT_ORIGIN = "experimental_membership_hard_cut"


def propose_hard_cut_correction(
    *,
    decision: TemporalSplitDecision,
    origin: str | None,
    proposal: MembershipBoundaryProposal | None,
    available_before: float,
    available_after: float,
    spectral_corroborated: bool = False,
    reference: float,
    previous: float,
    following: float | None,
    allow_long_correction: bool = False,
) -> TemporalSplitDecision | None:
    """Experimental correction of an existing shared boundary."""
    if (
        proposal is None
        or decision.kind is not TemporalSplitKind.HARD_CUT
        or origin
        not in {
            "router:interstitial",
            "router:bounded_insert",
            "router:fade",
            "router:ambiguous",
            "router:hard_cut",
        }
    ):
        return None
    old = decision.outgoing_end_seconds
    cut = proposal.time_seconds
    lo = proposal.uncertainty_start_seconds
    hi = proposal.uncertainty_end_seconds
    if not all(
        math.isfinite(v)
        for v in (
            old,
            decision.incoming_start_seconds,
            cut,
            lo,
            hi,
            available_before,
            available_after,
            reference,
            previous,
            proposal.directional_agreement,
        )
    ):
        return None
    if following is not None and not math.isfinite(following):
        return None
    if not (
        old == decision.incoming_start_seconds
        and available_before >= 41.9
        and available_after >= 41.9
        and 0 <= lo <= cut <= hi
        and 0 < hi - lo <= (4.0 if spectral_corroborated else 2.0)
        and 0.95 <= proposal.directional_agreement <= 1.0
        and min(proposal.outgoing_frames, proposal.incoming_frames) >= 5
        and (
            1.0 <= abs(cut - old) <= 10.0
            or (
                allow_long_correction
                and spectral_corroborated
                and proposal.directional_agreement == 1.0
                and origin == "router:interstitial"
                and 10.0 < abs(cut - old) <= 24.0
                and reference - 24.0 < old < reference + 24.0
                and previous + 12.0 < old
                and (following is None or old < following - 12.0)
            )
        )
        and reference - 12.0 < cut < reference + 12.0
        and previous + 12.0 < cut
        and (following is None or cut < following - 12.0)
    ):
        return None
    return TemporalSplitDecision(
        kind=TemporalSplitKind.HARD_CUT,
        incoming_start_seconds=cut,
        outgoing_end_seconds=cut,
    )


DISPLACED_EXCLUSION_CUT_ORIGIN = "experimental_membership_displaced_exclusion_cut"


def is_displaced_exclusion_candidate(
    *,
    decision: TemporalSplitDecision,
    origin: str | None,
    proposal: MembershipBoundaryProposal,
    available_before: float,
    available_after: float,
    reference: float,
    previous: float,
    following: float | None,
) -> bool:
    """Check whether a disputed exclusion misses a strongly directional edge.

    This cheap precheck grants no authority. The global spectral peak must
    independently corroborate the proposed edge before publication can change.
    """
    if decision.kind is not TemporalSplitKind.EXCLUSION or origin not in {
        "router:interstitial",
        "router:bounded_insert",
        "router:fade",
    }:
        return False
    a, b = decision.outgoing_end_seconds, decision.incoming_start_seconds
    cut = proposal.time_seconds
    lo, hi = proposal.uncertainty_start_seconds, proposal.uncertainty_end_seconds
    if not all(
        math.isfinite(value)
        for value in (
            a,
            b,
            cut,
            lo,
            hi,
            proposal.directional_agreement,
            available_before,
            available_after,
            reference,
            previous,
        )
    ):
        return False
    if following is not None and not math.isfinite(following):
        return False
    return (
        0 <= a < b
        and 0 <= previous < reference
        and (following is None or reference < following)
        and min(available_before, available_after) >= 41.9
        and reference - 24.0 <= a < b <= reference + 24.0
        and reference - 12.0 < cut < reference + 12.0
        and previous + 12.0 < cut
        and (following is None or cut < following - 12.0)
        and 0 <= lo <= cut <= hi
        and 0 < hi - lo <= 4.0
        and proposal.directional_agreement == 1.0
        and min(proposal.outgoing_frames, proposal.incoming_frames) >= 10
        and proposal.usable_frames >= proposal.outgoing_frames + proposal.incoming_frames
        and 1.0 <= max(a - cut, cut - b) <= 8.0
    )


def propose_displaced_exclusion_cut(
    *,
    decision: TemporalSplitDecision,
    origin: str | None,
    proposal: MembershipBoundaryProposal,
    spectral_evidence: tuple[float, float, float] | None,
    available_before: float,
    available_after: float,
    reference: float,
    previous: float,
    following: float | None,
) -> TemporalSplitDecision | None:
    """Resolve an exclusion outside its old bounds, or retain legacy uncertainty.

    Neither directional agreement nor a nearby local peak suffices. Require
    the global 0.5-second spectral peak within the membership uncertainty,
    outside the same side of the old exclusion, and within all title guards.
    This experimental authority does not identify a third source.
    """
    if (
        not is_displaced_exclusion_candidate(
            decision=decision,
            origin=origin,
            proposal=proposal,
            available_before=available_before,
            available_after=available_after,
            reference=reference,
            previous=previous,
            following=following,
        )
        or spectral_evidence is None
    ):
        return None
    distance, percentile, peak = spectral_evidence
    if not all(math.isfinite(value) for value in spectral_evidence):
        return None
    a, b = decision.outgoing_end_seconds, decision.incoming_start_seconds
    cut = proposal.time_seconds
    if not (
        0 <= distance <= 0.5
        and 0.98 <= percentile <= 1.0
        and math.isclose(distance, abs(peak - cut), rel_tol=0.0, abs_tol=1e-6)
        and proposal.uncertainty_start_seconds <= peak <= proposal.uncertainty_end_seconds
        and ((cut < a and peak < a) or (cut > b and peak > b))
        and 1.0 <= max(a - peak, peak - b) <= 8.0
        and reference - 12.0 < peak < reference + 12.0
        and previous + 12.0 < peak
        and (following is None or peak < following - 12.0)
    ):
        return None
    return TemporalSplitDecision(
        kind=TemporalSplitKind.HARD_CUT,
        incoming_start_seconds=peak,
        outgoing_end_seconds=peak,
    )
