"""Conservative separation of explicitly approved recurrent insertions."""

from math import isfinite

from brynse.experimental_profile import experimental_settings
from brynse.models import TemporalSplitDecision, TemporalSplitKind
from brynse.recurrence_context import RecurrenceEvidence

RECURRENCE_INSERT_ORIGIN = "experimental_verified_recurrence"


def recurrence_authority_enabled() -> bool:
    return (
        experimental_settings().get("BRYNSE_RECURRENCE_AUTHORITY") == "1"
        and experimental_settings().get("BRYNSE_RECURRENCE_SHADOW") == "1"
        and experimental_settings().get("BRYNSE_EXCLUSION_GATE") == "pad"
    )


def propose_recurrence_insert(
    *,
    decision: TemporalSplitDecision,
    decision_origin: str | None,
    matches: tuple[RecurrenceEvidence, ...],
    approved: frozenset[str],
    origin: float,
    end: float,
    reference: float,
    previous: float,
    following: float | None,
) -> TemporalSplitDecision | None:
    """Identity alone is insufficient: require explicit semantic approval.

    Separate only the interior of a high-confidence, fully observed match.
    The uncertain edges remain attached to neighboring titles.
    """
    if len(matches) != 1 or decision_origin not in (
        "router:bounded_insert",
        "router:interstitial",
    ):
        return None
    if decision.kind not in (TemporalSplitKind.EXCLUSION, TemporalSplitKind.HARD_CUT):
        return None
    match = matches[0]
    if match.digest not in approved:
        return None
    start, stop = match.start_seconds, match.end_seconds
    old_left, old_right = decision.outgoing_end_seconds, decision.incoming_start_seconds
    values = (origin, end, reference, previous, start, stop, match.similarity, old_left, old_right)
    if not all(isfinite(value) for value in values):
        return None
    if following is not None and not isfinite(following):
        return None
    if not (
        0 <= origin < reference < end
        and 0 <= previous < reference
        and origin + 1 <= start < stop <= end - 1
        and reference - 12 <= start < stop <= reference + 12
        and previous + 2 <= start
        and (following is None or stop <= following - 2)
        and 1.5 <= stop - start <= 8
        and 0.97 <= match.similarity <= 1
        and reference - 24 <= old_left <= old_right <= reference + 24
        and abs(start - old_left) <= 16
        and abs(stop - old_right) <= 16
    ):
        return None
    return TemporalSplitDecision(
        kind=TemporalSplitKind.EXCLUSION,
        outgoing_end_seconds=start + 0.3,
        incoming_start_seconds=stop - 0.3,
    )
