from dataclasses import replace

import pytest

from brynse.integrations.radio.models import TrackCandidate
from brynse.integrations.radio.orchestrator import BoundaryResolution
from brynse.integrations.radio.runner import _prepare_uncertain_publication
from brynse.integrations.radio.session import TrackTransition
from brynse.models import SplitDecision, SplitKind, TemporalSplitDecision, TemporalSplitKind
from brynse.recurrence_authority import RECURRENCE_INSERT_ORIGIN, propose_recurrence_insert
from brynse.recurrence_context import RecurrenceEvidence
from brynse.uncertain_padding import PADDING_ORIGIN

DIGEST = "a" * 64
MATCH = RecurrenceEvidence(DIGEST, 90.0, 93.2, 0.98)
OLD = TemporalSplitDecision(TemporalSplitKind.EXCLUSION, 105, 97)


def propose(
    match: RecurrenceEvidence = MATCH,
    *,
    approved: frozenset[str] = frozenset({DIGEST}),
    old: TemporalSplitDecision = OLD,
    label: str = "router:interstitial",
    extra: tuple[RecurrenceEvidence, ...] = (),
    following: float | None = None,
    previous: float = 50,
    start: float = 58,
) -> TemporalSplitDecision | None:
    return propose_recurrence_insert(
        decision=old,
        decision_origin=label,
        matches=(match, *extra),
        approved=approved,
        origin=start,
        end=142,
        reference=100,
        previous=previous,
        following=following,
    )


def test_approved_interior() -> None:
    result = propose()
    assert result is not None
    assert result.kind is TemporalSplitKind.EXCLUSION
    assert result.outgoing_end_seconds == pytest.approx(90.3)
    assert result.incoming_start_seconds == pytest.approx(92.9)


def test_hard_cut_can_be_replaced() -> None:
    assert propose(old=TemporalSplitDecision(TemporalSplitKind.HARD_CUT, 88, 88)) is not None


@pytest.mark.parametrize(
    "match",
    [
        replace(MATCH, similarity=0.969),
        replace(MATCH, similarity=float("nan")),
        replace(MATCH, similarity=1.1),
        replace(MATCH, digest="b" * 64),
        replace(MATCH, start_seconds=87),
        replace(MATCH, end_seconds=90.2),
        replace(MATCH, end_seconds=99),
        replace(MATCH, start_seconds=float("inf")),
    ],
)
def test_unsafe_match_abstains(match: RecurrenceEvidence) -> None:
    assert propose(match) is None


def test_no_approval_no_authority() -> None:
    assert propose(approved=frozenset()) is None


def test_ambiguous_match_abstains() -> None:
    assert propose(extra=(MATCH,)) is None


def test_geometry_guards() -> None:
    assert propose(previous=89) is None
    assert propose(following=94) is None
    assert propose(start=90) is None
    assert propose(old=TemporalSplitDecision(TemporalSplitKind.HARD_CUT, 120, 120)) is None


def test_previous_authority_and_crossfade_protected() -> None:
    assert propose(label="experimental_membership_cut") is None
    assert propose(old=TemporalSplitDecision(TemporalSplitKind.CROSSFADE, 91, 94)) is None


def test_verified_insert_bypasses_pad_only_when_enabled(
    monkeypatch: pytest.MonkeyPatch, experiment
) -> None:
    outgoing = TrackCandidate("A", 0, 0, 10, 0.1)
    incoming = TrackCandidate("B", 10000, 100, 10010, 100.1)
    boundary = BoundaryResolution(
        track=incoming,
        match=None,
        relation=None,
        temporal=OLD,
        split=SplitDecision(kind=SplitKind.EXCLUSION, outgoing_end=9700, incoming_start=10500),
        decision_origin=RECURRENCE_INSERT_ORIGIN,
    )
    transition = TrackTransition(outgoing=outgoing, incoming=incoming, boundary=boundary)
    experiment.set("BRYNSE_RECURRENCE_SHADOW", "1")
    experiment.set("BRYNSE_EXCLUSION_GATE", "pad")
    experiment.set("BRYNSE_RECURRENCE_AUTHORITY", "0")
    assert _prepare_uncertain_publication(transition, enabled=True).boundary.decision_origin == (
        PADDING_ORIGIN
    )
    experiment.set("BRYNSE_RECURRENCE_AUTHORITY", "1")
    assert _prepare_uncertain_publication(transition, enabled=True) is transition
    ordinary = replace(
        transition, boundary=replace(boundary, decision_origin="router:interstitial")
    )
    assert _prepare_uncertain_publication(ordinary, enabled=True).boundary.decision_origin == (
        PADDING_ORIGIN
    )
