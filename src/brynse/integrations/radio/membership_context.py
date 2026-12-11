"""Diagnostic membership proposals from available live radio context."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, replace

from brynse.acoustic import AcousticWindowExtractor, FfmpegAcousticDecoder
from brynse.buffer import EncodedAudioRingBuffer
from brynse.frames import IncrementalFrameTimeline
from brynse.integrations.radio.models import TrackCandidate
from brynse.integrations.radio.orchestrator import BoundaryResolution
from brynse.integrations.radio.station_publication import project_station_region
from brynse.integrations.radio.station_shadow import StationShadow
from brynse.matching import TemporalSplitAligner
from brynse.membership_abstention import ABSTENTION_CUT_ORIGIN, propose_abstention_cut
from brynse.membership_authority import (
    DISPLACED_EXCLUSION_CUT_ORIGIN,
    HARD_CUT_ORIGIN,
    MEMBERSHIP_CUT_ORIGIN,
    is_displaced_exclusion_candidate,
    propose_displaced_exclusion_cut,
    propose_exclusion_cut,
    propose_hard_cut_correction,
)
from brynse.membership_boundary import propose_membership_boundary
from brynse.membership_observer import MembershipInterval, observe_membership
from brynse.membership_spectral import (
    combine_local_peaks,
    refine_spectral_proposal,
    spectral_peak_evidence,
)
from brynse.models import SplitDecision, SplitKind, TemporalSplitDecision, TemporalSplitKind
from brynse.pcm_membership import extract_membership_features
from brynse.recurrence_authority import (
    RECURRENCE_INSERT_ORIGIN,
    propose_recurrence_insert,
    recurrence_authority_enabled,
)
from brynse.recurrence_shadow import log_recurrence_shadow
from brynse.speech_authority import SPEECH_INSERT_ORIGIN, propose_speech_insert

_LOG = logging.getLogger(__name__)


def reference_geometry(
    *,
    origin: float,
    end: float,
    previous: float,
    reference: float,
    following: float | None,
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


class LiveMembershipContextObserver:
    """Observe boundary proposals without influencing session decisions."""

    def __init__(
        self,
        *,
        ffmpeg_binary: str = "ffmpeg",
        authority: bool = False,
        hard_cut_authority: bool = False,
        station_shadow: StationShadow | None = None,
    ) -> None:
        self._station_shadow = station_shadow
        self._authority = authority
        self._hard_cut_authority = hard_cut_authority
        self._extractor = AcousticWindowExtractor(search_radius_seconds=42.0)
        self._decoder = FfmpegAcousticDecoder(
            ffmpeg_binary=ffmpeg_binary,
            output_sample_rate=16000,
        )

    def resolve_station_pair(
        self,
        *,
        previous: TrackCandidate,
        station_item: TrackCandidate,
        incoming: TrackCandidate,
        timeline: IncrementalFrameTimeline,
        ring_buffer: EncodedAudioRingBuffer,
    ) -> BoundaryResolution | None:
        """Resolve an explicitly queued A/X/B triple, never a speculative next title."""
        if self._station_shadow is None:
            return None
        reference = station_item.start_time_seconds
        following = incoming.start_time_seconds
        if not previous.start_time_seconds < reference < following:
            return None
        window = self._extractor.extract(
            candidate_time_seconds=reference, timeline=timeline, ring_buffer=ring_buffer
        )
        if window is None:
            return None
        pcm = self._decoder.decode(window)
        observation = self._station_shadow.observe(
            pcm, window.start_time_seconds, reference, following
        )
        boundary = BoundaryResolution(
            track=incoming,
            match=None,
            relation=None,
            temporal=TemporalSplitDecision(
                kind=TemporalSplitKind.HARD_CUT,
                outgoing_end_seconds=following,
                incoming_start_seconds=following,
            ),
            split=SplitDecision(
                kind=SplitKind.HARD_CUT,
                outgoing_end=incoming.start_offset,
                incoming_start=incoming.start_offset,
            ),
        )
        projected = project_station_region(observation, boundary, timeline, ring_buffer)
        if projected is None:
            return None
        left = projected.split.outgoing_end
        right = projected.split.incoming_start
        if left is None or right is None or not previous.start_offset < left < right:
            return None
        return replace(projected, decision_origin="station-region-pair")

    def observe(
        self,
        *,
        previous: TrackCandidate,
        incoming: TrackCandidate,
        following: float | None,
        boundary: BoundaryResolution,
        timeline: IncrementalFrameTimeline,
        ring_buffer: EncodedAudioRingBuffer,
    ) -> BoundaryResolution:
        selected = boundary
        started = time.monotonic()
        reference = incoming.start_time_seconds

        row: dict[str, object] = {
            "previous": previous.start_time_seconds,
            "reference": reference,
            "following": following,
            "legacy_kind": boundary.temporal.kind.value,
            "legacy_origin": boundary.decision_origin,
            "legacy_outgoing": float(boundary.temporal.outgoing_end_seconds),
            "legacy_incoming": float(boundary.temporal.incoming_start_seconds),
            "status": "no_window",
            "proposal": None,
        }

        try:
            window = self._extractor.extract(
                candidate_time_seconds=reference,
                timeline=timeline,
                ring_buffer=ring_buffer,
            )

            if window is not None:
                pcm = self._decoder.decode(window)
                if self._station_shadow is not None:
                    try:
                        station_observation = self._station_shadow.observe(
                            pcm, window.start_time_seconds, reference, following
                        )
                        row["station_shadow"] = station_observation
                        projection = project_station_region(
                            station_observation, boundary, timeline, ring_buffer
                        )
                        if projection is not None:
                            row["station_f2_shadow"] = {
                                "outgoing_end": projection.split.outgoing_end,
                                "incoming_start": projection.split.incoming_start,
                                "publication_authorized": False,
                            }
                    except Exception:
                        row["station_shadow"] = {"status": "error"}

                recurrence_matches = log_recurrence_shadow(
                    pcm=pcm, origin=window.start_time_seconds, reference=reference
                )

                origin = window.start_time_seconds
                end = min(
                    window.end_time_seconds,
                    origin + pcm.sample_count / pcm.sample_rate,
                )

                row.update(
                    {
                        "origin": origin,
                        "end": end,
                        "available_before": reference - origin,
                        "available_after": end - reference,
                        "status": "invalid_geometry",
                    }
                )

                intervals = reference_geometry(
                    origin=origin,
                    end=end,
                    previous=previous.start_time_seconds,
                    reference=reference,
                    following=following,
                )

                if intervals is not None:
                    left, observation, right = intervals

                    features = extract_membership_features(
                        pcm=pcm,
                        absolute_start_time_seconds=origin,
                    )

                    evidence = observe_membership(
                        features=features,
                        outgoing=left,
                        observation=observation,
                        incoming=right,
                    )

                    proposal = propose_membership_boundary(evidence)
                    spectral_corroborated = False
                    spectral_evidence: tuple[float, float, float] | None = None
                    row["spectral_refined"] = False
                    if (
                        self._authority
                        and os.environ.get("BRYNSE_SPECTRAL_AUTHORITY") == "1"
                        and proposal is not None
                        and 2.0
                        < proposal.uncertainty_end_seconds - proposal.uncertainty_start_seconds
                        <= 4.0
                        and proposal.directional_agreement >= 0.95
                        and min(reference - origin, end - reference) >= 41.9
                    ):
                        try:
                            spectral_evidence = spectral_peak_evidence(
                                pcm=pcm,
                                origin=origin,
                                reference=reference,
                                cut=proposal.time_seconds,
                            )
                            spectral_corroborated = (
                                spectral_evidence is not None
                                and spectral_evidence[0] <= 0.5
                                and spectral_evidence[1] >= 0.98
                            )
                        except Exception:
                            _LOG.exception("MEMBERSHIP_SPECTRAL_ERROR")
                    row["spectral_evidence"] = spectral_evidence
                    row["spectral_corroborated"] = spectral_corroborated
                    if self._authority:
                        temporal = propose_exclusion_cut(
                            decision=boundary.temporal,
                            origin=boundary.decision_origin,
                            proposal=proposal,
                            spectral_corroborated=spectral_corroborated,
                            available_before=reference - origin,
                            available_after=end - reference,
                        )
                        origin_label = MEMBERSHIP_CUT_ORIGIN
                        if temporal is None and self._hard_cut_authority:
                            temporal = propose_hard_cut_correction(
                                decision=boundary.temporal,
                                origin=boundary.decision_origin,
                                proposal=proposal,
                                spectral_corroborated=spectral_corroborated,
                                available_before=reference - origin,
                                available_after=end - reference,
                                reference=reference,
                                previous=previous.start_time_seconds,
                                following=following,
                                allow_long_correction=os.environ.get("BRYNSE_LONG_CUT_AUTHORITY")
                                == "1",
                            )
                            origin_label = HARD_CUT_ORIGIN
                        if (
                            temporal is not None
                            and proposal is not None
                            and spectral_corroborated
                            and os.environ.get("BRYNSE_SPECTRAL_REFINEMENT") == "1"
                        ):
                            refined = refine_spectral_proposal(proposal, spectral_evidence)
                            if refined is not proposal:
                                if origin_label == MEMBERSHIP_CUT_ORIGIN:
                                    refined_temporal = propose_exclusion_cut(
                                        decision=boundary.temporal,
                                        origin=boundary.decision_origin,
                                        proposal=refined,
                                        spectral_corroborated=True,
                                        available_before=reference - origin,
                                        available_after=end - reference,
                                    )
                                else:
                                    refined_temporal = propose_hard_cut_correction(
                                        decision=boundary.temporal,
                                        origin=boundary.decision_origin,
                                        proposal=refined,
                                        spectral_corroborated=True,
                                        available_before=reference - origin,
                                        available_after=end - reference,
                                        reference=reference,
                                        previous=previous.start_time_seconds,
                                        following=following,
                                        allow_long_correction=os.environ.get(
                                            "BRYNSE_LONG_CUT_AUTHORITY"
                                        )
                                        == "1",
                                    )
                                if refined_temporal is not None:
                                    refined_split = TemporalSplitAligner().align(
                                        decision=refined_temporal, timeline=timeline
                                    )
                                    candidate = refined_split.outgoing_end
                                    old_end = boundary.split.outgoing_end
                                    old_start = boundary.split.incoming_start
                                    if (
                                        candidate is not None
                                        and refined_split.incoming_start == candidate
                                        and old_end is not None
                                        and old_start is not None
                                        and (
                                            (
                                                origin_label == MEMBERSHIP_CUT_ORIGIN
                                                and old_end < candidate < old_start
                                            )
                                            or (
                                                origin_label == HARD_CUT_ORIGIN
                                                and old_end == old_start
                                                and candidate != old_end
                                            )
                                        )
                                    ):
                                        temporal = refined_temporal
                                        row["spectral_refined"] = True
                                        row["spectral_refined_time"] = refined.time_seconds
                        if temporal is not None:
                            split = TemporalSplitAligner().align(
                                decision=temporal, timeline=timeline
                            )
                            old_end = boundary.split.outgoing_end
                            old_start = boundary.split.incoming_start
                            cut = split.outgoing_end
                            if (
                                old_end is not None
                                and old_start is not None
                                and cut is not None
                                and split.incoming_start == cut
                                and (
                                    (
                                        origin_label == MEMBERSHIP_CUT_ORIGIN
                                        and old_end < cut < old_start
                                    )
                                    or (
                                        origin_label == HARD_CUT_ORIGIN
                                        and old_end == old_start
                                        and cut != old_end
                                    )
                                )
                            ):
                                selected = replace(
                                    boundary,
                                    temporal=temporal,
                                    split=split,
                                    decision_origin=origin_label,
                                )

                    if (
                        selected is boundary
                        and self._authority
                        and os.environ.get("BRYNSE_DISPLACED_EXCLUSION_AUTHORITY") == "1"
                        and os.environ.get("BRYNSE_SPECTRAL_AUTHORITY") == "1"
                        and (
                            os.environ.get("BRYNSE_EXCLUSION_GATE") == "pad"
                            or os.environ.get("BRYNSE_SEPARATE_CUT_EXPERIMENT") == "1"
                        )
                        and proposal is not None
                        and is_displaced_exclusion_candidate(
                            decision=boundary.temporal,
                            origin=boundary.decision_origin,
                            proposal=proposal,
                            available_before=reference - origin,
                            available_after=end - reference,
                            reference=reference,
                            previous=previous.start_time_seconds,
                            following=following,
                        )
                    ):
                        # Narrow proposals did not need the spectral observer
                        # under the interior-cut policy. Corroborate them now.
                        exterior_evidence = spectral_evidence
                        if exterior_evidence is None:
                            exterior_evidence = spectral_peak_evidence(
                                pcm=pcm,
                                origin=origin,
                                reference=reference,
                                cut=proposal.time_seconds,
                            )
                        row["displaced_exclusion_evidence"] = exterior_evidence
                        exterior = propose_displaced_exclusion_cut(
                            decision=boundary.temporal,
                            origin=boundary.decision_origin,
                            proposal=proposal,
                            spectral_evidence=exterior_evidence,
                            available_before=reference - origin,
                            available_after=end - reference,
                            reference=reference,
                            previous=previous.start_time_seconds,
                            following=following,
                        )
                        if (
                            exterior is None
                            and os.environ.get("BRYNSE_MULTISCALE_AUTHORITY") == "1"
                            and boundary.decision_origin == "router:interstitial"
                            and exterior_evidence is not None
                            and exterior_evidence[0] > 0.5
                        ):
                            short = spectral_peak_evidence(
                                pcm=pcm,
                                origin=origin,
                                reference=reference,
                                cut=proposal.time_seconds,
                                local_peak=True,
                            )
                            long = spectral_peak_evidence(
                                pcm=pcm,
                                origin=origin,
                                reference=reference,
                                cut=proposal.time_seconds,
                                window_frames=100,
                                local_peak=True,
                            )
                            combined = combine_local_peaks(proposal, short, long)
                            row["multiscale_evidence"] = {
                                "short": short,
                                "long": long,
                                "combined": combined,
                            }
                            if combined is not None:
                                exterior = propose_displaced_exclusion_cut(
                                    decision=boundary.temporal,
                                    origin=boundary.decision_origin,
                                    proposal=proposal,
                                    spectral_evidence=combined,
                                    available_before=reference - origin,
                                    available_after=end - reference,
                                    reference=reference,
                                    previous=previous.start_time_seconds,
                                    following=following,
                                )
                        if exterior is not None:
                            exterior_split = TemporalSplitAligner().align(
                                decision=exterior, timeline=timeline
                            )
                            aligned = exterior_split.outgoing_end
                            original_end = boundary.split.outgoing_end
                            original_start = boundary.split.incoming_start
                            if (
                                aligned is not None
                                and exterior_split.incoming_start == aligned
                                and original_end is not None
                                and original_start is not None
                                and original_end < original_start
                                and ring_buffer.start_offset < aligned < ring_buffer.end_offset
                                and (
                                    (
                                        exterior.outgoing_end_seconds
                                        < boundary.temporal.outgoing_end_seconds
                                        and aligned < original_end
                                    )
                                    or (
                                        exterior.outgoing_end_seconds
                                        > boundary.temporal.incoming_start_seconds
                                        and aligned > original_start
                                    )
                                )
                            ):
                                selected = replace(
                                    boundary,
                                    temporal=exterior,
                                    split=exterior_split,
                                    decision_origin=DISPLACED_EXCLUSION_CUT_ORIGIN,
                                )
                                row["displaced_exclusion_cut"] = exterior.outgoing_end_seconds

                    if (
                        selected is boundary
                        and proposal is None
                        and self._authority
                        and self._hard_cut_authority
                        and os.environ.get("BRYNSE_ABSTENTION_AUTHORITY") == "1"
                        and os.environ.get("BRYNSE_SPECTRAL_AUTHORITY") == "1"
                        and (
                            os.environ.get("BRYNSE_EXCLUSION_GATE") == "pad"
                            or os.environ.get("BRYNSE_SEPARATE_CUT_EXPERIMENT") == "1"
                        )
                        and boundary.temporal.kind.value == "hard_cut"
                        and boundary.decision_origin == "router:interstitial"
                        and abs(boundary.temporal.outgoing_end_seconds - reference) <= 0.05
                        and min(reference - origin, end - reference) >= 41.9
                    ):
                        fallback_peak = spectral_peak_evidence(
                            pcm=pcm,
                            origin=origin,
                            reference=reference,
                            cut=reference,
                            window_frames=100,
                        )
                        row["abstention_spectral_evidence"] = fallback_peak
                        fallback = (
                            None
                            if fallback_peak is None
                            else propose_abstention_cut(
                                decision=boundary.temporal,
                                origin=boundary.decision_origin,
                                evidence=evidence,
                                peak=fallback_peak[2],
                                reference=reference,
                                previous=previous.start_time_seconds,
                                following=following,
                                available_before=reference - origin,
                                available_after=end - reference,
                            )
                        )
                        if fallback is not None:
                            aligned_split = TemporalSplitAligner().align(
                                decision=fallback, timeline=timeline
                            )
                            offset = aligned_split.outgoing_end
                            if (
                                offset is not None
                                and aligned_split.incoming_start == offset
                                and ring_buffer.start_offset < offset < ring_buffer.end_offset
                                and boundary.split.outgoing_end == boundary.split.incoming_start
                                and offset != boundary.split.outgoing_end
                            ):
                                selected = replace(
                                    boundary,
                                    temporal=fallback,
                                    split=aligned_split,
                                    decision_origin=ABSTENTION_CUT_ORIGIN,
                                )

                    row.update(
                        {
                            "reference_intervals": [
                                asdict(left),
                                asdict(right),
                            ],
                            "outgoing_frames": evidence.outgoing_reference_frames,
                            "incoming_frames": evidence.incoming_reference_frames,
                            "status": (
                                "proposed"
                                if proposal is not None
                                else evidence.status.value
                                if evidence.status.value != "available"
                                else "resolver_abstained"
                            ),
                            "proposal": (asdict(proposal) if proposal is not None else None),
                        }
                    )

                if selected is boundary and self._authority and recurrence_authority_enabled():
                    approved = frozenset(
                        os.environ.get("BRYNSE_RECURRENCE_APPROVED_DIGESTS", "").split(",")
                    ) - {""}
                    insertion = propose_recurrence_insert(
                        decision=boundary.temporal,
                        decision_origin=boundary.decision_origin,
                        matches=recurrence_matches,
                        approved=approved,
                        origin=origin,
                        end=end,
                        reference=reference,
                        previous=previous.start_time_seconds,
                        following=following,
                    )
                    if insertion is not None:
                        split = TemporalSplitAligner().align(decision=insertion, timeline=timeline)
                        left_offset, right_offset = split.outgoing_end, split.incoming_start
                        if (
                            split.kind.value == "exclusion"
                            and left_offset is not None
                            and right_offset is not None
                            and ring_buffer.start_offset < left_offset < right_offset
                            and right_offset < ring_buffer.end_offset
                        ):
                            selected = replace(
                                boundary,
                                temporal=insertion,
                                split=split,
                                decision_origin=RECURRENCE_INSERT_ORIGIN,
                            )
                            row["verified_recurrence"] = asdict(recurrence_matches[0])

                if selected is boundary and self._authority:
                    speech = propose_speech_insert(
                        pcm=pcm,
                        origin=origin,
                        end=end,
                        reference=reference,
                        previous=previous.start_time_seconds,
                        following=following,
                        decision=boundary.temporal,
                        decision_origin=boundary.decision_origin,
                    )
                    if speech is not None:
                        split = TemporalSplitAligner().align(decision=speech, timeline=timeline)
                        left_offset, right_offset = split.outgoing_end, split.incoming_start
                        if (
                            split.kind.value == "exclusion"
                            and left_offset is not None
                            and right_offset is not None
                            and ring_buffer.start_offset
                            < left_offset
                            < right_offset
                            < ring_buffer.end_offset
                        ):
                            selected = replace(
                                boundary,
                                temporal=speech,
                                split=split,
                                decision_origin=SPEECH_INSERT_ORIGIN,
                            )
                            row["speech_interval"] = [
                                speech.outgoing_end_seconds,
                                speech.incoming_start_seconds,
                            ]

        except Exception as exc:
            selected = boundary
            row["status"] = "error"
            row["error"] = repr(exc)

        row["authority_applied"] = selected is not boundary
        row["final_origin"] = selected.decision_origin
        row["elapsed_ms"] = (time.monotonic() - started) * 1000

        _LOG.info(
            "LIVE_MEMBERSHIP %s",
            json.dumps(row, allow_nan=False),
        )
        return selected
