"""Experimental, opt-in speech insertion evidence."""

import json
import os

# Required for the optional, operator-configured local specialist.
import subprocess  # nosec B404
import tempfile
from math import isfinite
from pathlib import Path

from brynse.models import DecodedPcm, TemporalSplitDecision, TemporalSplitKind

SPEECH_INSERT_ORIGIN = "experimental_speech_insert"


def speech_enabled() -> bool:
    return (
        os.environ.get("BRYNSE_SPEECH_AUTHORITY") == "1"
        and os.environ.get("BRYNSE_EXCLUSION_GATE") == "pad"
    )


def propose_speech_insert(
    *,
    pcm: DecodedPcm,
    origin: float,
    end: float,
    reference: float,
    previous: float,
    following: float | None,
    decision: TemporalSplitDecision,
    decision_origin: str | None,
) -> TemporalSplitDecision | None:
    if not speech_enabled() or pcm.sample_rate != 16000:
        return None
    if decision_origin not in ("router:interstitial", "router:bounded_insert"):
        return None
    if decision.kind not in (TemporalSplitKind.EXCLUSION, TemporalSplitKind.HARD_CUT):
        return None
    if not all(isfinite(x) for x in (origin, end, reference, previous)):
        return None
    # Do not consume a short titled segment or its following boundary.
    if reference - previous < 35 or (
        following is not None and (not isfinite(following) or following - reference < 30)
    ):
        return None
    left = max(origin, reference - 24)
    right = min(end, reference + 24)
    if right - left < 40:
        return None
    start = max(0, round((left - origin) * 16000))
    stop = min(pcm.sample_count, round((right - origin) * 16000))
    try:
        executable = os.environ["BRYNSE_SPEECH_PYTHON"]
        worker = os.environ["BRYNSE_SPEECH_WORKER"]
        # Both paths are trusted local operator configuration, never stream metadata.
        executable_path = Path(executable)
        worker_path = Path(worker)
        if not (
            executable_path.is_absolute()
            and worker_path.is_absolute()
            and executable_path.is_file()
            and os.access(executable_path, os.X_OK)
            and worker_path.is_file()
        ):
            return None
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / "result.json"
            subprocess.run(  # nosec B603 - fixed argv, trusted operator paths, no shell
                [executable, worker, str(result)],
                input=pcm.data[start * 2 : stop * 2],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=40,
                check=True,
            )
            with result.open("rb") as handle:
                raw = handle.read(65537)
            if len(raw) > 65536:
                return None
            spans = json.loads(raw)
        if not isinstance(spans, list) or len(spans) != 1:
            return None
        span = spans[0]
        if (
            not isinstance(span, list)
            or len(span) != 2
            or any(type(x) not in (int, float) for x in span)
        ):
            return None
        lo, hi = (origin + start / 16000 + float(x) for x in span)
        if not (
            left + 1 <= lo < hi <= right - 1
            and 4 <= hi - lo <= 20
            and previous + 12 <= lo
            and reference - 24 <= lo
            and reference - 12 <= hi <= reference + 12
            and (following is None or hi <= following - 12)
            and abs(hi - decision.outgoing_end_seconds) <= 8
            and abs(hi - decision.incoming_start_seconds) <= 16
        ):
            return None
        return TemporalSplitDecision(
            kind=TemporalSplitKind.EXCLUSION, outgoing_end_seconds=lo, incoming_start_seconds=hi
        )
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        return None
