"""Opt-in recurrence telemetry; never grants publication authority."""

import json
import logging
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np

from brynse.models import DecodedPcm
from brynse.recurrence_context import RecurrenceEvidence, observe_recurrences

_LOG = logging.getLogger(__name__)


def log_recurrence_shadow(
    *, pcm: DecodedPcm, origin: float, reference: float
) -> tuple[RecurrenceEvidence, ...]:
    if os.environ.get("BRYNSE_RECURRENCE_SHADOW") != "1":
        return ()
    try:
        if pcm.sample_rate != 16000:
            raise ValueError("expected 16 kHz PCM")
        root = Path(os.environ["BRYNSE_RECURRENCE_ROOT"])
        station = os.environ["BRYNSE_RECURRENCE_STATION"]
        digests = tuple(os.environ["BRYNSE_RECURRENCE_DIGESTS"].split(","))
        matches = observe_recurrences(
            root=root,
            station=station,
            digests=digests,
            pcm=np.frombuffer(pcm.data, dtype="<i2"),
            origin=origin,
            reference=reference,
        )
        _LOG.info(
            "LIVE_RECURRENCE %s",
            json.dumps(
                {"reference": reference, "matches": [asdict(m) for m in matches]}, allow_nan=False
            ),
        )
        return matches
    except Exception as exc:
        _LOG.warning("LIVE_RECURRENCE_ERROR %s", type(exc).__name__)
        return ()
