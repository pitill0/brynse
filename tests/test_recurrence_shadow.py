import json
import logging
from pathlib import Path

import numpy as np
import pytest

from brynse.models import DecodedPcm
from brynse.recurrence_library import enroll
from brynse.recurrence_shadow import log_recurrence_shadow


def test_shadow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    audio = np.random.default_rng(42).integers(-16000, 16000, 48000, dtype=np.int16)
    digest = enroll(tmp_path, "a", audio)
    pcm = DecodedPcm(16000, 1, 2, audio.astype("<i2").tobytes())
    monkeypatch.setenv("BRYNSE_RECURRENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("BRYNSE_RECURRENCE_STATION", "a")
    monkeypatch.setenv("BRYNSE_RECURRENCE_DIGESTS", digest)
    monkeypatch.setenv("BRYNSE_RECURRENCE_SHADOW", "0")
    with caplog.at_level(logging.INFO):
        log_recurrence_shadow(pcm=pcm, origin=100, reference=101)
        assert not caplog.records
        monkeypatch.setenv("BRYNSE_RECURRENCE_SHADOW", "1")
        log_recurrence_shadow(pcm=pcm, origin=100, reference=101)
    row = json.loads(caplog.records[-1].getMessage().split(" ", 1)[1])
    assert row["matches"][0]["start_seconds"] == 100
    monkeypatch.setenv("BRYNSE_RECURRENCE_STATION", "b")
    log_recurrence_shadow(pcm=pcm, origin=100, reference=101)
    assert "LIVE_RECURRENCE_ERROR" in caplog.records[-1].getMessage()
