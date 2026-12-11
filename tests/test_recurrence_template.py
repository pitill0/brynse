import numpy as np
import pytest

from brynse.recurrence_template import match_template


def test_known_fragment() -> None:
    rng = np.random.default_rng(42)
    template = rng.integers(-10000, 10000, 48000, dtype=np.int16)
    # Distinct temporal/spectral structure instead of stationary white noise.
    for i in range(30):
        t = np.arange(1600) / 16000
        template[i * 1600 : (i + 1) * 1600] = (
            12000 * np.sin(2 * np.pi * (200 + 97 * i) * t)
        ).astype(np.int16)
    search = np.concatenate(
        (np.zeros(16000, dtype=np.int16), template, np.zeros(32000, dtype=np.int16), template)
    )
    matches = match_template(template, search)
    assert [m.start_seconds for m in matches] == [1.0, 6.0]


def test_silence_abstains() -> None:
    silence = np.zeros(48000, dtype=np.int16)
    assert match_template(silence, silence) == ()


def test_invalid_duration() -> None:
    with pytest.raises(ValueError):
        match_template(np.zeros(100, dtype=np.int16), np.zeros(48000, dtype=np.int16))
