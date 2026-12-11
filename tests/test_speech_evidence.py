import numpy as np
import pytest

from brynse.speech_evidence import speech_descriptors


def test_empty_and_partial():
    assert speech_descriptors(b"").shape == (0, 6)
    assert speech_descriptors(bytes(31998)).shape == (0, 6)


def test_silence():
    rows = speech_descriptors(bytes(64000))
    assert rows.shape == (2, 6)
    assert np.isfinite(rows).all()
    assert (rows[:, 1] == 1).all()
    assert (rows[:, 4] == 0).all()


@pytest.mark.parametrize("size", [1, 90 * 32000 + 2])
def test_invalid(size):
    with pytest.raises(ValueError):
        speech_descriptors(bytes(size))


def test_tone_and_noise():
    tone = (10000 * np.sin(2 * np.pi * 200 * np.arange(16000) / 16000)).astype("<i2")
    noise = np.random.default_rng(42).integers(-10000, 10000, 16000, dtype=np.int16)
    a = speech_descriptors(tone.tobytes())
    b = speech_descriptors(noise.astype("<i2").tobytes())
    assert a[0, 4] > b[0, 4]
    assert a[0, 3] < b[0, 3]
