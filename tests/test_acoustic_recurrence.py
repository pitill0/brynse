import numpy as np
import pytest

from brynse.acoustic_recurrence import find_acoustic_recurrences


def test_repeat_detected_without_labels() -> None:
    rng = np.random.default_rng(42)
    x = np.zeros(30 * 16000, dtype=np.int16)
    t = np.arange(1600) / 16000
    fragment = np.concatenate(
        [(12000 * np.sin(2 * np.pi * f * t)).astype(np.int16) for f in rng.integers(200, 3000, 32)]
    )
    x[16000 : 16000 + len(fragment)] = fragment
    x[23 * 16000 : 23 * 16000 + len(fragment)] = fragment
    result = find_acoustic_recurrences(x)
    assert any(
        abs(r.start_seconds - 1) <= 0.4 and abs(r.repeat_start_seconds - 23) <= 0.4 for r in result
    )


def test_silence_abstains() -> None:
    assert find_acoustic_recurrences(np.zeros(25 * 16000, dtype=np.int16)) == ()


def test_short_abstains() -> None:
    assert find_acoustic_recurrences(np.zeros(16000, dtype=np.int16)) == ()


@pytest.mark.parametrize("threshold", [float("nan"), 0.8, 1.1])
def test_invalid_threshold(threshold: float) -> None:
    with pytest.raises(ValueError):
        find_acoustic_recurrences(np.zeros(1, dtype=np.int16), threshold=threshold)


def test_invalid_shape() -> None:
    with pytest.raises(ValueError):
        find_acoustic_recurrences(np.zeros((2, 2), dtype=np.int16))


def test_invalid_dtype() -> None:
    with pytest.raises(ValueError):
        find_acoustic_recurrences(np.zeros(1, dtype=np.float32))  # type: ignore[arg-type]
