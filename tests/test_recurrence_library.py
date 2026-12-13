from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from brynse.recurrence_library import enroll, load_reference


def reference() -> NDArray[np.int16]:
    return np.random.default_rng(42).integers(-16000, 16000, 48000, dtype=np.int16)


def test_roundtrip(tmp_path: Path) -> None:
    pcm = reference()
    digest = enroll(tmp_path, "station/a", pcm)
    assert enroll(tmp_path, "station/a", pcm) == digest
    np.testing.assert_array_equal(load_reference(tmp_path, "station/a", digest), pcm)
    assert len(list(tmp_path.rglob("*.pcm"))) == 1


def test_station_isolation(tmp_path: Path) -> None:
    digest = enroll(tmp_path, "a", reference())
    with pytest.raises(FileNotFoundError):
        load_reference(tmp_path, "b", digest)


def test_corruption(tmp_path: Path) -> None:
    digest = enroll(tmp_path, "a", reference())
    next(tmp_path.rglob("*.pcm")).write_bytes(bytes(96000))
    with pytest.raises(ValueError, match="checksum"):
        load_reference(tmp_path, "a", digest)
    with pytest.raises(ValueError, match="checksum"):
        enroll(tmp_path, "a", reference())


def test_invalid(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_reference(tmp_path, "a", "../bad")
    with pytest.raises(ValueError):
        enroll(tmp_path, "a", np.zeros(48000, dtype=np.int16))
    with pytest.raises(ValueError):
        enroll(tmp_path, "", reference())
