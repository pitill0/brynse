from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from brynse.recurrence_context import observe_recurrences
from brynse.recurrence_library import enroll


def audio() -> NDArray[np.int16]:
    return np.random.default_rng(42).integers(-16000, 16000, 48000, dtype=np.int16)


def test_absolute_time_and_scope(tmp_path: Path) -> None:
    reference = audio()
    digest = enroll(tmp_path, "a", reference)
    pcm = np.concatenate((np.zeros(16000, dtype=np.int16), reference))
    matches = observe_recurrences(
        root=tmp_path, station="a", digests=(digest,), pcm=pcm, origin=100, reference=102
    )
    assert len(matches) == 1
    assert matches[0].digest == digest
    assert matches[0].start_seconds == 101
    assert matches[0].end_seconds == 104
    with pytest.raises(FileNotFoundError):
        observe_recurrences(
            root=tmp_path, station="b", digests=(digest,), pcm=pcm, origin=100, reference=102
        )


def test_outside_context(tmp_path: Path) -> None:
    reference = audio()
    digest = enroll(tmp_path, "a", reference)
    pcm = np.concatenate((reference, np.zeros(320000, dtype=np.int16)))
    assert not observe_recurrences(
        root=tmp_path, station="a", digests=(digest,), pcm=pcm, origin=0, reference=20, radius=2
    )


@pytest.mark.parametrize(
    "origin,reference,radius", [(float("nan"), 0, 1), (-1, 0, 1), (0, 4, 1), (0, 1, 25)]
)
def test_invalid_geometry(tmp_path: Path, origin: float, reference: float, radius: float) -> None:
    with pytest.raises(ValueError):
        observe_recurrences(
            root=tmp_path,
            station="a",
            digests=(),
            pcm=audio(),
            origin=origin,
            reference=reference,
            radius=radius,
        )


def test_duplicate_references(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        observe_recurrences(
            root=tmp_path, station="a", digests=("x", "x"), pcm=audio(), origin=0, reference=1
        )
