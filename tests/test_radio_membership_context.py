"""Live membership references may not cross neighbouring metadata."""

from brynse.integrations.radio.membership_context import reference_geometry


def test_full_reference_geometry() -> None:
    result = reference_geometry(
        origin=58,
        end=142,
        previous=30,
        reference=100,
        following=180,
    )

    assert result is not None
    left, observation, right = result

    assert left.start_seconds == 58
    assert left.end_seconds == 88
    assert observation.start_seconds == 88
    assert observation.end_seconds == 112
    assert right.start_seconds == 112
    assert right.end_seconds == 142


def test_neighbouring_metadata_limits_references() -> None:
    result = reference_geometry(
        origin=58,
        end=142,
        previous=70,
        reference=100,
        following=130,
    )

    assert result is not None
    left, _, right = result

    assert left.start_seconds == 82
    assert right.end_seconds == 118


def test_short_title_cannot_create_reference() -> None:
    assert (
        reference_geometry(
            origin=58,
            end=142,
            previous=30,
            reference=100,
            following=113,
        )
        is None
    )


def test_insufficient_retained_audio_abstains() -> None:
    assert (
        reference_geometry(
            origin=90,
            end=142,
            previous=30,
            reference=100,
            following=None,
        )
        is None
    )
