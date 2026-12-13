from dataclasses import replace

import pytest

from brynse.membership_boundary import MembershipBoundaryProposal
from brynse.membership_spectral import combine_local_peaks


def proposal():
    return MembershipBoundaryProposal(10.0, 9.1, 10.9, 20, 20, 1.0, 50)


def test_two_scales():
    assert combine_local_peaks(proposal(), (0.2, 0.99, 10.2), (0.1, 0.99, 9.9)) == (0.2, 0.99, 10.2)


@pytest.mark.parametrize(
    "short,long",
    [
        (None, (0.1, 0.99, 9.9)),
        ((0.2, 0.97, 10.2), (0.1, 0.99, 9.9)),
        ((0.2, 0.99, 10.2), (0.4, 0.99, 9.6)),
        ((0.2, 0.99, 10.3), (0.1, 0.99, 9.9)),
        ((0.2, 0.99, 10.2), (0.1, float("nan"), 9.9)),
        ((0.6, 0.99, 10.6), (0.1, 0.99, 9.9)),
    ],
)
def test_reject(short, long):
    assert combine_local_peaks(proposal(), short, long) is None


def test_wide():
    assert (
        combine_local_peaks(
            replace(proposal(), uncertainty_start_seconds=7.0), (0.2, 0.99, 10.2), (0.1, 0.99, 9.9)
        )
        is None
    )
