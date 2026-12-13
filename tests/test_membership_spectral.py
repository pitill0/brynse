from dataclasses import replace

import numpy as np
import pytest

from brynse.membership_authority import propose_exclusion_cut, propose_hard_cut_correction
from brynse.membership_boundary import MembershipBoundaryProposal
from brynse.membership_spectral import corroborates_spectral_peak
from brynse.models import DecodedPcm, TemporalSplitDecision, TemporalSplitKind


@pytest.mark.parametrize("kind", [TemporalSplitKind.EXCLUSION, TemporalSplitKind.HARD_CUT])
def test_spectral_only_extends_uncertainty(kind):
    proposal = MembershipBoundaryProposal(105, 103.5, 106.5, 20, 20, 1.0, 100)
    args = dict(
        origin="router:interstitial", proposal=proposal, available_before=42.0, available_after=42.0
    )
    if kind is TemporalSplitKind.EXCLUSION:
        fn = propose_exclusion_cut
        args["decision"] = TemporalSplitDecision(kind, 110, 100)
    else:
        fn = propose_hard_cut_correction
        args.update(
            decision=TemporalSplitDecision(kind, 100, 100),
            reference=105.0,
            previous=60.0,
            following=150.0,
        )
    assert fn(**args) is None
    assert fn(**args, spectral_corroborated=True) is not None
    args["proposal"] = replace(proposal, uncertainty_end_seconds=108)
    assert fn(**args, spectral_corroborated=True) is None


def test_spectral_switch():
    t = np.arange(16000 * 30) / 16000
    samples = (12000 * np.sin(2 * np.pi * np.where(t < 15, 300, 2400) * t)).astype("<i2")
    pcm = DecodedPcm(sample_rate=16000, channels=1, sample_width_bytes=2, data=samples.tobytes())
    assert corroborates_spectral_peak(pcm=pcm, origin=0, reference=15, cut=15)
    assert not corroborates_spectral_peak(pcm=pcm, origin=0, reference=15, cut=18)


def test_silence_abstains():
    pcm = DecodedPcm(
        sample_rate=16000, channels=1, sample_width_bytes=2, data=bytes(16000 * 30 * 2)
    )
    assert not corroborates_spectral_peak(pcm=pcm, origin=0, reference=15, cut=15)
