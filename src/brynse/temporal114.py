"""Experimental joint temporal objective. No exclusion or publication authority."""

import numpy as np


def temporal_cut(
    times: np.ndarray,
    margins: np.ndarray,
    energy: np.ndarray,
    vectors: np.ndarray,
    active: np.ndarray,
) -> tuple[float, float, float]:
    times = np.asarray(times, dtype=float)
    margins = np.asarray(margins, dtype=float)
    energy = np.asarray(energy, dtype=float)
    active = np.asarray(active, dtype=bool)
    n = len(times)
    if (
        n < 20
        or margins.shape != (n,)
        or energy.shape != (n,)
        or active.shape != (n,)
        or vectors.shape[0] != n
    ):
        raise ValueError("geometry")
    if not all(np.isfinite(x).all() for x in (times, margins, energy, vectors)) or np.any(
        np.diff(times) <= 0
    ):
        raise ValueError("invalid observations")
    # Three ordered states: outgoing, bounded transition, incoming.
    # Transition is uncertainty, not foreign audio. All samples retain ownership.
    # Compare complete paths, not a silence-based correction to the membership cut.
    if not active.any():
        raise ValueError("no active observations")
    # Normalized relative power: attenuate unreliable membership observations
    # in quiet tails without promoting silence to a transition or deleting audio.
    # A common gain shift cancels; clip before exponentiation for numeric safety.
    relative_db = np.minimum(0.0, energy - np.median(energy[active]))
    reliability = np.power(10.0, relative_db / 10.0)
    margin = np.where(active, margins * reliability, 0.0)
    prefix = np.r_[0.0, np.cumsum(margin)]
    # Normalize envelope to local active median; silence is not a class label.
    level = np.clip((energy - np.median(energy[active])) / 30.0, -2.0, 1.0)
    best = None
    for a in range(10, n - 10):
        for b in range(a, min(a + 31, n - 9)):
            # Reliability-weighted membership outside transition; transition costs duration.
            score = -prefix[a] + prefix[n] - prefix[b] - 0.025 * (b - a)
            if b > a:
                left = level[max(0, a - 10) : a].mean()
                middle = level[a:b].mean()
                right = level[b : min(n, b + 10)].mean()
                # Joint decay and recovery, no credit for a one-sided dip.
                envelope = max(0.0, min(left - middle, right - middle))
                # Require acoustic contrast on either side of the transition.
                va = vectors[max(0, a - 10) : a][active[max(0, a - 10) : a]]
                vb = vectors[b : min(n, b + 10)][active[b : min(n, b + 10)]]
                contrast = (
                    max(0.0, 1.0 - float(va.mean(0) @ vb.mean(0))) if len(va) and len(vb) else 0.0
                )
                score += min(1.0, envelope) * min(1.0, contrast) * 1.5
            key = (float(score), -(b - a), -a)
            if best is None or key > best[0]:
                best = (key, a, b)
    if best is None:
        raise ValueError("no admissible temporal path")
    _, a, b = best
    cut = float((times[a - 1] + times[min(b, n - 1)]) / 2)
    return cut, float(times[a - 1]), float(times[min(b, n - 1)])


def selftest() -> None:
    t = np.arange(100) * 0.1
    m = np.r_[np.full(50, -0.2), np.full(50, 0.2)]
    e = np.full(100, -15.0)
    v = np.zeros((100, 2))
    v[:50, 0] = 1
    v[50:, 1] = 1
    active = np.ones(100, bool)
    cut, lo, hi = temporal_cut(t, m, e, v, active)
    if not (abs(cut - 4.95) < 0.11 and lo <= cut <= hi):
        raise RuntimeError("selftest control failed: 6")
    e[15:30] = -100
    active[15:30] = False
    cut, _, _ = temporal_cut(t, m, e, v, active)
    if not (abs(cut - 4.95) < 0.11):
        raise RuntimeError("selftest control failed: 7")
    shifted, _, _ = temporal_cut(t, m, e + 35.0, v, active)
    if not (shifted == cut):
        raise RuntimeError("selftest control failed: 8")
    print("TEMPORAL_SYNTHETIC=PASS GAIN_INVARIANCE=PASS")


if __name__ == "__main__":
    selftest()
