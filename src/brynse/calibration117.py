import numpy as np


def calibrate(a: np.ndarray, b: np.ndarray, margins: np.ndarray) -> tuple[np.ndarray, float, str]:
    # Blocked leave-out: reference scores cannot use the same local acoustic support.
    def affinity(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
        scores = q @ ref.T
        return np.partition(scores, -5, axis=1)[:, -5:].mean(axis=1)

    def own(x: np.ndarray) -> np.ndarray:
        scores = x @ x.T
        i = np.arange(len(x))
        scores[np.abs(i[:, None] - i[None, :]) <= 15] = -np.inf
        return np.partition(scores, -5, axis=1)[:, -5:].mean(axis=1)

    if min(len(a), len(b)) < 36:
        return margins, 0.0, "short_reference"
    left = float(np.median(affinity(a, b) - own(a)))
    right = float(np.median(own(b) - affinity(b, a)))
    if not np.isfinite([left, right]).all() or not left < 0 < right:
        return margins, 0.0, "not_separated"
    center = (left + right) / 2
    return margins - center, center, "calibrated"


def selftest() -> None:
    a = np.tile([1.0, 0.0, 0.0], (80, 1))
    b = np.tile([0.0, 1.0, 0.0], (80, 1))
    m = np.array([-0.2, 0.2])
    out, c, status = calibrate(a, b, m)
    if not (status == "calibrated" and c == 0 and np.array_equal(out, m)):
        raise RuntimeError("selftest control failed: 1")
    out, c, status = calibrate(a, a, m)
    if not (status == "not_separated" and np.array_equal(out, m)):
        raise RuntimeError("selftest control failed: 2")
    out, c, status = calibrate(a[:20], b, m)
    if not (status == "short_reference" and np.array_equal(out, m)):
        raise RuntimeError("selftest control failed: 3")
    # Construct an asymmetric but separable pair: diverse left, homogeneous right.
    a = np.tile(np.eye(3)[:2], (40, 1))
    b = np.tile([0.0, 0.0, 1.0], (80, 1))
    out, c, status = calibrate(a, b, m)
    if not (status == "calibrated" and np.isfinite(out).all()):
        raise RuntimeError("selftest control failed: 4")
    print("CALIBRATION_CONTROLS=PASS")


if __name__ == "__main__":
    selftest()
