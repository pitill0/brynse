"""Bounded acoustic descriptors; not a speech classifier or cut authority."""

import numpy as np
import numpy.typing as npt


def speech_descriptors(pcm: bytes) -> npt.NDArray[np.float64]:
    """One descriptor row per complete second of mono 16 kHz signed LE PCM.

    Columns: energy variation, quiet fraction, spectral flux, flatness,
    periodicity and periodicity variation. No labels or metadata are used.
    """
    if len(pcm) % 2 or len(pcm) > 90 * 32000:
        raise ValueError("invalid or oversized PCM window")
    samples: npt.NDArray[np.int16] = np.frombuffer(pcm, dtype="<i2")
    seconds = len(samples) // 16000
    if not seconds:
        return np.empty((0, 6), dtype=np.float64)
    frames = samples[: seconds * 16000].reshape(-1, 400).astype(np.float64) / 32768
    energy = np.sqrt(np.mean(frames**2, axis=1)).reshape(seconds, 40)
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(400), n=1024, axis=1)) ** 2
    normalized = spectrum / np.maximum(spectrum.sum(axis=1, keepdims=True), 1e-12)
    shape = np.sqrt(normalized).reshape(seconds, 40, -1)
    flux = np.linalg.norm(np.diff(shape, axis=1), axis=2).mean(axis=1)
    flatness = np.exp(np.mean(np.log(spectrum + 1e-12), axis=1)) / np.mean(spectrum + 1e-12, axis=1)
    centered = frames - frames.mean(axis=1, keepdims=True)
    ac = np.fft.irfft(np.abs(np.fft.rfft(centered, n=1024, axis=1)) ** 2, axis=1)
    periodicity = np.max(ac[:, 40:201], axis=1) / np.maximum(ac[:, 0], 1e-12)
    periodicity = periodicity.reshape(seconds, 40)
    db = 20 * np.log10(np.maximum(energy, 1e-6))
    result = np.column_stack(
        (
            db.std(axis=1),
            (energy < 0.003).mean(axis=1),
            flux,
            flatness.reshape(seconds, 40).mean(axis=1),
            periodicity.mean(axis=1),
            periodicity.std(axis=1),
        )
    )
    return np.asarray(result, dtype=np.float64)
