"""Opt-in station material diagnostics; never returns a publication decision."""

from __future__ import annotations

import math
import re
import subprocess  # nosec B404 -- fixed argv, no shell; operator-configured executable
from pathlib import Path

import numpy as np

from brynse.membership_observer import MembershipInterval, build_membership_reference
from brynse.models import DecodedPcm
from brynse.pcm_membership import extract_membership_features
from brynse.station_material import RATE, MaterialEvidence, observe_with_music_protection
from brynse.station_resolution import resolve_station


def resample(raw: bytes, ffmpeg: str) -> np.ndarray:
    data = subprocess.run(  # nosec B603
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-f",
            "s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-ar",
            str(RATE),
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=raw,
        capture_output=True,
        check=True,
        timeout=10,
    ).stdout
    return np.frombuffer(data, dtype="<i2").astype(float)


class StationShadow:
    def __init__(self, directory: Path, station: str, ffmpeg: str = "ffmpeg") -> None:
        self.directory = directory
        self.station = station
        self.ffmpeg = ffmpeg

    def observe(
        self, pcm: DecodedPcm, origin: float, reference: float, following: float | None
    ) -> dict[str, object]:
        result: dict[str, object] = {"status": "abstain", "latency_activated": False}
        if (
            re.fullmatch(r"sha256:[0-9a-f]{64}", self.station) is None
            or pcm.sample_rate != 16000
            or not 0 < pcm.sample_count <= 90 * 16000
            or following is None
            or not all(map(math.isfinite, (origin, reference, following)))
            or not origin <= reference < following <= origin + pcm.sample_count / 16000
        ):
            return result
        # Operator-provisioned station-specific directory; no automatic enrollment.
        folder = self.directory / self.station.removeprefix("sha256:")
        db = folder / "authority.sqlite"
        template_path = folder / "station.pcm"
        music_path = folder / "music.pcm"
        if not db.is_file() or not template_path.is_file() or not music_path.is_file():
            return result

        def read(path: Path) -> bytes:
            with path.open("rb") as stream:
                raw = stream.read(960001)
            if not 32000 <= len(raw) <= 960000 or len(raw) % 2:
                raise ValueError("invalid template length")
            return raw

        raw = read(template_path)
        template = resample(raw, self.ffmpeg)
        music = resample(read(music_path), self.ffmpeg)
        signal = resample(pcm.data, self.ffmpeg)
        hits = observe_with_music_protection(
            db, self.station, "station", template, signal, (music,)
        )
        candidates = [
            h
            for h in hits
            if h.verdict == "propose"
            and abs(origin + h.start / RATE - reference) <= 2
            and abs(origin + h.end / RATE - following) <= 2
        ]
        if len(candidates) != 1:
            return result
        hit = candidates[0]
        s, e = origin + hit.start / RATE, origin + hit.end / RATE
        f = extract_membership_features(pcm=pcm, absolute_start_time_seconds=origin)
        xf = extract_membership_features(
            pcm=DecodedPcm(16000, 1, 2, raw), absolute_start_time_seconds=0
        )
        end = origin + pcm.sample_count / 16000
        if not origin < s - 12 < e + 12 < end:
            return result
        a = build_membership_reference(
            features=f, interval=MembershipInterval(max(origin, s - 30), s - 12)
        ).vectors
        b = build_membership_reference(
            features=f, interval=MembershipInterval(e + 12, min(end, e + 30))
        ).vectors
        x = xf.vectors[np.linalg.norm(xf.vectors, axis=1) >= 0.99]
        if min(len(a), len(b)) < 36 or len(x) < 5:
            return result

        def affinity(v: np.ndarray, r: np.ndarray) -> np.ndarray:
            return np.partition(v @ r.T, -5, axis=1)[:, -5:].mean(axis=1)

        def own(v: np.ndarray) -> np.ndarray:
            scores = v @ v.T
            i = np.arange(len(v))
            scores[np.abs(i[:, None] - i[None, :]) <= 15] = -np.inf
            return np.partition(scores, -5, axis=1)[:, -5:].mean(axis=1)

        left = float(np.median(affinity(a, b) - own(a)))
        right = float(np.median(own(b) - affinity(b, a)))
        if not math.isfinite(left) or not math.isfinite(right) or not left < 0 < right:
            return result
        center = (left + right) / 2
        active = np.linalg.norm(f.vectors, axis=1) >= 0.99
        if not active.any():
            return result
        weight = np.where(
            active, 10 ** (np.minimum(0.0, f.energy_db - np.median(f.energy_db[active])) / 10), 0.0
        )
        edges = (f.times_seconds[:-1] + f.times_seconds[1:]) / 2
        lo = int(np.searchsorted(edges, s, side="left")) + 1
        hi = int(np.searchsorted(edges, e, side="right"))
        proposal = resolve_station(
            ((affinity(f.vectors, a) + center / 2) * weight).tolist(),
            (affinity(f.vectors, x) * weight).tolist(),
            ((affinity(f.vectors, b) - center / 2) * weight).tolist(),
            MaterialEvidence(lo, hi, hit.score, hit.verdict),
            max(1, math.ceil((hi - lo) / 2)),
        )
        if proposal is not None:
            result.update(
                status="proposal",
                edges=[float(edges[proposal.start - 1]), float(edges[proposal.end - 1])],
                score=hit.score,
            )
        return result
