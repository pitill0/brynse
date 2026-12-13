import math
import sqlite3
import statistics
from collections.abc import Mapping
from pathlib import Path
from typing import Any

MIN_SAMPLES = 100


# Prototype only: no API for activating production fusion.
class Registry:
    def __init__(self, path: str | Path) -> None:
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS samples(station TEXT NOT NULL, "
            "capture TEXT NOT NULL, offset INTEGER NOT NULL, "
            "split TEXT NOT NULL CHECK(split IN ('learning','acceptance')), "
            "low REAL NOT NULL, high REAL NOT NULL, PRIMARY KEY(station,capture,offset))"
        )
        self.db.commit()

    def admit(self, r: Mapping[str, Any]) -> str:
        if r.get("split") != "learning":
            return "not_learning"
        if (
            not all(
                r.get(k) is True
                for k in (
                    "pcm_mapping_ok",
                    "engine_pcm_certified",
                    "reviewed",
                    "profile_agreement",
                    "high_confidence",
                )
            )
            or r.get("station_material_present") is not False
        ):
            return "unverified"
        if r.get("review_reason") != "unlabelled_transition":
            return "not_transition"
        try:
            a, b, c = (float(r[k]) for k in ("pcm_lower_s", "pcm_upper_s", "audio_cut_s"))
            if not all(map(math.isfinite, (a, b, c))) or not 0 <= a <= b or b - a > 0.1 or c < 0:
                return "invalid_time"
            station, capture = r["station"], r["capture"]
            offset = r["byte_offset"]
            if (
                not isinstance(station, str)
                or not station
                or not isinstance(capture, str)
                or not capture
                or type(offset) is not int
                or offset < 0
            ):
                return "invalid_identity"
        except (KeyError, ValueError, TypeError):
            return "missing_evidence"
        with self.db:
            cur = self.db.execute(
                "INSERT OR IGNORE INTO samples VALUES(?,?,?,?,?,?)",
                (station, capture, offset, "learning", c - b, c - a),
            )
        return "accepted" if cur.rowcount else "duplicate"

    def estimate(self, station: str) -> dict[str, int | float | bool | None]:
        rows: list[tuple[float, float]] = self.db.execute(
            "SELECT low,high FROM samples WHERE station=? AND split='learning'", (station,)
        ).fetchall()
        v = [(a + b) / 2 for a, b in rows]
        n = len(v)
        med = statistics.median(v) if v else None
        return dict(
            n=n,
            median_s=med,
            mad_s=statistics.median(abs(x - med) for x in v) if med is not None else None,
            median_lower_s=statistics.median(a for a, b in rows) if rows else None,
            median_upper_s=statistics.median(b for a, b in rows) if rows else None,
            minimum_met=n >= MIN_SAMPLES,
            activated=False,
        )

    def close(self) -> None:
        self.db.close()
