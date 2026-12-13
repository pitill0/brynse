import sqlite3

import numpy as np

from brynse.station_material import RATE, fp, observe_material


def test_authority_and_protection(tmp_path):
    rng = np.random.default_rng(42)
    template = rng.normal(0, 1000, RATE * 2)
    pcm = np.concatenate((rng.normal(0, 1000, RATE), template, rng.normal(0, 1000, RATE)))
    db = tmp_path / "authority.sqlite"
    assert observe_material(db, "s", "j", template, pcm) == ()
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE authority(station TEXT, identity TEXT, "
            "fingerprint TEXT, state TEXT, provenance TEXT)"
        )
        conn.execute(
            "INSERT INTO authority VALUES(?,?,?,?,?)",
            ("s", "j", fp(template, RATE), "verified", "test"),
        )
    (hit,) = observe_material(db, "s", "j", template, pcm)
    assert hit.verdict == "propose"
    assert abs(hit.start - RATE) < RATE / 10
    assert [h.verdict for h in observe_material(db, "other", "j", template, pcm)] == ["unknown"]
    assert [
        h.verdict for h in observe_material(db, "s", "j", template, pcm, ((RATE, RATE * 3),))
    ] == ["conflict"]
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE authority SET state='revoked'")
    assert [h.verdict for h in observe_material(db, "s", "j", template, pcm)] == ["revoked"]
    assert observe_material(db, "s", "j", template, pcm, ((-1, 2),)) == ()
    assert observe_material(db, "s", "j", template, np.array([np.nan])) == ()


def test_historical_review(tmp_path):
    import hashlib
    import os
    import subprocess
    from pathlib import Path

    import pytest

    review = os.environ.get("BRYNSE_REVIEW_147")
    if not review:
        pytest.skip("historical WAVs not supplied")
    paths = [Path(review) / name for name in ("R01.wav", "R02.wav")]
    hashes = [
        "ce5b0d223f0d581eaf875dd37d111a5eac64a6516e04e2dd368ac452524b52bd",
        "703148038151981dc143a40116a5418b1fe0507595425b0ded5d476e38c3ebba",
    ]
    signals = []
    for path, digest in zip(paths, hashes, strict=True):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-ac",
                "1",
                "-ar",
                str(RATE),
                "-f",
                "s16le",
                "pipe:1",
            ]
        )
        signals.append(np.frombuffer(raw, dtype="<i2").astype(float))
    for i, j in ((0, 1), (1, 0)):
        template = signals[i][round(29.9 * RATE) : round(45.8 * RATE)]
        db = tmp_path / f"fold-{i}.sqlite"
        with sqlite3.connect(db) as conn:
            conn.execute(
                "CREATE TABLE authority(station TEXT, identity TEXT, "
                "fingerprint TEXT, state TEXT, provenance TEXT)"
            )
            conn.execute(
                "INSERT INTO authority VALUES(?,?,?,?,?)",
                ("historical", "jingle", fp(template, RATE), "verified", hashes[i]),
            )
        (hit,) = observe_material(db, "historical", "jingle", template, signals[j])
        assert hit.verdict == "propose"
        assert abs(hit.start / RATE - 29.9) < 1 and abs(hit.end / RATE - 45.8) < 1
        print(
            f"HISTORICAL_DETECTOR fold={i} start={hit.start} end={hit.end} score={hit.score:.12f}"
        )
