import random
import sqlite3

import numpy as np

from brynse.station_latency import Registry
from brynse.station_material import RATE, MaterialEvidence, fp, observe_with_music_protection
from brynse.station_resolution import resolve_station


def test_protection(tmp_path):
    rng = np.random.default_rng(42)
    template = rng.normal(0, 1000, RATE * 2)
    pcm = np.concatenate((np.zeros(RATE), template, np.zeros(RATE)))
    db = tmp_path / "authority.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE authority(station,identity,fingerprint,state,provenance)")
        conn.execute(
            "INSERT INTO authority VALUES(?,?,?,?,?)",
            ("s", "j", fp(template, RATE), "verified", "test"),
        )
    assert not observe_with_music_protection(db, "s", "j", template, pcm, ())
    hits = observe_with_music_protection(db, "s", "j", template, pcm, (template,))
    assert hits and all(h.verdict == "conflict" for h in hits)
    assert not observe_with_music_protection(db, "s", "j", template, pcm, (np.array([np.nan]),))


def test_joint_against_brute_force():
    rng = random.Random(142)
    evidence = MaterialEvidence(3, 16, 0.95, "propose")
    for _ in range(100):
        a, x, b = [[rng.randrange(-5, 6) for _ in range(20)] for _ in range(3)]
        part = resolve_station(a, x, b, evidence, 2)
        assert part is not None
        i, j = part.start, part.end
        assert sum(a[:i]) + sum(x[i:j]) + sum(b[j:]) == max(
            sum(a[:u]) + sum(x[u:v]) + sum(b[v:]) for u in range(3, 15) for v in range(u + 2, 17)
        )
        assert 3 <= i < j <= 16
        assert b"".join(bytes(range(20))[u:v] for u, v in part.intervals) == bytes(range(20))
    for verdict in ("unknown", "conflict", "revoked", "protected"):
        assert resolve_station(a, x, b, MaterialEvidence(3, 16, 0.95, verdict), 2) is None
    assert resolve_station(a, x, b, MaterialEvidence(3, 16, 0.90, "propose"), 2) is None
    assert resolve_station([float("nan")] * 20, x, b, evidence, 2) is None


def test_latency(tmp_path):
    path = tmp_path / "latency.sqlite"
    reg = Registry(path)
    row = dict(
        station="a",
        capture="c",
        byte_offset=0,
        split="learning",
        pcm_mapping_ok=True,
        engine_pcm_certified=True,
        reviewed=True,
        profile_agreement=True,
        high_confidence=True,
        station_material_present=False,
        review_reason="unlabelled_transition",
        pcm_lower_s=10.0,
        pcm_upper_s=10.02,
        audio_cut_s=12.01,
    )
    assert reg.admit(row | {"engine_pcm_certified": False}) == "unverified"
    assert reg.admit(row | {"split": "acceptance"}) == "not_learning"
    for i in range(99):
        assert reg.admit(row | {"byte_offset": i}) == "accepted"
    assert not reg.estimate("a")["minimum_met"]
    assert reg.admit(row) == "duplicate"
    assert reg.admit(row | {"byte_offset": 99}) == "accepted"
    reg.close()
    reg = Registry(path)
    assert reg.estimate("a")["minimum_met"] and not reg.estimate("a")["activated"]
    assert abs(reg.estimate("a")["median_s"] - 2) < 1e-9
    assert reg.estimate("b")["n"] == 0
    reg.close()
