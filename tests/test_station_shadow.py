from brynse.integrations.radio.station_shadow import StationShadow
from brynse.models import DecodedPcm


def test_missing_station_configuration_abstains(tmp_path):
    observer = StationShadow(tmp_path, "sha256:" + "a" * 64)
    pcm = DecodedPcm(16000, 1, 2, bytes(16000 * 2 * 4))
    assert observer.observe(pcm, 0, 1, 2)["status"] == "abstain"
    assert observer.observe(pcm, 0, 1, None)["status"] == "abstain"


def test_historical_shadow(tmp_path):
    import os
    import sqlite3
    import wave
    from pathlib import Path

    import pytest

    from brynse.integrations.radio.station_shadow import resample
    from brynse.station_material import RATE, fp

    review = os.environ.get("BRYNSE_REVIEW_147")
    if not review:
        pytest.skip("historical WAVs not supplied")
    raws = []
    for name in ("R01.wav", "R02.wav"):
        with wave.open(str(Path(review) / name), "rb") as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
            raws.append(w.readframes(w.getnframes()))
    station = "sha256:" + "a" * 64
    for i, j in ((0, 1), (1, 0)):
        root = tmp_path / str(i)
        folder = root / ("a" * 64)
        folder.mkdir(parents=True)
        raw = raws[i][round(29.9 * 16000) * 2 : round(45.8 * 16000) * 2]
        (folder / "station.pcm").write_bytes(raw)
        (folder / "music.pcm").write_bytes(raws[i][5 * 32000 : 15 * 32000])
        with sqlite3.connect(folder / "authority.sqlite") as conn:
            conn.execute(
                "CREATE TABLE authority(station TEXT,identity TEXT,"
                "fingerprint TEXT,state TEXT,provenance TEXT)"
            )
            conn.execute(
                "INSERT INTO authority VALUES(?,?,?,?,?)",
                (station, "station", fp(resample(raw, "ffmpeg"), RATE), "verified", "review147"),
            )
        observer = StationShadow(root, station)
        result = observer.observe(
            DecodedPcm(16000, 1, 2, raws[j]), 0, 30, (46.4044285717443 if j == 0 else 46.37877551)
        )
        print("HISTORICAL_SHADOW", i, result)
        assert result["status"] == "proposal"
        s, e = result["edges"]
        assert abs(s - 29.9) < 1 and abs(e - 45.8) < 1
        assert result["latency_activated"] is False
        with sqlite3.connect(folder / "authority.sqlite") as conn:
            conn.execute("UPDATE authority SET state='revoked'")
        assert (
            observer.observe(
                DecodedPcm(16000, 1, 2, raws[j]),
                0,
                30,
                (46.4044285717443 if j == 0 else 46.37877551),
            )["status"]
            == "abstain"
        )
