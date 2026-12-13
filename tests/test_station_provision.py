import hashlib
import sqlite3
import wave

import pytest

from brynse.integrations.radio.station_provision import provision


def test_provision(tmp_path):
    wav = tmp_path / "review.wav"
    with wave.open(str(wav), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(b"\x01\x02" * 32000 + b"\x03\x04" * 32000)
    root = tmp_path / "refs"
    args = (root, "https://example.invalid/radio", wav, (0, 2), (2, 4), "human review")
    with pytest.raises(ValueError):
        provision(*args)
    assert not root.exists()
    with pytest.raises(ValueError):
        provision(root, args[1], wav, (0, 2), (1, 3), "review", reviewed=True)
    folder = provision(*args, reviewed=True)
    assert folder.name == hashlib.sha256(args[1].encode()).hexdigest()
    assert (folder / "station.pcm").read_bytes() == b"\x01\x02" * 32000
    with sqlite3.connect(folder / "authority.sqlite") as conn:
        conn.execute("UPDATE authority SET state='revoked'")
    with pytest.raises(FileExistsError):
        provision(*args, reviewed=True)
    with sqlite3.connect(folder / "authority.sqlite") as conn:
        assert conn.execute("SELECT state FROM authority").fetchone() == ("revoked",)
