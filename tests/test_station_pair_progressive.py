import os
import sqlite3
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_session import _boundary, _Orchestrator, _track
from test_station_real_remux import packets, pcm, run

from brynse.buffer import EncodedAudioRingBuffer
from brynse.frames import IncrementalFrameTimeline
from brynse.integrations.radio.membership_context import LiveMembershipContextObserver
from brynse.integrations.radio.session import RippingSession, TrackTransition
from brynse.integrations.radio.session_output import SessionOutputWriter
from brynse.integrations.radio.station_shadow import StationShadow, resample
from brynse.station_material import RATE, fp


@pytest.mark.parametrize("codec", ["mp3", "aac"])
@pytest.mark.parametrize("fold", [0, 1])
def test_progressive_pair(tmp_path, codec, fold):
    review_dir = os.environ.get("BRYNSE_REVIEW_147")
    if not review_dir:
        pytest.skip("historical WAVs not supplied")
    review = Path(review_dir)
    source = review / f"R{fold + 1:02}.wav"
    target = review / f"R{2 - fold:02}.wav"
    with wave.open(str(source), "rb") as w:
        raw = w.readframes(w.getnframes())
    folder = tmp_path / ("a" * 64)
    folder.mkdir()
    template = raw[round(29.9 * 16000) * 2 : round(45.8 * 16000) * 2]
    (folder / "station.pcm").write_bytes(template)
    (folder / "music.pcm").write_bytes(raw[5 * 32000 : 15 * 32000])
    station = "sha256:" + "a" * 64
    with sqlite3.connect(folder / "authority.sqlite") as conn:
        conn.execute(
            "CREATE TABLE authority(station TEXT,identity TEXT,"
            "fingerprint TEXT,state TEXT,provenance TEXT)"
        )
        conn.execute(
            "INSERT INTO authority VALUES(?,?,?,?,?)",
            (station, "station", fp(resample(template, "ffmpeg"), RATE), "verified", "review147"),
        )
    encoded = tmp_path / f"source.{codec}"
    options = (
        ["-c:a", "libmp3lame", "-b:a", "128k", "-write_xing", "0", "-id3v2_version", "0"]
        if codec == "mp3"
        else ["-c:a", "aac", "-b:a", "128k", "-f", "adts"]
    )
    run("ffmpeg", "-v", "error", "-i", str(target), "-ar", "44100", *options, str(encoded))
    data = encoded.read_bytes()
    timeline = IncrementalFrameTimeline(codec)
    ring = EncodedAudioRingBuffer(len(data))
    # Feed only the prefix available at each event, not the complete recording.
    cursor = 0

    def advance(t):
        nonlocal cursor
        while cursor < len(data):
            frames = timeline.frames
            if frames and frames[-1].time_seconds >= t:
                break
            chunk = data[cursor : cursor + 4096]
            timeline.feed(chunk)
            ring.append(chunk)
            cursor += len(chunk)

    def track(name, t):
        frame = min(timeline.frames, key=lambda f: abs(f.time_seconds - t))
        return _track(name, frame.offset, frame.time_seconds)

    advance(30.1)
    a, x = track("A", 0), track("X", 30)
    observer = LiveMembershipContextObserver(station_shadow=StationShadow(tmp_path, station))
    ingestor = SimpleNamespace(timeline=timeline, ring_buffer=ring)
    session = RippingSession(
        ingestor=ingestor,
        orchestrator=_Orchestrator([]),
        membership_observer=observer,
        acoustic_settle_seconds=5,
        station_pair_publication=True,
        station_pair_hold_seconds=30,
    )
    assert session._handle_confirmed_track(a) == ()
    assert session._handle_confirmed_track(x) == ()
    advance(36)
    assert session._resolve_ready_pending_tracks() == ()
    advance(46.5)
    b = track("B", 46.4)
    assert session._handle_confirmed_track(b) == ()
    advance(60)
    assert session._resolve_ready_pending_tracks() == ()
    advance(73)
    transitions = session._resolve_ready_pending_tracks()
    c = track("C", 70)
    assert len(transitions) == 1 and transitions[0].incoming == b
    assert transitions[0].boundary.decision_origin == "station-region-pair"
    out = tmp_path / "out"
    out.mkdir()
    writer = SessionOutputWriter(
        ingestor=ingestor, directory=out, codec=codec, source=ring, initial_offset=0
    )
    writer.write_transition(transitions[0])
    writer.write_transition(TrackTransition(b, c, _boundary(c)))
    ledger = writer.publication_coverage
    assert ledger is not None
    ledger.verify_complete(end_offset=c.start_offset)
    assert [r.kind for r in ledger.published] == ["track", "unowned", "track"]
    assert writer.retained_start_offset == c.start_offset
    cuts = [
        next(f.time_seconds for f in timeline.frames if f.offset == r.end)
        for r in ledger.published[:2]
    ]
    print("PROGRESSIVE_PAIR", codec, fold, cuts)
    assert abs(cuts[0] - 29.9) < 1 and abs(cuts[1] - 45.8) < 1
    for i, r in enumerate(ledger.published):
        part = tmp_path / f"part-{i}.{codec}"
        part.write_bytes(data[r.start : r.end])
        assert packets(part) == packets(r.path)
        assert pcm(part) == pcm(r.path)


@pytest.mark.parametrize("enabled", [True, False])
def test_single_title_deadline(enabled):
    from test_station_publication import setup_region

    _, timeline, ring, a, b, _ = setup_region()
    observer = LiveMembershipContextObserver()
    observer.observe = lambda **kw: kw["boundary"]
    session = RippingSession(
        ingestor=SimpleNamespace(timeline=timeline, ring_buffer=ring),
        orchestrator=_Orchestrator([_boundary(b)]),
        membership_observer=observer,
        acoustic_settle_seconds=5,
        station_pair_publication=enabled,
        station_pair_hold_seconds=30,
    )
    session._current_track = a
    session._pending_tracks.append(b)
    session._stream_end_time_seconds = lambda: b.start_time_seconds + 6
    result = session._resolve_ready_pending_tracks()
    if enabled:
        assert result == ()
        session._stream_end_time_seconds = lambda: b.start_time_seconds + 30
        result = session._resolve_ready_pending_tracks()
    assert len(result) == 1 and result[0].incoming == b
    assert not session._pending_tracks
