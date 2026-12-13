from pathlib import Path
from types import SimpleNamespace

import pytest
from test_f2_unowned_writer import make_writer
from test_session import _boundary, _track

from brynse.buffer import EncodedAudioRingBuffer
from brynse.frames import IncrementalFrameTimeline
from brynse.integrations.radio.session import TrackTransition
from brynse.integrations.radio.station_publication import project_station_region


class ByteService:
    def __init__(self, fail=False):
        self.fail = fail
        self.paths = []

    def write_segment(self, *, source, byte_range, directory, stem, **kwargs):
        if self.fail and stem.startswith("unowned-"):
            raise OSError("injected")
        path = directory / (stem + ".bin")
        path.write_bytes(source.read(byte_range.start_offset, byte_range.end_offset))
        self.paths.append(path)
        return path


def setup_region():
    frame = bytes.fromhex("fffb9000") + bytes(413)
    data = b"".join(frame[:4] + bytes([i % 251]) * 413 for i in range(240))
    timeline = IncrementalFrameTimeline("mp3")
    timeline.feed(data)
    ring = EncodedAudioRingBuffer(len(data))
    ring.append(data)
    a = _track("A", 0, 0.0)
    b = _track("B", 417 * 160, 4.0)
    observation = {"status": "proposal", "edges": [1.01, 3.99]}
    return data, timeline, ring, a, b, observation


def test_projection_and_f2_writer(tmp_path: Path):
    data, timeline, ring, a, b, observation = setup_region()
    boundary = project_station_region(observation, _boundary(b), timeline, ring)
    assert boundary is not None
    assert boundary.temporal.outgoing_end_seconds >= 1.01
    assert boundary.temporal.incoming_start_seconds <= 3.99
    service = ByteService()
    writer = make_writer(service)
    writer._source = ring
    writer._directory = tmp_path
    writer._ingestor = SimpleNamespace(timeline=timeline, ring_buffer=ring)
    writer._current_start_offset = 0
    writer.write_transition(TrackTransition(a, b, boundary))
    c = _track("C", 417 * 220, timeline.frames[220].time_seconds)
    writer.write_transition(TrackTransition(b, c, _boundary(c)))
    assert b"".join(p.read_bytes() for p in service.paths) == data[: 417 * 220]
    assert writer.retained_start_offset == 417 * 220
    writer._coverage_ledger.verify_complete(end_offset=417 * 220)
    assert service.paths[1].name.startswith("unowned-")


def test_f2_failure_retains_source(tmp_path: Path):
    _, timeline, ring, a, b, observation = setup_region()
    boundary = project_station_region(observation, _boundary(b), timeline, ring)
    assert boundary is not None
    writer = make_writer(ByteService(fail=True))
    writer._source = ring
    writer._directory = tmp_path
    writer._ingestor = SimpleNamespace(timeline=timeline, ring_buffer=ring)
    writer._current_start_offset = 0
    with pytest.raises(OSError, match="injected"):
        writer.write_transition(TrackTransition(a, b, boundary))
    assert writer.retained_start_offset == 0


@pytest.mark.parametrize(
    "observation",
    [
        {"status": "abstain", "edges": [1.0, 3.0]},
        {"status": "proposal", "edges": [float("nan"), 3.0]},
        {"status": "proposal", "edges": [3.0, 1.0]},
        {"status": "proposal", "edges": [-1.0, 3.0]},
        {"status": "proposal", "edges": [1.0, 99.0]},
        {"status": "proposal", "edges": [1.0, 1.001]},
    ],
)
def test_invalid_projection_abstains(observation):
    _, timeline, ring, _, b, _ = setup_region()
    assert project_station_region(observation, _boundary(b), timeline, ring) is None


def test_evicted_region_abstains():
    data, timeline, _, _, b, observation = setup_region()
    ring = EncodedAudioRingBuffer(417 * 20)
    ring.append(data)
    assert project_station_region(observation, _boundary(b), timeline, ring) is None
