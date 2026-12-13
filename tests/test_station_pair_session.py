from types import SimpleNamespace

import pytest
from test_f2_unowned_writer import make_writer
from test_session import _boundary, _Orchestrator, _track
from test_station_publication import ByteService, setup_region

from brynse.integrations.radio.membership_context import LiveMembershipContextObserver
from brynse.integrations.radio.session import RippingSession


@pytest.mark.parametrize(
    "enabled, status", [(True, "proposal"), (True, "abstain"), (False, "proposal")]
)
def test_pair_queue_and_writer(tmp_path, enabled, status):
    data, timeline, ring, a, b, observation = setup_region()
    x = _track("X", timeline.frames[39].offset, 1.01)
    observation["status"] = status
    observer = LiveMembershipContextObserver(
        station_shadow=SimpleNamespace(observe=lambda *args: observation)
    )
    observer._extractor = SimpleNamespace(
        extract=lambda **kw: SimpleNamespace(start_time_seconds=0)
    )
    observer._decoder = SimpleNamespace(decode=lambda window: object())
    observer.observe = lambda **kw: kw["boundary"]
    ingestor = SimpleNamespace(timeline=timeline, ring_buffer=ring)
    session = RippingSession(
        ingestor=ingestor,
        orchestrator=_Orchestrator([_boundary(x), _boundary(b)]),
        membership_observer=observer,
        acoustic_settle_seconds=5,
        station_pair_publication=enabled,
    )
    session._current_track = a
    session._pending_tracks.extend([x, b])
    transitions = session._resolve_ready_pending_tracks()
    if not enabled or status != "proposal":
        assert len(transitions) == 1
        assert transitions[0].incoming == x
        assert list(session._pending_tracks) == [b]
        return
    assert len(transitions) == 1
    assert transitions[0].incoming == b
    assert session.current_track == b
    assert not session._pending_tracks
    service = ByteService()
    writer = make_writer(service)
    writer._source = ring
    writer._directory = tmp_path
    writer._ingestor = ingestor
    writer._current_start_offset = 0
    writer.write_transition(transitions[0])
    end = transitions[0].boundary.split.incoming_start
    assert b"".join(p.read_bytes() for p in service.paths) == data[:end]
    assert service.paths[1].name.startswith("unowned-")
    assert writer.retained_start_offset == end
