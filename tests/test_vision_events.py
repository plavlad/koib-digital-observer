import numpy as np

from core.monitor import Detection, KoibMonitor, MonitorConfig, calculate_reconciliation
from core.vision_events import Crossings, FrameView, NodeBoxTracks, SlotPassage


def test_crossings_confirm_both_directions_and_ignore_jitter():
    c = Crossings()
    trace = [.3, .32, .48, .57, .61, .65, .63, .5, .42, .37, .33]
    result = [e for i, p in enumerate(trace) for e in c.update(i*0.1, {7: p})]
    assert result == [(7, 1), (7, -1)]


def test_monitor_lateral_pass_and_lost_track_are_not_departures():
    m = KoibMonitor(MonitorConfig(enable_appearance_check=False))
    trace = [(0, 10, 180), (.1, 40, 180), (.2, 80, 180), (.3, 120, 180),
             (.4, 120, 360), (.5, 120, 365)]
    for ts, x, foot in trace:
        m.update(ts, 640, 480, [Detection(1, x, foot-100, x+50, foot)], 150, 40)
    m.update(1.7, 640, 480, [], 150, 40)
    m.update(1.8, 640, 480, [Detection(2, 120, 80, 170, 180)], 150, 40)
    m.update(1.9, 640, 480, [Detection(2, 120, 80, 170, 180)], 150, 40)
    assert m.total_approaches == 1
    assert m.confirmed_departures == 0
    assert len(m.activity_log) == 1


def test_view_detects_textured_cover_without_firing_on_central_person():
    rng = np.random.default_rng(42)
    scene = rng.integers(30, 200, (60, 80, 3), dtype=np.uint8)
    cover = rng.integers(30, 200, (60, 80, 3), dtype=np.uint8)
    view = FrameView()
    assert not view.check(scene, learn=True)
    person = scene.copy()
    person[19:40, 27:53] = 220
    assert not view.check(person)
    assert not view.check((scene.astype(np.int16)+30).astype(np.uint8))
    assert view.check(cover)


def test_slot_counts_inward_passage_but_not_flash_or_pullback():
    base = np.full((96, 96, 3), 60, np.uint8)
    flash = np.full_like(base, 210)
    rect = (0, 0, 96, 96)
    def frame(y):
        if y is None:
            return base
        new = base.copy()
        new[y-6:y+6, 24:58] = 225
        return new

    def replay(ys):
        s = SlotPassage()
        s.seed(base, rect)
        assert not s.update(0, flash, rect)
        return sum(s.update((i+1)*0.1, frame(y), rect) for i, y in enumerate(ys))
    assert replay([24, 34, 50, 64, 76, None, None, None]) == 1
    assert replay([24, 34, 50, 64, 76, 52, 30, None, None, None]) == 0
    assert replay([76, 64, 50, 34, 24, None, None, None]) == 0
    assert replay([24, 50, None, None, None]) == 0


def test_missing_frame_does_not_confirm_a_crossing():
    c = Crossings()
    trace = [{1:.3}, {1:.3}, {}, {1:.7}, {1:.7}]
    assert not [ev for i, pts in enumerate(trace) for ev in c.update(i*.1, pts)]


def test_node_boxes_associate_independently_and_reject_ambiguity():
    a, b = NodeBoxTracks(), NodeBoxTracks()
    def box(x):
        return Detection(-1, x, 20, x+50, 90, 0.9)
    first, second = a.update(0, [box(10), box(90)])
    assert b.update(0, [box(9)])[0].track_id == first.track_id
    reordered = a.update(.2, [box(88), box(12)])
    assert [r.track_id for r in reordered] == [second.track_id, first.track_id]
    # Two boxes could both be the same previous person: neither inherits that ID.
    assert first.track_id not in {d.track_id for d in a.update(.4, [box(11), box(13)])}
    before = b.update(.5, [box(10)])[0].track_id
    assert b.update(2., [box(10)])[0].track_id != before


def test_slot_requires_operator_calibration_and_rejects_coloured_hand_and_frame_gap():
    rect = (0, 0, 96, 96)
    base = np.full((96, 96, 3), 60, np.uint8)
    def frame(y, bgr):
        f = base.copy()
        if y is not None:
            f[y-6:y+6, 24:58] = bgr
        return f
    ys = [24, 34, 50, 64, 76, None, None, None]
    s = SlotPassage()
    for i, y in enumerate(ys):
        assert not s.update(i*.1, frame(y, (230,230,230)), rect)
    assert "калибровка" in s.status
    s.seed(base, rect)
    for i, y in enumerate(ys):
        assert not s.update(1+i*.1, frame(y, (100,175,236)), rect)
    s.seed(base, rect)
    for t, y in zip([2,2.1,2.2,3.3,3.4,3.5,3.7,3.9], ys):
        assert not s.update(t, frame(y, (230,230,230)), rect)


def test_missing_person_inference_disables_reconciliation_even_after_recovery():
    m = KoibMonitor(MonitorConfig())
    m.update(.1, 320, 240, [], 120, 25, person_detector_available=False)
    m.update(.2, 320, 240, [], 120, 25, person_detector_available=True)
    rec = calculate_reconciliation(0, 50, 1, m.observation_complete)
    assert rec.level == "neutral" and "Неполное наблюдение" in rec.status_label


def test_slot_does_not_confirm_when_dark_cover_hides_sheet():
    base = np.full((96, 96, 3), 80, np.uint8)
    rect = (0, 0, 96, 96)
    s = SlotPassage()
    s.seed(base, rect)
    for i, y in enumerate((24, 34, 50, 64, 76)):
        frame = base.copy()
        frame[y-6:y+6, 24:58] = 220
        assert not s.update(i*.1, frame, rect)
    hand = base.copy()
    hand[59:95, 14:67] = 10
    assert not s.update(.5, hand, rect)
    assert 'не видна' in s.status
    assert not s.update(.7, hand, rect) and "не видна" in s.status
    assert not s.update(.9, base, rect) and s.status == "готов"


def test_slot_slow_backward_motion_cannot_confirm_passage():
    base = np.full((96, 96, 3), 80, np.uint8)
    rect = (0, 0, 96, 96)
    s = SlotPassage()
    s.seed(base, rect)
    ys = (24, 34, 50, 64, 76, 80, 76, 72, 68, 64, None, None, None)
    for i, y in enumerate(ys):
        frame = base.copy()
        if y is not None:
            frame[y-6:y+6, 24:58] = 220
        assert not s.update(i*.1, frame, rect)


def test_slot_calibration_median_ignores_one_interrupted_frame_and_resolution_changes():
    base = np.full((96, 96, 3), 80, np.uint8)
    rect = (0, 0, 96, 96)
    s = SlotPassage()
    covered = base.copy()
    covered[10:90, 12:70] = 205
    for i, f in enumerate((base, base, covered)):
        s.collect_calibration(i*.1, f, rect)
    s.finish_calibration()
    assert np.all(s.background == 80)
    assert not s.update(.3, np.pad(base, ((0, 0), (0, 20), (0, 0))), rect)
    assert s.background is None


def test_small_uniform_camera_translation_does_not_pause_people_observation():
    rng = np.random.default_rng(42)
    scene = rng.integers(30, 200, (60, 80, 3), dtype=np.uint8)
    view = FrameView()
    assert not view.check(scene, learn=True)
    assert not view.check(np.roll(scene, shift=(1, 2), axis=(0, 1)))


def test_short_unreliable_view_invalidates_comparison_without_raising_long_alert():
    m = KoibMonitor()
    m.update(.1, 320, 240, [], 120, 25)
    m.update(.2, 320, 240, [], 5, 2)
    m.update(.3, 320, 240, [], 120, 25)
    assert not m.events and not m.observation_complete


def test_long_gap_between_healthy_frames_withholds_comparison():
    m = KoibMonitor()
    m.update(.1, 320, 240, [], 120, 25)
    m.update(1.0, 320, 240, [], 120, 25)
    assert not m.observation_complete


def test_remote_legacy_counts_excluded_and_incomplete_edge_withholds_comparison():
    from core.lan_hub import LanHubServer
    from core.vision_events import DIRECTIONAL_COUNT_VERSION

    hub = LanHubServer(host="127.0.0.1")
    assert hub.remote_observation_complete()
    hub._handle_edge_telemetry({"node_id": "edge", "approaches": 9})
    [node] = hub.get_nodes_snapshot()
    assert node["approaches"] == 0 and node["legacy_approaches"] == 9
    assert not hub.remote_observation_complete()
    def current(count, epoch):
        return {"node_id": "edge", "approaches": count, "measurement_version": DIRECTIONAL_COUNT_VERSION,
                "observation_complete": True, "observation_session_id": epoch}

    hub._handle_edge_telemetry(current(2, "first"))
    assert not hub.remote_observation_complete()  # Previously received legacy data.
    hub.queue_command_all("reset")
    assert hub.total_remote_approaches() == 0
    assert hub._handle_edge_telemetry(current(2, "first"))["commands"] == ["reset"]
    assert hub._handle_edge_telemetry(current(2, "first"))["commands"] == ["reset"]
    assert hub.total_remote_approaches() == 0 and not hub.remote_observation_complete()
    assert hub._handle_edge_telemetry(current(3, "new"))["commands"] == []
    assert hub.remote_observation_complete()
    assert hub.total_remote_approaches() == 3
    assert not hub.remote_observation_complete(timeout_sec=0)
    hub._handle_edge_telemetry(current(1, "unsynced-reset"))
    assert not hub.remote_observation_complete()


def test_late_edge_excludes_previous_session_and_prevents_full_comparison():
    from core.lan_hub import LanHubServer
    from core.vision_events import DIRECTIONAL_COUNT_VERSION

    hub = LanHubServer(host="127.0.0.1")
    hub.queue_command_all("reset")
    edge = {"node_id": "late", "measurement_version": DIRECTIONAL_COUNT_VERSION,
            "observation_session_id": "old", "observation_complete": True, "approaches": 24}
    assert hub._handle_edge_telemetry(edge)["commands"] == ["reset"]
    assert hub.total_remote_approaches() == 0
    assert not hub.remote_observation_complete()
    new = {**edge, "observation_session_id": "fresh", "approaches": 2}
    assert hub._handle_edge_telemetry(new)["commands"] == []
    assert hub.total_remote_approaches() == 2 and not hub.remote_observation_complete()
    hub.queue_command_all("reset")
    assert hub._handle_edge_telemetry(new)["commands"] == ["reset"]
    hub._handle_edge_telemetry({**new, "observation_session_id": "shared", "approaches": 0})
    assert hub.remote_observation_complete()
