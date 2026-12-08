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
