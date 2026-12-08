"""Desktop capture/replay verification, entirely synthetic and camera-free."""
import io
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import av
import numpy as np
import pytest

from core.monitor import KoibMonitor, MonitorConfig
from core.video_source import InMemoryVideoSource, PairedFileReplay, VideoInputError, _MediaClock


def _synthetic_video(n=5, width=128, height=96, fps=8):
    data = io.BytesIO()
    with av.open(data, "w", format="mp4") as out:
        s = out.add_stream("mpeg4", rate=fps)
        s.width, s.height, s.pix_fmt = width, height, "yuv420p"
        for k in range(n):
            pixels = np.full((height, width, 3), 35 + k * 5, np.uint8)
            f = av.VideoFrame.from_ndarray(pixels, format="bgr24")
            for packet in s.encode(f):
                out.mux(packet)
        for packet in s.encode():
            out.mux(packet)
    return data.getvalue()


def test_input_open_errors_are_local_and_release_is_idempotent():
    for blob in (b"", b"not a movie"):
        with pytest.raises(VideoInputError):
            InMemoryVideoSource(blob)
    src = InMemoryVideoSource(_synthetic_video())
    assert src.read()[0]
    src.release()
    src.release()
    assert not src.is_opened() and src.read() == (False, None, 0.0)


def test_file_clock_rebases_negative_start_and_preserves_vfr_through_missing_pts():
    clk = _MediaClock(10)
    times = [clk.next(t, Fraction(1,1000)) for t in [-70,30,None,200,200,420]]
    assert times == pytest.approx([0,.1,.2,.27,.37,.59])


def test_pair_with_different_rates_decodes_all_common_frames_once():
    a = InMemoryVideoSource(_synthetic_video(9, fps=8))
    b = InMemoryVideoSource(_synthetic_video(5, fps=4))
    pair = PairedFileReplay(a, b)
    try:
        ta, tb, ticks = [], [], []
        while (e := pair.read()) is not None:
            current=[]
            for item, clock in zip(e,(ta,tb)):
                if item is not None:
                    img, t = item
                    assert img.shape == (96,128,3)
                    clock.append(t)
                    current.append(t)
            ticks.append(min(current))
        assert not pair.has_tail
        assert ta == pytest.approx(np.arange(9)/8)
        assert tb == pytest.approx(np.arange(5)/4)
        assert sorted(set(ticks)) == ticks
    finally:
        a.release()
        b.release()


def test_pair_does_not_repeat_last_frame_of_shorter_recording():
    a = InMemoryVideoSource(_synthetic_video(5, fps=8))
    b = InMemoryVideoSource(_synthetic_video(3, fps=8))
    try:
        p = PairedFileReplay(a,b)
        assert sum(1 for _ in iter(p.read, None)) == 3
        assert p.has_tail
    finally:
        a.release()
        b.release()


def test_large_video_downscales_without_stretch_and_clock_starts_at_zero():
    src = InMemoryVideoSource(_synthetic_video(2, 1536, 864, 5))
    try:
        ok, a, t = src.read()
        assert ok and a.shape[:2] == (720,1280) and t == 0
        assert src.read()[2] == pytest.approx(.2)
    finally:
        src.release()


def test_detector_recovers_after_exception_without_counting_a_false_person():
    import app
    class Fault:
        calls = 0
        def track(self, pixels, **options):
            self.calls += 1
            if self.calls == 1: raise RuntimeError("testing detector outage")
            assert options['classes'] == [0] and options['save'] is False
            return []
    model = Fault()
    frame = np.random.default_rng(42).integers(50,205,(96,128,3),dtype=np.uint8)
    m = KoibMonitor(MonitorConfig(auto_calibrate_on_start=False))
    with patch.object(app, "time", SimpleNamespace(monotonic=lambda: 10.)):
        app._process_single_frame(frame, 0, m, model, .35)
        app._process_single_frame(frame, .1, m, model, .35)
        assert model.calls == 1 and not m.person_detector_available
    with patch.object(app, "time", SimpleNamespace(monotonic=lambda: 12.1)):
        app._process_single_frame(frame, 2.1, m, model, .35)
    assert model.calls == 2 and m.person_detector_available and not m.total_approaches
    assert not m.observation_complete


def test_shared_stream_runs_inference_once_if_only_first_roi_is_calibrating():
    import app
    class Model:
        calls = 0
        def track(self, pixels, **kw):
            self.calls += 1
            return []
    model=Model()
    m1=KoibMonitor(MonitorConfig())
    m2=KoibMonitor(MonitorConfig())
    m1.start_calibration()
    f=np.random.default_rng(42).integers(50,205,(96,128,3),dtype=np.uint8)
    _,_,boxes=app._process_single_frame(f,0,m1,model,.35,other_roi_active=True)
    app._process_single_frame(f,0,m2,model,.35,precomputed_detections=boxes)
    assert model.calls==1 and m2.person_detector_available
