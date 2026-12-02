"""Unit and integration tests for KOIB Digital Observer."""

from __future__ import annotations

import io
from pathlib import Path

import av
import numpy as np
from ultralytics import YOLO

from core.monitor import (
    Detection,
    KoibMonitor,
    MonitorConfig,
    calculate_reconciliation,
    format_timecode,
)
from core.privacy import anonymize_frame, compute_frame_health
from core.report import generate_csv_report, generate_txt_report
from core.video_source import InMemoryVideoSource


def test_anonymize_frame_color_and_silhouette() -> None:
    rng = np.random.default_rng(42)
    raw = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)

    pixelated = anonymize_frame(raw, pixel_width=160, silhouette_mode=False)
    assert pixelated.shape == raw.shape
    assert pixelated.dtype == np.uint8
    # Neighboring pixels inside a 4x4 block should be identical after 160x120 -> 640x480 NN upscale
    assert np.array_equal(pixelated[0, 0], pixelated[0, 1])

    silhouette = anonymize_frame(raw, pixel_width=160, silhouette_mode=True)
    assert silhouette.shape == raw.shape
    assert silhouette.dtype == np.uint8
    # Grayscale converted back to 3-channel BGR must have equal R/G/B channels
    assert np.array_equal(silhouette[:, :, 0], silhouette[:, :, 1])
    assert np.array_equal(silhouette[:, :, 1], silhouette[:, :, 2])


def test_compute_frame_health() -> None:
    bright_patterned = np.zeros((240, 320, 3), dtype=np.uint8)
    bright_patterned[:, :160] = 200
    bright_patterned[:, 160:] = 60
    mean_b, std_b = compute_frame_health(bright_patterned)
    assert mean_b > 100.0
    assert std_b > 50.0

    dark_flat = np.full((240, 320, 3), 5, dtype=np.uint8)
    mean_d, std_d = compute_frame_health(dark_flat)
    assert mean_d < 10.0
    assert std_d < 1.0


def test_koib_monitor_dwell_anomaly_1() -> None:
    cfg = MonitorConfig(
        roi_x_pct=20.0,
        roi_y_pct=20.0,
        roi_w_pct=60.0,
        roi_h_pct=60.0,
        dwell_threshold_sec=15.0,
        flicker_grace_sec=1.5,
    )
    monitor = KoibMonitor(config=cfg)

    # Person ID 7 inside ROI (center = 320, 240 on 640x480)
    det_in = [Detection(track_id=7, x1=280, y1=180, x2=360, y2=300, conf=0.9)]
    # Person ID 99 outside ROI (center = 30, 30)
    det_out = [Detection(track_id=99, x1=10, y1=10, x2=50, y2=50, conf=0.9)]

    monitor.update(0.0, 640, 480, det_in + det_out, 120.0, 40.0)
    assert monitor.unique_roi_ids == {7}
    assert len(monitor.events) == 0

    for t in range(1, 16):
        monitor.update(float(t), 640, 480, det_in, 120.0, 40.0)
    assert len(monitor.events) == 1
    assert monitor.events[0].duration_sec == 15.0

    dwells = monitor.update(16.0, 640, 480, det_in, 120.0, 40.0)
    assert dwells[7] == 16.0
    assert len(monitor.events) == 1
    assert monitor.events[0].object_id == "ID-7"
    assert monitor.events[0].duration_sec == 16.0

    # Continuing to stay in ROI updates duration without duplicating event rows
    monitor.update(17.0, 640, 480, det_in, 120.0, 40.0)
    assert len(monitor.events) == 1
    assert monitor.events[0].duration_sec == 17.0

    # A gap larger than flicker_grace_sec resets the visit dwell timer
    dwells_after_gap = monitor.update(20.0, 640, 480, det_in, 120.0, 40.0)
    assert dwells_after_gap[7] == 0.0


def test_koib_monitor_occlusion_anomaly_2() -> None:
    cfg = MonitorConfig(
        occlusion_duration_sec=3.0,
        brightness_threshold=25.0,
        std_threshold=12.0,
    )
    monitor = KoibMonitor(config=cfg)

    monitor.update(1.0, 640, 480, [], mean_brightness=10.0, std_dev=2.0)
    assert not monitor.is_currently_occluded
    assert len(monitor.events) == 0

    monitor.update(4.5, 640, 480, [], mean_brightness=8.0, std_dev=1.5)
    assert monitor.is_currently_occluded
    assert len(monitor.events) == 1
    assert monitor.events[0].anomaly_type == "Перекрытие обзора камеры"
    assert monitor.events[0].duration_sec == 3.5

    # Recovery clears active occlusion state
    monitor.update(6.0, 640, 480, [], mean_brightness=130.0, std_dev=35.0)
    assert not monitor.is_currently_occluded


def test_calculate_reconciliation_anomaly_3() -> None:
    neutral = calculate_reconciliation(0, 0, 1)
    assert neutral.level == "neutral"

    ok = calculate_reconciliation(observed_approaches=100, protocol_ballots=102, ballots_per_voter=1)
    assert ok.level == "ok"
    assert "Норма" in ok.status_label

    warn = calculate_reconciliation(observed_approaches=90, protocol_ballots=100, ballots_per_voter=1)
    assert warn.level == "warning"
    assert "Предупреждение" in warn.status_label

    crit = calculate_reconciliation(observed_approaches=70, protocol_ballots=200, ballots_per_voter=2)
    assert crit.level == "critical"
    assert "Критическое расхождение" in crit.status_label


def test_reports_generation() -> None:
    monitor = KoibMonitor()
    det = [Detection(track_id=1, x1=280, y1=180, x2=360, y2=300)]
    for t in range(17):
        monitor.update(float(t), 640, 480, det, 120.0, 40.0)

    rec = calculate_reconciliation(observed_approaches=1, protocol_ballots=10, ballots_per_voter=1)
    summary = {
        "source_name": "Тестовый поток",
        "approaches": 1,
        "protocol_ballots": 10,
        "ballots_per_voter": 1,
        "last_timecode": format_timecode(16.0),
    }

    csv_text = generate_csv_report(summary, monitor.events, rec).decode("utf-8-sig")
    assert "Цифровой наблюдатель КОИБ" in csv_text
    assert "Подозрение на вброс" in csv_text
    assert "Расхождение сверки явки" in csv_text

    txt_text = generate_txt_report(summary, monitor.events, rec).decode("utf-8")
    assert "АВТОМАТИЗИРОВАННЫЙ АКТ ВИДЕОАНАЛИТИКИ КОИБ" in txt_text
    assert "Privacy by Design" in txt_text


def test_in_memory_video_source_zero_disk(tmp_path: Path) -> None:
    # Build synthetic MP4 strictly in memory via PyAV
    mem_buf = io.BytesIO()
    with av.open(mem_buf, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = 320
        stream.height = 240
        stream.pix_fmt = "yuv420p"
        for i in range(5):
            img = np.full((240, 320, 3), i * 40, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    before_files = list(tmp_path.iterdir())
    src = InMemoryVideoSource(mem_buf.getvalue())
    frames_read = 0
    while True:
        ok, frame_bgr, ts = src.read()
        if not ok:
            break
        assert frame_bgr is not None
        assert frame_bgr.shape == (240, 320, 3)
        assert ts >= 0.0
        frames_read += 1
    src.release()
    assert frames_read == 5
    assert list(tmp_path.iterdir()) == before_files


def test_yolo_track_smoke() -> None:
    model = YOLO("yolov8n.pt")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    anon = anonymize_frame(frame, pixel_width=160, silhouette_mode=False)
    results = model.track(
        anon,
        persist=True,
        classes=[0],
        tracker="bytetrack.yaml",
        conf=0.25,
        verbose=False,
    )
    assert len(results) == 1


def test_run_launcher_and_lazy_av_import() -> None:
    import py_compile
    import subprocess
    import sys

    py_compile.compile("run.py", doraise=True)
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, core.video_source; assert 'av' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
