"""Unit and integration tests for KOIB Digital Observer."""

from __future__ import annotations

import io
from pathlib import Path

import av
import numpy as np
from ultralytics import YOLO

from core.appearance import extract_silhouette_signature, signature_similarity
from core.baseline import BaselineCalibrator, BaselineConfig
from core.lan_client import LanNodeClient
from core.lan_hub import LanHubServer
from core.monitor import (
    Detection,
    KoibMonitor,
    MonitorConfig,
    calculate_reconciliation,
    format_timecode,
)
from core.multi_camera import DualKoibConfig, DualKoibCoordinator
from core.privacy import anonymize_frame, compute_frame_health
from core.report import (
    events_to_dataframe,
    format_activity_log_text,
    generate_csv_report,
    generate_txt_report,
)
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
    assert monitor.events[0].anomaly_type == "Ненадёжный обзор камеры"
    assert monitor.events[0].duration_sec == 3.5

    # Recovery clears active occlusion state
    monitor.update(6.0, 640, 480, [], mean_brightness=130.0, std_dev=35.0)
    assert not monitor.is_currently_occluded


def test_calculate_reconciliation_anomaly_3() -> None:
    neutral = calculate_reconciliation(0, 0, 1)
    assert neutral.level == "neutral"

    ok = calculate_reconciliation(observed_approaches=100, protocol_ballots=102, ballots_per_voter=1)
    assert ok.level == "ok"
    assert "порог проверки не превышен" in ok.status_label

    warn = calculate_reconciliation(observed_approaches=90, protocol_ballots=100, ballots_per_voter=1)
    assert warn.level == "warning"
    assert "проверить исходные данные" in warn.status_label

    crit = calculate_reconciliation(observed_approaches=70, protocol_ballots=200, ballots_per_voter=2)
    assert crit.level == "critical"
    assert "ручная проверка" in crit.status_label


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
    assert "Длительное присутствие в зоне" in csv_text
    assert "расхождение введённых данных и числа подходов" in csv_text

    txt_text = generate_txt_report(summary, monitor.events, rec).decode("utf-8")
    assert "ТЕХНИЧЕСКИЙ ОТЧЁТ ВИДЕОАНАЛИТИКИ КОИБ" in txt_text
    assert "Пикселизация не гарантирует анонимность" in txt_text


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


def test_baseline_calibrator_empty_vs_occupied() -> None:
    cfg = BaselineConfig(
        calibration_duration_sec=1.0,
        min_calibration_frames=5,
        diff_pixel_threshold=20,
        occupancy_threshold_pct=8.0,
    )
    cal = BaselineCalibrator(config=cfg)
    cal.start_calibration()

    rng = np.random.default_rng(7)
    base_bg = np.full((240, 320, 3), 120, dtype=np.uint8)
    roi = (20.0, 20.0, 60.0, 60.0)

    for i in range(6):
        noisy_bg = np.clip(
            base_bg.astype(np.int16) + rng.integers(-2, 3, size=base_bg.shape), 0, 255
        ).astype(np.uint8)
        res = cal.process_frame(noisy_bg, timestamp_sec=i * 0.25, roi_pct=roi)

    assert cal.is_calibrated
    assert res.is_calibrated
    assert not res.is_calibrating

    # Empty scene matches zero baseline closely
    empty_res = cal.process_frame(base_bg, timestamp_sec=2.0, roi_pct=roi)
    assert empty_res.roi_diff_pct < 2.0
    assert not empty_res.is_occupied

    # Person / object inside ROI causes sharp divergence from zero baseline
    occupied = base_bg.copy()
    occupied[80:200, 100:220] = 20
    occ_res = cal.process_frame(occupied, timestamp_sec=2.5, roi_pct=roi)
    assert occ_res.roi_diff_pct > 25.0
    assert occ_res.is_occupied
    assert occ_res.diff_mask_roi is not None
    assert np.count_nonzero(occ_res.diff_mask_roi) > 0


def test_monitor_baseline_fallback_and_no_double_count() -> None:
    cfg = MonitorConfig(
        roi_x_pct=20.0,
        roi_y_pct=20.0,
        roi_w_pct=60.0,
        roi_h_pct=60.0,
        dwell_threshold_sec=5.0,
        calibration_duration_sec=1.0,
        baseline_diff_pixel_threshold=20,
        baseline_occupancy_pct=8.0,
    )
    monitor = KoibMonitor(config=cfg)
    monitor.calibrator.config.min_calibration_frames = 3
    monitor.start_calibration()

    bg = np.full((240, 320, 3), 140, dtype=np.uint8)
    for t in (0.0, 0.5, 1.0):
        b_res = monitor.evaluate_baseline(bg, t)
        monitor.update(t, 320, 240, [], 140.0, 20.0, baseline_result=b_res)

    assert monitor.calibrator.is_calibrated
    assert monitor.total_approaches == 0

    # Episode 1: YOLO misses silhouette (detections=[]), baseline catches presence & Anomaly 1
    occ_frame = bg.copy()
    occ_frame[70:180, 90:230] = 30
    for t in range(2, 9):
        b_res = monitor.evaluate_baseline(occ_frame, float(t))
        monitor.update(float(t), 320, 240, [], 120.0, 35.0, baseline_result=b_res)

    assert monitor.untracked_baseline_approaches == 1
    assert monitor.total_approaches == 0
    assert len(monitor.events) == 1
    assert monitor.events[0].object_id == "ФОН-ЗОНА"

    # Empty gap resets baseline episode
    for t in (11.0, 12.0):
        b_res = monitor.evaluate_baseline(bg, t)
        monitor.update(t, 320, 240, [], 140.0, 20.0, baseline_result=b_res)

    # Episode 2: Both YOLO ID 12 and baseline detect same person -> counted once (no double count)
    det_yolo = [Detection(track_id=12, x1=100, y1=80, x2=200, y2=180)]
    for t in (13.0, 14.0, 15.0):
        b_res = monitor.evaluate_baseline(occ_frame, t)
        monitor.update(t, 320, 240, det_yolo, 120.0, 35.0, baseline_result=b_res)

    assert monitor.unique_roi_ids == {12}
    assert monitor.untracked_baseline_approaches == 1
    assert monitor.total_approaches == 0


def test_dual_koib_coordinator_two_koibs_and_dual_angle() -> None:
    # Mode 1: two_koibs (КОИБ-1 + КОИБ-2)
    m1 = KoibMonitor(config=MonitorConfig(camera_name="КОИБ-1"))
    m2 = KoibMonitor(config=MonitorConfig(camera_name="КОИБ-2"))
    m1.confirmed_approaches = 9
    m2.confirmed_approaches = 1
    m1.is_currently_occluded = True
    m2.is_currently_occluded = True

    coord = DualKoibCoordinator(config=DualKoibConfig(link_mode="two_koibs"))
    summary = coord.evaluate(12.0, m1, m2, {}, {})
    assert summary.combined_approaches == 10
    assert summary.both_occluded
    assert summary.link_status_level == "critical"
    anomaly_types = {ev.anomaly_type for ev in coord.events}
    assert "Одновременно ненадёжный обзор обеих камер КОИБ" in anomaly_types
    assert "Дисбаланс нагрузки между КОИБ-1 и КОИБ-2" in anomaly_types

    # Mode 2: dual_angle (cross-verification of one KOIB)
    a1 = KoibMonitor(config=MonitorConfig(camera_name="КОИБ-1"))
    a2 = KoibMonitor(config=MonitorConfig(camera_name="КОИБ-2"))
    a1.confirmed_approaches = 3
    a2.confirmed_approaches = 3
    coord_angle = DualKoibCoordinator(
        config=DualKoibConfig(link_mode="dual_angle", angle_mismatch_duration_sec=4.0)
    )
    ok_sum = coord_angle.evaluate(1.0, a1, a2, {1: 1.0}, {1: 1.0})
    assert ok_sum.cross_confirmed_occupied
    assert ok_sum.combined_approaches == 3

    coord_angle.evaluate(2.0, a1, a2, {1: 2.0}, {})
    warn_sum = coord_angle.evaluate(7.0, a1, a2, {1: 7.0}, {})
    assert warn_sum.link_status_level == "warning"
    assert any(
        ev.anomaly_type == "Рассинхронизация камер одного КОИБ"
        for ev in coord_angle.events
    )


def test_report_includes_camera_column_and_dual_metadata() -> None:
    m1 = KoibMonitor(config=MonitorConfig(camera_name="КОИБ-1"))
    m2 = KoibMonitor(config=MonitorConfig(camera_name="КОИБ-2"))
    coord = DualKoibCoordinator()
    m1.is_currently_occluded = True
    m2.is_currently_occluded = True
    coord.evaluate(5.0, m1, m2, {}, {})

    df = events_to_dataframe(coord.merged_events(m1, m2))
    assert "Камера" in df.columns
    assert df.iloc[0]["Камера"] == "СВЯЗКА КОИБ-1+2"

    rec = calculate_reconciliation(10, 10, 1)
    summary = {
        "source_name": "КОИБ-1 + КОИБ-2",
        "camera_mode": "2 камеры (два КОИБа)",
        "calibration_status": "Откалибровано",
        "approaches": 10,
        "approaches_cam1": 5,
        "approaches_cam2": 5,
        "link_status": "Штатная связка",
        "protocol_ballots": 10,
        "ballots_per_voter": 1,
        "last_timecode": "00:00:05",
    }
    txt = generate_txt_report(summary, coord.merged_events(m1, m2), rec).decode("utf-8")
    assert "КОИБ-1=5, КОИБ-2=5" in txt
    assert "Одновременно ненадёжный обзор обеих камер КОИБ" in txt


def test_baseline_ignores_global_and_directional_lighting_changes() -> None:
    cfg = BaselineConfig(
        calibration_duration_sec=1.0,
        min_calibration_frames=5,
        diff_pixel_threshold=22,
        occupancy_threshold_pct=8.0,
        ignore_lighting_changes=True,
    )
    cal = BaselineCalibrator(config=cfg)
    cal.start_calibration()

    # Create a textured booth background (walls + desk pattern) so scene has real structure
    h, w = 240, 320
    yy, xx = np.mgrid[0:h, 0:w]
    tex = (110 + 18 * np.sin(xx / 24.0) + 14 * np.cos(yy / 20.0)).astype(np.float32)
    base_bg = np.stack([tex, tex, tex], axis=-1).clip(0, 255).astype(np.uint8)
    roi = (20.0, 20.0, 60.0, 60.0)

    for i in range(6):
        cal.process_frame(base_bg, timestamp_sec=i * 0.25, roi_pct=roi)
    assert cal.is_calibrated

    # (a) Global lamp turned on: brighter (+60) and contrast scaled (x1.4)
    bright_bg = np.clip(base_bg.astype(np.float32) * 1.4 + 60.0, 0, 255).astype(np.uint8)
    res_bright = cal.process_frame(bright_bg, timestamp_sec=2.0, roi_pct=roi)
    assert not res_bright.is_occupied
    assert res_bright.object_blob_count == 0

    # (b) Global dimming: lights dimmed (x0.55)
    dim_bg = np.clip(base_bg.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
    res_dim = cal.process_frame(dim_bg, timestamp_sec=2.5, roi_pct=roi)
    assert not res_dim.is_occupied
    assert res_dim.object_blob_count == 0

    # (c) Smooth directional side-lighting gradient (+55 left to -15 right)
    grad_x = np.linspace(55.0, -15.0, w, dtype=np.float32)[None, :, None]
    side_lit_bg = np.clip(base_bg.astype(np.float32) + grad_x, 0, 255).astype(np.uint8)
    res_side = cal.process_frame(side_lit_bg, timestamp_sec=3.0, roi_pct=roi)
    assert not res_side.is_occupied
    assert res_side.object_blob_count == 0

    # Real physical object enters ROI even while lights are brighter
    obj_scene = bright_bg.copy()
    obj_scene[70:180, 110:210] = (35, 35, 35)
    res_obj = cal.process_frame(obj_scene, timestamp_sec=3.5, roi_pct=roi)
    assert res_obj.is_occupied
    assert res_obj.object_blob_count >= 1


def test_activity_log_enter_exit_and_anomaly() -> None:
    cfg = MonitorConfig(
        roi_x_pct=20.0,
        roi_y_pct=20.0,
        roi_w_pct=60.0,
        roi_h_pct=60.0,
        dwell_threshold_sec=5.0,
        flicker_grace_sec=1.5,
        camera_name="КОИБ-3",
        booth_label="кабинка 3",
        use_wall_clock_for_log=False,
    )
    monitor = KoibMonitor(config=cfg)
    det = [Detection(track_id=4, x1=260, y1=160, x2=380, y2=320)]

    # Direction is observed before the dwell, not inferred from appearing.
    far = [Detection(track_id=4, x1=260, y1=80, x2=380, y2=160)]
    for t, box in ((0.0, far), (0.25, far), (0.5, det), (0.75, det)):
        monitor.update(t, 640, 480, box, 120.0, 35.0)
    for t in np.arange(1, 6.01, 0.25):
        monitor.update(float(t), 640, 480, det, mean_brightness=120.0, std_dev=35.0)

    # Reverse crossing, then leave the frame.
    monitor.update(6.25, 640, 480, far, 120.0, 35.0)
    monitor.update(6.5, 640, 480, far, 120.0, 35.0)
    monitor.update(7.5, 640, 480, [], mean_brightness=120.0, std_dev=35.0)
    monitor.update(9.0, 640, 480, [], mean_brightness=120.0, std_dev=35.0)

    log_text = format_activity_log_text(monitor.activity_log)
    assert "кабинка 3 человек приблизился" in log_text
    assert "кабинка 3 человек отошёл" in log_text
    assert "АНОМАЛИЯ" in log_text

    rec = calculate_reconciliation(1, 1, 1)
    txt = generate_txt_report(
        {
            "source_name": "Тест",
            "approaches": 1,
            "protocol_ballots": 1,
            "ballots_per_voter": 1,
            "last_timecode": "00:00:09",
        },
        monitor.events,
        rec,
        activity_log=monitor.activity_log,
    ).decode("utf-8")
    assert "[ОБЩИЙ ЛОГ АКТИВНОСТИ]" in txt
    assert "кабинка 3 человек приблизился" in txt


def _make_person_frame(
    torso_bgr: tuple[int, int, int],
    legs_bgr: tuple[int, int, int],
    head_bgr: tuple[int, int, int] = (180, 190, 210),
) -> np.ndarray:
    frame = np.full((480, 640, 3), 230, dtype=np.uint8)
    # Person bbox: x1=260, y1=100, x2=380, y2=420 (w=120, h=320)
    # Top 25% head (y=100..180)
    frame[100:180, 260:380] = head_bgr
    # Torso (y=180..300)
    frame[180:300, 260:380] = torso_bgr
    # Legs (y=300..420)
    frame[300:420, 260:380] = legs_bgr
    return anonymize_frame(frame, pixel_width=160, silhouette_mode=False)


def test_appearance_signature_same_vs_different_clothing_and_head_excluded() -> None:
    blue_jacket_1 = _make_person_frame((180, 70, 20), (40, 40, 40), head_bgr=(20, 20, 20))
    blue_jacket_diff_head = _make_person_frame(
        (180, 70, 20), (40, 40, 40), head_bgr=(220, 240, 250)
    )
    red_jacket = _make_person_frame((20, 30, 200), (190, 170, 60), head_bgr=(20, 20, 20))

    sig_a = extract_silhouette_signature(blue_jacket_1, 260, 100, 380, 420)
    sig_b = extract_silhouette_signature(blue_jacket_diff_head, 260, 100, 380, 420)
    sig_red = extract_silhouette_signature(red_jacket, 260, 100, 380, 420)

    assert sig_a is not None and sig_b is not None and sig_red is not None
    # Changing ONLY the head/face top 25% must not alter signature at all
    assert signature_similarity(sig_a, sig_b) == 1.0
    # Different clothing colors must drop below match threshold
    assert signature_similarity(sig_a, sig_red) < 0.60


def test_ephemeral_silhouette_repeat_alert_and_ttl_expiry() -> None:
    cfg = MonitorConfig(
        roi_x_pct=20.0,
        roi_y_pct=15.0,
        roi_w_pct=60.0,
        roi_h_pct=80.0,
        dwell_threshold_sec=15.0,
        flicker_grace_sec=1.5,
        enable_appearance_check=True,
        appearance_ttl_min=1,  # 60s TTL in RAM
        appearance_repeat_threshold=3,
        appearance_similarity_threshold=0.78,
        booth_label="кабинка 2",
    )
    monitor = KoibMonitor(config=cfg)
    anon_blue = _make_person_frame((180, 70, 20), (40, 40, 40))

    # 3 separate visits with different track_ids (simulating leaving frame and returning)
    for idx, ts in enumerate((0.0, 5.0, 10.0), start=1):
        det = [Detection(track_id=idx, x1=260, y1=100, x2=380, y2=420)]
        monitor.update(
            ts,
            640,
            480,
            det,
            mean_brightness=140.0,
            std_dev=35.0,
            anon_frame_bgr=anon_blue,
        )
        # Clear ROI between visits
        monitor.update(ts + 2.5, 640, 480, [], mean_brightness=140.0, std_dev=35.0)

    assert monitor.appearance_memory.active_cluster_count == 1
    assert any(
        ev.anomaly_type == "Повторный схожий силуэт у КОИБ" for ev in monitor.events
    )
    assert any("Повторный схожий силуэт (3-й подход" in e.message for e in monitor.activity_log)

    # Advance past TTL (60s): cluster must be automatically evicted from RAM
    monitor.update(80.0, 640, 480, [], mean_brightness=140.0, std_dev=35.0)
    assert monitor.appearance_memory.active_cluster_count == 0

    # Verify silhouette matching does not register in B/W silhouette_mode=True
    monitor_bw = KoibMonitor(config=MonitorConfig(silhouette_mode=True))
    det_bw = [Detection(track_id=1, x1=260, y1=100, x2=380, y2=420)]
    monitor_bw.update(0.0, 640, 480, det_bw, 140.0, 35.0, anon_frame_bgr=anon_blue)
    assert monitor_bw.appearance_memory.active_cluster_count == 0


def test_streamlit_app_renders_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert "Цифровой наблюдатель КОИБ" in at.title[0].value


def test_lan_hub_pin_auth_and_edge_node_sync() -> None:
    hub = LanHubServer(host="127.0.0.1", port=0, pin="4321", host_name="ГЛАВНЫЙ-ХОСТ")
    hub.start()
    try:
        base_url = f"http://127.0.0.1:{hub.actual_port}"

        bad_client = LanNodeClient(host_url=base_url, pin="0000", node_id="n1", node_name="КАМЕРА-2")
        ok_bad, msg_bad = bad_client.ping()
        assert not ok_bad
        assert "PIN" in msg_bad

        client = LanNodeClient(
            host_url=base_url,
            pin="4321",
            node_id="n1",
            node_name="КАМЕРА-2",
            booth_label="кабинка 4",
        )
        ok_good, msg_good = client.ping()
        assert ok_good
        assert "ГЛАВНЫЙ-ХОСТ" in msg_good

        node_mon = KoibMonitor(
            config=MonitorConfig(
                camera_name="КАМЕРА-2",
                booth_label="кабинка 4",
                dwell_threshold_sec=5.0,
            )
        )
        det = [Detection(track_id=10, x1=260, y1=160, x2=380, y2=320)]
        farther = [Detection(track_id=10, x1=260, y1=30, x2=380, y2=150)]
        for t, box in ((0.0, farther), (0.25, farther), (0.5, det), (0.75, det)):
            node_mon.update(t, 640, 480, box, 120.0, 35.0)
        for t in range(1, 7):
            node_mon.update(float(t), 640, 480, det, 120.0, 35.0)
        preview = np.full((240, 320, 3), 120, dtype=np.uint8)

        ok_send, cmds = client.send_telemetry(node_mon, preview_bgr=preview)
        assert ok_send
        assert cmds == []

        # Sending again without new events must not duplicate log/anomaly entries
        ok_send_2, _ = client.send_telemetry(node_mon, preview_bgr=preview)
        assert ok_send_2
        assert hub.total_remote_approaches() == 1
        assert len(hub.merged_remote_events()) == 1
        assert any("кабинка 4 человек приблизился" in e.message for e in hub.merged_remote_activity_log())

        # Host command broadcast reaches edge node on next sync
        hub.queue_command_all("calibrate_zero")
        _, cmds_next = client.send_telemetry(node_mon)
        assert "calibrate_zero" in cmds_next

        snap = hub.get_nodes_snapshot()
        assert len(snap) == 1
        assert snap[0]["online"]
        assert snap[0]["preview_rgb"] is not None
    finally:
        hub.stop()


def test_lan_hub_host_ai_frame_processing() -> None:
    ends = iter((160, 160, 360, 360, 360, 360, 360, 360))
    def fake_yolo(frame_bgr: np.ndarray, conf: float) -> list[Detection]:
        _ = (frame_bgr, conf)
        end = next(ends)
        return [Detection(track_id=5, x1=220, y1=end-110, x2=420, y2=end, conf=0.9)]

    hub = LanHubServer(
        host="127.0.0.1",
        port=0,
        pin="1234",
        host_name="ХОСТ-ИИ",
        yolo_detector=fake_yolo,
    )
    hub.start()
    try:
        base_url = f"http://127.0.0.1:{hub.actual_port}"
        client = LanNodeClient(
            host_url=base_url,
            pin="1234",
            node_id="host-ai-node",
            node_name="ПИКСЕЛЬ-УЗЕЛ",
            booth_label="кабинка 5",
        )
        cfg = MonitorConfig(
            roi_x_pct=15.0,
            roi_y_pct=15.0,
            roi_w_pct=70.0,
            roi_h_pct=70.0,
            dwell_threshold_sec=4.0,
            pixel_width=160,
            booth_label="кабинка 5",
            auto_calibrate_on_start=False,
        )
        anon = anonymize_frame(np.full((480, 640, 3), 130, dtype=np.uint8), pixel_width=160)

        for t in (0.0, 0.25, 0.5, 0.75, 2.0, 3.0, 4.0, 5.0):
            ok, cmds, resp = client.send_pixelated_frame(anon, t, 130.0, 30.0, cfg)
            assert ok
            assert cmds == []

        assert resp["approaches"] == 1
        assert resp["anomalies_count"] == 1
        assert hub.total_remote_approaches() == 1
        assert any(
            ev.camera_name == "ПИКСЕЛЬ-УЗЕЛ"
            for ev in hub.merged_remote_events()
        )
        assert any(
            "кабинка 5 человек приблизился" in e.message
            for e in hub.merged_remote_activity_log()
        )
        snap = hub.get_nodes_snapshot()
        assert snap[0]["processing_mode"] == "host_ai"
        assert snap[0]["preview_rgb"] is not None
    finally:
        hub.stop()


def test_camera_shake_compensation_and_full_frame_default() -> None:
    cfg = MonitorConfig()
    assert cfg.roi_x_pct == 0.0
    assert cfg.roi_y_pct == 0.0
    assert cfg.roi_w_pct == 100.0
    assert cfg.roi_h_pct == 100.0
    assert cfg.stabilize_camera_shake is True

    cal = BaselineCalibrator(
        BaselineConfig(
            calibration_duration_sec=1.0,
            min_calibration_frames=3,
            stabilize_camera_shake=True,
        )
    )
    rng = np.random.default_rng(42)
    ys, xs = np.mgrid[0:240, 0:320]
    pattern = (
        120
        + 28 * np.sin(xs / 9.0) * np.cos(ys / 11.0)
        + rng.normal(0, 1.5, (240, 320))
    )
    base_gray = np.clip(pattern, 0, 255).astype(np.uint8)
    base_bgr = np.repeat(base_gray[:, :, None], 3, axis=2)

    cal.start_calibration()
    for t in (0.0, 0.4, 0.8, 1.1):
        cal.process_frame(base_bgr, t, (0.0, 0.0, 100.0, 100.0))
    assert cal.is_calibrated

    # Simulate physical camera/table shake of 6 px horizontally and 3 px vertically
    shaken_bgr = np.roll(base_bgr, shift=(3, 6), axis=(0, 1))
    res = cal.process_frame(shaken_bgr, 1.5, (0.0, 0.0, 100.0, 100.0))
    shift_mag = (res.shake_shift_px[0] ** 2 + res.shake_shift_px[1] ** 2) ** 0.5
    assert shift_mag >= 1.5
    assert not res.is_occupied
    assert res.roi_diff_pct < 3.0


def test_distance_estimation_and_repeat_2nd_visit() -> None:
    monitor = KoibMonitor(
        MonitorConfig(
            camera_vfov_deg=55.0,
            max_interaction_distance_m=8.0,
            enable_drop_counter=True,
            enable_appearance_check=True,
            appearance_repeat_threshold=2,
            flicker_grace_sec=1.5,
        )
    )

    near_det = Detection(track_id=1, x1=200, y1=80, x2=420, y2=475, conf=0.9)
    far_det = Detection(track_id=2, x1=300, y1=220, x2=330, y2=280, conf=0.9)
    d_near = monitor.estimate_distance_m(near_det, 640, 480)
    d_far = monitor.estimate_distance_m(far_det, 640, 480)
    assert d_near < d_far
    assert 0.5 <= d_near <= 2.2

    # First visit wearing navy jacket + trousers (shifted slightly for 2nd visit test)
    frame_a = np.full((480, 640, 3), 210, dtype=np.uint8)
    frame_a[160:300, 240:380] = (150, 50, 35)  # Blue/navy upper in BGR
    frame_a[300:460, 250:370] = (45, 45, 50)
    det_v1 = [Detection(track_id=10, x1=230, y1=110, x2=390, y2=465, conf=0.9)]

    monitor.update(0.0, 640, 480, det_v1, 160.0, 35.0, anon_frame_bgr=frame_a)
    # Pulse #1 inside lower hand/drop zone (y around 320..440)
    frame_pulse1 = frame_a.copy()
    frame_pulse1[320:420, 255:365] = 250
    monitor.update(1.0, 640, 480, det_v1, 160.0, 35.0, anon_frame_bgr=frame_pulse1)
    # Two quiet frames so diff drops to 0 and hysteresis re-arms
    monitor.update(2.0, 640, 480, det_v1, 160.0, 35.0, anon_frame_bgr=frame_a)
    monitor.update(2.3, 640, 480, det_v1, 160.0, 35.0, anon_frame_bgr=frame_a)
    # Pulse #2 (> max_drops_per_visit=1 -> triggers multiple-drop anomaly)
    monitor.update(3.2, 640, 480, det_v1, 160.0, 35.0, anon_frame_bgr=frame_pulse1)

    # Old hand-motion signals are no longer treated as sheet passages.
    assert monitor.total_drops == 0

    # Person leaves for > flicker_grace_sec + min_visit_gap_sec
    monitor.update(6.0, 640, 480, [], 160.0, 10.0, anon_frame_bgr=frame_a)

    # Same clothing returns with slightly shifted brightness/color & new track ID -> repeat alert on 2nd visit
    frame_b = np.clip(frame_a.astype(np.int16) + 12, 0, 255).astype(np.uint8)
    det_v2 = [Detection(track_id=25, x1=235, y1=115, x2=395, y2=468, conf=0.9)]
    monitor.update(8.0, 640, 480, det_v2, 165.0, 35.0, anon_frame_bgr=frame_b)

    assert any(
        ev.anomaly_type == "Повторный схожий силуэт у КОИБ"
        for ev in monitor.events
    )
    assert monitor.last_nearest_distance_m is not None

