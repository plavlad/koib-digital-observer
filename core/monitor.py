"""Domain logic for KOIB zone tracking, distance estimation, drop counting, and overlays."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import math

import cv2
import numpy as np

from core.appearance import (
    AppearanceConfig,
    EphemeralSilhouetteMemory,
    extract_silhouette_signature,
)
from core.baseline import BaselineCalibrator, BaselineConfig, BaselineDiffResult
from core.vision_events import MAX_TRACK_FRAME_GAP_SEC, Crossings, FrameView, SlotPassage


@dataclass
class MonitorConfig:
    """Configurable ROI, anomaly thresholds, distance/drop estimation, and privacy params."""

    roi_x_pct: float = 0.0
    roi_y_pct: float = 0.0
    roi_w_pct: float = 100.0
    roi_h_pct: float = 100.0
    dwell_threshold_sec: float = 15.0
    occlusion_duration_sec: float = 3.0
    brightness_threshold: float = 25.0
    std_threshold: float = 12.0
    flicker_grace_sec: float = 1.5
    pixel_width: int = 160
    silhouette_mode: bool = False
    camera_name: str = "КОИБ-1"
    auto_calibrate_on_start: bool = True
    calibration_duration_sec: float = 3.0
    baseline_diff_pixel_threshold: int = 22
    baseline_occupancy_pct: float = 8.0
    show_diff_overlay: bool = False
    booth_label: str = "кабинка 1"
    ignore_lighting_changes: bool = True
    stabilize_camera_shake: bool = True
    use_wall_clock_for_log: bool = False
    enable_appearance_check: bool = False
    appearance_ttl_min: int = 10
    appearance_repeat_threshold: int = 2
    appearance_similarity_threshold: float = 0.68
    camera_vfov_deg: float = 55.0
    person_height_m: float = 1.70
    max_interaction_distance_m: float = 8.0
    enable_drop_counter: bool = False
    near_side_bottom: bool = True
    slot_roi_pct: tuple[float, float, float, float] = (35.0, 40.0, 30.0, 20.0)
    slot_inward_down: bool = True


@dataclass
class Detection:
    """Single tracked person detection."""

    track_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float = 1.0


@dataclass
class AnomalyEvent:
    """Anonymized anomaly record without PII or image payloads."""

    timecode: str
    timestamp_sec: float
    anomaly_type: str
    object_id: str
    duration_sec: float
    details: str
    camera_name: str = "КОИБ-1"
    evidence_origin: str = "local_camera"  # Assigned at capture/aggregation, never inferred from display names.


@dataclass
class ActivityLogEntry:
    """Human-readable anonymized booth activity log entry."""

    timestamp_sec: float
    time_label: str
    camera_name: str
    message: str
    is_anomaly: bool = False


@dataclass
class ReconciliationResult:
    """Turnout reconciliation result against KOIB protocol totals."""

    expected_voters: float
    observed_approaches: int
    discrepancy_pct: float
    status_label: str
    level: str  # "neutral" | "ok" | "warning" | "critical"


@dataclass
class _ActiveVisit:
    """Internal per-track dwell state inside the KOIB ROI."""

    visit_start_ts: float
    last_seen_ts: float
    current_dwell_sec: float = 0.0
    active_event: AnomalyEvent | None = None
    appearance_registered: bool = False
    repeat_count: int = 0
    repeat_alert: bool = False
    frames_seen: int = 0
    cluster_id: int | None = None
    last_distance_m: float | None = None
    drop_count: int = 0


@dataclass
class _BaselineEpisode:
    """Internal occupancy episode detected by empty-scene divergence."""

    start_ts: float
    last_seen_ts: float
    matched_by_yolo: bool = False
    counted_untracked: bool = False
    active_event: AnomalyEvent | None = None


def format_timecode(seconds: float) -> str:
    """Format non-negative seconds as HH:MM:SS."""
    total = max(0, int(round(seconds)))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_log_time(seconds: float, use_wall_clock: bool = False) -> str:
    """Format timestamp with dots (HH.MM.SS) from local clock or video timecode."""
    if use_wall_clock:
        return datetime.now().strftime("%H.%M.%S")
    total = max(0, int(round(seconds)))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:02d}.{minutes:02d}.{secs:02d}"


def calculate_reconciliation(
    observed_approaches: int,
    protocol_ballots: int,
    ballots_per_voter: int,
    observation_complete: bool = True,
) -> ReconciliationResult:
    """Compare observed unique approaches with expected voters from KOIB protocol."""
    safe_ballots_per_voter = max(1, int(ballots_per_voter))
    safe_protocol_ballots = max(0, int(protocol_ballots))
    safe_observed = max(0, int(observed_approaches))

    expected_voters = safe_protocol_ballots / safe_ballots_per_voter
    if not observation_complete:
        return ReconciliationResult(expected_voters, safe_observed, 0.0,
                                    "Неполное наблюдение: сверка недостоверна", "neutral")

    if safe_protocol_ballots == 0 and safe_observed == 0:
        return ReconciliationResult(
            expected_voters=0.0,
            observed_approaches=0,
            discrepancy_pct=0.0,
            status_label="Ожидание данных",
            level="neutral",
        )

    if safe_protocol_ballots == 0 and safe_observed > 0:
        return ReconciliationResult(
            expected_voters=0.0,
            observed_approaches=safe_observed,
            discrepancy_pct=0.0,
            status_label="Введите данные протокола КОИБ",
            level="neutral",
        )

    discrepancy_pct = abs(expected_voters - safe_observed) / expected_voters * 100.0
    if discrepancy_pct > 15.0:
        level = "critical"
        status_label = f"Разница {discrepancy_pct:.1f}%: приоритетная ручная проверка"
    elif discrepancy_pct > 5.0:
        level = "warning"
        status_label = f"Разница {discrepancy_pct:.1f}%: проверить исходные данные"
    else:
        level = "ok"
        status_label = f"Разница {discrepancy_pct:.1f}%: порог проверки не превышен"

    return ReconciliationResult(
        expected_voters=expected_voters,
        observed_approaches=safe_observed,
        discrepancy_pct=discrepancy_pct,
        status_label=status_label,
        level=level,
    )


def _camera_hud_tag(camera_name: str) -> str:
    """Return an ASCII-safe camera tag for OpenCV putText."""
    mapping = {"КОИБ-1": "KOIB-1", "КОИБ-2": "KOIB-2"}
    if camera_name in mapping:
        return mapping[camera_name]
    ascii_only = "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in camera_name)
    return ascii_only or "KOIB"


@dataclass
class KoibMonitor:
    """Stateful KOIB ROI dwell tracker, distance/drop estimator, activity logger, and HUD."""

    config: MonitorConfig = field(default_factory=MonitorConfig)
    unique_roi_ids: set[int] = field(default_factory=set)
    events: list[AnomalyEvent] = field(default_factory=list)
    activity_log: list[ActivityLogEntry] = field(default_factory=list)
    calibrator: BaselineCalibrator = field(default_factory=BaselineCalibrator)
    appearance_memory: EphemeralSilhouetteMemory = field(
        default_factory=EphemeralSilhouetteMemory
    )
    last_baseline_result: BaselineDiffResult | None = None
    baseline_occupancy_count: int = 0
    untracked_baseline_approaches: int = 0
    current_baseline_dwell_sec: float = 0.0
    total_drops: int = 0
    confirmed_approaches: int = 0
    confirmed_departures: int = 0
    person_detector_available: bool = True
    has_usable_frames: bool = False
    had_observation_gap: bool = False
    _last_observation_ts: float | None = None
    last_nearest_distance_m: float | None = None
    _visits: dict[int, _ActiveVisit] = field(default_factory=dict)
    _baseline_episode: _BaselineEpisode | None = None
    _occlusion_start_ts: float | None = None
    _active_occlusion_event: AnomalyEvent | None = None
    is_currently_occluded: bool = False
    last_timestamp_sec: float = 0.0
    _was_calibrated_logged: bool = False
    _crossings: Crossings = field(default_factory=Crossings)
    _frame_view: FrameView = field(default_factory=FrameView)
    _slot: SlotPassage = field(default_factory=SlotPassage)
    _crossing_geometry: tuple | None = None

    def __post_init__(self) -> None:
        self.sync_calibrator_config()

    @property
    def total_approaches(self) -> int:
        """Count confirmed directional approaches, not appearances or anonymous changes."""
        return self.confirmed_approaches

    def _log_time(self, timestamp_sec: float) -> str:
        return format_log_time(
            timestamp_sec, use_wall_clock=self.config.use_wall_clock_for_log
        )

    def _append_log(
        self, timestamp_sec: float, message: str, is_anomaly: bool = False
    ) -> None:
        self.activity_log.append(
            ActivityLogEntry(
                timestamp_sec=float(timestamp_sec),
                time_label=self._log_time(timestamp_sec),
                camera_name=self.config.camera_name,
                message=message,
                is_anomaly=is_anomaly,
            )
        )

    def sync_calibrator_config(self) -> None:
        """Keep BaselineCalibrator and EphemeralSilhouetteMemory settings synchronized."""
        self.calibrator.config = BaselineConfig(
            calibration_duration_sec=self.config.calibration_duration_sec,
            min_calibration_frames=self.calibrator.config.min_calibration_frames,
            max_calibration_frames=self.calibrator.config.max_calibration_frames,
            diff_pixel_threshold=self.config.baseline_diff_pixel_threshold,
            occupancy_threshold_pct=self.config.baseline_occupancy_pct,
            work_width=self.calibrator.config.work_width,
            work_height=self.calibrator.config.work_height,
            ignore_lighting_changes=self.config.ignore_lighting_changes,
            stabilize_camera_shake=self.config.stabilize_camera_shake,
        )
        if not self.config.enable_appearance_check and self.appearance_memory.active_cluster_count:
            self.appearance_memory.reset()
        self.appearance_memory.config = AppearanceConfig(
            enabled=self.config.enable_appearance_check,
            ttl_sec=float(max(1, int(self.config.appearance_ttl_min))) * 60.0,
            repeat_threshold=max(2, int(self.config.appearance_repeat_threshold)),
            similarity_threshold=float(self.config.appearance_similarity_threshold),
            min_visit_gap_sec=min(
                self.appearance_memory.config.min_visit_gap_sec,
                float(self.config.flicker_grace_sec),
            ),
        )

    def restart_tracking(self):
        """A new camera/file starts new IDs; totals remain until session reset."""
        self._crossings.reset()
        self._visits.clear()
        self._baseline_episode = None
        self._slot.interrupt()
        self._occlusion_start_ts = None
        self._active_occlusion_event = None
        self.is_currently_occluded = False
        self.last_nearest_distance_m = None

    def start_calibration(self) -> None:
        """Initiate empty-scene ('zero') calibration and reset active baseline episode."""
        self.sync_calibrator_config()
        self.calibrator.start_calibration()
        if self.has_usable_frames:
            self.had_observation_gap = True
        self._last_observation_ts = None
        self._crossings.reset()
        self._frame_view = FrameView()
        self._slot.reset()
        self.last_baseline_result = None
        self._baseline_episode = None
        self.current_baseline_dwell_sec = 0.0
        self._was_calibrated_logged = False

    def evaluate_baseline(
        self, frame_bgr: np.ndarray, timestamp_sec: float
    ) -> BaselineDiffResult:
        """Process a frame against the stabilized empty-scene baseline."""
        self.sync_calibrator_config()
        roi_pct = (
            self.config.roi_x_pct,
            self.config.roi_y_pct,
            self.config.roi_w_pct,
            self.config.roi_h_pct,
        )
        result = self.calibrator.process_frame(frame_bgr, timestamp_sec, roi_pct)
        self.last_baseline_result = result
        return result

    def estimate_distance_m(
        self, det: Detection, frame_w: int, frame_h: int
    ) -> float:
        """Estimate approximate distance (meters) from camera using pinhole geometry."""
        vfov = max(20.0, min(110.0, float(self.config.camera_vfov_deg)))
        f_px = (float(frame_h) * 0.5) / math.tan(math.radians(vfov * 0.5))

        bw = max(8.0, float(det.x2 - det.x1))
        bh = max(12.0, float(det.y2 - det.y1))

        dist_h = (float(self.config.person_height_m) * f_px) / bh
        # When legs are cropped at the bottom edge (close to webcam), shoulder width (~0.46m) is more accurate
        if det.y2 >= frame_h * 0.94:
            dist_w = (0.46 * f_px) / bw
            dist = min(dist_h, dist_w)
        else:
            dist = dist_h

        return round(max(0.3, min(15.0, dist)), 2)

    @property
    def observation_complete(self):
        return self.has_usable_frames and not self.had_observation_gap

    @property
    def slot_readout(self):
        if not self.config.enable_drop_counter or self.config.silhouette_mode:
            return "Выкл."
        return self.total_drops if self._slot.background is not None else "Нет калибровки"

    @property
    def slot_status(self):
        if not self.config.enable_drop_counter or self.config.silhouette_mode:
            return "выключено"
        return self._slot.status

    def _slot_rect(self, w, h):
        x, y, sw, sh = self.config.slot_roi_pct
        return (min(w, max(0, round(w*x/100))), min(h, max(0, round(h*y/100))),
                min(w, max(0, round(w*(x+sw)/100))), min(h, max(0, round(h*(y+sh)/100))))

    def get_roi_rect(self, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        """Convert percentage ROI coordinates into clamped pixel (x1, y1, x2, y2)."""
        x1 = int(round(frame_w * (self.config.roi_x_pct / 100.0)))
        y1 = int(round(frame_h * (self.config.roi_y_pct / 100.0)))
        w = int(round(frame_w * (self.config.roi_w_pct / 100.0)))
        h = int(round(frame_h * (self.config.roi_h_pct / 100.0)))

        x1 = max(0, min(frame_w - 1, x1))
        y1 = max(0, min(frame_h - 1, y1))
        x2 = max(x1 + 1, min(frame_w, x1 + max(1, w)))
        y2 = max(y1 + 1, min(frame_h, y1 + max(1, h)))
        return x1, y1, x2, y2

    def _is_center_in_roi(
        self, det: Detection, roi: tuple[int, int, int, int]
    ) -> bool:
        cx = (det.x1 + det.x2) / 2.0
        cy = (det.y1 + det.y2) / 2.0
        rx1, ry1, rx2, ry2 = roi
        return rx1 <= cx <= rx2 and ry1 <= cy <= ry2

    def _update_baseline_occupancy(
        self,
        timestamp_sec: float,
        baseline_result: BaselineDiffResult | None,
        has_yolo_in_roi: bool,
    ) -> bool:
        if baseline_result is None or not baseline_result.is_calibrated:
            self.current_baseline_dwell_sec = 0.0
            return False

        if baseline_result.is_occupied:
            if (
                self._baseline_episode is None
                or (timestamp_sec - self._baseline_episode.last_seen_ts)
                > self.config.flicker_grace_sec
            ):
                self._baseline_episode = _BaselineEpisode(
                    start_ts=timestamp_sec,
                    last_seen_ts=timestamp_sec,
                    matched_by_yolo=has_yolo_in_roi,
                )
                self.baseline_occupancy_count += 1
            else:
                self._baseline_episode.last_seen_ts = timestamp_sec
                if has_yolo_in_roi:
                    self._baseline_episode.matched_by_yolo = True

            dwell = max(0.0, timestamp_sec - self._baseline_episode.start_ts)
            self.current_baseline_dwell_sec = dwell

            if (
                not self._baseline_episode.matched_by_yolo
                and not self._baseline_episode.counted_untracked
                and dwell >= 0.5
            ):
                self.untracked_baseline_approaches += 1
                self._baseline_episode.counted_untracked = True

            if (
                not self._baseline_episode.matched_by_yolo
                and dwell >= self.config.dwell_threshold_sec
            ):
                details = (
                    f"Отклонение от пустой сцены {baseline_result.roi_diff_pct:.1f}% "
                    f"превысило порог {self.config.dwell_threshold_sec:.0f} с"
                )
                if self._baseline_episode.active_event is None:
                    event = AnomalyEvent(
                        timecode=format_timecode(self._baseline_episode.start_ts),
                        timestamp_sec=self._baseline_episode.start_ts,
                        anomaly_type="Длительное изменение в зоне без распознавания человека",
                        object_id="ФОН-ЗОНА",
                        duration_sec=round(dwell, 1),
                        details=details,
                        camera_name=self.config.camera_name,
                    )
                    self.events.append(event)
                    self._baseline_episode.active_event = event
                    t_lbl = self._log_time(timestamp_sec)
                    self._append_log(
                        timestamp_sec,
                        f"АНОМАЛИЯ — {t_lbl} {self.config.booth_label}: {event.anomaly_type} ({details})",
                        is_anomaly=True,
                    )
                else:
                    self._baseline_episode.active_event.duration_sec = round(dwell, 1)
                    self._baseline_episode.active_event.details = details
            return True

        if (
            self._baseline_episode is not None
            and (timestamp_sec - self._baseline_episode.last_seen_ts)
            > self.config.flicker_grace_sec
        ):
            self._baseline_episode = None
        if self._baseline_episode is None:
            self.current_baseline_dwell_sec = 0.0
        return False

    def update(
        self,
        timestamp_sec: float,
        frame_w: int,
        frame_h: int,
        detections: list[Detection],
        mean_brightness: float,
        std_dev: float,
        baseline_result: BaselineDiffResult | None = None,
        anon_frame_bgr: np.ndarray | None = None,
        person_detector_available: bool = True,
    ) -> dict[int, float]:
        """Update dwell timers, distance/drops, repeat-silhouette checks, and activity log."""
        self.last_timestamp_sec = max(self.last_timestamp_sec, float(timestamp_sec))
        self.sync_calibrator_config()
        self.person_detector_available = person_detector_available
        self.appearance_memory.purge_expired(timestamp_sec)
        if baseline_result is not None:
            self.last_baseline_result = baseline_result

        # Do not count people or anomalies while calibrating the empty scene
        slot_rect = self._slot_rect(frame_w, frame_h)
        if baseline_result is not None and baseline_result.is_calibrating:
            self._crossings.reset()
            if self.config.enable_drop_counter and not self.config.silhouette_mode:
                self._slot.collect_calibration(
                    timestamp_sec, anon_frame_bgr, slot_rect, not self.config.slot_inward_down,
                )
            self._visits.clear()
            self.current_baseline_dwell_sec = 0.0
            self.last_nearest_distance_m = None
            return {}

        if (
            baseline_result is not None
            and baseline_result.is_calibrated
            and not self._was_calibrated_logged
        ):
            self._was_calibrated_logged = True
            t_lbl = self._log_time(timestamp_sec)
            self._append_log(
                timestamp_sec,
                f"{t_lbl} {self.config.booth_label} калибровка пустой сцены завершена",
                is_anomaly=False,
            )

        if (self._last_observation_ts is not None and not
                0 < timestamp_sec - self._last_observation_ts <= MAX_TRACK_FRAME_GAP_SEC):
            self.had_observation_gap = True
        self._last_observation_ts = timestamp_sec

        low_signal = (mean_brightness < self.config.brightness_threshold
                      or std_dev < self.config.std_threshold)
        view_changed = self._frame_view.check(
            anon_frame_bgr,
            learn=bool(not low_signal and baseline_result and baseline_result.is_calibrated
                       and not baseline_result.is_occupied and not detections),
        )
        occluded_now = low_signal or view_changed
        if occluded_now or not person_detector_available:
            self.had_observation_gap = True
        if not occluded_now and person_detector_available:
            self.has_usable_frames = True
        if occluded_now or not person_detector_available:
            detections = []
            self._crossings.reset()
            self._visits.clear()

        roi = self.get_roi_rect(frame_w, frame_h)
        active_dwells: dict[int, float] = {}
        in_range_detections: list[Detection] = []
        nearest_dist: float | None = None

        for det in detections:
            if not self._is_center_in_roi(det, roi):
                continue

            dist_m = self.estimate_distance_m(det, frame_w, frame_h)
            if nearest_dist is None or dist_m < nearest_dist:
                nearest_dist = dist_m

            if dist_m > float(self.config.max_interaction_distance_m):
                continue

            in_range_detections.append(det)
            self.unique_roi_ids.add(det.track_id)
            visit = self._visits.get(det.track_id)
            if (
                visit is None
                or (timestamp_sec - visit.last_seen_ts) > self.config.flicker_grace_sec
            ):
                visit = _ActiveVisit(
                    visit_start_ts=timestamp_sec,
                    last_seen_ts=timestamp_sec,
                    current_dwell_sec=0.0,
                    last_distance_m=dist_m,
                )
                self._visits[det.track_id] = visit
            else:
                visit.last_seen_ts = timestamp_sec
                visit.current_dwell_sec = max(0.0, timestamp_sec - visit.visit_start_ts)
                visit.last_distance_m = dist_m

            visit.frames_seen += 1
            active_dwells[det.track_id] = visit.current_dwell_sec

            if (
                self.config.enable_appearance_check
                and not self.config.silhouette_mode
                and anon_frame_bgr is not None
            ):
                if not visit.appearance_registered:
                    sig = extract_silhouette_signature(
                        anon_frame_bgr, det.x1, det.y1, det.x2, det.y2
                    )
                    if sig is not None:
                        match = self.appearance_memory.register_visit(
                            timestamp_sec=timestamp_sec,
                            track_id=det.track_id,
                            signature=sig,
                        )
                        visit.appearance_registered = True
                        visit.cluster_id = match.cluster_id
                        visit.repeat_count = match.visit_count
                        visit.repeat_alert = match.is_repeat_alert
                        if match.is_repeat_alert:
                            achrom_note = (
                                "; тёмная/нейтральная одежда — требует проверки наблюдателем"
                                if match.is_achromatic
                                else ""
                            )
                            details = (
                                f"Схожий силуэт одежды/роста (сходство {match.similarity * 100:.0f}%) "
                                f"зафиксирован {match.visit_count}-й раз за "
                                f"{self.config.appearance_ttl_min} мин. Совпадение признаков не устанавливает личность{achrom_note}"
                            )
                            event = AnomalyEvent(
                                timecode=format_timecode(timestamp_sec),
                                timestamp_sec=float(timestamp_sec),
                                anomaly_type="Повторный схожий силуэт у КОИБ",
                                object_id=f"СИЛУЭТ-S{match.cluster_id}",
                                duration_sec=0.0,
                                details=details,
                                camera_name=self.config.camera_name,
                            )
                            self.events.append(event)
                            t_lbl = self._log_time(timestamp_sec)
                            self._append_log(
                                timestamp_sec,
                                f"АНОМАЛИЯ — {t_lbl} {self.config.booth_label}: "
                                f"Повторный схожий силуэт ({match.visit_count}-й подход, "
                                f"сходство {match.similarity * 100:.0f}%)",
                                is_anomaly=True,
                            )
                elif visit.frames_seen == 5 and visit.cluster_id is not None:
                    settled_sig = extract_silhouette_signature(
                        anon_frame_bgr, det.x1, det.y1, det.x2, det.y2
                    )
                    if settled_sig is not None:
                        self.appearance_memory.refine_cluster(
                            visit.cluster_id, settled_sig
                        )

            if visit.current_dwell_sec >= self.config.dwell_threshold_sec:
                if visit.active_event is None:
                    details = (
                        f"Пребывание в зоне КОИБ превысило порог "
                        f"{self.config.dwell_threshold_sec:.0f} с"
                    )
                    event = AnomalyEvent(
                        timecode=format_timecode(visit.visit_start_ts),
                        timestamp_sec=visit.visit_start_ts,
                        anomaly_type="Длительное присутствие в зоне",
                        object_id=f"ID-{det.track_id}",
                        duration_sec=round(visit.current_dwell_sec, 1),
                        details=details,
                        camera_name=self.config.camera_name,
                    )
                    self.events.append(event)
                    visit.active_event = event
                    t_lbl = self._log_time(timestamp_sec)
                    self._append_log(
                        timestamp_sec,
                        f"АНОМАЛИЯ — {t_lbl} {self.config.booth_label}: {event.anomaly_type} ({event.object_id})",
                        is_anomaly=True,
                    )
                else:
                    visit.active_event.duration_sec = round(visit.current_dwell_sec, 1)

        self.last_nearest_distance_m = nearest_dist

        stale_ids = [
            tid
            for tid, visit in self._visits.items()
            if (timestamp_sec - visit.last_seen_ts) > self.config.flicker_grace_sec
        ]
        for tid in stale_ids:
            del self._visits[tid]

        # Anonymous background changes are diagnostic only.
        if occluded_now:
            self._baseline_episode = None
            self.current_baseline_dwell_sec = 0.0
        else:
            self._update_baseline_occupancy(timestamp_sec, baseline_result, bool(active_dwells))

        geometry = (*roi, self.config.near_side_bottom)
        if self._crossing_geometry != geometry:
            self._crossing_geometry = geometry
            self._crossings.reset()
        x1, y1, x2, y2 = roi
        points = {}
        for d in detections:
            if x1 <= (d.x1 + d.x2) / 2 <= x2 and y1 <= d.y2 <= y2:
                relative = (d.y2 - y1) / max(1, y2 - y1)
                points[d.track_id] = relative if self.config.near_side_bottom else 1 - relative
        for tid, direction in self._crossings.update(timestamp_sec, points):
            if direction > 0:
                self.confirmed_approaches += 1
            else:
                self.confirmed_departures += 1
            label = "человек приблизился" if direction > 0 else "человек отошёл"
            self._append_log(timestamp_sec, f"{self._log_time(timestamp_sec)} {self.config.booth_label} {label} (ID-{tid})")

        if self.config.enable_drop_counter and not self.config.silhouette_mode and not occluded_now:
            if self._slot.update(timestamp_sec, anon_frame_bgr, slot_rect, not self.config.slot_inward_down):
                self.total_drops += 1
                self._append_log(timestamp_sec, f"{self._log_time(timestamp_sec)} {self.config.booth_label} возможный проход листа внутрь")
        elif occluded_now and self.config.enable_drop_counter and not self.config.silhouette_mode:
            self._slot.interrupt()
            self._slot.status = "неопределённо: ненадёжный обзор"
        else:
            self._slot.reset()

        # Anomaly 2: Camera view occlusion (brightness drop or flat image variance)
        if occluded_now:
            if self._occlusion_start_ts is None:
                self._occlusion_start_ts = timestamp_sec
            occ_duration = max(0.0, timestamp_sec - self._occlusion_start_ts)
            if occ_duration >= self.config.occlusion_duration_sec:
                self.had_observation_gap = True
                self.is_currently_occluded = True
                details = (
                    f"Яркость={mean_brightness:.1f}; СКО={std_dev:.1f}; заметное изменение фона: {'да' if view_changed else 'нет'}"
                )
                if self._active_occlusion_event is None:
                    event = AnomalyEvent(
                        timecode=format_timecode(self._occlusion_start_ts),
                        timestamp_sec=self._occlusion_start_ts,
                        anomaly_type="Ненадёжный обзор камеры",
                        object_id="КАМЕРА",
                        duration_sec=round(occ_duration, 1),
                        details=details,
                        camera_name=self.config.camera_name,
                    )
                    self.events.append(event)
                    self._active_occlusion_event = event
                    t_lbl = self._log_time(timestamp_sec)
                    self._append_log(
                        timestamp_sec,
                        f"АНОМАЛИЯ — {t_lbl} {self.config.booth_label}: {event.anomaly_type} ({details})",
                        is_anomaly=True,
                    )
                else:
                    self._active_occlusion_event.duration_sec = round(occ_duration, 1)
                    self._active_occlusion_event.details = details
        else:
            self._occlusion_start_ts = None
            self._active_occlusion_event = None
            self.is_currently_occluded = False

        return active_dwells

    def draw_overlay(
        self,
        frame_bgr: np.ndarray,
        detections: list[Detection],
        active_dwells: dict[int, float],
        timestamp_sec: float,
    ) -> np.ndarray:
        """Render KOIB ROI (or full-frame border), diff mask, distance, drops, and HUD."""
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        rx1, ry1, rx2, ry2 = self.get_roi_rect(w, h)
        is_full_frame = rx1 <= 2 and ry1 <= 2 and rx2 >= (w - 2) and ry2 >= (h - 2)
        baseline = self.last_baseline_result

        if (
            self.config.show_diff_overlay
            and baseline is not None
            and baseline.diff_mask_roi is not None
        ):
            mask_full = cv2.resize(
                baseline.diff_mask_roi, (w, h), interpolation=cv2.INTER_NEAREST
            )
            changed_idx = mask_full > 0
            if np.any(changed_idx):
                tint = canvas.copy()
                tint[changed_idx] = (255, 0, 220)
                cv2.addWeighted(tint, 0.35, canvas, 0.65, 0, canvas)

        has_dwell_alert = any(
            dwell >= self.config.dwell_threshold_sec for dwell in active_dwells.values()
        ) or (
            self._baseline_episode is not None
            and not self._baseline_episode.matched_by_yolo
            and self.current_baseline_dwell_sec >= self.config.dwell_threshold_sec
        )
        for f in (0.42, 0.58):
            yy = round(ry1 + f * (ry2 - ry1))
            cv2.line(canvas, (rx1, yy), (rx2, yy), (155, 180, 90), 1)
        if self.config.enable_drop_counter and not self.config.silhouette_mode:
            sx1, sy1, sx2, sy2 = self._slot_rect(w, h)
            cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), (60, 190, 250), 2)
            cv2.line(canvas, (sx1, (sy1+sy2)//2), (sx2, (sy1+sy2)//2), (60, 190, 250), 1)
        alert_active = has_dwell_alert or self.is_currently_occluded
        if alert_active:
            roi_color = (0, 0, 255)
        elif baseline is not None and baseline.is_occupied:
            roi_color = (0, 200, 255)
        else:
            roi_color = (46, 204, 113)

        if not is_full_frame:
            overlay = canvas.copy()
            cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), roi_color, -1)
            cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), roi_color, 2)

        cam_tag = _camera_hud_tag(self.config.camera_name)
        roi_label = f"{cam_tag}: FULL" if is_full_frame else f"ROI: {cam_tag}"
        if baseline is not None and baseline.is_calibrated:
            occ_state = "OBJECT" if baseline.is_occupied else "EMPTY"
            roi_label += f" | DIFF:{baseline.roi_diff_pct:.1f}% [{occ_state}]"
        if self.config.enable_drop_counter and not self.config.silhouette_mode:
            roi_label += f" | EST. SHEETS:{self.total_drops}"
        if not self.person_detector_available:
            roi_label += " | PERSON DETECTOR OFF"

        cv2.putText(
            canvas,
            roi_label,
            (rx1 + 8, max(52, ry1 + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            roi_color,
            2,
            cv2.LINE_AA,
        )

        # Person detections + distance + dwell timer + drops + repeat-silhouette badge
        for det in detections:
            in_roi = det.track_id in active_dwells
            dwell = active_dwells.get(det.track_id, 0.0)
            is_over_limit = in_roi and dwell >= self.config.dwell_threshold_sec
            visit = self._visits.get(det.track_id)
            repeat_cnt = visit.repeat_count if visit is not None else 0
            is_repeat = (
                in_roi
                and repeat_cnt >= self.config.appearance_repeat_threshold
            )
            dist_m = (
                visit.last_distance_m
                if visit is not None and visit.last_distance_m is not None
                else self.estimate_distance_m(det, w, h)
            )
            drops = visit.drop_count if visit is not None else 0

            dist_tag = f"{dist_m:.1f}m"
            drop_tag = f" | D:{drops}" if drops > 0 else ""

            if is_over_limit:
                box_color = (0, 0, 255)
                suffix = f" [REPEAT x{repeat_cnt}]" if is_repeat else ""
                label = f"ID:{det.track_id} | {dist_tag} | {dwell:.1f}s{drop_tag} [ALERT]{suffix}"
            elif is_repeat:
                box_color = (0, 140, 255)
                label = f"ID:{det.track_id} | {dist_tag} | {dwell:.1f}s{drop_tag} [REPEAT x{repeat_cnt}]"
            elif in_roi:
                box_color = (0, 215, 255)
                label = f"ID:{det.track_id} | {dist_tag} | {dwell:.1f}s{drop_tag}"
            else:
                box_color = (180, 180, 180)
                label = f"ID:{det.track_id} | {dist_tag} [FAR]"

            cv2.rectangle(canvas, (det.x1, det.y1), (det.x2, det.y2), box_color, 2)
            cx = int((det.x1 + det.x2) / 2)
            cy = int((det.y1 + det.y2) / 2)
            cv2.circle(canvas, (cx, cy), 4, box_color, -1)

            label_y = max(20, det.y1 - 8)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
            cv2.rectangle(
                canvas,
                (det.x1, max(0, label_y - th - 6)),
                (min(w, det.x1 + tw + 8), label_y + 4),
                box_color,
                -1,
            )
            cv2.putText(
                canvas,
                label,
                (det.x1 + 4, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )

        # Privacy HUD header
        privacy_tag = (
            "SILHOUETTE B/W RAM-ONLY"
            if self.config.silhouette_mode
            else f"{self.config.pixel_width}px RAM-ONLY"
        )
        hud_text = (
            f"{cam_tag} | TC: {format_timecode(timestamp_sec)} | PRIVACY: {privacy_tag}"
        )
        cv2.rectangle(canvas, (0, 0), (w, 30), (18, 22, 28), -1)
        cv2.putText(
            canvas,
            hud_text,
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )

        if baseline is not None and baseline.is_calibrating:
            pct = int(round(baseline.calibration_progress * 100))
            cv2.rectangle(canvas, (0, 32), (w, 66), (180, 110, 0), -1)
            cv2.putText(
                canvas,
                f"CALIBRATING ZERO SCENE: {pct}% (KEEP EMPTY)",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        elif self.is_currently_occluded:
            cv2.rectangle(canvas, (0, 32), (w, 66), (0, 0, 200), -1)
            cv2.putText(
                canvas,
                "ALERT: CAMERA OCCLUDED / LOW VISIBILITY",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return canvas
