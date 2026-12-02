"""Domain logic for KOIB zone tracking, anomaly detection, activity log, and overlays."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

from core.appearance import (
    AppearanceConfig,
    EphemeralSilhouetteMemory,
    extract_silhouette_signature,
)
from core.baseline import BaselineCalibrator, BaselineConfig, BaselineDiffResult


@dataclass
class MonitorConfig:
    """Configurable ROI, anomaly thresholds, baseline calibration, and privacy parameters."""

    roi_x_pct: float = 25.0
    roi_y_pct: float = 20.0
    roi_w_pct: float = 50.0
    roi_h_pct: float = 65.0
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
    use_wall_clock_for_log: bool = False
    enable_appearance_check: bool = True
    appearance_ttl_min: int = 10
    appearance_repeat_threshold: int = 3
    appearance_similarity_threshold: float = 0.78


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
) -> ReconciliationResult:
    """Compare observed unique approaches with expected voters from KOIB protocol."""
    safe_ballots_per_voter = max(1, int(ballots_per_voter))
    safe_protocol_ballots = max(0, int(protocol_ballots))
    safe_observed = max(0, int(observed_approaches))

    expected_voters = safe_protocol_ballots / safe_ballots_per_voter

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
        status_label = f"Критическое расхождение ({discrepancy_pct:.1f}%)"
    elif discrepancy_pct > 5.0:
        level = "warning"
        status_label = f"Предупреждение ({discrepancy_pct:.1f}%)"
    else:
        level = "ok"
        status_label = f"Норма ({discrepancy_pct:.1f}%)"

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
    """Stateful KOIB ROI dwell tracker, baseline calibrator, activity logger, and HUD renderer."""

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
    _visits: dict[int, _ActiveVisit] = field(default_factory=dict)
    _baseline_episode: _BaselineEpisode | None = None
    _occlusion_start_ts: float | None = None
    _active_occlusion_event: AnomalyEvent | None = None
    is_currently_occluded: bool = False
    last_timestamp_sec: float = 0.0
    _booth_occupied: bool = False
    _booth_enter_ts: float | None = None
    _booth_last_seen_ts: float | None = None
    _booth_had_anomaly: bool = False
    _was_calibrated_logged: bool = False

    def __post_init__(self) -> None:
        self.sync_calibrator_config()

    @property
    def total_approaches(self) -> int:
        """Total unique approaches combining YOLO tracks and unmatched baseline occupancy."""
        return len(self.unique_roi_ids) + self.untracked_baseline_approaches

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
        )
        self.appearance_memory.config = AppearanceConfig(
            enabled=self.config.enable_appearance_check,
            ttl_sec=float(max(1, int(self.config.appearance_ttl_min))) * 60.0,
            repeat_threshold=max(2, int(self.config.appearance_repeat_threshold)),
            similarity_threshold=float(self.config.appearance_similarity_threshold),
            min_visit_gap_sec=self.appearance_memory.config.min_visit_gap_sec,
        )

    def start_calibration(self) -> None:
        """Initiate empty-scene ('zero') calibration and reset active baseline episode."""
        self.sync_calibrator_config()
        self.calibrator.start_calibration()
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
                        anomaly_type="Подозрение на вброс / затянувшийся подход",
                        object_id="ФОН-ЗОНА",
                        duration_sec=round(dwell, 1),
                        details=details,
                        camera_name=self.config.camera_name,
                    )
                    self.events.append(event)
                    self._baseline_episode.active_event = event
                    self._booth_had_anomaly = True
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
    ) -> dict[int, float]:
        """Update dwell timers, repeat-silhouette checks, activity log, and anomalies."""
        self.last_timestamp_sec = max(self.last_timestamp_sec, float(timestamp_sec))
        self.sync_calibrator_config()
        self.appearance_memory.purge_expired(timestamp_sec)
        if baseline_result is not None:
            self.last_baseline_result = baseline_result

        # Do not count people or anomalies while calibrating the empty scene
        if baseline_result is not None and baseline_result.is_calibrating:
            self._visits.clear()
            self.current_baseline_dwell_sec = 0.0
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

        occluded_now = (
            mean_brightness < self.config.brightness_threshold
            or std_dev < self.config.std_threshold
        )

        roi = self.get_roi_rect(frame_w, frame_h)
        active_dwells: dict[int, float] = {}

        for det in detections:
            if not self._is_center_in_roi(det, roi):
                continue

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
                )
                self._visits[det.track_id] = visit
            else:
                visit.last_seen_ts = timestamp_sec
                visit.current_dwell_sec = max(0.0, timestamp_sec - visit.visit_start_ts)

            active_dwells[det.track_id] = visit.current_dwell_sec

            if (
                not visit.appearance_registered
                and self.config.enable_appearance_check
                and not self.config.silhouette_mode
                and anon_frame_bgr is not None
            ):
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
                            f"{self.config.appearance_ttl_min} мин (без биометрии){achrom_note}"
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
                        self._booth_had_anomaly = True
                        t_lbl = self._log_time(timestamp_sec)
                        self._append_log(
                            timestamp_sec,
                            f"АНОМАЛИЯ — {t_lbl} {self.config.booth_label}: "
                            f"Повторный схожий силуэт ({match.visit_count}-й подход, "
                            f"сходство {match.similarity * 100:.0f}%)",
                            is_anomaly=True,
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
                        anomaly_type="Подозрение на вброс / затянувшийся подход",
                        object_id=f"ID-{det.track_id}",
                        duration_sec=round(visit.current_dwell_sec, 1),
                        details=details,
                        camera_name=self.config.camera_name,
                    )
                    self.events.append(event)
                    visit.active_event = event
                    self._booth_had_anomaly = True
                    t_lbl = self._log_time(timestamp_sec)
                    self._append_log(
                        timestamp_sec,
                        f"АНОМАЛИЯ — {t_lbl} {self.config.booth_label}: {event.anomaly_type} ({event.object_id})",
                        is_anomaly=True,
                    )
                else:
                    visit.active_event.duration_sec = round(visit.current_dwell_sec, 1)

        stale_ids = [
            tid
            for tid, visit in self._visits.items()
            if (timestamp_sec - visit.last_seen_ts) > self.config.flicker_grace_sec
        ]
        for tid in stale_ids:
            del self._visits[tid]

        # Avoid fake 'человек зашёл' when camera lens is covered (occluded_now)
        if occluded_now:
            baseline_occupied_now = False
            self.current_baseline_dwell_sec = 0.0
        else:
            baseline_occupied_now = self._update_baseline_occupancy(
                timestamp_sec=timestamp_sec,
                baseline_result=baseline_result,
                has_yolo_in_roi=len(active_dwells) > 0,
            )

        # Chronological booth enter/exit log
        occupied_now = bool(active_dwells) or baseline_occupied_now
        if occupied_now:
            self._booth_last_seen_ts = timestamp_sec
            if not self._booth_occupied:
                self._booth_occupied = True
                self._booth_enter_ts = timestamp_sec
                self._booth_had_anomaly = any(
                    d >= self.config.dwell_threshold_sec for d in active_dwells.values()
                ) or any(v.repeat_alert for v in self._visits.values())
                t_lbl = self._log_time(timestamp_sec)
                self._append_log(
                    timestamp_sec,
                    f"{t_lbl} {self.config.booth_label} человек зашёл",
                    is_anomaly=False,
                )
        elif self._booth_occupied and self._booth_last_seen_ts is not None:
            if (timestamp_sec - self._booth_last_seen_ts) > self.config.flicker_grace_sec:
                enter_ts = (
                    self._booth_enter_ts
                    if self._booth_enter_ts is not None
                    else self._booth_last_seen_ts
                )
                dwell = max(0.0, self._booth_last_seen_ts - enter_ts)
                t_lbl = self._log_time(timestamp_sec)
                self._append_log(
                    timestamp_sec,
                    f"{t_lbl} {self.config.booth_label} человек вышел (в зоне {dwell:.1f} с)",
                    is_anomaly=False,
                )
                if self._booth_had_anomaly:
                    self._append_log(
                        timestamp_sec,
                        "АНОМАЛИЯ",
                        is_anomaly=True,
                    )
                self._booth_occupied = False
                self._booth_enter_ts = None
                self._booth_last_seen_ts = None
                self._booth_had_anomaly = False

        # Anomaly 2: Camera view occlusion (brightness drop or flat image variance)
        if occluded_now:
            if self._occlusion_start_ts is None:
                self._occlusion_start_ts = timestamp_sec
            occ_duration = max(0.0, timestamp_sec - self._occlusion_start_ts)
            if occ_duration >= self.config.occlusion_duration_sec:
                self.is_currently_occluded = True
                details = (
                    f"Яркость={mean_brightness:.1f} (<{self.config.brightness_threshold:.0f}), "
                    f"СКО={std_dev:.1f} (<{self.config.std_threshold:.0f})"
                )
                if self._active_occlusion_event is None:
                    event = AnomalyEvent(
                        timecode=format_timecode(self._occlusion_start_ts),
                        timestamp_sec=self._occlusion_start_ts,
                        anomaly_type="Перекрытие обзора камеры",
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
        """Render semi-transparent KOIB ROI, baseline diff mask, bounding boxes, IDs, and HUD."""
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        rx1, ry1, rx2, ry2 = self.get_roi_rect(w, h)
        baseline = self.last_baseline_result

        # Optional divergence highlight mask against stabilized empty baseline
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
        alert_active = has_dwell_alert or self.is_currently_occluded
        if alert_active:
            roi_color = (0, 0, 255)
        elif baseline is not None and baseline.is_occupied:
            roi_color = (0, 200, 255)
        else:
            roi_color = (46, 204, 113)

        # Semi-transparent ROI fill
        overlay = canvas.copy()
        cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), roi_color, -1)
        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), roi_color, 2)

        cam_tag = _camera_hud_tag(self.config.camera_name)
        roi_label = f"ROI: {cam_tag}"
        if baseline is not None and baseline.is_calibrated:
            occ_state = "OBJECT" if baseline.is_occupied else "EMPTY"
            roi_label += f" | DIFF:{baseline.roi_diff_pct:.1f}% [{occ_state}]"

        cv2.putText(
            canvas,
            roi_label,
            (rx1 + 8, max(52, ry1 + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            roi_color,
            2,
            cv2.LINE_AA,
        )

        # Person detections + dwell timer + repeat-silhouette badge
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

            if is_over_limit:
                box_color = (0, 0, 255)
                suffix = f" [REPEAT x{repeat_cnt}]" if is_repeat else ""
                label = f"ID:{det.track_id} | {dwell:.1f}s [ALERT]{suffix}"
            elif is_repeat:
                box_color = (0, 140, 255)
                label = f"ID:{det.track_id} | {dwell:.1f}s [REPEAT x{repeat_cnt}]"
            elif in_roi:
                box_color = (0, 215, 255)
                label = f"ID:{det.track_id} | {dwell:.1f}s"
            else:
                box_color = (180, 180, 180)
                label = f"ID:{det.track_id}"

            cv2.rectangle(canvas, (det.x1, det.y1), (det.x2, det.y2), box_color, 2)
            cx = int((det.x1 + det.x2) / 2)
            cy = int((det.y1 + det.y2) / 2)
            cv2.circle(canvas, (cx, cy), 4, box_color, -1)

            label_y = max(20, det.y1 - 8)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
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
                0.55,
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
