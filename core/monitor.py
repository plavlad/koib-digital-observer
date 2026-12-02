"""Domain logic for KOIB zone tracking, anomaly detection, reconciliation, and overlays."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class MonitorConfig:
    """Configurable ROI, anomaly thresholds, and privacy parameters."""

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


def format_timecode(seconds: float) -> str:
    """Format non-negative seconds as HH:MM:SS."""
    total = max(0, int(round(seconds)))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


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


@dataclass
class KoibMonitor:
    """Stateful KOIB ROI dwell tracker, occlusion detector, and HUD renderer."""

    config: MonitorConfig = field(default_factory=MonitorConfig)
    unique_roi_ids: set[int] = field(default_factory=set)
    events: list[AnomalyEvent] = field(default_factory=list)
    _visits: dict[int, _ActiveVisit] = field(default_factory=dict)
    _occlusion_start_ts: float | None = None
    _active_occlusion_event: AnomalyEvent | None = None
    is_currently_occluded: bool = False
    last_timestamp_sec: float = 0.0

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

    def update(
        self,
        timestamp_sec: float,
        frame_w: int,
        frame_h: int,
        detections: list[Detection],
        mean_brightness: float,
        std_dev: float,
    ) -> dict[int, float]:
        """Update dwell timers, Anomaly 1 (prolonged dwell), and Anomaly 2 (occlusion)."""
        self.last_timestamp_sec = max(self.last_timestamp_sec, float(timestamp_sec))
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

            if visit.current_dwell_sec >= self.config.dwell_threshold_sec:
                if visit.active_event is None:
                    event = AnomalyEvent(
                        timecode=format_timecode(visit.visit_start_ts),
                        timestamp_sec=visit.visit_start_ts,
                        anomaly_type="Подозрение на вброс / затянувшийся подход",
                        object_id=f"ID-{det.track_id}",
                        duration_sec=round(visit.current_dwell_sec, 1),
                        details=(
                            f"Пребывание в зоне КОИБ превысило порог "
                            f"{self.config.dwell_threshold_sec:.0f} с"
                        ),
                    )
                    self.events.append(event)
                    visit.active_event = event
                else:
                    visit.active_event.duration_sec = round(visit.current_dwell_sec, 1)

        # Clean up stale visits that left the ROI past the flicker grace period
        stale_ids = [
            tid
            for tid, visit in self._visits.items()
            if (timestamp_sec - visit.last_seen_ts) > self.config.flicker_grace_sec
        ]
        for tid in stale_ids:
            del self._visits[tid]

        # Anomaly 2: Camera view occlusion (brightness drop or flat image variance)
        occluded_now = (
            mean_brightness < self.config.brightness_threshold
            or std_dev < self.config.std_threshold
        )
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
                    )
                    self.events.append(event)
                    self._active_occlusion_event = event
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
        """Render semi-transparent KOIB ROI, bounding boxes, IDs, dwell timers, and alerts."""
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        rx1, ry1, rx2, ry2 = self.get_roi_rect(w, h)

        has_dwell_alert = any(
            dwell >= self.config.dwell_threshold_sec for dwell in active_dwells.values()
        )
        alert_active = has_dwell_alert or self.is_currently_occluded
        roi_color = (0, 0, 255) if alert_active else (46, 204, 113)

        # Semi-transparent ROI fill
        overlay = canvas.copy()
        cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), roi_color, -1)
        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), roi_color, 2)

        cv2.putText(
            canvas,
            "ROI: KOIB",
            (rx1 + 8, max(22, ry1 + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            roi_color,
            2,
            cv2.LINE_AA,
        )

        # Person detections + dwell timer
        for det in detections:
            in_roi = det.track_id in active_dwells
            dwell = active_dwells.get(det.track_id, 0.0)
            is_over_limit = in_roi and dwell >= self.config.dwell_threshold_sec

            if is_over_limit:
                box_color = (0, 0, 255)
                label = f"ID:{det.track_id} | {dwell:.1f}s [ALERT]"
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
        hud_text = f"TC: {format_timecode(timestamp_sec)} | PRIVACY: {privacy_tag}"
        cv2.rectangle(canvas, (0, 0), (w, 30), (18, 22, 28), -1)
        cv2.putText(
            canvas,
            hud_text,
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )

        if self.is_currently_occluded:
            cv2.rectangle(canvas, (0, 32), (w, 66), (0, 0, 200), -1)
            cv2.putText(
                canvas,
                "ALERT: CAMERA OCCLUDED / LOW VISIBILITY",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return canvas
