"""HTTP node client for sending Edge telemetry or pixelated frames to the LAN Host."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
from typing import Any
import urllib.error
import urllib.request
from uuid import uuid4

import cv2
import numpy as np

from core.monitor import KoibMonitor, MonitorConfig
from core.vision_events import DIRECTIONAL_COUNT_VERSION


@dataclass
class LanNodeClient:
    """Connects a camera node device (Windows/macOS) to the central KOIB LAN Host."""

    host_url: str
    pin: str = "1234"
    node_id: str = "node-1"
    node_name: str = "УЗЕЛ-1"
    booth_label: str = "кабинка 2"
    timeout_sec: float = 2.0
    _sent_events_count: int = 0
    _sent_logs_count: int = 0
    _observation_session_id: str = field(default_factory=lambda: uuid4().hex, init=False)

    def _base_url(self) -> str:
        return self.host_url.strip().rstrip("/")

    def reset_cursors(self) -> None:
        """Reset incremental event/log sync cursors after a session reset."""
        self._sent_events_count = 0
        self._sent_logs_count = 0
        self._observation_session_id = uuid4().hex

    def _request_json(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> tuple[bool, dict[str, Any]]:
        url = f"{self._base_url()}{path}"
        headers = {"X-KOIB-PIN": str(self.pin or "").strip()}
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = resp.read().decode("utf-8")
                return True, json.loads(body) if body else {"ok": True}
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read().decode("utf-8")
                return False, json.loads(err_body)
            except Exception:
                return False, {"ok": False, "error": f"HTTP {exc.code}"}
        except Exception as exc:
            return False, {"ok": False, "error": str(exc)}

    def ping(self) -> tuple[bool, str]:
        """Verify connectivity and PIN against the Host /api/ping endpoint."""
        ok, data = self._request_json("GET", "/api/ping")
        if ok and data.get("ok"):
            return True, (
                f"Подключено к {data.get('host_name', 'Хост')} "
                f"(узлов в сети: {data.get('nodes_count', 0)})"
            )
        return False, str(data.get("error", "Нет ответа от Хоста"))

    @staticmethod
    def _encode_small_jpeg_b64(frame_bgr: np.ndarray, width: int = 160) -> str | None:
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        h, w = frame_bgr.shape[:2]
        target_w = max(64, min(w, int(width)))
        target_h = max(48, int(round(target_w * h / max(1, w))))
        small = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if not ok:
            return None
        return base64.b64encode(enc.tobytes()).decode("ascii")

    def send_telemetry(
        self,
        monitor: KoibMonitor,
        preview_bgr: np.ndarray | None = None,
    ) -> tuple[bool, list[str]]:
        """Send incremental Edge-processed anomalies, logs, and preview to Host."""
        new_events = monitor.events[self._sent_events_count :]
        new_logs = monitor.activity_log[self._sent_logs_count :]

        payload: dict[str, Any] = {
            "node_id": self.node_id,
            "node_name": self.node_name,
            "booth_label": monitor.config.booth_label or self.booth_label,
            "approaches": monitor.total_approaches,
            "measurement_version": DIRECTIONAL_COUNT_VERSION,
            "observation_session_id": self._observation_session_id,
            "observation_complete": monitor.observation_complete,
            "is_occluded": monitor.is_currently_occluded,
            "is_calibrated": monitor.calibrator.is_calibrated,
            "roi_diff_pct": (
                monitor.last_baseline_result.roi_diff_pct
                if monitor.last_baseline_result is not None
                else 0.0
            ),
            "events": [
                {
                    "timecode": ev.timecode,
                    "timestamp_sec": ev.timestamp_sec,
                    "anomaly_type": ev.anomaly_type,
                    "object_id": ev.object_id,
                    "duration_sec": ev.duration_sec,
                    "details": ev.details,
                    "camera_name": ev.camera_name,
                }
                for ev in new_events
            ],
            "activity_log": [
                {
                    "timestamp_sec": entry.timestamp_sec,
                    "time_label": entry.time_label,
                    "camera_name": entry.camera_name,
                    "message": entry.message,
                    "is_anomaly": entry.is_anomaly,
                }
                for entry in new_logs
            ],
        }
        if preview_bgr is not None:
            b64 = self._encode_small_jpeg_b64(preview_bgr, width=240)
            if b64 is not None:
                payload["preview_jpeg_b64"] = b64

        ok, resp = self._request_json("POST", "/api/node/telemetry", payload)
        if ok:
            self._sent_events_count += len(new_events)
            self._sent_logs_count += len(new_logs)
            return True, list(resp.get("commands", []))
        return False, []

    def send_pixelated_frame(
        self,
        anon_bgr: np.ndarray,
        timestamp_sec: float,
        mean_brightness: float,
        std_dev: float,
        config: MonitorConfig,
    ) -> tuple[bool, list[str], dict[str, Any]]:
        """Send an already-pixelated 160x120 JPEG frame to Host for Host-AI processing."""
        b64 = self._encode_small_jpeg_b64(anon_bgr, width=config.pixel_width)
        if b64 is None:
            return False, [], {"error": "Encode failed"}

        payload: dict[str, Any] = {
            "node_id": self.node_id,
            "node_name": self.node_name,
            "booth_label": config.booth_label or self.booth_label,
            "timestamp_sec": float(timestamp_sec),
            "mean_brightness": float(mean_brightness),
            "std_dev": float(std_dev),
            "roi_x_pct": float(config.roi_x_pct),
            "roi_y_pct": float(config.roi_y_pct),
            "roi_w_pct": float(config.roi_w_pct),
            "roi_h_pct": float(config.roi_h_pct),
            "dwell_threshold_sec": float(config.dwell_threshold_sec),
            "pixel_width": int(config.pixel_width),
            "silhouette_mode": bool(config.silhouette_mode),
            "auto_calibrate_on_start": bool(config.auto_calibrate_on_start),
            "use_wall_clock_for_log": bool(config.use_wall_clock_for_log),
            "show_diff_overlay": bool(config.show_diff_overlay),
            "ignore_lighting_changes": bool(config.ignore_lighting_changes),
            "stabilize_camera_shake": bool(config.stabilize_camera_shake),
            "camera_vfov_deg": float(config.camera_vfov_deg),
            "max_interaction_distance_m": float(config.max_interaction_distance_m),
            "near_side_bottom": bool(config.near_side_bottom),
            "frame_jpeg_b64": b64,
        }
        ok, resp = self._request_json("POST", "/api/node/frame", payload)
        if ok:
            return True, list(resp.get("commands", [])), resp
        return False, [], resp
