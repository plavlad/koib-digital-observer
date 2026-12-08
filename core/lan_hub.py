"""Built-in RAM-only LAN/USB cluster host server for multi-device KOIB monitoring."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from core.monitor import (
    ActivityLogEntry,
    AnomalyEvent,
    Detection,
    KoibMonitor,
    MonitorConfig,
    format_log_time,
    format_timecode,
)
from core.vision_events import DIRECTIONAL_COUNT_VERSION, NodeBoxTracks
from core.privacy import compute_frame_health


def get_local_ip() -> str:
    """Detect the machine's primary LAN IPv4 address without sending network traffic."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip:
            return ip
    except OSError:
        pass
    return "127.0.0.1"


@dataclass
class RemoteNodeState:
    """In-RAM state of a connected remote camera node (Edge or Host-AI)."""

    node_id: str
    node_name: str
    booth_label: str
    processing_mode: str = "edge"  # "edge" | "host_ai"
    last_seen_monotonic: float = 0.0
    approaches: int = 0
    legacy_approaches: int | None = None
    observation_complete: bool = False
    edge_session_id: str | None = None
    edge_discontinuous: bool = False
    waiting_edge_reset: bool = False
    missing_session_start: bool = False
    is_occluded: bool = False
    roi_diff_pct: float = 0.0
    is_calibrated: bool = False
    preview_rgb: np.ndarray | None = None
    events: list[AnomalyEvent] = field(default_factory=list)
    activity_log: list[ActivityLogEntry] = field(default_factory=list)
    monitor: KoibMonitor | None = None
    box_tracks: NodeBoxTracks = field(default_factory=NodeBoxTracks)
    host_frame_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    host_generation: int = 0
    host_calibrate_pending: bool = False
    pending_commands: list[str] = field(default_factory=list)
    _seen_event_keys: set[tuple[str, str, str, str]] = field(default_factory=set)
    _seen_log_keys: set[tuple[float, str]] = field(default_factory=set)


class LanHubServer:
    """Multi-threaded RAM-only HTTP hub uniting LAN/USB KOIB devices and cameras."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8765,
        pin: str = "1234",
        host_name: str = "ХОСТ-КОИБ",
        yolo_detector: Callable[[np.ndarray, float], list[Detection]] | None = None,
        associate_node_boxes: bool = False,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.pin = str(pin or "").strip()
        self.host_name = host_name
        self._associate_node_boxes = associate_node_boxes
        self._yolo_detector = yolo_detector

        self._lock = threading.Lock()
        self._yolo_lock = threading.Lock()
        self._nodes: dict[str, RemoteNodeState] = {}
        self._measurement_started = False
        self._cluster_events: list[AnomalyEvent] = []
        self._cluster_activity_log: list[ActivityLogEntry] = []
        self._sync_occlusion_event: AnomalyEvent | None = None
        self._sync_occlusion_start_ts: float | None = None

        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def set_yolo_detector(
        self, yolo_detector: Callable[[np.ndarray, float], list[Detection]] | None
    ) -> None:
        """Update the Host-side YOLO inference callback used for Host-AI remote nodes."""
        with self._lock:
            self._yolo_detector = yolo_detector

    def set_pin(self, pin: str) -> None:
        """Update the cluster PIN."""
        with self._lock:
            self.pin = str(pin or "").strip()

    @property
    def is_running(self) -> bool:
        """Return True while the LAN HTTP server thread is active."""
        return self._httpd is not None and self._thread is not None and self._thread.is_alive()

    @property
    def actual_port(self) -> int:
        """Return the bound TCP port (supports ephemeral port=0)."""
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.port

    @property
    def connect_url(self) -> str:
        """Return the LAN connection URL for remote devices."""
        return f"http://{get_local_ip()}:{self.actual_port}"

    def start(self) -> None:
        """Start the LAN Hub HTTP server on a background daemon thread."""
        if self.is_running:
            return

        hub = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                _ = (format, args)

            def _send_cors_headers(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, X-KOIB-PIN")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self._send_cors_headers()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _check_pin(self) -> bool:
                with hub._lock:
                    expected = hub.pin
                if not expected:
                    return True
                provided = str(self.headers.get("X-KOIB-PIN", "")).strip()
                if provided != expected:
                    self._send_json(403, {"ok": False, "error": "Invalid PIN"})
                    return False
                return True

            def _read_json(self) -> dict[str, Any] | None:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                if length <= 0 or length > 8 * 1024 * 1024:
                    self._send_json(400, {"ok": False, "error": "Invalid payload length"})
                    return None
                raw = self.rfile.read(length)
                try:
                    data = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send_json(400, {"ok": False, "error": "Malformed JSON"})
                    return None
                if not isinstance(data, dict):
                    self._send_json(400, {"ok": False, "error": "Expected JSON object"})
                    return None
                return data

            def do_OPTIONS(self) -> None:
                self.send_response(204)
                self._send_cors_headers()
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:
                if not self._check_pin():
                    return
                if self.path == "/api/ping":
                    with hub._lock:
                        count = len(hub._nodes)
                        name = hub.host_name
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "host_name": name,
                            "nodes_count": count,
                            "port": hub.actual_port,
                        },
                    )
                    return
                if self.path == "/api/cluster/state":
                    self._send_json(200, hub.export_cluster_state())
                    return
                self._send_json(404, {"ok": False, "error": "Not found"})

            def do_POST(self) -> None:
                if not self._check_pin():
                    return
                payload = self._read_json()
                if payload is None:
                    return
                if self.path == "/api/node/telemetry":
                    resp = hub._handle_edge_telemetry(payload)
                    self._send_json(200, resp)
                    return
                if self.path == "/api/node/frame":
                    resp = hub._handle_host_ai_frame(payload)
                    status = 200 if resp.get("ok") else 400
                    self._send_json(status, resp)
                    return
                self._send_json(404, {"ok": False, "error": "Not found"})

        ThreadingHTTPServer.allow_reuse_address = True
        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="koib-lan-hub",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the LAN Hub HTTP server cleanly."""
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    @staticmethod
    def _decode_b64_bgr(b64_str: str | None) -> np.ndarray | None:
        if not b64_str:
            return None
        try:
            raw = base64.b64decode(b64_str)
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            return img
        except Exception:
            return None

    def _get_or_create_node(
        self, node_id: str, node_name: str, booth_label: str, mode: str
    ) -> RemoteNodeState:
        node = self._nodes.get(node_id)
        if node is None:
            node = RemoteNodeState(
                node_id=node_id,
                node_name=node_name,
                booth_label=booth_label,
                processing_mode=mode,
                missing_session_start=self._measurement_started,
            )
            self._nodes[node_id] = node
        else:
            node.node_name = node_name
            node.booth_label = booth_label
            if node.processing_mode != mode:
                node.host_generation += 1
            node.processing_mode = mode
        node.last_seen_monotonic = time.monotonic()
        return node

    def _handle_edge_telemetry(self, payload: dict[str, Any]) -> dict[str, Any]:
        node_id = str(payload.get("node_id", "node-unknown"))[:64]
        node_name = str(payload.get("node_name", node_id))[:64]
        booth_label = str(payload.get("booth_label", node_name))[:64]

        preview_bgr = self._decode_b64_bgr(payload.get("preview_jpeg_b64"))
        preview_rgb = (
            cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
            if preview_bgr is not None
            else None
        )

        with self._lock:
            first_report = node_id not in self._nodes
            node = self._get_or_create_node(node_id, node_name, booth_label, "edge")
            received = max(0, int(payload.get("approaches", 0)))
            session_id = payload.get("observation_session_id")
            compatible = (payload.get("measurement_version") == DIRECTIONAL_COUNT_VERSION
                          and isinstance(session_id, str) and 0 < len(session_id) <= 64)
            if first_report and node.missing_session_start:
                # A newly joined Edge may bring counts from a different session.
                node.edge_session_id = session_id if compatible else None
                node.waiting_edge_reset = True
                node.pending_commands.append("reset")
                return {"ok": True, "commands": list(node.pending_commands)}
            if node.waiting_edge_reset:
                if not compatible or session_id == node.edge_session_id:
                    # Reissue reset after a lost response until a new epoch arrives.
                    return {"ok": True, "commands": list(node.pending_commands)}
                node.edge_discontinuous = False
                node.waiting_edge_reset = False
                node.pending_commands = [cmd for cmd in node.pending_commands if cmd != "reset"]
            elif (not compatible or (node.edge_session_id is not None
                  and (session_id != node.edge_session_id or received < node.approaches))):
                node.edge_discontinuous = True
            if compatible:
                node.edge_session_id = session_id
            node.approaches = received if compatible else 0
            node.legacy_approaches = None if compatible else received
            node.observation_complete = (compatible and not node.edge_discontinuous
                                         and not node.missing_session_start
                                         and payload.get("observation_complete") is True)
            node.is_occluded = bool(payload.get("is_occluded", False))
            node.roi_diff_pct = float(payload.get("roi_diff_pct", 0.0))
            node.is_calibrated = bool(payload.get("is_calibrated", False))
            if preview_rgb is not None:
                node.preview_rgb = preview_rgb

            for raw_ev in payload.get("events", []) or []:
                if not isinstance(raw_ev, dict):
                    continue
                ev = AnomalyEvent(
                    evidence_origin="edge_node",
                    timecode=str(raw_ev.get("timecode", "00:00:00")),
                    timestamp_sec=float(raw_ev.get("timestamp_sec", 0.0)),
                    anomaly_type=str(raw_ev.get("anomaly_type", "Аномалия")),
                    object_id=str(raw_ev.get("object_id", "УЗЕЛ")),
                    duration_sec=float(raw_ev.get("duration_sec", 0.0)),
                    details=str(raw_ev.get("details", "")),
                    camera_name=str(raw_ev.get("camera_name", node_name)),
                )
                key = (ev.timecode, ev.camera_name, ev.anomaly_type, ev.object_id)
                if key not in node._seen_event_keys:
                    node._seen_event_keys.add(key)
                    node.events.append(ev)

            for raw_log in payload.get("activity_log", []) or []:
                if not isinstance(raw_log, dict):
                    continue
                msg = str(raw_log.get("message", "")).strip()
                if not msg:
                    continue
                ts = float(raw_log.get("timestamp_sec", 0.0))
                l_key = (round(ts, 2), msg)
                if l_key not in node._seen_log_keys:
                    node._seen_log_keys.add(l_key)
                    node.activity_log.append(
                        ActivityLogEntry(
                            timestamp_sec=ts,
                            time_label=str(raw_log.get("time_label", "")),
                            camera_name=str(raw_log.get("camera_name", node_name)),
                            message=msg,
                            is_anomaly=bool(raw_log.get("is_anomaly", False)),
                        )
                    )

            commands = list(node.pending_commands)
            node.pending_commands.clear()

        return {"ok": True, "commands": commands}

    def _handle_host_ai_frame(self, payload: dict[str, Any]) -> dict[str, Any]:
        node_id = str(payload.get("node_id", "node-unknown"))[:64]
        node_name = str(payload.get("node_name", node_id))[:64]
        booth_label = str(payload.get("booth_label", node_name))[:64]

        frame_bgr = self._decode_b64_bgr(payload.get("frame_jpeg_b64"))
        if frame_bgr is None or frame_bgr.size == 0:
            return {"ok": False, "error": "Missing or invalid frame_jpeg_b64"}

        # Preserve perspective: 16:9 and portrait nodes must not be stretched
        # to 4:3 before box tracking and distance estimation. Bound the long edge.
        h, w = frame_bgr.shape[:2]
        if w < 320 and max(h, w) < 640:
            scale = min(640 / max(h, w), 4.0)
            size = max(1, round(w * scale)), max(1, round(h * scale))
            work_bgr = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_NEAREST)
        else:
            work_bgr = frame_bgr

        ts_sec = float(payload.get("timestamp_sec", time.monotonic()))
        if "mean_brightness" in payload and "std_dev" in payload:
            mean_b = float(payload["mean_brightness"])
            std_d = float(payload["std_dev"])
        else:
            mean_b, std_d = compute_frame_health(work_bgr)

        with self._lock:
            node = self._get_or_create_node(node_id, node_name, booth_label, "host_ai")
            generation = node.host_generation
        # Normally a node sends sequentially. If two requests overlap, protect
        # its mutable calibrator and tracker; never block reset on slow inference.
        with node.host_frame_lock:
            return self._process_host_frame(node, generation, payload, work_bgr, ts_sec, mean_b, std_d)

    @staticmethod
    def _dropped_host_frame(node: RemoteNodeState) -> dict[str, Any]:
        # A discarded frame must not consume commands belonging to a fresh session.
        return {"ok": True, "frame_discarded": True, "approaches": node.approaches,
                "anomalies_count": len(node.events), "commands": []}

    def _process_host_frame(
        self, node: RemoteNodeState, generation: int, payload: dict[str, Any],
        work_bgr: np.ndarray, ts_sec: float, mean_b: float, std_d: float,
    ) -> dict[str, Any]:
        with self._lock:
            if generation != node.host_generation:
                return self._dropped_host_frame(node)
            node_name, booth_label = node.node_name, node.booth_label
            if node.monitor is None:
                cfg = MonitorConfig(
                    roi_x_pct=float(payload.get("roi_x_pct", 0.0)),
                    roi_y_pct=float(payload.get("roi_y_pct", 0.0)),
                    roi_w_pct=float(payload.get("roi_w_pct", 100.0)),
                    roi_h_pct=float(payload.get("roi_h_pct", 100.0)),
                    dwell_threshold_sec=float(payload.get("dwell_threshold_sec", 15.0)),
                    auto_calibrate_on_start=bool(payload.get("auto_calibrate_on_start", True)),
                    pixel_width=int(payload.get("pixel_width", 160)),
                    silhouette_mode=bool(payload.get("silhouette_mode", False)),
                    camera_name=node_name,
                    booth_label=booth_label,
                    use_wall_clock_for_log=bool(payload.get("use_wall_clock_for_log", True)),
                    show_diff_overlay=bool(payload.get("show_diff_overlay", False)),
                    ignore_lighting_changes=bool(payload.get("ignore_lighting_changes", True)),
                    stabilize_camera_shake=bool(payload.get("stabilize_camera_shake", True)),
                    camera_vfov_deg=float(payload.get("camera_vfov_deg", 55.0)),
                    max_interaction_distance_m=float(payload.get("max_interaction_distance_m", 8.0)),
                    near_side_bottom=bool(payload.get("near_side_bottom", True)),
                )
                node.monitor = KoibMonitor(config=cfg)
                if cfg.auto_calibrate_on_start or node.host_calibrate_pending:
                    node.monitor.start_calibration()
                node.host_calibrate_pending = False
            else:
                node.monitor.config.roi_x_pct = float(
                    payload.get("roi_x_pct", node.monitor.config.roi_x_pct)
                )
                node.monitor.config.roi_y_pct = float(
                    payload.get("roi_y_pct", node.monitor.config.roi_y_pct)
                )
                node.monitor.config.roi_w_pct = float(
                    payload.get("roi_w_pct", node.monitor.config.roi_w_pct)
                )
                node.monitor.config.roi_h_pct = float(
                    payload.get("roi_h_pct", node.monitor.config.roi_h_pct)
                )
                node.monitor.config.dwell_threshold_sec = float(
                    payload.get("dwell_threshold_sec", node.monitor.config.dwell_threshold_sec)
                )
                node.monitor.config.near_side_bottom = bool(payload.get("near_side_bottom", node.monitor.config.near_side_bottom))
                node.monitor.config.camera_name = node_name
                node.monitor.config.booth_label = booth_label
                node.monitor.sync_calibrator_config()

            monitor = node.monitor
            yolo_cb = self._yolo_detector
            conf_thresh = float(payload.get("conf_threshold", 0.35))

            # Shared with the calibrate/reset controls; YOLO remains outside the lock.
            baseline_res = monitor.evaluate_baseline(work_bgr, ts_sec)

        detections: list[Detection] = []
        detector_ok = yolo_cb is not None
        if detector_ok and not baseline_res.is_calibrating:
            try:
                with self._yolo_lock:
                    detections = yolo_cb(work_bgr, conf_thresh)
            except Exception:
                detector_ok = False
                detections = []

        with self._lock:
            if generation != node.host_generation:
                return self._dropped_host_frame(node)
            h, w = work_bgr.shape[:2]
            if self._associate_node_boxes:
                detections = node.box_tracks.update(ts_sec, detections)
            active_dwells = monitor.update(
                timestamp_sec=ts_sec,
                frame_w=w,
                frame_h=h,
                detections=detections,
                mean_brightness=mean_b,
                std_dev=std_d,
                baseline_result=baseline_res,
                anon_frame_bgr=work_bgr,
                person_detector_available=detector_ok,
            )
            annotated_bgr = monitor.draw_overlay(
                work_bgr,
                detections=detections,
                active_dwells=active_dwells,
                timestamp_sec=ts_sec,
            )
            node.preview_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            node.approaches = monitor.total_approaches
            node.legacy_approaches = None
            node.observation_complete = monitor.observation_complete and not node.missing_session_start
            node.is_occluded = monitor.is_currently_occluded
            node.is_calibrated = monitor.calibrator.is_calibrated
            node.roi_diff_pct = baseline_res.roi_diff_pct
            node.events = list(monitor.events)
            node.activity_log = list(monitor.activity_log)

            commands = list(node.pending_commands)
            node.pending_commands.clear()
            anomalies_cnt = len(node.events)
            approaches_cnt = node.approaches

        return {
            "ok": True,
            "approaches": approaches_cnt,
            "anomalies_count": anomalies_cnt,
            "commands": commands,
        }

    def queue_command_all(self, command: str) -> None:
        """Broadcast a control command ('calibrate_zero' or 'reset') to all nodes."""
        with self._lock:
            if command == "reset":
                self._measurement_started = True
                self._cluster_events.clear()
                self._cluster_activity_log.clear()
                self._sync_occlusion_event = None
                self._sync_occlusion_start_ts = None

            for node in self._nodes.values():
                if command == "reset":
                    node.missing_session_start = False
                    node.is_calibrated = node.is_occluded = False
                    node.roi_diff_pct = 0.0
                if node.processing_mode == "host_ai":
                    if command not in {"calibrate_zero", "reset"}:
                        continue
                    node.host_generation += 1
                    node.box_tracks = NodeBoxTracks()
                    node.observation_complete = False
                    node.is_calibrated = node.is_occluded = False
                    node.roi_diff_pct = 0.0
                    node.preview_rgb = None
                    node.host_calibrate_pending = command == "calibrate_zero" and node.monitor is None
                    if command == "calibrate_zero" and node.monitor is not None:
                        node.monitor.start_calibration()
                    elif command == "reset":
                        if node.monitor is not None:
                            cfg = node.monitor.config
                            node.monitor = KoibMonitor(config=cfg)
                            if cfg.auto_calibrate_on_start:
                                node.monitor.start_calibration()
                        node.approaches = 0
                        node.events.clear()
                        node.activity_log.clear()
                else:
                    if command == "reset":
                        node.approaches = 0
                        node.legacy_approaches = None
                        node.observation_complete = False
                        node.waiting_edge_reset = True
                        node.events.clear()
                        node.activity_log.clear()
                        node._seen_event_keys.clear()
                        node._seen_log_keys.clear()
                        node.preview_rgb = None
                    if command not in node.pending_commands:
                        node.pending_commands.append(command)

    def check_cluster_anomalies(
        self,
        local_occluded: bool,
        timestamp_sec: float,
        use_wall_clock: bool = False,
        timeout_sec: float = 15.0,
    ) -> list[AnomalyEvent]:
        """Detect synchronous occlusion across >= 2 active cluster cameras/nodes."""
        now_mono = time.monotonic()
        with self._lock:
            occluded_names: list[str] = []
            if local_occluded:
                occluded_names.append(self.host_name)
            for node in self._nodes.values():
                if (now_mono - node.last_seen_monotonic) <= timeout_sec and node.is_occluded:
                    occluded_names.append(node.node_name)

            if len(occluded_names) >= 2:
                if self._sync_occlusion_start_ts is None:
                    self._sync_occlusion_start_ts = timestamp_sec
                dur = max(0.0, timestamp_sec - self._sync_occlusion_start_ts)
                details = f"Ненадёжное изображение на узлах: {', '.join(occluded_names)}"
                if self._sync_occlusion_event is None:
                    ev = AnomalyEvent(
                        evidence_origin="cluster_comparison",
                        timecode=format_timecode(self._sync_occlusion_start_ts),
                        timestamp_sec=self._sync_occlusion_start_ts,
                        anomaly_type="Ненадёжное изображение нескольких узлов сети",
                        object_id="КЛАСТЕР",
                        duration_sec=round(dur, 1),
                        details=details,
                        camera_name="СЕТЬ КОИБ",
                    )
                    self._cluster_events.append(ev)
                    self._sync_occlusion_event = ev
                    t_lbl = format_log_time(timestamp_sec, use_wall_clock=use_wall_clock)
                    self._cluster_activity_log.append(
                        ActivityLogEntry(
                            timestamp_sec=timestamp_sec,
                            time_label=t_lbl,
                            camera_name="СЕТЬ КОИБ",
                            message=f"АНОМАЛИЯ — {t_lbl} сеть устройств: {ev.anomaly_type} ({details})",
                            is_anomaly=True,
                        )
                    )
                else:
                    self._sync_occlusion_event.duration_sec = round(dur, 1)
                    self._sync_occlusion_event.details = details
            else:
                self._sync_occlusion_start_ts = None
                self._sync_occlusion_event = None

            return list(self._cluster_events)

    def get_nodes_snapshot(self, timeout_sec: float = 15.0) -> list[dict[str, Any]]:
        """Return a thread-safe snapshot of all connected/known remote nodes."""
        now_mono = time.monotonic()
        out: list[dict[str, Any]] = []
        with self._lock:
            for node in self._nodes.values():
                online = (now_mono - node.last_seen_monotonic) <= timeout_sec
                out.append(
                    {
                        "node_id": node.node_id,
                        "node_name": node.node_name,
                        "booth_label": node.booth_label,
                        "processing_mode": node.processing_mode,
                        "online": online,
                        "approaches": node.approaches,
                        "legacy_approaches": node.legacy_approaches,
                        "observation_complete": node.observation_complete,
                        "is_occluded": node.is_occluded,
                        "is_calibrated": node.is_calibrated,
                        "roi_diff_pct": node.roi_diff_pct,
                        "anomalies_count": len(node.events),
                        "preview_rgb": node.preview_rgb,
                    }
                )
        return out

    def total_remote_approaches(self) -> int:
        """Sum approaches across all registered remote nodes."""
        with self._lock:
            return sum(node.approaches for node in self._nodes.values())

    def remote_observation_complete(self, timeout_sec: float = 15.0) -> bool:
        """Only compare protocol totals while every known node is current and compatible."""
        now = time.monotonic()
        with self._lock:
            return all(node.observation_complete and now - node.last_seen_monotonic <= timeout_sec
                       for node in self._nodes.values())

    def merged_remote_events(self) -> list[AnomalyEvent]:
        """Collect all remote and cluster-level anomaly events sorted by timestamp."""
        with self._lock:
            all_ev = list(self._cluster_events)
            for node in self._nodes.values():
                # Preserve Edge provenance even if a node subsequently changes modes.
                all_ev.extend(replace(ev, evidence_origin="host_inference")
                              if ev.evidence_origin == "local_camera" else ev for ev in node.events)
        return sorted(all_ev, key=lambda e: e.timestamp_sec)

    def merged_remote_activity_log(self) -> list[ActivityLogEntry]:
        """Collect all remote and cluster-level activity log entries chronologically."""
        with self._lock:
            all_logs = list(self._cluster_activity_log)
            for node in self._nodes.values():
                all_logs.extend(node.activity_log)
        return sorted(all_logs, key=lambda e: e.timestamp_sec)

    def export_cluster_state(self) -> dict[str, Any]:
        """Serialize sanitized cluster telemetry for GET /api/cluster/state."""
        nodes = self.get_nodes_snapshot()
        safe_nodes = [
            {k: v for k, v in item.items() if k != "preview_rgb"} for item in nodes
        ]
        events = self.merged_remote_events()
        logs = self.merged_remote_activity_log()
        return {
            "ok": True,
            "host_name": self.host_name,
            "nodes": safe_nodes,
            "total_remote_approaches": sum(n["approaches"] for n in safe_nodes),
            "observation_complete": all(n["online"] and n["observation_complete"] for n in safe_nodes),
            "events": [
                {
                    "timecode": ev.timecode,
                    "camera_name": ev.camera_name,
                    "anomaly_type": ev.anomaly_type,
                    "object_id": ev.object_id,
                    "duration_sec": ev.duration_sec,
                    "details": ev.details,
                }
                for ev in events
            ],
            "activity_log": [
                {
                    "time_label": entry.time_label,
                    "camera_name": entry.camera_name,
                    "message": entry.message,
                    "is_anomaly": entry.is_anomaly,
                }
                for entry in logs
            ],
        }
