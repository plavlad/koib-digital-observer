"""«Цифровой наблюдатель КОИБ» — веб-приложение ИИ-мониторинга с Privacy by Design."""

from __future__ import annotations

import os
from pathlib import Path
from contextlib import ExitStack
import socket
import time

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

from core.lan_client import LanNodeClient
from core.lan_hub import LanHubServer
from core.monitor import (
    Detection,
    KoibMonitor,
    MonitorConfig,
    ReconciliationResult,
    calculate_reconciliation,
    format_timecode,
)
from core.multi_camera import DualKoibConfig, DualKoibCoordinator, DualKoibSummary
from core.privacy import anonymize_frame, compute_frame_health
from core.report import (
    build_full_events,
    events_to_dataframe,
    format_activity_log_text,
    generate_csv_report,
    generate_txt_report,
)
from core.video_source import InMemoryVideoSource, WebcamSource, PairedFileReplay, VideoInputError

st.set_page_config(
    page_title="Цифровой наблюдатель КОИБ",
    page_icon=":material/shield:",
    layout="wide",
)


def load_yolo_model(slot: str = "cam1") -> YOLO | None:
    """Track independently for each stream AND each Streamlit session."""
    key = f"_yolo_model_{slot}"
    if key not in st.session_state:
        try:
            # A monitoring session must not unexpectedly download weights or send
            # any camera data off-device. The bundled launcher supplies this path.
            candidate = Path(os.environ.get("KOIB_MODEL_PATH", str(Path(__file__).with_name("yolov8n.pt")))).expanduser()
            if not candidate.is_file():
                return None
            st.session_state[key] = YOLO(str(candidate))
        except (OSError, ValueError, RuntimeError):
            return None
    return st.session_state[key]


def reset_tracker_state(model: YOLO | None) -> None:
    """Clear Ultralytics persist=True tracker predictor so IDs restart cleanly."""
    if model is not None:
        if hasattr(model, "predictor"):
            model.predictor = None
        model._koib_retry_after = 0.0


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "monitor1" not in st.session_state:
        st.session_state["monitor1"] = KoibMonitor(
            config=MonitorConfig(camera_name="КОИБ-1")
        )
    if "monitor2" not in st.session_state:
        st.session_state["monitor2"] = KoibMonitor(
            config=MonitorConfig(camera_name="КОИБ-2")
        )
    if "coordinator" not in st.session_state:
        st.session_state["coordinator"] = DualKoibCoordinator()
    if "running" not in st.session_state:
        st.session_state["running"] = False
    if "last_frame_rgb_1" not in st.session_state:
        st.session_state["last_frame_rgb_1"] = None
    if "last_frame_rgb_2" not in st.session_state:
        st.session_state["last_frame_rgb_2"] = None
    if "source_label" not in st.session_state:
        st.session_state["source_label"] = "Веб-камера (индекс 0)"
    if "camera_error" not in st.session_state:
        st.session_state["camera_error"] = None
    if "lan_hub" not in st.session_state:
        st.session_state["lan_hub"] = None
    if "lan_client" not in st.session_state:
        st.session_state["lan_client"] = None
    if "node_ping_status" not in st.session_state:
        st.session_state["node_ping_status"] = None
    if "node_last_sync_msg" not in st.session_state:
        st.session_state["node_last_sync_msg"] = None


def extract_detections(results: list) -> list[Detection]:
    """Safely extract tracked person detections from Ultralytics Results."""
    detections: list[Detection] = []
    if not results:
        return detections

    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0 or boxes.id is None:
        return detections

    xyxy_list = boxes.xyxy.cpu().tolist()
    track_ids = boxes.id.int().cpu().tolist()
    confs = (
        boxes.conf.cpu().tolist()
        if boxes.conf is not None
        else [1.0] * len(track_ids)
    )

    for (x1, y1, x2, y2), tid, conf in zip(xyxy_list, track_ids, confs):
        detections.append(
            Detection(
                track_id=int(tid),
                x1=int(round(x1)),
                y1=int(round(y1)),
                x2=int(round(x2)),
                y2=int(round(y2)),
                conf=float(conf),
            )
        )
    return detections


def _baseline_status_text(monitor: KoibMonitor) -> str:
    res = monitor.last_baseline_result
    if res is None:
        if monitor.calibrator.is_calibrating:
            return "Калибровка..."
        return "Не калибровано" if not monitor.calibrator.is_calibrated else "Откалибровано"
    if res.is_calibrating:
        return f"Калибровка {int(round(res.calibration_progress * 100))}%"
    if res.is_calibrated:
        state = "объект" if res.is_occupied else "пусто"
        return f"Δ {res.roi_diff_pct:.1f}% ({state})"
    return "Ожидает калибровки"


def _process_single_frame(
    raw_frame: np.ndarray,
    ts_sec: float,
    monitor: KoibMonitor,
    model: YOLO | None,
    conf_threshold: float,
    precomputed_detections: list[Detection] | None = None,
    precomputed_anon: np.ndarray | None = None,
    precomputed_health: tuple[float, float] | None = None,
    precomputed_detector_ok: bool = True,
    other_roi_active: bool = False,
) -> tuple[np.ndarray, dict[int, float], list[Detection]]:
    """Run health check, zero-baseline comparison, RAM anonymization, and YOLO tracking."""
    mean_brightness, std_dev = (
        precomputed_health
        if precomputed_health is not None
        else compute_frame_health(raw_frame)
    )
    baseline_res = monitor.evaluate_baseline(raw_frame, ts_sec)

    anon_frame = (
        precomputed_anon
        if precomputed_anon is not None
        else anonymize_frame(
            raw_frame,
            pixel_width=monitor.config.pixel_width,
            silhouette_mode=monitor.config.silhouette_mode,
        )
    )

    h, w = anon_frame.shape[:2]
    detector_ok = precomputed_detector_ok
    if precomputed_detections is not None:
        detections = precomputed_detections
    elif model is None:
        detector_ok = False
        detections = []
    elif baseline_res.is_calibrating and not other_roi_active:
        detections = []
    elif time.monotonic() < float(getattr(model, "_koib_retry_after", 0.0)):
        detector_ok = False
        detections = []
    else:
        # For configured preview widths >=320 the two pixelated copies are identical.
        analysis_frame = anon_frame if monitor.config.pixel_width >= 320 else anonymize_frame(
            raw_frame, pixel_width=320, silhouette_mode=monitor.config.silhouette_mode,
        )
        try:
            results = model.track(
                analysis_frame, persist=True, classes=[0], tracker="bytetrack.yaml",
                conf=conf_threshold, verbose=False, save=False,
            )
            detections = extract_detections(results)
        except Exception:
            # Retry inference automatically, but avoid spinning on a broken backend.
            model._koib_retry_after = time.monotonic() + 2.0
            detector_ok = False
            detections = []

    active_dwells = monitor.update(
        timestamp_sec=ts_sec,
        frame_w=w,
        frame_h=h,
        detections=detections,
        mean_brightness=mean_brightness,
        std_dev=std_dev,
        baseline_result=baseline_res,
        anon_frame_bgr=anon_frame,
        person_detector_available=detector_ok,
    )
    annotated_bgr = monitor.draw_overlay(
        anon_frame,
        detections=detections,
        active_dwells=active_dwells,
        timestamp_sec=ts_sec,
    )
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    return annotated_rgb, active_dwells, detections


def render_analytics_panel(
    metrics_placeholder: st.delta_generator.DeltaGenerator,
    status_placeholder: st.delta_generator.DeltaGenerator,
    table_placeholder: st.delta_generator.DeltaGenerator,
    log_placeholder: st.delta_generator.DeltaGenerator,
    nodes_placeholder: st.delta_generator.DeltaGenerator | None,
    monitor1: KoibMonitor,
    monitor2: KoibMonitor | None,
    coordinator: DualKoibCoordinator | None,
    dual_summary: DualKoibSummary | None,
    reconciliation: ReconciliationResult,
    is_dual_mode: bool,
    lan_hub: LanHubServer | None = None,
) -> None:
    """Render live KPIs, status alerts, anomaly table, activity log, and LAN nodes."""
    if is_dual_mode and monitor2 is not None and coordinator is not None:
        events = coordinator.merged_events(monitor1, monitor2)
        activity_entries = coordinator.merged_activity_log(monitor1, monitor2)
        last_tc = format_timecode(
            max(monitor1.last_timestamp_sec, monitor2.last_timestamp_sec)
        )
    else:
        events = monitor1.events
        activity_entries = monitor1.activity_log
        last_tc = format_timecode(monitor1.last_timestamp_sec)

    remote_nodes: list[dict] = []
    remote_approaches = 0
    if lan_hub is not None and lan_hub.is_running:
        remote_nodes = lan_hub.get_nodes_snapshot()
        remote_approaches = sum(n["approaches"] for n in remote_nodes)
        events = sorted(
            [*events, *lan_hub.merged_remote_events()],
            key=lambda ev: ev.timestamp_sec,
        )
        activity_entries = sorted(
            [*activity_entries, *lan_hub.merged_remote_activity_log()],
            key=lambda entry: entry.timestamp_sec,
        )

    full_events = build_full_events(events, reconciliation, last_tc)

    with metrics_placeholder.container():
        if is_dual_mode and monitor2 is not None and dual_summary is not None:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Подтверждённые подходы КОИБ-1", dual_summary.approaches_cam1, border=True)
            m2.metric("Подтверждённые подходы КОИБ-2", dual_summary.approaches_cam2, border=True)
            m3.metric(
                "Итого (+сеть)" if remote_nodes else "Итого подходов",
                dual_summary.combined_approaches + remote_approaches,
                border=True,
            )
            m4.metric("Проходов листа (оценка) / Событий", f"{monitor1.slot_readout} / {len(full_events)}", border=True)
            m5.metric(
                "Расчётная явка", f"{reconciliation.expected_voters:.1f}", border=True
            )
            st.caption(
                f"Калибровка «ноль» — КОИБ-1: **{_baseline_status_text(monitor1)}**, "
                f"КОИБ-2: **{_baseline_status_text(monitor2)}** · "
                f"Силуэтов в ОЗУ (TTL {monitor1.config.appearance_ttl_min} мин): "
                f"{monitor1.appearance_memory.active_cluster_count + monitor2.appearance_memory.active_cluster_count}"
            )
        else:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric(
                "Подходы (+сеть)" if remote_nodes else "Подходы к КОИБ",
                monitor1.total_approaches + remote_approaches,
                border=True,
            )
            m2.metric("Проходов листа (оценка)", monitor1.slot_readout, border=True)
            dist_txt = (
                f"~{monitor1.last_nearest_distance_m:.1f} м"
                if monitor1.last_nearest_distance_m is not None
                else "—"
            )
            m3.metric("Дистанция", dist_txt, border=True)
            m4.metric("Аномалии", len(full_events), border=True)
            m5.metric(
                "Расчётная явка", f"{reconciliation.expected_voters:.1f}", border=True
            )
            st.caption(f"Подтверждённые уходы: {monitor1.confirmed_departures}")
            st.caption(
                f"Калибровка «ноль»: **{_baseline_status_text(monitor1)}** · "
                f"Силуэтов в ОЗУ (TTL {monitor1.config.appearance_ttl_min} мин): "
                f"{monitor1.appearance_memory.active_cluster_count}"
            )

    with status_placeholder.container():
        for m in ([monitor1, monitor2] if is_dual_mode and monitor2 is not None else [monitor1]):
            if not m.person_detector_available:
                st.warning(f"{m.config.camera_name}: детектор людей недоступен. Проверьте локальные веса (KOIB_MODEL_PATH). Ошибка обработки кадра будет перепроверена автоматически.")
            if m.config.enable_drop_counter:
                st.caption(f"{m.config.camera_name}: оценка прохода листа — {m.slot_status}.")
        if is_dual_mode and dual_summary is not None:
            if dual_summary.link_status_level == "critical":
                st.error(
                    dual_summary.link_status_label,
                    title="Связка камер",
                    icon=":material/error:",
                )
            elif dual_summary.link_status_level == "warning":
                st.warning(
                    dual_summary.link_status_label,
                    title="Связка камер",
                    icon=":material/warning:",
                )
            elif dual_summary.link_status_level == "ok":
                st.success(
                    dual_summary.link_status_label,
                    title="Связка камер",
                    icon=":material/check_circle:",
                )
            else:
                st.info(
                    dual_summary.link_status_label,
                    title="Связка камер",
                    icon=":material/info:",
                )

        rec_body = (
            f"{reconciliation.status_label} — зафиксировано подходов: "
            f"{reconciliation.observed_approaches}, ожидалось по протоколу: "
            f"{reconciliation.expected_voters:.1f}"
        )
        if reconciliation.level == "critical":
            st.error(rec_body, title="Сверка явки", icon=":material/error:")
        elif reconciliation.level == "warning":
            st.warning(rec_body, title="Сверка явки", icon=":material/warning:")
        elif reconciliation.level == "ok":
            st.success(rec_body, title="Сверка явки", icon=":material/check_circle:")
        else:
            st.info(rec_body, title="Сверка явки", icon=":material/info:")

    with table_placeholder.container():
        df = events_to_dataframe(full_events)
        if df.empty:
            st.caption("Аномалии за текущую сессию пока не зафиксированы.")
        else:
            st.dataframe(
                df,
                width="stretch",
                hide_index=True,
                alt="Обезличенная таблица зафиксированных аномалий КОИБ с таймкодами",
            )

    with log_placeholder.container():
        recent_entries = activity_entries[-50:]
        st.code(format_activity_log_text(recent_entries), language=None)

    if nodes_placeholder is not None:
        with nodes_placeholder.container():
            if lan_hub is None or not lan_hub.is_running:
                st.caption("Запустите режим «Хост (главный)» в боковой панели, чтобы подключать другие ПК и телефоны.")
            elif not remote_nodes:
                st.info(
                    f"Хост слушает на **{lan_hub.connect_url}** (PIN `{lan_hub.pin}`). "
                    "Укажите этот адрес и PIN на других устройствах в локальной сети или по USB-кабелю.",
                    title="Ожидание устройств",
                    icon=":material/hub:",
                )
            else:
                cols = st.columns(min(2, len(remote_nodes)))
                for idx, node in enumerate(remote_nodes):
                    with cols[idx % len(cols)]:
                        with st.container(border=True):
                            status_txt = "Онлайн" if node["online"] else "Офлайн"
                            mode_txt = "Host AI" if node["processing_mode"] == "host_ai" else "Edge AI"
                            st.markdown(f"**{node['node_name']}** ({node['booth_label']})")
                            st.caption(
                                f"{status_txt} · {mode_txt} · Подходов: **{node['approaches']}** · "
                                f"Аномалий: **{node['anomalies_count']}** · Δ нуля: **{node['roi_diff_pct']:.1f}%**"
                            )
                            if node.get("legacy_approaches") is not None:
                                st.caption(f"Старая версия узла: значение {node['legacy_approaches']} исключено из сверки.")
                            if node["preview_rgb"] is not None:
                                st.image(
                                    node["preview_rgb"],
                                    channels="RGB",
                                    width="stretch",
                                    alt=f"Обезличенный поток с устройства {node['node_name']}",
                                )


def _open_webcam_or_error(camera_index: int, label: str) -> WebcamSource | None:
    src = WebcamSource(camera_index=camera_index)
    if not src.is_opened():
        src.release()
        st.session_state["running"] = False
        st.session_state["camera_error"] = (
            f"Не удалось открыть веб-камеру {label} (индекс {camera_index}). "
            "На macOS запускайте приложение через `python run.py` (или десктоп-приложение) "
            "и проверьте доступ в «Системные настройки → Конфиденциальность и безопасность → Камера»."
        )
        return None
    return src


def main() -> None:
    """Run the KOIB Digital Observer Streamlit application."""
    init_session_state()

    # --- Header & live status badges ---
    st.title("Цифровой наблюдатель КОИБ", anchor=False)
    st.caption(
        "Независимый ИИ-мониторинг зоны электронной урны с соблюдением Privacy by Design: "
        "калибровка пустой сцены, связка до двух камер и обработка строго в оперативной памяти."
    )

    with st.container(horizontal=True):
        if st.session_state["running"]:
            st.badge(
                "Мониторинг активен",
                icon=":material/fiber_manual_record:",
                color="green",
            )
        else:
            st.badge("Ожидание запуска", icon=":material/pause_circle:", color="gray")
        st.badge("Privacy by Design (ОЗУ)", icon=":material/lock:", color="blue")
        active_hub: LanHubServer | None = st.session_state.get("lan_hub")
        if active_hub is not None and active_hub.is_running:
            cnt = len(active_hub.get_nodes_snapshot())
            st.badge(
                f"Хост LAN: {cnt} узл.",
                icon=":material/hub:",
                color="violet",
            )

    # --- Sidebar configuration (grouped into clear collapsible sections) ---
    with st.sidebar:
        st.header("Параметры системы", icon=":material/tune:")

        with st.expander(
            "Камеры и источники", expanded=True, icon=":material/videocam:"
        ):
            cam_mode = st.segmented_control(
                "Конфигурация камер",
                options=["1 камера", "2 камеры (связка)"],
                default="1 камера",
                selection_mode="single",
            )
            cam_mode = cam_mode or "1 камера"
            is_dual_mode = cam_mode == "2 камеры (связка)"

            link_mode = "two_koibs"
            if is_dual_mode:
                link_mode_choice = st.segmented_control(
                    "Режим связки",
                    options=["Два КОИБа", "Два ракурса одного КОИБ"],
                    default="Два КОИБа",
                    selection_mode="single",
                )
                link_mode = (
                    "two_koibs"
                    if (link_mode_choice or "Два КОИБа") == "Два КОИБа"
                    else "dual_angle"
                )

            src1_mode = st.segmented_control(
                "Источник КОИБ-1",
                options=["Веб-камера", "Видеофайл (.mp4/.avi)"],
                default="Веб-камера",
                selection_mode="single",
                key="src1_mode_seg",
            )
            src1_mode = src1_mode or "Веб-камера"
            cam1_index = 0
            uploaded_file_1 = None
            if src1_mode == "Веб-камера":
                cam1_index = int(
                    st.number_input(
                        "Индекс камеры КОИБ-1",
                        min_value=0,
                        max_value=10,
                        value=0,
                        step=1,
                    )
                )
                src1_label = f"КОИБ-1: камера #{cam1_index}"
            else:
                uploaded_file_1 = st.file_uploader(
                    "Видеофайл КОИБ-1 (.mp4, .avi)",
                    type=["mp4", "avi"],
                    key="upload_1",
                )
                src1_label = (
                    "КОИБ-1: локальный видеофайл"
                    if uploaded_file_1 is not None
                    else "КОИБ-1: файл не выбран"
                )

            booth1_label = (
                st.text_input("Название зоны / кабинки КОИБ-1", value="кабинка 1").strip()
                or "кабинка 1"
            )

            src2_mode = "Общая камера 1 (ROI-2)"
            cam2_index = 1
            uploaded_file_2 = None
            booth2_label = "кабинка 2"
            if is_dual_mode:
                src2_mode = st.radio(
                    "Источник КОИБ-2",
                    options=[
                        "Общая камера 1 (ROI-2)",
                        "Веб-камера (индекс 1+)",
                        "Видеофайл (.mp4/.avi)",
                    ],
                    index=0,
                    key="src2_mode_radio",
                )
                if src2_mode == "Общая камера 1 (ROI-2)":
                    src2_label = "КОИБ-2: общий поток (ROI-2)"
                elif src2_mode == "Веб-камера (индекс 1+)":
                    cam2_index = int(
                        st.number_input(
                            "Индекс камеры КОИБ-2",
                            min_value=0,
                            max_value=10,
                            value=1,
                            step=1,
                        )
                    )
                    src2_label = f"КОИБ-2: камера #{cam2_index}"
                else:
                    uploaded_file_2 = st.file_uploader(
                        "Видеофайл КОИБ-2 (.mp4, .avi)",
                        type=["mp4", "avi"],
                        key="upload_2",
                    )
                    src2_label = (
                        "КОИБ-2: локальный видеофайл"
                        if uploaded_file_2 is not None
                        else "КОИБ-2: файл не выбран"
                    )
                booth2_label = (
                    st.text_input(
                        "Название зоны / кабинки КОИБ-2", value="кабинка 2"
                    ).strip()
                    or "кабинка 2"
                )
                selected_source_label = f"{src1_label} | {src2_label}"
            else:
                selected_source_label = src1_label

        with st.expander(
            "Сеть и объединение устройств",
            expanded=False,
            icon=":material/hub:",
        ):
            cluster_role = st.segmented_control(
                "Роль устройства",
                options=["Автономно", "Хост (главный)", "Узел-камера"],
                default="Автономно",
                selection_mode="single",
                key="cluster_role_seg",
            )
            cluster_role = cluster_role or "Автономно"

            node_proc_mode = "edge"
            node_host_url = "http://127.0.0.1:8765"
            node_pin = "1234"
            node_name_cfg = socket.gethostname()[:24] or "УЗЕЛ-1"
            host_run_yolo = True

            if cluster_role == "Хост (главный)":
                hub_port = int(
                    st.number_input(
                        "Порт Хоста (TCP)",
                        min_value=1024,
                        max_value=65535,
                        value=8765,
                        step=1,
                    )
                )
                hub_pin = st.text_input(
                    "PIN-код доступа в сеть",
                    value="1234",
                    key="hub_pin_input",
                ).strip()
                host_run_yolo = st.toggle(
                    "Обрабатывать Host-AI узлы на этом Хосте (YOLOv8n)",
                    value=True,
                )

                hub_obj: LanHubServer | None = st.session_state.get("lan_hub")
                hub_running = hub_obj is not None and hub_obj.is_running
                with st.container(horizontal=True):
                    if not hub_running:
                        if st.button("Запустить Хост", type="primary", icon=":material/cell_tower:"):
                            hub_yolo_model = load_yolo_model("hub")

                            def _hub_detect(frame_bgr: np.ndarray, conf: float) -> list[Detection]:
                                res = hub_yolo_model.predict(
                                    frame_bgr,
                                    classes=[0],
                                    conf=conf,
                                    verbose=False,
                                )
                                # The hub, not the model or box index, associates nodes independently.
                                if not res or res[0].boxes is None or len(res[0].boxes) == 0:
                                    return []
                                boxes = res[0].boxes
                                xyxy_list = boxes.xyxy.cpu().tolist()
                                confs = (
                                    boxes.conf.cpu().tolist()
                                    if boxes.conf is not None
                                    else [1.0] * len(xyxy_list)
                                )
                                return [
                                    Detection(
                                        track_id=-1,  # unassociated detection
                                        x1=int(round(x1)),
                                        y1=int(round(y1)),
                                        x2=int(round(x2)),
                                        y2=int(round(y2)),
                                        conf=float(c),
                                    )
                                    for (x1, y1, x2, y2), c in zip(xyxy_list, confs)
                                ]

                            new_hub = LanHubServer(
                                host="0.0.0.0",
                                port=hub_port,
                                pin=hub_pin,
                                host_name=socket.gethostname()[:24] or "ХОСТ-КОИБ",
                                yolo_detector=_hub_detect if host_run_yolo and hub_yolo_model is not None else None,
                                associate_node_boxes=True,
                            )
                            new_hub.start()
                            st.session_state["lan_hub"] = new_hub
                            st.rerun()
                    else:
                        if st.button("Остановить Хост", icon=":material/portable_wifi_off:"):
                            hub_obj.stop()
                            st.session_state["lan_hub"] = None
                            st.rerun()

                hub_obj = st.session_state.get("lan_hub")
                if hub_obj is not None and hub_obj.is_running:
                    hub_obj.set_pin(hub_pin)
                    st.success(
                        f"Адрес для подключения: `{hub_obj.connect_url}` · PIN: `{hub_pin or 'без PIN'}`",
                        title="Хост активен",
                        icon=":material/wifi:",
                    )
                    st.caption(
                        f"По USB-кабелю для Android: `adb reverse tcp:{hub_obj.actual_port} tcp:{hub_obj.actual_port}` "
                        f"и адрес `http://127.0.0.1:{hub_obj.actual_port}`."
                    )
            elif cluster_role == "Узел-камера":
                node_name_cfg = (
                    st.text_input("Имя этого устройства", value=node_name_cfg).strip()
                    or "УЗЕЛ-1"
                )
                node_host_url = st.text_input(
                    "Адрес Хоста (URL)",
                    value="http://192.168.1.50:8765",
                ).strip()
                node_pin = st.text_input(
                    "PIN-код Хоста",
                    value="1234",
                    key="node_pin_input",
                ).strip()
                proc_choice = st.segmented_control(
                    "Где считать ИИ",
                    options=["На этом устройстве (Edge)", "На Хосте (Host AI)"],
                    default="На этом устройстве (Edge)",
                    selection_mode="single",
                    key="node_proc_seg",
                )
                node_proc_mode = (
                    "edge"
                    if (proc_choice or "На этом устройстве (Edge)")
                    == "На этом устройстве (Edge)"
                    else "host_ai"
                )
                if st.button("Проверить связь с Хостом", icon=":material/network_check:"):
                    probe = LanNodeClient(
                        host_url=node_host_url,
                        pin=node_pin,
                        node_id=node_name_cfg,
                        node_name=node_name_cfg,
                        booth_label=booth1_label,
                    )
                    ok_ping, msg_ping = probe.ping()
                    st.session_state["node_ping_status"] = (ok_ping, msg_ping)
                ping_res = st.session_state.get("node_ping_status")
                if ping_res is not None:
                    ok_p, msg_p = ping_res
                    if ok_p:
                        st.success(msg_p, icon=":material/check_circle:")
                    else:
                        st.error(msg_p, icon=":material/error:")

        with st.expander(
            "Приватность (Privacy by Design)",
            expanded=False,
            icon=":material/privacy_tip:",
        ):
            pixel_width = st.slider(
                "Ширина пикселизации (px)",
                min_value=64,
                max_value=200,
                value=160,
                step=16,
                help="Кадр сжимается в ОЗУ до этой ширины и обратно интерполируется.",
            )
            approx_h = int(round(pixel_width * 3 / 4))
            st.caption(f"Эффективная сетка (4:3): **{pixel_width}×{approx_h} px**")
            silhouette_mode = st.toggle(
                "Только силуэты / ЧБ",
                value=False,
                help="Оттенки серого + сильное размытие на низком разрешении.",
            )
            st.caption(
                "Кадры, эталоны и видео не записываются на диск — экспортируется только обезличенный отчёт."
            )

        with st.expander(
            "Зоны КОИБ (ROI, %)", expanded=False, icon=":material/crop_free:"
        ):
            shared_cam_2 = is_dual_mode and src2_mode == "Общая камера 1 (ROI-2)"
            if not is_dual_mode:
                full_frame_roi = st.toggle(
                    "Весь кадр (100% изображения)",
                    value=True,
                    help="Анализировать всё изображение с камеры без ограничения прямоугольной подзоной.",
                )
                if full_frame_roi:
                    roi1_x, roi1_y, roi1_w, roi1_h = 0, 0, 100, 100
                else:
                    roi1_x = st.slider("Позиция X (%)", 0, 90, 15, step=1, key="r1_x")
                    roi1_y = st.slider("Позиция Y (%)", 0, 90, 15, step=1, key="r1_y")
                    roi1_w = st.slider(
                        "Ширина (%)", 10, 100 - roi1_x, min(70, 100 - roi1_x), step=1, key="r1_w"
                    )
                    roi1_h = st.slider(
                        "Высота (%)", 10, 100 - roi1_y, min(70, 100 - roi1_y), step=1, key="r1_h"
                    )
                roi2_x, roi2_y, roi2_w, roi2_h = 53, 20, 42, 65
            else:
                def_x1 = 0 if shared_cam_2 else 0
                def_w1 = 48 if shared_cam_2 else 100
                st.caption("Зона КОИБ-1")
                roi1_x = st.slider("КОИБ-1 X (%)", 0, 90, def_x1, step=1, key="r1_d_x")
                roi1_y = st.slider("КОИБ-1 Y (%)", 0, 90, 0, step=1, key="r1_d_y")
                roi1_w = st.slider(
                    "КОИБ-1 Ширина (%)",
                    10,
                    100 - roi1_x,
                    min(def_w1, 100 - roi1_x),
                    step=1,
                    key="r1_d_w",
                )
                roi1_h = st.slider(
                    "КОИБ-1 Высота (%)",
                    10,
                    100 - roi1_y,
                    min(100, 100 - roi1_y),
                    step=1,
                    key="r1_d_h",
                )

                def_x2 = 52 if shared_cam_2 else 0
                def_w2 = 48 if shared_cam_2 else 100
                st.caption("Зона КОИБ-2")
                roi2_x = st.slider("КОИБ-2 X (%)", 0, 90, def_x2, step=1, key="r2_d_x")
                roi2_y = st.slider("КОИБ-2 Y (%)", 0, 90, 0, step=1, key="r2_d_y")
                roi2_w = st.slider(
                    "КОИБ-2 Ширина (%)",
                    10,
                    100 - roi2_x,
                    min(def_w2, 100 - roi2_x),
                    step=1,
                    key="r2_d_w",
                )
                roi2_h = st.slider(
                    "КОИБ-2 Высота (%)",
                    10,
                    100 - roi2_y,
                    min(100, 100 - roi2_y),
                    step=1,
                    key="r2_d_h",
                )

        with st.expander(
            "Калибровка «нуля», свет и тряска", expanded=False, icon=":material/contrast:"
        ):
            auto_calibrate = st.toggle(
                "Автокалибровка пустой сцены при старте",
                value=True,
                help="В первые секунды после старта запоминает пустую зону как «ноль».",
            )
            calib_duration = st.slider(
                "Длительность калибровки (с)",
                min_value=1.5,
                max_value=10.0,
                value=3.0,
                step=0.5,
            )
            baseline_occ_pct = st.slider(
                "Порог расхождения с нулём (% ROI)",
                min_value=2,
                max_value=40,
                value=8,
                step=1,
            )
            baseline_px_thresh = st.slider(
                "Чувствительность Δ яркости",
                min_value=10,
                max_value=60,
                value=22,
                step=2,
            )
            ignore_lighting_changes = st.toggle(
                "Игнорировать изменение света (только объекты)",
                value=True,
            )
            stabilize_camera_shake = st.toggle(
                "Компенсация тряски камеры",
                value=True,
                help="Выравнивает сдвиг кадра (phase correlation) и сглаживает 1-px дрожание границ.",
            )
            show_diff_overlay = st.toggle(
                "Показать маску отклонения от нуля",
                value=False,
            )

        with st.expander(
            "Аномалии, дистанция и силуэт", expanded=False, icon=":material/warning:"
        ):
            dwell_threshold = st.slider(
                "Аномалия 1: задержка у КОИБ (с)",
                min_value=3,
                max_value=60,
                value=15,
                step=1,
            )
            occlusion_duration = st.slider(
                "Аномалия 2: перекрытие камеры (с)",
                min_value=1.0,
                max_value=15.0,
                value=3.0,
                step=0.5,
            )
            brightness_threshold = st.slider(
                "Мин. средняя яркость (0–255)",
                min_value=5,
                max_value=80,
                value=25,
                step=1,
            )
            std_threshold = st.slider(
                "Мин. СКО пикселей (контраст)",
                min_value=2,
                max_value=40,
                value=12,
                step=1,
            )
            conf_threshold = st.slider(
                "Порог уверенности YOLOv8n",
                min_value=0.15,
                max_value=0.85,
                value=0.35,
                step=0.05,
            )
            enable_appearance_check = st.toggle(
                "Повторный силуэт одежды/роста (ОЗУ, без лиц)",
                value=True,
            )
            if enable_appearance_check and silhouette_mode:
                st.caption(
                    "В ЧБ-режиме цвет одежды недоступен — проверка повторного силуэта отключена."
                )
            appearance_repeat_threshold = st.slider(
                "Порог повторов силуэта (раз)",
                min_value=2,
                max_value=6,
                value=2,
                step=1,
            )
            appearance_ttl_min = st.slider(
                "TTL хранения силуэта в ОЗУ (мин)",
                min_value=1,
                max_value=30,
                value=10,
                step=1,
            )
            appearance_similarity_threshold = st.slider(
                "Порог сходства одежды/роста",
                min_value=0.55,
                max_value=0.95,
                value=0.68,
                step=0.02,
            )
            st.caption("Дальность и опускания в урну")
            camera_vfov_deg = st.slider(
                "Вертикальный угол обзора камеры (FOV, °)",
                min_value=35,
                max_value=90,
                value=55,
                step=1,
            )
            max_interaction_distance_m = st.slider(
                "Макс. дистанция взаимодействия с урной (м)",
                min_value=1.0,
                max_value=15.0,
                value=8.0,
                step=0.5,
                help="Ограничивает оценку задержки. Подходы считаются по пересечению двух линий, а не по оценке метров.",
            )
            near_side = st.selectbox("Ближняя сторона зоны движения", ("Снизу", "Сверху"),
                                     help="Камера закреплена. Ноги должны последовательно пересечь две линии зоны.")
            enable_drop_counter = st.toggle("Оценка прохода листа через щель (эксперимент)", value=False,
                                            help="Поддерживает один видимый светлый лист. Настраивайте на чистой пустой щели; текст листа и отметки не должны попадать в кадр.")
            sx, sy, sw, sh, slot_direction = 35, 40, 30, 20, "Вниз"
            if enable_drop_counter:
                st.caption("Камера 1: поместите щель на среднюю линию рамки. После настройки калибруйте на пустой сцене.")
                l, r = st.columns(2)
                sx = l.slider("Щель, X (%)", 0, 90, 35)
                sy = r.slider("Щель, Y (%)", 0, 90, 40)
                sw = l.slider("Щель, ширина (%)", 5, 100-sx, min(30, 100-sx))
                sh = r.slider("Щель, высота (%)", 5, 100-sy, min(20, 100-sy))
                slot_direction = st.selectbox("Проход листа в кадре", ("Вниз", "Вверх"))

        with st.expander(
            "Сверка явки (протокол КОИБ)", expanded=True, icon=":material/fact_check:"
        ):
            protocol_ballots = int(
                st.number_input(
                    "Количество бюллетеней по протоколу КОИБ",
                    min_value=0,
                    value=0,
                    step=1,
                )
            )
            ballots_per_voter = int(
                st.number_input(
                    "Бюллетеней на 1 избирателя",
                    min_value=1,
                    value=1,
                    step=1,
                )
            )

    common_kwargs = dict(
        dwell_threshold_sec=float(dwell_threshold),
        occlusion_duration_sec=float(occlusion_duration),
        brightness_threshold=float(brightness_threshold),
        std_threshold=float(std_threshold),
        pixel_width=int(pixel_width),
        silhouette_mode=bool(silhouette_mode),
        auto_calibrate_on_start=bool(auto_calibrate),
        calibration_duration_sec=float(calib_duration),
        baseline_diff_pixel_threshold=int(baseline_px_thresh),
        baseline_occupancy_pct=float(baseline_occ_pct),
        show_diff_overlay=bool(show_diff_overlay),
        ignore_lighting_changes=bool(ignore_lighting_changes),
        stabilize_camera_shake=bool(stabilize_camera_shake),
        enable_appearance_check=bool(enable_appearance_check),
        appearance_ttl_min=int(appearance_ttl_min),
        appearance_repeat_threshold=int(appearance_repeat_threshold),
        appearance_similarity_threshold=float(appearance_similarity_threshold),
        camera_vfov_deg=float(camera_vfov_deg),
        max_interaction_distance_m=float(max_interaction_distance_m),
        near_side_bottom=near_side == "Снизу",
    )

    cfg1 = MonitorConfig(
        roi_x_pct=float(roi1_x),
        roi_y_pct=float(roi1_y),
        roi_w_pct=float(roi1_w),
        roi_h_pct=float(roi1_h),
        camera_name="КОИБ-1",
        enable_drop_counter=bool(enable_drop_counter),
        slot_roi_pct=(sx, sy, sw, sh),
        slot_inward_down=slot_direction == "Вниз",
        booth_label=booth1_label,
        use_wall_clock_for_log=(src1_mode == "Веб-камера"),
        **common_kwargs,
    )
    use_wall_2 = (
        src1_mode == "Веб-камера"
        if src2_mode == "Общая камера 1 (ROI-2)"
        else src2_mode == "Веб-камера (индекс 1+)"
    )
    cfg2 = MonitorConfig(
        roi_x_pct=float(roi2_x),
        roi_y_pct=float(roi2_y),
        roi_w_pct=float(roi2_w),
        roi_h_pct=float(roi2_h),
        camera_name="КОИБ-2",
        booth_label=booth2_label,
        use_wall_clock_for_log=use_wall_2,
        **common_kwargs,
    )

    monitor1: KoibMonitor = st.session_state["monitor1"]
    monitor2: KoibMonitor = st.session_state["monitor2"]
    coordinator: DualKoibCoordinator = st.session_state["coordinator"]

    monitor1.config = cfg1
    monitor1.sync_calibrator_config()
    monitor2.config = cfg2
    monitor2.sync_calibrator_config()
    coordinator.config = DualKoibConfig(link_mode=link_mode)

    model1 = model2 = None  # Load only for a newly started local inference session.

    lan_hub: LanHubServer | None = st.session_state.get("lan_hub")

    # --- Top action toolbar ---
    with st.container(horizontal=True):
        started = st.button(
            "Запустить", type="primary", icon=":material/play_arrow:",
            help="Начать новый сеанс с нулевыми счётчиками. В режиме Хоста запрос сброса получат и узлы. Сначала экспортируйте предыдущий результат."
        )
        if started:
            st.session_state["camera_error"] = None
            st.session_state.pop("capture_notice", None)
            st.session_state["running"] = True
            st.session_state["last_frame_rgb_1"] = st.session_state["last_frame_rgb_2"] = None
            # A file re-open begins at frame zero; a new camera must not inherit
            # counters, track IDs, appearance memory, slot or perimeter calibration.
            monitor1 = st.session_state["monitor1"] = KoibMonitor(config=cfg1)
            monitor2 = st.session_state["monitor2"] = KoibMonitor(config=cfg2)
            coordinator = st.session_state["coordinator"] = DualKoibCoordinator(config=DualKoibConfig(link_mode=link_mode))
            force_calibration = st.session_state.pop("calibrate_on_next_start", False)
            if auto_calibrate or force_calibration:
                monitor1.start_calibration()
                if is_dual_mode:
                    monitor2.start_calibration()
        elif st.session_state["running"]:
            # Streamlit re-executes the script after widget changes. Never silently
            # open the file again, replaying its first frames on the same counters.
            st.session_state["running"] = False
            monitor1.had_observation_gap = True
            if is_dual_mode:
                monitor2.had_observation_gap = True
            st.session_state["capture_notice"] = "Наблюдение остановлено. Предыдущий результат доступен для экспорта. «Запустить» начнёт новый сеанс."
        if st.button("Остановить", icon=":material/stop:"):
            st.session_state["running"] = False
        if st.button("Калибровать «ноль»", icon=":material/center_focus_strong:",
                     help="Запланировать новую калибровку пустой зоны на следующий запуск."):
            st.session_state["calibrate_on_next_start"] = True
            st.session_state["capture_notice"] = "Оставьте зону пустой и нажмите «Запустить» для нового сеанса с калибровкой."
            if lan_hub is not None and lan_hub.is_running:
                lan_hub.queue_command_all("calibrate_zero")
        if st.button("Сбросить сессию", icon=":material/restart_alt:"):
            st.session_state["running"] = False
            st.session_state.pop("capture_notice", None)
            st.session_state.pop("calibrate_on_next_start", None)
            st.session_state["monitor1"] = KoibMonitor(config=cfg1)
            st.session_state["monitor2"] = KoibMonitor(config=cfg2)
            st.session_state["coordinator"] = DualKoibCoordinator(
                config=DualKoibConfig(link_mode=link_mode)
            )
            st.session_state["last_frame_rgb_1"] = None
            st.session_state["last_frame_rgb_2"] = None
            st.session_state["camera_error"] = None
            reset_tracker_state(model1)
            if model2 is not None:
                reset_tracker_state(model2)
            if lan_hub is not None and lan_hub.is_running:
                lan_hub.queue_command_all("reset")
            if st.session_state.get("lan_client") is not None:
                st.session_state["lan_client"].reset_cursors()
            st.rerun()

    if st.session_state.get("capture_notice"):
        st.info(st.session_state["capture_notice"])

    # --- Workspace layout ---
    if is_dual_mode:
        vcol1, vcol2 = st.columns(2, gap="medium")
        with vcol1:
            with st.container(border=True):
                st.subheader("КОИБ-1", icon=":material/videocam:")
                video_placeholder_1 = st.empty()
        with vcol2:
            with st.container(border=True):
                st.subheader("КОИБ-2", icon=":material/videocam:")
                video_placeholder_2 = st.empty()
        if st.session_state.get("camera_error"):
            st.error(
                st.session_state["camera_error"],
                title="Ошибка камеры",
                icon=":material/videocam_off:",
            )

        metrics_placeholder = st.empty()
        status_placeholder = st.empty()
        tab_anomalies, tab_log, tab_nodes, tab_export = st.tabs(
            [
                ":material/warning: Журнал аномалий",
                ":material/list_alt: Общий лог активности",
                ":material/devices: Подключённые устройства",
                ":material/download: Экспорт акта",
            ]
        )
        with tab_anomalies:
            table_placeholder = st.empty()
        with tab_log:
            log_placeholder = st.empty()
        with tab_nodes:
            if st.button("Обновить список устройств", icon=":material/refresh:", key="refresh_nodes_dual"):
                st.rerun()
            nodes_placeholder = st.empty()
        with tab_export:
            export_placeholder = st.empty()
    else:
        left_col, right_col = st.columns([1.25, 1.0], gap="large")
        with left_col:
            with st.container(border=True):
                st.subheader("Видеопоток КОИБ-1", icon=":material/videocam:")
                video_placeholder_1 = st.empty()
                video_placeholder_2 = None
            if st.session_state.get("camera_error"):
                st.error(
                    st.session_state["camera_error"],
                    title="Ошибка камеры",
                    icon=":material/videocam_off:",
                )
        with right_col:
            metrics_placeholder = st.empty()
            status_placeholder = st.empty()
            tab_anomalies, tab_log, tab_nodes, tab_export = st.tabs(
                [
                    ":material/warning: Журнал аномалий",
                    ":material/list_alt: Общий лог активности",
                    ":material/devices: Подключённые устройства",
                    ":material/download: Экспорт акта",
                ]
            )
            with tab_anomalies:
                table_placeholder = st.empty()
            with tab_log:
                log_placeholder = st.empty()
            with tab_nodes:
                if st.button("Обновить список устройств", icon=":material/refresh:", key="refresh_nodes_single"):
                    st.rerun()
                nodes_placeholder = st.empty()
            with tab_export:
                export_placeholder = st.empty()

    def build_summary_and_reconciliation() -> tuple[DualKoibSummary | None, ReconciliationResult, dict]:
        remote_app = (
            lan_hub.total_remote_approaches()
            if lan_hub is not None and lan_hub.is_running
            else 0
        )
        if is_dual_mode:
            dual_sum = coordinator.evaluate(
                timestamp_sec=max(monitor1.last_timestamp_sec, monitor2.last_timestamp_sec),
                monitor1=monitor1,
                monitor2=monitor2,
                active_dwells1={},
                active_dwells2={},
            )
            observed = dual_sum.combined_approaches + remote_app
            last_tc = format_timecode(
                max(monitor1.last_timestamp_sec, monitor2.last_timestamp_sec)
            )
            rec = calculate_reconciliation(
                observed_approaches=observed,
                protocol_ballots=protocol_ballots,
                ballots_per_voter=ballots_per_voter,
                observation_complete=(monitor1.observation_complete and (not is_dual_mode or monitor2.observation_complete)
                                      and (lan_hub is None or not lan_hub.is_running or lan_hub.remote_observation_complete())),
            )
            summary = {
                "source_name": st.session_state["source_label"],
                "camera_mode": (
                    "2 камеры (два КОИБа)"
                    if link_mode == "two_koibs"
                    else "2 камеры (два ракурса одного КОИБ)"
                ),
                "calibration_status": (
                    f"КОИБ-1: {_baseline_status_text(monitor1)}; "
                    f"КОИБ-2: {_baseline_status_text(monitor2)}"
                ),
                "approaches": observed,
                "total_drops": monitor1.slot_readout,
                "approaches_cam1": dual_sum.approaches_cam1,
                "approaches_cam2": dual_sum.approaches_cam2,
                "link_status": dual_sum.link_status_label,
                "protocol_ballots": protocol_ballots,
                "ballots_per_voter": ballots_per_voter,
                "last_timecode": last_tc,
            }
            return dual_sum, rec, summary

        observed = monitor1.total_approaches + remote_app
        last_tc = format_timecode(monitor1.last_timestamp_sec)
        rec = calculate_reconciliation(
            observed_approaches=observed,
            protocol_ballots=protocol_ballots,
            ballots_per_voter=ballots_per_voter,
            observation_complete=(monitor1.observation_complete and (not is_dual_mode or monitor2.observation_complete)
                                      and (lan_hub is None or not lan_hub.is_running or lan_hub.remote_observation_complete())),
        )
        summary = {
            "source_name": st.session_state["source_label"],
            "camera_mode": "1 камера (КОИБ-1)" + (" + Хост LAN" if remote_app else ""),
            "calibration_status": _baseline_status_text(monitor1),
            "approaches": observed,
            "total_drops": monitor1.slot_readout,
            "protocol_ballots": protocol_ballots,
            "ballots_per_voter": ballots_per_voter,
            "last_timecode": last_tc,
        }
        return None, rec, summary

    dual_summary, reconciliation, _ = build_summary_and_reconciliation()
    render_analytics_panel(
        metrics_placeholder,
        status_placeholder,
        table_placeholder,
        log_placeholder,
        nodes_placeholder,
        monitor1,
        monitor2 if is_dual_mode else None,
        coordinator if is_dual_mode else None,
        dual_summary,
        reconciliation,
        is_dual_mode=is_dual_mode,
        lan_hub=lan_hub,
    )

    def render_export_buttons() -> None:
        _, rec_now, summary_now = build_summary_and_reconciliation()
        if is_dual_mode:
            ev_now = coordinator.merged_events(monitor1, monitor2)
            log_now = coordinator.merged_activity_log(monitor1, monitor2)
        else:
            ev_now = monitor1.events
            log_now = monitor1.activity_log
        if lan_hub is not None and lan_hub.is_running:
            ev_now = sorted(
                [*ev_now, *lan_hub.merged_remote_events()],
                key=lambda e: e.timestamp_sec,
            )
            log_now = sorted(
                [*log_now, *lan_hub.merged_remote_activity_log()],
                key=lambda l: l.timestamp_sec,
            )
        csv_bytes = generate_csv_report(summary_now, ev_now, rec_now)
        txt_bytes = generate_txt_report(
            summary_now, ev_now, rec_now, activity_log=log_now
        )
        log_bytes = format_activity_log_text(log_now).encode("utf-8")

        with export_placeholder.container():
            st.caption(
                "Отчёты формируются без персональных данных, изображений и видеофрагментов."
            )
            with st.container(horizontal=True):
                st.download_button(
                    label="Акт видеоаналитики (.csv)",
                    data=csv_bytes,
                    file_name="koib_analytics_act.csv",
                    mime="text/csv",
                    icon=":material/table_view:",
                )
                st.download_button(
                    label="Акт видеоаналитики (.txt)",
                    data=txt_bytes,
                    file_name="koib_analytics_act.txt",
                    mime="text/plain",
                    icon=":material/description:",
                )
                st.download_button(
                    label="Общий лог активности (.txt)",
                    data=log_bytes,
                    file_name="koib_activity_log.txt",
                    mime="text/plain",
                    icon=":material/receipt_long:",
                )

    if not st.session_state["running"]:
        if st.session_state["last_frame_rgb_1"] is not None:
            video_placeholder_1.image(
                st.session_state["last_frame_rgb_1"],
                channels="RGB",
                width="stretch",
                alt="Последний обезличенный кадр видеопотока КОИБ-1 с разметкой зоны и трекингом",
            )
        else:
            video_placeholder_1.info(
                f"Нажмите **«Запустить»** (оставьте зону КОИБ пустой на первые {calib_duration:.1f} с для калибровки «нуля»).",
                title="Готово к запуску",
                icon=":material/info:",
            )
        if is_dual_mode and video_placeholder_2 is not None:
            if st.session_state["last_frame_rgb_2"] is not None:
                video_placeholder_2.image(
                    st.session_state["last_frame_rgb_2"],
                    channels="RGB",
                    width="stretch",
                    alt="Последний обезличенный кадр видеопотока КОИБ-2 с разметкой зоны и трекингом",
                )
            else:
                video_placeholder_2.info(
                    "Поток КОИБ-2 запустится одновременно с КОИБ-1.",
                    title="Ожидание потока КОИБ-2",
                    icon=":material/info:",
                )
        render_export_buttons()
        return

    # --- Active inference loop ---
    source1 = source2 = None
    opened = ExitStack()
    try:
        separate = is_dual_mode and src2_mode != "Общая камера 1 (ROI-2)"
        files1 = src1_mode != "Веб-камера"
        files2 = separate and src2_mode != "Веб-камера (индекс 1+)"
        host_only = cluster_role == "Узел-камера" and node_proc_mode == "host_ai"
        if is_dual_mode and cluster_role == "Узел-камера":
            raise VideoInputError("Узел передаёт один поток. Выберите одну камеру или автономную обработку двух зон.")
        if separate and files1 != files2:
            raise VideoInputError("Нельзя синхронизировать камеру с файлом: выберите две камеры или две записи с одинаковым началом.")
        if separate and not files1 and cam1_index == cam2_index:
            raise VideoInputError("Один видеоисточник указан дважды. Выберите «Общая камера 1 (ROI-2)» или другой индекс.")
        if src1_mode == "Веб-камера":
            source1 = _open_webcam_or_error(cam1_index, "КОИБ-1")
            if source1 is None:
                st.rerun()
        else:
            if uploaded_file_1 is None:
                st.session_state["running"] = False
                video_placeholder_1.warning(
                    "Сначала загрузите локальный видеофайл КОИБ-1 (.mp4 или .avi) в боковой панели.",
                    title="Файл не выбран",
                    icon=":material/warning:",
                )
                render_export_buttons()
                return
            source1 = InMemoryVideoSource(uploaded_file_1.getvalue())
        opened.callback(source1.release)

        if is_dual_mode and src2_mode != "Общая камера 1 (ROI-2)":
            if src2_mode == "Веб-камера (индекс 1+)":
                source2 = _open_webcam_or_error(cam2_index, "КОИБ-2")
                if source2 is None:
                    st.rerun()
            else:
                if uploaded_file_2 is None:
                    st.session_state["running"] = False
                    if video_placeholder_2 is not None:
                        video_placeholder_2.warning(
                            "Сначала загрузите локальный видеофайл КОИБ-2 (.mp4 или .avi).",
                            title="Файл не выбран",
                            icon=":material/warning:",
                        )
                    render_export_buttons()
                    return
                source2 = InMemoryVideoSource(uploaded_file_2.getvalue())
            opened.callback(source2.release)

        st.session_state["source_label"] = selected_source_label
        previous_client = st.session_state.get("lan_client")
        if cluster_role == "Узел-камера" and previous_client is not None:
            previous_client.reset_cursors()
        if cluster_role == "Хост (главный)" and lan_hub is not None and lan_hub.is_running:
            lan_hub.queue_command_all("reset")
        render_export_buttons()
        if not host_only:
            model1 = load_yolo_model("cam1")
            reset_tracker_state(model1)
            if separate:
                model2 = load_yolo_model("cam2")
                reset_tracker_state(model2)
        file_pair = PairedFileReplay(source1, source2) if separate and files1 and files2 else None
        dwells1, dwells2 = {}, {}
        frame_counter = 0
        lan_client: LanNodeClient | None = None
        if cluster_role == "Узел-камера":
            lan_client = st.session_state.get("lan_client")
            if lan_client is None or lan_client.host_url != node_host_url or lan_client.pin != node_pin:
                lan_client = LanNodeClient(
                    host_url=node_host_url,
                    pin=node_pin,
                    node_id=node_name_cfg,
                    node_name=node_name_cfg,
                    booth_label=booth1_label,
                )
                st.session_state["lan_client"] = lan_client
            else:
                lan_client.node_name = node_name_cfg
                lan_client.booth_label = booth1_label

        while st.session_state["running"]:
            if file_pair is not None:
                tick = file_pair.read()
                if tick is None:
                    if file_pair.has_tail:
                        monitor1.had_observation_gap = monitor2.had_observation_gap = True
                        st.session_state["capture_notice"] = "Общий интервал двух записей закончился. Несовпадающий остаток не включён в сравнение."
                    st.session_state["running"] = False
                    break
                raw_frame_1, ts_sec_1 = tick[0] or (None, monitor1.last_timestamp_sec)
                raw_frame_2, ts_sec_2 = tick[1] or (None, monitor2.last_timestamp_sec)
            else:
                ok1, raw_frame_1, ts_sec_1 = source1.read()
                if not ok1 or raw_frame_1 is None:
                    if not files1 or not frame_counter:
                        monitor1.had_observation_gap = True
                        st.session_state["last_frame_rgb_1"] = None
                        st.session_state["camera_error"] = "Поток КОИБ-1 прерван или не содержит доступных кадров."
                    st.session_state["running"] = False
                    break

            if cluster_role == "Узел-камера" and node_proc_mode == "host_ai" and lan_client is not None:
                mean_b, std_d = compute_frame_health(raw_frame_1)
                anon_1 = anonymize_frame(
                    raw_frame_1,
                    pixel_width=cfg1.pixel_width,
                    silhouette_mode=cfg1.silhouette_mode,
                )
                del raw_frame_1
                if frame_counter % 3 == 0:
                    ok_send, cmds, _ = lan_client.send_pixelated_frame(
                        anon_1, ts_sec_1, mean_b, std_d, cfg1
                    )
                    if ok_send and "reset" in cmds:
                        monitor1 = KoibMonitor(config=cfg1)
                        st.session_state["monitor1"] = monitor1
                preview_bgr = monitor1.draw_overlay(anon_1, [], {}, ts_sec_1)
                annotated_rgb_1 = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
                st.session_state["last_frame_rgb_1"] = annotated_rgb_1
                video_placeholder_1.image(
                    annotated_rgb_1,
                    channels="RGB",
                    width="stretch",
                    alt="Обезличенный кадр узла-камеры, передаваемый на Хост",
                )
                dual_sum_live = None
            elif not is_dual_mode:
                annotated_rgb_1, _, _ = _process_single_frame(
                    raw_frame_1, ts_sec_1, monitor1, model1, conf_threshold
                )
                del raw_frame_1
                st.session_state["last_frame_rgb_1"] = annotated_rgb_1
                video_placeholder_1.image(
                    annotated_rgb_1,
                    channels="RGB",
                    width="stretch",
                    alt="Текущий обезличенный видеопоток КОИБ-1 с зоной ROI и таймерами",
                )
                dual_sum_live = None
                if cluster_role == "Узел-камера" and lan_client is not None and frame_counter % 5 == 0:
                    prev_bgr = cv2.cvtColor(annotated_rgb_1, cv2.COLOR_RGB2BGR)
                    ok_tel, cmds = lan_client.send_telemetry(monitor1, preview_bgr=prev_bgr)
                    if ok_tel:
                        if "calibrate_zero" in cmds:
                            monitor1.start_calibration()
                        if "reset" in cmds:
                            monitor1 = KoibMonitor(config=cfg1)
                            st.session_state["monitor1"] = monitor1
                            lan_client.reset_cursors()
            elif src2_mode == "Общая камера 1 (ROI-2)":
                shared_health = compute_frame_health(raw_frame_1)
                shared_anon = anonymize_frame(
                    raw_frame_1,
                    pixel_width=cfg1.pixel_width,
                    silhouette_mode=cfg1.silhouette_mode,
                )
                annotated_rgb_1, dwells1, shared_dets = _process_single_frame(
                    raw_frame_1,
                    ts_sec_1,
                    monitor1,
                    model1,
                    conf_threshold,
                    precomputed_anon=shared_anon,
                    precomputed_health=shared_health,
                    other_roi_active=not monitor2.calibrator.is_calibrating,
                )
                annotated_rgb_2, dwells2, _ = _process_single_frame(
                    raw_frame_1,
                    ts_sec_1,
                    monitor2,
                    model2 or model1,
                    conf_threshold,
                    precomputed_detections=shared_dets,
                    precomputed_detector_ok=monitor1.person_detector_available,
                    precomputed_anon=shared_anon,
                    precomputed_health=shared_health,
                )
                del raw_frame_1

                st.session_state["last_frame_rgb_1"] = annotated_rgb_1
                st.session_state["last_frame_rgb_2"] = annotated_rgb_2
                video_placeholder_1.image(
                    annotated_rgb_1,
                    channels="RGB",
                    width="stretch",
                    alt="Текущий обезличенный видеопоток КОИБ-1 с зоной ROI и таймерами",
                )
                if video_placeholder_2 is not None:
                    video_placeholder_2.image(
                        annotated_rgb_2,
                        channels="RGB",
                        width="stretch",
                        alt="Текущий обезличенный видеопоток КОИБ-2 с зоной ROI и таймерами",
                    )
                dual_sum_live = coordinator.evaluate(
                    ts_sec_1, monitor1, monitor2, dwells1, dwells2
                )
            else:
                if file_pair is None:
                    ok2, raw_frame_2, ts_sec_2 = source2.read()
                    if not ok2 or raw_frame_2 is None:
                        monitor2.had_observation_gap = True
                        st.session_state["last_frame_rgb_2"] = None
                        st.session_state["camera_error"] = "Поток КОИБ-2 прерван. Совместное наблюдение остановлено; показатели не считаются полными."
                        st.session_state["running"] = False
                        break
                if raw_frame_1 is not None:
                    annotated_rgb_1, dwells1, _ = _process_single_frame(raw_frame_1, ts_sec_1, monitor1, model1, conf_threshold)
                    st.session_state["last_frame_rgb_1"] = annotated_rgb_1
                    video_placeholder_1.image(annotated_rgb_1, channels="RGB", width="stretch", alt="Обезличенный поток КОИБ-1")
                    del raw_frame_1
                if raw_frame_2 is not None:
                    annotated_rgb_2, dwells2, _ = _process_single_frame(raw_frame_2, ts_sec_2, monitor2, model2, conf_threshold)
                    st.session_state["last_frame_rgb_2"] = annotated_rgb_2
                    if video_placeholder_2 is not None:
                        video_placeholder_2.image(annotated_rgb_2, channels="RGB", width="stretch", alt="Обезличенный поток КОИБ-2")
                    del raw_frame_2
                dual_sum_live = coordinator.evaluate(
                    max(ts_sec_1, ts_sec_2), monitor1, monitor2, dwells1, dwells2
                )

            if frame_counter % 3 == 0:
                if lan_hub is not None and lan_hub.is_running:
                    lan_hub.check_cluster_anomalies(
                        local_occluded=monitor1.is_currently_occluded,
                        timestamp_sec=ts_sec_1,
                        use_wall_clock=cfg1.use_wall_clock_for_log,
                    )
                remote_app_live = (
                    lan_hub.total_remote_approaches()
                    if lan_hub is not None and lan_hub.is_running
                    else 0
                )
                observed_now = (
                    dual_sum_live.combined_approaches
                    if dual_sum_live is not None
                    else monitor1.total_approaches
                ) + remote_app_live
                rec_live = calculate_reconciliation(
                    observed_approaches=observed_now,
                    protocol_ballots=protocol_ballots,
                    ballots_per_voter=ballots_per_voter,
                    observation_complete=(monitor1.observation_complete and (not is_dual_mode or monitor2.observation_complete)
                                      and (lan_hub is None or not lan_hub.is_running or lan_hub.remote_observation_complete())),
                )
                render_analytics_panel(
                    metrics_placeholder,
                    status_placeholder,
                    table_placeholder,
                    log_placeholder,
                    nodes_placeholder,
                    monitor1,
                    monitor2 if is_dual_mode else None,
                    coordinator if is_dual_mode else None,
                    dual_sum_live,
                    rec_live,
                    is_dual_mode=is_dual_mode,
                    lan_hub=lan_hub,
                )

            frame_counter += 1
            if src1_mode == "Веб-камера":
                time.sleep(0.01)

    except (VideoInputError, cv2.error) as error:
        monitor1.had_observation_gap = True
        if is_dual_mode:
            monitor2.had_observation_gap = True
        st.session_state["running"] = False
        st.session_state["last_frame_rgb_1"] = st.session_state["last_frame_rgb_2"] = None
        st.session_state["camera_error"] = str(error) if isinstance(error, VideoInputError) else "Ошибка захвата или обработки кадра OpenCV. Проверьте источник."
    finally:
        opened.close()

    if not st.session_state["running"]:
        st.rerun()


if __name__ == "__main__":
    main()
