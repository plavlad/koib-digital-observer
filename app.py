"""«Цифровой наблюдатель КОИБ» — веб-приложение ИИ-мониторинга с Privacy by Design."""

from __future__ import annotations

import time

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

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
from core.video_source import InMemoryVideoSource, WebcamSource

st.set_page_config(
    page_title="Цифровой наблюдатель КОИБ",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_yolo_model(slot: str = "cam1") -> YOLO:
    """Load an independent YOLOv8n instance per camera slot for separate tracker state."""
    _ = slot
    return YOLO("yolov8n.pt")


def reset_tracker_state(model: YOLO) -> None:
    """Clear Ultralytics persist=True tracker predictor so IDs restart cleanly."""
    if hasattr(model, "predictor"):
        model.predictor = None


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
        state = "занята" if res.is_occupied else "пусто"
        return f"Δ {res.roi_diff_pct:.1f}% ({state})"
    return "Ожидает калибровки"


def _process_single_frame(
    raw_frame: np.ndarray,
    ts_sec: float,
    monitor: KoibMonitor,
    model: YOLO,
    conf_threshold: float,
    precomputed_detections: list[Detection] | None = None,
    precomputed_anon: np.ndarray | None = None,
    precomputed_health: tuple[float, float] | None = None,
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
    if precomputed_detections is not None:
        detections = precomputed_detections
    elif baseline_res.is_calibrating:
        detections = []
    else:
        results = model.track(
            anon_frame,
            persist=True,
            classes=[0],
            tracker="bytetrack.yaml",
            conf=conf_threshold,
            verbose=False,
        )
        detections = extract_detections(results)

    active_dwells = monitor.update(
        timestamp_sec=ts_sec,
        frame_w=w,
        frame_h=h,
        detections=detections,
        mean_brightness=mean_brightness,
        std_dev=std_dev,
        baseline_result=baseline_res,
        anon_frame_bgr=anon_frame,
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
    monitor1: KoibMonitor,
    monitor2: KoibMonitor | None,
    coordinator: DualKoibCoordinator | None,
    dual_summary: DualKoibSummary | None,
    reconciliation: ReconciliationResult,
    is_dual_mode: bool,
) -> None:
    """Render live KPIs, zero-baseline telemetry, cross-camera link banner, event table, and activity log."""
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

    full_events = build_full_events(events, reconciliation, last_tc)

    with metrics_placeholder.container():
        if is_dual_mode and monitor2 is not None and dual_summary is not None:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Подходы КОИБ-1", dual_summary.approaches_cam1)
            m2.metric("Подходы КОИБ-2", dual_summary.approaches_cam2)
            m3.metric("Итого подходов", dual_summary.combined_approaches)
            m4.metric("Зафиксировано аномалий", len(full_events))
            m5.metric("Расчётная явка", f"{reconciliation.expected_voters:.1f}")
            st.caption(
                f"Калибровка «ноль»: **КОИБ-1:** {_baseline_status_text(monitor1)} | "
                f"**КОИБ-2:** {_baseline_status_text(monitor2)} | "
                f"Силуэтов в ОЗУ (TTL {monitor1.config.appearance_ttl_min} мин): "
                f"{monitor1.appearance_memory.active_cluster_count + monitor2.appearance_memory.active_cluster_count}"
            )
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Всего подходов к КОИБ", monitor1.total_approaches)
            m2.metric("Зафиксировано аномалий", len(full_events))
            diff_val = (
                f"{monitor1.last_baseline_result.roi_diff_pct:.1f}%"
                if monitor1.last_baseline_result is not None
                and monitor1.last_baseline_result.is_calibrated
                else "—"
            )
            m3.metric("Отклонение от нуля", diff_val)
            m4.metric("Расчётная явка", f"{reconciliation.expected_voters:.1f}")
            st.caption(
                f"Калибровка «ноль»: **{_baseline_status_text(monitor1)}** | "
                f"Силуэтов в ОЗУ (TTL {monitor1.config.appearance_ttl_min} мин): "
                f"{monitor1.appearance_memory.active_cluster_count}"
            )

    with status_placeholder.container():
        if is_dual_mode and dual_summary is not None:
            link_msg = f"**Связка камер:** {dual_summary.link_status_label}"
            if dual_summary.link_status_level == "critical":
                st.error(link_msg)
            elif dual_summary.link_status_level == "warning":
                st.warning(link_msg)
            elif dual_summary.link_status_level == "ok":
                st.success(link_msg)
            else:
                st.info(link_msg)

        rec_msg = (
            f"**Статус сверки явки:** {reconciliation.status_label} "
            f"(подходов: {reconciliation.observed_approaches}, "
            f"ожидалось: {reconciliation.expected_voters:.1f})"
        )
        if reconciliation.level == "critical":
            st.error(rec_msg)
        elif reconciliation.level == "warning":
            st.warning(rec_msg)
        elif reconciliation.level == "ok":
            st.success(rec_msg)
        else:
            st.info(rec_msg)

    with table_placeholder.container():
        st.subheader("Журнал аномалий (обезличенный)")
        df = events_to_dataframe(full_events)
        if df.empty:
            st.caption("Аномалии пока не зафиксированы.")
        else:
            st.dataframe(df, width="stretch", hide_index=True)

    with log_placeholder.container():
        st.subheader("📜 Общий лог активности")
        recent_entries = activity_entries[-40:]
        st.code(format_activity_log_text(recent_entries), language=None)


def _open_webcam_or_error(camera_index: int, label: str) -> WebcamSource | None:
    src = WebcamSource(camera_index=camera_index)
    if not src.is_opened():
        src.release()
        st.session_state["running"] = False
        st.session_state["camera_error"] = (
            f"Не удалось открыть веб-камеру {label} (индекс {camera_index}). "
            "На macOS запускайте приложение командой `python run.py` (она запрашивает "
            "доступ к камере на главном потоке macOS до старта Streamlit) и проверьте: "
            "«Системные настройки → Конфиденциальность и безопасность → Камера» для терминала/IDE."
        )
        return None
    return src


def main() -> None:
    """Run the KOIB Digital Observer Streamlit application."""
    init_session_state()

    st.title("🛡️ Цифровой наблюдатель КОИБ")
    st.caption(
        "Локальный ИИ-мониторинг аномалий в зоне КОИБ с архитектурой Privacy by Design: "
        "калибровка пустой сцены («ноль»), связка до двух камер и обработка строго в ОЗУ."
    )

    # --- Sidebar configuration ---
    with st.sidebar:
        st.header("⚙️ Настройки мониторинга")

        st.subheader("1. Режим камер и источники")
        cam_mode = st.radio(
            "Конфигурация камер",
            options=[
                "1 камера (КОИБ-1)",
                "2 камеры (связка КОИБ-1 + КОИБ-2)",
            ],
            index=0,
        )
        is_dual_mode = cam_mode == "2 камеры (связка КОИБ-1 + КОИБ-2)"

        link_mode = "two_koibs"
        if is_dual_mode:
            link_mode_label = st.radio(
                "Режим связки камер",
                options=[
                    "Два КОИБа на участке (КОИБ-1 + КОИБ-2)",
                    "Два ракурса одного КОИБ (кросс-верификация)",
                ],
                index=0,
            )
            link_mode = (
                "two_koibs"
                if link_mode_label.startswith("Два КОИБа")
                else "dual_angle"
            )

        src1_mode = st.radio(
            "Источник КОИБ-1",
            options=[
                "Веб-камера (живая демонстрация)",
                "Локальный видеофайл (.mp4, .avi)",
            ],
            index=0,
            key="src1_mode",
        )
        cam1_index = 0
        uploaded_file_1 = None
        if src1_mode == "Веб-камера (живая демонстрация)":
            cam1_index = int(
                st.number_input(
                    "Индекс камеры КОИБ-1",
                    min_value=0,
                    max_value=10,
                    value=0,
                    step=1,
                )
            )
            src1_label = f"КОИБ-1: Веб-камера #{cam1_index}"
        else:
            uploaded_file_1 = st.file_uploader(
                "Видеофайл КОИБ-1 (.mp4, .avi)",
                type=["mp4", "avi"],
                key="upload_1",
            )
            src1_label = (
                f"КОИБ-1: {uploaded_file_1.name}"
                if uploaded_file_1 is not None
                else "КОИБ-1: файл не выбран"
            )

        src2_mode = "Общая камера 1 (вторая ROI-зона в кадре)"
        cam2_index = 1
        uploaded_file_2 = None
        if is_dual_mode:
            src2_mode = st.radio(
                "Источник КОИБ-2",
                options=[
                    "Общая камера 1 (вторая ROI-зона в кадре)",
                    "Веб-камера (индекс 1+)",
                    "Локальный видеофайл (.mp4, .avi)",
                ],
                index=0,
                key="src2_mode",
            )
            if src2_mode == "Общая камера 1 (вторая ROI-зона в кадре)":
                src2_label = "КОИБ-2: Общий поток (ROI-2)"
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
                src2_label = f"КОИБ-2: Веб-камера #{cam2_index}"
            else:
                uploaded_file_2 = st.file_uploader(
                    "Видеофайл КОИБ-2 (.mp4, .avi)",
                    type=["mp4", "avi"],
                    key="upload_2",
                )
                src2_label = (
                    f"КОИБ-2: {uploaded_file_2.name}"
                    if uploaded_file_2 is not None
                    else "КОИБ-2: файл не выбран"
                )
            st.session_state["source_label"] = f"{src1_label} | {src2_label}"
        else:
            st.session_state["source_label"] = src1_label

        st.divider()
        st.subheader("2. Калибровка пустой сцены («ноль»)")
        auto_calibrate = st.toggle(
            "Автокалибровка пустой сцены при старте",
            value=True,
            help="Первые секунды после старта система запоминает пустую кабинку/зону как «ноль».",
        )
        calib_duration = st.slider(
            "Длительность калибровки (сек)",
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
            help="Если доля изменённых пикселей в ROI превышает порог, зона считается занятой.",
        )
        baseline_px_thresh = st.slider(
            "Чувствительность пикселей (Δ яркости)",
            min_value=10,
            max_value=60,
            value=22,
            step=2,
        )
        show_diff_overlay = st.toggle(
            "Показать маску отклонения от нуля",
            value=False,
        )
        ignore_lighting_changes = st.toggle(
            "Игнорировать изменение света (только объекты)",
            value=True,
            help="Нормализация освещённости + структурная фильтрация, чтобы не реагировать на включение/смену света.",
        )
        booth1_label = st.text_input(
            "Название кабинки / КОИБ-1",
            value="кабинка 1",
        ).strip() or "кабинка 1"
        booth2_label = "кабинка 2"
        if is_dual_mode:
            booth2_label = st.text_input(
                "Название кабинки / КОИБ-2",
                value="кабинка 2",
            ).strip() or "кабинка 2"

        st.divider()
        st.subheader("3. Privacy by Design")
        pixel_width = st.slider(
            "Разрешение даунскейлинга (ширина, px)",
            min_value=64,
            max_value=200,
            value=160,
            step=16,
        )
        approx_h = int(round(pixel_width * 3 / 4))
        st.caption(f"Эффективная сетка (4:3): **{pixel_width}×{approx_h} px**")

        silhouette_mode = st.toggle(
            "Только силуэты / ЧБ",
            value=False,
            help="Перевод в оттенки серого + сильное размытие на низком разрешении.",
        )
        st.info(
            "🔒 Кадры, эталоны и видеофайлы обрабатываются **строго в ОЗУ** "
            "и никогда не сохраняются на диск."
        )

        st.divider()
        st.subheader("4. Зоны КОИБ (ROI, % от кадра)")
        shared_cam_2 = is_dual_mode and src2_mode == "Общая камера 1 (вторая ROI-зона в кадре)"
        if not is_dual_mode:
            roi1_x = st.slider("Позиция X (%)", 0, 90, 25, step=1, key="r1_x")
            roi1_y = st.slider("Позиция Y (%)", 0, 90, 20, step=1, key="r1_y")
            roi1_w = st.slider("Ширина (%)", 10, 100 - roi1_x, min(50, 100 - roi1_x), step=1, key="r1_w")
            roi1_h = st.slider("Высота (%)", 10, 100 - roi1_y, min(65, 100 - roi1_y), step=1, key="r1_h")
            roi2_x, roi2_y, roi2_w, roi2_h = 53, 20, 42, 65
        else:
            def_x1 = 5 if shared_cam_2 else 25
            def_w1 = 42 if shared_cam_2 else 50
            with st.expander("ROI КОИБ-1 (%)", expanded=True):
                roi1_x = st.slider("КОИБ-1 X (%)", 0, 90, def_x1, step=1, key="r1_d_x")
                roi1_y = st.slider("КОИБ-1 Y (%)", 0, 90, 20, step=1, key="r1_d_y")
                roi1_w = st.slider("КОИБ-1 Ширина (%)", 10, 100 - roi1_x, min(def_w1, 100 - roi1_x), step=1, key="r1_d_w")
                roi1_h = st.slider("КОИБ-1 Высота (%)", 10, 100 - roi1_y, min(65, 100 - roi1_y), step=1, key="r1_d_h")

            def_x2 = 53 if shared_cam_2 else 25
            def_w2 = 42 if shared_cam_2 else 50
            with st.expander("ROI КОИБ-2 (%)", expanded=True):
                roi2_x = st.slider("КОИБ-2 X (%)", 0, 90, def_x2, step=1, key="r2_d_x")
                roi2_y = st.slider("КОИБ-2 Y (%)", 0, 90, 20, step=1, key="r2_d_y")
                roi2_w = st.slider("КОИБ-2 Ширина (%)", 10, 100 - roi2_x, min(def_w2, 100 - roi2_x), step=1, key="r2_d_w")
                roi2_h = st.slider("КОИБ-2 Высота (%)", 10, 100 - roi2_y, min(65, 100 - roi2_y), step=1, key="r2_d_h")

        st.divider()
        st.subheader("5. Пороги аномалий")
        dwell_threshold = st.slider(
            "Аномалия 1: задержка у КОИБ (сек)",
            min_value=3,
            max_value=60,
            value=15,
            step=1,
        )
        enable_appearance_check = st.toggle(
            "Повторный силуэт одежды/роста (ОЗУ, без лиц)",
            value=True,
            help="Хранит грубый вектор цвета одежды и пропорций роста в ОЗУ (без головы/лица) для выявления повторных заходов.",
        )
        if enable_appearance_check and silhouette_mode:
            st.caption(
                "⚠️ В режиме «Только силуэты / ЧБ» цвет одежды недоступен — "
                "проверка повторного силуэта временно отключена."
            )
        appearance_repeat_threshold = st.slider(
            "Порог повторных подходов силуэта (раз)",
            min_value=2,
            max_value=6,
            value=3,
            step=1,
        )
        appearance_ttl_min = st.slider(
            "Время хранения силуэта в ОЗУ (TTL, мин)",
            min_value=1,
            max_value=30,
            value=10,
            step=1,
        )
        with st.expander("Параметры перекрытия камеры и детекции"):
            occlusion_duration = st.slider(
                "Аномалия 2: длительность перекрытия (сек)",
                min_value=1.0,
                max_value=15.0,
                value=3.0,
                step=0.5,
            )
            brightness_threshold = st.slider(
                "Минимальная средняя яркость (0–255)",
                min_value=5,
                max_value=80,
                value=25,
                step=1,
            )
            std_threshold = st.slider(
                "Минимальное СКО пикселей (контраст)",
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
            appearance_similarity_threshold = st.slider(
                "Порог сходства одежды/роста",
                min_value=0.60,
                max_value=0.95,
                value=0.78,
                step=0.02,
            )

        st.divider()
        st.subheader("6. Сверка явки (Аномалия 3)")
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
        enable_appearance_check=bool(enable_appearance_check),
        appearance_ttl_min=int(appearance_ttl_min),
        appearance_repeat_threshold=int(appearance_repeat_threshold),
        appearance_similarity_threshold=float(appearance_similarity_threshold),
    )

    cfg1 = MonitorConfig(
        roi_x_pct=float(roi1_x),
        roi_y_pct=float(roi1_y),
        roi_w_pct=float(roi1_w),
        roi_h_pct=float(roi1_h),
        camera_name="КОИБ-1",
        booth_label=booth1_label,
        use_wall_clock_for_log=(src1_mode == "Веб-камера (живая демонстрация)"),
        **common_kwargs,
    )
    use_wall_2 = (
        src1_mode == "Веб-камера (живая демонстрация)"
        if src2_mode == "Общая камера 1 (вторая ROI-зона в кадре)"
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

    model1 = load_yolo_model("cam1")
    model2 = load_yolo_model("cam2") if is_dual_mode else None

    # --- Top controls bar ---
    ctrl1, ctrl2, ctrl3, ctrl4, _ = st.columns([1.4, 1.1, 1.5, 1.3, 2.7])
    if ctrl1.button("▶ Запустить мониторинг", type="primary", width="stretch"):
        st.session_state["camera_error"] = None
        st.session_state["running"] = True
        reset_tracker_state(model1)
        if model2 is not None:
            reset_tracker_state(model2)
        if auto_calibrate and not monitor1.calibrator.is_calibrated:
            monitor1.start_calibration()
        if is_dual_mode and auto_calibrate and not monitor2.calibrator.is_calibrated:
            monitor2.start_calibration()
    if ctrl2.button("⏹ Остановить", width="stretch"):
        st.session_state["running"] = False
    if ctrl3.button("🎯 Калибровать «ноль»", width="stretch"):
        monitor1.start_calibration()
        if is_dual_mode:
            monitor2.start_calibration()
    if ctrl4.button("🔄 Сбросить сессию", width="stretch"):
        st.session_state["running"] = False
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
        st.rerun()

    # --- Workspace layout ---
    if is_dual_mode:
        vcol1, vcol2 = st.columns(2, gap="medium")
        with vcol1:
            st.subheader("КОИБ-1 (Privacy by Design)")
            video_placeholder_1 = st.empty()
        with vcol2:
            st.subheader("КОИБ-2 (Privacy by Design)")
            video_placeholder_2 = st.empty()
        if st.session_state.get("camera_error"):
            st.error(st.session_state["camera_error"])

        st.subheader("Оперативная аналитика и связка камер")
        metrics_placeholder = st.empty()
        status_placeholder = st.empty()
        table_placeholder = st.empty()
        log_placeholder = st.empty()
        export_placeholder = st.empty()
    else:
        left_col, right_col = st.columns([1.25, 1.0], gap="large")
        with left_col:
            st.subheader("Видеопоток (Privacy by Design)")
            video_placeholder_1 = st.empty()
            video_placeholder_2 = None
            if st.session_state.get("camera_error"):
                st.error(st.session_state["camera_error"])
        with right_col:
            st.subheader("Оперативная аналитика и сверка")
            metrics_placeholder = st.empty()
            status_placeholder = st.empty()
            table_placeholder = st.empty()
            log_placeholder = st.empty()
            export_placeholder = st.empty()

    def build_summary_and_reconciliation() -> tuple[DualKoibSummary | None, ReconciliationResult, dict]:
        if is_dual_mode:
            dual_sum = coordinator.evaluate(
                timestamp_sec=max(monitor1.last_timestamp_sec, monitor2.last_timestamp_sec),
                monitor1=monitor1,
                monitor2=monitor2,
                active_dwells1={},
                active_dwells2={},
            )
            observed = dual_sum.combined_approaches
            last_tc = format_timecode(
                max(monitor1.last_timestamp_sec, monitor2.last_timestamp_sec)
            )
            rec = calculate_reconciliation(
                observed_approaches=observed,
                protocol_ballots=protocol_ballots,
                ballots_per_voter=ballots_per_voter,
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
                "approaches_cam1": dual_sum.approaches_cam1,
                "approaches_cam2": dual_sum.approaches_cam2,
                "link_status": dual_sum.link_status_label,
                "protocol_ballots": protocol_ballots,
                "ballots_per_voter": ballots_per_voter,
                "last_timecode": last_tc,
            }
            return dual_sum, rec, summary

        observed = monitor1.total_approaches
        last_tc = format_timecode(monitor1.last_timestamp_sec)
        rec = calculate_reconciliation(
            observed_approaches=observed,
            protocol_ballots=protocol_ballots,
            ballots_per_voter=ballots_per_voter,
        )
        summary = {
            "source_name": st.session_state["source_label"],
            "camera_mode": "1 камера (КОИБ-1)",
            "calibration_status": _baseline_status_text(monitor1),
            "approaches": observed,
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
        monitor1,
        monitor2 if is_dual_mode else None,
        coordinator if is_dual_mode else None,
        dual_summary,
        reconciliation,
        is_dual_mode=is_dual_mode,
    )

    def render_export_buttons() -> None:
        _, rec_now, summary_now = build_summary_and_reconciliation()
        if is_dual_mode:
            ev_now = coordinator.merged_events(monitor1, monitor2)
            log_now = coordinator.merged_activity_log(monitor1, monitor2)
        else:
            ev_now = monitor1.events
            log_now = monitor1.activity_log
        csv_bytes = generate_csv_report(summary_now, ev_now, rec_now)
        txt_bytes = generate_txt_report(
            summary_now, ev_now, rec_now, activity_log=log_now
        )
        log_bytes = format_activity_log_text(log_now).encode("utf-8")

        with export_placeholder.container():
            st.divider()
            dl1, dl2, dl3 = st.columns(3)
            dl1.download_button(
                label="📥 Акт видеоаналитики (.csv)",
                data=csv_bytes,
                file_name="koib_analytics_act.csv",
                mime="text/csv",
                width="stretch",
            )
            dl2.download_button(
                label="📄 Акт видеоаналитики (.txt)",
                data=txt_bytes,
                file_name="koib_analytics_act.txt",
                mime="text/plain",
                width="stretch",
            )
            dl3.download_button(
                label="📜 Скачать общий лог (.txt)",
                data=log_bytes,
                file_name="koib_activity_log.txt",
                mime="text/plain",
                width="stretch",
            )

    if not st.session_state["running"]:
        if st.session_state["last_frame_rgb_1"] is not None:
            video_placeholder_1.image(
                st.session_state["last_frame_rgb_1"],
                channels="RGB",
                width="stretch",
            )
        else:
            video_placeholder_1.info(
                "Нажмите **«▶ Запустить мониторинг»** (оставьте зону КОИБ пустой на первые "
                f"{calib_duration:.1f} с для калибровки «нуля»)."
            )
        if is_dual_mode and video_placeholder_2 is not None:
            if st.session_state["last_frame_rgb_2"] is not None:
                video_placeholder_2.image(
                    st.session_state["last_frame_rgb_2"],
                    channels="RGB",
                    width="stretch",
                )
            else:
                video_placeholder_2.info("Ожидание второго потока КОИБ-2.")
        render_export_buttons()
        return

    # --- Active inference loop ---
    source1 = None
    source2 = None
    try:
        if src1_mode == "Веб-камера (живая демонстрация)":
            source1 = _open_webcam_or_error(cam1_index, "КОИБ-1")
            if source1 is None:
                st.rerun()
        else:
            if uploaded_file_1 is None:
                st.session_state["running"] = False
                video_placeholder_1.warning(
                    "Сначала загрузите локальный видеофайл КОИБ-1 (.mp4 или .avi)."
                )
                render_export_buttons()
                return
            source1 = InMemoryVideoSource(uploaded_file_1.getvalue())

        if is_dual_mode and src2_mode != "Общая камера 1 (вторая ROI-зона в кадре)":
            if src2_mode == "Веб-камера (индекс 1+)":
                source2 = _open_webcam_or_error(cam2_index, "КОИБ-2")
                if source2 is None:
                    st.rerun()
            else:
                if uploaded_file_2 is None:
                    st.session_state["running"] = False
                    if video_placeholder_2 is not None:
                        video_placeholder_2.warning(
                            "Сначала загрузите локальный видеофайл КОИБ-2 (.mp4 или .avi)."
                        )
                    render_export_buttons()
                    return
                source2 = InMemoryVideoSource(uploaded_file_2.getvalue())

        render_export_buttons()
        frame_counter = 0

        while st.session_state["running"]:
            ok1, raw_frame_1, ts_sec_1 = source1.read()
            if not ok1 or raw_frame_1 is None:
                if src1_mode == "Веб-камера (живая демонстрация)":
                    st.session_state["camera_error"] = (
                        "Поток с веб-камеры КОИБ-1 прерван или не вернул кадр."
                    )
                st.session_state["running"] = False
                break

            if not is_dual_mode:
                annotated_rgb_1, _, _ = _process_single_frame(
                    raw_frame_1, ts_sec_1, monitor1, model1, conf_threshold
                )
                del raw_frame_1
                st.session_state["last_frame_rgb_1"] = annotated_rgb_1
                video_placeholder_1.image(
                    annotated_rgb_1, channels="RGB", width="stretch"
                )
                dual_sum_live = None
            elif src2_mode == "Общая камера 1 (вторая ROI-зона в кадре)":
                # Share anonymized frame and YOLO track detections across both KOIB ROIs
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
                )
                annotated_rgb_2, dwells2, _ = _process_single_frame(
                    raw_frame_1,
                    ts_sec_1,
                    monitor2,
                    model2 or model1,
                    conf_threshold,
                    precomputed_detections=shared_dets,
                    precomputed_anon=shared_anon,
                    precomputed_health=shared_health,
                )
                del raw_frame_1

                st.session_state["last_frame_rgb_1"] = annotated_rgb_1
                st.session_state["last_frame_rgb_2"] = annotated_rgb_2
                video_placeholder_1.image(
                    annotated_rgb_1, channels="RGB", width="stretch"
                )
                if video_placeholder_2 is not None:
                    video_placeholder_2.image(
                        annotated_rgb_2, channels="RGB", width="stretch"
                    )
                dual_sum_live = coordinator.evaluate(
                    ts_sec_1, monitor1, monitor2, dwells1, dwells2
                )
            else:
                assert source2 is not None and model2 is not None
                ok2, raw_frame_2, ts_sec_2 = source2.read()
                annotated_rgb_1, dwells1, _ = _process_single_frame(
                    raw_frame_1, ts_sec_1, monitor1, model1, conf_threshold
                )
                del raw_frame_1
                st.session_state["last_frame_rgb_1"] = annotated_rgb_1
                video_placeholder_1.image(
                    annotated_rgb_1, channels="RGB", width="stretch"
                )

                if ok2 and raw_frame_2 is not None:
                    annotated_rgb_2, dwells2, _ = _process_single_frame(
                        raw_frame_2, ts_sec_2, monitor2, model2, conf_threshold
                    )
                    del raw_frame_2
                    st.session_state["last_frame_rgb_2"] = annotated_rgb_2
                    if video_placeholder_2 is not None:
                        video_placeholder_2.image(
                            annotated_rgb_2, channels="RGB", width="stretch"
                        )
                else:
                    dwells2 = {}
                    ts_sec_2 = ts_sec_1

                dual_sum_live = coordinator.evaluate(
                    max(ts_sec_1, ts_sec_2), monitor1, monitor2, dwells1, dwells2
                )

            if frame_counter % 3 == 0:
                observed_now = (
                    dual_sum_live.combined_approaches
                    if dual_sum_live is not None
                    else monitor1.total_approaches
                )
                rec_live = calculate_reconciliation(
                    observed_approaches=observed_now,
                    protocol_ballots=protocol_ballots,
                    ballots_per_voter=ballots_per_voter,
                )
                render_analytics_panel(
                    metrics_placeholder,
                    status_placeholder,
                    table_placeholder,
                    log_placeholder,
                    monitor1,
                    monitor2 if is_dual_mode else None,
                    coordinator if is_dual_mode else None,
                    dual_sum_live,
                    rec_live,
                    is_dual_mode=is_dual_mode,
                )

            frame_counter += 1
            if src1_mode == "Веб-камера (живая демонстрация)":
                time.sleep(0.01)

    finally:
        if source1 is not None:
            source1.release()
        if source2 is not None:
            source2.release()

    if not st.session_state["running"]:
        st.rerun()


if __name__ == "__main__":
    main()
