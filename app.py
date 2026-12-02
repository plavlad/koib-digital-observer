"""«Цифровой наблюдатель КОИБ» — веб-приложение ИИ-мониторинга с Privacy by Design."""

from __future__ import annotations

import time

import cv2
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
from core.privacy import anonymize_frame, compute_frame_health
from core.report import (
    build_full_events,
    events_to_dataframe,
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
def load_yolo_model() -> YOLO:
    """Load YOLOv8n once per Streamlit server process."""
    return YOLO("yolov8n.pt")


def reset_tracker_state(model: YOLO) -> None:
    """Clear Ultralytics persist=True tracker predictor so IDs restart cleanly."""
    if hasattr(model, "predictor"):
        model.predictor = None


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "monitor" not in st.session_state:
        st.session_state["monitor"] = KoibMonitor()
    if "running" not in st.session_state:
        st.session_state["running"] = False
    if "last_frame_rgb" not in st.session_state:
        st.session_state["last_frame_rgb"] = None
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


def render_right_panel(
    metrics_placeholder: st.delta_generator.DeltaGenerator,
    status_placeholder: st.delta_generator.DeltaGenerator,
    table_placeholder: st.delta_generator.DeltaGenerator,
    monitor: KoibMonitor,
    reconciliation: ReconciliationResult,
) -> None:
    """Render key KPIs, reconciliation banner, and anonymized event log."""
    last_tc = format_timecode(monitor.last_timestamp_sec)
    full_events = build_full_events(monitor.events, reconciliation, last_tc)

    with metrics_placeholder.container():
        m1, m2, m3 = st.columns(3)
        m1.metric("Всего подходов к КОИБ", len(monitor.unique_roi_ids))
        m2.metric("Зафиксировано аномалий", len(full_events))
        m3.metric("Расчётная явка", f"{reconciliation.expected_voters:.1f}")

    with status_placeholder.container():
        msg = (
            f"**Статус сверки явки:** {reconciliation.status_label} "
            f"(подходов: {reconciliation.observed_approaches}, "
            f"ожидалось: {reconciliation.expected_voters:.1f})"
        )
        if reconciliation.level == "critical":
            st.error(msg)
        elif reconciliation.level == "warning":
            st.warning(msg)
        elif reconciliation.level == "ok":
            st.success(msg)
        else:
            st.info(msg)

    with table_placeholder.container():
        st.subheader("Журнал событий (обезличенный)")
        df = events_to_dataframe(full_events)
        if df.empty:
            st.caption("События и аномалии пока не зафиксированы.")
        else:
            st.dataframe(df, width="stretch", hide_index=True)


def main() -> None:
    """Run the KOIB Digital Observer Streamlit application."""
    init_session_state()

    st.title("🛡️ Цифровой наблюдатель КОИБ")
    st.caption(
        "Локальный ИИ-мониторинг аномалий в зоне электронной урны (КОИБ) "
        "с архитектурой Privacy by Design — обработка строго в ОЗУ без записи кадров и ПДн."
    )

    # --- Sidebar configuration ---
    with st.sidebar:
        st.header("⚙️ Настройки мониторинга")

        st.subheader("1. Источник видео")
        source_mode = st.radio(
            "Выберите источник",
            options=[
                "Веб-камера (живая демонстрация)",
                "Локальный видеофайл (.mp4, .avi)",
            ],
            index=0,
        )

        camera_index = 0
        uploaded_file = None
        if source_mode == "Веб-камера (живая демонстрация)":
            camera_index = int(
                st.number_input(
                    "Индекс веб-камеры",
                    min_value=0,
                    max_value=10,
                    value=0,
                    step=1,
                )
            )
            st.session_state["source_label"] = f"Веб-камера (индекс {camera_index})"
        else:
            uploaded_file = st.file_uploader(
                "Загрузите видео (.mp4, .avi)",
                type=["mp4", "avi"],
            )
            st.session_state["source_label"] = (
                f"Видеофайл: {uploaded_file.name}"
                if uploaded_file is not None
                else "Видеофайл не выбран"
            )

        st.divider()
        st.subheader("2. Privacy by Design")
        pixel_width = st.slider(
            "Разрешение даунскейлинга (ширина, px)",
            min_value=64,
            max_value=200,
            value=160,
            step=16,
            help="Каждый кадр немедленно сжимается в ОЗУ до заданной ширины и обратно интерполируется.",
        )
        approx_h = int(round(pixel_width * 3 / 4))
        st.caption(f"Эффективная сетка пикселизации (4:3): **{pixel_width}×{approx_h} px**")

        silhouette_mode = st.toggle(
            "Только силуэты / ЧБ",
            value=False,
            help="Перевод в оттенки серого + сильное размытие на низком разрешении.",
        )
        st.info(
            "🔒 Кадры, скриншоты и видеофайлы **никогда не сохраняются на диск**. "
            "На выходе формируется только обезличенный текстовый отчёт."
        )

        st.divider()
        st.subheader("3. Зона КОИБ (ROI, % от кадра)")
        roi_x = st.slider("Позиция X (%)", 0, 90, 25, step=1)
        roi_y = st.slider("Позиция Y (%)", 0, 90, 20, step=1)
        roi_w = st.slider("Ширина (%)", 10, 100 - roi_x, min(50, 100 - roi_x), step=1)
        roi_h = st.slider("Высота (%)", 10, 100 - roi_y, min(65, 100 - roi_y), step=1)

        st.divider()
        st.subheader("4. Пороги аномалий")
        dwell_threshold = st.slider(
            "Аномалия 1: задержка у КОИБ (сек)",
            min_value=3,
            max_value=60,
            value=15,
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

        st.divider()
        st.subheader("5. Сверка явки (Аномалия 3)")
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

    config = MonitorConfig(
        roi_x_pct=float(roi_x),
        roi_y_pct=float(roi_y),
        roi_w_pct=float(roi_w),
        roi_h_pct=float(roi_h),
        dwell_threshold_sec=float(dwell_threshold),
        occlusion_duration_sec=float(occlusion_duration),
        brightness_threshold=float(brightness_threshold),
        std_threshold=float(std_threshold),
        pixel_width=int(pixel_width),
        silhouette_mode=bool(silhouette_mode),
    )

    monitor: KoibMonitor = st.session_state["monitor"]
    monitor.config = config

    model = load_yolo_model()

    # --- Top controls bar ---
    ctrl1, ctrl2, ctrl3, _ = st.columns([1.4, 1.2, 1.4, 4.0])
    if ctrl1.button("▶ Запустить мониторинг", type="primary", width="stretch"):
        st.session_state["camera_error"] = None
        st.session_state["running"] = True
        reset_tracker_state(model)
    if ctrl2.button("⏹ Остановить", width="stretch"):
        st.session_state["running"] = False
    if ctrl3.button("🔄 Сбросить сессию", width="stretch"):
        st.session_state["running"] = False
        st.session_state["monitor"] = KoibMonitor(config=config)
        st.session_state["last_frame_rgb"] = None
        st.session_state["camera_error"] = None
        reset_tracker_state(model)
        st.rerun()

    # --- Two-column workspace ---
    left_col, right_col = st.columns([1.25, 1.0], gap="large")

    with left_col:
        st.subheader("Видеопоток (Privacy by Design)")
        video_placeholder = st.empty()
        if st.session_state.get("camera_error"):
            st.error(st.session_state["camera_error"])

    with right_col:
        st.subheader("Оперативная аналитика и сверка")
        metrics_placeholder = st.empty()
        status_placeholder = st.empty()
        table_placeholder = st.empty()
        export_placeholder = st.empty()

    reconciliation = calculate_reconciliation(
        observed_approaches=len(monitor.unique_roi_ids),
        protocol_ballots=protocol_ballots,
        ballots_per_voter=ballots_per_voter,
    )
    render_right_panel(
        metrics_placeholder,
        status_placeholder,
        table_placeholder,
        monitor,
        reconciliation,
    )

    # Render export buttons when idle or stopped
    def render_export_buttons() -> None:
        rec_now = calculate_reconciliation(
            observed_approaches=len(monitor.unique_roi_ids),
            protocol_ballots=protocol_ballots,
            ballots_per_voter=ballots_per_voter,
        )
        summary = {
            "source_name": st.session_state["source_label"],
            "approaches": len(monitor.unique_roi_ids),
            "protocol_ballots": protocol_ballots,
            "ballots_per_voter": ballots_per_voter,
            "last_timecode": format_timecode(monitor.last_timestamp_sec),
        }
        csv_bytes = generate_csv_report(summary, monitor.events, rec_now)
        txt_bytes = generate_txt_report(summary, monitor.events, rec_now)

        with export_placeholder.container():
            st.divider()
            dl1, dl2 = st.columns(2)
            dl1.download_button(
                label="📥 Скачать автоматизированный акт видеоаналитики (.csv)",
                data=csv_bytes,
                file_name="koib_analytics_act.csv",
                mime="text/csv",
                width="stretch",
            )
            dl2.download_button(
                label="📄 Скачать автоматизированный акт видеоаналитики (.txt)",
                data=txt_bytes,
                file_name="koib_analytics_act.txt",
                mime="text/plain",
                width="stretch",
            )

    if not st.session_state["running"]:
        if st.session_state["last_frame_rgb"] is not None:
            video_placeholder.image(
                st.session_state["last_frame_rgb"],
                channels="RGB",
                width="stretch",
            )
        else:
            video_placeholder.info(
                "Нажмите **«▶ Запустить мониторинг»**, чтобы начать обработку "
                "видеопотока с камеры или загруженного файла в оперативной памяти."
            )
        render_export_buttons()
        return

    # --- Active inference loop ---
    source = None
    try:
        if source_mode == "Веб-камера (живая демонстрация)":
            source = WebcamSource(camera_index=camera_index)
            if not source.is_opened():
                st.session_state["running"] = False
                st.session_state["camera_error"] = (
                    f"Не удалось открыть веб-камеру (индекс {camera_index}). "
                    "На macOS запускайте приложение командой `python run.py` (она запрашивает "
                    "доступ к камере на главном потоке macOS до старта Streamlit) и проверьте: "
                    "«Системные настройки → Конфиденциальность и безопасность → Камера» для терминала/IDE."
                )
                st.rerun()
        else:
            if uploaded_file is None:
                st.session_state["running"] = False
                video_placeholder.warning(
                    "Сначала загрузите локальный видеофайл (.mp4 или .avi) в боковой панели."
                )
                render_export_buttons()
                return
            source = InMemoryVideoSource(uploaded_file.getvalue())

        render_export_buttons()
        frame_counter = 0

        while st.session_state["running"]:
            ok, raw_frame, ts_sec = source.read()
            if not ok or raw_frame is None:
                if source_mode == "Веб-камера (живая демонстрация)":
                    st.session_state["camera_error"] = (
                        "Поток с веб-камеры прерван или не вернул кадр."
                    )
                st.session_state["running"] = False
                break

            # 1. Measure brightness & std on downscaled grayscale copy in RAM
            mean_brightness, std_dev = compute_frame_health(raw_frame)

            # 2. Immediately anonymize frame in RAM and drop raw frame reference
            anon_frame = anonymize_frame(
                raw_frame,
                pixel_width=config.pixel_width,
                silhouette_mode=config.silhouette_mode,
            )
            del raw_frame

            # 3. Run YOLOv8n tracking strictly on the anonymized frame (class 0 = person)
            h, w = anon_frame.shape[:2]
            results = model.track(
                anon_frame,
                persist=True,
                classes=[0],
                tracker="bytetrack.yaml",
                conf=conf_threshold,
                verbose=False,
            )
            detections = extract_detections(results)

            # 4. Update KOIB ROI dwell timers and anomaly triggers
            active_dwells = monitor.update(
                timestamp_sec=ts_sec,
                frame_w=w,
                frame_h=h,
                detections=detections,
                mean_brightness=mean_brightness,
                std_dev=std_dev,
            )

            # 5. Render anonymized frame with ROI and tracking HUD
            annotated_bgr = monitor.draw_overlay(
                anon_frame,
                detections=detections,
                active_dwells=active_dwells,
                timestamp_sec=ts_sec,
            )
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            st.session_state["last_frame_rgb"] = annotated_rgb

            video_placeholder.image(
                annotated_rgb,
                channels="RGB",
                width="stretch",
            )

            # Refresh right-column analytics smoothly
            if frame_counter % 3 == 0:
                rec_live = calculate_reconciliation(
                    observed_approaches=len(monitor.unique_roi_ids),
                    protocol_ballots=protocol_ballots,
                    ballots_per_voter=ballots_per_voter,
                )
                render_right_panel(
                    metrics_placeholder,
                    status_placeholder,
                    table_placeholder,
                    monitor,
                    rec_live,
                )

            frame_counter += 1
            if source_mode == "Веб-камера (живая демонстрация)":
                time.sleep(0.01)

    finally:
        if source is not None:
            source.release()

    # After video ends naturally, refresh page state to show final report & buttons
    if not st.session_state["running"]:
        st.rerun()


if __name__ == "__main__":
    main()
