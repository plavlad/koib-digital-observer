"""Technical analytics reports (.csv / .txt) without video frames."""

from __future__ import annotations

import io
from datetime import datetime, timezone

import pandas as pd

from core.monitor import ActivityLogEntry, AnomalyEvent, ReconciliationResult

REPORT_COLUMNS = [
    "Таймкод",
    "Камера",
    "Тип аномалии",
    "Объект",
    "Длительность (с)",
    "Описание",
]


PURPOSE_NOTE = (
    "Технические метки для ручной проверки. Это не официальный подсчёт голосов или явки, "
    "не протокол комиссии и не вывод о нарушении. Подход не доказывает голосование; "
    "видимый лист не подтверждает, что это бюллетень."
)
LINK_NOTE = (
    "ID трека или группы признаков действует только в контексте источника и сеанса; "
    "не идентифицирует человека и не связывает людей между камерами."
)
TIME_NOTE = (
    "Время формирования отчёта указано в UTC. Таймкоды относятся к своим источникам; "
    "они не подтверждают синхронизацию часов камер или узлов. Журнал активности может "
    "показывать часы устройства вместо таймкода — это зависит от настройки источника."
)
ORIGINS = {
    "local_camera": ("Локальная обработка кадра", "От начала локального потока"),
    "host_inference": ("Обработка кадра узла на хосте", "Таймкод, сообщённый узлом"),
    "edge_node": ("Телеметрия внешнего узла", "Метка времени узла, хостом не проверена"),
    "camera_comparison": ("Сопоставление камер", "Шкала анализа связки камер"),
    "cluster_comparison": ("Сопоставление узлов хостом", "Шкала наблюдения хоста"),
    "protocol_comparison": ("Расчёт по введённым данным и счётчику подходов", "Конец анализируемого интервала, не время отдельного события"),
}


def _provenance(event: AnomalyEvent) -> tuple[str, str]:
    return ORIGINS.get(event.evidence_origin, ("Источник не указан", "Не установлено"))


def format_activity_log_text(entries: list[ActivityLogEntry]) -> str:
    """Format chronological booth activity log entries as plain multi-line text."""
    if not entries:
        return "События входа/выхода пока не зафиксированы."
    return "\n".join(entry.message for entry in entries)


def build_full_events(
    events: list[AnomalyEvent],
    reconciliation: ReconciliationResult,
    last_timecode: str,
) -> list[AnomalyEvent]:
    """Combine live video anomalies with Anomaly 3 (turnout reconciliation discrepancy)."""
    combined = list(events)
    if reconciliation.level in ("warning", "critical"):
        combined.append(
            AnomalyEvent(
                timecode=last_timecode,
                timestamp_sec=0.0,
                anomaly_type="Метка проверки: расхождение введённых данных и числа подходов",
                evidence_origin="protocol_comparison",
                object_id="ПРОТОКОЛ КОИБ",
                duration_sec=0.0,
                details=(
                    f"{reconciliation.status_label}; "
                    f"расчётный ориентир={reconciliation.expected_voters:.1f}, "
                    f"зафиксировано подходов={reconciliation.observed_approaches}"
                ),
                camera_name="ПРОТОКОЛ КОИБ",
            )
        )
    return combined


def events_to_dataframe(events: list[AnomalyEvent]) -> pd.DataFrame:
    """Convert anonymized AnomalyEvent records into a display/export DataFrame."""
    if not events:
        return pd.DataFrame(columns=REPORT_COLUMNS)

    rows = [
        {
            "Таймкод": ev.timecode,
            "Камера": ev.camera_name,
            "Тип аномалии": ev.anomaly_type,
            "Объект": ev.object_id,
            "Длительность (с)": ev.duration_sec,
            "Описание": ev.details,
        }
        for ev in events
    ]
    return pd.DataFrame(rows, columns=REPORT_COLUMNS)


def generate_csv_report(
    summary: dict,
    events: list[AnomalyEvent],
    reconciliation: ReconciliationResult,
) -> bytes:
    """Generate a UTF-8 BOM CSV analytics act containing only anonymized telemetry."""
    last_tc = str(summary.get("last_timecode", "00:00:00"))
    full_events = build_full_events(events, reconciliation, last_tc)
    df = events_to_dataframe(full_events)
    # Keep the existing six CSV fields in order; append provenance columns.
    provenance = [_provenance(ev) for ev in full_events]
    df["Источник метки"] = [source for source, _ in provenance]
    df["Шкала времени"] = [clock for _, clock in provenance]

    buf = io.StringIO()
    buf.write("# Технический отчёт видеоаналитики «Цифровой наблюдатель КОИБ»\n")
    buf.write(
        f"# Сформирован (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}\n"
    )
    for note in (PURPOSE_NOTE, TIME_NOTE, LINK_NOTE):
        buf.write(f"# {note}\n")
    buf.write("# Отчёт не содержит видеокадров. Пикселизация не гарантирует анонимность.\n")
    if summary.get("camera_mode"):
        buf.write(f"# Режим камер: {summary['camera_mode']}\n")
    if summary.get("calibration_status"):
        buf.write(f"# Калибровка пустой сцены: {summary['calibration_status']}\n")
    buf.write(f"# Всего подходов к КОИБ: {summary.get('approaches', 0)}\n")
    if "total_drops" in summary:
        buf.write(f"# Возможных проходов листа (оценка): {summary['total_drops']}\n")
    if "approaches_cam1" in summary and "approaches_cam2" in summary:
        buf.write(
            f"# Подходы по камерам: КОИБ-1={summary['approaches_cam1']}, "
            f"КОИБ-2={summary['approaches_cam2']}\n"
        )
    if summary.get("link_status"):
        buf.write(f"# Статус связки камер: {summary['link_status']}\n")
    buf.write(f"# Меток для проверки: {len(full_events)}\n")
    buf.write(f"# Бюллетеней по данным оператора: {summary.get('protocol_ballots', 0)}\n")
    buf.write(f"# Бюллетеней на 1 избирателя: {summary.get('ballots_per_voter', 1)}\n")
    buf.write(f"# Расчётный ориентир: {reconciliation.expected_voters:.1f}\n")
    buf.write(f"# Результат сопоставления: {reconciliation.status_label}\n")
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8-sig")


def generate_txt_report(
    summary: dict,
    events: list[AnomalyEvent],
    reconciliation: ReconciliationResult,
    activity_log: list[ActivityLogEntry] | None = None,
) -> bytes:
    """Generate a technical report of signals for manual review (.txt)."""
    last_tc = str(summary.get("last_timecode", "00:00:00"))
    full_events = build_full_events(events, reconciliation, last_tc)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "====================================================================",
        "        ТЕХНИЧЕСКИЙ ОТЧЁТ ВИДЕОАНАЛИТИКИ КОИБ",
        "        Система: Цифровой наблюдатель КОИБ",
        "====================================================================",
        f"Дата и время формирования: {generated_at}",
        f"Источник видеопотока:      {summary.get('source_name', 'Не указан')}",
    ]
    if summary.get("camera_mode"):
        lines.append(f"Режим камер:               {summary['camera_mode']}")
    if summary.get("calibration_status"):
        lines.append(f"Калибровка «ноль»:         {summary['calibration_status']}")
    lines.extend(
        [
            f"Последний таймкод потока:      {last_tc}",
            "",
            "[НАЗНАЧЕНИЕ И ОГРАНИЧЕНИЯ]",
            PURPOSE_NOTE, TIME_NOTE, LINK_NOTE,
            "Отчёт не содержит видеокадров. Пикселизация не гарантирует анонимность.",
            "",
            "[ИТОГОВАЯ СТАТИСТИКА]",
            f"- Подтверждённых подходов к зоне КОИБ: {summary.get('approaches', 0)}",
        ]
    )
    if "total_drops" in summary:
        lines.append(f"- Возможных проходов листа (оценка):       {summary['total_drops']}")
    if "approaches_cam1" in summary and "approaches_cam2" in summary:
        lines.append(
            f"- Подходы по камерам:              КОИБ-1={summary['approaches_cam1']}, "
            f"КОИБ-2={summary['approaches_cam2']}"
        )
    if summary.get("link_status"):
        lines.append(f"- Статус связки камер:             {summary['link_status']}")
    lines.extend(
        [
            f"- Бюллетеней по данным оператора:    {summary.get('protocol_ballots', 0)}",
            f"- Бюллетеней на 1 избирателя:      {summary.get('ballots_per_voter', 1)}",
            f"- Расчётный ориентир:    {reconciliation.expected_voters:.1f}",
            f"- Результат сопоставления:              {reconciliation.status_label}",
            f"- Всего меток для проверки:    {len(full_events)}",
            "",
            "[МЕТКИ ДЛЯ РУЧНОЙ ПРОВЕРКИ]",
        ]
    )

    if not full_events:
        lines.append("Метки не сформированы. Это не подтверждает отсутствие событий.")
    else:
        for idx, ev in enumerate(full_events, start=1):
            lines.append(
                f"{idx}. [{ev.timecode}] ({ev.camera_name}) {ev.anomaly_type} | "
                f"Объект: {ev.object_id} | Длительность: {ev.duration_sec:.1f} с | "
                f"{ev.details} | Источник метки: {_provenance(ev)[0]} | Шкала времени: {_provenance(ev)[1]}"
            )

    if activity_log is not None:
        lines.extend(["", "[ОБЩИЙ ЛОГ АКТИВНОСТИ]"])
        lines.append(format_activity_log_text(activity_log))

    lines.append("====================================================================")
    return "\n".join(lines).encode("utf-8")
