"""Two-camera KOIB linking and cross-camera anomaly coordination."""

from __future__ import annotations

from dataclasses import dataclass, field

from core.monitor import (
    ActivityLogEntry,
    AnomalyEvent,
    KoibMonitor,
    format_log_time,
    format_timecode,
)


@dataclass
class DualKoibConfig:
    """Configuration for linked dual-camera KOIB monitoring."""

    link_mode: str = "two_koibs"  # "two_koibs" | "dual_angle"
    imbalance_min_approaches: int = 10
    imbalance_share_threshold: float = 0.80
    angle_mismatch_duration_sec: float = 5.0
    angle_count_diff_pct: float = 25.0


@dataclass
class DualKoibSummary:
    """Aggregated telemetry and link status across Camera 1 and Camera 2."""

    link_mode: str
    approaches_cam1: int
    approaches_cam2: int
    combined_approaches: int
    link_status_label: str
    link_status_level: str  # "neutral" | "ok" | "warning" | "critical"
    both_occluded: bool
    cross_confirmed_occupied: bool


@dataclass
class DualKoibCoordinator:
    """Coordinates two KOIB monitors and detects cross-camera anomalies."""

    config: DualKoibConfig = field(default_factory=DualKoibConfig)
    events: list[AnomalyEvent] = field(default_factory=list)
    activity_log: list[ActivityLogEntry] = field(default_factory=list)
    _both_occluded_event: AnomalyEvent | None = None
    _both_occluded_start_ts: float | None = None
    _imbalance_event: AnomalyEvent | None = None
    _mismatch_start_ts: float | None = None
    _mismatch_event: AnomalyEvent | None = None
    _count_diff_event: AnomalyEvent | None = None

    @staticmethod
    def _is_occupied(monitor: KoibMonitor, active_dwells: dict[int, float]) -> bool:
        return bool(active_dwells) or bool(
            monitor.last_baseline_result is not None
            and monitor.last_baseline_result.is_occupied
        )

    def _log_cross_anomaly(
        self, timestamp_sec: float, use_wall_clock: bool, ev: AnomalyEvent
    ) -> None:
        t_lbl = format_log_time(timestamp_sec, use_wall_clock=use_wall_clock)
        self.activity_log.append(
            ActivityLogEntry(
                timestamp_sec=float(timestamp_sec),
                time_label=t_lbl,
                camera_name="СВЯЗКА КОИБ-1+2",
                message=f"АНОМАЛИЯ — {t_lbl} связка камер: {ev.anomaly_type} ({ev.details})",
                is_anomaly=True,
            )
        )

    def evaluate(
        self,
        timestamp_sec: float,
        monitor1: KoibMonitor,
        monitor2: KoibMonitor,
        active_dwells1: dict[int, float],
        active_dwells2: dict[int, float],
    ) -> DualKoibSummary:
        """Evaluate cross-camera state and emit dual-camera anomaly events."""
        a1 = monitor1.total_approaches
        a2 = monitor2.total_approaches
        occ1 = self._is_occupied(monitor1, active_dwells1)
        occ2 = self._is_occupied(monitor2, active_dwells2)
        both_occluded = monitor1.is_currently_occluded and monitor2.is_currently_occluded
        use_wall_clock = monitor1.config.use_wall_clock_for_log

        # Synchronous occlusion across both cameras (critical in any link mode)
        if both_occluded:
            if self._both_occluded_start_ts is None:
                self._both_occluded_start_ts = timestamp_sec
            dur = max(0.0, timestamp_sec - self._both_occluded_start_ts)
            if self._both_occluded_event is None:
                ev = AnomalyEvent(
                    evidence_origin="camera_comparison",
                    timecode=format_timecode(self._both_occluded_start_ts),
                    timestamp_sec=self._both_occluded_start_ts,
                    anomaly_type="Одновременно ненадёжный обзор обеих камер КОИБ",
                    object_id="КАМЕРЫ 1+2",
                    duration_sec=round(dur, 1),
                    details="Качество обеих зон наблюдения недостаточно; причина не установлена.",
                    camera_name="СВЯЗКА КОИБ-1+2",
                )
                self.events.append(ev)
                self._both_occluded_event = ev
                self._log_cross_anomaly(timestamp_sec, use_wall_clock, ev)
            else:
                self._both_occluded_event.duration_sec = round(dur, 1)
        else:
            self._both_occluded_start_ts = None
            self._both_occluded_event = None

        if self.config.link_mode == "dual_angle":
            combined = max(a1, a2)
            cross_confirmed = occ1 and occ2

            if occ1 != occ2:
                if self._mismatch_start_ts is None:
                    self._mismatch_start_ts = timestamp_sec
                mismatch_dur = max(0.0, timestamp_sec - self._mismatch_start_ts)
                if mismatch_dur >= self.config.angle_mismatch_duration_sec:
                    details = (
                        f"Ракурс 1: {'занят' if occ1 else 'пусто'}, "
                        f"Ракурс 2: {'занят' if occ2 else 'пусто'}"
                    )
                    if self._mismatch_event is None:
                        ev = AnomalyEvent(
                            evidence_origin="camera_comparison",
                            timecode=format_timecode(self._mismatch_start_ts),
                            timestamp_sec=self._mismatch_start_ts,
                            anomaly_type="Рассинхронизация камер одного КОИБ",
                            object_id="РАКУРСЫ 1+2",
                            duration_sec=round(mismatch_dur, 1),
                            details=details,
                            camera_name="СВЯЗКА КОИБ-1+2",
                        )
                        self.events.append(ev)
                        self._mismatch_event = ev
                        self._log_cross_anomaly(timestamp_sec, use_wall_clock, ev)
                    else:
                        self._mismatch_event.duration_sec = round(mismatch_dur, 1)
                        self._mismatch_event.details = details
            else:
                self._mismatch_start_ts = None
                self._mismatch_event = None

            max_count = max(a1, a2)
            count_diff_pct = (
                (abs(a1 - a2) / float(max_count) * 100.0) if max_count > 0 else 0.0
            )
            has_count_mismatch = (
                max_count >= 5 and count_diff_pct >= self.config.angle_count_diff_pct
            )
            if has_count_mismatch:
                details = (
                    f"КОИБ-1={a1}, КОИБ-2={a2} (расхождение {count_diff_pct:.1f}%)"
                )
                if self._count_diff_event is None:
                    ev = AnomalyEvent(
                        evidence_origin="camera_comparison",
                        timecode=format_timecode(timestamp_sec),
                        timestamp_sec=timestamp_sec,
                        anomaly_type="Расхождение счётчиков ракурсов КОИБ",
                        object_id="РАКУРСЫ 1+2",
                        duration_sec=0.0,
                        details=details,
                        camera_name="СВЯЗКА КОИБ-1+2",
                    )
                    self.events.append(ev)
                    self._count_diff_event = ev
                    self._log_cross_anomaly(timestamp_sec, use_wall_clock, ev)
                else:
                    self._count_diff_event.details = details

            if both_occluded:
                status_level = "critical"
                status_label = "Проверьте обзор обеих камер"
            elif self._mismatch_event is not None or has_count_mismatch:
                status_level = "warning"
                status_label = (
                    f"Внимание: расхождение ракурсов (К1={a1}, К2={a2})"
                )
            elif cross_confirmed:
                status_level = "ok"
                status_label = "Подтверждено обеими камерами (присутствие у КОИБ)"
            else:
                status_level = "ok"
                status_label = f"Синхронная работа двух ракурсов (К1={a1}, К2={a2})"

            return DualKoibSummary(
                link_mode=self.config.link_mode,
                approaches_cam1=a1,
                approaches_cam2=a2,
                combined_approaches=combined,
                link_status_label=status_label,
                link_status_level=status_level,
                both_occluded=both_occluded,
                cross_confirmed_occupied=cross_confirmed,
            )

        # Default mode: "two_koibs" (КОИБ-1 + КОИБ-2 side by side)
        combined = a1 + a2
        has_imbalance = False
        if combined >= self.config.imbalance_min_approaches and combined > 0:
            share = max(a1, a2) / float(combined)
            if share >= self.config.imbalance_share_threshold:
                has_imbalance = True
                details = (
                    f"Нагрузка смещена: КОИБ-1={a1}, КОИБ-2={a2} "
                    f"(доля {share * 100.0:.1f}%)"
                )
                if self._imbalance_event is None:
                    ev = AnomalyEvent(
                        evidence_origin="camera_comparison",
                        timecode=format_timecode(timestamp_sec),
                        timestamp_sec=timestamp_sec,
                        anomaly_type="Дисбаланс нагрузки между КОИБ-1 и КОИБ-2",
                        object_id="КОИБ-1+2",
                        duration_sec=0.0,
                        details=details,
                        camera_name="СВЯЗКА КОИБ-1+2",
                    )
                    self.events.append(ev)
                    self._imbalance_event = ev
                    self._log_cross_anomaly(timestamp_sec, use_wall_clock, ev)
                else:
                    self._imbalance_event.details = details

        if both_occluded:
            status_level = "critical"
            status_label = "Проверьте обзор обеих камер"
        elif has_imbalance:
            status_level = "warning"
            status_label = f"Предупреждение: дисбаланс нагрузки (КОИБ-1={a1}, КОИБ-2={a2})"
        elif combined == 0:
            status_level = "neutral"
            status_label = f"Ожидание потока (КОИБ-1={a1}, КОИБ-2={a2})"
        else:
            status_level = "ok"
            status_label = f"Штатная связка КОИБ-1 + КОИБ-2 (итого {combined})"

        return DualKoibSummary(
            link_mode=self.config.link_mode,
            approaches_cam1=a1,
            approaches_cam2=a2,
            combined_approaches=combined,
            link_status_label=status_label,
            link_status_level=status_level,
            both_occluded=both_occluded,
            cross_confirmed_occupied=occ1 and occ2,
        )

    def merged_events(
        self, monitor1: KoibMonitor, monitor2: KoibMonitor
    ) -> list[AnomalyEvent]:
        """Merge events from both monitors and cross-camera checks sorted by time."""
        all_events = [*monitor1.events, *monitor2.events, *self.events]
        return sorted(all_events, key=lambda ev: ev.timestamp_sec)

    def merged_activity_log(
        self, monitor1: KoibMonitor, monitor2: KoibMonitor
    ) -> list[ActivityLogEntry]:
        """Merge human-readable activity logs from both monitors sorted chronologically."""
        all_entries = [*monitor1.activity_log, *monitor2.activity_log, *self.activity_log]
        return sorted(all_entries, key=lambda entry: entry.timestamp_sec)
