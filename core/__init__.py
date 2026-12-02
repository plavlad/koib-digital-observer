"""Core modules for the KOIB Digital Observer (Privacy by Design)."""

from core.baseline import BaselineCalibrator, BaselineConfig, BaselineDiffResult
from core.monitor import (
    AnomalyEvent,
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
    generate_csv_report,
    generate_txt_report,
)
from core.video_source import InMemoryVideoSource, WebcamSource

__all__ = [
    "AnomalyEvent",
    "BaselineCalibrator",
    "BaselineConfig",
    "BaselineDiffResult",
    "Detection",
    "DualKoibConfig",
    "DualKoibCoordinator",
    "DualKoibSummary",
    "InMemoryVideoSource",
    "KoibMonitor",
    "MonitorConfig",
    "ReconciliationResult",
    "WebcamSource",
    "anonymize_frame",
    "build_full_events",
    "calculate_reconciliation",
    "compute_frame_health",
    "events_to_dataframe",
    "format_timecode",
    "generate_csv_report",
    "generate_txt_report",
]
