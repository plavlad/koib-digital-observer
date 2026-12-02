"""Core modules for the KOIB Digital Observer (Privacy by Design)."""

from core.appearance import (
    AppearanceConfig,
    AppearanceMatchResult,
    EphemeralSilhouetteMemory,
    SilhouetteSignature,
    extract_silhouette_signature,
    signature_similarity,
)
from core.baseline import BaselineCalibrator, BaselineConfig, BaselineDiffResult
from core.lan_client import LanNodeClient
from core.lan_hub import LanHubServer, RemoteNodeState, get_local_ip
from core.monitor import (
    ActivityLogEntry,
    AnomalyEvent,
    Detection,
    KoibMonitor,
    MonitorConfig,
    ReconciliationResult,
    calculate_reconciliation,
    format_log_time,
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

__all__ = [
    "ActivityLogEntry",
    "AnomalyEvent",
    "AppearanceConfig",
    "AppearanceMatchResult",
    "BaselineCalibrator",
    "BaselineConfig",
    "BaselineDiffResult",
    "Detection",
    "DualKoibConfig",
    "DualKoibCoordinator",
    "DualKoibSummary",
    "EphemeralSilhouetteMemory",
    "InMemoryVideoSource",
    "KoibMonitor",
    "LanHubServer",
    "LanNodeClient",
    "MonitorConfig",
    "ReconciliationResult",
    "RemoteNodeState",
    "WebcamSource",
    "anonymize_frame",
    "build_full_events",
    "calculate_reconciliation",
    "compute_frame_health",
    "events_to_dataframe",
    "extract_silhouette_signature",
    "format_activity_log_text",
    "format_log_time",
    "format_timecode",
    "generate_csv_report",
    "generate_txt_report",
    "get_local_ip",
    "signature_similarity",
]
