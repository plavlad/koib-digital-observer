"""In-RAM frame anonymization and camera health telemetry (Privacy by Design)."""

from __future__ import annotations

import cv2
import numpy as np


def compute_frame_health(frame_bgr: np.ndarray) -> tuple[float, float]:
    """Compute mean brightness and pixel standard deviation on a downscaled grayscale copy in RAM.

    Must be called before synthetic silhouette blurring so B/W silhouette mode
    does not trigger false camera-occlusion alerts.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return 0.0, 0.0

    small = cv2.resize(frame_bgr, (160, 120), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()), float(gray.std())


def anonymize_frame(
    frame_bgr: np.ndarray,
    pixel_width: int = 160,
    silhouette_mode: bool = False,
) -> np.ndarray:
    """Anonymize a BGR frame strictly in RAM via hard downscaling and nearest-neighbor upscaling.

    Prevents biometric/facial recognition while preserving human silhouettes for YOLO tracking.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Input frame is empty")

    orig_h, orig_w = frame_bgr.shape[:2]
    low_w = max(32, min(orig_w, int(pixel_width)))
    low_h = max(24, int(round(low_w * orig_h / orig_w)))

    downscaled = cv2.resize(frame_bgr, (low_w, low_h), interpolation=cv2.INTER_AREA)

    if silhouette_mode:
        gray = cv2.cvtColor(downscaled, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        upscaled_gray = cv2.resize(
            blurred, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
        )
        return cv2.cvtColor(upscaled_gray, cv2.COLOR_GRAY2BGR)

    return cv2.resize(downscaled, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
