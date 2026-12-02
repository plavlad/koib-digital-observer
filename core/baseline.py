"""Stabilized empty-scene ('zero') calibration and ROI background-difference detector."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class BaselineConfig:
    """Parameters for empty-scene calibration and background divergence detection."""

    calibration_duration_sec: float = 3.0
    min_calibration_frames: int = 5
    max_calibration_frames: int = 60
    diff_pixel_threshold: int = 22
    occupancy_threshold_pct: float = 8.0
    work_width: int = 160
    work_height: int = 120


@dataclass
class BaselineDiffResult:
    """Result of comparing a frame against the stabilized empty baseline."""

    is_calibrated: bool
    is_calibrating: bool
    calibration_progress: float
    roi_diff_pct: float
    mean_abs_diff: float
    is_occupied: bool
    diff_mask_roi: np.ndarray | None = None


@dataclass
class BaselineCalibrator:
    """Builds a stabilized median empty-scene frame in RAM and measures ROI divergence."""

    config: BaselineConfig = field(default_factory=BaselineConfig)
    baseline_gray: np.ndarray | None = None
    is_calibrating: bool = False
    _samples: list[np.ndarray] = field(default_factory=list)
    _calibration_start_ts: float | None = None

    @property
    def is_calibrated(self) -> bool:
        """Return True if a stabilized empty-scene baseline has been captured."""
        return self.baseline_gray is not None

    def start_calibration(self) -> None:
        """Start collecting empty-scene frames for temporal median stabilization."""
        self._samples.clear()
        self.baseline_gray = None
        self.is_calibrating = True
        self._calibration_start_ts = None

    def reset(self) -> None:
        """Clear calibrated baseline and stop any active calibration."""
        self._samples.clear()
        self.baseline_gray = None
        self.is_calibrating = False
        self._calibration_start_ts = None

    def _prepare_lowres_gray(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Downscale and lightly blur grayscale frame strictly in RAM."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame is empty")
        small = cv2.resize(
            frame_bgr,
            (self.config.work_width, self.config.work_height),
            interpolation=cv2.INTER_AREA,
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def _roi_bounds(
        self, roi_pct: tuple[float, float, float, float]
    ) -> tuple[int, int, int, int]:
        x_pct, y_pct, w_pct, h_pct = roi_pct
        w_tot = self.config.work_width
        h_tot = self.config.work_height
        rx1 = max(0, min(w_tot - 1, int(round(w_tot * (x_pct / 100.0)))))
        ry1 = max(0, min(h_tot - 1, int(round(h_tot * (y_pct / 100.0)))))
        rx2 = max(rx1 + 1, min(w_tot, rx1 + max(1, int(round(w_tot * (w_pct / 100.0))))))
        ry2 = max(ry1 + 1, min(h_tot, ry1 + max(1, int(round(h_tot * (h_pct / 100.0))))))
        return rx1, ry1, rx2, ry2

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: float,
        roi_pct: tuple[float, float, float, float],
    ) -> BaselineDiffResult:
        """Either collect empty-scene calibration samples or measure divergence from zero."""
        if self.is_calibrating:
            if self._calibration_start_ts is None:
                self._calibration_start_ts = float(timestamp_sec)

            sample = self._prepare_lowres_gray(frame_bgr)
            self._samples.append(sample)

            elapsed = max(0.0, float(timestamp_sec) - self._calibration_start_ts)
            min_frames = max(1, int(self.config.min_calibration_frames))
            max_frames = max(min_frames, int(self.config.max_calibration_frames))
            target_dur = max(0.1, float(self.config.calibration_duration_sec))

            enough_by_time = (
                elapsed >= target_dur and len(self._samples) >= min_frames
            )
            enough_by_cap = len(self._samples) >= max_frames

            if enough_by_time or enough_by_cap:
                stack = np.stack(self._samples, axis=0)
                self.baseline_gray = np.median(stack, axis=0).astype(np.uint8)
                self._samples.clear()
                self.is_calibrating = False
                return BaselineDiffResult(
                    is_calibrated=True,
                    is_calibrating=False,
                    calibration_progress=1.0,
                    roi_diff_pct=0.0,
                    mean_abs_diff=0.0,
                    is_occupied=False,
                    diff_mask_roi=None,
                )

            time_prog = min(1.0, elapsed / target_dur)
            count_prog = min(1.0, len(self._samples) / float(min_frames))
            progress = min(time_prog, count_prog)
            return BaselineDiffResult(
                is_calibrated=False,
                is_calibrating=True,
                calibration_progress=float(progress),
                roi_diff_pct=0.0,
                mean_abs_diff=0.0,
                is_occupied=False,
                diff_mask_roi=None,
            )

        if self.baseline_gray is None:
            return BaselineDiffResult(
                is_calibrated=False,
                is_calibrating=False,
                calibration_progress=0.0,
                roi_diff_pct=0.0,
                mean_abs_diff=0.0,
                is_occupied=False,
                diff_mask_roi=None,
            )

        cur_gray = self._prepare_lowres_gray(frame_bgr)
        diff = cv2.absdiff(cur_gray, self.baseline_gray)
        rx1, ry1, rx2, ry2 = self._roi_bounds(roi_pct)
        roi_diff = diff[ry1:ry2, rx1:rx2]

        total_px = max(1, int(roi_diff.size))
        changed = roi_diff >= int(self.config.diff_pixel_threshold)
        roi_diff_pct = float(np.count_nonzero(changed)) / float(total_px) * 100.0
        mean_abs_diff = float(roi_diff.mean())
        is_occupied = roi_diff_pct >= float(self.config.occupancy_threshold_pct)

        mask = np.zeros(
            (self.config.work_height, self.config.work_width), dtype=np.uint8
        )
        mask[ry1:ry2, rx1:rx2][changed] = 255

        return BaselineDiffResult(
            is_calibrated=True,
            is_calibrating=False,
            calibration_progress=1.0,
            roi_diff_pct=roi_diff_pct,
            mean_abs_diff=mean_abs_diff,
            is_occupied=is_occupied,
            diff_mask_roi=mask,
        )
