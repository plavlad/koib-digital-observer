"""Stabilized empty-scene ('zero') calibration, shake compensation, and object detector."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class BaselineConfig:
    """Parameters for empty-scene calibration, shake compensation, and object detection."""

    calibration_duration_sec: float = 3.0
    min_calibration_frames: int = 5
    max_calibration_frames: int = 60
    diff_pixel_threshold: int = 22
    occupancy_threshold_pct: float = 8.0
    work_width: int = 160
    work_height: int = 120
    ignore_lighting_changes: bool = True
    stabilize_camera_shake: bool = True
    max_shake_shift_px: float = 12.0
    min_object_blob_pct: float = 3.0
    structure_refl_threshold: float = 16.0
    structure_grad_threshold: float = 18.0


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
    object_blob_count: int = 0
    largest_blob_pct: float = 0.0
    shake_shift_px: tuple[float, float] = (0.0, 0.0)


@dataclass
class BaselineCalibrator:
    """Builds a stabilized median empty-scene frame in RAM and detects real objects."""

    config: BaselineConfig = field(default_factory=BaselineConfig)
    baseline_gray: np.ndarray | None = None
    is_calibrating: bool = False
    _samples: list[np.ndarray] = field(default_factory=list)
    _calibration_start_ts: float | None = None
    _hanning_win: np.ndarray | None = None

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

    def _align_camera_shake(
        self, cur_gray: np.ndarray, base_gray: np.ndarray
    ) -> tuple[np.ndarray, tuple[float, float]]:
        """Compensate camera shake via sub-pixel phase correlation + affine translation."""
        h, w = base_gray.shape[:2]
        if self._hanning_win is None or self._hanning_win.shape != (h, w):
            self._hanning_win = cv2.createHanningWindow((w, h), cv2.CV_32F)

        cur_f = cur_gray.astype(np.float32)
        base_f = base_gray.astype(np.float32)
        # Subtract mean so global brightness shifts do not affect phase correlation
        cur_zero = cur_f - float(cur_f.mean())
        base_zero = base_f - float(base_f.mean())

        if float(cur_zero.std()) < 1.5 or float(base_zero.std()) < 1.5:
            return cur_gray, (0.0, 0.0)

        (dx, dy), response = cv2.phaseCorrelate(base_zero, cur_zero, self._hanning_win)
        max_shift = float(self.config.max_shake_shift_px)
        if response < 0.08 or abs(dx) > max_shift or abs(dy) > max_shift:
            return cur_gray, (0.0, 0.0)

        if abs(dx) < 0.25 and abs(dy) < 0.25:
            return cur_gray, (float(dx), float(dy))

        mat = np.float32([[1.0, 0.0, -dx], [0.0, 1.0, -dy]])
        aligned = cv2.warpAffine(
            cur_gray,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return aligned, (float(dx), float(dy))

    def _normalize_illumination(
        self,
        cur_gray: np.ndarray,
        base_gray: np.ndarray,
        roi_bounds: tuple[int, int, int, int],
    ) -> np.ndarray:
        """Match global brightness & contrast to baseline using robust scene statistics."""
        cur = cur_gray.astype(np.float32)
        base = base_gray.astype(np.float32)

        rx1, ry1, rx2, ry2 = roi_bounds
        outside = np.ones_like(cur, dtype=bool)
        outside[ry1:ry2, rx1:rx2] = False

        if np.count_nonzero(outside) >= 0.15 * cur.size:
            cur_ref = cur[outside]
            base_ref = base[outside]
        else:
            cur_ref = cur.ravel()
            base_ref = base.ravel()

        m_cur = float(np.median(cur_ref))
        m_base = float(np.median(base_ref))
        s_cur = float(np.median(np.abs(cur_ref - m_cur))) * 1.4826
        s_base = float(np.median(np.abs(base_ref - m_base))) * 1.4826

        if s_base >= 3.0 and s_cur >= 3.0:
            cur_norm = (cur - m_cur) * (s_base / s_cur) + m_base
        else:
            cur_norm = cur - (m_cur - m_base)

        return np.clip(cur_norm, 0.0, 255.0).astype(np.float32)

    @staticmethod
    def _min_3x3_neighbor_diff(cur_norm: np.ndarray, base_f: np.ndarray) -> np.ndarray:
        """Compute minimum absolute diff in a 3x3 pixel neighborhood to absorb residual 1px jitter."""
        h, w = base_f.shape
        padded = np.pad(base_f, ((1, 1), (1, 1)), mode="edge")
        min_diff = np.abs(cur_norm - base_f)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                shifted = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                min_diff = np.minimum(min_diff, np.abs(cur_norm - shifted))
        return min_diff

    def _object_mask_roi(
        self,
        cur_norm: np.ndarray,
        base_gray: np.ndarray,
        roi_bounds: tuple[int, int, int, int],
    ) -> tuple[np.ndarray, float, float, int, float]:
        """Extract connected physical object blobs inside ROI while ignoring lighting/shake."""
        rx1, ry1, rx2, ry2 = roi_bounds
        base_f = base_gray.astype(np.float32)
        if self.config.stabilize_camera_shake:
            norm_diff = self._min_3x3_neighbor_diff(cur_norm, base_f)
        else:
            norm_diff = np.abs(cur_norm - base_f)

        norm_diff_roi = norm_diff[ry1:ry2, rx1:rx2]
        mean_abs_diff = float(norm_diff_roi.mean())

        if self.config.ignore_lighting_changes:
            # Local Retinex reflectance invariance suppresses smooth directional lighting
            illum_cur = cv2.GaussianBlur(cur_norm, (31, 31), sigmaX=12.0)
            illum_base = cv2.GaussianBlur(base_f, (31, 31), sigmaX=12.0)
            refl_cur = np.log1p(np.maximum(cur_norm, 0.0)) - np.log1p(
                np.maximum(illum_cur, 0.0)
            )
            refl_base = np.log1p(np.maximum(base_f, 0.0)) - np.log1p(
                np.maximum(illum_base, 0.0)
            )
            refl_diff_roi = (np.abs(refl_cur - refl_base) * 255.0)[ry1:ry2, rx1:rx2]

            # Sobel gradient magnitude difference captures object edges/silhouettes
            gx_cur = cv2.Sobel(cur_norm, cv2.CV_32F, 1, 0, ksize=3)
            gy_cur = cv2.Sobel(cur_norm, cv2.CV_32F, 0, 1, ksize=3)
            grad_cur = cv2.magnitude(gx_cur, gy_cur)

            gx_base = cv2.Sobel(base_f, cv2.CV_32F, 1, 0, ksize=3)
            gy_base = cv2.Sobel(base_f, cv2.CV_32F, 0, 1, ksize=3)
            grad_base = cv2.magnitude(gx_base, gy_base)

            grad_diff_roi = np.abs(grad_cur - grad_base)[ry1:ry2, rx1:rx2]

            cand = (norm_diff_roi >= float(self.config.diff_pixel_threshold)) & (
                (refl_diff_roi >= float(self.config.structure_refl_threshold))
                | (grad_diff_roi >= float(self.config.structure_grad_threshold))
            )
        else:
            cand = norm_diff_roi >= float(self.config.diff_pixel_threshold)

        roi_bin = (cand.astype(np.uint8)) * 255
        roi_bin = cv2.morphologyEx(
            roi_bin, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
        )
        roi_bin = cv2.morphologyEx(
            roi_bin, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8)
        )

        roi_area = max(1, int(roi_bin.size))
        min_blob_px = max(
            8, int(round(roi_area * float(self.config.min_object_blob_pct) / 100.0))
        )

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            roi_bin, connectivity=8
        )
        clean_roi = np.zeros_like(roi_bin)
        blob_count = 0
        largest_area = 0

        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area >= min_blob_px:
                clean_roi[labels == lbl] = 255
                blob_count += 1
                if area > largest_area:
                    largest_area = area

        full_mask = np.zeros(
            (self.config.work_height, self.config.work_width), dtype=np.uint8
        )
        full_mask[ry1:ry2, rx1:rx2] = clean_roi

        roi_diff_pct = float(np.count_nonzero(clean_roi)) / float(roi_area) * 100.0
        largest_blob_pct = float(largest_area) / float(roi_area) * 100.0
        return full_mask, roi_diff_pct, mean_abs_diff, blob_count, largest_blob_pct

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: float,
        roi_pct: tuple[float, float, float, float],
    ) -> BaselineDiffResult:
        """Either collect empty-scene calibration samples or detect object divergence."""
        if self.is_calibrating:
            if self._calibration_start_ts is None:
                self._calibration_start_ts = float(timestamp_sec)

            sample = self._prepare_lowres_gray(frame_bgr)
            if self.config.stabilize_camera_shake and self._samples:
                sample, _ = self._align_camera_shake(sample, self._samples[0])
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
                    object_blob_count=0,
                    largest_blob_pct=0.0,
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
                object_blob_count=0,
                largest_blob_pct=0.0,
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
                object_blob_count=0,
                largest_blob_pct=0.0,
            )

        cur_gray = self._prepare_lowres_gray(frame_bgr)
        shake_shift = (0.0, 0.0)
        if self.config.stabilize_camera_shake:
            cur_gray, shake_shift = self._align_camera_shake(cur_gray, self.baseline_gray)

        roi_bounds = self._roi_bounds(roi_pct)
        if self.config.ignore_lighting_changes:
            cur_norm = self._normalize_illumination(
                cur_gray, self.baseline_gray, roi_bounds
            )
        else:
            cur_norm = cur_gray.astype(np.float32)

        mask, roi_diff_pct, mean_abs_diff, blob_count, largest_blob_pct = (
            self._object_mask_roi(cur_norm, self.baseline_gray, roi_bounds)
        )
        is_occupied = (
            blob_count > 0
            and roi_diff_pct >= float(self.config.occupancy_threshold_pct)
        )

        return BaselineDiffResult(
            is_calibrated=True,
            is_calibrating=False,
            calibration_progress=1.0,
            roi_diff_pct=roi_diff_pct,
            mean_abs_diff=mean_abs_diff,
            is_occupied=is_occupied,
            diff_mask_roi=mask,
            object_blob_count=blob_count,
            largest_blob_pct=largest_blob_pct,
            shake_shift_px=shake_shift,
        )
