"""Zero-disk-write video frame sources (webcam and in-memory video files)."""

from __future__ import annotations

import io
import sys
import time
from typing import Iterator

import av
import cv2
import numpy as np


class WebcamSource:
    """Live webcam capture strictly in RAM."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480) -> None:
        self.camera_index = int(camera_index)
        if sys.platform == "darwin":
            self._cap = cv2.VideoCapture(self.camera_index, cv2.CAP_AVFOUNDATION)
            if not self._cap.isOpened():
                self._cap.release()
                self._cap = cv2.VideoCapture(self.camera_index)
        else:
            self._cap = cv2.VideoCapture(self.camera_index)

        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self._start_monotonic: float | None = None

    def is_opened(self) -> bool:
        """Return True if the camera device opened successfully."""
        return bool(self._cap is not None and self._cap.isOpened())

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """Read the next frame and return (ok, frame_bgr, elapsed_seconds)."""
        if not self.is_opened():
            return False, None, 0.0

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None, 0.0

        now = time.monotonic()
        if self._start_monotonic is None:
            self._start_monotonic = now
        elapsed = max(0.0, now - self._start_monotonic)
        return True, frame, elapsed

    def release(self) -> None:
        """Release the underlying OpenCV capture handle."""
        if self._cap is not None:
            self._cap.release()


class InMemoryVideoSource:
    """Decode uploaded .mp4/.avi video bytes directly from RAM via PyAV without disk I/O."""

    def __init__(self, video_bytes: bytes) -> None:
        if not video_bytes:
            raise ValueError("Video byte buffer is empty")

        self._buffer = io.BytesIO(video_bytes)
        self._container = av.open(self._buffer)
        if not self._container.streams.video:
            self._container.close()
            raise ValueError("No video stream found in uploaded file")

        self._stream = self._container.streams.video[0]
        avg_rate = self._stream.average_rate
        self.fps = float(avg_rate) if avg_rate else 25.0
        if self.fps <= 0:
            self.fps = 25.0

        self._frame_iter: Iterator[av.VideoFrame] = self._container.decode(video=0)
        self._frame_idx = 0

    def is_opened(self) -> bool:
        """Return True while the in-memory PyAV container is open."""
        return self._container is not None

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """Decode the next video frame in RAM and return (ok, frame_bgr, timestamp_sec)."""
        if self._container is None:
            return False, None, 0.0

        try:
            frame = next(self._frame_iter)
        except StopIteration:
            return False, None, 0.0

        if frame.pts is not None and self._stream.time_base is not None:
            timestamp_sec = max(0.0, float(frame.pts * self._stream.time_base))
        else:
            timestamp_sec = self._frame_idx / self.fps

        self._frame_idx += 1
        frame_bgr = frame.to_ndarray(format="bgr24")
        return True, frame_bgr, timestamp_sec

    def release(self) -> None:
        """Close the PyAV container and free the in-memory byte stream."""
        if self._container is not None:
            self._container.close()
            self._container = None
        if self._buffer is not None:
            self._buffer.close()
