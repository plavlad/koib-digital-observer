"""Zero-disk-write video frame sources (webcam and in-memory video files)."""

from __future__ import annotations

import io
import math
import sys
import time
from typing import Any, Iterator

import cv2
import numpy as np


class VideoInputError(ValueError):
    """Expected open/decode failure, safe to show without paths or frame data."""


class _MediaClock:
    """A monotone timeline local to this file; preserve real variable-frame intervals."""

    def __init__(self, fps):
        self.step = 1.0 / fps
        self.origin = self.last = None
        self.estimated = False

    def next(self, pts, base):
        prediction = 0.0 if self.last is None else self.last + self.step
        raw = float(pts * base) if pts is not None and base is not None else None
        self.estimated = raw is None or not math.isfinite(raw)
        if not self.estimated:
            if self.origin is None:
                self.origin = raw - prediction
            current = raw - self.origin
            if self.last is not None and current <= self.last:
                self.estimated = True
                self.origin = raw - prediction
        self.last = prediction if self.estimated else current
        return self.last


class PairedFileReplay:
    """Merge two file timelines, processing every frame once within their common interval.

    Input files must have matching scene starts. Only one look-ahead frame per
    stream is held. Different FPS never cause frame-index time drift.
    """

    def __init__(self, first, second):
        self.sources = (first, second)
        self.head = [None, None]
        self.eof = [False, False]
        self.last = [None, None]
        self.has_tail = False

    def read(self):
        for i, src in enumerate(self.sources):
            if self.head[i] is None and not self.eof[i]:
                ok, frame, ts = src.read()
                if not ok:
                    self.eof[i] = True
                else:
                    self.head[i] = (frame, ts)
        if all(self.eof):
            return None
        t = min(h[1] for h in self.head if h is not None)
        if any(end and (self.last[i] is None or t > self.last[i] + 1e-6)
               for i, end in enumerate(self.eof)):
            self.has_tail = True
            return None
        out = [None, None]
        for i, h in enumerate(self.head):
            if h is not None and h[1] <= t + 1e-6:
                out[i], self.head[i], self.last[i] = h, None, h[1]
        return tuple(out)


class WebcamSource:
    """Live webcam capture strictly in RAM."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480) -> None:
        self.camera_index = int(camera_index)
        if sys.platform == "darwin":
            self._cap = cv2.VideoCapture(self.camera_index, cv2.CAP_AVFOUNDATION)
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
            cap, self._cap = self._cap, None
            cap.release()


class InMemoryVideoSource:
    """Decode uploaded .mp4/.avi video bytes directly from RAM via PyAV without disk I/O."""

    def __init__(self, video_bytes: bytes) -> None:
        if not video_bytes:
            raise VideoInputError("Видеофайл пуст.")

        # Lazy-import PyAV so webcam mode does not load av's bundled libavdevice alongside cv2.
        import av

        self._buffer = io.BytesIO(video_bytes)
        self._container = None
        try:
            self._container = av.open(self._buffer)
            if not self._container.streams.video:
                raise VideoInputError("В файле нет видеодорожки.")
            self._stream = self._container.streams.video[0]
            rate = self._stream.average_rate
            self.fps = float(rate) if rate else 25.0
            if not math.isfinite(self.fps) or self.fps <= 0:
                self.fps = 25.0
            self._frame_iter: Iterator[Any] = self._container.decode(video=0)
            self._clock = _MediaClock(self.fps)
        except VideoInputError:
            self.release()
            raise
        except (av.error.FFmpegError, OSError, ValueError, OverflowError) as err:
            self.release()
            raise VideoInputError("Видеофайл не открывается: проверьте контейнер и кодек.") from err

    def is_opened(self) -> bool:
        """Return True while the in-memory PyAV container is open."""
        return self._container is not None

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """Decode the next video frame in RAM and return (ok, frame_bgr, timestamp_sec)."""
        if self._container is None:
            return False, None, 0.0

        import av
        try:
            frame = next(self._frame_iter)
            ts = self._clock.next(frame.pts, frame.time_base or self._stream.time_base)
            # Avoid materializing e.g. 4K full-colour RGB arrays just to shrink
            # them for the display and low-resolution in-memory analysis.
            short, long = sorted((frame.width, frame.height))
            scale = min(1.0, 720 / max(1, short), 1280 / max(1, long))
            if scale < 1:
                frame = frame.reformat(width=max(1, round(frame.width*scale)),
                                       height=max(1, round(frame.height*scale)), format="bgr24")
            return True, frame.to_ndarray(format="bgr24"), ts
        except StopIteration:
            return False, None, 0.0
        except (av.error.FFmpegError, OSError, ValueError, OverflowError) as err:
            raise VideoInputError("Не удалось декодировать очередной кадр. Возможно, файл повреждён.") from err

    def release(self) -> None:
        """Close the PyAV container and free the in-memory byte stream."""
        iterator = getattr(self, "_frame_iter", None)
        self._frame_iter = iter(())
        try:
            if iterator is not None and hasattr(iterator, "close"):
                iterator.close()
        finally:
            try:
                if self._container is not None:
                    container, self._container = self._container, None
                    container.close()
            finally:
                self._buffer.close()
