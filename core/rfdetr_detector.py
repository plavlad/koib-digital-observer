"""Optional Apple Silicon person detector, entirely local with a pre-exported bundle."""

from __future__ import annotations

import json
import math
import platform
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

from core.monitor import Detection

RFDETR_DEFAULT_CONFIDENCE = 0.47


def open_local_rfdetr(model_path: str) -> Any:
    """Load an existing Core ML artifact; never download a checkpoint in the app."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("RF-DETR Core ML доступна только на Mac с чипом Apple Silicon.")
    path = Path(model_path).expanduser().resolve()
    if path.suffix != ".mlpackage" or not path.is_dir() or not (path / "Manifest.json").is_file():
        raise ValueError("Укажите готовую локальную папку RF-DETR с расширением .mlpackage.")
    metadata_path = path.with_name(path.name + ".rfdetr.json")
    if not metadata_path.is_file():
        raise ValueError("Рядом с .mlpackage нужен файл метаданных .mlpackage.rfdetr.json.")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))["metadata"]
        valid = (
            metadata["format"] == "coreml"
            and metadata["task"] == "detect"
            and metadata["variant"] == "rfdetr-nano"
            and metadata["class_id_to_name"]["1"] == "person"
        )
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
        raise ValueError("Не удалось прочитать метаданные RF-DETR Nano.") from exc
    if not valid:
        raise ValueError("Поддерживается экспорт RF-DETR Nano для COCO (класс person).")
    try:
        from rfdetr import RFDETRInference
    except ImportError as exc:
        raise RuntimeError("Для RF-DETR установите пакет rfdetr[coreml] по инструкции.") from exc
    return RFDETRInference(str(path), device="cpu_and_ne")


class RFDETRTracker:
    """One ByteTrack instance per stream, while Core ML weights may be shared."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend
        self._tracker = None
        self._confidence = None
        self._koib_retry_after = 0.0

    def reset(self) -> None:
        self._tracker = None
        self._confidence = None
        self._koib_retry_after = 0.0

    def detect(self, frame_bgr: np.ndarray, confidence: float) -> list[Detection]:
        """Accept only analysis frames already pixelated by the observation pipeline."""
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.byte_tracker import BYTETracker

        if self._tracker is None or confidence != self._confidence:
            self._tracker = BYTETracker(SimpleNamespace(
                track_high_thresh=max(0.25, confidence),
                track_low_thresh=0.1,
                new_track_thresh=max(0.25, confidence),
                track_buffer=30,
                match_thresh=0.8,
                fuse_score=True,
            ))
            self._confidence = confidence

        height, width = frame_bgr.shape[:2]
        rgb = Image.fromarray(np.ascontiguousarray(frame_bgr[:, :, ::-1]))
        found = self.backend.predict(rgb, threshold=confidence)
        inputs = []
        for box, score, label in zip(found.xyxy, found.confidence, found.class_id):
            if label != 1 or not math.isfinite(score) or score < confidence:
                continue  # RF-DETR COCO labels are original category IDs: person is 1.
            x1, y1, x2, y2 = map(float, box)
            if not all(map(math.isfinite, (x1, y1, x2, y2))):
                continue
            x1, x2 = np.clip((x1, x2), 0, width - 1)
            y1, y2 = np.clip((y1, y2), 0, height - 1)
            if x2 > x1 and y2 > y1:
                inputs.append((x1, y1, x2, y2, score, 0))

        data = np.asarray(inputs, dtype=np.float32).reshape((-1, 6))
        tracks = self._tracker.update(Boxes(data, (height, width)))
        detections = []
        for track in tracks:
            x1, y1, x2, y2, tid, score = track[:6]
            a, c = np.clip(np.round((x1, x2)), 0, width - 1).astype(int)
            b, d = np.clip(np.round((y1, y2)), 0, height - 1).astype(int)
            if c > a and d > b:
                detections.append(Detection(int(tid), int(a), int(b), int(c), int(d), float(score)))
        return detections
