"""Export YOLOv8n weights to ONNX for offline mobile inference."""

from __future__ import annotations

import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "mobile" / "www" / "models" / "yolov8n.onnx"


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(ROOT / "yolov8n.pt") if (ROOT / "yolov8n.pt").is_file() else "yolov8n.pt")
    exported = Path(
        model.export(
            format="onnx",
            imgsz=320,
            opset=17,
            simplify=False,
        )
    )
    if exported.resolve() != OUT_PATH.resolve():
        shutil.copy2(exported, OUT_PATH)
    print(f"Exported ONNX model to {OUT_PATH} ({OUT_PATH.stat().st_size / (1024 * 1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
