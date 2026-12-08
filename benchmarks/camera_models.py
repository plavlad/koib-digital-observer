"""Small reproducible CPU smoke benchmark; not a camera accuracy survey."""
import argparse
import json
from pathlib import Path
import platform
from statistics import median, quantiles
import sys
import time

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.privacy import anonymize_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, nargs="+", help="Existing local Ultralytics .pt files you trust")
    parser.add_argument("--rounds", default=8, type=int)
    parser.add_argument("--threads", default=4, type=int)
    args = parser.parse_args()
    if args.rounds < 2 or args.threads < 1:
        parser.error("Use at least two rounds and one CPU thread.")
    for path in args.weights:
        if not path.is_file() or path.suffix != ".pt":
            parser.error(f"Existing .pt weights required; no automatic download: {path}")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    names = ("bus.jpg", "zidane.jpg")
    assets = Path(ultralytics.__file__).parent / "assets"
    original = {name: cv2.imread(str(assets/name)) for name in names}
    if not all(img is not None for img in original.values()):
        parser.error("Bundled Ultralytics sample images not found.")
    # Deterministic non-person scene, only suitable for a smoke check.
    grid = np.indices((480, 640)).sum(axis=0) // 32 % 2
    original["checkerboard"] = np.repeat((50+155*grid).astype(np.uint8)[..., None], 3, 2)
    fixtures = {name: anonymize_frame(img, 320, False) for name, img in original.items()}
    for path in args.weights:
        model = YOLO(str(path.resolve()))
        def predict(frame):
            return model.predict(frame, classes=[0], conf=.35, imgsz=640,
                                 verbose=False, device="cpu")[0]
        for frame in fixtures.values():
            predict(frame)
        timings = []
        counts = {}
        for _ in range(args.rounds):
            for name, frame in fixtures.items():
                started = time.perf_counter()
                result = predict(frame)
                timings.append((time.perf_counter()-started)*1000)
                counts.setdefault(name, []).append(len(result.boxes))
        print(json.dumps({
            "model": path.name, "machine": platform.machine(), "torch": torch.__version__,
            "ultralytics": ultralytics.__version__, "cpu_threads": args.threads,
            "frames": len(timings), "p50_ms": round(median(timings), 1),
            "p95_ms": round(quantiles(timings, n=20, method="inclusive")[-1], 1),
            "detections": {name: [min(values), max(values)] for name, values in counts.items()},
        }), flush=True)


if __name__ == "__main__":
    main()
