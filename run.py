"""Main-thread macOS camera authorization launcher for «Цифровой наблюдатель КОИБ»."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import cv2


def authorize_camera_main_thread(camera_index: int) -> bool:
    """Probe camera on the macOS main thread so TCC authorization can run safely."""
    cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
    opened = cap.isOpened()
    if opened:
        cap.read()
    cap.release()
    return opened


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launch KOIB Digital Observer with macOS main-thread camera auth."
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Camera index to authorize on macOS main thread (default: 0).",
    )
    args, streamlit_args = parser.parse_known_args()

    env = os.environ.copy()
    if sys.platform == "darwin":
        granted = authorize_camera_main_thread(args.camera_index)
        if granted:
            print(f"[KOIB] Доступ к камере (индекс {args.camera_index}) подтверждён.")
        else:
            print(
                f"[KOIB] Предупреждение: камера (индекс {args.camera_index}) не открылась. "
                "Проверьте «Системные настройки → Конфиденциальность и безопасность → Камера» "
                "для вашего терминала или используйте загрузку видеофайла."
            )
        # Prevent OpenCV inside Streamlit's worker thread from spinning macOS main run loop.
        env["OPENCV_AVFOUNDATION_SKIP_AUTH"] = "1"

    has_address_flag = any(
        arg == "--server.address" or arg.startswith("--server.address=")
        for arg in streamlit_args
    )
    if not has_address_flag:
        streamlit_args = ["--server.address", "127.0.0.1", *streamlit_args]

    app_path = str(Path(__file__).resolve().parent / "app.py")
    cmd = [sys.executable, "-m", "streamlit", "run", app_path, *streamlit_args]
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
