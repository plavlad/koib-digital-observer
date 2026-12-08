"""Standalone desktop entry point for «Цифровой наблюдатель КОИБ» (Windows / macOS)."""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path


def _bundle_root() -> Path:
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    return Path(__file__).resolve().parent


def _find_free_port(start_port: int = 8501) -> int:
    for port in range(start_port, start_port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def _open_browser_when_ready(url: str) -> None:
    health_url = f"{url}/_stcore/health"
    for _ in range(90):
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.4)


def _authorize_macos_camera(camera_index: int = 0) -> None:
    try:
        import cv2

        cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            cap.read()
        cap.release()
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Запуск настольного наблюдателя КОИБ")
    parser.add_argument("--video-only", action="store_true", help="Не запрашивать доступ к камере при запуске")
    parser.add_argument("--no-browser", action="store_true", help="Не открывать окно браузера автоматически")
    args = parser.parse_args()
    root = _bundle_root()
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    bundled_weights = root / "yolov8n.pt"
    if bundled_weights.is_file():
        os.environ.setdefault("KOIB_MODEL_PATH", str(bundled_weights))

    if getattr(sys, "frozen", False):
        # The OpenCV loader imports cv2 a second time to find the native module.
        # In a PyInstaller bundle its native directory must precede the package.
        sys.OpenCV_REPLACE_SYS_PATH_0 = True

    if sys.platform == "darwin":
        if not args.video_only:
            _authorize_macos_camera(0)
        os.environ["OPENCV_AVFOUNDATION_SKIP_AUTH"] = "1"

    port = _find_free_port(8501)
    url = f"http://127.0.0.1:{port}"
    if not args.no_browser:
        threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()
    print(f"[KOIB] {url}", flush=True)

    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit",
        "run",
        str(root / "app.py"),
        "--global.developmentMode=false",
        "--server.headless=true",
        "--server.address=127.0.0.1",
        f"--server.port={port}",
        "--browser.gatherUsageStats=false",
    ]
    return int(stcli.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
