"""Build standalone Windows (.zip) and macOS (.app.zip) desktop releases via PyInstaller."""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"


def _ensure_weights() -> Path:
    weights = ROOT / "yolov8n.pt"
    if not weights.is_file():
        # Ultralytics saves the downloaded file relative to the process cwd.
        subprocess.run(
            [sys.executable, "-c", "from ultralytics import YOLO; YOLO('yolov8n.pt')"],
            cwd=ROOT, check=True,
        )
    if not weights.is_file():
        raise FileNotFoundError(f"Expected YOLO weights at {weights}")
    return weights


def _patch_macos_plist(app_path: Path) -> None:
    plist_path = app_path / "Contents" / "Info.plist"
    if not plist_path.is_file():
        raise FileNotFoundError(plist_path)
    with plist_path.open("rb") as fh:
        plist = plistlib.load(fh)
    plist["CFBundleIdentifier"] = "io.koib.digitalobserver"
    plist["CFBundleDisplayName"] = "Цифровой наблюдатель КОИБ"
    plist["CFBundleShortVersionString"] = "1.0.0"
    plist["NSCameraUsageDescription"] = (
        "Камера используется только в ОЗУ для обезличенного мониторинга зоны КОИБ без записи видео."
    )
    with plist_path.open("wb") as fh:
        plistlib.dump(plist, fh)


def main() -> int:
    weights = _ensure_weights()
    sep = ";" if os.name == "nt" else ":"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--collect-all",
        "streamlit",
        "--collect-all",
        "ultralytics",
        "--collect-all",
        "lap",
        "--collect-data",
        "cv2",
        "--collect-data",
        "av",
        "--hidden-import",
        "core",
        "--hidden-import",
        "core.appearance",
        "--hidden-import",
        "core.baseline",
        "--hidden-import",
        "core.lan_client",
        "--hidden-import",
        "core.lan_hub",
        "--hidden-import",
        "core.monitor",
        "--hidden-import",
        "core.multi_camera",
        "--hidden-import",
        "core.privacy",
        "--hidden-import",
        "core.report",
        "--hidden-import",
        "core.video_source",
        "--add-data",
        f"{ROOT / 'app.py'}{sep}.",
        "--add-data",
        f"{ROOT / 'core'}{sep}core",
        "--add-data",
        f"{ROOT / '.streamlit'}{sep}.streamlit",
        "--add-data",
        f"{weights}{sep}.",
    ]

    if sys.platform == "darwin":
        cmd.extend(
            [
                "--windowed",
                "--name",
                "KOIB Digital Observer",
                "--osx-bundle-identifier",
                "io.koib.digitalobserver",
            ]
        )
    else:
        cmd.extend(["--name", "KOIB-Digital-Observer"])

    cmd.append(str(ROOT / "desktop_entry.py"))
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        app_path = DIST_DIR / "KOIB Digital Observer.app"
        _patch_macos_plist(app_path)
        # Editing Info.plist invalidates PyInstaller's existing outer signature.
        # The nested binaries were already signed by PyInstaller.
        subprocess.run(["codesign", "--force", "--sign", "-", str(app_path)], check=True)
        subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app_path)], check=True)
        zip_path = DIST_DIR / "KOIB-Digital-Observer-macOS-arm64.zip"
        if zip_path.exists():
            zip_path.unlink()
        subprocess.run(
            ["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(app_path), str(zip_path)],
            check=True,
        )
        print(f"Built macOS release: {zip_path}")
    else:
        folder = DIST_DIR / "KOIB-Digital-Observer"
        archive_base = DIST_DIR / "KOIB-Digital-Observer-Windows-x64"
        zip_path = archive_base.with_suffix(".zip")
        if zip_path.exists():
            zip_path.unlink()
        shutil.make_archive(str(archive_base), "zip", root_dir=str(DIST_DIR), base_dir=folder.name)
        print(f"Built Windows release: {zip_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
