"""Small regression tests for desktop launcher behavior without opening devices."""

import sys

from streamlit.web import cli
import desktop_entry


def test_video_only_boot_never_queries_camera_or_opens_browser(monkeypatch, tmp_path):
    opened = []
    observed = {}
    monkeypatch.setattr(desktop_entry, "_bundle_root", lambda: tmp_path)
    monkeypatch.setattr(desktop_entry.sys, "platform", "darwin")
    monkeypatch.setattr(desktop_entry.os, "chdir", lambda _: None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", ["KOIB", "--video-only", "--no-browser"])
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "OpenCV_REPLACE_SYS_PATH_0", False, raising=False)
    monkeypatch.setattr(desktop_entry, "_find_free_port", lambda _: 8540)
    monkeypatch.setattr(desktop_entry, "_authorize_macos_camera", lambda _: opened.append("camera"))
    monkeypatch.setattr(desktop_entry, "_open_browser_when_ready", lambda _: opened.append("browser"))
    monkeypatch.delenv("OPENCV_AVFOUNDATION_SKIP_AUTH", raising=False)

    def fake_main():
        observed["args"] = list(sys.argv)
        return 0

    monkeypatch.setattr(cli, "main", fake_main)
    assert desktop_entry.main() == 0
    assert opened == []
    assert sys.OpenCV_REPLACE_SYS_PATH_0 is True
    assert "--server.address=127.0.0.1" in observed["args"]
    assert "--server.port=8540" in observed["args"]
    assert str(tmp_path / "app.py") in observed["args"]
