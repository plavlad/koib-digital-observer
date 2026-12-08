from types import SimpleNamespace

import numpy as np
import pytest

from core import rfdetr_detector as detector


class FixedDetector:
    def __init__(self):
        self.input = None

    def predict(self, image, threshold):
        self.input = (np.array(image), threshold)
        return SimpleNamespace(
            xyxy=np.array([[-2, 15, 50, 80], [12, 12, 30, 30], [40, 4, 55, 33], [float("nan"), 1, 20, 25]]),
            confidence=np.array([.9, .88, .3, .9]),
            class_id=np.array([1, 3, 1, 1]),
        )


def test_tracked_person_only_and_independent_reset():
    backend = FixedDetector()
    first = detector.RFDETRTracker(backend)
    second = detector.RFDETRTracker(backend)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[:, :, 2] = 123
    d1 = first.detect(frame, .47)
    assert len(d1) == 1
    assert (d1[0].x1, d1[0].y2) == (0, 80)
    assert backend.input[0][0, 0].tolist() == [123, 0, 0]
    assert backend.input[1] == .47
    d2 = second.detect(frame, .47)
    assert len(d2) == 1
    assert first._tracker is not second._tracker
    assert first.detect(frame, .47)[0].track_id == d1[0].track_id
    first.reset()
    assert first._tracker is None and second._tracker is not None


def test_bad_path_rejected_before_backend_import(tmp_path, monkeypatch):
    monkeypatch.setattr(detector.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(detector.platform, "machine", lambda: "arm64")
    with pytest.raises(ValueError, match="mlpackage"):
        detector.open_local_rfdetr(str(tmp_path / "weights.pt"))

    package = tmp_path / "example.mlpackage"
    package.mkdir()
    (package / "Manifest.json").touch()
    with pytest.raises(ValueError, match="метаданных"):
        detector.open_local_rfdetr(str(package))

    package.with_name(package.name + ".rfdetr.json").write_text(
        '{"metadata":{"format":"coreml","task":"detect",'
        '"variant":"rfdetr-nano","class_id_to_name":{"1":"car"}}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="COCO"):
        detector.open_local_rfdetr(str(package))


def test_invalid_opt_in_never_starts_a_camera(monkeypatch, tmp_path):
    from pathlib import Path
    from unittest.mock import patch

    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("KOIB_RFDETR_MODEL_PATH", str(tmp_path / "missing.mlpackage"))
    path = Path(__file__).resolve().parents[1] / "app.py"
    with patch("core.video_source.WebcamSource", side_effect=AssertionError("must not open")):
        app = AppTest.from_file(str(path), default_timeout=30).run()
        model_threshold = next(x for x in app.slider if x.label == "Порог уверенности RF-DETR Nano")
        assert model_threshold.value == pytest.approx(.47)
        next(x for x in app.button if x.label == "Запустить").click().run()
    assert not app.exception
    assert any("RF-DETR Nano не загрузилась" in x.value for x in app.error)
    assert not app.session_state["running"]
