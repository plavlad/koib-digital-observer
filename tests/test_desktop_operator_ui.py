"""Public operator workflow, entirely in-memory synthetic frames / mocks; no camera."""
import io
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from core.monitor import AnomalyEvent
from core.video_source import VideoInputError


def _app():
    path = Path(__file__).resolve().parents[1] / 'app.py'
    return AppTest.from_file(str(path), default_timeout=30).run()


def _widget(test, kind, label):
    return next(w for w in test.get(kind) if w.label == label)


def _clip(n=5):
    buf = io.BytesIO()
    rng = np.random.default_rng(42)
    with av.open(buf, 'w', format='mp4') as container:
        stream = container.add_stream('mpeg4', rate=8)
        stream.width, stream.height, stream.pix_fmt = 96, 64, 'yuv420p'
        for _ in range(n):
            pixels = rng.integers(30, 190, (64,96,3), dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="bgr24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buf.getvalue()


def _choose_file(at):
    _widget(at, 'segmented_control', 'Источник КОИБ-1').set_value('Видеофайл (.mp4/.avi)').run()
    return at.get('file_uploader')[0]


def test_empty_dashboard_and_invalid_setup_do_not_open_camera_or_offer_reports():
    with patch('core.video_source.WebcamSource', side_effect=AssertionError("camera must stay closed")):
        at = _app()
        assert not at.exception and not at.get('download_button') and not at.metric
        _choose_file(at)
        assert _widget(at, 'button', 'Запустить').disabled
        assert any('Выберите видеофайл КОИБ-1' in e.value for e in at.info)
        _widget(at, 'segmented_control', 'Конфигурация камер').set_value('2 камеры (связка)').run()
        _widget(at,'radio','Источник КОИБ-2').set_value('Веб-камера (индекс 1+)').run()
        assert _widget(at,'button','Запустить').disabled
        assert any('синхронизировать' in e.value for e in at.info)


def test_real_replay_report_survives_bad_source_and_layout_edits(monkeypatch, tmp_path):
    # Missing model is intentional: a report must explicitly retain the gap rather
    # than invent observations. Real decode, UI rerun, export, settings and reset.
    monkeypatch.setenv('KOIB_MODEL_PATH', str(tmp_path / 'no-model.pt'))
    at = _app()
    _widget(at,'toggle','Автокалибровка пустой сцены при старте').set_value(False).run()
    _choose_file(at).upload('private-synthetic-name.mp4', _clip(), 'video/mp4').run()
    captured = []
    import core.report as report
    original = report.generate_txt_report
    def capture(summary, *args, **kwargs):
        data = original(summary, *args, **kwargs)
        captured.append(data.decode())
        return data
    with patch('core.report.generate_txt_report', side_effect=capture):
        _widget(at, 'button', 'Запустить').click().run()
        assert not at.exception
        assert at.session_state['monitor1'].last_timestamp_sec == pytest.approx(.5)
        assert len(at.get('download_button')) == 3 and len(captured) == 1
        assert 'private-synthetic-name' not in captured[-1] and 'Неполное наблюдение' in captured[-1]
        assert any('до конца' in i.value for i in at.info)
        previous = at.session_state['monitor1']
        _widget(at,'segmented_control','Конфигурация камер').set_value('2 камеры (связка)').run()
        _widget(at,'toggle','Только силуэты / ЧБ').set_value(True).run()
        assert not at.exception
        assert at.session_state['monitor1'] is previous and not previous.config.silhouette_mode
        assert '1 камера (КОИБ-1)' in captured[-1] and '2 камеры' not in captured[-1]
        at.get('file_uploader')[0].upload('unopenable.mp4',b'not a movie','video/mp4').run()
        _widget(at,'button','Запустить').click().run()
        assert not at.exception
        assert any('Новый сеанс не начат' in e.value for e in at.error)
        assert at.session_state['monitor1'] is previous and len(at.get('download_button')) == 3
        _widget(at,'button','Сбросить сессию').click().run()
        assert not at.exception and not at.get('download_button') and not at.metric


def test_extreme_roi_keeps_valid_10_percent_span_in_single_and_dual_modes():
    at = _app()
    _widget(at,'toggle','Весь кадр (100% изображения)').set_value(False).run()
    _widget(at,'slider','Позиция X (%)').set_value(90).run()
    _widget(at,'slider','Позиция Y (%)').set_value(90).run()
    assert not at.exception
    assert sum('10 (до края кадра)' in c.value for c in at.caption) == 2
    _widget(at,'segmented_control','Конфигурация камер').set_value('2 камеры (связка)').run()
    _widget(at,'slider','КОИБ-2 X (%)').set_value(90).run()
    assert not at.exception and any('КОИБ-2 Ширина (%): 10' in c.value for c in at.caption)


def test_validation_releases_second_source_and_replays_primed_frame_once():
    import app
    class Source:
        def __init__(self, packets):
            self.packets = iter(packets)
            self.released = False
        def read(self):
            return next(self.packets, (False, None, 0.))
        def is_opened(self):
            return True
        def release(self):
            self.released = True
    img = np.zeros((3,4,3), np.uint8)
    first, empty = Source([(True,img,0.),(True,img,.1)]), Source([])
    with patch.object(app,'WebcamSource',side_effect=[first,empty]), ExitStack() as stack:
        primed = app._open_source(stack,'One',False,None,0)
        assert primed.read()[2] == 0. and primed.read()[2] == .1 and not primed.read()[0]
        with pytest.raises(VideoInputError, match='первого кадра'):
            app._open_source(stack,'Two',False,None,1)
    assert first.released and empty.released


def test_stopped_network_report_retains_only_frozen_telemetry():
    import app
    from unittest.mock import Mock
    node = dict(online=False, observation_complete=True, approaches=4,
                preview_rgb=np.zeros((20,20,3),np.uint8))
    event = AnomalyEvent("0", 0., "test", "camera", 1., "original")
    hub = Mock(is_running=True)
    hub.get_nodes_snapshot.return_value = [node]
    hub.merged_remote_events.return_value = [event]
    hub.merged_remote_activity_log.return_value = []
    frozen = app.ReportNetwork.from_hub(hub)
    node['approaches'] = 99
    event.details = 'later'
    assert frozen.approaches == 4 and not frozen.complete and frozen.events[0].details == 'original'
    assert 'preview_rgb' not in repr(frozen)


def test_transmission_only_reports_failed_send_not_zero_detections_or_export():
    with patch('core.lan_client.LanNodeClient') as client:
        client.return_value.send_pixelated_frame.return_value = (False, [], {})
        at = _app()
        _widget(at,'segmented_control','Роль устройства').set_value('Узел-камера').run()
        _widget(at,'segmented_control','Где считать ИИ').set_value('На Хосте (Host AI)').run()
        _choose_file(at).upload('generated.mp4', _clip(2), 'video/mp4').run()
        _widget(at,'button','Запустить').click().run()
        assert not at.exception and not at.get('download_button') and not at.metric
        assert any('Хост не подтвердил' in w.value for w in at.warning)
        assert any('Проверяйте результат на Хосте' in i.value for i in at.info)


def test_lan_listen_failure_is_recoverable_without_opening_a_port():
    with patch('core.lan_hub.LanHubServer.start', side_effect=OSError('occupied')):
        at = _app()
        _widget(at,'segmented_control','Роль устройства').set_value('Хост (главный)').run()
        _widget(at,'toggle','Обрабатывать кадры узлов на Хосте').set_value(False).run()
        pin = _widget(at,'text_input','PIN-код доступа в сеть')
        assert len(pin.value) == 6 and pin.value.isdecimal()
        pin.set_value('').run()
        assert _widget(at,'button','Запустить Хост').disabled
        _widget(at,'text_input','PIN-код доступа в сеть').set_value('582104').run()
        _widget(at,'button','Запустить Хост').click().run()
        assert not at.exception and at.session_state['lan_hub'] is None
        assert any('Хост не запущен' in w.value for w in at.error)


def test_common_source_cannot_confirm_two_angles_and_separate_angle_has_own_direction():
    at = _app()
    _widget(at,'segmented_control','Конфигурация камер').set_value('2 камеры (связка)').run()
    _widget(at,'segmented_control','Режим связки').set_value('Два ракурса одного КОИБ').run()
    assert _widget(at,'button','Запустить').disabled and any('независимых ракурсов' in e.value for e in at.info)
    _widget(at,'radio','Источник КОИБ-2').set_value('Веб-камера (индекс 1+)').run()
    assert not _widget(at,'button','Запустить').disabled
    _widget(at,'selectbox','Ближняя сторона КОИБ-2').set_value('Сверху').run()
    assert _widget(at,'selectbox','Ближняя сторона зоны движения').value == 'Снизу'
    assert not at.exception
