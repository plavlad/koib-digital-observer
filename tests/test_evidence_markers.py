"""Synthetic, camera-free checks of privacy defaults and report interpretation."""

import csv
import io
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.lan_hub import LanHubServer
from core.monitor import AnomalyEvent, Detection, KoibMonitor, MonitorConfig, calculate_reconciliation
from core.report import REPORT_COLUMNS, generate_csv_report, generate_txt_report


def test_appearance_comparison_is_opt_in_in_monitor_and_desktop():
    m = KoibMonitor()
    assert not m.config.enable_appearance_check
    frame = np.full((100, 100, 3), 130, np.uint8)
    with patch('core.monitor.extract_silhouette_signature', side_effect=AssertionError('unexpected collection')):
        for i in range(5):
            m.update(i / 10, 100, 100, [Detection(9, 20, 10, 60, 90)], 130, 40, anon_frame_bgr=frame)
    assert m.appearance_memory.active_cluster_count == 0

    from streamlit.testing.v1 import AppTest
    path = Path(__file__).resolve().parents[1] / 'app.py'
    with patch('core.video_source.WebcamSource', side_effect=AssertionError('unexpected camera')):
        app = AppTest.from_file(str(path), default_timeout=30).run()
    assert not app.exception
    assert next(t for t in app.toggle if 'сравнивать одежду' in t.label).value is False


def test_exports_distinguish_camera_node_and_summary_even_with_same_display_name():
    local = AnomalyEvent('00:00:02', 2, 'Потеря обзора', 'ID-01', .5, '', 'Оператор')
    hub = LanHubServer()
    hub._handle_edge_telemetry({'node_id': 'synthetic', 'events': [
        {'timecode': '00:00:03', 'timestamp_sec': 3, 'camera_name': 'Оператор', 'anomaly_type': 'Потеря обзора'}]})
    events = [local, *hub.merged_remote_events()]
    rec = calculate_reconciliation(1, 10, 1)
    export = generate_csv_report({'approaches': 1, 'last_timecode': '00:00:08'}, events, rec).decode('utf-8-sig')
    text = generate_txt_report({'approaches': 1, 'last_timecode': '00:00:08'}, events, rec).decode('utf-8')
    for rendered in (export, text):
        assert 'не официальный подсчёт' in rendered
        assert 'не идентифицирует человека' in rendered
        assert 'не подтверждают синхронизацию часов' in rendered
        assert 'ГАРАНТИЯ ПРИВАТНОСТИ' not in rendered
    rows = list(csv.DictReader(io.StringIO('\n'.join(line for line in export.splitlines() if not line.startswith('#')))))
    assert list(rows[0])[:6] == REPORT_COLUMNS
    assert [r['Источник метки'] for r in rows] == ['Локальная обработка кадра', 'Телеметрия внешнего узла',
                                                    'Расчёт по введённым данным и счётчику подходов']
    assert rows[-1]['Таймкод'] == '00:00:08' and 'не время отдельного события' in rows[-1]['Шкала времени']
    for row in rows:
        assert row['Источник метки'] in text and row['Шкала времени'] in text


def test_incomplete_coverage_never_creates_a_protocol_discrepancy_marker():
    result = calculate_reconciliation(1, 100, 1, observation_complete=False)
    export = generate_txt_report({'approaches': 1}, [], result).decode('utf-8')
    assert 'Неполное наблюдение' in export
    assert 'Метки не сформированы. Это не подтверждает отсутствие событий.' in export
    assert 'Метка проверки: расхождение' not in export


def test_disabling_opted_in_comparison_drops_descriptors_but_preserves_event_markers():
    m = KoibMonitor(MonitorConfig(enable_appearance_check=True))
    frame = np.full((120, 100, 3), (105, 80, 55), np.uint8)
    m.update(0, 100, 120, [Detection(9, 20, 10, 65, 110)], 130, 40, anon_frame_bgr=frame)
    assert m.appearance_memory.active_cluster_count == 1
    marker = AnomalyEvent('00:00:00', 0, 'Проверить кадр', 'ID-9', 0.1, '')
    m.events.append(marker)
    m.config.enable_appearance_check = False
    m.sync_calibrator_config()
    assert m.appearance_memory.active_cluster_count == 0 and m.events == [marker]
