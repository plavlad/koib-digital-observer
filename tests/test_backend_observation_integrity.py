"""Offline regressions for repeated frames, remote geometry and session boundaries."""

import numpy as np
import pytest

from core.lan_client import LanNodeClient
from core.lan_hub import LanHubServer
from core.vision_events import Crossings


def test_repeated_timestamps_do_not_supply_independent_crossing_evidence():
    counter = Crossings()
    # Just one real frame at each end, each decoded twice. Not a crossing.
    observations = [(0.0, .2), (0.0, .2), (.1, .8), (.1, .8)]
    assert [event for ts, y in observations for event in counter.update(ts, {7: y})] == []
    counter.reset()
    # Duplicates also must not break an otherwise valid path.
    observations = [(0.0, .2), (.1, .3), (.1, .3), (.2, .75), (.3, .8)]
    assert [event for ts, y in observations for event in counter.update(ts, {7: y})] == [(7, 1)]


def _packet(frame, width=160):
    return {
        'node_id': 'synthetic', 'timestamp_sec': 1.0, 'auto_calibrate_on_start': False,
        'mean_brightness': 120.0, 'std_dev': 45.0,
        'frame_jpeg_b64': LanNodeClient._encode_small_jpeg_b64(frame, width),
    }


@pytest.mark.parametrize('shape,width,encoded,analysis', [
    ((180, 320), 160, (90, 160), (360, 640)),
    ((320, 180), 90, (160, 90), (640, 360)),
    ((60, 256), 64, (15, 64), (60, 256)),
])
def test_host_input_and_preview_keep_node_aspect_ratio(shape, width, encoded, analysis):
    processed = []

    def detector(frame, conf):
        processed.append(frame.shape[:2])
        return []

    hub = LanHubServer(yolo_detector=detector)
    payload = _packet(np.full((*shape, 3), 120, np.uint8), width)
    assert hub._decode_b64_bgr(payload['frame_jpeg_b64']).shape[:2] == encoded
    response = hub._handle_host_ai_frame(payload)
    assert response['ok'] and processed == [analysis]
    assert hub.get_nodes_snapshot()[0]['preview_rgb'].shape[:2] == analysis


@pytest.mark.parametrize('command', ['reset', 'calibrate_zero'])
def test_reset_or_calibration_during_inference_cannot_publish_old_frame(command):
    # Deterministic interleaving without timing/sleep or a network server:
    # the operator changes the session while YOLO is processing its old frame.
    def detector(frame, conf):
        hub.queue_command_all(command)
        return []
    hub = LanHubServer(yolo_detector=detector, associate_node_boxes=True)
    packet = _packet(np.full((90, 160, 3), 120, np.uint8))
    reply = hub._handle_host_ai_frame(packet)
    assert reply['ok'] and reply['frame_discarded']
    [n] = hub.get_nodes_snapshot()
    assert n['preview_rgb'] is None and not n['observation_complete']
    assert not n['is_calibrated'] and not n['is_occluded']
    assert hub._nodes['synthetic'].box_tracks.last_ts is None
    # A new frame really is usable again; calibration still gets its own fresh sample.
    hub.set_yolo_detector(lambda frame, conf: [])
    assert hub._handle_host_ai_frame({**packet, 'timestamp_sec': 1.2})['ok']
    [n] = hub.get_nodes_snapshot()
    assert n['preview_rgb'] is not None
    assert n['observation_complete'] is (command == 'reset')


def test_host_reset_restarts_explicitly_requested_auto_calibration():
    hub = LanHubServer(yolo_detector=lambda frame, conf: [])
    packet = _packet(np.full((90, 160, 3), 120, np.uint8))
    hub._handle_host_ai_frame({**packet, 'auto_calibrate_on_start': True})
    hub.queue_command_all('reset')
    assert hub._nodes['synthetic'].monitor.calibrator.is_calibrating
