"""Unit tests for temporal drowsiness detection, states, and alarm cooldown logic."""

from __future__ import annotations

import config
from src.drowsiness_detector import DrowsinessDetector


def test_awake_and_normal_blink_do_not_trigger_alarm():
    det = DrowsinessDetector(frame_threshold=20, alarm_cooldown_sec=3.0)

    # Open eyes -> AWAKE
    s0 = det.update(0.1, 0.2, timestamp=0.0)
    assert s0.status == config.STATE_AWAKE
    assert s0.closed_eye_counter == 0
    assert s0.drowsiness_score == 0
    assert s0.trigger_alarm is False

    # Short blink (5 frames < 20 threshold) -> EYES CLOSED, no alarm
    for i in range(1, 6):
        s = det.update(0.9, 0.85, timestamp=float(i) * 0.04)
        assert s.status == config.STATE_EYES_CLOSED
        assert s.closed_eye_counter == i
        assert s.trigger_alarm is False

    # Reopen eyes -> resets counter and returns AWAKE
    s_open = det.update(0.15, 0.1, timestamp=0.3)
    assert s_open.status == config.STATE_AWAKE
    assert s_open.closed_eye_counter == 0
    assert s_open.drowsiness_score == 0


def test_prolonged_closure_triggers_drowsiness_and_repeats_after_cooldown():
    det = DrowsinessDetector(frame_threshold=20, alarm_cooldown_sec=2.0)

    # 19 closed frames -> below threshold
    for i in range(1, 20):
        s = det.update(0.95, 0.92, timestamp=10.0 + i * 0.05)
        assert s.status == config.STATE_EYES_CLOSED
        assert s.trigger_alarm is False

    # 20th frame -> DROWSINESS DETECTED + first alarm
    s20 = det.update(0.95, 0.92, timestamp=11.0)
    assert s20.status == config.STATE_DROWSY
    assert s20.drowsiness_score == 100
    assert s20.trigger_alarm is True
    assert s20.new_drowsiness_event is True
    assert s20.alert_count == 1

    # Next frame within cooldown -> still DROWSY, no overlapping alarm
    s21 = det.update(0.95, 0.92, timestamp=11.5)
    assert s21.status == config.STATE_DROWSY
    assert s21.trigger_alarm is False
    assert s21.new_drowsiness_event is False

    # Sustained closure beyond cooldown (>= 2.0s later) -> repeats alarm cleanly
    s_repeat = det.update(0.95, 0.92, timestamp=13.1)
    assert s_repeat.status == config.STATE_DROWSY
    assert s_repeat.trigger_alarm is True
    assert s_repeat.alert_count == 2


def test_no_face_resets_temporal_counter_and_asymmetric_eyes_are_uncertain():
    det = DrowsinessDetector(frame_threshold=10)
    for i in range(5):
        det.update(0.9, 0.9, timestamp=float(i) * 0.1)
    assert det.closed_eye_counter == 5

    # 3 consecutive missed frames -> resets counter
    det.update_no_face()
    det.update_no_face()
    s3 = det.update_no_face()
    assert s3.status == config.STATE_NO_FACE
    assert s3.closed_eye_counter == 0

    # Asymmetric eye prediction (left closed, right open) -> UNCERTAIN
    s_asym = det.update(0.9, 0.1, timestamp=1.0)
    assert s_asym.status == config.STATE_UNCERTAIN
    assert s_asym.closed_eye_counter == 0
