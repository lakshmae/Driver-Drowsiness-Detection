"""
Stateful temporal drowsiness detector for DriverGuard AI.

Implements:
  - Six explicit driver states:
      INITIALIZING, NO FACE DETECTED, UNCERTAIN, AWAKE, EYES CLOSED, DROWSINESS DETECTED
  - Baseline consecutive closed-eye frame counter (EYE_CLOSED_THRESHOLD = 20)
    plus optional FPS-independent time-based threshold.
  - Original threshold-progress drowsiness score:
      min(int((closed_eye_counter / eye_closed_threshold) * 100), 100)
  - Fixed alarm cooldown logic that decrements properly both during sustained
    eye closure and after reopening eyes, preventing overlapping alarms while
    still repeating alerts if eyes remain closed beyond cooldown.
  - Temporal state reset when the driver disappears from frame.
  - Optional Hybrid LSTM temporal scoring when valid LSTM weights are loaded.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import config


@dataclass
class DrowsinessSnapshot:
    status: str
    left_eye_state: str
    right_eye_state: str
    left_closed_prob: Optional[float]
    right_closed_prob: Optional[float]
    closed_eye_counter: int
    closure_duration_sec: float
    drowsiness_score: int
    trigger_alarm: bool
    new_drowsiness_event: bool
    alert_count: int
    max_score_seen: int
    max_closure_duration_sec: float
    lstm_drowsy_prob: Optional[float] = None
    reason: str = ""


class DrowsinessDetector:
    """Tracks consecutive eye closure and emits non-overlapping drowsiness alerts."""

    def __init__(
        self,
        frame_threshold: int = config.EYE_CLOSED_THRESHOLD,
        use_time_threshold: bool = False,
        time_threshold_sec: float = config.EYE_CLOSED_SECONDS_THRESHOLD,
        cnn_threshold: float = config.CNN_THRESHOLD,
        alarm_cooldown_sec: float = config.ALARM_COOLDOWN_SECONDS,
        uncertain_margin: float = 0.05,
    ) -> None:
        self.frame_threshold = max(1, int(frame_threshold))
        self.use_time_threshold = bool(use_time_threshold)
        self.time_threshold_sec = max(0.2, float(time_threshold_sec))
        self.cnn_threshold = float(cnn_threshold)
        self.alarm_cooldown_sec = max(0.7, float(alarm_cooldown_sec))
        self.uncertain_margin = float(uncertain_margin)

        self.closed_eye_counter: int = 0
        self.closure_start_ts: Optional[float] = None
        self.last_alarm_ts: Optional[float] = None
        self.alert_count: int = 0
        self.in_drowsy_episode: bool = False
        self.max_score_seen: int = 0
        self.max_closure_duration_sec: float = 0.0
        self._no_face_streak: int = 0

    def reset(self) -> None:
        self.closed_eye_counter = 0
        self.closure_start_ts = None
        self.last_alarm_ts = None
        self.alert_count = 0
        self.in_drowsy_episode = False
        self.max_score_seen = 0
        self.max_closure_duration_sec = 0.0
        self._no_face_streak = 0

    def _classify_single_eye(self, closed_prob: float) -> str:
        return "Closed" if closed_prob > self.cnn_threshold else "Open"

    def update_no_face(self, reason: str = "No driver detected") -> DrowsinessSnapshot:
        """Reset temporal counters after brief absence so stale state never carries over."""
        self._no_face_streak += 1
        # Reset immediately after 3 missed frames (~0.1s-0.2s) to avoid false persistence
        if self._no_face_streak >= 3:
            self.closed_eye_counter = 0
            self.closure_start_ts = None
            self.in_drowsy_episode = False

        return DrowsinessSnapshot(
            status=config.STATE_NO_FACE,
            left_eye_state="Unknown",
            right_eye_state="Unknown",
            left_closed_prob=None,
            right_closed_prob=None,
            closed_eye_counter=self.closed_eye_counter,
            closure_duration_sec=0.0,
            drowsiness_score=0,
            trigger_alarm=False,
            new_drowsiness_event=False,
            alert_count=self.alert_count,
            max_score_seen=self.max_score_seen,
            max_closure_duration_sec=self.max_closure_duration_sec,
            reason=reason,
        )

    def update_uncertain(self, reason: str = "Low eye visibility") -> DrowsinessSnapshot:
        """Handle frames where face exists but eye keypoints/crops are unreliable."""
        self._no_face_streak = 0
        return DrowsinessSnapshot(
            status=config.STATE_UNCERTAIN,
            left_eye_state="Uncertain",
            right_eye_state="Uncertain",
            left_closed_prob=None,
            right_closed_prob=None,
            closed_eye_counter=self.closed_eye_counter,
            closure_duration_sec=0.0,
            drowsiness_score=self._compute_score(0.0),
            trigger_alarm=False,
            new_drowsiness_event=False,
            alert_count=self.alert_count,
            max_score_seen=self.max_score_seen,
            max_closure_duration_sec=self.max_closure_duration_sec,
            reason=reason,
        )

    def _compute_score(self, closure_duration_sec: float) -> int:
        if self.use_time_threshold:
            raw = int((closure_duration_sec / self.time_threshold_sec) * 100)
        else:
            raw = int((self.closed_eye_counter / self.frame_threshold) * 100)
        return min(max(raw, 0), 100)

    def update(
        self,
        left_closed_prob: float,
        right_closed_prob: float,
        timestamp: Optional[float] = None,
        lstm_drowsy_prob: Optional[float] = None,
    ) -> DrowsinessSnapshot:
        now = time.monotonic() if timestamp is None else float(timestamp)
        self._no_face_streak = 0

        left_state = self._classify_single_eye(left_closed_prob)
        right_state = self._classify_single_eye(right_closed_prob)

        # Check near-boundary uncertainty when both eyes are borderline
        left_near_boundary = abs(left_closed_prob - self.cnn_threshold) < self.uncertain_margin
        right_near_boundary = abs(right_closed_prob - self.cnn_threshold) < self.uncertain_margin

        if left_state == "Closed" and right_state == "Closed":
            self.closed_eye_counter += 1
            if self.closure_start_ts is None:
                self.closure_start_ts = now
            closure_duration = max(0.0, now - self.closure_start_ts)
            if closure_duration > self.max_closure_duration_sec:
                self.max_closure_duration_sec = closure_duration

            score = self._compute_score(closure_duration)
            if score > self.max_score_seen:
                self.max_score_seen = score

            threshold_reached = (
                closure_duration >= self.time_threshold_sec
                if self.use_time_threshold
                else self.closed_eye_counter >= self.frame_threshold
            )
            if lstm_drowsy_prob is not None and lstm_drowsy_prob > 0.7 and self.closed_eye_counter >= 5:
                threshold_reached = True

            trigger_alarm = False
            new_event = False

            if threshold_reached:
                status = config.STATE_DROWSY
                if not self.in_drowsy_episode:
                    self.in_drowsy_episode = True
                    new_event = True
                # Time-based cooldown works reliably both during sustained closure and recovery
                if self.last_alarm_ts is None or (now - self.last_alarm_ts) >= self.alarm_cooldown_sec:
                    trigger_alarm = True
                    self.last_alarm_ts = now
                    self.alert_count += 1
            else:
                status = config.STATE_EYES_CLOSED

            return DrowsinessSnapshot(
                status=status,
                left_eye_state=left_state,
                right_eye_state=right_state,
                left_closed_prob=left_closed_prob,
                right_closed_prob=right_closed_prob,
                closed_eye_counter=self.closed_eye_counter,
                closure_duration_sec=closure_duration,
                drowsiness_score=score,
                trigger_alarm=trigger_alarm,
                new_drowsiness_event=new_event,
                alert_count=self.alert_count,
                max_score_seen=self.max_score_seen,
                max_closure_duration_sec=self.max_closure_duration_sec,
                lstm_drowsy_prob=lstm_drowsy_prob,
                reason="Both eyes classified as closed.",
            )

        # If one eye is closed and the other is borderline/open, or both are borderline,
        # avoid false drowsiness escalation while resetting closed-eye streak when eyes open.
        if left_state == "Open" and right_state == "Open":
            self.closed_eye_counter = 0
            self.closure_start_ts = None
            self.in_drowsy_episode = False
            status = config.STATE_UNCERTAIN if (left_near_boundary and right_near_boundary) else config.STATE_AWAKE
            return DrowsinessSnapshot(
                status=status,
                left_eye_state=left_state,
                right_eye_state=right_state,
                left_closed_prob=left_closed_prob,
                right_closed_prob=right_closed_prob,
                closed_eye_counter=0,
                closure_duration_sec=0.0,
                drowsiness_score=0,
                trigger_alarm=False,
                new_drowsiness_event=False,
                alert_count=self.alert_count,
                max_score_seen=self.max_score_seen,
                max_closure_duration_sec=self.max_closure_duration_sec,
                lstm_drowsy_prob=lstm_drowsy_prob,
                reason="Both eyes open." if status == config.STATE_AWAKE else "Borderline prediction confidence.",
            )

        # Mixed eye states (one open, one closed - e.g. head angle / wink / shadow)
        self.closed_eye_counter = 0
        self.closure_start_ts = None
        self.in_drowsy_episode = False
        return DrowsinessSnapshot(
            status=config.STATE_UNCERTAIN,
            left_eye_state=left_state,
            right_eye_state=right_state,
            left_closed_prob=left_closed_prob,
            right_closed_prob=right_closed_prob,
            closed_eye_counter=0,
            closure_duration_sec=0.0,
            drowsiness_score=0,
            trigger_alarm=False,
            new_drowsiness_event=False,
            alert_count=self.alert_count,
            max_score_seen=self.max_score_seen,
            max_closure_duration_sec=self.max_closure_duration_sec,
            lstm_drowsy_prob=lstm_drowsy_prob,
            reason=f"Asymmetric eye prediction (L={left_state}, R={right_state}).",
        )
