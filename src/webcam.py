"""
Standalone OpenCV desktop webcam and video runner for DriverGuard AI.

Runs independently of Streamlit using `cv2.VideoCapture`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import cv2

import config
from src.alert_system import AlarmPlayer
from src.inference import DriverMonitoringPipeline
from src.model_loader import load_models
from src.session_manager import SessionManager
from src.utils import is_valid_frame


def run_desktop_detection(
    source: Union[int, str] = config.CAMERA_INDEX,
    width: int = config.CAMERA_WIDTH,
    height: int = config.CAMERA_HEIGHT,
    detection_mode: str = config.DEFAULT_DETECTION_MODE,
    performance_mode: str = "Balanced",
    frame_threshold: int = config.EYE_CLOSED_THRESHOLD,
    use_time_threshold: bool = False,
    time_threshold_sec: float = config.EYE_CLOSED_SECONDS_THRESHOLD,
    enable_alarm: bool = True,
) -> int:
    """Launch desktop OpenCV window for webcam index or video file path."""
    models = load_models()
    if not models.lightweight_ready:
        print("Error: Required models could not be loaded:")
        for k, msg in models.errors.items():
            print(f"  - {k}: {msg}")
        return 1

    is_camera = isinstance(source, int) or (isinstance(source, str) and source.isdigit())
    cap_source: Union[int, str] = int(source) if isinstance(source, str) and source.isdigit() else source

    if not is_camera and not Path(str(cap_source)).is_file():
        print(f"Error: Video file not found: {cap_source}")
        return 1

    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        print(
            f"Error: Unable to open {'webcam index ' + str(cap_source) if is_camera else str(cap_source)}. "
            "Verify camera permissions, connection, or file path."
        )
        return 1

    if is_camera:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    pipeline = DriverMonitoringPipeline(
        models=models,
        detection_mode=detection_mode,
        performance_mode=performance_mode,
        frame_threshold=frame_threshold,
        use_time_threshold=use_time_threshold,
        time_threshold_sec=time_threshold_sec,
    )
    alarm = AlarmPlayer(enabled=enable_alarm)
    session_mgr = SessionManager()
    session_id = session_mgr.new_session_id()
    source_label = f"Webcam ({cap_source})" if is_camera else f"Desktop Video: {Path(str(cap_source)).name}"

    window_name = "DriverGuard AI - Desktop Monitor (Q: Quit | R: Reset | A: Alarm)"
    print(f"Started {source_label} | Mode: {pipeline.detection_mode} | Profile: {performance_mode}")
    print("Controls: [Q] Quit, [R] Reset counters, [A] Toggle audio alarm")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or not is_valid_frame(frame):
                if is_camera:
                    print("Warning: Lost webcam frame feed. Stopping session.")
                break

            res = pipeline.process_frame(frame, draw_overlay=True)
            if res.snapshot.trigger_alarm:
                alarm.play_async()

            cv2.imshow(window_name, res.annotated_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("r"), ord("R")):
                pipeline.reset()
                print("Session counters reset.")
            elif key in (ord("a"), ord("A")):
                alarm.enabled = not alarm.enabled
                print(f"Audio alarm {'enabled' if alarm.enabled else 'disabled'}.")
    finally:
        alarm.stop()
        cap.release()
        cv2.destroyAllWindows()
        if pipeline.detector.alert_count > 0 or pipeline.detector.max_score_seen > 0:
            session_mgr.log_event(
                session_id=session_id,
                detection_source=source_label,
                eye_closure_duration_sec=pipeline.detector.max_closure_duration_sec,
                max_drowsiness_score=pipeline.detector.max_score_seen,
                alert_count=pipeline.detector.alert_count,
                detection_mode=pipeline.detection_mode,
            )

    return 0
