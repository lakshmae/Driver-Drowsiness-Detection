"""
Video file and DMS image-sequence processor for DriverGuard AI.

Preserves video boundaries and sorts DMS frames numerically/chronologically
rather than relying on alphabetical filename ordering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2

import config
from src.inference import DriverMonitoringPipeline
from src.model_loader import LoadedModels
from src.session_manager import SessionManager
from src.utils import is_valid_frame


@dataclass
class VideoEvent:
    frame_index: int
    timestamp_sec: float
    event_type: str
    drowsiness_score: int
    closure_duration_sec: float


@dataclass
class VideoProcessingSummary:
    source_name: str
    total_frames: int
    processed_frames: int
    source_fps: float
    measured_processing_fps: float
    duration_sec: float
    alert_count: int
    max_drowsiness_score: int
    max_closure_duration_sec: float
    events: List[VideoEvent] = field(default_factory=list)
    output_video_path: Optional[Path] = None


def _open_video_writer(output_path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Try H.264-compatible codecs first for browser playback, then mp4v fallback
    for fourcc_str in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Could not initialize VideoWriter for {output_path}")


def process_video_file(
    video_path: Path,
    output_path: Path,
    models: LoadedModels,
    detection_mode: str = config.DEFAULT_DETECTION_MODE,
    performance_mode: str = "Balanced",
    frame_threshold: int = config.EYE_CLOSED_THRESHOLD,
    use_time_threshold: bool = False,
    time_threshold_sec: float = config.EYE_CLOSED_SECONDS_THRESHOLD,
    log_session: bool = True,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> VideoProcessingSummary:
    """Process an MP4/AVI/MOV video through the inference pipeline and export annotated MP4."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not source_fps or source_fps <= 1.0 or source_fps > 120.0:
        source_fps = 24.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or config.CAMERA_WIDTH)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or config.CAMERA_HEIGHT)

    writer = _open_video_writer(output_path, source_fps, width, height)
    pipeline = DriverMonitoringPipeline(
        models=models,
        detection_mode=detection_mode,
        performance_mode=performance_mode,
        frame_threshold=frame_threshold,
        use_time_threshold=use_time_threshold,
        time_threshold_sec=time_threshold_sec,
    )

    events: List[VideoEvent] = []
    processed = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or not is_valid_frame(frame):
                break

            video_ts = processed / float(source_fps)
            res = pipeline.process_frame(frame, timestamp=video_ts, draw_overlay=True)
            writer.write(res.annotated_frame)

            if res.snapshot.new_drowsiness_event:
                events.append(
                    VideoEvent(
                        frame_index=processed,
                        timestamp_sec=round(video_ts, 2),
                        event_type=config.STATE_DROWSY,
                        drowsiness_score=res.snapshot.drowsiness_score,
                        closure_duration_sec=round(res.snapshot.closure_duration_sec, 2),
                    )
                )

            processed += 1
            if progress_callback is not None:
                progress_callback(processed, max(total_frames, processed))
    finally:
        cap.release()
        writer.release()

    duration_sec = processed / float(source_fps)
    summary = VideoProcessingSummary(
        source_name=video_path.name,
        total_frames=total_frames or processed,
        processed_frames=processed,
        source_fps=round(source_fps, 2),
        measured_processing_fps=round(pipeline.fps_tracker.fps, 2),
        duration_sec=round(duration_sec, 2),
        alert_count=pipeline.detector.alert_count,
        max_drowsiness_score=pipeline.detector.max_score_seen,
        max_closure_duration_sec=round(pipeline.detector.max_closure_duration_sec, 2),
        events=events,
        output_video_path=output_path,
    )

    if log_session:
        manager = SessionManager()
        manager.log_event(
            session_id=manager.new_session_id(),
            detection_source=f"Video: {video_path.name}",
            eye_closure_duration_sec=summary.max_closure_duration_sec,
            max_drowsiness_score=summary.max_drowsiness_score,
            alert_count=summary.alert_count,
            detection_mode=pipeline.detection_mode,
        )

    return summary
