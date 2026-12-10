"""
End-to-end frame inference pipeline combining YOLOv8n-Pose, eye preprocessing,
batched CNN prediction, optional Hybrid LSTM scoring, temporal drowsiness state,
and HUD overlay rendering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import cv2
import numpy as np

import config
from src.drowsiness_detector import DrowsinessDetector, DrowsinessSnapshot
from src.eye_detection import EyeDetectionResult, YoloEyeDetector
from src.lstm_model import TemporalFeatureBuffer
from src.model_loader import LoadedModels
from src.preprocessing import prepare_eye_batch
from src.utils import FPSTracker


@dataclass
class FrameInferenceResult:
    annotated_frame: np.ndarray
    detection: EyeDetectionResult
    snapshot: DrowsinessSnapshot
    fps: float
    skipped: bool = False


STATUS_COLORS_BGR: Dict[str, tuple[int, int, int]] = {
    config.STATE_AWAKE: (34, 197, 94),       # Green
    config.STATE_EYES_CLOSED: (0, 215, 255), # Yellow/Amber
    config.STATE_DROWSY: (50, 50, 245),      # Red
    config.STATE_NO_FACE: (160, 160, 160),   # Neutral gray
    config.STATE_UNCERTAIN: (0, 165, 255),   # Orange-amber
    config.STATE_INITIALIZING: (235, 130, 50),
}


class DriverMonitoringPipeline:
    """Reusable inference pipeline for live webcam, video files, and DMS sequences."""

    def __init__(
        self,
        models: LoadedModels,
        detection_mode: str = config.DEFAULT_DETECTION_MODE,
        performance_mode: str = "Balanced",
        frame_threshold: int = config.EYE_CLOSED_THRESHOLD,
        use_time_threshold: bool = False,
        time_threshold_sec: float = config.EYE_CLOSED_SECONDS_THRESHOLD,
        cnn_threshold: float = config.CNN_THRESHOLD,
        alarm_cooldown_sec: float = config.ALARM_COOLDOWN_SECONDS,
        keypoint_conf_threshold: float = config.KEYPOINT_CONFIDENCE_THRESHOLD,
        eye_half_size: int = config.EYE_SIZE,
    ) -> None:
        self.models = models
        self.perf_profile = config.PERFORMANCE_MODES.get(
            performance_mode, config.PERFORMANCE_MODES["Balanced"]
        )
        self.performance_mode = performance_mode
        self.frame_skip = int(self.perf_profile.get("frame_skip", 0))
        self._frame_index = 0
        self._last_result: Optional[FrameInferenceResult] = None

        self.use_hybrid_lstm = (
            detection_mode == config.DETECTION_MODES[1] and models.hybrid_ready
        )
        self.detection_mode = (
            config.DETECTION_MODES[1] if self.use_hybrid_lstm else config.DETECTION_MODES[0]
        )

        self.eye_detector = YoloEyeDetector(
            yolo_model=models.yolo_model,
            keypoint_conf_threshold=keypoint_conf_threshold,
            eye_half_size=eye_half_size,
            adaptive_eye_crop=bool(self.perf_profile.get("adaptive_eye_crop", True)),
            yolo_imgsz=int(self.perf_profile.get("yolo_imgsz", 480)),
        )
        self.detector = DrowsinessDetector(
            frame_threshold=frame_threshold,
            use_time_threshold=use_time_threshold,
            time_threshold_sec=time_threshold_sec,
            cnn_threshold=cnn_threshold,
            alarm_cooldown_sec=alarm_cooldown_sec,
        )
        self.feature_buffer = TemporalFeatureBuffer(sequence_length=config.SEQUENCE_LENGTH)
        self.fps_tracker = FPSTracker(window_size=30)

    def reset(self) -> None:
        self.eye_detector.reset()
        self.detector.reset()
        self.feature_buffer.clear()
        self.fps_tracker.reset()
        self._frame_index = 0
        self._last_result = None

    def update_settings(
        self,
        frame_threshold: Optional[int] = None,
        use_time_threshold: Optional[bool] = None,
        time_threshold_sec: Optional[float] = None,
        alarm_cooldown_sec: Optional[float] = None,
        performance_mode: Optional[str] = None,
    ) -> None:
        if frame_threshold is not None:
            self.detector.frame_threshold = max(1, int(frame_threshold))
        if use_time_threshold is not None:
            self.detector.use_time_threshold = bool(use_time_threshold)
        if time_threshold_sec is not None:
            self.detector.time_threshold_sec = max(0.2, float(time_threshold_sec))
        if alarm_cooldown_sec is not None:
            self.detector.alarm_cooldown_sec = max(0.7, float(alarm_cooldown_sec))
        if performance_mode is not None and performance_mode in config.PERFORMANCE_MODES:
            self.performance_mode = performance_mode
            self.perf_profile = config.PERFORMANCE_MODES[performance_mode]
            self.frame_skip = int(self.perf_profile.get("frame_skip", 0))
            self.eye_detector.yolo_imgsz = int(self.perf_profile.get("yolo_imgsz", 480))
            self.eye_detector.adaptive_eye_crop = bool(
                self.perf_profile.get("adaptive_eye_crop", True)
            )

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: Optional[float] = None,
        draw_overlay: bool = True,
    ) -> FrameInferenceResult:
        self._frame_index += 1
        fps = self.fps_tracker.tick()

        if not self.models.lightweight_ready:
            snap = DrowsinessSnapshot(
                status=config.STATE_INITIALIZING,
                left_eye_state="Unavailable",
                right_eye_state="Unavailable",
                left_closed_prob=None,
                right_closed_prob=None,
                closed_eye_counter=0,
                closure_duration_sec=0.0,
                drowsiness_score=0,
                trigger_alarm=False,
                new_drowsiness_event=False,
                alert_count=0,
                max_score_seen=0,
                max_closure_duration_sec=0.0,
                reason="Required models (YOLOv8 + CNN) are not loaded.",
            )
            det = EyeDetectionResult(driver_detected=False, eyes_valid=False, reason=snap.reason)
            annotated = frame_bgr.copy()
            if draw_overlay:
                self._draw_overlays(annotated, det, snap, fps)
            return FrameInferenceResult(annotated, det, snap, fps)

        # Optional frame skipping in Fast mode (reuses previous detection state on skipped frames)
        if (
            self.frame_skip > 0
            and self._last_result is not None
            and (self._frame_index % (self.frame_skip + 1)) != 1
        ):
            annotated = frame_bgr.copy()
            prev_det = self._last_result.detection
            prev_snap = self._last_result.snapshot
            # Never re-fire alarm on a skipped display frame
            skipped_snap = DrowsinessSnapshot(
                status=prev_snap.status,
                left_eye_state=prev_snap.left_eye_state,
                right_eye_state=prev_snap.right_eye_state,
                left_closed_prob=prev_snap.left_closed_prob,
                right_closed_prob=prev_snap.right_closed_prob,
                closed_eye_counter=prev_snap.closed_eye_counter,
                closure_duration_sec=prev_snap.closure_duration_sec,
                drowsiness_score=prev_snap.drowsiness_score,
                trigger_alarm=False,
                new_drowsiness_event=False,
                alert_count=prev_snap.alert_count,
                max_score_seen=prev_snap.max_score_seen,
                max_closure_duration_sec=prev_snap.max_closure_duration_sec,
                lstm_drowsy_prob=prev_snap.lstm_drowsy_prob,
                reason=prev_snap.reason,
            )
            if draw_overlay:
                self._draw_overlays(annotated, prev_det, skipped_snap, fps)
            return FrameInferenceResult(annotated, prev_det, skipped_snap, fps, skipped=True)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        det = self.eye_detector.detect(frame_bgr, gray_frame=gray)

        if not det.driver_detected:
            self.feature_buffer.clear()
            snap = self.detector.update_no_face(reason=det.reason)
        elif not det.eyes_valid or det.left_eye_crop is None or det.right_eye_crop is None:
            snap = self.detector.update_uncertain(reason=det.reason)
        else:
            batch = prepare_eye_batch(det.left_eye_crop, det.right_eye_crop)
            preds = self.models.cnn_model.predict(batch, verbose=0).reshape(-1)
            left_prob = float(preds[0])
            right_prob = float(preds[1])

            lstm_prob: Optional[float] = None
            if self.use_hybrid_lstm and self.models.cnn_feature_extractor is not None:
                feats = self.models.cnn_feature_extractor.predict(batch, verbose=0)
                avg_feat = np.mean(feats, axis=0)
                self.feature_buffer.append(avg_feat)
                seq_batch = self.feature_buffer.to_batch()
                if seq_batch is not None and self.models.lstm_model is not None:
                    lstm_prob = float(self.models.lstm_model.predict(seq_batch, verbose=0).reshape(-1)[0])

            snap = self.detector.update(
                left_closed_prob=left_prob,
                right_closed_prob=right_prob,
                timestamp=timestamp,
                lstm_drowsy_prob=lstm_prob,
            )

        annotated = frame_bgr.copy()
        if draw_overlay:
            self._draw_overlays(annotated, det, snap, fps)

        result = FrameInferenceResult(annotated, det, snap, fps, skipped=False)
        self._last_result = result
        return result

    def _draw_overlays(
        self,
        frame: np.ndarray,
        det: EyeDetectionResult,
        snap: DrowsinessSnapshot,
        fps: float,
    ) -> None:
        h, w = frame.shape[:2]
        color = STATUS_COLORS_BGR.get(snap.status, (200, 200, 200))

        # Top HUD banner
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 54), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        cv2.putText(
            frame,
            f"STATUS: {snap.status}",
            (14, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            color,
            2,
            cv2.LINE_AA,
        )

        hud_right = f"Score: {snap.drowsiness_score}% | FPS: {fps:.1f}"
        (tw, _), _ = cv2.getTextSize(hud_right, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        cv2.putText(
            frame,
            hud_right,
            (max(14, w - tw - 14), 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (248, 250, 252),
            2,
            cv2.LINE_AA,
        )

        if det.driver_bbox is not None:
            bx1, by1, bx2, by2 = det.driver_bbox
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 2)

        if det.left_eye_box is not None:
            lx1, ly1, lx2, ly2 = det.left_eye_box
            l_col = (50, 50, 245) if snap.left_eye_state == "Closed" else (34, 197, 94)
            cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), l_col, 2)

        if det.right_eye_box is not None:
            rx1, ry1, rx2, ry2 = det.right_eye_box
            r_col = (50, 50, 245) if snap.right_eye_state == "Closed" else (34, 197, 94)
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), r_col, 2)

        if det.left_eye_xy is not None and det.left_eye_conf >= self.eye_detector.keypoint_conf_threshold:
            cv2.circle(frame, (int(det.left_eye_xy[0]), int(det.left_eye_xy[1])), 3, (255, 160, 0), -1)
        if det.right_eye_xy is not None and det.right_eye_conf >= self.eye_detector.keypoint_conf_threshold:
            cv2.circle(frame, (int(det.right_eye_xy[0]), int(det.right_eye_xy[1])), 3, (255, 160, 0), -1)

        if snap.status == config.STATE_DROWSY:
            cv2.rectangle(frame, (0, 54), (w - 1, h - 1), (50, 50, 245), 4)


def predict_single_image(
    models: LoadedModels,
    image_bgr: np.ndarray,
    cnn_threshold: float = config.CNN_THRESHOLD,
    keypoint_conf_threshold: float = config.KEYPOINT_CONFIDENCE_THRESHOLD,
    eye_half_size: int = config.EYE_SIZE,
    adaptive_eye_crop: bool = True,
) -> Dict[str, Any]:
    """
    Analyze a single static driver image.
    Note: A single frame can classify eye state (Open vs Closed) but cannot
    establish prolonged drowsiness over time.
    """
    if not models.lightweight_ready:
        return {"ok": False, "error": "YOLOv8 and CNN models must be loaded."}

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    eye_detector = YoloEyeDetector(
        yolo_model=models.yolo_model,
        keypoint_conf_threshold=keypoint_conf_threshold,
        eye_half_size=eye_half_size,
        adaptive_eye_crop=adaptive_eye_crop,
        yolo_imgsz=640,
    )
    det = eye_detector.detect(image_bgr, gray_frame=gray)
    annotated = image_bgr.copy()

    if not det.driver_detected:
        return {
            "ok": True,
            "driver_detected": False,
            "eyes_valid": False,
            "annotated_image": annotated,
            "reason": det.reason,
        }

    if not det.eyes_valid or det.left_eye_crop is None or det.right_eye_crop is None:
        if det.driver_bbox is not None:
            x1, y1, x2, y2 = det.driver_bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 165, 255), 2)
        return {
            "ok": True,
            "driver_detected": True,
            "eyes_valid": False,
            "annotated_image": annotated,
            "reason": det.reason,
        }

    batch = prepare_eye_batch(det.left_eye_crop, det.right_eye_crop)
    preds = models.cnn_model.predict(batch, verbose=0).reshape(-1)
    left_prob = float(preds[0])
    right_prob = float(preds[1])
    left_state = "Closed" if left_prob > cnn_threshold else "Open"
    right_state = "Closed" if right_prob > cnn_threshold else "Open"

    if det.driver_bbox is not None:
        x1, y1, x2, y2 = det.driver_bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (37, 99, 235), 2)
    if det.left_eye_box is not None:
        lx1, ly1, lx2, ly2 = det.left_eye_box
        col = (50, 50, 245) if left_state == "Closed" else (34, 197, 94)
        cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), col, 2)
    if det.right_eye_box is not None:
        rx1, ry1, rx2, ry2 = det.right_eye_box
        col = (50, 50, 245) if right_state == "Closed" else (34, 197, 94)
        cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), col, 2)

    return {
        "ok": True,
        "driver_detected": True,
        "eyes_valid": True,
        "annotated_image": annotated,
        "left_eye_crop": det.left_eye_crop,
        "right_eye_crop": det.right_eye_crop,
        "left_closed_prob": left_prob,
        "right_closed_prob": right_prob,
        "left_eye_state": left_state,
        "right_eye_state": right_state,
        "left_eye_conf": det.left_eye_conf,
        "right_eye_conf": det.right_eye_conf,
    }
