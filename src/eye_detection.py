"""
YOLOv8n-Pose driver and eye-keypoint detection.

Fixes original notebook issues:
  1. Validates keypoint confidence values (`>= conf_threshold`) instead of
     blindly using `(0, 0)` keypoints.
  2. Selects ONE primary driver consistently when multiple people appear in
     frame (largest/most-centered bounding box with smooth tracking), preventing
     background passengers from corrupting the driver's closed-eye counter.
  3. Exposes explicit status when no face/driver is detected or eye visibility
     is unreliable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import cv2
import numpy as np

import config
from src.preprocessing import compute_adaptive_eye_half_size, extract_eye_crop


@dataclass
class EyeDetectionResult:
    driver_detected: bool
    eyes_valid: bool
    driver_bbox: Optional[Tuple[int, int, int, int]] = None
    driver_conf: float = 0.0
    left_eye_xy: Optional[Tuple[float, float]] = None
    right_eye_xy: Optional[Tuple[float, float]] = None
    left_eye_conf: float = 0.0
    right_eye_conf: float = 0.0
    left_eye_box: Optional[Tuple[int, int, int, int]] = None
    right_eye_box: Optional[Tuple[int, int, int, int]] = None
    left_eye_crop: Optional[np.ndarray] = None
    right_eye_crop: Optional[np.ndarray] = None
    num_people_detected: int = 0
    reason: str = ""


class PrimaryDriverTracker:
    """Tracks a single primary driver across frames when multiple people are present."""

    def __init__(self) -> None:
        self._last_center: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self._last_center = None

    def select_driver_index(
        self,
        boxes_xyxy: np.ndarray,
        boxes_conf: Optional[np.ndarray],
        frame_shape: Tuple[int, int],
    ) -> int:
        if len(boxes_xyxy) == 1:
            x1, y1, x2, y2 = boxes_xyxy[0]
            self._last_center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            return 0

        h, w = frame_shape
        frame_diag = float(np.hypot(w, h)) or 1.0
        best_idx = 0
        best_score = -1e9

        for idx, box in enumerate(boxes_xyxy):
            x1, y1, x2, y2 = box
            area = max(1.0, (x2 - x1) * (y2 - y1))
            area_norm = area / float(max(1, w * h))
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            conf = float(boxes_conf[idx]) if boxes_conf is not None and idx < len(boxes_conf) else 0.5

            # Prefer large foreground subject + high confidence + proximity to previous driver
            score = (area_norm * 3.0) + (conf * 0.5)
            if self._last_center is not None:
                dist = float(np.hypot(cx - self._last_center[0], cy - self._last_center[1]))
                score -= (dist / frame_diag) * 2.0
            else:
                # Slightly prefer center-frame subject initially
                dist_center = float(np.hypot(cx - w / 2.0, cy - h / 2.0))
                score -= (dist_center / frame_diag) * 0.5

            if score > best_score:
                best_score = score
                best_idx = idx

        bx1, by1, bx2, by2 = boxes_xyxy[best_idx]
        self._last_center = ((bx1 + bx2) / 2.0, (by1 + by2) / 2.0)
        return best_idx


class YoloEyeDetector:
    """Wrapper around YOLOv8n-Pose for reliable driver and eye-region detection."""

    def __init__(
        self,
        yolo_model: Any,
        keypoint_conf_threshold: float = config.KEYPOINT_CONFIDENCE_THRESHOLD,
        eye_half_size: int = config.EYE_SIZE,
        adaptive_eye_crop: bool = False,
        yolo_imgsz: int = 480,
    ) -> None:
        self.yolo_model = yolo_model
        self.keypoint_conf_threshold = keypoint_conf_threshold
        self.eye_half_size = eye_half_size
        self.adaptive_eye_crop = adaptive_eye_crop
        self.yolo_imgsz = yolo_imgsz
        self.tracker = PrimaryDriverTracker()

    def reset(self) -> None:
        self.tracker.reset()

    def detect(self, frame_bgr: np.ndarray, gray_frame: Optional[np.ndarray] = None) -> EyeDetectionResult:
        if self.yolo_model is None:
            return EyeDetectionResult(
                driver_detected=False,
                eyes_valid=False,
                reason="YOLO model is not loaded.",
            )

        if gray_frame is None:
            gray_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        results = self.yolo_model.predict(
            frame_bgr,
            imgsz=self.yolo_imgsz,
            verbose=False,
        )
        if not results:
            self.tracker.reset()
            return EyeDetectionResult(driver_detected=False, eyes_valid=False, reason="No YOLO results.")

        r = results[0]
        if r.keypoints is None or len(r.keypoints) == 0 or r.boxes is None or len(r.boxes) == 0:
            self.tracker.reset()
            return EyeDetectionResult(
                driver_detected=False,
                eyes_valid=False,
                reason="No person detected in frame.",
            )

        boxes_xyxy = r.boxes.xyxy.cpu().numpy()
        boxes_conf = r.boxes.conf.cpu().numpy() if r.boxes.conf is not None else None
        kps_xy = r.keypoints.xy.cpu().numpy()
        kps_conf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None

        num_people = len(boxes_xyxy)
        driver_idx = self.tracker.select_driver_index(boxes_xyxy, boxes_conf, frame_bgr.shape[:2])

        bx1, by1, bx2, by2 = [int(v) for v in boxes_xyxy[driver_idx]]
        driver_conf = float(boxes_conf[driver_idx]) if boxes_conf is not None else 1.0
        driver_bbox = (bx1, by1, bx2, by2)

        person_kps = kps_xy[driver_idx]
        if len(person_kps) <= max(config.YOLO_LEFT_EYE_IDX, config.YOLO_RIGHT_EYE_IDX):
            return EyeDetectionResult(
                driver_detected=True,
                eyes_valid=False,
                driver_bbox=driver_bbox,
                driver_conf=driver_conf,
                num_people_detected=num_people,
                reason="Insufficient pose keypoints.",
            )

        lx, ly = float(person_kps[config.YOLO_LEFT_EYE_IDX][0]), float(person_kps[config.YOLO_LEFT_EYE_IDX][1])
        rx, ry = float(person_kps[config.YOLO_RIGHT_EYE_IDX][0]), float(person_kps[config.YOLO_RIGHT_EYE_IDX][1])

        if kps_conf is not None:
            l_conf = float(kps_conf[driver_idx][config.YOLO_LEFT_EYE_IDX])
            r_conf = float(kps_conf[driver_idx][config.YOLO_RIGHT_EYE_IDX])
        else:
            l_conf = 1.0 if (lx > 0 and ly > 0) else 0.0
            r_conf = 1.0 if (rx > 0 and ry > 0) else 0.0

        if l_conf < self.keypoint_conf_threshold or r_conf < self.keypoint_conf_threshold:
            return EyeDetectionResult(
                driver_detected=True,
                eyes_valid=False,
                driver_bbox=driver_bbox,
                driver_conf=driver_conf,
                left_eye_xy=(lx, ly),
                right_eye_xy=(rx, ry),
                left_eye_conf=l_conf,
                right_eye_conf=r_conf,
                num_people_detected=num_people,
                reason=(
                    f"Low eye keypoint confidence (L={l_conf:.2f}, R={r_conf:.2f} "
                    f"< {self.keypoint_conf_threshold:.2f})."
                ),
            )

        half_size = compute_adaptive_eye_half_size(
            (lx, ly),
            (rx, ry),
            baseline_half_size=self.eye_half_size,
            adaptive=self.adaptive_eye_crop,
        )

        left_crop, left_box = extract_eye_crop(gray_frame, (lx, ly), half_size=half_size)
        right_crop, right_box = extract_eye_crop(gray_frame, (rx, ry), half_size=half_size)

        if left_crop is None or right_crop is None:
            return EyeDetectionResult(
                driver_detected=True,
                eyes_valid=False,
                driver_bbox=driver_bbox,
                driver_conf=driver_conf,
                left_eye_xy=(lx, ly),
                right_eye_xy=(rx, ry),
                left_eye_conf=l_conf,
                right_eye_conf=r_conf,
                num_people_detected=num_people,
                reason="Eye crop fell outside valid frame bounds.",
            )

        return EyeDetectionResult(
            driver_detected=True,
            eyes_valid=True,
            driver_bbox=driver_bbox,
            driver_conf=driver_conf,
            left_eye_xy=(lx, ly),
            right_eye_xy=(rx, ry),
            left_eye_conf=l_conf,
            right_eye_conf=r_conf,
            left_eye_box=left_box,
            right_eye_box=right_box,
            left_eye_crop=left_crop,
            right_eye_crop=right_crop,
            num_people_detected=num_people,
            reason="OK",
        )
