"""
Eye-region extraction and CNN preprocessing utilities.

Fixes original notebook issues:
  1. Prevents negative and out-of-bounds image slicing when keypoints lie near
     frame edges or return (0, 0).
  2. Rejects invalid or empty eye crops before resizing/inference.
  3. Supports optional adaptive eye crop radius scaled by inter-ocular distance
     while preserving `EYE_SIZE = 20` as the baseline.
  4. Batches left and right eye tensors into a single `(2, 64, 64, 1)` array so
     the CNN runs once per frame instead of twice.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

import config


def compute_adaptive_eye_half_size(
    left_xy: Tuple[float, float],
    right_xy: Tuple[float, float],
    baseline_half_size: int = config.EYE_SIZE,
    adaptive: bool = False,
) -> int:
    """
    Compute half-size (px) for the eye bounding square.
    When `adaptive=False`, preserves the notebook baseline `EYE_SIZE = 20`.
    When `adaptive=True`, scales proportionally to ~32% of inter-ocular distance,
    clamped to [14, 48] pixels.
    """
    if not adaptive:
        return baseline_half_size
    dx = left_xy[0] - right_xy[0]
    dy = left_xy[1] - right_xy[1]
    eye_dist = float(np.hypot(dx, dy))
    if eye_dist < 10.0:
        return baseline_half_size
    return int(np.clip(round(eye_dist * 0.32), 14, 48))


def extract_eye_crop(
    gray_frame: np.ndarray,
    center_xy: Tuple[float, float],
    half_size: int = config.EYE_SIZE,
    min_crop_dim: int = 8,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    """
    Safely crop a square eye region around (cx, cy) from a grayscale frame.

    Returns:
      (crop_array, (x1, y1, x2, y2)) or (None, None) if invalid / too small.
    """
    if gray_frame is None or gray_frame.size == 0 or gray_frame.ndim != 2:
        return None, None

    h, w = gray_frame.shape
    cx = int(round(center_xy[0]))
    cy = int(round(center_xy[1]))

    # Reject uninitialized or off-frame keypoints
    if cx <= 0 or cy <= 0 or cx >= w or cy >= h:
        return None, None

    x1 = max(0, cx - half_size)
    y1 = max(0, cy - half_size)
    x2 = min(w, cx + half_size)
    y2 = min(h, cy + half_size)

    if (x2 - x1) < min_crop_dim or (y2 - y1) < min_crop_dim:
        return None, None

    crop = gray_frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None, None

    return crop, (x1, y1, x2, y2)


def preprocess_eye_crop(
    eye_crop: np.ndarray,
    target_size: Tuple[int, int] = config.IMG_SIZE,
) -> np.ndarray:
    """
    Convert an eye crop to a normalized `(64, 64, 1)` float32 tensor matching
    the Keras `ImageDataGenerator(rescale=1./255, color_mode='grayscale')` pipeline.
    """
    if eye_crop.ndim == 3:
        eye_crop = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2GRAY)

    resized = cv2.resize(eye_crop, target_size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return np.expand_dims(normalized, axis=-1)


def prepare_eye_batch(
    left_crop: np.ndarray,
    right_crop: np.ndarray,
    target_size: Tuple[int, int] = config.IMG_SIZE,
) -> np.ndarray:
    """Stack left and right preprocessed eye crops into a `(2, 64, 64, 1)` batch."""
    left_tensor = preprocess_eye_crop(left_crop, target_size=target_size)
    right_tensor = preprocess_eye_crop(right_crop, target_size=target_size)
    return np.stack([left_tensor, right_tensor], axis=0)
