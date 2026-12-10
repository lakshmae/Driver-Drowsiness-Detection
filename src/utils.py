"""Shared utilities for DriverGuard AI."""

from __future__ import annotations

import re
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import cv2
import numpy as np


_FRAME_NUM_PATTERN = re.compile(r"_f(\d+)", re.IGNORECASE)
_ANY_NUM_PATTERN = re.compile(r"(\d+)")


def natural_frame_sort_key(filename: str) -> Tuple[str, int, str]:
    """
    Sort DMS sequence frames by sequence prefix and numeric frame index.

    Example: 'driver_full_sleep2_f5.jpg' < 'driver_full_sleep2_f10.jpg'
    rather than alphabetical ordering where 'f10' comes before 'f5'.
    """
    stem = Path(filename).stem
    match = _FRAME_NUM_PATTERN.search(stem)
    if match:
        prefix = stem[: match.start()].lower()
        return (prefix, int(match.group(1)), filename.lower())

    nums = _ANY_NUM_PATTERN.findall(stem)
    if nums:
        return (stem.lower(), int(nums[-1]), filename.lower())

    return (stem.lower(), 0, filename.lower())


def group_dms_frames_by_video(image_paths: List[Path]) -> Dict[str, List[Path]]:
    """
    Group Simuletic DMS images by their source video sequence so unrelated
    sequences are never merged into a single temporal stream.
    """
    groups: Dict[str, List[Path]] = {}
    for path in image_paths:
        stem = path.stem
        match = _FRAME_NUM_PATTERN.search(stem)
        seq_name = stem[: match.start()] if match else stem
        groups.setdefault(seq_name, []).append(path)

    for seq_name in groups:
        groups[seq_name].sort(key=lambda p: natural_frame_sort_key(p.name))
    return dict(sorted(groups.items()))


def get_compute_device() -> Dict[str, object]:
    """Detect available CPU/GPU compute backends without failing if optional libs are absent."""
    info: Dict[str, object] = {
        "torch_cuda_available": False,
        "torch_device": "cpu",
        "tf_gpus": [],
        "recommended_device": "cpu",
    }
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        info["torch_cuda_available"] = cuda_ok
        info["torch_device"] = "cuda:0" if cuda_ok else "cpu"
        if cuda_ok:
            info["torch_device_name"] = torch.cuda.get_device_name(0)
            info["recommended_device"] = "cuda:0"
    except Exception:
        pass

    try:
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        info["tf_gpus"] = [g.name for g in gpus]
        if gpus:
            info["recommended_device"] = "gpu"
    except Exception:
        pass

    return info


class FPSTracker:
    """Rolling-window FPS measurement based on actual frame timestamps."""

    def __init__(self, window_size: int = 30) -> None:
        self._timestamps: Deque[float] = deque(maxlen=max(2, window_size))

    def tick(self) -> float:
        now = time.perf_counter()
        self._timestamps.append(now)
        return self.fps

    @property
    def fps(self) -> float:
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    def reset(self) -> None:
        self._timestamps.clear()


def is_valid_frame(frame: object) -> bool:
    """Check whether a decoded image/frame is a non-empty 2D/3D numpy array."""
    if not isinstance(frame, np.ndarray):
        return False
    if frame.size == 0 or frame.ndim not in (2, 3):
        return False
    return frame.shape[0] > 0 and frame.shape[1] > 0


def resize_frame_for_display(frame: np.ndarray, max_width: int = 960) -> np.ndarray:
    """Proportionally resize a frame if wider than max_width."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / float(w)
    new_h = max(1, int(h * scale))
    return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
