"""
Process-level model loader and registry for DriverGuard AI.

Loads YOLOv8n-Pose, the trained Eye-State CNN (`eye_state_cnn_model_finetuned.keras`),
and optional LSTM weights (`drowsiness_lstm_model.keras`) once per process so
video/webcam loops never reload models per frame.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import config
from src.cnn_model import build_cnn_feature_extractor
from src.utils import get_compute_device


@dataclass
class LoadedModels:
    yolo_model: Optional[Any] = None
    cnn_model: Optional[Any] = None
    cnn_feature_extractor: Optional[Any] = None
    lstm_model: Optional[Any] = None
    cnn_available: bool = False
    yolo_available: bool = False
    lstm_available: bool = False
    device_info: Dict[str, Any] = field(default_factory=dict)
    errors: Dict[str, str] = field(default_factory=dict)

    @property
    def lightweight_ready(self) -> bool:
        return self.yolo_available and self.cnn_available

    @property
    def hybrid_ready(self) -> bool:
        return self.lightweight_ready and self.lstm_available and self.cnn_feature_extractor is not None


_MODEL_LOCK = threading.Lock()
_CACHED_MODELS: Optional[LoadedModels] = None


def _resolve_cnn_model_path() -> Optional[Path]:
    """Locate the trained CNN weights in models/ or project root."""
    candidates = [
        config.CNN_MODEL_PATH,
        config.BASE_DIR / config.CNN_MODEL_PATH.name,
        config.NOTEBOOKS_DIR / config.CNN_MODEL_PATH.name,
    ]
    for path in candidates:
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None


def _resolve_yolo_model_path() -> Path:
    """Return local yolov8n-pose.pt path if present, else fallback to models/ path for Ultralytics."""
    root_candidate = config.BASE_DIR / config.YOLO_MODEL_PATH.name
    if config.YOLO_MODEL_PATH.is_file():
        return config.YOLO_MODEL_PATH
    if root_candidate.is_file():
        return root_candidate
    return config.YOLO_MODEL_PATH


def get_model_status() -> Dict[str, Any]:
    """Inspect model files on disk without loading heavy ML frameworks."""
    cnn_path = _resolve_cnn_model_path()
    yolo_local = config.YOLO_MODEL_PATH.is_file() or (config.BASE_DIR / config.YOLO_MODEL_PATH.name).is_file()
    lstm_local = config.LSTM_MODEL_PATH.is_file() and config.LSTM_MODEL_PATH.stat().st_size > 0
    return {
        "cnn_found": cnn_path is not None,
        "cnn_path": str(cnn_path) if cnn_path else str(config.CNN_MODEL_PATH),
        "yolo_found_locally": yolo_local,
        "yolo_path": str(_resolve_yolo_model_path()),
        "lstm_found": lstm_local,
        "lstm_path": str(config.LSTM_MODEL_PATH),
    }


def load_models(force_reload: bool = False, allow_yolo_download: bool = True) -> LoadedModels:
    """Load and cache YOLO, CNN, and optional LSTM models once per process."""
    global _CACHED_MODELS
    with _MODEL_LOCK:
        if _CACHED_MODELS is not None and not force_reload:
            return _CACHED_MODELS

        bundle = LoadedModels(device_info=get_compute_device())

        # 1. Load YOLOv8n-Pose
        yolo_path = _resolve_yolo_model_path()
        if not yolo_path.is_file() and not allow_yolo_download:
            bundle.errors["yolo"] = (
                f"YOLO weights not found locally at {yolo_path}. "
                "Run 'python scripts/download_models.py' to fetch yolov8n-pose.pt."
            )
        else:
            try:
                from ultralytics import YOLO

                yolo_path.parent.mkdir(parents=True, exist_ok=True)
                bundle.yolo_model = YOLO(str(yolo_path))
                bundle.yolo_available = True
            except Exception as exc:
                bundle.errors["yolo"] = f"Failed to load YOLOv8n-Pose ({yolo_path}): {exc}"

        # 2. Load Trained Eye-State CNN
        cnn_path = _resolve_cnn_model_path()
        if cnn_path is None:
            bundle.errors["cnn"] = (
                f"Trained CNN model not found at {config.CNN_MODEL_PATH}. "
                "A Kaggle .ipynb notebook does not store model weights automatically. "
                "Export 'eye_state_cnn_model_finetuned.keras' from Kaggle into models/, "
                "or run 'python scripts/train_cnn.py' after extracting MRL Eye Dataset."
            )
        else:
            try:
                from keras.models import load_model

                bundle.cnn_model = load_model(str(cnn_path), compile=False)
                bundle.cnn_available = True
                try:
                    bundle.cnn_feature_extractor = build_cnn_feature_extractor(bundle.cnn_model)
                except Exception as feat_exc:
                    bundle.errors["cnn_feature_extractor"] = str(feat_exc)
            except Exception as exc:
                bundle.errors["cnn"] = f"Failed to load CNN model ({cnn_path}): {exc}"

        # 3. Load Optional LSTM Model (only if valid weights exist)
        if config.LSTM_MODEL_PATH.is_file() and config.LSTM_MODEL_PATH.stat().st_size > 0:
            try:
                from keras.models import load_model

                bundle.lstm_model = load_model(str(config.LSTM_MODEL_PATH), compile=False)
                bundle.lstm_available = True
            except Exception as exc:
                bundle.errors["lstm"] = f"Failed to load optional LSTM model: {exc}"
        else:
            bundle.errors["lstm"] = (
                "Optional LSTM weights not present (models/drowsiness_lstm_model.keras). "
                "Hybrid mode is unavailable; Lightweight mode (YOLOv8 + CNN) is active."
            )

        _CACHED_MODELS = bundle
        return bundle


def clear_model_cache() -> None:
    """Clear cached models (useful in unit tests)."""
    global _CACHED_MODELS
    with _MODEL_LOCK:
        _CACHED_MODELS = None
