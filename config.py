"""
Centralized configuration for DriverGuard AI (Driver Drowsiness Detection System).

All paths are resolved relative to the project root using pathlib.
Baseline hyperparameters preserve the original Kaggle notebook (`d-project.ipynb`)
unless explicitly overridden by user controls in the UI or CLI.
"""

import os
from pathlib import Path
from typing import Dict, Any

# ---------------------------------------------------------------------------
# Project Root & Directory Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(BASE_DIR / ".keras_cache"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".ultralytics_cache"))

NOTEBOOKS_DIR: Path = BASE_DIR / "notebooks"
NOTEBOOK_PATH: Path = NOTEBOOKS_DIR / "d-project.ipynb"

MODELS_DIR: Path = BASE_DIR / "models"
CNN_MODEL_PATH: Path = MODELS_DIR / "eye_state_cnn_model_finetuned.keras"
YOLO_MODEL_PATH: Path = MODELS_DIR / "yolov8n-pose.pt"
LSTM_MODEL_PATH: Path = MODELS_DIR / "drowsiness_lstm_model.keras"

DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
MRL_DIR: Path = RAW_DATA_DIR / "mrl"
CEW_DIR: Path = RAW_DATA_DIR / "cew"
DMS_DIR: Path = RAW_DATA_DIR / "dms"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

REPORTS_DIR: Path = BASE_DIR / "reports"
DATASET_SUMMARY_PATH: Path = REPORTS_DIR / "dataset_summary.json"
EVALUATION_METRICS_PATH: Path = REPORTS_DIR / "evaluation_metrics.csv"

LOGS_DIR: Path = BASE_DIR / "logs"
DETECTION_HISTORY_PATH: Path = LOGS_DIR / "detection_history.csv"

ASSETS_DIR: Path = BASE_DIR / "assets"
SCREENSHOTS_DIR: Path = ASSETS_DIR / "screenshots"
GRAPHS_DIR: Path = ASSETS_DIR / "graphs"
ARCHITECTURE_DIR: Path = ASSETS_DIR / "architecture"

# ---------------------------------------------------------------------------
# Original Notebook Baseline Hyperparameters & Inference Constants
# ---------------------------------------------------------------------------
IMG_SIZE: tuple[int, int] = (64, 64)
BATCH_SIZE: int = 32

EYE_SIZE: int = 20  # Half-size (px) around YOLO eye keypoint -> 40x40 baseline crop
EYE_CLOSED_THRESHOLD: int = 20  # Consecutive closed-eye frames before alert
EYE_CLOSED_SECONDS_THRESHOLD: float = 1.5  # Optional FPS-independent time threshold

CNN_THRESHOLD: float = 0.5  # Sigmoid probability > 0.5 => Closed (class 1)
KEYPOINT_CONFIDENCE_THRESHOLD: float = 0.5  # Minimum YOLOv8-Pose keypoint confidence

# MRL flow_from_directory alphabetical class mapping verified against notebook Cell 13:
# Class 0 = Open (Awake) [8591 test samples], Class 1 = Closed (Sleepy) [8390 test samples]
CLASS_INDEX_TO_LABEL: Dict[int, str] = {
    0: "Open",
    1: "Closed",
}

# YOLOv8-Pose COCO 17-keypoint indices used in the notebook
YOLO_LEFT_EYE_IDX: int = 1
YOLO_RIGHT_EYE_IDX: int = 2
YOLO_NOSE_IDX: int = 0
YOLO_LEFT_EAR_IDX: int = 3
YOLO_RIGHT_EAR_IDX: int = 4

# ---------------------------------------------------------------------------
# Training Configuration (matching d-project.ipynb)
# ---------------------------------------------------------------------------
LEARNING_RATE: float = 1e-4
FINE_TUNE_LEARNING_RATE: float = 1e-6
EPOCHS: int = 5
EARLY_STOPPING_PATIENCE: int = 5
DROPOUT_RATE: float = 0.6

AUGMENTATION_CONFIG: Dict[str, Any] = {
    "rescale": 1.0 / 255.0,
    "rotation_range": 25,
    "zoom_range": 0.3,
    "width_shift_range": 0.2,
    "height_shift_range": 0.2,
    "brightness_range": [0.6, 1.4],
    "horizontal_flip": True,
}

# ---------------------------------------------------------------------------
# Camera & Audio Alert Configuration
# ---------------------------------------------------------------------------
CAMERA_INDEX: int = 0
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 480

ALARM_FREQUENCY: int = 440  # Hz
ALARM_DURATION: float = 0.7  # seconds
ALARM_SAMPLE_RATE: int = 44100  # Hz
ALARM_COOLDOWN_SECONDS: float = 3.0
ALARM_COOLDOWN_FRAMES: int = 20

# ---------------------------------------------------------------------------
# Optional LSTM Hybrid Configuration (if trained LSTM weights are supplied)
# ---------------------------------------------------------------------------
SEQUENCE_LENGTH: int = 20
CNN_FEATURE_DIM: int = 256
LSTM_UNITS: int = 64

DETECTION_MODES = [
    "Lightweight (YOLOv8 + CNN)",
    "Hybrid (YOLOv8 + CNN + LSTM)",
]
DEFAULT_DETECTION_MODE: str = DETECTION_MODES[0]

# ---------------------------------------------------------------------------
# CPU / Performance Optimization Profiles
# ---------------------------------------------------------------------------
PERFORMANCE_MODES: Dict[str, Dict[str, Any]] = {
    "Fast": {
        "yolo_imgsz": 320,
        "frame_skip": 1,
        "adaptive_eye_crop": False,
        "description": "Prioritizes highest FPS on CPU laptops (320px YOLO input).",
    },
    "Balanced": {
        "yolo_imgsz": 480,
        "frame_skip": 0,
        "adaptive_eye_crop": True,
        "description": "Balanced detection quality and real-time CPU speed (480px YOLO input).",
    },
    "High Accuracy": {
        "yolo_imgsz": 640,
        "frame_skip": 0,
        "adaptive_eye_crop": True,
        "description": "Full 640px YOLO resolution for maximum keypoint precision.",
    },
}

CAMERA_RESOLUTIONS: Dict[str, tuple[int, int]] = {
    "640 × 480 (Default)": (640, 480),
    "800 × 600": (800, 600),
    "1280 × 720 (HD)": (1280, 720),
    "320 × 240 (Low Bandwidth)": (320, 240),
}

# ---------------------------------------------------------------------------
# Driver States
# ---------------------------------------------------------------------------
STATE_AWAKE = "AWAKE"
STATE_EYES_CLOSED = "EYES CLOSED"
STATE_DROWSY = "DROWSINESS DETECTED"
STATE_NO_FACE = "NO FACE DETECTED"
STATE_INITIALIZING = "INITIALIZING"
STATE_UNCERTAIN = "UNCERTAIN"

# ---------------------------------------------------------------------------
# Project Metadata
# ---------------------------------------------------------------------------
APP_TITLE = "DriverGuard AI – Intelligent Driver Monitoring System"
APP_SHORT_NAME = "DriverGuard AI"
KAGGLE_NOTEBOOK_URL = "https://www.kaggle.com/code/mathisripriya/d-project"
GITHUB_REPO_URL = "https://github.com/lakshmae/Driver-Drowsiness-Detection"
GITHUB_PROFILE_URL = "https://github.com/lakshmae"
