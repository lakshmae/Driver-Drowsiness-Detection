"""
Download or verify pretrained model weights for DriverGuard AI.

- Automatically fetches `yolov8n-pose.pt` into `models/yolov8n-pose.pt`.
- Checks for `eye_state_cnn_model_finetuned.keras` (exported from Kaggle) and
  optional `drowsiness_lstm_model.keras`. Never fabricates fake weights.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def ensure_yolo_weights() -> bool:
    if config.YOLO_MODEL_PATH.is_file() and config.YOLO_MODEL_PATH.stat().st_size > 0:
        print(f"[OK] YOLOv8n-Pose already present: {config.YOLO_MODEL_PATH}")
        return True

    root_copy = config.BASE_DIR / config.YOLO_MODEL_PATH.name
    if root_copy.is_file():
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.move(str(root_copy), str(config.YOLO_MODEL_PATH))
        print(f"[OK] Moved {root_copy.name} -> {config.YOLO_MODEL_PATH}")
        return True

    print("Downloading yolov8n-pose.pt via Ultralytics...")
    try:
        from ultralytics import YOLO

        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        YOLO(str(config.YOLO_MODEL_PATH))
        if config.YOLO_MODEL_PATH.is_file():
            print(f"[OK] Downloaded YOLOv8n-Pose to: {config.YOLO_MODEL_PATH}")
            return True
    except Exception as exc:
        print(f"[ERROR] Failed to download yolov8n-pose.pt: {exc}")
    return False


def main() -> int:
    ensure_yolo_weights()

    if config.CNN_MODEL_PATH.is_file() and config.CNN_MODEL_PATH.stat().st_size > 0:
        print(f"[OK] CNN model present: {config.CNN_MODEL_PATH}")
    else:
        print(
            f"[MISSING] Trained CNN weights not found at: {config.CNN_MODEL_PATH}\n"
            "  A Jupyter notebook (.ipynb) stores code and cell outputs, not Keras weights.\n"
            "  To export from Kaggle:\n"
            "    1. Open https://www.kaggle.com/code/mathisripriya/d-project\n"
            "    2. Open the Output tab of your executed Kaggle notebook version\n"
            "    3. Download 'eye_state_cnn_model_finetuned.keras'\n"
            f"    4. Place it at: {config.CNN_MODEL_PATH}\n"
            "  Alternatively, place MRL Eye Dataset (archive (7).zip) and run:\n"
            "    python scripts/train_cnn.py --confirm"
        )

    if config.LSTM_MODEL_PATH.is_file() and config.LSTM_MODEL_PATH.stat().st_size > 0:
        print(f"[OK] Optional LSTM model present: {config.LSTM_MODEL_PATH}")
    else:
        print(
            f"[INFO] Optional LSTM weights not found at {config.LSTM_MODEL_PATH} "
            "(Hybrid mode disabled; Lightweight YOLOv8 + CNN mode is default)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
