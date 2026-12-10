"""
Model evaluation and notebook-metrics audit script for DriverGuard AI.

Distinguishes clearly between:
  1. Verified outputs recorded in notebooks/d-project.ipynb
  2. Notebook manual comparison table (unverified static numbers)
  3. Newly reproduced local evaluations (MRL test set & Simuletic DMS labeled frames)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.eye_detection import YoloEyeDetector
from src.model_loader import load_models
from src.preprocessing import prepare_eye_batch


def collect_notebook_reported_rows() -> List[Dict[str, Any]]:
    """
    Verified values directly extracted from `notebooks/d-project.ipynb` cell outputs,
    explicitly tagged by provenance so nothing is misrepresented.
    """
    return [
        {
            "evaluation_source": "Kaggle Notebook Output (d-project.ipynb Cell 11-13)",
            "dataset": "MRL Eye Test Split (16,981 images)",
            "model": "CNN (64x64 Grayscale, before CEW fine-tune)",
            "accuracy": 0.9529,
            "loss": 0.1226,
            "precision_open": 0.98,
            "recall_open": 0.92,
            "f1_open": 0.95,
            "precision_closed": 0.93,
            "recall_closed": 0.98,
            "f1_closed": 0.95,
            "notes": "Verified from executed Kaggle notebook cell output; support: Open=8591, Closed=8390.",
        },
        {
            "evaluation_source": "Kaggle Notebook Manual Table (d-project.ipynb Cell 26 - Unverified)",
            "dataset": "Unspecified in notebook",
            "model": "Traditional Image Processing",
            "accuracy": 0.78,
            "loss": None,
            "precision_open": None,
            "recall_open": None,
            "f1_open": None,
            "precision_closed": None,
            "recall_closed": None,
            "f1_closed": None,
            "notes": "Manually typed comparison table in notebook; not independently verified by test run.",
        },
        {
            "evaluation_source": "Kaggle Notebook Manual Table (d-project.ipynb Cell 26 - Unverified)",
            "dataset": "Unspecified in notebook",
            "model": "CNN (Only)",
            "accuracy": 0.85,
            "loss": None,
            "precision_open": None,
            "recall_open": None,
            "f1_open": None,
            "precision_closed": None,
            "recall_closed": None,
            "f1_closed": None,
            "notes": "Manually typed comparison table in notebook; not independently verified by test run.",
        },
        {
            "evaluation_source": "Kaggle Notebook Manual Table (d-project.ipynb Cell 26 - Unverified)",
            "dataset": "Unspecified in notebook",
            "model": "Proposed YOLO + CNN",
            "accuracy": 0.91,
            "loss": None,
            "precision_open": None,
            "recall_open": None,
            "f1_open": None,
            "precision_closed": None,
            "recall_closed": None,
            "f1_closed": None,
            "notes": "Manually typed comparison table in notebook; not independently verified by test run.",
        },
    ]


def evaluate_on_mrl_test(models) -> Dict[str, Any] | None:
    mrl_root = config.MRL_DIR / "data"
    if not (mrl_root / "test").exists():
        mrl_root = config.MRL_DIR
    test_dir = mrl_root / "test"
    if not test_dir.exists() or not models.cnn_available:
        return None

    from sklearn.metrics import classification_report
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    mrl_test = datagen.flow_from_directory(
        str(test_dir),
        target_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode="binary",
        color_mode="grayscale",
        shuffle=False,
    )
    probs = models.cnn_model.predict(mrl_test, verbose=0).ravel()
    y_pred = (probs > config.CNN_THRESHOLD).astype(int)
    y_true = mrl_test.classes
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    return {
        "evaluation_source": "Local Reproduced Evaluation",
        "dataset": f"MRL Eye Test Split ({len(y_true)} images)",
        "model": "Eye-State CNN (models/eye_state_cnn_model_finetuned.keras)",
        "accuracy": round(float(rep["accuracy"]), 4),
        "loss": None,
        "precision_open": round(float(rep["0"]["precision"]), 4),
        "recall_open": round(float(rep["0"]["recall"]), 4),
        "f1_open": round(float(rep["0"]["f1-score"]), 4),
        "precision_closed": round(float(rep["1"]["precision"]), 4),
        "recall_closed": round(float(rep["1"]["recall"]), 4),
        "f1_closed": round(float(rep["1"]["f1-score"]), 4),
        "notes": f"Verified class_indices={mrl_test.class_indices}",
    }


def evaluate_on_dms_frames(models) -> Dict[str, Any] | None:
    root = config.DMS_DIR / "Simuletic_DMS_Dataset"
    if not root.exists():
        root = config.DMS_DIR
    labels_dir = root / "labels"
    images_dir = root / "images"
    if not labels_dir.exists() or not images_dir.exists() or not models.lightweight_ready:
        return None

    from sklearn.metrics import classification_report

    detector = YoloEyeDetector(yolo_model=models.yolo_model, yolo_imgsz=640)
    y_true: List[int] = []
    y_pred: List[int] = []
    skipped_undetected = 0

    for jf in sorted(labels_dir.glob("*.json")):
        payload = json.loads(jf.read_text(encoding="utf-8"))
        for sample in payload.get("samples", []):
            eye_state_gt = str(sample.get("attributes", {}).get("eye_state", "")).strip().lower()
            if eye_state_gt not in ("open", "closed"):
                continue
            img_path = images_dir / sample["image"]
            if not img_path.is_file():
                continue
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            det = detector.detect(frame)
            if not det.eyes_valid or det.left_eye_crop is None or det.right_eye_crop is None:
                skipped_undetected += 1
                continue

            batch = prepare_eye_batch(det.left_eye_crop, det.right_eye_crop)
            probs = models.cnn_model.predict(batch, verbose=0).reshape(-1)
            pred_closed = int((float(probs[0]) > config.CNN_THRESHOLD) and (float(probs[1]) > config.CNN_THRESHOLD))
            y_true.append(1 if eye_state_gt == "closed" else 0)
            y_pred.append(pred_closed)

    if not y_true:
        return None

    rep = classification_report(y_true, y_pred, labels=[0, 1], output_dict=True, zero_division=0)
    return {
        "evaluation_source": "Local Reproduced Evaluation",
        "dataset": f"Simuletic DMS Labeled Frames (evaluated={len(y_true)}, undetected={skipped_undetected})",
        "model": "YOLOv8n-Pose + Eye-State CNN (frame-level eye state)",
        "accuracy": round(float(rep["accuracy"]), 4),
        "loss": None,
        "precision_open": round(float(rep["0"]["precision"]), 4),
        "recall_open": round(float(rep["0"]["recall"]), 4),
        "f1_open": round(float(rep["0"]["f1-score"]), 4),
        "precision_closed": round(float(rep["1"]["precision"]), 4),
        "recall_closed": round(float(rep["1"]["recall"]), 4),
        "f1_closed": round(float(rep["1"]["f1-score"]), 4),
        "notes": "Frame-level eye-state classification against DMS JSON `attributes.eye_state` (not driver-level drowsiness accuracy).",
    }


def main() -> int:
    rows = collect_notebook_reported_rows()
    models = load_models(allow_yolo_download=False)

    mrl_row = evaluate_on_mrl_test(models)
    if mrl_row:
        rows.append(mrl_row)
    else:
        print("[SKIPPED] Local MRL test evaluation (requires both CNN weights and extracted MRL test split).")

    dms_row = evaluate_on_dms_frames(models)
    if dms_row:
        rows.append(dms_row)
    else:
        print("[SKIPPED] Local DMS frame evaluation (requires both YOLOv8 + CNN weights and extracted DMS dataset).")

    df = pd.DataFrame(rows)
    config.EVALUATION_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.EVALUATION_METRICS_PATH, index=False)
    print(f"Saved evaluation metrics table to: {config.EVALUATION_METRICS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
