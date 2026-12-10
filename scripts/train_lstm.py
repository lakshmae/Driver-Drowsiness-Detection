"""
Optional LSTM temporal model training script for Hybrid mode (YOLOv8 + CNN + LSTM).

Trains ONLY on chronologically ordered, boundary-preserved video sequences from
the Simuletic DMS Dataset (`data/raw/dms/Simuletic_DMS_Dataset`) using a
strict video-level train/validation split (never randomly ordered eye images).

Usage:
  python scripts/train_lstm.py --confirm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.eye_detection import YoloEyeDetector
from src.lstm_model import build_drowsiness_lstm
from src.model_loader import load_models
from src.preprocessing import prepare_eye_batch
from src.utils import natural_frame_sort_key


TRAIN_VIDEOS = {
    "driver_full_sleep.json",
    "driver_full_sleep2.json",
    "driver_full_sleep4.json",
    "driver_no_sleep.json",
}
VAL_VIDEOS = {
    "driver_full_sleep3.json",
    "driver_microsleep2.json",
}


def _extract_sequence_windows(
    labels_dir: Path,
    images_dir: Path,
    eye_detector: YoloEyeDetector,
    feature_extractor,
    seq_len: int,
    target_files: set[str],
) -> Tuple[np.ndarray, np.ndarray]:
    X_windows: List[np.ndarray] = []
    y_labels: List[int] = []

    for jf in sorted(labels_dir.glob("*.json")):
        if jf.name not in target_files:
            continue

        payload = json.loads(jf.read_text(encoding="utf-8"))
        samples = sorted(
            payload.get("samples", []),
            key=lambda s: natural_frame_sort_key(s.get("image", "")),
        )

        # Extract per-frame 256-D eye features preserving exact chronological order
        seq_feats_left: List[np.ndarray] = []
        seq_feats_right: List[np.ndarray] = []
        seq_feats_avg: List[np.ndarray] = []
        seq_states: List[int] = []
        eye_detector.reset()

        for sample in samples:
            img_path = images_dir / sample["image"]
            if not img_path.is_file():
                continue
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue

            eye_state_str = str(sample.get("attributes", {}).get("eye_state", "Open")).strip().lower()
            is_drowsy_frame = 1 if eye_state_str in ("closed", "drowsy/microsleep") else 0

            det = eye_detector.detect(frame)
            if not det.eyes_valid or det.left_eye_crop is None or det.right_eye_crop is None:
                # Forward-fill last valid feature within the same video if a frame misses
                if seq_feats_avg:
                    seq_feats_left.append(seq_feats_left[-1])
                    seq_feats_right.append(seq_feats_right[-1])
                    seq_feats_avg.append(seq_feats_avg[-1])
                    seq_states.append(is_drowsy_frame)
                continue

            batch = prepare_eye_batch(det.left_eye_crop, det.right_eye_crop)
            feats = feature_extractor.predict(batch, verbose=0)  # (2, 256)
            seq_feats_left.append(feats[0])
            seq_feats_right.append(feats[1])
            seq_feats_avg.append(np.mean(feats, axis=0))
            seq_states.append(is_drowsy_frame)

        # Build sliding temporal windows strictly within this video sequence
        if len(seq_feats_avg) < seq_len:
            continue

        for end_idx in range(seq_len - 1, len(seq_feats_avg)):
            start_idx = end_idx - seq_len + 1
            tail_states = seq_states[max(start_idx, end_idx - 4) : end_idx + 1]
            # Label=1 when sustained closure/microsleep appears at the end of the window
            window_label = 1 if (seq_states[end_idx] == 1 and sum(tail_states) >= 3) else 0

            X_windows.append(np.stack(seq_feats_avg[start_idx : end_idx + 1], axis=0))
            y_labels.append(window_label)
            # Also include left/right eye feature streams for training robustness
            if jf.name in TRAIN_VIDEOS:
                X_windows.append(np.stack(seq_feats_left[start_idx : end_idx + 1], axis=0))
                y_labels.append(window_label)
                X_windows.append(np.stack(seq_feats_right[start_idx : end_idx + 1], axis=0))
                y_labels.append(window_label)

    if not X_windows:
        return np.empty((0, seq_len, config.CNN_FEATURE_DIM), dtype=np.float32), np.empty((0,), dtype=np.int32)
    return np.asarray(X_windows, dtype=np.float32), np.asarray(y_labels, dtype=np.int32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train optional temporal LSTM on DMS video sequences.")
    parser.add_argument("--confirm", action="store_true", help="Confirm starting LSTM training.")
    parser.add_argument("--epochs", type=int, default=25, help="Training epochs.")
    parser.add_argument("--output", type=Path, default=config.LSTM_MODEL_PATH, help="Output .keras path.")
    args = parser.parse_args()

    if not args.confirm:
        print("Pass --confirm to train the optional LSTM on Simuletic DMS temporal sequences.")
        return 0

    dms_root = config.DMS_DIR / "Simuletic_DMS_Dataset"
    if not dms_root.exists():
        dms_root = config.DMS_DIR
    labels_dir = dms_root / "labels"
    images_dir = dms_root / "images"
    if not labels_dir.exists() or not images_dir.exists():
        print("Error: Simuletic DMS dataset not found. Run scripts/extract_datasets.py first.")
        return 1

    models = load_models(allow_yolo_download=False)
    if not models.lightweight_ready or models.cnn_feature_extractor is None:
        print("Error: YOLOv8n-Pose and CNN feature extractor must be loaded first.")
        return 1

    eye_detector = YoloEyeDetector(yolo_model=models.yolo_model, yolo_imgsz=640)

    print("Extracting ordered 256-D temporal sequences from DMS videos (video-level split)...")
    X_train, y_train = _extract_sequence_windows(
        labels_dir, images_dir, eye_detector, models.cnn_feature_extractor, config.SEQUENCE_LENGTH, TRAIN_VIDEOS
    )
    X_val, y_val = _extract_sequence_windows(
        labels_dir, images_dir, eye_detector, models.cnn_feature_extractor, config.SEQUENCE_LENGTH, VAL_VIDEOS
    )
    print(f"Train windows: {X_train.shape} (pos={int(y_train.sum())}, neg={int((1-y_train).sum())})")
    print(f"Val windows  : {X_val.shape} (pos={int(y_val.sum())}, neg={int((1-y_val).sum())})")

    if len(X_train) == 0 or len(X_val) == 0:
        print("Error: Insufficient temporal windows extracted.")
        return 1

    from keras.callbacks import EarlyStopping

    lstm = build_drowsiness_lstm(
        sequence_length=config.SEQUENCE_LENGTH,
        feature_dim=config.CNN_FEATURE_DIM,
        lstm_units=config.LSTM_UNITS,
        learning_rate=5e-4,
    )
    early_stop = EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)

    history = lstm.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=8,
        callbacks=[early_stop],
        verbose=2,
    )

    val_loss, val_acc = lstm.evaluate(X_val, y_val, verbose=0)
    print(f"DMS Sequence Validation Loss: {val_loss:.4f} | Validation Accuracy: {val_acc * 100:.2f}%")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    lstm.save(str(args.output))
    print(f"Saved optional LSTM model to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
