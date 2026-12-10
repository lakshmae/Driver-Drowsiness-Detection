"""
Optional CNN training script preserving the original Kaggle architecture (`d-project.ipynb`)
while fixing notebook bugs (consistent 64x64 IMG_SIZE and optional class_weight usage).

Usage:
  python scripts/train_cnn.py --confirm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.cnn_model import build_eye_state_cnn


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the DriverGuard AI Eye-State CNN on MRL Eye Dataset.")
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Explicitly confirm starting full CNN training.",
    )
    parser.add_argument("--epochs", type=int, default=config.EPOCHS, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Batch size.")
    parser.add_argument(
        "--use-class-weights",
        action="store_true",
        help="Apply balanced class weights during model.fit() (fixes unused weights in notebook Cell 9).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.CNN_MODEL_PATH,
        help="Output .keras model path.",
    )
    args = parser.parse_args()

    mrl_root = config.MRL_DIR / "data"
    if not (mrl_root / "train").exists():
        mrl_root = config.MRL_DIR

    train_dir = mrl_root / "train"
    val_dir = mrl_root / "val"
    if not train_dir.exists() or not val_dir.exists():
        print(
            f"Error: MRL train/val directories not found under {config.MRL_DIR}.\n"
            "Place archive (7).zip in the project root and run 'python scripts/extract_datasets.py' first."
        )
        return 1

    if not args.confirm:
        print(
            "Training was NOT started because --confirm was not passed.\n"
            "If you already have 'eye_state_cnn_model_finetuned.keras' exported from Kaggle,\n"
            f"place it at {config.CNN_MODEL_PATH} instead of retraining.\n"
            "Otherwise, re-run with '--confirm' to train on MRL Eye Dataset."
        )
        return 0

    from sklearn.utils.class_weight import compute_class_weight
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_datagen = ImageDataGenerator(**config.AUGMENTATION_CONFIG)
    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    mrl_train = train_datagen.flow_from_directory(
        str(train_dir),
        target_size=config.IMG_SIZE,
        batch_size=args.batch_size,
        class_mode="binary",
        color_mode="grayscale",
    )
    mrl_val = val_datagen.flow_from_directory(
        str(val_dir),
        target_size=config.IMG_SIZE,
        batch_size=args.batch_size,
        class_mode="binary",
        color_mode="grayscale",
    )

    print("Verified class_indices from MRL training generator:", mrl_train.class_indices)

    class_weights = None
    if args.use_class_weights:
        weights = compute_class_weight(
            class_weight="balanced",
            classes=np.unique(mrl_train.classes),
            y=mrl_train.classes,
        )
        class_weights = dict(enumerate(weights))
        print("Using balanced class weights:", class_weights)

    model = build_eye_state_cnn(learning_rate=config.LEARNING_RATE)
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=config.EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
    )

    model.fit(
        mrl_train,
        epochs=args.epochs,
        validation_data=mrl_val,
        callbacks=[early_stop],
        class_weight=class_weights,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.output))
    print(f"Saved trained CNN model to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
