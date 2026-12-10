"""
Page 8: About Project, Methodology & Notebook Audit Documentation.
"""

from __future__ import annotations

import streamlit as st

import config
from src.ui_theme import apply_theme

st.set_page_config(page_title="About Project | DriverGuard AI", page_icon="ℹ️", layout="wide")
apply_theme()

st.title("ℹ️ About DriverGuard AI")
st.caption("Research methodology, architecture details, notebook bug fixes, and links.")

st.subheader("Research Methodology & Architecture")
st.write(
    "DriverGuard AI builds directly on the Kaggle research notebook (`d-project.ipynb`), preserving the "
    "YOLOv8n-Pose facial keypoint pipeline and the 64×64 grayscale CNN (`1,272,833` trainable parameters) "
    "trained on the MRL Eye Dataset."
)

c1, c2 = st.columns(2)
with c1:
    st.markdown("**Eye-State CNN Architecture**")
    st.code(
        "Input(64, 64, 1)\n"
        " -> Conv2D(32, 3x3, ReLU) -> MaxPool(2x2)\n"
        " -> Conv2D(64, 3x3, ReLU) -> MaxPool(2x2)\n"
        " -> Conv2D(128, 3x3, ReLU) -> MaxPool(2x2)\n"
        " -> Flatten() -> Dense(256, ReLU) -> Dropout(0.6)\n"
        " -> Dense(1, Sigmoid)  # 0=Open, 1=Closed",
        language="text",
    )
with c2:
    st.markdown("**YOLOv8n-Pose + LSTM Integration Status**")
    st.write(
        "- **YOLOv8n-Pose (`yolov8n-pose.pt`)**: Extracts COCO keypoints `1` (left eye) and `2` (right eye) with confidence gating.\n"
        "- **LSTM Status**: The uploaded Kaggle notebook (`d-project.ipynb`) implements **YOLOv8 + CNN + consecutive closed-eye counter** and does **not** include LSTM weights. "
        "DriverGuard AI keeps Lightweight mode (`YOLOv8 + CNN`) as the default and cleanly unlocks Hybrid mode (`YOLOv8 + CNN + LSTM`, seq=20, dim=256, units=64) only when valid trained weights are supplied."
    )

st.subheader("Notebook Issues Fixed in Local Application")
fixes = [
    ("IMG_SIZE overwritten to (96, 96)", "Kept `IMG_SIZE = (64, 64)` consistent across training, evaluation, and inference."),
    ("Unused class_weights", "Optional `--use-class-weights` flag in `scripts/train_cnn.py` passes computed weights to `model.fit()`."),
    ("Unchecked CEW labels & full-face resize", "Audited in `scripts/inspect_datasets.py`; prevents silent mislabeling without eye cropping."),
    ("Unvalidated (0,0) keypoints & negative slicing", "Enforced `KEYPOINT_CONFIDENCE_THRESHOLD = 0.5` and coordinate clamping in `src/preprocessing.py`."),
    ("Multiple people sharing one counter", "Added `PrimaryDriverTracker` in `src/eye_detection.py` to track one primary driver consistently."),
    ("Frozen alarm cooldown during sustained closure", "Replaced frame-else cooldown with monotonic timestamp cooldown in `src/drowsiness_detector.py`."),
    ("Temporal state persisting after driver leaves", "Added `update_no_face()` state reset after driver disappears."),
    ("Two CNN calls per frame + sleep delay", "Batched both eyes into `(2, 64, 64, 1)` and removed artificial `time.sleep()` delays."),
]
for title, desc in fixes:
    st.markdown(f"- **{title}:** {desc}")

st.subheader("Limitations & Future Enhancements")
st.write(
    "- **Prototype Disclaimer:** This software is a research and educational prototype and is **not** a certified automotive safety system.\n"
    "- **Limitations:** Extreme darkness, heavy glare on glasses, extreme head yaw, or occluded eyes degrade keypoint confidence (`UNCERTAIN` state).\n"
    "- **Future Enhancements:** Temporal LSTM training on properly split video sequences, IR camera support, yawning/head-pose fusion."
)

st.divider()
st.subheader("Links & Contributors")
st.markdown(
    f"- **Original Kaggle Notebook:** [{config.KAGGLE_NOTEBOOK_URL}]({config.KAGGLE_NOTEBOOK_URL})\n"
    f"- **GitHub Repository:** [{config.GITHUB_REPO_URL}]({config.GITHUB_REPO_URL})\n"
    f"- **GitHub Profile / Maintainer:** [{config.GITHUB_PROFILE_URL}]({config.GITHUB_PROFILE_URL}) (`lakshmae`)\n"
    "- **Original Research Collaborator:** `mathisripriya`"
)
