"""
Page 4: Single-Image Eye-State Detection.
"""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st
from PIL import Image

import config
from src.inference import predict_single_image
from src.ui_theme import apply_theme, get_cached_models

st.set_page_config(page_title="Image Detection | DriverGuard AI", page_icon="🖼️", layout="wide")
apply_theme()

st.title("🖼️ Single-Image Eye-State Detection")
st.warning(
    "**Important Limitation:** A single static photograph can classify whether eyes appear **Open** or **Closed** "
    "at one instant, but it **cannot** reliably establish prolonged driver drowsiness (which requires temporal observation "
    "across consecutive frames to distinguish normal blinks from fatigue)."
)

models = get_cached_models()
if not models.lightweight_ready:
    st.error("YOLOv8n-Pose and trained Eye-State CNN (`models/eye_state_cnn_model_finetuned.keras`) are required.")
    st.stop()

uploaded_img = st.file_uploader("Upload a driver facial image", type=["jpg", "jpeg", "png", "bmp"])
if uploaded_img is not None:
    pil_img = Image.open(uploaded_img).convert("RGB")
    img_rgb = np.array(pil_img)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    res = predict_single_image(models, img_bgr)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Original Image")
        st.image(img_rgb, width="stretch")
    with c2:
        st.subheader("Detected Driver & Eye Regions")
        ann_rgb = cv2.cvtColor(res["annotated_image"], cv2.COLOR_BGR2RGB)
        st.image(ann_rgb, width="stretch")

    st.divider()
    if not res.get("driver_detected"):
        st.warning(f"No driver face/pose detected: {res.get('reason', '')}")
    elif not res.get("eyes_valid"):
        st.warning(f"Eyes could not be reliably extracted: {res.get('reason', '')}")
    else:
        e1, e2 = st.columns(2)
        with e1:
            st.subheader(f"Left Eye: {res['left_eye_state']}")
            st.image(res["left_eye_crop"], width=140, caption="Extracted Left Eye (Grayscale)")
            st.metric("Closed Probability (Sigmoid)", f"{res['left_closed_prob']:.4f}")
            st.caption(f"YOLO Keypoint Confidence: {res['left_eye_conf']:.2f}")
        with e2:
            st.subheader(f"Right Eye: {res['right_eye_state']}")
            st.image(res["right_eye_crop"], width=140, caption="Extracted Right Eye (Grayscale)")
            st.metric("Closed Probability (Sigmoid)", f"{res['right_closed_prob']:.4f}")
            st.caption(f"YOLO Keypoint Confidence: {res['right_eye_conf']:.2f}")
