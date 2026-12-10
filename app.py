"""
DriverGuard AI – Intelligent Driver Monitoring System
Main Streamlit entrypoint (Page 1: Home).
"""

from __future__ import annotations

import streamlit as st

import config
from src.model_loader import get_model_status
from src.ui_theme import apply_theme

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

st.title("🛡️ DriverGuard AI – Intelligent Driver Monitoring System")
st.caption("Real-time driver eye-state monitoring powered by YOLOv8n-Pose & Eye-State CNN")

# Quick Navigation Action Row
col_nav1, col_nav2, col_nav3 = st.columns(3)
with col_nav1:
    if st.button("🎥 Start Live Detection", type="primary", width="stretch"):
        st.switch_page("pages/1_Live_Detection.py")
with col_nav2:
    if st.button("🎞️ Upload Video", width="stretch"):
        st.switch_page("pages/2_Video_Detection.py")
with col_nav3:
    if st.button("📊 Model Performance", width="stretch"):
        st.switch_page("pages/4_Model_Performance.py")

st.divider()

# Overview & Problem Statement
c1, c2 = st.columns([1.3, 1])
with c1:
    st.subheader("Project Overview")
    st.write(
        "DriverGuard AI converts the existing Kaggle research pipeline (`d-project.ipynb`) into a "
        "lightweight, locally executable Windows application for real-time driver drowsiness detection. "
        "It combines **YOLOv8n-Pose** facial eye-keypoint localization with a **64×64 grayscale CNN** "
        "eye-state classifier and temporal eye-closure monitoring."
    )
    st.subheader("Problem Statement")
    st.write(
        "Driver fatigue and microsleeps cause severe road accidents worldwide. Reliable monitoring on "
        "everyday laptop hardware requires accurate eye localization, fast per-frame classification, "
        "temporal persistence filtering to ignore normal blinks, and immediate non-blocking audio alerts."
    )

with c2:
    st.subheader("System Readiness")
    status = get_model_status()
    st.markdown(
        f"""
        <div class="dg-card">
            <p><strong>Eye-State CNN Weights:</strong> {'✅ Found' if status['cnn_found'] else '⚠️ Missing (Export from Kaggle or Train)'}</p>
            <p><strong>YOLOv8n-Pose Weights:</strong> {'✅ Local' if status['yolo_found_locally'] else '🌐 Auto-downloads on first run'}</p>
            <p><strong>Optional LSTM Weights:</strong> {'✅ Found (Hybrid Ready)' if status['lstm_found'] else 'ℹ️ Not present (Lightweight mode active)'}</p>
            <p><strong>Default Mode:</strong> <code>{config.DEFAULT_DETECTION_MODE}</code></p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not status["cnn_found"]:
        st.warning(
            "Trained CNN weights (`models/eye_state_cnn_model_finetuned.keras`) were not found. "
            "Export the `.keras` file from the Kaggle notebook Output tab into `models/` or run "
            "`python scripts/train_cnn.py --confirm`."
        )

st.subheader("Key Features & Architecture")
f1, f2, f3 = st.columns(3)
with f1:
    st.markdown(
        """
        <div class="dg-card">
            <h4>👁️ YOLOv8n-Pose + Batched CNN</h4>
            <p>Detects driver pose, validates left/right eye keypoint confidence, clamps eye crops safely,
            and classifies both eyes in a single batched CNN call.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with f2:
    st.markdown(
        """
        <div class="dg-card">
            <h4>⏱️ Temporal Blink Filtering</h4>
            <p>Tracks consecutive closed-eye frames (baseline: 20 frames) or duration in seconds,
            ignoring brief blinks and resetting cleanly when eyes reopen or the driver leaves frame.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with f3:
    st.markdown(
        """
        <div class="dg-card">
            <h4>🔊 Non-Blocking Audio & Logs</h4>
            <p>Emits a 440 Hz, 0.7 s audible alert with cooldown control and logs structured event metrics
            locally to CSV without storing private webcam video.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.subheader("System Pipeline")
st.code(
    "Webcam / Video Frame -> YOLOv8n-Pose (Driver + Eye Keypoints & Confidence)\n"
    "  -> Safe Eye Crop (40x40 baseline) -> Grayscale 64x64 Normalization\n"
    "  -> Batched Eye-State CNN (Open vs Closed)\n"
    "  -> Consecutive Closed-Eye Counter / Optional LSTM\n"
    "  -> Driver Status (AWAKE / EYES CLOSED / DROWSINESS DETECTED) + 440 Hz Alarm",
    language="text",
)

st.subheader("Technology Stack")
st.markdown(
    "".join(
        f'<span class="dg-badge">{tech}</span>'
        for tech in [
            "Python 3.11",
            "TensorFlow / Keras",
            "YOLOv8n-Pose (Ultralytics)",
            "OpenCV",
            "Streamlit",
            "Streamlit WebRTC",
            "NumPy & Pandas",
            "Scikit-learn",
            "Plotly & Matplotlib",
        ]
    ),
    unsafe_allow_html=True,
)
st.caption("Research and educational prototype — not a certified automotive safety system.")
