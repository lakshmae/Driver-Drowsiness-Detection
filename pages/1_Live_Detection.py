"""
Page 2: Live Webcam Drowsiness Detection (Streamlit WebRTC).
"""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from typing import Deque, List, Tuple

import av
import pandas as pd
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

import config
from src.alert_system import AlarmPlayer, generate_alarm_wav_bytes
from src.inference import DriverMonitoringPipeline
from src.session_manager import SessionManager
from src.ui_theme import apply_theme, get_cached_models, render_status_banner

st.set_page_config(page_title="Live Detection | DriverGuard AI", page_icon="🎥", layout="wide")
apply_theme()

st.title("🎥 Live Webcam Drowsiness Detection")
st.caption("Continuous browser-based webcam streaming via Streamlit WebRTC.")

models = get_cached_models()

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Live Detection Settings")

    available_modes = list(config.DETECTION_MODES)
    default_mode_idx = 1 if models.hybrid_ready else 0
    detection_mode = st.selectbox(
        "Detection Mode",
        options=available_modes,
        index=default_mode_idx,
        help="Hybrid mode requires valid trained LSTM weights at models/drowsiness_lstm_model.keras.",
    )
    if detection_mode == config.DETECTION_MODES[1] and not models.hybrid_ready:
        st.warning("Hybrid (YOLOv8 + CNN + LSTM) is unavailable because LSTM weights are missing. Using Lightweight mode.")
        detection_mode = config.DETECTION_MODES[0]

    perf_mode = st.selectbox(
        "Performance Mode",
        options=list(config.PERFORMANCE_MODES.keys()),
        index=1,
        help=config.PERFORMANCE_MODES["Balanced"]["description"],
    )

    res_label = st.selectbox(
        "Camera Resolution",
        options=list(config.CAMERA_RESOLUTIONS.keys()),
        index=0,
    )
    cam_w, cam_h = config.CAMERA_RESOLUTIONS[res_label]

    use_time_threshold = st.toggle("Use Time-Based Threshold (FPS-independent)", value=False)
    if use_time_threshold:
        time_threshold_sec = st.slider("Closure Duration Threshold (sec)", 0.5, 5.0, float(config.EYE_CLOSED_SECONDS_THRESHOLD), 0.1)
        frame_threshold = config.EYE_CLOSED_THRESHOLD
    else:
        frame_threshold = st.slider("Consecutive Closed-Eye Frames", 5, 60, int(config.EYE_CLOSED_THRESHOLD), 1)
        time_threshold_sec = config.EYE_CLOSED_SECONDS_THRESHOLD

    st.divider()
    st.subheader("Audio Alarm Settings")
    alarm_enabled = st.toggle("Enable Audible Alarm (440 Hz)", value=True)
    alarm_cooldown = st.slider("Alarm Cooldown (seconds)", 1.0, 10.0, float(config.ALARM_COOLDOWN_SECONDS), 0.5)

    st.divider()
    st.caption("Desktop OpenCV alternative (independent of browser):")
    st.code("python main.py --source 0", language="bash")

if not models.lightweight_ready:
    st.error(
        "Cannot start AI inference because required model weights are missing. "
        "YOLOv8n-Pose and `models/eye_state_cnn_model_finetuned.keras` are required."
    )
    for key, msg in models.errors.items():
        if key in ("cnn", "yolo"):
            st.info(f"**{key.upper()}**: {msg}")
    st.stop()


# ---------------------------------------------------------------------------
# WebRTC Video Processor
# ---------------------------------------------------------------------------
class DrowsinessVideoProcessor(VideoProcessorBase):
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.pipeline = DriverMonitoringPipeline(
            models=models,
            detection_mode=detection_mode,
            performance_mode=perf_mode,
            frame_threshold=frame_threshold,
            use_time_threshold=use_time_threshold,
            time_threshold_sec=time_threshold_sec,
            alarm_cooldown_sec=alarm_cooldown,
        )
        self.session_mgr = SessionManager()
        self.session_id = self.session_mgr.new_session_id()
        self.session_start = time.monotonic()
        self.alarm_enabled = alarm_enabled
        self.alarm_player = AlarmPlayer(enabled=alarm_enabled)
        self.latest_state = {
            "status": config.STATE_INITIALIZING,
            "left_eye": "Unknown",
            "right_eye": "Unknown",
            "score": 0,
            "closed_counter": 0,
            "closure_duration": 0.0,
            "fps": 0.0,
            "alert_count": 0,
            "alarm_seq": 0,
        }
        self.score_history: Deque[Tuple[float, int]] = deque(maxlen=120)
        self.recent_alerts: List[dict] = []

    def update_config(self) -> None:
        with self.lock:
            self.alarm_enabled = alarm_enabled
            self.alarm_player.enabled = alarm_enabled
            want_hybrid = (detection_mode == config.DETECTION_MODES[1]) and models.hybrid_ready
            self.pipeline.use_hybrid_lstm = want_hybrid
            self.pipeline.detection_mode = (
                config.DETECTION_MODES[1] if want_hybrid else config.DETECTION_MODES[0]
            )
            self.pipeline.update_settings(
                frame_threshold=frame_threshold,
                use_time_threshold=use_time_threshold,
                time_threshold_sec=time_threshold_sec,
                alarm_cooldown_sec=alarm_cooldown,
                performance_mode=perf_mode,
            )

    def reset_session(self) -> None:
        with self.lock:
            self.alarm_player.stop()
            self.pipeline.reset()
            self.session_id = self.session_mgr.new_session_id()
            self.session_start = time.monotonic()
            self.score_history.clear()
            self.recent_alerts.clear()
            self.latest_state["alert_count"] = 0
            self.latest_state["score"] = 0
            self.latest_state["closed_counter"] = 0
            self.latest_state["closure_duration"] = 0.0
            self.latest_state["status"] = config.STATE_INITIALIZING

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img_bgr = frame.to_ndarray(format="bgr24")
        with self.lock:
            res = self.pipeline.process_frame(img_bgr, draw_overlay=True)
            snap = res.snapshot
            elapsed = round(time.monotonic() - self.session_start, 1)
            self.score_history.append((elapsed, snap.drowsiness_score))

            if snap.trigger_alarm:
                self.latest_state["alarm_seq"] += 1
                if self.alarm_enabled and sys.platform == "win32":
                    self.alarm_player.play_async()

            if snap.new_drowsiness_event:
                logged = self.session_mgr.log_event(
                    session_id=self.session_id,
                    detection_source="Live Webcam (WebRTC)",
                    eye_closure_duration_sec=snap.closure_duration_sec,
                    max_drowsiness_score=snap.drowsiness_score,
                    alert_count=snap.alert_count,
                    detection_mode=self.pipeline.detection_mode,
                )
                self.recent_alerts.insert(0, logged)
                self.recent_alerts = self.recent_alerts[:10]

            self.latest_state.update(
                {
                    "status": snap.status,
                    "left_eye": snap.left_eye_state,
                    "right_eye": snap.right_eye_state,
                    "score": snap.drowsiness_score,
                    "closed_counter": snap.closed_eye_counter,
                    "closure_duration": round(snap.closure_duration_sec, 2),
                    "fps": round(res.fps, 1),
                    "alert_count": snap.alert_count,
                }
            )
            out_frame = res.annotated_frame

        return av.VideoFrame.from_ndarray(out_frame, format="bgr24")


if "webrtc_key" not in st.session_state:
    st.session_state.webrtc_key = "driverguard-live"
if "last_alarm_seq" not in st.session_state:
    st.session_state.last_alarm_seq = 0
if "test_alarm_seq" not in st.session_state:
    st.session_state.test_alarm_seq = 0

# Control Bar
ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 1])
test_alarm_triggered = False
with ctrl1:
    if st.button("🔊 Test / Unlock Browser Alarm", width="stretch"):
        st.session_state.test_alarm_seq += 1
        AlarmPlayer(enabled=True).play_async(force=True)
        test_alarm_triggered = True
with ctrl2:
    restart_clicked = st.button("🔄 Restart Camera Stream", width="stretch")
    if restart_clicked:
        st.session_state.webrtc_key = f"driverguard-live-{int(time.time())}"
        st.rerun()
with ctrl3:
    reset_clicked = st.button("🧹 Reset Session", width="stretch")

if test_alarm_triggered:
    st.audio(generate_alarm_wav_bytes(), format="audio/wav", autoplay=True)

# Main Two-Column Layout (Left: Live Feed, Right: Telemetry)
left_col, right_col = st.columns([1.55, 1])

with left_col:
    ctx = webrtc_streamer(
        key=st.session_state.webrtc_key,
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=DrowsinessVideoProcessor,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        media_stream_constraints={
            "video": {"width": {"ideal": cam_w}, "height": {"ideal": cam_h}},
            "audio": False,
        },
        async_processing=True,
    )
    st.caption(
        "Click **START** above and allow browser camera permissions. "
        "Audio alerts play automatically through your system speakers (440 Hz, 0.7 s) when drowsiness is detected."
    )

if ctx.video_processor:
    ctx.video_processor.update_config()
    if reset_clicked:
        ctx.video_processor.reset_session()


def _render_telemetry_panel() -> None:
    vp = ctx.video_processor
    st.subheader("Driver Telemetry")
    state = (
        dict(vp.latest_state)
        if vp
        else {
            "status": config.STATE_INITIALIZING,
            "left_eye": "Waiting",
            "right_eye": "Waiting",
            "score": 0,
            "closed_counter": 0,
            "closure_duration": 0.0,
            "fps": 0.0,
            "alert_count": 0,
            "alarm_seq": 0,
        }
    )

    render_status_banner(state["status"])

    m1, m2 = st.columns(2)
    m1.metric("Left Eye", state["left_eye"])
    m2.metric("Right Eye", state["right_eye"])

    m3, m4 = st.columns(2)
    m3.metric("Drowsiness Score*", f"{state['score']}%")
    m4.metric("Measured FPS", f"{state['fps']:.1f}")

    m5, m6 = st.columns(2)
    m5.metric("Closed-Eye Frames", state["closed_counter"])
    m6.metric("Closure Duration", f"{state['closure_duration']:.2f} s")

    st.metric("Alarm Status", "Enabled (440 Hz)" if alarm_enabled else "Muted")
    st.caption("*Drowsiness Score represents threshold progress `(closed_frames / threshold) × 100`, not a calibrated probability.")

    if sys.platform != "win32" and ctx.state.playing and alarm_enabled and state["alarm_seq"] > st.session_state.last_alarm_seq:
        st.session_state.last_alarm_seq = state["alarm_seq"]
        st.audio(generate_alarm_wav_bytes(), format="audio/wav", autoplay=True)


def _render_history_panel() -> None:
    vp = ctx.video_processor
    st.subheader("Session Summary & Score History")
    if vp:
        with vp.lock:
            session_dur = round(time.monotonic() - vp.session_start, 1)
            alert_count = vp.latest_state["alert_count"]
            mode_label = vp.pipeline.detection_mode
            score_hist = list(vp.score_history)
            recent_alerts = list(vp.recent_alerts)

        b1, b2, b3 = st.columns(3)
        b1.metric("Session Duration", f"{session_dur:.1f} s")
        b2.metric("Total Drowsiness Alerts", alert_count)
        b3.metric("Detection Mode", mode_label)

        if score_hist:
            hist_df = pd.DataFrame(score_hist, columns=["Elapsed (s)", "Drowsiness Score (%)"])
            st.line_chart(hist_df.set_index("Elapsed (s)"), height=200)

        if recent_alerts:
            st.markdown("**Recent Drowsiness Events (Current Session)**")
            st.dataframe(pd.DataFrame(recent_alerts), width="stretch", hide_index=True)
    else:
        st.info("Start the webcam stream to view live telemetry, score trend, and alerts.")


with right_col:
    if ctx.state.playing:
        @st.fragment(run_every=0.5)
        def _live_telemetry_fragment() -> None:
            _render_telemetry_panel()

        _live_telemetry_fragment()
    else:
        _render_telemetry_panel()

st.divider()

if ctx.state.playing:
    @st.fragment(run_every=1.0)
    def _live_history_fragment() -> None:
        _render_history_panel()

    _live_history_fragment()
else:
    _render_history_panel()
