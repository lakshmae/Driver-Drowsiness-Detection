"""
Page 3: Video Drowsiness Detection (Uploaded Videos & Simuletic DMS Samples).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from src.ui_theme import apply_theme, get_cached_models
from src.video_processor import process_video_file

st.set_page_config(page_title="Video Detection | DriverGuard AI", page_icon="🎞️", layout="wide")
apply_theme()

st.title("🎞️ Video Drowsiness Detection")
st.caption("Analyze uploaded driving videos (MP4, AVI, MOV) or sample clips from the Simuletic DMS dataset.")

models = get_cached_models()

with st.sidebar:
    st.header("Video Analysis Settings")
    perf_mode = st.selectbox("Performance Mode", list(config.PERFORMANCE_MODES.keys()), index=1)
    frame_threshold = st.slider("Closed-Eye Frame Threshold", 5, 60, int(config.EYE_CLOSED_THRESHOLD), 1)
    use_time_threshold = st.toggle("Use Time-Based Threshold", value=False)
    time_threshold_sec = st.slider("Closure Threshold (sec)", 0.5, 5.0, float(config.EYE_CLOSED_SECONDS_THRESHOLD), 0.1)

if not models.lightweight_ready:
    st.error("YOLOv8n-Pose and trained Eye-State CNN (`models/eye_state_cnn_model_finetuned.keras`) are required for video analysis.")
    st.stop()

source_tab1, source_tab2 = st.tabs(["📤 Upload Video", "🚗 Simuletic DMS Sample Videos"])

selected_video_path: Path | None = None
temp_upload_path: Path | None = None

with source_tab1:
    uploaded = st.file_uploader("Upload driver video", type=["mp4", "avi", "mov"])
    if uploaded is not None:
        tmp_dir = Path(tempfile.gettempdir()) / "driverguard_uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        temp_upload_path = tmp_dir / uploaded.name
        temp_upload_path.write_bytes(uploaded.getbuffer())
        selected_video_path = temp_upload_path

with source_tab2:
    dms_vis_dir = config.DMS_DIR / "Simuletic_DMS_Dataset" / "visualizations"
    sample_videos = sorted(dms_vis_dir.glob("*.mp4")) if dms_vis_dir.exists() else []
    if not sample_videos:
        st.info("No Simuletic DMS sample videos found. Run `python scripts/extract_datasets.py` first.")
    else:
        chosen_name = st.selectbox("Select DMS sample video", [v.name for v in sample_videos])
        if chosen_name:
            selected_video_path = dms_vis_dir / chosen_name

if selected_video_path is not None and selected_video_path.is_file():
    col_orig, col_proc = st.columns(2)
    with col_orig:
        st.subheader("Original Video")
        st.video(str(selected_video_path))

    if st.button("▶️ Run Drowsiness Analysis", type="primary"):
        progress_bar = st.progress(0, text="Processing video frames...")
        out_dir = Path(tempfile.gettempdir()) / "driverguard_outputs"
        out_path = out_dir / f"processed_{selected_video_path.stem}.mp4"

        def _on_progress(done: int, total: int) -> None:
            pct = min(100, int((done / max(1, total)) * 100))
            progress_bar.progress(pct, text=f"Processed {done}/{total} frames ({pct}%)")

        summary = process_video_file(
            video_path=selected_video_path,
            output_path=out_path,
            models=models,
            performance_mode=perf_mode,
            frame_threshold=frame_threshold,
            use_time_threshold=use_time_threshold,
            time_threshold_sec=time_threshold_sec,
            log_session=True,
            progress_callback=_on_progress,
        )
        progress_bar.progress(100, text="Processing complete!")
        st.session_state["last_video_summary"] = summary

    summary = st.session_state.get("last_video_summary")
    if summary and summary.output_video_path and summary.output_video_path.is_file():
        with col_proc:
            st.subheader("Processed Video")
            st.video(str(summary.output_video_path))

        st.divider()
        st.subheader("Video Analysis Metrics")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Processed Frames", summary.processed_frames)
        m2.metric("Detected Alerts", summary.alert_count)
        m3.metric("Max Closure Duration", f"{summary.max_closure_duration_sec:.2f} s")
        m4.metric("Max Drowsiness Score", f"{summary.max_drowsiness_score}%")
        m5.metric("Measured Processing FPS", f"{summary.measured_processing_fps:.1f}")

        if summary.events:
            events_df = pd.DataFrame([e.__dict__ for e in summary.events])
            st.subheader("Detected Drowsiness Events")
            st.dataframe(events_df, width="stretch", hide_index=True)
            report_csv = events_df.to_csv(index=False).encode("utf-8")
        else:
            st.success("No prolonged drowsiness events exceeded the configured threshold in this video.")
            report_csv = pd.DataFrame([
                {
                    "source_name": summary.source_name,
                    "processed_frames": summary.processed_frames,
                    "alert_count": summary.alert_count,
                    "max_closure_duration_sec": summary.max_closure_duration_sec,
                    "max_drowsiness_score": summary.max_drowsiness_score,
                }
            ]).to_csv(index=False).encode("utf-8")

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "⬇️ Download Processed Video (MP4)",
                data=summary.output_video_path.read_bytes(),
                file_name=summary.output_video_path.name,
                mime="video/mp4",
                width="stretch",
            )
        with dl2:
            st.download_button(
                "⬇️ Download Session Report (CSV)",
                data=report_csv,
                file_name=f"{Path(summary.source_name).stem}_report.csv",
                mime="text/csv",
                width="stretch",
            )
