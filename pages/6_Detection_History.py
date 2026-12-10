"""
Page 7: Detection History & Event Logs.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.session_manager import SessionManager
from src.ui_theme import apply_theme

st.set_page_config(page_title="Detection History | DriverGuard AI", page_icon="📜", layout="wide")
apply_theme()

st.title("📜 Detection History & Session Logs")
st.caption("Privacy-first local CSV logging (`logs/detection_history.csv`) — no webcam images or videos are stored.")

manager = SessionManager()
df = manager.load_history()

c1, c2, c3 = st.columns(3)
c1.metric("Recorded Events", len(df))
c2.metric("Unique Sessions", df["session_id"].nunique() if not df.empty else 0)
c3.metric(
    "Max Recorded Closure",
    f"{pd.to_numeric(df['eye_closure_duration_sec'], errors='coerce').max():.2f} s" if not df.empty else "0.00 s",
)

if df.empty:
    st.info("No drowsiness events recorded yet. Run Live Detection or Video Detection to log events.")
else:
    df_plot = df.copy()
    df_plot["max_drowsiness_score"] = pd.to_numeric(df_plot["max_drowsiness_score"], errors="coerce")
    df_plot["eye_closure_duration_sec"] = pd.to_numeric(df_plot["eye_closure_duration_sec"], errors="coerce")

    fig = px.bar(
        df_plot,
        x="event_timestamp",
        y="eye_closure_duration_sec",
        color="detection_source",
        hover_data=["session_id", "max_drowsiness_score", "alert_count", "detection_mode"],
        title="Recorded Eye-Closure Duration per Alert Event",
    )
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Event Log Table")
    st.dataframe(df.iloc[::-1], width="stretch", hide_index=True)

dl_col, clr_col = st.columns(2)
with dl_col:
    st.download_button(
        "⬇️ Download Detection History (CSV)",
        data=manager.export_csv_bytes(),
        file_name="detection_history.csv",
        mime="text/csv",
        width="stretch",
    )
with clr_col:
    if st.button("🗑️ Clear History", width="stretch"):
        manager.clear_history()
        st.success("Detection history cleared.")
        st.rerun()
