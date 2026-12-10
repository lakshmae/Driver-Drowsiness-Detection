"""
Page 5: Model Performance & Verified Metrics Dashboard.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src.ui_theme import apply_theme

st.set_page_config(page_title="Model Performance | DriverGuard AI", page_icon="📊", layout="wide")
apply_theme()

st.title("📊 Model Performance & Evaluation Provenance")
st.caption(
    "Displays verified outputs from `notebooks/d-project.ipynb` alongside any locally reproduced evaluations, "
    "clearly separating verified test results from static comparison tables."
)

# Verified Epoch 1-5 Training History from d-project.ipynb Cell 8 outputs
notebook_history = pd.DataFrame(
    {
        "Epoch": [1, 2, 3, 4, 5],
        "Train Accuracy": [0.6568, 0.8009, 0.8578, 0.8886, 0.9090],
        "Val Accuracy": [0.8824, 0.9165, 0.9343, 0.9456, 0.9531],
        "Train Loss": [0.5917, 0.4315, 0.3344, 0.2760, 0.2264],
        "Val Loss": [0.3175, 0.2235, 0.1798, 0.1400, 0.1238],
    }
)

st.subheader("1. Verified Kaggle Notebook Evaluation (MRL Eye Dataset)")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Final Train Accuracy (Epoch 5)", "90.90%")
k2.metric("Final Val Accuracy (Epoch 5)", "95.31%")
k3.metric("MRL Test Accuracy (16,981 imgs)", "95.29%")
k4.metric("MRL Test Loss", "0.1226")

c_acc, c_loss = st.columns(2)
with c_acc:
    fig_acc = px.line(
        notebook_history,
        x="Epoch",
        y=["Train Accuracy", "Val Accuracy"],
        markers=True,
        title="CNN Training & Validation Accuracy (d-project.ipynb)",
    )
    fig_acc.update_layout(template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827")
    st.plotly_chart(fig_acc, width="stretch")

with c_loss:
    fig_loss = px.line(
        notebook_history,
        x="Epoch",
        y=["Train Loss", "Val Loss"],
        markers=True,
        title="CNN Training & Validation Loss (d-project.ipynb)",
    )
    fig_loss.update_layout(template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827")
    st.plotly_chart(fig_loss, width="stretch")

st.markdown("**Verified MRL Test Classification Report (`d-project.ipynb` Cell 13, Support = 16,981)**")
cls_report_df = pd.DataFrame(
    [
        {"Class": "Open (Awake) [0]", "Precision": 0.98, "Recall": 0.92, "F1-Score": 0.95, "Support": 8591},
        {"Class": "Closed (Sleepy) [1]", "Precision": 0.93, "Recall": 0.98, "F1-Score": 0.95, "Support": 8390},
        {"Class": "Macro / Weighted Avg", "Precision": 0.95, "Recall": 0.95, "F1-Score": 0.95, "Support": 16981},
    ]
)
st.dataframe(cls_report_df, width="stretch", hide_index=True)

st.info(
    "Note on Confusion Matrix: Cell 14 of `d-project.ipynb` plotted the MRL test confusion matrix interactively, "
    "without exporting the raw image/counts to JSON text. Approximate counts implied by the 2-decimal classification report "
    "(Open recall 0.92 on 8,591; Closed recall 0.98 on 8,390) are consistent with 95.29% accuracy. Re-run "
    "`python scripts/evaluate_model.py` once MRL test data and `.keras` weights are present to generate an exact local matrix."
)

st.divider()
st.subheader("2. Model Comparison Tables (Provenance Separated)")

col_t1, col_t2 = st.columns(2)
with col_t1:
    st.markdown("**Notebook Cell 26 Comparison Table (Manually Reported — Unverified)**")
    nb_comp = pd.DataFrame(
        {
            "Model": ["Traditional Image Processing", "CNN (Only)", "Proposed YOLO + CNN"],
            "Reported Accuracy (%)": [78, 85, 91],
            "Real-Time Capability": ["Low", "Medium", "High"],
            "Robust to Lighting": ["No", "Partial", "Yes"],
        }
    )
    st.dataframe(nb_comp, width="stretch", hide_index=True)
    st.caption("Static table defined in `d-project.ipynb` Cell 26; not produced by automated test execution.")

with col_t2:
    st.markdown("**Previously Reported Broader Research Figures (External Reference)**")
    res_comp = pd.DataFrame(
        {
            "Configuration": ["CNN Baseline", "YOLO + CNN", "YOLO + CNN + LSTM", "DMS Evaluation"],
            "Reported Accuracy (%)": [81, 85, 93, 95],
            "Status in Uploaded Notebook": [
                "Separate research doc",
                "Separate research doc",
                "LSTM not in uploaded notebook",
                "Requires local DMS reproduction",
            ],
        }
    )
    st.dataframe(res_comp, width="stretch", hide_index=True)
    st.caption("Kept strictly separate from verified Kaggle notebook outputs and local reproductions.")

st.divider()
st.subheader("3. Evaluation Export (`reports/evaluation_metrics.csv`)")
if config.EVALUATION_METRICS_PATH.is_file():
    eval_df = pd.read_csv(config.EVALUATION_METRICS_PATH)
    st.dataframe(eval_df, width="stretch", hide_index=True)
else:
    st.warning("`reports/evaluation_metrics.csv` has not been generated yet. Run `python scripts/evaluate_model.py`.")
