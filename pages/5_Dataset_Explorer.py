"""
Page 6: Dataset Explorer (MRL Eye, CEW, Simuletic DMS).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

import config
from scripts.inspect_datasets import generate_dataset_summary
from src.ui_theme import apply_theme
from src.utils import natural_frame_sort_key

st.set_page_config(page_title="Dataset Explorer | DriverGuard AI", page_icon="🗂️", layout="wide")
apply_theme()

st.title("🗂️ Dataset Explorer")
st.caption("Audit reports, class distributions, splits, and representative sample previews (without loading 84,898 images into RAM).")

col_btn, _ = st.columns([1, 3])
with col_btn:
    if st.button("🔄 Refresh Dataset Inspection Report", width="stretch"):
        with st.spinner("Inspecting extracted datasets..."):
            generate_dataset_summary()
        st.success("Updated reports/dataset_summary.json")

if not config.DATASET_SUMMARY_PATH.is_file():
    with st.spinner("Generating initial dataset summary..."):
        summary = generate_dataset_summary()
else:
    summary = json.loads(config.DATASET_SUMMARY_PATH.read_text(encoding="utf-8"))

datasets = summary.get("datasets", {})
mrl = datasets.get("mrl_eye_dataset", {})
cew = datasets.get("cew_dataset", {})
dms = datasets.get("simuletic_dms_dataset", {})

# Top Summary Metrics
s1, s2, s3 = st.columns(3)
s1.metric("MRL Eye Dataset", f"{mrl.get('total_images', 0):,} imgs" if mrl.get("available") else "Not Extracted")
s2.metric("CEW Facial Dataset", f"{cew.get('total_images', 0):,} imgs" if cew.get("available") else "Not Extracted")
s3.metric("Simuletic DMS Dataset", f"{dms.get('total_images', 0):,} imgs / {dms.get('video_files', 0)} vids" if dms.get("available") else "Not Extracted")

tab_mrl, tab_cew, tab_dms = st.tabs(["👁️ MRL Eye Dataset", "🧑 CEW Dataset", "🚗 Simuletic DMS Dataset"])

with tab_mrl:
    st.subheader("MRL Eye Dataset")
    st.write("**Purpose:** Primary CNN eye-state training, validation, and testing (`train / val / test`).")
    if not mrl.get("available"):
        st.info(mrl.get("message", "Place archive (7).zip in project root and run `python scripts/extract_datasets.py`."))
        st.caption("Notebook reference counts: Train = 50,937 | Val = 16,980 | Test = 16,981 (Total = 84,898).")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Images", f"{mrl['total_images']:,}")
        c2.metric("Train", f"{mrl['train_images']:,}")
        c3.metric("Validation", f"{mrl['val_images']:,}")
        c4.metric("Test", f"{mrl['test_images']:,}")

        split_rows = []
        for split_name, cls_map in mrl.get("split_class_distribution", {}).items():
            for cls_name, cnt in cls_map.items():
                split_rows.append({"Split": split_name, "Class": cls_name, "Images": cnt})
        if split_rows:
            df_mrl = pd.DataFrame(split_rows)
            fig = px.bar(df_mrl, x="Split", y="Images", color="Class", barmode="group", title="MRL Split & Class Distribution")
            fig.update_layout(template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827")
            st.plotly_chart(fig, width="stretch")

        st.markdown("**Data Leakage & Integrity Audit**")
        st.json(
            {
                "corrupted_count": mrl.get("corrupted_count"),
                "unique_subjects_per_split": mrl.get("unique_subjects_per_split"),
                "subject_level_overlap": mrl.get("subject_level_overlap"),
                "exact_image_hash_overlap_across_splits": mrl.get("exact_image_hash_overlap_across_splits"),
            }
        )

        # Representative sample (max 8 images)
        mrl_root = Path(mrl["path"])
        sample_imgs = sorted([p for p in mrl_root.rglob("*.png")])[:8]
        if sample_imgs:
            st.markdown("**Sample MRL Eye Crops (Representative Preview)**")
            cols = st.columns(min(4, len(sample_imgs)))
            for idx, p in enumerate(sample_imgs):
                cols[idx % 4].image(Image.open(p), caption=f"{p.parent.name}/{p.name}", width=120)

with tab_cew:
    st.subheader("CEW Dataset (Closed Eyes in the Wild)")
    st.write("**Purpose:** External facial image dataset inspection (`dataset_B_FacialImages_highResolution`).")
    if not cew.get("available"):
        st.info(cew.get("message", "Place archive (5).zip in project root and run `python scripts/extract_datasets.py`."))
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Images", cew.get("total_images", 0))
        c2.metric("Corrupted Images", cew.get("corrupted_count", 0))
        c3.metric("Duplicate Hash Groups", cew.get("duplicate_hash_groups", 0))
        st.warning(cew.get("notebook_audit_warning", ""))
        st.json(
            {
                "dimension_distribution_top10": cew.get("dimension_distribution_top10"),
                "folder_distribution": cew.get("folder_distribution"),
                "likely_full_facial_images": cew.get("likely_full_facial_images"),
            }
        )
        cew_root = Path(cew["path"])
        sample_imgs = [p for p in cew_root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}][:8]
        if sample_imgs:
            st.markdown("**Sample CEW Images**")
            cols = st.columns(4)
            for idx, p in enumerate(sample_imgs):
                cols[idx % 4].image(Image.open(p), caption=p.name, width="stretch")

with tab_dms:
    st.subheader("Simuletic DMS Dataset")
    st.write("**Purpose:** Sequential video & frame-level external evaluation and demo.")
    if not dms.get("available"):
        st.info(dms.get("message", "Simuletic DMS dataset not extracted yet."))
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Images", dms.get("total_images", 0))
        c2.metric("JSON Annotations", dms.get("json_annotation_files", 0))
        c3.metric("MP4 Videos", dms.get("video_files", 0))
        c4.metric("Corrupted", len(dms.get("corrupted_images", [])))

        eye_dist = dms.get("annotated_eye_state_distribution", {})
        if eye_dist:
            df_eye = pd.DataFrame([{"Eye State": k, "Samples": v} for k, v in eye_dist.items()])
            fig = px.bar(df_eye, x="Eye State", y="Samples", color="Eye State", title="DMS JSON Eye-State Annotation Distribution")
            fig.update_layout(template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827")
            st.plotly_chart(fig, width="stretch")

        if dms.get("sequences"):
            st.markdown("**DMS Sequences (Boundary-Preserved Summary)**")
            seq_rows = [{"Sequence": k, **v} for k, v in dms["sequences"].items()]
            st.dataframe(pd.DataFrame(seq_rows), width="stretch", hide_index=True)

        dms_img_dir = Path(dms["path"]) / "images"
        if dms_img_dir.exists():
            sample_imgs = sorted(dms_img_dir.glob("*.jpg"), key=lambda p: natural_frame_sort_key(p.name))[:8]
            if sample_imgs:
                st.markdown("**Sample DMS Frames (Chronologically Sorted)**")
                cols = st.columns(4)
                for idx, p in enumerate(sample_imgs):
                    cols[idx % 4].image(Image.open(p), caption=p.name, width="stretch")
