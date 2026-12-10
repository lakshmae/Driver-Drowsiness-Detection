"""
Dataset inspection and audit script for DriverGuard AI.

Inspects all available datasets under data/raw/:
  - CEW Dataset (data/raw/cew/)
  - Simuletic DMS Dataset (data/raw/dms/)
  - MRL Eye Dataset (data/raw/mrl/)

Generates a comprehensive report saved to reports/dataset_summary.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.utils import group_dms_frames_by_video, natural_frame_sort_key


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _inspect_image_file(path: Path) -> Tuple[bool, Optional[Tuple[int, int]], Optional[str]]:
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img2:
            w, h = img2.size
        return True, (w, h), _md5_file(path)
    except Exception:
        return False, None, None


def inspect_cew(cew_dir: Path) -> Dict[str, Any]:
    if not cew_dir.exists() or not any(cew_dir.iterdir()):
        return {
            "available": False,
            "path": str(cew_dir),
            "message": "CEW dataset not extracted yet. Place archive (5).zip in project root and run scripts/extract_datasets.py.",
        }

    images = [
        p for p in cew_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    if not images:
        return {"available": False, "path": str(cew_dir), "message": "No image files found in CEW directory."}

    corrupted: List[str] = []
    dims: Counter = Counter()
    hashes: Dict[str, List[str]] = defaultdict(list)
    filename_prefixes: Counter = Counter()
    parent_folders: Counter = Counter()

    for p in images:
        ok, wh, md5 = _inspect_image_file(p)
        if not ok or wh is None or md5 is None:
            corrupted.append(str(p.relative_to(cew_dir)))
            continue
        dims[f"{wh[0]}x{wh[1]}"] += 1
        hashes[md5].append(str(p.relative_to(cew_dir)))
        parent_folders[p.parent.name] += 1
        stem_lower = p.stem.lower()
        if "closed" in stem_lower:
            filename_prefixes["closed_keyword"] += 1
        elif "open" in stem_lower:
            filename_prefixes["open_keyword"] += 1
        else:
            filename_prefixes["other_or_subject_id"] += 1

    duplicates = {k: v for k, v in hashes.items() if len(v) > 1}
    sample_dims = [tuple(map(int, k.split("x"))) for k in dims.keys()]
    likely_full_faces = any(w > 90 or h > 90 for w, h in sample_dims)

    return {
        "available": True,
        "path": str(cew_dir),
        "total_images": len(images),
        "valid_images": len(images) - len(corrupted),
        "corrupted_count": len(corrupted),
        "corrupted_files": corrupted[:20],
        "duplicate_hash_groups": len(duplicates),
        "duplicate_extra_files": sum(len(v) - 1 for v in duplicates.values()),
        "dimension_distribution_top10": dict(dims.most_common(10)),
        "folder_distribution": dict(parent_folders),
        "filename_pattern_summary": dict(filename_prefixes),
        "likely_full_facial_images": likely_full_faces,
        "notebook_audit_warning": (
            "Original notebook Cell 17 assigns y_cew = np.ones(len(X_cew)) to all CEW images "
            "and resizes full images to 64x64 without eye-region cropping. Inspect labels and "
            "apply eye-region extraction before fine-tuning."
        ),
        "usage": "External / fine-tuning inspection (requires verified labels and eye cropping).",
    }


def inspect_dms(dms_dir: Path) -> Dict[str, Any]:
    if not dms_dir.exists() or not any(dms_dir.iterdir()):
        return {
            "available": False,
            "path": str(dms_dir),
            "message": "Simuletic DMS dataset not extracted yet.",
        }

    root = dms_dir / "Simuletic_DMS_Dataset"
    if not root.exists():
        root = dms_dir

    images_dir = root / "images"
    labels_dir = root / "labels"
    videos_dir = root / "visualizations"

    image_files = sorted(
        [p for p in (images_dir.glob("*") if images_dir.exists() else []) if p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: natural_frame_sort_key(p.name),
    )
    json_files = sorted(labels_dir.glob("*.json")) if labels_dir.exists() else []
    video_files = sorted(videos_dir.glob("*.mp4")) if videos_dir.exists() else []

    corrupted_images: List[str] = []
    dims: Counter = Counter()
    hashes: Dict[str, List[str]] = defaultdict(list)

    for p in image_files:
        ok, wh, md5 = _inspect_image_file(p)
        if not ok or wh is None or md5 is None:
            corrupted_images.append(p.name)
            continue
        dims[f"{wh[0]}x{wh[1]}"] += 1
        hashes[md5].append(p.name)

    duplicates = {k: v for k, v in hashes.items() if len(v) > 1}
    grouped_sequences = group_dms_frames_by_video(image_files)

    eye_state_counts: Counter = Counter()
    zone_counts: Counter = Counter()
    sequence_summaries: Dict[str, Any] = {}

    for jf in json_files:
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
        except Exception as exc:
            sequence_summaries[jf.stem] = {"error": str(exc)}
            continue
        samples = payload.get("samples", [])
        seq_eye_counts: Counter = Counter()
        perclos_vals: List[float] = []
        for s in samples:
            attrs = s.get("attributes", {})
            eye_st = str(attrs.get("eye_state", "Unknown"))
            zone = str(attrs.get("zone", "Unknown"))
            eye_state_counts[eye_st] += 1
            seq_eye_counts[eye_st] += 1
            zone_counts[zone] += 1
            if "perclos" in attrs and attrs["perclos"] is not None:
                perclos_vals.append(float(attrs["perclos"]))

        sequence_summaries[jf.stem] = {
            "source_video": payload.get("info", {}).get("source"),
            "metadata_version": payload.get("info", {}).get("metadata"),
            "annotated_samples": len(samples),
            "eye_state_counts": dict(seq_eye_counts),
            "max_perclos": round(max(perclos_vals), 3) if perclos_vals else None,
        }

    video_summaries: Dict[str, Any] = {}
    for vf in video_files:
        cap = cv2.VideoCapture(str(vf))
        ok = cap.isOpened()
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if ok else 0
        fps = round(float(cap.get(cv2.CAP_PROP_FPS) or 0.0), 2) if ok else 0.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) if ok else 0
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) if ok else 0
        cap.release()
        video_summaries[vf.name] = {
            "readable": ok,
            "frames": frame_count,
            "fps": fps,
            "resolution": f"{w}x{h}",
        }

    return {
        "available": True,
        "path": str(root),
        "total_images": len(image_files),
        "valid_images": len(image_files) - len(corrupted_images),
        "corrupted_images": corrupted_images,
        "duplicate_hash_groups": len(duplicates),
        "dimension_distribution": dict(dims),
        "json_annotation_files": len(json_files),
        "video_files": len(video_files),
        "sequence_frame_counts": {k: len(v) for k, v in grouped_sequences.items()},
        "annotated_eye_state_distribution": dict(eye_state_counts),
        "zone_distribution": dict(zone_counts),
        "sequences": sequence_summaries,
        "videos": video_summaries,
        "usage": "Video-based drowsiness demo, sequential frame analysis, external eye-state evaluation, alert testing.",
    }


def inspect_mrl(mrl_dir: Path) -> Dict[str, Any]:
    if not mrl_dir.exists() or not any(mrl_dir.iterdir()):
        return {
            "available": False,
            "path": str(mrl_dir),
            "message": "MRL Eye Dataset not extracted yet. Place archive (7).zip in project root and run scripts/extract_datasets.py.",
        }

    data_root = mrl_dir / "data"
    if not data_root.exists():
        data_root = mrl_dir

    split_counts: Dict[str, Dict[str, int]] = {}
    split_subjects: Dict[str, Set[str]] = defaultdict(set)
    hashes_by_split: Dict[str, Set[str]] = defaultdict(set)
    corrupted: List[str] = []
    total_images = 0

    for split_name in ("train", "val", "test"):
        split_dir = data_root / split_name
        if not split_dir.exists():
            continue
        class_counts: Dict[str, int] = {}
        for class_dir in sorted([d for d in split_dir.iterdir() if d.is_dir()]):
            files = [p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
            class_counts[class_dir.name] = len(files)
            total_images += len(files)
            for p in files:
                # MRL filenames follow s0001_00001_0_0_0_0_0_01.png (subject ID prefix)
                subj = p.name.split("_")[0] if "_" in p.name else ""
                if subj.startswith("s") and subj[1:].isdigit():
                    split_subjects[split_name].add(subj)
                try:
                    with Image.open(p) as im:
                        im.verify()
                    hashes_by_split[split_name].add(_md5_file(p))
                except Exception:
                    corrupted.append(str(p.relative_to(data_root)))
        split_counts[split_name] = class_counts

    # Check subject-level and exact-image overlap across splits
    subject_overlap = {
        "train_val": len(split_subjects["train"] & split_subjects["val"]),
        "train_test": len(split_subjects["train"] & split_subjects["test"]),
        "val_test": len(split_subjects["val"] & split_subjects["test"]),
    }
    hash_overlap = {
        "train_val": len(hashes_by_split["train"] & hashes_by_split["val"]),
        "train_test": len(hashes_by_split["train"] & hashes_by_split["test"]),
        "val_test": len(hashes_by_split["val"] & hashes_by_split["test"]),
    }

    supporting_files = {}
    for candidate in ("labels.txt", "readme.md", "README.md", "get_info.py", "split_data.py"):
        for base in (mrl_dir, data_root):
            f = base / candidate
            if f.is_file():
                supporting_files[candidate] = str(f.relative_to(mrl_dir))
                if candidate.lower() in ("labels.txt", "readme.md"):
                    try:
                        supporting_files[f"{candidate}_preview"] = f.read_text(encoding="utf-8", errors="ignore")[:1000]
                    except Exception:
                        pass

    return {
        "available": True,
        "path": str(data_root),
        "total_images": total_images,
        "train_images": sum(split_counts.get("train", {}).values()),
        "val_images": sum(split_counts.get("val", {}).values()),
        "test_images": sum(split_counts.get("test", {}).values()),
        "split_class_distribution": split_counts,
        "corrupted_count": len(corrupted),
        "corrupted_files": corrupted[:20],
        "unique_subjects_per_split": {k: len(v) for k, v in split_subjects.items()},
        "subject_level_overlap": subject_overlap,
        "exact_image_hash_overlap_across_splits": hash_overlap,
        "supporting_files": supporting_files,
        "usage": "Primary CNN training, validation, and test evaluation (existing splits preserved).",
    }


def generate_dataset_summary(output_path: Path = config.DATASET_SUMMARY_PATH) -> Dict[str, Any]:
    cew_info = inspect_cew(config.CEW_DIR)
    dms_info = inspect_dms(config.DMS_DIR)
    mrl_info = inspect_mrl(config.MRL_DIR)

    total_available = (
        (cew_info.get("total_images", 0) if cew_info.get("available") else 0)
        + (dms_info.get("total_images", 0) if dms_info.get("available") else 0)
        + (mrl_info.get("total_images", 0) if mrl_info.get("available") else 0)
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_images_available_locally": total_available,
        "datasets": {
            "mrl_eye_dataset": mrl_info,
            "cew_dataset": cew_info,
            "simuletic_dms_dataset": dms_info,
        },
        "notebook_baseline_counts_observed": {
            "mrl_train_found_in_notebook": 50937,
            "mrl_val_found_in_notebook": 16980,
            "mrl_test_found_in_notebook": 16981,
            "mrl_test_open_support": 8591,
            "mrl_test_closed_support": 8390,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    summary = generate_dataset_summary()
    print(f"Saved dataset inspection report to: {config.DATASET_SUMMARY_PATH}")
    for name, info in summary["datasets"].items():
        status = "AVAILABLE" if info.get("available") else "MISSING"
        count = info.get("total_images", 0)
        print(f"  - {name}: {status} (images={count})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
