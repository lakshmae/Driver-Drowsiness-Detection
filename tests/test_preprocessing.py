"""Unit tests for eye-region extraction, preprocessing, and numeric frame sorting."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import config
from src.preprocessing import (
    compute_adaptive_eye_half_size,
    extract_eye_crop,
    prepare_eye_batch,
    preprocess_eye_crop,
)
from src.utils import group_dms_frames_by_video, natural_frame_sort_key


def test_extract_eye_crop_valid_and_clamped():
    gray = np.full((120, 160), 128, dtype=np.uint8)
    crop, box = extract_eye_crop(gray, (50.0, 60.0), half_size=20)
    assert crop is not None
    assert crop.shape == (40, 40)
    assert box == (30, 40, 70, 80)

    # Near top-left edge should clamp cleanly without negative slicing
    edge_crop, edge_box = extract_eye_crop(gray, (10.0, 10.0), half_size=20)
    assert edge_crop is not None
    assert edge_box == (0, 0, 30, 30)
    assert edge_crop.shape == (30, 30)


def test_extract_eye_crop_rejects_zero_and_out_of_bounds():
    gray = np.zeros((100, 100), dtype=np.uint8)
    assert extract_eye_crop(gray, (0.0, 0.0), half_size=20) == (None, None)
    assert extract_eye_crop(gray, (-5.0, 20.0), half_size=20) == (None, None)
    assert extract_eye_crop(gray, (105.0, 50.0), half_size=20) == (None, None)
    # Too small near corner (< min_crop_dim=8)
    assert extract_eye_crop(gray, (2.0, 2.0), half_size=3) == (None, None)


def test_preprocess_eye_crop_and_batch_shape():
    left = np.full((40, 40), 255, dtype=np.uint8)
    right = np.zeros((40, 40), dtype=np.uint8)

    single = preprocess_eye_crop(left)
    assert single.shape == (64, 64, 1)
    assert single.dtype == np.float32
    assert np.isclose(single.max(), 1.0)

    batch = prepare_eye_batch(left, right)
    assert batch.shape == (2, 64, 64, 1)
    assert np.isclose(batch[0].mean(), 1.0)
    assert np.isclose(batch[1].mean(), 0.0)


def test_adaptive_eye_half_size():
    assert compute_adaptive_eye_half_size((100, 100), (160, 100), adaptive=False) == config.EYE_SIZE
    adapted = compute_adaptive_eye_half_size((100, 100), (200, 100), adaptive=True)
    assert adapted == 32


def test_dms_numeric_sorting_and_sequence_grouping():
    paths = [
        Path("driver_full_sleep2_f10.jpg"),
        Path("driver_full_sleep2_f5.jpg"),
        Path("driver_full_sleep3_f15.jpg"),
        Path("driver_full_sleep3_f5.jpg"),
    ]
    sorted_names = [p.name for p in sorted(paths, key=lambda p: natural_frame_sort_key(p.name))]
    assert sorted_names == [
        "driver_full_sleep2_f5.jpg",
        "driver_full_sleep2_f10.jpg",
        "driver_full_sleep3_f5.jpg",
        "driver_full_sleep3_f15.jpg",
    ]

    groups = group_dms_frames_by_video(paths)
    assert list(groups.keys()) == ["driver_full_sleep2", "driver_full_sleep3"]
    assert [p.name for p in groups["driver_full_sleep2"]] == [
        "driver_full_sleep2_f5.jpg",
        "driver_full_sleep2_f10.jpg",
    ]
