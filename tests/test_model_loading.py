"""Unit tests for CNN architecture and safe model-loading behavior."""

from __future__ import annotations

import config
from src.cnn_model import build_cnn_feature_extractor, build_eye_state_cnn
from src.model_loader import clear_model_cache, get_model_status, load_models


def test_cnn_architecture_matches_kaggle_notebook():
    model = build_eye_state_cnn()
    assert model.input_shape == (None, 64, 64, 1)
    assert model.output_shape == (None, 1)
    assert model.count_params() == 1_272_833

    extractor = build_cnn_feature_extractor(model)
    assert extractor.output_shape == (None, config.CNN_FEATURE_DIM)


def test_model_loader_handles_missing_weights_gracefully(tmp_path, monkeypatch):
    clear_model_cache()
    monkeypatch.setattr(config, "CNN_MODEL_PATH", tmp_path / "missing.keras")
    monkeypatch.setattr(config, "YOLO_MODEL_PATH", tmp_path / "missing.pt")
    monkeypatch.setattr(config, "LSTM_MODEL_PATH", tmp_path / "missing_lstm.keras")
    monkeypatch.setattr(config, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config, "NOTEBOOKS_DIR", tmp_path)

    status = get_model_status()
    assert status["cnn_found"] is False
    assert status["yolo_found_locally"] is False
    assert status["lstm_found"] is False

    bundle = load_models(force_reload=True, allow_yolo_download=False)
    assert bundle.cnn_available is False
    assert bundle.yolo_available is False
    assert bundle.lstm_available is False
    assert bundle.lightweight_ready is False
    assert "cnn" in bundle.errors
    assert "yolo" in bundle.errors
    clear_model_cache()
