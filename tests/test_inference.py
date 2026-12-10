"""Unit tests for multi-person driver tracking and end-to-end mocked inference pipeline."""

from __future__ import annotations

import numpy as np

import config
from src.eye_detection import PrimaryDriverTracker
from src.inference import DriverMonitoringPipeline
from src.model_loader import LoadedModels
from src.session_manager import SessionManager


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def cpu(self):
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray) -> None:
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor(conf)

    def __len__(self) -> int:
        return len(self.xyxy._arr)


class _FakeKeypoints:
    def __init__(self, xy: np.ndarray, conf: np.ndarray) -> None:
        self.xy = _FakeTensor(xy)
        self.conf = _FakeTensor(conf)

    def __len__(self) -> int:
        return len(self.xy._arr)


class _FakeYoloResult:
    def __init__(self, boxes, keypoints) -> None:
        self.boxes = boxes
        self.keypoints = keypoints


class _FakeYoloModel:
    def predict(self, frame, imgsz=480, verbose=False):
        # Two people: larger foreground driver + smaller background passenger
        boxes = _FakeBoxes(
            xyxy=np.array([[100, 60, 420, 440], [450, 100, 560, 260]], dtype=np.float32),
            conf=np.array([0.92, 0.85], dtype=np.float32),
        )
        kps_xy = np.zeros((2, 17, 2), dtype=np.float32)
        kps_conf = np.zeros((2, 17), dtype=np.float32)
        # Foreground driver eyes
        kps_xy[0, 1] = [210, 180]
        kps_xy[0, 2] = [290, 180]
        kps_conf[0, 1] = 0.95
        kps_conf[0, 2] = 0.94
        # Background passenger eyes
        kps_xy[1, 1] = [490, 150]
        kps_xy[1, 2] = [520, 150]
        kps_conf[1, 1] = 0.90
        kps_conf[1, 2] = 0.90
        return [_FakeYoloResult(boxes, _FakeKeypoints(kps_xy, kps_conf))]


class _FakeCnnModel:
    def __init__(self, prob: float) -> None:
        self.prob = prob
        self.last_batch_shape = None

    def predict(self, batch: np.ndarray, verbose=0) -> np.ndarray:
        self.last_batch_shape = batch.shape
        return np.full((batch.shape[0], 1), self.prob, dtype=np.float32)


def test_primary_driver_tracker_consistently_selects_foreground_driver():
    tracker = PrimaryDriverTracker()
    boxes = np.array([[100, 60, 420, 440], [450, 100, 560, 260]], dtype=np.float32)
    confs = np.array([0.92, 0.85], dtype=np.float32)
    idx = tracker.select_driver_index(boxes, confs, (480, 640))
    assert idx == 0


def test_pipeline_batches_both_eyes_and_detects_drowsiness(tmp_path):
    fake_cnn = _FakeCnnModel(prob=0.91)
    models = LoadedModels(
        yolo_model=_FakeYoloModel(),
        cnn_model=fake_cnn,
        yolo_available=True,
        cnn_available=True,
    )
    pipeline = DriverMonitoringPipeline(
        models=models,
        performance_mode="Balanced",
        frame_threshold=3,
    )
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)

    r1 = pipeline.process_frame(frame, timestamp=0.1)
    assert fake_cnn.last_batch_shape == (2, 64, 64, 1)
    assert r1.snapshot.status == config.STATE_EYES_CLOSED

    pipeline.process_frame(frame, timestamp=0.2)
    r3 = pipeline.process_frame(frame, timestamp=0.3)
    assert r3.snapshot.status == config.STATE_DROWSY
    assert r3.snapshot.trigger_alarm is True

    # SessionManager CSV logging roundtrip
    mgr = SessionManager(history_path=tmp_path / "history.csv")
    mgr.log_event(
        session_id="test123",
        detection_source="Unit Test",
        eye_closure_duration_sec=r3.snapshot.closure_duration_sec,
        max_drowsiness_score=r3.snapshot.drowsiness_score,
        alert_count=r3.snapshot.alert_count,
        detection_mode=pipeline.detection_mode,
    )
    df = mgr.load_history()
    assert len(df) == 1
    assert int(df.iloc[0]["max_drowsiness_score"]) == 100
