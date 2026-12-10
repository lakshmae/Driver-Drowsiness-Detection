"""
Local CSV detection history manager for DriverGuard AI.

Privacy guarantee:
  Records only structured event metadata (no webcam images or video clips).
"""

from __future__ import annotations

import csv
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

import config

HISTORY_COLUMNS = [
    "session_id",
    "detection_source",
    "event_timestamp",
    "eye_closure_duration_sec",
    "max_drowsiness_score",
    "alert_count",
    "detection_mode",
]


class SessionManager:
    """Thread-safe local CSV logger for drowsiness detection events."""

    def __init__(self, history_path: Path = config.DETECTION_HISTORY_PATH) -> None:
        self.history_path = Path(history_path)
        self._lock = threading.Lock()
        self._ensure_file()

    def _ensure_file(self) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.history_path.exists() or self.history_path.stat().st_size == 0:
            with open(self.history_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=HISTORY_COLUMNS)
                writer.writeheader()

    @staticmethod
    def new_session_id() -> str:
        return uuid.uuid4().hex[:10]

    def log_event(
        self,
        session_id: str,
        detection_source: str,
        eye_closure_duration_sec: float,
        max_drowsiness_score: int,
        alert_count: int,
        detection_mode: str,
        event_timestamp: Optional[str] = None,
    ) -> Dict[str, object]:
        ts = event_timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")
        row = {
            "session_id": session_id,
            "detection_source": detection_source,
            "event_timestamp": ts,
            "eye_closure_duration_sec": round(float(eye_closure_duration_sec), 3),
            "max_drowsiness_score": int(max_drowsiness_score),
            "alert_count": int(alert_count),
            "detection_mode": detection_mode,
        }
        with self._lock:
            self._ensure_file()
            with open(self.history_path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=HISTORY_COLUMNS)
                writer.writerow(row)
        return row

    def load_history(self) -> pd.DataFrame:
        with self._lock:
            self._ensure_file()
            try:
                df = pd.read_csv(self.history_path)
            except Exception:
                df = pd.DataFrame(columns=HISTORY_COLUMNS)
        for col in HISTORY_COLUMNS:
            if col not in df.columns:
                df[col] = None
        return df[HISTORY_COLUMNS]

    def clear_history(self) -> None:
        with self._lock:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.history_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=HISTORY_COLUMNS)
                writer.writeheader()

    def export_csv_bytes(self) -> bytes:
        df = self.load_history()
        return df.to_csv(index=False).encode("utf-8")
