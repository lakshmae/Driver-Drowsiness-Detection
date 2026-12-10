"""
Optional LSTM temporal drowsiness classifier for Hybrid Detection mode.

Note:
  The uploaded Kaggle notebook (`d-project.ipynb`) implements YOLOv8 + CNN with
  a consecutive closed-eye counter; it does NOT contain a trained LSTM model.
  This module provides the proposed LSTM architecture (sequence_length=20,
  feature_dim=256, lstm_units=64) and bounded sequence buffer, and is ONLY
  enabled in Hybrid mode when valid trained LSTM weights exist at
  `models/drowsiness_lstm_model.keras`.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional

import numpy as np

import config


def build_drowsiness_lstm(
    sequence_length: int = config.SEQUENCE_LENGTH,
    feature_dim: int = config.CNN_FEATURE_DIM,
    lstm_units: int = config.LSTM_UNITS,
    learning_rate: float = config.LEARNING_RATE,
):
    """Build the proposed temporal LSTM classifier over CNN feature sequences."""
    from keras.layers import Dense, Dropout, Input, LSTM
    from keras.models import Sequential
    from keras.optimizers import Adam

    model = Sequential(
        [
            Input(shape=(sequence_length, feature_dim)),
            LSTM(lstm_units, return_sequences=False),
            Dropout(0.4),
            Dense(32, activation="relu"),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


class TemporalFeatureBuffer:
    """Bounded FIFO buffer holding up to `sequence_length` 256-D eye feature vectors."""

    def __init__(self, sequence_length: int = config.SEQUENCE_LENGTH) -> None:
        self.sequence_length = sequence_length
        self._buffer: Deque[np.ndarray] = deque(maxlen=sequence_length)

    def append(self, feature_vec: np.ndarray) -> None:
        vec = np.asarray(feature_vec, dtype=np.float32).reshape(-1)
        self._buffer.append(vec)

    def clear(self) -> None:
        self._buffer.clear()

    @property
    def is_ready(self) -> bool:
        return len(self._buffer) == self.sequence_length

    def __len__(self) -> int:
        return len(self._buffer)

    def to_batch(self) -> Optional[np.ndarray]:
        if not self.is_ready:
            return None
        seq = np.stack(list(self._buffer), axis=0)  # (T, D)
        return np.expand_dims(seq, axis=0)  # (1, T, D)
