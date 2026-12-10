"""
Non-blocking audio alert system for DriverGuard AI.

Preserves the original Kaggle notebook alarm parameters:
  - Frequency: 440 Hz
  - Duration: 0.7 seconds

Provides:
  1. In-memory WAV tone generation (usable for both Windows desktop playback
     and browser-based Streamlit audio playback).
  2. Non-overlapping, non-blocking Windows desktop playback via `winsound`.
"""

from __future__ import annotations

import io
import threading
import time
import wave

import numpy as np

import config


def generate_alarm_wav_bytes(
    frequency: int = config.ALARM_FREQUENCY,
    duration: float = config.ALARM_DURATION,
    sample_rate: int = config.ALARM_SAMPLE_RATE,
    amplitude: float = 0.5,
) -> bytes:
    """Synthesize a 16-bit mono PCM WAV tone matching the notebook's 440 Hz, 0.7s beep."""
    n_samples = max(1, int(sample_rate * duration))
    t = np.linspace(0.0, duration, n_samples, endpoint=False)
    tone = amplitude * np.sin(2.0 * np.pi * frequency * t)

    # Short 15ms fade-in/out to prevent speaker click
    fade_len = min(int(sample_rate * 0.015), n_samples // 4)
    if fade_len > 0:
        fade_in = np.linspace(0.0, 1.0, fade_len)
        fade_out = np.linspace(1.0, 0.0, fade_len)
        tone[:fade_len] *= fade_in
        tone[-fade_len:] *= fade_out

    pcm = np.clip(tone * 32767.0, -32768, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class AlarmPlayer:
    """Non-blocking, non-overlapping desktop audio alarm using Windows winsound."""

    def __init__(
        self,
        enabled: bool = True,
        frequency: int = config.ALARM_FREQUENCY,
        duration: float = config.ALARM_DURATION,
    ) -> None:
        self.enabled = enabled
        self.frequency = frequency
        self.duration = duration
        self._wav_bytes = generate_alarm_wav_bytes(frequency=frequency, duration=duration)
        self._lock = threading.Lock()
        self._is_playing = False
        self._last_played_ts = 0.0

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    def play_async(self, force: bool = False) -> bool:
        """
        Trigger the alarm asynchronously without blocking the video loop.
        Returns True if playback started, False if disabled or already playing.
        """
        if not self.enabled and not force:
            return False

        with self._lock:
            now = time.monotonic()
            if self._is_playing or (now - self._last_played_ts) < self.duration:
                return False
            self._is_playing = True
            self._last_played_ts = now

        thread = threading.Thread(target=self._play_worker, daemon=True)
        thread.start()
        return True

    def _play_worker(self) -> None:
        try:
            import winsound

            # SND_MEMORY plays synchronously inside this worker thread so _is_playing
            # accurately tracks playback end without blocking the main inference loop.
            winsound.PlaySound(self._wav_bytes, winsound.SND_MEMORY)
        except Exception:
            try:
                import winsound

                winsound.Beep(self.frequency, int(self.duration * 1000))
            except Exception:
                # Headless / non-Windows fallback: silent no-op
                time.sleep(self.duration)
        finally:
            with self._lock:
                self._is_playing = False

    def stop(self) -> None:
        try:
            import winsound

            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass
        with self._lock:
            self._is_playing = False
