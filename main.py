"""
Command-line desktop entrypoint for DriverGuard AI.

Examples:
  python main.py --source 0
  python main.py --source data/raw/dms/Simuletic_DMS_Dataset/visualizations/driver_full_sleep2_annotated.mp4
"""

from __future__ import annotations

import argparse

import config
from src.webcam import run_desktop_detection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DriverGuard AI - Desktop Webcam & Video Monitor")
    parser.add_argument(
        "--source",
        default=str(config.CAMERA_INDEX),
        help="Webcam index (e.g. 0) or path to a video file (.mp4, .avi, .mov).",
    )
    parser.add_argument(
        "--mode",
        choices=config.DETECTION_MODES,
        default=config.DEFAULT_DETECTION_MODE,
        help="Detection pipeline mode.",
    )
    parser.add_argument(
        "--performance",
        choices=list(config.PERFORMANCE_MODES.keys()),
        default="Balanced",
        help="CPU/GPU performance profile.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=config.EYE_CLOSED_THRESHOLD,
        help="Consecutive closed-eye frames before triggering drowsiness alert.",
    )
    parser.add_argument(
        "--time-threshold",
        action="store_true",
        help="Use time-based eye closure threshold (seconds) instead of frame count.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=config.EYE_CLOSED_SECONDS_THRESHOLD,
        help="Eye closure duration threshold in seconds (when --time-threshold is set).",
    )
    parser.add_argument("--width", type=int, default=config.CAMERA_WIDTH, help="Webcam capture width.")
    parser.add_argument("--height", type=int, default=config.CAMERA_HEIGHT, help="Webcam capture height.")
    parser.add_argument("--no-alarm", action="store_true", help="Disable audio alarm.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return run_desktop_detection(
        source=args.source,
        width=args.width,
        height=args.height,
        detection_mode=args.mode,
        performance_mode=args.performance,
        frame_threshold=args.threshold,
        use_time_threshold=args.time_threshold,
        time_threshold_sec=args.seconds,
        enable_alarm=not args.no_alarm,
    )


if __name__ == "__main__":
    raise SystemExit(main())
