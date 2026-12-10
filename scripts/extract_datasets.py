"""
Safe dataset archive extractor for DriverGuard AI.

Inspects and extracts:
  - archive (5).zip -> data/raw/cew/
  - archive (6).zip -> data/raw/dms/
  - archive (7).zip -> data/raw/mrl/

Protects against Zip Slip path traversal and skips already-extracted datasets
unless --force is specified.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


ARCHIVE_SPECS = [
    {
        "name": "CEW Dataset",
        "zip_candidates": ["archive (5).zip", "archive_(5).zip", "cew.zip"],
        "target_dir": config.CEW_DIR,
    },
    {
        "name": "Simuletic DMS Dataset",
        "zip_candidates": ["archive (6).zip", "archive_(6).zip", "dms.zip"],
        "target_dir": config.DMS_DIR,
    },
    {
        "name": "MRL Eye Dataset",
        "zip_candidates": ["archive (7).zip", "archive_(7).zip", "mrl.zip"],
        "target_dir": config.MRL_DIR,
    },
]


def _resolve_zip(search_dir: Path, candidates: List[str]) -> Optional[Path]:
    for candidate in candidates:
        path = search_dir / candidate
        if path.is_file():
            return path
    return None


def _is_safe_member_path(target_dir: Path, member_name: str) -> Optional[Path]:
    """Resolve member path and ensure it stays strictly inside target_dir."""
    resolved_target = target_dir.resolve()
    member_path = (resolved_target / member_name).resolve()
    try:
        member_path.relative_to(resolved_target)
    except ValueError:
        return None
    return member_path


def _has_existing_files(target_dir: Path) -> bool:
    if not target_dir.exists():
        return False
    for item in target_dir.rglob("*"):
        if item.is_file() and item.name != ".extracted_manifest.json":
            return True
    return False


def safe_extract_zip(zip_path: Path, target_dir: Path, force: bool = False) -> Dict[str, object]:
    """Safely extract a zip archive into target_dir with Zip Slip protection."""
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = target_dir / ".extracted_manifest.json"

    if not force and manifest_path.exists() and _has_existing_files(target_dir):
        return {
            "status": "skipped_existing",
            "zip_path": str(zip_path),
            "target_dir": str(target_dir),
            "extracted_files": 0,
        }

    extracted_count = 0
    skipped_unsafe = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        for info in members:
            safe_path = _is_safe_member_path(target_dir, info.filename)
            if safe_path is None:
                skipped_unsafe += 1
                continue
            if info.is_dir():
                safe_path.mkdir(parents=True, exist_ok=True)
                continue
            safe_path.parent.mkdir(parents=True, exist_ok=True)
            if safe_path.exists() and not force:
                continue
            with zf.open(info, "r") as src, open(safe_path, "wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
            extracted_count += 1

    manifest = {
        "source_zip": zip_path.name,
        "zip_size_bytes": zip_path.stat().st_size,
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "extracted_files": extracted_count,
        "skipped_unsafe_paths": skipped_unsafe,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "status": "extracted",
        "zip_path": str(zip_path),
        "target_dir": str(target_dir),
        "extracted_files": extracted_count,
        "skipped_unsafe_paths": skipped_unsafe,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Safely extract DriverGuard AI dataset archives.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=PROJECT_ROOT,
        help="Directory containing archive (5).zip, archive (6).zip, archive (7).zip",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract even if target directory already contains files.",
    )
    args = parser.parse_args()

    print(f"Searching for archives in: {args.source_dir}")
    any_missing = False

    for spec in ARCHIVE_SPECS:
        zip_path = _resolve_zip(args.source_dir, spec["zip_candidates"])
        if zip_path is None:
            print(f"[MISSING] {spec['name']}: none of {spec['zip_candidates']} found in {args.source_dir}")
            any_missing = True
            continue

        result = safe_extract_zip(zip_path, spec["target_dir"], force=args.force)
        print(
            f"[{result['status'].upper()}] {spec['name']} "
            f"({zip_path.name} -> {spec['target_dir']}) | files={result['extracted_files']}"
        )

    if any_missing:
        print(
            "\nNote: Place missing ZIP archives in the project root and re-run "
            "'python scripts/extract_datasets.py' when available."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
