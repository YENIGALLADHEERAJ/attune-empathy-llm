"""Per-run logging: config, seed, data version and code version go to runs/<run_id>/config.json."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
MANIFEST = ROOT / "data" / "processed" / "manifest.json"


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def data_version() -> str:
    """Short hash of the data manifest; changes whenever the built dataset changes."""
    if not MANIFEST.exists():
        return "missing"
    return hashlib.sha256(MANIFEST.read_bytes()).hexdigest()[:12]


def start_run(run_id: str, config: dict[str, Any], seed: int) -> Path:
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    record = {**config, "seed": seed, "data_version": data_version(), "code_version": _git_head()}
    (run_dir / "config.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return run_dir


def write_metrics(run_dir: Path, metrics: dict[str, Any]) -> None:
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
