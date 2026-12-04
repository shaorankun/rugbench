"""
Environment / provenance capture for RugBench experiments.

Writes ``results/tables/env_<tag>.json`` capturing Python, OS, package versions,
git commit/branch, and GPU info, so every result can be traced back to the exact
machine and library versions that produced it.

Use as a library inside pipeline scripts::

    from env_info import save_env
    save_env("tabpfn_d1", extra={"dataset": "d1", "device": "cuda"})

Use from the CLI to record a machine WITHOUT re-running any experiment::

    python src/benchmark/env_info.py --tag d2 --note "ran by Khoa"
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata

PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "xgboost",
    "lightgbm",
    "optuna",
    "joblib",
    "PyYAML",
    "scipy",
    "tabpfn",
    "torch",
    "pydantic",
    "pydantic-settings",
    "huggingface_hub",
    "transformers",
]
OUT_DIR = os.path.join("results", "tables")


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git_info() -> dict:
    info = {"commit": None, "branch": None, "dirty": None}
    try:
        info["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        info["branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
        )
        info["dirty"] = bool(status.strip())
    except Exception:
        pass
    return info


def _gpu_info() -> list | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                gpus.append({"name": parts[0], "memory_total": parts[1], "driver_version": parts[2]})
        return gpus or None
    except Exception:
        return None


def capture_env(extra: dict | None = None) -> dict:
    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "cpu_count": os.cpu_count(),
        "git": _git_info(),
        "packages": {name: _pkg_version(name) for name in PACKAGES},
        "gpu": _gpu_info(),
    }
    if extra:
        env["run"] = extra
    return env


def save_env(tag: str, out_dir: str = OUT_DIR, extra: dict | None = None) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"env_{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(capture_env(extra), f, indent=2)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Capture environment/provenance metadata to results/tables/env_<tag>.json"
    )
    parser.add_argument("--tag", required=True, help="Tag, e.g. d1, d2, d3, tune_d1")
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--note", default=None)
    args = parser.parse_args()

    extra = {"note": args.note} if args.note else None
    path = save_env(args.tag, out_dir=args.out_dir, extra=extra)
    print(f"[env] wrote {path}")


if __name__ == "__main__":
    main()
