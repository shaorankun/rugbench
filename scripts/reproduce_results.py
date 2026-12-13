"""One-command regeneration of all Week 5 raw exports, statistical tables, SHAP/error analysis, figures, and manifest."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PIPELINE = [
    ("1/6 Export standardized ML raw files (results/raw/)", ["scripts/export_week5_raw.py"]),
    ("2/6 Export standardized on-chain raw & T5/T6 summary", ["scripts/export_onchain_raw.py"]),
    ("3/6 Build statistical tables & hypothesis verdicts", ["scripts/build_week5_tables.py"]),
    ("4/6 Run exact TreeSHAP & error analysis", ["scripts/run_shap_and_errors.py"]),
    ("5/6 Generate paper-ready figures (PDF + 300 DPI PNG)", ["scripts/make_paper_figures.py"]),
    ("6/6 Generate RESULTS_MANIFEST.csv", ["scripts/generate_manifest.py"]),
]


def main() -> int:
    for label, args in PIPELINE:
        print(f"\n=== {label} ===")
        res = subprocess.run([sys.executable, *args], cwd=ROOT)
        if res.returncode != 0:
            print(f"[ERROR] Failed at: {label} (exit code {res.returncode})")
            return res.returncode
    print("\n[OK] All Week 5 Step 6 results regenerated cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

