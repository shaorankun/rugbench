"""Run all Phase 2 audited ML experiments (E1, E7, E2, E3, E4, E5) and refresh RESULTS_MANIFEST.csv."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PIPELINE = [
    ("1/6 E1 & E7: D1 midpoint look-ahead audit (A2) & as-of cross-chain", ["scripts/run_e1_d1_asof_audit.py"]),
    ("2/6 E2: D2 5-step inactivity ladder with strict pool-creation tier (A1)", ["scripts/run_e2_d2_pool_creation.py"]),
    ("3/6 E3: D3 fixed SDI (SDI_pi + threshold-free) & 2x2x2 factorial (A3)", ["scripts/run_e3_sdi_audit.py"]),
    ("4/6 E4: D3 source & compiler-era root-cause probe (A3)", ["scripts/run_e4_d3_source_audit.py"]),
    ("5/6 E5: Master audit table & 4 Phase 2 publication figures", ["scripts/build_phase2_master_and_figures.py"]),
    ("6/6 Refresh RESULTS_MANIFEST.csv (R1..R31)", ["scripts/generate_manifest.py"]),
]


def main() -> int:
    for label, args in PIPELINE:
        print(f"\n=== {label} ===")
        res = subprocess.run([sys.executable, *args], cwd=ROOT)
        if res.returncode != 0:
            print(f"[ERROR] Failed at: {label} (exit code {res.returncode})")
            return res.returncode
    print("\n[OK] All Phase 2 audit experiments (E1-E5, E7), figures, and manifest completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

