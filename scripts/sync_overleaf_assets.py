"""Prepare Overleaf upload assets for the Week 5 Springer LNCS report.

Copies only the required report figures from results/figures/ into
report_lncs/figures/ and creates report_lncs_overleaf.zip containing ONLY
main.tex, references.bib, and figures/* (strictly excluding docs/ and .env).
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG_SRC = ROOT / "results" / "figures"
REPORT_DIR = ROOT / "report_lncs"
FIG_DST = REPORT_DIR / "figures"
ZIP_OUT = ROOT / "report_lncs_overleaf.zip"

REQUIRED_FIGURES = [
    "fig1_updated_workflow.png",
    "Fig_T1-01_d1_mcc_by_method.pdf",
    "Fig_T1-02_d2_leakage_ladder.pdf",
    "Fig_T1-03_d3_shortcut_sdi.pdf",
    "Fig_T1-04_d2_fair10k_tradeoff.pdf",
    "Fig_T7-01_robustness.pdf",
    "Fig_SHAP_d1_d3_importance.pdf",
]


def main() -> None:
    FIG_DST.mkdir(parents=True, exist_ok=True)
    missing = [name for name in REQUIRED_FIGURES if not (FIG_SRC / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing figures in {FIG_SRC}: {missing}. Run `make results` first."
        )

    for name in REQUIRED_FIGURES:
        shutil.copy2(FIG_SRC / name, FIG_DST / name)
        print(f"[sync] copied {name} -> report_lncs/figures/")

    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ["main.tex", "references.bib"]:
            fpath = REPORT_DIR / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Missing {fpath}")
            zf.write(fpath, arcname=fname)
        for name in REQUIRED_FIGURES:
            zf.write(FIG_DST / name, arcname=f"figures/{name}")

    print(f"[sync] created Overleaf bundle: {ZIP_OUT.name} ({ZIP_OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

