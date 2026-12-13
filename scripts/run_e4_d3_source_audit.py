"""Experiment E4: D3 (RPHunter) Negative-Class Source & Compiler-Era Root-Cause Audit (A3).

Proves WHY the D3 compiler-era shortcut exists by linking the two asymmetric data sources:
  - Source 0 (Benign, label=0, n=1,675): TokenScout famous/listed Ethereum tokens up to 2023-02-28
  - Source 1 (Rug,    label=1, n=645 raw / 636 clean): Multi-chain security-firm incident reports up to 2024-05

Because `source` and `label` are structurally 1-to-1 identical in RPHunter, E4 quantifies:
  1. Exact compiler metadata (`bzzr0`, `bzzr1`, `ipfs`, `no_metadata`) and embedded `solc`
     version (`0.5`..`0.8`) distribution by source across all 2,320 tokens.
  2. Clone-grouped 5x5 CV source-probe models comparing three feature subsets (with clone-group
     cluster bootstrap 95% CIs):
       - `era_only` (24 compiler-era flags only, zero contract logic)
       - `no_era_opcodes` (161 size+selector+opcode features without metadata flags)
       - `selectors_only` (12 semantic DeFi risk selector groups only: mint/pause/blacklist/fee/drain)

Outputs:
  - results/tables/source_probe.csv
  - results/tables/Tab_E4_d3_source_era.{csv,tex}
  - results/processed/e4_d3_source_summary.json
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "benchmark"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_e3_sdi_audit import run_cv_oof  # noqa: E402
from stats_utils import cluster_bootstrap_ci, fmt_ci  # noqa: E402
from train_eval import load_tuned_params  # noqa: E402
from tune_models import TUNABLE_METHODS  # noqa: E402

DATA_ALL = ROOT / "data" / "processed" / "d3_features.csv"
DATA_CLEAN = ROOT / "data" / "processed" / "d3_features_clean.csv"
GROUPS_JSON = ROOT / "data" / "processed" / "d3_features_groups.json"
SPLITS_JSON = ROOT / "artifacts" / "splits" / "d3_splits.json"
TABLES_DIR = ROOT / "results" / "tables"
PROC_DIR = ROOT / "results" / "processed"

METHOD_LABELS = {"lr": "LR", "rf": "RF", "xgb": "XGBoost", "lgbm": "LightGBM"}


def classify_metadata(df: pd.DataFrame) -> pd.Series:
    cats = []
    for _, r in df.iterrows():
        if r["era_old_meta_bzzr0"] == 1:
            cats.append("bzzr0 (Solc 0.4-0.5.8)")
        elif r["era_old_meta_bzzr1"] == 1:
            cats.append("bzzr1 (Solc 0.5.9-0.5.17)")
        elif r["era_new_meta_ipfs"] == 1:
            cats.append("ipfs (Solc >= 0.6)")
        elif r["era_has_metadata"] == 1:
            cats.append("other_meta")
        else:
            cats.append("no_metadata")
    return pd.Series(cats, index=df.index)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_csv(DATA_ALL)
    df_clean = pd.read_csv(DATA_CLEAN)
    with open(GROUPS_JSON, "r", encoding="utf-8") as f:
        fg = json.load(f)["feature_groups"]
    with open(SPLITS_JSON, "r", encoding="utf-8") as f:
        sp = json.load(f)

    # 1. Compiler-era distribution across all 2,320 tokens by source (TokenScout vs Security Reports)
    df_all["meta_cat"] = classify_metadata(df_all)
    meta_order = [
        "bzzr0 (Solc 0.4-0.5.8)",
        "bzzr1 (Solc 0.5.9-0.5.17)",
        "ipfs (Solc >= 0.6)",
        "other_meta",
        "no_metadata",
    ]
    dist_rows = []
    n_ben_tot = int((df_all["label"] == 0).sum())
    n_rug_tot = int((df_all["label"] == 1).sum())
    for cat in meta_order:
        nb = int(((df_all["meta_cat"] == cat) & (df_all["label"] == 0)).sum())
        nr = int(((df_all["meta_cat"] == cat) & (df_all["label"] == 1)).sum())
        tot = nb + nr
        dist_rows.append({
            "Metadata Era": cat,
            "TokenScout Benign (n=1,675)": f"{nb} ({nb / n_ben_tot * 100:.1f}%)",
            "Security-Report Rug (n=645)": f"{nr} ({nr / n_rug_tot * 100:.1f}%)",
            "Rug Purity (%)": f"{(nr / tot * 100):.1f}%" if tot > 0 else "--",
            "n_benign": nb,
            "n_rug": nr,
        })

    # Embedded solc version distribution
    solc_summary = {}
    for ver, col in [("0.5", "era_solc_0_5"), ("0.6", "era_solc_0_6"), ("0.7", "era_solc_0_7"), ("0.8", "era_solc_0_8")]:
        nb = int(((df_all[col] == 1) & (df_all["label"] == 0)).sum())
        nr = int(((df_all[col] == 1) & (df_all["label"] == 1)).sum())
        solc_summary[ver] = {"benign_0": nb, "rug_1": nr}
    nb_any_solc = sum(v["benign_0"] for v in solc_summary.values())
    nr_any_solc = sum(v["rug_1"] for v in solc_summary.values())
    solc_summary["legacy_no_solc_tag"] = {
        "benign_0": n_ben_tot - nb_any_solc,
        "rug_1": n_rug_tot - nr_any_solc,
    }

    # 2. Clone-grouped source probe models (era_only vs no_era_opcodes vs selectors_only)
    y_c = df_clean["label"].to_numpy(dtype=int)
    g_c = df_clean["dup_group"].to_numpy(dtype=int)
    tuned_params = {m: load_tuned_params("d3_all", m)["best_params"] for m in TUNABLE_METHODS}

    probe_configs = [
        ("era_only", fg["era"], "24 compiler-era flags only (zero contract logic)"),
        ("no_era_opcodes", fg["size"] + fg["selector"] + fg["opcode"], "161 size+selector+opcode features (implicit compiler opcodes remain)"),
        ("selectors_only", fg["selector"], "12 semantic DeFi risk function selector groups only"),
    ]

    probe_rows = []
    probe_json = {}
    for pname, cols, desc in probe_configs:
        print(f"[E4] Running clone-grouped source probe `{pname}` ({len(cols)} features)...")
        X_p = df_clean[cols].to_numpy(dtype=float)
        probe_json[pname] = {"n_features": len(cols), "description": desc, "methods": {}}
        for method in TUNABLE_METHODS:
            p_oof, _ = run_cv_oof(
                X_p, y_c, g_c, split_mode="clone_grouped", method=method,
                params=tuned_params[method], precomputed_folds=sp["cv_folds_by_seed"],
            )
            mcc_v, mcc_lo, mcc_hi = cluster_bootstrap_ci(y_c, p_oof, g_c, "mcc", n_resamples=1000)
            f1_v, f1_lo, f1_hi = cluster_bootstrap_ci(y_c, p_oof, g_c, "f1", n_resamples=1000)
            roc_v, roc_lo, roc_hi = cluster_bootstrap_ci(y_c, p_oof, g_c, "roc_auc", n_resamples=1000)
            apl_v, apl_lo, apl_hi = cluster_bootstrap_ci(y_c, p_oof, g_c, "ap_lift", n_resamples=1000)

            probe_json[pname]["methods"][method] = {
                "mcc": round(mcc_v, 4), "mcc_ci95": [round(mcc_lo, 4), round(mcc_hi, 4)],
                "f1": round(f1_v, 4), "f1_ci95": [round(f1_lo, 4), round(f1_hi, 4)],
                "roc_auc": round(roc_v, 4), "roc_ci95": [round(roc_lo, 4), round(roc_hi, 4)],
                "ap_lift": round(apl_v, 4), "ap_lift_ci95": [round(apl_lo, 4), round(apl_hi, 4)],
            }
            probe_rows.append({
                "probe_feature_set": pname,
                "n_features": len(cols),
                "method": METHOD_LABELS[method],
                "target_note": "source_1(SecurityReports)_vs_source_0(TokenScout) [1-to-1 with label]",
                "n_tokens": int(len(y_c)),
                "n_clone_groups": int(len(np.unique(g_c))),
                "MCC [95% Clust CI]": fmt_ci(mcc_v, mcc_lo, mcc_hi),
                "F1 [95% Clust CI]": fmt_ci(f1_v, f1_lo, f1_hi),
                "ROC-AUC [95% CI]": fmt_ci(roc_v, roc_lo, roc_hi),
                "AP_lift [95% CI]": fmt_ci(apl_v, apl_lo, apl_hi),
            })

    df_probe = pd.DataFrame(probe_rows)
    df_probe.to_csv(TABLES_DIR / "source_probe.csv", index=False)

    df_dist = pd.DataFrame(dist_rows)[["Metadata Era", "TokenScout Benign (n=1,675)", "Security-Report Rug (n=645)", "Rug Purity (%)"]]
    df_dist.to_csv(TABLES_DIR / "Tab_E4_d3_source_era.csv", index=False)
    with open(TABLES_DIR / "Tab_E4_d3_source_era.tex", "w", encoding="utf-8") as f:
        f.write(
            df_dist.to_latex(
                index=False,
                escape=True,
                caption=(
                    "E4: Compiler metadata distribution across RPHunter sources (n=2,320 tokens): "
                    "TokenScout benign (up to 2023-02) vs. security-report rug pulls (up to 2024-05)."
                ),
                label="tab:e4_d3_source_era",
            )
        )

    summary = {
        "n_raw": int(len(df_all)),
        "n_clean": int(len(df_clean)),
        "structural_equivalence": "In RPHunter, benign (label=0) is 100% TokenScout and rug (label=1) is 100% security incident reports.",
        "metadata_distribution": dist_rows,
        "solc_version_distribution": solc_summary,
        "source_probe": probe_json,
    }
    with open(PROC_DIR / "e4_d3_source_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[E4] wrote source_probe.csv ({len(df_probe)} rows), Tab_E4_d3_source_era.csv/.tex, e4_d3_source_summary.json")


if __name__ == "__main__":
    main()

