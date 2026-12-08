"""Export all Step 5 ML experiment outputs into standardized Week 5 long-format CSVs.

Outputs in results/raw/ follow the exact schema of IS355 Week 5 Requirements (Part 4c):
  scenario_id, hypothesis, method, config_id, seed, fold, metric, value,
  dataset, split, git_commit, run_date, machine, [setting]

Never modifies or fabricates missing runs: for T1-04 TabPFN, eval_d2_tabpfn.json
recorded 5-seed summary statistics while preds_d2_noleak_fair10k_tabpfn.csv recorded
mean probabilities across the 5 seeds, so per-seed rows are only written for methods
with observed per-seed runs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "results" / "raw"
TABLES_DIR = ROOT / "results" / "tables"
PARAMS_DIR = ROOT / "artifacts" / "params"
DATA_DIR = ROOT / "data" / "processed"

SEEDS = [0, 1, 2, 3, 4]
METRICS = ["mcc", "f1", "pr_auc", "roc_auc", "precision", "recall"]


def load_env_meta(tag: str) -> tuple[str, str, str]:
    """Return (short_commit, run_date, machine_desc) from results/tables/env_<tag>.json."""
    path = TABLES_DIR / f"env_{tag}.json"
    if not path.exists():
        return "unknown", "unknown", "unknown"
    with open(path, "r", encoding="utf-8") as f:
        env = json.load(f)
    commit = (env.get("git", {}).get("commit") or "unknown")[:7]
    run_date = (env.get("timestamp_utc") or "unknown")[:10]
    gpus = env.get("gpu") or []
    gpu_name = gpus[0]["name"] if gpus else "CPU"
    py_ver = env.get("python", {}).get("version", "?")
    machine = f"Py{py_ver}/{gpu_name}"
    return commit, run_date, machine


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.50) -> dict[str, float]:
    preds = (probs >= thr).astype(int)
    has_both = len(np.unique(y_true)) > 1
    return {
        "mcc": float(matthews_corrcoef(y_true, preds)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probs)) if has_both else 0.0,
        "roc_auc": float(roc_auc_score(y_true, probs)) if has_both else 0.0,
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
    }


def make_row(
    scenario_id: str,
    hypothesis: str,
    method: str,
    config_id: str,
    seed: int,
    fold: int | str,
    metric: str,
    value: float,
    dataset: str,
    split: str,
    commit: str,
    run_date: str,
    machine: str,
    setting: str,
) -> dict:
    return {
        "scenario_id": scenario_id,
        "hypothesis": hypothesis,
        "method": method,
        "config_id": config_id,
        "seed": seed,
        "fold": fold,
        "metric": metric,
        "value": round(float(value), 6),
        "dataset": dataset,
        "split": split,
        "git_commit": commit,
        "run_date": run_date,
        "machine": machine,
        "setting": setting,
    }


def export_t1_01(env_d1: tuple, env_repro: tuple) -> None:
    rows = []
    c1, d1, m1 = env_d1
    cr, dr, mr = env_repro

    # 1. Tuned models on temporal 80/20 split (from preds_d1_*.csv)
    for method in ["lr", "rf", "xgb", "lgbm", "tabpfn"]:
        df_p = pd.read_csv(TABLES_DIR / f"preds_d1_{method}.csv")
        y = df_p["y_true"].to_numpy()
        for s in SEEDS:
            mets = compute_binary_metrics(y, df_p[f"p_seed_{s}"].to_numpy(), thr=0.50)
            for k, v in mets.items():
                rows.append(make_row(
                    "T1-01", "H1", method, "T1-01", s, "none", k, v,
                    "D1_TM_RugPull", "temporal_80_20", c1, d1, m1, "tuned_temporal",
                ))

    # 2. Untuned temporal baselines (from preds_d1_untuned_*.csv)
    for method in ["lr", "rf", "xgb", "lgbm"]:
        df_p = pd.read_csv(TABLES_DIR / f"preds_d1_untuned_{method}.csv")
        y = df_p["y_true"].to_numpy()
        for s in SEEDS:
            mets = compute_binary_metrics(y, df_p[f"p_seed_{s}"].to_numpy(), thr=0.50)
            for k, v in mets.items():
                rows.append(make_row(
                    "T1-01", "H1", f"{method}_untuned", "T1-01", s, "none", k, v,
                    "D1_TM_RugPull", "temporal_80_20", cr, dr, mr, "untuned_temporal",
                ))

    # 3. Untuned random 80/20 baselines (from repro_d1_runs.csv)
    df_rep = pd.read_csv(TABLES_DIR / "repro_d1_runs.csv")
    df_rand = df_rep[df_rep["setting"] == "d1_untuned_random_80_20"]
    for _, r in df_rand.iterrows():
        for k in METRICS:
            rows.append(make_row(
                "T1-01", "H1", f"{r['method']}_untuned_rand", "T1-01", int(r["seed"]), "none", k, r[k],
                "D1_TM_RugPull", "random_80_20", cr, dr, mr, "untuned_random_80_20",
            ))

    out = pd.DataFrame(rows)
    out.to_csv(RAW_DIR / "T1-01_runs.csv", index=False)
    print(f"[raw] wrote T1-01_runs.csv ({len(out)} rows)")


def export_t1_02(env_d2: tuple, env_repro: tuple) -> None:
    rows = []
    c2, d2, m2 = env_d2
    cr, dr, mr = env_repro

    df_rep = pd.read_csv(TABLES_DIR / "repro_d2_runs.csv")
    for _, r in df_rep.iterrows():
        split_name = "repro_2022_to_2021" if "2022_to_2021" in r["setting"] else "forward_2021_2023_to_2024"
        for k in METRICS:
            rows.append(make_row(
                "T1-02", "H2", r["method"], "T1-02", int(r["seed"]), "none", k, r[k],
                "D2_SolRPDS", split_name, cr, dr, mr, r["setting"],
            ))

    df_seed = pd.read_csv(TABLES_DIR / "d2_seed_runs.csv")
    for setting in ["forward_orig", "forward_noleak"]:
        sub = df_seed[df_seed["setting"] == setting]
        for _, r in sub.iterrows():
            for k in METRICS:
                rows.append(make_row(
                    "T1-02", "H2", r["method"], "T1-02", int(r["seed"]), "none", k, r[k],
                    "D2_SolRPDS", "forward_2021_2023_to_2024", c2, d2, m2, setting,
                ))

    out = pd.DataFrame(rows)
    out.to_csv(RAW_DIR / "T1-02_runs.csv", index=False)
    print(f"[raw] wrote T1-02_runs.csv ({len(out)} rows)")


def export_t1_03(env_d3: tuple, env_repro: tuple) -> None:
    rows = []
    c3, d3, m3 = env_d3
    cr, dr, mr = env_repro

    df_cpu = pd.read_csv(TABLES_DIR / "d3_fold_runs.csv")
    df_tab = pd.read_csv(TABLES_DIR / "d3_fold_runs_tabpfn.csv")
    df_cg = pd.concat([df_cpu, df_tab], ignore_index=True)
    df_cg = df_cg[df_cg["setting"].isin(["all", "era_only", "no_era", "same_era_bzzr0"])]

    for _, r in df_cg.iterrows():
        for k in METRICS:
            rows.append(make_row(
                "T1-03", "H3", r["method"], "T1-03", int(r["seed"]), int(r["fold"]), k, r[k],
                "D3_RPHunter", "stratified_group_kfold_5x5", c3, d3, m3, r["setting"],
            ))

    df_rand = pd.read_csv(TABLES_DIR / "repro_d3_fold_runs.csv")
    for _, r in df_rand.iterrows():
        for k in METRICS:
            rows.append(make_row(
                "T1-03", "H3", r["method"], "T1-03", int(r["seed"]), int(r["fold"]), k, r[k],
                "D3_RPHunter", "random_stratified_kfold_5x5", cr, dr, mr, r["setting"],
            ))

    out = pd.DataFrame(rows)
    out.to_csv(RAW_DIR / "T1-03_runs.csv", index=False)
    print(f"[raw] wrote T1-03_runs.csv ({len(out)} rows)")


def export_t1_04(env_d2: tuple) -> None:
    rows = []
    c2, d2, m2 = env_d2

    for method in ["lr", "rf", "xgb", "lgbm"]:
        df_p = pd.read_csv(TABLES_DIR / f"preds_d2_noleak_fair10k_{method}.csv")
        y = df_p["y_true"].to_numpy()
        for s in SEEDS:
            mets = compute_binary_metrics(y, df_p[f"p_seed_{s}"].to_numpy(), thr=0.50)
            for k, v in mets.items():
                rows.append(make_row(
                    "T1-04", "H1", method, "T1-04", s, "none", k, v,
                    "D2_SolRPDS_noleak", "fair_10k_to_2024", c2, d2, m2, "fair_10k_noleak",
                ))

    out = pd.DataFrame(rows)
    out.to_csv(RAW_DIR / "T1-04_runs.csv", index=False)
    print(
        f"[raw] wrote T1-04_runs.csv ({len(out)} rows for lr/rf/xgb/lgbm; "
        "tabpfn 5-seed summary read directly from eval_d2_tabpfn.json)"
    )


def export_t2_01(env_d1: tuple) -> None:
    rows = []
    c1, d1, m1 = env_d1

    with open(PARAMS_DIR / "d1_tuning_summary.json", "r", encoding="utf-8") as f:
        tune_sum = json.load(f)
    with open(TABLES_DIR / "eval_d1_tabpfn.json", "r", encoding="utf-8") as f:
        tab_eval = json.load(f)

    # Validation threshold study (single split, seed=0)
    val_sources = {m: tune_sum[m]["threshold_study_on_val"] for m in ["lr", "rf", "xgb", "lgbm"]}
    val_sources["tabpfn"] = tab_eval["threshold_study_on_val"]

    val_opt_thr = {}
    for method, tinfo in val_sources.items():
        val_opt_thr[method] = float(tinfo["val_optimal"]["threshold"])
        for tag, setting_name in [("val_at_0_50", "val_thr_0.50"), ("val_at_0_70", "val_thr_0.70"), ("val_optimal", "val_thr_opt")]:
            d = tinfo[tag]
            for k in ["mcc", "f1", "precision", "recall"]:
                rows.append(make_row(
                    "T2-01", "I4", method, "T2-01", 0, "val", k, d[k],
                    "D1_TM_RugPull", "val_160", c1, d1, m1, f"{setting_name} (thr={d['threshold']:.2f})",
                ))

    # Test threshold study across 5 seeds from preds_d1_*.csv
    for method in ["lr", "rf", "xgb", "lgbm", "tabpfn"]:
        df_p = pd.read_csv(TABLES_DIR / f"preds_d1_{method}.csv")
        y = df_p["y_true"].to_numpy()
        for thr, label_tag in [(0.50, "test_thr_0.50"), (0.70, "test_thr_0.70"), (val_opt_thr[method], "test_thr_val_opt")]:
            for s in SEEDS:
                mets = compute_binary_metrics(y, df_p[f"p_seed_{s}"].to_numpy(), thr=thr)
                for k in ["mcc", "f1", "precision", "recall"]:
                    rows.append(make_row(
                        "T2-01", "I4", method, "T2-01", s, "test", k, mets[k],
                        "D1_TM_RugPull", "test_200", c1, d1, m1, f"{label_tag} (thr={thr:.2f})",
                    ))

    out = pd.DataFrame(rows)
    out.to_csv(RAW_DIR / "T2-01_threshold.csv", index=False)
    print(f"[raw] wrote T2-01_threshold.csv ({len(out)} rows)")


def export_t2_02(env_d3: tuple) -> None:
    rows = []
    c3, d3, m3 = env_d3
    df_cpu = pd.read_csv(TABLES_DIR / "d3_fold_runs.csv")
    df_tab = pd.read_csv(TABLES_DIR / "d3_fold_runs_tabpfn.csv")
    df_all = pd.concat([df_cpu, df_tab], ignore_index=True)
    df_sub = df_all[df_all["setting"].isin(["all", "sensitivity_no_conflict"])]

    for _, r in df_sub.iterrows():
        for k in METRICS:
            rows.append(make_row(
                "T2-02", "H3", r["method"], "T2-02", int(r["seed"]), int(r["fold"]), k, r[k],
                "D3_RPHunter", "stratified_group_kfold_5x5", c3, d3, m3, r["setting"],
            ))

    out = pd.DataFrame(rows)
    out.to_csv(RAW_DIR / "T2-02_runs.csv", index=False)
    print(f"[raw] wrote T2-02_runs.csv ({len(out)} rows)")


def export_t2_03(env_d2: tuple) -> None:
    rows = []
    c2, d2, m2 = env_d2
    df_seed = pd.read_csv(TABLES_DIR / "d2_seed_runs.csv")
    sub = df_seed[df_seed["setting"].isin(["forward_noleak", "forward_noleak_unseen_mint", "forward_noleak_non_quote"])]

    for _, r in sub.iterrows():
        for k in METRICS:
            rows.append(make_row(
                "T2-03", "H2", r["method"], "T2-03", int(r["seed"]), "none", k, r[k],
                "D2_SolRPDS_noleak", r["setting"], c2, d2, m2, r["setting"],
            ))

    out = pd.DataFrame(rows)
    out.to_csv(RAW_DIR / "T2-03_runs.csv", index=False)
    print(f"[raw] wrote T2-03_runs.csv ({len(out)} rows)")


def export_t7_01(env_d2: tuple) -> None:
    rows = []
    c2, d2, m2 = env_d2
    df_seed = pd.read_csv(TABLES_DIR / "d2_seed_runs.csv")
    sub = df_seed[df_seed["setting"].isin(["temporal_drift_t7_2023", "temporal_drift_t7_2024"])]

    for _, r in sub.iterrows():
        yr = "test_2023" if "2023" in r["setting"] else "test_2024"
        for k in METRICS:
            rows.append(make_row(
                "T7-01", "H4", r["method"], "T7-01", int(r["seed"]), "none", k, r[k],
                "D2_SolRPDS_noleak", f"drift_2021_2022_to_{yr}", c2, d2, m2, r["setting"],
            ))

    out = pd.DataFrame(rows)
    out.to_csv(RAW_DIR / "T7-01_runs.csv", index=False)
    print(f"[raw] wrote T7-01_runs.csv ({len(out)} rows)")


def export_t7_02(env_d1: tuple) -> None:
    rows = []
    c1, d1, m1 = env_d1
    df_feat = pd.read_csv(DATA_DIR / "features_d1.csv")[["row_id", "chain_eth", "chain_bsc"]]

    for method in ["lr", "rf", "xgb", "lgbm", "tabpfn"]:
        df_p = pd.read_csv(TABLES_DIR / f"preds_d1_{method}.csv").merge(df_feat, on="row_id", how="left")
        for chain_name, mask_col in [("ETH", "chain_eth"), ("BSC", "chain_bsc")]:
            sub = df_p[df_p[mask_col] == 1]
            y = sub["y_true"].to_numpy()
            for s in SEEDS:
                mets = compute_binary_metrics(y, sub[f"p_seed_{s}"].to_numpy(), thr=0.50)
                for k, v in mets.items():
                    rows.append(make_row(
                        "T7-02", "H1", method, "T7-02", s, "none", k, v,
                        "D1_TM_RugPull", f"temporal_test_{chain_name}", c1, d1, m1, chain_name,
                    ))

    out = pd.DataFrame(rows)
    out.to_csv(RAW_DIR / "T7-02_runs.csv", index=False)
    print(f"[raw] wrote T7-02_runs.csv ({len(out)} rows)")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    env_d1 = load_env_meta("d1")
    env_d2 = load_env_meta("d2")
    env_d3 = load_env_meta("d3")
    env_repro = load_env_meta("repro_baselines")

    export_t1_01(env_d1, env_repro)
    export_t1_02(env_d2, env_repro)
    export_t1_03(env_d3, env_repro)
    export_t1_04(env_d2)
    export_t2_01(env_d1)
    export_t2_02(env_d3)
    export_t2_03(env_d2)
    export_t7_01(env_d2)
    export_t7_02(env_d1)
    print("[raw] all Week 5 raw files exported cleanly.")


if __name__ == "__main__":
    main()

