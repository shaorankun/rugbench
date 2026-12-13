"""Experiments E1 & E7: D1 (TM-RugPull) Midpoint Look-Ahead Audit (A2) & As-Of Cross-Chain Generalization.

Implements Section 3.1 / Table 1 (E1 & E7) of lecturer feedback:
  E1 compares 5 controlled feature configurations on the exact frozen temporal split
  (train=640, val=160, train_full=800 -> test=200; 50 Optuna TPE trials on val, 5 seeds):
    (a) midpoint_full         : Canonical 33-feature Week 5 predictions (reused verbatim from preds_d1_*.csv)
    (b) asof_day1             : 21 features knowable by launch/day-1 (15 chain/type + first_deposits + 3 google_*_day1 + has_website/has_x)
    (b2) asof_day1_no_links   : 19 features (drops has_website/has_x to eliminate post-rug URL takedown leakage)
    (b3) asof_strict_t0       : 15 launch-block chain/consensus metadata features only
    (c) rate_normalized       : Replaces cumulative counts (n_transactions, google_*_mid) with per-day rates divided by midpoint window length
    (d) window_only_probe     : Single feature = midpoint_window_days (directly measures A2 label leakage in window length!)

  E7 evaluates ETH vs BSC performance (and ETH<->BSC cross-chain transfer) under the clean `asof_day1`
  and `asof_day1_no_links` protocols vs `midpoint_full`.

Outputs:
  - results/raw/E1_d1_asof_runs.csv
  - results/raw/E7_d1_crosschain_asof.csv
  - results/tables/Tab_E1_d1_midpoint_audit.{csv,tex}
  - results/tables/Tab_E7_d1_crosschain_asof.{csv,tex}
  - results/processed/e1_d1_asof_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import matthews_corrcoef

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "benchmark"))
sys.path.insert(0, str(ROOT / "scripts"))

from stats_utils import (  # noqa: E402
    compute_extended_metrics,
    fmt_ci,
    item_bootstrap_ci,
    paired_item_bootstrap_diff,
)
from tune_models import TUNABLE_METHODS, build_pipeline, suggest_params  # noqa: E402

RAW_D1 = ROOT / "data" / "raw" / "d1_tm_rugpull" / "dataset.xlsx"
ASOF_CSV = ROOT / "data" / "asof_D1.csv"
FEAT_CSV = ROOT / "data" / "processed" / "features_d1.csv"
SPLITS_JSON = ROOT / "artifacts" / "splits" / "d1_splits.json"
TABLES_DIR = ROOT / "results" / "tables"
RAW_DIR = ROOT / "results" / "raw"
PROC_DIR = ROOT / "results" / "processed"

SEEDS = [0, 1, 2, 3, 4]
METHOD_LABELS = {"lr": "LR", "rf": "RF", "xgb": "XGBoost", "lgbm": "LightGBM", "tabpfn": "TabPFN"}


def load_window_days() -> tuple[np.ndarray, np.ndarray]:
    """Return (duration_days, midpoint_days) aligned with features_d1.csv row order."""
    df_raw = pd.read_excel(RAW_D1)
    df_raw.columns = [str(c).strip() for c in df_raw.columns]
    start_dt = pd.to_datetime(df_raw["project starting date"], errors="coerce")
    end_dt = pd.to_datetime(df_raw["project end date"], errors="coerce")
    dur = (end_dt - start_dt).dt.total_seconds().to_numpy(dtype=float) / 86400.0
    mid = dur / 2.0
    return dur, mid


def tune_and_eval_config(
    X_all: np.ndarray,
    y_all: np.ndarray,
    sp: dict,
    n_trials: int = 50,
    include_tabpfn: bool = True,
) -> dict[str, dict]:
    """Tune 4 CPU models with 50 Optuna TPE trials on (train, val), refit on train_full x 5 seeds."""
    tr_idx = sp["train_idx"]
    val_idx = sp["val_idx"]
    trf_idx = sp["train_full_idx"]
    te_idx = sp["test_idx"]

    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    X_trf, y_trf = X_all[trf_idx], y_all[trf_idx]
    X_te, y_te = X_all[te_idx], y_all[te_idx]

    pw_tr = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    pw_trf = float((y_trf == 0).sum() / max((y_trf == 1).sum(), 1))

    out = {}
    for method in TUNABLE_METHODS:
        # Default baseline on val
        def_pipe = build_pipeline(method, {}, seed=0, pos_weight=pw_tr)
        def_pipe.fit(X_tr, y_tr)
        def_val_mcc = float(matthews_corrcoef(y_val, (def_pipe.predict_proba(X_val)[:, 1] >= 0.5).astype(int)))

        def objective(trial: optuna.Trial) -> float:
            params = suggest_params(trial, method)
            pipe = build_pipeline(method, params, seed=0, pos_weight=pw_tr)
            pipe.fit(X_tr, y_tr)
            probs = pipe.predict_proba(X_val)[:, 1]
            return float(matthews_corrcoef(y_val, (probs >= 0.5).astype(int)))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        best_params = {} if def_val_mcc > study.best_value else study.best_params

        seed_probs = []
        for s in SEEDS:
            pipe = build_pipeline(method, best_params, seed=s, pos_weight=pw_trf)
            pipe.fit(X_trf, y_trf)
            seed_probs.append(pipe.predict_proba(X_te)[:, 1])

        probs_mat = np.vstack(seed_probs)  # (5, n_test)
        out[method] = {
            "best_params": best_params,
            "probs_by_seed": probs_mat,
            "probs_mean": probs_mat.mean(axis=0),
            "y_test": y_te,
        }

    if include_tabpfn:
        try:
            from run_tabpfn import fit_predict_chunked, get_device

            device = get_device("auto")
            seed_probs = []
            for s in SEEDS:
                p = fit_predict_chunked(X_trf, y_trf, X_te, device=device, seed=s, chunk_size=2000)
                seed_probs.append(p)
            probs_mat = np.vstack(seed_probs)
            out["tabpfn"] = {
                "best_params": {"device": device},
                "probs_by_seed": probs_mat,
                "probs_mean": probs_mat.mean(axis=0),
                "y_test": y_te,
            }
        except Exception as exc:
            print(f"  [warn] TabPFN skipped ({exc})")

    return out


def load_canonical_midpoint_preds(y_te: np.ndarray) -> dict[str, dict]:
    """Reuse exact canonical Week 5 preds_d1_*.csv for config (a) midpoint_full."""
    out = {}
    for method in ["lr", "rf", "xgb", "lgbm", "tabpfn"]:
        p_csv = TABLES_DIR / f"preds_d1_{method}.csv"
        if not p_csv.exists():
            continue
        df_p = pd.read_csv(p_csv)
        probs_mat = np.vstack([df_p[f"p_seed_{s}"].to_numpy(dtype=float) for s in SEEDS])
        out[method] = {
            "best_params": "canonical_v1.0-report",
            "probs_by_seed": probs_mat,
            "probs_mean": probs_mat.mean(axis=0),
            "y_test": df_p["y_true"].to_numpy(dtype=int),
        }
    return out


def run_cross_chain_e7(
    df: pd.DataFrame,
    X_asof: np.ndarray,
    asof_results: dict[str, dict],
    midpoint_results: dict[str, dict],
    sp: dict,
    n_trials: int = 50,
) -> pd.DataFrame:
    """E7: Stratified test performance (ETH vs BSC) + genuine transfer (train ETH->test BSC & vice versa)."""
    te_idx = sp["test_idx"]
    df_te = df.loc[te_idx].reset_index(drop=True)
    y_all = df["label"].to_numpy(dtype=int)

    raw_rows = []
    tab_rows = []

    # Part A: Temporal test stratified by chain (ETH n=120 vs BSC n=69), midpoint_full vs asof_day1
    for cfg_name, res_dict in [("midpoint_full", midpoint_results), ("asof_day1", asof_results)]:
        for chain_name, col in [("ETH", "chain_eth"), ("BSC", "chain_bsc")]:
            mask = (df_te[col].to_numpy() == 1)
            for method, r in res_dict.items():
                y_sub = r["y_test"][mask]
                pm_sub = r["probs_mean"][mask]
                for s in SEEDS:
                    ms = compute_extended_metrics(y_sub, r["probs_by_seed"][s][mask])
                    for k in ["mcc", "f1", "roc_auc", "pr_auc", "ap_lift", "pr_auc_benign"]:
                        raw_rows.append({
                            "scenario_id": "E7",
                            "hypothesis": "RQ3",
                            "method": method,
                            "config_id": f"E7_{cfg_name}",
                            "seed": s,
                            "fold": "none",
                            "metric": k,
                            "value": round(ms[k], 6),
                            "dataset": "D1_TM_RugPull",
                            "split": f"temporal_test_{chain_name}",
                            "setting": f"{cfg_name}_{chain_name}",
                        })
                m_mcc, lo_m, hi_m = item_bootstrap_ci(y_sub, pm_sub, "mcc")
                m_roc, lo_r, hi_r = item_bootstrap_ci(y_sub, pm_sub, "roc_auc")
                m_apl, lo_a, hi_a = item_bootstrap_ci(y_sub, pm_sub, "ap_lift")
                tab_rows.append({
                    "Experiment": f"Temporal test ({chain_name}, n={int(mask.sum())})",
                    "Config": cfg_name,
                    "Method": METHOD_LABELS.get(method, method),
                    "MCC [95% Boot CI]": fmt_ci(m_mcc, lo_m, hi_m),
                    "ROC-AUC [95% CI]": fmt_ci(m_roc, lo_r, hi_r),
                    "AP_lift [95% CI]": fmt_ci(m_apl, lo_a, hi_a),
                    "Pos Rate": round(float(y_sub.mean()), 3),
                })

    # Part B: Genuine cross-chain transfer (train ETH -> test BSC, and train BSC -> test ETH) under asof_day1
    # Remove chain one-hot cols so models transfer via non-chain day-1 signals only
    asof_df = pd.read_csv(ASOF_CSV)
    transfer_cols = [
        c for c in asof_df.loc[asof_df["include_in_day1_asof"] == "yes", "feature_name"].tolist()
        if not c.startswith("chain_")
    ]
    X_trans = df[transfer_cols].to_numpy(dtype=float)

    for src_chain, src_col, dst_chain, dst_col in [
        ("ETH", "chain_eth", "BSC", "chain_bsc"),
        ("BSC", "chain_bsc", "ETH", "chain_eth"),
    ]:
        src_idx = np.flatnonzero(df[src_col].to_numpy() == 1)
        dst_idx = np.flatnonzero(df[dst_col].to_numpy() == 1)
        X_s, y_s = X_trans[src_idx], y_all[src_idx]
        X_d, y_d = X_trans[dst_idx], y_all[dst_idx]
        pw = float((y_s == 0).sum() / max((y_s == 1).sum(), 1))

        for method in TUNABLE_METHODS:
            seed_probs = []
            for s in SEEDS:
                pipe = build_pipeline(method, {}, seed=s, pos_weight=pw)
                pipe.fit(X_s, y_s)
                p = pipe.predict_proba(X_d)[:, 1]
                seed_probs.append(p)
                ms = compute_extended_metrics(y_d, p)
                for k in ["mcc", "f1", "roc_auc", "pr_auc", "ap_lift", "pr_auc_benign"]:
                    raw_rows.append({
                        "scenario_id": "E7",
                        "hypothesis": "RQ3",
                        "method": method,
                        "config_id": "E7_cross_chain_asof",
                        "seed": s,
                        "fold": "none",
                        "metric": k,
                        "value": round(ms[k], 6),
                        "dataset": "D1_TM_RugPull",
                        "split": f"transfer_{src_chain}_to_{dst_chain}",
                        "setting": f"asof_nochain_{src_chain}_to_{dst_chain}",
                    })
            pm = np.vstack(seed_probs).mean(axis=0)
            m_mcc, lo_m, hi_m = item_bootstrap_ci(y_d, pm, "mcc")
            m_roc, lo_r, hi_r = item_bootstrap_ci(y_d, pm, "roc_auc")
            m_apl, lo_a, hi_a = item_bootstrap_ci(y_d, pm, "ap_lift")
            tab_rows.append({
                "Experiment": f"Transfer {src_chain}->{dst_chain} (n={len(y_d)}, non-chain as-of)",
                "Config": "asof_day1_nochain",
                "Method": METHOD_LABELS[method],
                "MCC [95% Boot CI]": fmt_ci(m_mcc, lo_m, hi_m),
                "ROC-AUC [95% CI]": fmt_ci(m_roc, lo_r, hi_r),
                "AP_lift [95% CI]": fmt_ci(m_apl, lo_a, hi_a),
                "Pos Rate": round(float(y_d.mean()), 3),
            })

    pd.DataFrame(raw_rows).to_csv(RAW_DIR / "E7_d1_crosschain_asof.csv", index=False)
    df_tab = pd.DataFrame(tab_rows)
    df_tab.to_csv(TABLES_DIR / "Tab_E7_d1_crosschain_asof.csv", index=False)
    with open(TABLES_DIR / "Tab_E7_d1_crosschain_asof.tex", "w", encoding="utf-8") as f:
        f.write(
            df_tab.to_latex(
                index=False,
                escape=True,
                caption="E7: D1 cross-chain generalization (ETH vs. BSC stratified temporal test and zero-shot chain transfer under as-of features).",
                label="tab:e7_d1_crosschain",
            )
        )
    print(f"[E7] wrote E7_d1_crosschain_asof.csv ({len(raw_rows)} rows) and Tab_E7_d1_crosschain_asof.csv/.tex")
    return df_tab


def main() -> None:
    parser = argparse.ArgumentParser(description="E1 & E7: D1 midpoint look-ahead audit and as-of cross-chain test")
    parser.add_argument("--trials", type=int, default=50, help="Optuna TPE trials per model (default: 50)")
    parser.add_argument("--no-tabpfn", action="store_true", help="Skip TabPFN GPU evaluation")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEAT_CSV)
    asof = pd.read_csv(ASOF_CSV)
    with open(SPLITS_JSON, "r", encoding="utf-8") as f:
        sp = json.load(f)

    dur_days, mid_days = load_window_days()
    # Clamp rare negative/zero durations to 1 day when normalizing rates; keep raw mid_days for probe
    safe_mid_days = np.maximum(np.where(np.isnan(mid_days), 1.0, mid_days), 1.0)
    y_all = df["label"].to_numpy(dtype=int)
    y_te = y_all[sp["test_idx"]]

    cols_all = asof["feature_name"].tolist()
    cols_day1 = asof.loc[asof["include_in_day1_asof"] == "yes", "feature_name"].tolist()
    cols_day1_nolinks = [c for c in cols_day1 if c not in ("has_website", "has_x_profile")]
    cols_strict_t0 = asof.loc[asof["include_in_strict_t0"] == "yes", "feature_name"].tolist()
    cols_norm_target = asof.loc[asof["normalize_by_window_in_E1c"] == "yes", "feature_name"].tolist()

    # Build rate-normalized matrix for E1(c): convert log1p(count) -> log1p(count / safe_mid_days)
    df_norm = df[cols_all].copy()
    for c in cols_norm_target:
        raw_cnt = np.expm1(df_norm[c].to_numpy(dtype=float))
        df_norm[c] = np.log1p(np.maximum(raw_cnt, 0.0) / safe_mid_days)

    X_window_only = mid_days.reshape(-1, 1)

    print("[E1] Loading canonical Week 5 midpoint_full (33 features)...")
    res_midpoint = load_canonical_midpoint_preds(y_te)

    configs_to_run = [
        ("asof_day1", df[cols_day1].to_numpy(dtype=float), len(cols_day1)),
        ("asof_day1_no_links", df[cols_day1_nolinks].to_numpy(dtype=float), len(cols_day1_nolinks)),
        ("asof_strict_t0", df[cols_strict_t0].to_numpy(dtype=float), len(cols_strict_t0)),
        ("rate_normalized", df_norm.to_numpy(dtype=float), len(cols_all)),
        ("window_only_probe", X_window_only, 1),
    ]

    all_results = {"midpoint_full": res_midpoint}
    feat_counts = {"midpoint_full": len(cols_all)}
    for cname, X_mat, n_f in configs_to_run:
        print(f"[E1] Running config `{cname}` ({n_f} features, {args.trials} Optuna trials)...")
        all_results[cname] = tune_and_eval_config(
            X_mat, y_all, sp, n_trials=args.trials, include_tabpfn=(not args.no_tabpfn)
        )
        feat_counts[cname] = n_f

    raw_rows = []
    tab_rows = []
    summary_json = {"feature_counts": feat_counts, "configs": {}}

    for cname, res_dict in all_results.items():
        summary_json["configs"][cname] = {}
        for method, r in res_dict.items():
            pm = r["probs_mean"]
            y_t = r["y_test"]
            seed_mets = [compute_extended_metrics(y_t, r["probs_by_seed"][s]) for s in SEEDS]
            for s, ms in zip(SEEDS, seed_mets):
                for k in ["mcc", "f1", "roc_auc", "pr_auc", "ap_lift", "pr_auc_benign", "precision", "recall"]:
                    raw_rows.append({
                        "scenario_id": "E1",
                        "hypothesis": "A2",
                        "method": method,
                        "config_id": f"E1_{cname}",
                        "seed": s,
                        "fold": "none",
                        "metric": k,
                        "value": round(ms[k], 6),
                        "dataset": "D1_TM_RugPull",
                        "split": "temporal_80_20",
                        "setting": cname,
                    })

            mcc_m, mcc_lo, mcc_hi = item_bootstrap_ci(y_t, pm, "mcc")
            roc_m, roc_lo, roc_hi = item_bootstrap_ci(y_t, pm, "roc_auc")
            apl_m, apl_lo, apl_hi = item_bootstrap_ci(y_t, pm, "ap_lift")
            ben_m, ben_lo, ben_hi = item_bootstrap_ci(y_t, pm, "pr_auc_benign")
            mcc_seed_mean = float(np.mean([m["mcc"] for m in seed_mets]))
            mcc_seed_sd = float(np.std([m["mcc"] for m in seed_mets], ddof=1))

            # Paired Delta_A2 = M(midpoint_full) - M(current_config) on the exact same 200 test projects
            if cname != "midpoint_full" and method in res_midpoint:
                d_mcc, d_lo, d_hi = paired_item_bootstrap_diff(
                    y_t, res_midpoint[method]["probs_mean"], pm, metric="mcc"
                )
                d_roc, dr_lo, dr_hi = paired_item_bootstrap_diff(
                    y_t, res_midpoint[method]["probs_mean"], pm, metric="roc_auc"
                )
                delta_mcc_str = f"{d_mcc:+.3f} [{d_lo:+.3f}, {d_hi:+.3f}]"
                delta_roc_str = f"{d_roc:+.3f} [{dr_lo:+.3f}, {dr_hi:+.3f}]"
            else:
                d_mcc, d_lo, d_hi = 0.0, 0.0, 0.0
                d_roc, dr_lo, dr_hi = 0.0, 0.0, 0.0
                delta_mcc_str, delta_roc_str = "ref.", "ref."

            summary_json["configs"][cname][method] = {
                "mcc_seed_mean": round(mcc_seed_mean, 4),
                "mcc_seed_sd": round(mcc_seed_sd, 4),
                "mcc_ens": round(mcc_m, 4),
                "mcc_ci95": [round(mcc_lo, 4), round(mcc_hi, 4)],
                "roc_auc": round(roc_m, 4),
                "roc_ci95": [round(roc_lo, 4), round(roc_hi, 4)],
                "ap_lift": round(apl_m, 4),
                "ap_lift_ci95": [round(apl_lo, 4), round(apl_hi, 4)],
                "pr_auc_benign": round(ben_m, 4),
                "pr_auc_benign_ci95": [round(ben_lo, 4), round(ben_hi, 4)],
                "delta_a2_mcc": round(d_mcc, 4),
                "delta_a2_mcc_ci95": [round(d_lo, 4), round(d_hi, 4)],
                "delta_a2_roc": round(d_roc, 4),
                "delta_a2_roc_ci95": [round(dr_lo, 4), round(dr_hi, 4)],
            }

            tab_rows.append({
                "Config": cname,
                "n_feat": feat_counts[cname],
                "Method": METHOD_LABELS.get(method, method),
                "MCC (5-seed mean±SD)": f"{mcc_seed_mean:.3f} ± {mcc_seed_sd:.3f}",
                "MCC [95% Boot CI]": fmt_ci(mcc_m, mcc_lo, mcc_hi),
                "ROC-AUC [95% CI]": fmt_ci(roc_m, roc_lo, roc_hi),
                "AP_lift [95% CI]": fmt_ci(apl_m, apl_lo, apl_hi),
                "PR-AUC(benign)": fmt_ci(ben_m, ben_lo, ben_hi),
                "Delta_A2 MCC [95% CI]": delta_mcc_str,
                "Delta_A2 ROC [95% CI]": delta_roc_str,
            })

    pd.DataFrame(raw_rows).to_csv(RAW_DIR / "E1_d1_asof_runs.csv", index=False)
    df_tab = pd.DataFrame(tab_rows)
    df_tab.to_csv(TABLES_DIR / "Tab_E1_d1_midpoint_audit.csv", index=False)
    with open(TABLES_DIR / "Tab_E1_d1_midpoint_audit.tex", "w", encoding="utf-8") as f:
        f.write(
            df_tab.to_latex(
                index=False,
                escape=True,
                caption=(
                    "E1: D1 (TM-RugPull, test n=200 projects, pos=0.745, benign=0.255) midpoint look-ahead "
                    "audit (A2). Boot CIs are item-level (1,000 resamples); Delta_A2 = M(midpoint_full) - M(config)."
                ),
                label="tab:e1_d1_midpoint",
            )
        )
    with open(PROC_DIR / "e1_d1_asof_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)
    print(f"[E1] wrote E1_d1_asof_runs.csv ({len(raw_rows)} rows) and Tab_E1_d1_midpoint_audit.csv/.tex")

    # Run E7 using freshly audited asof_day1 models
    run_cross_chain_e7(df, df[cols_day1].to_numpy(dtype=float), all_results["asof_day1"], res_midpoint, sp, args.trials)


if __name__ == "__main__":
    main()

