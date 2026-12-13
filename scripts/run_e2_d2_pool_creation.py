"""Experiment E2: D2 (SolRPDS) 5-Step Inactivity Leakage Ladder with Strict Pool-Creation (as-of t0) Tier.

Extends the Week 5 SolRPDS leakage ladder by adding the strict `pool_creation_only`
(as-of t0) tier using ONLY features knowable at pool creation (no yearly add/remove totals):
  - pool_creation_only      : first_activity_{hour,dayofweek,month} + is_major_quote (4 features)
  - pool_creation_calendar  : first_activity_{hour,dayofweek,month} only (3 features, no quote flag)

Evaluates 4 CPU models (LR, RF, XGBoost, LightGBM) with 50 Optuna TPE trials on
(forward_train -> forward_val), 5 seeds on forward_train_full -> forward_test_2024 (n=95,432),
unseen_mint (n=54,760), and non_quote (n=62,168).

Reconciles all 5 ladder steps with MCC, ROC-AUC, PR-AUC, AP_lift, and pool/row-level
bootstrap 95% CIs, strictly reporting labels as SolRPDS `inactive` status (not verified rug pull).

Outputs:
  - results/raw/E2_d2_pool_creation.csv
  - results/tables/Tab_E2_d2_leakage_ladder.{csv,tex}
  - results/processed/e2_d2_ladder_summary.json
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
    ap_lift,
    compute_extended_metrics,
    fmt_ci,
    item_bootstrap_ci,
    paired_item_bootstrap_diff,
)
from tune_models import TUNABLE_METHODS, build_pipeline, suggest_params  # noqa: E402

FEAT_NOLEAK = ROOT / "data" / "processed" / "features_d2_noleak.csv"
SPLITS_JSON = ROOT / "artifacts" / "splits" / "d2_splits.json"
TABLES_DIR = ROOT / "results" / "tables"
RAW_DIR = ROOT / "results" / "raw"
PROC_DIR = ROOT / "results" / "processed"

SEEDS = [0, 1, 2, 3, 4]
METHOD_LABELS = {"lr": "LR", "rf": "RF", "xgb": "XGBoost", "lgbm": "LightGBM", "adaboost": "AdaBoost"}


def tune_and_eval_d2_tier(
    X_all: np.ndarray,
    y_all: np.ndarray,
    sp: dict,
    n_trials: int = 50,
) -> dict[str, dict]:
    tr_idx = sp["forward_train_idx"]
    val_idx = sp["forward_val_idx"]
    trf_idx = sp["forward_train_full_idx"]
    te_idx = sp["forward_test_idx"]

    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    X_trf, y_trf = X_all[trf_idx], y_all[trf_idx]
    X_te, y_te = X_all[te_idx], y_all[te_idx]

    pw_tr = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    pw_trf = float((y_trf == 0).sum() / max((y_trf == 1).sum(), 1))

    out = {}
    for method in TUNABLE_METHODS:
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

        probs_mat = np.vstack(seed_probs)
        out[method] = {
            "best_params": best_params,
            "probs_by_seed": probs_mat,
            "probs_mean": probs_mat.mean(axis=0),
            "y_test": y_te,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="E2: D2 SolRPDS 5-step inactivity leakage ladder with pool-creation tier")
    parser.add_argument("--trials", type=int, default=50, help="Optuna TPE trials per model (default: 50)")
    parser.add_argument("--boot", type=int, default=500, help="Bootstrap resamples on 95k test rows (default: 500)")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEAT_NOLEAK)
    with open(SPLITS_JSON, "r", encoding="utf-8") as f:
        sp = json.load(f)

    y_all = df["label"].to_numpy(dtype=int)
    te_idx = np.asarray(sp["forward_test_idx"], dtype=int)
    unseen_set = set(sp["forward_test_unseen_mint_idx"])
    nonquote_set = set(sp["forward_test_non_quote_idx"])
    mask_unseen = np.array([i in unseen_set for i in te_idx], dtype=bool)
    mask_nonquote = np.array([i in nonquote_set for i in te_idx], dtype=bool)

    cols_t0_quote = ["first_activity_hour", "first_activity_dayofweek", "first_activity_month", "is_major_quote"]
    cols_t0_cal = ["first_activity_hour", "first_activity_dayofweek", "first_activity_month"]

    print(f"[E2] Tuning & evaluating `pool_creation_only` ({len(cols_t0_quote)} features, {args.trials} trials)...")
    res_t0 = tune_and_eval_d2_tier(df[cols_t0_quote].to_numpy(dtype=float), y_all, sp, n_trials=args.trials)

    print(f"[E2] Tuning & evaluating `pool_creation_calendar` ({len(cols_t0_cal)} features, {args.trials} trials)...")
    res_cal = tune_and_eval_d2_tier(df[cols_t0_cal].to_numpy(dtype=float), y_all, sp, n_trials=args.trials)

    # Export standardized long-format raw CSV for the new E2 tiers across full 2024, unseen_mint, non_quote
    raw_rows = []
    for tier_name, res_dict in [("pool_creation_only", res_t0), ("pool_creation_calendar", res_cal)]:
        for slice_name, smask in [
            ("forward_2024", np.ones(len(te_idx), dtype=bool)),
            ("unseen_mint_2024", mask_unseen),
            ("non_quote_2024", mask_nonquote),
        ]:
            for method, r in res_dict.items():
                y_sub = r["y_test"][smask]
                for s in SEEDS:
                    ms = compute_extended_metrics(y_sub, r["probs_by_seed"][s][smask])
                    for k in ["mcc", "f1", "roc_auc", "pr_auc", "ap_lift", "precision", "recall"]:
                        raw_rows.append({
                            "scenario_id": "E2",
                            "hypothesis": "A1",
                            "method": method,
                            "config_id": f"E2_{tier_name}",
                            "seed": s,
                            "fold": "none",
                            "metric": k,
                            "value": round(ms[k], 6),
                            "dataset": "D2_SolRPDS_inactive",
                            "split": slice_name,
                            "setting": f"{tier_name}_{slice_name}",
                        })

    pd.DataFrame(raw_rows).to_csv(RAW_DIR / "E2_d2_pool_creation.csv", index=False)
    print(f"[E2] wrote results/raw/E2_d2_pool_creation.csv ({len(raw_rows)} rows)")

    # Build upgraded 5-step Inactivity Leakage Ladder table combining existing Step 5 + new E2 tiers
    tab_rows = []
    summary_json = {"steps": {}}

    # Step 1: with_LAST_* (from repro_d2_runs.csv)
    df_repro = pd.read_csv(TABLES_DIR / "repro_d2_runs.csv")
    df_last = df_repro[df_repro["setting"] == "forward_2024_with_last"]
    summary_json["steps"]["1_with_LAST"] = {}
    for method in ["adaboost", "lr", "rf", "xgb", "lgbm"]:
        sub = df_last[df_last["method"] == method]
        if sub.empty:
            continue
        mcc_m, mcc_s = float(sub["mcc"].mean()), float(sub["mcc"].std(ddof=1))
        roc_m = float(sub["roc_auc"].mean())
        ap_m = float(sub["pr_auc"].mean())
        apl_m = ap_lift(ap_m, 0.1999)
        summary_json["steps"]["1_with_LAST"][method] = {
            "mcc_mean": round(mcc_m, 4),
            "mcc_sd": round(mcc_s, 4),
            "roc_auc": round(roc_m, 4),
            "pr_auc": round(ap_m, 4),
            "ap_lift": round(apl_m, 4),
        }
        tab_rows.append({
            "Ladder Step": "1. with_LAST_* (post-hoc timestamps)",
            "Test Subset (n, pi)": "2024 all (95,432; 0.200)",
            "Method": METHOD_LABELS.get(method, method),
            "MCC [95% Boot CI]": f"{mcc_m:.3f} ± {mcc_s:.3f}",
            "ROC-AUC [95% CI]": f"{roc_m:.3f}",
            "AP_lift [95% CI]": f"{apl_m:.3f}",
            "Delta_A1 vs with_LAST": "ref.",
        })

    # Load existing Step 5 preds for Step 2 (orig) and Step 3 (noleak)
    preds_orig = {}
    preds_noleak = {}
    for method in TUNABLE_METHODS:
        p_o = TABLES_DIR / f"preds_d2_orig_{method}.csv"
        p_n = TABLES_DIR / f"preds_d2_noleak_{method}.csv"
        if p_o.exists():
            dfo = pd.read_csv(p_o)
            preds_orig[method] = (dfo["y_true"].to_numpy(dtype=int), dfo["p_rug_mean"].to_numpy(dtype=float))
        if p_n.exists():
            dfn = pd.read_csv(p_n)
            preds_noleak[method] = (dfn["y_true"].to_numpy(dtype=int), dfn["p_rug_mean"].to_numpy(dtype=float))

    def _add_pred_step(step_key: str, step_label: str, subset_label: str, pred_map: dict, mask: np.ndarray | None = None):
        summary_json["steps"][step_key] = {}
        for method in TUNABLE_METHODS:
            if method not in pred_map:
                continue
            y_t, p_m = pred_map[method]
            if mask is not None:
                y_t, p_m = y_t[mask], p_m[mask]
            mcc_v, mcc_lo, mcc_hi = item_bootstrap_ci(y_t, p_m, "mcc", n_resamples=args.boot)
            roc_v, roc_lo, roc_hi = item_bootstrap_ci(y_t, p_m, "roc_auc", n_resamples=args.boot)
            apl_v, apl_lo, apl_hi = item_bootstrap_ci(y_t, p_m, "ap_lift", n_resamples=args.boot)

            # Reference drop relative to with_LAST_* mean (if same method exists)
            ref_last = summary_json["steps"]["1_with_LAST"].get(method, {}).get("mcc_mean")
            delta_str = f"{(ref_last - mcc_v):+.3f}" if (ref_last is not None and mask is None) else "--"

            # Paired orig -> current on full 2024 when available
            if mask is None and method in preds_orig and step_key != "2_orig":
                d_orig, d_lo, d_hi = paired_item_bootstrap_diff(
                    y_t, preds_orig[method][1], p_m, metric="mcc", n_resamples=args.boot
                )
            else:
                d_orig, d_lo, d_hi = 0.0, 0.0, 0.0

            summary_json["steps"][step_key][method] = {
                "mcc": round(mcc_v, 4),
                "mcc_ci95": [round(mcc_lo, 4), round(mcc_hi, 4)],
                "roc_auc": round(roc_v, 4),
                "roc_ci95": [round(roc_lo, 4), round(roc_hi, 4)],
                "ap_lift": round(apl_v, 4),
                "ap_lift_ci95": [round(apl_lo, 4), round(apl_hi, 4)],
                "delta_vs_orig_mcc": round(d_orig, 4),
                "delta_vs_orig_ci95": [round(d_lo, 4), round(d_hi, 4)],
                "n": int(len(y_t)),
                "prevalence": round(float(y_t.mean()), 4),
            }
            tab_rows.append({
                "Ladder Step": step_label,
                "Test Subset (n, pi)": subset_label,
                "Method": METHOD_LABELS[method],
                "MCC [95% Boot CI]": fmt_ci(mcc_v, mcc_lo, mcc_hi),
                "ROC-AUC [95% CI]": fmt_ci(roc_v, roc_lo, roc_hi),
                "AP_lift [95% CI]": fmt_ci(apl_v, apl_lo, apl_hi),
                "Delta_A1 vs with_LAST": delta_str,
            })

    _add_pred_step("2_orig", "2. orig (yearly adds+removes, no LAST_*)", "2024 all (95,432; 0.200)", preds_orig)
    _add_pred_step("3_noleak", "3. noleak (yearly adds-only + calendar)", "2024 all (95,432; 0.200)", preds_noleak)
    _add_pred_step(
        "4_pool_creation_only",
        "4. pool_creation_only (as-of t0 + quote)",
        "2024 all (95,432; 0.200)",
        {m: (r["y_test"], r["probs_mean"]) for m, r in res_t0.items()},
    )
    _add_pred_step(
        "4b_pool_creation_calendar",
        "4b. pool_creation_calendar (as-of t0 only)",
        "2024 all (95,432; 0.200)",
        {m: (r["y_test"], r["probs_mean"]) for m, r in res_cal.items()},
    )
    _add_pred_step(
        "5a_noleak_unseen_mint",
        "5a. noleak on unseen_mint",
        "2024 unseen (54,760; 0.339)",
        preds_noleak,
        mask=mask_unseen,
    )
    _add_pred_step(
        "5b_pool_creation_unseen_mint",
        "5b. pool_creation_only on unseen_mint",
        "2024 unseen (54,760; 0.339)",
        {m: (r["y_test"], r["probs_mean"]) for m, r in res_t0.items()},
        mask=mask_unseen,
    )

    df_tab = pd.DataFrame(tab_rows)
    df_tab.to_csv(TABLES_DIR / "Tab_E2_d2_leakage_ladder.csv", index=False)
    with open(TABLES_DIR / "Tab_E2_d2_leakage_ladder.tex", "w", encoding="utf-8") as f:
        f.write(
            df_tab.to_latex(
                index=False,
                escape=True,
                caption=(
                    "E2: SolRPDS (D2) 5-step inactivity classification leakage ladder on 2024 test pools "
                    "(target = SolRPDS `inactive` status, not verified rug pull). CIs are pool/row-level bootstrap."
                ),
                label="tab:e2_d2_ladder",
            )
        )
    with open(PROC_DIR / "e2_d2_ladder_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)
    print(f"[E2] wrote Tab_E2_d2_leakage_ladder.csv/.tex ({len(df_tab)} rows) and e2_d2_ladder_summary.json")


if __name__ == "__main__":
    main()

