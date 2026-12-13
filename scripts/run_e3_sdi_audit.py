"""Experiment E3: D3 (RPHunter) Fixed SDI (Prevalence-Matched & Threshold-Free) + 2x2x2 Factorial Audit.

Fixes BOTH statistical issues identified in post-Week 5 feedback:
  1. Prevalence confounding in SDI: `all` has pi=27.52% (636/2,311) vs `same_era_bzzr0`
     pi=2.84% (47/1,653). Implements:
       - SDI_pi: subsample WHOLE clone groups (`dup_group`) from `all` to match exact
         prevalence pi=2.84% and size N~1,653 across R=200 repeats -> F1(all_pi) - F1(bzzr0).
       - Threshold-free SDI_ROC = ROC-AUC(all) - ROC-AUC(bzzr0)
       - Threshold-free prevalence-normalized SDI_APlift = AP_lift(all) - AP_lift(bzzr0)
  2. CI > 1 bug from symmetric Nadeau-Bengio t-interval: computes clone-group cluster
     percentile bootstrap 95% CIs (B=1,000), strictly bounded in [-1, 1].
  3. Full 2x2x2 factorial design on the clean n=2,311 cohort (5 folds x 5 seeds = 25 runs):
       {random_cv, clone_grouped} x {with_era, no_era} x {mixed_era, same_era_bzzr0}
     reporting MCC, ROC-AUC, AP_lift, and clone-group bootstrap 95% CIs per cell.

Outputs:
  - results/raw/E3_d3_factorial_runs.csv
  - results/tables/Tab_E3_d3_sdi_fixed.{csv,tex}
  - results/tables/Tab_E3_d3_factorial_2x2x2.{csv,tex}
  - results/processed/e3_d3_sdi_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "benchmark"))
sys.path.insert(0, str(ROOT / "scripts"))

from stats_utils import (  # noqa: E402
    ap_lift,
    cluster_bootstrap_ci,
    cluster_bootstrap_two_cohort_diff,
    compute_extended_metrics,
    fmt_ci,
)
from train_eval import load_tuned_params  # noqa: E402
from tune_models import TUNABLE_METHODS, build_pipeline  # noqa: E402

DATA_CLEAN = ROOT / "data" / "processed" / "d3_features_clean.csv"
GROUPS_JSON = ROOT / "data" / "processed" / "d3_features_groups.json"
SPLITS_JSON = ROOT / "artifacts" / "splits" / "d3_splits.json"
TABLES_DIR = ROOT / "results" / "tables"
RAW_DIR = ROOT / "results" / "raw"
PROC_DIR = ROOT / "results" / "processed"

SEEDS = [0, 1, 2, 3, 4]
METHOD_LABELS = {"lr": "LR", "rf": "RF", "xgb": "XGBoost", "lgbm": "LightGBM", "tabpfn": "TabPFN"}


def run_cv_oof(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    split_mode: str,
    method: str,
    params: dict,
    precomputed_folds: dict | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Run 5-fold x 5-seed CV returning (mean OOF probabilities across 5 seeds, per-fold metrics list)."""
    n = len(y)
    oof_seeds = np.zeros((len(SEEDS), n), dtype=float)
    fold_records = []

    for s_idx, seed in enumerate(SEEDS):
        if precomputed_folds is not None:
            folds = [(np.asarray(f["train_idx"], dtype=int), np.asarray(f["test_idx"], dtype=int))
                     for f in precomputed_folds[str(seed)]]
        elif split_mode == "clone_grouped":
            sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            folds = list(sgkf.split(X, y, groups))
        else:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            folds = list(skf.split(X, y))

        for fold_i, (tr, te) in enumerate(folds):
            y_tr, y_te = y[tr], y[te]
            pw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
            pipe = build_pipeline(method, params, seed=seed, pos_weight=pw)
            pipe.fit(X[tr], y_tr)
            probs = pipe.predict_proba(X[te])[:, 1]
            oof_seeds[s_idx, te] = probs
            ms = compute_extended_metrics(y_te, probs, thr=0.50)
            fold_records.append({"seed": seed, "fold": fold_i, **ms})

    return oof_seeds.mean(axis=0), fold_records


def prevalence_matched_sdi_pi(
    y_all: np.ndarray,
    p_all: np.ndarray,
    g_all: np.ndarray,
    y_bzzr0: np.ndarray,
    p_bzzr0: np.ndarray,
    g_bzzr0: np.ndarray,
    n_repeats: int = 200,
    seed: int = 42,
) -> dict:
    """Compute prevalence-matched SDI_pi by sampling WHOLE clone groups from `all` to match bzzr0 (pi=2.84%, N~1653)."""
    target_pos = int((y_bzzr0 == 1).sum())  # 47
    target_neg = int((y_bzzr0 == 0).sum())  # 1,606

    # Partition clean clone groups by purity label (in d3_features_clean.csv every group is pure)
    uniq_g = np.unique(g_all)
    pos_groups, neg_groups = [], []
    for ug in uniq_g:
        idx = np.flatnonzero(g_all == ug)
        if y_all[idx[0]] == 1:
            pos_groups.append(idx)
        else:
            neg_groups.append(idx)

    # Also prepare cluster bootstrap indices for bzzr0 cohort
    uniq_b = np.unique(g_bzzr0)
    bzzr0_groups = [np.flatnonzero(g_bzzr0 == ug) for ug in uniq_b]
    n_b_grp = len(bzzr0_groups)

    rng = np.random.default_rng(seed)
    f1_pi_vals, mcc_pi_vals, roc_pi_vals, apl_pi_vals = [], [], [], []
    sdi_f1_draws, sdi_mcc_draws = [], []

    bzzr0_obs = compute_extended_metrics(y_bzzr0, p_bzzr0, thr=0.50)

    def _sample_groups_to_count(grp_list: list[np.ndarray], target_n: int) -> np.ndarray:
        order = rng.permutation(len(grp_list))
        chosen = []
        tot = 0
        for gi in order:
            arr = grp_list[gi]
            if tot == 0 or abs((tot + len(arr)) - target_n) <= abs(tot - target_n):
                chosen.append(arr)
                tot += len(arr)
            if tot >= target_n:
                break
        return np.concatenate(chosen)

    for _ in range(n_repeats):
        idx_neg = _sample_groups_to_count(neg_groups, target_neg)
        idx_pos = _sample_groups_to_count(pos_groups, target_pos)
        idx_sub = np.concatenate([idx_neg, idx_pos])
        ms_pi = compute_extended_metrics(y_all[idx_sub], p_all[idx_sub], thr=0.50)
        f1_pi_vals.append(ms_pi["f1"])
        mcc_pi_vals.append(ms_pi["mcc"])
        roc_pi_vals.append(ms_pi["roc_auc"])
        apl_pi_vals.append(ms_pi["ap_lift"])

        # Pair each prevalence-matched draw with a cluster-bootstrap draw of bzzr0 for bounded SDI_pi CI
        sb = rng.integers(0, n_b_grp, size=n_b_grp)
        ib = np.concatenate([bzzr0_groups[i] for i in sb])
        if len(np.unique(y_bzzr0[ib])) < 2:
            continue
        ms_b = compute_extended_metrics(y_bzzr0[ib], p_bzzr0[ib], thr=0.50)
        sdi_f1_draws.append(ms_pi["f1"] - ms_b["f1"])
        sdi_mcc_draws.append(ms_pi["mcc"] - ms_b["mcc"])

    f1_pi_mean = float(np.mean(f1_pi_vals))
    mcc_pi_mean = float(np.mean(mcc_pi_vals))
    sdi_pi_f1 = f1_pi_mean - bzzr0_obs["f1"]
    sdi_pi_mcc = mcc_pi_mean - bzzr0_obs["mcc"]
    f1_lo, f1_hi = np.percentile(sdi_f1_draws, [2.5, 97.5])
    mcc_lo, mcc_hi = np.percentile(sdi_mcc_draws, [2.5, 97.5])

    return {
        "n_repeats": n_repeats,
        "target_prevalence": round(target_pos / (target_pos + target_neg), 4),
        "all_pi_f1_mean": round(f1_pi_mean, 4),
        "all_pi_f1_sd": round(float(np.std(f1_pi_vals, ddof=1)), 4),
        "all_pi_mcc_mean": round(mcc_pi_mean, 4),
        "all_pi_roc_mean": round(float(np.mean(roc_pi_vals)), 4),
        "all_pi_ap_lift_mean": round(float(np.mean(apl_pi_vals)), 4),
        "bzzr0_f1": round(bzzr0_obs["f1"], 4),
        "bzzr0_mcc": round(bzzr0_obs["mcc"], 4),
        "bzzr0_roc_auc": round(bzzr0_obs["roc_auc"], 4),
        "bzzr0_ap_lift": round(bzzr0_obs["ap_lift"], 4),
        "sdi_pi_f1": round(sdi_pi_f1, 4),
        "sdi_pi_f1_ci95": [round(float(f1_lo), 4), round(float(f1_hi), 4)],
        "sdi_pi_mcc": round(sdi_pi_mcc, 4),
        "sdi_pi_mcc_ci95": [round(float(mcc_lo), 4), round(float(mcc_hi), 4)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E3: D3 Fixed SDI (SDI_pi + threshold-free) & 2x2x2 factorial audit")
    parser.add_argument("--repeats", type=int, default=200, help="Prevalence-matched clone-group subsample repeats R (default: 200)")
    parser.add_argument("--boot", type=int, default=1000, help="Cluster bootstrap resamples B (default: 1000)")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_CLEAN)
    with open(GROUPS_JSON, "r", encoding="utf-8") as f:
        fg = json.load(f)["feature_groups"]
    with open(SPLITS_JSON, "r", encoding="utf-8") as f:
        sp = json.load(f)

    cols_with_era = fg["size"] + fg["selector"] + fg["era"] + fg["opcode"]
    cols_no_era = fg["size"] + fg["selector"] + fg["opcode"]

    y_all = df["label"].to_numpy(dtype=int)
    g_all = df["dup_group"].to_numpy(dtype=int)

    # Same-era bzzr0 cohort indices (exact n=1,653: 47 rug, 1,606 benign)
    bzzr0_mask = (df["era_old_meta_bzzr0"].to_numpy() == 1)
    bzzr0_idx = np.flatnonzero(bzzr0_mask)
    y_bz = y_all[bzzr0_idx]
    g_bz = g_all[bzzr0_idx]

    # Map global same_era_folds from d3_splits.json into local 0..1652 positions
    global_to_local = {int(gidx): lidx for lidx, gidx in enumerate(bzzr0_idx)}
    local_bzzr0_folds = {
        str(s): [
            {
                "fold": f["fold"],
                "train_idx": [global_to_local[i] for i in f["train_idx"]],
                "test_idx": [global_to_local[i] for i in f["test_idx"]],
            }
            for f in sp["same_era_bzzr0_folds_by_seed"][str(s)]
        ]
        for s in SEEDS
    }

    tuned_params = {m: load_tuned_params("d3_all", m)["best_params"] for m in TUNABLE_METHODS}

    # Run all 8 cells of the 2x2x2 factorial design
    factorial_spec = [
        ("random_cv", "with_era", "mixed_era", cols_with_era, None, False),
        ("random_cv", "no_era", "mixed_era", cols_no_era, None, False),
        ("random_cv", "with_era", "same_era_bzzr0", cols_with_era, None, True),
        ("random_cv", "no_era", "same_era_bzzr0", cols_no_era, None, True),
        ("clone_grouped", "with_era", "mixed_era", cols_with_era, sp["cv_folds_by_seed"], False),
        ("clone_grouped", "no_era", "mixed_era", cols_no_era, sp["cv_folds_by_seed"], False),
        ("clone_grouped", "with_era", "same_era_bzzr0", cols_with_era, local_bzzr0_folds, True),
        ("clone_grouped", "no_era", "same_era_bzzr0", cols_no_era, local_bzzr0_folds, True),
    ]

    raw_rows = []
    fact_rows = []
    oof_store: dict[tuple[str, str, str, str], np.ndarray] = {}
    summary_json = {"factorial": {}, "fixed_sdi": {}}

    for split_mode, feat_mode, cohort_mode, cols, pre_folds, is_bz in factorial_spec:
        cell_key = f"{split_mode}__{feat_mode}__{cohort_mode}"
        print(f"[E3] Running factorial cell `{cell_key}`...")
        summary_json["factorial"][cell_key] = {}

        if is_bz:
            X_c, y_c, g_c = df.loc[bzzr0_idx, cols].to_numpy(dtype=float), y_bz, g_bz
        else:
            X_c, y_c, g_c = df[cols].to_numpy(dtype=float), y_all, g_all

        for method in TUNABLE_METHODS:
            p_oof, fold_recs = run_cv_oof(
                X_c, y_c, g_c, split_mode=split_mode, method=method,
                params=tuned_params[method], precomputed_folds=pre_folds,
            )
            oof_store[(split_mode, feat_mode, cohort_mode, method)] = p_oof

            for rec in fold_recs:
                for k in ["mcc", "f1", "roc_auc", "pr_auc", "ap_lift", "precision", "recall"]:
                    raw_rows.append({
                        "scenario_id": "E3",
                        "hypothesis": "H3",
                        "method": method,
                        "config_id": f"E3_{cell_key}",
                        "seed": rec["seed"],
                        "fold": rec["fold"],
                        "metric": k,
                        "value": round(rec[k], 6),
                        "dataset": "D3_RPHunter",
                        "split": split_mode,
                        "setting": cell_key,
                    })

            # Cluster bootstrap 95% CIs on OOF predictions by clone group (strictly bounded!)
            mcc_v, mcc_lo, mcc_hi = cluster_bootstrap_ci(y_c, p_oof, g_c, "mcc", n_resamples=args.boot)
            roc_v, roc_lo, roc_hi = cluster_bootstrap_ci(y_c, p_oof, g_c, "roc_auc", n_resamples=args.boot)
            apl_v, apl_lo, apl_hi = cluster_bootstrap_ci(y_c, p_oof, g_c, "ap_lift", n_resamples=args.boot)
            f1_v, f1_lo, f1_hi = cluster_bootstrap_ci(y_c, p_oof, g_c, "f1", n_resamples=args.boot)

            summary_json["factorial"][cell_key][method] = {
                "n_tokens": int(len(y_c)),
                "n_clone_groups": int(len(np.unique(g_c))),
                "prevalence": round(float(y_c.mean()), 4),
                "mcc": round(mcc_v, 4),
                "mcc_ci95": [round(mcc_lo, 4), round(mcc_hi, 4)],
                "f1": round(f1_v, 4),
                "f1_ci95": [round(f1_lo, 4), round(f1_hi, 4)],
                "roc_auc": round(roc_v, 4),
                "roc_ci95": [round(roc_lo, 4), round(roc_hi, 4)],
                "ap_lift": round(apl_v, 4),
                "ap_lift_ci95": [round(apl_lo, 4), round(apl_hi, 4)],
            }
            fact_rows.append({
                "Split": "Clone-grouped" if split_mode == "clone_grouped" else "Random CV",
                "Era Flags": "With era_*" if feat_mode == "with_era" else "No era_*",
                "Cohort (n, groups, pi)": (
                    f"same_era_bzzr0 ({len(y_c)}, {len(np.unique(g_c))}, 2.8%)"
                    if is_bz else f"mixed_era ({len(y_c)}, {len(np.unique(g_c))}, 27.5%)"
                ),
                "Method": METHOD_LABELS[method],
                "MCC [95% Clust CI]": fmt_ci(mcc_v, mcc_lo, mcc_hi),
                "ROC-AUC [95% CI]": fmt_ci(roc_v, roc_lo, roc_hi),
                "AP_lift [95% CI]": fmt_ci(apl_v, apl_lo, apl_hi),
                "F1 [95% CI]": fmt_ci(f1_v, f1_lo, f1_hi),
            })

    # Compute Fixed SDI table: SDI_pi (prevalence-matched) + SDI_ROC + SDI_APlift (cluster-bootstrapped!)
    sdi_rows = []
    for method in TUNABLE_METHODS:
        p_all = oof_store[("clone_grouped", "with_era", "mixed_era", method)]
        p_bz = oof_store[("clone_grouped", "no_era", "same_era_bzzr0", method)]

        pi_res = prevalence_matched_sdi_pi(
            y_all, p_all, g_all, y_bz, p_bz, g_bz, n_repeats=args.repeats, seed=42
        )
        sdi_raw_f1, rf1_lo, rf1_hi = cluster_bootstrap_two_cohort_diff(
            y_all, p_all, g_all, y_bz, p_bz, g_bz, metric="f1", n_resamples=args.boot
        )
        sdi_roc, sroc_lo, sroc_hi = cluster_bootstrap_two_cohort_diff(
            y_all, p_all, g_all, y_bz, p_bz, g_bz, metric="roc_auc", n_resamples=args.boot
        )
        sdi_apl, sapl_lo, sapl_hi = cluster_bootstrap_two_cohort_diff(
            y_all, p_all, g_all, y_bz, p_bz, g_bz, metric="ap_lift", n_resamples=args.boot
        )

        # Verify mathematically bounded CIs (never > 1.0!)
        assert rf1_hi <= 1.0001 and sroc_hi <= 1.0001 and sapl_hi <= 1.0001
        assert pi_res["sdi_pi_f1_ci95"][1] <= 1.0001

        summary_json["fixed_sdi"][method] = {
            **pi_res,
            "sdi_raw_f1": round(sdi_raw_f1, 4),
            "sdi_raw_f1_ci95": [round(rf1_lo, 4), round(rf1_hi, 4)],
            "sdi_roc_auc": round(sdi_roc, 4),
            "sdi_roc_auc_ci95": [round(sroc_lo, 4), round(sroc_hi, 4)],
            "sdi_ap_lift": round(sdi_apl, 4),
            "sdi_ap_lift_ci95": [round(sapl_lo, 4), round(sapl_hi, 4)],
        }
        sdi_rows.append({
            "Method": METHOD_LABELS[method],
            "F1(all_pi, 2.8%)": f"{pi_res['all_pi_f1_mean']:.3f} ± {pi_res['all_pi_f1_sd']:.3f}",
            "F1(bzzr0, 2.8%)": f"{pi_res['bzzr0_f1']:.3f}",
            "SDI_pi (F1) [95% CI]": fmt_ci(pi_res["sdi_pi_f1"], *pi_res["sdi_pi_f1_ci95"]),
            "SDI_ROC [95% CI]": fmt_ci(sdi_roc, sroc_lo, sroc_hi),
            "SDI_APlift [95% CI]": fmt_ci(sdi_apl, sapl_lo, sapl_hi),
            "Old SDI_raw [Clust CI]": fmt_ci(sdi_raw_f1, rf1_lo, rf1_hi),
        })

    # Add TabPFN threshold-free SDI from existing d3_fold_runs_tabpfn.csv (fold-level percentile bootstrap)
    tab_csv = TABLES_DIR / "d3_fold_runs_tabpfn.csv"
    if tab_csv.exists():
        dft = pd.read_csv(tab_csv)
        ta = dft[dft["setting"] == "all"]
        tb = dft[dft["setting"] == "same_era_bzzr0"]
        if len(ta) == 25 and len(tb) == 25:
            rng = np.random.default_rng(42)
            roc_d = ta["roc_auc"].to_numpy() - tb["roc_auc"].to_numpy()
            apl_a = np.array([ap_lift(v, 636 / 2311) for v in ta["pr_auc"].to_numpy()])
            apl_b = np.array([ap_lift(v, 47 / 1653) for v in tb["pr_auc"].to_numpy()])
            apl_d = apl_a - apl_b
            f1_d = ta["f1"].to_numpy() - tb["f1"].to_numpy()

            def _fold_boot(arr):
                idx = rng.integers(0, len(arr), size=(args.boot, len(arr)))
                means = arr[idx].mean(axis=1)
                return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

            tr_m, tr_lo, tr_hi = _fold_boot(roc_d)
            ta_m, ta_lo, ta_hi = _fold_boot(apl_d)
            tf_m, tf_lo, tf_hi = _fold_boot(f1_d)
            summary_json["fixed_sdi"]["tabpfn"] = {
                "note": "Threshold-free SDI computed from 25-fold summary in d3_fold_runs_tabpfn.csv (fold-level bootstrap)",
                "sdi_roc_auc": round(tr_m, 4),
                "sdi_roc_auc_ci95": [round(tr_lo, 4), round(tr_hi, 4)],
                "sdi_ap_lift": round(ta_m, 4),
                "sdi_ap_lift_ci95": [round(ta_lo, 4), round(ta_hi, 4)],
                "sdi_raw_f1": round(tf_m, 4),
                "sdi_raw_f1_ci95": [round(tf_lo, 4), round(tf_hi, 4)],
            }
            sdi_rows.append({
                "Method": "TabPFN (25-fold)",
                "F1(all_pi, 2.8%)": "-- (no OOF)",
                "F1(bzzr0, 2.8%)": f"{tb['f1'].mean():.3f}",
                "SDI_pi (F1) [95% CI]": "-- (see ROC/AP_lift)",
                "SDI_ROC [95% CI]": fmt_ci(tr_m, tr_lo, tr_hi),
                "SDI_APlift [95% CI]": fmt_ci(ta_m, ta_lo, ta_hi),
                "Old SDI_raw [Clust CI]": fmt_ci(tf_m, tf_lo, tf_hi),
            })

    pd.DataFrame(raw_rows).to_csv(RAW_DIR / "E3_d3_factorial_runs.csv", index=False)
    df_sdi = pd.DataFrame(sdi_rows)
    df_sdi.to_csv(TABLES_DIR / "Tab_E3_d3_sdi_fixed.csv", index=False)
    with open(TABLES_DIR / "Tab_E3_d3_sdi_fixed.tex", "w", encoding="utf-8") as f:
        f.write(
            df_sdi.to_latex(
                index=False,
                escape=True,
                caption=(
                    "E3: D3 (RPHunter) prevalence-controlled SDI_pi (R=200 clone-group subsamples at pi=2.84%, "
                    "N~1,653) and threshold-free SDI (ROC-AUC, AP_lift) with clone-group cluster bootstrap 95% CIs (bounded in [-1, 1])."
                ),
                label="tab:e3_sdi_fixed",
            )
        )

    df_fact = pd.DataFrame(fact_rows)
    df_fact.to_csv(TABLES_DIR / "Tab_E3_d3_factorial_2x2x2.csv", index=False)
    with open(TABLES_DIR / "Tab_E3_d3_factorial_2x2x2.tex", "w", encoding="utf-8") as f:
        f.write(
            df_fact.to_latex(
                index=False,
                escape=True,
                caption=(
                    "E3: Full 2x2x2 factorial audit on D3 clean cohort (n=2,311; 1,304 clone groups): "
                    "{Random, Clone-grouped} x {With era_*, No era_*} x {Mixed era, Same-era bzzr0}."
                ),
                label="tab:e3_factorial",
            )
        )

    with open(PROC_DIR / "e3_d3_sdi_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)
    print(f"[E3] wrote E3_d3_factorial_runs.csv ({len(raw_rows)} rows), Tab_E3_d3_sdi_fixed, Tab_E3_d3_factorial_2x2x2")


if __name__ == "__main__":
    main()
