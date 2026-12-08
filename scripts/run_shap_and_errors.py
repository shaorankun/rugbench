"""SHAP feature attribution (shap.TreeExplainer), cross-seed stability, and error analysis.

Computes exact TreeSHAP values via `shap.TreeExplainer` across 5 seeds for
Random Forest (best D1 model), XGBoost, and LightGBM, plus concrete error analysis
on D1 test projects.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "benchmark"))

from train_eval import load_tuned_params  # noqa: E402
from tune_models import build_pipeline  # noqa: E402

TABLES_DIR = ROOT / "results" / "tables"
PROC_DIR = ROOT / "results" / "processed"
DATA_DIR = ROOT / "data" / "processed"
SPLITS_DIR = ROOT / "artifacts" / "splits"

SEEDS = [0, 1, 2, 3, 4]


def _shap_abs_mean(pipe, X_eval: np.ndarray) -> np.ndarray:
    """Return mean(|SHAP|) per feature for class 1 using shap.TreeExplainer."""
    X_imp = pipe.named_steps["imp"].transform(X_eval)
    clf = pipe.named_steps["clf"]
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_imp)
    if isinstance(sv, list):
        vals = np.asarray(sv[1])
    else:
        arr = np.asarray(sv)
        vals = arr[:, :, 1] if arr.ndim == 3 else arr
    return np.mean(np.abs(vals), axis=0)


def _mean_pairwise_spearman(seed_vectors: list[np.ndarray]) -> float:
    rhos = []
    for i in range(len(seed_vectors)):
        for j in range(i + 1, len(seed_vectors)):
            rho, _ = spearmanr(seed_vectors[i], seed_vectors[j])
            if not np.isnan(rho):
                rhos.append(float(rho))
    return float(np.mean(rhos)) if rhos else 1.0


def _save_table(df: pd.DataFrame, stem: str, caption: str) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES_DIR / f"{stem}.csv", index=False)
    with open(TABLES_DIR / f"{stem}.tex", "w", encoding="utf-8") as f:
        f.write(df.to_latex(index=False, escape=True, na_rep="--", caption=caption, label=f"tab:{stem}"))
    print(f"[shap] wrote {stem}.csv and {stem}.tex")


def run_d1_shap() -> dict:
    df = pd.read_csv(DATA_DIR / "features_d1.csv")
    with open(DATA_DIR / "d1_schema.json", "r", encoding="utf-8") as f:
        fcols = json.load(f)["feature_columns"]
    with open(SPLITS_DIR / "d1_splits.json", "r", encoding="utf-8") as f:
        sp = json.load(f)

    X_tr = df.loc[sp["train_full_idx"], fcols].to_numpy()
    y_tr = df.loc[sp["train_full_idx"], "label"].to_numpy()
    X_te = df.loc[sp["test_idx"], fcols].to_numpy()
    pw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

    rf_params = load_tuned_params("d1", "rf")["best_params"]
    xgb_params = load_tuned_params("d1", "xgb")["best_params"]
    lgbm_params = load_tuned_params("d1", "lgbm")["best_params"]

    rf_vecs, xgb_vecs, lgbm_vecs = [], [], []
    for s in SEEDS:
        pr = build_pipeline("rf", rf_params, seed=s, pos_weight=pw)
        pr.fit(X_tr, y_tr)
        rf_vecs.append(_shap_abs_mean(pr, X_te))

        px = build_pipeline("xgb", xgb_params, seed=s, pos_weight=pw)
        px.fit(X_tr, y_tr)
        xgb_vecs.append(_shap_abs_mean(px, X_te))

        pl = build_pipeline("lgbm", lgbm_params, seed=s, pos_weight=pw)
        pl.fit(X_tr, y_tr)
        lgbm_vecs.append(_shap_abs_mean(pl, X_te))

    rf_arr = np.vstack(rf_vecs)
    xgb_arr = np.vstack(xgb_vecs)
    lgbm_arr = np.vstack(lgbm_vecs)

    df_imp = pd.DataFrame({
        "Feature": fcols,
        "RF_SHAP_mean": rf_arr.mean(axis=0),
        "RF_SHAP_sd": rf_arr.std(axis=0, ddof=1),
        "XGB_SHAP_mean": xgb_arr.mean(axis=0),
        "XGB_SHAP_sd": xgb_arr.std(axis=0, ddof=1),
        "LGBM_SHAP_mean": lgbm_arr.mean(axis=0),
        "LGBM_SHAP_sd": lgbm_arr.std(axis=0, ddof=1),
    }).sort_values("RF_SHAP_mean", ascending=False).reset_index(drop=True)

    top10 = df_imp.head(10).copy()
    for col in ["RF_SHAP_mean", "RF_SHAP_sd", "XGB_SHAP_mean", "XGB_SHAP_sd", "LGBM_SHAP_mean", "LGBM_SHAP_sd"]:
        top10[col] = top10[col].round(4)

    _save_table(
        top10,
        "Tab_SHAP_d1_top10",
        "D1 (TM-RugPull) Top-10 features by shap.TreeExplainer mean |SHAP| across 5 seeds (RF best model, XGBoost, LightGBM).",
    )
    return {
        "rf_spearman_stability": round(_mean_pairwise_spearman(rf_vecs), 4),
        "xgb_spearman_stability": round(_mean_pairwise_spearman(xgb_vecs), 4),
        "lgbm_spearman_stability": round(_mean_pairwise_spearman(lgbm_vecs), 4),
        "top10": top10.to_dict(orient="records"),
    }


def run_d2_shap() -> dict:
    df = pd.read_csv(DATA_DIR / "features_d2_noleak.csv")
    with open(DATA_DIR / "d2_schema.json", "r", encoding="utf-8") as f:
        fcols = json.load(f)["noleak_feature_columns"]
    with open(SPLITS_DIR / "d2_splits.json", "r", encoding="utf-8") as f:
        sp = json.load(f)

    X_tr = df.loc[sp["forward_train_full_idx"], fcols].to_numpy()
    y_tr = df.loc[sp["forward_train_full_idx"], "label"].to_numpy()

    # Deterministic 10,000-row sample of 2024 test for fast exact TreeSHAP across 5 seeds
    rng = np.random.default_rng(42)
    te_idx = np.asarray(sp["forward_test_idx"])
    eval_idx = rng.choice(te_idx, size=min(10000, len(te_idx)), replace=False)
    X_ev = df.loc[eval_idx, fcols].to_numpy()
    pw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

    xgb_params = load_tuned_params("d2_noleak", "xgb")["best_params"]
    vecs = []
    for s in SEEDS:
        px = build_pipeline("xgb", xgb_params, seed=s, pos_weight=pw)
        px.fit(X_tr, y_tr)
        vecs.append(_shap_abs_mean(px, X_ev))
    arr = np.vstack(vecs)
    df_d2 = pd.DataFrame({
        "Feature": fcols,
        "XGB_SHAP_mean": np.round(arr.mean(axis=0), 4),
        "XGB_SHAP_sd": np.round(arr.std(axis=0, ddof=1), 4),
    }).sort_values("XGB_SHAP_mean", ascending=False).reset_index(drop=True)

    return {
        "n_eval": len(eval_idx),
        "xgb_spearman_stability": round(_mean_pairwise_spearman(vecs), 4),
        "features": df_d2.to_dict(orient="records"),
    }


def run_d3_shap() -> dict:
    df = pd.read_csv(DATA_DIR / "d3_features_clean.csv")
    with open(DATA_DIR / "d3_features_groups.json", "r", encoding="utf-8") as f:
        grp = json.load(f)["feature_groups"]
    with open(SPLITS_DIR / "d3_splits.json", "r", encoding="utf-8") as f:
        sp = json.load(f)

    f_all = grp["size"] + grp["selector"] + grp["era"] + grp["opcode"]
    f_no_era = grp["size"] + grp["selector"] + grp["opcode"]

    xgb_params = load_tuned_params("d3_all", "xgb")["best_params"]
    y_full = df["label"].to_numpy()

    out = {}
    for key, fcols in [("all", f_all), ("no_era", f_no_era)]:
        X_full = df[fcols].to_numpy()
        vecs = []
        for s in SEEDS:
            fold0 = sp["cv_folds_by_seed"][str(s)][0]
            tr_i, te_i = fold0["train_idx"], fold0["test_idx"]
            pw = float((y_full[tr_i] == 0).sum() / max((y_full[tr_i] == 1).sum(), 1))
            px = build_pipeline("xgb", xgb_params, seed=s, pos_weight=pw)
            px.fit(X_full[tr_i], y_full[tr_i])
            vecs.append(_shap_abs_mean(px, X_full[te_i]))
        arr = np.vstack(vecs)
        df_s = pd.DataFrame({
            "Feature": fcols,
            "XGB_SHAP_mean": np.round(arr.mean(axis=0), 4),
            "XGB_SHAP_sd": np.round(arr.std(axis=0, ddof=1), 4),
        }).sort_values("XGB_SHAP_mean", ascending=False).reset_index(drop=True)
        out[key] = {
            "xgb_spearman_stability": round(_mean_pairwise_spearman(vecs), 4),
            "top10": df_s.head(10).to_dict(orient="records"),
        }
        if key == "no_era":
            _save_table(
                df_s.head(10),
                "Tab_SHAP_d3_no_era_top10",
                "D3 (RPHunter no_era, 161 features) Top-10 features by shap.TreeExplainer (XGBoost, 5 seeds), showing implicit compiler-era opcodes.",
            )
    return out


def run_error_analysis() -> dict:
    df_feat = pd.read_csv(DATA_DIR / "features_d1.csv")
    df_rf = pd.read_csv(TABLES_DIR / "preds_d1_rf.csv").rename(columns={"p_rug_mean": "p_rf"})
    df_tab = pd.read_csv(TABLES_DIR / "preds_d1_tabpfn.csv")[["row_id", "p_rug_mean"]].rename(columns={"p_rug_mean": "p_tabpfn"})
    merged = df_rf[["row_id", "y_true", "p_rf"]].merge(df_tab, on="row_id").merge(df_feat, on="row_id", suffixes=("", "_dup"))

    chain_cols = [c for c in merged.columns if c.startswith("chain_") and not c.startswith("chain_type_")]
    merged["chain"] = merged[chain_cols].idxmax(axis=1).str.replace("chain_", "").str.upper()

    fps = merged[(merged["y_true"] == 0) & (merged["p_rf"] >= 0.50)].sort_values("p_rf", ascending=False).head(3)
    fns = merged[(merged["y_true"] == 1) & (merged["p_rf"] < 0.50)].sort_values("p_rf", ascending=True).head(3)

    rows = []
    for err_type, sub in [("False Positive (Benign flagged)", fps), ("False Negative (Rug missed)", fns)]:
        for _, r in sub.iterrows():
            n_tx = int(round(np.expm1(r["n_transactions_log1p"])))
            conc = float(np.expm1(r["token_concentration_log1p"]))
            p_q1 = float(np.expm1(r["max_price_q1_log1p"]))
            p_q4 = float(np.expm1(r["max_price_q4_log1p"]))
            rows.append({
                "Error Type": err_type,
                "row_id": int(r["row_id"]),
                "start_date": r["start_date"],
                "Chain": r["chain"],
                "y_true": int(r["y_true"]),
                "RF p_rug": round(float(r["p_rf"]), 4),
                "TabPFN p_rug": round(float(r["p_tabpfn"]), 4),
                "n_tx": n_tx,
                "token_conc": round(conc, 4),
                "has_web/X": f"{int(r['has_website'])}/{int(r['has_x_profile'])}",
                "maxP Q1->Q4": f"{p_q1:.3g}->{p_q4:.3g}",
            })

    df_err = pd.DataFrame(rows)
    _save_table(
        df_err,
        "Tab_Error_Analysis_d1",
        "Error analysis on D1 test (n=200): top-3 highest-confidence False Positives and False Negatives of best RF model with TabPFN comparison.",
    )

    n_fp_rf = int(((merged["y_true"] == 0) & (merged["p_rf"] >= 0.50)).sum())
    n_fn_rf = int(((merged["y_true"] == 1) & (merged["p_rf"] < 0.50)).sum())
    n_fp_tab = int(((merged["y_true"] == 0) & (merged["p_tabpfn"] >= 0.50)).sum())
    n_fn_tab = int(((merged["y_true"] == 1) & (merged["p_tabpfn"] < 0.50)).sum())
    return {
        "d1_rf_counts": {"tp": int(((merged["y_true"] == 1) & (merged["p_rf"] >= 0.50)).sum()), "fp": n_fp_rf, "fn": n_fn_rf, "tn": int(((merged["y_true"] == 0) & (merged["p_rf"] < 0.50)).sum())},
        "d1_tabpfn_counts": {"tp": int(((merged["y_true"] == 1) & (merged["p_tabpfn"] >= 0.50)).sum()), "fp": n_fp_tab, "fn": n_fn_tab, "tn": int(((merged["y_true"] == 0) & (merged["p_tabpfn"] < 0.50)).sum())},
        "cases": rows,
    }


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    d1_res = run_d1_shap()
    d2_res = run_d2_shap()
    d3_res = run_d3_shap()
    err_res = run_error_analysis()

    summary = {
        "d1": d1_res,
        "d2": d2_res,
        "d3": d3_res,
        "error_analysis": err_res,
    }
    with open(PROC_DIR / "shap_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[shap] wrote {(PROC_DIR / 'shap_summary.json').as_posix()}")


if __name__ == "__main__":
    main()
