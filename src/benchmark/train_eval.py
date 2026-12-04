"""
===============================================================================
BƯỚC 5.2 (VÒNG 2): HUẤN LUYỆN 5 SEEDS & ĐÁNH GIÁ CHÍNH THỨC TRÊN TẬP TEST
                   (src/benchmark/train_eval.py)
===============================================================================
MỤC ĐÍCH CỦA FILE NÀY:
Thực hiện Vòng 2 của Bước 5 (sau khi đã chốt bộ tham số Mốc M2 từ tune_models.py):
1. Đọc bộ siêu tham số đã chốt trong artifacts/params/{task}_{method}_best.json
   và chỉ số chia tập trong artifacts/splits/*.json.
2. Huấn luyện 4 mô hình CPU (lr, rf, xgb, lgbm) qua đủ 5 seeds (0..4) và chấm
   điểm trên tập test bằng MCC (chính), F1, PR-AUC, ROC-AUC + 95% bootstrap CI:
   - --dataset d1 : T1-01 (test 200 dự án), T2-01 (so ngưỡng 0.50 vs tau_val),
                    T7-02 (so ETH vs BSC), lưu model tốt nhất + SHA-256 model_id.
   - --dataset d2 : E1 (repro 2022->2021), T1-02 (orig vs noleak - I2),
                    T2-03 (unseen_mint & non_quote), T1-04 (fair 10k cho TabPFN),
                    T7-01 (độ bền theo năm 2021-2022 -> 2023 vs 2024).
   - --dataset d3 : T1-03 (5 folds x 5 seeds = 25 lượt cho 4 kịch bản all,
                    era_only, no_era, same_era_bzzr0 + tính chỉ số SDI - I3),
                    T2-02 (độ nhạy loại toàn bộ 391 token xung đột).
3. Lưu toàn bộ xác suất dự đoán (preds_*.csv) và bảng kết quả vào results/tables/
   để Bước 6 chạy kiểm định thống kê (McNemar / corrected t-test) và SHAP.

LƯU Ý: Phải chạy tune_models.py --dataset <d1|d2|d3> trước để có file trong
       artifacts/params/ trước khi chạy lệnh này!

CÁCH CHẠY:
  py -3.13 src/benchmark/train_eval.py --dataset d1
  py -3.13 src/benchmark/train_eval.py --dataset d2
  py -3.13 src/benchmark/train_eval.py --dataset d3
===============================================================================
"""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

# Import shared helpers from tune_models.py in the same folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune_models import TUNABLE_METHODS, build_pipeline, load_config
from env_info import save_env

warnings.filterwarnings("ignore")

PARAMS_DIR = os.path.join("artifacts", "params")
MODELS_DIR = os.path.join("artifacts", "models")
TABLES_DIR = os.path.join("results", "tables")


def load_tuned_params(task_tag: str, method: str) -> dict:
    path = os.path.join(PARAMS_DIR, f"{task_tag}_{method}_best.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Không tìm thấy file tham số: {path}\n"
            f"Hãy chạy Vòng 1 trước: py -3.13 src/benchmark/tune_models.py --dataset {task_tag.split('_')[0]}"
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.50) -> dict:
    preds = (probs >= thr).astype(int)
    return {
        "mcc": float(matthews_corrcoef(y_true, preds)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0,
        "roc_auc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0,
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
    }


def bootstrap_mcc_ci(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.50, n_resamples: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    preds = (probs >= thr).astype(int)
    scores = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(float(matthews_corrcoef(y_true[idx], preds[idx])))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def summarize_runs(runs: list) -> dict:
    out = {}
    for k in ["mcc", "f1", "pr_auc", "roc_auc", "precision", "recall", "time_s"]:
        vals = [r[k] for r in runs if k in r]
        if vals:
            out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            out[f"{k}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
    return out


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# D1: TM-RugPull (T1-01, T2-01, T7-02)
# =============================================================================
def eval_d1(seeds: list, n_boot: int):
    print("\n================ EVAL D1 (TM-RugPull) ================")
    df = pd.read_csv(os.path.join("data", "processed", "features_d1.csv"))
    with open(os.path.join("data", "processed", "d1_schema.json"), "r", encoding="utf-8") as f:
        fcols = json.load(f)["feature_columns"]
    with open(os.path.join("artifacts", "splits", "d1_splits.json"), "r", encoding="utf-8") as f:
        sp = json.load(f)

    tr_idx, te_idx = sp["train_full_idx"], sp["test_idx"]
    X_tr = df.loc[tr_idx, fcols].to_numpy()
    y_tr = df.loc[tr_idx, "label"].to_numpy()
    X_te = df.loc[te_idx, fcols].to_numpy()
    y_te = df.loc[te_idx, "label"].to_numpy()
    pw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

    eth_mask = df.loc[te_idx, "chain_eth"].to_numpy() == 1
    bsc_mask = df.loc[te_idx, "chain_bsc"].to_numpy() == 1

    results = {}
    rows_csv = []
    best_method, best_mcc, best_pipe_seed0 = None, -1.0, None

    for method in TUNABLE_METHODS:
        tuned = load_tuned_params("d1", method)
        params = tuned["best_params"]
        val_thr = float(tuned["threshold_study_on_val"]["val_optimal"]["threshold"])

        runs_05, runs_val_thr = [], []
        runs_eth, runs_bsc = [], []
        seed_probs = []

        for s in seeds:
            t0 = time.perf_counter()
            pipe = build_pipeline(method, params, seed=s, pos_weight=pw)
            pipe.fit(X_tr, y_tr)
            probs = pipe.predict_proba(X_te)[:, 1]
            dt = time.perf_counter() - t0
            seed_probs.append(probs)

            if s == seeds[0]:
                # Keep seed-0 fitted pipeline to potentially export as best_model.pkl
                cand_pipe = pipe

            m05 = compute_metrics(y_te, probs, thr=0.50)
            m05["time_s"] = dt
            runs_05.append(m05)

            mvt = compute_metrics(y_te, probs, thr=val_thr)
            runs_val_thr.append(mvt)

            if eth_mask.sum() > 0:
                runs_eth.append(compute_metrics(y_te[eth_mask], probs[eth_mask], thr=0.50))
            if bsc_mask.sum() > 0:
                runs_bsc.append(compute_metrics(y_te[bsc_mask], probs[bsc_mask], thr=0.50))

        mean_probs = np.mean(seed_probs, axis=0)
        ci95 = bootstrap_mcc_ci(y_te, mean_probs, thr=0.50, n_resamples=n_boot)

        # Save per-token test probabilities for McNemar test in Step 6
        pred_df = pd.DataFrame({
            "row_id": df.loc[te_idx, "row_id"].to_numpy(),
            "y_true": y_te,
            "p_rug_mean": mean_probs,
            **{f"p_seed_{s}": sp_arr for s, sp_arr in zip(seeds, seed_probs)},
        })
        pred_df.to_csv(os.path.join(TABLES_DIR, f"preds_d1_{method}.csv"), index=False)

        sum05 = summarize_runs(runs_05)
        sum05["mcc_95ci"] = ci95
        sum_vt = summarize_runs(runs_val_thr)

        results[method] = {
            "at_0_50": sum05,
            "at_val_opt_thr": {"val_opt_threshold": val_thr, **sum_vt},
            "chain_robustness_t7": {
                "eth_n": int(eth_mask.sum()),
                "eth_mcc_mean": summarize_runs(runs_eth).get("mcc_mean"),
                "bsc_n": int(bsc_mask.sum()),
                "bsc_mcc_mean": summarize_runs(runs_bsc).get("mcc_mean"),
            },
        }
        rows_csv.append({
            "dataset": "D1_TM_RugPull",
            "setting": "temporal_80_20",
            "method": method,
            **sum05,
            "mcc_ci_lo": ci95[0],
            "mcc_ci_hi": ci95[1],
        })
        print(
            f"  [D1 {method:4s}] MCC={sum05['mcc_mean']:.4f}±{sum05['mcc_std']:.4f} "
            f"(95% CI {ci95}) | F1={sum05['f1_mean']:.4f} | PR-AUC={sum05['pr_auc_mean']:.4f} | "
            f"at val_thr({val_thr:.2f}) MCC={sum_vt['mcc_mean']:.4f}"
        )

        if sum05["mcc_mean"] > best_mcc:
            best_mcc = sum05["mcc_mean"]
            best_method = method
            best_pipe_seed0 = cand_pipe

    # Export best D1 model + SHA-256 model_id for Step 6a Reporter / RugRiskRegistry.vy
    best_model_path = os.path.join(MODELS_DIR, "d1_best_model.pkl")
    joblib.dump(best_pipe_seed0, best_model_path)
    model_id = sha256_file(best_model_path)
    best_meta = {
        "dataset": "D1_TM_RugPull",
        "best_method": best_method,
        "test_mcc_mean": best_mcc,
        "model_path": best_model_path.replace("\\", "/"),
        "model_id_sha256": model_id,
        "val_threshold_bps": load_tuned_params("d1", best_method)["threshold_study_on_val"]["val_optimal"]["threshold_bps"],
    }
    with open(os.path.join(MODELS_DIR, "d1_best_model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(best_meta, f, indent=2)

    with open(os.path.join(TABLES_DIR, "eval_d1_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"results": results, "best_model": best_meta}, f, indent=2)
    pd.DataFrame(rows_csv).to_csv(os.path.join(TABLES_DIR, "eval_d1_summary.csv"), index=False)
    print(f"\n  -> Best D1 model: {best_method} (MCC={best_mcc:.4f}) saved to {best_model_path}")
    print(f"  -> model_id (SHA-256): {model_id}")


# =============================================================================
# D2: SolRPDS (E1 repro, T1-02 I2, T1-04 fair 10k, T2-03 unseen/non-quote, T7-01 drift)
# =============================================================================
def eval_d2(seeds: list, n_boot: int):
    print("\n================ EVAL D2 (SolRPDS) ================")
    df_orig = pd.read_csv(os.path.join("data", "processed", "features_d2_orig.csv"))
    df_nl = pd.read_csv(os.path.join("data", "processed", "features_d2_noleak.csv"))
    with open(os.path.join("data", "processed", "d2_schema.json"), "r", encoding="utf-8") as f:
        sc = json.load(f)
    with open(os.path.join("artifacts", "splits", "d2_splits.json"), "r", encoding="utf-8") as f:
        sp = json.load(f)

    f_orig = sc["orig_feature_columns"]
    f_nl = sc["noleak_feature_columns"]
    summary = {"repro_2022_to_2021": {}, "forward_orig": {}, "forward_noleak": {},
               "forward_noleak_unseen_mint": {}, "forward_noleak_non_quote": {},
               "fair_10k_noleak": {}, "temporal_drift_t7": {}}
    rows_csv = []

    # 1. E1 Baseline reproduction: train 2022 -> test 2021 (default settings)
    print("\n-- [E1] Repro [1]: train 2022 -> test 2021 (orig 5 features, no LAST_*) --")
    X_rtr = df_orig.loc[sp["repro_train_idx"], f_orig].to_numpy()
    y_rtr = df_orig.loc[sp["repro_train_idx"], "label"].to_numpy()
    X_rte = df_orig.loc[sp["repro_test_idx"], f_orig].to_numpy()
    y_rte = df_orig.loc[sp["repro_test_idx"], "label"].to_numpy()
    pw_r = float((y_rtr == 0).sum() / max((y_rtr == 1).sum(), 1))

    for m in ["adaboost", "rf", "xgb"]:
        t0 = time.perf_counter()
        if m == "adaboost":
            pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", AdaBoostClassifier(random_state=0))])
        else:
            pipe = build_pipeline(m, {}, seed=0, pos_weight=pw_r)
        pipe.fit(X_rtr, y_rtr)
        met = compute_metrics(y_rte, pipe.predict_proba(X_rte)[:, 1])
        met["time_s"] = round(time.perf_counter() - t0, 2)
        summary["repro_2022_to_2021"][m] = {k: round(v, 4) for k, v in met.items()}
        print(f"  [Repro {m:8s}] MCC={met['mcc']:.4f} | F1={met['f1']:.4f} | ROC-AUC={met['roc_auc']:.4f}")

    # 2. T1-02 & T2-03: Forward 2021-2023 -> 2024 (orig vs noleak)
    tr_idx = sp["forward_train_full_idx"]
    te_idx = sp["forward_test_idx"]
    unseen_pos = np.isin(te_idx, sp["forward_test_unseen_mint_idx"])
    nonq_pos = np.isin(te_idx, sp["forward_test_non_quote_idx"])

    for task_tag, out_key, df_cur, fcols in [
        ("d2_orig", "forward_orig", df_orig, f_orig),
        ("d2_noleak", "forward_noleak", df_nl, f_nl),
    ]:
        print(f"\n-- [T1-02] Forward 2021-2023 -> 2024 ({task_tag}, 5 seeds) --")
        X_tr = df_cur.loc[tr_idx, fcols].to_numpy()
        y_tr = df_cur.loc[tr_idx, "label"].to_numpy()
        X_te = df_cur.loc[te_idx, fcols].to_numpy()
        y_te = df_cur.loc[te_idx, "label"].to_numpy()
        pw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

        for method in TUNABLE_METHODS:
            params = load_tuned_params(task_tag, method)["best_params"]
            runs, runs_un, runs_nq = [], [], []
            seed_probs = []
            for s in seeds:
                t0 = time.perf_counter()
                pipe = build_pipeline(method, params, seed=s, pos_weight=pw)
                pipe.fit(X_tr, y_tr)
                probs = pipe.predict_proba(X_te)[:, 1]
                dt = time.perf_counter() - t0
                seed_probs.append(probs)

                m_all = compute_metrics(y_te, probs)
                m_all["time_s"] = dt
                runs.append(m_all)

                if out_key == "forward_noleak":
                    runs_un.append(compute_metrics(y_te[unseen_pos], probs[unseen_pos]))
                    runs_nq.append(compute_metrics(y_te[nonq_pos], probs[nonq_pos]))

            mean_probs = np.mean(seed_probs, axis=0)
            ci95 = bootstrap_mcc_ci(y_te, mean_probs, n_resamples=n_boot)
            sum_m = summarize_runs(runs)
            sum_m["mcc_95ci"] = ci95
            summary[out_key][method] = sum_m
            rows_csv.append({"dataset": "D2_SolRPDS", "setting": task_tag, "method": method, **sum_m, "mcc_ci_lo": ci95[0], "mcc_ci_hi": ci95[1]})

            # Save probabilities for McNemar paired tests
            pd.DataFrame({"row_id": df_cur.loc[te_idx, "row_id"].to_numpy(), "y_true": y_te, "p_rug_mean": mean_probs}).to_csv(
                os.path.join(TABLES_DIR, f"preds_{task_tag}_{method}.csv"), index=False
            )
            print(f"  [{task_tag:9s} {method:4s}] MCC={sum_m['mcc_mean']:.4f}±{sum_m['mcc_std']:.4f} (95% CI {ci95}) | F1={sum_m['f1_mean']:.4f} | PR-AUC={sum_m['pr_auc_mean']:.4f}")

            if out_key == "forward_noleak":
                summary["forward_noleak_unseen_mint"][method] = summarize_runs(runs_un)
                summary["forward_noleak_non_quote"][method] = summarize_runs(runs_nq)

    # 3. T1-04: Fair 10,000-row sample comparison (for TabPFN parity)
    print("\n-- [T1-04] Fair 10,000-row sample (d2_noleak, 5 seeds) --")
    X_te_nl = df_nl.loc[te_idx, f_nl].to_numpy()
    y_te_nl = df_nl.loc[te_idx, "label"].to_numpy()
    for method in TUNABLE_METHODS:
        params = load_tuned_params("d2_noleak", method)["best_params"]
        runs_10k = []
        seed_probs = []
        for s in seeds:
            sub_idx = sp["fair_10k_by_seed"][str(s)]
            X_sub = df_nl.loc[sub_idx, f_nl].to_numpy()
            y_sub = df_nl.loc[sub_idx, "label"].to_numpy()
            pw = float((y_sub == 0).sum() / max((y_sub == 1).sum(), 1))
            t0 = time.perf_counter()
            pipe = build_pipeline(method, params, seed=s, pos_weight=pw)
            pipe.fit(X_sub, y_sub)
            probs = pipe.predict_proba(X_te_nl)[:, 1]
            seed_probs.append(probs)
            m10 = compute_metrics(y_te_nl, probs)
            m10["time_s"] = time.perf_counter() - t0
            runs_10k.append(m10)
        sum10 = summarize_runs(runs_10k)
        summary["fair_10k_noleak"][method] = sum10

        mean_probs = np.mean(seed_probs, axis=0)
        pd.DataFrame({
            "row_id": df_nl.loc[te_idx, "row_id"].to_numpy(),
            "y_true": y_te_nl,
            "p_rug_mean": mean_probs,
            **{f"p_seed_{s}": sp_arr for s, sp_arr in zip(seeds, seed_probs)},
        }).to_csv(os.path.join(TABLES_DIR, f"preds_d2_noleak_fair10k_{method}.csv"), index=False)

        rows_csv.append({"dataset": "D2_SolRPDS", "setting": "d2_noleak_fair10k", "method": method, **sum10})
        print(f"  [Fair10k {method:4s}] MCC={sum10['mcc_mean']:.4f}±{sum10['mcc_std']:.4f} | F1={sum10['f1_mean']:.4f}")

    # 4. T7-01: Temporal drift (train 2021-2022 -> test 2023 vs 2024)
    print("\n-- [T7-01] Temporal drift: train 2021-2022 -> test 2023 vs 2024 (d2_noleak) --")
    X_dtr = df_nl.loc[sp["drift_train_idx"], f_nl].to_numpy()
    y_dtr = df_nl.loc[sp["drift_train_idx"], "label"].to_numpy()
    X_d23 = df_nl.loc[sp["drift_test_2023_idx"], f_nl].to_numpy()
    y_d23 = df_nl.loc[sp["drift_test_2023_idx"], "label"].to_numpy()
    pw_d = float((y_dtr == 0).sum() / max((y_dtr == 1).sum(), 1))

    for method in TUNABLE_METHODS:
        params = load_tuned_params("d2_noleak", method)["best_params"]
        r23, r24 = [], []
        for s in seeds:
            pipe = build_pipeline(method, params, seed=s, pos_weight=pw_d)
            pipe.fit(X_dtr, y_dtr)
            r23.append(compute_metrics(y_d23, pipe.predict_proba(X_d23)[:, 1]))
            r24.append(compute_metrics(y_te_nl, pipe.predict_proba(X_te_nl)[:, 1]))
        s23, s24 = summarize_runs(r23), summarize_runs(r24)
        drop = round(s23["mcc_mean"] - s24["mcc_mean"], 4)
        summary["temporal_drift_t7"][method] = {"test_2023": s23, "test_2024": s24, "mcc_drop_23_to_24": drop}
        print(f"  [Drift {method:4s}] 2023 MCC={s23['mcc_mean']:.4f} -> 2024 MCC={s24['mcc_mean']:.4f} (drop={drop:+.4f})")

    with open(os.path.join(TABLES_DIR, "eval_d2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(rows_csv).to_csv(os.path.join(TABLES_DIR, "eval_d2_summary.csv"), index=False)


# =============================================================================
# D3: RPHunter Bytecode (T1-03 5x5 CV & SDI, T2-02 conflict sensitivity)
# =============================================================================
def eval_d3(seeds: list):
    print("\n================ EVAL D3 (RPHunter Bytecode) ================")
    df = pd.read_csv(os.path.join("data", "processed", "d3_features_clean.csv"))
    with open(os.path.join("data", "processed", "d3_features_groups.json"), "r", encoding="utf-8") as f:
        grp = json.load(f)["feature_groups"]
    with open(os.path.join("artifacts", "splits", "d3_splits.json"), "r", encoding="utf-8") as f:
        sp = json.load(f)

    f_all = grp["size"] + grp["selector"] + grp["era"] + grp["opcode"]
    f_era = grp["era"]
    f_no_era = grp["size"] + grp["selector"] + grp["opcode"]

    # Build sensitivity 5x5 folds excluding all 391 conflict-group tokens (T2-02)
    sens_idx = np.array(sp["sensitivity_no_conflict_idx"])
    y_sens = df.loc[sens_idx, "label"].to_numpy()
    g_sens = df.loc[sens_idx, "dup_group"].to_numpy()
    sens_folds_by_seed = {}
    for s in seeds:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)
        sens_folds_by_seed[str(s)] = [
            {"fold": fi, "train_idx": sens_idx[tr].tolist(), "test_idx": sens_idx[te].tolist()}
            for fi, (tr, te) in enumerate(sgkf.split(sens_idx, y_sens, g_sens))
        ]

    settings = [
        ("all", f_all, sp["cv_folds_by_seed"]),
        ("era_only", f_era, sp["cv_folds_by_seed"]),
        ("no_era", f_no_era, sp["cv_folds_by_seed"]),
        ("same_era_bzzr0", f_no_era, sp["same_era_bzzr0_folds_by_seed"]),
        ("sensitivity_no_conflict", f_all, sens_folds_by_seed),
    ]

    fold_rows = []
    summary = {name: {} for name, _, _ in settings}
    rows_csv = []

    for setting_name, fcols, folds_by_seed in settings:
        print(f"\n-- [D3 {setting_name}] 5 folds x {len(seeds)} seeds ({5*len(seeds)} runs) --")
        X_full = df[fcols].to_numpy()
        y_full = df["label"].to_numpy()

        for method in TUNABLE_METHODS:
            params = load_tuned_params("d3_all", method)["best_params"]
            runs = []
            for s in seeds:
                for fold in folds_by_seed[str(s)]:
                    tr_i, te_i = fold["train_idx"], fold["test_idx"]
                    pw = float((y_full[tr_i] == 0).sum() / max((y_full[tr_i] == 1).sum(), 1))
                    t0 = time.perf_counter()
                    pipe = build_pipeline(method, params, seed=s, pos_weight=pw)
                    pipe.fit(X_full[tr_i], y_full[tr_i])
                    probs = pipe.predict_proba(X_full[te_i])[:, 1]
                    met = compute_metrics(y_full[te_i], probs)
                    met["time_s"] = time.perf_counter() - t0
                    runs.append(met)
                    fold_rows.append({
                        "setting": setting_name,
                        "method": method,
                        "seed": s,
                        "fold": fold["fold"],
                        **{k: round(v, 6) for k, v in met.items()},
                    })

            sum_m = summarize_runs(runs)
            summary[setting_name][method] = sum_m
            rows_csv.append({"dataset": "D3_RPHunter", "setting": setting_name, "method": method, **sum_m})
            print(f"  [D3 {setting_name:23s} {method:4s}] MCC={sum_m['mcc_mean']:.4f}±{sum_m['mcc_std']:.4f} | F1={sum_m['f1_mean']:.4f}±{sum_m['f1_std']:.4f}")

    # Compute Shortcut-Dependence Index: SDI = F1(all) - F1(same_era_bzzr0)
    shortcut_rows = []
    sdi_map = {}
    for method in TUNABLE_METHODS:
        f1_all = summary["all"][method]["f1_mean"]
        f1_era = summary["era_only"][method]["f1_mean"]
        f1_no = summary["no_era"][method]["f1_mean"]
        f1_se = summary["same_era_bzzr0"][method]["f1_mean"]
        sdi = round(f1_all - f1_se, 4)
        sdi_map[method] = sdi
        shortcut_rows.append({
            "method": method,
            "f1_all": f1_all,
            "f1_era_only": f1_era,
            "f1_no_era": f1_no,
            "f1_same_era_bzzr0": f1_se,
            "sdi_f1": sdi,
        })
    summary["sdi_f1"] = sdi_map
    print(f"\n  -> D3 Shortcut-Dependence Index (SDI = F1_all - F1_same_era): {sdi_map}")

    pd.DataFrame(fold_rows).to_csv(os.path.join(TABLES_DIR, "d3_fold_runs.csv"), index=False)
    pd.DataFrame(shortcut_rows).to_csv(os.path.join(TABLES_DIR, "shortcut.csv"), index=False)
    pd.DataFrame(rows_csv).to_csv(os.path.join(TABLES_DIR, "eval_d3_summary.csv"), index=False)
    with open(os.path.join(TABLES_DIR, "eval_d3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main():
    cfg = load_config()
    seeds = list(cfg["protocol"]["seeds"])
    n_boot = int(cfg["protocol"]["bootstrap_resamples"])

    parser = argparse.ArgumentParser(description="Step 5.2: Train 5 seeds with frozen M2 params and evaluate on test.")
    parser.add_argument("--dataset", choices=["d1", "d2", "d3", "all"], required=True)
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    targets = ["d1", "d2", "d3"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        save_env(f"train_eval_{ds}", extra={"stage": "train_eval", "dataset": ds, "seeds": seeds})
        if ds == "d1":
            eval_d1(seeds, n_boot)
        elif ds == "d2":
            eval_d2(seeds, n_boot)
        elif ds == "d3":
            eval_d3(seeds)


if __name__ == "__main__":
    main()