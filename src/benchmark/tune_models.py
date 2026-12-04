"""
===============================================================================
BƯỚC 5.1 (VÒNG 1): HIỆU CHỈNH SIÊU THAM SỐ BẰNG OPTUNA TRÊN TẬP VALIDATION
                   (src/benchmark/tune_models.py)
===============================================================================
MỤC ĐÍCH CỦA FILE NÀY:
Thực hiện Vòng 1 của Bước 5 (đạt Mốc M2 - Chốt cấu hình):
1. Đọc luật thi chung từ configs/experiment.yaml (50 lượt Optuna, tối ưu MCC)
   và chỉ số chia tập từ artifacts/splits/*.json.
2. CHỈ DÙNG tập train và val — TUYỆT ĐỐI KHÔNG ĐỤNG TỚI TẬP TEST.
3. Với mỗi mô hình (lr, rf, xgb, lgbm):
   - Chạy trước 1 lượt mặc định (default) trên val để làm mốc đối chiếu.
   - Chạy đúng 50 lượt Optuna TPE trên val theo đúng khoảng tìm kiếm đã đăng
     ký ở Báo cáo Tuần 4 (Mục 1.4).
   - So sánh: Default val MCC vs. Tuned val MCC, kèm train MCC để kiểm tra
     xem có bị học thuộc lòng (overfitting) không.
   - Dò ngưỡng cảnh báo tối ưu (tau_val -> threshold_bps) ngay trên tập val
     kèm Precision / Recall tại ngưỡng đó (đáp ứng góp ý giảng viên Tuần 3).
4. Lưu bộ tham số tốt nhất ra artifacts/params/{task}_{method}_best.json
   để nhóm kiểm duyệt, chốt Mốc M2, rồi dùng cho Lệnh 2 (train_eval.py).

CÁCH CHẠY:
  py -3.13 src/benchmark/tune_models.py --dataset d1
  py -3.13 src/benchmark/tune_models.py --dataset d2
  py -3.13 src/benchmark/tune_models.py --dataset d3
===============================================================================
"""
import argparse
import json
import os
import time
import warnings
import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from env_info import save_env

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

PARAMS_DIR = os.path.join("artifacts", "params")
TUNABLE_METHODS = ["lr", "rf", "xgb", "lgbm"]


def load_config() -> dict:
    with open(os.path.join("configs", "experiment.yaml"), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_pipeline(method: str, params: dict, seed: int, pos_weight: float) -> Pipeline:
    """Build preprocessing + classifier pipeline for a given method and parameter dict."""
    if method == "lr":
        clf = LogisticRegression(
            C=params.get("C", 1.0),
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])
    elif method == "rf":
        clf = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 200),
            max_depth=params.get("max_depth", None),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", clf)])
    elif method == "xgb":
        clf = XGBClassifier(
            n_estimators=params.get("n_estimators", 200),
            learning_rate=params.get("learning_rate", 0.1),
            max_depth=params.get("max_depth", 6),
            subsample=params.get("subsample", 1.0),
            colsample_bytree=params.get("colsample_bytree", 1.0),
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=seed,
            verbosity=0,
        )
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", clf)])
    elif method == "lgbm":
        clf = LGBMClassifier(
            n_estimators=params.get("n_estimators", 200),
            num_leaves=params.get("num_leaves", 31),
            learning_rate=params.get("learning_rate", 0.1),
            colsample_bytree=params.get("colsample_bytree", 1.0),
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        )
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", clf)])
    raise ValueError(f"Unsupported method: {method}")


def suggest_params(trial: optuna.Trial, method: str) -> dict:
    """Exact hyperparameter search spaces pre-registered in Week 4 Report Section 1.4."""
    if method == "lr":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}
    elif method == "rf":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 30),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        }
    elif method == "xgb":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }
    elif method == "lgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000, step=50),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }
    raise ValueError(f"Unsupported method: {method}")


def find_best_threshold(y_val: np.ndarray, probs: np.ndarray) -> dict:
    """Sweep probability thresholds in [0.10, 0.90] to maximize validation MCC."""
    best_thr, best_mcc = 0.50, -1.0
    for thr in np.linspace(0.10, 0.90, 81):
        preds = (probs >= thr).astype(int)
        sc = float(matthews_corrcoef(y_val, preds))
        if sc > best_mcc:
            best_mcc = sc
            best_thr = float(thr)

    def metrics_at(t: float) -> dict:
        pr = (probs >= t).astype(int)
        return {
            "threshold": round(t, 2),
            "threshold_bps": int(round(t * 10000)),
            "mcc": round(float(matthews_corrcoef(y_val, pr)), 4),
            "f1": round(float(f1_score(y_val, pr, zero_division=0)), 4),
            "precision": round(float(precision_score(y_val, pr, zero_division=0)), 4),
            "recall": round(float(recall_score(y_val, pr, zero_division=0)), 4),
        }

    return {
        "val_optimal": metrics_at(best_thr),
        "val_at_0_50": metrics_at(0.50),
        "val_at_0_70": metrics_at(0.70),
    }


def save_tuning_result(task_tag: str, method: str, result: dict) -> None:
    out_file = os.path.join(PARAMS_DIR, f"{task_tag}_{method}_best.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    opt_t = result["threshold_study_on_val"]["val_optimal"]
    print(
        f"  [{method:4s}] default val MCC={result['default_val_mcc']:.4f} -> "
        f"tuned val MCC={result['tuned_val_mcc']:.4f} ({result['delta_val_mcc']:+.4f}) | "
        f"train MCC={result['train_mcc_at_0_50']:.4f} | "
        f"opt_thr={opt_t['threshold_bps']}bps (P={opt_t['precision']:.3f}, R={opt_t['recall']:.3f}) | "
        f"{result['tuning_time_s']}s"
    )


def tune_holdout(task_tag: str, X_tr, y_tr, X_val, y_val, n_trials: int, seed: int = 0) -> dict:
    """Tune all 4 methods on a fixed temporal (train, val) split."""
    pw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    summary = {}
    print(f"\n=== TUNING {task_tag} (train={len(y_tr):,}, val={len(y_val):,}, trials={n_trials}) ===")

    for method in TUNABLE_METHODS:
        t0 = time.perf_counter()

        default_pipe = build_pipeline(method, {}, seed=seed, pos_weight=pw)
        default_pipe.fit(X_tr, y_tr)
        def_val_probs = default_pipe.predict_proba(X_val)[:, 1]
        def_val_mcc = float(matthews_corrcoef(y_val, (def_val_probs >= 0.5).astype(int)))

        def objective(trial: optuna.Trial) -> float:
            params = suggest_params(trial, method)
            pipe = build_pipeline(method, params, seed=seed, pos_weight=pw)
            pipe.fit(X_tr, y_tr)
            probs = pipe.predict_proba(X_val)[:, 1]
            return float(matthews_corrcoef(y_val, (probs >= 0.5).astype(int)))

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=seed),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        best_params = study.best_params
        best_val_mcc = float(study.best_value)

        if def_val_mcc > best_val_mcc:
            best_params = {}
            best_val_mcc = def_val_mcc
            val_probs = def_val_probs
            tr_probs = default_pipe.predict_proba(X_tr)[:, 1]
            used_default_fallback = True
        else:
            best_pipe = build_pipeline(method, best_params, seed=seed, pos_weight=pw)
            best_pipe.fit(X_tr, y_tr)
            tr_probs = best_pipe.predict_proba(X_tr)[:, 1]
            val_probs = best_pipe.predict_proba(X_val)[:, 1]
            used_default_fallback = False

        train_mcc = float(matthews_corrcoef(y_tr, (tr_probs >= 0.5).astype(int)))
        thr_info = find_best_threshold(y_val, val_probs)
        elapsed = round(time.perf_counter() - t0, 2)

        result = {
            "task": task_tag,
            "method": method,
            "n_trials": n_trials,
            "seed": seed,
            "default_val_mcc": round(def_val_mcc, 4),
            "tuned_val_mcc": round(best_val_mcc, 4),
            "delta_val_mcc": round(best_val_mcc - def_val_mcc, 4),
            "train_mcc_at_0_50": round(train_mcc, 4),
            "used_default_fallback": used_default_fallback,
            "best_params": best_params,
            "threshold_study_on_val": thr_info,
            "tuning_time_s": elapsed,
        }
        save_tuning_result(task_tag, method, result)
        summary[method] = result

    sum_path = os.path.join(PARAMS_DIR, f"{task_tag}_tuning_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def tune_d3_inner_cv(X, y, groups, n_trials: int, seed: int = 0) -> dict:
    """Tune D3 using inner 3-fold clone-grouped CV strictly inside seed-0 fold-0 train split."""
    task_tag = "d3_all"
    inner_cv = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed).split(X, y, groups))
    summary = {}
    print(f"\n=== TUNING {task_tag} (inner 3-fold clone-grouped CV on {len(y):,} train rows, trials={n_trials}) ===")

    def eval_cv(method: str, params: dict) -> tuple[float, float, np.ndarray]:
        val_mccs, tr_mccs = [], []
        oof_probs = np.zeros(len(y), dtype=float)
        for tr_i, va_i in inner_cv:
            pw = float((y[tr_i] == 0).sum() / max((y[tr_i] == 1).sum(), 1))
            pipe = build_pipeline(method, params, seed=seed, pos_weight=pw)
            pipe.fit(X[tr_i], y[tr_i])
            p_va = pipe.predict_proba(X[va_i])[:, 1]
            p_tr = pipe.predict_proba(X[tr_i])[:, 1]
            oof_probs[va_i] = p_va
            val_mccs.append(float(matthews_corrcoef(y[va_i], (p_va >= 0.5).astype(int))))
            tr_mccs.append(float(matthews_corrcoef(y[tr_i], (p_tr >= 0.5).astype(int))))
        return float(np.mean(val_mccs)), float(np.mean(tr_mccs)), oof_probs

    for method in TUNABLE_METHODS:
        t0 = time.perf_counter()
        def_val_mcc, def_tr_mcc, def_oof = eval_cv(method, {})

        def objective(trial: optuna.Trial) -> float:
            params = suggest_params(trial, method)
            vm, _, _ = eval_cv(method, params)
            return vm

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=seed),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        best_params = study.best_params
        best_val_mcc, best_tr_mcc, best_oof = eval_cv(method, best_params)
        used_default_fallback = False
        if def_val_mcc > best_val_mcc:
            best_params = {}
            best_val_mcc, best_tr_mcc, best_oof = def_val_mcc, def_tr_mcc, def_oof
            used_default_fallback = True

        thr_info = find_best_threshold(y, best_oof)
        elapsed = round(time.perf_counter() - t0, 2)

        result = {
            "task": task_tag,
            "method": method,
            "n_trials": n_trials,
            "seed": seed,
            "default_val_mcc": round(def_val_mcc, 4),
            "tuned_val_mcc": round(best_val_mcc, 4),
            "delta_val_mcc": round(best_val_mcc - def_val_mcc, 4),
            "train_mcc_at_0_50": round(best_tr_mcc, 4),
            "used_default_fallback": used_default_fallback,
            "best_params": best_params,
            "threshold_study_on_val": thr_info,
            "tuning_time_s": elapsed,
        }
        save_tuning_result(task_tag, method, result)
        summary[method] = result

    sum_path = os.path.join(PARAMS_DIR, f"{task_tag}_tuning_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_dataset(ds: str, n_trials: int) -> None:
    os.makedirs(PARAMS_DIR, exist_ok=True)
    save_env(f"tune_{ds}", extra={"stage": "tune", "dataset": ds, "n_trials": n_trials})

    if ds == "d1":
        df = pd.read_csv(os.path.join("data", "processed", "features_d1.csv"))
        with open(os.path.join("data", "processed", "d1_schema.json"), "r", encoding="utf-8") as f:
            fcols = json.load(f)["feature_columns"]
        with open(os.path.join("artifacts", "splits", "d1_splits.json"), "r", encoding="utf-8") as f:
            sp = json.load(f)
        tune_holdout(
            "d1",
            df.loc[sp["train_idx"], fcols].to_numpy(),
            df.loc[sp["train_idx"], "label"].to_numpy(),
            df.loc[sp["val_idx"], fcols].to_numpy(),
            df.loc[sp["val_idx"], "label"].to_numpy(),
            n_trials=n_trials,
        )

    elif ds == "d2":
        with open(os.path.join("data", "processed", "d2_schema.json"), "r", encoding="utf-8") as f:
            sc = json.load(f)
        with open(os.path.join("artifacts", "splits", "d2_splits.json"), "r", encoding="utf-8") as f:
            sp = json.load(f)
        tr_idx = sp["forward_train_idx"]
        va_idx = sp["forward_val_idx"]

        for tag, csv_name, col_key in [
            ("d2_orig", "features_d2_orig.csv", "orig_feature_columns"),
            ("d2_noleak", "features_d2_noleak.csv", "noleak_feature_columns"),
        ]:
            df = pd.read_csv(os.path.join("data", "processed", csv_name))
            fcols = sc[col_key]
            tune_holdout(
                tag,
                df.loc[tr_idx, fcols].to_numpy(),
                df.loc[tr_idx, "label"].to_numpy(),
                df.loc[va_idx, fcols].to_numpy(),
                df.loc[va_idx, "label"].to_numpy(),
                n_trials=n_trials,
            )

    elif ds == "d3":
        df = pd.read_csv(os.path.join("data", "processed", "d3_features_clean.csv"))
        with open(os.path.join("data", "processed", "d3_features_groups.json"), "r", encoding="utf-8") as f:
            grp = json.load(f)["feature_groups"]
        with open(os.path.join("artifacts", "splits", "d3_splits.json"), "r", encoding="utf-8") as f:
            sp = json.load(f)
        fcols = grp["size"] + grp["selector"] + grp["era"] + grp["opcode"]
        tr_idx = sp["cv_folds_by_seed"]["0"][0]["train_idx"]
        tune_d3_inner_cv(
            df.loc[tr_idx, fcols].to_numpy(),
            df.loc[tr_idx, "label"].to_numpy(),
            df.loc[tr_idx, "dup_group"].to_numpy(),
            n_trials=n_trials,
        )
    else:
        raise ValueError(f"Unknown dataset: {ds}")


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Step 5.1: Optuna hyperparameter tuning strictly on train/val.")
    parser.add_argument("--dataset", choices=["d1", "d2", "d3", "all"], required=True)
    parser.add_argument("--trials", type=int, default=int(cfg["protocol"]["optuna_trials"]))
    args = parser.parse_args()

    targets = ["d1", "d2", "d3"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        run_dataset(ds, n_trials=args.trials)


if __name__ == "__main__":
    main()
