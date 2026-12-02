"""
===============================================================================
PILOT BENCHMARK SCRIPT (src/benchmark/run_pilot.py)
===============================================================================
MỤC ĐÍCH:
Chạy thực nghiệm thử (Pilot) thật trên D1, D2, D3 (5 seeds với thông số mặc định
chưa tinh chỉnh Optuna) để thu thập số liệu ĐO THẬT cho Báo cáo Tuần 4:
1. Đo thời gian chạy thực tế trên máy nhóm (làm căn cứ tính lịch Tuần 5-8).
2. Đo độ lệch chuẩn (s) giữa các seeds/folds để kiểm chứng công thức số lượt chạy
   n ≈ (2.8 * s_d / Delta)^2 trong mục 2.4 của Báo cáo Tuần 4.
3. Có kết quả Pilot thật cho mục 2.5 (Expected results & Pilot results):
   - D1 (TM-RugPull): LR, RF, XGB (+ LGBM nếu có) trên temporal split 80/20
     + tìm ngưỡng cảnh báo tối ưu trên tập validation (đáp ứng feedback thầy).
   - D2 (SolRPDS):
     + Repro [1] (train 2022 -> test 2021, 5 cột gốc)
     + Forward split (2021-2023 -> 2024): so sánh orig vs noleak (I2)
   - D3 (RPHunter): 5-fold clone-grouped CV (all, era_only, no_era, same_era)
     và tính chỉ số học vẹt SDI = F1(all) - F1(same_era) (I3).

ĐẦU RA: results/tables/pilot_results.json
===============================================================================
"""
import json
import os
import time
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import matthews_corrcoef, f1_score, average_precision_score, roc_auc_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

SEEDS = [0, 1, 2, 3, 4]
OUT_PATH = os.path.join("results", "tables", "pilot_results.json")


def eval_probs(y_true, probs, thr=0.5):
    preds = (probs >= thr).astype(int)
    return {
        "mcc": float(matthews_corrcoef(y_true, preds)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
    }


def make_model(name: str, seed: int, pos_weight: float):
    if name == "lr":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
        ])
    elif name == "rf":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=seed)),
        ])
    elif name == "xgb":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                scale_pos_weight=pos_weight, eval_metric="logloss",
                n_jobs=-1, random_state=seed, verbosity=0,
            )),
        ])
    elif name == "lgbm" and HAS_LGBM:
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", LGBMClassifier(
                n_estimators=200, learning_rate=0.1, class_weight="balanced",
                n_jobs=-1, random_state=seed, verbose=-1,
            )),
        ])
    elif name == "adaboost":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", AdaBoostClassifier(random_state=seed)),
        ])
    raise ValueError(f"Unknown model: {name}")


def summarize(runs: list) -> dict:
    keys = ["mcc", "f1", "pr_auc", "roc_auc", "time_s"]
    out = {}
    for k in keys:
        vals = [r[k] for r in runs if k in r]
        if vals:
            out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            out[f"{k}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
    return out


def run_d1_pilot(methods):
    print("\n--- Pilot D1 (TM-RugPull) ---")
    df = pd.read_csv(os.path.join("data", "processed", "features_d1.csv"))
    with open(os.path.join("data", "processed", "d1_schema.json")) as f:
        fcols = json.load(f)["feature_columns"]
    with open(os.path.join("artifacts", "splits", "d1_splits.json")) as f:
        sp = json.load(f)

    X_tr = df.loc[sp["train_idx"], fcols].to_numpy()
    y_tr = df.loc[sp["train_idx"], "label"].to_numpy()
    X_val = df.loc[sp["val_idx"], fcols].to_numpy()
    y_val = df.loc[sp["val_idx"], "label"].to_numpy()
    X_trf = df.loc[sp["train_full_idx"], fcols].to_numpy()
    y_trf = df.loc[sp["train_full_idx"], "label"].to_numpy()
    X_te = df.loc[sp["test_idx"], fcols].to_numpy()
    y_te = df.loc[sp["test_idx"], "label"].to_numpy()

    pw = float((y_trf == 0).sum() / max((y_trf == 1).sum(), 1))
    res = {}
    val_threshold_study = {}

    for m in methods:
        runs = []
        for s in SEEDS:
            t0 = time.perf_counter()
            model = make_model(m, s, pw)
            model.fit(X_trf, y_trf)
            probs = model.predict_proba(X_te)[:, 1]
            dt = time.perf_counter() - t0
            met = eval_probs(y_te, probs)
            met["time_s"] = dt
            runs.append(met)
        res[m] = summarize(runs)
        print(f"  D1 {m:5s}: MCC={res[m]['mcc_mean']:.4f}±{res[m]['mcc_std']:.4f} | F1={res[m]['f1_mean']:.4f} | PR-AUC={res[m]['pr_auc_mean']:.4f} | t={res[m]['time_s_mean']:.2f}s")

        # Validation-based threshold check on seed 0 (addresses Week 3 feedback)
        pw_tr = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        m_val = make_model(m, 0, pw_tr)
        m_val.fit(X_tr, y_tr)
        vprobs = m_val.predict_proba(X_val)[:, 1]
        best_thr, best_mcc = 0.5, -1.0
        for thr in np.linspace(0.1, 0.9, 81):
            sc = matthews_corrcoef(y_val, (vprobs >= thr).astype(int))
            if sc > best_mcc:
                best_mcc, best_thr = sc, float(thr)
        val_met_opt = eval_probs(y_val, vprobs, thr=best_thr)
        val_met_70 = eval_probs(y_val, vprobs, thr=0.70)
        val_threshold_study[m] = {
            "val_opt_threshold": round(best_thr, 2),
            "val_opt_bps": int(round(best_thr * 10000)),
            "val_at_opt": {k: round(v, 4) for k, v in val_met_opt.items()},
            "val_at_7000bps": {k: round(v, 4) for k, v in val_met_70.items()},
        }

    return {"test_metrics_5seeds": res, "validation_threshold_study": val_threshold_study}


def run_d2_pilot(methods):
    print("\n--- Pilot D2 (SolRPDS) ---")
    df_orig = pd.read_csv(os.path.join("data", "processed", "features_d2_orig.csv"))
    df_nl = pd.read_csv(os.path.join("data", "processed", "features_d2_noleak.csv"))
    with open(os.path.join("data", "processed", "d2_schema.json")) as f:
        sc = json.load(f)
    with open(os.path.join("artifacts", "splits", "d2_splits.json")) as f:
        sp = json.load(f)

    f_orig = sc["orig_feature_columns"]
    f_nl = sc["noleak_feature_columns"]
    out = {"repro_2022_to_2021_orig": {}, "forward_2024_orig": {}, "forward_2024_noleak": {}, "forward_2024_noleak_unseen_mint": {}}

    # 1. Repro [1]: train 2022 -> test 2021 (orig 5 features, seed 0 + AdaBoost)
    X_rtr = df_orig.loc[sp["repro_train_idx"], f_orig].to_numpy()
    y_rtr = df_orig.loc[sp["repro_train_idx"], "label"].to_numpy()
    X_rte = df_orig.loc[sp["repro_test_idx"], f_orig].to_numpy()
    y_rte = df_orig.loc[sp["repro_test_idx"], "label"].to_numpy()
    pw_r = float((y_rtr == 0).sum() / max((y_rtr == 1).sum(), 1))
    for m in ["adaboost", "rf", "xgb"]:
        t0 = time.perf_counter()
        mod = make_model(m, 0, pw_r)
        mod.fit(X_rtr, y_rtr)
        met = eval_probs(y_rte, mod.predict_proba(X_rte)[:, 1])
        met["time_s"] = round(time.perf_counter() - t0, 2)
        out["repro_2022_to_2021_orig"][m] = {k: round(v, 4) for k, v in met.items()}
        print(f"  D2 Repro 2022->2021 {m:8s}: MCC={met['mcc']:.4f} | F1={met['f1']:.4f} | ROC-AUC={met['roc_auc']:.4f}")

    # 2. Forward 2021-2023 -> 2024: orig vs noleak (3 seeds for fast pilot)
    tr_idx = sp["forward_train_full_idx"]
    te_idx = sp["forward_test_idx"]
    te_unseen = sp["forward_test_unseen_mint_idx"]

    for tag, df_cur, fcols in [("forward_2024_orig", df_orig, f_orig), ("forward_2024_noleak", df_nl, f_nl)]:
        X_tr = df_cur.loc[tr_idx, fcols].to_numpy()
        y_tr = df_cur.loc[tr_idx, "label"].to_numpy()
        X_te = df_cur.loc[te_idx, fcols].to_numpy()
        y_te = df_cur.loc[te_idx, "label"].to_numpy()
        X_un = df_cur.loc[te_unseen, fcols].to_numpy()
        y_un = df_cur.loc[te_unseen, "label"].to_numpy()
        pw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

        for m in methods:
            runs, runs_un = [], []
            for s in SEEDS[:3]:
                t0 = time.perf_counter()
                mod = make_model(m, s, pw)
                mod.fit(X_tr, y_tr)
                dt = time.perf_counter() - t0
                met = eval_probs(y_te, mod.predict_proba(X_te)[:, 1])
                met["time_s"] = dt
                runs.append(met)
                if tag == "forward_2024_noleak":
                    met_u = eval_probs(y_un, mod.predict_proba(X_un)[:, 1])
                    met_u["time_s"] = dt
                    runs_un.append(met_u)
            out[tag][m] = summarize(runs)
            print(f"  D2 {tag:20s} {m:5s}: MCC={out[tag][m]['mcc_mean']:.4f}±{out[tag][m]['mcc_std']:.4f} | F1={out[tag][m]['f1_mean']:.4f} | t={out[tag][m]['time_s_mean']:.2f}s")
            if tag == "forward_2024_noleak":
                out["forward_2024_noleak_unseen_mint"][m] = summarize(runs_un)

    return out


def run_d3_pilot(methods):
    print("\n--- Pilot D3 (RPHunter Shortcut Check) ---")
    df = pd.read_csv(os.path.join("data", "processed", "d3_features_clean.csv"))
    with open(os.path.join("data", "processed", "d3_features_groups.json")) as f:
        grp = json.load(f)["feature_groups"]
    with open(os.path.join("artifacts", "splits", "d3_splits.json")) as f:
        sp = json.load(f)

    f_all = grp["size"] + grp["selector"] + grp["era"] + grp["opcode"]
    f_era = grp["era"]
    f_no_era = grp["size"] + grp["selector"] + grp["opcode"]

    settings = [
        ("all", f_all, sp["cv_folds_by_seed"]["0"]),
        ("era_only", f_era, sp["cv_folds_by_seed"]["0"]),
        ("no_era", f_no_era, sp["cv_folds_by_seed"]["0"]),
        ("same_era_bzzr0", f_no_era, sp["same_era_bzzr0_folds_by_seed"]["0"]),
    ]

    out = {name: {} for name, _, _ in settings}
    out["sdi_f1"] = {}

    for setting_name, fcols, folds in settings:
        for m in methods:
            runs = []
            for fold in folds:
                X_tr = df.loc[fold["train_idx"], fcols].to_numpy()
                y_tr = df.loc[fold["train_idx"], "label"].to_numpy()
                X_te = df.loc[fold["test_idx"], fcols].to_numpy()
                y_te = df.loc[fold["test_idx"], "label"].to_numpy()
                pw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
                t0 = time.perf_counter()
                mod = make_model(m, 0, pw)
                mod.fit(X_tr, y_tr)
                dt = time.perf_counter() - t0
                met = eval_probs(y_te, mod.predict_proba(X_te)[:, 1])
                met["time_s"] = dt
                runs.append(met)
            out[setting_name][m] = summarize(runs)
            print(f"  D3 {setting_name:15s} {m:5s}: MCC={out[setting_name][m]['mcc_mean']:.4f}±{out[setting_name][m]['mcc_std']:.4f} | F1={out[setting_name][m]['f1_mean']:.4f} | t={out[setting_name][m]['time_s_mean']:.2f}s")

    for m in methods:
        sdi = out["all"][m]["f1_mean"] - out["same_era_bzzr0"][m]["f1_mean"]
        out["sdi_f1"][m] = round(float(sdi), 4)
    print(f"  D3 SDI (F1_all - F1_same_era): {out['sdi_f1']}")
    return out


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    methods = ["lr", "rf", "xgb"] + (["lgbm"] if HAS_LGBM else [])
    t_start = time.perf_counter()

    results = {
        "run_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Real pilot run (default hyperparameters, no Optuna tuning yet) to ground Week 4 sample-size and expected-result reasoning.",
        "methods_run": methods,
        "d1": run_d1_pilot(methods),
        "d2": run_d2_pilot(methods),
        "d3": run_d3_pilot(methods),
        "total_pilot_time_s": round(time.perf_counter() - t_start, 2),
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nPilot complete in {results['total_pilot_time_s']}s -> saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
