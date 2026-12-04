"""
===============================================================================
BƯỚC 5.3: CHẠY MÔ HÌNH THỨ 5 — TabPFN TRÊN GPU (src/benchmark/run_tabpfn.py)
===============================================================================
MỤC ĐÍCH CỦA FILE NÀY:
Chạy TabPFN (mô hình Transformer huấn luyện sẵn, không cần tune Optuna) trên
CÙNG bộ chia tập artifacts/splits/*.json với 4 mô hình CPU (lr, rf, xgb, lgbm):
- --dataset d1 : Đánh giá trên D1 (5 seeds, 800 train -> 200 test, kèm chọn
                 ngưỡng trên val 640->160 và độ bền ETH vs. BSC).
- --dataset d2 : Đánh giá cấu hình công bằng 10.000 dòng (fair_10k_by_seed)
                 trên features_d2_noleak.csv (dự đoán theo từng chunk để chống
                 tràn VRAM trên 95.432 dòng test 2024 + unseen_mint/non_quote).
- --dataset d3 : Đánh giá 5 folds x 5 seeds (25 lượt) trên 5 kịch bản
                 (all, era_only, no_era, same_era_bzzr0, sensitivity_no_conflict)
                 và tính chỉ số SDI.

ĐẦU RA (results/tables/):
  - D1: preds_d1_tabpfn.csv, eval_d1_tabpfn.json
  - D2: preds_d2_noleak_fair10k_tabpfn.csv, eval_d2_tabpfn.json
  - D3: d3_fold_runs_tabpfn.csv, shortcut_tabpfn.csv, eval_d3_tabpfn.json

CÁCH CHẠY TRÊN MÁY CÓ GPU:
  python src/benchmark/run_tabpfn.py --dataset d1
  python src/benchmark/run_tabpfn.py --dataset d3
  python src/benchmark/run_tabpfn.py --dataset d2 --chunk-size 2000
===============================================================================
"""
import argparse
import gc
import json
import os
import sys
import time
import warnings


def _load_dotenv(path: str = ".env") -> None:
    """Load KEY=VALUE pairs from .env into os.environ without overriding existing vars."""
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


_load_dotenv()

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from tabpfn import TabPFNClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune_models import find_best_threshold, load_config
from train_eval import bootstrap_mcc_ci, compute_metrics, summarize_runs
from env_info import save_env

warnings.filterwarnings("ignore")

TABLES_DIR = os.path.join("results", "tables")


def get_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[GPU] Using CUDA: {name} ({vram_gb:.1f} GB VRAM)")
        return "cuda"
    print("[CPU] CUDA not detected — falling back to CPU (slower on D2/D3).")
    return "cpu"


def make_tabpfn(device: str, seed: int) -> TabPFNClassifier:
    """Create TabPFNClassifier compatible across tabpfn v2 minor versions."""
    try:
        return TabPFNClassifier(device=device, random_state=seed)
    except TypeError:
        return TabPFNClassifier(device=device)


def fit_predict_chunked(X_tr, y_tr, X_te, device: str, seed: int, chunk_size: int = 2000) -> np.ndarray:
    """Fit median imputer strictly on train, train TabPFN, and predict in VRAM-safe chunks."""
    imp = SimpleImputer(strategy="median")
    X_tr_clean = imp.fit_transform(X_tr).astype(np.float32)
    X_te_clean = imp.transform(X_te).astype(np.float32)

    clf = make_tabpfn(device=device, seed=seed)
    clf.fit(X_tr_clean, y_tr)

    n_te = len(X_te_clean)
    if n_te <= chunk_size:
        probs = clf.predict_proba(X_te_clean)[:, 1]
    else:
        parts = []
        for start in range(0, n_te, chunk_size):
            end = min(start + chunk_size, n_te)
            p_chunk = clf.predict_proba(X_te_clean[start:end])[:, 1]
            parts.append(p_chunk)
            if device == "cuda":
                torch.cuda.empty_cache()
        probs = np.concatenate(parts, axis=0)

    del clf
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return probs.astype(float)


# =============================================================================
# D1: TM-RugPull (5 seeds + val threshold + ETH/BSC)
# =============================================================================
def run_d1(seeds: list, n_boot: int, device: str, chunk_size: int):
    print("\n================ TabPFN · D1 (TM-RugPull) ================")
    df = pd.read_csv(os.path.join("data", "processed", "features_d1.csv"))
    with open(os.path.join("data", "processed", "d1_schema.json"), "r", encoding="utf-8") as f:
        fcols = json.load(f)["feature_columns"]
    with open(os.path.join("artifacts", "splits", "d1_splits.json"), "r", encoding="utf-8") as f:
        sp = json.load(f)

    # Validation threshold check (train 640 -> val 160, seed 0)
    p_val = fit_predict_chunked(
        df.loc[sp["train_idx"], fcols].to_numpy(),
        df.loc[sp["train_idx"], "label"].to_numpy(),
        df.loc[sp["val_idx"], fcols].to_numpy(),
        device=device, seed=0, chunk_size=chunk_size,
    )
    thr_info = find_best_threshold(df.loc[sp["val_idx"], "label"].to_numpy(), p_val)
    val_thr = float(thr_info["val_optimal"]["threshold"])
    print(f"  [D1 val] opt_thr={val_thr:.2f} (MCC={thr_info['val_optimal']['mcc']:.4f}, "
          f"P={thr_info['val_optimal']['precision']:.3f}, R={thr_info['val_optimal']['recall']:.3f})")

    # Official 5-seed test evaluation (train_full 800 -> test 200)
    tr_idx, te_idx = sp["train_full_idx"], sp["test_idx"]
    X_tr = df.loc[tr_idx, fcols].to_numpy()
    y_tr = df.loc[tr_idx, "label"].to_numpy()
    X_te = df.loc[te_idx, fcols].to_numpy()
    y_te = df.loc[te_idx, "label"].to_numpy()

    eth_mask = df.loc[te_idx, "chain_eth"].to_numpy() == 1
    bsc_mask = df.loc[te_idx, "chain_bsc"].to_numpy() == 1

    runs_05, runs_vt, runs_eth, runs_bsc, seed_probs = [], [], [], [], []
    for s in seeds:
        t0 = time.perf_counter()
        probs = fit_predict_chunked(X_tr, y_tr, X_te, device=device, seed=s, chunk_size=chunk_size)
        dt = time.perf_counter() - t0
        seed_probs.append(probs)

        m05 = compute_metrics(y_te, probs, thr=0.50)
        m05["time_s"] = dt
        runs_05.append(m05)
        runs_vt.append(compute_metrics(y_te, probs, thr=val_thr))
        if eth_mask.sum() > 0:
            runs_eth.append(compute_metrics(y_te[eth_mask], probs[eth_mask], thr=0.50))
        if bsc_mask.sum() > 0:
            runs_bsc.append(compute_metrics(y_te[bsc_mask], probs[bsc_mask], thr=0.50))

    mean_probs = np.mean(seed_probs, axis=0)
    ci95 = bootstrap_mcc_ci(y_te, mean_probs, thr=0.50, n_resamples=n_boot)
    sum05 = summarize_runs(runs_05)
    sum05["mcc_95ci"] = ci95
    sum_vt = summarize_runs(runs_vt)

    pd.DataFrame({
        "row_id": df.loc[te_idx, "row_id"].to_numpy(),
        "y_true": y_te,
        "p_rug_mean": mean_probs,
        **{f"p_seed_{s}": sp_arr for s, sp_arr in zip(seeds, seed_probs)},
    }).to_csv(os.path.join(TABLES_DIR, "preds_d1_tabpfn.csv"), index=False)

    out = {
        "dataset": "D1_TM_RugPull",
        "method": "tabpfn",
        "device": device,
        "threshold_study_on_val": thr_info,
        "at_0_50": sum05,
        "at_val_opt_thr": {"val_opt_threshold": val_thr, **sum_vt},
        "chain_robustness_t7": {
            "eth_n": int(eth_mask.sum()),
            "eth_mcc_mean": summarize_runs(runs_eth).get("mcc_mean"),
            "bsc_n": int(bsc_mask.sum()),
            "bsc_mcc_mean": summarize_runs(runs_bsc).get("mcc_mean"),
        },
    }
    with open(os.path.join(TABLES_DIR, "eval_d1_tabpfn.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"  [D1 tabpfn] MCC={sum05['mcc_mean']:.4f}±{sum05['mcc_std']:.4f} (95% CI {ci95}) | "
          f"F1={sum05['f1_mean']:.4f} | PR-AUC={sum05['pr_auc_mean']:.4f} | t={sum05['time_s_mean']:.2f}s")


# =============================================================================
# D2: SolRPDS Fair 10,000-row sample (5 seeds, noleak)
# =============================================================================
def run_d2(seeds: list, n_boot: int, device: str, chunk_size: int):
    print("\n================ TabPFN · D2 Fair 10k (SolRPDS noleak) ================")
    df_nl = pd.read_csv(os.path.join("data", "processed", "features_d2_noleak.csv"))
    with open(os.path.join("data", "processed", "d2_schema.json"), "r", encoding="utf-8") as f:
        f_nl = json.load(f)["noleak_feature_columns"]
    with open(os.path.join("artifacts", "splits", "d2_splits.json"), "r", encoding="utf-8") as f:
        sp = json.load(f)

    te_idx = sp["forward_test_idx"]
    X_te = df_nl.loc[te_idx, f_nl].to_numpy()
    y_te = df_nl.loc[te_idx, "label"].to_numpy()
    unseen_pos = np.isin(te_idx, sp["forward_test_unseen_mint_idx"])
    nonq_pos = np.isin(te_idx, sp["forward_test_non_quote_idx"])

    runs, runs_un, runs_nq, seed_probs = [], [], [], []
    for s in seeds:
        sub_idx = sp["fair_10k_by_seed"][str(s)]
        X_sub = df_nl.loc[sub_idx, f_nl].to_numpy()
        y_sub = df_nl.loc[sub_idx, "label"].to_numpy()
        t0 = time.perf_counter()
        probs = fit_predict_chunked(X_sub, y_sub, X_te, device=device, seed=s, chunk_size=chunk_size)
        dt = time.perf_counter() - t0
        seed_probs.append(probs)

        m = compute_metrics(y_te, probs)
        m["time_s"] = dt
        runs.append(m)
        runs_un.append(compute_metrics(y_te[unseen_pos], probs[unseen_pos]))
        runs_nq.append(compute_metrics(y_te[nonq_pos], probs[nonq_pos]))
        print(f"  [D2 fair10k seed={s}] MCC={m['mcc']:.4f} | F1={m['f1']:.4f} | t={dt:.1f}s")

    mean_probs = np.mean(seed_probs, axis=0)
    ci95 = bootstrap_mcc_ci(y_te, mean_probs, n_resamples=n_boot)
    sum_m = summarize_runs(runs)
    sum_m["mcc_95ci"] = ci95

    pd.DataFrame({
        "row_id": df_nl.loc[te_idx, "row_id"].to_numpy(),
        "y_true": y_te,
        "p_rug_mean": mean_probs,
    }).to_csv(os.path.join(TABLES_DIR, "preds_d2_noleak_fair10k_tabpfn.csv"), index=False)

    out = {
        "dataset": "D2_SolRPDS",
        "setting": "d2_noleak_fair10k",
        "method": "tabpfn",
        "device": device,
        "fair_10k_noleak": sum_m,
        "unseen_mint": summarize_runs(runs_un),
        "non_quote": summarize_runs(runs_nq),
    }
    with open(os.path.join(TABLES_DIR, "eval_d2_tabpfn.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"  -> [D2 tabpfn summary] MCC={sum_m['mcc_mean']:.4f}±{sum_m['mcc_std']:.4f} (95% CI {ci95}) | F1={sum_m['f1_mean']:.4f}")


# =============================================================================
# D3: RPHunter Bytecode (5 folds x 5 seeds across 5 settings + SDI)
# =============================================================================
def run_d3(seeds: list, device: str, chunk_size: int):
    print("\n================ TabPFN · D3 (RPHunter 5x5 CV & SDI) ================")
    df = pd.read_csv(os.path.join("data", "processed", "d3_features_clean.csv"))
    with open(os.path.join("data", "processed", "d3_features_groups.json"), "r", encoding="utf-8") as f:
        grp = json.load(f)["feature_groups"]
    with open(os.path.join("artifacts", "splits", "d3_splits.json"), "r", encoding="utf-8") as f:
        sp = json.load(f)

    f_all = grp["size"] + grp["selector"] + grp["era"] + grp["opcode"]
    f_era = grp["era"]
    f_no_era = grp["size"] + grp["selector"] + grp["opcode"]

    # T2-02 sensitivity: rebuild 5x5 folds excluding all 391 conflict-group tokens.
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
    summary = {}
    y_full = df["label"].to_numpy()

    for setting_name, fcols, folds_by_seed in settings:
        X_full = df[fcols].to_numpy()
        runs = []
        for s in seeds:
            for fold in folds_by_seed[str(s)]:
                tr_i, te_i = fold["train_idx"], fold["test_idx"]
                t0 = time.perf_counter()
                probs = fit_predict_chunked(
                    X_full[tr_i], y_full[tr_i], X_full[te_i],
                    device=device, seed=s, chunk_size=chunk_size,
                )
                met = compute_metrics(y_full[te_i], probs)
                met["time_s"] = time.perf_counter() - t0
                runs.append(met)
                fold_rows.append({
                    "setting": setting_name,
                    "method": "tabpfn",
                    "seed": s,
                    "fold": fold["fold"],
                    **{k: round(v, 6) for k, v in met.items()},
                })
        sum_m = summarize_runs(runs)
        summary[setting_name] = sum_m
        print(f"  [D3 {setting_name:15s} tabpfn] MCC={sum_m['mcc_mean']:.4f}±{sum_m['mcc_std']:.4f} | "
              f"F1={sum_m['f1_mean']:.4f}±{sum_m['f1_std']:.4f} | avg_t={sum_m['time_s_mean']:.2f}s")

    sdi = round(summary["all"]["f1_mean"] - summary["same_era_bzzr0"]["f1_mean"], 4)
    summary["sdi_f1"] = sdi
    print(f"  -> [D3 tabpfn] SDI (F1_all - F1_same_era) = {sdi:.4f}")

    pd.DataFrame(fold_rows).to_csv(os.path.join(TABLES_DIR, "d3_fold_runs_tabpfn.csv"), index=False)
    pd.DataFrame([{
        "method": "tabpfn",
        "f1_all": summary["all"]["f1_mean"],
        "f1_era_only": summary["era_only"]["f1_mean"],
        "f1_no_era": summary["no_era"]["f1_mean"],
        "f1_same_era_bzzr0": summary["same_era_bzzr0"]["f1_mean"],
        "sdi_f1": sdi,
    }]).to_csv(os.path.join(TABLES_DIR, "shortcut_tabpfn.csv"), index=False)
    with open(os.path.join(TABLES_DIR, "eval_d3_tabpfn.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main():
    cfg = load_config()
    seeds = list(cfg["protocol"]["seeds"])
    n_boot = int(cfg["protocol"]["bootstrap_resamples"])

    parser = argparse.ArgumentParser(description="Step 5.3: Run TabPFN on GPU across D1, D2 (10k), and D3.")
    parser.add_argument("--dataset", choices=["d1", "d2", "d3", "all"], required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--chunk-size", type=int, default=2000, help="Prediction batch size to avoid GPU OOM.")
    args = parser.parse_args()

    os.makedirs(TABLES_DIR, exist_ok=True)
    device = get_device(args.device)

    targets = ["d1", "d2", "d3"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        save_env(
            f"tabpfn_{ds}",
            extra={
                "stage": "tabpfn",
                "dataset": ds,
                "device": device,
                "chunk_size": args.chunk_size,
                "seeds": seeds,
            },
        )
        if ds == "d1":
            run_d1(seeds, n_boot, device, args.chunk_size)
        elif ds == "d2":
            run_d2(seeds, n_boot, device, args.chunk_size)
        elif ds == "d3":
            run_d3(seeds, device, args.chunk_size)


if __name__ == "__main__":
    main()