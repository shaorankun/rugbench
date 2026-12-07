"""
===============================================================================
BƯỚC 5.4 (BỔ SUNG): ĐỐI CHỨNG PUBLISHED VS. REPRODUCED & PHỤC HỒI PER-SEED
                      (src/benchmark/run_repro_baselines.py)
===============================================================================
MỤC ĐÍCH CỦA FILE NÀY:
Hoàn thiện trọn vẹn Bước 5 (không ghi đè eval_d*_summary.json hay model đã chốt):
1. Module A (D1 — LROO [2]):
   - d1_untuned_temporal: 4 model CPU mặc định (không tune) trên d1_splits.json.
   - d1_untuned_random_80_20: 4 model CPU (+ TabPFN tùy chọn) trên chia ngẫu nhiên
     80/20 có phân tầng (5 seeds) để đối chiếu với điểm F1 ~0.982 của bài LROO [2].
2. Module B (D2 — SolRPDS [1] LAST_* leakage + per-seed M2 recovery):
   - Khôi phục đủ 4 đặc trưng rò rỉ thời gian LAST_* từ raw CSV (2021-2024).
   - Chạy so sánh 5 seeds x 5 methods (AdaBoost, LR, RF, XGB, LGBM) trên:
     * repro_2022_to_2021_no_last (5 cột orig)
     * repro_2022_to_2021_with_last (5 cột orig + 4 cột LAST_*)
     * forward_2024_with_last (9 cột trên tập forward 2021-2023 -> 2024)
   - Phục hồi đủ bảng log từng seed (d2_seed_runs.csv) cho bộ tham số M2 đã
     chốt trên forward_orig, forward_noleak, unseen_mint, non_quote, và drift T7,
     kèm kiểm tra khớp chéo với eval_d2_summary.json.
3. Module C (D3 — RPHunter [4] Random 5-fold CV vs. Clone-grouped CV):
   - Chạy 5-fold StratifiedKFold x 5 seeds (KHÔNG gom nhóm clone) với bộ tham số
     M2 đã chốt trên: random_cv_all (2.320 token), random_cv_no_era (2.320 token),
     và random_cv_same_era_bzzr0 (1.653 token).

CÁCH CHẠY:
  python src/benchmark/run_repro_baselines.py --dataset all --include-tabpfn
===============================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env_info import save_env
from train_eval import bootstrap_mcc_ci, compute_metrics, load_tuned_params, summarize_runs
from tune_models import TUNABLE_METHODS, build_pipeline, load_config

warnings.filterwarnings("ignore")

TABLES_DIR = os.path.join("results", "tables")
RAW_D2_FILES = [
    (2021, os.path.join("data", "raw", "d2_solrpds", "2021.csv")),
    (2022, os.path.join("data", "raw", "d2_solrpds", "2022.csv")),
    (2023, os.path.join("data", "raw", "d2_solrpds", "2023.csv")),
    (2024, os.path.join("data", "raw", "d2_solrpds", "Jan_2024-Nov_2024.csv")),
]


def _make_clf_pipeline(method: str, params: dict, seed: int, pos_weight: float) -> Pipeline:
    """Build either a standard tunable pipeline or untuned AdaBoost pipeline."""
    if method == "adaboost":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", AdaBoostClassifier(random_state=seed)),
        ])
    return build_pipeline(method, params, seed=seed, pos_weight=pos_weight)


def _run_seed_matrix(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    methods: list[str],
    seeds: list[int],
    n_boot: int,
    dataset_label: str,
    setting_name: str,
    params_by_method: dict | None = None,
    save_pred_row_ids: np.ndarray | None = None,
    pred_filename_prefix: str | None = None,
) -> tuple[dict, list[dict]]:
    """Train and evaluate a list of methods across seeds on a fixed train/test split."""
    pw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    summary_dict: dict = {}
    run_rows: list[dict] = []

    for method in methods:
        params = (params_by_method or {}).get(method, {})
        runs = []
        seed_probs = []
        for s in seeds:
            t0 = time.perf_counter()
            pipe = _make_clf_pipeline(method, params, seed=s, pos_weight=pw)
            pipe.fit(X_tr, y_tr)
            probs = pipe.predict_proba(X_te)[:, 1]
            dt = time.perf_counter() - t0
            seed_probs.append(probs)

            met = compute_metrics(y_te, probs, thr=0.50)
            met["time_s"] = dt
            runs.append(met)
            run_rows.append({
                "dataset": dataset_label,
                "setting": setting_name,
                "method": method,
                "seed": s,
                **{k: round(float(v), 6) for k, v in met.items()},
            })

        mean_probs = np.mean(seed_probs, axis=0)
        ci95 = bootstrap_mcc_ci(y_te, mean_probs, thr=0.50, n_resamples=n_boot)
        sum_m = summarize_runs(runs)
        sum_m["mcc_95ci"] = ci95
        summary_dict[method] = sum_m

        if save_pred_row_ids is not None and pred_filename_prefix:
            pred_df = pd.DataFrame({
                "row_id": save_pred_row_ids,
                "y_true": y_te,
                "p_rug_mean": mean_probs,
                **{f"p_seed_{s}": sp_arr for s, sp_arr in zip(seeds, seed_probs)},
            })
            pred_df.to_csv(
                os.path.join(TABLES_DIR, f"{pred_filename_prefix}_{method}.csv"),
                index=False,
            )

        print(
            f"  [{setting_name:28s} {method:8s}] MCC={sum_m['mcc_mean']:.4f}±{sum_m['mcc_std']:.4f} "
            f"(95% CI {ci95}) | F1={sum_m['f1_mean']:.4f} | PR-AUC={sum_m['pr_auc_mean']:.4f}"
        )

    return summary_dict, run_rows


# =============================================================================
# Module A: D1 — Published vs. Reproduced LROO [2]
# =============================================================================
def eval_d1_repro(seeds: list[int], n_boot: int, include_tabpfn: bool = False) -> None:
    print("\n================ REPRO D1 (TM-RugPull vs. LROO [2]) ================")
    df = pd.read_csv(os.path.join("data", "processed", "features_d1.csv"))
    with open(os.path.join("data", "processed", "d1_schema.json"), "r", encoding="utf-8") as f:
        fcols = json.load(f)["feature_columns"]
    with open(os.path.join("artifacts", "splits", "d1_splits.json"), "r", encoding="utf-8") as f:
        sp = json.load(f)

    tr_idx, te_idx = sp["train_full_idx"], sp["test_idx"]
    X_all = df[fcols].to_numpy()
    y_all = df["label"].to_numpy()
    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_te, y_te = X_all[te_idx], y_all[te_idx]
    te_row_ids = df.loc[te_idx, "row_id"].to_numpy()

    all_rows: list[dict] = []

    # A1: Untuned defaults on the official temporal 80/20 split
    print("\n-- [A1] d1_untuned_temporal (800 -> 200, untuned defaults) --")
    sum_temporal, rows_temporal = _run_seed_matrix(
        X_tr, y_tr, X_te, y_te,
        methods=TUNABLE_METHODS,
        seeds=seeds,
        n_boot=n_boot,
        dataset_label="D1_TM_RugPull",
        setting_name="d1_untuned_temporal",
        save_pred_row_ids=te_row_ids,
        pred_filename_prefix="preds_d1_untuned",
    )
    all_rows.extend(rows_temporal)

    # A2: Untuned defaults on stratified random 80/20 splits (5 seeds, mirroring LROO [2])
    print("\n-- [A2] d1_untuned_random_80_20 (1,000 rows, 5 random stratified splits) --")
    all_idx = np.arange(len(df))
    random_methods = list(TUNABLE_METHODS)
    tabpfn_fn = None
    tabpfn_device = "cpu"
    if include_tabpfn:
        try:
            from run_tabpfn import fit_predict_chunked, get_device

            tabpfn_device = get_device("auto")
            tabpfn_fn = fit_predict_chunked
            random_methods.append("tabpfn")
        except Exception as exc:
            print(f"  [WARN] Could not initialize TabPFN for D1 random split; skipping ({exc})")

    runs_by_method: dict[str, list[dict]] = {m: [] for m in random_methods}
    for s in seeds:
        r_tr, r_te = train_test_split(all_idx, test_size=0.20, stratify=y_all, random_state=s)
        X_rtr, y_rtr = X_all[r_tr], y_all[r_tr]
        X_rte, y_rte = X_all[r_te], y_all[r_te]
        pw_r = float((y_rtr == 0).sum() / max((y_rtr == 1).sum(), 1))

        for m in random_methods:
            t0 = time.perf_counter()
            if m == "tabpfn":
                try:
                    probs = tabpfn_fn(X_rtr, y_rtr, X_rte, device=tabpfn_device, seed=s, chunk_size=2000)
                except Exception as exc:
                    print(f"  [WARN] TabPFN failed on D1 random split seed={s}; skipping ({exc})")
                    continue
            else:
                pipe = build_pipeline(m, {}, seed=s, pos_weight=pw_r)
                pipe.fit(X_rtr, y_rtr)
                probs = pipe.predict_proba(X_rte)[:, 1]
            dt = time.perf_counter() - t0
            met = compute_metrics(y_rte, probs, thr=0.50)
            met["time_s"] = dt
            runs_by_method[m].append(met)
            all_rows.append({
                "dataset": "D1_TM_RugPull",
                "setting": "d1_untuned_random_80_20",
                "method": m,
                "seed": s,
                **{k: round(float(v), 6) for k, v in met.items()},
            })

    sum_random: dict = {}
    for m in random_methods:
        if not runs_by_method[m]:
            continue
        sum_m = summarize_runs(runs_by_method[m])
        sum_random[m] = sum_m
        print(
            f"  [d1_untuned_random_80_20      {m:8s}] MCC={sum_m['mcc_mean']:.4f}±{sum_m['mcc_std']:.4f} | "
            f"F1={sum_m['f1_mean']:.4f}±{sum_m['f1_std']:.4f} | PR-AUC={sum_m['pr_auc_mean']:.4f}"
        )

    summary = {
        "dataset": "D1_TM_RugPull",
        "d1_untuned_temporal": sum_temporal,
        "d1_untuned_random_80_20": sum_random,
    }
    with open(os.path.join(TABLES_DIR, "repro_d1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(all_rows).to_csv(os.path.join(TABLES_DIR, "repro_d1_runs.csv"), index=False)
    print(f"  -> Saved {os.path.join(TABLES_DIR, 'repro_d1_summary.json')} and repro_d1_runs.csv ({len(all_rows)} rows)")


# =============================================================================
# Module B: D2 — SolRPDS [1] LAST_* Leakage Proof + Per-Seed M2 Recovery
# =============================================================================
def _load_aligned_d2_raw_with_last(df_orig: pd.DataFrame) -> pd.DataFrame:
    """Reload raw D2 CSVs with exact clean_d2.py filtering and extract LAST_* features."""
    frames = []
    for year, path in RAW_D2_FILES:
        df_y = pd.read_csv(path)
        df_y["source_year"] = year
        frames.append(df_y)

    df_raw = pd.concat(frames, ignore_index=True)
    bom_mask = df_raw["MINT"].isna() | df_raw["INACTIVITY_STATUS"].isna()
    df_raw = df_raw.loc[~bom_mask].copy()

    data_cols = [c for c in df_raw.columns if c != "source_year"]
    if df_raw.duplicated(subset=data_cols).sum() > 0:
        df_raw = df_raw.drop_duplicates(subset=data_cols, keep="first").reset_index(drop=True)
    else:
        df_raw = df_raw.reset_index(drop=True)

    assert len(df_raw) == 116304, f"Expected 116,304 clean rows, got {len(df_raw)}"
    raw_label = (df_raw["INACTIVITY_STATUS"].astype(str).str.strip() == "Inactive").astype(int)
    assert np.array_equal(raw_label.to_numpy(), df_orig["label"].to_numpy()), "D2 raw label mismatch vs features_d2_orig.csv"
    assert np.array_equal(df_raw["source_year"].to_numpy(), df_orig["source_year"].to_numpy()), "D2 raw source_year mismatch"

    first_ts = pd.to_datetime(df_raw["FIRST_POOL_ACTIVITY_TIMESTAMP"], errors="coerce")
    last_pool_ts = pd.to_datetime(df_raw["LAST_POOL_ACTIVITY_TIMESTAMP"], errors="coerce")
    last_swap_ts = pd.to_datetime(df_raw["LAST_SWAP_TIMESTAMP"], errors="coerce")

    assert first_ts.notna().all(), "NaT found in FIRST_POOL_ACTIVITY_TIMESTAMP"
    assert last_pool_ts.notna().all(), "NaT found in LAST_POOL_ACTIVITY_TIMESTAMP"

    snap_end = pd.Series(pd.NaT, index=df_raw.index, dtype="datetime64[ns]")
    for year in df_raw["source_year"].unique():
        mask = df_raw["source_year"] == year
        y_end = max(last_swap_ts.loc[mask].max(), last_pool_ts.loc[mask].max())
        snap_end.loc[mask] = y_end

    last_feats = pd.DataFrame({
        "last_pool_gap_sec": (snap_end - last_pool_ts).dt.total_seconds().astype(float),
        "last_swap_gap_sec": (snap_end - last_swap_ts).dt.total_seconds().astype(float),
        "last_swap_is_na": last_swap_ts.isna().astype(float),
        "pool_lifespan_sec": (last_pool_ts - first_ts).dt.total_seconds().clip(lower=0.0).astype(float),
    })
    return last_feats


def eval_d2_repro(seeds: list[int], n_boot: int) -> None:
    print("\n================ REPRO D2 (SolRPDS [1] LAST_* Leakage + Per-Seed M2) ================")
    df_orig = pd.read_csv(os.path.join("data", "processed", "features_d2_orig.csv"))
    df_nl = pd.read_csv(os.path.join("data", "processed", "features_d2_noleak.csv"))
    with open(os.path.join("data", "processed", "d2_schema.json"), "r", encoding="utf-8") as f:
        sc = json.load(f)
    with open(os.path.join("artifacts", "splits", "d2_splits.json"), "r", encoding="utf-8") as f:
        sp = json.load(f)

    f_orig = sc["orig_feature_columns"]
    f_nl = sc["noleak_feature_columns"]

    last_feats = _load_aligned_d2_raw_with_last(df_orig)
    X_orig_all = df_orig[f_orig].to_numpy()
    X_with_last_all = pd.concat([df_orig[f_orig], last_feats], axis=1).to_numpy()
    y_all = df_orig["label"].to_numpy()

    repro_methods = ["adaboost", "lr", "rf", "xgb", "lgbm"]
    repro_rows: list[dict] = []
    repro_summary: dict = {"dataset": "D2_SolRPDS"}

    r_tr, r_te = sp["repro_train_idx"], sp["repro_test_idx"]
    f_tr, f_te = sp["forward_train_full_idx"], sp["forward_test_idx"]

    for setting_name, X_src, tr_idx, te_idx in [
        ("repro_2022_to_2021_no_last", X_orig_all, r_tr, r_te),
        ("repro_2022_to_2021_with_last", X_with_last_all, r_tr, r_te),
        ("forward_2024_with_last", X_with_last_all, f_tr, f_te),
    ]:
        print(f"\n-- [{setting_name}] 5 seeds x {len(repro_methods)} methods --")
        s_dict, rows = _run_seed_matrix(
            X_src[tr_idx], y_all[tr_idx], X_src[te_idx], y_all[te_idx],
            methods=repro_methods,
            seeds=seeds,
            n_boot=n_boot,
            dataset_label="D2_SolRPDS",
            setting_name=setting_name,
        )
        repro_summary[setting_name] = s_dict
        repro_rows.extend(rows)

    pd.DataFrame(repro_rows).to_csv(os.path.join(TABLES_DIR, "repro_d2_runs.csv"), index=False)

    # B2: Per-seed recovery for frozen M2 models (matching train_eval.py)
    print("\n-- [B2] Per-seed recovery for frozen M2 D2 models (d2_seed_runs.csv) --")
    unseen_pos = np.isin(f_te, sp["forward_test_unseen_mint_idx"])
    nonq_pos = np.isin(f_te, sp["forward_test_non_quote_idx"])

    seed_rows: list[dict] = []
    recovered_means: dict[str, dict[str, float]] = {}

    for task_tag, setting_name, df_cur, fcols in [
        ("d2_orig", "forward_orig", df_orig, f_orig),
        ("d2_noleak", "forward_noleak", df_nl, f_nl),
    ]:
        X_tr = df_cur.loc[f_tr, fcols].to_numpy()
        y_tr = df_cur.loc[f_tr, "label"].to_numpy()
        X_te = df_cur.loc[f_te, fcols].to_numpy()
        y_te = df_cur.loc[f_te, "label"].to_numpy()
        pw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

        recovered_means[setting_name] = {}
        if setting_name == "forward_noleak":
            recovered_means["forward_noleak_unseen_mint"] = {}
            recovered_means["forward_noleak_non_quote"] = {}

        for method in TUNABLE_METHODS:
            params = load_tuned_params(task_tag, method)["best_params"]
            mccs_main, mccs_un, mccs_nq = [], [], []
            for s in seeds:
                t0 = time.perf_counter()
                pipe = build_pipeline(method, params, seed=s, pos_weight=pw)
                pipe.fit(X_tr, y_tr)
                probs = pipe.predict_proba(X_te)[:, 1]
                dt = time.perf_counter() - t0

                met = compute_metrics(y_te, probs)
                met["time_s"] = dt
                mccs_main.append(met["mcc"])
                seed_rows.append({
                    "dataset": "D2_SolRPDS",
                    "setting": setting_name,
                    "method": method,
                    "seed": s,
                    **{k: round(float(v), 6) for k, v in met.items()},
                })

                if setting_name == "forward_noleak":
                    m_un = compute_metrics(y_te[unseen_pos], probs[unseen_pos])
                    m_nq = compute_metrics(y_te[nonq_pos], probs[nonq_pos])
                    mccs_un.append(m_un["mcc"])
                    mccs_nq.append(m_nq["mcc"])
                    seed_rows.append({
                        "dataset": "D2_SolRPDS",
                        "setting": "forward_noleak_unseen_mint",
                        "method": method,
                        "seed": s,
                        **{k: round(float(v), 6) for k, v in m_un.items()},
                        "time_s": round(float(dt), 6),
                    })
                    seed_rows.append({
                        "dataset": "D2_SolRPDS",
                        "setting": "forward_noleak_non_quote",
                        "method": method,
                        "seed": s,
                        **{k: round(float(v), 6) for k, v in m_nq.items()},
                        "time_s": round(float(dt), 6),
                    })

            recovered_means[setting_name][method] = round(float(np.mean(mccs_main)), 4)
            if setting_name == "forward_noleak":
                recovered_means["forward_noleak_unseen_mint"][method] = round(float(np.mean(mccs_un)), 4)
                recovered_means["forward_noleak_non_quote"][method] = round(float(np.mean(mccs_nq)), 4)

    # Temporal drift T7 per-seed recovery
    X_dtr = df_nl.loc[sp["drift_train_idx"], f_nl].to_numpy()
    y_dtr = df_nl.loc[sp["drift_train_idx"], "label"].to_numpy()
    X_d23 = df_nl.loc[sp["drift_test_2023_idx"], f_nl].to_numpy()
    y_d23 = df_nl.loc[sp["drift_test_2023_idx"], "label"].to_numpy()
    X_d24 = df_nl.loc[f_te, f_nl].to_numpy()
    y_d24 = df_nl.loc[f_te, "label"].to_numpy()
    pw_d = float((y_dtr == 0).sum() / max((y_dtr == 1).sum(), 1))

    recovered_means["temporal_drift_t7_2023"] = {}
    recovered_means["temporal_drift_t7_2024"] = {}
    for method in TUNABLE_METHODS:
        params = load_tuned_params("d2_noleak", method)["best_params"]
        m23, m24 = [], []
        for s in seeds:
            t0 = time.perf_counter()
            pipe = build_pipeline(method, params, seed=s, pos_weight=pw_d)
            pipe.fit(X_dtr, y_dtr)
            dt = time.perf_counter() - t0
            r23 = compute_metrics(y_d23, pipe.predict_proba(X_d23)[:, 1])
            r24 = compute_metrics(y_d24, pipe.predict_proba(X_d24)[:, 1])
            m23.append(r23["mcc"])
            m24.append(r24["mcc"])
            seed_rows.append({
                "dataset": "D2_SolRPDS",
                "setting": "temporal_drift_t7_2023",
                "method": method,
                "seed": s,
                **{k: round(float(v), 6) for k, v in r23.items()},
                "time_s": round(float(dt), 6),
            })
            seed_rows.append({
                "dataset": "D2_SolRPDS",
                "setting": "temporal_drift_t7_2024",
                "method": method,
                "seed": s,
                **{k: round(float(v), 6) for k, v in r24.items()},
                "time_s": round(float(dt), 6),
            })
        recovered_means["temporal_drift_t7_2023"][method] = round(float(np.mean(m23)), 4)
        recovered_means["temporal_drift_t7_2024"][method] = round(float(np.mean(m24)), 4)

    pd.DataFrame(seed_rows).to_csv(os.path.join(TABLES_DIR, "d2_seed_runs.csv"), index=False)

    # Cross-check against existing eval_d2_summary.json
    max_diff = 0.0
    eval_d2_path = os.path.join(TABLES_DIR, "eval_d2_summary.json")
    if os.path.exists(eval_d2_path):
        with open(eval_d2_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        for sec in ["forward_orig", "forward_noleak", "forward_noleak_unseen_mint", "forward_noleak_non_quote"]:
            for m, val in recovered_means[sec].items():
                diff = abs(val - float(prev[sec][m]["mcc_mean"]))
                max_diff = max(max_diff, diff)
        for m in TUNABLE_METHODS:
            d23 = abs(recovered_means["temporal_drift_t7_2023"][m] - float(prev["temporal_drift_t7"][m]["test_2023"]["mcc_mean"]))
            d24 = abs(recovered_means["temporal_drift_t7_2024"][m] - float(prev["temporal_drift_t7"][m]["test_2024"]["mcc_mean"]))
            max_diff = max(max_diff, d23, d24)

    repro_summary["m2_cross_check_max_mcc_diff"] = round(float(max_diff), 6)
    repro_summary["m2_recovered_mcc_means"] = recovered_means
    with open(os.path.join(TABLES_DIR, "repro_d2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(repro_summary, f, indent=2)

    print(f"  -> M2 cross-check max |MCC diff| vs eval_d2_summary.json = {max_diff:.6f}")
    print(f"  -> Saved repro_d2_runs.csv ({len(repro_rows)} rows), d2_seed_runs.csv ({len(seed_rows)} rows), repro_d2_summary.json")


# =============================================================================
# Module C: D3 — Published vs. Reproduced RPHunter [4] Random 5-Fold CV
# =============================================================================
def eval_d3_repro(seeds: list[int]) -> None:
    print("\n================ REPRO D3 (RPHunter [4] Random 5-Fold CV vs. Clone-Grouped) ================")
    df_all = pd.read_csv(os.path.join("data", "processed", "d3_features.csv"))
    df_clean = pd.read_csv(os.path.join("data", "processed", "d3_features_clean.csv"))
    with open(os.path.join("data", "processed", "d3_features_groups.json"), "r", encoding="utf-8") as f:
        grp = json.load(f)["feature_groups"]

    f_all = grp["size"] + grp["selector"] + grp["era"] + grp["opcode"]
    f_no_era = grp["size"] + grp["selector"] + grp["opcode"]

    df_bzzr0 = df_clean.loc[df_clean["era_old_meta_bzzr0"] == 1].reset_index(drop=True)

    settings = [
        ("random_cv_all", df_all, f_all),
        ("random_cv_no_era", df_all, f_no_era),
        ("random_cv_same_era_bzzr0", df_bzzr0, f_no_era),
    ]

    fold_rows: list[dict] = []
    summary: dict = {"dataset": "D3_RPHunter"}

    for setting_name, df_cur, fcols in settings:
        print(f"\n-- [{setting_name}] n={len(df_cur)}, p={len(fcols)}, 5 folds x {len(seeds)} seeds (NO clone grouping) --")
        X_cur = df_cur[fcols].to_numpy()
        y_cur = df_cur["label"].to_numpy()
        summary[setting_name] = {}

        for method in TUNABLE_METHODS:
            params = load_tuned_params("d3_all", method)["best_params"]
            runs = []
            for s in seeds:
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
                for fi, (tr_i, te_i) in enumerate(skf.split(X_cur, y_cur)):
                    pw = float((y_cur[tr_i] == 0).sum() / max((y_cur[tr_i] == 1).sum(), 1))
                    t0 = time.perf_counter()
                    pipe = build_pipeline(method, params, seed=s, pos_weight=pw)
                    pipe.fit(X_cur[tr_i], y_cur[tr_i])
                    probs = pipe.predict_proba(X_cur[te_i])[:, 1]
                    met = compute_metrics(y_cur[te_i], probs)
                    met["time_s"] = time.perf_counter() - t0
                    runs.append(met)
                    fold_rows.append({
                        "setting": setting_name,
                        "method": method,
                        "seed": s,
                        "fold": fi,
                        **{k: round(float(v), 6) for k, v in met.items()},
                    })
            sum_m = summarize_runs(runs)
            summary[setting_name][method] = sum_m
            print(
                f"  [{setting_name:24s} {method:4s}] MCC={sum_m['mcc_mean']:.4f}±{sum_m['mcc_std']:.4f} | "
                f"F1={sum_m['f1_mean']:.4f}±{sum_m['f1_std']:.4f}"
            )

    summary["random_sdi_f1"] = {
        m: round(summary["random_cv_all"][m]["f1_mean"] - summary["random_cv_same_era_bzzr0"][m]["f1_mean"], 4)
        for m in TUNABLE_METHODS
    }
    print(f"\n  -> D3 Random-split SDI (F1_random_all - F1_random_same_era): {summary['random_sdi_f1']}")

    pd.DataFrame(fold_rows).to_csv(os.path.join(TABLES_DIR, "repro_d3_fold_runs.csv"), index=False)
    with open(os.path.join(TABLES_DIR, "repro_d3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"  -> Saved repro_d3_fold_runs.csv ({len(fold_rows)} rows) and repro_d3_summary.json")


def main() -> None:
    cfg = load_config()
    seeds = list(cfg["protocol"]["seeds"])
    n_boot = int(cfg["protocol"]["bootstrap_resamples"])

    parser = argparse.ArgumentParser(
        description="Step 5.4: Run Published vs. Reproduced baselines and recover per-seed D2 logs."
    )
    parser.add_argument("--dataset", choices=["d1", "d2", "d3", "all"], default="all")
    parser.add_argument(
        "--include-tabpfn",
        action="store_true",
        help="Optionally evaluate TabPFN on D1 random 80/20 split.",
    )
    args = parser.parse_args()

    os.makedirs(TABLES_DIR, exist_ok=True)
    targets = ["d1", "d2", "d3"] if args.dataset == "all" else [args.dataset]

    save_env(
        "repro_baselines",
        extra={"stage": "step5_repro_baselines", "datasets": targets, "seeds": seeds},
    )

    for ds in targets:
        if ds == "d1":
            eval_d1_repro(seeds, n_boot, include_tabpfn=args.include_tabpfn)
        elif ds == "d2":
            eval_d2_repro(seeds, n_boot)
        elif ds == "d3":
            eval_d3_repro(seeds)


if __name__ == "__main__":
    main()

