"""
===============================================================================
BƯỚC 4: TẠO CÁC TẬP CHIA CHỐNG RÒ RỈ DỮ LIỆU (src/benchmark/build_splits.py)
===============================================================================
MỤC ĐÍCH CỦA FILE NÀY:
Tạo và lưu cố định chỉ số dòng (row index) cho toàn bộ các tập train / val / test
của 3 bộ dữ liệu D1, D2, D3 vào artifacts/splits/*.json để cả 5 mô hình AI
(LR, RF, XGBoost, LightGBM, TabPFN) đều thi trên CÙNG MỘT ĐỀ THI (Cải tiến I1):
1. D1 (TM-RugPull): Sắp xếp theo 'start_date' tăng dần -> 80% cũ nhất là
   train_full (trong đó 20% cuối làm validation), 20% mới nhất là test.
2. D2 (SolRPDS):
   - Forward split (I1/I2): 2021-2023 train_full (3 tháng cuối 2023 làm val),
     2024 làm test; kèm tập con test chỉ gồm các MINT chưa từng xuất hiện
     trong tập train (chống rò rỉ theo token).
   - Reproduction split (E1): train 2022 / test 2021 (đúng bài báo gốc [1]).
   - Fair TabPFN split (E5): lấy mẫu phân tầng 10.000 dòng từ tập train_full
     cho 5 seeds (0..4) để so sánh công bằng với TabPFN.
   - Temporal drift split (T7): train 2021-2022 -> test riêng 2023 và 2024.
3. D3 (RPHunter):
   - StratifiedGroupKFold (5 folds x 5 seeds) gom theo 'dup_group' để các đồng
     coin copy code giống nhau KHÔNG bao giờ vừa nằm trong train vừa ở test.
   - Kèm tập con cùng thế hệ compiler (same-era: era_old_meta_bzzr0 == 1) để
     đo chỉ số học vẹt SDI (I3), và tập độ nhạy loại toàn bộ 391 token xung đột.

ĐẦU VÀO : data/processed/{features_d1, features_d2_orig, d3_features_clean, d3_features}.csv
ĐẦU RA  : artifacts/splits/{d1_splits, d2_splits, d3_splits, split_summary}.json
===============================================================================
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

SPLITS_DIR = os.path.join("artifacts", "splits")
SEEDS = [0, 1, 2, 3, 4]


def build_d1_splits() -> dict:
    df = pd.read_csv(os.path.join("data", "processed", "features_d1.csv"))
    df["_start_dt"] = pd.to_datetime(df["start_date"], errors="raise")
    order = df.sort_values(["_start_dt", "row_id"], kind="mergesort").index.to_numpy()

    n = len(order)
    n_test = int(round(n * 0.20))        # 200 newest projects
    n_train_full = n - n_test            # 800 oldest projects
    n_val = int(round(n_train_full * 0.20))  # 160 newest of train_full
    n_train = n_train_full - n_val       # 640 oldest

    train_idx = order[:n_train].tolist()
    val_idx = order[n_train:n_train_full].tolist()
    train_full_idx = order[:n_train_full].tolist()
    test_idx = order[n_train_full:].tolist()

    # Strict temporal ordering checks on parsed datetimes
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_full_idx) & set(test_idx)) == 0
    assert df.loc[train_idx, "_start_dt"].max() <= df.loc[val_idx, "_start_dt"].min()
    assert df.loc[train_full_idx, "_start_dt"].max() <= df.loc[test_idx, "_start_dt"].min()

    payload = {
        "dataset": "D1_TM_RugPull",
        "split_type": "temporal_80_20",
        "n_total": n,
        "counts": {
            "train": len(train_idx),
            "val": len(val_idx),
            "train_full": len(train_full_idx),
            "test": len(test_idx),
        },
        "positive_rates": {
            "train": round(float(df.loc[train_idx, "label"].mean()), 4),
            "val": round(float(df.loc[val_idx, "label"].mean()), 4),
            "train_full": round(float(df.loc[train_full_idx, "label"].mean()), 4),
            "test": round(float(df.loc[test_idx, "label"].mean()), 4),
        },
        "date_boundaries": {
            "train_min": df.loc[train_idx, "_start_dt"].min().strftime("%Y-%m-%d"),
            "train_max": df.loc[train_idx, "_start_dt"].max().strftime("%Y-%m-%d"),
            "val_min": df.loc[val_idx, "_start_dt"].min().strftime("%Y-%m-%d"),
            "val_max": df.loc[val_idx, "_start_dt"].max().strftime("%Y-%m-%d"),
            "test_min": df.loc[test_idx, "_start_dt"].min().strftime("%Y-%m-%d"),
            "test_max": df.loc[test_idx, "_start_dt"].max().strftime("%Y-%m-%d"),
        },
        "train_idx": train_idx,
        "val_idx": val_idx,
        "train_full_idx": train_full_idx,
        "test_idx": test_idx,
    }
    with open(os.path.join(SPLITS_DIR, "d1_splits.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return {k: v for k, v in payload.items() if not k.endswith("_idx")}


def build_d2_splits() -> dict:
    df = pd.read_csv(
        os.path.join("data", "processed", "features_d2_orig.csv"),
        usecols=["row_id", "mint", "is_major_quote", "source_year", "first_activity_ts", "label"],
    )
    ts = pd.to_datetime(df["first_activity_ts"])

    # 1. Forward temporal split: train 2021-2023 (last 3 months of 2023 = val), test 2024
    train_mask = ts < "2023-10-01"
    val_mask = (ts >= "2023-10-01") & (ts < "2024-01-01")
    train_full_mask = df["source_year"].isin([2021, 2022, 2023])
    test_mask = df["source_year"] == 2024

    train_idx = df.index[train_mask].tolist()
    val_idx = df.index[val_mask].tolist()
    train_full_idx = df.index[train_full_mask].tolist()
    test_idx = df.index[test_mask].tolist()

    # Check MINT overlap between 2021-2023 and 2024; build strict unseen-MINT test subset
    train_mints = set(df.loc[train_full_idx, "mint"])
    test_unseen_mint_idx = df.index[test_mask & (~df["mint"].isin(train_mints))].tolist()
    test_non_quote_idx = df.index[test_mask & (df["is_major_quote"] == 0)].tolist()

    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_full_idx) & set(test_idx)) == 0
    assert len(train_idx) + len(val_idx) == len(train_full_idx)

    # 2. Reproduction split of [1] Table 4: train 2022, test 2021
    repro_train_idx = df.index[df["source_year"] == 2022].tolist()
    repro_test_idx = df.index[df["source_year"] == 2021].tolist()

    # 3. Fair 10,000-row stratified sample from train_full for TabPFN comparison (E5), per seed
    y_train_full = df.loc[train_full_idx, "label"].to_numpy()
    train_full_arr = np.array(train_full_idx)
    fair_10k_by_seed = {}
    for seed in SEEDS:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=10000, random_state=seed)
        sub_pos, _ = next(sss.split(train_full_arr, y_train_full))
        fair_10k_by_seed[str(seed)] = train_full_arr[sub_pos].tolist()

    # 4. Temporal drift split (T7): train 2021-2022 -> evaluate on 2023 and 2024 separately
    drift_train_idx = df.index[df["source_year"].isin([2021, 2022])].tolist()
    drift_test_2023_idx = df.index[df["source_year"] == 2023].tolist()
    drift_test_2024_idx = test_idx

    payload = {
        "dataset": "D2_SolRPDS",
        "split_type": "temporal_year_forward",
        "n_total": len(df),
        "counts": {
            "forward_train": len(train_idx),
            "forward_val": len(val_idx),
            "forward_train_full": len(train_full_idx),
            "forward_test_2024": len(test_idx),
            "forward_test_unseen_mint": len(test_unseen_mint_idx),
            "forward_test_non_quote": len(test_non_quote_idx),
            "repro_train_2022": len(repro_train_idx),
            "repro_test_2021": len(repro_test_idx),
            "fair_10k_sample": 10000,
            "drift_train_2021_2022": len(drift_train_idx),
            "drift_test_2023": len(drift_test_2023_idx),
        },
        "positive_rates": {
            "forward_train": round(float(df.loc[train_idx, "label"].mean()), 4),
            "forward_val": round(float(df.loc[val_idx, "label"].mean()), 4),
            "forward_test_2024": round(float(df.loc[test_idx, "label"].mean()), 4),
            "forward_test_unseen_mint": round(float(df.loc[test_unseen_mint_idx, "label"].mean()), 4),
            "repro_train_2022": round(float(df.loc[repro_train_idx, "label"].mean()), 4),
            "repro_test_2021": round(float(df.loc[repro_test_idx, "label"].mean()), 4),
        },
        "forward_train_idx": train_idx,
        "forward_val_idx": val_idx,
        "forward_train_full_idx": train_full_idx,
        "forward_test_idx": test_idx,
        "forward_test_unseen_mint_idx": test_unseen_mint_idx,
        "forward_test_non_quote_idx": test_non_quote_idx,
        "repro_train_idx": repro_train_idx,
        "repro_test_idx": repro_test_idx,
        "fair_10k_by_seed": fair_10k_by_seed,
        "drift_train_idx": drift_train_idx,
        "drift_test_2023_idx": drift_test_2023_idx,
        "drift_test_2024_idx": drift_test_2024_idx,
    }
    with open(os.path.join(SPLITS_DIR, "d2_splits.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return {k: v for k, v in payload.items() if not k.endswith("_idx") and k != "fair_10k_by_seed"}


def build_d3_splits() -> dict:
    df_clean = pd.read_csv(
        os.path.join("data", "processed", "d3_features_clean.csv"),
        usecols=["address", "label", "dup_group", "is_conflict_group", "era_old_meta_bzzr0", "era_old_meta_any"],
    )
    y = df_clean["label"].to_numpy()
    groups = df_clean["dup_group"].to_numpy()

    # Main 5-fold clone-grouped CV x 5 seeds
    cv_folds = {}
    for seed in SEEDS:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        seed_folds = []
        for fold_i, (tr, te) in enumerate(sgkf.split(df_clean, y, groups)):
            # Verify zero clone group leakage between train and test
            assert len(set(groups[tr]) & set(groups[te])) == 0, "Clone group leaked!"
            seed_folds.append({"fold": fold_i, "train_idx": tr.tolist(), "test_idx": te.tolist()})
        cv_folds[str(seed)] = seed_folds

    # Same-era subset (old metadata bzzr0: Solidity 0.4.x-0.5.8) for SDI measurement (I3)
    same_era_bzzr0_mask = df_clean["era_old_meta_bzzr0"] == 1
    same_era_idx = df_clean.index[same_era_bzzr0_mask].to_numpy()
    y_se = df_clean.loc[same_era_idx, "label"].to_numpy()
    g_se = df_clean.loc[same_era_idx, "dup_group"].to_numpy()

    same_era_folds = {}
    for seed in SEEDS:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        seed_folds = []
        for fold_i, (tr_pos, te_pos) in enumerate(sgkf.split(same_era_idx, y_se, g_se)):
            tr_global = same_era_idx[tr_pos]
            te_global = same_era_idx[te_pos]
            assert len(set(df_clean.loc[tr_global, "dup_group"]) & set(df_clean.loc[te_global, "dup_group"])) == 0
            seed_folds.append({"fold": fold_i, "train_idx": tr_global.tolist(), "test_idx": te_global.tolist()})
        same_era_folds[str(seed)] = seed_folds

    # Sensitivity subset: exclude all 391 tokens in the 6 conflict groups
    sens_idx = df_clean.index[df_clean["is_conflict_group"] == 0].tolist()

    payload = {
        "dataset": "D3_RPHunter_Bytecode",
        "split_type": "stratified_group_kfold_5x5",
        "n_clean": len(df_clean),
        "counts": {
            "clean_total": len(df_clean),
            "clean_rug_1": int((df_clean["label"] == 1).sum()),
            "clean_benign_0": int((df_clean["label"] == 0).sum()),
            "unique_clone_groups": int(df_clean["dup_group"].nunique()),
            "same_era_bzzr0_total": len(same_era_idx),
            "same_era_bzzr0_rug_1": int((y_se == 1).sum()),
            "same_era_bzzr0_benign_0": int((y_se == 0).sum()),
            "sensitivity_no_conflict_total": len(sens_idx),
        },
        "cv_folds_by_seed": cv_folds,
        "same_era_bzzr0_folds_by_seed": same_era_folds,
        "sensitivity_no_conflict_idx": sens_idx,
    }
    with open(os.path.join(SPLITS_DIR, "d3_splits.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return {k: v for k, v in payload.items() if k not in ("cv_folds_by_seed", "same_era_bzzr0_folds_by_seed", "sensitivity_no_conflict_idx")}


def main():
    os.makedirs(SPLITS_DIR, exist_ok=True)
    summary = {
        "d1": build_d1_splits(),
        "d2": build_d2_splits(),
        "d3": build_d3_splits(),
    }
    summary_path = os.path.join(SPLITS_DIR, "split_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== STEP 4 SPLITS CREATED & VERIFIED ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
