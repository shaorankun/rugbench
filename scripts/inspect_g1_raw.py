"""G1 Read-Only Raw Data Audit Script (D1 midpoint window, D2 labels, D3 Dataset.zip & compiler eras).

Inspects local raw and processed files WITHOUT modifying any training/raw inputs:
  1. D1 (data/raw/d1_tm_rugpull/dataset.xlsx): checks raw columns, parses
     `project starting date` & `project end date`, computes duration & midpoint
     window length by label (benign vs scam), computes single-feature ROC-AUC of
     window length alone, and Spearman correlation of every numeric feature with
     window length.
  2. D2 (data/raw/d2_solrpds/*.csv + features_d2_noleak.csv): checks exact raw
     columns and inactivity prevalence across train/val/test/unseen_mint/non_quote.
  3. D3 (data/raw/d3_rphunter/Dataset.zip + d3_features.csv): lists all entries
     inside Dataset.zip (checking whether transaction/timestamp files exist) and
     cross-tabulates compiler metadata (bzzr0, bzzr1, ipfs, none) & solc major
     versions by label (TokenScout benign vs security-report rug).

Saves summary JSON to results/processed/g1_raw_inspection.json.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW_D1 = ROOT / "data" / "raw" / "d1_tm_rugpull" / "dataset.xlsx"
RAW_D2_DIR = ROOT / "data" / "raw" / "d2_solrpds"
RAW_D3_ZIP = ROOT / "data" / "raw" / "d3_rphunter" / "Dataset.zip"
PROC_DIR = ROOT / "data" / "processed"
SPLITS_DIR = ROOT / "artifacts" / "splits"
OUT_JSON = ROOT / "results" / "processed" / "g1_raw_inspection.json"


def inspect_d1() -> dict:
    print("=" * 72)
    print("[G1-D1] Inspecting TM-RugPull raw Excel & midpoint observation window")
    print("=" * 72)
    df_raw = pd.read_excel(RAW_D1)
    df_raw.columns = [str(c).strip() for c in df_raw.columns]
    df_feat = pd.read_csv(PROC_DIR / "features_d1.csv")

    start_dt = pd.to_datetime(df_raw["project starting date"], errors="coerce")
    end_dt = pd.to_datetime(df_raw["project end date"], errors="coerce")
    label = (df_raw["class"].astype(str).str.strip().str.lower() == "scam").astype(int)

    dur_days = (end_dt - start_dt).dt.total_seconds() / 86400.0
    mid_days = dur_days / 2.0

    valid_mask = dur_days.notna()
    neg_mask = valid_mask & (dur_days < 0)
    print(f"  Raw shape         : {df_raw.shape[0]} rows x {df_raw.shape[1]} cols")
    print(f"  start_date missing: {int(start_dt.isna().sum())}")
    print(f"  end_date missing  : {int(end_dt.isna().sum())} "
          f"(benign={int((end_dt.isna() & (label == 0)).sum())}, "
          f"scam={int((end_dt.isna() & (label == 1)).sum())})")
    print(f"  negative duration : {int(neg_mask.sum())}")

    stats_by_label = {}
    for cls_val, cls_name in [(0, "benign_0"), (1, "scam_1")]:
        vals = dur_days[valid_mask & (label == cls_val)]
        mvals = mid_days[valid_mask & (label == cls_val)]
        stats_by_label[cls_name] = {
            "n_valid_duration": int(len(vals)),
            "n_missing_end_date": int(((~valid_mask) & (label == cls_val)).sum()),
            "duration_days_median": round(float(vals.median()), 2) if len(vals) else None,
            "duration_days_q25": round(float(vals.quantile(0.25)), 2) if len(vals) else None,
            "duration_days_q75": round(float(vals.quantile(0.75)), 2) if len(vals) else None,
            "duration_days_mean": round(float(vals.mean()), 2) if len(vals) else None,
            "duration_days_min": round(float(vals.min()), 2) if len(vals) else None,
            "duration_days_max": round(float(vals.max()), 2) if len(vals) else None,
            "midpoint_days_median": round(float(mvals.median()), 2) if len(mvals) else None,
        }
        s = stats_by_label[cls_name]
        print(
            f"  [{cls_name}] n_valid={s['n_valid_duration']} (missing={s['n_missing_end_date']}) | "
            f"duration median={s['duration_days_median']}d "
            f"[IQR {s['duration_days_q25']}–{s['duration_days_q75']}d], "
            f"midpoint median={s['midpoint_days_median']}d"
        )

    # Single-feature separation of window length (shorter duration -> higher scam risk)
    v_ben = dur_days[valid_mask & (label == 0)]
    v_scam = dur_days[valid_mask & (label == 1)]
    mw_p = float(mannwhitneyu(v_ben, v_scam, alternative="two-sided").pvalue) if len(v_ben) and len(v_scam) else None
    # ROC-AUC using -duration_days (shorter window predicts scam=1)
    auc_neg_dur = float(roc_auc_score(label[valid_mask], -dur_days[valid_mask])) if len(v_ben) and len(v_scam) else None
    print(f"  Window-length separation (valid rows): Mann-Whitney p={mw_p:.3e} | "
          f"ROC-AUC(-duration_days)={auc_neg_dur:.4f}")

    # End-date missingness indicator alone (if benign projects omit end_date because still alive!)
    end_present = end_dt.notna().astype(int)
    auc_end_present = float(roc_auc_score(label, end_present))
    print(f"  End-date presence indicator alone   : ROC-AUC(has_end_date)={auc_end_present:.4f}")

    # Spearman correlation of the 16 numeric log1p features with duration_days
    with open(PROC_DIR / "d1_schema.json", "r", encoding="utf-8") as f:
        schema = json.load(f)
    corrs = {}
    print("  Top Spearman correlations between numeric features and duration_days (valid rows):")
    for col in schema["log1p_columns"]:
        mask = valid_mask & df_feat[col].notna()
        if mask.sum() > 10:
            rho, pval = spearmanr(df_feat.loc[mask, col], dur_days[mask])
            corrs[col] = {"spearman_rho": round(float(rho), 4), "p_value": float(pval), "n": int(mask.sum())}
    for col, info in sorted(corrs.items(), key=lambda kv: abs(kv[1]["spearman_rho"]), reverse=True)[:10]:
        print(f"    {col:34s}: rho={info['spearman_rho']:+.4f} (p={info['p_value']:.2e})")

    return {
        "raw_columns": list(df_raw.columns),
        "n_rows": int(len(df_raw)),
        "n_start_missing": int(start_dt.isna().sum()),
        "n_end_missing": int(end_dt.isna().sum()),
        "n_negative_duration": int(neg_mask.sum()),
        "stats_by_label": stats_by_label,
        "mann_whitney_p": mw_p,
        "roc_auc_neg_duration_valid": round(auc_neg_dur, 4) if auc_neg_dur is not None else None,
        "roc_auc_has_end_date_all": round(auc_end_present, 4),
        "feature_duration_spearman": corrs,
    }


def inspect_d2() -> dict:
    print("\n" + "=" * 72)
    print("[G1-D2] Inspecting SolRPDS raw CSV columns & inactivity prevalence")
    print("=" * 72)
    raw_cols = {}
    for fname in ["2021.csv", "2022.csv", "2023.csv", "Jan_2024-Nov_2024.csv"]:
        df_head = pd.read_csv(RAW_D2_DIR / fname, nrows=3)
        raw_cols[fname] = list(df_head.columns)
    print(f"  Raw columns (2024): {raw_cols['Jan_2024-Nov_2024.csv']}")

    df_nl = pd.read_csv(PROC_DIR / "features_d2_noleak.csv", usecols=["source_year", "is_major_quote", "label"])
    by_year = {}
    for yr, grp in df_nl.groupby("source_year"):
        by_year[str(yr)] = {
            "n_rows": int(len(grp)),
            "n_inactive_1": int((grp["label"] == 1).sum()),
            "inactive_rate": round(float(grp["label"].mean()), 4),
            "major_quote_share": round(float(grp["is_major_quote"].mean()), 4),
        }
        s = by_year[str(yr)]
        print(
            f"  Year {yr}: n={s['n_rows']:6,d} | inactive={s['n_inactive_1']:5,d} "
            f"({s['inactive_rate']*100:5.2f}%) | major_quote={s['major_quote_share']*100:5.2f}%"
        )
    return {"raw_columns_by_file": raw_cols, "by_year": by_year}


def inspect_d3() -> dict:
    print("\n" + "=" * 72)
    print("[G1-D3] Inspecting RPHunter Dataset.zip contents & compiler-era breakdown")
    print("=" * 72)
    outer_entries = []
    inner_samples = {}
    with zipfile.ZipFile(RAW_D3_ZIP, "r") as zf:
        for info in zf.infolist():
            outer_entries.append({"filename": info.filename, "file_size": info.file_size})
            print(f"  Dataset.zip entry : {info.filename} ({info.file_size:,} bytes)")
            if info.filename.lower().endswith(".zip"):
                import io
                with zipfile.ZipFile(io.BytesIO(zf.read(info.filename))) as sub:
                    names = sub.namelist()
                    inner_samples[info.filename] = {
                        "n_entries": len(names),
                        "first_5": names[:5],
                    }
                    print(f"    -> {len(names)} entries; sample: {names[:3]}")

    has_non_bytecode_files = any(
        not (e["filename"].endswith("/") or "bytecode" in e["filename"].lower())
        for e in outer_entries
    )
    print(f"  Contains non-bytecode files (e.g. tx/timestamps)? -> {has_non_bytecode_files}")

    df = pd.read_csv(PROC_DIR / "d3_features.csv")
    # Classify metadata category mutually exclusively
    def meta_cat(row) -> str:
        if row["era_old_meta_bzzr0"] == 1:
            return "bzzr0"
        if row["era_old_meta_bzzr1"] == 1:
            return "bzzr1"
        if row["era_new_meta_ipfs"] == 1:
            return "ipfs"
        if row["era_has_metadata"] == 1:
            return "other_meta"
        return "no_metadata"

    df["meta_category"] = df.apply(meta_cat, axis=1)
    ct_meta = pd.crosstab(df["meta_category"], df["label"], margins=True)
    print("\n  Compiler metadata category x label (0=TokenScout benign, 1=Security-report rug):")
    print(ct_meta.to_string())

    solc_cols = ["era_solc_0_4", "era_solc_0_5", "era_solc_0_6", "era_solc_0_7", "era_solc_0_8"]
    solc_summary = {}
    print("\n  Explicit solc major version flags x label:")
    for c in solc_cols:
        n0 = int(((df[c] == 1) & (df["label"] == 0)).sum())
        n1 = int(((df[c] == 1) & (df["label"] == 1)).sum())
        solc_summary[c] = {"benign_0": n0, "rug_1": n1}
        print(f"    {c:16s}: benign_0={n0:4d} | rug_1={n1:4d}")

    return {
        "outer_entries": outer_entries,
        "inner_samples": inner_samples,
        "has_non_bytecode_files": has_non_bytecode_files,
        "metadata_by_label": {
            cat: {
                "benign_0": int(((df["meta_category"] == cat) & (df["label"] == 0)).sum()),
                "rug_1": int(((df["meta_category"] == cat) & (df["label"] == 1)).sum()),
            }
            for cat in ["bzzr0", "bzzr1", "ipfs", "other_meta", "no_metadata"]
        },
        "solc_major_by_label": solc_summary,
    }


def main() -> None:
    report = {
        "d1": inspect_d1(),
        "d2": inspect_d2(),
        "d3": inspect_d3(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[G1] Saved full inspection report to {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

