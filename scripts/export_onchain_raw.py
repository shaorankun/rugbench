"""Export standardized Part 4c raw files & summary tables for on-chain scenarios (T5-01, T5-02, T6).

Reads teammate on-chain outputs without mutating raw source logs:
  - results/tables/gas_report.csv       (Anvil pre-Glamsterdam gas profiling)
  - results/tables/sepolia_latency.csv  (Sepolia Glamsterdam latency, gas, and T6 hash checks)
  - results/tables/reporter_log.csv     (Titanoboa local reporter E2E checks)
  - results/tables/pilot_gas.json       (Week 4 estimates used ONLY as reference baseline, never pooled)
  - artifacts/sepolia_deployment.json   (Deployed Sepolia contract provenance)

Outputs:
  - results/raw/T5-01_gas.csv           (Part 4c schema; separates Anvil pre-Glamsterdam vs Sepolia Glamsterdam)
  - results/raw/T5-02_latency.csv       (Part 4c schema; preserves raw_window_label + honest normalized windows)
  - results/raw/T6_e2e.csv              (Standardized off-chain/on-chain hash consistency log)
  - results/tables/Tab_T5_T6_onchain_summary.{csv,tex}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
RAW_DIR = ROOT / "results" / "raw"
ARTIFACTS_DIR = ROOT / "artifacts"

# Honest normalized mapping for recorded UTC timestamps in sepolia_latency.csv
# (All raw_window_label values are preserved verbatim alongside normalized_window.)
WINDOW_MAP = {
    "test_run": "pilot_dec12_1151_utc7",
    "window1_day": "day1_dec12_1152_utc7_b1",
    "window2_night": "day1_dec12_1156_utc7_b2",
    "evening_utc7": "day2_dec13_1127_utc7",
}

GAS_OP_META = {
    "submit_score_cold": ("RugRiskRegistry", "submit_score", "new_write", "submit_score_first_write"),
    "submit_score_warm": ("RugRiskRegistry", "submit_score", "overwrite", "submit_score_overwrite"),
    "submit_batch_1": ("RugRiskRegistry", "submit_batch", "new_write", "submit_batch_1"),
    "submit_batch_10": ("RugRiskRegistry", "submit_batch", "new_write", "submit_batch_10"),
    "submit_batch_50": ("RugRiskRegistry", "submit_batch", "new_write", "submit_batch_50"),
    "pool_add_liquidity": ("GuardedPool", "add_liquidity", "new_write", "pool_add_liquidity_first"),
    "pool_swap_unflagged": ("GuardedPool", "swap(unflagged)", "overwrite", "pool_swap_unflagged"),
    "pool_swap_flagged_accept_risk": ("GuardedPool", "swap(flagged,accept_risk)", "overwrite", "pool_swap_flagged_accept_risk"),
    "pool_remove_liquidity": ("GuardedPool", "remove_liquidity", "overwrite", "pool_remove_liquidity"),
}


def load_week4_estimates() -> dict[str, int]:
    """Load Week 4 Titanoboa estimates strictly as estimated_gas reference (never pooled as measured T5)."""
    p = TABLES_DIR / "pilot_gas.json"
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    gm = data.get("gas_measurements", {})
    return {k: int(v.get("total_tx_gas", 0)) for k, v in gm.items()}


def export_t5_01_gas(estimates: dict[str, int], git_commit: str = "88cd268") -> pd.DataFrame:
    rows = []

    # 1. Anvil local (pre-Glamsterdam) from gas_report.csv
    gas_csv = TABLES_DIR / "gas_report.csv"
    if gas_csv.exists():
        df_g = pd.read_csv(gas_csv)
        for _, r in df_g.iterrows():
            op = str(r["operation"])
            contract, fn, state, est_key = GAS_OP_META.get(op, ("Unknown", op, "unknown", ""))
            est = estimates.get(est_key, np.nan)
            rows.append({
                "scenario_id": "T5-01",
                "contract": contract,
                "function": fn,
                "input_size": int(r["batch_size"]),
                "state": state,
                "gas_used": round(float(r["gas_mean"]), 1),
                "gas_std": round(float(r["gas_std"]), 1),
                "gas_min": int(r["gas_min"]),
                "gas_max": int(r["gas_max"]),
                "gas_per_token": round(float(r["gas_per_token"]), 1),
                "estimated_gas": int(est) if pd.notna(est) and est > 0 else "",
                "n_runs": int(r["n_runs"]),
                "network": "anvil_local_pre_glamsterdam",
                "git_commit": git_commit,
                "run_date": "2026-12-12",
                "source_file": "results/tables/gas_report.csv",
            })

    # 2. Real Sepolia Glamsterdam cold vs warm submit_score gas from sepolia_latency.csv
    sep_csv = TABLES_DIR / "sepolia_latency.csv"
    if sep_csv.exists():
        df_s = pd.read_csv(sep_csv)
        df_s["slot_state"] = np.where(df_s["gas_used"] > 200_000, "new_write", "overwrite")
        for state, grp in df_s.groupby("slot_state"):
            est_key = "submit_score_first_write" if state == "new_write" else "submit_score_overwrite"
            est = estimates.get(est_key, np.nan)
            rows.append({
                "scenario_id": "T5-01",
                "contract": "RugRiskRegistry",
                "function": "submit_score",
                "input_size": 1,
                "state": state,
                "gas_used": round(float(grp["gas_used"].mean()), 1),
                "gas_std": round(float(grp["gas_used"].std(ddof=1)) if len(grp) > 1 else 0.0, 1),
                "gas_min": int(grp["gas_used"].min()),
                "gas_max": int(grp["gas_used"].max()),
                "gas_per_token": round(float(grp["gas_used"].mean()), 1),
                "estimated_gas": int(est) if pd.notna(est) and est > 0 else "",
                "n_runs": int(len(grp)),
                "network": "sepolia_glamsterdam",
                "git_commit": git_commit,
                "run_date": "2026-12-12..13",
                "source_file": "results/tables/sepolia_latency.csv",
            })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(RAW_DIR / "T5-01_gas.csv", index=False)
    print(f"[onchain-raw] wrote results/raw/T5-01_gas.csv ({len(df_out)} rows)")
    return df_out


def export_t5_02_latency(git_commit: str = "88cd268") -> pd.DataFrame:
    sep_csv = TABLES_DIR / "sepolia_latency.csv"
    if not sep_csv.exists():
        print("[onchain-raw] sepolia_latency.csv not found; skipping T5-02_latency.csv")
        return pd.DataFrame()

    df_s = pd.read_csv(sep_csv)
    rows = []
    for _, r in df_s.iterrows():
        raw_win = str(r["window"])
        norm_win = WINDOW_MAP.get(raw_win, raw_win)
        gas = int(r["gas_used"])
        slot_state = "new_write" if gas > 200_000 else "overwrite"
        ts = str(r["timestamp_utc"])
        rows.append({
            "scenario_id": "T5-02",
            "function": str(r["operation"]),
            "window": norm_win,
            "raw_window_label": raw_win,
            "tx_hash": str(r["tx_hash"]),
            "latency_s": round(float(r["latency_s"]), 3),
            "network": str(r["network_spec"]),
            "rpc": "sepolia_public_rpc_from_env",
            "git_commit": git_commit,
            "run_date": ts[:10],
            "timestamp_utc": ts,
            "block_number": int(r["block_number"]),
            "gas_used": gas,
            "slot_state": slot_state,
            "t6_hash_match": bool(r["t6_hash_match"]),
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(RAW_DIR / "T5-02_latency.csv", index=False)
    print(f"[onchain-raw] wrote results/raw/T5-02_latency.csv ({len(df_out)} rows)")
    return df_out


def export_t6_e2e(git_commit: str = "88cd268") -> pd.DataFrame:
    rows = []
    rep_csv = TABLES_DIR / "reporter_log.csv"
    if rep_csv.exists():
        df_r = pd.read_csv(rep_csv)
        for _, r in df_r.iterrows():
            rows.append({
                "scenario_id": "T6-01",
                "network": str(r["network"]),
                "mode": str(r["mode"]),
                "row_id": int(r["row_id"]),
                "token": str(r["token"]),
                "score_bps": int(r["score_bps"]),
                "tx_hash": str(r["tx_hash"]),
                "gas_used": float(r["gas_used"]),
                "latency_s": float(r["latency_s"]),
                "verified_match": bool(r["verified_match"]),
                "git_commit": git_commit,
                "run_date": str(r["timestamp_utc"])[:10],
            })

    sep_csv = TABLES_DIR / "sepolia_latency.csv"
    if sep_csv.exists():
        df_s = pd.read_csv(sep_csv)
        for _, r in df_s.iterrows():
            rows.append({
                "scenario_id": "T6-02",
                "network": str(r["network_spec"]),
                "mode": f"{r['operation']} ({WINDOW_MAP.get(str(r['window']), str(r['window']))})",
                "row_id": int(r["run_idx"]),
                "token": "",
                "score_bps": "",
                "tx_hash": str(r["tx_hash"]),
                "gas_used": int(r["gas_used"]),
                "latency_s": round(float(r["latency_s"]), 3),
                "verified_match": bool(r["t6_hash_match"]),
                "git_commit": git_commit,
                "run_date": str(r["timestamp_utc"])[:10],
            })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(RAW_DIR / "T6_e2e.csv", index=False)
    print(f"[onchain-raw] wrote results/raw/T6_e2e.csv ({len(df_out)} rows)")
    return df_out


def build_onchain_summary_table(df_gas: pd.DataFrame, df_lat: pd.DataFrame) -> None:
    summary_rows = []
    if not df_gas.empty:
        for _, r in df_gas.iterrows():
            est = r["estimated_gas"]
            diff_pct = (
                f"{((r['gas_used'] - float(est)) / float(est)) * 100.0:+.1f}%"
                if est != "" and float(est) > 0
                else "--"
            )
            eth_20gwei = r["gas_used"] * 20e-9
            summary_rows.append({
                "Category": "T5-01 Gas",
                "Network": r["network"],
                "Operation / Window": f"{r['contract']}.{r['function']} (N={r['input_size']}, {r['state']})",
                "n": int(r["n_runs"]),
                "Metric Summary": f"{r['gas_used']:,.1f} gas ({r['gas_per_token']:,.1f}/tok)",
                "Reference / Extra": f"vs W4 est: {diff_pct} | {eth_20gwei:.5f} ETH @20 gwei",
            })

    if not df_lat.empty:
        for win, grp in df_lat.groupby("window", sort=False):
            lats = grp["latency_s"].to_numpy(dtype=float)
            med = float(np.median(lats))
            p95 = float(np.percentile(lats, 95))
            mx = float(np.max(lats))
            matches = int(grp["t6_hash_match"].sum())
            raw_lbl = grp["raw_window_label"].iloc[0]
            summary_rows.append({
                "Category": "T5-02 Latency & T6",
                "Network": grp["network"].iloc[0],
                "Operation / Window": f"submit_score [{win}] (raw: {raw_lbl})",
                "n": int(len(lats)),
                "Metric Summary": f"median {med:.2f}s, p95 {p95:.2f}s, max {mx:.2f}s",
                "Reference / Extra": f"T6 hash match: {matches}/{len(lats)} (1 conf.)",
            })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(TABLES_DIR / "Tab_T5_T6_onchain_summary.csv", index=False)
    with open(TABLES_DIR / "Tab_T5_T6_onchain_summary.tex", "w", encoding="utf-8") as f:
        f.write(
            df_sum.to_latex(
                index=False,
                escape=True,
                caption=(
                    "On-chain gas (T5-01: Anvil pre-Glamsterdam vs. Sepolia Glamsterdam), "
                    "Sepolia confirmation latency (T5-02), and E2E hash verification (T6)."
                ),
                label="tab:t5_t6_onchain",
            )
        )
    print(f"[onchain-raw] wrote Tab_T5_T6_onchain_summary.csv & .tex ({len(df_sum)} rows)")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    estimates = load_week4_estimates()
    df_gas = export_t5_01_gas(estimates)
    df_lat = export_t5_02_latency()
    export_t6_e2e()
    build_onchain_summary_table(df_gas, df_lat)


if __name__ == "__main__":
    main()

