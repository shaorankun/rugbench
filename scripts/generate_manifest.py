"""Generate results/RESULTS_MANIFEST.csv mapping every Result ID (R1..R19) to files, raw data, commands, and commit."""
from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "RESULTS_MANIFEST.csv"


def _git_short_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def main() -> None:
    commit = _git_short_commit()
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    entries = [
        ("R1", "table", "results/tables/Tab_00_execution_status.csv", "T1-T7", "All",
         "results/raw/*.csv", "python scripts/build_week5_tables.py", 6, "Table 1", "Execution status of all 15 Week 4 scenarios"),
        ("R2", "table", "results/tables/Tab_T1-01_d1_benchmark.csv", "T1-01", "H1",
         "results/raw/T1-01_runs.csv", "python scripts/build_week5_tables.py", 7, "Table 2", "D1 5-method benchmark + McNemar vs LR"),
        ("R3", "figure", "results/figures/Fig_T1-01_d1_mcc_by_method.pdf", "T1-01", "H1",
         "results/raw/T1-01_runs.csv", "python scripts/make_paper_figures.py", 7, "Fig. 2", "D1 per-seed MCC dots and 95% CI"),
        ("R4", "table", "results/tables/Tab_Published_vs_Reproduced.csv", "T1-01,T1-02,T1-03", "H1,H2,H3",
         "results/raw/T1-01_runs.csv;T1-02_runs.csv;T1-03_runs.csv", "python scripts/build_week5_tables.py", 2, "Table 3", "Published vs Reproduced across [1], [2], [4]"),
        ("R5", "table", "results/tables/Tab_T1-02_d2_leakage_ladder.csv", "T1-02", "H2",
         "results/raw/T1-02_runs.csv", "python scripts/build_week5_tables.py", 8, "Table 4", "D2 4-step leakage ladder and paired H2 test"),
        ("R6", "figure", "results/figures/Fig_T1-02_d2_leakage_ladder.pdf", "T1-02", "H2",
         "results/raw/T1-02_runs.csv;T2-03_runs.csv", "python scripts/make_paper_figures.py", 8, "Fig. 3", "D2 MCC drop across leakage levels"),
        ("R7", "table", "results/tables/Tab_T1-03_d3_shortcut_sdi.csv", "T1-03", "H3",
         "results/raw/T1-03_runs.csv", "python scripts/build_week5_tables.py", 9, "Table 5", "D3 clone-grouped vs random CV and SDI"),
        ("R8", "figure", "results/figures/Fig_T1-03_d3_shortcut_sdi.pdf", "T1-03", "H3",
         "results/raw/T1-03_runs.csv", "python scripts/make_paper_figures.py", 9, "Fig. 4", "D3 F1 collapse in same_era_bzzr0 across 5 models"),
        ("R9", "table", "results/tables/Tab_T1-04_d2_fair10k.csv", "T1-04", "H1",
         "results/raw/T1-04_runs.csv;results/tables/eval_d2_tabpfn.json", "python scripts/build_week5_tables.py", 10, "Table 6", "D2 fair-10k 5-method accuracy vs runtime"),
        ("R10", "figure", "results/figures/Fig_T1-04_d2_fair10k_tradeoff.pdf", "T1-04", "H1",
         "results/tables/eval_d2_summary.json;eval_d2_tabpfn.json", "python scripts/make_paper_figures.py", 10, "Fig. 5", "D2 fair-10k MCC vs log runtime"),
        ("R11", "table", "results/tables/Tab_T2-01_threshold_sweep.csv", "T2-01", "I4",
         "results/raw/T2-01_threshold.csv", "python scripts/build_week5_tables.py", 11, "Table 7", "D1 validation and test threshold sweep"),
        ("R12", "table", "results/tables/Tab_T2-02_T2-03_ablation.csv", "T2-02,T2-03", "H2,H3",
         "results/raw/T2-02_runs.csv;T2-03_runs.csv", "python scripts/build_week5_tables.py", 11, "Table 8", "D3 conflict sensitivity and D2 unseen/non-quote"),
        ("R13", "table", "results/tables/Tab_T7_robustness.csv", "T7-01,T7-02", "H4,RQ3",
         "results/raw/T7-01_runs.csv;T7-02_runs.csv", "python scripts/build_week5_tables.py", 12, "Table 9", "D2 temporal drift and D1 ETH vs BSC"),
        ("R14", "figure", "results/figures/Fig_T7-01_robustness.pdf", "T7-01,T7-02", "H4,RQ3",
         "results/raw/T7-01_runs.csv;T7-02_runs.csv", "python scripts/make_paper_figures.py", 12, "Fig. 6", "Temporal drift and cross-chain stability"),
        ("R15", "table", "results/tables/Tab_H1-H5_hypothesis_verdicts.csv", "H1-H5", "H1-H5",
         "results/raw/*.csv", "python scripts/build_week5_tables.py", 13, "Table 10", "Pre-registered hypothesis verdicts"),
        ("R16", "table", "results/tables/Tab_SHAP_d1_top10.csv", "Step6-SHAP", "RQ1",
         "data/processed/features_d1.csv;artifacts/params/d1_*", "python scripts/run_shap_and_errors.py", 15, "Table 11", "D1 top-10 SHAP features (RF, XGBoost, LightGBM)"),
        ("R17", "table", "results/tables/Tab_SHAP_d3_no_era_top10.csv", "Step6-SHAP", "H3",
         "data/processed/d3_features_clean.csv;artifacts/params/d3_all_*", "python scripts/run_shap_and_errors.py", 15, "Table 12", "D3 no_era top-10 TreeSHAP opcodes"),
        ("R18", "figure", "results/figures/Fig_SHAP_d1_d3_importance.pdf", "Step6-SHAP", "RQ1,H3",
         "results/processed/shap_summary.json", "python scripts/make_paper_figures.py", 15, "Fig. 7", "D1 and D3 TreeSHAP feature importance"),
        ("R19", "table", "results/tables/Tab_Error_Analysis_d1.csv", "Step6-Err", "RQ1",
         "results/tables/preds_d1_rf.csv;preds_d1_tabpfn.csv", "python scripts/run_shap_and_errors.py", 15, "Table 13", "D1 top-3 FP and top-3 FN error cases"),
    ]

    optional_phase2_entries = [
        ("R20", "table", "results/tables/Tab_T5_T6_onchain_summary.csv", "T5-01,T5-02,T6", "H5",
         "results/raw/T5-01_gas.csv;T5-02_latency.csv;T6_e2e.csv", "python scripts/export_onchain_raw.py", "-", "On-chain Table", "Anvil pre-Glamsterdam vs Sepolia Glamsterdam gas, latency, and T6 hash verification"),
        ("R21", "table", "results/tables/Tab_E1_d1_midpoint_audit.csv", "E1", "A2",
         "results/raw/E1_d1_asof_runs.csv;data/asof_D1.csv", "python scripts/run_e1_d1_asof_audit.py", "-", "E1 Table", "D1 midpoint look-ahead audit (a-c + window-only probe + benign PR-AUC)"),
        ("R22", "figure", "results/figures/Fig_E1_d1_asof_audit.pdf", "E1", "A2",
         "results/processed/e1_d1_asof_summary.json", "python scripts/build_phase2_master_and_figures.py", "-", "Fig. E1", "D1 duration gap and ROC-AUC across E1 as-of configurations"),
        ("R23", "table", "results/tables/Tab_E7_d1_crosschain_asof.csv", "E7", "RQ3",
         "results/raw/E7_d1_crosschain_asof.csv", "python scripts/run_e1_d1_asof_audit.py", "-", "E7 Table", "D1 ETH vs BSC stratified and zero-shot chain transfer under as-of features"),
        ("R24", "table", "results/tables/Tab_E2_d2_leakage_ladder.csv", "E2", "A1",
         "results/raw/E2_d2_pool_creation.csv;T1-02_runs.csv", "python scripts/run_e2_d2_pool_creation.py", "-", "E2 Table", "D2 5-step inactivity ladder with strict pool_creation_only (as-of t0) tier"),
        ("R25", "figure", "results/figures/Fig_E2_d2_leakage_ladder_5step.pdf", "E2", "A1",
         "results/processed/e2_d2_ladder_summary.json", "python scripts/build_phase2_master_and_figures.py", "-", "Fig. E2", "D2 5-step inactivity MCC ladder through pool_creation_only and unseen_mint"),
        ("R26", "table", "results/tables/Tab_E3_d3_sdi_fixed.csv", "E3", "A3,H3",
         "results/raw/E3_d3_factorial_runs.csv", "python scripts/run_e3_sdi_audit.py", "-", "E3 SDI Table", "D3 prevalence-matched SDI_pi (2.84%) and threshold-free SDI (ROC, AP_lift) with cluster-bootstrap CIs <= 1"),
        ("R27", "table", "results/tables/Tab_E3_d3_factorial_2x2x2.csv", "E3", "A3,H3",
         "results/raw/E3_d3_factorial_runs.csv", "python scripts/run_e3_sdi_audit.py", "-", "E3 Factorial", "D3 full 2x2x2 factorial audit {Random,Clone} x {With,No era} x {Mixed,Same-era}"),
        ("R28", "figure", "results/figures/Fig_E3_d3_factorial_2x2x2.pdf", "E3", "A3,H3",
         "results/processed/e3_d3_sdi_summary.json", "python scripts/build_phase2_master_and_figures.py", "-", "Fig. E3", "D3 2x2x2 factorial ROC-AUC and bounded fixed SDI metrics"),
        ("R29", "table", "results/tables/source_probe.csv", "E4", "A3",
         "data/processed/d3_features_clean.csv", "python scripts/run_e4_d3_source_audit.py", "-", "E4 Probe", "D3 clone-grouped source probe comparing era_only vs no_era_opcodes vs selectors_only"),
        ("R30", "figure", "results/figures/Fig_E4_d3_source_era.pdf", "E4", "A3",
         "results/processed/e4_d3_source_summary.json", "python scripts/build_phase2_master_and_figures.py", "-", "Fig. E4", "D3 compiler metadata and solc version split across TokenScout vs Security Reports"),
        ("R31", "table", "results/tables/Tab_E5_master_audit.csv", "E5", "A1,A2,A3",
         "results/processed/e1..e4_summary.json", "python scripts/build_phase2_master_and_figures.py", "-", "Master E5", "Master Published vs Reproduced vs Audited comparison across D1, D2 (inactive), and D3"),
        ("R32", "raw_test", "results/raw/T3_T4_tests.xml", "T3,T4", "H5",
         "contracts/tests/test_functional_t3.py;test_security_fuzz_t4.py", "python -m pytest contracts/tests/ --junitxml=results/raw/T3_T4_tests.xml", "-", "On-chain T3/T4", "19/19 pytest cases passed (12 functional + 7 security/400 Hypothesis fuzzing examples, 0 failures)"),
    ]
    for item in optional_phase2_entries:
        if (ROOT / item[2]).exists():
            entries.append(item)

    rows = []
    missing = []
    for rid, rtype, rel_file, sid, hyp, src, cmd, slide, puse, note in entries:
        exists = (ROOT / rel_file).exists()
        if not exists:
            missing.append(rel_file)
        rows.append({
            "result_id": rid,
            "type": rtype,
            "file": rel_file,
            "scenario_id": sid,
            "hypothesis": hyp,
            "source_data": src,
            "script_command": cmd,
            "git_commit": commit,
            "run_date": run_date,
            "slide_no": slide,
            "paper_use": puse,
            "note": note,
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_PATH, index=False)
    print(f"[manifest] wrote {OUT_PATH.relative_to(ROOT).as_posix()} ({len(rows)} entries)")
    if missing:
        print(f"[manifest][WARN] {len(missing)} referenced files missing on disk: {missing}")
    else:
        print(f"[manifest] verified: all {len(rows)} referenced result files exist on disk.")


if __name__ == "__main__":
    main()

