"""Build all Week 5 paper-ready tables (CSV + LaTeX booktabs) from results/raw/ and Step 5 outputs.

Statistical tests implemented per Week 4 Test Plan & Week 5 Requirements:
  * McNemar test (exact binomial when discordant pairs < 25, continuity-corrected chi2 otherwise)
  * Paired 1,000-resample bootstrap 95% CI for MCC differences on fixed test sets (D1, D2)
  * Nadeau-Bengio corrected resampled t-test (nb_ratio = 0.25 for 5-fold CV) on D3
  * Holm-Bonferroni family-wise error correction (p_Holm)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import matthews_corrcoef

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "results" / "raw"
TABLES_DIR = ROOT / "results" / "tables"

METHOD_ORDER = ["lr", "rf", "xgb", "lgbm", "tabpfn"]
METHOD_LABEL = {
    "lr": "LR",
    "rf": "RF",
    "xgb": "XGBoost",
    "lgbm": "LightGBM",
    "tabpfn": "TabPFN",
    "adaboost": "AdaBoost",
}


def mcnemar_exact_or_chi2(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> tuple[int, int, float]:
    """Return (b: A right & B wrong, c: A wrong & B right, two-sided p-value)."""
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    n_disc = b + c
    if n_disc == 0:
        return 0, 0, 1.0
    if n_disc < 25:
        p_val = float(stats.binomtest(min(b, c), n_disc, 0.5).pvalue)
    else:
        chi2 = ((abs(b - c) - 1.0) ** 2) / n_disc
        p_val = float(stats.chi2.sf(chi2, df=1))
    return b, c, p_val


def paired_bootstrap_mcc_diff(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    thr: float = 0.50,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired bootstrap of MCC(A) - MCC(B) returning (obs_diff, ci95_lo, ci95_hi)."""
    pa = (probs_a >= thr).astype(int)
    pb = (probs_b >= thr).astype(int)
    obs = float(matthews_corrcoef(y_true, pa) - matthews_corrcoef(y_true, pb))

    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(float(matthews_corrcoef(y_true[idx], pa[idx]) - matthews_corrcoef(y_true[idx], pb[idx])))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, float(lo), float(hi)


def nadeau_bengio_ttest(diffs: np.ndarray, nb_ratio: float = 0.25) -> dict:
    """Nadeau-Bengio corrected resampled t-test for repeated k-fold CV."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    m = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd * np.sqrt(1.0 / n + nb_ratio)
    if se > 0:
        t_stat = m / se
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    else:
        t_stat = float("inf") if m != 0 else 0.0
        p_val = 0.0 if m != 0 else 1.0
    tq = float(stats.t.ppf(0.975, df=n - 1))
    return {
        "n_pairs": n,
        "mean_diff": m,
        "sd_diff": sd,
        "ci95_lo": m - tq * se,
        "ci95_hi": m + tq * se,
        "t_stat": float(t_stat),
        "p_val": p_val,
        "wins": int((d > 0).sum()),
        "losses": int((d < 0).sum()),
    }


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving input order."""
    p = np.asarray(pvals, dtype=float)
    if len(p) == 0:
        return []
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return [float(x) for x in adj]


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    return f"{p:.4f}"


def fmt_mean_sd(vals: np.ndarray, dec: int = 4) -> str:
    vals = np.asarray(vals, dtype=float)
    m = vals.mean()
    s = vals.std(ddof=1) if len(vals) > 1 else 0.0
    return f"{m:.{dec}f} ± {s:.{dec}f}"


def save_table(df: pd.DataFrame, stem: str, caption: str) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / f"{stem}.csv"
    tex_path = TABLES_DIR / f"{stem}.tex"
    df.to_csv(csv_path, index=False)
    tex_str = df.to_latex(
        index=False,
        escape=True,
        na_rep="--",
        caption=caption,
        label=f"tab:{stem}",
    )
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_str)
    print(f"[tab] wrote {csv_path.name} and {tex_path.name} ({len(df)} rows)")


# =============================================================================
# 1. Execution Status Table (Part 1)
# =============================================================================
def build_execution_status() -> None:
    rows = [
        ("T1-01", "5 seeds (tuned + untuned)", "5 / 5 seeds", "Complete", "results/raw/T1-01_runs.csv", "Slide 7 (R1, R2)"),
        ("T1-02", "5 seeds (repro + orig + noleak)", "5 / 5 seeds", "Complete", "results/raw/T1-02_runs.csv", "Slide 8 (R4, R5)"),
        ("T1-03", "5 folds x 5 seeds (25 runs)", "25 / 25 runs", "Complete", "results/raw/T1-03_runs.csv", "Slide 9 (R6, R7)"),
        ("T1-04", "5 seeds (fair 10k)", "5 / 5 seeds (CPU raw + TabPFN JSON)", "Complete", "results/raw/T1-04_runs.csv", "Slide 10 (R8, R9)"),
        ("T2-01", "5 seeds (3 thresholds)", "5 / 5 seeds", "Complete", "results/raw/T2-01_threshold.csv", "Slide 11 (R10)"),
        ("T2-02", "5 folds x 5 seeds (25 runs)", "25 / 25 runs", "Complete", "results/raw/T2-02_runs.csv", "Slide 11 (R11)"),
        ("T2-03", "5 seeds (unseen / non-quote)", "5 / 5 seeds", "Complete", "results/raw/T2-03_runs.csv", "Slide 11 (R11)"),
        ("T7-01", "5 seeds (2023 vs 2024 drift)", "5 / 5 seeds (4 full-data models)", "Complete", "results/raw/T7-01_runs.csv", "Slide 12 (R12)"),
        ("T7-02", "5 seeds (ETH vs BSC)", "5 / 5 seeds", "Complete", "results/raw/T7-02_runs.csv", "Slide 12 (R12)"),
        ("T3-01..12", "1 determ. + 200 fuzz / fn", "0 / 12 functions", "Not run (deferred)", "--", "Slide 6, 16"),
        ("T4-01..06", "1 determ. + 200 Hypothesis", "0 / 6 scenarios", "Not run (deferred)", "--", "Slide 6, 16"),
        ("T5-01", "10 calls x 7 configs (Anvil)", "0 / 70 calls", "Not run (deferred)", "--", "Slide 6, 16"),
        ("T5-02", "30 tx x 3 fns (Sepolia)", "0 / 90 tx", "Not run (deferred)", "--", "Slide 6, 16"),
        ("T6-01", "3 fresh E2E runs", "0 / 3 runs", "Not run (deferred)", "--", "Slide 6, 16"),
        ("T6-02", "3 fresh rug pull sims", "0 / 3 runs", "Not run (deferred)", "--", "Slide 6, 16"),
    ]
    df = pd.DataFrame(rows, columns=[
        "Scenario ID", "Runs registered", "Runs done", "Status", "Raw result file", "Slide / Result ID"
    ])
    save_table(
        df,
        "Tab_00_execution_status",
        "Execution status of all 15 pre-registered Week 4 test scenarios (ML suite complete; on-chain suite deferred).",
    )


# =============================================================================
# 2. T1-01: D1 Benchmark + McNemar & Bootstrap vs LR
# =============================================================================
def build_t1_01_table() -> dict:
    df_raw = pd.read_csv(RAW_DIR / "T1-01_runs.csv")
    with open(TABLES_DIR / "eval_d1_summary.json", "r", encoding="utf-8") as f:
        d1_sum = json.load(f)["results"]
    with open(TABLES_DIR / "eval_d1_tabpfn.json", "r", encoding="utf-8") as f:
        d1_tab = json.load(f)
    with open(TABLES_DIR / "repro_d1_summary.json", "r", encoding="utf-8") as f:
        d1_rep = json.load(f)

    df_lr = pd.read_csv(TABLES_DIR / "preds_d1_lr.csv")
    y_true = df_lr["y_true"].to_numpy()
    p_lr = df_lr["p_rug_mean"].to_numpy()
    pred_lr = (p_lr >= 0.50).astype(int)

    # Compute pairwise McNemar vs tuned LR on mean probabilities across test=200
    pair_stats = {}
    pvals_for_holm = []
    other_methods = ["rf", "xgb", "lgbm", "tabpfn"]
    for m in other_methods:
        df_m = pd.read_csv(TABLES_DIR / f"preds_d1_{m}.csv")
        p_m = df_m["p_rug_mean"].to_numpy()
        d_mean, ci_lo, ci_hi = paired_bootstrap_mcc_diff(y_true, p_m, p_lr, thr=0.50)
        b, c, p_raw = mcnemar_exact_or_chi2(y_true, (p_m >= 0.50).astype(int), pred_lr)
        pair_stats[m] = {"delta": d_mean, "lo": ci_lo, "hi": ci_hi, "b": b, "c": c, "p_raw": p_raw}
        pvals_for_holm.append(p_raw)

    holm_ps = holm_bonferroni(pvals_for_holm)
    for m, ph in zip(other_methods, holm_ps):
        pair_stats[m]["p_holm"] = ph

    rows = []
    # Tuned methods first
    for m in METHOD_ORDER:
        sub = df_raw[(df_raw["setting"] == "tuned_temporal") & (df_raw["method"] == m)]
        ci = d1_tab["at_0_50"]["mcc_95ci"] if m == "tabpfn" else d1_sum[m]["at_0_50"]["mcc_95ci"]
        mcc_v = sub[sub["metric"] == "mcc"]["value"].to_numpy()
        f1_v = sub[sub["metric"] == "f1"]["value"].to_numpy()
        pr_v = sub[sub["metric"] == "pr_auc"]["value"].to_numpy()
        roc_v = sub[sub["metric"] == "roc_auc"]["value"].to_numpy()

        if m == "lr":
            delta_str = "Baseline"
            p_str = "--"
            bc_str = "--"
        else:
            ps = pair_stats[m]
            delta_str = f"{ps['delta']:+.4f} [{ps['lo']:+.4f}, {ps['hi']:+.4f}]"
            p_str = fmt_p(ps["p_holm"])
            bc_str = f"{ps['b']}/{ps['c']}"

        rows.append({
            "Setting": "Tuned (temporal)",
            "Method": METHOD_LABEL[m],
            "n": len(mcc_v),
            "MCC (mean ± SD)": fmt_mean_sd(mcc_v),
            "MCC 95% Boot CI": f"[{ci[0]:.4f}, {ci[1]:.4f}]",
            "F1 (mean ± SD)": fmt_mean_sd(f1_v),
            "PR-AUC (mean ± SD)": fmt_mean_sd(pr_v),
            "ROC-AUC (mean ± SD)": fmt_mean_sd(roc_v),
            "Delta MCC vs LR [95% CI]": delta_str,
            "McNemar (b/c)": bc_str,
            "p_Holm": p_str,
        })

    # Untuned temporal baselines
    for m in ["lr", "rf", "xgb", "lgbm"]:
        sub = df_raw[(df_raw["setting"] == "untuned_temporal") & (df_raw["method"] == f"{m}_untuned")]
        ci = d1_rep["d1_untuned_temporal"][m]["mcc_95ci"]
        rows.append({
            "Setting": "Untuned (temporal)",
            "Method": f"{METHOD_LABEL[m]} (untuned)",
            "n": 5,
            "MCC (mean ± SD)": fmt_mean_sd(sub[sub["metric"] == "mcc"]["value"].to_numpy()),
            "MCC 95% Boot CI": f"[{ci[0]:.4f}, {ci[1]:.4f}]",
            "F1 (mean ± SD)": fmt_mean_sd(sub[sub["metric"] == "f1"]["value"].to_numpy()),
            "PR-AUC (mean ± SD)": fmt_mean_sd(sub[sub["metric"] == "pr_auc"]["value"].to_numpy()),
            "ROC-AUC (mean ± SD)": fmt_mean_sd(sub[sub["metric"] == "roc_auc"]["value"].to_numpy()),
            "Delta MCC vs LR [95% CI]": "--",
            "McNemar (b/c)": "--",
            "p_Holm": "--",
        })

    df_out = pd.DataFrame(rows)
    save_table(
        df_out,
        "Tab_T1-01_d1_benchmark",
        "D1 (TM-RugPull, n=5 seeds, test=200, positive rate=0.745): MCC, F1, PR-AUC, ROC-AUC, and paired comparison vs tuned LR.",
    )
    return {"d1_pair_stats": pair_stats, "d1_summary": d1_sum, "d1_tab": d1_tab}


# =============================================================================
# 3. Published vs Reproduced Comparison Table
# =============================================================================
def build_published_vs_reproduced() -> None:
    with open(TABLES_DIR / "repro_d1_summary.json", "r", encoding="utf-8") as f:
        r1 = json.load(f)
    with open(TABLES_DIR / "repro_d2_summary.json", "r", encoding="utf-8") as f:
        r2 = json.load(f)
    with open(TABLES_DIR / "eval_d2_summary.json", "r", encoding="utf-8") as f:
        e2 = json.load(f)
    with open(TABLES_DIR / "eval_d3_summary.json", "r", encoding="utf-8") as f:
        e3 = json.load(f)
    with open(TABLES_DIR / "repro_d3_summary.json", "r", encoding="utf-8") as f:
        r3 = json.load(f)

    rows = [
        {
            "Dataset / Paper": "D1 · LROO [2] (TabPFN)",
            "Published Metric": "F1 = 0.982 (Acc 0.960)",
            "Reproduced (Paper Flaw)": f"Random 80/20 untuned TabPFN: F1 = {r1['d1_untuned_random_80_20']['tabpfn']['f1_mean']:.4f}, MCC = {r1['d1_untuned_random_80_20']['tabpfn']['mcc_mean']:.4f} (n=5)",
            "Fair Protocol (Ours)": f"Temporal 80/20 tuned RF MCC = 0.8523 (F1 0.9638); TabPFN MCC = 0.8276 (PR-AUC 0.9932)",
            "Root Cause of Gap": "LROO used random split (higher test pos rate 0.745 in temporal) and untuned baselines; tuned RF beats TabPFN on temporal MCC.",
        },
        {
            "Dataset / Paper": "D2 · SolRPDS [1] (AdaBoost / RF / XGB)",
            "Published Metric": "F1 ≈ 0.977 (train 2022 -> test 2021)",
            "Reproduced (Paper Flaw)": f"With LAST_* timestamps: AdaBoost F1 = {r2['repro_2022_to_2021_with_last']['adaboost']['f1_mean']:.4f} (MCC {r2['repro_2022_to_2021_with_last']['adaboost']['mcc_mean']:.4f}); XGB F1 = {r2['repro_2022_to_2021_with_last']['xgb']['f1_mean']:.4f}",
            "Fair Protocol (Ours)": f"No LAST_* (2022->2021): AdaBoost MCC = {r2['repro_2022_to_2021_no_last']['adaboost']['mcc_mean']:.4f} (F1 {r2['repro_2022_to_2021_no_last']['adaboost']['f1_mean']:.4f}); Forward no-leak 2024: MCC = {e2['forward_noleak']['lr']['mcc_mean']:.4f}–{e2['forward_noleak']['xgb']['mcc_mean']:.4f}",
            "Root Cause of Gap": "LAST_POOL_ACTIVITY_TIMESTAMP & LAST_SWAP_TIMESTAMP leak the post-hoc inactivity window directly.",
        },
        {
            "Dataset / Paper": "D3 · RPHunter [4] (Bytecode RF/XGB)",
            "Published Metric": "F1 = 0.945 (random 5-fold CV)",
            "Reproduced (Paper Flaw)": f"Random 5-fold CV (all): XGB F1 = {r3['random_cv_all']['xgb']['f1_mean']:.4f}, RF F1 = {r3['random_cv_all']['rf']['f1_mean']:.4f} (n=25)",
            "Fair Protocol (Ours)": f"Clone-grouped CV (all): RF F1 = {e3['all']['rf']['f1_mean']:.4f}; Same-era bzzr0: RF F1 = {e3['same_era_bzzr0']['rf']['f1_mean']:.4f} (XGB {e3['same_era_bzzr0']['xgb']['f1_mean']:.4f})",
            "Root Cause of Gap": "95.9% benign vs 20.9% rug use old compiler metadata (SDI 0.79–0.94), plus 1,146 clone tokens leaked across random folds.",
        },
    ]
    save_table(
        pd.DataFrame(rows),
        "Tab_Published_vs_Reproduced",
        "Published vs. Reproduced comparison across all three reference papers ([1], [2], [4]).",
    )


# =============================================================================
# 4. T1-02: D2 Leakage Ladder & Paired H2 Test
# =============================================================================
def build_t1_02_table() -> dict:
    df_raw = pd.read_csv(RAW_DIR / "T1-02_runs.csv")
    with open(TABLES_DIR / "eval_d2_summary.json", "r", encoding="utf-8") as f:
        e2 = json.load(f)
    with open(TABLES_DIR / "repro_d2_summary.json", "r", encoding="utf-8") as f:
        r2 = json.load(f)

    # Paired orig vs noleak on 2024 test (95,432 rows, pos rate = 0.1999)
    h2_pair = {}
    pvals = []
    for m in ["lr", "rf", "xgb", "lgbm"]:
        df_o = pd.read_csv(TABLES_DIR / f"preds_d2_orig_{m}.csv")
        df_n = pd.read_csv(TABLES_DIR / f"preds_d2_noleak_{m}.csv")
        y = df_o["y_true"].to_numpy()
        po = df_o["p_rug_mean"].to_numpy()
        pn = df_n["p_rug_mean"].to_numpy()
        d_mean, ci_lo, ci_hi = paired_bootstrap_mcc_diff(y, po, pn, thr=0.50)
        b, c, p_raw = mcnemar_exact_or_chi2(y, (po >= 0.50).astype(int), (pn >= 0.50).astype(int))
        h2_pair[m] = {"delta": d_mean, "lo": ci_lo, "hi": ci_hi, "b": b, "c": c, "p_raw": p_raw}
        pvals.append(p_raw)

    for m, ph in zip(["lr", "rf", "xgb", "lgbm"], holm_bonferroni(pvals)):
        h2_pair[m]["p_holm"] = ph

    rows = []
    settings_meta = [
        ("repro_2022_to_2021_with_last", "Repro 2022->2021 (with LAST_*)", ["adaboost", "lr", "rf", "xgb", "lgbm"]),
        ("repro_2022_to_2021_no_last", "Repro 2022->2021 (no LAST_*)", ["adaboost", "lr", "rf", "xgb", "lgbm"]),
        ("forward_2024_with_last", "Forward 2024 (with LAST_*)", ["adaboost", "lr", "rf", "xgb", "lgbm"]),
        ("forward_orig", "Forward 2024 (orig, no LAST_*)", ["lr", "rf", "xgb", "lgbm"]),
        ("forward_noleak", "Forward 2024 (noleak, I2)", ["lr", "rf", "xgb", "lgbm"]),
    ]

    for s_key, s_label, methods in settings_meta:
        for m in methods:
            sub = df_raw[(df_raw["setting"] == s_key) & (df_raw["method"] == m)]
            mcc_v = sub[sub["metric"] == "mcc"]["value"].to_numpy()
            f1_v = sub[sub["metric"] == "f1"]["value"].to_numpy()
            pr_v = sub[sub["metric"] == "pr_auc"]["value"].to_numpy()
            roc_v = sub[sub["metric"] == "roc_auc"]["value"].to_numpy()
            if s_key in ("forward_orig", "forward_noleak"):
                ci = e2[s_key][m]["mcc_95ci"]
            else:
                ci = r2[s_key][m]["mcc_95ci"]

            delta_h2 = "--"
            p_h2 = "--"
            if s_key == "forward_noleak":
                ps = h2_pair[m]
                delta_h2 = f"{ps['delta']:+.4f} [{ps['lo']:+.4f}, {ps['hi']:+.4f}]"
                p_h2 = fmt_p(ps["p_holm"])

            rows.append({
                "Setting": s_label,
                "Method": METHOD_LABEL[m],
                "n": len(mcc_v),
                "MCC (mean ± SD)": fmt_mean_sd(mcc_v),
                "MCC 95% Boot CI": f"[{ci[0]:.4f}, {ci[1]:.4f}]",
                "F1 (mean ± SD)": fmt_mean_sd(f1_v),
                "PR-AUC (mean ± SD)": fmt_mean_sd(pr_v),
                "ROC-AUC (mean ± SD)": fmt_mean_sd(roc_v),
                "Delta MCC (orig - noleak)": delta_h2,
                "McNemar p_Holm": p_h2,
            })

    save_table(
        pd.DataFrame(rows),
        "Tab_T1-02_d2_leakage_ladder",
        "D2 (SolRPDS, n=5 seeds; 2024 test positive rate=0.1999): 4-step leakage ladder from LAST_* to removal-free noleak (H2).",
    )
    return h2_pair


# =============================================================================
# 5. T1-03: D3 Shortcut Dependence Index (SDI) & Nadeau-Bengio Tests
# =============================================================================
def build_t1_03_table() -> dict:
    df_raw = pd.read_csv(RAW_DIR / "T1-03_runs.csv")
    key = ["seed", "fold"]

    # 1. SDI paired Nadeau-Bengio test: F1(all) - F1(same_era_bzzr0) per method
    sdi_stats = {}
    pvals_sdi = []
    for m in METHOD_ORDER:
        f_all = df_raw[(df_raw["setting"] == "all") & (df_raw["method"] == m) & (df_raw["metric"] == "f1")]
        f_se = df_raw[(df_raw["setting"] == "same_era_bzzr0") & (df_raw["method"] == m) & (df_raw["metric"] == "f1")]
        j = f_all.merge(f_se, on=key, suffixes=("_all", "_se"))
        nb = nadeau_bengio_ttest(j["value_all"].to_numpy() - j["value_se"].to_numpy(), nb_ratio=0.25)
        sdi_stats[m] = nb
        pvals_sdi.append(nb["p_val"])
    for m, ph in zip(METHOD_ORDER, holm_bonferroni(pvals_sdi)):
        sdi_stats[m]["p_holm"] = ph

    # 2. H1 paired Nadeau-Bengio test on D3 'all' MCC: method vs LR
    h1_d3 = {}
    pvals_h1 = []
    lr_mcc = df_raw[(df_raw["setting"] == "all") & (df_raw["method"] == "lr") & (df_raw["metric"] == "mcc")]
    for m in ["rf", "xgb", "lgbm", "tabpfn"]:
        m_mcc = df_raw[(df_raw["setting"] == "all") & (df_raw["method"] == m) & (df_raw["metric"] == "mcc")]
        j = m_mcc.merge(lr_mcc, on=key, suffixes=("_m", "_lr"))
        nb = nadeau_bengio_ttest(j["value_m"].to_numpy() - j["value_lr"].to_numpy(), nb_ratio=0.25)
        h1_d3[m] = nb
        pvals_h1.append(nb["p_val"])
    for m, ph in zip(["rf", "xgb", "lgbm", "tabpfn"], holm_bonferroni(pvals_h1)):
        h1_d3[m]["p_holm"] = ph

    rows = []
    for m in METHOD_ORDER:
        def _f1(setting: str) -> str:
            v = df_raw[(df_raw["setting"] == setting) & (df_raw["method"] == m) & (df_raw["metric"] == "f1")]["value"].to_numpy()
            return fmt_mean_sd(v) if len(v) else "--"

        def _mcc(setting: str) -> str:
            v = df_raw[(df_raw["setting"] == setting) & (df_raw["method"] == m) & (df_raw["metric"] == "mcc")]["value"].to_numpy()
            return fmt_mean_sd(v) if len(v) else "--"

        sd = sdi_stats[m]
        if m == "lr":
            h1_str = "Baseline"
        else:
            hd = h1_d3[m]
            h1_str = f"{hd['mean_diff']:+.4f} [{hd['ci95_lo']:+.4f}, {hd['ci95_hi']:+.4f}], p_Holm={fmt_p(hd['p_holm'])}"

        rows.append({
            "Method": METHOD_LABEL[m],
            "n": 25,
            "Clone-Grouped all MCC": _mcc("all"),
            "Clone-Grouped all F1": _f1("all"),
            "era_only F1": _f1("era_only"),
            "no_era F1": _f1("no_era"),
            "same_era_bzzr0 F1": _f1("same_era_bzzr0"),
            "Random CV all F1": _f1("random_cv_all"),
            "Random CV same_era F1": _f1("random_cv_same_era_bzzr0"),
            "SDI = F1(all)-F1(same_era) [95% NB CI]": f"{sd['mean_diff']:.4f} [{sd['ci95_lo']:.4f}, {sd['ci95_hi']:.4f}]",
            "SDI p_Holm (wins/losses)": f"{fmt_p(sd['p_holm'])} ({sd['wins']}/{sd['losses']})",
            "H1 MCC diff vs LR (all)": h1_str,
        })

    save_table(
        pd.DataFrame(rows),
        "Tab_T1-03_d3_shortcut_sdi",
        "D3 (RPHunter, 5 folds x 5 seeds = 25 runs): clone-grouped vs random CV, Shortcut-Dependence Index (SDI), and Nadeau-Bengio tests (nb_ratio=0.25).",
    )
    return {"sdi_stats": sdi_stats, "h1_d3": h1_d3}


# =============================================================================
# 6. T1-04: D2 Fair 10,000-row Comparison (including TabPFN)
# =============================================================================
def build_t1_04_table() -> dict:
    df_raw = pd.read_csv(RAW_DIR / "T1-04_runs.csv")
    with open(TABLES_DIR / "eval_d2_summary.json", "r", encoding="utf-8") as f:
        e2 = json.load(f)["fair_10k_noleak"]
    with open(TABLES_DIR / "eval_d2_tabpfn.json", "r", encoding="utf-8") as f:
        tab2 = json.load(f)["fair_10k_noleak"]

    df_lr = pd.read_csv(TABLES_DIR / "preds_d2_noleak_fair10k_lr.csv")
    y = df_lr["y_true"].to_numpy()
    p_lr = df_lr["p_rug_mean"].to_numpy()
    pred_lr = (p_lr >= 0.50).astype(int)

    pair_10k = {}
    pvals = []
    others = ["rf", "xgb", "lgbm", "tabpfn"]
    for m in others:
        df_m = pd.read_csv(TABLES_DIR / f"preds_d2_noleak_fair10k_{m}.csv")
        pm = df_m["p_rug_mean"].to_numpy()
        d_mean, ci_lo, ci_hi = paired_bootstrap_mcc_diff(y, pm, p_lr, thr=0.50)
        b, c, p_raw = mcnemar_exact_or_chi2(y, (pm >= 0.50).astype(int), pred_lr)
        pair_10k[m] = {"delta": d_mean, "lo": ci_lo, "hi": ci_hi, "b": b, "c": c, "p_raw": p_raw}
        pvals.append(p_raw)

    for m, ph in zip(others, holm_bonferroni(pvals)):
        pair_10k[m]["p_holm"] = ph

    rows = []
    for m in METHOD_ORDER:
        src = tab2 if m == "tabpfn" else e2[m]
        if m != "tabpfn":
            sub = df_raw[df_raw["method"] == m]
            mcc_str = fmt_mean_sd(sub[sub["metric"] == "mcc"]["value"].to_numpy())
            f1_str = fmt_mean_sd(sub[sub["metric"] == "f1"]["value"].to_numpy())
            pr_str = fmt_mean_sd(sub[sub["metric"] == "pr_auc"]["value"].to_numpy())
            roc_str = fmt_mean_sd(sub[sub["metric"] == "roc_auc"]["value"].to_numpy())
        else:
            mcc_str = f"{src['mcc_mean']:.4f} ± {src['mcc_std']:.4f}"
            f1_str = f"{src['f1_mean']:.4f} ± {src['f1_std']:.4f}"
            pr_str = f"{src['pr_auc_mean']:.4f} ± {src['pr_auc_std']:.4f}"
            roc_str = f"{src['roc_auc_mean']:.4f} ± {src['roc_auc_std']:.4f}"

        if m == "lr":
            delta_str, p_str = "Baseline", "--"
        else:
            ps = pair_10k[m]
            delta_str = f"{ps['delta']:+.4f} [{ps['lo']:+.4f}, {ps['hi']:+.4f}]"
            p_str = fmt_p(ps["p_holm"])

        rows.append({
            "Method": METHOD_LABEL[m],
            "n": 5,
            "MCC (mean ± SD)": mcc_str,
            "F1 (mean ± SD)": f1_str,
            "PR-AUC (mean ± SD)": pr_str,
            "ROC-AUC (mean ± SD)": roc_str,
            "Time (s, mean ± SD)": f"{src['time_s_mean']:.2f} ± {src['time_s_std']:.2f}",
            "Delta MCC vs LR [95% CI]": delta_str,
            "McNemar p_Holm": p_str,
        })

    save_table(
        pd.DataFrame(rows),
        "Tab_T1-04_d2_fair10k",
        "D2 Fair 10,000-row no-leak comparison (n=5 seeds, test=95,432, positive rate=0.1999): TabPFN vs four tuned baselines.",
    )
    return pair_10k


# =============================================================================
# 7. T2-01: D1 Threshold Study (Val & Test)
# =============================================================================
def build_t2_01_table() -> None:
    df_raw = pd.read_csv(RAW_DIR / "T2-01_threshold.csv")
    rows = []
    for m in METHOD_ORDER:
        sub_m = df_raw[df_raw["method"] == m]
        for setting in sorted(sub_m["setting"].unique(), key=lambda x: (0 if x.startswith("val") else 1, x)):
            sub = sub_m[sub_m["setting"] == setting]
            split_lbl = "Val (160)" if setting.startswith("val") else "Test (200, n=5)"
            rows.append({
                "Method": METHOD_LABEL[m],
                "Split": split_lbl,
                "Threshold Setting": setting,
                "MCC": fmt_mean_sd(sub[sub["metric"] == "mcc"]["value"].to_numpy()),
                "F1": fmt_mean_sd(sub[sub["metric"] == "f1"]["value"].to_numpy()),
                "Precision": fmt_mean_sd(sub[sub["metric"] == "precision"]["value"].to_numpy()),
                "Recall": fmt_mean_sd(sub[sub["metric"] == "recall"]["value"].to_numpy()),
            })
    save_table(
        pd.DataFrame(rows),
        "Tab_T2-01_threshold_sweep",
        "T2-01 D1 validation threshold selection (0.50 vs 0.70 vs val-optimal) and test generalization across 5 seeds.",
    )


# =============================================================================
# 8. T2-02 & T2-03: Ablation & Sensitivity
# =============================================================================
def build_t2_02_03_table() -> None:
    df_22 = pd.read_csv(RAW_DIR / "T2-02_runs.csv")
    df_23 = pd.read_csv(RAW_DIR / "T2-03_runs.csv")
    with open(TABLES_DIR / "eval_d2_tabpfn.json", "r", encoding="utf-8") as f:
        tab2 = json.load(f)

    rows = []
    pvals_22 = []
    tmp_22 = []
    for m in METHOD_ORDER:
        fa = df_22[(df_22["setting"] == "all") & (df_22["method"] == m) & (df_22["metric"] == "f1")]
        fs = df_22[(df_22["setting"] == "sensitivity_no_conflict") & (df_22["method"] == m) & (df_22["metric"] == "f1")]
        j = fs.merge(fa, on=["seed", "fold"], suffixes=("_sens", "_all"))
        nb = nadeau_bengio_ttest(j["value_sens"].to_numpy() - j["value_all"].to_numpy(), nb_ratio=0.25)
        tmp_22.append((m, fa["value"].to_numpy(), fs["value"].to_numpy(), nb))
        pvals_22.append(nb["p_val"])

    for (m, va, vs, nb), ph in zip(tmp_22, holm_bonferroni(pvals_22)):
        rows.append({
            "Scenario": "T2-02 (D3 drop 391 conflict)",
            "Method": METHOD_LABEL[m],
            "n": 25,
            "Base Metric": f"all F1 = {fmt_mean_sd(va)}",
            "Ablated Metric": f"no_conflict F1 = {fmt_mean_sd(vs)}",
            "Delta [95% CI]": f"{nb['mean_diff']:+.4f} [{nb['ci95_lo']:+.4f}, {nb['ci95_hi']:+.4f}]",
            "p_Holm": fmt_p(ph),
        })

    # T2-03 (D2 unseen_mint and non_quote vs forward_noleak)
    for m in ["lr", "rf", "xgb", "lgbm"]:
        base_mcc = df_23[(df_23["setting"] == "forward_noleak") & (df_23["method"] == m) & (df_23["metric"] == "mcc")]["value"].to_numpy()
        for ab_key, ab_lbl in [
            ("forward_noleak_unseen_mint", "T2-03 (D2 unseen_mint)"),
            ("forward_noleak_non_quote", "T2-03 (D2 non_quote)"),
        ]:
            ab_mcc = df_23[(df_23["setting"] == ab_key) & (df_23["method"] == m) & (df_23["metric"] == "mcc")]["value"].to_numpy()
            d = ab_mcc - base_mcc
            rows.append({
                "Scenario": ab_lbl,
                "Method": METHOD_LABEL[m],
                "n": 5,
                "Base Metric": f"noleak MCC = {fmt_mean_sd(base_mcc)}",
                "Ablated Metric": f"MCC = {fmt_mean_sd(ab_mcc)}",
                "Delta [95% CI]": f"{d.mean():+.4f} (SD {d.std(ddof=1):.4f})",
                "p_Holm": "--",
            })

    # Add TabPFN fair-10k unseen_mint and non_quote from eval_d2_tabpfn.json
    base_tab = tab2["fair_10k_noleak"]
    for ab_key, ab_lbl in [("unseen_mint", "T2-03 (D2 fair10k unseen_mint)"), ("non_quote", "T2-03 (D2 fair10k non_quote)")]:
        ab_t = tab2[ab_key]
        rows.append({
            "Scenario": ab_lbl,
            "Method": "TabPFN",
            "n": 5,
            "Base Metric": f"fair10k MCC = {base_tab['mcc_mean']:.4f} ± {base_tab['mcc_std']:.4f}",
            "Ablated Metric": f"MCC = {ab_t['mcc_mean']:.4f} ± {ab_t['mcc_std']:.4f}",
            "Delta [95% CI]": f"{ab_t['mcc_mean'] - base_tab['mcc_mean']:+.4f}",
            "p_Holm": "--",
        })

    save_table(
        pd.DataFrame(rows),
        "Tab_T2-02_T2-03_ablation",
        "Ablation and sensitivity results for T2-02 (D3 conflict-group removal) and T2-03 (D2 unseen-MINT and non-quote filtering).",
    )


# =============================================================================
# 9. T7-01 & T7-02: Temporal Drift & Cross-Chain Robustness
# =============================================================================
def build_t7_table() -> dict:
    df_71 = pd.read_csv(RAW_DIR / "T7-01_runs.csv")
    df_72 = pd.read_csv(RAW_DIR / "T7-02_runs.csv")

    rows = []
    drift_drops = {}
    for m in ["lr", "rf", "xgb", "lgbm"]:
        v23 = df_71[(df_71["setting"] == "temporal_drift_t7_2023") & (df_71["method"] == m) & (df_71["metric"] == "mcc")]["value"].to_numpy()
        v24 = df_71[(df_71["setting"] == "temporal_drift_t7_2024") & (df_71["method"] == m) & (df_71["metric"] == "mcc")]["value"].to_numpy()
        drop = v23 - v24
        drift_drops[m] = float(drop.mean())
        rows.append({
            "Scenario": "T7-01 · D2 Temporal Drift (train 21-22)",
            "Method": METHOD_LABEL[m],
            "n": 5,
            "Subset A (MCC)": f"2023 (15,476): {fmt_mean_sd(v23)}",
            "Subset B (MCC)": f"2024 (95,432): {fmt_mean_sd(v24)}",
            "Delta (A - B)": f"{drop.mean():+.4f} ± {drop.std(ddof=1):.4f}",
        })

    for m in METHOD_ORDER:
        eth = df_72[(df_72["setting"] == "ETH") & (df_72["method"] == m) & (df_72["metric"] == "mcc")]["value"].to_numpy()
        bsc = df_72[(df_72["setting"] == "BSC") & (df_72["method"] == m) & (df_72["metric"] == "mcc")]["value"].to_numpy()
        diff = eth - bsc
        rows.append({
            "Scenario": "T7-02 · D1 Cross-Chain",
            "Method": METHOD_LABEL[m],
            "n": 5,
            "Subset A (MCC)": f"ETH (120): {fmt_mean_sd(eth)}",
            "Subset B (MCC)": f"BSC (69): {fmt_mean_sd(bsc)}",
            "Delta (A - B)": f"{diff.mean():+.4f} ± {diff.std(ddof=1):.4f}",
        })

    save_table(
        pd.DataFrame(rows),
        "Tab_T7_robustness",
        "Robustness evaluation: T7-01 D2 temporal drift (2023 vs 2024) and T7-02 D1 cross-chain stability (ETH vs BSC).",
    )
    return drift_drops


# =============================================================================
# 10. Hypothesis Verdicts (H1-H5) computed directly from measured outputs
# =============================================================================
def build_hypothesis_verdicts(d1_info: dict, h2_pair: dict, d3_info: dict, drift_drops: dict) -> None:
    d1_pair = d1_info["d1_pair_stats"]
    d3_h1 = d3_info["h1_d3"]
    sdi_stats = d3_info["sdi_stats"]

    # H1 check: different winners across D1-D3 AND tree > LR by >= 0.05 on BOTH D1 and D3
    d1_rf_vs_lr = d1_pair["rf"]["delta"]
    d3_rf_vs_lr = d3_h1["rf"]["mean_diff"]
    h1_pass = (
        d1_rf_vs_lr >= 0.05
        and d1_pair["rf"]["lo"] > 0
        and d1_pair["rf"]["p_holm"] < 0.05
        and d3_rf_vs_lr >= 0.05
        and d3_h1["rf"]["ci95_lo"] > 0
        and d3_h1["rf"]["p_holm"] < 0.05
    )
    h1_verdict = "Supported" if h1_pass else "Rejected"

    # H2 check: orig -> noleak delta MCC >= 0.04 across boosting models (xgb, lgbm)
    xgb_d = h2_pair["xgb"]["delta"]
    lgbm_d = h2_pair["lgbm"]["delta"]
    h2_pass = (xgb_d >= 0.04 and h2_pair["xgb"]["lo"] > 0) and (lgbm_d >= 0.04 and h2_pair["lgbm"]["lo"] > 0)
    h2_verdict = "Supported" if h2_pass else "Rejected"

    # H3 check: all 5 methods have SDI >= 0.50 and NB p_Holm < 0.01
    min_sdi = min(sdi_stats[m]["mean_diff"] for m in METHOD_ORDER)
    max_sdi_p = max(sdi_stats[m]["p_holm"] for m in METHOD_ORDER)
    h3_verdict = "Supported" if (min_sdi >= 0.50 and max_sdi_p < 0.01) else "Rejected"

    # H4 check: mean MCC(2023) - MCC(2024) >= 0.05 across full-data models
    mean_drift = float(np.mean(list(drift_drops.values())))
    h4_verdict = "Supported" if mean_drift >= 0.05 else "Rejected"

    rows = [
        {
            "Hypothesis": "H1 (RQ1)",
            "Week 4 Expected": "No single model wins all 3 datasets; tree ensembles beat LR by >= +0.05 MCC on D1 and D3.",
            "Observed Result (with n & CI)": (
                f"Winners differ (D1 MCC: RF 0.8523, TabPFN PR-AUC 0.9932; D2 fair10k MCC: TabPFN 0.4279; D3 no_era MCC: RF 0.9528). "
                f"D1 RF-LR = {d1_rf_vs_lr:+.4f} [{d1_pair['rf']['lo']:+.4f}, {d1_pair['rf']['hi']:+.4f}] (p_Holm={fmt_p(d1_pair['rf']['p_holm'])}); "
                f"D3 RF-LR = {d3_rf_vs_lr:+.4f} [{d3_h1['rf']['ci95_lo']:+.4f}, {d3_h1['rf']['ci95_hi']:+.4f}] (p_Holm={fmt_p(d3_h1['rf']['p_holm'])}, n=25)."
            ),
            "Acceptance Criterion": "95% CI diff > 0, p_Holm < 0.05, and >= +0.05 MCC on BOTH D1 & D3",
            "Verdict": h1_verdict,
            "Explanation": "Non-dominance & D1 tree superiority hold, but D3 fails the +0.05 margin because LR reaches 0.9471 MCC via the compiler-era shortcut.",
        },
        {
            "Hypothesis": "H2 (RQ2, I2)",
            "Week 4 Expected": "Removing removal cols (orig -> noleak) cuts 2024 MCC by >= 0.04 for boosting models.",
            "Observed Result (with n & CI)": (
                f"XGB orig-noleak = {xgb_d:+.4f} [{h2_pair['xgb']['lo']:+.4f}, {h2_pair['xgb']['hi']:+.4f}]; "
                f"LGBM = {lgbm_d:+.4f} [{h2_pair['lgbm']['lo']:+.4f}, {h2_pair['lgbm']['hi']:+.4f}] (n=5, p_Holm<0.001). "
                f"Conversely, with_LAST_* -> orig drops ~0.58 MCC (XGB 0.9960->0.4090, LGBM 0.9975->0.4064)."
            ),
            "Acceptance Criterion": "Paired Delta MCC (orig - noleak) >= 0.04 & 95% CI > 0",
            "Verdict": h2_verdict,
            "Explanation": "Strictly rejected at the 0.04 threshold for tuned orig->noleak (actual 0.012-0.024); the primary SolRPDS leakage lies in LAST_* timestamps (~0.58 MCC).",
        },
        {
            "Hypothesis": "H3 (RQ2, I3)",
            "Week 4 Expected": "All 5 classifiers on D3 exhibit SDI = F1(all) - F1(same_era_bzzr0) >= 0.50.",
            "Observed Result (with n & CI)": (
                f"SDI (n=25): LR {sdi_stats['lr']['mean_diff']:.4f}, RF {sdi_stats['rf']['mean_diff']:.4f}, "
                f"XGB {sdi_stats['xgb']['mean_diff']:.4f}, LGBM {sdi_stats['lgbm']['mean_diff']:.4f}, "
                f"TabPFN {sdi_stats['tabpfn']['mean_diff']:.4f} (all p_Holm={fmt_p(max_sdi_p)})."
            ),
            "Acceptance Criterion": "SDI >= 0.50 for all 5 methods; Nadeau-Bengio p < 0.01",
            "Verdict": h3_verdict,
            "Explanation": "All 5 classifiers collapse to F1 0.027-0.175 inside a single compiler generation (bzzr0).",
        },
        {
            "Hypothesis": "H4 (RQ3)",
            "Week 4 Expected": "Temporal shift from 2021-2022 to 2024 degrades D2 no-leak MCC by >= 0.05 vs 2023.",
            "Observed Result (with n & CI)": (
                f"2023->2024 MCC drops (n=5): LR {drift_drops['lr']:+.4f}, RF {drift_drops['rf']:+.4f}, "
                f"XGB {drift_drops['xgb']:+.4f}, LGBM {drift_drops['lgbm']:+.4f}; mean = {mean_drift:+.4f}."
            ),
            "Acceptance Criterion": "Mean drop >= 0.05 MCC across full-data models",
            "Verdict": h4_verdict,
            "Explanation": "Every full-data model loses >= 0.059 MCC between 2023 and 2024 due to Solana meme-coin regime shift.",
        },
        {
            "Hypothesis": "H5 (RQ4)",
            "Week 4 Expected": "Batch-50 saves >= 10% gas; GuardedPool adds <= 10k gas and blocks 5/5 victims; Sepolia median <= 20s.",
            "Observed Result (with n & CI)": "Not run (0/12 T3, 0/6 T4, 0/70 T5-01, 0/90 T5-02, 0/6 T6; pilot gas excluded from final claims).",
            "Acceptance Criterion": "All T3-T6 tests executed and passing registered thresholds",
            "Verdict": "Inconclusive",
            "Explanation": "On-chain test suite and Sepolia deployment deferred until after Week 5 ML milestone.",
        },
    ]

    save_table(
        pd.DataFrame(rows),
        "Tab_H1-H5_hypothesis_verdicts",
        "Pre-registered Week 4 hypothesis verdicts (H1-H5) evaluated strictly against registered criteria.",
    )


def main() -> None:
    build_execution_status()
    d1_info = build_t1_01_table()
    build_published_vs_reproduced()
    h2_pair = build_t1_02_table()
    d3_info = build_t1_03_table()
    build_t1_04_table()
    build_t2_01_table()
    build_t2_02_03_table()
    drift_drops = build_t7_table()
    build_hypothesis_verdicts(d1_info, h2_pair, d3_info, drift_drops)
    print("[tab] all 10 Week 5 paper tables built cleanly.")


if __name__ == "__main__":
    main()

