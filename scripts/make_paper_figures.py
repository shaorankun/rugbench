"""Generate all 6 paper-ready figures (vector PDF + 300 DPI PNG) from raw/processed results.

Strict compliance with Week 5 Part 4e:
  * Okabe-Ito colour-blind-safe palette with fixed per-method colour/marker/line.
  * Every error bar states SD or 95% CI and n in the figure note/caption.
  * No titles inside the plot area; axis labels include units where applicable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from paper_style import GREY, METHOD_STYLE, save, setup  # noqa: E402

RAW_DIR = ROOT / "results" / "raw"
TABLES_DIR = ROOT / "results" / "tables"
PROC_DIR = ROOT / "results" / "processed"

METHODS = ["lr", "rf", "xgb", "lgbm", "tabpfn"]


def _ci95_t(vals: np.ndarray) -> tuple[float, float]:
    vals = np.asarray(vals, dtype=float)
    m = float(vals.mean())
    if len(vals) < 2:
        return m, 0.0
    h = float(stats.t.ppf(0.975, len(vals) - 1) * vals.std(ddof=1) / np.sqrt(len(vals)))
    return m, h


def fig_t1_01_d1_mcc() -> None:
    df = pd.read_csv(RAW_DIR / "T1-01_runs.csv")
    df_tuned = df[(df["setting"] == "tuned_temporal") & (df["metric"] == "mcc")]
    df_unt = df[(df["setting"] == "untuned_temporal") & (df["metric"] == "mcc")]

    fig, ax = setup("lncs", height_ratio=0.58)
    rng = np.random.default_rng(7)

    for i, m in enumerate(METHODS):
        lbl, col, mk, _ = METHOD_STYLE[m]
        v = df_tuned.loc[df_tuned["method"] == m, "value"].to_numpy()
        ax.scatter(i - 0.14 + rng.uniform(-0.06, 0.06, len(v)), v, s=14, alpha=0.65, color=col, marker=mk, linewidths=0)
        mean_v, err_v = _ci95_t(v)
        ax.errorbar(i + 0.06, mean_v, yerr=err_v, fmt=mk, color=col, capsize=2.5, markersize=5, label=lbl)

        if m != "tabpfn":
            vu = df_unt.loc[df_unt["method"] == f"{m}_untuned", "value"].to_numpy()
            if len(vu):
                mu, eu = _ci95_t(vu)
                ax.errorbar(i + 0.24, mu, yerr=eu, fmt=mk, color=GREY, markerfacecolor="none", capsize=2, markersize=4.5)

    ax.set_xticks(range(len(METHODS)), [METHOD_STYLE[m][0] for m in METHODS])
    ax.set_ylabel("Test MCC (D1 temporal split)")
    ax.set_ylim(0.58, 0.92)
    ax.set_xlim(-0.5, len(METHODS) - 0.4)
    ax.text(0.99, 0.03, "filled: tuned (n=5 seeds, mean ± 95% CI); hollow grey: untuned", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=GREY)
    save(fig, "Fig_T1-01_d1_mcc_by_method")


def fig_t1_02_d2_leakage_ladder() -> None:
    df_12 = pd.read_csv(RAW_DIR / "T1-02_runs.csv")
    df_23 = pd.read_csv(RAW_DIR / "T2-03_runs.csv")
    df_12 = df_12[df_12["metric"] == "mcc"]
    df_23 = df_23[df_23["metric"] == "mcc"]

    stages = [
        ("with LAST_*", "T1-02", "forward_2024_with_last"),
        ("orig (no LAST_*)", "T1-02", "forward_orig"),
        ("noleak (I2)", "T1-02", "forward_noleak"),
        ("unseen_mint", "T2-03", "forward_noleak_unseen_mint"),
    ]

    fig, ax = setup("lncs", height_ratio=0.58)
    x = np.arange(len(stages))
    for m in ["lr", "rf", "xgb", "lgbm"]:
        lbl, col, mk, ls = METHOD_STYLE[m]
        means, errs = [], []
        for _, src, skey in stages:
            dsrc = df_12 if src == "T1-02" else df_23
            vals = dsrc[(dsrc["setting"] == skey) & (dsrc["method"] == m)]["value"].to_numpy()
            mv, ev = _ci95_t(vals)
            means.append(mv)
            errs.append(ev)
        ax.errorbar(x, means, yerr=errs, color=col, marker=mk, linestyle=ls, capsize=2, label=lbl)

    ax.set_xticks(x, [s[0] for s in stages])
    ax.set_ylabel("2024 Test MCC (n=5 seeds)")
    ax.set_ylim(0.10, 1.06)
    ax.legend(loc="upper right", ncol=2)
    ax.text(0.01, 0.03, "error bars: 95% CI across 5 seeds", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5, color=GREY)
    save(fig, "Fig_T1-02_d2_leakage_ladder")


def fig_t1_03_d3_shortcut_sdi() -> None:
    df = pd.read_csv(RAW_DIR / "T1-03_runs.csv")
    df = df[df["metric"] == "f1"]

    settings = [
        ("random_cv_all", "Rand\nall"),
        ("all", "Clone\nall"),
        ("era_only", "Era\nonly"),
        ("no_era", "No\nera"),
        ("random_cv_same_era_bzzr0", "Rand\nbzzr0"),
        ("same_era_bzzr0", "Clone\nbzzr0"),
    ]

    fig, ax = setup("lncs", height_ratio=0.60)
    x = np.arange(len(settings))
    w = 0.15
    offsets = np.linspace(-2 * w, 2 * w, len(METHODS))

    for idx, m in enumerate(METHODS):
        lbl, col, mk, _ = METHOD_STYLE[m]
        means, sds = [], []
        for skey, _ in settings:
            vals = df[(df["setting"] == skey) & (df["method"] == m)]["value"].to_numpy()
            if len(vals):
                means.append(float(vals.mean()))
                sds.append(float(vals.std(ddof=1)))
            else:
                means.append(np.nan)
                sds.append(0.0)
        means_arr = np.array(means, dtype=float)
        sds_arr = np.array(sds, dtype=float)
        mask = ~np.isnan(means_arr)
        m_valid = means_arr[mask]
        s_valid = sds_arr[mask]
        yerr_low = np.minimum(m_valid, s_valid)
        yerr_high = np.minimum(1.0 - m_valid, s_valid)
        ax.bar(x[mask] + offsets[idx], m_valid, width=w * 0.92, yerr=[yerr_low, yerr_high],
               color=col, capsize=1.5, label=lbl, alpha=0.9, edgecolor="white", linewidth=0.3)

    ax.set_xticks(x, [s[1] for s in settings])
    ax.set_ylabel("F1 score (mean ± SD, n=25 runs)")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=5, columnspacing=1.0, handletextpad=0.4)
    save(fig, "Fig_T1-03_d3_shortcut_sdi")


def fig_t1_04_d2_fair10k_tradeoff() -> None:
    with open(TABLES_DIR / "eval_d2_summary.json", "r", encoding="utf-8") as f:
        e2 = json.load(f)["fair_10k_noleak"]
    with open(TABLES_DIR / "eval_d2_tabpfn.json", "r", encoding="utf-8") as f:
        t2 = json.load(f)["fair_10k_noleak"]

    annot_cfg = {
        "lr": ((4, 10), "left", "bottom", False),
        "rf": ((-12, 0), "right", "center", True),
        "xgb": ((14, -4), "left", "top", True),
        "lgbm": ((10, 8), "left", "bottom", True),
        "tabpfn": ((-10, 2), "right", "center", False),
    }

    fig, ax = setup("lncs", height_ratio=0.55)
    for m in METHODS:
        lbl, col, mk, _ = METHOD_STYLE[m]
        src = t2 if m == "tabpfn" else e2[m]
        t_mean = src["time_s_mean"]
        mcc_mean = src["mcc_mean"]
        mcc_sd = src["mcc_std"]
        ax.errorbar(t_mean, mcc_mean, yerr=mcc_sd, fmt=mk, color=col, capsize=2.5, markersize=6, label=lbl)
        offset, ha, va, use_arrow = annot_cfg[m]
        arrow = dict(arrowstyle="-", color=col, lw=0.6, alpha=0.6) if use_arrow else None
        ax.annotate(
            f"{lbl}\n({mcc_mean:.3f}, {t_mean:.1f}s)",
            xy=(t_mean, mcc_mean),
            xytext=offset,
            textcoords="offset points",
            fontsize=6.5,
            ha=ha,
            va=va,
            color=col,
            arrowprops=arrow,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Train + 95k-row inference time (s, log scale)")
    ax.set_ylabel("2024 Test MCC (mean ± SD, n=5)")
    ax.set_ylim(0.370, 0.448)
    ax.set_xlim(0.03, 1000)
    save(fig, "Fig_T1-04_d2_fair10k_tradeoff")


def fig_t7_robustness() -> None:
    df_71 = pd.read_csv(RAW_DIR / "T7-01_runs.csv")
    df_72 = pd.read_csv(RAW_DIR / "T7-02_runs.csv")
    df_71 = df_71[df_71["metric"] == "mcc"]
    df_72 = df_72[df_72["metric"] == "mcc"]

    fig, (ax1, ax2) = setup("double", height_ratio=0.40, nrows=1, ncols=2)

    # Left panel: D2 temporal drift (2023 vs 2024)
    x1 = np.array([0, 1])
    for m in ["lr", "rf", "xgb", "lgbm"]:
        lbl, col, mk, ls = METHOD_STYLE[m]
        v23 = df_71[(df_71["setting"] == "temporal_drift_t7_2023") & (df_71["method"] == m)]["value"].to_numpy()
        v24 = df_71[(df_71["setting"] == "temporal_drift_t7_2024") & (df_71["method"] == m)]["value"].to_numpy()
        ax1.errorbar(x1, [v23.mean(), v24.mean()], yerr=[v23.std(ddof=1), v24.std(ddof=1)],
                     color=col, marker=mk, linestyle=ls, capsize=2, label=lbl)
    ax1.set_xticks(x1, ["2023 test\n(15,476)", "2024 test\n(95,432)"])
    ax1.set_ylabel("D2 no-leak MCC (mean ± SD, n=5)")
    ax1.set_xlim(-0.3, 1.3)
    ax1.set_ylim(0.25, 0.48)
    ax1.legend(loc="lower left", ncol=2)

    # Right panel: D1 ETH vs BSC
    x2 = np.arange(len(METHODS))
    w = 0.34
    eth_m, eth_sd, bsc_m, bsc_sd = [], [], [], []
    for m in METHODS:
        ve = df_72[(df_72["setting"] == "ETH") & (df_72["method"] == m)]["value"].to_numpy()
        vb = df_72[(df_72["setting"] == "BSC") & (df_72["method"] == m)]["value"].to_numpy()
        eth_m.append(ve.mean()); eth_sd.append(ve.std(ddof=1))
        bsc_m.append(vb.mean()); bsc_sd.append(vb.std(ddof=1))

    ax2.bar(x2 - w / 2, eth_m, width=w, yerr=eth_sd, capsize=2, color="#0072B2", label="ETH (n=120)")
    ax2.bar(x2 + w / 2, bsc_m, width=w, yerr=bsc_sd, capsize=2, color="#E69F00", label="BSC (n=69)")
    ax2.set_xticks(x2, [METHOD_STYLE[m][0] for m in METHODS])
    ax2.set_ylabel("D1 Test MCC (mean ± SD, n=5)")
    ax2.set_ylim(0.40, 0.96)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    save(fig, "Fig_T7-01_robustness")


def fig_shap_importance() -> None:
    with open(PROC_DIR / "shap_summary.json", "r", encoding="utf-8") as f:
        shap_sum = json.load(f)

    d1_top = pd.DataFrame(shap_sum["d1"]["top10"]).iloc[::-1]
    d3_top = pd.DataFrame(shap_sum["d3"]["no_era"]["top10"]).iloc[::-1]

    fig, (ax1, ax2) = setup("double", height_ratio=0.45, nrows=1, ncols=2)

    ax1.barh(d1_top["Feature"], d1_top["RF_SHAP_mean"], xerr=d1_top["RF_SHAP_sd"],
             color="#0072B2", capsize=2, alpha=0.9)
    ax1.set_xlabel("D1 mean |SHAP| (RF, 5 seeds)")

    ax2.barh(d3_top["Feature"], d3_top["XGB_SHAP_mean"], xerr=d3_top["XGB_SHAP_sd"],
             color="#D55E00", capsize=2, alpha=0.9)
    ax2.set_xlabel("D3 no_era mean |SHAP| (XGBoost, 5 seeds)")

    fig.tight_layout()
    save(fig, "Fig_SHAP_d1_d3_importance")


def main() -> None:
    fig_t1_01_d1_mcc()
    fig_t1_02_d2_leakage_ladder()
    fig_t1_03_d3_shortcut_sdi()
    fig_t1_04_d2_fair10k_tradeoff()
    fig_t7_robustness()
    fig_shap_importance()
    print("[fig] all 6 Week 5 paper figures generated cleanly.")


if __name__ == "__main__":
    main()

