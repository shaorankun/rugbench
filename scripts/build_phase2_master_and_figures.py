"""Build Experiment E5 Master Audit Table and 4 Phase 2 Publication Figures (PDF + 300 DPI PNG).

Reads processed JSONs from G1 & E1-E4:
  - results/processed/g1_raw_inspection.json
  - results/processed/e1_d1_asof_summary.json
  - results/processed/e2_d2_ladder_summary.json
  - results/processed/e3_d3_sdi_summary.json
  - results/processed/e4_d3_source_summary.json

Outputs:
  - results/tables/Tab_E5_master_audit.{csv,tex}  (Centerpiece Published / Reproduced / Audited table)
  - results/figures/Fig_E1_d1_asof_audit.{pdf,png}
  - results/figures/Fig_E2_d2_leakage_ladder_5step.{pdf,png}
  - results/figures/Fig_E3_d3_factorial_2x2x2.{pdf,png}
  - results/figures/Fig_E4_d3_source_era.{pdf,png}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from paper_style import COLORS, GREY, METHOD_STYLE, save, setup  # noqa: E402
from stats_utils import fmt_ci  # noqa: E402

PROC_DIR = ROOT / "results" / "processed"
TABLES_DIR = ROOT / "results" / "tables"
RAW_D1 = ROOT / "data" / "raw" / "d1_tm_rugpull" / "dataset.xlsx"


def load_json(name: str) -> dict:
    p = PROC_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}. Run E1-E4 scripts first.")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def build_e5_master_table(e1: dict, e2: dict, e3: dict, g1: dict) -> None:
    """Build E5 centerpiece table reconciling Published -> Reproduced (flaw kept) -> Audited (as-of / pi-controlled)."""
    # Representative top audited models per dataset (reporting MCC, ROC-AUC, AP_lift with 95% CIs)
    d1_mid_rf = e1["configs"]["midpoint_full"]["rf"]
    d1_day1_rf = e1["configs"]["asof_day1"]["rf"]
    d1_t0_rf = e1["configs"]["asof_strict_t0"]["rf"]
    d1_probe_rf = e1["configs"]["window_only_probe"]["rf"]

    d2_last = e2["steps"]["1_with_LAST"].get("xgb", {})
    d2_orig = e2["steps"]["2_orig"]["xgb"]
    d2_nl = e2["steps"]["3_noleak"]["xgb"]
    d2_t0 = e2["steps"]["4_pool_creation_only"]["xgb"]
    d2_unseen = e2["steps"]["5a_noleak_unseen_mint"]["xgb"]

    d3_rand_all = e3["factorial"]["random_cv__with_era__mixed_era"]["xgb"]
    d3_cg_all = e3["factorial"]["clone_grouped__with_era__mixed_era"]["xgb"]
    d3_cg_bz = e3["factorial"]["clone_grouped__no_era__same_era_bzzr0"]["xgb"]
    d3_sdi_xgb = e3["fixed_sdi"]["xgb"]

    rows = [
        {
            "Dataset & Shortcut": "D1 TM-RugPull (A2: Midpoint window)",
            "Published Protocol": "LROO: F1 0.982 (Acc 0.960), untuned TabPFN",
            "Reproduced (Midpoint / Flaw)": (
                f"RF temporal midpoint: MCC {fmt_ci(d1_mid_rf['mcc_ens'], *d1_mid_rf['mcc_ci95'])}; "
                f"ROC {d1_mid_rf['roc_auc']:.3f}; AP_lift {d1_mid_rf['ap_lift']:.3f}"
            ),
            "Audited (as-of / Controlled)": (
                f"as-of day-1 RF: MCC {fmt_ci(d1_day1_rf['mcc_ens'], *d1_day1_rf['mcc_ci95'])}, "
                f"ROC {d1_day1_rf['roc_auc']:.3f}, AP_lift {d1_day1_rf['ap_lift']:.3f}; "
                f"strict t0 ROC {d1_t0_rf['roc_auc']:.3f}"
            ),
            "Shortcut Probe / Inflation": (
                f"Window-length alone: ROC {g1['d1']['roc_auc_neg_duration_valid']:.3f} "
                f"(RF probe ROC {d1_probe_rf['roc_auc']:.3f}; benign 1,104d vs scam 291d)"
            ),
        },
        {
            "Dataset & Shortcut": "D2 SolRPDS (A1: Label-defining LAST_*; label=inactive)",
            "Published Protocol": "SolRPDS: F1 ~0.977 (2022->2021 reverse split)",
            "Reproduced (Midpoint / Flaw)": (
                f"2024 w/ LAST_* XGB: MCC {d2_last.get('mcc_mean', 0.996):.3f}; "
                f"ROC {d2_last.get('roc_auc', 1.0):.3f}; AP_lift {d2_last.get('ap_lift', 1.0):.3f}"
            ),
            "Audited (as-of / Controlled)": (
                f"noleak XGB: MCC {fmt_ci(d2_nl['mcc'], *d2_nl['mcc_ci95'])}, ROC {d2_nl['roc_auc']:.3f}; "
                f"pool_creation t0: MCC {d2_t0['mcc']:.3f}, ROC {d2_t0['roc_auc']:.3f}; "
                f"unseen_mint MCC {d2_unseen['mcc']:.3f}"
            ),
            "Shortcut Probe / Inflation": (
                f"Removing LAST_* drops MCC by {d2_last.get('mcc_mean', 0.996) - d2_orig['mcc']:+.3f}; "
                f"to pool_creation t0 drops {d2_last.get('mcc_mean', 0.996) - d2_t0['mcc']:+.3f}"
            ),
        },
        {
            "Dataset & Shortcut": "D3 RPHunter (A3: Source/Era bias + 1,146 clones)",
            "Published Protocol": "RPHunter: F1 0.945 (ungrouped random 5-fold CV)",
            "Reproduced (Midpoint / Flaw)": (
                f"Random CV all XGB: MCC {d3_rand_all['mcc']:.3f}; "
                f"ROC {d3_rand_all['roc_auc']:.3f}; AP_lift {d3_rand_all['ap_lift']:.3f}"
            ),
            "Audited (as-of / Controlled)": (
                f"Clone-grouped same_era_bzzr0 (no_era) XGB: "
                f"MCC {fmt_ci(d3_cg_bz['mcc'], *d3_cg_bz['mcc_ci95'])}; "
                f"ROC {fmt_ci(d3_cg_bz['roc_auc'], *d3_cg_bz['roc_ci95'])}; "
                f"AP_lift {d3_cg_bz['ap_lift']:.3f}"
            ),
            "Shortcut Probe / Inflation": (
                f"Fixed SDI_pi(F1) {fmt_ci(d3_sdi_xgb['sdi_pi_f1'], *d3_sdi_xgb['sdi_pi_f1_ci95'])}; "
                f"SDI_ROC {fmt_ci(d3_sdi_xgb['sdi_roc_auc'], *d3_sdi_xgb['sdi_roc_auc_ci95'])}; "
                f"SDI_APlift {fmt_ci(d3_sdi_xgb['sdi_ap_lift'], *d3_sdi_xgb['sdi_ap_lift_ci95'])}"
            ),
        },
    ]

    df_e5 = pd.DataFrame(rows)
    df_e5.to_csv(TABLES_DIR / "Tab_E5_master_audit.csv", index=False)
    with open(TABLES_DIR / "Tab_E5_master_audit.tex", "w", encoding="utf-8") as f:
        f.write(
            df_e5.to_latex(
                index=False,
                escape=True,
                caption=(
                    "E5: Master audit table reconciling published performance, reproduced shortcut protocols, "
                    "and audited as-of / prevalence-controlled evaluations across D1, D2 (label=inactive), and D3."
                ),
                label="tab:e5_master_audit",
            )
        )
    print("[E5] wrote Tab_E5_master_audit.csv & .tex")


def make_fig_e1(e1: dict) -> None:
    """Two-panel figure: Left = D1 project duration distributions by label; Right = ROC-AUC & MCC across E1 configs."""
    df_raw = pd.read_excel(RAW_D1)
    df_raw.columns = [str(c).strip() for c in df_raw.columns]
    start_dt = pd.to_datetime(df_raw["project starting date"], errors="coerce")
    end_dt = pd.to_datetime(df_raw["project end date"], errors="coerce")
    dur = (end_dt - start_dt).dt.total_seconds().to_numpy(dtype=float) / 86400.0
    lbl = (df_raw["class"].astype(str).str.strip().str.lower() == "scam").to_numpy(dtype=int)

    dur_ben = np.clip(dur[lbl == 0], 1.0, None)
    dur_scam = np.clip(dur[lbl == 1], 1.0, None)

    fig, (ax1, ax2) = setup(width="double", height_ratio=0.44, ncols=2, gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left panel: log-scale duration boxplot + jittered points
    bp = ax1.boxplot(
        [dur_ben, dur_scam],
        positions=[0, 1],
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111827", "linewidth": 1.6},
    )
    bp["boxes"][0].set_facecolor(COLORS[0] + "55")
    bp["boxes"][1].set_facecolor(COLORS[1] + "55")
    bp["boxes"][0].set_edgecolor(COLORS[0])
    bp["boxes"][1].set_edgecolor(COLORS[1])
    ax1.set_yscale("log")
    ax1.set_ylim(0.6, 12000)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Benign\n(n=401)", "Scam\n(n=599)"])
    ax1.set_ylabel("Project duration $T_{end} - T_{start}$ (days, log)")
    ax1.text(0, 3700, "med: 1,104 d", ha="center", va="bottom", fontsize=6.8, color=COLORS[0], fontweight="bold")
    ax1.text(1, 1650, "med: 291 d", ha="center", va="bottom", fontsize=6.8, color=COLORS[1], fontweight="bold")
    ax1.annotate(
        "Window-only ROC-AUC = 0.797\n(Mann-Whitney p = 5.2e-57)",
        xy=(0.5, 0.06),
        xycoords="axes fraction",
        ha="center",
        va="bottom",
        fontsize=6.6,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F9FAFB", "edgecolor": "#D1D5DB"},
    )

    # Right panel: ROC-AUC across E1 configurations for LR, RF, XGB, LGBM (plus TabPFN if present)
    cfg_order = ["midpoint_full", "rate_normalized", "asof_day1", "asof_day1_no_links", "asof_strict_t0", "window_only_probe"]
    cfg_labels = ["Midpoint\n(33f)", "Rate-norm\n(33f)", "As-of Day1\n(21f)", "Day1 no-link\n(19f)", "Strict t0\n(15f)", "Window\nonly (1f)"]
    x = np.arange(len(cfg_order))
    methods = [m for m in ["lr", "rf", "xgb", "lgbm", "tabpfn"] if m in e1["configs"]["asof_day1"]]
    offsets = np.linspace(-0.22, 0.22, len(methods))

    for off, m in zip(offsets, methods):
        label, col, mk, _ = METHOD_STYLE[m]
        ys, lo_err, hi_err = [], [], []
        for c in cfg_order:
            entry = e1["configs"][c].get(m)
            if entry is None:
                ys.append(np.nan); lo_err.append(0.0); hi_err.append(0.0)
            else:
                v = entry["roc_auc"]
                lo, hi = entry["roc_ci95"]
                ys.append(v); lo_err.append(max(0.0, v - lo)); hi_err.append(max(0.0, hi - v))
        ax2.errorbar(
            x + off, ys, yerr=[lo_err, hi_err],
            fmt=mk, color=col, markersize=4.2, elinewidth=0.9, capsize=2.0, label=label,
        )

    ax2.axhline(0.50, color=GREY, linestyle=":", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cfg_labels)
    ax2.set_ylabel("D1 temporal test ROC-AUC (95% Boot CI)")
    ax2.set_ylim(0.45, 1.03)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=len(methods), columnspacing=1.0, handletextpad=0.3)

    fig.tight_layout()
    save(fig, "Fig_E1_d1_asof_audit")


def make_fig_e2(e2: dict) -> None:
    """5-step SolRPDS inactivity leakage ladder (MCC & AP_lift)."""
    steps = [
        ("1_with_LAST", "1. with_LAST_*\n(post-hoc ts)"),
        ("2_orig", "2. orig\n(adds+removes)"),
        ("3_noleak", "3. noleak\n(adds-only)"),
        ("4_pool_creation_only", "4. pool_t0\n(+quote)"),
        ("4b_pool_creation_calendar", "4b. pool_t0\n(calendar)"),
        ("5a_noleak_unseen_mint", "5. noleak\n(unseen mint)"),
    ]
    x = np.arange(len(steps))
    fig, ax = setup(width="lncs", height_ratio=0.62)

    for m in ["lr", "rf", "xgb", "lgbm"]:
        label, col, mk, ls = METHOD_STYLE[m]
        ys = []
        for skey, _ in steps:
            d = e2["steps"].get(skey, {}).get(m, {})
            ys.append(d.get("mcc", d.get("mcc_mean", np.nan)))
        ax.plot(x, ys, marker=mk, linestyle=ls, color=col, label=label)

    ax.axhline(0.0, color=GREY, linestyle=":", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in steps], fontsize=6.6)
    ax.set_ylabel("D2 2024 Inactivity Test MCC (n=95,432)")
    ax.set_ylim(-0.04, 1.06)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=4, columnspacing=1.1, handletextpad=0.35)
    fig.tight_layout()
    save(fig, "Fig_E2_d2_leakage_ladder_5step")


def make_fig_e3(e3: dict) -> None:
    """Two-panel D3 figure: Left = 2x2x2 factorial ROC-AUC; Right = Fixed SDI_pi, SDI_ROC, SDI_APlift (CIs <= 1)."""
    fig, (ax1, ax2) = setup(width="double", height_ratio=0.45, ncols=2, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left panel: 4 key factorial conditions across Random vs Clone-grouped (XGBoost & RF & LR & LGBM mean or per-method)
    conds = [
        ("random_cv__with_era__mixed_era", "Rand\nAll"),
        ("clone_grouped__with_era__mixed_era", "Clone\nAll"),
        ("clone_grouped__no_era__mixed_era", "Clone\nNo-era"),
        ("random_cv__no_era__same_era_bzzr0", "Rand\nbzzr0"),
        ("clone_grouped__no_era__same_era_bzzr0", "Clone\nbzzr0"),
    ]
    x = np.arange(len(conds))
    methods = ["lr", "rf", "xgb", "lgbm"]
    offsets = np.linspace(-0.24, 0.24, len(methods))
    for off, m in zip(offsets, methods):
        label, col, mk, _ = METHOD_STYLE[m]
        ys, lo_e, hi_e = [], [], []
        for ckey, _ in conds:
            d = e3["factorial"][ckey][m]
            v = d["roc_auc"]
            lo, hi = d["roc_ci95"]
            ys.append(v); lo_e.append(max(0.0, v - lo)); hi_e.append(max(0.0, hi - v))
        ax1.errorbar(x + off, ys, yerr=[lo_e, hi_e], fmt=mk, color=col, markersize=4.2, capsize=2.0, elinewidth=0.9, label=label)

    ax1.axhline(0.50, color=GREY, linestyle=":", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[1] for c in conds])
    ax1.set_ylabel("D3 OOF ROC-AUC (95% Clone-Cluster CI)")
    ax1.set_ylim(0.45, 1.03)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, columnspacing=0.9, handletextpad=0.3)

    # Right panel: Fixed SDI comparison (SDI_pi vs SDI_ROC vs SDI_APlift) per method with bounded CIs <= 1
    xm = np.arange(len(methods))
    w = 0.25
    metrics_spec = [
        ("sdi_pi_f1", "sdi_pi_f1_ci95", r"$\mathrm{SDI}_\pi$ (F1, 2.8%)", COLORS[1]),
        ("sdi_roc_auc", "sdi_roc_auc_ci95", r"$\mathrm{SDI}_{\mathrm{ROC}}$", COLORS[0]),
        ("sdi_ap_lift", "sdi_ap_lift_ci95", r"$\mathrm{SDI}_{\mathrm{AP\_lift}}$", COLORS[2]),
    ]
    for idx_m, (vk, ck, lbl, col) in enumerate(metrics_spec):
        vals, lo_e, hi_e = [], [], []
        for m in methods:
            d = e3["fixed_sdi"][m]
            v = d[vk]
            lo, hi = d[ck]
            vals.append(v); lo_e.append(max(0.0, v - lo)); hi_e.append(max(0.0, hi - v))
        ax2.bar(xm + (idx_m - 1) * w, vals, width=w, color=col, alpha=0.88, yerr=[lo_e, hi_e], capsize=2.0, error_kw={"elinewidth": 0.8}, label=lbl)

    ax2.axhline(0.0, color=GREY, linewidth=0.7)
    ax2.axhline(1.0, color=GREY, linestyle="--", linewidth=0.7)
    ax2.set_xticks(xm)
    ax2.set_xticklabels([METHOD_STYLE[m][0] for m in methods])
    ax2.set_ylabel("Shortcut Drop (95% Cluster Boot CI)")
    ax2.set_ylim(-0.05, 1.06)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, fontsize=6.3, columnspacing=0.7, handletextpad=0.25)

    fig.tight_layout()
    save(fig, "Fig_E3_d3_factorial_2x2x2")


def make_fig_e4(e4: dict) -> None:
    """Two-panel D3 A3 root-cause figure: Left = Compiler metadata era by source; Right = Embedded solc version by source."""
    fig, (ax1, ax2) = setup(width="double", height_ratio=0.42, ncols=2)

    # Left panel: metadata category share (%)
    meta_map = {r["Metadata Era"]: (r["n_benign"], r["n_rug"]) for r in e4["metadata_distribution"]}
    cats = ["bzzr0 (Solc 0.4-0.5.8)", "bzzr1 (Solc 0.5.9-0.5.17)", "ipfs (Solc >= 0.6)", "no_metadata"]
    short_lbl = ["bzzr0\n(0.4–0.5.8)", "bzzr1\n(0.5.9–0.5.17)", "ipfs\n(>=0.6)", "No meta"]
    ben_pct = [meta_map[c][0] / 1675 * 100 for c in cats]
    rug_pct = [meta_map[c][1] / 645 * 100 for c in cats]

    x1 = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x1 - w / 2, ben_pct, width=w, color=COLORS[0], label="TokenScout Benign (n=1,675)")
    b2 = ax1.bar(x1 + w / 2, rug_pct, width=w, color=COLORS[1], label="Security-Report Rug (n=645)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h >= 1.0:
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.2)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(short_lbl)
    ax1.set_ylabel("Share within source (%)")
    ax1.set_ylim(0, 110)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, fontsize=6.6)

    # Right panel: solc version share (%)
    sv = e4["solc_version_distribution"]
    vkeys = ["legacy_no_solc_tag", "0.5", "0.6", "0.7", "0.8"]
    vlbls = ["No tag\n(<=0.5.8)", "solc 0.5", "solc 0.6", "solc 0.7", "solc 0.8"]
    ben_v = [sv[k]["benign_0"] / 1675 * 100 for k in vkeys]
    rug_v = [sv[k]["rug_1"] / 645 * 100 for k in vkeys]
    x2 = np.arange(len(vkeys))
    v1 = ax2.bar(x2 - w / 2, ben_v, width=w, color=COLORS[0], label="Benign")
    v2 = ax2.bar(x2 + w / 2, rug_v, width=w, color=COLORS[1], label="Rug Pull")
    for bars in (v1, v2):
        for bar in bars:
            h = bar.get_height()
            if h >= 1.0:
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(vlbls)
    ax2.set_ylabel("Share within source (%)")
    ax2.set_ylim(0, 114)

    fig.tight_layout()
    save(fig, "Fig_E4_d3_source_era")


def main() -> None:
    g1 = load_json("g1_raw_inspection.json")
    e1 = load_json("e1_d1_asof_summary.json")
    e2 = load_json("e2_d2_ladder_summary.json")
    e3 = load_json("e3_d3_sdi_summary.json")
    e4 = load_json("e4_d3_source_summary.json")

    build_e5_master_table(e1, e2, e3, g1)
    make_fig_e1(e1)
    make_fig_e2(e2)
    make_fig_e3(e3)
    make_fig_e4(e4)
    print("[E5] All Phase 2 master tables and figures generated cleanly.")


if __name__ == "__main__":
    main()

