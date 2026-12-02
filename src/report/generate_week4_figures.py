"""Generate high-resolution (300 DPI) figures for the Week 4 Project Report.

Outputs:
    results/figures/fig1_updated_workflow.png
    results/figures/fig2_contract_state_machine.png
    results/figures/fig3_test_schedule_gantt.png
"""
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT_DIR = os.path.join("results", "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def draw_box(ax, x, y, w, h, title, body, edge="#2B5B84", face="#EDF4FA", badge=None):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.006,rounding_size=0.02",
        linewidth=1.6, edgecolor=edge, facecolor=face, zorder=2
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h - 0.04, title, ha="center", va="top",
            fontsize=9.3, fontweight="bold", color="#1A2B3C", zorder=3)
    ax.text(x + w / 2, y + h - 0.095, body, ha="center", va="top",
            fontsize=7.6, color="#263238", linespacing=1.38, zorder=3)
    if badge:
        bx = x + w - 0.006 - 0.044 * len(badge)
        for idx, b in enumerate(badge):
            brect = patches.FancyBboxPatch(
                (bx + idx * 0.044, y + h - 0.016), 0.038, 0.032,
                boxstyle="round,pad=0.003,rounding_size=0.008",
                linewidth=1.1, edgecolor="#D35400", facecolor="#FFF3E0", zorder=4
            )
            ax.add_patch(brect)
            ax.text(bx + idx * 0.044 + 0.019, y + h, b, ha="center", va="center",
                    fontsize=7.3, fontweight="bold", color="#BF360C", zorder=5)


def draw_arrow(ax, x1, y1, x2, y2, label="", lx=None, ly=None, color="#455A64"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", lw=1.4, color=color),
        zorder=3
    )
    if label:
        mx = (x1 + x2) / 2 if lx is None else lx
        my = (y1 + y2) / 2 if ly is None else ly
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.3,
                style="italic", color="#263238",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=4)


def make_fig1_workflow():
    fig, ax = plt.subplots(figsize=(12.5, 6.8), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Off-chain container
    off_box = patches.FancyBboxPatch(
        (0.015, 0.04), 0.67, 0.87,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        linewidth=1.5, linestyle="--", edgecolor="#78909C", facecolor="#FAFAFA", zorder=1
    )
    ax.add_patch(off_box)
    ax.text(0.35, 0.945, "OFF-CHAIN (Python 3.13: data cleaning, ML benchmark, reporter)",
            ha="center", va="center", fontsize=11, fontweight="bold", color="#263238")

    # On-chain container
    on_box = patches.FancyBboxPatch(
        (0.705, 0.04), 0.28, 0.87,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        linewidth=1.6, linestyle="--", edgecolor="#1E6091", facecolor="#EAF4FC", zorder=1
    )
    ax.add_patch(on_box)
    ax.text(0.845, 0.945, "ON-CHAIN (Vyper 0.4.3)",
            ha="center", va="center", fontsize=11, fontweight="bold", color="#154360")

    # Row 1 (top) & Row 2 (bottom)
    w, h = 0.175, 0.32
    y_top, y_bot = 0.51, 0.08
    x1, x2, x3, x4 = 0.035, 0.26, 0.485, 0.745

    draw_box(ax, x1, y_top, w, h, "Step 1 · Data",
             "D1 TM-RugPull (1,000)\nD2 SolRPDS (116,304 rows)\nD3 RPHunter (2,320 hex)\nSHA-256 manifests",
             edge="#2E86AB", face="#EBF5FB")

    draw_box(ax, x1, y_bot, w, h, "Step 2 · Clean & Feats",
             "D1: drop end_date, log1p (33 f)\nD2: orig (5 f) vs no-leak (6 f)\nD3: 185 f, clone groups,\n9 conflict rugs excluded",
             edge="#2E86AB", face="#EBF5FB", badge=["I2", "I3"])

    draw_box(ax, x2, y_top, w, h, "Step 3 · Protocol",
             "Temporal split (D1, D2)\nClone GroupKFold (D3)\nOptuna 50 trials (val MCC)\n5 seeds; 10k fair sample",
             edge="#2E7D32", face="#E8F5E9", badge=["I1"])

    draw_box(ax, x2, y_bot, w, h, "Step 4 · Train (5 ML)",
             "Logistic Regression\nRandom Forest, XGBoost\nLightGBM, TabPFN (GPU)\nVal-tuned threshold",
             edge="#2E7D32", face="#E8F5E9", badge=["I1"])

    draw_box(ax, x3, y_top, w, h, "Step 5 · Evaluate",
             "MCC, F1, PR-AUC, ROC-AUC\n95% bootstrap CI, McNemar\nCorrected t-test, SDI (I3)\nSHAP explanations",
             edge="#6A1B9A", face="#F3E5F5", badge=["I3"])

    draw_box(ax, x3, y_bot, w, h, "Step 6a · Reporter",
             "Score = round(p_rug * 10000)\nSHA-256(canonical JSON)\nmodel_id = SHA-256(.pkl)\nApe / web3 (.env key)",
             edge="#6A1B9A", face="#F3E5F5", badge=["I4"])

    draw_box(ax, x4, y_bot, 0.21, h, "Step 6b · RugRiskRegistry",
             "submit_score / submit_batch\nStores score, flagged, hashes\nVal threshold + 7-day TTL\nEvent: RiskScored",
             edge="#154360", face="#D6EAF8", badge=["I4"])

    draw_box(ax, x4, y_top, 0.21, h, "Step 7 · GuardedPool",
             "Constant-product x*y = k\nswap / add_liquidity checks\nis_high_risk(token)?\nRevert or emit RiskWarning",
             edge="#154360", face="#D6EAF8", badge=["I4"])

    # Arrows with data labels
    draw_arrow(ax, x1 + w / 2, y_top - 0.008, x1 + w / 2, y_bot + h + 0.008, "raw files + SHA-256", lx=x1 + w / 2, ly=0.455)
    draw_arrow(ax, x1 + w + 0.008, y_bot + h * 0.72, x2 - 0.008, y_top + h * 0.28, "features_*.csv", lx=0.235, ly=0.455)
    draw_arrow(ax, x2 + w / 2, y_top - 0.008, x2 + w / 2, y_bot + h + 0.008, "splits/*.json + params", lx=x2 + w / 2, ly=0.455)
    draw_arrow(ax, x2 + w + 0.008, y_bot + h * 0.72, x3 - 0.008, y_top + h * 0.28, "test probs (CSV)", lx=0.460, ly=0.455)
    draw_arrow(ax, x3 + w / 2, y_top - 0.008, x3 + w / 2, y_bot + h + 0.008, "best_model.pkl + thr", lx=x3 + w / 2, ly=0.455)
    draw_arrow(ax, x3 + w + 0.008, y_bot + h / 2, x4 - 0.008, y_bot + h / 2, "tx: submit_score\n/ submit_batch", lx=0.703, ly=0.165, color="#154360")
    draw_arrow(ax, x4 + 0.105, y_bot + h + 0.008, x4 + 0.105, y_top - 0.008, "staticcall is_high_risk()", lx=x4 + 0.105, ly=0.455, color="#154360")

    # Output captions positioned cleanly above boxes
    ax.text(x3 + w / 2, 0.875, "-> benchmark.csv, shortcut.csv, SHAP PNGs", ha="center", va="center",
            fontsize=7.6, style="italic", color="#4A148C")
    ax.text(x4 + 0.105, 0.875, "-> swap allowed / reverted; gas & latency", ha="center", va="center",
            fontsize=7.6, style="italic", color="#154360")

    plt.tight_layout(pad=0.3)
    out = os.path.join(OUT_DIR, "fig1_updated_workflow.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2_state_machine():
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(0.5, 0.95, "Token Risk Record Lifecycle in RugRiskRegistry.vy & GuardedPool.vy",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1A2B3C")

    def state_box(x, y, w, h, title, sub, edge, face):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.03",
                                   linewidth=1.8, edgecolor=edge, facecolor=face, zorder=2)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="#1A2B3C", zorder=3)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=7.8, color="#37474F", zorder=3)

    state_box(0.04, 0.45, 0.19, 0.20, "UNSCORED", "updated_at == 0\nis_high_risk = False", "#546E7A", "#ECEFF1")
    state_box(0.36, 0.67, 0.24, 0.20, "LOW_RISK_FRESH", "score < threshold\nnow <= updated_at + TTL\nis_high_risk = False", "#2E7D32", "#E8F5E9")
    state_box(0.36, 0.22, 0.24, 0.20, "HIGH_RISK_FRESH", "score >= threshold\nnow <= updated_at + TTL\nis_high_risk = True (Pool blocks)", "#C62828", "#FFEBEE")
    state_box(0.74, 0.45, 0.22, 0.20, "EXPIRED (STALE)", "now > updated_at + TTL\nis_score_fresh = False\nis_high_risk = False", "#EF6C00", "#FFF3E0")

    # Transitions
    draw_arrow(ax, 0.23, 0.60, 0.36, 0.74, "submit_score\n(score < thr)", lx=0.275, ly=0.73, color="#2E7D32")
    draw_arrow(ax, 0.23, 0.50, 0.36, 0.35, "submit_score\n(score >= thr)", lx=0.275, ly=0.37, color="#C62828")
    draw_arrow(ax, 0.45, 0.67, 0.45, 0.42, "rescore >= thr\nor lower threshold", lx=0.36, ly=0.545, color="#C62828")
    draw_arrow(ax, 0.51, 0.42, 0.51, 0.67, "rescore < thr\nor raise threshold", lx=0.595, ly=0.545, color="#2E7D32")
    draw_arrow(ax, 0.60, 0.75, 0.76, 0.65, "elapsed > score_ttl", lx=0.70, ly=0.75, color="#EF6C00")
    draw_arrow(ax, 0.60, 0.34, 0.76, 0.45, "elapsed > score_ttl", lx=0.70, ly=0.34, color="#EF6C00")
    draw_arrow(ax, 0.85, 0.65, 0.58, 0.85, "reporter refreshes\n(< thr)", lx=0.76, ly=0.84, color="#1565C0")
    draw_arrow(ax, 0.85, 0.45, 0.58, 0.24, "reporter refreshes\n(>= thr)", lx=0.76, ly=0.25, color="#1565C0")

    # Forbidden transitions banner
    forb = patches.FancyBboxPatch((0.04, 0.03), 0.92, 0.13, boxstyle="round,pad=0.01,rounding_size=0.02",
                                  linewidth=1.3, linestyle="--", edgecolor="#B71C1C", facecolor="#FFF8F8", zorder=2)
    ax.add_patch(forb)
    ax.text(0.50, 0.095,
            "FORBIDDEN TRANSITIONS (MUST REVERT):  (1) Non-reporter calls submit_score/batch -> 'not reporter'  |  "
            "(2) score > 10,000 -> 'score > 10000'  |\n(3) Unregistered model_id -> 'unregistered model'  |  "
            "(4) GuardedPool swap/add_liquidity in HIGH_RISK_FRESH with accept_risk=False -> 'high-risk token'",
            ha="center", va="center", fontsize=7.6, color="#8E0000", zorder=3)

    plt.tight_layout(pad=0.3)
    out = os.path.join(OUT_DIR, "fig2_contract_state_machine.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig3_gantt():
    tasks = [
        ("W5: Finalize Vyper contracts & T3/T4 tests (Tuan)", 5.0, 1.0, "#1E88E5", "M1"),
        ("W5: Optuna tuning & freeze pipeline config (Trieu, Khoa)", 5.0, 1.2, "#43A047", "M2"),
        ("W6: Run T1-T2 ML benchmarks (D1, D2, D3, TabPFN)", 6.0, 1.3, "#2E7D32", None),
        ("W6-7: T7 temporal drift & SHAP analysis (Trung, Dat)", 6.5, 1.0, "#00897B", None),
        ("W7: Python reporter + T5 gas/Sepolia latency (Dat, Tuan)", 7.0, 1.2, "#1565C0", None),
        ("W7-8: T6 End-to-End & Rug Pull simulation (All)", 7.6, 0.9, "#6A1B9A", "M3"),
        ("W8: Buffer & re-runs (20% contingency)", 8.3, 0.7, "#FB8C00", None),
        ("W9: Streamlit demo + analysis & final report draft", 8.8, 1.2, "#D81B60", "M4"),
        ("W10: Final report polish, slides & demo video", 9.8, 0.9, "#5E35B1", None),
    ]

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300)
    y_pos = list(range(len(tasks) - 1, -1, -1))

    for idx, (label, start, dur, color, milestone) in enumerate(tasks):
        y = y_pos[idx]
        ax.barh(y, dur, left=start, height=0.58, color=color, alpha=0.88, edgecolor="#263238", linewidth=0.7)
        if milestone:
            mx = start + dur
            ax.plot(mx, y, marker="D", markersize=8.5, color="#FFD600", markeredgecolor="#B71C1C", markeredgewidth=1.3, zorder=5)
            ax.text(mx + 0.08, y, milestone, va="center", ha="left", fontsize=8.5, fontweight="bold", color="#B71C1C")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([t[0] for t in tasks], fontsize=8.5)
    ax.set_xlim(4.8, 11.1)
    ax.set_xticks([5, 6, 7, 8, 9, 10])
    ax.set_xticklabels(["Week 5\n(16-22/11)", "Week 6\n(23-29/11)", "Week 7\n(30/11-06/12)",
                        "Week 8\n(07-13/12)", "Week 9\n(14-20/12)", "Week 10\n(21-27/12)"], fontsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_title("RugBench Test & Implementation Schedule (Weeks 5–10, with Milestones M1–M4 and 20% Buffer)",
                 fontsize=10.5, fontweight="bold", pad=10, color="#1A2B3C")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "fig3_test_schedule_gantt.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig1_workflow()
    make_fig2_state_machine()
    make_fig3_gantt()
