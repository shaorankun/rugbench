"""Paper-ready figure style for RugBench (IS355 Week 5 & Final Report).

Follows the IS355 Week 5 Results Kit rules (Part 4e):
  * Vector PDF for Springer LNCS paper + 300 DPI PNG for presentation slides.
  * Okabe-Ito colour-blind-safe palette with fixed per-method colour/marker/line.
  * LNCS textwidth (12.2 cm = 4.803 in) and two-panel width (7.16 in).
  * No title inside the figure (the caption and slide headline carry the message).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito palette
COLORS = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
LINES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
GREY = "#6B7280"

WIDTHS_IN = {
    "single": 3.5,
    "lncs": 4.803,   # 12.2 cm Springer LNCS \textwidth
    "double": 7.16,
    "slide": 6.5,
}

# Fixed visual identity per method across ALL figures
METHOD_STYLE = {
    "lr": ("LR", COLORS[0], MARKERS[0], LINES[0]),
    "rf": ("RF", COLORS[1], MARKERS[1], LINES[1]),
    "xgb": ("XGBoost", COLORS[2], MARKERS[2], LINES[2]),
    "lgbm": ("LightGBM", COLORS[3], MARKERS[3], LINES[3]),
    "tabpfn": ("TabPFN", COLORS[4], MARKERS[4], LINES[4]),
    "adaboost": ("AdaBoost", COLORS[5], MARKERS[5], LINES[5]),
}

FIG_DIR = Path(__file__).resolve().parents[1] / "results" / "figures"


def setup(width: str | float = "lncs", height_ratio: float = 0.65, nrows: int = 1, ncols: int = 1, **kw):
    """Create a figure sized cleanly for Springer LNCS / slides."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E5E7EB",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "lines.linewidth": 1.2,
        "lines.markersize": 4.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })
    w = WIDTHS_IN[width] if isinstance(width, str) else float(width)
    return plt.subplots(nrows, ncols, figsize=(w, w * height_ratio), **kw)


def save(fig, name: str, out_dir: Path = FIG_DIR) -> Path:
    """Save <name>.pdf (vector for LNCS) and <name>.png (300 DPI for slides)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{name}.pdf"
    png = out_dir / f"{name}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    print(f"[fig] saved {pdf.as_posix()} and .png")
    return pdf

