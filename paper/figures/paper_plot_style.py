from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt


DPI = 300
FIG_DIR = Path(__file__).resolve().parent

matplotlib.rcParams.update(
    {
        "font.size": 9,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.usetex": False,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

COLORS = {
    "transparent": "#0072B2",
    "api_patch": "#009E73",
    "direct": "#D55E00",
    "gray": "#666666",
}


def save_fig(fig, name: str) -> Path:
    path = FIG_DIR / f"{name}.pdf"
    fig.savefig(path)
    print(f"Saved: {path}")
    return path
