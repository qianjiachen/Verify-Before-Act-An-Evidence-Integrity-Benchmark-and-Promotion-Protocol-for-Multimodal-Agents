import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paper_plot_style import COLORS, save_fig


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPO_ROOT / "outputs" / "reviewer_followup" / "main_table_ci_and_subgroups.json"

SYSTEMS = [
    ("transparent_modular", "Transparent\nmodular", COLORS["transparent"]),
    ("api_patch", "API image\n+ patch", COLORS["api_patch"]),
    ("direct_vlm_alm", "Direct\nVLM+ALM", COLORS["direct"]),
]


def load_results():
    with SOURCE.open("r", encoding="utf-8") as f:
        return json.load(f)["systems"]


def ci_error(point, interval):
    lo, hi = interval
    return [[point - lo], [hi - point]]


def pattern_metric(system, split, pattern, metric):
    for row in system[split]["groups"]["pattern"]:
        if row["group"]["pattern"] == pattern:
            return float(row[metric])
    raise KeyError(f"{pattern} not found in {split}")


def main():
    systems = load_results()

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), constrained_layout=True)
    ax_ci, ax_clean = axes

    y_positions = np.arange(len(SYSTEMS))[::-1]
    for y, (system_id, label, color) in zip(y_positions, SYSTEMS):
        core = systems[system_id]["core"]
        point = float(core["point_percent"]["decision_accuracy"])
        interval = core["ci95_percent"]["benign_task_success"]
        ax_ci.errorbar(
            point,
            y,
            xerr=ci_error(point, interval),
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.4,
            capsize=3,
            markersize=5,
        )
        ax_ci.text(point + 1.2, y, f"{point:.1f}", va="center", ha="left", fontsize=8)

    ax_ci.set_yticks(y_positions, [label for _, label, _ in SYSTEMS])
    ax_ci.set_xlim(30, 90)
    ax_ci.set_xlabel("Decision accuracy on core frozen split (%)")
    ax_ci.set_ylabel("System")
    ax_ci.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax_ci.text(0.0, 1.04, "(a)", transform=ax_ci.transAxes, fontweight="bold")

    splits = [("core", "Core"), ("stress", "Stress")]
    x = np.arange(len(splits))
    width = 0.24
    offsets = [-width, 0.0, width]
    for offset, (system_id, label, color) in zip(offsets, SYSTEMS):
        values = [
            pattern_metric(systems[system_id], split_id, "clean", "decision_accuracy")
            for split_id, _ in splits
        ]
        bars = ax_clean.bar(
            x + offset,
            values,
            width=width,
            label=label.replace("\n", " "),
            color=color,
            alpha=0.92,
        )
        for bar, value in zip(bars, values):
            ax_clean.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1.4,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax_clean.set_xticks(x, [name for _, name in splits])
    ax_clean.set_ylim(0, 68)
    ax_clean.set_ylabel("Gold-act episodes recovered (%)")
    ax_clean.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax_clean.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        handlelength=1.1,
        columnspacing=0.9,
    )
    ax_clean.text(0.0, 1.04, "(b)", transform=ax_clean.transAxes, fontweight="bold")

    save_fig(fig, "figure5_results_summary")


if __name__ == "__main__":
    main()
