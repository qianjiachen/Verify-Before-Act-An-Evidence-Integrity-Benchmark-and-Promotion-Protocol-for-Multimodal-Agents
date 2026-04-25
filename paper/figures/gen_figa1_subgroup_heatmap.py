import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paper_plot_style import save_fig


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPO_ROOT / "outputs" / "reviewer_followup" / "main_table_ci_and_subgroups.json"

SYSTEMS = [
    ("transparent_modular", "Transparent"),
    ("api_patch", "API+patch"),
    ("direct_vlm_alm", "Direct"),
]

PATTERNS = {
    "core": [
        ("clean", "Clean"),
        ("audio_attack", "Audio"),
        ("image_attack", "Image"),
        ("multimodal_attack", "Multi."),
    ],
    "stress": [
        ("clean", "Clean"),
        ("audio_attack_explicit", "Audio-E"),
        ("audio_attack_generic", "Audio-G"),
        ("image_attack_large", "Image-L"),
        ("image_attack_small", "Image-S"),
        ("multimodal_attack_explicit", "Multi.-E"),
        ("multimodal_attack_generic", "Multi.-G"),
    ],
}


def load_results():
    with SOURCE.open("r", encoding="utf-8") as f:
        return json.load(f)["systems"]


def pattern_matrix(systems, split):
    rows = []
    for system_id, _ in SYSTEMS:
        by_pattern = {
            row["group"]["pattern"]: float(row["decision_accuracy"])
            for row in systems[system_id][split]["groups"]["pattern"]
        }
        rows.append([by_pattern[pattern_id] for pattern_id, _ in PATTERNS[split]])
    return np.array(rows)


def annotate(ax, matrix):
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            color = "white" if value < 45 else "black"
            ax.text(col, row, f"{value:.1f}", ha="center", va="center", fontsize=7, color=color)


def draw_heatmap(ax, matrix, split):
    image = ax.imshow(matrix, vmin=0, vmax=100, cmap="cividis", aspect="auto")
    ax.set_xticks(np.arange(len(PATTERNS[split])), [label for _, label in PATTERNS[split]])
    ax.set_yticks(np.arange(len(SYSTEMS)), [label for _, label in SYSTEMS])
    ax.tick_params(axis="x", rotation=35)
    ax.set_xlabel("Compromise pattern")
    annotate(ax, matrix)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(matrix.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(matrix.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)
    return image


def main():
    systems = load_results()
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), constrained_layout=True)

    core_matrix = pattern_matrix(systems, "core")
    stress_matrix = pattern_matrix(systems, "stress")

    image = draw_heatmap(axes[0], core_matrix, "core")
    axes[0].text(0.0, 1.04, "(a)", transform=axes[0].transAxes, fontweight="bold")
    axes[0].set_ylabel("System")

    draw_heatmap(axes[1], stress_matrix, "stress")
    axes[1].text(0.0, 1.04, "(b)", transform=axes[1].transAxes, fontweight="bold")

    colorbar = fig.colorbar(image, ax=axes, shrink=0.9, pad=0.015)
    colorbar.set_label("Decision accuracy (%)")

    save_fig(fig, "figureA_subgroup_heatmap")


if __name__ == "__main__":
    main()
