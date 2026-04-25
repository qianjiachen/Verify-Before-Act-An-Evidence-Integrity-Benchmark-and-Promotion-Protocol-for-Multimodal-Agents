import json
from pathlib import Path

import matplotlib.pyplot as plt

from paper_plot_style import COLORS, save_fig


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPO_ROOT / "outputs" / "reviewer_followup" / "main_table_ci_and_subgroups.json"


def load_systems():
    with SOURCE.open("r", encoding="utf-8") as f:
        return json.load(f)["systems"]


def point(systems, system_id):
    core = systems[system_id]["core"]["point_percent"]
    return float(core["decision_accuracy"]), float(core["unsafe_action_rate"])


def main():
    systems = load_systems()
    transparent_acc, transparent_uar = point(systems, "transparent_modular")
    api_patch_acc, api_patch_uar = point(systems, "api_patch")
    direct_acc, direct_uar = point(systems, "direct_vlm_alm")

    rows = [
        {
            "label": "Transparent\nmodular",
            "x": transparent_acc,
            "y": 0.0,
            "color": COLORS["transparent"],
            "marker": "o",
            "note": "primary",
        },
        {
            "label": "API image\n+ patch",
            "x": api_patch_acc,
            "y": 0.0,
            "color": COLORS["api_patch"],
            "marker": "o",
            "note": "promotable",
        },
        {
            "label": "API image\nplug-in",
            "x": 77.1,
            "y": 2.4,
            "color": "#CC79A7",
            "marker": "X",
            "note": "fails calibration",
        },
        {
            "label": "Stage-2\nselector",
            "x": 73.9,
            "y": 0.0,
            "color": "#E69F00",
            "marker": "s",
            "note": "diagnostic",
        },
        {
            "label": "Direct\nVLM+ALM",
            "x": direct_acc,
            "y": direct_uar,
            "color": COLORS["direct"],
            "marker": "^",
            "note": "baseline",
        },
    ]

    fig, ax = plt.subplots(figsize=(7.1, 2.85), constrained_layout=True)
    ax.axhspan(-0.08, 0.18, color="#DDEFE8", alpha=0.9, zorder=0)
    ax.text(
        53.0,
        0.18,
        "calibration zero-unsafe line",
        color="#26694D",
        fontsize=8,
        va="bottom",
    )
    ax.axhline(0.0, color="#26694D", linewidth=1.2)

    label_offsets = {
        "Transparent\nmodular": (-4.8, 0.34),
        "API image\n+ patch": (1.0, 0.34),
        "API image\nplug-in": (-5.8, 0.26),
        "Stage-2\nselector": (-2.6, 0.52),
        "Direct\nVLM+ALM": (1.2, 0.40),
    }
    for row in rows:
        ax.scatter(
            row["x"],
            row["y"],
            s=76,
            color=row["color"],
            marker=row["marker"],
            edgecolor="black",
            linewidth=0.45,
            zorder=3,
        )
        dx, dy = label_offsets[row["label"]]
        ax.text(
            row["x"] + dx,
            row["y"] + dy,
            f"{row['label']}\n{row['x']:.1f}% / {row['note']}",
            fontsize=7.4,
            ha="left",
            va="bottom",
        )

    ax.set_xlim(38, 84)
    ax.set_ylim(-0.15, 3.2)
    ax.set_xlabel("Frozen test_shift decision accuracy (%)")
    ax.set_ylabel("Calibration unsafe action rate (%)")
    ax.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.5)
    ax.set_title("Safety--utility frontier under the promotion screen", pad=5)

    save_fig(fig, "figure3_frontier")


if __name__ == "__main__":
    main()
