"""Forest plot of women-minus-men gaps in the Hahnel and expanded cohorts (aggregate numbers only).

Numbers are copied from docs/experiment_log.md: runs 4 and 11/12a (Hahnel cohort) and runs 21 and 24 (expanded).
Writes fig_gaps_two_cohorts.pdf and .png next to this script.
"""
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, ORANGE = "#257de0", "#f47230"       # categorical slots 1 and 2 (validated, light surface)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

# (label, (estimate, lower, upper) Hahnel cohort, (estimate, lower, upper) expanded cohort)
ROWS = [
    ("Subtype from the full-cohort fit", None, None),
    ("Stability across 20 seeds", (0.012, -0.002, 0.025), (0.004, -0.007, 0.014)),
    ("Subtype predicted from baseline", (-0.149, -0.273, -0.022), (-0.049, -0.131, 0.033)),
    ("Subtype predicted from baseline + year 1", (-0.127, -0.245, -0.009), (-0.008, -0.083, 0.061)),
    ("Real later decline, held-out patients", None, None),
    ("Subtype probability, baseline", (0.045, -0.112, 0.195), (-0.054, -0.151, 0.049)),
    ("Subtype probability, baseline + year 1", (0.077, -0.073, 0.211), (-0.018, -0.113, 0.072)),
    ("Direct prediction, baseline", (-0.028, -0.180, 0.127), (-0.041, -0.147, 0.069)),
    ("Direct prediction, baseline + year 1", (0.097, -0.047, 0.219), (0.056, -0.025, 0.134)),
]


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK, "axes.labelcolor": INK2})
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.axvspan(-0.10, 0.10, color="#f1f1f1", zorder=0)
    ax.axvline(0, color="#bdbdbd", lw=0.8, zorder=1)
    for x in (-0.10, 0.10):
        ax.axvline(x, color="#9c9c9c", lw=0.8, ls=(0, (3, 2)), zorder=1)

    labels, ys = [], []
    y = 0
    for label, h, e in ROWS:
        if h is None:                                  # group heading
            ax.text(-0.30, y, label, fontsize=8.5, fontweight="bold", color=INK, va="center", ha="left",
                    transform=ax.transData)
            y -= 1
            continue
        labels.append(label)
        ys.append(y)
        for (est, lo, hi), dy, color, marker in ((h, 0.17, BLUE, "o"), (e, -0.17, ORANGE, "s")):
            ax.plot([lo, hi], [y + dy, y + dy], color=color, lw=2, solid_capstyle="round", zorder=3)
            ax.plot(est, y + dy, marker=marker, ms=6.5, color=color, mec="white", mew=1.2, zorder=4)
        y -= 1

    ax.set_yticks(ys, labels)
    ax.set_ylim(y + 0.4, 0.6)
    ax.set_xlim(-0.30, 0.25)
    ax.set_xticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2])
    ax.set_xlabel("Women minus men (stability share or AUC), 95 % bootstrap interval")
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.text(0.0, 0.62, "±0.10 margin", fontsize=7.5, color=INK2, ha="center", va="bottom")
    handles = [plt.Line2D([], [], color=BLUE, marker="o", lw=2, mec="white", label="Hähnel cohort (135 women)"),
               plt.Line2D([], [], color=ORANGE, marker="s", lw=2, mec="white", label="Expanded cohort (358 women)")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False,
              fontsize=8, handlelength=1.8, borderaxespad=0)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_gaps_two_cohorts.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
