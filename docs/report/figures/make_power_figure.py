"""Figure for docs/sim_power_extra.md: power of the paired DeLong test (RQ2, subtype-mediated vs direct prediction).
Numbers are the SYNTHETIC simulation results in docs/sim_power_extra.md (src/pipelines/sim_power_extra.py, 500
cohorts per point); nothing here reads data or results folders. Run from the repo root:

    python docs/report/figures/make_power_figure.py      # writes fig_paired_power.pdf / .png next to this file
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"     # categorical slots 1-3 (validated, light surface)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddcd8"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})

DIFFS = [0.0, 0.05, 0.075, 0.10, 0.15]                  # true AUC difference (direct minus subtype)
POWER = {   # (reference AUC, rho): power % at DIFFS, from docs/sim_power_extra.md section 2
    (0.625, 0.3): [5.2, 21.6, 44.6, 63.8, 94.6], (0.625, 0.5): [4.0, 27.8, 50.2, 78.0, 97.2],
    (0.625, 0.7): [5.2, 40.2, 74.8, 94.8, 100.0],
    (0.76, 0.3): [5.2, 26.6, 51.2, 71.8, 98.0], (0.76, 0.5): [5.0, 34.0, 62.8, 85.0, 99.0],
    (0.76, 0.7): [4.8, 49.6, 81.2, 97.8, 100.0],
}
OBSERVED = {0.625: 0.074, 0.76: 0.080}                    # run 8: direct minus subtype, pooled out-of-fold AUC
STYLE = {0.3: (BLUE, "o"), 0.5: (ORANGE, "s"), 0.7: (AQUA, "^")}


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, (ref, title) in zip(axes, [(0.625, "Baseline features (direct AUC 0.625)"),
                                       (0.76, "Baseline + year 1 (direct AUC 0.76)")]):
        ax.axhline(80, color=GRID, lw=1, zorder=0)
        ax.text(0.152, 80, "80 %", color=INK2, va="bottom", ha="right", fontsize=8)
        ax.axvline(OBSERVED[ref], color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=0)
        ax.text(OBSERVED[ref] + 0.002, 3, f"run 8: {OBSERVED[ref]:.3f}", color=INK2, fontsize=8)
        for rho, (color, marker) in STYLE.items():
            y = POWER[(ref, rho)]
            ax.plot(DIFFS, y, color=color, lw=2, marker=marker, ms=5, mec="white", mew=1, label=f"ρ = {rho}")
        ax.set_title(title, loc="left")
        ax.set_xlabel("true AUC difference, direct − subtype")
        ax.set_xticks(DIFFS)
        ax.set_xticklabels(["0", ".05", ".075", ".10", ".15"])
        ax.set_ylim(0, 102)
        ax.grid(axis="y", color=GRID, lw=0.5)
    axes[0].set_ylabel("power of the paired DeLong test (%)")
    axes[0].legend(title="score correlation", frameon=False, loc="upper left", fontsize=8, title_fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_paired_power.pdf")
    fig.savefig(OUT / "fig_paired_power.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
