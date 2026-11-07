"""Figures for the midterm progress report, built from the AGGREGATE numbers in docs/rq1_results.md
(6 November 2026). Nothing here reads the data or results folders. Run from the repo root:

    python docs/report/figures/make_figures.py        # writes PDF + PNG next to this file
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"   # categorical slots 1-3, 7
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#dddcd8", "#fcfcfb"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 1. pipeline diagram ------------------
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")

    def box(x, y, w, h, text, fc="white", ec=INK2, fs=8.2, bold_first=True):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=0.9))
        lines = text.split("\n")
        y0 = y + h / 2 + 0.55 * (len(lines) - 1) * 2.1
        for i, line in enumerate(lines):
            ax.text(x + w / 2, y0 - i * 4.2, line, ha="center", va="center", fontsize=fs,
                    fontweight="bold" if (i == 0 and bold_first) else "normal", color=INK)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.9, color=INK2))

    # main row: 5 boxes of width 18, gap 2.5
    main = [(1, "PPMI tables\n03 Nov 2026 cut"), (21.5, "Cohort\n402 patients\n(Hähnel's rules)"),
            (42, "LTJMM\ncommon disease\ntimescale"), (62.5, "VaDER\nK by prediction\nstrength, 20 runs"),
            (83, "Subtypes\nfast / slow")]
    for x, t in main:
        box(x, 22, 17, 14, t, fs=7.3)
    for x, _ in main[:-1]:
        arrow(x + 17.4, 29, x + 20.1, 29)
    # outputs row: 3 boxes of width 30, gap 3
    outs = [(2, "RQ1: reproduction\nK, sizes, sex mix, AUC", BLUE),
            (35, "RQ1: reliability by sex\nstability, prediction, ±0.10", BLUE),
            (68, "RQ2: cross-fitted prognosis\nheld-out patients, raw decline", VIOLET)]
    for x, t, c in outs:
        box(x, 3, 30, 11, t, fc="white", ec=c, fs=7.3)
    arrow(91.5, 21.6, 17, 14.6); arrow(91.5, 21.6, 50, 14.6); arrow(91.5, 21.6, 83, 14.6)
    ax.text(85, 38.6, "Full-cohort fit (as in Hähnel et al. 2024)", ha="right", va="center", fontsize=7.5, color=INK2)
    ax.text(1, 38.6, "One pipeline, used two ways", ha="left", va="center", fontsize=8, color=INK, fontweight="bold")
    save(fig, "fig_pipeline")


# ---------------------------------------------------------------- 2. cohort flow ----------------------
def fig_cohort_flow():
    steps = [("Participants in the download", 9451), ("Parkinson's disease cohort", 2270),
             ("Has a baseline visit", 1800), ("Baseline in 2010–2013", 432),
             ("Diagnosis ≤ 2 y before baseline", 420), ("Hoehn & Yahr ≤ 2 at baseline", 418),
             ("Untreated; age > 30; sex known", 418), ("≥ 2 visits with data", 402)]
    fig, ax = plt.subplots(figsize=(4.8, 4.3))
    ax.set_xlim(0, 100); ax.set_ylim(-4, 100); ax.axis("off")
    n = len(steps); top, bottom = 96, 8
    ys = np.linspace(top, bottom, n)
    bw, bh = 64, 7.0
    for i, (label, cnt) in enumerate(steps):
        y = ys[i]
        last = i == n - 1
        ax.add_patch(FancyBboxPatch((2, y - bh / 2), bw, bh, boxstyle="round,pad=0.3,rounding_size=1",
                                    fc=(BLUE if last else "white"), ec=(BLUE if last else INK2), lw=0.9))
        ax.text(4, y, label, ha="left", va="center", fontsize=7.2, color=("white" if last else INK))
        ax.text(2 + bw - 2, y, f"{cnt:,}", ha="right", va="center", fontsize=8, fontweight="bold",
                color=("white" if last else INK))
        if i < n - 1:
            excl = cnt - steps[i + 1][1]
            ax.add_patch(FancyArrowPatch((34, y - bh / 2 - 0.3), (34, ys[i + 1] + bh / 2 + 0.3),
                                         arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK2))
            ax.text(2 + bw + 4, (y + ys[i + 1]) / 2, f"− {excl:,} excluded", ha="left", va="center",
                    fontsize=7.0, color=INK2)
    ax.text(2 + bw / 2, bottom - 7.5, "135 women · 267 men   (Hähnel et al.: 409 patients)", ha="center",
            va="center", fontsize=7.2, color=INK2)
    save(fig, "fig_cohort_flow")


# ---------------------------------------------------------------- 3. reproduction ---------------------
def fig_reproduction():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.5})
    ours, ref, srch = BLUE, ORANGE, AQUA

    # (a) fast fraction
    ax = axes[0]
    vals = [("ours\nfull fit", 39.3, ours), ("Hähnel\net al.", 18.1, ref), ("ours\nsearch,\nK=3 top", 14.9, srch)]
    for i, (lab, v, c) in enumerate(vals):
        ax.bar(i, v, width=0.58, color=c, edgecolor="white", linewidth=0)
        ax.text(i, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, color=INK)
    ax.axhspan(10, 30, color=GRID, alpha=0.45, lw=0, zorder=0)
    ax.text(2.6, 30.8, "pre-set\ncriterion\n10–30%", ha="right", va="bottom", fontsize=6.4, color=INK2)
    ax.set_xticks(range(3)); ax.set_xticklabels([v[0] for v in vals], fontsize=6.8)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, 48); ax.set_ylabel("Fast subtype, % of patients"); ax.set_title("(a) Fast-subtype size", loc="left")

    # (b) men in each subtype
    ax = axes[1]
    x = np.arange(2); w = 0.36
    ax.bar(x - w / 2, [69.6, 64.3], w, color=ours, label="Ours (full fit)", edgecolor="white", linewidth=0)
    ax.bar(x + w / 2, [73.0, 65.4], w, color=ref, label="Hähnel et al.", edgecolor="white", linewidth=0)
    for xi, v in zip(x - w / 2, [69.6, 64.3]):
        ax.text(xi, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, color=INK)
    for xi, v in zip(x + w / 2, [73.0, 65.4]):
        ax.text(xi, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["fast subtype", "slow subtype"], fontsize=7.6)
    ax.set_ylim(50, 90); ax.set_yticks(range(50, 81, 10)); ax.set_ylabel("Men, %"); ax.set_title("(b) Sex composition", loc="left")
    ax.legend(frameon=False, fontsize=7, loc="upper right", borderaxespad=0)   # headroom above 80 keeps it off the bars

    # (c) AUC
    ax = axes[2]
    x = np.arange(2); w = 0.4
    ax.bar(x - w / 2, [0.685, 0.728], w, color=ours, label="Ours, logistic", edgecolor="white", linewidth=0)
    ax.errorbar(x - w / 2, [0.685, 0.728], yerr=[0.055, 0.048], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2)
    ax.bar(x + w / 2, [0.68, 0.79], w, color=ref, label="Hähnel, best of 3 models", edgecolor="white", linewidth=0)
    # value labels sit at the foot of the bars, so the error bars cannot cross them
    for xi, v in zip(np.r_[x - w / 2, x + w / 2], [0.685, 0.728, 0.68, 0.79]):
        ax.text(xi, 0.415, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, color="white", fontweight="bold")
    ax.axhline(0.5, color=INK, lw=0.7, ls=":", label="chance")   # named in the legend, not on the bars
    ax.set_xticks(x); ax.set_xticklabels(["baseline", "baseline\n+ 1 visit"], fontsize=7.6)
    ax.set_xlim(-0.55, 1.55); ax.set_ylim(0.4, 1.0); ax.set_ylabel("AUC, subtype from early visits"); ax.set_title("(c) Predictability", loc="left")
    ax.legend(frameon=False, fontsize=6.8, loc="upper left", borderaxespad=0)
    save(fig, "fig_reproduction")


# ---------------------------------------------------------------- 4. by-sex gaps (forest) -------------
def fig_sex_gaps():
    rows = [  # (group, label, est, lo, hi)
        ("Stability", "full fit", 0.012, -0.002, 0.025),
        ("Stability", "light fit", 0.011, -0.003, 0.025),
        ("Stability", "search (K = 3)", 0.000, -0.028, 0.027),
        ("Baseline AUC", "full fit, logistic", -0.149, -0.273, -0.022),
        ("Baseline AUC", "light fit, logistic", -0.122, -0.244, -0.000),
        ("Baseline AUC", "light fit, random forest", -0.123, -0.237, -0.005),
        ("Baseline AUC", "search (K = 3), logistic", -0.226, -0.397, -0.053),
        ("Baseline + 1 visit AUC", "full fit, logistic", -0.127, -0.245, -0.009),
        ("Baseline + 1 visit AUC", "light fit, logistic", -0.106, -0.224, 0.013),
        ("Baseline + 1 visit AUC", "light fit, random forest", -0.101, -0.217, 0.016),
        ("Baseline + 1 visit AUC", "search (K = 3), logistic", -0.058, -0.265, 0.127),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    y = 0; ys, labels, groups = [], [], []
    for g, lab, est, lo, hi in rows:
        if not groups or groups[-1][0] != g:
            y -= 1.0
            groups.append((g, y))
        y -= 1
        ys.append(y); labels.append(lab)
        v = "equal" if (-0.1 <= lo and hi <= 0.1) else ("different" if (lo > 0.1 or hi < -0.1) else "inconclusive")
        c = BLUE if lab.startswith("full") else INK2
        ax.plot([lo, hi], [y, y], color=c, lw=1.6, solid_capstyle="butt")
        ax.plot(est, y, "o", color=c, ms=5.5, mec="white", mew=0.8)
        ax.text(0.33, y, v, ha="left", va="center", fontsize=7.6, color=(BLUE if v == "equal" else INK))
    ax.axvspan(-0.10, 0.10, color=GRID, alpha=0.5, lw=0, zorder=0)
    ax.axvline(0, color=INK2, lw=0.6)
    for g, gy in groups:
        ax.text(-0.44, gy, g, ha="left", va="center", fontsize=8.2, fontweight="bold", color=INK)
    ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=7.6)
    ax.set_xlim(-0.44, 0.44); ax.set_ylim(y - 0.8, 0.2)
    ax.set_xlabel("Gap, women − men (95 % bootstrap interval); shaded band = ±0.10 margin")
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.text(0.33, 0.0, "verdict", ha="left", va="center", fontsize=7.6, color=INK2, style="italic")
    save(fig, "fig_sex_gaps")


# ---------------------------------------------------------------- 5. subtype trajectories --------------
def fig_trajectories():
    outcomes = [("MDS-UPDRS I", 4.01, 1.36), ("MDS-UPDRS II", 3.68, 1.03), ("MDS-UPDRS III", 3.37, 1.47),
                ("MDS-UPDRS IV", 2.50, 1.56), ("PIGD", 2.88, 0.63), ("MoCA (inverted)", 2.16, -0.05),
                ("SCOPA-AUT", 3.94, 1.72)]
    t = np.array([-10, 0, 10])
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.4), sharex=True, sharey=True, gridspec_kw={"wspace": 0.25, "hspace": 0.5})
    axes = axes.ravel()
    for ax, (name, fast, slow) in zip(axes, outcomes):
        ax.plot(t, np.array([0, 0.5, 1]) * slow, color=BLUE, lw=2, marker="o", ms=4, mec="white", mew=0.8, label="slow")
        ax.plot(t, np.array([0, 0.5, 1]) * fast, color=ORANGE, lw=2, marker="o", ms=4, mec="white", mew=0.8, label="fast")
        ax.set_title(name, loc="left", fontsize=8.4)
        ax.set_xticks(t); ax.set_xticklabels(["−10", "0", "+10"], fontsize=7.4)
        ax.tick_params(axis="y", labelsize=7.4); ax.grid(axis="y", color=GRID, lw=0.5)
        fmt = lambda v: (f"{v:.2f}" if abs(v) < 0.5 else f"{v:.1f}").replace("-", "−")
        ax.text(10.7, fast, fmt(fast), fontsize=6.8, color=ORANGE, va="center", ha="left")
        ax.text(10.7, slow, fmt(slow), fontsize=6.8, color=BLUE, va="center", ha="left")
    axes[-1].axis("off")
    axes[-1].legend(*axes[0].get_legend_handles_labels(), loc="center", frameon=False, fontsize=8.5, title="subtype", title_fontsize=8.5)
    axes[5].set_xlabel("years on the common timescale (−10 = earliest latent time, the reference)", fontsize=7.4)
    axes[0].set_ylabel("progression score (SD units)", fontsize=7.4); axes[4].set_ylabel("progression score (SD units)", fontsize=7.4)
    axes[0].set_xlim(-11, 13); axes[0].set_ylim(-0.4, 4.6)
    save(fig, "fig_trajectories")


# ---------------------------------------------------------------- 6. prediction strength ---------------
def fig_prediction_strength():
    ks = [2, 3, 4, 5]
    runs = [("Published settings (full fit)", [0.725, 0.565, 0.535, 0.432], [0.510, 0.350, 0.249, 0.201], [0, 0, 0, 2]),
            ("Searched settings (light fit)", [0.648, 0.573, 0.486, 0.472], [0.679, 0.392, 0.293, 0.240], [0, 0, 11, 14])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (title, ps, null, failed) in zip(axes, runs):
        ax.plot(ks, ps, color=BLUE, lw=2, marker="o", ms=5, mec="white", mew=0.8, label="prediction strength")
        ax.plot(ks, null, color=INK2, lw=1.4, ls="--", marker="o", ms=4, mec="white", mew=0.8, label="random subtyping (null)")
        for k, p, f in zip(ks, ps, failed):
            if f:
                ax.text(k, p + 0.03, f"{f}/20 splits\nfailed", ha="center", va="bottom", fontsize=6.4, color=INK2)
        chosen = 2 if "Published" in title else 3
        ax.annotate("chosen K", xy=(chosen, ps[chosen - 2]), xytext=(chosen + 0.35, ps[chosen - 2] + 0.12),
                    fontsize=7.2, color=INK, arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK2))
        ax.set_title(title, loc="left"); ax.set_xticks(ks); ax.set_xlabel("number of subtypes K")
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_ylim(0.1, 0.9)
    axes[0].set_ylabel("prediction strength (mean of 20 splits)")
    axes[1].legend(frameon=False, fontsize=7.4, loc="upper right")
    save(fig, "fig_prediction_strength")


if __name__ == "__main__":
    fig_pipeline(); fig_cohort_flow(); fig_reproduction(); fig_sex_gaps(); fig_trajectories(); fig_prediction_strength()
    print("wrote", sorted(p.name for p in OUT.glob("fig_*")))
