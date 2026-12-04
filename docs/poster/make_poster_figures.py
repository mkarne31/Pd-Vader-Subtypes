"""Poster figures (Figures 1, 2, 4, 5, 6, 7, 8), built from AGGREGATE numbers only.

Nothing here reads the PPMI data folder. Numbers are copied from the repo's own write-ups:
  docs/experiment_log.md   run 21 (RQ1, expanded cohort), 22 (RQ3), 24 (RQ2 prognosis), 25 (fast share by sex)
  docs/report/final/sec/040experiment.tex   tables tab:cohorts, tab:sex, tab:rq2, tab:rq3

Figure 4 (subtype trajectories, expanded cohort) needs the 7-row aggregate table `subtype_trajectories.csv`
that rq1_reproduce writes into the results folder (mean score per subtype and outcome; no patient rows).
Run this yourself in a plain terminal, from the repo root:

    python docs/poster/make_poster_figures.py \
        --trajectories "$PPMI_RESULTS_DIR"/rq1_light_expanded/subtype_trajectories.csv

Without --trajectories, Figure 4 is drawn for the Hähnel cohort (402 patients, light fit; docs/rq1_results.md)
and saved as fig4_trajectories_hahnel_cohort, so it cannot be mistaken for the expanded-cohort figure.

Writes PDF (vector, editable text) and PNG (300 dpi) of each figure to docs/poster/figures/.

Colours (one mapping for the whole poster, checked with a colour-vision-deficiency validator):
  fast subtype orange, slow subtype grey; women blue, men aqua.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Patch
from matplotlib.path import Path as MPath
from matplotlib.ticker import FixedLocator, NullLocator
from matplotlib.transforms import blended_transform_factory

OUT = Path(__file__).resolve().parent / "figures"

# ---------------------------------------------------------------- palette and type --------------------
WOMEN = "#257de0"    # categorical slot 1 (blue)
FAST = "#f47230"     # categorical slot 2 (orange)
MEN = "#00b894"      # categorical slot 3 (aqua)
SLOW = "#8f8f8f"     # neutral reference group
INK, INK2, INK3 = "#191919", "#666666", "#9c9c9c"
GRID, AXIS, BAND = "#e7e7e7", "#c2c2c2", "#efefef"
ON_DARK, ON_LIGHT = "#ffffff", "#0b0b0b"   # label inside a fill: white on blue, near-black on aqua/orange

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 6, "ytick.major.pad": 6,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "svg.fonttype": "none",
})


def save(fig, name, tight=True):
    """tight=False keeps the exact figure size, for figures drawn to fit a fixed poster slot."""
    OUT.mkdir(parents=True, exist_ok=True)
    crop = {"bbox_inches": "tight", "pad_inches": 0.08} if tight else {}
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(OUT / f"{name}.{ext}", **crop, **kw)
    plt.close(fig)
    print("wrote", OUT.relative_to(Path.cwd()) if OUT.is_relative_to(Path.cwd()) else OUT, name + ".{pdf,png}")


def fmt_signed(v, nd=3):
    return f"{v:+.{nd}f}".replace("-", "−")


def fmt(v, nd=3):
    return f"{v:.{nd}f}".replace("-", "−")


# ---------------------------------------------------------------- rounded marks -----------------------
def data_per_pt(ax):
    """Data units per typographic point along x and y. Axes position and limits must be final."""
    pos = ax.get_position()
    w_pt = pos.width * ax.figure.get_figwidth() * 72
    h_pt = pos.height * ax.figure.get_figheight() * 72
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return abs(x1 - x0) / w_pt, abs(y1 - y0) / h_pt


def rounded_rect(ax, x0, x1, y0, y1, color, corners, r_pt=3.0, zorder=3):
    """Filled rectangle with the named corners ('bl', 'br', 'tr', 'tl') rounded by r_pt points."""
    dx, dy = data_per_pt(ax)
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    rx, ry = min(r_pt * dx, (x1 - x0) / 2), min(r_pt * dy, (y1 - y0) / 2)
    verts, codes = [], []

    def move(p):
        verts.append(p); codes.append(MPath.MOVETO)

    def line(p):
        verts.append(p); codes.append(MPath.LINETO)

    def curve(ctrl, end):
        verts.extend([ctrl, end]); codes.extend([MPath.CURVE3, MPath.CURVE3])

    move((x0 + rx, y0) if "bl" in corners else (x0, y0))
    if "br" in corners:
        line((x1 - rx, y0)); curve((x1, y0), (x1, y0 + ry))
    else:
        line((x1, y0))
    if "tr" in corners:
        line((x1, y1 - ry)); curve((x1, y1), (x1 - rx, y1))
    else:
        line((x1, y1))
    if "tl" in corners:
        line((x0 + rx, y1)); curve((x0, y1), (x0, y1 - ry))
    else:
        line((x0, y1))
    if "bl" in corners:
        line((x0, y0 + ry)); curve((x0, y0), (x0 + rx, y0))
    else:
        line((x0, y0))
    verts.append((0, 0)); codes.append(MPath.CLOSEPOLY)
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", zorder=zorder))


def column(ax, x, width, base, value, color, r_pt=3.0):
    """A column from `base` to `value`: rounded at the data end, square at the baseline."""
    corners = ("tl", "tr") if value >= base else ("bl", "br")
    rounded_rect(ax, x - width / 2, x + width / 2, base, value, color, corners, r_pt)


def gap_x(ax, pts=2.0):
    """A surface gap of `pts` points, in x data units."""
    return pts * data_per_pt(ax)[0]


# ================================================================ Figure 1: cohort by sex ===============
def fig1_cohort_by_sex():
    # Expanded cohort: 358 women / 697 men (tab:cohorts). Fast subtype: 315 patients, women 24.6 % of 358
    # = 88 and men 32.6 % of 697 = 227 (run 21; 227 / 315 = 72.1 % men, as reported).
    rows = [("Expanded cohort", "1,055 patients", 358, 697),
            ("Fast subtype", "315 patients", 88, 227)]
    fig = plt.figure(figsize=(10, 2.2))
    ax = fig.add_axes([0.25, 0.04, 0.73, 0.78])
    ax.set_xlim(0, 100); ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.axis("off")
    g = gap_x(ax, 2.0)
    h = 0.30                                   # half-height of the bar, data units
    for i, (name, n_text, w, m) in enumerate(rows):
        y = len(rows) - 1 - i
        pw = 100 * w / (w + m)
        rounded_rect(ax, 0, pw - g / 2, y - h, y + h, WOMEN, ("bl", "br", "tr", "tl"), r_pt=4)
        rounded_rect(ax, pw + g / 2, 100, y - h, y + h, MEN, ("bl", "br", "tr", "tl"), r_pt=4)
        ax.text(1.4, y, f"{w} women · {pw:.0f}%", ha="left", va="center", fontsize=13,
                fontweight="bold", color=ON_DARK)
        ax.text(pw + g / 2 + 1.4, y, f"{m} men · {100 - pw:.0f}%", ha="left", va="center", fontsize=13,
                fontweight="bold", color=ON_LIGHT)
        ax.text(-2, y + 0.11, name, ha="right", va="center", fontsize=14, fontweight="bold", color=INK)
        ax.text(-2, y - 0.19, n_text, ha="right", va="center", fontsize=12, color=INK2)
    handles = [Patch(color=WOMEN, label="Women"), Patch(color=MEN, label="Men")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.25, 1.0), ncol=2, frameon=False,
               fontsize=12, handlelength=1.0, handleheight=1.0, columnspacing=1.4, borderaxespad=0)
    save(fig, "fig1_cohort_by_sex")


# ================================================================ Figure 2: pipeline ===================
# Schematic only: the small plots inside the boxes are drawn shapes, not data.
P_SHADES = ["#2b2b2b", "#6f6f6f", "#ababab"]      # three example patients (schematic)
CELL_RAMP = ["#ffffff", "#d9d9d9", "#9c9c9c"]     # score grid rows: -10 (all zero), 0, +10 years


def fig2_pipeline():
    W, H = 196, 84                             # 1 unit = 0.1 inch, so shapes are not distorted
    fig = plt.figure(figsize=(W / 10, H / 10))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    def rbox(x, y, w, h, fc="white", ec=INK2, lw=1.1, r=1.6, z=2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc=fc, ec=ec, lw=lw, zorder=z))

    def text(x, y, s, size=10.5, color=INK2, ha="left", va="top", weight="normal", **kw):
        ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=5,
                linespacing=1.3, **kw)

    def arrow(p0, p1, color=INK2, lw=1.4):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=15, lw=lw, color=color,
                                     shrinkA=0, shrinkB=0, zorder=4))

    def panel(x, y, w, h, title, sub):
        rbox(x, y, w, h)
        text(x + 1.6, y + h - 1.6, title, size=14, color=INK, weight="bold")
        text(x + 1.6, y + h - 4.6, sub, size=10.5)

    def output(x, y, w, s, h=6.2):
        rbox(x + 1.0, y + 1.0, w - 2.0, h, fc="#f1f1f1", ec="none", r=1.0, z=3)
        text(x + 2.2, y + 1.0 + h / 2, "OUT", size=9.5, color=INK, weight="bold", va="center")
        text(x + 7.0, y + 1.0 + h / 2, s, size=10.5, color=INK, va="center")

    def chip(x, y, color, label, size=10.5):
        ax.add_patch(FancyBboxPatch((x, y - 0.8), 1.6, 1.6, boxstyle="round,pad=0,rounding_size=0.35",
                                    fc=color, ec="none", zorder=5))
        text(x + 2.3, y, label, size=size, color=INK, va="center")

    def grid(x, y, cell, label=None, rows=3, cols=7):
        """A rows x cols score grid (rows = disease times -10, 0, +10 y; columns = the 7 outcomes)."""
        for r in range(rows):
            for c in range(cols):
                ax.add_patch(plt.Rectangle((x + c * cell, y + (rows - 1 - r) * cell), cell, cell,
                                           fc=CELL_RAMP[r], ec=INK3, lw=0.5, zorder=5))
        if label:
            text(x + cols * cell / 2, y - 0.5, label, size=9.5, ha="center")

    top_y, top_h = 25, 50
    bot_y, bot_h = 2, 16
    text(2, top_y + top_h + 4.6, "Full-cohort fit, as in Hähnel et al. (2024)", size=13, color=INK,
         weight="bold", va="center")

    # ---- 1. PPMI visits ---------------------------------------------------------------------------
    x1, w1 = 2, 32
    panel(x1, top_y, w1, top_h, "PPMI visits", "1,055 patients (358 women)")
    visits = [[0.2, 1, 2, 3, 4, 5, 6, 7.4], [0.4, 1.4, 2.4, 3.4], [0.1, 1.1, 2.1, 4.1, 5.1]]
    missing = {(0, 3): {5}, (0, 6): {2, 3}, (1, 1): {1}, (2, 3): {0, 4, 6}, (2, 0): {6}}
    gx0, gx1, s, gap = x1 + 9.0, x1 + w1 - 2.0, 0.72, 0.13
    row_y = [top_y + 36.0, top_y + 28.4, top_y + 20.8]
    for p, (vs, ry) in enumerate(zip(visits, row_y)):
        text(x1 + 1.6, ry + 3.0, f"patient {p + 1}", size=9.5, va="center")
        for v_i, t in enumerate(vs):
            cx = gx0 + t / 8 * (gx1 - gx0 - s)
            for k in range(7):
                miss = k in missing.get((p, v_i), set())
                ax.add_patch(plt.Rectangle((cx, ry + (6 - k) * (s + gap)), s, s,
                                           fc="white" if miss else P_SHADES[p],
                                           ec=INK3 if miss else "none", lw=0.5, zorder=5))
    ax.plot([gx0, gx1], [top_y + 18.8, top_y + 18.8], color=AXIS, lw=0.9, zorder=4)
    text((gx0 + gx1) / 2, top_y + 18.2, "years since diagnosis →", size=9.5, ha="center")
    text(x1 + 1.6, top_y + 14.6, "Each column = one visit with 7 scores:\nMDS-UPDRS I–IV, PIGD, MoCA,\n"
         "SCOPA-AUT (white = missing)", size=10.5)
    output(x1, top_y, w1, "48,548 scores, irregular\nvisits, gaps allowed")

    # ---- 2. LTJMM ---------------------------------------------------------------------------------
    x2, w2 = 38, 42
    panel(x2, top_y, w2, top_h, "LTJMM", "Bayesian latent-time mixed-effects model")
    fy, fh, fw = top_y + 29.5, 11.5, 15.5
    frames = [(x2 + 2.5, "time since diagnosis"), (x2 + 2.5 + fw + 5.5, "common disease timescale")]
    for fx, lab in frames:
        ax.plot([fx, fx, fx + fw], [fy + fh, fy, fy], color=AXIS, lw=0.9, zorder=4)
        text(fx + fw / 2, fy - 0.5, lab, size=9.5, ha="center")
    levels = [0.25, 1.0, 1.75]                 # same slope, different stage at diagnosis
    shifts = [0.0, 3.75, 7.5]                  # delta_i that lines them up
    tx = lambda fx, t: fx + 0.6 + t / 12.0 * (fw - 1.2)
    ty = lambda v: fy + 0.6 + v / 2.7 * (fh - 1.2)
    fxL, fxR = frames[0][0], frames[1][0]
    ax.plot([tx(fxR, 0), tx(fxR, 11.5)], [ty(0.25), ty(0.25 + 0.2 * 11.5)], color="#e6e6e6", lw=7,
            solid_capstyle="round", zorder=4)
    for p, (lv, sh) in enumerate(zip(levels, shifts)):
        ts = [0, 1.3, 2.6, 3.9]
        for fx, off in ((fxL, 0.0), (fxR, sh)):
            xs = [tx(fx, t + off) for t in ts]
            ys = [ty(lv + 0.2 * t) for t in ts]
            ax.plot(xs, ys, color=P_SHADES[p], lw=2.0, zorder=5)
            ax.plot(xs, ys, "o", ms=4.5, color=P_SHADES[p], mec="white", mew=1.0, zorder=6)
    arrow((fxL + fw + 0.8, fy + fh / 2), (fxR - 0.8, fy + fh / 2))
    text((fxL + fw + fxR) / 2, fy + fh / 2 + 2.6, "shift\nby $\\delta_i$", size=9.5, ha="center", va="bottom")
    text(x2 + 1.6, top_y + 24.0,
         r"$y_{ik}(t) = x_i\beta_k + \gamma_k\,(t+\delta_i) + \alpha_{0ik} + \alpha_{1ik}\,t + \varepsilon$",
         size=12, color=INK)
    text(x2 + 1.6, top_y + 19.6,
         "$\\delta_i$: patient's shift, shared by all 7 outcomes\n"
         "$\\gamma_k$: rate of outcome $k$ on the common timescale\n"
         "$\\alpha_i$: patient's own level and slope;  $x_i$: age at\ndiagnosis, sex", size=10.5)
    output(x2, top_y, w2, "Predicted scores at disease times −10, 0, +10 y,\n"
           "change from −10 y in SD: a 3 × 7 grid per patient")

    # ---- 3. VaDER ---------------------------------------------------------------------------------
    x3, w3 = 84, 46
    panel(x3, top_y, w3, top_h, "VaDER × 20 runs", "Variational autoencoder with a clustered latent space")
    cell = 0.85
    gy = top_y + 33.0
    gxa = x3 + 2.5
    grid(gxa, gy, cell, "X")
    enc_x = gxa + 7 * cell + 1.4
    ax.add_patch(plt.Polygon([(enc_x, gy - 1.0), (enc_x, gy + 3 * cell + 1.0), (enc_x + 6.0, gy + 2.8),
                              (enc_x + 6.0, gy - 0.25)], closed=True, fc="#f1f1f1", ec=INK2, lw=0.9, zorder=4))
    text(enc_x + 3.0, gy + 1.25, "LSTM\nencoder", size=9, color=INK, ha="center", va="center")
    lx0, lx1 = enc_x + 7.4, enc_x + 7.4 + 11.0
    base = gy - 0.6
    for mu, color in ((0.3, SLOW), (0.72, FAST)):
        xs = [lx0 + (lx1 - lx0) * i / 60 for i in range(61)]
        ys = [base + 4.6 * math.exp(-0.5 * (((i / 60) - mu) / 0.11) ** 2) for i in range(61)]
        ax.fill_between(xs, base, ys, color=color, alpha=0.18, lw=0, zorder=4)
        ax.plot(xs, ys, color=color, lw=1.8, zorder=5)
    ax.plot([lx0, lx1], [base, base], color=INK2, lw=0.9, zorder=5)
    zx = lx0 + (lx1 - lx0) * 0.66
    ax.plot(zx, base, "o", ms=6.5, color=INK, mec="white", mew=1.2, zorder=6)
    text(zx, base - 0.6, "$z$", size=11, color=INK, ha="center")
    text(lx0 + (lx1 - lx0) * 0.3, base + 5.0, "slow", size=9.5, ha="center", va="bottom")
    text(lx0 + (lx1 - lx0) * 0.72, base + 5.0, "fast", size=9.5, ha="center", va="bottom")
    dec_x = lx1 + 1.4
    ax.add_patch(plt.Polygon([(dec_x, gy - 0.25), (dec_x, gy + 2.8), (dec_x + 6.0, gy + 3 * cell + 1.0),
                              (dec_x + 6.0, gy - 1.0)], closed=True, fc="#f1f1f1", ec=INK2, lw=0.9, zorder=4))
    text(dec_x + 3.0, gy + 1.25, "LSTM\ndecoder", size=9, color=INK, ha="center", va="center")
    grid(dec_x + 7.4, gy, cell, "X̂ (rebuilt)")
    text(x3 + 1.6, top_y + 25.0,
         "Encodes each patient's 3 × 7 grid into a 1-D code $z$\n"
         "and rebuilds the grid from $z$. The prior on $z$ is a\n"
         "mixture of K = 2 Gaussians; the Gaussian a patient's\n"
         "$z$ most likely came from is the subtype.\n"
         "Loss = rebuild error + KL distance to the mixture.\n"
         "SVaDER: sex added to encoder and decoder inputs.", size=10.5)
    output(x3, top_y, w3, "Per run: P(subtype k | patient) → a label;\n20 runs with different random seeds")

    # ---- 4. Consensus -----------------------------------------------------------------------------
    x4, w4 = 134, 25
    panel(x4, top_y, w4, top_h, "Consensus", "combine the 20 runs")
    base_lab = [1, 1, 0, 1, 0, 0, 1, 0, 0, 0]
    flips = {1: {2}, 3: {6}, 4: {4}}
    lx, ly, cw, ch = x4 + 1.8, top_y + 40.0, 0.95, 0.62
    for r in range(6):
        for c, b in enumerate(base_lab):
            lab = 1 - b if c in flips.get(r, set()) else b
            ax.add_patch(plt.Rectangle((lx + c * cw, ly - r * (ch + 0.25)), cw * 0.9, ch,
                                       fc=FAST if lab else SLOW, ec="none", zorder=5))
    text(lx + 5 * cw, ly - 6 * (ch + 0.25) + 0.5, "run 1 … run 20", size=9.5, ha="center")
    mx, my, mc = x4 + 14.0, top_y + 32.7, 0.8
    order = sorted(range(10), key=lambda i: -base_lab[i])
    for a, i in enumerate(order):
        for b, j in enumerate(order):
            same = base_lab[i] == base_lab[j]
            ax.add_patch(plt.Rectangle((mx + b * mc, my + (9 - a) * mc), mc, mc,
                                       fc="#5c5c5c" if same else "#ececec", ec="white", lw=0.3, zorder=5))
    arrow((lx + 10 * cw + 0.3, ly - 1.5), (mx - 0.4, ly - 1.5))
    text(mx + 5 * mc, my - 0.5, "co-assignment", size=9.5, ha="center")
    text(x4 + 1.6, top_y + 25.0,
         "Share of the 20 runs in\nwhich two patients get the\nsame subtype; complete-\nlinkage "
         "clustering cuts\nit into 2 groups; the group\nthat progresses faster\nis called fast.", size=10.5)
    output(x4, top_y, w4, "1 label per patient:")
    chip(x4 + 7.0, top_y + 2.5, FAST, "fast", size=10)
    chip(x4 + 14.5, top_y + 2.5, SLOW, "slow", size=10)

    for xa, xb in ((x1 + w1, x2), (x2 + w2, x3), (x3 + w3, x4)):
        arrow((xa, top_y + top_h / 2), (xb, top_y + top_h / 2))

    # ---- 5. Evaluation by sex (spans both rows) ---------------------------------------------------
    x5, w5 = 163, 31
    rbox(x5, bot_y, w5, top_y + top_h - bot_y, fc="#f6f6f6")
    text(x5 + 1.6, top_y + top_h - 1.6, "Evaluation by sex", size=14, color=INK, weight="bold")
    chip(x5 + 1.8, top_y + top_h - 6.2, WOMEN, "women")
    chip(x5 + 13.0, top_y + top_h - 6.2, MEN, "men")
    text(x5 + 1.6, top_y + top_h - 8.8, "women − men gap, 95% bootstrap\ninterval (2,000 resamples);\n"
         "equal if inside ±0.10", size=10.5)
    ax.plot([x5 + 1.6, x5 + w5 - 1.6], [top_y + top_h - 17.2, top_y + top_h - 17.2], color=AXIS, lw=0.9,
            zorder=4)
    tests = [("Stability (RQ2)", "same label across 20 seeds"),
             ("Predictability (RQ1–2)", "logistic regression: baseline\n(+ year-1 change) → subtype; AUC"),
             ("Prognosis (RQ2)", "AUC for real decline in held-out\npatients; subtype vs direct"),
             ("Biomarkers (RQ3)", "9 baseline markers ~ subtype × sex\n+ age + disease duration"),
             ("Rule-based subtypes (RQ4)", "Fereshtehnejad et al. (2017)\nvs VaDER")]
    ty0 = top_y + top_h - 19.2
    for name, desc in tests:
        text(x5 + 1.6, ty0, name, size=11.5, color=INK, weight="bold")
        text(x5 + 1.6, ty0 - 2.3, desc, size=10.5)
        ty0 -= 2.3 + 2.0 * (desc.count("\n") + 1) + 1.9
    arrow((x4 + w4, top_y + top_h / 2), (x5, top_y + top_h / 2))

    # ---- bottom row: cross-fitted prognosis -------------------------------------------------------
    text(x2, bot_y + bot_h + 3.5, "Cross-fitted prognosis (RQ2): 5 folds, stratified by sex; each patient is "
         "held out once", size=13, color=INK, weight="bold", va="center")
    boxes = [
        (x2, w2, "Training folds (4/5)", "The pipeline above, refit on these patients only.\n"
         "Two logistic regressions learn from baseline\n(+ year-1 change) scores to predict\n"
         "(a) the fast subtype and (b) rapid decline."),
        (x3, w3, "Held-out fold (1/5)", "Never enters LTJMM or VaDER. Only baseline\n"
         "(+ year-1 change) of UPDRS I–III, PIGD, MoCA,\nSCOPA-AUT go in; out come P(fast subtype)\n"
         "and P(rapid decline) for each patient."),
        (x4, w4, "Real decline", "Rapid = top quarter\nof yearly change in\nUPDRS II + III over\n24–48 months"),
    ]
    for bx, bw, title, body in boxes:
        rbox(bx, bot_y, bw, bot_h)
        text(bx + 1.6, bot_y + bot_h - 1.6, title, size=13, color=INK, weight="bold")
        text(bx + 1.6, bot_y + bot_h - 4.6, body, size=10.5)
    x_turn = x1 + w1 / 2
    ax.plot([x_turn, x_turn], [top_y, bot_y + bot_h / 2], color=INK2, lw=1.4, solid_capstyle="butt", zorder=1)
    arrow((x_turn, bot_y + bot_h / 2), (x2, bot_y + bot_h / 2))
    arrow((x2 + w2, bot_y + bot_h / 2), (x3, bot_y + bot_h / 2))
    arrow((x3 + w3, bot_y + bot_h / 2), (x4, bot_y + bot_h / 2))
    arrow((x4 + w4, bot_y + bot_h / 2), (x5, bot_y + bot_h / 2))
    save(fig, "fig2_pipeline")


# ================================================================ Figure 4: trajectories ===============
OUTCOMES = [  # key in subtype_trajectories.csv, panel title
    ("updrs1", "MDS-UPDRS I", "non-motor experiences"),
    ("updrs2", "MDS-UPDRS II", "motor, daily living"),
    ("updrs3", "MDS-UPDRS III", "motor exam (OFF)"),
    ("updrs4", "MDS-UPDRS IV", "motor complications"),
    ("pigd", "PIGD", "gait and balance"),
    ("moca", "MoCA, inverted", "cognition"),
    ("scopa", "SCOPA-AUT", "autonomic symptoms"),
]
# Hähnel cohort, light LTJMM fit (166 fast / 236 slow), mean score at +10 years (fast, slow):
# docs/rq1_results.md, "Subtype trajectories". Used only without --trajectories.
HAHNEL_TRAJ = {"updrs1": (4.01, 1.36), "updrs2": (3.68, 1.03), "updrs3": (3.37, 1.47), "updrs4": (2.50, 1.56),
               "pigd": (2.88, 0.63), "moca": (2.16, -0.05), "scopa": (3.94, 1.72)}


def read_trajectories(path):
    """Read the aggregate table rq1_reproduce writes; refuse anything that looks patient-level."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    cols = set(rows[0]) if rows else set()
    need = {"outcome", "fast_mean", "slow_mean"}
    if not need <= cols or len(rows) > 20 or any("PATNO" in c.upper() for c in cols):
        raise SystemExit(f"{path} is not the aggregate subtype_trajectories.csv (expected columns {sorted(need)}, "
                         "one row per outcome). Nothing drawn.")
    vals = {r["outcome"]: (float(r["fast_mean"]), float(r["slow_mean"])) for r in rows}
    missing = [k for k, _, _ in OUTCOMES if k not in vals]
    if missing:
        raise SystemExit(f"{path} has no row for {missing}; found {sorted(vals)}.")
    return vals


def fig4_trajectories(traj, cohort_label, n_fast, n_slow, name):
    """Square (1:1) for the poster's top-left Results slot: 3 x 3 grid, key in the last two cells."""
    t = [-10, 0, 10]
    allv = [v for pair in traj.values() for v in pair]
    lo, hi = min(0.0, min(allv)) - 0.35, max(allv) + 0.5
    fig = plt.figure(figsize=(7.0, 7.0))
    gs = fig.add_gridspec(3, 3, left=0.10, right=0.975, top=0.915, bottom=0.05, wspace=0.34, hspace=0.68)
    axes = []
    for i in range(len(OUTCOMES)):
        r, c = divmod(i, 3)
        axes.append(fig.add_subplot(gs[r, c], sharey=axes[0] if axes else None))
    min_sep = 0.13 * (hi - lo)
    for ax, (key, title, sub) in zip(axes, OUTCOMES):
        fast, slow = traj[key]
        ax.set_xlim(-12, 18); ax.set_ylim(lo, hi)
        ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        for v, color in ((slow, SLOW), (fast, FAST)):
            ax.plot(t, [0, v / 2, v], color=color, lw=2.2, solid_capstyle="round", marker="o", ms=6.5,
                    mec="white", mew=1.6, zorder=3)
        y_fast, y_slow = fast, slow
        if abs(fast - slow) < min_sep:
            mid, sign = (fast + slow) / 2, (1 if fast >= slow else -1)
            y_fast, y_slow = mid + sign * min_sep / 2, mid - sign * min_sep / 2
        for v, y in ((fast, y_fast), (slow, y_slow)):
            if y != v:
                ax.plot([10.8, 11.8], [v, y], color=INK3, lw=0.8, zorder=2)
            ax.text(12.3, y, fmt(v, 1), ha="left", va="center", fontsize=10.5, color=INK)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=16)
        ax.text(0, 1.04, sub, transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5, color=INK2)
        ax.set_xticks(t, ["−10", "0", "+10"])
        ax.tick_params(labelsize=9.5, pad=3)
    for ax in axes:
        if ax not in (axes[0], axes[3], axes[6]):
            ax.tick_params(labelleft=False)
    for ax in (axes[0], axes[3], axes[6]):
        ax.set_ylabel("score (SD)", fontsize=10)
    key = fig.add_subplot(gs[2, 1:])
    key.axis("off")
    for y, color, lab in ((0.90, FAST, f"Fast subtype ({n_fast} patients)"),
                          (0.72, SLOW, f"Slow subtype ({n_slow} patients)")):
        key.plot([0.04, 0.16], [y, y], transform=key.transAxes, color=color, lw=2.2)
        key.plot(0.10, y, "o", transform=key.transAxes, color=color, ms=6.5, mec="white", mew=1.6)
        key.text(0.20, y, lab, transform=key.transAxes, va="center", fontsize=11.5, color=INK)
    key.text(0.04, 0.52, f"{cohort_label}.\nx: years on the common disease timescale.\n"
             "y: mean change from −10 years, in SD\nacross patients; higher is worse on every scale.",
             transform=key.transAxes, va="top", fontsize=10, color=INK2, linespacing=1.35)
    save(fig, name, tight=False)


# ================================================================ Figure 5: sex gaps (forest) ==========
# (label, women, men, est, lo, hi, verdict). Expanded cohort: tab:sex and tab:rq2 / runs 21, 24, 25.
GAP_GROUPS = [
    ("Is the subtype reliable?", [
        ("Same subtype across 20 runs", "97.9% / 97.5%", 0.004, -0.007, 0.014, "equal"),
        ("Subtype from baseline + year 1", "0.735 / 0.743", -0.008, -0.083, 0.061, "equal"),
        ("Subtype from baseline", "0.604 / 0.653", -0.049, -0.131, 0.033, "inconclusive"),
    ]),
    ("Does it forecast real decline? (held-out patients)", [
        ("Via subtype, baseline", "0.479 / 0.533", -0.054, -0.151, 0.049, "inconclusive"),
        ("Via subtype, baseline + year 1", "0.657 / 0.675", -0.018, -0.113, 0.072, "inconclusive"),
        ("Direct, baseline", "0.548 / 0.589", -0.041, -0.147, 0.069, "inconclusive"),
        ("Direct, baseline + year 1", "0.795 / 0.738", 0.056, -0.025, 0.134, "inconclusive"),
    ]),
    ("Who is classed as fast?", [
        ("Share in the fast subtype", "24.6% / 32.6%", -0.080, -0.137, -0.022, "lower in women"),
    ]),
]


def fig5_sex_gaps():
    """1.3:1 for the poster's bottom-left Results slot; women/men values sit under each row label."""
    fig = plt.figure(figsize=(7.5, 5.8))
    ax = fig.add_axes([0.36, 0.125, 0.35, 0.815])
    y, rows, heads = 0.0, [], []
    for head, items in GAP_GROUPS:
        heads.append((head, y)); y -= 1.0
        for it in items:
            rows.append((y, *it)); y -= 1.0
        y -= 0.3
    ax.set_xlim(-0.20, 0.20); ax.set_ylim(y + 0.6, 0.6)
    ax.set_xticks([-0.2, -0.1, 0, 0.1, 0.2], ["−0.20", "−0.10", "0", "+0.10", "+0.20"])
    ax.xaxis.set_minor_locator(FixedLocator([-0.15, -0.05, 0.05, 0.15]))
    ax.tick_params(axis="x", labelsize=10, which="both", length=0)
    ax.grid(axis="x", which="both", color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.axvspan(-0.05, 0.05, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=INK3, lw=1.1, zorder=1)
    ax.yaxis.set_major_locator(NullLocator())
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Women − men  (below 0: lower in women)", fontsize=10.5, labelpad=6)
    ax.text(0, 0.62, "±0.05 margin", ha="center", va="bottom", fontsize=10, color=INK2)

    left = blended_transform_factory(ax.transAxes, ax.transData)
    lx = -(0.36 * 7.5 - 0.08) / (0.35 * 7.5)          # 0.08 in from the figure's left edge
    for head, hy in heads:
        main, _, note = head.partition(" (")
        ax.text(lx, hy + (0.12 if note else 0), main, transform=left, ha="left", va="center", fontsize=12,
                fontweight="bold", color=INK)
        if note:
            ax.text(lx, hy - 0.27, note.rstrip(")"), transform=left, ha="left", va="center", fontsize=9.5,
                    color=INK2)
    for yy, label, wm, est, lo, hi, _verdict in rows:
        ax.plot([lo, hi], [yy, yy], color=INK, lw=2.1, solid_capstyle="round", zorder=3)
        ax.plot(est, yy, "o", ms=8, mfc=INK, mec="white", mew=1.6, zorder=4)
        w, m = (s.strip() for s in wm.split("/"))
        ax.text(lx + 0.04, yy + 0.14, label, transform=left, ha="left", va="center", fontsize=11, color=INK)
        ax.text(lx + 0.04, yy - 0.25, f"women {w}, men {m}", transform=left, ha="left", va="center",
                fontsize=9.5, color=INK2)
        ax.text(1.04, yy, f"{fmt_signed(est)} [{fmt_signed(lo)}, {fmt_signed(hi)}]", transform=left,
                ha="left", va="center", fontsize=10, color=INK)
    ax.text(1.04, 0.62, "Gap [95% CI]", transform=left, ha="left", va="bottom", fontsize=10, color=INK2)
    save(fig, "fig5_sex_gaps_forest", tight=False)


# ================================================================ Figure 6: prognosis AUC ==============
# Run 24 / tab:rq2, expanded cohort: 807 scored held-out patients (272 women), 202 rapid progressors.
PROGNOSIS = {  # panel -> [(route, all, women, men)]
    "From the baseline visit": [("Via subtype", 0.519, 0.479, 0.533), ("Direct", 0.584, 0.548, 0.589)],
    "From baseline + year 1": [("Via subtype", 0.675, 0.657, 0.675), ("Direct", 0.757, 0.795, 0.738)],
}
PAIRED = {"From the baseline visit": "direct better by 0.064, p = 0.034",
          "From baseline + year 1": "direct better by 0.082, p < 0.001"}


def fig6_prognosis():
    """Square (1:1) for the poster's top-right Results slot."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 7.0), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.875, bottom=0.11, wspace=0.08)
    for ax, (panel, groups) in zip(axes, PROGNOSIS.items()):
        ax.set_xlim(-0.62, 1.62); ax.set_ylim(0.40, 0.92)
        ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        ax.tick_params(axis="y", labelsize=10.5)
        ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
        ax.axhline(0.5, color=INK3, lw=1.1, zorder=2)
        w, g = 0.34, gap_x(ax, 2.0)
        for i, (route, auc_all, auc_w, auc_m) in enumerate(groups):
            for dx, v, color in ((-(w + g) / 2, auc_w, WOMEN), ((w + g) / 2, auc_m, MEN)):
                column(ax, i + dx, w, 0.5, v, color, r_pt=3.0)
                up = v >= 0.5
                ax.text(i + dx, v + (0.008 if up else -0.008), fmt(v, 2), ha="center",
                        va="bottom" if up else "top", fontsize=11.5, color=INK)
        ax.set_xticks([0, 1], [f"{r}\nall: {fmt(a, 2)}" for r, a, _, _ in groups])
        for lab in ax.get_xticklabels():
            lab.set_fontsize(10.5); lab.set_color(INK)
        ax.set_title(panel.replace("From the baseline visit", "Baseline visit")
                     .replace("From baseline + year 1", "Baseline + year 1"),
                     loc="left", fontsize=13, fontweight="bold", color=INK, pad=8)
        top = max(max(gr[2], gr[3]) for gr in groups) + 0.06
        ax.plot([0, 0, 1, 1], [top - 0.012, top, top, top - 0.012], color=INK3, lw=1.0)
        ax.text(0.5, top + 0.008, PAIRED[panel].replace("direct better by ", "direct better by\n"),
                ha="center", va="bottom", fontsize=10, color=INK2, linespacing=1.25)
    axes[1].text(1.62, 0.494, "chance", ha="right", va="top", fontsize=9.5, color=INK2)
    axes[0].set_ylabel("AUC for rapid decline, held-out patients", fontsize=11)
    axes[1].tick_params(labelleft=False)
    handles = [Patch(color=WOMEN, label="Women (272)"), Patch(color=MEN, label="Men (535)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.13, 0.985), ncol=2, frameon=False,
               fontsize=11.5, handlelength=1.0, handleheight=1.0, columnspacing=1.4, borderaxespad=0)
    save(fig, "fig6_prognosis_auc", tight=False)


# ================================================================ Figure 7: biomarkers =================
# Run 22 / tab:rq3, expanded cohort. SAA: Amprion 24-h assay, 660 patients.
SAA = {"Women": [("slow", 91.5, 176), ("fast", 74.1, 54)], "Men": [("slow", 94.0, 298), ("fast", 82.6, 132)]}
SAA_OR = {"Women": "OR 0.27", "Men": "OR 0.33"}
RATIOS = [  # (marker, n, ratio, lo, hi, q)
    ("CSF p-tau", 390, 1.02, 0.95, 1.09, "0.76"),
    ("CSF total tau", 390, 1.01, 0.94, 1.08, "0.83"),
    ("CSF NfL", 210, 1.07, 0.96, 1.20, "0.30"),
    ("Serum NfL", 369, 1.09, 1.01, 1.18, "0.08"),
    ("Plasma NfL", 543, 1.04, 0.98, 1.11, "0.30"),
    ("Plasma GFAP", 543, 1.05, 0.97, 1.14, "0.26"),
    ("Plasma p-tau217", 341, 1.16, 1.06, 1.28, "0.004"),
]


def fig7_biomarkers():
    """1.3:1 for the poster's bottom-right Results slot."""
    fig = plt.figure(figsize=(7.5, 5.8))
    ax = fig.add_axes([0.085, 0.27, 0.285, 0.555])
    fx = fig.add_axes([0.585, 0.27, 0.285, 0.555])

    # --- left: SAA positivity by subtype and sex ---------------------------------------------------
    ax.set_xlim(-0.65, 1.65); ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    w, g = 0.36, gap_x(ax, 2.0)
    ticks, labels = [], []
    for i, (sex, bars) in enumerate(SAA.items()):
        for dx, (sub, pct, n) in zip((-(w + g) / 2, (w + g) / 2), bars):
            column(ax, i + dx, w, 0, pct, FAST if sub == "fast" else SLOW, r_pt=3.0)
            ax.text(i + dx, pct + 1.5, f"{pct:.0f}%", ha="center", va="bottom", fontsize=11, color=INK)
            ticks.append(i + dx); labels.append(f"{sub}\nn {n}")
        ax.text(i, -24, sex, ha="center", va="top", fontsize=12, fontweight="bold", color=INK)
        ax.text(i, 104, SAA_OR[sex], ha="center", va="bottom", fontsize=10, color=INK2)
    ax.set_xticks(ticks, labels)
    for lab in ax.get_xticklabels():
        lab.set_fontsize(9.5); lab.set_color(INK2)
    fig.text(0.015, 0.965, "α-synuclein SAA positive", ha="left", va="top", fontsize=12.5, fontweight="bold",
             color=INK)
    fig.text(0.015, 0.915, "fast vs slow: OR 0.31, q < 0.001", ha="left", va="top", fontsize=10, color=INK2)

    # --- right: fast/slow ratios for the other markers ---------------------------------------------
    fx.set_xscale("log")
    fx.set_xlim(0.88, 1.32)
    ticks_x = [0.9, 1.0, 1.1, 1.2, 1.3]
    fx.xaxis.set_major_locator(FixedLocator(ticks_x)); fx.xaxis.set_minor_locator(NullLocator())
    fx.set_xticklabels([f"{t:.1f}" for t in ticks_x])
    fx.tick_params(axis="x", labelsize=10)
    n = len(RATIOS)
    fx.set_ylim(-0.6, n - 0.4)
    fx.yaxis.set_major_locator(NullLocator())
    fx.spines["left"].set_visible(False)
    fx.grid(axis="x", color=GRID, lw=0.7); fx.set_axisbelow(True)
    fx.axvline(1.0, color=INK3, lw=1.1, zorder=1)
    left = blended_transform_factory(fx.transAxes, fx.transData)
    for k, (name, nn, r, lo, hi, q) in enumerate(RATIOS):
        yy = n - 1 - k
        sig = float(q) < 0.05
        color = INK if sig else INK3
        fx.plot([lo, hi], [yy, yy], color=color, lw=2.1, solid_capstyle="round", zorder=3)
        fx.plot(r, yy, "o", ms=8, mfc=color if sig else "white", mec=color, mew=1.8, zorder=4)
        fx.text(-0.05, yy + 0.13, name, transform=left, ha="right", va="center", fontsize=11,
                fontweight="bold" if sig else "normal", color=INK)
        fx.text(-0.05, yy - 0.27, f"{r:.2f} · n {nn}", transform=left, ha="right", va="center", fontsize=9.5,
                color=INK2)
        fx.text(1.06, yy, q, transform=left, ha="left", va="center", fontsize=10.5, color=INK,
                fontweight="bold" if sig else "normal")
    fx.text(1.06, n - 0.4, "q", transform=left, ha="left", va="bottom", fontsize=10, color=INK2)
    fx.set_xlabel("Fast / slow ratio (log scale)", fontsize=10.5, labelpad=6)
    fig.text(0.42, 0.965, "Other baseline markers", ha="left", va="top", fontsize=12.5, fontweight="bold",
             color=INK)
    fig.text(0.42, 0.915, "adjusted for age and disease duration; dark: q < 0.05", ha="left", va="top",
             fontsize=10, color=INK2)
    fig.text(0.015, 0.02,
             "CSF Aβ42 is a difference, not a ratio: −80 pg/mL [−166, +7], q = 0.16.\n"
             "No subtype × sex interaction for any of the 9 markers (SAA q = 0.83; all q ≥ 0.39).",
             ha="left", va="bottom", fontsize=9.5, color=INK2, linespacing=1.35)
    save(fig, "fig7_biomarkers", tight=False)


# ================================================================ Figure 8: fast share by setting =====
# (label, detail, share %, shown as, ours). Sources: tab:repro (18.1, 39.3, 29.9) and 050analysis.tex
# (14.9: learning-rate search, K = 3, fastest cluster).
FAST_SHARE = [
    ("Hähnel cohort, learning rate 0.01", "fastest of 3 clusters, 60 of 402", 14.9, "15%", True),
    ("Published, Hähnel et al. (2024)", "74 of 409", 18.1, "18%", False),
    ("Expanded cohort", "315 of 1,055", 29.9, "30%", True),
    ("Hähnel cohort, published settings", "158 of 402", 39.3, "39%", True),
]


def fig8_fast_share():
    fig = plt.figure(figsize=(10, 3.4))
    ax = fig.add_axes([0.37, 0.19, 0.60, 0.70])
    n = len(FAST_SHARE)
    ax.set_xlim(0, 50); ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks([0, 10, 20, 30, 40, 50], ["0%", "10%", "20%", "30%", "40%", "50%"])
    ax.yaxis.set_major_locator(NullLocator())
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    left = blended_transform_factory(ax.transAxes, ax.transData)
    for k, (label, detail, share, shown, ours) in enumerate(FAST_SHARE):
        y = n - 1 - k
        ax.plot([0, 50], [y, y], color=GRID, lw=0.8, zorder=1)
        ax.plot(share, y, "o", ms=13, mfc=FAST if ours else INK, mec="white", mew=2.5, zorder=4)
        ax.text(share + 1.6, y, shown, ha="left", va="center", fontsize=13, color=INK,
                fontweight="normal" if ours else "bold")
        ax.text(-0.03, y + 0.13, label, transform=left, ha="right", va="center", fontsize=13,
                color=INK, fontweight="normal" if ours else "bold")
        ax.text(-0.03, y - 0.24, detail, transform=left, ha="right", va="center", fontsize=11, color=INK2)
    ax.set_xlabel("Patients in the fast subtype", fontsize=13, labelpad=8)
    handles = [Line2D([], [], ls="none", marker="o", ms=11, mfc=FAST, mec="white", mew=2, label="Our runs"),
               Line2D([], [], ls="none", marker="o", ms=11, mfc=INK, mec="white", mew=2, label="Published")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.37, 1.0), ncol=2, frameon=False,
               fontsize=12, handletextpad=0.3, columnspacing=1.4, borderaxespad=0)
    save(fig, "fig8_fast_share_by_setting")


# ================================================================ main =================================
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trajectories", type=Path, default=None,
                    help="aggregate subtype_trajectories.csv of the expanded-cohort RQ1 run (for Figure 4)")
    args = ap.parse_args()
    if args.trajectories is not None and not args.trajectories.is_file():
        raise SystemExit(f"No file at {args.trajectories}. The expanded-cohort RQ1 run (run 21) was made on another "
                         "laptop; copy its subtype_trajectories.csv (7 rows of means) here and pass that path, or "
                         "leave out --trajectories to draw Figure 4 for the Hähnel cohort. Nothing drawn.")

    fig1_cohort_by_sex()
    fig2_pipeline()
    if args.trajectories is not None:
        fig4_trajectories(read_trajectories(args.trajectories), "Expanded cohort, 1,055 patients", "315", "740",
                          "fig4_trajectories")
    else:
        print("no --trajectories given: Figure 4 drawn for the Hähnel cohort instead of the expanded cohort")
        fig4_trajectories(HAHNEL_TRAJ, "Hähnel cohort, 402 patients (light LTJMM fit)", "166", "236",
                          "fig4_trajectories_hahnel_cohort")
    fig5_sex_gaps()
    fig6_prognosis()
    fig7_biomarkers()
    fig8_fast_share()


if __name__ == "__main__":
    main()
