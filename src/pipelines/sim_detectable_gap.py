"""Detectable-gap simulation (no PPMI data): with PPMI-sized groups, which women-minus-men gaps in
the baseline AUC can the pre-set rule (95% patient bootstrap, +/-0.10 margin) call "different" or
"equal"? And how many women would make the interval narrow enough?

    python -m src.pipelines.sim_detectable_gap [--n-sims 400] [--n-boot 1000] [--out DIR] [--quick]

Group sizes default to the RQ1 full fit (135 women with 48 fast, 267 men with 110 fast) and the
men's AUC to the observed 0.72. Synthetic data only, so the outputs can be shared and committed.
Output (default $PPMI_RESULTS_DIR/sim_detectable_gap): by_gap.csv, by_size.csv, summary.md, figure.png.
"""
import argparse
import time

import numpy as np
import pandas as pd

from src.eval import power as P
from src.eval.bootstrap import MARGIN
from src.paths import results_dir

GAPS = [0.0, -0.05, -0.10, -0.15, -0.20, -0.25, -0.30]
FACTORS = [1, 1.5, 2, 3, 4, 6]


def md_table(df):
    """Markdown table without the optional 'tabulate' package."""
    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---:" for _ in df.columns) + "|"
    body = ["| " + " | ".join(f"{v:g}" if isinstance(v, float) else str(v) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([head, rule] + body)


def plot(by_gap, by_size, women, path, margin=MARGIN):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    x = -by_gap["true_gap"]
    for col, label, color in [("different_%", '"different"', "#d95f02"),
                              ("inconclusive_%", '"inconclusive"', "#7570b3"),
                              ("equal_%", '"equal"', "#1b9e77")]:
        a.plot(x, by_gap[col], marker="o", label=label, color=color)
    a.axvline(margin, color="grey", ls=":", lw=1)
    a.set_xlabel("true AUC gap, men minus women")
    a.set_ylabel("% of simulated cohorts")
    a.set_title(f"Verdicts with {women[0]} women ({women[1]} fast)")
    a.legend(frameon=False)
    a.set_ylim(-3, 103)

    b.plot(by_size["n_women"], by_size["mean_half_width"], marker="o", color="#1f78b4")
    b.axhline(margin, color="grey", ls=":", lw=1)
    b.text(by_size["n_women"].iloc[-1], margin, "margin 0.10", ha="right", va="bottom", fontsize=8, color="grey")
    b.set_xlabel("number of women (men fixed)")
    b.set_ylabel("mean 95% interval half-width")
    b.set_title("Interval width vs number of women")
    b.set_ylim(0, max(0.12, by_size["mean_half_width"].max() * 1.1))
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--women", type=int, nargs=2, default=[135, 48], metavar=("N", "N_FAST"))
    ap.add_argument("--men", type=int, nargs=2, default=[267, 110], metavar=("N", "N_FAST"))
    ap.add_argument("--auc-men", type=float, default=0.72)
    ap.add_argument("--n-sims", type=int, default=400)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="50 cohorts, 200 resamples: a check that it runs")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.quick:
        args.n_sims, args.n_boot = 50, 200
    out = results_dir(args.out, "sim_detectable_gap")
    out.mkdir(parents=True, exist_ok=True)
    women, men = tuple(args.women), tuple(args.men)

    t0 = time.time()
    by_gap = pd.DataFrame(P.simulate(GAPS, women, men, args.auc_men, args.n_sims, args.n_boot, seed=args.seed))
    print(f"gaps done ({time.time() - t0:.0f} s)")
    size_rows = []
    for f in FACTORS:                    # true gap 0: the interval width alone
        r = P.simulate([0.0], P.scaled(women, f), men, args.auc_men, args.n_sims, args.n_boot, seed=args.seed + 1)[0]
        size_rows.append({"women_factor": f, **r})
    by_size = pd.DataFrame(size_rows)
    print(f"sizes done ({time.time() - t0:.0f} s)")

    by_gap.round(3).to_csv(out / "by_gap.csv", index=False)
    by_size.round(3).to_csv(out / "by_size.csv", index=False)
    plot(by_gap, by_size, women, out / "figure.png")

    cols = ["true_gap", "auc_women", "different_%", "inconclusive_%", "equal_%", "excludes_0_%", "mean_half_width"]
    lines = [f"# Detectable-gap simulation (synthetic data)\n",
             f"{women[0]} women ({women[1]} fast), {men[0]} men ({men[1]} fast), men's AUC {args.auc_men}; "
             f"{args.n_sims} cohorts per setting, {args.n_boot} bootstrap resamples, margin +/-{MARGIN}.\n",
             "## Verdicts by true gap (women minus men)\n", md_table(by_gap[cols].round(3)), "",
             "## Interval half-width by number of women (true gap 0, men fixed)\n",
             md_table(by_size[["women_factor", "n_women", "n_fast_women", "mean_half_width", "equal_%"]].round(3)), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {out}/by_gap.csv, by_size.csv, summary.md, figure.png")


if __name__ == "__main__":
    main()
