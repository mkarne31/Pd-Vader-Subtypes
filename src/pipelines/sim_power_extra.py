"""More power simulations, synthetic data only (no PPMI data): what can RQ2 and RQ3 detect at our sizes?

    python -m src.pipelines.sim_power_extra [--quick] [--out DIR]

1. RQ2 by-sex AUC gaps: the detectable-gap simulation (src/eval/power.py, pre-set rule: 95 % stratified
   bootstrap, +/-0.10 margin) with the RQ2 outcome groups: 105 women (24 rapid) and 226 men (61 rapid).
2. RQ2 subtype-mediated vs direct prediction: power of the paired DeLong test (two-sided, alpha 0.05) for an
   AUC difference on 331 patients (85 rapid), for several correlations between the two scores. The observed
   differences in run 8 were about -0.07 (baseline) and -0.08 (baseline + year 1).
3. RQ3 subtype x sex interaction, with the RQ1 cells (women: 48 fast / 87 slow; men: 110 fast / 157 slow) and a
   share of patients with a biomarker value: (a) continuous marker: minimal detectable interaction in SD units
   (80 % power, two-sided alpha 0.05 and an FDR-like 0.05 / 6), from the OLS standard error; (b) SAA status
   (about 88 % positive in PD): power for an interaction odds ratio, by simulation through rq3_biomarkers.analyse
   itself, so a model the pipeline would skip (a cell all positive, or separation) counts as "not detected".

Inputs are the published / logged group sizes only, so every output can be shared. Default output folder:
$PPMI_RESULTS_DIR/sim_power_extra (or --out); the markdown tables are meant for docs/sim_power_extra.md.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.eval import power as P
from src.eval.compare import delong_paired
from src.paths import results_dir
from src.pipelines.sim_detectable_gap import md_table

RQ2_WOMEN, RQ2_MEN = (105, 24), (226, 61)
RQ2_N, RQ2_RAPID = 331, 85
RQ1_CELLS = {("women", "fast"): 48, ("women", "slow"): 87, ("men", "fast"): 110, ("men", "slow"): 157}


def rq2_sex_gaps(n_sims, n_boot, seed):
    rows = []
    for auc_men in (0.65, 0.73):
        for r in P.simulate([0.0, -0.10, -0.15, -0.20, -0.25], RQ2_WOMEN, RQ2_MEN, auc_men=auc_men,
                            n_sims=n_sims, n_boot=n_boot, seed=seed):
            rows.append({k: r[k] for k in ("auc_men", "true_gap", "auc_women", "different_%", "inconclusive_%",
                                           "equal_%", "excludes_0_%", "mean_half_width")})
    return pd.DataFrame(rows)


def paired_power(diffs, rhos, auc_ref=0.70, n=RQ2_N, n_pos=RQ2_RAPID, n_sims=500, seed=0, alpha=0.05):
    """Power of the paired DeLong test: score 2 has AUC auc_ref, score 1 has auc_ref + diff, correlation rho."""
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=int)
    y[:n_pos] = 1
    d2 = P.separation(auc_ref)
    rows = []
    for rho in rhos:
        cov = np.array([[1.0, rho], [rho, 1.0]])
        for diff in diffs:
            d1 = P.separation(auc_ref + diff)
            hits, est = 0, []
            for _ in range(n_sims):
                e = rng.multivariate_normal([0, 0], cov, size=n)
                r = delong_paired(y, e[:, 0] + d1 * y, e[:, 1] + d2 * y)
                hits += r["p"] < alpha
                est.append(r["difference"])
            rows.append({"auc_reference": auc_ref, "rho": rho, "true_difference": diff, "power_%": 100 * hits / n_sims,
                         "mean_estimate": float(np.mean(est)), "sd_estimate": float(np.std(est))})
    return pd.DataFrame(rows)


def interaction_mde(coverages=(1.0, 0.75, 0.5), power=0.80):
    """Minimal detectable subtype x sex interaction for a continuous marker, in SD units of the residual."""
    rows = []
    for c in coverages:
        cells = {k: v * c for k, v in RQ1_CELLS.items()}
        se_int = np.sqrt(sum(1 / v for v in cells.values()))
        n_fast = cells[("women", "fast")] + cells[("men", "fast")]
        n_slow = cells[("women", "slow")] + cells[("men", "slow")]
        se_main = np.sqrt(1 / n_fast + 1 / n_slow)
        for label, alpha in (("0.05", 0.05), ("0.05/6", 0.05 / 6)):
            q = norm.ppf(1 - alpha / 2) + norm.ppf(power)
            rows.append({"coverage": c, "n_patients": int(round(sum(cells.values()))), "alpha": label,
                         "mde_interaction_sd": round(float(q * se_int), 3),
                         "mde_overall_effect_sd": round(float(q * se_main), 3),
                         "mde_effect_in_women_sd": round(float(q * np.sqrt(1 / cells[("women", "fast")]
                                                                           + 1 / cells[("women", "slow")])), 3)})
    return pd.DataFrame(rows)


def saa_power(odds_ratios, prevalence=0.88, coverage=1.0, n_sims=400, seed=0, alpha=0.05):
    """Power for an interaction odds ratio on SAA positivity (no main effects), through rq3_biomarkers.analyse:
    runs the pipeline would skip count as not detected."""
    from src.pipelines.rq3_biomarkers import analyse

    rng = np.random.default_rng(seed)
    cells = {k: int(round(v * coverage)) for k, v in RQ1_CELLS.items()}
    f = np.concatenate([np.full(n, 1.0 if sex == "women" else 0.0) for (sex, _), n in cells.items()])
    s = np.concatenate([np.full(n, 1.0 if sub == "fast" else 0.0) for (_, sub), n in cells.items()])
    const = np.zeros_like(s)                      # constant covariates are dropped by analyse()
    b0 = np.log(prevalence / (1 - prevalence))
    rows = []
    for orr in odds_ratios:
        p = 1 / (1 + np.exp(-(b0 + np.log(orr) * s * f)))
        hits = n_ok = 0
        for _ in range(n_sims):
            y = (rng.random(len(p)) < p).astype(float)
            res = analyse(y, s, f, const, const, binary=True, log_scale=False)
            if "interaction" not in res:
                continue
            n_ok += 1
            hits += res["interaction"]["p"] < alpha
        rows.append({"coverage": coverage, "prevalence": prevalence, "interaction_or": orr,
                     "power_%": round(100 * hits / n_sims, 1), "estimable_%": round(100 * n_ok / n_sims, 1)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    out = results_dir(args.out, "sim_power_extra")
    out.mkdir(parents=True, exist_ok=True)
    q = args.quick
    parts = {
        "rq2_sex_gaps": rq2_sex_gaps(20 if q else 400, 200 if q else 1000, args.seed),
        "rq2_paired_delong": pd.concat([paired_power([0.0, -0.05, -0.075, -0.10, -0.15], [0.3, 0.5, 0.7],
                                                     auc_ref=a, n_sims=20 if q else 500, seed=args.seed)
                                        for a in (0.625, 0.76)], ignore_index=True),
        "rq3_interaction_mde": interaction_mde(),
        "rq3_saa_power": pd.concat([saa_power([0.2, 0.33, 0.5, 1.0, 2.0, 3.0, 5.0], coverage=c, n_sims=20 if q else 400,
                                              seed=args.seed) for c in (1.0, 0.75)], ignore_index=True),
    }
    md = []
    for name, df in parts.items():
        df.to_csv(out / f"{name}.csv", index=False)
        md += [f"## {name}", "", md_table(df.round(3)), ""]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
    return parts


if __name__ == "__main__":
    main()
