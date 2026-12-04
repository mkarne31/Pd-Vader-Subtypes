"""Independent spot check of an RQ1 results folder (run in a plain Terminal, not an AI tool).

    python scripts/spot_check_rq1.py "$PPMI_RESULTS_DIR"/rq1
    python scripts/spot_check_rq1.py "$PPMI_RESULTS_DIR"/rq1_light

Uses only pandas / numpy / scikit-learn (and spot_check_raw.py next to this file), NOT the project's own code,
so it checks the pipeline rather than repeating it.

Part A (always) reads OUT/summary.json, OUT/subtypes.csv, OUT/ltjmm.npz and OUT/cohort_audit.csv:
  1. patients and counts          2. LTJMM fit and the VaDER input      3. K, the fast label, subtype sizes
  4. subtype-prediction AUCs      5. stability over VaDER runs          6. the comparison table with Hahnel
Part B (only if PPMI_DATA_DIR is set) rebuilds the cohort and the 7 outcomes from the raw PPMI CSVs:
  7. cohort rules step by step
  8. observations per outcome and visit, and a fingerprint of every LTJMM input value (compared with the one
     stored in ltjmm.npz)
  9. visits the ON-page rule changes
 10. raw visits of 3 patients to check by hand
Checks the Hahnel-cohort rules (baseline 2010-2013, visits to 2020). The Part III ON pages changed on 2 Dec 2026
(NUPDR3ON added): Part B rebuilds the data under both rules and checks the run against the one it matches. Not checked: the MCMC and VaDER fits
themselves, prediction strength and the bootstrap intervals (random; only their outputs' consistency is checked).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spot_check_raw as raw  # noqa: E402

TOL = 1e-6


def close(a, b, tol=TOL):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def f3(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def auc(y, p):
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def vader_input(z, latent_times):
    """Hahnel's VaDER input from the LTJMM posterior means: prediction at each latent time, minus the
    prediction at the first latent time, divided per outcome by the SD (ddof 1) of that first prediction."""
    L = np.asarray(latent_times, float)
    # prediction at latent time L for patient i: level at diagnosis + slope * (L - delta_i)
    pred = np.stack([z["level_dx"] + z["slope"] * (l - z["delta"])[:, None] for l in L], axis=1)   # (N, T, D)
    first = pred[:, 0, :]
    sd = first.std(axis=0, ddof=1)
    sd[~(sd > 0)] = 1.0
    return (pred - first[:, None, :]) / sd


def part_a(out, check):
    summ = json.loads((out / "summary.json").read_text())
    sub = pd.read_csv(out / "subtypes.csv")
    z = dict(np.load(out / "ltjmm.npz", allow_pickle=True))
    print(f"Folder: {out}\ncohort in summary.json: {summ.get('cohort', 'hahnel (not recorded)')}\n")
    if summ.get("cohort", "hahnel") != "hahnel":
        print("  NOTE: this script checks the Hahnel-cohort rules; Part B will not match this folder.\n")

    print("1. Patients and counts")
    n, nw = len(sub), int((sub.female == 1).sum())
    check(sub.PATNO.is_unique, f"each patient appears once in subtypes.csv ({n} patients, {nw} women)")
    check(n == summ["n_patients"] and nw == summ["n_women"] and n - nw == summ["n_men"],
          f"counts match summary.json (n {summ['n_patients']}, women {summ['n_women']}, men {summ['n_men']})")
    check(sub.female.isin([0, 1]).all(), "female is 0/1 for every patient")
    check(np.array_equal(z["subjects"].astype(int), sub.PATNO.to_numpy()),
          f"ltjmm.npz has the same patients in the same order ({len(z['subjects'])})")
    steps = [n_ for _, n_ in summ["cohort_steps"]]
    check(all(a >= b for a, b in zip(steps, steps[1:])) and steps[-1] == n,
          "cohort steps only go down and end at n_patients")
    for label, n_ in summ["cohort_steps"]:
        print(f"      {n_:6d}  {label}")

    print("\n2. LTJMM fit and VaDER input")
    lt = summ["ltjmm"]
    outcomes = [str(o) for o in z["outcomes"]]
    N, D = z["slope"].shape
    check(z["level_dx"].shape == (N, D) and z["delta"].shape == (N,) and D == 7,
          f"posterior means: {N} patients x {D} outcomes ({', '.join(outcomes)})")
    check(lt.get("rhat_ok") and (lt.get("rhat_max_all") or 9) < 1.05,
          f"R-hat < 1.05 (all parameters {f3(lt.get('rhat_max_all'))}, "
          f"population {f3(lt.get('rhat_max_population'))}); divergences {lt.get('n_divergent')}")
    check(lt.get("n_patients") == N, f"LTJMM n_patients {lt.get('n_patients')} = patients in ltjmm.npz")
    print(f"      MCMC: {lt.get('chains')} chains, {lt.get('iter_warmup')} warm-up, {lt.get('iter_sampling')} "
          f"draws, thin {lt.get('thin')}, seed {lt.get('seed')}; {lt.get('n_obs')} observations; "
          f"cache {lt.get('cache_status')}")
    times = summ.get("settings", {}).get("config", {}).get("latent_times", [-10.0, 0.0, 10.0])
    X = vader_input(z, times)
    check(np.isfinite(X).all() and np.allclose(X[:, 0, :], 0),
          f"VaDER input recomputed: shape {X.shape}, finite, 0 at the first latent time {times[0]}")
    up = (z["slope"] > 0).mean(axis=0)
    print("      share of patients whose score rises: "
          + ", ".join(f"{o} {100 * u:.0f}%" for o, u in zip(outcomes, up)) + "  (MoCA is inverted, so all should rise)")
    return summ, sub, z, X, outcomes


def part_a_subtypes(summ, sub, X, outcomes, check):
    print("\n3. K, fast label and subtype sizes")
    k = summ["k"]
    ps = summ.get("prediction_strength")
    if ps:
        table = ps["table"]
        ok_k = [r["k"] for r in table if r["p_value"] is not None and r["p_value"] < 0.05
                and r["n_failed_splits"] <= r["n_splits_total"] / 2]
        expect = min(ok_k) if ok_k else 2
        for r in table:
            print(f"      K={r['k']}: PS {f3(r['ps_mean'])} vs null {f3(r['null_mean'])}, p {f3(r['p_value'])}, "
                  f"failed splits {r['n_failed_splits']}/{r['n_splits_total']}")
        check(expect == k, f"K = {k} is the smallest K beating the null (p < 0.05, at most half the splits failed)"
              + (" (none did: fallback K = 2)" if not ok_k else ""))
    else:
        print(f"      K = {k} was forced (--k); prediction strength not run")
    lab = sub.subtype.to_numpy()
    check(set(np.unique(lab)) == set(range(k)), f"subtype labels are 0..{k - 1}")
    check((sub.fast == (sub.subtype == k - 1)).all(), f"fast = 1 exactly for subtype {k - 1} (the last label)")
    counts = {str(c): int((lab == c).sum()) for c in range(k)}
    check(counts == {str(c): int(v) for c, v in summ["subtype_counts"].items()}, f"subtype sizes {counts}")

    # progression rate: per patient, least-squares slope over the latent times of the mean score across outcomes
    y = X.mean(axis=2)
    t = np.arange(y.shape[1], dtype=float)
    rate = ((t - t.mean()) * (y - y.mean(axis=1, keepdims=True))).sum(axis=1) / ((t - t.mean()) ** 2).sum()
    means = [float(rate[lab == c].mean()) for c in range(k)]
    check(all(a <= b for a, b in zip(means, means[1:])),
          "subtypes are numbered from slowest to fastest mean progression: "
          + ", ".join(f"{c}: {m:.3f}" for c, m in enumerate(means)))

    fast, w = sub.fast.to_numpy(), sub.female.to_numpy() == 1
    ff = summ["fast_fraction"]
    check(close(fast.mean(), ff["all"]) and close(fast[w].mean(), ff["women"]) and close(fast[~w].mean(), ff["men"]),
          f"fast fraction all {fast.mean():.3f}, women {fast[w].mean():.3f}, men {fast[~w].mean():.3f}")
    fc = summ["fast_count"]
    check(int(fast[w].sum()) == fc["women"] and int(fast[~w].sum()) == fc["men"],
          f"fast count women {int(fast[w].sum())}, men {int(fast[~w].sum())}")
    mp = {"fast": 100 * np.mean(~w[fast == 1]), "slow": 100 * np.mean(~w[fast == 0])}
    check(close(mp["fast"], summ["male_pct"]["fast"]) and close(mp["slow"], summ["male_pct"]["slow"]),
          f"men are {mp['fast']:.1f}% of fast and {mp['slow']:.1f}% of slow")

    tr = summ.get("subtype_trajectories")
    if tr:
        last = X[:, -1, :]
        fm, sm = last[fast == 1].mean(axis=0), last[fast == 0].mean(axis=0)
        same = all(close(fm[d], tr["per_outcome"][o]["fast_mean"]) and close(sm[d], tr["per_outcome"][o]["slow_mean"])
                   for d, o in enumerate(outcomes))
        check(same, "mean score at the last latent time per subtype and outcome matches subtype_trajectories")
        n_faster = int((fm > sm).sum())
        check(n_faster == tr["n_outcomes_fast_faster"], f"fast is faster on {n_faster} of {len(outcomes)} outcomes: "
              + ", ".join(f"{o} {f - s:+.2f}" for o, f, s in zip(outcomes, fm, sm)))
    return mp


def part_a_prediction(summ, sub, check):
    print("\n4. Subtype prediction (pooled out-of-fold AUCs recomputed with scikit-learn)")
    fast, w = sub.fast.to_numpy(), sub.female.to_numpy() == 1
    print(f"      {'features':<10}{'all':>16}{'women':>16}{'men':>16}{'gap W-M':>16}   fold-mean AUC (not recomputable)")
    for fs in ("baseline", "followup"):
        col = f"p_fast_{fs}_logistic"
        s = summ["prediction"].get(fs, {}).get("logistic")
        if s is None or col not in sub:
            print(f"      {fs}: not in this folder")
            continue
        p = sub[col].to_numpy(float)
        vals = [auc(fast, p), auc(fast[w], p[w]), auc(fast[~w], p[~w])]
        ref = [s["auc_pooled"], s["auc_women"], s["auc_men"]]
        gap = vals[1] - vals[2]
        ref.append(s["gap_women_minus_men"]["estimate"])
        vals.append(gap)
        cells = "".join(f"{v:.3f}/{r:.3f}{'' if close(v, r) else '!'}".rjust(16) for v, r in zip(vals, ref))
        print(f"      {fs:<10}{cells}   {f3(s['auc_mean'])} +/- {f3(s['auc_sd'])}")
        check(all(close(v, r) for v, r in zip(vals, ref)), f"{fs}: recomputed AUCs and gap match summary.json "
              f"(gap interval [{s['gap_women_minus_men']['lower']:+.3f}, {s['gap_women_minus_men']['upper']:+.3f}], "
              f"{s['gap_women_minus_men'].get('verdict')})")
        check(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), f"{fs}: every patient has a probability in [0, 1]")
    print("      (each cell: recomputed / summary; '!' marks a mismatch)")


def part_a_stability(summ, sub, check):
    print("\n5. Stability over the final VaDER runs")
    st, w = sub.stability.to_numpy(float), sub.female.to_numpy() == 1
    s = summ["seed_stability"]
    vals = {"all": st.mean(), "women": st[w].mean(), "men": st[~w].mean()}
    check(((st >= 0) & (st <= 1)).all(), "every stability value is in [0, 1]")
    check(all(close(vals[k], s["per_patient_mean"][k]) for k in vals),
          "mean stability " + ", ".join(f"{k} {v:.3f}" for k, v in vals.items()))
    check(close(vals["women"] - vals["men"], s["gap_women_minus_men"]["estimate"]),
          f"gap W-M {vals['women'] - vals['men']:+.3f} (summary interval [{s['gap_women_minus_men']['lower']:+.3f}, "
          f"{s['gap_women_minus_men']['upper']:+.3f}], {s['gap_women_minus_men'].get('verdict')})")
    fr = summ.get("final_runs", {})
    print(f"      final runs used {fr.get('used')} of {fr.get('attempted')} attempts; ARI between runs "
          f"{f3(s['ari_mean'])} +/- {f3(s['ari_sd'])}")


def part_a_comparison(summ, sub, mp, check):
    print("\n6. Comparison table with Hahnel et al. 2024")
    fast = sub.fast.to_numpy()
    ours = {"n_patients": len(sub), "k": summ["k"], "n_fast": int(fast.sum()), "n_slow": int((fast == 0).sum()),
            "fast_fraction": fast.mean(), "male_pct_fast": mp["fast"], "male_pct_slow": mp["slow"],
            "auc_baseline": summ["prediction"].get("baseline", {}).get("logistic", {}).get("auc_mean"),
            "auc_followup": summ["prediction"].get("followup", {}).get("logistic", {}).get("auc_mean"),
            "n_outcomes_fast_faster": (summ.get("subtype_trajectories") or {}).get("n_outcomes_fast_faster")}
    bad = []
    for row in summ["comparison"]:
        m = row["metric"]
        mine = ours.get(m)
        good = close(mine, row["ours"])
        if not good:
            bad.append(m)
        fmt = (lambda x: "n/a" if x is None else f"{x:.3g}")
        print(f"      {m:<24}{fmt(row['ours']):>10}{str(row['hahnel']):>10}{'' if good else '   <-- recomputed ' + fmt(mine)}")
    check(not bad, "every 'ours' value in the table matches the recomputed one" + (f" (not: {bad})" if bad else ""))


# ---- Part B -------------------------------------------------------------------------------------------------
STAN_FILE = Path(__file__).resolve().parents[1] / "src" / "ltjmm" / "ltjmm_mvnorm_ranef.stan"
RANGE = {"updrs1": (0, 52), "updrs2": (0, 52), "updrs3": (0, 132), "updrs4": (0, 24), "pigd": (0, 4),
         "moca": (0, 30), "scopa": (0, 69)}          # theoretical ranges (Hahnel); MoCA is inverted


def ltjmm_fingerprint(gv, patients, outcomes):
    """sha1 of the LTJMM input built from the raw rebuild, in the layout ltjmm.npz's data_hash uses: one row per
    observed (patient, visit, outcome); value min-max normalised on the theoretical range (MoCA inverted); time =
    years since diagnosis / 10; covariates (1, age at diagnosis / 10, female); rows sorted by patient, outcome,
    time, value; values rounded to 6 decimals; then the Stan program. A match means every input value agrees."""
    long = gv.melt(id_vars=["PATNO", "years_since_dx"], value_vars=outcomes, var_name="outcome", value_name="value")
    long = long.dropna(subset=["value", "years_since_dx"])
    subjects = np.array(sorted(long.PATNO.unique()))
    lo = long.outcome.map(lambda o: RANGE[o][0])
    hi = long.outcome.map(lambda o: RANGE[o][1])
    y = ((long.value - lo) / (hi - lo)).to_numpy(float)
    y = np.where(long.outcome.eq("moca"), 1 - y, y)
    data = {"subject": long.PATNO.map({p: i + 1 for i, p in enumerate(subjects)}).to_numpy(),
            "outcome": long.outcome.map({o: j + 1 for j, o in enumerate(outcomes)}).to_numpy(),
            "obs_time": (long.years_since_dx / 10).to_numpy(float), "y": y}
    age_dx = raw.years(patients["dx"], patients["birth"])
    X = np.column_stack([np.ones(len(long)), long.PATNO.map(age_dx / 10).to_numpy(float),
                         long.PATNO.map(patients["female"]).to_numpy(float)])
    order = np.lexsort((np.round(y, 6), np.round(data["obs_time"], 6), data["outcome"], data["subject"]))
    h = hashlib.sha1()
    h.update(("|".join(outcomes) + "\n").encode())
    h.update(subjects.astype(np.int64).tobytes())
    for name, dec in (("subject", None), ("outcome", None), ("obs_time", 6), ("y", 6)):
        a = np.asarray(data[name])[order]
        a = a.astype(np.int64) if dec is None else np.round(a.astype(float), dec) + 0.0
        h.update(name.encode() + a.tobytes())
    h.update(b"X" + (np.round(X[order], 6) + 0.0).tobytes())
    h.update(STAN_FILE.read_text().encode())
    return h.hexdigest()


def part_b(out, summ, sub, z, data_dir, check, n_walk=3):
    files = {k: raw.find(data_dir, pat) for k, pat in raw.FILES.items()}
    print(f"\n7. Cohort rebuilt from the raw CSVs in {data_dir}")
    raw.show_files(files, out / "summary.json")
    problem = raw.check_files(files)
    if problem:
        print(f"  skipped: {problem}")
        return
    theirs = [n for _, n in summ["cohort_steps"]]
    n_obs = summ["ltjmm"].get("n_obs")

    def disagreements(vis, c):
        mine = [n for _, n in c["steps"]]
        obs = sum(int(c["grid"][o].notna().sum()) for o in raw.OUTCOMES)
        fp = ltjmm_fingerprint(raw.grid(vis, c["all"].reindex(sub.PATNO)), c["all"], outcomes)
        return (sum(abs(a - b) for a, b in zip(mine, theirs)) + len(set(c["patients"].index) ^ set(sub.PATNO))
                + abs(obs - (n_obs or obs)) + (fp != stored))
    outcomes = [str(o) for o in z["outcomes"]]
    stored = str(z["data_hash"]) if "data_hash" in z else ""
    print("    Part III ON-page rule (step counts, patients, observations and the LTJMM-input fingerprint that")
    print("    disagree with the run):")
    rule_name, vis, c = raw.both_rules(data_dir, files, disagreements)
    mine = [n for _, n in c["steps"]]
    print(f"      {'raw':>6} {'pipeline':>9}  rule")
    for i, (label, n) in enumerate(c["steps"]):
        t = theirs[i] if i < len(theirs) else None
        print(f"      {n:6d} {str(t):>9}  {label}{'' if t == n else '   <-- differs'}")
    check(mine == theirs, "patients left after each rule match the pipeline's cohort_steps")
    ids_raw, ids_pipe = set(c["patients"].index), set(sub.PATNO)
    check(ids_raw == ids_pipe, f"same patients ({len(ids_raw & ids_pipe)} in both; only in raw rebuild "
          f"{sorted(ids_raw - ids_pipe)[:10]}; only in pipeline {sorted(ids_pipe - ids_raw)[:10]})")
    fem = sub.PATNO.map(c["all"]["female"])
    agree = fem.eq(sub.female)
    check(agree.all(), f"sex matches raw SEX (0 = female) for {int(agree.sum())} of {len(sub)} patients")

    print("\n8. Observations per outcome (the LTJMM input), on the pipeline's patients")
    allp = c["all"].reindex(sub.PATNO)
    gv = raw.grid(vis, allp)
    obs = {o: int(gv[o].notna().sum()) for o in raw.OUTCOMES}
    total = sum(obs.values())
    print("      " + ", ".join(f"{o} {n}" for o, n in obs.items()))
    check(total == summ["ltjmm"].get("n_obs"), f"total observations {total} = LTJMM n_obs {summ['ltjmm'].get('n_obs')}")
    if stored:
        fp = ltjmm_fingerprint(gv, c["all"], outcomes)
        check(fp == stored, "every LTJMM input value (outcome scores, visit times, age at diagnosis, sex) rebuilt from "
              "the raw CSVs matches the fit: fingerprint " + ("matches" if fp == stored else
              f"{fp[:12]} vs ltjmm.npz {stored[:12]} (any differing value, or a changed Stan file, breaks it)"))
    else:
        print("  ---- ltjmm.npz has no data_hash (fit made before 5 Nov): value-level check skipped")
    aud_path = out / "cohort_audit.csv"
    if aud_path.exists():
        aud = pd.read_csv(aud_path)
        gv["sex"] = np.where(gv.PATNO.map(allp["female"]) == 1, "women", "men")
        rows = []
        for (m, s), d in gv.groupby(["month", "sex"]):
            rows.append({"visit": int(m), "sex": s, "patients": d.PATNO.nunique(),
                         **{f"missing_{o}_%": round(100 * d[o].isna().mean(), 1) for o in raw.OUTCOMES}})
        mine_a = pd.DataFrame(rows).set_index(["visit", "sex"]).sort_index()
        aud = aud.set_index(["visit", "sex"]).sort_index()
        same_idx = mine_a.index.equals(aud.index)
        check(same_idx, f"cohort_audit.csv has the same visit x sex rows ({len(aud)})")
        if same_idx:
            cols = ["patients"] + [f"missing_{o}_%" for o in raw.OUTCOMES]
            diff = (mine_a[cols] - aud[cols]).abs() > 0.051
            check(not diff.any().any(), "patients and % missing per outcome, visit and sex match cohort_audit.csv"
                  + (f" (differences in: {sorted({c for c in cols if diff[c].any()})})" if diff.any().any() else ""))

    print(f"\n9. Part III totals that depend on the ON-page rule (rule used above: {rule_name})")
    other = [p for n_, p in raw.ON_RULES.items() if n_ != rule_name][0]
    vis2 = raw.visits(data_dir, on_pages=other, files=files)
    key = ["PATNO", "EVENT_ID"]
    a = gv[key + ["updrs3"]].merge(vis2[key + ["updrs3"]], on=key, suffixes=("", "_other"))
    changed = ~((a.updrs3 == a.updrs3_other) | (a.updrs3.isna() & a.updrs3_other.isna()))
    print(f"      {int(changed.sum())} of {len(a)} cohort visits would get a different Part III total under the other "
          f"rule ({a.loc[changed, 'PATNO'].nunique()} patients); 0 means the rule change does not matter for this run")

    print(f"\n10. Raw visits of {n_walk} patients (check against the PPMI CSVs by hand)")
    print("    Part III rank: 0 = OFF/untreated exam used, 1 = state unknown, 2 = only ON exams (scores missing)")
    pick = sub.sample(min(n_walk, len(sub)), random_state=11)
    for _, r in pick.iterrows():
        print(f"  PATNO {int(r.PATNO)}: {'fast' if r.fast else 'slow'}, {'woman' if r.female else 'man'}, "
              f"diagnosis {raw.fmt_date(allp.loc[r.PATNO, 'dx'])}, born {raw.fmt_date(allp.loc[r.PATNO, 'birth'])}")
        for _, x in gv[gv.PATNO == r.PATNO].iterrows():
            vals = "  ".join(f"{o} {'-' if pd.isna(x[o]) else f'{x[o]:g}'}" for o in raw.OUTCOMES)
            print(f"    {x.EVENT_ID:<4} {raw.fmt_date(x.date):>8}  {vals}  H&Y {raw.num(x.hy)}  "
                  f"Part III rank {raw.num(x.p3_rank)} ({raw.num(x.p3_exams)} exam(s))")


def main(out):
    out = Path(out)
    check = raw.Tally()
    summ, sub, z, X, outcomes = part_a(out, check)
    mp = part_a_subtypes(summ, sub, X, outcomes, check)
    part_a_prediction(summ, sub, check)
    part_a_stability(summ, sub, check)
    part_a_comparison(summ, sub, mp, check)
    data = os.environ.get("PPMI_DATA_DIR")
    if data:
        part_b(out, summ, sub, z, data, check)
    else:
        print("\n7-10. skipped: set PPMI_DATA_DIR to rebuild the cohort from the raw CSVs")
    check.report()
    return check


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.exit(1 if main(sys.argv[1]).fails else 0)
