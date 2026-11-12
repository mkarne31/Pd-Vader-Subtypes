#!/usr/bin/env bash
# Run the analyses added on branch overnight-analyses (12 Nov 2026) on the real PPMI data.
#
# RUN THIS IN A PLAIN TERMINAL, never through Claude Code or another AI tool (PPMI Data Use Agreement):
#     cd ~/Desktop/genai/Pd-Vader-Subtypes && source .venv/bin/activate
#     bash scripts/run_remaining_analyses.sh            # the quick steps, about 1.5-2 h in total
#     bash scripts/run_remaining_analyses.sh --long     # also the ON/OFF RQ1 rerun (~1.5 h) and the light RQ2 rerun (~3.5 h)
#
# Needs PPMI_DATA_DIR and PPMI_RESULTS_DIR (set in ~/.bash_profile) and the finished RQ1 full run in
# "$PPMI_RESULTS_DIR"/rq1 (ltjmm.npz, subtypes.csv) and the RQ2 runs in "$PPMI_RESULTS_DIR"/rq2_light and /rq2.
# Each step writes its own folder in "$PPMI_RESULTS_DIR" with summary.json (aggregate) and run.log; a failed
# step is reported and the script goes on with the next one. The step list and the output folders are in
# docs/overnight_analyses.md.
set -u

LONG=0
[ "${1:-}" = "--long" ] && LONG=1

if [ -z "${PPMI_DATA_DIR:-}" ] || [ -z "${PPMI_RESULTS_DIR:-}" ]; then
    echo "PPMI_DATA_DIR and PPMI_RESULTS_DIR must be set (see ~/.bash_profile)." >&2
    exit 1
fi
R="$PPMI_RESULTS_DIR"
if [ ! -f "$R/rq1/subtypes.csv" ] || [ ! -f "$R/rq1/ltjmm.npz" ]; then
    echo "No finished RQ1 run in $R/rq1 (ltjmm.npz and subtypes.csv)." >&2
    echo "Runs before 11 Nov wrote to ~/PPMI/results: move rq1, rq1_light*, rq2 and rq4 from there into $R first." >&2
    exit 1
fi

FAILED=()
step() {
    local name="$1"
    shift
    echo
    echo "=================== $name ($(date '+%H:%M')) ==================="
    if ! "$@"; then
        echo "!!! step '$name' failed (see its run.log); continuing" >&2
        FAILED+=("$name")
    fi
}

# --- seconds to minutes -------------------------------------------------------------------------------
# RQ2: rq2_light (run 11, light LTJMM) is the main run; rq2 (run 8, fast LTJMM) is kept as a robustness check.
for RUN in rq2_light rq2; do
    if [ -f "$R/$RUN/oof_predictions.csv" ]; then
        step "RQ2 re-score of $RUN: paired subtype-vs-direct test, calibration" \
            python -m src.pipelines.rq2_prognosis --rescore --out "$R/$RUN"
    else
        echo "No $R/$RUN/oof_predictions.csv: skipping the RQ2 re-score of $RUN"
    fi
done
step "RQ4 again, with the tie sensitivity and the Fereshtehnejad split" \
    python -m src.pipelines.rq4_rule_based --vader "$R/rq1/subtypes.csv" --out "$R/rq4"
step "RQ3 assay check (one assay per marker; read it before trusting RQ3)" \
    python -m src.pipelines.rq3_biomarkers --list-tests
step "RQ3, VaDER fast vs slow" \
    python -m src.pipelines.rq3_biomarkers --labels vader --subtypes "$R/rq1/subtypes.csv" --out "$R/rq3_vader"
step "RQ3, rule-based diffuse malignant vs the rest" \
    python -m src.pipelines.rq3_biomarkers --labels rule --subtypes "$R/rq4/rule_subtypes.csv" --out "$R/rq3_rule"
step "Table 1 column check (LEDD, Socio-Economics: names only)" \
    python -m src.pipelines.describe_subtypes --list-columns
step "Table 1, time to treatment, LEDD by VaDER subtype x sex" \
    python -m src.pipelines.describe_subtypes --labels "$R/rq1/subtypes.csv" --out "$R/describe_fast"
step "Table 1 by rule-based subtype x sex" \
    python -m src.pipelines.describe_subtypes --labels "$R/rq4/rule_subtypes.csv" --label-col rule_subtype \
        --out "$R/describe_rule_subtype"
GMM_ARGS=(--rq1 "$R/rq1" --out "$R/baseline_gmm")
if [ -f "$R/rq2_light/oof_predictions.csv" ]; then
    GMM_ARGS+=(--rq2-oof "$R/rq2_light/oof_predictions.csv")
elif [ -f "$R/rq2/oof_predictions.csv" ]; then
    GMM_ARGS+=(--rq2-oof "$R/rq2/oof_predictions.csv")
fi
step "GMM baseline (proposal baseline a)" python -m src.pipelines.baseline_gmm "${GMM_ARGS[@]}"
step "Generative quality, plain VaDER" \
    python -m src.pipelines.generative_quality --rq1 "$R/rq1" --out "$R/generative_quality"
step "Generative quality, SexVaDER" \
    python -m src.pipelines.generative_quality --rq1 "$R/rq1" --variant sexvader --out "$R/generative_quality_sexvader"

# --- 10-30 minutes each ------------------------------------------------------------------------------
step "Stability over patient bootstrap resamples (RQ1 full fit, K = 2)" \
    python -m src.pipelines.stability_bootstrap --rq1 "$R/rq1" --out "$R/stability_bootstrap_rq1"
if [ -f "$R/rq1_light_search/ltjmm.npz" ] && [ -f "$R/rq1_light_search/subtypes.csv" ]; then
    step "Stability over bootstrap resamples (the K = 3 search run)" \
        python -m src.pipelines.stability_bootstrap --rq1 "$R/rq1_light_search" --out "$R/stability_bootstrap_rq1_light_search"
fi
step "SexVaDER vs VaDER (4 variants)" \
    python -m src.pipelines.sexvader --rq1 "$R/rq1" --data-dir "$PPMI_DATA_DIR" --out "$R/sexvader"

# --- hours (only with --long) ------------------------------------------------------------------------
if [ "$LONG" = 1 ]; then
    step "RQ1 ON/OFF sensitivity (light LTJMM, ~1.5 h)" \
        python -m src.pipelines.rq1_reproduce --ltjmm light --keep-on-part3
    if [ -f "$R/rq2_light/summary.json" ]; then
        echo "RQ2 with the light LTJMM already done ($R/rq2_light, run 11): skipping"
    else
        step "RQ2 with the light LTJMM (~5 h; one fold at a time was faster than --parallel 2)" \
            python -m src.pipelines.rq2_prognosis --ltjmm light --rq1-subtypes "$R/rq1/subtypes.csv" \
                --out "$R/rq2_light"
    fi
fi

echo
if [ ${#FAILED[@]} -eq 0 ]; then
    echo "All steps finished. Summaries: $R/*/summary.json"
else
    echo "Finished with ${#FAILED[@]} failed step(s):"
    printf '  - %s\n' "${FAILED[@]}"
fi
