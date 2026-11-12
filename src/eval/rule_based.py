"""Rule-based clinical subtypes of Parkinson's disease (Fereshtehnejad et al. 2017, Brain), for RQ4.

Four baseline scores, each turned into a "severe" flag by the 75th percentile of the cohort
(for MoCA, where lower is worse, the 25th percentile):

    motor      MDS-UPDRS Part II + Part III            severe if > P75
    cognition  MoCA                                    severe if < P25
    RBD        RBD Screening Questionnaire total       severe if > P75
    autonomic  SCOPA-AUT total                         severe if > P75

    diffuse malignant       motor severe AND at least one non-motor severe, OR all three non-motor severe
    mild motor-predominant  all four scores strictly below the cut-off (above it for MoCA)
    intermediate            everyone else (including scores exactly at a cut-off)

Ties. The paper says "below the 75th percentile" for mild and "> 75th percentile" for severe, which leaves
patients exactly AT a cut-off in neither group (ties="intermediate", our default). MoCA, RBDSQ and the UPDRS are
integer scores, so many patients sit exactly at a percentile. ties="mild" counts a score at the cut-off as
not severe, so mild = no score above its cut-off (the sensitivity analysis). Fereshtehnejad et al. 2017
report 223 mild / 146 intermediate / 52 diffuse malignant of 421 PPMI patients (FERESHTEHNEJAD_2017_PPMI).

A patient with missing scores is classified only when the known scores already decide the subtype
(e.g. severe motor + severe RBD is diffuse malignant whatever cognition is); otherwise
"unclassified". VERIFY the criteria against the paper before reporting results.
"""
import numpy as np
import pandas as pd

MILD, INTERMEDIATE, DIFFUSE, UNCLASSIFIED = ("mild_motor_predominant", "intermediate",
                                            "diffuse_malignant", "unclassified")
ORDER = [MILD, INTERMEDIATE, DIFFUSE]
TIES = ("intermediate", "mild")
FERESHTEHNEJAD_2017_PPMI = {MILD: 223, INTERMEDIATE: 146, DIFFUSE: 52}     # Brain 140:1959, abstract; n = 421


def rbdsq_total(df, core_items, neuro_items):
    """RBDSQ total (0-13) per row: one point per 'yes' on the core items, plus one point if any
    nervous-system disease item is 'yes'. NaN if any core item is missing. Missing disease items
    count as 'no'."""
    core = df.reindex(columns=core_items).apply(pd.to_numeric, errors="coerce")
    core = core.where(core.isin([0, 1]))
    neuro = df.reindex(columns=neuro_items).apply(pd.to_numeric, errors="coerce")
    any_neuro = (neuro == 1).any(axis=1).astype(float)
    total = core.sum(axis=1, min_count=len(core_items)) + any_neuro
    return total.where(core.notna().all(axis=1))


def cutoffs(motor, moca, rbd, scopa, pct=75):
    """Cohort cut-offs (ignoring missing values)."""
    return {"motor": float(np.nanpercentile(motor, pct)),
            "moca": float(np.nanpercentile(moca, 100 - pct)),
            "rbd": float(np.nanpercentile(rbd, pct)),
            "scopa": float(np.nanpercentile(scopa, pct))}


def _flags(x, cut, worse_is_high=True):
    """(severe, below) as float arrays with NaN where x is missing. 'below' = clearly not severe."""
    x = np.asarray(x, dtype=float)
    severe = np.where(np.isnan(x), np.nan, (x > cut) if worse_is_high else (x < cut))
    below = np.where(np.isnan(x), np.nan, (x < cut) if worse_is_high else (x > cut))
    return severe, below


def at_cutoff(motor, moca, rbd, scopa, cuts):
    """Number of patients exactly at each cut-off (the ones the tie rule decides about)."""
    return {name: int(np.sum(np.asarray(x, dtype=float) == cuts[name]))
            for name, x in (("motor", motor), ("moca", moca), ("rbd", rbd), ("scopa", scopa))}


def classify(motor, moca, rbd, scopa, cuts=None, pct=75, ties="intermediate"):
    """Rule-based subtype per patient. Returns (labels as an object array, cut-offs used).

    ties: "intermediate" (a score exactly at its cut-off rules out mild) or "mild" (it counts as not severe)."""
    if ties not in TIES:
        raise ValueError(f"ties must be one of {TIES}")
    cuts = cuts or cutoffs(motor, moca, rbd, scopa, pct)
    m_sev, m_low = _flags(motor, cuts["motor"])
    c_sev, c_low = _flags(moca, cuts["moca"], worse_is_high=False)
    r_sev, r_low = _flags(rbd, cuts["rbd"])
    a_sev, a_low = _flags(scopa, cuts["scopa"])
    nm_sev = np.vstack([c_sev, r_sev, a_sev])            # non-motor: 3 x N, values 1 / 0 / NaN

    any_nm_severe = np.nanmax(np.where(np.isnan(nm_sev), 0, nm_sev), axis=0) == 1
    all_nm_severe = np.all(nm_sev == 1, axis=0)
    diffuse = ((m_sev == 1) & any_nm_severe) | all_nm_severe

    if ties == "intermediate":
        lows = np.vstack([m_low, c_low, r_low, a_low])
    else:                                                # not severe (at or below the cut-off) is enough
        lows = 1.0 - np.vstack([m_sev, c_sev, r_sev, a_sev])
    mild = np.all(lows == 1, axis=0)

    # can diffuse malignant still happen with the missing scores filled in the worst way?
    nm_worst = np.where(np.isnan(nm_sev), 1, nm_sev)
    m_worst = np.where(np.isnan(m_sev), 1, m_sev)
    could_be_diffuse = ((m_worst == 1) & (nm_worst.max(axis=0) == 1)) | np.all(nm_worst == 1, axis=0)
    # can mild still happen? only if no known score is at or above its cut-off
    could_be_mild = np.all((lows == 1) | np.isnan(lows), axis=0)
    complete = ~np.isnan(lows).any(axis=0)

    labels = np.full(len(m_sev), UNCLASSIFIED, dtype=object)
    labels[diffuse] = DIFFUSE
    labels[~diffuse & mild] = MILD
    decided_intermediate = ~diffuse & ~mild & (complete | (~could_be_diffuse & ~could_be_mild))
    labels[decided_intermediate] = INTERMEDIATE
    return labels, cuts
