"""Helpers shared by the pipelines that start from a finished RQ1 run.

A finished RQ1 run folder (default $PPMI_RESULTS_DIR/rq1) holds the cached LTJMM fit (ltjmm.npz) and the
consensus subtypes (subtypes.csv). Both are PATIENT-LEVEL: the pipelines read them in a plain terminal and
write aggregate summaries only. Never open them with an AI tool.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ppmi_config as C
from src.paths import DEFAULT_RESULTS_DIR, outside_repo

MIN_CELL = 5            # counts below this are shown as "<5" in shareable summaries
LATENT_TIMES = (-10.0, 0.0, 10.0)


def small(n):
    """A count for a shareable summary: "<5" for 1-4, else the integer."""
    n = int(n)
    return f"<{MIN_CELL}" if 0 < n < MIN_CELL else n


def jsonable(o):
    """Plain-JSON version of nested dicts/lists/arrays; NaN and inf become None."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def write_json(path, obj):
    Path(path).write_text(json.dumps(jsonable(obj), indent=2, allow_nan=False))


def make_logger(out, args=None):
    """log(msg) that prints with the elapsed minutes and appends to OUT/run.log."""
    t0 = time.time()
    logfile = Path(out) / "run.log"
    with open(logfile, "a") as f:
        f.write(f"\n=== run started {time.strftime('%Y-%m-%d %H:%M:%S')} args={args}\n")

    def log(msg=""):
        line = f"[{(time.time() - t0) / 60:6.1f} min] {msg}"
        print(line, flush=True)
        with open(logfile, "a") as f:
            f.write(line + "\n")
    return log


def results_base():
    return os.environ.get("PPMI_RESULTS_DIR") or DEFAULT_RESULTS_DIR


def rq1_dir(arg=None, name="rq1"):
    """The RQ1 results folder: --rq1, else $PPMI_RESULTS_DIR/<name>. Must be outside the repo and exist."""
    p = outside_repo(arg or os.path.join(results_base(), name), "RQ1 results folder")
    if not p.is_dir():
        raise SystemExit(f"RQ1 results folder {p} not found. Run `python -m src.pipelines.rq1_reproduce` first, "
                         "or pass --rq1 with the folder that holds ltjmm.npz and subtypes.csv.")
    return p


def load_rq1(folder, latent_times=LATENT_TIMES):
    """VaDER input and consensus labels of a finished RQ1 run, aligned to the LTJMM subjects.

    Returns dict(X, M, subjects, subtype, fast, female, k, outcomes, ltjmm_diagnostics). X and M are rebuilt from
    the cached LTJMM fit exactly as rq1_reproduce does (latent_time_scores at -10, 0, +10 years).
    """
    from src.ltjmm import ltjmm

    folder = Path(folder)
    for f in ("ltjmm.npz", "subtypes.csv"):
        if not (folder / f).is_file():
            raise SystemExit(f"{folder / f} not found: is {folder} a finished RQ1 run folder?")
    res = ltjmm.LTJMMResult.load(folder / "ltjmm.npz")
    X, M, _ = ltjmm.latent_time_scores(res, latent_times)
    tab = pd.read_csv(folder / "subtypes.csv").drop_duplicates(C.ID).set_index(C.ID)
    subjects = np.asarray(res.subjects)
    missing = [p for p in subjects if p not in tab.index]
    if missing:
        raise SystemExit(f"{len(missing)} LTJMM patients have no row in subtypes.csv: the two files come from "
                         "different runs")
    tab = tab.loc[subjects]
    return {"X": X, "M": M, "subjects": subjects, "subtype": tab["subtype"].to_numpy(dtype=int),
            "fast": tab["fast"].to_numpy(dtype=int), "female": tab["female"].to_numpy(dtype=int),
            "k": int(tab["subtype"].max()) + 1, "outcomes": [str(o) for o in res.outcomes],
            "ltjmm_diagnostics": dict(res.diagnostics)}


def fake_rq1_run(folder, n=80, seed=0, fast_share=0.4, subjects=None, female=None):
    """Write a made-up RQ1 run folder (ltjmm.npz + subtypes.csv) for tests: fast patients have steeper slopes.
    `subjects` / `female` (optional) reuse the ids and sexes of a made-up PPMI download. Synthetic data only."""
    from src.ltjmm import ltjmm

    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    subjects = np.arange(1001, 1001 + n) if subjects is None else np.asarray(subjects)
    n = len(subjects)
    fast = (rng.random(n) < fast_share).astype(int)
    female = (rng.random(n) < 0.35).astype(int) if female is None else np.asarray(female, dtype=int)
    D = len(ltjmm.OUTCOMES)
    slope = (0.01 + 0.03 * fast)[:, None] + rng.normal(0, 0.006, (n, D))
    level = rng.normal(0.2, 0.05, (n, D))
    delta = rng.normal(0, 2, n)
    diag = {"rhat_max_all": 1.01, "rhat_max_population": 1.01, "rhat_ok": True, "n_divergent": 0,
            "chains": 4, "iter_warmup": 10, "iter_sampling": 10, "thin": 1, "seed": 1, "elapsed_minutes": 0.0}
    ltjmm.LTJMMResult(subjects, list(ltjmm.OUTCOMES), slope, level, delta, diag, "fake").save(folder / "ltjmm.npz")
    pd.DataFrame({C.ID: subjects, "subtype": fast, "fast": fast, "female": female, "stability": 1.0}).to_csv(
        folder / "subtypes.csv", index=False)
    return {"subjects": subjects, "fast": fast, "female": female}
