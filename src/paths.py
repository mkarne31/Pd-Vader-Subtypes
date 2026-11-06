"""Where the PPMI data and all results live: OUTSIDE the repo folder.

The PPMI Data Use Agreement (Appendix A) forbids applying AI tools, including AI coding agents, to
individual-level PPMI data. Keeping the data and every patient-level output outside the repo means
an AI coding tool working in the repo cannot read them by accident.

Set the two folders once per machine (e.g. in ~/.bashrc or ~/.zshrc):

    export PPMI_DATA_DIR=~/PPMI/data          # the PPMI study-data CSVs
    export PPMI_RESULTS_DIR=~/PPMI/results    # every output (patient-level files included)

or pass --data-dir / --out to a script. Without either, ~/PPMI/data and ~/PPMI/results are used.
Paths inside the repo folder are refused.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = "~/PPMI/data"
DEFAULT_RESULTS_DIR = "~/PPMI/results"


def _main_checkout_root(repo=None):
    """Root of the main checkout when `repo` is a worktree (its .git is a file "gitdir: <main>/.git/
    worktrees/<name>"); None if .git is a directory or unreadable."""
    try:
        text = ((repo or REPO_ROOT) / ".git").read_text().strip()
        if text.startswith("gitdir:"):
            gitdir = Path(text[len("gitdir:"):].strip())
            if gitdir.parent.name == "worktrees":
                return gitdir.parent.parent.parent.resolve()      # <main>/.git/worktrees/<name> -> <main>
    except (OSError, ValueError):
        pass
    return None


def repo_roots():
    """The current checkout plus, inside a worktree, the main checkout."""
    roots = {REPO_ROOT}
    main = _main_checkout_root()
    if main is not None:
        roots.add(main)
    return roots


def _inside_repo(p):
    return any(p == r or r in p.parents for r in repo_roots())


def outside_repo(path, what="folder"):
    """Return `path` as an absolute Path, or stop if it (or what it links to) is inside the repo."""
    given = Path(os.path.expandvars(str(path))).expanduser().absolute()
    real = given.resolve()
    if _inside_repo(given) or _inside_repo(real):
        raise SystemExit(
            f"The {what} {given} is inside the repo folder {REPO_ROOT}.\n"
            "PPMI data and results must stay outside the repo (PPMI Data Use Agreement). "
            "Set PPMI_DATA_DIR / PPMI_RESULTS_DIR or pass a path outside the repo; see src/paths.py.")
    return real


def data_dir(arg=None):
    """Folder with the PPMI CSVs: --data-dir, else $PPMI_DATA_DIR, else ~/PPMI/data. Must exist."""
    p = outside_repo(arg or os.environ.get("PPMI_DATA_DIR") or DEFAULT_DATA_DIR, "PPMI data folder")
    if not p.is_dir():
        raise SystemExit(f"PPMI data folder {p} does not exist. Download the PPMI CSVs into it, "
                         "or point PPMI_DATA_DIR / --data-dir at the folder that has them.")
    return p


def results_dir(arg=None, name=""):
    """Output folder: --out, else $PPMI_RESULTS_DIR/<name>, else ~/PPMI/results/<name>."""
    base = os.environ.get("PPMI_RESULTS_DIR") or DEFAULT_RESULTS_DIR
    return outside_repo(arg or os.path.join(base, name), "results folder")
