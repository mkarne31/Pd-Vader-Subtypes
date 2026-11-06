"""PPMI data and results must stay outside the repo folder (src/paths.py)."""
import os

import pytest

from src import paths


def test_folders_inside_repo_are_refused(monkeypatch):
    monkeypatch.delenv("PPMI_DATA_DIR", raising=False)
    monkeypatch.delenv("PPMI_RESULTS_DIR", raising=False)
    for inside in [paths.REPO_ROOT, paths.REPO_ROOT / "data", paths.REPO_ROOT / "results" / "rq1"]:
        with pytest.raises(SystemExit, match="inside the repo"):
            paths.outside_repo(inside)
    with pytest.raises(SystemExit, match="inside the repo"):
        paths.results_dir(str(paths.REPO_ROOT / "results"))
    monkeypatch.setenv("PPMI_DATA_DIR", str(paths.REPO_ROOT / "data"))
    with pytest.raises(SystemExit, match="inside the repo"):
        paths.data_dir()


def test_symlink_into_repo_is_refused(tmp_path):
    link = tmp_path / "data"
    os.symlink(paths.REPO_ROOT, link)
    with pytest.raises(SystemExit, match="inside the repo"):
        paths.outside_repo(link)


def test_environment_variables_and_defaults(tmp_path, monkeypatch):
    data = tmp_path / "ppmi_data"
    data.mkdir()
    monkeypatch.setenv("PPMI_DATA_DIR", str(data))
    monkeypatch.setenv("PPMI_RESULTS_DIR", str(tmp_path / "results"))
    assert paths.data_dir() == data.resolve()
    assert paths.results_dir(name="rq1_quick") == (tmp_path / "results" / "rq1_quick").resolve()
    other = tmp_path / "other"
    assert paths.results_dir(str(other), "rq1") == other.resolve()      # --out wins over the variable


def test_missing_data_folder_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("PPMI_DATA_DIR", str(tmp_path / "does_not_exist"))
    with pytest.raises(SystemExit, match="does not exist"):
        paths.data_dir()


def test_main_checkout_is_refused_from_a_worktree(tmp_path, monkeypatch):
    main = tmp_path / "main"
    wt = main / ".claude" / "worktrees" / "feat"
    (main / ".git" / "worktrees" / "feat").mkdir(parents=True)
    wt.mkdir(parents=True)
    (wt / ".git").write_text(f"gitdir: {main}/.git/worktrees/feat\n")
    assert paths._main_checkout_root(wt) == main.resolve()
    assert paths._main_checkout_root(main) is None              # .git is a directory
    assert paths._main_checkout_root(tmp_path / "nowhere") is None
    other = tmp_path / "other_root"
    other.mkdir()
    monkeypatch.setattr(paths, "REPO_ROOT", other.resolve())    # pretend the code runs from `other`
    monkeypatch.setattr(paths, "_main_checkout_root", lambda repo=None: main.resolve())
    for inside in [main / "results", main / "data" / "x", other / "results"]:
        with pytest.raises(SystemExit, match="inside the repo"):
            paths.outside_repo(inside)
    assert paths.outside_repo(tmp_path / "elsewhere") == (tmp_path / "elsewhere").resolve()
