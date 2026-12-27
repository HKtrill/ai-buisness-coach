"""The Phase 1 identity check on the real history, in a clone that shares the repository's objects and has no files checked out.

The clone keeps the owner's worktrees, tags and files out of these tests. The fitted files are made up: their recorded digests can be
checked only on the machine that holds them. That machine also has the real notebook copies at the paths the records state, so the
fixture moves those paths into the test's own folder on every system, and refuses a check that would look at a file outside it."""
import copy
import hashlib
import os
import shutil
import subprocess
from pathlib import Path, PureWindowsPath

import pytest

from cascade_workbench import manifest as M, phase1 as H, reference as R

REPO, PIPELINE = M.BANK.parents[1], M.BANK
sha = lambda data: hashlib.sha256(data).hexdigest()


def git(*args, cwd=REPO):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout


def _has(commit):
    return subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=REPO, capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(not (_has(H.SOURCE) and _has(H.TAG_COMMIT)), reason=(
    "this clone does not hold the Phase 1 commits: git fetch --unshallow"))


@pytest.fixture
def clone(tmp_path, monkeypatch):
    home = tmp_path / "a clone"
    git("clone", "--quiet", "--shared", "--no-checkout", str(REPO), str(home))
    if not git("tag", "-l", H.TAG, cwd=home).strip():
        pytest.skip("this clone does not hold the Phase 1 tag")
    bank = home / "prototype" / "bank_pipeline"
    shutil.copytree(PIPELINE / H.FOLDER, bank / H.FOLDER)
    monkeypatch.setattr(M, "BANK", bank)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.delenv(H.NOTEBOOK_ENV, raising=False)
    monkeypatch.setattr(H, "recorded_places", lambda recorded: [tmp_path / "recorded place" / PureWindowsPath(recorded).name])
    real = H._hash

    def inside(name, places, *a, **k):
        outside = [str(p) for p in places if not p.resolve().is_relative_to(tmp_path.resolve())]
        assert not outside, f"{name}: this test would look at {outside}"
        return real(name, places, *a, **k)
    monkeypatch.setattr(H, "_hash", inside)
    return bank


def default_places(tmp_path):
    """Every folder that is searched when none is named, inside the test's own folder."""
    return dict(beside=tmp_path / "pr39_c6_notebooks", projects=tmp_path / "home" / "projects" / "pr39_c6_notebooks",
                recorded=tmp_path / "recorded place")


@pytest.fixture
def complete(clone, tmp_path, monkeypatch):
    """Made-up fitted files and notebook copies, with their digests put into the records this check reads."""
    checks, records = H.read_records()
    records, store, notebooks = copy.deepcopy(records), tmp_path / "store", tmp_path / "notebook copies"
    notebooks.mkdir()
    for files in (records["upstream_pins"]["files"], records["execution_glass"]["produced"], records["execution_blackbox"]["produced"]):
        for f in files.values():
            path = store / f["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f["path"].encode())
            f.update(sha256=sha(path.read_bytes()), bytes=path.stat().st_size)
    for f in records["phase1_freeze"]["baseline"]["artifacts"].values():
        f["sha256"] = next((g["sha256"] for g in records["upstream_pins"]["files"].values() if g["path"] == f["path"]), f["sha256"])
    for arm, x in records["phase1_freeze"]["executions"].items():
        for kind in ("input_copy", "executed_copy"):
            path = notebooks / PureWindowsPath(x[kind]["path"]).name
            path.write_bytes(path.name.encode())
            x[kind]["sha256"] = sha(path.read_bytes())
            ran = records[f"execution_{arm}"]["execution"]
            if isinstance(ran[kind], dict):
                ran[kind]["sha256"] = x[kind]["sha256"]
    monkeypatch.setattr(H, "read_records", lambda: (checks, records))
    return R.Stores(store), notebooks


def quiet(*a, **k):
    pass


def failing(result, state):
    return [c["check"] for c in result["checks"] if c["status"] == state and c["required"]]


def test_the_history_the_records_and_the_code_identities_hold_together(clone):
    """The accepted evidence that Git holds: everything but the fitted files and the notebook copies, which only one machine has."""
    r = H.verify(R.Stores(clone), say=quiet)
    assert r["status"] == "incomplete" and not failing(r, H.FAILED), failing(r, H.FAILED)
    done = {c["check"] for c in r["checks"] if c["status"] == H.VERIFIED}
    assert {f"source code: {part} identity of {name}" for part in ("production", "analysis") for name in H.RECORDS} <= done
    assert {f"record {name}: working copy and sidecar" for name in (*H.RECORDS, "upstream_pins")} <= done
    assert {"source commit: tree", "tag: object and commit", "tag: a later commit with other code", "tags: none moved, added or removed",
            "temporary worktree: removed, others untouched", "execution glass: it ran the source commit's notebook"} <= done
    gone = failing(r, H.MISSING)
    assert len([c for c in gone if c.startswith("artifact")]) == 10 and len([c for c in gone if c.startswith("notebook")]) == 4
    assert all(c["expected"] and "not found at" in c["detail"] for c in r["checks"] if c["status"] == H.MISSING)
    assert "--notebooks" in r["next_step"] and "PR 40" in r["tag_differs"]
    production = next(c for c in r["checks"] if c["check"] == "source code: production identity of preflight")["found"]
    assert production["code_sha256"].startswith("9bcddf74") and production["files"] == 437


def test_complete_evidence_is_verified(complete):
    stores, notebooks = complete
    r = H.verify(stores, notebooks, say=quiet)
    assert r["status"] == "verified" and r["next_step"] == "", failing(r, H.FAILED) + failing(r, H.MISSING)


@pytest.mark.parametrize("what", ["fitted file altered", "fitted file gone", "notebook altered", "notebook gone"])
def test_one_wrong_or_missing_file_is_named(complete, tmp_path, what):
    """Also on a machine that has good copies of the notebooks in every other place."""
    stores, notebooks = complete
    for place in default_places(tmp_path).values():
        shutil.copytree(notebooks, place)
    path = next(iter(sorted((stores.root / "models" / "ebm").iterdir()))) if "fitted" in what else notebooks / f"{H.RUN}_glass_executed.ipynb"
    path.unlink() if "gone" in what else path.write_bytes(path.read_bytes() + b" ")
    r = H.verify(stores, notebooks, say=quiet)
    named = failing(r, H.MISSING if "gone" in what else H.FAILED)
    assert r["status"] == ("incomplete" if "gone" in what else "failed") and len(named) == 1
    assert ("stage3.ebm" if "fitted" in what else "notebook glass executed_copy") in named[0]


@pytest.mark.parametrize("named", ["argument", "variable", "argument before variable"])
@pytest.mark.parametrize("folder", ["empty", "absent"])
def test_a_named_folder_is_the_only_place(complete, tmp_path, monkeypatch, named, folder):
    """Good copies in every default place do not stand in for the ones that a named folder lacks."""
    stores, notebooks = complete
    for place in default_places(tmp_path).values():
        shutil.copytree(notebooks, place)
    other = tmp_path / "another folder"
    if folder == "empty":
        other.mkdir()
    if named != "argument":
        monkeypatch.setenv(H.NOTEBOOK_ENV, str(other if named == "variable" else notebooks))
    r = H.verify(stores, None if named == "variable" else other, say=quiet)
    gone = [c for c in r["checks"] if c["status"] == H.MISSING and c["required"]]
    assert r["status"] == "incomplete" and not failing(r, H.FAILED) and len(gone) == 4
    assert all(c["check"].startswith("notebook") and Path(c["detail"].removeprefix("not found at ")).parent == other for c in gone)


@pytest.mark.parametrize("where", ["beside", "projects", "recorded"])
def test_without_a_named_folder_each_default_place_is_searched(complete, tmp_path, where):
    stores, notebooks = complete
    place = default_places(tmp_path)[where]
    place.parent.mkdir(parents=True, exist_ok=True)
    notebooks.rename(place)
    r = H.verify(stores, say=quiet)
    found = {Path(c["detail"]).parent for c in r["checks"] if c["check"].startswith("notebook") and c["detail"]}
    assert r["status"] == "verified" and found == {place}, failing(r, H.FAILED) + failing(r, H.MISSING)


def test_an_altered_copy_is_not_passed_over_for_a_good_one(complete, tmp_path):
    stores, notebooks = complete
    for place in default_places(tmp_path).values():
        shutil.copytree(notebooks, place)
    path = default_places(tmp_path)["beside"] / f"{H.RUN}_glass_executed.ipynb"
    path.write_bytes(path.read_bytes() + b" ")
    r = H.verify(stores, say=quiet)
    assert r["status"] == "failed" and failing(r, H.FAILED) == ["notebook glass executed_copy"]


RECORDED = r"C:\somewhere\pr39_c6_notebooks\a copy.ipynb"


@pytest.mark.parametrize("windows", [True, False])
def test_the_recorded_path_is_the_last_default_place_on_windows_only(tmp_path, monkeypatch, windows):
    monkeypatch.setattr(H, "_git", lambda *a, **k: str(tmp_path / "repository") + "\n")
    monkeypatch.setattr(H.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    monkeypatch.delenv(H.NOTEBOOK_ENV, raising=False)
    monkeypatch.setattr(H, "WINDOWS", windows)
    folder, home = tmp_path / "pr39_c6_notebooks", tmp_path / "home" / "projects" / "pr39_c6_notebooks"
    assert H.notebook_places(RECORDED) == [folder / "a copy.ipynb", home / "a copy.ipynb", *([Path(RECORDED)] if windows else [])]
    assert H.notebook_places(RECORDED, tmp_path) == [tmp_path / "a copy.ipynb"], "a named folder is the only place"


def test_the_recorded_path_follows_the_system():
    assert H.WINDOWS == (os.name == "nt")


def test_these_tests_cannot_look_at_the_real_notebook_copies(clone, monkeypatch):
    """With the recorded paths as Windows would use them, the fixture stops the check before it looks at a file."""
    monkeypatch.setattr(H, "recorded_places", lambda recorded: [Path(recorded)])
    with pytest.raises(AssertionError, match="this test would look at"):
        H.notebook_copies(H.read_records()[1])


def test_an_altered_record_fails_against_the_commit(clone):
    path = clone / H.FOLDER / "reproduction.json"
    data = path.read_bytes().replace(b'"passed": true', b'"passed":  true', 1)
    path.write_bytes(data)
    path.with_name(path.name + ".sha256").write_text(sha(data) + "\n")                   # its own sidecar agrees with it
    assert failing(dict(checks=H.read_records()[0]), H.FAILED) == ["record reproduction: working copy and sidecar"]


@pytest.mark.parametrize("breaks", ["the identity cannot be computed", "git refuses the worktree"])
def test_a_failure_leaves_no_worktree_behind(clone, tmp_path, monkeypatch, breaks):
    other = tmp_path / "the owner's worktree"
    git("worktree", "add", "--quiet", "--detach", "--no-checkout", str(other), H.SOURCE, cwd=clone)
    before = git("worktree", "list", cwd=clone)
    if breaks == "git refuses the worktree":
        real = H._git
        monkeypatch.setattr(H, "_git", lambda *a, **k: (_ for _ in ()).throw(subprocess.CalledProcessError(1, "git", stderr="no space left"))
                            if "add" in a else real(*a, **k))
    else:
        monkeypatch.setattr(H.sys, "executable", shutil.which("git"))
    checks = H.code_checks({})
    assert [c["status"] for c in checks] == [H.FAILED] and checks[0]["detail"]
    assert git("worktree", "list", cwd=clone) == before and other.is_dir()


def test_a_missing_commit_or_tag_is_missing_and_the_rest_still_runs(clone, monkeypatch):
    monkeypatch.setattr(H, "SOURCE", "0" * 40)
    r = H.verify(R.Stores(clone), say=quiet)
    assert r["status"] == "incomplete" and "git fetch origin" in r["checks"][0]["detail"]


def test_a_moved_tag_is_found_and_never_put_back(clone):
    git("tag", "-f", H.TAG, H.SOURCE, cwd=clone)
    r = H.verify(R.Stores(clone), say=quiet)
    assert "tag: object and commit" in failing(r, H.FAILED) and git("rev-parse", H.TAG, cwd=clone).strip() == H.SOURCE


def test_nothing_historical_is_run():
    """The only code of the source commit that runs is ``code_identity``, which hashes files."""
    text = Path(H.__file__).read_text(encoding="utf-8")
    code = text.split('"""', 2)[2]
    assert "from phase1_reproduction.runner import code_identity as c" in code and code.count("phase1_reproduction") == 2
    assert not any(word in code for word in ("joblib", "pickle", "nbclient", "nbconvert", "runpy", '"tag", "-', "--force-with", "worktree\", \"prune"))


def test_the_command_reports_incomplete_evidence_with_exit_code_two(clone, tmp_path, capsys):
    from cascade_workbench.__main__ import main
    out = tmp_path / "phase1.json"
    assert main(["phase1", "--store", str(clone), "--out", str(out)]) == 2 and out.is_file()
    assert "Phase 1 identity: incomplete" in capsys.readouterr().out
