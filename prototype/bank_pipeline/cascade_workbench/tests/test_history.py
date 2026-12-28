"""Where experiments may be written, that nothing is ever overwritten, and how attempts and scorings are counted. No model is fitted here.

The isolation tests follow the table in section 7 of ``documentation/pr49_planning.md``, row by row. A link is tested with the kinds this system
lets this account make: symbolic links on Linux, macOS and Windows with Developer Mode, junctions on Windows, where they need no privilege."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from cascade_workbench import gate, manifest as M
from cascade_workbench import history as H
from cascade_workbench import reference as R
from cascade_workbench.history import ExperimentError
from corrected_cascade import graph as G
from feature_research import research_records as records
from selective_cascade.closeout import backup as BACKUP

REPO = M.BANK.parents[1]
STEPS = dict(a=dict(source="to do"), b=dict(source="sealed"), c=dict(source="20270101-000000-aaaaaa"))


# =========================================================================== links
def _symlink(link: Path, target: Path) -> None:
    os.symlink(target, link, target_is_directory=target.is_dir())


def _junction(link: Path, target: Path) -> None:
    import _winapi
    _winapi.CreateJunction(str(target), str(link))


def _can(make) -> str:
    """Why this kind of link cannot be made here, or nothing."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        try:
            (Path(d) / "target").mkdir()
            make(Path(d) / "link", Path(d) / "target")
            return ""
        except ImportError:
            return "junctions exist on Windows only"
        except OSError as exc:
            return f"this account cannot create symbolic links here ({exc.strerror or exc}). Windows allows it with Developer Mode"


LINKS = [pytest.param(make, id=name, marks=pytest.mark.skipif(bool(why := _can(make)), reason=why or "-")) for name, make in (
    ("symlink", _symlink), ("junction", _junction))]


def test_what_kinds_of_links_this_account_can_make():
    """Nothing is asked of the account. This only records why some of the link tests did or did not run."""
    from . import bench
    for name, make in (("symbolic link", _symlink), ("junction", _junction)):
        why = _can(make)
        bench.evidence("links", kind=name, can_be_made=not why, reason=why, system=sys.platform)


# =========================================================================== a sealed store outside the repository
def _state(folder: Path) -> dict:
    """The bytes and the time of every file below a folder."""
    return {p.relative_to(folder).as_posix(): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns) for p in sorted(folder.rglob("*"))
            if p.is_file()}


def _package(folder: Path, *files: str, manifest=False, sums=True, line="{0}  {1}", encoding="utf-8", destination=None) -> Path:
    """A backup or an evidence package as this project makes them: files, and a list of them with their digests. The manifest is PR 48's, and names
    the folder as its destination unless it is given another one."""
    made = {f: hashlib.sha256(f.encode()).hexdigest() for f in files}
    for f in files:
        (folder / f).parent.mkdir(parents=True, exist_ok=True)
        (folder / f).write_bytes(f.encode())
    if sums:
        (folder / BACKUP.SUMS).write_text("".join(line.format(d, f) + "\n" for f, d in made.items()), encoding=encoding)
    if manifest:
        (folder / BACKUP.MANIFEST).write_text(json.dumps(dict(kind=BACKUP.MANIFEST_KIND, created_utc="2026-12-01T00:00:00+00:00", stores="x", destination=str(
            destination or folder), files=[dict(path=f, bytes=len(f), sha256=d, copy=str(folder / f)) for f, d in made.items()])))
    return folder


@pytest.fixture
def places(tmp_path, monkeypatch):
    """A sealed store, a backup and accepted notebooks outside the repository, and room for experiments. Whatever a test does, the protected
    files have the same bytes and times after it."""
    store, backup, notebooks = (tmp_path / n for n in ("sealed", "backup", "notebooks"))
    (store / "research_logs" / "pr47").mkdir(parents=True)
    (store / "research_logs" / "pr47" / "model.joblib").write_bytes(b"sealed model")
    _package(backup, "pr47/run/model.joblib", "checks.txt")
    notebooks.mkdir()
    (notebooks / "executed.ipynb").write_text("{}")
    monkeypatch.setenv(R.STORE_ENV, str(store))
    monkeypatch.setenv(H.PROTECTED_ENV, str(notebooks))
    monkeypatch.delenv(H.ROOT_ENV, raising=False)
    monkeypatch.delenv(gate.STATE_ENV, raising=False)
    protected = {p: _state(p) for p in (store, backup, notebooks, M.BANK / "cascade_workbench" / "records")}
    yield tmp_path
    for p, before in protected.items():
        assert _state(p) == before, f"{p} was changed"


def refused(path, *words, **how):
    with pytest.raises(ExperimentError) as e:
        H.open_folder(path, **how)
    assert all(w in str(e.value) for w in words), str(e.value)
    return str(e.value)


# --------------------------------------------------------------------------- absolute, relative and traversing paths
def test_the_repository_is_refused_however_it_is_written(places, monkeypatch):
    inside = M.BANK / "experiments"
    refused(inside, "is inside the repository")
    refused(places / ".." / ".." / Path(*[".."] * 40) / inside.relative_to(inside.anchor), "is inside the repository")      # up to the root and down again
    monkeypatch.chdir(M.BANK)
    refused("experiments", "is inside the repository")
    refused(Path("documentation") / ".." / ".." / "experiments", "is inside the repository")
    refused(REPO, "is inside the repository")
    refused(REPO.parent, "contains the repository")
    assert not inside.exists() and not (REPO / "experiments").exists()


def test_every_configured_protected_place_is_refused(places, monkeypatch, tmp_path_factory):
    refused(places / "sealed" / "mine", "is inside an artifact store")
    refused(places / "notebooks" / "mine", "is inside", H.PROTECTED_ENV)
    refused(places / "backup" / "mine", "is inside a backup or an evidence package")
    refused(places, "contains")
    state = tmp_path_factory.mktemp("state")
    monkeypatch.setenv(gate.STATE_ENV, str(state))
    refused(state / "mine", "the results of the reproduction gate")
    other = tmp_path_factory.mktemp("other")                         # another store, named in Python and not in the environment
    refused(other / "mine", "is inside an artifact store", stores=(other,))
    assert not list(state.iterdir()) and not list(other.iterdir())


OTHERS = {
    "a manifest of another program": ("MANIFEST.json", json.dumps(dict(manifest_version=3, name="An extension", files=["research/x.js"]))),
    "a manifest with files of another kind": ("MANIFEST.json", json.dumps(dict(kind="something/1", files=[dict(path="notes.txt")]))),
    "a manifest that is a list": ("MANIFEST.json", "[1, 2]"), "a manifest that is no JSON": ("MANIFEST.json", "Manifest-Version: 1.0"), "an empty manifest": (
        "MANIFEST.json", ""), "the manifest of a backup that is elsewhere": ("MANIFEST.json", json.dumps(dict(kind=BACKUP.MANIFEST_KIND, files=[
            dict(path="pr47/run/model.joblib")]))),
    "an empty list": ("SHA256SUMS.txt", ""), "a list that is prose": ("SHA256SUMS.txt", "see the evidence folder"),
    "a list with one line that is none": ("SHA256SUMS.txt", "0" * 64 + "  notes.txt\nnot a digest  notes.txt\n"),
    "the list of a package that is elsewhere": ("SHA256SUMS.txt", "".join(f"{'a' * 64}  {f}\n" for f in ("results.json", "logs/01_runner.txt"))),
    "the list of a download that lies here": ("SHA256SUMS.txt", "b" * 64 + "  notes.txt\n"),
    "a list with paths that lead out": ("SHA256SUMS.txt", "c" * 64 + "  ../sealed/x\n" + "c" * 64 + "  notes.txt\n")}


@pytest.mark.parametrize("what", OTHERS)
def test_an_unrelated_manifest_or_checksum_list_protects_nothing(places, what):
    """On the first Windows run such a file lay in a folder above everything, and every experiment below it was refused because of its name."""
    work, (name, text) = places / "work", OTHERS[what]
    for folder in ("some-project", "patches", "research/pr49"):
        (work / folder).mkdir(parents=True)
    (work / "notes.txt").write_text("mine")
    (work / name).write_text(text)
    before = _state(work)
    for at in (work / "research" / "pr49" / "commit3" / "experiments", work / "experiments", work / "new" / "one"):
        folder = H.open_folder(at)
        folder.record(H.STARTED, attempt="one", arm="glass")
        assert folder.path == Path(os.path.realpath(at)) and [e["seq"] for e in H.open_folder(at).entries()] == [1]
    assert {f: s for f, s in _state(work).items() if f in before} == before, "and the file is neither moved nor changed"


PACKAGES = {
    "a checksum list": {}, "PR 48's manifest and its list": dict(manifest=True), "PR 48's manifest alone": dict(manifest=True, sums=False),
    "a list from PowerShell": dict(encoding="utf-16", line="{0} *{1}")}


@pytest.mark.parametrize("what", PACKAGES)
def test_a_genuine_backup_or_evidence_package_is_protected_as_a_whole(places, what):
    package = _package(places / "evidence" / "step9_20270101", "results.json", "logs/01_runner.txt", "pr47/run/model.joblib", **PACKAGES[what])
    (package / "views").mkdir()                                      # what somebody put there later is no part of the list, and lies inside all the same
    (package / "note.txt").write_text("mine")
    before = _state(package)
    for below in ("mine", "deep/down/mine", "logs/mine", "pr47/run/mine", "views/mine"):
        assert "is inside a backup or an evidence package, by its" in refused(package / below, str(package))
    assert _state(package) == before and sorted(p.name for p in package.iterdir() if p.is_dir()) == ["logs", "pr47", "views"]
    assert H.open_folder(package.parent / "experiments").path.is_dir(), "beside it there is room"


def test_a_backup_stays_protected_whatever_else_lies_in_its_folder(places):
    """The independent review's case. The manifest says which folder the backup is, so no other content can outvote it."""
    backup = _package(places / "far" / "backup", "pr47/run/model.joblib", manifest=True)
    before, trial = _state(backup), backup / "trial"
    assert "by its MANIFEST.json" in H._holds(backup, trial)
    for n in (1, 2):
        (backup / f"unrelated_{n}.txt").write_text("mine")
    assert "by its MANIFEST.json" in H._holds(backup, trial), "two files more than the backup has"
    (backup / "repo" / "prototype" / "bank_pipeline" / "corrected_cascade").mkdir(parents=True)
    for n in range(20):
        (backup / f"other {n}").mkdir()
    for below in ("trial", "other 3/mine", "pr47/mine", "deep/down/mine"):
        refused(backup / below, "is inside a backup or an evidence package, by its MANIFEST.json", str(backup))
    assert {f: s for f, s in _state(backup).items() if f in before} == before and not trial.exists()
    (backup / "pr47" / "run" / "model.joblib").unlink()              # PR 48 names files too that an earlier copy elsewhere already holds
    refused(trial, "by its MANIFEST.json")
    manifest = json.loads((backup / BACKUP.MANIFEST).read_text())
    (backup / BACKUP.MANIFEST).write_text(json.dumps(dict(manifest, files=[dict(name="without a path")])))
    refused(trial, "by its MANIFEST.json")


@pytest.mark.parametrize("make", LINKS)
def test_a_backup_is_known_by_its_destination_under_another_name(places, make):
    backup = places / "far" / "backup"
    backup.mkdir(parents=True)
    make(places / "short", backup)
    _package(backup, "pr47/run/model.joblib", manifest=True, sums=False, destination=places / "short")
    for n in range(5):
        (backup / f"other {n}.txt").write_text("mine")
    refused(backup / "trial", "by its MANIFEST.json")
    refused(places / "short" / "trial", "leads to", "by its MANIFEST.json")


@pytest.mark.parametrize("destination", ("elsewhere", "relative", "", None, 7))
def test_a_backup_manifest_from_elsewhere_does_not_take_over_a_working_folder(places, destination):
    """It came here with its files, among other work. The files stay protected, and the folder is no backup."""
    named = str(places / "elsewhere") if destination == "elsewhere" else destination
    work = _package(places / "work", "pr47/run/model.joblib", manifest=True, sums=False)
    body = json.loads((work / BACKUP.MANIFEST).read_text())
    (work / BACKUP.MANIFEST).write_text(json.dumps(dict(body, destination=named)))
    for other in ("patches", "notes", "research/pr49"):
        (work / other).mkdir(parents=True)
    refused(work / "pr47" / "run" / "mine", "by its MANIFEST.json")
    assert H.open_folder(work / "research" / "pr49" / "experiments").path.is_dir() and H.open_folder(work / "new").path.is_dir()


def test_a_package_unpacked_among_other_folders_protects_its_own_files(places):
    """Somebody unpacked an evidence package where they work. The folder is no package for that. What the package put there still is."""
    work = _package(places / "work", *(f"file_{n}.txt" for n in range(30)), "logs/a.txt", "refit/plan.txt")
    (work / "repo" / "prototype" / "bank_pipeline" / "corrected_cascade").mkdir(parents=True)
    for below in ("research/pr49", "patches"):
        (work / below).mkdir(parents=True)
    refused(work / "logs" / "mine", "is inside a backup or an evidence package, by its SHA256SUMS.txt", str(work))
    refused(work / "refit" / "deep" / "mine", "is inside a backup or an evidence package")
    refused(work / "repo" / "mine", "is inside a checkout of this project")
    assert H.open_folder(work / "research" / "pr49" / "experiments").path.is_dir() and H.open_folder(work / "new").path.is_dir()


def test_a_list_above_everything_protects_the_folders_of_its_files_and_not_their_neighbours(places):
    """A genuine list in the folder of all projects, about evidence that lies deeper in the folder where new evidence goes too."""
    work = _package(places / "work", *(f"research/pr{n}/final/{f}" for n in (46, 47, 48) for f in ("result.json", "logs/a.txt")))
    (work / "repo" / "prototype" / "bank_pipeline" / "corrected_cascade").mkdir(parents=True)
    before = _state(work)
    for below in ("research", "research/pr48", "research/pr48/final", "research/pr48/final/mine", "research/pr47/final/logs/deep/mine"):
        refused(work / below, "a backup or an evidence package, by its SHA256SUMS.txt", str(work))
    assert _state(work) == before
    for beside in ("research/pr49/commit3/experiments", "research/pr48/again", "experiments"):
        assert H.open_folder(work / beside).path.is_dir()


@pytest.mark.parametrize("make", LINKS)
def test_a_link_into_a_package_nobody_configured_is_followed_and_refused(places, make):
    make(places / "short", _package(places / "far" / "evidence", "results.json", "logs/a.txt"))
    refused(places / "short" / "mine", "leads to", "is inside a backup or an evidence package")


def test_a_list_that_cannot_be_read_is_no_reason_to_go_on(places, monkeypatch):
    (places / "work").mkdir()
    (places / "work" / "SHA256SUMS.txt").write_text("x")

    def closed(path):
        raise PermissionError(13, "Permission denied", str(path))
    monkeypatch.setattr(H, "_read", closed)
    refused(places / "work" / "mine", "cannot be read, so nobody can say whether", "Permission denied")


def test_a_protected_place_that_nobody_configured_is_found_by_what_it_holds(places, monkeypatch):
    monkeypatch.delenv(R.STORE_ENV)
    refused(places / "sealed" / "deep" / "mine", "is inside an artifact store")
    clone = places / "clone"
    (clone / "prototype" / "bank_pipeline" / "corrected_cascade").mkdir(parents=True)
    refused(clone / "mine", "is inside a checkout of this project")
    mine = H.open_folder(places / "mine")
    refused(mine.path / "attempts" / "x", "is inside another experiment folder")


def test_the_accepted_notebooks_are_protected_where_commit_2_looks_for_them(places, monkeypatch):
    from cascade_workbench import phase1
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: places / "home"))
    monkeypatch.delenv(phase1.NOTEBOOK_ENV, raising=False)
    looked = {p.parent for p in phase1.notebook_places("a.ipynb")[:2]}
    assert looked == {REPO.parent / H.NOTEBOOKS, places / "home" / "projects" / H.NOTEBOOKS}
    for folder in looked:
        refused(folder / "mine", "is inside the accepted notebooks")
    monkeypatch.setenv(phase1.NOTEBOOK_ENV, str(places / "elsewhere"))
    refused(places / "elsewhere" / "mine", "is inside the accepted notebooks")


@pytest.mark.parametrize("make", LINKS)
def test_a_protected_place_is_known_under_every_name_it_has(places, make, monkeypatch):
    """A folder can be mounted a second time or shared, and then no link leads to it. Making a mount needs an administrator, so this takes a link
    and keeps it from being followed. The file system still says which folder it is."""
    make(places / "mounted", places / "sealed" / "research_logs")
    monkeypatch.delenv(R.STORE_ENV)
    monkeypatch.setenv(H.PROTECTED_ENV, str(places / "sealed" / "research_logs"))
    monkeypatch.setattr(os.path, "realpath", lambda p, **how: os.path.abspath(p))
    refused(places / "mounted" / "deep" / "mine", "under another name")


def test_a_name_that_only_starts_like_a_protected_one_is_allowed(places):
    assert H.open_folder(places / "sealed-2").path.name == "sealed-2"
    assert H.open_folder(Path(str(places / "notebooks") + "extra")).path.name == "notebooksextra"


def test_a_folder_with_other_content_is_refused_and_the_environment_names_the_default(places, monkeypatch):
    (places / "mine").mkdir()
    (places / "mine" / "notes.txt").write_text("mine")
    refused(places / "mine", "holds other files")
    assert os.listdir(places / "mine") == ["notes.txt"]
    refused(None, "no folder for experiments is set", H.ROOT_ENV)
    monkeypatch.setenv(H.ROOT_ENV, str(places / "fresh"))
    assert H.open_folder().path == Path(os.path.realpath(places / "fresh"))


# --------------------------------------------------------------------------- links at any level
def test_a_folder_too_deep_for_windows_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "WINDOWS", True)
    deep = tmp_path / ("d" * (260 - H.BELOW - len(str(tmp_path)) - 1))
    with pytest.raises(ExperimentError, match="too long a name"):
        H.open_folder(deep)
    assert not deep.exists() and H.open_folder(deep.with_name(deep.name[1:])).path.is_dir()
    monkeypatch.setattr(H, "WINDOWS", False)
    assert H.open_folder(deep).path.is_dir()


def test_a_folder_that_cannot_be_made_is_refused_with_the_reason(places):
    """On Windows the usual case is a drive that is not there."""
    (places / "notes.txt").write_text("mine")
    refused(places / "notes.txt" / "experiments", "cannot be made or written to: ", "notes.txt")


@pytest.mark.parametrize("make", LINKS)
def test_a_link_to_a_protected_place_is_followed_and_refused(places, make):
    make(places / "leaf", places / "sealed")
    refused(places / "leaf", "leads to", "is inside an artifact store")
    refused(places / "leaf" / "deeper" / "still", "leads to", "is inside an artifact store")
    (places / "a").mkdir()
    make(places / "a" / "middle", REPO)
    refused(places / "a" / "middle" / "prototype" / "x", "leads to", "is inside the repository")
    make(places / "a" / "second", places / "a" / "middle")           # a link to a link
    refused(places / "a" / "second" / "x", "leads to", "is inside the repository")
    refused(places / "a" / "middle" / "prototype" / ".." / "x", "leads to", "is inside the repository")


@pytest.mark.parametrize("make", LINKS)
def test_a_link_to_a_free_place_is_followed(places, make):
    (places / "elsewhere").mkdir()
    make(places / "short", places / "elsewhere")
    assert H.open_folder(places / "short").path == Path(os.path.realpath(places / "elsewhere"))


@pytest.mark.parametrize("make", LINKS)
@pytest.mark.parametrize("name", ("attempts", "history"))
def test_a_link_planted_inside_an_experiment_folder_is_refused(places, make, name):
    folder = H.open_folder(places / "mine")
    make(folder.path / name, places / "sealed" / "research_logs")
    with pytest.raises(ExperimentError, match="through a link"):
        folder.new_attempt() if name == "attempts" else folder.record(H.STARTED, attempt="x")


@pytest.mark.parametrize("make", LINKS)
def test_an_experiment_folder_that_was_replaced_by_a_link_is_refused(places, make):
    folder = H.open_folder(places / "mine")
    folder.path.rename(places / "moved")
    make(places / "mine", places / "sealed")
    with pytest.raises(ExperimentError, match="is inside an artifact store"):
        folder.new_attempt()


# --------------------------------------------------------------------------- hard links and existing names
def _hard(link: Path, target: Path) -> None:
    try:
        os.link(target, link)
    except OSError as exc:
        pytest.skip(f"this file system has no hard links: {exc}")


def test_no_existing_name_is_ever_written_through(places):
    """A hard link is the sealed file itself. A write to it, or a replacement that kept the inode, would reach the store."""
    from corrected_cascade.store import StateError
    sealed, folder = places / "sealed" / "research_logs" / "pr47" / "model.joblib", H.open_folder(places / "mine")
    folder.record(H.STARTED, attempt="one", arm="glass")
    _hard(folder.path / "history" / "000002.json", sealed)
    with pytest.raises(ExperimentError, match="was altered"):        # the history is read before an entry is added to it
        folder.record(H.STARTED, attempt="two", arm="glass")
    with pytest.raises(Exception, match="nothing is overwritten"):
        H._files().write_new(folder.path / "history" / "000002.json", b"x")
    a = folder.new_attempt()
    (a.path / a.store.run_id).mkdir()
    _hard(a.path / a.store.run_id / "plan.json", sealed)
    with pytest.raises((records.RecordError, FileExistsError, StateError)):
        a.store.start(seeds={}, plan=dict(attempt=a.id))


def test_a_lock_file_that_is_another_file_is_not_opened(places):
    from selective_cascade.corrections import runs
    folder = H.open_folder(places / "mine")
    (folder.path / "history").mkdir()
    _hard(folder.path / "history" / runs.SESSION_LOCK, places / "sealed" / "research_logs" / "pr47" / "model.joblib")
    with pytest.raises(ExperimentError, match="another file than the lock"):
        folder.record(H.STARTED, attempt="one", arm="glass")


def test_a_lock_file_that_several_first_uses_wrote_into_still_works(places):
    """PR 48's lock writes a byte into an empty file before it holds it, so processes that meet at the first use leave more than one."""
    from selective_cascade.corrections import runs
    folder = H.open_folder(places / "mine")
    (folder.path / "history").mkdir()
    (folder.path / "history" / runs.SESSION_LOCK).write_bytes(bytes(3))
    assert folder.record(H.STARTED, attempt="one", arm="glass")["seq"] == 1
    (folder.path / "history" / runs.SESSION_LOCK).write_bytes(b"x" * 65)
    with pytest.raises(ExperimentError, match="another file than the lock"):
        folder.record(H.STARTED, attempt="two", arm="glass")


def test_nothing_in_the_package_can_overwrite_delete_or_reset():
    """No option, function or command for it, in Python or on the command line."""
    import ast
    names = ("history.py", "steps.py", "experiments.py", "results.py", "agreement.py")
    for name in names:
        tree = ast.parse((M.BANK / "cascade_workbench" / name).read_text(encoding="utf-8"))
        called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "") for n in ast.walk(tree) if isinstance(n, ast.Call)}
        assert not called & {"write_over", "write_text", "write_bytes", "unlink", "remove", "rmtree", "rmdir", "rename", "replace_file", "truncate",
                             "remove_run"}, name
        opened = [n.args[1].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "open" and len(n.args) > 1]
        assert set(opened) <= {"xb", "r", "rb"}, name
        defined = {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)} | {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        assert not {d for d in defined if any(w in d.lower() for w in ("overwrite", "reset", "delete", "force", "clear"))}, name


# --------------------------------------------------------------------------- interrupted writes
def _attempt(folder, steps=("a",), **more):
    """An attempt with a start record, as the engine makes one."""
    a = folder.new_attempt()
    with a.lock():
        a.store.start(seeds={}, plan=dict(attempt=a.id, began=H.now(), steps={s: STEPS[s] for s in steps}, **more))
    return a


def _finish(a, step, value=1, fits=None, parents=None, until="receipt"):
    """One step of an attempt, stopped before its receipt or its digest is complete if asked to."""
    import numpy as np
    contract = dict(step=step, value=value)
    digest = G.digest(contract)
    n = a.store.begin(step, contract, digest, worker="test")
    if until == "begun":
        return digest
    if until == "outputs":                                           # what a crash between the outputs and the receipt leaves
        (a.store.node_dir(step) / "outputs").mkdir()
        (a.store.node_dir(step) / "outputs" / "streams.npz").write_bytes(b"partial")
        return digest
    a.store.complete(step, n, digest, objects={}, arrays=dict(x=np.arange(3) * value), record=dict(fits=fits or {}, parents=parents or {}))
    receipt = a.store.receipt_path(step)
    if until == "cut off":
        text = receipt.read_text()
        receipt.write_text(text[:len(text) // 2])
    if until == "no digest":
        receipt.with_name(receipt.name + ".sha256").unlink()
    return digest


@pytest.mark.parametrize("until", ("begun", "outputs", "cut off", "no digest"))
def test_a_step_without_a_complete_receipt_has_no_result(places, until):
    folder = H.open_folder(places / "mine")
    a = _attempt(folder)
    digest = _finish(a, "a", until=until)
    assert a.finished() == {} and a.tally()["fits"] == {}
    assert H.earlier(folder, {"a": digest}) == {"a": []}
    assert a.state == H.INTERRUPTED


def test_a_finished_step_is_found_by_its_contract_alone_and_hashed_again(places):
    from corrected_cascade.store import StateError
    folder = H.open_folder(places / "mine")
    a = _attempt(folder)
    digest = _finish(a, "a", parents=dict(p="1"))
    b = _attempt(folder)
    _finish(b, "a", value=2)
    (found, parents), = H.earlier(folder, {"a": digest})["a"]
    assert (found.source, parents) == (a.id, dict(p="1")) and found.verify("a")["node"] == "a"
    assert H.earlier(folder, {"a": "0" * 64}) == {"a": []}, "an output of the same name was made under another contract"
    with pytest.raises(ExperimentError, match="not the one this experiment was planned with"):
        found._replace(receipt="0" * 64).verify("a")
    out = a.store.node_dir("a") / "outputs" / "streams.npz"
    out.write_bytes(out.read_bytes() + b"x")
    with pytest.raises(StateError, match="does not match"):
        found.verify("a")


@pytest.mark.parametrize("harm", ("cut off", "no digest"))
def test_a_record_that_a_full_disk_cut_off_does_not_lock_the_folder(places, harm):
    folder = H.open_folder(places / "mine")
    a = _attempt(folder)
    folder.record(H.STARTED, attempt=a.id, arm="glass", configuration="c", specification="s", execution=a.id, continues=None)
    _finish(a, "a", fits=dict(ebm_fits=2))
    for name in ("end", "worker"):
        path = a.store.write(name, dict(state=H.COMPLETED))
        if harm == "cut off":
            path.write_text(path.read_text()[:20])
        else:
            path.with_name(path.name + ".sha256").unlink()
    (a.store.node_dir("a") / "contract.json").write_text("{")
    assert (a.end, a.record("worker"), a.state) == (None, None, H.INTERRUPTED) and folder.contract_of("a") is None
    assert folder.counts()["glass"]["interrupted"] == 1 and folder.counts()["glass"]["fits"] == dict(ebm_fits=2)
    assert folder.record(H.ENDED, attempt=a.id, arm="glass", state=H.INTERRUPTED, **a.tally())["seq"] == 2


def test_fits_of_steps_without_a_result_are_counted_as_far_as_anybody_knows(places):
    """A step that failed kept their number. A stopped worker had reported each one."""
    folder = H.open_folder(places / "mine")
    a = _attempt(folder, steps=("a", "b"))
    folder.record(H.STARTED, attempt=a.id, arm="opaque", configuration="c", specification="s", execution=a.id, continues=None)
    _finish(a, "a", fits=dict(xgb_fits=2), parents=dict(b="1"))
    a.store.fail("d", a.store.begin("d", {}, G.digest({}), worker="test"), cause="exception", error="full", record=dict(fits=dict(rf_forests=35)))
    said = [dict(event="progress", step=s, fits=dict(mlp_fits=n)) for s, n in (("a", 1), ("d", 9), ("e", 7), ("e", 8))]
    (a.path / "worker.log").write_text("a library says something\n" + "\n".join(map(json.dumps, said)) + '\n{"event": "prog')
    assert a.unfinished() == dict(d=dict(rf_forests=35), e=dict(mlp_fits=8))
    assert a.tally() == dict(fits=dict(xgb_fits=2, rf_forests=35, mlp_fits=8), unfinished=dict(rf_forests=35, mlp_fits=8), reused=dict(sealed=1))
    c = folder.counts()["opaque"]
    assert (c["fits"], c["unfinished_fits"]) == (dict(xgb_fits=2, rf_forests=35, mlp_fits=8), dict(rf_forests=35, mlp_fits=8))


def test_an_attempt_that_was_stopped_before_its_start_record_is_named_and_not_used(places):
    folder = H.open_folder(places / "mine")
    a = folder.new_attempt()
    folder.record(H.STARTED, attempt=a.id, arm="glass", configuration="c", specification="s", execution=a.id, continues=None)
    (folder.path / "attempts" / "notes").mkdir()                     # a folder of the developer's own
    assert folder.attempts() == [] and folder.unreadable() == [a.id]
    c = folder.counts()["glass"]
    assert (c["attempts"], c["interrupted"], c["K"]) == (1, 1, 0), "it was started, so it stays counted"


# --------------------------------------------------------------------------- concurrent attempts and the shared history
WRITER = """
import sys
from cascade_workbench import history as H
folder = H.open_folder(sys.argv[1], kind="fixture")
for i in range(int(sys.argv[3])):
    folder.record(H.STARTED, attempt=f"{sys.argv[2]}-{i}", arm="glass")
    folder.new_attempt()
"""


def test_processes_that_write_at_the_same_time_lose_nothing(places):
    folder = H.open_folder(places / "mine", kind="fixture")
    running = [subprocess.Popen([sys.executable, "-c", WRITER, str(folder.path), str(n), "8"], cwd=M.BANK) for n in range(3)]
    assert [p.wait(timeout=120) for p in running] == [0, 0, 0]
    entries = folder.entries()                                       # checks the chain, and that no number is missing
    assert sorted(e["attempt"] for e in entries) == sorted(f"{n}-{i}" for n in range(3) for i in range(8))
    assert len(list(folder.attempts_at.iterdir())) == 24, "every attempt has a folder of its own, also in the same second"


def _together(count, work):
    """What each of ``count`` threads got that do this at the same moment, or the error it met."""
    out, barrier = [], threading.Barrier(count)

    def one():
        barrier.wait()
        try:
            out.append(work())
        except Exception as exc:
            out.append(exc)
    threads = [threading.Thread(target=one) for _ in range(count)]
    [t.start() for t in threads], [t.join() for t in threads]
    return out


def _only_the_marker(folder: Path) -> dict:
    assert [p.name for p in folder.iterdir()] == [H.MARKER], "one marker, and nothing that was left behind"
    return json.loads((folder / H.MARKER).read_text(encoding="utf-8"))


def test_the_same_folder_can_be_created_by_several_at_the_same_moment(places):
    for n in range(60):
        assert _together(8, lambda: H.open_folder(places / f"mine {n}").kind) == ["development"] * 8
        first = _only_the_marker(places / f"mine {n}")
        assert _together(4, lambda: H.open_folder(places / f"mine {n}").kind) == ["development"] * 4
        assert _only_the_marker(places / f"mine {n}") == first, "written once"


OPENER = """
import os, sys, time
from cascade_workbench import history as H
above, kind = sys.argv[1], sys.argv[2]
open(os.path.join(above, "ready " + str(os.getpid())), "x").close()
while not os.path.exists(os.path.join(above, "go")):
    time.sleep(.001)
for n in range(40):
    try:
        print(H.open_folder(os.path.join(above, f"f{n}"), kind=kind).kind)
    except H.ExperimentError as exc:
        print("another kind" if "Name another folder" in str(exc) else exc)
"""


def test_processes_that_create_the_same_folders_agree_on_each(places):
    """Three want real rows and one wants synthetic ones. In every folder one kind wins, and only those of the other kind are refused."""
    above = places / "shared"
    above.mkdir()
    kinds = ["development"] * 3 + ["fixture"]
    running = [subprocess.Popen([sys.executable, "-c", OPENER, str(above), kind], cwd=M.BANK, stdout=subprocess.PIPE, text=True) for kind in kinds]
    end = time.monotonic() + 60
    while len(list(above.glob("ready *"))) < len(kinds) and time.monotonic() < end:
        time.sleep(.01)
    (above / "go").touch()
    said = [p.communicate(timeout=120)[0].splitlines() for p in running]
    for n in range(40):
        won = _only_the_marker(above / f"f{n}")["kind"]
        assert [s[n] for s in said] == [k if k == won else "another kind" for k in kinds]


def _slow(monkeypatch, refusals, exc=PermissionError(13, "Permission denied")):
    """``open`` as Windows makes it while another process renames the file: it is refused so many times. The names of what was opened are kept."""
    opened = []

    def opening(path, *how, **more):
        opened.append(Path(path).name)
        if len(opened) <= refusals:
            raise exc
        return open(path, *how, **more)
    monkeypatch.setattr(H, "WINDOWS", True)
    monkeypatch.setattr(H, "open", opening, raising=False)
    return opened


def test_a_marker_that_windows_does_not_let_go_yet_is_waited_for(places, monkeypatch):
    """The failure of the first Windows run: the marker had its name and was complete, and Windows refused to open it for a moment."""
    folder = H.open_folder(places / "mine")
    folder.record(H.STARTED, attempt="one", arm="glass")
    with monkeypatch.context() as m:
        opened = _slow(m, 3)
        assert H.open_folder(places / "mine").kind == "development" and opened == [H.MARKER] * 4
    with monkeypatch.context() as m:
        opened = _slow(m, 2)
        assert len(folder.entries()) == 1 and opened == ["000001.json"] * 3
    with monkeypatch.context() as m:                                 # a right that is really missing: it ends, and it is not called damage
        opened = _slow(m, 10 ** 9)
        m.setattr(H, "SETTLING", .2)
        refused(places / "mine", "EXPERIMENTS.json cannot be read: ", "Permission denied")
        with pytest.raises(ExperimentError, match="000001.json in the history of .* cannot be read: "):
            folder.entries()
    with monkeypatch.context() as m:                                 # no other system refuses for a moment, and no other error passes by itself
        opened = _slow(m, 1)
        m.setattr(H, "WINDOWS", False)
        refused(places / "mine", "cannot be read: ")
        assert len(opened) == 1
    with monkeypatch.context() as m:
        opened = _slow(m, 1, OSError(5, "Input/output error"))
        refused(places / "mine", "cannot be read: ")
        assert len(opened) == 1


@pytest.mark.parametrize("harm", ("cut off", "empty", "other digest", "other format", "no JSON"))
def test_a_damaged_marker_is_refused_at_the_first_look(places, monkeypatch, harm):
    marker = H.open_folder(places / "mine").path / H.MARKER
    text, body = marker.read_text(encoding="utf-8"), json.loads(marker.read_text(encoding="utf-8"))
    marker.write_text({"cut off": text[:len(text) // 2], "empty": "", "other digest": json.dumps(dict(body, made="2020")), "other format": json.dumps(
        dict(body, format="x/1")), "no JSON": "mine"}[harm], encoding="utf-8")
    opened = _slow(monkeypatch, 0)
    refused(places / "mine", "is damaged, or it was not written by the workbench")
    assert opened == [H.MARKER], "nobody waits for damage to go away"


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to open a file that is being renamed")
def test_the_refusal_of_windows_is_the_one_that_is_waited_for(places):
    """The cause itself: another handle that may rename the file, held as the system holds it, and let go after a moment."""
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k.CreateFileW.restype, k.CloseHandle.argtypes = wintypes.HANDLE, [wintypes.HANDLE]
    marker = H.open_folder(places / "mine").path / H.MARKER
    held = k.CreateFileW(str(marker), 0x00010000, 0x7, None, 3, 0, None)        # the right to rename or delete, and everything shared
    assert held not in (None, ctypes.c_void_p(-1).value), ctypes.get_last_error()
    with pytest.raises(PermissionError):
        open(marker, "rb")
    assert marker.is_file(), "its name is there"
    threading.Timer(.5, k.CloseHandle, [held]).start()
    began = time.monotonic()
    assert H.open_folder(places / "mine").kind == "development" and .2 < time.monotonic() - began < H.SETTLING


CUT = """
import os, sys
from cascade_workbench import history as H
from selective_cascade.closeout import backup as B
if sys.argv[2] == "while it is written":
    B._fill = lambda fh, data: (fh.write(data[:40]), fh.flush(), os._exit(7))
elif sys.argv[2] == "before it has its name":
    B._publish = lambda tmp, path: os._exit(7)
else:
    real = B._publish
    B._publish = lambda tmp, path: (real(tmp, path), os._exit(7))
H.open_folder(sys.argv[1])
"""


@pytest.mark.parametrize("when", ("while it is written", "before it has its name", "right after"))
def test_a_publication_that_was_killed_leaves_no_half_marker(places, when):
    """The marker has its name only when it is complete. What a killed process left has another name, is never used, and does not get in the way."""
    at = places / "mine"
    done = subprocess.run([sys.executable, "-c", CUT, str(at), when], cwd=M.BANK, timeout=120)
    left = {p.name: p.read_bytes() for p in at.iterdir()}
    assert done.returncode == 7 and (H.MARKER in left) == (when == "right after") and all(n == H.MARKER or n.endswith(".partial") for n in left)
    assert _together(6, lambda: H.open_folder(at).kind) == ["development"] * 6
    assert {n: (at / n).read_bytes() for n in left} == left and len(list(at.iterdir())) == len(left) + (H.MARKER not in left)


def test_a_running_attempt_is_recognised_and_a_busy_history_is_waited_for(places, monkeypatch):
    folder = H.open_folder(places / "mine")
    a = _attempt(folder)
    assert a.state == H.INTERRUPTED
    with a.lock():
        assert a.state == H.RUNNING
        assert H.Attempt(folder, a.path).running(), "also from another process, because the system keeps the lock"
    monkeypatch.setattr(H, "PATIENCE", .2)
    with H._lock(folder._own(folder.history_at)):
        with pytest.raises(ExperimentError, match="another process has been writing"):
            folder.record(H.STARTED, attempt="x", arm="glass")
    folder.record(H.STARTED, attempt="x", arm="glass")
    assert len(folder.entries()) == 1


# --------------------------------------------------------------------------- the history can only grow
@pytest.mark.parametrize("harm", ("edited", "edited and digested again", "one lost", "foreign file"))
def test_a_history_that_was_touched_is_not_counted(places, harm):
    folder = H.open_folder(places / "mine")
    for n in range(3):
        folder.record(H.STARTED, attempt=str(n), arm="glass")
    second = folder.history_at / "000002.json"
    if harm.startswith("edited"):
        body = json.loads(second.read_text())
        body["arm"] = "opaque"
        if "digested" in harm:                                       # the next entry still names the digest of the original
            body["content_sha256"] = H._digest(body)
        second.write_text(json.dumps(body))
    elif harm == "one lost":
        second.unlink()
    else:
        (folder.history_at / "extra.json").write_text("{}")
    with pytest.raises(ExperimentError, match="Nothing more is counted"):
        folder.counts()
    with pytest.raises(ExperimentError):
        folder.record(H.STARTED, attempt="4", arm="glass")


def test_a_history_that_lost_its_last_entries_is_not_counted(places):
    """The chain cannot show that. The attempts and evaluations that lie beside it do."""
    folder = H.open_folder(places / "mine")
    a, b = (_attempt(folder, execution=x) for x in "ab")
    for one in (a, b):
        folder.record(H.STARTED, attempt=one.id, arm="glass", configuration="c", specification="s", execution=one.start["execution"], continues=None)
    folder.score(attempt=b.id, execution="b", arm="glass", configuration="c", what="policy", folds=[0], policy="native", results="r")
    _finish(b, H.EVALUATION)
    assert folder.counts()["glass"]["K"] == 1
    (folder.history_at / "000003.json").unlink()
    with pytest.raises(ExperimentError, match=f"says nothing of {b.id}"):
        folder.counts()
    (folder.history_at / "000002.json").unlink()
    with pytest.raises(ExperimentError, match=f"says nothing of {b.id}"):
        folder.counts()


def test_synthetic_and_real_experiments_never_share_a_folder(places):
    H.open_folder(places / "synthetic", kind="fixture")
    refused(places / "synthetic", "holds fixture experiments, and these are development ones")
    H.open_folder(places / "real")
    refused(places / "real", "holds development experiments", kind="fixture")
    marker = places / "real" / H.MARKER
    marker.write_text(marker.read_text().replace("development", "fixture"))
    refused(places / "real", "is damaged", kind="fixture")


# =========================================================================== counting (section 6 of the planning record)
def _history(folder, *events):
    """Writes a history: ``("start", attempt, configuration, specification, continues)``, ``("end", attempt, state, fits)`` and
    ``("score", attempt, configuration, results)``."""
    execution = {}
    for kind, attempt, *rest in events:
        if kind == "start":
            configuration, specification, continues = rest
            execution[attempt] = execution[continues] if continues else attempt
            folder.record(H.STARTED, attempt=attempt, arm="opaque", configuration=configuration, specification=specification, continues=continues,
                          execution=execution[attempt])
        elif kind == "end":
            folder.record(H.ENDED, attempt=attempt, arm="opaque", state=rest[0], fits=rest[1], unfinished={}, reused={})
        else:
            folder.score(attempt=attempt, execution=execution[attempt], arm="opaque", configuration=rest[0], what="policy", folds=[0], policy="native",
                         results=rest[1])
    return folder.counts()["opaque"]


def test_attempts_executions_and_configurations_are_counted_apart(places):
    c = _history(H.open_folder(places / "mine"),
                 ("start", "a", "c1", "s1", None), ("end", "a", H.FAILED, dict(xgb_fits=3)),
                 ("start", "b", "c1", "s1", "a"), ("end", "b", H.COMPLETED, dict(xgb_fits=22)),          # goes on after a failure
                 ("start", "c", "c1", "s1", None), ("end", "c", H.COMPLETED, dict(xgb_fits=25)),         # the same again: repeated
                 ("start", "d", "c1", "s2", None), ("end", "d", H.INTERRUPTED, {}),                      # another fold: another specification
                 ("start", "e", "c2", "s3", None), ("end", "e", H.COMPLETED, {}),
                 ("start", "f", "c2", "s3", "e"))                                                       # the next stage. Nothing is resumed
    assert {k: c[k] for k in ("configurations", "specifications", "executions", "attempts", "repeated", "resumed_executions")} == dict(
        configurations=2, specifications=3, executions=4, attempts=6, repeated=1, resumed_executions=1)
    assert {s: c[s] for s in (H.COMPLETED, H.FAILED, H.INTERRUPTED, H.RUNNING)} == {H.COMPLETED: 3, H.FAILED: 1, H.INTERRUPTED: 2, H.RUNNING: 0}
    assert c["fits"] == dict(xgb_fits=50), "every fit is charged to the attempt that made it, and none twice"


def test_k_counts_configurations_and_every_scoring_is_an_event(places):
    folder = H.open_folder(places / "mine")
    c = _history(folder, ("start", "a", "c1", "s1", None), ("score", "a", "c1", "r1"), ("score", "a", "c1", "r1"), ("end", "a", H.INTERRUPTED, {}),
                 ("start", "b", "c1", "s1", "a"), ("score", "b", "c1", "r1"), ("end", "b", H.COMPLETED, {}))
    assert (c["outer_scorings"], c["K"]) == (1, 1), "a resumed evaluation is the same event"
    c = _history(folder, ("start", "c", "c1", "s1", None), ("score", "c", "c1", "r1"))
    assert (c["outer_scorings"], c["K"]) == (2, 1), "scoring the same configuration again is an event, and no other candidate"
    c = _history(folder, ("start", "e", "c1", "s1", None), ("score", "e", "c1", "r1"), ("score", "e", "c1", "r2"))
    assert (c["outer_scorings"], c["K"]) == (4, 1), "a model that was lost and trained again is scored again, also in the same execution"
    c = _history(folder, ("start", "d", "c2", "s2", None), ("score", "d", "c2", "r1"), ("end", "d", H.FAILED, {}))
    assert (c["outer_scorings"], c["K"]) == (5, 2), "a candidate that failed after it reached outer scoring stays counted"
    assert folder.counts()["glass"]["K"] == 0


def test_scorings_that_start_together_are_entered_once_per_execution(places):
    folder, out, barrier = H.open_folder(places / "mine"), [], threading.Barrier(5)

    def one(n):
        barrier.wait()
        out.append(folder.score(attempt=str(n), execution="x" if n < 4 else "y", arm="glass", configuration="c", what="policy", folds=[0], results="r")[1])
    threads = [threading.Thread(target=one, args=(n,)) for n in range(5)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert sorted(out) == [False, False, False, True, True] and folder.counts()["glass"]["outer_scorings"] == 2


def test_an_attempt_whose_folder_was_deleted_stays_counted(places):
    import shutil
    folder = H.open_folder(places / "mine")
    a = _attempt(folder)
    folder.record(H.STARTED, attempt=a.id, arm="glass", configuration="c", specification="s", execution=a.id, continues=None)
    folder.record(H.ENDED, attempt=a.id, arm="glass", state=H.COMPLETED, fits=dict(ebm_fits=37), unfinished={}, reused={})
    shutil.rmtree(a.path)
    c = folder.counts()["glass"]
    assert (c["attempts"], c["completed"], c["fits"]) == (1, 1, dict(ebm_fits=37))


def test_an_attempt_is_found_by_part_of_its_name(places):
    folder = H.open_folder(places / "mine")
    a, b = _attempt(folder), _attempt(folder)
    assert folder.attempt(a.id).id == folder.attempt(a.id[-6:]).id == a.id
    with pytest.raises(ExperimentError, match="no such attempt"):
        folder.attempt("nothing")
    with pytest.raises(ExperimentError, match="fits 2 attempts"):
        folder.attempt(a.id[:8]) if a.id[:8] == b.id[:8] else pytest.fail("the day changed between the two")
