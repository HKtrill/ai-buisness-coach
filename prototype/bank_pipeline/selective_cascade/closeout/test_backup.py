"""The store backup on a small Git repository with ignored stores."""
import hashlib
import json
import os
import subprocess

import pytest

from selective_cascade import contract as K
from selective_cascade.closeout import backup as B

NODES = {"pr47/c3_20261211_013655/nodes/a/outputs/streams.npz": b"a" * 5000,
         "pr47/c3_20261211_013655/nodes/b/outputs/model.joblib": b"b" * 7000,
         "pr47/c5_20261214_164848/step5b_arrays.npz": b"c" * 3000,
         "pr48/c2_20261220_005121/nodes/fit_f0/outputs/arrays.npz": b"d" * 4000,
         "pr48/step4a_registry/arrays/x.npz": b"e" * 100}
QUIET = dict(say=lambda *_: None)


@pytest.fixture
def world(tmp_path):
    logs = tmp_path / "repo" / "research_logs"
    for n, data in NODES.items():
        (logs / n).parent.mkdir(parents=True, exist_ok=True)
        (logs / n).write_bytes(data)
    (logs / ".gitignore").write_bytes(b"nodes/\n*.npz\n*.lock\n__pycache__/\n")
    (logs / "pr47/c3_20261211_013655/plan.json").write_text("{}")                      # tracked: never copied
    (logs / "pr48/.opaque_session.lock").write_text("")
    (logs / "pr48/__pycache__").mkdir()
    (logs / "pr48/__pycache__/x.npz").write_bytes(b"z")
    subprocess.run(["git", "init", "-q", str(logs.parent)], check=True)
    subprocess.run(["git", "add", "."], cwd=logs.parent, check=True)
    return logs, tmp_path / "backup", tmp_path


def snapshot(folder):
    return {str(p.relative_to(folder)): (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}


def test_the_plan_counts_only_ignored_evidence_and_writes_nothing(world):
    logs, dest, tmp = world
    p = B.plan(dest, [], logs)
    assert p["files"] == len(NODES) and p["bytes"] == p["bytes_to_copy"] == sum(map(len, NODES.values()))
    assert p["stores"] == dict(pr47=15000, pr48=4100) and p["enough_space"] and p["same_drive"] and not dest.exists()
    text = B.describe(p)
    assert "5 Git-ignored files" in text and "Space: enough" in text and "same drive" in text


def test_the_copy_is_verified_listed_and_leaves_the_originals_alone(world):
    logs, dest, _ = world
    before = snapshot(logs)
    s = B.copy(dest, [], logs, **QUIET)
    assert s["status"] == "complete" and s["copied_files"] == 5 and snapshot(logs) == before
    assert {n: (dest / n).read_bytes() for n in NODES} == NODES
    m = json.loads((dest / B.MANIFEST).read_text(encoding="utf-8"))
    assert {e["path"]: e["sha256"] for e in m["files"]} == {n: hashlib.sha256(d).hexdigest() for n, d in NODES.items()}
    assert all(e["copy"] == str(dest / e["path"]) for e in m["files"]) and len((dest / B.SUMS).read_text(encoding="utf-8").splitlines()) == 5
    again = B.copy(dest, [], logs, **QUIET)
    assert (again["copied_files"], again["reused_files"], again["bytes_to_copy"]) == (0, 5, 0)


def test_an_interrupted_copy_resumes(world, monkeypatch):
    logs, dest, _ = world
    real, calls = B._copy_one, []

    def stop(src, dst, dest):
        if len(calls) == 2:
            raise KeyboardInterrupt
        calls.append(dst)
        return real(src, dst, dest)
    monkeypatch.setattr(B, "_copy_one", stop)
    with pytest.raises(KeyboardInterrupt):
        B.copy(dest, [], logs, **QUIET)
    assert not (dest / B.MANIFEST).exists()
    monkeypatch.setattr(B, "_copy_one", real)
    s = B.copy(dest, [], logs, **QUIET)
    assert s["status"] == "complete" and (s["copied_files"], s["reused_files"]) == (3, 2)


def earlier(tmp, logs, *units, change=None):
    root = tmp / "old_backup" / "research_logs"
    for n, data in NODES.items():
        if B._unit(n) in units:
            (root / n).parent.mkdir(parents=True, exist_ok=True)
            (root / n).write_bytes(data if n != change else b"x" * len(data))
    return tmp / "old_backup"


def test_a_run_an_earlier_backup_holds_in_full_is_not_copied_again(world):
    logs, dest, tmp = world
    old = earlier(tmp, logs, "pr47/c3_20261211_013655", "pr47/c5_20261214_164848")
    p = B.plan(dest, [tmp], logs)
    assert set(p["already_backed_up"]) == {"pr47/c3_20261211_013655", "pr47/c5_20261214_164848"}
    assert p["bytes_to_copy"] == 4100
    s = B.copy(dest, [tmp], logs, **QUIET)
    assert s["copied_files"] == 2 and not (dest / "pr47").exists() and "Already backed up: 2" in B.describe(s)
    copies = {e["path"]: e["copy"] for e in json.loads((dest / B.MANIFEST).read_text(encoding="utf-8"))["files"]}
    assert len(copies) == 5 and copies["pr47/c5_20261214_164848/step5b_arrays.npz"].startswith(str(old))


@pytest.mark.parametrize("how", ["one file missing", "same size, other bytes"])
def test_a_partial_or_altered_earlier_copy_is_not_trusted(world, how):
    logs, dest, tmp = world
    name = "pr47/c3_20261211_013655/nodes/b/outputs/model.joblib"
    old = earlier(tmp, logs, "pr47/c3_20261211_013655", change=name if "bytes" in how else None)
    if "missing" in how:
        (old / "research_logs" / name).unlink()
    s = B.copy(dest, [tmp], logs, **QUIET)
    assert s["copied_files"] == 5 and not s["already_backed_up"] and (dest / name).read_bytes() == NODES[name]
    assert len(s["rejected_earlier_copies"]) == (1 if "bytes" in how else 0)


def test_a_full_disk_copies_nothing(world, monkeypatch):
    logs, dest, _ = world
    monkeypatch.setattr(B.shutil, "disk_usage", lambda p: type("U", (), dict(free=B.RESERVE + 100)))
    s = B.copy(dest, [], logs, **QUIET)
    assert not s["enough_space"] and s["status"].startswith("not copied") and not dest.exists()
    assert "NOT ENOUGH" in B.describe(s)


def test_a_different_file_in_the_destination_is_never_overwritten(world):
    logs, dest, _ = world
    n = "pr48/step4a_registry/arrays/x.npz"
    (dest / n).parent.mkdir(parents=True)
    (dest / n).write_bytes(b"older")
    with pytest.raises(K.ContractError, match="nothing is overwritten"):
        B.copy(dest, [], logs, **QUIET)
    assert (dest / n).read_bytes() == b"older"


def test_the_destination_must_be_outside_the_repository_and_search_folders_must_exist(world):
    logs, dest, tmp = world
    with pytest.raises(K.ContractError, match="outside the repository"):
        B.plan(logs / "backup", [], logs)
    with pytest.raises(K.ContractError, match="does not exist"):
        B.plan(dest, [tmp / "absent"], logs)


def test_long_windows_paths_get_the_extended_prefix(monkeypatch):
    monkeypatch.setattr(B.os, "name", "nt")
    monkeypatch.setattr(B.os.path, "abspath", lambda p: str(p))
    assert B._os("C:\\a\\b") == "\\\\?\\C:\\a\\b" and B._os("\\\\nas\\share\\x") == "\\\\?\\UNC\\nas\\share\\x"
    assert B._os("\\\\?\\C:\\a") == "\\\\?\\C:\\a"


def test_a_file_that_left_the_store_stays_in_the_manifest(world):
    logs, dest, _ = world
    B.copy(dest, [], logs, **QUIET)
    gone = "pr48/step4a_registry/arrays/x.npz"
    os.unlink(logs / gone)
    B.copy(dest, [], logs, **QUIET)
    entry = [e for e in json.loads((dest / B.MANIFEST).read_text(encoding="utf-8"))["files"] if e["path"] == gone]
    assert entry and entry[0]["note"] == "no longer in the store" and (dest / gone).exists()


# =========================================================================== the originals are never their own backup
RUN = "pr47/c3_20261211_013655"


def link_folder(target, link):
    """A directory link: a junction on Windows (no privilege needed), a symbolic link elsewhere."""
    link.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def hard_mirror(logs, root, names=NODES):
    for n in names:
        (root / n).parent.mkdir(parents=True, exist_ok=True)
        os.link(logs / n, root / n)
    return root


@pytest.mark.parametrize("below", ["", "pr47", RUN])
def test_a_search_folder_inside_the_repository_is_refused_by_plan_and_copy(world, below):
    logs, dest, _ = world
    for run in (B.plan, lambda *a: B.copy(*a, **QUIET)):
        with pytest.raises(K.ContractError, match="cannot be their own backup"):
            run(dest, [logs / below], logs)
    assert not dest.exists()


@pytest.mark.parametrize("how", ["search root is a link to the repository", "a link under the search root", "run folder link",
                                 "hard links", "one file hard-linked"])
def test_links_to_the_originals_are_not_earlier_copies(world, how):
    logs, dest, tmp = world
    search = tmp / "elsewhere"
    if how == "search root is a link to the repository":
        link_folder(logs.parent, search)                       # the parent of the stores: not refused, but never entered
    elif how == "a link under the search root":
        link_folder(logs, search / "alias")
    elif how == "run folder link":
        link_folder(logs / RUN, search / "c3_20261211_013655")
    elif how == "hard links":
        hard_mirror(logs, search)
    else:
        earlier(tmp, logs, RUN)
        search = tmp / "old_backup"
        one = search / "research_logs" / RUN / "nodes/b/outputs/model.joblib"
        one.unlink()
        os.link(logs / RUN / "nodes/b/outputs/model.joblib", one)
    before = snapshot(logs)
    assert B.plan(dest, [search], logs)["already_backed_up"] == {}
    s = B.copy(dest, [search], logs, **QUIET)
    assert not s["already_backed_up"] and s["copied_files"] == 5 and snapshot(logs) == before
    for e in json.loads((dest / B.MANIFEST).read_text(encoding="utf-8"))["files"]:
        assert B.independent(e["copy"], logs / e["path"])


def test_a_link_to_a_real_earlier_backup_still_counts(world):
    logs, dest, tmp = world
    old = earlier(tmp, logs, RUN) / "research_logs" / RUN
    link_folder(old, tmp / "drive" / "c3_20261211_013655")
    s = B.copy(dest, [tmp / "drive"], logs, **QUIET)
    assert s["copied_files"] == 3
    assert os.path.samefile(s["already_backed_up"][RUN]["folder"], old)                    # recorded where it really is


def test_a_search_folder_that_loops_back_through_a_link_ends(world):
    logs, dest, tmp = world
    earlier(tmp, logs, RUN)
    link_folder(tmp / "old_backup", tmp / "old_backup" / "again")
    assert set(B.plan(dest, [tmp / "old_backup"], logs)["already_backed_up"]) == {RUN}


@pytest.mark.parametrize("how", ["folder link", "hard links"])
def test_a_destination_that_is_the_originals_is_refused_and_nothing_is_written(world, how):
    logs, dest, _ = world
    if how == "folder link":
        link_folder(logs / "pr47", dest / "pr47")
    else:
        hard_mirror(logs, dest, [n for n in NODES if n.startswith("pr47")])
    before = snapshot(logs)
    for run in (B.plan, lambda *a: B.copy(*a, **QUIET)):
        with pytest.raises(K.ContractError, match="leads out of the destination|is not a copy"):
            run(dest, [], logs)
    assert snapshot(logs) == before and not (dest / "pr48").exists() and not (dest / B.MANIFEST).exists()


def test_the_long_path_prefix_never_makes_two_names_of_one_file():
    assert B._plain("\\\\?\\C:\\repo\\a.npz") == "C:\\repo\\a.npz" == B._plain("C:\\repo\\a.npz")
    assert B._plain("\\\\?\\UNC\\server\\share\\a.npz") == "\\\\server\\share\\a.npz"


def test_a_destination_inside_the_repository_through_a_link_is_refused(world):
    logs, _, tmp = world
    link_folder(logs, tmp / "innocent")
    with pytest.raises(K.ContractError, match="outside the repository"):
        B.plan(tmp / "innocent" / "backup", [], logs)


# =========================================================================== a finished backup, checked later
@pytest.fixture
def finished(world):
    logs, dest, tmp = world
    old = earlier(tmp, logs, RUN)
    s = B.copy(dest, [old], logs, **QUIET)
    return logs, dest, old, s["manifest_sha256"]


def test_a_standing_backup_is_valid_without_hashing_and_a_touched_copy_is_hashed_again(finished):
    logs, dest, _, sha = finished
    assert B.check(dest, sha, logs) == dict(kind="pr48.store_backup_check/1", valid=True, reason=None, files=5, hashed_again=0)
    os.utime(dest / "pr48/step4a_registry/arrays/x.npz", (1, 1))
    got = B.check(dest, sha, logs)
    assert got["valid"] and got["hashed_again"] == 1


def _alter(p):
    p.write_bytes(bytes(len(p.read_bytes())))


@pytest.mark.parametrize("change, reason", [
    (lambda logs, dest, old: (dest / B.MANIFEST).unlink(), "manifest .* is missing"),
    (lambda logs, dest, old: (dest / B.MANIFEST).write_text("{}", encoding="utf-8"), "not the one this backup recorded"),
    (lambda logs, dest, old: (dest / "pr48/step4a_registry/arrays/x.npz").unlink(), "is missing or its drive"),
    (lambda logs, dest, old: _alter(dest / "pr48/step4a_registry/arrays/x.npz"), "was altered"),
    (lambda logs, dest, old: (old / "research_logs").rename(old / "gone"), "is missing or its drive"),
    (lambda logs, dest, old: _alter(old / "research_logs" / RUN / "nodes/b/outputs/model.joblib"), "was altered"),
    (lambda logs, dest, old: os.unlink(logs / "pr48/step4a_registry/arrays/x.npz"), "0 new and 1 missing"),
    (lambda logs, dest, old: (logs / "pr48/step4a_registry/arrays/y.npz").write_bytes(b"y"), "1 new and 0 missing"),
    (lambda logs, dest, old: _alter(logs / "pr47/c5_20261214_164848/step5b_arrays.npz"), "changed after it was backed up")])
def test_a_backup_that_no_longer_stands_says_why(finished, change, reason):
    import re
    logs, dest, old, sha = finished
    change(logs, dest, old)
    got = B.check(dest, sha, logs)
    assert got["valid"] is False and re.search(reason, got["reason"]), got


def test_a_copy_replaced_by_a_link_to_the_original_is_not_a_backup(finished):
    logs, dest, _, sha = finished
    n = "pr48/step4a_registry/arrays/x.npz"
    (dest / n).unlink()
    os.link(logs / n, dest / n)
    got = B.check(dest, sha, logs)
    assert got["valid"] is False and "is not a copy" in got["reason"]


# =========================================================================== no existing name is ever written to
FIRST = "pr47/c3_20261211_013655/nodes/a/outputs/streams.npz"


def evidence(logs):
    """Contents, size, modification time and file identity of every original."""
    return {n: ((logs / n).read_bytes(), (s := (logs / n).stat()).st_size, s.st_mtime_ns, s.st_ino) for n in NODES}


def link_file(target, link, how):
    link.parent.mkdir(parents=True, exist_ok=True)
    if how == "hard link":
        os.link(target, link)
    else:
        try:
            os.symlink(target, link)
        except OSError:
            pytest.skip("this Windows account may not create symbolic links")


@pytest.mark.parametrize("how", ["hard link", "symbolic link"])
@pytest.mark.parametrize("name", [FIRST + ".partial", B.MANIFEST + ".partial", B.SUMS + ".partial"])
def test_a_temporary_name_linked_to_an_original_cannot_destroy_it(world, name, how):
    """The reviewed defect: these names were opened for writing, which emptied the original."""
    logs, dest, _ = world
    link_file(logs / FIRST, dest / name, how)
    before = evidence(logs)
    s = B.copy(dest, [], logs, **QUIET)
    assert s["status"] == "complete" and s["copied_files"] == 5 and evidence(logs) == before
    assert os.path.samefile(dest / name, logs / FIRST) and s["leftover_temporary_files"] == [name]
    assert (dest / FIRST).read_bytes() == NODES[FIRST] and B.check(dest, s["manifest_sha256"], logs)["valid"]


def test_even_the_random_temporary_name_is_only_ever_a_new_file(world, monkeypatch):
    logs, dest, _ = world
    taken = (dest / FIRST).parent / ".pr48_taken.partial"
    link_file(logs / FIRST, taken, "hard link")
    before = evidence(logs)
    names = iter(["taken"] + [f"free{i}" for i in range(50)])
    monkeypatch.setattr(B.tempfile, "_get_candidate_names", lambda: names)
    assert B.copy(dest, [], logs, **QUIET)["status"] == "complete"
    assert evidence(logs) == before and os.path.samefile(taken, logs / FIRST)


@pytest.mark.parametrize("name", [B.MANIFEST, B.SUMS])
@pytest.mark.parametrize("what", ["hard link", "symbolic link", "another program's file"])
def test_a_manifest_or_checksum_list_of_something_else_is_refused_before_anything_is_copied(world, name, what):
    logs, dest, _ = world
    if "link" in what:
        link_file(logs / FIRST, dest / name, what)
    else:
        dest.mkdir()
        (dest / name).write_text('{"files": []}' if name == B.MANIFEST else "0" * 64 + "  photo.jpg\n", encoding="utf-8")
    before, kept = evidence(logs), (dest / name).read_bytes()
    for run in (B.plan, lambda *a: B.copy(*a, **QUIET)):
        with pytest.raises(K.ContractError, match="was not written by this command"):
            run(dest, [], logs)
    assert evidence(logs) == before and (dest / name).read_bytes() == kept and os.listdir(dest) == [name]


def failing(monkeypatch, what):
    """Make the second file's copy fail in one of the ways a real one can."""
    calls = []
    real_sync, real_sha = os.fsync, B._sha

    def sync(fd):
        calls.append(fd)
        if len(calls) == 2:
            raise dict(full=OSError(28, "No space left on device"), stop=KeyboardInterrupt())[what]
        return real_sync(fd)

    def sha(path):
        got = real_sha(path)
        if str(path).endswith(".partial"):
            calls.append(path)
            return got if len(calls) != 2 else "0" * 64
        return got
    monkeypatch.setattr(*((B, "_sha", sha) if what == "misread" else (B.os, "fsync", sync)))


@pytest.mark.parametrize("what, error", [("full", OSError), ("stop", KeyboardInterrupt), ("misread", K.ContractError)])
def test_a_failed_copy_removes_only_its_own_temporary_file_and_then_resumes(world, monkeypatch, what, error):
    logs, dest, _ = world
    others = {dest / (n + ".partial"): b"someone's " + n.encode() for n in NODES}
    for p, data in others.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    before = evidence(logs)
    with monkeypatch.context() as m:
        failing(m, what)
        with pytest.raises(error):
            B.copy(dest, [], logs, **QUIET)
    assert evidence(logs) == before and {p: p.read_bytes() for p in others} == others
    assert {p for p in dest.rglob("*.partial")} == set(others) and not (dest / B.MANIFEST).exists()
    s = B.copy(dest, [], logs, **QUIET)
    assert (s["status"], s["copied_files"], s["reused_files"]) == ("complete", 4, 1) and evidence(logs) == before
    assert {p: p.read_bytes() for p in others} == others


@pytest.mark.parametrize("hard_links", [True, False])
def test_a_file_that_appears_in_the_destination_during_the_copy_is_not_replaced(world, monkeypatch, hard_links):
    logs, dest, _ = world
    real = B._sha

    def sha(path):
        if str(path).endswith(".partial"):
            (dest / FIRST).write_bytes(b"arrived meanwhile")
        return real(path)
    monkeypatch.setattr(B, "_sha", sha)
    if not hard_links:                                      # a volume such as exFAT; Windows never needs them
        monkeypatch.setattr(B.os, "link", lambda *a: (_ for _ in ()).throw(OSError(1, "Operation not permitted")))
    before = evidence(logs)
    with pytest.raises(K.ContractError, match="appeared while it was being written"):
        B.copy(dest, [], logs, **QUIET)
    assert (dest / FIRST).read_bytes() == b"arrived meanwhile" and evidence(logs) == before
    assert not list(dest.rglob("*.partial"))


def test_a_volume_without_hard_links_still_gets_a_backup(world, monkeypatch):
    logs, dest, _ = world
    monkeypatch.setattr(B.os, "link", lambda *a: (_ for _ in ()).throw(OSError(1, "Operation not permitted")))
    s = B.copy(dest, [], logs, **QUIET)
    assert s["copied_files"] == 5 and B.check(dest, s["manifest_sha256"], logs)["valid"]


def test_an_unchanged_backup_keeps_its_manifest_and_an_earlier_one_is_kept_beside_the_new(world):
    logs, dest, _ = world
    a = B.copy(dest, [], logs, **QUIET)
    first = (dest / B.MANIFEST).read_bytes()
    assert B.copy(dest, [], logs, **QUIET)["manifest_sha256"] == a["manifest_sha256"]
    assert sorted(p.name for p in dest.iterdir() if p.is_file()) == [B.MANIFEST, B.SUMS]
    (logs / "pr48/step4a_registry/arrays/y.npz").write_bytes(b"y")
    b = B.copy(dest, [], logs, **QUIET)
    assert b["manifest_sha256"] != a["manifest_sha256"] and b["copied_files"] == 1
    assert (dest / f"MANIFEST_{a['manifest_sha256'][:12]}.json").read_bytes() == first
    assert len((dest / B.SUMS).read_text(encoding="utf-8").splitlines()) == 6


def test_an_interruption_between_the_manifest_and_the_checksum_list_is_repaired(world, monkeypatch):
    logs, dest, _ = world
    real = B._record

    def stop(dest, name, data):
        if name == B.SUMS:
            raise KeyboardInterrupt
        return real(dest, name, data)
    with monkeypatch.context() as m:
        m.setattr(B, "_record", stop)
        with pytest.raises(KeyboardInterrupt):
            B.copy(dest, [], logs, **QUIET)
    assert (dest / B.MANIFEST).exists() and not (dest / B.SUMS).exists()
    s = B.copy(dest, [], logs, **QUIET)
    assert s["reused_files"] == 5 and len((dest / B.SUMS).read_text(encoding="utf-8").splitlines()) == 5


def test_another_original_with_the_same_contents_is_not_a_copy_either(world):
    logs, dest, tmp = world
    twin = "pr47/c5_20261214_164848/twin.npz"
    (logs / twin).write_bytes(NODES[FIRST])
    link_file(logs / twin, dest / FIRST, "hard link")
    with pytest.raises(K.ContractError, match="is not a copy"):
        B.copy(dest, [], logs, **QUIET)


@pytest.mark.parametrize("how", ["hard link", "symbolic link"])
def test_replacing_an_own_file_never_writes_through_a_link(world, how):
    logs, _, tmp = world
    link_file(logs / FIRST, tmp / "report.md", how)
    before = evidence(logs)
    B.write_over(tmp / "report.md", b"rendered")
    assert (tmp / "report.md").read_bytes() == b"rendered" and evidence(logs) == before


def test_the_command_refuses_an_existing_summary_file_and_reports_a_failed_drive(world, monkeypatch, capsys):
    from selective_cascade.closeout.__main__ import main
    logs, dest, tmp = world
    plan, copy = B.plan, B.copy
    monkeypatch.setattr(B, "plan", lambda d, s: plan(d, s, logs))
    monkeypatch.setattr(B, "copy", lambda d, s: copy(d, s, logs, **QUIET))
    link_file(logs / FIRST, tmp / "summary.json", "hard link")
    before = evidence(logs)
    for command in ("backup-plan", "backup"):
        assert main([command, "--dest", str(dest), "--out", str(tmp / "summary.json")]) == 1
        assert "nothing is overwritten" in capsys.readouterr().err
    assert evidence(logs) == before and not dest.exists()
    assert main(["backup", "--dest", str(dest), "--out", str(tmp / "new" / "summary.json")]) == 0
    assert json.loads((tmp / "new" / "summary.json").read_text(encoding="utf-8"))["status"] == "complete"
    monkeypatch.setattr(B, "copy", lambda d, s: (_ for _ in ()).throw(OSError(5, "Input/output error")))
    assert main(["backup", "--dest", str(dest)]) == 1 and "stopped: OSError" in capsys.readouterr().err
