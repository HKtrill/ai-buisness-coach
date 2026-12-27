"""The recorded reference environment, what this process reports about itself, and stores and paths. Real records, real processes."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cascade_workbench import environment as V, gate as G, manifest as M, reference as R
from cascade_workbench.__main__ import main
from cascade_workbench.tests import scoring as W


# =========================================================================== the recorded reference
def test_the_published_reference_is_what_the_sealed_records_state():
    ref = V.derive(M.sources())
    assert ref == V.reference()
    assert (ref["python"], ref["os"], ref["packages"]["numpy"], ref["packages"]["scikit-learn"]) == ("3.14.3", "Windows", "2.5.4", "1.9.1")
    assert len(ref["recorded_by"]) == 8 and "threadpoolctl" in ref["not_recorded"] and "threadpoolctl" not in ref["packages"]


def test_the_constraints_state_every_recorded_version_and_change_nothing_else():
    lines = V.CONSTRAINTS.read_text(encoding="utf-8").splitlines()
    pins = dict(x.split("==") for x in lines if x and not x.startswith("#"))
    assert pins == V.reference()["packages"]
    text = (M.BANK.parents[1] / "requirements.txt").read_text(encoding="utf-8").lower()
    assert all(name not in text for name in ("reference_constraints", "threadpoolctl")), "PR 50 owns requirements.txt"


@pytest.mark.parametrize("damage", ["edited record", "edited provenance", "edited constraints", "missing"])
def test_an_altered_reference_is_refused(tmp_path, monkeypatch, damage):
    for name in ("REFERENCE", "CONSTRAINTS"):
        source = getattr(V, name)
        (tmp_path / source.name).write_bytes(source.read_bytes())
        monkeypatch.setattr(V, name, tmp_path / source.name)
    V.reference()
    if damage == "edited record":
        V.REFERENCE.write_text(V.REFERENCE.read_text().replace("2.5.4", "2.5.5"))
    elif damage == "edited provenance":                                # the constraints file does not state it
        V.REFERENCE.write_text(V.REFERENCE.read_text().replace("step4b_frozen.json", "another.json"))
    elif damage == "edited constraints":
        V.CONSTRAINTS.write_text(V.CONSTRAINTS.read_text().replace("numpy==2.5.4", "numpy==2.5.5"))
    else:
        V.REFERENCE.unlink()
    with pytest.raises(M.ManifestError):
        V.reference()


def test_records_that_disagree_give_no_reference():
    s = M.sources()
    s.seal = copy.deepcopy(s.seal)
    s.seal["environment"]["packages"]["numpy"] = "1.0"
    with pytest.raises(M.ManifestError, match="different environments"):
        V.derive(s)


# =========================================================================== this environment
def test_differences_and_missing_packages_are_reported_with_their_consequence():
    now, ref = W.here(), V.reference()
    now.update(python=ref["python"], os=ref["os"], platform=ref["platform"], packages={**ref["packages"], "threadpoolctl": "3.7.0"})
    r = V.report(now)
    assert r["differences"] == [] and r["consequences"] == ["This process has the reference versions and settings."]
    now["packages"].update(numpy="2.5.5", scipy=None, threadpoolctl=None)
    r = V.report(now)
    assert [(d["item"], d["here"]) for d in r["differences"]] == [("numpy", "2.5.5"), ("scipy", None), ("threadpoolctl", None)]
    said = " ".join(r["consequences"])
    assert "Nothing is installed for you" in said and "its result counts for this environment alone" in said
    assert any("scipy MISSING" in line for line in V.lines(r)) and any("differs: numpy is 2.5.5" in line for line in V.lines(r))


def test_reporting_changes_neither_the_variables_nor_the_packages():
    before, path = dict(os.environ), list(sys.path)
    V.report()
    V.worker_env()
    assert dict(os.environ) == before and list(sys.path) == path


def test_a_machine_is_a_digest_and_never_its_identifier():
    found = V.machine()
    assert len(found) == 64 and found == V.machine()
    for path in ("/etc/machine-id",):
        if Path(path).is_file():
            assert Path(path).read_text().strip() not in json.dumps(V.current())


# =========================================================================== the process boundary
def _python(code, **env):
    clean = {k: v for k, v in os.environ.items() if k not in V.worker_env({})}
    done = subprocess.run([sys.executable, "-B", "-c", code], cwd=M.BANK, env={**clean, **env}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


REPORT = "import json; from cascade_workbench import environment as V; n = V.current(); print(json.dumps([n['settings'], V.setting_problems(n)]))"


def test_a_worker_starts_with_the_registered_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setenv("PYTHONHASHSEED", "12")
    out = tmp_path / "a folder with spaces" / "probe.json"
    out.parent.mkdir()
    assert V.run_worker("cascade_workbench.tests.probe", [out, "--store", "a b"]) == 7, "its exit code is passed on"
    r = json.loads(out.read_text())
    assert r["problems"] == [] and r["args"] == ["--store", "a b"] and Path(r["cwd"]) == M.BANK
    assert (r["now"]["settings"]["native_threads"], r["now"]["settings"]["hash_seed_zero"]) == (1, True)
    assert os.environ["OMP_NUM_THREADS"] == "4", "this process keeps its own"


def test_settings_that_come_too_late_are_not_called_applied():
    """The variables are set after Python and NumPy have started. The report reads what is in effect, not what the variables say."""
    settings, problems = _python("import numpy, os; numpy.ones((9, 9)) @ numpy.ones((9, 9)); from corrected_cascade.execution import WORKER_ENV; "
                                 "os.environ.update(WORKER_ENV); " + REPORT)
    said = " ".join(problems)
    assert not settings["hash_seed_zero"] and "PYTHONHASHSEED was set after Python had started" in said
    if (os.cpu_count() or 1) > 1:
        assert settings["native_threads"] > 1 and "its cap was set after the library had loaded" in said


def test_settings_that_were_never_set_are_named():
    _, problems = _python(REPORT)
    assert any(p.startswith("OMP_NUM_THREADS is not set") for p in problems) and "the hash seed is not 0" in problems


# =========================================================================== stores, state folders and line endings
def test_a_store_is_given_configured_or_the_repository(tmp_path, monkeypatch):
    a, b = tmp_path / "store one", tmp_path / "Ablage zwei"
    a.mkdir(), b.mkdir()
    monkeypatch.delenv(R.STORE_ENV, raising=False)
    assert R.Stores.find().root == M.BANK and R.Stores.find(a).root == a.resolve()
    monkeypatch.setenv(R.STORE_ENV, str(b))
    assert R.Stores.find().root == b.resolve() and R.Stores.find(str(a)).root == a.resolve(), "an argument comes before the variable"
    assert R.Stores.find(a).path("research_logs/pr47/x.npz") == a.resolve() / "research_logs" / "pr47" / "x.npz"
    monkeypatch.setenv(R.STORE_ENV, str(tmp_path / "nothing here"))
    with pytest.raises(R.MissingArtifact, match="does not exist"):
        R.Stores.find()


def test_the_state_folder_is_given_configured_or_ignored_by_git(tmp_path, monkeypatch):
    monkeypatch.delenv(G.STATE_ENV, raising=False)
    assert G.folder("glass") == G.LOCAL.resolve() / "gate" / "glass"
    assert "local/" in (G.LOCAL.parent / ".gitignore").read_text().splitlines()
    ignored = subprocess.run(["git", "check-ignore", "-q", "cascade_workbench/local/gate/glass/current.json"], cwd=G.CODE)
    assert ignored.returncode == 0
    monkeypatch.setenv(G.STATE_ENV, str(tmp_path / "gate results"))
    assert G.folder("glass") == (tmp_path / "gate results").resolve() / "gate" / "glass"
    assert G.folder("opaque", tmp_path / "other") == (tmp_path / "other").resolve() / "gate" / "opaque"


def test_line_endings_do_not_change_the_code_identity_and_other_changes_do(tmp_path, monkeypatch):
    names = ["cascade_workbench/gate.py", "corrected_stage4/inference.py", "data/preprocessing/sql/transform.sql"]
    lf, crlf, edited = tmp_path / "lf", tmp_path / "crlf", tmp_path / "edited"
    for root, change in ((lf, lambda b: b), (crlf, lambda b: b.replace(b"\n", b"\r\n")), (edited, lambda b: b + b"# x\n")):
        for n in names:
            (root / n).parent.mkdir(parents=True, exist_ok=True)
            (root / n).write_bytes(change((G.CODE / n).read_bytes().replace(b"\r\n", b"\n")))
    found = {}
    for root in (lf, crlf, edited):
        monkeypatch.setattr(G, "CODE", root)
        found[root.name] = G.code(names)
    assert found["lf"] == found["crlf"] and all(found["edited"][n] != found["lf"][n] for n in names)


def test_the_records_of_the_reference_survive_a_crlf_checkout(tmp_path, monkeypatch):
    for name in ("REFERENCE", "CONSTRAINTS"):
        data = getattr(V, name).read_bytes().replace(b"\r\n", b"\n")
        (tmp_path / getattr(V, name).name).write_bytes(data.replace(b"\n", b"\r\n"))
        monkeypatch.setattr(V, name, tmp_path / getattr(V, name).name)
    assert V.reference()["python"] == "3.14.3"


def test_an_artifact_with_other_line_endings_is_another_artifact(tmp_path):
    """A registered SHA-256 is of the bytes. A converted file is not excused as a line-ending difference."""
    from cascade_workbench.tests.world import sha
    path = tmp_path / "lock.txt"
    path.write_bytes(b"one\ntwo\n")
    artifact = dict(name="lock", path="lock.txt", sha256=sha(path), bytes=None, pinned_by="test")
    stores = R.Stores(tmp_path)
    assert R.check_file(artifact, stores) == path
    path.write_bytes(b"one\r\ntwo\r\n")
    with pytest.raises(R.AuthenticationError):
        R.check_file(artifact, stores)


def test_the_environment_command_reports_and_never_overwrites(tmp_path, capsys):
    out = tmp_path / "environment.json"
    assert main(["environment", "--out", str(out)]) == 0
    assert "in effect:" in capsys.readouterr().out and json.loads(out.read_text())["reference"]["python"] == "3.14.3"
    assert main(["environment", "--out", str(out)]) == 1 and "never overwritten" in capsys.readouterr().err
