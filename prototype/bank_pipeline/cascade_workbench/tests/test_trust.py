"""One process, many calls: a call remembers nothing from an earlier one, and shares nothing with it.

These tests use the ordinary public interface on the real sealed records. ``pr48.G-2`` is the reference they load, because it needs
no external artifact: PR 48 locked it and never scored it. No test clears, bypasses or replaces a cache.

``Disk`` makes a tracked record look changed without touching the repository. Every reader in the chain opens files through
``open``, so it sees the changed bytes at the original path, exactly as after an edit."""
from __future__ import annotations

import builtins
import hashlib
import io
import json
import os

import joblib
import pytest

from cascade_workbench import manifest as M, reference as R
from cascade_workbench.__main__ import verify as verify_command
from feature_research import research_records as records

LOGS = M.BANK / "research_logs"
SEAL, STEP4A, STEP4B = "pr47/c3_20261211_013655/", "pr47/c4_20261213_152316/", "pr47/c4_20261213_173854/"
STEP5B, FREEZE, B0 = "pr47/c5_20261214_164848/", "pr45/c6_20261202_230202/", "pr48/c3_20261220_132028/"
G2 = "pr48/step4a_corrections/iteration2/c4_20261223_123922/"


class Disk:
    def __init__(self, folder, monkeypatch):
        self.folder, self.changed, self.read, real = folder, {}, [], io.open

        def opening(file, *a, **k):
            if isinstance(file, (str, os.PathLike)):
                path = self._key(file)
                self.read.append(path)
                file = self.changed.get(path, file)
            return real(file, *a, **k)
        for module in (io, builtins):
            monkeypatch.setattr(module, "open", opening)

    @staticmethod
    def _key(path):
        return os.path.normcase(os.path.abspath(path))

    def put(self, path, data: bytes) -> None:
        copy = self.folder / f"{len(self.changed)}_{path.name}"
        copy.write_bytes(data)
        self.changed[self._key(path)] = copy

    def change(self, path, edit, *, sealed: bool) -> None:
        """Edit a record. ``sealed``: also give it a valid content digest and a valid sidecar, as a careful forger would."""
        from upstream_regeneration.records import _text
        body = json.loads(path.read_text(encoding="utf-8"))
        edit(body)
        if sealed:
            body["content_sha256"] = records.content_digest({k: v for k, v in body.items() if k not in records.VOLATILE_KEYS})
        data = _text(body)
        self.put(path, data)
        if sealed:
            self.put(path.with_name(path.name + ".sha256"), (hashlib.sha256(data).hexdigest() + "\n").encode("ascii"))
            assert records.read_run_record(path.parent.name, path.stem, root=path.parents[1]) == json.loads(data), "not a fair forgery"

    def restore(self) -> None:
        self.changed.clear()


@pytest.fixture
def disk(tmp_path, monkeypatch):
    return Disk(tmp_path, monkeypatch)


def lock(fold=0):
    return R.load("pr48.G-2", "development", fold=fold)


@pytest.fixture(scope="module")
def loaded():
    """An authenticated load before any test changes a record: the situation of a notebook that has been open for a while."""
    return lock()


def noted(body):
    body["changed_after_the_first_load"] = True


def refused(said=None):
    """Both public interfaces, for the loaded reference and for one of another pull request."""
    for call in (lock, lambda: R.verify("corrected_glass")):
        with pytest.raises(M.ManifestError, match=said):
            call()


# --------------------------------------------------------------------------- a record that changes in a running process
RECORDS = {
    "policy lock": (G2 + "g2_locks", lambda b: b["folds"]["0"].update(candidate="filter")),
    "policy fit receipt": (G2 + "node_fit_f0", noted),
    "policy outer receipt": (B0 + "node_b0_outer", lambda b: b["outputs"]["streams"].update(sha256="0" * 64)),
    "parent stream seal": (SEAL + "step3b_streams", lambda b: b["nodes"]["full.lr"].update(receipt_sha256="0" * 64)),
    "parent stage 4 locks": (STEP4A + "step4a_locks", lambda b: b["sites"]["glass"]["0"]["native"].update(cut=.99)),
    "frozen bundle record": (STEP4B + "step4b_frozen", lambda b: b["artifacts"]["glass"].update(sha256="0" * 64)),
    "full-population lock": (STEP4B + "step4b_locks", lambda b: b["sites"]["opaque"]["native"].update(cut=.99)),
    "selective policy locks": (STEP5B + "step5b_locks", noted),
    "PR 45 policy lock": (FREEZE + "full_population_fit", noted)}


@pytest.mark.parametrize("path, edit", RECORDS.values(), ids=[n.replace(" ", "-") for n in RECORDS])
def test_a_record_changed_after_a_successful_load_is_refused(loaded, disk, path, edit):
    record = LOGS / f"{path}.json"
    disk.change(record, edit, sealed=False)
    with pytest.raises(M.ManifestError, match="does not authenticate"):
        lock()
    disk.restore()
    disk.change(record, edit, sealed=True)                              # the record and its sidecar agree with each other again
    refused()


def test_unchanged_records_keep_loading(loaded, disk):
    path, edit = RECORDS["policy lock"]
    assert joblib.hash(lock()) == joblib.hash(loaded)
    disk.change(LOGS / f"{path}.json", edit, sealed=True)
    refused()
    disk.restore()
    assert joblib.hash(lock()) == joblib.hash(loaded), "a refusal must not outlast its cause"


@pytest.mark.parametrize("path", ["pr48/comparison_amendment_v1_2.json", "pr48/decision_contract_v1.json", "pr47/step4b_recovery_v1.json",
                                  "pr46/comparison_amendment_v1_1.json", "pr39/c5_20261116_153459/crossover_baseline.json"])
def test_a_registration_changed_after_a_successful_load_is_refused(loaded, disk, path):
    disk.change(LOGS / path, noted, sealed=False)
    refused("does not authenticate")


def test_a_record_removed_after_a_successful_load_is_refused(loaded, disk):
    disk.changed[disk._key(LOGS / f"{STEP4B}step4b_outer.json")] = disk.folder / "gone.json"
    refused("does not authenticate")


def test_a_published_manifest_changed_after_a_successful_load_is_refused(loaded, disk):
    def edit(body):
        body["systems"]["pr48.G-2"]["capabilities"]["inference"] = dict(available=True, how="forged")
        body["content_sha256"] = records.content_digest({k: v for k, v in body.items() if k != "content_sha256"})
    disk.change(M.FILE, edit, sealed=False)
    refused("stale or altered")


def test_a_command_notices_a_record_that_changes_while_it_runs(disk):
    """The command authenticates the records once for all its references, so it checks them again before it reports."""
    said, changed = [], []

    def say(text, **_):
        said.append(text)
        if not changed:
            changed.append(disk.change(LOGS / f"{STEP5B}step5b_locks.json", noted, sealed=True))
    result = verify_command(["pr48.G-2"], R.Stores(), True, say)
    assert result["status"] == "failed" and not result["records_unchanged"] and result["loading"]["read_from_records_only"] == 5
    disk.restore()
    assert verify_command(["pr48.G-2"], R.Stores(), True, say)["records_unchanged"]


def test_every_load_reads_the_whole_chain_again(loaded, disk):
    """This also fails if a module the chain depends on starts to remember a record."""
    reads = []
    for _ in range(2):
        disk.read.clear()
        lock()
        reads.append({p for p in disk.read if p.startswith(disk._key(LOGS))})
    assert reads[0] == reads[1] and len(reads[0]) > 250


# --------------------------------------------------------------------------- a caller that changes what it was given
def test_changing_a_loaded_policy_changes_no_later_load(loaded):
    other, before = lock(fold=1), joblib.hash(loaded)
    kept, ref = joblib.hash(other), lock()
    for part in (ref.value["lock"], ref.value["lock"]["nodes"], ref.entry["policy"], ref.entry["capabilities"]["inference"], ref.provenance,
                 ref.provenance["records"][0]):
        part["changed_by_the_caller"] = .99
    ref.entry["artifacts"].clear()
    ref.value["lock"]["candidate"] = "edited"
    assert joblib.hash(ref) != before
    assert joblib.hash(lock()) == before and joblib.hash(lock(fold=1)) == kept == joblib.hash(other), "the change reached another load"


def test_changing_the_sources_or_the_manifest_changes_no_later_call(loaded):
    sources, body = M.sources(), M.current()
    sources.policies48["G-2"]["locks"]["folds"]["0"]["candidate"] = "edited"
    sources.seal["nodes"].clear()
    body["systems"]["pr48.G-2"]["capabilities"]["inference"]["available"] = True
    body["systems"].pop("corrected_glass")
    assert joblib.hash(lock()) == joblib.hash(loaded) and "corrected_glass" in M.current()["systems"]
    with pytest.raises(R.Unauthorized):
        R.load("pr48.G-2", "inference")
    for constant in (M.ROLES, M.SCOPES, M.HISTORICAL):
        with pytest.raises(TypeError):
            constant["added"] = "by a caller"
