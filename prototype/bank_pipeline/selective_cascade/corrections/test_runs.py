"""PR 48 Commit 4, Step 4A: the correction runs' shared machinery (``selective_cascade.corrections.runs``)."""
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from corrected_cascade.store import StateError
from feature_research import research_records as records
from selective_cascade import a0 as R
from selective_cascade import amendment_pin as AP
from selective_cascade import contract as K
from selective_cascade import opaque_run as P
from selective_cascade.corrections import runs

#: the sealed iteration-1 hypothesis records of the Windows registry (records 6 and 7, Run A)
SEALED = {"glass": (6, "1d3b03fa74ee5bd7bae6ffe99444b22032bca8c52c7ddd617e689b19757376fc"),
          "opaque": (7, "348949cd5b677f2b8b8fdba138de7a98ce491c701f495c5b88d8e806932f939e")}
PACKAGE = Path(runs.__file__).resolve().parents[1]


# --------------------------------------------------------------------------- registrations
def test_registrations_are_pinned_and_bound_to_the_sealed_hypotheses():
    for arm in runs.ARMS:
        reg = runs.registration(arm)
        h = reg["hypothesis"]
        assert (h["seq"], h["content_sha256"]) == SEALED[arm] and h["scope"] == runs.SCOPES[arm]
        assert reg["governing"]["amendment"]["canonical_sha256"] == AP.SHA256
        assert reg["governing"]["decision_contract"] == K.SHA256
        assert runs.registration_pin(arm)["id"] == reg["id"] != runs.registration_pin(runs.ARMS[arm == "glass"])["id"]
    assert runs.registration("glass")["base_registration"] == R.registration_pin()
    assert runs.registration("opaque")["base_registration"] == P.registration_pin()


def test_registrations_restate_the_sealed_change_verbatim():
    """When the Windows registry is present, each registration's change is its sealed hypothesis's change."""
    folder = K.ROOT / "step4a_registry"
    for arm, name in (("glass", "0006_hypothesis__glass_iteration1.json"),
                      ("opaque", "0007_hypothesis__opaque_iteration1.json")):
        f = folder / name
        if not f.is_file():
            pytest.skip("the Step 4A registry is local (Windows run evidence)")
        rec = json.loads(f.read_text(encoding="utf-8"))
        assert rec["content_sha256"] == SEALED[arm][1] and rec["seq"] == SEALED[arm][0]
        assert runs.registration(arm)["change"] == rec["body"]["change"]


def test_a_changed_registration_is_refused(tmp_path, monkeypatch):
    for arm, s in runs.REGISTRATIONS.items():
        dst = tmp_path / s["file"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        body = json.loads((K.BANK / s["file"]).read_text(encoding="utf-8"))
        body["budget"]["seconds"] += 1
        dst.write_text(json.dumps(body), encoding="utf-8")
    monkeypatch.setattr(K, "BANK", tmp_path)
    for arm in runs.ARMS:
        with pytest.raises(K.ContractError, match="is not the pinned"):
            runs.registration(arm)


def test_the_runners_live_in_a_subpackage_the_sealed_isolation_test_does_not_list():
    """The methodology record seals test_amendment's top-level module list; the runners are a subpackage, and no
    Commit 1-3 module imports them."""
    top = {f.name for f in PACKAGE.glob("*.py")}
    assert not any(n.startswith(("glass_g1", "opaque_a0l", "runs", "pins")) for n in top)
    historical = ("a0.py", "glass_a0.py", "opaque.py", "opaque_run.py", "contract.py", "curves.py", "pin.py")
    for name in historical:
        assert not re.search(r"\bcorrections\b", (PACKAGE / name).read_text(encoding="utf-8")), name
    sealed_step4a = ("comparators.py", "screens.py", "evaluation.py", "step4a.py", "registry.py", "traces.py")
    for name in sealed_step4a:                                         # the runners are reached only through the
        assert "selective_cascade.corrections" not in (PACKAGE / name).read_text(encoding="utf-8"), name  # registry


# --------------------------------------------------------------------------- the guard
class _Store(R.Store):
    def start(self, *, seeds, plan, code_files=()):
        self._run = records.start_run(commit=runs.COMMIT, seeds=dict(seeds), root=self.root, run_id=self.run_id,
                                      notebook="test", code_files=tuple(code_files))
        return records.write_run_record(self._run, runs.PLAN, dict(plan))


def _plan(arm="glass", **extra):
    return dict(registration=runs.registration_pin(arm), fixture=1, **extra)


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "ROOT", tmp_path / "pr48")
    return runs.root()


def test_every_run_folder_is_classified_and_anything_unknown_fails_closed(root):
    assert runs.existing_runs() == []
    s = _Store(root, "c4_20990101_000001")
    s.start(seeds={}, plan=_plan(), code_files=())
    o = _Store(root, "c4_20990101_000002")
    o.start(seeds={}, plan=_plan("opaque"), code_files=())
    assert runs.existing_runs("glass") == ["c4_20990101_000001"]
    assert runs.existing_runs("opaque") == ["c4_20990101_000002"] and len(runs.existing_runs()) == 2
    (root / "c4_20990101_000003").mkdir()                                     # a run folder without a plan
    with pytest.raises(StateError, match="without a plan"):
        runs.existing_runs()
    shutil.rmtree(root / "c4_20990101_000003")
    f = _Store(root, "c4_20990101_000004")
    f.start(seeds={}, plan=dict(registration=R.registration_pin()), code_files=())       # a foreign registration
    with pytest.raises(StateError, match="no correction registration"):
        runs.existing_runs()
    shutil.rmtree(root / "c4_20990101_000004")
    c2 = R.Store(root, "c2_20990101_000005")                                  # not a Commit 4 run
    c2.start(seeds={}, plan=_plan(), code_files=())
    with pytest.raises(StateError, match="not\\s+this Commit 4 folder"):
        runs.existing_runs()
    shutil.rmtree(root / "c2_20990101_000005")
    plan = root / "c4_20990101_000001" / "plan.json"
    plan.write_bytes(plan.read_bytes().replace(b'"fixture": 1', b'"fixture": 2'))   # a damaged plan
    with pytest.raises(StateError, match="does not authenticate"):
        runs.existing_runs()


def test_a_run_is_reserved_published_once_and_resumed_with_its_plan(root, monkeypatch):
    with runs.opened("glass", _plan(), _Store, seeds={}, code_files=()) as st:
        rid = st.run_id
        assert runs.existing_runs("glass") == [rid] and st.plan()["registration"]["id"] == "pr48-step4a-glass-g1"
        with pytest.raises(StateError, match="another correction session"):
            with runs.session(root):
                pass
    held, pub = runs.reservation("glass"), runs.publication("glass")
    assert held["run_id"] == pub["run_id"] == rid and pub["reservation_sha256"] == held["content_sha256"]
    assert pub["plan_sha256"] == st.plan()["content_sha256"] and runs.reservation("opaque") is None
    with runs.opened("glass", _plan(), _Store, seeds={}, code_files=()) as again:
        assert again.run_id == rid                                            # resumed, never started again
    with pytest.raises(K.ContractError, match="inputs differ"):
        with runs.opened("glass", _plan(fixture2=True), _Store, seeds={}, code_files=()):
            pass
    shutil.move(str(root / rid), str(root.parent / "elsewhere"))              # a published run whose folder is lost
    with pytest.raises(K.ContractError, match="folder is missing"):
        with runs.opened("glass", _plan(), _Store, seeds={}, code_files=()):
            pass


def test_a_reservation_without_publication_is_published_on_resume(root):
    runs.root().mkdir(parents=True)
    runs._reserve("opaque", "c4_20990101_000010")                             # stopped right after reserving
    with runs.opened("opaque", _plan("opaque"), _Store, seeds={}, code_files=()) as st:
        assert st.run_id == "c4_20990101_000010" and runs.publication("opaque")["run_id"] == st.run_id
    with pytest.raises(StateError, match="already reserved"):
        runs._reserve("opaque", "c4_20990101_000011")
    bad = root / runs._record_name("opaque", "publication")
    bad.write_text(bad.read_text(encoding="utf-8").replace('"kind"', '"kind_"'), encoding="utf-8")
    with pytest.raises(StateError, match="does not authenticate"):
        runs.publication("opaque")


# --------------------------------------------------------------------------- reporting helpers
def _cand(i, ok_a, ok_b, fold=0):
    gates = dict(a=ok_a, b=ok_b)
    reason = None if ok_a and ok_b else ("a" if not ok_a else "b")
    return dict(id=f"c{i}", **{"pass": "pass1"}, fold=fold, call="pass1.call0", definition=f"x={i}", support=10 + i,
                metrics=dict(precision=.5), gates=gates, reason=reason)


def test_rejection_arrays_keep_every_candidate_and_aggregate_per_call():
    summary, arrays = runs.rejection_arrays("g", [_cand(0, True, True), _cand(1, False, True), _cand(2, True, False)],
                                            ("a", "b"))
    assert summary["totals"] == dict(candidates=3, eligible=1, rejected=2)
    agg = summary["aggregate"]["pass1|fold0|pass1.call0"]
    assert agg == dict(candidates=3, eligible=1, rejected_by=dict(a=1, b=1))
    assert arrays["g.reason"].tolist() == ["", "a", "b"] and arrays["g.gate.a"].tolist() == [1, 0, 1]
    assert arrays["g.support"].tolist() == [10, 11, 12] and arrays["g.eligible"].tolist() == [1, 0, 0]
    with pytest.raises(K.ContractError, match="failed gate"):
        runs.rejection_arrays("g", [dict(_cand(1, False, True), reason="b")], ("a", "b"))
    empty, ea = runs.rejection_arrays("g", [], ("a", "b"))
    assert empty["totals"]["candidates"] == 0 and all(v.shape == (0,) for v in ea.values())


def test_descriptive_helpers():
    y = np.array([1, 1, 0, 0, 0, 1, 0, 0])
    a = np.array([1, 0, -1, 0, 0, 1, 1, -1])
    ref = np.array([1, -1, 0, 0, -1, 1, 0, 0])
    ch = runs.changed_subset(y, a, ref)
    assert ch["rows"] == 5 and ch["positives"] == 1 and ch["pairs"]["-1->0"] == dict(rows=2, positives=1)
    assert ch["candidate"]["issued_negative"] == 2 and ch["candidate"]["npv"] == .5
    c = runs.contrasts(y, a, dict(C_ref=dict(status="near_feasible", actions=ref),
                                  C_std=dict(status="unavailable", actions=None)))
    d = c["comparators"]["C_ref"]["difference"]
    assert d["coverage"] == pytest.approx(6 / 8 - 6 / 8) and c["comparators"]["C_std"]["contrast"] is None
    nb = runs.nadeau_bengio([.01, .02, .03, .02, .02], .25, .95)
    assert nb["mean"] == pytest.approx(.02) and nb["interval"][0] < .02 < nb["interval"][1]
    assert runs.nadeau_bengio([.01], .25, .95)["interval"] == [None, None]
    fo = runs.fitting_to_outer({"0": dict(coverage=.6, precision=.4, npv=.96, effective_recall=.65)},
                               {"0": dict(coverage=.55, precision=.38, npv=.95, effective_recall=.6)})
    assert fo["0"]["coverage"] == pytest.approx(-.05) and fo["1"] is None


class _Recorder:
    def __init__(self):
        self.calls = []

    def register(self, kind, scope, body, arrays=None):
        self.calls.append(dict(kind=kind, scope=scope, body=body, arrays=arrays))
        return dict(kind=kind, scope=scope, body=body)


def test_record_outcome_writes_a_checked_iteration_outcome():
    rec = _Recorder()
    runs.record_outcome(rec, "glass", "no_op_S0", fits=0, seconds=0.0, detail=dict(positive_cuts_changed=False),
                        disposition="no-op")
    c = rec.calls[0]
    assert (c["kind"], c["scope"]) == ("iteration_outcome", "glass.iteration1") and c["body"]["consumes_iteration"]
    with pytest.raises(K.ContractError, match="zero-fit"):
        runs.record_outcome(rec, "glass", "no_op_S0", fits=1, seconds=0.0, detail=dict(positive_cuts_changed=False))
    with pytest.raises(K.ContractError, match="names what it exposed"):
        runs.record_outcome(rec, "opaque", "infeasible_S2", fits=5, seconds=1.0,
                            detail=dict(folds_infeasible=[1], exposure=" "))


# --------------------------------------------------------------------------- Run B on a copy of the registry
RUN_A = 12                                             # Run A's records: the chain Run B extends


def _run_a_prefix(src: Path, dst: Path) -> int:
    """Copy the authoritative registry's records 1-12 (their sidecars and arrays, byte for byte) into ``dst``."""
    (dst / "arrays").mkdir(parents=True)
    n = 0
    for f in sorted(src.glob("[0-9][0-9][0-9][0-9]_*.json")):
        if int(f.name[:4]) > RUN_A:
            continue
        for g in (f, f.with_name(f.name + ".sha256")):
            shutil.copyfile(g, dst / g.name)
        rec = json.loads(f.read_bytes().decode("utf-8"))
        if rec.get("arrays"):
            shutil.copyfile(src / "arrays" / rec["arrays"]["file"], dst / "arrays" / rec["arrays"]["file"])
        n += 1
    return n

def test_run_b_registers_both_implementations_and_stage_8_consumes_each_iteration_once(tmp_path, monkeypatch):
    """The Run B sequence against a copy of the authoritative registry (Run A's 12 records): the existing
    ``implement`` registration for each arm, then stage 8 calling the sealed runners (stubbed here: the real ones
    need the real data), then stage 10 waiting for the person's S4 decision."""
    from selective_cascade import amendment as AM
    from selective_cascade import registry as G
    from selective_cascade import step4a as W
    from selective_cascade.corrections import glass_g1 as G1
    from selective_cascade.corrections import opaque_a0l as L
    src = G.default_root()
    if not (src / "arrays").is_dir():
        pytest.skip("the Step 4A registry and its arrays are not present")
    authoritative = G.Registry().verify(inputs=True).report
    reg = G.Registry(tmp_path / "registry")
    assert _run_a_prefix(src, reg.root) == RUN_A          # Run B's starting point, whatever Run B has added since
    before = reg.verify(inputs=True)
    assert len(before.records) == RUN_A and before.find("correction_implementation", "glass.iteration1") is None
    with pytest.raises(K.ContractError, match="must be among the sealed files"):
        W.implement(reg, arm="glass", runner="selective_cascade.corrections.glass_g1:run",
                    files=runs.SHARED_FILES, reason="x")
    assert {a: v["state"] for a, v in runs.check(reg)["arms"].items()} == dict.fromkeys(
        runs.ARMS, "awaiting its correction_implementation record")
    for arm, mod in (("glass", G1), ("opaque", L)):
        with pytest.raises(K.ContractError, match="must be registered first"):
            runs.bound_records(reg, arm, runs.registration(arm))
        rec = W.implement(reg, arm=arm, runner=f"{mod.__name__}:run", files=mod.IMPLEMENTATION_FILES,
                          reason=f"{runs.REGISTRATIONS[arm]['hypothesis']} as sealed")
        assert sorted(rec["inputs"]) == sorted(set(mod.IMPLEMENTATION_FILES))
        assert rec["body"]["hypothesis"]["seq"] == SEALED[arm][0]
        b = runs.bound_records(reg, arm, runs.registration(arm))
        assert b["binding"]["correction_implementation"]["seq"] == rec["seq"]
    with pytest.raises(K.ContractError, match="already registered"):
        W.implement(reg, arm="glass", runner="selective_cascade.corrections.glass_g1:run",
                    files=G1.IMPLEMENTATION_FILES, reason="again")
    state = runs.check(reg)["arms"]
    assert {a: v["state"] for a, v in state.items()} == dict.fromkeys(
        runs.ARMS, "implementation registered: stage 8 runs it")
    assert state["glass"]["files"] == list(G1.IMPLEMENTATION_FILES) and state["opaque"]["runner"] == f"{L.__name__}:run"

    calls = []

    def fake_glass(*, registry, spec, scope):
        calls.append(scope)
        runs.bound_records(registry, "glass", runs.registration("glass"))
        runs.record_outcome(registry, "glass", "no_op_S0", fits=0, seconds=0.0,
                            detail=dict(positive_cuts_changed=False), disposition="no-op (stopping.S0)")

    def fake_opaque(*, registry, spec, scope):
        calls.append(scope)
        runs.bound_records(registry, "opaque", runs.registration("opaque"))
        runs.record_outcome(registry, "opaque", "infeasible_S2", fits=5, seconds=1.0,
                            detail=dict(folds_infeasible=[2], exposure="outer labels (fixture)"),
                            disposition="infeasible (stopping.S2): descriptive frontier only; no claim")
    monkeypatch.setattr(G1, "run", fake_glass)
    monkeypatch.setattr(L, "run", fake_opaque)
    wf = W.Workflow(reg, log=lambda s: None)
    wf.spec = AM.read()[2]
    assert wf.corrections() == dict(glass="outcome recorded", opaque="outcome recorded")
    assert calls == ["glass.iteration1", "opaque.iteration1"]
    assert wf.corrections() == dict(glass="outcome recorded", opaque="outcome recorded") and len(calls) == 2
    for arm in runs.ARMS:
        with pytest.raises(K.ContractError, match="already recorded"):
            runs.bound_records(reg, arm, runs.registration(arm))
    with pytest.raises(W.Stop, match="need your decision"):
        wf.second_iteration()
    assert {a: v["iteration_outcome"]["outcome"] for a, v in runs.check(reg)["arms"].items()} == dict(
        glass="no_op_S0", opaque="infeasible_S2")
    chain = reg.verify(inputs=True)
    assert [(r["kind"], r["scope"]) for r in chain.records[len(before.records):]] == [
        ("correction_implementation", "glass.iteration1"), ("correction_implementation", "opaque.iteration1"),
        ("iteration_outcome", "glass.iteration1"), ("iteration_outcome", "opaque.iteration1")]
    assert chain.find("second_iteration", "glass") is None                 # iteration 2 is never opened here
    assert G.Registry().verify(inputs=True).report == authoritative        # the authoritative registry is untouched


def test_correction_records_are_byte_exact_and_node_stores_stay_local_in_git():
    """A correction run's records, sidecars and root records are verified as raw bytes (never converted to CRLF on a
    Windows checkout); its node store, the session lock and unpublished staging copies stay local."""
    import subprocess
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    base = "research_logs/pr48/step4a_corrections"
    run = f"{base}/c4_20990101_000001"
    exact = [f"{run}/plan.json", f"{run}/g1_locks.json.sha256", f"{base}/a0l_publication.json"]
    out = subprocess.run(["git", "check-attr", "text", "--", *exact], cwd=str(K.BANK), capture_output=True, text=True)
    if out.returncode != 0:
        pytest.skip("not inside a Git work tree")
    assert out.stdout.count("text: unset") == len(exact), out.stdout
    local = [f"{run}/nodes/a0_fit_f0/contract.json", f"{base}/.corrections_session.lock",
             f"{base}/.corrections_staging/plan.json"]
    tracked = [f"{run}/plan.json", f"{run}/g1_locks.json", f"{base}/g1_reservation.json"]
    for path, ignored in [(p, True) for p in local] + [(p, False) for p in tracked]:
        res = subprocess.run(["git", "check-ignore", "-q", "--no-index", "--", path], cwd=str(K.BANK))
        assert (res.returncode == 0) == ignored, path
