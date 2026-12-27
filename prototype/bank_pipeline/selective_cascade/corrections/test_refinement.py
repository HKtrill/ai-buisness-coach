"""PR 48 Commit 4, Step 4A: amendment 1.2.0's refinement ledger and R-1's run guard
(``selective_cascade.corrections.refinement``) on a temporary registry; nothing in the repository is written."""
import json
import shutil

import pytest

from corrected_cascade.store import StateError
from feature_research import research_records as records
from selective_cascade import a0 as R
from selective_cascade import contract as K
from selective_cascade import registry as G
from selective_cascade import step4a as W
from selective_cascade.corrections import glass_r1 as R1
from selective_cascade.corrections import iteration2 as I
from selective_cascade.corrections import refinement as RF
from selective_cascade.corrections import runs

GIT = dict(head="a" * 40, branch="test", staged_diff_sha256="0" * 64, unstaged_diff_sha256="0" * 64,
           status_sha256="0" * 64)
RUNNER = "selective_cascade.corrections.test_refinement:fake_runner"
SELF_TEST = "selective_cascade/corrections/test_refinement.py"
FILES = [RF.AMENDMENT_FILE, RF.REGISTRATION_FILE, RF.SELF, RF.PIN_FILE, SELF_TEST]


def fake_runner(*, ledger, registry, spec):
    """A sealed runner for the tests: R-1's single outcome."""
    R1.bound_records(registry, ledger)
    ledger.register("refinement_outcome", R1.outcome_body("no_op_S3", fits=0, seconds=0.0,
                                                          detail=dict(locks_equal_existing=True),
                                                          disposition="no-op (test)"))


@pytest.fixture
def bank(tmp_path, monkeypatch):
    for f in FILES:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(K.BANK / f, tmp_path / f)
    monkeypatch.setattr(K, "BANK", tmp_path)
    monkeypatch.setattr(K, "ROOT", tmp_path / "research_logs" / "pr48")
    return tmp_path


def registry(bank, *, through=2, extra=False):
    """A chain with the cycle's records: both arms' iteration-1 outcomes, then (``through`` 2) GLASS's iteration-2
    hypothesis, the S4 records, its implementation and its outcome (the head)."""
    reg = G.Registry(bank / "reg", bank=bank, git=lambda _: dict(GIT))
    reg.register("methodology", None, dict(x=1))
    reg.register("comparator_implementation", None, dict(x=2))
    for arm in I.ARMS:
        reg.register("comparator_locks", arm, dict(arm=arm))
    for arm, hid in zip(I.ARMS, ("G-1", "A0-L")):
        reg.register("hypothesis", f"{arm}.iteration1", dict(id=hid))
    reg.register("comparator_release", None, dict(exposure=dict(what="the comparators' outer points")))
    for arm in I.ARMS:
        reg.register("correction_implementation", f"{arm}.iteration1", dict(runner="x:y"))
        reg.register("iteration_outcome", f"{arm}.iteration1",
                     W.outcome_body(arm, 1, "infeasible_S2", fits=5, seconds=1.0,
                                    detail=dict(folds_infeasible=[0], exposure="outer labels"), disposition="x"))
    if through >= 2:
        reg.register("hypothesis", "glass.iteration2", dict(id="G-2"))
        reg.register("second_iteration", "glass", dict(decision="opened: iteration-2 hypothesis sealed"))
        reg.register("second_iteration", "opaque", dict(decision="not opened: the person's decision"))
        reg.register("correction_implementation", "glass.iteration2", dict(runner="x:y"))
        reg.register("iteration_outcome", "glass.iteration2",
                     W.outcome_body("glass", 2, "no_op_S3", fits=5, seconds=1.0,
                                    detail=dict(locks_equal_existing=True), disposition="no-op"))
    if extra:
        reg.register("screens", "GLASS-A0", dict(x=3))
    return reg


def test_the_full_order_register_implement_run(bank):
    reg = registry(bank)
    led = RF.Ledger(registry=reg)
    st = RF.state(reg)
    assert st["cycle_complete"] and st["next"] == "amendment" and st["ledger"] == []
    with pytest.raises(K.ContractError, match="not amendment 1.2.0's LF digest"):
        RF.register_amendment(reg, "0" * 64)
    with pytest.raises(K.ContractError, match="register amendment 1.2.0 first"):
        RF.implement(reg, runner=RUNNER, files=FILES, reason="test")
    head = reg.verify().head()
    out = RF.register_amendment(reg, RF.amendment_digest())
    assert out["status"] == "registered" and out["seq"] == 1
    assert RF.register_amendment(reg, RF.amendment_digest())["status"] == "verified"          # idempotent
    am = led.find("amendment")
    assert am["anchor"]["seq"] == head["seq"] and am["anchor"]["content_sha256"] == head["content_sha256"]
    assert am["previous"] == head["content_sha256"] and am["anchor"]["kind"] == "iteration_outcome"
    assert set(am["inputs"]) == {RF.AMENDMENT_FILE, RF.REGISTRATION_FILE, RF.SELF, RF.PIN_FILE}
    assert am["body"]["registration"] == R1.registration_pin() and am["body"]["authorization"]["evaluations"] == 1
    assert am["body"]["cycle"]["iteration_outcome:glass.iteration2"]["seq"] == head["seq"]
    assert am["governing"]["amendment_1_2_0"]["sha256_lf"] == RF.amendment_digest()
    with pytest.raises(K.ContractError, match=r"the implementation \(record 2\) first"):
        RF.run(reg, {})
    with pytest.raises(K.ContractError, match="runner's own file"):
        RF.implement(reg, runner=RUNNER, files=FILES[:-1], reason="test")
    with pytest.raises(K.ContractError, match="corrections runner"):
        RF.implement(reg, runner="selective_cascade.step4a:main", files=FILES, reason="test")
    impl = RF.implement(reg, runner=RUNNER, files=FILES, reason="test")
    assert impl["status"] == "registered" and impl["seq"] == 2
    assert RF.implement(reg, runner=RUNNER, files=FILES, reason="again")["status"] == "verified"
    with pytest.raises(K.ContractError, match="different refinement implementation"):
        RF.implement(reg, runner=RUNNER, files=FILES[1:], reason="other")
    b = R1.bound_records(reg, led)
    assert b["binding"]["amendment"]["seq"] == 1 and b["binding"]["refinement_implementation"]["runner"] == RUNNER
    assert b["binding"]["glass_iteration2_outcome"]["seq"] == head["seq"]
    out = RF.run(reg, {})
    assert out["outcome"] == "no_op_S3" and out["qualified"] is False and out["seq"] == 3
    assert RF.run(reg, {})["status"] == "already recorded"                                    # recorded once
    recs = led.verify(inputs=True)
    assert [r["kind"] for r in recs] == list(RF.KINDS) and recs[2]["body"]["consumes_iteration"] is False
    assert [r["previous"] for r in recs[1:]] == [r["content_sha256"] for r in recs[:-1]]
    with pytest.raises(K.ContractError, match="the next refinement record is none"):
        led.register("refinement_outcome", recs[2]["body"])
    assert len(reg.verify().records) == head["seq"]                                       # the registry is unchanged
    st = RF.state(reg)
    assert st["next"] is None and [r["kind"] for r in st["ledger"]] == list(RF.KINDS)


def test_the_amendment_needs_the_completed_cycle_as_the_registry_head(bank):
    reg = registry(bank, through=1)
    with pytest.raises(K.ContractError, match="not complete"):
        RF.register_amendment(reg, RF.amendment_digest())
    assert RF.state(reg)["cycle_complete"] is False
    reg = registry(bank / "later", extra=True)
    with pytest.raises(K.ContractError, match="head is not GLASS's iteration-2 outcome"):
        RF.register_amendment(reg, RF.amendment_digest())


def test_records_and_sealed_files_are_tamper_evident(bank):
    reg = registry(bank)
    led = RF.Ledger(registry=reg)
    RF.register_amendment(reg, RF.amendment_digest())
    rec = led.root / "0001_amendment.json"
    original = rec.read_bytes()
    rec.write_bytes(original + b" ")
    with pytest.raises(K.ContractError, match="sidecar"):
        led.verify()
    rec.write_bytes(original)
    led.verify()
    (bank / RF.REGISTRATION_FILE).write_text(
        (bank / RF.REGISTRATION_FILE).read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(K.ContractError, match="differs from its seal"):
        led.verify(inputs=True)
    assert len(led.verify(inputs=False)) == 1
    (led.root / "0002_refinement_outcome.json").write_text("{}", encoding="utf-8")
    with pytest.raises(K.ContractError):
        led.verify(inputs=False)


def test_the_anchor_must_stay_in_the_registry(bank):
    reg = registry(bank)
    led = RF.Ledger(registry=reg)
    RF.register_amendment(reg, RF.amendment_digest())
    other = registry(bank / "other")                                                  # same kinds, new ids
    with pytest.raises(K.ContractError, match="anchor is missing or changed"):
        RF.Ledger(led.root, registry=other).verify(inputs=False)


# --------------------------------------------------------------------------- R-1's run root
class _Store(R.Store):
    def start(self, *, seeds, plan, code_files=()):
        self._run = records.start_run(commit=runs.COMMIT, seeds=dict(seeds), root=self.root, run_id=self.run_id,
                                      notebook="test", code_files=tuple(code_files))
        return records.write_run_record(self._run, runs.PLAN, dict(plan))


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "ROOT", tmp_path / "pr48")
    return RF.root()


def test_r1_runs_are_classified_and_invisible_to_the_iteration_guards(root):
    assert RF.existing_runs() == [] and runs.existing_runs() == [] and I.existing_runs() == []
    body = dict(registration=R1.registration_pin(), x=1)
    with RF.opened(body, _Store, seeds={}, code_files=()) as st:
        rid = st.run_id
    assert RF.existing_runs() == [rid] and runs.existing_runs() == [] and I.existing_runs() == []
    assert (root / rid).is_dir() and root.parent == runs.root() and root.name == "refinement"
    held, pub = RF.reservation(), RF.publication()
    assert held["run_id"] == pub["run_id"] == rid and pub["reservation_sha256"] == held["content_sha256"]
    assert runs.reservation("glass") is None and I.reservation("glass") is None
    with RF.opened(body, _Store, seeds={}, code_files=()) as again:
        assert again.run_id == rid                                                    # resumed, never started again
    with pytest.raises(K.ContractError, match="inputs differ"):
        with RF.opened(dict(body, x=2), _Store, seeds={}, code_files=()):
            pass
    f = _Store(root, "c4_20990101_000009")
    f.start(seeds={}, plan=dict(registration=runs.registration_pin("glass")), code_files=())
    with pytest.raises(StateError, match="no R-1 registration"):
        RF.existing_runs()
    shutil.rmtree(root / "c4_20990101_000009")
    (root / "c4_20990101_000010").mkdir()
    with pytest.raises(StateError, match="without a plan"):
        RF.existing_runs()
    shutil.rmtree(root / "c4_20990101_000010")
    (root / RF._record_name("publication")).write_text(json.dumps(dict(pub, plan_sha256="0" * 64)), encoding="utf-8")
    with pytest.raises(StateError, match="does not authenticate"):
        RF.publication()


def test_the_cli_is_read_only_for_status_and_digest(bank, capsys, monkeypatch):
    reg = registry(bank)
    monkeypatch.setattr(G, "Registry", lambda *a, **k: reg)
    assert RF.main(["digest"]) == 0 and capsys.readouterr().out.strip() == RF.amendment_digest()
    assert RF.main(["status"]) == 0 and '"next": "amendment"' in capsys.readouterr().out
    assert not (bank / RF.LEDGER_DIR).exists()
    assert RF.main(["verify"]) == 0 and '"records": 0' in capsys.readouterr().out
    assert RF.main(["register", "--sha256", "0" * 64]) == 1 and "FAILED" in capsys.readouterr().out



def test_collect_copies_authenticated_run_records_and_leaves_objects(bank, tmp_path_factory, monkeypatch):
    """G-2's run folder (named by its registry outcome) is copied with its node arrays, never its pickles; a lock
    record that is not the one its outcome names stops the collection."""
    from selective_cascade.corrections import r1_report as Q
    reg = registry(bank, through=1)
    reg.register("hypothesis", "glass.iteration2", dict(id="G-2"))
    reg.register("second_iteration", "glass", dict(decision="opened: iteration-2 hypothesis sealed"))
    reg.register("second_iteration", "opaque", dict(decision="not opened: the person's decision"))
    reg.register("correction_implementation", "glass.iteration2", dict(runner="x:y"))
    base = I.root()
    st = _Store(base, "c4_20990101_000011")
    st.start(seeds={}, plan=dict(registration=I.registration_pin("glass")), code_files=())
    fold = dict(status="infeasible", candidate=None, rules=dict(pass1=[], pass2=[]), points={}, fitting_paths={},
                generation=dict(depths=[dict(depth=2, parents=58, considered=10, accepted=2, rejected={}, distinct=2,
                                             beam=2, meets_union_precision=0)]))
    st.write("g2_locks", dict(status="infeasible", folds={str(k): dict(fold) for k in range(5)}))
    node = base / st.run_id / "nodes" / "fit_f0" / "outputs"
    node.mkdir(parents=True)
    (node / "arrays.npz").write_bytes(b"npz")
    (node / "serving.joblib").write_bytes(b"pickle")
    run = dict(run_id=st.run_id, plan=st.plan()["content_sha256"], locks=st.read("g2_locks")["content_sha256"])
    reg.register("iteration_outcome", "glass.iteration2",
                 W.outcome_body("glass", 2, "no_op_S3", fits=5, seconds=1.0,
                                detail=dict(locks_equal_existing=True, run=run), disposition="no-op"))
    monkeypatch.setattr(G, "Registry", lambda *a, **k: reg)
    with pytest.raises(K.ContractError, match="outside the repository"):
        Q.collect_runs(bank / "inside", bank=bank)
    ev = tmp_path_factory.mktemp("evidence")
    out = Q.collect_runs(ev / "a", bank=bank)
    got = out["collected"]["G-2"]
    dest = ev / "a" / f"pr48_g2_run_{st.run_id}"
    assert got["present"] and got["locks"] == run["locks"] and (dest / "g2_locks.json").is_file()
    assert (dest / "nodes/fit_f0/outputs/arrays.npz").is_file() and not list(dest.rglob("*.joblib"))
    summary = json.loads((dest / "fitting_summary.json").read_text(encoding="utf-8"))
    assert summary["folds"]["0"]["generation"][0]["distinct"] == 2 and "R-1" not in out["collected"]
    assert Q.collect_runs(ev / "c", bank=bank, only="R-1")["collected"] == {}
    listed = (dest / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
    assert len(listed) == len([f for f in dest.rglob("*") if f.is_file()]) - 2     # all but SHA256SUMS and the summary
    lock = base / st.run_id / "g2_locks.json"
    lock.write_bytes(lock.read_bytes() + b" ")
    with pytest.raises(K.ContractError, match="does not authenticate"):
        Q.collect_runs(ev / "b", bank=bank)


def test_outcome_arrays_use_the_registrys_format_and_verify(bank):
    """An outcome's arrays are written once in the registry's declaration format, and verified by digest."""
    import numpy as np
    reg = registry(bank)
    led = RF.Ledger(registry=reg)
    RF.register_amendment(reg, RF.amendment_digest())
    RF.implement(reg, runner=RUNNER, files=FILES, reason="test")
    arrays = dict(rows=np.arange(6, dtype=np.int64), action=np.array([1, 0, -1, 1, 0, 0], np.int8))
    rec = led.register("refinement_outcome", R1.outcome_body("no_op_S3", fits=0, seconds=0.0,
                                                             detail=dict(locks_equal_existing=True), disposition="x"),
                       arrays=arrays)
    spec = rec["arrays"]
    assert set(spec) == {"file", "sha256", "arrays"} and set(spec["arrays"]) == {"rows", "action"}
    got = led.load_arrays(rec)
    assert all(np.array_equal(got[k], arrays[k]) for k in arrays)
    assert len(led.verify(inputs=True, arrays=True)) == 3
    path = led.root / "arrays" / spec["file"]
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(K.ContractError, match="missing or differ"):
        led.verify(inputs=False, arrays=True)
