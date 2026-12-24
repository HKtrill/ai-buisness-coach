"""PR 48 Commit 4, Step 4A: the second correction iteration (``selective_cascade.corrections.iteration2``) on a
temporary registry with the sealed workflow's own stage 10; nothing in the repository is written."""
import json
import shutil
from pathlib import Path

import pytest

from corrected_cascade.store import StateError
from feature_research import research_records as records
from selective_cascade import a0 as R
from selective_cascade import amendment as AM
from selective_cascade import contract as K
from selective_cascade import registry as G
from selective_cascade import step4a as W
from selective_cascade.corrections import glass_g2 as G2
from selective_cascade.corrections import iteration2 as I
from selective_cascade.corrections import runs

GIT = dict(head="a" * 40, branch="test", staged_diff_sha256="0" * 64, unstaged_diff_sha256="0" * 64,
           status_sha256="0" * 64)
RUNNER = "selective_cascade.corrections.test_iteration2:fake_runner"
FILES = [I.DRAFT, I.SELF, "selective_cascade/corrections/test_iteration2.py", G2.REGISTRATION_FILE]


def fake_runner(*, registry, spec, scope):
    """A sealed runner for the tests: one iteration-2 outcome."""
    G2.record_outcome(registry, "no_op_S3", fits=0, seconds=0.0, detail=dict(locks_equal_existing=True),
                      disposition="no-op (test)")


@pytest.fixture(scope="module")
def spec():
    return AM.specification()


@pytest.fixture
def bank(tmp_path, monkeypatch):
    for f in FILES:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(K.BANK / f, tmp_path / f)
    monkeypatch.setattr(K, "BANK", tmp_path)
    monkeypatch.setattr(K, "ROOT", tmp_path / "research_logs" / "pr48")
    return tmp_path


def chain_through_iteration1(bank, outcomes=("infeasible_S2", "infeasible_S2")):
    reg = G.Registry(bank / "reg", bank=bank, git=lambda _: dict(GIT))
    reg.register("methodology", None, dict(x=1))
    reg.register("comparator_implementation", None, dict(x=2))
    for arm in I.ARMS:
        reg.register("comparator_locks", arm, dict(arm=arm))
    for arm, hid in zip(I.ARMS, ("G-1", "A0-L")):
        reg.register("hypothesis", f"{arm}.iteration1", dict(id=hid))
    reg.register("comparator_release", None, dict(exposure=dict(what="the comparators' outer points")))
    for arm, o in zip(I.ARMS, outcomes):
        reg.register("correction_implementation", f"{arm}.iteration1", dict(runner="x:y"))
        detail = dict(folds_infeasible=[0], exposure="outer labels") if o == "infeasible_S2" else \
            dict(locks_equal_existing=True)
        reg.register("iteration_outcome", f"{arm}.iteration1",
                     W.outcome_body(arm, 1, o, fits=5, seconds=1.0, detail=detail, disposition=o))
    return reg


def stage10(reg, spec, close=("opaque",)):
    wf = W.Workflow(reg, close_second=close)
    wf.spec = spec
    return wf.second_iteration()


def test_the_full_order_seal_s4_implement_run(bank, spec):
    reg = chain_through_iteration1(bank)
    with pytest.raises(K.ContractError, match="not the reviewed"):
        I.seal(reg, spec, "glass", "0" * 64)
    with pytest.raises(K.ContractError, match="not sealed"):
        I.implement(reg, arm="glass", runner=RUNNER, files=FILES, reason="test")
    sealed = I.seal(reg, spec, "glass", I.draft_digest())
    assert sealed["status"] == "sealed" and sealed["id"] == "G-2"
    assert I.seal(reg, spec, "glass", "anything")["status"] == "verified"           # idempotent, never twice
    hyp = reg.verify().find("hypothesis", "glass.iteration2")
    assert set(hyp["inputs"]) == {I.DRAFT, I.SELF} and hyp["body"]["iteration"] == 2
    assert hyp["body"]["exposure"]["seen_before_sealing"] and hyp["body"]["exposure"]["chain"]
    assert hyp["body"]["bindings"]["iteration1"]["outcome"]["outcome"] == "infeasible_S2"
    assert hyp["body"]["timing"] == spec["timing"]["iteration_2"] and hyp["body"]["rule"] == spec["stopping"]["S4"]
    with pytest.raises(K.ContractError, match="has not recorded the second iteration as opened"):
        I.implement(reg, arm="glass", runner=RUNNER, files=FILES, reason="test")
    assert stage10(reg, spec) == {"glass": "opened: iteration-2 hypothesis sealed",
                                  "opaque": "not opened: no newly observed, named limitation (the person's decision)"}
    s4 = reg.verify().find("second_iteration", "glass")
    assert s4["body"]["iterations_remaining"] == 1 and s4["seq"] > hyp["seq"]
    with pytest.raises(K.ContractError, match="no correction_implementation"):
        I.run(reg, spec, "glass")
    with pytest.raises(K.ContractError, match="must be among the sealed files"):
        I.implement(reg, arm="glass", runner=RUNNER, files=[I.DRAFT], reason="test")
    with pytest.raises(K.ContractError, match="corrections"):
        I.implement(reg, arm="glass", runner="selective_cascade.step4a:main", files=FILES, reason="test")
    impl = I.implement(reg, arm="glass", runner=RUNNER, files=FILES, reason="test")
    assert impl["status"] == "registered"
    assert I.implement(reg, arm="glass", runner=RUNNER, files=FILES, reason="again")["status"] == "verified"
    with pytest.raises(K.ContractError, match="different implementation"):
        I.implement(reg, arm="glass", runner=RUNNER, files=FILES[:3], reason="other")
    b = G2.bound_records(reg, G2.registration())                    # the G-2 runner's binding accepts this order
    assert b["binding"]["hypothesis"]["seq"] < b["binding"]["second_iteration"]["seq"] < \
        b["binding"]["correction_implementation"]["seq"]
    out = I.run(reg, spec, "glass")
    assert out["outcome"] == "no_op_S3" and out["qualified"] is False
    assert I.run(reg, spec, "glass")["seq"] == out["seq"]                         # recorded once
    rec = reg.verify().find("iteration_outcome", "glass.iteration2")
    assert rec["body"]["iteration"] == 2 and rec["requires"][0]["scope"] == "glass.iteration2"
    with pytest.raises(K.ContractError, match="already recorded"):
        G2.bound_records(reg, G2.registration())
    st = I.state(reg)
    assert st["arms"]["glass"]["state"] == "outcome recorded"
    assert st["arms"]["opaque"]["state"] == "closed: no second iteration"
    assert [r["kind"] for r in reg.verify().records[-5:]] == ["hypothesis", "second_iteration", "second_iteration",
                                                              "correction_implementation", "iteration_outcome"]


def test_a_closed_arm_opens_no_second_iteration(bank, spec):
    reg = chain_through_iteration1(bank)
    stage10(reg, spec, close=("glass", "opaque"))
    with pytest.raises(K.ContractError, match="already recorded"):
        I.seal(reg, spec, "glass", I.draft_digest())
    assert I.state(reg)["arms"]["glass"]["state"] == "closed: no second iteration"


def test_sealing_needs_the_iteration1_outcome_and_the_drafts_arm(bank, spec):
    reg = G.Registry(bank / "reg", bank=bank, git=lambda _: dict(GIT))
    reg.register("methodology", None, dict(x=1))
    reg.register("comparator_implementation", None, dict(x=2))
    for arm in I.ARMS:
        reg.register("comparator_locks", arm, dict(arm=arm))
    with pytest.raises(K.ContractError, match="iteration-1 outcome is not recorded"):
        I.seal(reg, spec, "glass", I.draft_digest())
    reg = chain_through_iteration1(bank / "second")                                   # a fresh chain
    with pytest.raises(K.ContractError, match="no iteration-2 hypothesis for this arm"):
        I.seal(reg, spec, "opaque", I.draft_digest())


def test_the_draft_must_be_complete_and_in_a_permitted_family(bank, spec):
    d = json.loads((bank / I.DRAFT).read_text(encoding="utf-8"))
    d["arms"]["glass"]["mechanism"] = "candidate-generation scoring"
    (bank / I.DRAFT).write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(K.ContractError, match="outside the permitted families"):
        I.load_draft(spec, "glass")
    d["arms"]["glass"]["mechanism"] = G2.MECHANISM
    del d["arms"]["glass"]["expected_effect"]
    (bank / I.DRAFT).write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(K.ContractError, match="lacks"):
        I.load_draft(spec, "glass")


# --------------------------------------------------------------------------- the iteration-2 run root
class _Store(R.Store):
    def start(self, *, seeds, plan, code_files=()):
        self._run = records.start_run(commit=runs.COMMIT, seeds=dict(seeds), root=self.root, run_id=self.run_id,
                                      notebook="test", code_files=tuple(code_files))
        return records.write_run_record(self._run, runs.PLAN, dict(plan))


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "ROOT", tmp_path / "pr48")
    return I.root()


def test_iteration2_runs_are_classified_and_invisible_to_the_iteration1_guard(root):
    assert I.existing_runs() == [] and runs.existing_runs() == []
    with I.opened("glass", dict(registration=I.registration_pin("glass"), x=1), _Store, seeds={}, code_files=()) as st:
        rid = st.run_id
    assert I.existing_runs("glass") == [rid] and runs.existing_runs() == []          # the iteration-1 guard is unchanged
    assert (root / rid).is_dir() and root.parent == runs.root()
    held, pub = I.reservation("glass"), I.publication("glass")
    assert held["run_id"] == pub["run_id"] == rid and runs.reservation("glass") is None
    with I.opened("glass", dict(registration=I.registration_pin("glass"), x=1), _Store, seeds={}, code_files=()) as again:
        assert again.run_id == rid                                                    # resumed, never started again
    with pytest.raises(K.ContractError, match="inputs differ"):
        with I.opened("glass", dict(registration=I.registration_pin("glass"), x=2), _Store, seeds={}, code_files=()):
            pass
    f = _Store(root, "c4_20990101_000009")
    f.start(seeds={}, plan=dict(registration=runs.registration_pin("glass")), code_files=())  # an iteration-1 id
    with pytest.raises(StateError, match="no iteration-2 registration"):
        I.existing_runs()
    shutil.rmtree(root / "c4_20990101_000009")
    (root / "c4_20990101_000010").mkdir()
    with pytest.raises(StateError, match="without a plan"):
        I.existing_runs()
