"""Tests of the Step 4A workflow (selective_cascade.step4a): the hypothesis drafts and their review gate, iteration
outcomes, the stage order, resumption after interruption, failure handling, missing or corrupted sealed arrays,
replay integrity, revisions and the stop at the correction dependency. The real comparator lock, release and
array code runs on synthetic fitting and outer streams in a temporary repository copy; the screens stage is a
stand-in. The real registry is never written."""
import json
import shutil
import sys
import types

import numpy as np
import pytest

from selective_cascade import amendment as A
from selective_cascade import comparators as C
from selective_cascade import contract as K
from selective_cascade import curves as CV
from selective_cascade import registry as R
from selective_cascade import screens as S
from selective_cascade import step4a as W


@pytest.fixture(scope="module")
def spec():
    return A.specification()


def test_the_drafts_hold_every_iteration_record_content(spec):
    draft = W.load_hypotheses(spec)
    assert len(spec["iteration_records"]["contents"]) == 12 == len(W.CONTENTS) + 1      # + the exposure record
    assert draft["arms"]["glass"]["id"] == "G-1" and draft["arms"]["opaque"]["id"] == "A0-L"
    assert "OPAQUE-B0" not in json.dumps(draft["arms"]["opaque"]["change"])           # no B0 correction


@pytest.mark.parametrize("edit, match", [
    (lambda d: d["arms"]["glass"].pop("expected_effect"), "lacks"),
    (lambda d: d["arms"]["opaque"].__setitem__("id", "B0-T"), "recommended first iteration"),
    (lambda d: d["arms"]["glass"].__setitem__("change", "something else"), "registered change"),
])
def test_a_changed_draft_is_refused(tmp_path, spec, edit, match):
    d = json.loads((K.BANK / W.HYPOTHESES).read_text(encoding="utf-8"))
    edit(d)
    (tmp_path / W.HYPOTHESES).parent.mkdir(parents=True)
    (tmp_path / W.HYPOTHESES).write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(K.ContractError, match=match):
        W.load_hypotheses(spec, tmp_path)


def test_iteration_outcomes_are_distinct_and_always_consumed():
    s0 = W.outcome_body("glass", 1, "no_op_S0", fits=0, seconds=3, detail=dict(positive_cuts_changed=False))
    assert s0["consumes_iteration"] and s0["scored"] is False and s0["rule"] == "stopping.S0"
    with pytest.raises(K.ContractError, match="zero-fit"):
        W.outcome_body("glass", 1, "no_op_S0", fits=1, seconds=3, detail=dict(positive_cuts_changed=False))
    with pytest.raises(K.ContractError, match="missing"):
        W.outcome_body("opaque", 1, "computational_failure", fits=2, seconds=9, detail=dict(error="x"))
    with pytest.raises(K.ContractError, match="one retry"):
        W.outcome_body("opaque", 1, "computational_failure", fits=2, seconds=9, detail=dict(error="x", retried=True))
    with pytest.raises(K.ContractError, match="missing"):
        W.outcome_body("glass", 1, "infeasible_S2", fits=10, seconds=9, detail=dict(folds_infeasible=[3]))
    with pytest.raises(K.ContractError, match="names what it exposed"):
        W.outcome_body("glass", 1, "scored", fits=1, seconds=1, detail=dict(evaluation={}, exposure=" "))
    inf = W.outcome_body("glass", 1, "infeasible_S2", fits=10, seconds=9,
                         detail=dict(folds_infeasible=[3], exposure="outer labels: descriptive trace"))
    assert inf["exposure"] == dict(what="outer labels: descriptive trace")
    ex = W.outcome_body("glass", 1, "allowance_exhausted", fits=10, seconds=9, detail=dict(allowance="fits"))
    assert len({inf["outcome"], ex["outcome"], s0["outcome"]}) == 3 and inf["scored"] == "descriptive"
    with pytest.raises(K.ContractError, match="unknown"):
        W.outcome_body("glass", 1, "partial", fits=0, seconds=0, detail={})


def test_selfcheck_passes():
    assert W.selfcheck()["passed"]


def test_reports_are_written_atomically(tmp_path):
    W.write_report(tmp_path / "r.json", dict(outcome="waiting", report_complete=True))
    assert json.loads((tmp_path / "r.json").read_text())["outcome"] == "waiting"
    assert not list(tmp_path.glob("*.tmp")) and W.EXIT == dict(complete=0, partial=0, waiting=3, failed=1)


# =========================================================================== synthetic streams for the real code
def _fold(seed, n=1500):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < .2).astype(int)
    s = np.clip(np.where(y == 1, rng.normal(.72, .13, n), rng.normal(.28, .13, n)), 0, 1)
    return y, (s >= .5).astype(np.int8), np.round(np.abs(s - .5), 3)


def _inputs():
    rows, y, st = {}, {}, {}
    for k in C.FOLDS:
        yk, d, c = _fold(k)
        rows[k], y[k] = np.arange(len(yk), dtype=np.int64) + 100000 * k, yk.astype(np.int8)
        st[k] = dict(d=d, c=c)
    return dict(rows=rows, y=y, fold_of=lambda r: (np.asarray(r) // 100000 + 1) % 5, outer_access=C.OUTER_ACCESS), st


def _seal_arrays():
    rng = np.random.default_rng(9)
    n = 2000
    out = dict(rows=np.arange(n, dtype=np.int64), y=(rng.random(n) < .2).astype(np.int8),
               fold=np.repeat(np.arange(5), n // 5).astype(np.int8))
    for arm in C.ARMS:
        s = np.clip(np.where(out["y"] == 1, rng.normal(.7, .15, n), rng.normal(.3, .15, n)), 0, 1)
        out[f"{arm}.native"] = (s >= .5).astype(np.int8)
        out[f"{arm}.conf.reliability"] = np.abs(s - .5)
        out[f"{arm}.conf.margin"] = np.abs(s - .5)
        out[f"{arm}.standalone.full"] = (s >= .5).astype(np.int8)
        out[f"{arm}.standalone.confidence"] = np.abs(s - .5)
    return out


@pytest.fixture
def repo(tmp_path, monkeypatch, spec):
    bank = tmp_path / "bank"
    for rel in set(W.METHODOLOGY_INPUTS) | set(W.IMPLEMENTATION_INPUTS) | {W.HYPOTHESES}:
        (bank / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(K.BANK / rel, bank / rel)
    reg = R.Registry(bank / "reg", bank=bank, git=lambda _: dict(head="b" * 40))
    calls = dict(inputs=0, bind=0, screens=0)
    inp, st = _inputs()

    def amendment(self):
        self.spec, self._summary = spec, dict(amendment=dict(canonical_sha256="x" * 64), effective_sha256="y" * 64)
        self._decisions = {"all": True}
        return {}

    def fitting_inputs():
        calls["inputs"] += 1
        return inp

    def ref_streams(i, arm):
        return dict(streams={k: dict(d=st[k]["d"], conf=dict(reliability=st[k]["c"], margin=st[k]["c"] * 2))
                             for k in C.FOLDS}, checks=[], aligned=True, reason=None, binding={})

    def std_streams(i, arm):
        return dict(streams={k: dict(d=st[k]["d"], conf=dict(own=st[k]["c"])) for k in C.FOLDS}, checks=[],
                    aligned=True, reason=None, binding={}, cell=C.STANDALONE[arm], cut_scale="raw")

    def bind(run_id, **kw):
        calls["bind"] += 1
        return dict(arrays=_seal_arrays(), content_sha256="s" * 64, contract_sha256="t" * 64)

    def run_all(registry):
        calls["screens"] += 1
        for p in S.PROTOTYPES:
            if registry.verify().find("screens", p) is None:
                registry.register("screens", p, dict(e3=dict(gate="negative"),
                                                     feature=dict(gate="negative", passing=[])),
                                  arrays={"f0.rows": np.arange(4)})
        return S.dispositions({p: registry.verify().find("screens", p)["body"] for p in S.PROTOTYPES})
    monkeypatch.setattr(W.Workflow, "amendment", amendment)
    monkeypatch.setattr(C, "fitting_inputs", fitting_inputs)
    monkeypatch.setattr(C, "c_ref_streams", ref_streams)
    monkeypatch.setattr(C, "c_std_streams", std_streams)
    monkeypatch.setattr(CV, "bind", bind)
    monkeypatch.setattr(S, "run_all", run_all)
    digest = R.file_sha256_lf(bank / W.HYPOTHESES)
    return dict(reg=reg, bank=bank, calls=calls, digest=digest,
                wf=lambda **kw: W.Workflow(reg, log=lambda m: None, **kw))


def _npz(repo, kind, scope):
    rec = repo["reg"].verify().find(kind, scope)
    return repo["reg"].array_path(rec)


def test_sealing_waits_for_the_reviewed_digest(repo):
    rep = repo["wf"]().run()
    assert rep["stages"]["hypotheses"]["state"] == "waiting" and rep["outcome"] == "waiting"
    assert repo["digest"] in rep["stages"]["hypotheses"]["dependency"] and "release" not in rep["stages"]
    assert repo["reg"].verify().find("hypothesis", "glass.iteration1") is None
    rep = repo["wf"](seal_hypotheses="0" * 64).run()
    assert rep["stages"]["hypotheses"]["state"] == "waiting" and "is not the file's" in \
        rep["stages"]["hypotheses"]["dependency"]
    assert repo["calls"]["bind"] == 0                              # no outer array was read before the seal


def test_runs_every_authorized_stage_then_waits_for_the_correction_code(repo):
    rep = repo["wf"](seal_hypotheses=repo["digest"]).run()
    states = {k: v["state"] for k, v in rep["stages"].items()}
    assert states == dict(amendment="done", methodology="done", implementation="done", locks="done",
                          hypotheses="done", release="done", screens="done", corrections="waiting")
    assert rep["outcome"] == "waiting" and rep["report_complete"] is True
    assert "timing.iteration_1" in rep["stages"]["corrections"]["dependency"]
    kinds = [r["kind"] for r in rep["registry"]]
    assert kinds == ["methodology", "comparator_implementation", "comparator_locks", "comparator_locks",
                     "hypothesis", "hypothesis", "comparator_release", "screens", "screens", "screens"]
    chain = repo["reg"].verify()
    hyp = chain.find("hypothesis", "glass.iteration1")["body"]
    assert hyp["exposure"]["comparators_outer"].startswith("not released") and hyp["iteration"] == 1
    rel = chain.find("comparator_release")
    assert rel["seq"] > chain.find("hypothesis", "opaque.iteration1")["seq"] and rel["arrays"]
    assert set(rel["body"]["statuses"]["glass"]) == set(C.COMPARATORS)
    locks = chain.find("comparator_locks", "glass")["body"]
    assert locks["outer_access"]["outer_labels_used"] == 0 and "outer_rows_read" not in json.dumps(locks)


def test_resumes_without_repeating_or_replacing_anything(repo):
    repo["wf"]().run(through="locks")
    first = [r["content_sha256"] for r in repo["reg"].verify().records]
    rep = repo["wf"](seal_hypotheses=repo["digest"]).run()
    after = [r["content_sha256"] for r in repo["reg"].verify().records]
    assert after[:len(first)] == first and rep["stages"]["locks"]["result"]["glass"]["status"] == "verified"
    repo["wf"](seal_hypotheses=repo["digest"]).run()
    assert repo["calls"]["bind"] == 1 and len(repo["reg"].verify().records) == len(after)


def test_an_interrupted_lock_stage_completes_the_missing_arm_only(repo, monkeypatch):
    real = C.lock_arm

    def crash_on_opaque(inp, sp, arm):
        if arm == "opaque":
            raise KeyboardInterrupt
        return real(inp, sp, arm)
    monkeypatch.setattr(C, "lock_arm", crash_on_opaque)
    with pytest.raises(KeyboardInterrupt):
        repo["wf"]().run()
    assert repo["reg"].verify().find("comparator_locks", "glass") is not None
    monkeypatch.setattr(C, "lock_arm", real)
    rep = repo["wf"]().run()
    assert rep["stages"]["locks"]["result"]["glass"]["status"] == "verified"
    assert rep["stages"]["locks"]["result"]["opaque"]["status"] == "registered"


def test_an_interrupted_array_write_is_reused_only_when_identical(repo):
    repo["wf"]().run(through="locks")
    rec = repo["reg"].verify().find("comparator_locks", "glass")
    arrays = repo["reg"].load_arrays(rec)
    again = repo["reg"]._write_arrays("comparator_locks", "glass", arrays)      # the same content: reused
    assert again["sha256"] == rec["arrays"]["sha256"]
    bad = dict(arrays)
    k = sorted(bad)[0]
    bad[k] = bad[k][::-1].copy()
    path = repo["reg"].root / R.ARRAY_FOLDER / f"comparator_locks__glass_{R.records.content_digest(dict(arrays=R.array_meta(bad)))[:16]}.npz"
    path.write_bytes(b"partial")
    with pytest.raises(R.RegistryError, match="other content"):
        repo["reg"]._write_arrays("comparator_locks", "glass", bad)


@pytest.mark.parametrize("damage", ["delete", "corrupt"])
def test_missing_or_corrupted_lock_arrays_stop_dependent_execution(repo, damage):
    repo["wf"]().run(through="locks")
    path = _npz(repo, "comparator_locks", "opaque")
    saved = path.read_bytes()
    if damage == "delete":
        path.unlink()
    else:
        path.write_bytes(saved[:-40] + bytes(40))
    assert repo["reg"].verify().records                             # metadata still inspectable without arrays
    assert W.status(repo["reg"])["records"] == 4
    rep = repo["wf"](seal_hypotheses=repo["digest"]).run()
    assert rep["stages"]["locks"]["state"] == "failed" and "restore its arrays" in rep["stages"]["locks"]["error"]
    assert "hypotheses" not in rep["stages"] and rep["outcome"] == "failed"
    assert repo["reg"].verify().find("hypothesis", "glass.iteration1") is None
    path.write_bytes(saved)
    rep = repo["wf"](seal_hypotheses=repo["digest"]).run()
    assert rep["stages"]["release"]["state"] == "done"


def test_the_release_refuses_missing_lock_arrays_even_when_called_directly(repo, spec):
    repo["wf"](seal_hypotheses=repo["digest"]).run(through="hypotheses")
    _npz(repo, "comparator_locks", "glass").unlink()
    with pytest.raises(K.ContractError, match="local arrays missing"):
        C.release(repo["reg"], spec)
    assert repo["calls"]["bind"] == 0 and repo["reg"].verify().find("comparator_release") is None


def test_missing_release_arrays_stop_the_later_stages(repo):
    repo["wf"](seal_hypotheses=repo["digest"]).run()
    _npz(repo, "comparator_release", None).unlink()
    rep = repo["wf"](seal_hypotheses=repo["digest"]).run()
    assert rep["stages"]["release"]["state"] == "failed" and "screens" not in rep["stages"]


def test_a_failed_stage_stops_the_run_and_nothing_after_it_runs(repo, monkeypatch):
    monkeypatch.setattr(C, "release", lambda registry, sp: K.require(False, "seal missing"))
    rep = repo["wf"](seal_hypotheses=repo["digest"]).run()
    assert rep["stages"]["release"]["state"] == "failed" and "screens" not in rep["stages"]
    assert rep["stopped_at"] == "release" and rep["outcome"] == "failed"


def test_a_tampered_sealed_input_stops_every_dependent_stage(repo):
    repo["wf"](seal_hypotheses=repo["digest"]).run(through="hypotheses")
    p = repo["bank"] / W.HYPOTHESES
    p.write_text(p.read_text(encoding="utf-8").replace("G-1", "G-2"), encoding="utf-8")
    rep = repo["wf"]().run()
    assert rep["stages"]["methodology"]["state"] == "failed" and "unauthorised" in rep["stages"]["methodology"]["error"]


# =========================================================================== replay integrity
def _replay_env(repo, monkeypatch, spec):
    repo["wf"](seal_hypotheses=repo["digest"]).run()
    bodies = {p: (repo["reg"].verify().find("screens", p)["body"], {"f0.rows": np.arange(4)}) for p in S.PROTOTYPES}
    monkeypatch.setattr(S, "bodies", lambda done: {p: bodies[p] for p in done})
    return bodies


def test_replay_reproduces_every_sealed_record_with_its_arrays(repo, monkeypatch, spec):
    _replay_env(repo, monkeypatch, spec)
    res = W.replay_results(repo["reg"], spec, detail=True)
    assert set(res) == {"comparator_locks:glass", "comparator_locks:opaque", "comparator_release",
                        "screens:GLASS-A0", "screens:OPAQUE-B0", "screens:OPAQUE-A0"}
    assert all(v["ok"] and v["arrays"]["ok"] for v in res.values())


def test_replay_catches_reordered_rows_with_unchanged_summaries(repo, monkeypatch, spec):
    bodies = _replay_env(repo, monkeypatch, spec)
    real_lock, real_release = C.lock_arm, C.release_body

    def reversed_lock(inp, sp, arm):
        body, arrays = real_lock(inp, sp, arm)
        if arm == "glass":
            arrays = dict(arrays, **{"C_ref.f0.rows": arrays["C_ref.f0.rows"][::-1].copy()})
        return body, arrays

    def swapped_release(sp, locks, arrays):
        arms, keep = real_release(sp, locks, arrays)
        a = keep["glass.C_ref.action"].copy()
        y, f0 = np.asarray(arrays["y"]), np.asarray(arrays["fold"]) == 0
        for v in (0, 1):                           # two rows of one fold and one label with different actions
            i = np.flatnonzero(f0 & (y == v) & (a == 1))
            j = np.flatnonzero(f0 & (y == v) & (a == 0))
            if len(i) and len(j):
                a[i[0]], a[j[0]] = a[j[0]], a[i[0]]   # every per-fold and pooled count is unchanged
                break
        assert not np.array_equal(a, keep["glass.C_ref.action"])
        assert C.action_point(y, a) == C.action_point(y, keep["glass.C_ref.action"])
        return arms, dict(keep, **{"glass.C_ref.action": a})
    monkeypatch.setattr(C, "lock_arm", reversed_lock)
    monkeypatch.setattr(C, "release_body", swapped_release)
    bodies["OPAQUE-A0"] = (bodies["OPAQUE-A0"][0], {"f0.rows": np.arange(4)[::-1].copy()})
    res = W.replay_results(repo["reg"], spec, detail=True)
    assert res["comparator_locks:glass"]["body"] is True and res["comparator_locks:glass"]["ok"] is False
    assert res["comparator_locks:glass"]["arrays"]["differing"] == ["C_ref.f0.rows"]
    assert res["comparator_locks:opaque"]["ok"] is True
    assert res["comparator_release"]["arrays"]["differing"] == ["glass.C_ref.action"]
    assert res["screens:OPAQUE-A0"]["body"] is True and res["screens:OPAQUE-A0"]["ok"] is False
    assert res["screens:GLASS-A0"]["ok"] is True


def test_replay_fails_when_sealed_arrays_are_absent(repo, monkeypatch, spec):
    _replay_env(repo, monkeypatch, spec)
    _npz(repo, "screens", "OPAQUE-B0").unlink()
    res = W.replay_results(repo["reg"], spec, detail=True)
    assert res["screens:OPAQUE-B0"]["ok"] is False and "unavailable" in res["screens:OPAQUE-B0"]["arrays"]


def test_a_revision_needs_passing_selfchecks_and_identical_replays(repo, monkeypatch, spec):
    repo["wf"]().run(through="locks")
    f = repo["bank"] / "selective_cascade" / "screens.py"
    f.write_text(f.read_text(encoding="utf-8") + "\n# revised\n", encoding="utf-8")
    rep = repo["wf"]().run()
    assert rep["stages"]["methodology"]["state"] == "failed"            # an unregistered change stops everything
    monkeypatch.setattr(W, "replay_results", lambda registry, sp, detail=False: {"comparator_locks:glass": dict(
        ok=False, body=True, arrays=dict(ok=False, differing=["C_ref.f0.rows"]))})
    with pytest.raises(K.ContractError, match="does not replay"):
        W.revise(repo["reg"], spec, files=["selective_cascade/screens.py"], reason="r", failure="stage 7 KeyError")
    monkeypatch.setattr(W, "replay_results", lambda registry, sp, detail=False: {"comparator_locks:glass": dict(
        ok=True, body=True, arrays=dict(ok=True, differing=[]))})
    rec = W.revise(repo["reg"], spec, files=["selective_cascade/screens.py"], reason="r", failure="stage 7 KeyError")
    assert rec["scope"] == "r1" and rec["body"]["results_replaced"] == 0
    rep = repo["wf"](seal_hypotheses=repo["digest"]).run()
    assert rep["stages"]["screens"]["state"] == "done"
    with pytest.raises(K.ContractError):
        W.revise(repo["reg"], spec, files=["selective_cascade/amendment.py"], reason="r", failure="f")


def test_the_authoritative_registry_refuses_to_start_without_local_inputs(tmp_path, monkeypatch, spec):
    reg = R.Registry(R.default_root(), bank=tmp_path, git=lambda _: dict(head="0" * 40))
    wf = W.Workflow(reg, log=lambda m: None)
    monkeypatch.setattr(A, "summary", lambda *a, **k: pytest.fail("ran past the preflight"))
    with pytest.raises(K.ContractError, match="local inputs missing"):
        wf.amendment()


def test_corrections_run_a_sealed_runner_and_then_wait_for_the_s4_decision(repo, monkeypatch):
    repo["wf"](seal_hypotheses=repo["digest"]).run()
    (repo["bank"] / "selective_cascade" / "fake_runner.py").write_text("X = 1\n")
    mod = types.ModuleType("selective_cascade.fake_runner")

    def run(registry, spec, scope):
        glass = scope.startswith("glass")
        registry.register("iteration_outcome", scope, W.outcome_body(
            scope.split(".")[0], 1, "no_op_S0" if glass else "infeasible_S2", fits=0, seconds=1,
            detail=dict(positive_cuts_changed=False) if glass else dict(folds_infeasible=[1], exposure="outer labels"),
            disposition="no-op" if glass else "infeasible"))
    mod.run = run
    monkeypatch.setitem(sys.modules, "selective_cascade.fake_runner", mod)
    for arm in C.ARMS:
        repo["reg"].register("correction_implementation", f"{arm}.iteration1",
                             dict(runner="selective_cascade.fake_runner:run", modifies=[]),
                             inputs=["selective_cascade/fake_runner.py"])
    rep = repo["wf"](seal_hypotheses=repo["digest"]).run()
    assert rep["stages"]["corrections"]["state"] == "done"
    assert rep["stages"]["dispositions"]["result"] == dict(glass="no-op", opaque="infeasible")
    assert rep["stages"]["second_iteration"]["state"] == "waiting" and "stopping.S4" in \
        rep["stages"]["second_iteration"]["dependency"]


def test_package_copies_the_verified_registry_outside_the_repository(repo, tmp_path):
    repo["wf"](seal_hypotheses=repo["digest"]).run(through="hypotheses")
    out = W.package(tmp_path / "evidence", repo["reg"])
    sums = (tmp_path / "evidence").glob("step4a_registry_*/SHA256SUMS.txt")
    assert out["records"] == 6 and next(sums).read_text().count("\n") == out["files"]
    assert W.package(tmp_path / "e2", R.Registry(tmp_path / "none", bank=tmp_path))["records"] == 0


def test_the_second_iteration_follows_stopping_s4(repo, monkeypatch, spec):
    repo["wf"](seal_hypotheses=repo["digest"]).run()
    (repo["bank"] / "selective_cascade" / "fake_runner.py").write_bytes(b"X = 1\n")
    mod = types.ModuleType("selective_cascade.fake_runner")

    def run(registry, spec, scope):
        glass = scope.startswith("glass")
        cond = {k: (glass or k != "stability") for k in A.QUALIFICATION_KEYS}
        level = "qualified" if glass else "failed: stability"
        ev = dict(conditions=cond, qualification=A.qualification(cond, spec),
                  dispositions=dict(statistical_qualification=level))
        registry.register("iteration_outcome", scope, W.outcome_body(
            scope.split(".")[0], 1, "scored", fits=5, seconds=10, detail=dict(evaluation=ev, exposure="outer labels"),
            disposition=level))
    mod.run = run
    monkeypatch.setitem(sys.modules, "selective_cascade.fake_runner", mod)
    for arm in C.ARMS:
        repo["reg"].register("correction_implementation", f"{arm}.iteration1",
                             dict(runner="selective_cascade.fake_runner:run", modifies=[]),
                             inputs=["selective_cascade/fake_runner.py"])
    rep = repo["wf"](seal_hypotheses=repo["digest"]).run()
    assert rep["stages"]["second_iteration"]["state"] == "waiting" and "opaque" in \
        rep["stages"]["second_iteration"]["dependency"] and "glass" not in rep["stages"]["second_iteration"]["dependency"]
    assert repo["reg"].verify().find("second_iteration", "glass")["body"]["decision"].startswith("not opened: qualified")
    rep = repo["wf"](seal_hypotheses=repo["digest"], close_second=["opaque"]).run()
    assert rep["outcome"] == "complete" and rep["stages"]["second_iteration"]["result"]["opaque"].startswith(
        "not opened: no newly observed")
    with pytest.raises(K.ContractError):
        W.Workflow(repo["reg"], close_second=["both"])


def test_a_recorded_qualification_is_re_derived_from_its_conditions(spec):
    """Audit: an outcome record's own flag never establishes qualification (amendment.qualification decides)."""
    cond = {k: True for k in A.QUALIFICATION_KEYS}
    ev = dict(conditions=cond, qualification=A.qualification(cond, spec),
              dispositions=dict(statistical_qualification="qualified"))
    ok = W.outcome_body("glass", 1, "scored", fits=1, seconds=1, detail=dict(evaluation=ev, exposure="outer labels"),
                        disposition="qualified")
    assert W.recorded_qualification(ok, spec) is True
    forged = dict(ok, detail=dict(evaluation=dict(ev, conditions=dict(cond, stability=False))))
    with pytest.raises(K.ContractError, match="does not follow from its conditions"):
        W.recorded_qualification(forged, spec)
    bare = dict(ok, detail=dict(evaluation=dict(qualification=dict(qualified=True))))
    with pytest.raises(K.ContractError, match="no conditions"):
        W.recorded_qualification(bare, spec)
    unrelated = dict(ok, detail=dict(evaluation=dict(conditions={"unrelated": True}, qualification={})))
    with pytest.raises(K.ContractError, match="unregistered qualification evidence"):
        W.recorded_qualification(unrelated, spec)
    with pytest.raises(K.ContractError, match="disposition is not the evaluation's"):
        W.recorded_qualification(dict(ok, disposition="failed: stability"), spec)
    s0 = W.outcome_body("glass", 1, "no_op_S0", fits=0, seconds=0, detail=dict(positive_cuts_changed=False))
    assert W.recorded_qualification(s0, spec) is False


def test_implement_seals_a_runner_only_after_its_hypothesis(repo, monkeypatch, spec):
    (repo["bank"] / "selective_cascade" / "fake_runner.py").write_bytes(b"X = 1\n")
    mod = types.ModuleType("selective_cascade.fake_runner")

    def run(registry, spec, scope):
        registry.register("iteration_outcome", scope, W.outcome_body(
            scope.split(".")[0], 1, "no_op_S0", fits=0, seconds=1, detail=dict(positive_cuts_changed=False),
            disposition="no-op"))
    mod.run, mod.NOT_CALLABLE = run, 1
    monkeypatch.setitem(sys.modules, "selective_cascade.fake_runner", mod)
    kw = dict(runner="selective_cascade.fake_runner:run", files=["selective_cascade/fake_runner.py"], reason="G-1")
    repo["wf"]().run()                                                         # waits at stage 5: nothing sealed
    with pytest.raises(K.ContractError, match="hypothesis record is not sealed"):
        W.implement(repo["reg"], arm="glass", **kw)
    repo["wf"](seal_hypotheses=repo["digest"]).run()
    with pytest.raises(K.ContractError, match="must be among the sealed files"):
        W.implement(repo["reg"], arm="glass", **dict(kw, files=["selective_cascade/__init__.py"]))
    with pytest.raises(K.ContractError, match="not callable"):
        W.implement(repo["reg"], arm="glass", **dict(kw, runner="selective_cascade.fake_runner:NOT_CALLABLE"))
    with pytest.raises(K.ContractError, match="names its reason"):
        W.implement(repo["reg"], arm="glass", **dict(kw, reason=" "))
    rec = W.implement(repo["reg"], arm="glass", **kw)
    assert rec["kind"] == "correction_implementation" and rec["body"]["hypothesis"]["seq"] < rec["seq"]
    assert "selective_cascade/fake_runner.py" in rec["inputs"]
    with pytest.raises(K.ContractError, match="already registered"):
        W.implement(repo["reg"], arm="glass", **kw)
    rep = repo["wf"](seal_hypotheses=repo["digest"]).run()
    assert rep["stages"]["corrections"]["state"] == "waiting" and "opaque" in rep["stages"]["corrections"]["dependency"]
    assert repo["reg"].verify().find("iteration_outcome", "glass.iteration1")["body"]["outcome"] == "no_op_S0"
