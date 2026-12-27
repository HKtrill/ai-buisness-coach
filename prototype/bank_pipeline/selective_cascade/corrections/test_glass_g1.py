"""PR 48 Commit 4, Step 4A: G-1 (``selective_cascade.corrections.glass_g1``). The synthetic worlds and fixtures are
GLASS-A0's (``selective_cascade.test_glass_a0``)."""
import copy
from contextlib import contextmanager
from fractions import Fraction
from math import ceil

import numpy as np
import pandas as pd
import pytest

from selective_cascade import a0 as R
from selective_cascade import comparators as C
from selective_cascade import contract as K
from selective_cascade import curves as CV
from selective_cascade import glass_a0 as A
from selective_cascade import step4a as W
from selective_cascade import test_glass_a0 as TG
from selective_cascade.corrections import glass_g1 as G
from selective_cascade.corrections import runs
from selective_cascade.test_glass_a0 import fitted  # noqa: F401  (the module-scoped real CBC fit)

FLOORS = TG.FLOORS
SPEC = __import__("selective_cascade.amendment", fromlist=["read"]).read()[2]   # before any ROOT patch
REGISTERED = ceil(Fraction("0.33") * 1000)


def _same_filter(a, b) -> bool:
    return R.digest(A.filter_record(a)) == R.digest(A.filter_record(b)) and np.array_equal(a["honest"], b["honest"])


# --------------------------------------------------------------------------- the filter
@pytest.mark.parametrize("seed", range(4))
def test_at_the_registered_first_level_the_filter_is_glass_a0s_exactly(seed):
    p, y, block = TG._scores(seed=seed)
    for floors in (FLOORS, dict(FLOORS, precision=.25, npv=.95)):
        start = ceil(Fraction(str(floors["precision"])) * 1000)
        assert _same_filter(A.fit_filter(p, y, block, floors), G.fit_filter(p, y, block, floors, positive_start=start))
        for side, q in (("positive", Fraction(str(floors["precision"]))), ("negative", Fraction(str(floors["npv"])))):
            assert A.select_level(p, y, block, q, side) == G.select_level(p, y, block, q, side,
                                                                          G.level_start(q, side, start))


def _stepped(seed=1, n=4000):
    """Scores whose honest precision stays above 0.33 below the 0.33-level prefix: a lower level issues more."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < .2).astype(int)
    p = np.round(np.clip(.15 + .35 * y + rng.normal(0, .12, n), 0, 1), 2)
    return p, y, np.repeat([1, 2, 3, 4], n // 4)


def test_g1_extends_only_the_positive_grid_and_keeps_the_floor_exact():
    p, y, block = _stepped()
    a, g = A.fit_filter(p, y, block, FLOORS), G.fit_filter(p, y, block, FLOORS)
    assert R.digest(A.filter_record(a)["negative"]) == R.digest(A.filter_record(g)["negative"])
    pa, pg = a["positive"], g["positive"]
    assert pa["level"] >= REGISTERED and pg["level"] < REGISTERED          # the extension is used here
    assert pg["selection"]["issued"] >= pa["selection"]["issued"]
    good, issued = pg["selection"]["good"], pg["selection"]["issued"]
    assert issued > 0 and good * 100 >= 33 * issued                         # precision 0.33 exactly, never less
    up = g["honest"] == A.F_POS
    assert g["honest_metrics"]["issued_positive"] == int(up.sum()) >= a["honest_metrics"]["issued_positive"]


def test_the_grid_start_is_bounded_by_the_floor():
    q = Fraction("0.33")
    assert G.level_start(q, "positive") == 1 and G.level_start(q, "negative") == REGISTERED
    for bad in (0, REGISTERED + 1):
        with pytest.raises(A.A0Error, match="must start between"):
            G.level_start(q, "positive", bad)


def test_the_fold_preparation_is_glass_a0s_at_the_registered_start():
    X, y, T, blocks, tab, pool = TG._world(60, .45, 3)
    F = pool.X_fit.index[3:]
    a = A.prepare(0, pool, tab.loc[F], y.loc[F].to_numpy(), FLOORS)
    g = G.prepare_fold(0, pool, tab.loc[F], y.loc[F].to_numpy(), FLOORS, positive_start=REGISTERED)
    assert R.digest(R.prep_summary(a)) == R.digest(R.prep_summary(g))
    assert a["X_rem"].equals(g["X_rem"]) and np.array_equal(a["remainder"], g["remainder"])
    e = G.prepare_fold(0, pool, tab.loc[F], y.loc[F].to_numpy(), FLOORS)
    assert np.array_equal(e["filter"]["honest"] == A.F_OPEN, e["remainder"] & (e["filter"]["honest"] != A.F_CONFLICT))
    with pytest.raises(A.A0Error, match="other four blocks"):
        G.prepare_fold(1, pool, tab.loc[F], y.loc[F].to_numpy(), FLOORS)


# --------------------------------------------------------------------------- S0
def _s0_world(stepped: bool):
    data = dict(tables={}, y={})
    for k in range(5):
        p, y, block = _stepped(seed=k) if stepped else TG._scores(seed=k)
        blocks = np.array([b for b in range(5) if b != k])[block - 1]
        data["tables"][k] = dict(fit=pd.DataFrame({A.EBM_P: p, A.BLOCK: blocks}))
        data["y"][k] = y
    return data


def _commit2(data, floors=FLOORS):
    folds = {}
    for k in range(5):
        t, y = data["tables"][k]["fit"], data["y"][k]
        f = A.fit_filter(t[A.EBM_P].to_numpy(), y, t[A.BLOCK].to_numpy(), floors)
        folds[str(k)] = dict(prepare=dict(filter=R.jsonable(A.filter_record(f))))
    return dict(folds=folds, content_sha256="c2fixture")


def test_s0_reproduces_glass_a0_and_detects_moved_positive_cuts():
    data = _s0_world(stepped=True)
    s0 = G.zero_fit_check(data, FLOORS, _commit2(data))
    assert s0["positive_cuts_changed"] and s0["estimator_fits"] == 0 and s0["commit2"]["reproduced"]
    assert all(f["cuts_changed"] for f in s0["folds"].values())
    tampered = _commit2(data)
    tampered["folds"]["2"]["prepare"]["filter"]["cut_positive"] = .99
    with pytest.raises(K.ContractError, match="not reproduced from the Commit 2"):
        G.zero_fit_check(data, FLOORS, tampered)


def test_s0_is_a_no_op_when_no_positive_cut_moves():
    """Separable scores with a 2% base rate: below 330 the extended grid only reaches levels whose leave-one-block-out
    decisions miss 0.33, so every admissible level cuts at the positives (levels may move, cuts do not)."""
    data = dict(tables={}, y={})
    rng = np.random.default_rng(0)
    for k in range(5):
        y = (rng.random(800) < .02).astype(int)
        blocks = np.array([b for b in range(5) if b != k])[np.repeat(np.arange(4), 200)]
        data["tables"][k] = dict(fit=pd.DataFrame({A.EBM_P: y.astype(float), A.BLOCK: blocks}))
        data["y"][k] = y
    s0 = G.zero_fit_check(data, FLOORS, _commit2(data))
    assert not s0["positive_cuts_changed"] and all(not f["cuts_changed"] for f in s0["folds"].values())


def test_a_low_level_can_issue_a_whole_block_as_registered():
    """A property of the sealed procedure, kept as sealed: with a 20% base rate and two score values, a level near
    0.2 is admissible when some blocks' leave-one-block-out cuts stay at the positives (pooled precision >= 0.33),
    and the cut that decides a block on the other blocks then issues all of it (hypothesis adverse effect: levels
    below the plateau boundaries may not transfer across blocks). The fold lock judges the integrated system."""
    rng = np.random.default_rng(0)
    y = (rng.random(800) < .2).astype(int)
    block = np.array([1, 2, 3, 4])[np.repeat(np.arange(4), 200)]
    g = G.fit_filter(y.astype(float), y, block, FLOORS)
    cuts = [b["cut"] for b in g["positive"]["blocks"].values()]
    assert 0.0 in cuts and A.fit_filter(y.astype(float), y, block, FLOORS)["positive"]["blocks"][1]["cut"] == 1.0


# --------------------------------------------------------------------------- gate rejections (real CBC)
def test_the_gate_recorder_reports_without_changing_the_fit(fitted):  # noqa: F811
    prep, cfg = fitted["prep"], fitted["cfg"]
    from corrected_cascade import stage2
    s = stage2.settings()
    with G.GateRecorder(0) as rec:
        glass = A.fit_arbiter(prep["X_rem"], prep["y_rem"], prep["provider"], cfg, dict(s.rf_params, n_estimators=10))
    for p in ("pass1", "pass2"):                                 # the same selection as the unrecorded fixture fit
        assert [r.record() for r in A.rules_of(getattr(glass, f"{p}_rules"), prep["X_rem"], prep["y_rem"])] == \
            [r.record() for r in A.rules_of(getattr(fitted["glass"], f"{p}_rules"), prep["X_rem"], prep["y_rem"])]
    assert np.array_equal(glass.predict(prep["X_rem"])[2], fitted["glass"].predict(prep["X_rem"])[2])
    from glass_pipeline.glass_router.ilp_rule_selector.quality_gate_filter import QualityGateFilter as Q
    assert Q.apply_quality_gates_pass1 is rec.orig[0] and Q.apply_quality_gates_pass2 is rec.orig[1]   # restored
    summary, arrays = rec.report()
    assert summary["consistent"] and summary["problems"] == [] and summary["calls"]
    assert sum(c["candidates"] for c in summary["calls"] if c["pass"] == "pass1") == \
        summary["pass1"]["totals"]["candidates"] == len(arrays["gates.pass1.reason"])
    for c in summary["calls"]:
        assert c["valid"] + c["rejected"] == c["candidates"]
    ok = arrays["gates.pass1.eligible"].astype(bool)
    assert (arrays["gates.pass1.reason"][ok] == "").all() and (arrays["gates.pass1.reason"][~ok] != "").all()
    for g in G.PASS1_GATES:                                      # every reason names a failed gate
        hit = arrays["gates.pass1.reason"] == g
        assert (arrays[f"gates.pass1.gate.{g}"][hit] == 0).all()


def test_a_recording_failure_is_reported_never_raised():
    rec = G.GateRecorder(3)
    rec._record(None, "pass2", [object()], None, ([], []))                 # nothing a gate could read
    assert not rec.consistent and "recording failed" in rec.problems[0]


# --------------------------------------------------------------------------- the run, end to end (one CBC fit)
def _world(tmp_path, monkeypatch, budget=None):
    data, reg, curves_run, root = TG._runner_world(tmp_path, monkeypatch, budget)
    seal = CV.bind(curves_run, arrays=False)
    monkeypatch.setattr(C, "SEAL_RUN", curves_run)
    monkeypatch.setattr(C, "SEAL_CONTENT", seal["content_sha256"])
    s = R.settings(reg, data["contract"])
    reg = dict(reg, filter=dict(positive_grid=[1, 1000]))
    commit2 = dict(folds={str(k): dict(status="infeasible") for k in range(5)}, content_sha256="c2fixture")
    return data, reg, s, commit2


def _plan(reg):
    return dict(registration=runs.registration_pin("glass"), fit_graph=R.fit_graph(reg), budget=dict(reg["budget"]),
                fixture="G-1 runner world")


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """One G-1 run of the synthetic world (one bounded CBC fit), executed, then resumed; shared by the tests below."""
    mp = pytest.MonkeyPatch()
    data, reg, s, commit2 = _world(tmp_path_factory.mktemp("g1"), mp)
    seen = []

    def evaluation(registry, spec, chain, data_, lr, orec, oarr):
        seen.append((lr["content_sha256"], orec["content_sha256"]))
        assert np.array_equal(oarr["rows"], CV.bind(C.SEAL_RUN, only=("rows",))["arrays"]["rows"])
        return dict(status=lr["status"], fixture=True, folds_infeasible=[], descriptive={})
    with pytest.MonkeyPatch.context() as m:
        m.setattr(G, "evaluate_candidate", evaluation)
        with runs.opened("glass", _plan(reg), G.Store, seeds=G.SEEDS, code_files=()) as st:
            res = G.execute(st, data, s, None, None, None, commit2)
        with runs.opened("glass", _plan(reg), G.Store, seeds=G.SEEDS, code_files=()) as again:
            res2 = G.execute(again, data, s, None, None, None, commit2)          # nothing refitted or rewritten
    yield dict(data=data, reg=reg, s=s, commit2=commit2, st=st, again=again, res=res, res2=res2, seen=seen)
    mp.undo()


def test_the_run_fits_locks_seals_outer_actions_and_resumes_without_refits(ran):
    st, res = ran["st"], ran["res"]
    assert st.root == runs.root() and runs.publication("glass")["run_id"] == st.run_id
    locks = st.read(G.LOCKS)
    assert res["outcome"] in ("scored", "infeasible_S2") and res["locks"]["content_sha256"] == locks["content_sha256"]
    assert locks["registration"] == runs.registration_pin("glass") and locks["status"] in ("locked", "infeasible")
    assert res["charged"]["fits"] == locks["ledger"]["two_pass_fits"] >= 1
    g0 = locks["folds"]["0"]["gate_rejections"]
    assert g0["consistent"] and g0["pass1"]["totals"]["candidates"] > 0           # recorded in the base fit
    receipt = st.receipt("fit_f0")
    assert receipt["record"]["gate_rejections"]["pass1"]["totals"] == g0["pass1"]["totals"]
    assert "gates.pass1.reason" in st.load_arrays("fit_f0", receipt["contract_sha256"])
    if res["outcome"] == "scored":
        assert "action.locked" in res["outer_arrays"]
    assert len(ran["seen"]) == 1 and st.read(G.EVALUATION) is not None
    assert ran["again"].run_id == st.run_id and ran["again"].attempts("fit_f0") == [1]
    assert ran["res2"]["evaluation"] == res["evaluation"]


def test_a_ceiling_stops_the_configuration_unscored(tmp_path, monkeypatch):
    data, reg, s, commit2 = _world(tmp_path, monkeypatch, dict(TG.BUDGET, seconds=1000))   # admission refuses
    monkeypatch.setattr(G, "evaluate_candidate", lambda *a: pytest.fail("never scored"))
    with runs.opened("glass", _plan(reg), G.Store, seeds=G.SEEDS, code_files=()) as st:
        res = G.execute(st, data, s, None, None, None, commit2)
    assert res["outcome"] == "ceiling_S1" and "seconds ceiling" in res["detail"]["ceiling"]["stop"]
    assert st.receipt(G.OUTER) is None and st.attempts("fit_f0") == []


def test_every_fold_equal_to_its_commit2_lock_is_s3(ran, monkeypatch):
    st = ran["again"]
    lr = st.read(G.LOCKS)
    if lr["status"] != "locked":
        pytest.skip("the synthetic world did not lock every fold")
    monkeypatch.setattr(G, "evaluate_candidate", lambda *a: pytest.fail("no outer scoring"))
    res = G.execute(st, ran["data"], ran["s"], None, None, None, dict(folds=lr["folds"], content_sha256="c2"))
    assert res["outcome"] == "no_op_S3" and res["detail"]["locks_equal_existing"]
    other = {k: dict(f, candidate="filter" if f["candidate"] != "filter" else "filter+pass1")
             for k, f in lr["folds"].items()}
    assert not G.same_lock(lr["folds"]["0"], other["0"])


# --------------------------------------------------------------------------- the evaluation and the outcome
def _outer_inputs(curves_run, status="near_feasible"):
    arr = CV.bind(curves_run)["arrays"]
    native = np.asarray(arr["glass.native"]).astype(int)
    ref = np.where(np.asarray(arr["glass.conf.reliability"]) >= .3, native, -1).astype(int)
    return dict(y=np.asarray(arr["y"]).astype(int), fold=np.asarray(arr["fold"]).astype(int),
                rows=np.asarray(arr["rows"], np.int64), release="release-fixture",
                comparators=dict(glass=dict(C_ref=dict(status=status, actions=ref),
                                            C_std=dict(status="unavailable", actions=None)),
                                 opaque=dict(C_ref=dict(status="unavailable", actions=None),
                                             C_std=dict(status="unavailable", actions=None))))


class _Chain:
    def all(self, kind):
        return []


def test_the_evaluation_is_the_registered_one_and_its_outcome_passes_stage_8(ran, monkeypatch):
    from selective_cascade import evaluation as E
    st, data, s = ran["again"], ran["data"], ran["s"]
    monkeypatch.setattr(E, "outer_inputs", lambda registry: _outer_inputs(C.SEAL_RUN))
    monkeypatch.setattr(G, "runs_reference", lambda arm: None)
    spec = SPEC
    lr = st.read(G.LOCKS)
    orec, oarr = G.outer_node(st, data, s, lr)                                  # the sealed node, reused
    ev = R.jsonable(G.evaluate_candidate(object(), spec, _Chain(), data, lr, orec, oarr))
    assert ev["binding"] == dict(locks=lr["content_sha256"], outer=orec["content_sha256"],
                                 release="release-fixture", curves=CV.bind(C.SEAL_RUN, arrays=False)["content_sha256"])
    if lr["status"] != "locked":
        assert ev["status"] == "infeasible" and ev["folds_infeasible"] and "R1_R2" in ev["descriptive"]
        return
    assert ev["K"] == 2 and ev["m"] == 4
    assert ev["assessment"]["claim"]["exact"] == []                 # C_ref near-feasible, C_std unavailable
    if ev["status"]["status"] == "exact":
        assert ev["dispositions"]["statistical_qualification"] == \
            "inconclusive: no exact comparator (primary claim not assessable)"
    panel = ev["descriptive"]
    assert {"R1_R2", "contrasts", "changed_vs_C_ref", "nadeau_bengio", "fitting_to_outer", "gate_rejections",
            "not_computed"} <= set(panel)
    assert panel["contrasts"]["comparators"]["C_std"]["contrast"] is None
    rec = []

    class _Reg:
        def register(self, kind, scope, body, arrays=None):
            rec.append((kind, scope, body, arrays))
            return dict(body=body)
    runs.record_outcome(_Reg(), "glass", "scored", fits=1, seconds=1.0, arrays={k: np.asarray(v) for k, v in oarr.items()},
                        detail=dict(evaluation=ev, exposure="outer results (fixture)"),
                        disposition=ev["dispositions"]["statistical_qualification"])
    body = rec[0][2]
    assert W.recorded_qualification(body, spec) is False            # re-derived from the recorded conditions
    assert "trace.action" in rec[0][3] and np.array_equal(rec[0][3]["rows"], oarr["rows"])


def test_an_infeasible_fold_gives_a_descriptive_frontier_only(ran, monkeypatch):
    """stopping.S2 through the real evaluation path: with a fold that has no feasible lock the candidate is never
    scored; the traced system is evaluated descriptively and its outcome records no claim."""
    from selective_cascade import evaluation as E
    st, data, s = ran["again"], ran["data"], ran["s"]
    monkeypatch.setattr(E, "outer_inputs", lambda registry: _outer_inputs(C.SEAL_RUN))
    monkeypatch.setattr(G, "runs_reference", lambda arm: None)
    monkeypatch.setattr(E, "evaluate", lambda *a, **k: pytest.fail("an infeasible candidate is never scored"))
    lr = st.read(G.LOCKS)
    orec, oarr = G.outer_node(st, data, s, lr)
    s2 = copy.deepcopy(lr)
    s2["status"], s2["folds"]["3"]["status"] = "infeasible", "infeasible"
    ev = R.jsonable(G.evaluate_candidate(object(), SPEC, _Chain(), data, s2, orec, oarr))
    assert ev["status"] == "infeasible" and ev["folds_infeasible"] == [3] and "qualification" not in ev
    panel = ev["descriptive"]
    assert {"pooled", "folds", "candidates", "paths", "R1_R2", "contrasts", "changed_vs_C_ref", "nadeau_bengio",
            "fitting_to_outer", "gate_rejections", "not_computed"} <= set(panel)
    rec = []

    class _Reg:
        def register(self, kind, scope, body, arrays=None):
            rec.append((kind, scope, body, arrays))
            return dict(body=body)
    runs.record_outcome(_Reg(), "glass", "infeasible_S2", fits=5, seconds=1.0,
                        arrays={k: np.asarray(v) for k, v in oarr.items()},
                        detail=dict(folds_infeasible=ev["folds_infeasible"], descriptive=panel,
                                    exposure="outer labels of the common rows (fixture)"),
                        disposition="infeasible (stopping.S2): descriptive frontier only; no claim")
    body = rec[0][2]
    assert body["scored"] == "descriptive" and body["consumes_iteration"] and body["exposure"]
    assert W.recorded_qualification(body, SPEC) is False


@contextmanager
def _no_run(*a, **k):
    yield type("S", (), {"run_id": "c4_20990101_000001"})()


def _stub_run(monkeypatch, s0_changed, outcome=None):
    rec = []

    class _Reg:
        def register(self, kind, scope, body, arrays=None):
            rec.append(dict(kind=kind, scope=scope, body=body, arrays=arrays))
            return dict(body=body)
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setattr(runs, "bound_records", lambda registry, arm, reg: dict(chain=None, binding={}))
    monkeypatch.setattr(R, "registration", lambda: {})
    monkeypatch.setattr(R, "code_check", lambda reg: {})
    monkeypatch.setattr(R, "load", lambda reg: dict(contract={}))
    monkeypatch.setattr(R, "settings", lambda reg, c: dict(floors=FLOORS, sha=runs.registration("glass")["arbiter"]
                                                           ["settings_sha256"]))
    monkeypatch.setattr(G, "commit2_locks", lambda: dict(content_sha256="c2"))
    monkeypatch.setattr(G, "zero_fit_check", lambda data, floors, c2: dict(positive_cuts_changed=s0_changed,
                                                                           folds={"0": dict(cuts_changed=["x"])}))
    monkeypatch.setattr(G, "plan", lambda *a: dict(s0=dict(changed_folds=["0"])))
    monkeypatch.setattr(runs, "opened", _no_run)
    if outcome is not None:
        monkeypatch.setattr(G, "execute", lambda *a: outcome)
    return _Reg(), rec


def test_run_records_s0_as_a_zero_fit_no_op(monkeypatch):
    registry, rec = _stub_run(monkeypatch, False)
    G.run(registry=registry, spec=None, scope="glass.iteration1")
    b = rec[0]["body"]
    assert rec[0]["kind"] == "iteration_outcome" and b["outcome"] == "no_op_S0" and b["charged"]["fits"] == 0
    assert b["detail"]["positive_cuts_changed"] is False and b["consumes_iteration"]
    with pytest.raises(K.ContractError, match="serves glass.iteration1"):
        G.run(registry=registry, spec=None, scope="opaque.iteration1")


@pytest.mark.parametrize("outcome,detail", [("ceiling_S1", dict(ceiling=dict(stop="x", exceeded=None))),
                                            ("computational_failure", dict(error="x", retried=False)),
                                            ("no_op_S3", dict(locks_equal_existing=True))])
def test_run_records_every_unscored_outcome(monkeypatch, outcome, detail):
    res = dict(outcome=outcome, charged=dict(fits=3, seconds=10.0), run=dict(run_id="c4_x"), detail=detail)
    registry, rec = _stub_run(monkeypatch, True, res)
    G.run(registry=registry, spec=None, scope="glass.iteration1")
    b = rec[0]["body"]
    assert b["outcome"] == outcome and b["charged"] == dict(fits=3, seconds=10.0) and rec[0]["arrays"] is None
    assert b["scored"] is False and b["detail"]["s0"]["positive_cuts_changed"]


def test_run_records_the_descriptive_frontier_of_an_infeasible_candidate(monkeypatch):
    arrays = dict(rows=np.arange(4), action=np.zeros(4, np.int8))
    res = dict(outcome="infeasible_S2", charged=dict(fits=6, seconds=20.0),
               run=dict(run_id="c4_x", evaluation="e" * 64),
               evaluation=dict(folds_infeasible=[3], descriptive=dict(fixture=1)), outer_arrays=arrays)
    registry, rec = _stub_run(monkeypatch, True, res)
    G.run(registry=registry, spec=None, scope="glass.iteration1")
    b = rec[0]["body"]
    assert b["outcome"] == "infeasible_S2" and b["scored"] == "descriptive" and b["detail"]["folds_infeasible"] == [3]
    assert b["exposure"]["what"].startswith("outer labels") and set(rec[0]["arrays"]) == {"rows", "action"}
