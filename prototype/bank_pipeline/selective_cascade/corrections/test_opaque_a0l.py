"""PR 48 Commit 4, Step 4A: A0-L (``selective_cascade.corrections.opaque_a0l``). The synthetic worlds and fixtures are
OPAQUE's (``selective_cascade.test_opaque``)."""
import copy
import dataclasses
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest

from selective_cascade import a0 as R
from selective_cascade import comparators as C
from selective_cascade import contract as K
from selective_cascade import curves as CV
from selective_cascade import opaque as O
from selective_cascade import opaque_run as P
from selective_cascade import step4a as W
from selective_cascade import test_opaque as TO
from selective_cascade.corrections import opaque_a0l as L
from selective_cascade.corrections import runs
from selective_cascade.test_opaque import a0_world, base_world  # noqa: F401  (module-scoped synthetic worlds)

SPEC = __import__("selective_cascade.amendment", fromlist=["read"]).read()[2]        # before any ROOT patch
FLOORS = TO.FLOORS
BUDGET = runs.registration("opaque")["budget"]


# --------------------------------------------------------------------------- settings
def test_only_the_leakage_rate_cap_changes(a0_world):  # noqa: F811
    cfg = a0_world[-1]
    new = L.a0l_config(cfg)
    a, b = cfg.to_dict(), new.to_dict()
    diff = {k for k in a if a[k] != b[k]}
    assert diff == {"constraints"}
    ca, cb = dataclasses.asdict(cfg.constraints), dataclasses.asdict(new.constraints)
    assert {k for k in ca if ca[k] != cb[k]} == {"max_subscriber_leakage_rate"}
    assert (ca["max_subscriber_leakage_rate"], cb["max_subscriber_leakage_rate"]) == (.15, 1.0)


def test_the_registered_settings_are_step3a_with_the_cap_non_binding():
    s3 = P.settings_record(K.registration())
    assert s3["sha"] == P.registration()["settings_sha256"]                # Step 3A's settings, authenticated
    s = L.settings(s3)
    assert s["sha"] == runs.registration("opaque")["settings_sha256"] and s["base_sha"] == s3["sha"]
    assert s["record"]["change"] == dict(max_subscriber_leakage_rate=[.15, 1.0])
    assert s["cfg"].constraints.max_subscriber_leakage_absolute == s3["cfg"].constraints.max_subscriber_leakage_absolute


# --------------------------------------------------------------------------- band rejections
def _scores(seed=3, n=3000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < .12).astype(int)
    p = np.round(np.clip(.1 + .5 * y + rng.normal(0, .18, n), 0, 1), 3)
    return p, y


def test_the_band_recording_solver_returns_the_unrecorded_results(a0_world):  # noqa: F811
    from blackbox_pipeline.models.rf_router.thresholds import ThresholdSolver
    p, y = _scores()
    for c in (a0_world[-1].constraints, L.a0l_config(a0_world[-1]).constraints):
        plain, rec = ThresholdSolver(c, verbose=False), L.BandRecordingSolver(c)
        for keep in (True, False):
            a, b = plain.solve_pass1(p, y, keep_sweep=keep), rec.solve_pass1(p, y, keep_sweep=keep)
            assert (a.threshold, a.band_size, a.feasible) == (b.threshold, b.band_size, b.feasible)
            assert (b.sweep is None) == (not keep)
            a2 = plain.solve_pass2(p, y, n_positives_global=int(y.sum()), keep_sweep=keep)
            b2 = rec.solve_pass2(p, y, n_positives_global=int(y.sum()), keep_sweep=keep)
            assert (a2.threshold, a2.band_size, a2.feasible) == (b2.threshold, b2.band_size, b2.feasible)
        assert [s["pass"] for s in rec.sweeps] == ["pass1", "pass2", "pass1", "pass2"]
        assert all(s["sweep"] is not None and len(s["sweep"]) for s in rec.sweeps)
    summary, arrays = L.band_report(rec.sweeps, 2)
    assert summary["pass1"]["totals"]["candidates"] == sum(len(s["sweep"]) for s in rec.sweeps if s["pass"] == "pass1")
    assert not arrays["bands.pass1.gate.leak_rate"].astype(bool).__invert__().any()    # cap 1.0: never binds
    hit = arrays["bands.pass1.reason"] == "npv"
    assert (arrays["bands.pass1.gate.npv"][hit] == 0).all()


def test_fit_a0l_is_fit_a0_at_the_same_configuration(a0_world):  # noqa: F811
    """Identical decisions on the Step 3A procedure's inputs: the band recorder changes nothing."""
    from corrected_cascade import execution as EX
    prep, cfg = TO._a0_prep(a0_world)
    with EX.worker_environment():                          # the production path (bit-reproducible forests)
        a = O.fit_a0(prep["X"], prep["y"], prep["provider"], cfg, prep["split_fp"])
    with EX.worker_environment():
        b = L.fit_a0l(prep["X"], prep["y"], prep["provider"], cfg, prep["split_fp"])
    assert a["outcome"] == b["outcome"] == "fitted" and a["solver"] == b["solver"]
    ra, rb = a["router"], b["router"]
    assert (ra.thresholds_.t1, ra.thresholds_.t2) == (rb.thresholds_.t1, rb.thresholds_.t2)
    assert np.array_equal(ra.oof_pass1_proba_, rb.oof_pass1_proba_)
    assert np.array_equal(np.nan_to_num(ra.oof_pass2_proba_, nan=-1), np.nan_to_num(rb.oof_pass2_proba_, nan=-1))
    assert np.array_equal(O.a0_fitting_decisions(ra)["path"], O.a0_fitting_decisions(rb)["path"])
    roles = [s["role"] for s in b["sweeps"]]
    assert roles[0] == "t1" and roles[-1] == "t2" and any(r.startswith("t1_nested") for r in roles)


def test_a0l_lifts_only_the_rate_cap(a0_world):  # noqa: F811
    from corrected_cascade import execution as EX
    prep, cfg = TO._a0_prep(a0_world)
    with EX.worker_environment():
        base = L.fit_a0l(prep["X"], prep["y"], prep["provider"], cfg, prep["split_fp"])
    with EX.worker_environment():
        lifted = L.fit_a0l(prep["X"], prep["y"], prep["provider"], L.a0l_config(cfg), prep["split_fp"])
    t1 = lambda r: next(e for e in r["solver"] if e["role"] == "t1")                      # noqa: E731
    assert t1(lifted)["band_size"] >= t1(base)["band_size"]                              # never a smaller band
    cands = L.band_candidates(lifted["sweeps"], 0)["pass1"]
    assert cands and all(c["gates"]["leak_rate"] for c in cands)
    assert any(not c["gates"]["leak_rate"] for c in L.band_candidates(base["sweeps"], 0)["pass1"]) or \
        t1(lifted)["band_size"] == t1(base)["band_size"]


# --------------------------------------------------------------------------- the run, end to end
def _plan(reg):
    return dict(registration=runs.registration_pin("opaque"), fit_graph=L.fit_graph(reg),
                budget=dict(reg["budget"]), fixture="A0-L runner world")


@pytest.fixture(scope="module")
def ran(base_world, tmp_path_factory):  # noqa: F811
    mp = pytest.MonkeyPatch()
    data, reg, root = TO._world(base_world, tmp_path_factory.mktemp("a0l"), mp)
    seal = CV.bind("c2_20990101_000003", arrays=False)
    mp.setattr(C, "SEAL_RUN", "c2_20990101_000003")
    mp.setattr(C, "SEAL_CONTENT", seal["content_sha256"])
    reg = dict(reg, budget=dict(BUDGET), fit_graph=dict(zero_fit=["fixture"], per_fold=dict(fixture=1)))
    s = L.settings(dict(floors=dict(FLOORS), cfg=base_world["cfg"], sha="fixture"))
    commit3 = dict(folds={str(k): dict(status="infeasible") for k in range(5)}, fitting_streams={},
                   content_sha256="c3fixture")
    seen = []

    def evaluation(registry, spec, chain, data_, base_reg, lr, orec, oarr, ledger):
        seen.append(lr["content_sha256"])
        return dict(status=lr["status"], fixture=True, folds_infeasible=[], descriptive={})
    with pytest.MonkeyPatch.context() as m:
        m.setattr(L, "evaluate_candidate", evaluation)
        with runs.opened("opaque", _plan(reg), L.Store, seeds=P.SEEDS, code_files=()) as st:
            res = L.execute(st, data, s, None, None, None, commit3, reg)
        with runs.opened("opaque", _plan(reg), L.Store, seeds=P.SEEDS, code_files=()) as again:
            res2 = L.execute(again, data, s, None, None, None, commit3, reg)
    yield dict(data=data, reg=reg, s=s, st=st, again=again, res=res, res2=res2, seen=seen, commit3=commit3)
    mp.undo()


def test_the_run_fits_under_step3a_accounting_and_resumes_without_refits(ran):
    st, res = ran["st"], ran["res"]
    assert st.root == runs.root() and runs.publication("opaque")["run_id"] == st.run_id
    locks = st.read(L.LOCKS)
    assert locks["registration"] == runs.registration_pin("opaque") and res["outcome"] in ("scored", "infeasible_S2")
    a0 = locks["ledger"]["prototypes"]["OPAQUE-A0"]
    assert a0["estimators"] == res["charged"]["estimators"] <= 5 * 37 and a0["fits"] == 5
    assert locks["ledger"]["prototypes"]["OPAQUE-B0"] == dict(fits=0, estimators=0, seconds=0.0, longest=None)
    for k in range(5):
        f = locks["folds"][str(k)]
        assert f["band_rejections"]["pass1"]["totals"]["candidates"] > 0 and f["nodes"]
        if f["status"] == "locked":
            assert set(f["fitting_streams"]) == {"p1", "p2", "remainder", "path"}
    assert all(s["role"] for s in locks["folds"]["0"]["band_rejections"]["solves"])
    receipt = st.receipt("a0_fit_f0")
    assert "bands.pass1.reason" in st.load_arrays("a0_fit_f0", receipt["contract_sha256"])
    assert receipt["record"]["estimators"] == st.counted("a0_fit_f0")[1]["count"]           # durable reservations
    assert ran["seen"] == [locks["content_sha256"]] and ran["again"].run_id == st.run_id
    assert all(ran["again"].attempts(f"a0_fit_f{k}") == [1] for k in range(5))
    assert ran["res2"]["evaluation"] == res["evaluation"]


def test_every_fold_equal_to_its_commit3_lock_is_s3(ran, monkeypatch):
    st = ran["again"]
    lr = st.read(L.LOCKS)
    if lr["status"] != "locked":
        pytest.skip("the synthetic world did not lock every fold")
    monkeypatch.setattr(L, "evaluate_candidate", lambda *a: pytest.fail("no outer scoring"))
    c3 = dict(folds=lr["folds"], fitting_streams={k: f["fitting_streams"] for k, f in lr["folds"].items()},
              content_sha256="c3")
    res = L.execute(st, ran["data"], ran["s"], None, None, None, c3, ran["reg"])
    assert res["outcome"] == "no_op_S3"
    moved = dict(lr["folds"]["0"], thresholds=dict(lr["folds"]["0"]["thresholds"], t1=-1.0))
    assert not L.same_lock(moved, lr["folds"]["0"], c3["fitting_streams"]["0"])


def _outer_inputs():
    arr = CV.bind(C.SEAL_RUN)["arrays"]
    native = np.asarray(arr["opaque.native"]).astype(int)
    conf = np.asarray(arr["opaque.conf.reliability"])
    near = dict(status="near_feasible", actions=np.where(conf >= .3, native, -1).astype(int))
    return dict(y=np.asarray(arr["y"]).astype(int), fold=np.asarray(arr["fold"]).astype(int),
                rows=np.asarray(arr["rows"], np.int64), release="release-fixture",
                comparators=dict(opaque=dict(C_ref=near, C_std=dict(near, actions=np.where(conf >= .2, native, -1))),
                                 glass=dict(C_ref=dict(status="unavailable", actions=None),
                                            C_std=dict(status="unavailable", actions=None))))


class _Chain:
    def all(self, kind):
        return []


def test_the_evaluation_is_the_registered_one_and_its_outcome_passes_stage_8(ran, monkeypatch):
    from selective_cascade import evaluation as E
    st, data, s = ran["again"], ran["data"], ran["s"]
    monkeypatch.setattr(E, "outer_inputs", lambda registry: _outer_inputs())
    lr = st.read(L.LOCKS)
    orec, oarr = L.outer_node(st, data, s, lr)
    ledger = lr["ledger"]["prototypes"]["OPAQUE-A0"]
    ev = R.jsonable(L.evaluate_candidate(object(), SPEC, _Chain(), data, ran["reg"], lr, orec, oarr, ledger))
    if lr["status"] != "locked":
        assert ev["status"] == "infeasible" and "R1_R2" in ev["descriptive"] and "ranking" in ev["descriptive"]
        return
    assert ev["K"] == 3 and ev["m"] == 4                              # k_count: OPAQUE 2 at registration + A0-L
    assert ev["assessment"]["claim"]["exact"] == []                   # both comparators near-feasible
    panel = ev["descriptive"]
    assert {"ranking", "components", "cost", "contrasts", "nadeau_bengio", "band_rejections"} <= set(panel)
    assert panel["cost"]["estimators"] == ledger["estimators"]
    rec = []

    class _Reg:
        def register(self, kind, scope, body, arrays=None):
            rec.append((kind, scope, body, arrays))
            return dict(body=body)
    runs.record_outcome(_Reg(), "opaque", "scored", fits=5, seconds=1.0, arrays={k: np.asarray(v) for k, v in oarr.items()},
                        detail=dict(evaluation=ev, exposure="outer results (fixture)"),
                        disposition=ev["dispositions"]["statistical_qualification"])
    assert W.recorded_qualification(rec[0][2], SPEC) is False and rec[0][1] == "opaque.iteration1"


def test_an_infeasible_fold_gives_a_descriptive_frontier_only(ran, monkeypatch):
    """stopping.S2 through the real evaluation path (A0-L): the fitted bands are traced, every value is descriptive,
    and the outcome records no claim."""
    from selective_cascade import evaluation as E
    st, data, s = ran["again"], ran["data"], ran["s"]
    monkeypatch.setattr(E, "outer_inputs", lambda registry: _outer_inputs())
    monkeypatch.setattr(E, "evaluate", lambda *a, **k: pytest.fail("an infeasible candidate is never scored"))
    lr = st.read(L.LOCKS)
    orec, oarr = L.outer_node(st, data, s, lr)
    s2 = copy.deepcopy(lr)
    s2["status"], s2["folds"]["2"]["status"] = "infeasible", "infeasible"
    ledger = lr["ledger"]["prototypes"]["OPAQUE-A0"]
    ev = R.jsonable(L.evaluate_candidate(object(), SPEC, _Chain(), data, ran["reg"], s2, orec, oarr, ledger))
    assert ev["status"] == "infeasible" and ev["folds_infeasible"] == [2] and "qualification" not in ev
    panel = ev["descriptive"]
    assert {"ranking", "components", "cost", "contrasts", "nadeau_bengio", "band_rejections", "R1_R2"} <= set(panel)
    rec = []

    class _Reg:
        def register(self, kind, scope, body, arrays=None):
            rec.append((kind, scope, body, arrays))
            return dict(body=body)
    runs.record_outcome(_Reg(), "opaque", "infeasible_S2", fits=5, seconds=1.0,
                        arrays={k: np.asarray(v) for k, v in oarr.items()},
                        detail=dict(folds_infeasible=ev["folds_infeasible"], descriptive=panel,
                                    exposure="outer labels of the common rows (fixture)"),
                        disposition="infeasible (stopping.S2): descriptive frontier only; no claim")
    assert rec[0][2]["scored"] == "descriptive" and W.recorded_qualification(rec[0][2], SPEC) is False


# --------------------------------------------------------------------------- the stage-8 entry
@contextmanager
def _no_run(*a, **k):
    yield type("S", (), {"run_id": "c4_20990101_000001"})()


def _stub_run(monkeypatch, outcome):
    rec = []

    class _Reg:
        def register(self, kind, scope, body, arrays=None):
            rec.append(dict(kind=kind, scope=scope, body=body, arrays=arrays))
            return dict(body=body)
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setattr(runs, "bound_records", lambda registry, arm, reg: dict(chain=None, binding={}))
    monkeypatch.setattr(P, "registration", lambda: {})
    monkeypatch.setattr(P, "code_check", lambda reg: {})
    monkeypatch.setattr(P, "load", lambda reg: dict(contract={}))
    monkeypatch.setattr(P, "settings", lambda reg, c: {})
    monkeypatch.setattr(L, "settings", lambda s3: dict(sha=runs.registration("opaque")["settings_sha256"]))
    monkeypatch.setattr(L, "commit3_locks", lambda: dict(content_sha256="c3"))
    monkeypatch.setattr(L, "plan", lambda *a: {})
    monkeypatch.setattr(runs, "opened", _no_run)
    monkeypatch.setattr(L, "execute", lambda *a: outcome)
    return _Reg(), rec


@pytest.mark.parametrize("outcome,detail", [("ceiling_S1", dict(ceiling=dict(stop="x", exceeded=None))),
                                            ("computational_failure", dict(error="x", retried=False)),
                                            ("no_op_S3", dict(locks_equal_existing=True))])
def test_run_records_every_unscored_outcome(monkeypatch, outcome, detail):
    res = dict(outcome=outcome, charged=dict(fits=5, seconds=10.0, estimators=185), run=dict(run_id="c4_x"),
               detail=detail)
    registry, rec = _stub_run(monkeypatch, res)
    L.run(registry=registry, spec=None, scope="opaque.iteration1")
    b = rec[0]["body"]
    assert b["outcome"] == outcome and b["charged"] == dict(fits=5, seconds=10.0) and b["detail"]["estimators"] == 185
    with pytest.raises(K.ContractError, match="serves opaque.iteration1"):
        L.run(registry=registry, spec=None, scope="glass.iteration1")


def test_run_refuses_settings_other_than_the_registered_ones(monkeypatch):
    registry, rec = _stub_run(monkeypatch, None)
    monkeypatch.setattr(L, "settings", lambda s3: dict(sha="0" * 64))
    with pytest.raises(K.ContractError, match="settings differ"):
        L.run(registry=registry, spec=None, scope="opaque.iteration1")
    assert rec == []
