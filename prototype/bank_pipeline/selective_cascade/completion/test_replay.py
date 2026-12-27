"""The end-to-end replay on small fitted worlds and on the tracked CSV: it reproduces an untouched run, and a corrupted
score, row, fold, lock, trace, model or reference is found and named. No number here is a research result."""
import copy
import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from selective_cascade import a0 as R
from selective_cascade import contract as K
from selective_cascade import glass_a0 as A
from selective_cascade import opaque_run as P
from selective_cascade import test_glass_a0 as TG
from selective_cascade import test_opaque as TO
from selective_cascade.completion import replay as E
from selective_cascade.model_evidence import dependencies as D

FLOORS = K.registration()["constraints"]["floors"]


# --------------------------------------------------------------------------- comparing arrays
def test_agree_is_exact_for_discrete_values_and_tolerant_only_for_scores():
    assert E.agree(np.array([1, 0, -1], np.int8), np.array([1, 0, -1], np.int64))["passed"]          # width is storage
    assert E.agree(np.array(["pass1", "uncertain"]), np.array(["pass1", "uncertain"], dtype=object).astype(str))["passed"]
    r = E.agree(np.array([1, 0, -1]), np.array([1, 1, -1]), rows=np.array([70, 71, 72]))
    assert not r["passed"] and r["mismatched"] == 1 and r["first"] == [1] and r["difference"] == "substantive"
    assert r["sample"] == [dict(position=1, row=71, expected=0, actual=1)] and r["max_abs_diff"] is None
    a = np.array([.1, np.nan, .3])
    assert E.agree(a, a + 5e-10, 1e-9)["passed"] and not E.agree(a, a + 5e-10)["passed"]
    assert not E.agree(a, np.array([.1, .2, .3]), 1e-9)["passed"]                                     # NaN is a value
    assert not E.agree(a, np.array([.1, np.nan, np.inf]), 1e-9)["passed"]
    assert E.agree(np.array([np.inf]), np.array([np.inf]))["passed"]
    assert "shape" in E.agree(a, a[:2])["reason"] and not E.agree(np.array(["1"]), np.array([1]))["passed"]


def _through_pandas(values):
    """A text column as every pandas table of this project hands it back."""
    return pd.DataFrame(dict(c=values))["c"].to_numpy()


def test_equal_text_passes_under_every_storage_type_and_is_named():
    """The GLASS folds of the first Windows replay: ``<U9`` from the inference, an object array from the stored table."""
    route = np.array(["pass1", "uncertain", "pass2"])
    for a, b in ((_through_pandas(route), route), (route, _through_pandas(route)), (route, route.astype("<U40")),
                 (_through_pandas(route), _through_pandas(route)), (route.astype(object), route)):
        r = E.agree(a, b)
        assert r["passed"] and r["mismatched"] == 0 and r.get("storage") == (None if a.dtype == b.dtype else f"{a.dtype} against {b.dtype}")
    r = E.compare(dict(route=_through_pandas(route)), dict(route=route))
    assert r["passed"] and r["storage"] == dict(route="object against <U9") and r["discrete"] == 1


@pytest.mark.parametrize("change", [("pass1", "pass2"), ("pass1", "pass1 "), ("pass1", "PASS1"), ("pass1", ""), ("pass1", None)])
def test_different_text_fails_under_every_storage_type(change):
    old, new = change
    a = np.array([old, "uncertain", "pass2"], dtype=object)
    b = np.array([new, "uncertain", "pass2"], dtype=object)
    sides = [(a, b), (b, a), (_through_pandas(a), _through_pandas(b)), (a.astype("<U9"), b)]
    for x, y in sides + ([] if new is None else [(_through_pandas(a), b.astype("<U9"))]):
        r = E.agree(x, y)
        assert not r["passed"] and (r["difference"], r["mismatched"], r["first"]) == ("substantive", 1, [0])
        assert {r["sample"][0]["expected"], r["sample"][0]["actual"]} == {old, "missing" if new is None else new}


def test_missing_text_agrees_only_with_missing_text():
    a = np.array(["pass1", None, "pass2"], dtype=object)
    for gone in (None, np.nan, pd.NA, float("nan")):
        b = np.array(["pass1", gone, "pass2"], dtype=object)
        assert E.agree(a, b)["passed"] and E.agree(b, a)["passed"]
    for text in ("", "nan", "None", "missing"):                               # a word is never a gap
        assert not E.agree(a, np.array(["pass1", text, "pass2"], dtype=object))["passed"]


@pytest.mark.parametrize("other", [
    np.array([1, 2, 3]), np.array([1., 2., 3.]), np.array([True, False, True]), np.array(["1", 2, "3"], dtype=object),
    np.array([1, 2, 3], dtype=object), np.array([b"1", b"2", b"3"]), np.array(["2020-01-01"] * 3, dtype="datetime64[D]")])
def test_types_that_cannot_hold_the_same_values_are_structural_and_nothing_is_converted(other):
    text = np.array(["1", "2", "3"])
    for a, b in ((text, other), (other, text), (text.astype(object), other)):
        r = E.agree(a, b)
        assert not r["passed"] and r["difference"] == "structural" and r["mismatched"] is None
        assert (r["expected_dtype"], r["actual_dtype"]) == (str(a.dtype), str(b.dtype)) and "not two columns of text" in r["reason"]


def test_a_failure_shows_the_first_rows_and_the_worst_one():
    a = np.zeros((40, 3))
    b = a.copy()
    b[5:30, 1], b[27, 2], b[28] = 1e-6, .5, np.nan
    r = E.agree(a, b, 1e-9, rows=np.arange(40) + 1000)
    assert r["mismatched"] == 25 and r["max_abs_diff"] == .5 and [x["position"] for x in r["sample"]] == [5, 6, 7, 8, 28]
    assert r["sample"][-1] == dict(position=28, row=1028, expected=0.0, actual="nan", cell=0) and r["tolerance"] == 1e-9
    r = E.agree(.5, .5 + 1e-6, 1e-12)                                       # one number, as the kept reference's rates are
    assert not r["passed"] and r["expected_shape"] == [] and E.describe(dict(r, boundary="kept")).startswith("kept: 1 of 1 rows")
    assert E.agree(.5, .5)["passed"] and E.agree(np.zeros(0), np.zeros(0))["passed"]
    json.dumps(r, allow_nan=False)


def test_failed_names_each_comparison_and_each_requirement_once():
    good = dict(passed=True, folds={"0": dict(passed=True, raw_input_replayed=False)})
    assert E.failed(good) == []
    cut = E.compare(dict(a=np.zeros(2), b=np.zeros(2)), dict(a=np.ones(2), b=np.zeros(2)))
    r = E.failed(dict(passed=False, arm=dict(passed=False, native=cut, raw_input_replayed=False), rows_and_folds=False, other=good))
    assert [(d["boundary"], d.get("column"), d.get("requirement")) for d in r] == [
        ("arm.native", "a", None), ("", None, "rows_and_folds")]
    assert E.failed(dict(passed=False, error="ValueError: x")) == [dict(boundary="", difference="requirement", reason="ValueError: x")]


def test_compare_reports_every_missing_extra_and_changed_column():
    good = dict(route=np.array(["pass1", "pass2"]), stage3_raw=np.array([.2, .4]), features1=np.array([[1., 2.], [3., 4.]]))
    r = E.compare(good, good)
    assert r["passed"] and (r["columns"], r["discrete"], r["scores"]) == (3, 1, 2)
    bad = dict(good, features1=good["features1"] + 1e-12, extra=np.zeros(2))                          # features are exact
    del bad["route"]
    r = E.compare(good, bad)
    assert not r["passed"] and set(r["different"]) == {"features1", "extra", "route"}
    assert E.compare(good, dict(good, stage3_raw=good["stage3_raw"] + 1e-12))["passed"]               # scores: 1e-9


# --------------------------------------------------------------------------- 1. the raw rows
@pytest.fixture(scope="module")
def population():
    """The real training population and the five outer pools, from the tracked CSV."""
    from corrected_cascade import execution as EX
    from corrected_cascade import graph as G
    from shared.features.fitting import FittingPool
    pop, pools = EX.training_population(), {}
    for k in E.FOLDS:
        m = G.contexts("excluded_block")[f"outer_{k}"].mask(pop.fold)
        pools[k] = FittingPool(pop.X.loc[m], pop.y.loc[m], timeline=pop.timeline)
    reg = json.loads((K.BANK / "research_logs/pr47/development_comparisons_v1.json").read_text(encoding="utf-8"))
    per_fold = reg["populations"]["corrected_outer"]["per_fold"]
    keep = {k: pop.X.index[(pop.fold == k) & (pop.X.contact_day >= pools[k].first_eligible_day).to_numpy()] for k in E.FOLDS}
    rows = np.concatenate([keep[k] for k in E.FOLDS])
    seal = dict(rows=rows, fold=np.concatenate([np.full(len(keep[k]), k) for k in E.FOLDS]), y=pop.y.loc[rows].to_numpy())
    return NS(pop=pop, pools=pools, per_fold=per_fold, seal=seal)


def test_the_csv_gives_the_registered_common_rows_folds_and_labels(population):
    from selective_cascade.closeout.record import specification
    spec = specification()
    assert E.csv_identity(spec)["passed"]
    out, raw = E.rows_of(population.pop, population.pools, population.seal, population.per_fold, population.pop.identity)
    common = spec["populations"]["common_rows"]
    assert out["passed"] and (out["rows"], out["positives"]) == (common["rows"], common["positives"]) == (32033, 3697)
    assert [v["eligible"] for v in out["folds"].values()] == list(common["folds"])
    assert sum(v["refused"] for v in out["folds"].values()) == 917 and set(raw) == set(E.FOLDS)


@pytest.mark.parametrize("change, check", [
    (lambda s: s.__setitem__("rows", np.concatenate([[s["rows"][1], s["rows"][0]], s["rows"][2:]])), "rows"),
    (lambda s: s.__setitem__("y", np.concatenate([[1 - s["y"][0]], s["y"][1:]])), "labels"),
    (lambda s: s.__setitem__("fold", np.concatenate([[1], s["fold"][1:]])), "folds")])
def test_a_moved_row_a_flipped_label_and_a_wrong_fold_are_found(population, change, check):
    seal = {k: v.copy() for k, v in population.seal.items()}
    change(seal)
    out, _ = E.rows_of(population.pop, population.pools, seal, population.per_fold, population.pop.identity)
    assert not out["passed"] and not out["folds"]["0"]["checks"][check]


def test_other_registered_counts_and_an_outer_row_in_a_fitting_pool_are_found(population):
    per = copy.deepcopy(population.per_fold)
    per["2"]["refused_positives"] += 1
    out, _ = E.rows_of(population.pop, population.pools, population.seal, per, population.pop.identity)
    assert not out["folds"]["2"]["checks"]["registered_counts"] and out["folds"]["1"]["passed"]
    swapped = {**population.pools, 0: population.pools[1]}                  # fold 0 encoded against another fold's pool
    out, _ = E.rows_of(population.pop, swapped, population.seal, population.per_fold, population.pop.identity)
    assert not out["folds"]["0"]["checks"]["no_outer_row_in_the_fitting_pool"]


def test_membership_is_the_registered_training_population_and_not_a_row_count(population):
    """The identity is the one the sealed streams were made on; another population of the same size is refused."""
    plan = json.loads((K.BANK / "research_logs/pr47/c3_20261211_013655/plan.json").read_text(encoding="utf-8"))
    good = lambda registered: E.rows_of(population.pop, population.pools, population.seal, population.per_fold, registered)[0]
    out = good(plan["population"])
    assert out["passed"] and out["membership"]["passed"] and out["membership"]["training_rows"] == 32950
    for change in (dict(rows_sha256="0" * 64), dict(labels_sha256="0" * 64), dict(blocks_fingerprint="0" * 16)):
        got = good(dict(plan["population"], **change))
        assert got["rows"] == 32033 and all(v["passed"] for v in got["folds"].values())                # every count still matches
        assert not got["membership"]["checks"]["population_identity"] and not got["passed"]


# --------------------------------------------------------------------------- 2. the tables PR 48 decides on
#: (the producers and PR 47 Stage 4 are tested on a real run: ``test_producers``)
def test_the_outer_table_is_replaced_by_the_replayed_columns():
    rng, tables = np.random.default_rng(0), {}
    for k in E.FOLDS:
        t = pd.DataFrame({A.LR_P: rng.random(9), A.LR_FLAG: rng.random(9) > .5, A.EBM_P: rng.random(9),
                          A.EBM_FLAG: rng.random(9) > .5, A.BLOCK: np.int64(k)}, index=np.arange(9) + 10 * k)
        tables[k] = dict(fit=t.iloc[:0], outer=t)
    fresh = {k: tables[k]["outer"].copy() for k in E.FOLDS}
    data_ = dict(tables=tables, y="kept")
    new, r = E.substitute(data_, fresh)
    assert r["passed"] and new["y"] == "kept" and new["tables"][0]["outer"] is not tables[0]["outer"]
    fresh[2].iloc[4, 0] += 1e-3                                              # the replayed value is what is used, and named
    new, r = E.substitute(data_, fresh)
    assert not r["passed"] and new["tables"][2]["outer"].iloc[4, 0] == fresh[2].iloc[4, 0]
    assert set(r["folds"]["2"]["different"]) == {A.LR_P} and r["folds"]["1"]["passed"]
    fresh[2] = tables[2]["outer"].copy()
    fresh[2].index = fresh[2].index[::-1]                                    # the same scores under another row order
    r = E.substitute(data_, fresh)[1]["folds"]["2"]
    assert not r["passed"] and set(r["different"]) == {"rows"} and r["different"]["rows"]["mismatched"] == 8
    with pytest.raises(K.ContractError, match="lacks"):
        E.substitute(data_, {**fresh, 0: fresh[0].drop(columns=A.EBM_P)})


# --------------------------------------------------------------------------- 3. the PR 47 references
@pytest.fixture(scope="module")
def step5b():
    """One synthetic Step 5B run (locks, release, evaluation archive) and a comparator locked on its fitting rows."""
    from feature_research import research_records as records
    from feature_research import stage_value as S
    from selective5b import analysis, selective
    from selective5b.test_step5b import synthetic
    from selective_cascade import comparators as C
    mp = pytest.MonkeyPatch()
    mp.setattr(S, "REPLICATES", 60)
    try:
        inp, labels, y = synthetic()
        locks = analysis.lock_phase(inp, labels)
        streams = {k: dict(d=f["d"], conf=dict(reliability=selective.reliability_confidence(f["eta"]["primary"]),
                                               margin=selective.margin_confidence(f["u"], f["cut"])))
                   for k, f in inp["arms"]["glass"]["fit"].items()}
        y_fit = {k: labels.fitting(k, f["rows"]) for k, f in inp["arms"]["glass"]["fit"].items()}
        labels.release(records.content_digest(dict(locks=locks)))
        body, arrays = analysis.evaluate_phase(inp, labels, locks)
        lock, _ = C.lock_comparator(y_fit, streams, C.C_REF_ORDERINGS,
                                    dict(precision=C._q(.1), npv=C._q(.5), effective_recall=C._q(.05)))
    finally:
        mp.undo()
    a, fold = inp["arms"]["glass"], np.asarray(inp["fold"])
    cols = {"R.decision": a["d"], "R.score": a["score"], "R.u": a["u"], "R.cut": a["cut"], "R.confidence": a["confidence"],
            "policy.primary.eta": a["eta"]["primary"], "policy.control.eta": a["eta"]["control"]}
    conf = dict(reliability=selective.reliability_confidence(a["eta"]["primary"]), margin=a["confidence"])
    seal = {"glass.native": a["d"], **{f"glass.conf.{o}": c for o, c in conf.items()}}
    assert lock["status"] == "locked"
    actions = C.outer_actions(lock, a["d"], conf, fold)
    return dict(cols=cols, y=y, fold=fold, seal=seal, locks=locks, archive=arrays, evaluation=body["arms"]["glass"],
                comparator=dict(status="near_feasible", actions=actions), comparator_lock=lock)


def _references(w, kept="F.grid.margin@0.60x0.70", **change):
    w = dict(w, **change)
    return E.references("glass", w["cols"], w["y"], w["fold"], seal=w["seal"], locks=w["locks"], archive=w["archive"],
                        kept=kept, evaluation=w["evaluation"], comparator=w["comparator"],
                        comparator_lock=w["comparator_lock"])


def test_every_step5b_policy_the_kept_reference_and_c_ref_are_reproduced(step5b):
    r = _references(step5b)
    assert r["passed"] and r["native"]["max_abs_diff"] == 0 and r["C_ref"]["status"] == "near_feasible"
    stored = sum(len(v) for n, v in step5b["archive"].items() if n.startswith("glass.names."))
    assert r["step5b"] == dict(replayed=stored, different={}, passed=True) and stored > 300
    assert r["kept"]["policy"] == "F.grid.margin@0.60x0.70" and r["kept"]["counts"]["tp"] > 0
    assert sum(f["tp"] for f in r["kept"]["folds"].values()) == r["kept"]["counts"]["tp"] and len(r["kept"]["folds"]) == 5
    none = _references(step5b, comparator=dict(status="unavailable", actions=None))
    assert none["passed"] and "no outer actions" in none["C_ref"]["note"]


def test_a_changed_score_lock_count_or_comparator_action_is_found(step5b):
    u = step5b["cols"]["R.u"].copy()
    u[5] += 1e-3
    cols = dict(step5b["cols"], **{"R.u": u, "R.confidence": np.abs(u - step5b["cols"]["R.cut"])})
    r = _references(step5b, cols=cols)
    assert not r["passed"] and r["native"]["different"]["margin"]["first"] == [5]
    locks = copy.deepcopy(step5b["locks"])
    for cut in locks["arms"]["glass"]["2"]["F.grid.margin"]["positive"]:
        cut["threshold"] = 0.0
    r = _references(step5b, locks=locks)
    assert not r["passed"] and any(n.startswith("F.grid.margin@") for n in r["step5b"]["different"]) and not r["kept"]["passed"]
    archive = dict(step5b["archive"], **{"glass.counts.native": step5b["archive"]["glass.counts.native"] + 1})
    r = _references(step5b, archive=archive)
    assert list(r["step5b"]["different"]) == ["native"] and r["C_ref"]["passed"]
    assert set(r["step5b"]["different"]["native"]["different"]) == {"counts"}
    action = step5b["comparator"]["actions"].copy()
    action[3] = 0 if action[3] else 1
    r = _references(step5b, comparator=dict(status="near_feasible", actions=action))
    assert not r["passed"] and r["C_ref"]["first"] == [3] and r["native"]["passed"]


def test_a_standalone_cell_is_reissued_from_its_archived_raw_scores():
    from standalone5a import cells
    from selective_cascade import comparators as C
    from selective_cascade import curves as CV
    rng, spec = np.random.default_rng(4), cells.specifications()["ebm_engineered"]
    sites, fold, rows = {}, [], []
    for k in E.FOLDS:
        raw = rng.random(40)
        frozen = dict(cut=.5, mapping=dict(method="identity"), policy=dict(tau=[None, None]))
        ids = np.arange(40) + 100 * k
        sites[k] = (frozen, dict(rows=ids, **cells.issue(spec, frozen, raw)))
        fold.append(np.full(40, k))
        rows.append(ids)
    rows, fold = np.concatenate(rows), np.concatenate(fold)
    full, conf = CV.standalone_curve_arrays({k: v[1] for k, v in sites.items()}, rows)
    seal = {"glass.standalone.full": full, "glass.standalone.confidence": conf}
    lock = dict(folds={str(k): dict(ordering="own", t_positive=.1, t_negative=.2) for k in E.FOLDS})
    comp = dict(status="near_feasible", actions=C.outer_actions(lock, full, dict(own=conf), fold))
    r = E.standalone("glass", spec, sites, rows, fold, seal, comp, lock)
    assert r["passed"] and r["cell"] == "ebm_engineered" and r["start"] == "archived raw scores"
    sites[1][1]["raw"][6] += .4                                             # one archived score altered
    r = E.standalone("glass", spec, sites, rows, fold, seal, comp, lock)
    assert not r["passed"] and not r["folds"]["1"]["passed"] and r["folds"]["0"]["passed"]


# --------------------------------------------------------------------------- 4. the decision stages
@pytest.fixture(scope="module")
def glass(tmp_path_factory):
    """A complete small GLASS-A0 run: real fits once, then its sealed locks, outer node and evaluation."""
    mp = pytest.MonkeyPatch()
    try:
        data_, reg, curves, root = TG._runner_world(tmp_path_factory.mktemp("glass"), mp)
        st = TG._new_run(root, data_, reg, curves, "c2_20990101_000004")
        assert R.execute(st, data_, reg)["phase"] == "evaluation"
        s, lr, plan = R.settings(reg, data_["contract"]), st.read(R.LOCKS), st.plan()["content_sha256"]
        stored = st.load_arrays(R.OUTER, st.receipt(R.OUTER)["contract_sha256"])
        ev = st.read(R.EVALUATION)
        yield NS(data=data_, st=st, s=s, lr=lr, plan=plan, stored=stored, ev=ev, rows=stored["rows"],
                 fold=stored["fold"].astype(int))
    finally:
        mp.undo()


def _glass(w, data_=None, lr=None, stored=None):
    d, lr = data_ or w.data, lr or w.lr
    locks = {k: lr["folds"][str(k)] for k in E.FOLDS}

    def lock(k):
        q = R.prepare(d, w.s["floors"], k)
        return R.jsonable(dict(R.fold_lock(q, w.st, w.plan, w.s, k), prepare=R.prep_summary(q)))
    return E.Decision("GLASS-A0", lr, lock, lambda rows: R.outer_actions(
        d, locks, lr["status"], w.s["floors"], rows, {k: locks[k]["prepare"] for k in E.FOLDS}),
        stored or w.stored, "filter+pass1+pass2", R.digest)


def _labels(w):
    ev = w.ev.get("candidates")["filter+pass1+pass2"]
    return ev["pooled"], ev["folds"]


@pytest.fixture(scope="module")
def truth(glass):
    """The world's labels of the outer rows, from its own population (they were released by its evaluation)."""
    from tests.support import corrected_world as W
    _, y, _ = W.population(rows_per_day=60)
    return y.loc[glass.rows].to_numpy().astype(int)


def test_a_policy_is_reproduced_from_replayed_scores(glass, truth):
    from corrected_cascade import execution as EX
    fresh = {k: glass.data["tables"][k]["outer"].copy() for k in E.FOLDS}
    replaced, boundary = E.substitute(glass.data, fresh)
    with EX.Meter() as meter:
        r = E.decide(_glass(glass, replaced), glass.rows, truth, glass.fold, _labels(glass), E._reasons("glass"))
    assert boundary["passed"] and r["passed"] and all(r["locks_reproduced"].values()) and r["aggregates_equal"]
    assert sum(r["actions"].values()) == len(glass.rows) and r["outer"]["max_abs_diff"] == 0
    assert set(r["abstention_reasons"]) <= set(A.REASONS)
    from selective_cascade.model_evidence.__main__ import FITS
    assert not any(meter.calls.get(c) for c in FITS)                          # nothing was fitted


def test_changed_scores_reach_the_recorded_actions(glass, truth):
    fresh = {k: glass.data["tables"][k]["outer"].copy() for k in E.FOLDS}
    fresh[0][A.EBM_P] = 1 - fresh[0][A.EBM_P]
    replaced, _ = E.substitute(glass.data, fresh)
    r = E.decide(_glass(glass, replaced), glass.rows, truth, glass.fold, _labels(glass), E._reasons("glass"))
    assert not r["passed"] and "trace.ebm_p" in r["outer"]["different"] and all(r["locks_reproduced"].values())


@pytest.mark.parametrize("name, value", [("trace.reason", 9), ("trace.path", 9), ("trace.action", 1)])
def test_an_altered_stored_trace_is_named(glass, truth, name, value):
    stored = {k: v.copy() for k, v in glass.stored.items()}
    at = int(np.flatnonzero(stored[name] != value)[0])
    stored[name][at] = value
    r = E.decide(_glass(glass, stored=stored), glass.rows, truth, glass.fold, _labels(glass), E._reasons("glass"))
    assert not r["passed"] and set(r["outer"]["different"]) == {name} and r["outer"]["different"][name]["first"] == [at]


def test_an_altered_lock_other_folds_and_other_counts_are_found(glass, truth):
    lr = copy.deepcopy(glass.lr)
    lr["folds"]["0"]["filter"]["cut_positive"] = 0.99
    r = E.decide(_glass(glass, lr=lr), glass.rows, truth, glass.fold, _labels(glass), E._reasons("glass"))
    assert not r["passed"] and r["locks_reproduced"] == {"0": False, "1": True, "2": True, "3": True, "4": True}
    r = E.decide(_glass(glass), glass.rows, truth, (glass.fold + 1) % 5, _labels(glass), E._reasons("glass"))
    assert not r["passed"] and not r["outer"]["rows_and_folds"]
    pooled, folds = _labels(glass)
    r = E.decide(_glass(glass), glass.rows, truth, glass.fold, (dict(pooled, tp=pooled["tp"] + 1), folds), {})
    assert not r["passed"] and not r["aggregates_equal"] and r["outer"]["passed"]


def test_a_changed_model_store_is_refused(glass, truth):
    from corrected_cascade.store import StateError
    model = glass.st.node_dir("fit_f0") / "outputs" / "serving.joblib"
    data_ = model.read_bytes()
    try:
        model.write_bytes(data_ + b"\0")
        with pytest.raises(StateError, match="does not match"):
            E.decide(_glass(glass), glass.rows, truth, glass.fold, _labels(glass), {})
    finally:
        model.write_bytes(data_)


def test_an_unscored_policy_keeps_its_locks_and_gets_no_actions(glass):
    d = _glass(glass)
    d.outer = d.stored = d.action = None
    r = E.decide(d, glass.rows, None, glass.fold, None, {})
    assert r["passed"] and all(r["locks_reproduced"].values()) and "actions" not in r and "not scored" in r["outer"]


base_world = TO.base_world


def test_both_opaque_prototypes_are_reproduced_and_a_changed_stage1_score_is_not(base_world, tmp_path, monkeypatch):  # noqa: F811
    data_, reg, root = TO._world(base_world, tmp_path, monkeypatch)
    st = TO._start(data_, reg, root)
    P.execute(st, data_, reg)
    s, plan, ev = P.settings(reg, data_["contract"]), st.plan()["content_sha256"], st.read(P.EVALUATION)
    arr = base_world["arr"]
    rows, y, fold = arr["rows"], arr["y"].astype(int), arr["fold"].astype(int)

    def run(d):
        out = {}
        for p in P.PROTOTYPES:
            lr = st.read(P.LOCKS[p])
            dec = E.Decision(p, lr, lambda k, p=p: P.jsonable(P.fold_lock(p, P.prepare(p, d, k), st, plan, s, k)),
                             lambda r, p=p, lr=lr: P.outer_actions(p, d, lr, st, s, r),
                             st.load_arrays(P.OUTER[p], st.receipt(P.OUTER[p])["contract_sha256"]), "joint", R.digest)
            j = ev["prototypes"][p]["components"]["joint"]
            out[p] = E.decide(dec, rows, y, fold, (j["pooled"], j["folds"]), E._reasons("opaque"))
        return out
    fresh = {k: data_["tables"][k]["outer"].copy() for k in E.FOLDS}
    good = run(E.substitute(data_, fresh)[0])
    assert all(v["passed"] for v in good.values())
    from selective_cascade import opaque as O
    fresh[1][O.S1] = np.clip(fresh[1][O.S1] + .3, 0, 1)
    bad = run(E.substitute(data_, fresh)[0])
    assert all(not v["passed"] and "trace.s1" in v["outer"]["different"] for v in bad.values())
    assert all(all(v["locks_reproduced"].values()) for v in bad.values())


# --------------------------------------------------------------------------- the fitting side and the verdict
def test_the_fitting_segment_needs_the_present_code_seal_and_every_request(tmp_path):
    from selective_cascade.model_evidence.__main__ import _identity
    seal = dict(content_sha256="a" * 64)
    p = NS(seal=seal, requests=lambda: [f"r{i}" for i in range(50)])
    t = dict(requests=25, rows=10, passed=25, max_abs_diff=dict(stage3_raw=0.0), mismatches=dict(stage2_decision=0))
    body = json.loads(json.dumps(dict(kind="pr48_step4b_replay", identity=_identity(seal), passed=True, fits={},
                                      failed_requests=[], replay=dict(glass=t, opaque=t))))
    path = tmp_path / "replay.json"

    def got(b):
        path.write_text(json.dumps(b), encoding="utf-8")
        return E.fitting_segment(path, p)
    assert got(body)["passed"]
    for change, check in ((dict(fits=dict(xgb_fits=1)), "no_fit"), (dict(failed_requests=["r1"]), "no_failed_request"),
                          (dict(identity=dict(body["identity"], seal_content_sha256="b" * 64)), "identity"),
                          (dict(passed=False), "passed"), (dict(replay=dict(glass=t)), "every_request"),
                          (dict(replay=dict(glass=t, opaque=dict(t, passed=24))), "every_request")):
        r = got(dict(body, **change))
        assert not r["passed"] and [c for c, ok in r["checks"].items() if not ok] == [check]


def _whole():
    ok = dict(passed=True)
    arms = {a: ok for a in E.ARMS}
    policies = {p: ok if p == "G-2" else dict(ok, actions={}) for p in D.POLICIES}
    return dict(csv=ok, population=ok, fitting_side=ok, upstream=arms, boundary=arms, references=arms, standalone=arms,
                registry=ok, artifacts=ok, policies=policies, fits={})


def test_the_scope_never_claims_raw_input_fidelity_for_the_standalone_scores():
    s = E.scope(_whole())
    assert tuple(s) == E.PATHS and {n: v["raw_input_fidelity"] for n, v in s.items()} == {
        "corrected cascade producers": True, "PR 48 decisions": True, "standalone comparators": False, "unscored policies": None,
        "full-training artifacts": None, "deployment validation": None}
    assert s["standalone comparators"]["starts_from"] == "archived raw scores" and s["standalone comparators"]["reproduced"]
    assert "never the fitted models" in s["standalone comparators"]["limitation"] and s["unscored policies"]["policies"] == ["G-2"]
    assert s["deployment validation"]["reproduced"] is None and len(s["PR 48 decisions"]["policies"]) == 6
    bad = dict(glass=dict(passed=True), opaque=dict(passed=False))
    for part, lost in (("upstream", {"corrected cascade producers", "PR 48 decisions"}), ("boundary", {"PR 48 decisions"})):
        t = E.scope(dict(_whole(), **{part: bad}))
        assert {n for n in s if s[n]["raw_input_fidelity"] and not t[n]["raw_input_fidelity"]} == lost
    assert not E.scope(dict(_whole(), standalone=bad))["standalone comparators"]["reproduced"]


def test_the_verdict_needs_every_link_every_policy_and_no_fit():
    assert E.verdict(_whole())
    bad = dict(passed=False)
    for part in ("csv", "population", "fitting_side", "registry", "artifacts"):
        assert not E.verdict(dict(_whole(), **{part: bad}))
    for part in ("upstream", "boundary", "references", "standalone"):
        assert not E.verdict(dict(_whole(), **{part: dict(glass=dict(passed=True), opaque=bad)}))
    b = _whole()
    del b["policies"]["R-1"]
    assert not E.verdict(b) and not E.verdict(dict(_whole(), fits=dict(ebm_fits=1)))


def test_what_cannot_be_replayed_is_stated_with_reason_population_evidence_and_implication():
    assert set(E.UNAVAILABLE) == {"G-2", "standalone"}
    assert all(set(v) == {"part", "reason", "population", "evidence", "implication"} and all(v.values())
               for v in E.UNAVAILABLE.values())
