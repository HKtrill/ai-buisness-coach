"""The producer links of the replay on a real small PR 47 run.

``world`` runs PR 47's own code for one outer context of the synthetic population: fitted producers of both arms (the MLP stops
early on its registered split), the node store, the stream seal and its reader. So the stored columns have the storage types and
the producers the fitting references of the authoritative run, which hand-made arrays did not have. No number is a result."""
import copy
import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from corrected_cascade import design, graph, step3b, streams
from selective_cascade import contract as K
from selective_cascade.completion import replay as E
from selective_cascade.model_evidence.replay import Preserved
from shared.features.fitting import FittingPool
from tests.corrected_cascade import test_step3b as T
from tests.corrected_stage4.test_step4b import final  # noqa: F401  (fixture: Stage 4 models of both arms)
from tests.support import graph_world as GW

CONTEXT = "outer_0"


@pytest.fixture(scope="module")
def world(tmp_path_factory, final):  # noqa: F811
    root = tmp_path_factory.mktemp("pr47")
    names, code = [n for n in graph.build("excluded_block").order() if n.split(".")[0] == CONTEXT], design.code_reconciliation()
    settled = step3b.next_step
    with T.fixture_ledger():
        done = step3b.launch(root, run_id=T.RUN, source=GW.SOURCE, settings=GW.PROVIDER, names=names, code=code,
                             design_rec=T.fixture_design(), heartbeat=0.5, every=3600)
        assert done["outcome"] == "complete"
        step3b.next_step = lambda snap, running: {"action": "review", "reason": "fixture scope"}
        try:
            streams.seal(root, T.RUN, design_rec=T.fixture_design(), code=code)
        finally:
            step3b.next_step = settled
        GW.fixture_settings()                                # the fixture router's class, so the stored one can be loaded
        pop = GW.population()
        p, inside = Preserved(root, T.RUN, population=pop, accepted=False), graph.contexts("excluded_block")[CONTEXT].mask(pop.fold)
        pool = FittingPool(pop.X.loc[inside], pop.y.loc[inside], timeline=pop.timeline)
        sites, models = final
        arms = {}
        for arm in E.ARMS:
            name = f"{CONTEXT}.{arm}.score_b0"
            _, X = p.request(name)
            objects = p.producers(CONTEXT, arm)
            digests = [b.reference_.digest() for b in _builders(objects)]
            site, cuts = dict(sites[arm], site=f"{arm}.fold0"), p.seal["streams"][name]["cuts"]
            b = E.bundle(objects, arm, 0, models[arm], site, cuts, X)
            out = E.score(b, X)
            arms[arm] = NS(name=name, X=X, objects=objects, digests=digests, site=site, cuts=cuts, models=models[arm], b=b, out=out,
                           refused=p.streams.refused(name), stored=dict(out, refused=p.streams.refused(name)))
        yield NS(p=p, pop=pop, pool=pool, arms=arms)


def _builders(objects):
    s, r, p = objects
    return s.feature_state_.serving_builder, r.engineer, p.serving.pipeline


def _upstream(w, arm, stored=None, **change):
    a = w.arms[arm]
    given = dict(p=w.p, arm=arm, k=0, b=a.b, X=a.X, refused=a.refused, stored=stored or a.stored)
    return E.upstream(**{**given, **change})[1]


def _changed(w, arm, column, change):
    """The stored Step 4B columns with one of them altered."""
    v = w.arms[arm].stored[column].copy()
    v = v.astype("U12") if v.dtype.kind == "U" else v
    change(v)
    return dict(w.arms[arm].stored, **{column: v})


# --------------------------------------------------------------------------- the two Windows failures of revision 2
def test_the_sealed_route_is_an_object_column_and_pr47_infers_unicode(world):
    """The whole cause of the five GLASS folds: one value under two storage types. The earlier rule called every row of an
    object column different from the same strings in Unicode."""
    for arm in E.ARMS:
        a = world.arms[arm]
        sealed, out = world.p.request(a.name)[0], a.out
        assert (sealed["stage2_decision"].dtype.kind, out["stage2_decision"].dtype.kind) == ("O", "U")
        assert set(map(type, sealed["stage2_decision"])) == {str} and (sealed["stage2_decision"] == out["stage2_decision"]).all()
        others = {c: (sealed[c].dtype.kind, out[c].dtype.kind) for c in sealed if c != "stage2_decision"}
        assert all(x == y for x, y in others.values()), others                # no other column of the request differs in kind


@pytest.mark.parametrize("arm", E.ARMS)
def test_both_arms_reproduce_the_sealed_request_and_the_stored_stage4(world, arm):
    r = _upstream(world, arm)
    assert r["passed"] and E.failed(r) == [] and r["rows"] == len(world.arms[arm].X) > 200
    seal, stored = r["sealed_stream"], r["stored_step4b"]
    assert set(E.noted(r, "storage")) == {"sealed_stream.stage2_decision"} and seal["storage"]["stage2_decision"].startswith("object against <U")
    table = world.p.streams.request(world.arms[arm].name)
    assert seal["columns"] == len([c for c in table if c not in ("block", "producers")]) + 2      # and the scored and refused rows
    assert {"router_base_rate", "router_score"} <= set(table) and stored["columns"] == len(world.arms[arm].stored)
    assert seal["max_abs_diff"] <= 1e-9 and {"features1", "history2", "fallback3", "R.decision", "policy.primary.eta"} <= set(world.arms[arm].out)


@pytest.mark.parametrize("arm", E.ARMS)
def test_each_producer_has_the_reference_pr47_fitted_it_with(world, arm):
    from corrected_cascade import execution as EX
    from selective_cascade.model_evidence.__main__ import FITS
    a, pool = world.arms[arm], world.pool
    with EX.Meter() as meter:
        got = E.authenticate(a.objects, arm, 0, pool, world.pop, a.digests)
        E.score(a.b, a.X)
    assert not any(meter.calls.get(c) for c in FITS)                          # rebuilding a reference fits no estimator
    assert tuple(got) == E.PRODUCERS and all(all(v["checks"].values()) for v in got.values())
    whole = pool.reference.digest()
    assert got["router"]["digest"] == got["stage3"]["digest"] == whole and got["router"]["rows"] == len(pool.X_history) + len(pool.X_fit)
    if arm == "glass":
        assert got["stage1"]["digest"] == whole and "fitted_without_early_stopping" in got["stage1"]["checks"]
        return
    first = E.expected_references("opaque", pool)["stage1"]
    assert got["stage1"]["digest"] != whole and "gradient rows" in got["stage1"]["fitted_on"]      # by design, not a defect
    assert got["stage1"]["rows"] == len(pool.X_history) + len(first["gradient"]) == len(pool.X_history) + len(pool.X_fit) - len(first["stopping"])
    assert not np.isin(pool.X_fit.index.to_numpy()[first["stopping"]], a.objects[0].feature_state_.serving_builder.reference_.row_ids).any()


# --------------------------------------------------------------------------- references that must be refused
def _with_reference(objects, i, reference):
    """The producers with another fitted reference in the i-th one; the original objects are not touched."""
    s, r, p = objects
    fitted = copy.copy(_builders(objects)[i])
    fitted.reference_ = reference
    if i == 0:
        state = copy.copy(s.feature_state_)
        state.builder_ = fitted
        s = copy.copy(s)
        s.feature_state_ = state
    elif i == 1:
        r = copy.copy(r)
        r.engineer = fitted
    else:
        serving = copy.copy(p.serving)
        serving.pipeline = fitted
        p = copy.copy(p)
        p.serving = serving
    return s, r, p


def _reference(w, mask):
    """A reference over the given rows of the population, built by PR 47's pool."""
    return FittingPool(w.pop.X.loc[mask], w.pop.y.loc[mask], timeline=w.pop.timeline).reference


@pytest.mark.parametrize("arm", E.ARMS)
@pytest.mark.parametrize("i, producer", list(enumerate(E.PRODUCERS)))
def test_a_reference_with_fewer_outer_or_unauthorized_rows_is_refused(world, arm, i, producer):
    a, fold = world.arms[arm], np.asarray(world.pop.fold)
    smaller, everything = _reference(world, np.isin(fold, (1, 2, 3))), _reference(world, np.ones(len(fold), bool))
    for ref, lost in ((smaller, ["equals_the_rebuilt_reference"]),
                      (everything, ["only_training_context_rows", "no_outer_row", "equals_the_rebuilt_reference"])):
        objects = _with_reference(a.objects, i, ref)
        recorded = [b.reference_.digest() for b in _builders(objects)]        # even a record that agrees with it does not help
        with pytest.raises(K.ContractError, match=f"outer_0.{arm}: a producer's fitting reference is not the registered one. {producer}: ") as e:
            E.authenticate(objects, arm, 0, world.pool, world.pop, recorded)
        assert all(x in str(e.value) for x in lost) and str(e.value).count("rebuilt ") == 1
    recorded = list(a.digests)
    recorded[i] = "0" * 64
    with pytest.raises(K.ContractError, match=f"{producer}: equals_the_recorded_reference"):
        E.authenticate(a.objects, arm, 0, world.pool, world.pop, recorded)


def test_an_mlp_that_saw_its_early_stopping_rows_is_refused(world):
    """The whole pool is a legitimate reference for every other producer, and exactly what revision 2 demanded of this one."""
    a = world.arms["opaque"]
    objects = _with_reference(a.objects, 0, world.pool.reference)
    with pytest.raises(K.ContractError, match="stage1: .*no_early_stopping_row"):
        E.authenticate(objects, "opaque", 0, world.pool, world.pop, [world.pool.reference.digest()] * 3)


@pytest.mark.parametrize("part, check", [
    ("rule", "registered_early_stopping_rule"), ("engineer", "the_engineer_used_that_split"),
    ("network", "the_network_used_that_split"), ("rows", "same_fitting_rows")])
def test_another_early_stopping_split_is_refused(world, part, check):
    from shared.stage1.stopping import EarlyStoppingSplit
    a = world.arms["opaque"]
    s = copy.copy(a.objects[0])
    s.feature_state_, s.model = copy.copy(s.feature_state_), copy.copy(s.model)
    moved = np.r_[s.model.stopping_rows_[1:], s.model.gradient_rows_[:1]]
    if part == "rule":
        s.feature_state_.stopping = EarlyStoppingSplit(.15, 43)
    elif part == "engineer":
        s.feature_state_.stopping_rows_ = moved
    elif part == "network":
        s.model.stopping_rows_ = moved
    else:
        s.feature_state_.fit_rows_sha256_ = "0" * 64
    with pytest.raises(K.ContractError, match=f"stage1: {check} \\("):
        E.authenticate((s, *a.objects[1:]), "opaque", 0, world.pool, world.pop, a.digests)


def test_a_logistic_regression_with_an_early_stopping_rule_is_refused(world):
    from shared.stage1.stopping import EarlyStoppingSplit
    a = world.arms["glass"]
    s = copy.copy(a.objects[0])
    s.feature_state_ = copy.copy(s.feature_state_)
    s.feature_state_.stopping = EarlyStoppingSplit(.15, 42)
    with pytest.raises(K.ContractError, match="stage1: fitted_without_early_stopping"):
        E.authenticate((s, *a.objects[1:]), "glass", 0, world.pool, world.pop, a.digests)


@pytest.mark.parametrize("arm", E.ARMS)
def test_other_cuts_another_lock_and_another_arm_are_refused(world, arm):
    a = world.arms[arm]
    args = (a.objects, arm, 0, a.models)
    for stage in ("stage1", "stage3"):
        with pytest.raises(K.ContractError, match="cuts .* are not the sealed ones"):
            E.bundle(*args, a.site, dict(a.cuts, **{stage: a.cuts[stage] + 1e-9}), a.X)
    for site in (dict(a.site, site=f"{arm}.fold1"), dict(a.site, native=dict(a.site["native"], cut=.123))):
        with pytest.raises(K.ContractError, match="not this site's lock"):
            E.bundle(*args, site, a.cuts, a.X)
    with pytest.raises(K.ContractError, match="wrong router"):
        E.bundle(a.objects, "opaque" if arm == "glass" else "glass", 0, a.models, a.site, a.cuts, a.X)


# --------------------------------------------------------------------------- genuine differences are still found
@pytest.mark.parametrize("arm", E.ARMS)
@pytest.mark.parametrize("column, by, found", [
    ("stage3_raw", 1e-6, True), ("stage3_raw", 1e-10, False), ("features2", 1e-12, True), ("R.u", 1e-6, True), ("R.cut", 1e-12, True)])
def test_a_score_beyond_its_tolerance_is_reported_in_full(world, arm, column, by, found):
    def move(v):
        v[7] += by
    r = _upstream(world, arm, _changed(world, arm, column, move))
    assert r["passed"] is not found and r["sealed_stream"]["passed"]
    if not found:
        assert r["stored_step4b"]["within_tolerance"][column] == pytest.approx(by, rel=1e-3)
        return
    d, = E.failed(r)
    row = int(world.arms[arm].out["rows"][7])
    assert (d["boundary"], d["column"], d["difference"], d["mismatched"], d["first"]) == ("stored_step4b", column, "substantive", 1, [7])
    assert d["max_abs_diff"] == pytest.approx(by, rel=1e-3) and d["tolerance"] == (0 if column in ("features2", "R.cut") else 1e-9)
    assert d["sample"][0]["row"] == row and d["sample"][0]["expected"] != d["sample"][0]["actual"]
    assert d["expected_dtype"] == d["actual_dtype"] == "float64" and d["expected_shape"] == d["actual_shape"]
    assert E.describe(d).startswith(f"stored_step4b.{column}: 1 of {r['rows']:,} rows differ, largest ") and f"row {row}: " in E.describe(d)


@pytest.mark.parametrize("arm", E.ARMS)
@pytest.mark.parametrize("column", ["stage2_decision", "stage2_pred", "stage1_flag", "action", "R.decision", "rows", "refused"])
def test_another_route_flag_action_or_row_is_reported(world, arm, column):
    def move(v):
        v[3] = ("pass2" if v[3] == "pass1" else "pass1") if v.dtype.kind == "U" else not v[3] if v.dtype.kind == "b" else v[3] + 1
    stored = _changed(world, arm, column, move)
    r = _upstream(world, arm, stored)
    d, = E.failed(r)
    assert not r["passed"] and d["column"] == column and d["difference"] == "substantive" and d["mismatched"] == 1 and d["first"] == [3]
    assert d["max_abs_diff"] is None and d["sample"][0]["expected"] == E._plain(stored[column][3])
    assert d["sample"][0]["row"] == (None if column == "refused" else int(world.arms[arm].out["rows"][3]))


@pytest.mark.parametrize("arm", E.ARMS)
def test_a_missing_an_extra_and_a_cut_column_are_structural(world, arm):
    stored = dict(world.arms[arm].stored)
    del stored["R.score"]
    stored.update(extra=np.zeros(3), history1=stored["history1"][:-1])
    found = {d["column"]: d for d in E.failed(_upstream(world, arm, stored))}
    assert set(found) == {"R.score", "extra", "history1"} and {d["difference"] for d in found.values()} == {"structural"}
    assert found["R.score"]["reason"] == "only in the replay" and found["extra"]["expected_shape"] == [3]
    assert found["history1"]["expected_shape"][0] == found["history1"]["actual_shape"][0] - 1


@pytest.mark.parametrize("arm", E.ARMS)
def test_changed_raw_rows_change_the_replay(world, arm):
    a = world.arms[arm]
    X = a.X.assign(campaign=a.X["campaign"] + 6)
    r = _upstream(world, arm, b=a.b, X=X)
    assert not r["passed"] and {"features2", "features3"} <= set(r["stored_step4b"]["different"])


def test_the_differences_and_the_reason_of_a_stop_are_on_the_disk_before_the_next_unit(world, tmp_path):
    """A fold with real differences, then a broken identity: the second does not cost the first."""
    path, said = tmp_path / "progress.jsonl", []

    def move(v):
        v[:3] += 1e-3
    log = E.Progress(path, said.append)
    log.start("producers", arm="glass", fold=0)
    log.finish(_upstream(world, "glass", _changed(world, "glass", "R.u", move)), "glass fold 0: ")
    kept = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert [x["event"] for x in kept] == ["replay started", "unit started", "unit finished"]
    d, = kept[-1]["differences"]
    assert (kept[-1]["arm"], kept[-1]["fold"], kept[-1]["passed"], d["column"], d["mismatched"]) == ("glass", 0, False, "R.u", 3)
    assert kept[-1]["storage"] == {"sealed_stream.stage2_decision": E.noted(_upstream(world, "glass"), "storage")["sealed_stream.stage2_decision"]}
    assert said[0] == "  glass fold 0: NOT REPRODUCED" and said[1].strip().startswith("stored_step4b.R.u: 3 of ")
    log.start("producers", arm="opaque", fold=0)
    with pytest.raises(K.ContractError) as e:
        E.authenticate(_with_reference(world.arms["opaque"].objects, 0, world.pool.reference), "opaque", 0, world.pool, world.pop,
                       world.arms["opaque"].digests)
    log.stopped(e.value)
    last = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    assert last["event"] == "replay stopped" and last["during"] == dict(step="producers", arm="opaque", fold=0)
    assert last["units_finished"] == 1 and "no_early_stopping_row" in last["error"]


def test_a_frame_column_with_missing_routes_keeps_what_is_missing(world):
    route = world.arms["glass"].out["stage2_decision"].astype(object)
    gone = route.copy()
    gone[5] = None
    through = pd.DataFrame(dict(r=gone))["r"].to_numpy()                      # pandas may store the gap as NaN
    assert E.agree(through, gone)["passed"] and not E.agree(through, route)["passed"]
    d = E.agree(route, through, rows=world.arms["glass"].out["rows"])
    assert d["first"] == [5] and d["sample"][0]["actual"] == "missing" and d["sample"][0]["expected"] == route[5]
