"""The stages of OPAQUE one after another on stored models (``replay``): the same bits as PR 47's own path, no fit, and no way past a missing, changed or
wrong input. On the small accepted run of ``accepted``. Synthetic: no value is a result."""
from __future__ import annotations

import copy
import re
import shutil

import numpy as np
import pandas as pd
import pytest

from cascade_workbench import curves, failures, replay
from cascade_workbench import procedures as P
from cascade_workbench import presentation as show
from cascade_workbench import reference as R
from cascade_workbench import replay_checks as K
from cascade_workbench import replay_steps as S
from cascade_workbench.configuration import WorkbenchConfig as W
from cascade_workbench.experiments import Experiments
from cascade_workbench.presentation import running
from cascade_workbench.replay import STEPS, Mismatch, OutOfOrder, Replay, ReplayError

from . import accepted, bench
from .test_experiments import go

ACTIVE = W.reference("opaque")
KEPT = ACTIVE.override(policy=replay.kept_policy(), name="selective reference")
CALLS = ("open", "features", "stage1", "stage2", "stage3", "meta_features", "stage4")
#: What hangs on each step, by the arrows of the notebook. Written down here, and not worked out from the code.
AFTER = dict(models={"features", "stage1", "stage2", "stage3", "inputs", "stage4"}, features={"stage1", "stage2", "stage3", "inputs", "stage4"},
             stage1={"inputs", "stage4"}, stage2={"inputs", "stage4"}, stage3={"inputs", "stage4"}, inputs={"stage4"}, stage4=set())
CALL = dict(zip(STEPS, CALLS))


@pytest.fixture(scope="module")
def world(accepted_run):
    with pytest.MonkeyPatch.context() as mp:
        yield accepted.install(accepted_run, mp)
        accepted_run.leave()


@pytest.fixture(scope="module")
def lab(world, tmp_path_factory):
    return Experiments(tmp_path_factory.mktemp("lab") / "experiments")


def through(run, last="stage4"):
    for call in CALLS[:CALLS.index(last) + 1]:
        getattr(run, call)()
    return run


@pytest.fixture(scope="module")
def done(lab):
    """A run of all five folds with every step and the verification. Tests read it and change nothing in it."""
    run = through(Replay(lab.experiment(ACTIVE)))
    run.verify()
    return run


@pytest.fixture
def run(lab):
    """A run of fold 0 that a test may damage."""
    return Replay(lab.experiment(ACTIVE, fold=0))


# =========================================================================== the computation
def test_every_stage_gives_the_same_bits_as_the_sealed_path_in_every_fold(done):
    from corrected_stage4 import inference
    from cascade_workbench.reproduce import one_job
    seen = 0
    for k in done.folds:
        ref = R.load("corrected_opaque", "development", fold=k).value
        want = inference.infer(one_job(ref["bundle"]), ref["X"])
        found = done.staged(k)
        assert list(done.rows(k).index) == list(want["rows"]) and list(done.refused(k)) == list(ref["refused"])
        for name in set(found) & set(want):
            np.testing.assert_array_equal(found[name], want[name], err_msg=f"fold {k}, {name}")
            seen += 1
        assert {"stage1_proba", "rf_p1", "rf_p2", "stage2_decision", "router_score", "stage3_raw", "stage3_calibrated", "meta", "R.score",
                "action"} <= set(found)
    assert seen >= 5 * 18 and sum(len(done.rows(k)) for k in done.folds) == done.evidence().rows


def test_the_values_are_made_from_the_raw_rows(lab, run):
    """A changed raw value goes through features, stages and the comparison with what is stored. Nothing stored hides it."""
    run.open()
    row = run.rows(0).index[4]
    run._fold[0].X.loc[row, "campaign"] = 30                         # an input of Stages 2 and 3
    with pytest.raises(Mismatch, match=r"features of fold 0 does not repeat the stored result: features2 differs in 2 of .*features3 differs in"):
        run.features()
    fresh, stored = run.failed["fresh"]["features3"], run._fold[0].stored["features3"]
    assert list(np.flatnonzero((fresh != stored).any(axis=1))) == [4] and run.failed["fold"] == 0


def test_the_models_of_a_fold_have_not_seen_its_rows_and_every_fold_has_its_own(done):
    seen = set()
    for k in done.folds:
        network, router, producer, arbiter = done.models(k)
        ids = np.concatenate([np.asarray(router.engineer.reference_.row_ids), np.asarray(producer.serving.pipeline.reference_.row_ids), np.asarray(
            network.feature_state_.serving_builder.reference_.row_ids)])
        assert not np.isin(done.rows(k).index, ids).any() and not np.isin(done.refused(k), ids).any()
        seen.add((id(network), id(router), id(producer), id(arbiter), tuple(sorted(done.receipts(k).values()))))
        assert len(done.receipts(k)) == 4
    assert len(seen) == 5 and len({v for k in done.folds for v in done.receipts(k).values()}) >= 16


def test_no_step_fits_a_model(lab, monkeypatch):
    """Counted at the learners themselves, and not by the meter of the workbench. Only the as-of features fit scalers, as PR 47's always do."""
    import sklearn.ensemble
    import sklearn.isotonic
    import sklearn.linear_model
    import sklearn.neural_network
    import sklearn.preprocessing
    import sklearn.tree
    import xgboost
    fits, scalers = [], []

    def watch(owner, name, into):
        real = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *a, **k: (into.append(f"{owner.__name__}.{name}"), real(*a, **k))[1])
    for owner in (sklearn.ensemble.RandomForestClassifier, sklearn.neural_network.MLPClassifier, sklearn.isotonic.IsotonicRegression,
                  sklearn.linear_model.LogisticRegression, sklearn.tree.DecisionTreeClassifier, xgboost.XGBClassifier):
        watch(owner, "fit", fits)
    watch(sklearn.neural_network.MLPClassifier, "partial_fit", fits)
    watch(xgboost.Booster, "update", fits)
    watch(sklearn.preprocessing.StandardScaler, "fit", scalers)
    run = through(Replay(lab.experiment(ACTIVE, fold=1)))
    run.verify()
    run.explain(3, 1, run.rows(1).index[:5])
    assert fits == [] and (run.work().fits == 0).all() and len(run.work()) == 8
    xgboost.XGBClassifier(n_estimators=1).fit(np.arange(8.).reshape(4, 2), [0, 1, 0, 1])
    assert fits and lab.folder.attempts() == []                      # the watch does notice a fit


def test_a_step_that_fits_is_refused(run, monkeypatch):
    import xgboost
    through(run, "features")
    real = S.stage1

    def learns(bundle, inputs):
        xgboost.XGBClassifier(n_estimators=1).fit(np.arange(8.).reshape(4, 2), [0, 1, 0, 1])
        return real(bundle, inputs)
    monkeypatch.setattr(S, "stage1", learns)
    with pytest.raises(ReplayError, match="this step made 1 fit, and a replay makes none"):
        run.stage1()
    assert "stage1" not in run._parts


def test_one_fold_gives_what_the_same_fold_gives_among_five(done, lab):
    one = through(Replay(lab.experiment(ACTIVE, fold=3)))
    a, b = one.staged(3), done.staged(3)
    assert set(a) == set(b) and all(np.array_equal(a[n], b[n], equal_nan=a[n].dtype.kind == "f") for n in a)
    assert "3 of 3" in one.verify().text and one.where() == "outer rows of fold 3"


def test_values_do_not_depend_on_the_threads_or_the_jobs_around_a_step(done, lab):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(4):
        run = Replay(lab.experiment(ACTIVE, fold=2))
        run.open()
        for forest in run.forests(2):
            assert forest.n_jobs == 1, "a forest that adds its trees in several threads can differ in the last digit"
        for call in CALLS[1:]:
            getattr(run, call)()
    assert all(run.part(p).digests[2] == done.part(p).digests[2] for p in STEPS)


# =========================================================================== order and state
@pytest.mark.parametrize("step", [s for s in STEPS if s != "models"])
def test_a_step_without_its_inputs_says_what_to_run(run, step):
    needed = STEPS[step].reads
    for i, lacking in enumerate(needed):
        run._parts.clear()
        if i:
            through(run, STEPS[needed[i - 1]].call.rstrip("()"))
        with pytest.raises(OutOfOrder) as said:
            getattr(run, STEPS[step].call.rstrip("()"))()
        s = STEPS[lacking]
        assert f"reads {s.what}, and this run has none yet. Run {s.call} (Section {s.section})" in str(said.value)
    for read in (lambda: run.frame(1, 0), lambda: run.output(3, 0), run.table, run.decided, run.verify, lambda: run.choose(0)):
        run._parts.clear()
        with pytest.raises(OutOfOrder):
            read()


def test_a_changed_result_is_refused_until_its_step_is_run_again(run):
    through(run)
    want = run.staged(0)
    held = run._parts["stage1"].arrays[0]
    with pytest.raises(ValueError, match="read-only"):
        held["stage1_flag"][0] ^= True
    held["stage1_proba"] = held["stage1_proba"] + 1e-9               # as if a cell had put something else in its place
    for read in (lambda: run.output(1, 0), lambda: run.table().stage1_proba, lambda: run.evidence(KEPT), run.meta_features, run.verify, lambda: run.output(
            4, 0), lambda: show.ranking(run.evidence(), 1)):
        with pytest.raises(OutOfOrder, match=r"Stage 1, and somebody has changed it in fold 0 since it was computed. Run stage1\(\) \(Section 5\)"):
            read()
    assert "stage1_proba" not in run.table() and "stage3_raw" in run.table(), "Stages 2 and 3 do not hang on it"
    run.stage1()                                                     # the same values again: what came after it still belongs to it
    assert all(np.array_equal(run.staged(0)[n], v, equal_nan=v.dtype.kind == "f") for n, v in want.items())


def test_what_was_made_from_older_values_is_refused(run):
    through(run)
    part = run._parts["stage2"]
    other = {0: dict(part.arrays[0], router_score=part.arrays[0]["router_score"] + .001)}
    run._parts["stage2"] = part._replace(arrays=other, digests={0: replay._digest(other[0])})
    assert run.output(2, 0) is not None                              # the new Stage 2 is sound by itself
    with pytest.raises(OutOfOrder, match=r"the inputs of Stage 4, which was made from other values of Stage 2 than the present ones"):
        run.stage4()
    for read in (lambda: run.evidence(KEPT), lambda: show.changes(run.evidence()), run.verify, lambda: run.table()["stage4_score"]):
        with pytest.raises(OutOfOrder, match="made from other values of Stage 2"):
            read()
    assert run.outdated() == ["the inputs of Stage 4", "Stage 4"] and list(run.work().step) == [
        "The opened rows and models", "The features", "Stage 1", "Stage 2", "Stage 3"]


def test_what_a_reader_gets_is_a_copy(run):
    through(run)
    held = [
        run.rows(0),
        run.output(1, 0),
        run.output(4, 0),
        run.frame(3, 0),
        run.table(),
        run.evidence().frame,
        run.known(2, 0),
        run.refused(0),
        run.sample(3)[0]
    ]
    for a in [v[c].to_numpy() for v in held if isinstance(v, pd.DataFrame) for c in v] + [v for v in held if isinstance(v, np.ndarray)]:
        if a.flags.writeable:                                        # pandas hands out most of them as read-only
            a[:] = a[0]
    for v in held[:5]:
        for c in v:
            v[c] = v[c].iloc[0]
    run.verify()


# =========================================================================== a mismatch
@pytest.mark.parametrize("field, call, off", [("stage1_proba", "stage1", 1e-6), ("rf_p1", "stage2", 1e-6), ("stage3_raw", "stage3", 1e-6), (
    "R.score", "stage4", 1e-6), ("features1", "features", 1e-3), ("meta", "meta_features", 1e-3)])
def test_a_value_that_differs_stops_its_step_and_nothing_stored_takes_its_place(done, run, field, call, off):
    through(run, CALLS[CALLS.index(call) - 1])
    stored = run._fold[0].stored[field] = np.array(run._fold[0].stored[field], order="C")
    stored.reshape(-1)[3] += off
    with pytest.raises(Mismatch, match=rf"of fold 0 does not repeat the stored result: {field} differs in [\d,]+ of [\d,]+ values by up to") as said:
        getattr(run, call)()
    assert "Nothing stored was taken instead" in str(said.value) and "gate status opaque" in str(said.value)
    name = next(n for n, s in STEPS.items() if s.call == f"{call}()")
    assert name not in run._parts and (run.failed["step"], run.failed["fold"]) == (name, 0)
    np.testing.assert_array_equal(run.failed["fresh"][field], done.staged(0)[field])         # what was computed, and not what was stored
    with pytest.raises(OutOfOrder):
        run.part(name)
    row = str(run.rows(0).index[3])
    assert row not in str(said.value), "the message names no row"


def test_a_route_or_a_call_has_no_tolerance_and_a_score_has_the_registered_one(run):
    from corrected_cascade.streams import TOLERANCE
    through(run, "features")
    held = run._fold[0].stored
    held["stage1_proba"] = held["stage1_proba"] + TOLERANCE / 10
    assert "within the registered tolerance" in run.stage1().text and "within the registered tolerance" in run.stage1().only("fields").text
    held["stage2_decision"] = held["stage2_decision"].astype("U9")
    held["stage2_decision"][0] = "uncertain" if held["stage2_decision"][0] != "uncertain" else "pass1"
    with pytest.raises(Mismatch, match="stage2_decision differs in 1 of"):
        run.stage2()


def test_a_stored_field_that_is_gone_is_no_agreement(run):
    through(run, "features")
    del run._fold[0].stored["stage1_flag"]
    with pytest.raises(Mismatch, match="stage1_flag: recomputed, but not part of the registered output"):
        run.stage1()


def test_a_changed_model_shows_and_is_not_covered_up(run):
    through(run, "features")
    run.models(0)[0].scaler.mean_[0] += .5
    with pytest.raises(Mismatch, match="Stage 1 of fold 0 does not repeat the stored result: .*stage1_proba differs in"):
        run.stage1()


# =========================================================================== a step that fails, and what hangs on it
class Broken(RuntimeError):
    """Something that no replay expects."""


@pytest.fixture(scope="module")
def shelf():
    return {}


@pytest.fixture
def whole(lab, shelf):
    """A run of fold 0 with every step and the verification. A test may let a step fail if it puts that right again. If it did not, the next one gets a new
    run."""
    if "run" not in shelf or shelf["run"].outdated() or not shelf["run"].checked:
        shelf["run"] = through(Replay(lab.experiment(ACTIVE, fold=0)))
        shelf["run"].verify()
    return shelf["run"]


@pytest.fixture
def counting(monkeypatch):
    """How often each step computes something, counted at the functions that do it."""
    made = dict.fromkeys(("features", "stage1", "stage2", "stage3", "meta_features", "stage4"), 0)
    for name in made:
        def counted(*args, name=name, real=getattr(S, name)):
            made[name] += 1
            return real(*args)
        monkeypatch.setattr(S, name, counted)
    return made


def stop(run, name, how, monkeypatch, k=0):
    """Let a step fail in fold ``k``: in its comparison, before it has given anything, or in between. Gives a function that puts everything right again."""
    field = dict(features="features1", stage1="stage1_proba", stage2="rf_p1", stage3="stage3_raw", inputs="meta", stage4="R.score")[name]
    if how == "comparison":
        held, right = run._fold[k].stored, run._fold[k].stored[field]
        held[field] = np.array(right, float, order="C")
        held[field].reshape(-1)[3] += 1e-3
        return Mismatch, lambda: held.update({field: right})
    call = CALL[name]
    real, kind = getattr(S, call), dict(error=Broken, memory=MemoryError, stopped=KeyboardInterrupt)[how]

    def fails(*args):
        if (args[1].index if name != "inputs" else args[1])[0] == run._fold[k].X.index[0]:
            raise kind("nothing was computed for customer 4711")
        return real(*args)
    monkeypatch.setattr(S, call, fails)
    return kind, lambda: monkeypatch.setattr(S, call, real)


@pytest.mark.parametrize("how", ["comparison", "error", "memory", "stopped"])
@pytest.mark.parametrize("name", [s for s in STEPS if s != "models"])
def test_a_step_that_fails_has_no_result_and_takes_what_hangs_on_it_along(whole, counting, monkeypatch, name, how):
    """Everything has run. One step is run again and fails, in its comparison or before there is a value. Its earlier result does not come back, whatever was
    made from it is refused, the rest stays, and one successful run of that step is enough to have all of it again."""
    run = whole
    before = {n: run.part(n) for n in STEPS}
    kind, restore = stop(run, name, how, monkeypatch)
    with pytest.raises(kind):
        getattr(run, CALL[name])()
    what, left = STEPS[name].what, set(STEPS) - {name} - AFTER[name]
    for n in STEPS:
        if n in left:
            assert run.part(n) is before[n]
        else:
            with pytest.raises(OutOfOrder, match=re.escape(f"reads {what}, and that has no valid result: its last run ended with a") + r".* in fold 0\. "
                               r"Nothing earlier and nothing stored stands in for it"):
                run.part(n)
    f = run.failed
    assert (f["step"], f["fold"], f["error"]) == (name, 0, kind.__name__) and f["earlier"] is before[name]
    assert ("fresh" in f) == ("block" in f) == (how == "comparison") and ("4711" in f["said"]) == (how != "comparison")
    row = int(run.rows(0).index[0])
    refused = [run.verify, run.decided, lambda: run.output(4, 0), lambda: run.decide(KEPT), lambda: run.evidence(KEPT), lambda: run.table().stage4_score,
               lambda: show.changes(run.evidence()), lambda: show.ranking(run.evidence(), 4), lambda: show.customer(run.evidence(), row),
               lambda: show.contributions(run, 4, row), lambda: show.in_words(run, row), lambda: run.customers(call="positive"), lambda: run.staged(0)]
    refused += [lambda: run.output(int(name[-1]), 0), lambda: run.table()[list(S.COLUMNS[name])[0]]] * (name in S.COLUMNS)
    for read in refused:
        with pytest.raises(OutOfOrder, match=re.escape(f"reads {what}, and that has no valid result")):
            read()
    assert run.checked == {} and set(run.work().step) == {STEPS[n].what[0].upper() + STEPS[n].what[1:] for n in left}
    assert run.outdated() == [STEPS[n].what for n in STEPS if n not in left] and f"Without a valid result: {what}" in repr(run)
    with pytest.raises(OutOfOrder, match="No verification counts"):
        running.compared(run)
    restore()
    counting.update(dict.fromkeys(counting, 0))
    getattr(run, CALL[name])()
    assert {n: v for n, v in counting.items() if v} == {CALL[name]: 1}, "only the step itself is computed again"
    assert run.failed is None and run.outdated() == [] and all(run.part(n).digests == before[n].digests for n in STEPS)
    assert run.checked and "Verification" in list(run.work().step), "the verification was about exactly these values"


def test_a_step_that_fails_in_a_later_fold_keeps_nothing_of_the_folds_before(lab, monkeypatch):
    run = through(Replay(lab.experiment(ACTIVE)))
    kind, restore = stop(run, "stage3", "error", monkeypatch, k=2)
    with pytest.raises(Broken):
        run.stage3()
    assert run.failed["fold"] == 2 and "fresh" not in run.failed
    for k in run.folds:
        with pytest.raises(OutOfOrder, match="Stage 3, and that has no valid result: its last run ended with a Broken in fold 2"):
            run.output(3, k)
    assert "stage3_raw" not in run.table() and "stage2_decision" in run.table() and show.routes(run.evidence()) and show.ranking(run.evidence(), 1)
    restore()
    run.stage3()
    assert run.output(4, 4) is not None


def test_a_step_that_gives_other_values_leaves_what_follows_outdated_until_it_is_made_again(run, monkeypatch):
    """The other way to go on after a failure: the step holds again, with other values. Then nothing that was made from the old ones comes back."""
    from corrected_cascade.streams import TOLERANCE
    through(run)
    old, real = run.part("stage4"), S.stage1
    with monkeypatch.context() as mp:
        mp.setattr(S, "stage1", lambda *a: (_ for _ in ()).throw(Broken("no")))
        with pytest.raises(Broken):
            run.stage1()
    with monkeypatch.context() as mp:                                # values that differ and hold under the registered tolerance
        mp.setattr(S, "stage1", lambda *a: {n: v + TOLERANCE / 10 if n == "stage1_proba" else v for n, v in real(*a).items()})
        run.stage1()
    for step in ("inputs", "stage4"):
        with pytest.raises(OutOfOrder, match="the inputs of Stage 4, which was made from other values of Stage 1"):
            run.part(step)
    run.meta_features()
    run.stage4()
    assert run.part("stage4") is not old and run.failed is None


# =========================================================================== opening anew
def test_a_run_whose_models_cannot_be_opened_again_has_nothing_until_they_are(world, whole, counting):
    run = whole
    before = {n: run.part(n).digests for n in STEPS}
    path = world.root / next(a["path"] for a in world.manifest["systems"]["corrected_opaque"]["artifacts"] if a["name"] == "outer_0.rf_router.router")
    kept = path.with_suffix(".kept")
    shutil.move(path, kept)
    try:
        with pytest.raises(R.MissingArtifact):
            run.open()
        for read in (run.table, run.evidence, run.decided, run.verify, run.features, run.stage1, lambda: run.rows(0), lambda: run.models(0), lambda: run.cuts(
                0), lambda: run.frame(1, 0), lambda: run.output(1, 0), lambda: run.choose(0), lambda: running.opened(run), lambda: show.population(run)):
            with pytest.raises(OutOfOrder, match="the opened rows and models, and that has no valid result: its last run ended with a MissingArtifact in "
                                                 "fold 0"):
                read()
        assert run.failed["step"] == "models" and run.work().empty and run.scope().rows is None and run.checked == {} and len(run.outdated()) == 7
    finally:
        shutil.move(kept, path)
    counting.update(dict.fromkeys(counting, 0))
    run.open()
    assert not any(counting.values()) and {n: run.part(n).digests for n in STEPS} == before and run.checked and run.failed is None


def other(fold, what):
    """An opened fold as it would be with something else in the store: the receipt of one model, its cut, a stored value, or a raw row."""
    kind, _, which = what.partition(" ")
    if kind == "receipt":
        name = list(fold.receipts)[int(which) - 1]
        return fold._replace(receipts={**fold.receipts, name: "0" * 64})
    if kind == "cut":
        models = fold.bundle["models"]
        return fold._replace(bundle=dict(fold.bundle, models=dict(models, reference=dict(models["reference"], cut=models["reference"]["cut"] + 1e-12))))
    if kind == "stored":
        return fold._replace(known={**fold.known, which: "0" * 64})
    X = fold.X.copy()
    X.iloc[0, 0] += 1
    return fold._replace(X=X)


@pytest.mark.parametrize("what, again", [
    ("receipt 1", ["features", "stage1"]), ("receipt 2", ["features", "stage2"]), ("receipt 3", ["features", "stage3"]), ("receipt 4", ["stage4"]),
    ("cut 4", ["stage4"]), ("stored stage1_proba", ["stage1"]), ("stored R.score", ["stage4"]), ("stored features2", ["features"]), ("rows", [
        "features", "stage1", "stage2", "stage3", "stage4"])])
def test_other_models_under_the_same_rows_make_what_stands_on_them_outdated(run, monkeypatch, what, again):
    """The run is opened anew, and one thing in the store is another one, although the raw rows and all values are the same. Every step that uses it is refused
    with what follows, and the others stay."""
    through(run)
    run.verify()
    real = S.accepted_fold
    monkeypatch.setattr(S, "accepted_fold", lambda *a: other(real(*a), what))
    run.open()
    assert run.checked == {}
    for n in STEPS:
        behind = {n, *(m for m in STEPS if n in AFTER[m])}           # the step, and everything before it
        if behind & set(again):
            with pytest.raises(OutOfOrder, match="made from other values of the opened rows and models than the present ones"):
                run.part(n)
        else:
            assert run.part(n)
    if what == "rows":
        return
    if what == "cut 4":                                              # the stored calls belong to the old cut, so the new one is no repeat of them
        with pytest.raises(Mismatch, match="Stage 4 of fold 0 does not repeat the stored result: R.cut differs"):
            run.stage4()
        assert run.outdated() == ["Stage 4"]
        return
    for n in again:                                                  # the same values come out, so nothing else has to be made again
        getattr(run, CALL[n])()
    assert run.outdated() == [] and run.part("stage4") and run.checked == {}, "the verification was about other models"


def test_a_run_belongs_to_one_experiment(run, lab):
    for name in ("x", "folds", "accepted", "failed", "checked", "config"):
        with pytest.raises(AttributeError):
            setattr(run, name, None)
    through(run, "stage1")
    run.x.config = ACTIVE.override(stage3=dict(max_depth=3))         # around the front door: another configuration under the values of this one
    with pytest.raises(OutOfOrder, match="made from other values of the opened rows and models"):
        run.output(1, 0)
    run.x.config = ACTIVE
    assert run.output(1, 0) is not None


# =========================================================================== a verification that fails
def test_a_failed_verification_takes_an_earlier_one_back_and_leaves_the_values_in_doubt(run, monkeypatch):
    through(run)
    assert "Registered comparisons that hold" in run.verify().text and run.checked and run.standing()[0] == "fixture"
    assert run.evidence().labelled and "Verification" in list(run.work().step)
    real = K._step4a
    monkeypatch.setattr(K, "_step4a", lambda *a: {n: v + 1e-12 if n == "opaque.R.score" else v for n, v in real(*a).items()})
    with pytest.raises(Mismatch, match=re.escape('Every comparison is in run.failed["blocks"]')):
        run.verify()
    assert run.checked == {} and "Verification" not in list(run.work().step) and run.failed["step"] == "verify"
    with pytest.raises(OutOfOrder, match="No verification counts"):
        running.compared(run)
    e = run.evidence()
    assert run.standing()[0] == replay.DOUBTED == e.worth and "NOT VERIFIED" in show.routes(e).text and "synthetic fixture" not in show.routes(e).text
    assert not e.labelled and "The last verification of this run failed" in e.why
    with pytest.raises(show.PresentationError, match="The last verification of this run failed"):
        show.ranking(e, 1)
    assert run.output(4, 0) is not None, "the values can be looked at"
    run.open()
    run.stage1()                                                     # the same models and the same values stay in doubt
    assert run.standing()[0] == replay.DOUBTED and not run.evidence().labelled
    monkeypatch.setattr(K, "_step4a", real)
    run.verify()
    assert run.checked and run.failed is None and run.evidence().labelled and run.standing()[0] == "fixture"


@pytest.mark.parametrize("kind", [KeyboardInterrupt, Broken])
def test_a_verification_that_does_not_come_to_its_end_is_none(run, monkeypatch, kind):
    through(run)
    run.verify()
    with monkeypatch.context() as mp:
        mp.setattr(K, "outer", lambda *a: (_ for _ in ()).throw(kind("the disk is gone")))
        with pytest.raises(kind):
            run.verify()
    assert run.checked == {} and (run.failed["step"], run.failed["error"], run.failed["fold"]) == ("verify", kind.__name__, 0)
    assert run.evidence().labelled is (kind is KeyboardInterrupt), "stopping it says nothing about the values, and an error leaves them in doubt"
    run.verify()
    assert run.checked and run.evidence().labelled


def test_the_facts_of_a_failure_travel_with_it_and_the_message_does_not(run, monkeypatch):
    through(run)
    _, restore = stop(run, "stage3", "comparison", monkeypatch)
    with pytest.raises(Mismatch) as said:
        run.stage3()
    f = failures.safe("Mismatch", said.value.facts)
    assert (f["step"], f["fold"], f["category"]) == ("stage3", 0, "does not repeat the stored result")
    assert f["fields"] == [dict(field="stage3_raw", values=len(run.rows(0)), differing=1, largest=1e-3, limit=1e-9)]
    restore()
    run.stage3()
    _, restore = stop(run, "stage4", "error", monkeypatch)
    with pytest.raises(Broken) as said:
        run.stage4()
    f = failures.safe("Broken", said.value.facts)
    assert (f["error"], f["category"], f["step"], f["fold"], f["fields"]) == ("unknown", "another error", "stage4", 0, []) and "4711" not in str(f)
    restore()
    run.stage4()
    real = K._step4a
    monkeypatch.setattr(K, "_step4a", lambda *a: {n: v + 1e-12 if n == "opaque.R.score" else v for n, v in real(*a).items()})
    with pytest.raises(Mismatch) as said:
        run.verify()
    f = failures.safe("Mismatch", said.value.facts)
    assert f["step"] == "verify" and f["fold"] is None and [(v["field"], v["comparison"]) for v in f["fields"]] == [("R.score", K.STEP4A)]


def test_every_field_and_comparison_of_a_verification_has_a_name_that_may_leave(done):
    """A name that is on no list is not repeated outside. So a field of a registered comparison that is missing there would make a failure hard to read."""
    fields = {f["field"] for v in done.checked.values() for b in v for f in b["fields"]} | {
        f["field"] for p in STEPS for b in done.part(p).blocks.values() for f in b["fields"]}
    broken = {u: [dict(b, status="failed", decides=True, fields=[dict(f, status="failed") for f in b["fields"]]) for b in v] for u, v in done.checked.items()}
    assert fields <= failures.fields() and {f["comparison"] for f in K.facts(broken)} <= failures.comparisons() and len(K.facts(broken)) > 150


# =========================================================================== the whole path
def test_verify_makes_every_comparison_that_the_gate_owes(done):
    owed = P_owed(done)
    found = {(u, b["block"]) for u, v in done.checked.items() if u not in ("One call", "Measures") for b in v}
    assert found == owed and len(found) == 5 * 4 + 7
    assert all(b["status"] in ("exact", "tolerance-qualified") for v in done.checked.values() for b in v if b["decides"])
    assert [b["status"] for b in done.checked["One call"]] == ["exact"] * 5
    said = done.evidence()
    from sklearn.metrics import average_precision_score
    recorded = P.pinned("step5b_evaluation")["systems"]["corrected.opaque"]["ranking"]["pooled"]["ap"]
    assert average_precision_score(said.y, said.frame.stage4_score) == pytest.approx(recorded, abs=1e-12)


def P_owed(run):
    from cascade_workbench import reproduce
    from cascade_workbench.replay_checks import REQUEST, STEP4A, STEP4B, TRACE
    owed = reproduce.obligations(R._trust(), "opaque")
    return {(f"Fold {k}", b) for k in run.folds for b in (REQUEST, STEP4B, STEP4A, TRACE)} | {("Policies", b) for b in owed["policies"]}


@pytest.mark.parametrize("break_it, said", [("request", r"Fold 0: outer rows against the sealed request: stage3_raw differs in 1 of"),
                                            ("step4a", r"Fold 0: outer rows against Step 4A, same batch"),
                                            ("measure", r"Measures: ranking of the Stage 1 probability: fold 0: average precision differs"),
                                            ("stage", r"One call: fold 0: .*stage1_proba differs in 1 of")])
def test_verify_finds_what_is_wrong_and_names_it(run, monkeypatch, break_it, said):
    from cascade_workbench import replay_checks as K
    through(run)
    if break_it == "request":
        real = K._request

        def request(*a):
            out = dict(real(*a))
            out["stage3_raw"] = out["stage3_raw"] + np.r_[1e-6, np.zeros(len(out["stage3_raw"]) - 1)]
            return out
        monkeypatch.setattr(K, "_request", request)
    elif break_it == "step4a":
        real = K._step4a
        monkeypatch.setattr(K, "_step4a", lambda *a: {n: v + 1e-12 if n == "opaque.R.score" else v for n, v in real(*a).items()})
    elif break_it == "measure":
        body = copy.deepcopy(P.pinned("step5b_evaluation"))
        body["systems"]["corrected.opaque.stage1"]["ranking"]["folds"][0]["ap"] += 1e-9
        monkeypatch.setattr(P, "pinned", lambda name: body)
    else:
        part = run._parts["stage1"]                                  # a stage that kept other values than its models give, with everything after it remade
        other = {0: dict(part.arrays[0], stage1_proba=part.arrays[0]["stage1_proba"] + np.r_[1e-13, np.zeros(len(run.rows(0)) - 1)])}
        run._parts["stage1"] = part._replace(arrays=other, digests={0: replay._digest(other[0])})
        run.meta_features()
        run.stage4()
    with pytest.raises(Mismatch, match="this run does not repeat PR 47: .*" + said):
        run.verify()
    assert run.failed["step"] == "verify" and any(b["status"] == "failed" for v in run.failed["blocks"].values() for b in v)
    assert run.checked == {} and "Verification" not in list(run.work().step)


def test_the_comparison_record_for_outside_has_no_row_and_no_value_of_one(done):
    import json
    from cascade_workbench import replay_checks as K
    text = json.dumps(K.plain(done.checked))
    assert "row_ids" not in text and "expected" not in text and '"observed' not in text and len(K.plain(done.checked)["Fold 0"]) == 4


# =========================================================================== configurations and policies
def test_what_a_run_cannot_replay_is_refused_with_a_reason(lab):
    for x, said in ((ACTIVE, "needs an experiment and not a WorkbenchConfig"), (lab.experiment(W.reference("glass"), fold=0), "covers the stages of OPAQUE"), (
            lab.experiment(ACTIVE, context="outer_0"), "one context has no Stage 4"), (lab.experiment(ACTIVE.without_stage2(), fold=0) if hasattr(
                ACTIVE, "without_stage2") else ACTIVE, "leaves out Stage 2|not a WorkbenchConfig")):
        with pytest.raises(ReplayError, match=said):
            Replay(x)


def test_an_experiment_without_all_its_models_is_refused_and_the_reference_does_not_stand_in(lab):
    x = lab.experiment(ACTIVE.override(stage3=dict(max_depth=2)), fold=0)
    with pytest.raises(ReplayError, match="has no complete set of models: .* did not run, for example .*The models of the reference are not used in their "
                                          "place"):
        Replay(x)


def test_a_policy_is_applied_with_the_cuts_of_its_own_fold(done):
    from selective5b import selective as F
    selective = ACTIVE.override(policy=replay.kept_policy())
    actions, cuts = done.decided(selective)
    locked = P.registered_lock("opaque", selective.values("policy"))["cuts"]
    for k in done.folds:
        a = done.output(4, k)
        assert cuts[k] == locked[str(k)]
        np.testing.assert_array_equal(actions[k], F.apply_class(a["R.decision"].to_numpy(), (a["R.score"] - .5).abs().to_numpy(), cuts[k]["positive"],
                                                                cuts[k]["negative"]))
    assert len({tuple(c.values()) for c in cuts.values()}) == 5
    native, none = done.decided()
    assert all((native[k] == done.output(4, k)["R.decision"]).all() for k in done.folds) and set(map(str, none.values())) == {"{}"}


def test_a_policy_that_does_not_belong_to_the_run_is_refused(done):
    unlocked = dict(replay.kept_policy(), positive_retention=.77)
    for config, said in ((ACTIVE.override(stage3=dict(max_depth=4)), "differs from this run in Stage 3, and not only in its policy"), (
            ACTIVE.override(policy=unlocked), "PR 47 has locked no cut for this policy"), (
                ACTIVE.override(policy=dict(replay.kept_policy(), ordering="reliability")), "orders calls by the reliability estimate")):
        for ask in (done.decided, done.decide, done.evidence):
            with pytest.raises(ReplayError, match=said):
                ask(config)


def test_labels_come_along_only_for_what_pr47_has_evaluated(done, lab):
    kept, y = ACTIVE.override(policy=replay.kept_policy()), lab.rows().y
    for config in (None, kept):
        e = done.evidence(config)
        assert e.labelled and (e.y == y.loc[e.frame.row].to_numpy()).all()
    other = done.evidence(W.profile("opaque", "balanced"))
    assert not other.labelled and "Another policy is an experiment. OPAQUE balanced is not complete" in other.why and set(other.frame.action) == {-1, 0, 1}


def test_fresh_rows_equal_those_that_the_engine_reads(done, lab):
    """The table of a run against the one that the engine gives for the sealed results, which this module does not use."""
    known = lab.experiment(ACTIVE)
    for k in done.folds:
        a = done.table()
        a, b = a[a.fold == k].set_index("row"), known.table(k)
        assert list(a.index) == list(b.index)
        for c in ("stage2_decision", "stage1_flag", "stage3_flag", "native_call"):
            assert (a[c].to_numpy() == b[c].to_numpy()).all(), c
        for c in ("stage1_proba", "stage3_raw", "stage3_calibrated", "stage4_score", "margin"):
            np.testing.assert_allclose(a[c], b[c], atol=1e-9, rtol=0)


# =========================================================================== an experiment of one's own
@pytest.fixture(scope="module")
def mine(lab):
    """A finished experiment that fits its own Stage 4, with two small parameter sets."""
    sets = [dict(p, n_estimators=n) for p, n in zip(ACTIVE.values("stage4")["proposals"][:2], (20, 30))]
    x = lab.experiment(ACTIVE.override(stage4=dict(proposals=sets, class_cuts=[.3, .5]), name="two small sets"), fold=0)
    assert go(x).data["state"] == "completed"
    return x


def test_an_experiment_is_replayed_with_its_own_models(mine, done):
    run = through(Replay(mine))
    assert not run.accepted and "it is no" not in run.standing()[0]
    table = mine.table(0)
    own, sealed = run.output(4, 0), done.output(4, 0)
    np.testing.assert_allclose(own["R.score"], table.stage4_score, atol=1e-9, rtol=0)
    assert (own["R.decision"] == table.native_call).all() and not np.allclose(own["R.score"], sealed["R.score"]), "its own arbiter, and not the accepted one"
    np.testing.assert_array_equal(run.output(3, 0)["stage3_raw"], done.output(3, 0)["stage3_raw"])
    assert run.receipts(0)["stage4.fold0"] != "sealed" and "experiment of your own" in run.verify().text
    assert "nothing is stored to compare with" in run.features().text or "nothing" in run.features().text
    with pytest.raises(ReplayError, match="no cut was locked for this policy on the calls of this experiment"):
        run.decide(mine.config.override(policy=replay.kept_policy()))


def test_the_labels_of_an_experiment_come_only_after_its_evaluation_and_the_entry_for_curves(mine, lab):
    run = through(Replay(mine))
    assert not run.evidence().labelled and "was not evaluated" in run.evidence().why and "evaluate() comes first, and is counted" in run.evidence().why
    before = lab.counts().data["counts"]["opaque"]["outer_scorings"]
    mine.evaluate(say=lambda line: None)
    assert not run.evidence().labelled
    curves.enter(mine)
    e = run.evidence()
    assert e.labelled and (e.y == lab.rows().y.loc[e.frame.row].to_numpy()).all()
    assert lab.counts().data["counts"]["opaque"]["outer_scorings"] == before + 2


def test_an_experiment_that_was_run_again_does_not_mix_with_an_open_run(lab, monkeypatch):
    """The run has the models and values of one execution. Then the experiment makes its results again. Its cuts, its evaluation and its labels are about the
    new ones, so nothing of the run may be shown beside them until it is opened anew."""
    monkeypatch.setattr(lab, "start", bench.inline)
    x = lab.experiment(ACTIVE.override(stage4=dict(class_cuts=[.4]), policy=dict(replay.kept_policy()), name="another cut"), fold=1)
    go(x)
    run = through(Replay(x))
    x.evaluate(say=lambda line: None)
    curves.enter(x)
    assert run.evidence().labelled and run.decide() and run.verify(), "an evaluation changes no result"
    go(x, fresh=True)
    for read in (lambda: run.output(1, 1), run.evidence, run.decide, run.verify, lambda: run.limits(x.config, 1), lambda: show.choices(run, 4), run.stage4):
        with pytest.raises(OutOfOrder, match=r"belongs to results of .* that are no longer its present ones: it was run again, .*Run open\(\) \(Section 4\)"):
            read()
    assert run.work().empty and run.checked == {}
    run.open()                                                       # the same models, cuts and values came out again, so the stages count as they are
    assert run.part("stage4") and run.decide()
    assert not run.evidence().labelled and "made again after the evaluation" in run.evidence().why


def test_a_damaged_result_of_an_experiment_is_not_replayed(mine, tmp_path, monkeypatch):
    run = through(Replay(mine))
    model = run.models(0)[3]
    monkeypatch.setattr(type(model), "predict_proba", lambda self, X, real=type(model).predict_proba: np.clip(real(self, X) + 1e-3, 0, 1))
    with pytest.raises(Mismatch, match="Stage 4 of fold 0 does not repeat the stored result"):
        run.stage4()


# =========================================================================== missing and altered files
def test_a_missing_or_altered_file_is_named_and_nothing_replaces_it(world, lab, run):
    path = world.root / next(a["path"] for a in world.manifest["systems"]["corrected_opaque"]["artifacts"] if a["name"] == "outer_0.mlp.stage")
    kept = path.with_suffix(".kept")
    shutil.move(path, kept)
    try:
        with pytest.raises(R.MissingArtifact, match="outer_0.mlp.stage"):
            run.open()
        assert not run._parts and not run._fold and run.failed["error"] == "MissingArtifact" and run.failed["fold"] == 0
        path.write_bytes(kept.read_bytes()[:-1] + b"x")
        with pytest.raises(R.AuthenticationError, match="outer_0.mlp.stage"):
            run.open()
        assert not run._parts and run.failed["error"] == "AuthenticationError"
    finally:
        path.unlink(missing_ok=True)
        shutil.move(kept, path)
    assert run.open() and run.failed is None


# =========================================================================== choosing and asking
def test_a_customer_is_chosen_without_looking_at_what_happened(done, lab, monkeypatch):
    chosen = [done.choose(n) for n in range(5)]
    assert len(set(chosen)) == 5 and chosen == [int(v) for v in done.customers()[:5]] and len(done.customers()) == done.evidence().rows
    frame = done.table().set_index("row")
    for route in ("pass1", "pass2", "uncertain"):
        found = done.customers(route=route)
        assert set(found) == set(frame.index[frame.stage2_decision == route]) and len(found)
    kept = ACTIVE.override(policy=replay.kept_policy())
    some = done.customers(fold=2, call="positive", action="abstain", config=kept)
    assert (frame.loc[some].fold == 2).all() and (frame.loc[some].native_call == 1).all() and len(some)
    real = lab.rows()

    class Blind:
        def __getattr__(self, name):
            assert name != "y", "a label was read"
            return getattr(real, name)
    monkeypatch.setattr(lab, "_population", Blind())
    assert [done.choose(n) for n in range(5)] == chosen


def test_a_wrong_question_gets_a_plain_answer(done):
    row = done.choose(0)
    for ask, said in ((lambda: done.choose(-1), "number = -1"), (lambda: done.choose(10 ** 6), "meet these conditions, so use 0 to"), (
            lambda: done.choose(0, route="pass3"), "'pass3': use pass1, pass2 and uncertain"), (lambda: done.choose(0, fold=7), "7: use 0, 1, 2, 3 and 4"), (
                lambda: done.fold_of(-5), "row -5 is none of the scored rows"), (lambda: done.fold_of("4"), "a row id is a whole number"), (
                    lambda: done.frame(5, 0), "name a stage, 1 to 4"), (lambda: done.output(1, 5), "this run has fold 0, 1, 2, 3 and 4"), (
                        lambda: done.known(4, 0), "Stages 1 to 3 have features of their own"), (lambda: done.sample(0), "a whole number above 0"), (
                            lambda: done.explain(1, 0, [row]), "only Stages 3 and 4 are boosted trees")):
        with pytest.raises(ReplayError, match=said):
            ask()
    k = done.fold_of(row)
    assert row in done.rows(k).index and row not in done.rows((k + 1) % 5).index


def test_a_contribution_explains_the_score_that_the_stage_gave(done, run):
    for stage, column in ((3, "stage3_raw"), (4, "R.score")):
        for k in (0, 4):
            rows = done.sample(30)[k]
            found = done.explain(stage, k, rows)
            np.testing.assert_allclose(found.score, done.output(stage, k).loc[rows, column], atol=1e-9, rtol=0)
            np.testing.assert_allclose(1 / (1 + np.exp(-(found.values.sum(axis=1) + found.bias))), found.score, atol=1e-6)
            assert list(found.inputs) == list(done.frame(stage, k))
    through(run)
    run.models(0)[3].get_booster().set_attr(best_iteration="3")      # a model that would now stop after four trees
    with pytest.raises((ReplayError, RuntimeError), match="another score for these rows than the stage gave|do not add up"):
        run.explain(4, 0, run.rows(0).index[:3])


# =========================================================================== somebody new
def test_a_new_customer_goes_through_the_frozen_cascade(world, lab):
    from corrected_stage4.inference import infer
    from cascade_workbench import presentation as show
    frozen = R.load("corrected_opaque", "inference")
    asked = {
        "age": 34, "job": 4, "marital": "single", "education": "university.degree", "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
        "month": "nov", "day_of_week": "thu", "campaign": 1, "previous": 0, "emp.var.rate": -1.1, "cons.price.idx": 93.2, "cons.conf.idx": -40.,
        "euribor3m": 1.3, "nr.employed": 5000.
    }
    new = show.new_row(lab, asked)
    assert list(new) == list(lab.rows().X) and new.index[0] not in lab.rows().X.index and new.contact_day.iloc[0] == lab.rows().X.contact_day.max() + 1
    out = replay.infer(frozen, new)
    want = infer(R.load("corrected_opaque", "inference").value.bundle, new)
    assert out["stage2_decision"][0] == want["stage2_decision"][0] and out["R.score"][0] == pytest.approx(want["R.score"][0], abs=1e-9)
    assert all(np.array_equal(out[n], replay.infer(frozen, new)[n], equal_nan=out[n].dtype.kind == "f") for n in out)
    shown = show.inference(frozen, new, out)
    assert "inference: a frozen cascade scored new raw rows" in shown.text and "It is no result" in shown.text and "None" not in shown.text
    known = lab.rows().X.iloc[[5]]
    with pytest.raises(ReplayError, match="1 row of these belong to the training population"):
        replay.infer(frozen, known)
    held_out = new.set_axis([next(i for i in range(10 ** 6) if i not in lab.rows().X.index)])
    with pytest.raises(R.Unauthorized, match="belong to held-out rows"):
        replay.infer(frozen, held_out)
    with pytest.raises(ReplayError, match="new rows need the frozen cascade"):
        replay.infer(R.load("corrected_opaque", "development", fold=0), new)
    with pytest.raises(show.PresentationError, match="these answers are for other rows"):
        show.inference(frozen, new.set_axis([new.index[0] + 1]), out)
