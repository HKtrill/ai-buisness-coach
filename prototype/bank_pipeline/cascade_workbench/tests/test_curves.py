"""Curves of an evaluated experiment (``curves``): that only a finished evaluation of the present results allows them, that only its rows have labels, that
their use is counted, and that nothing else changes. On the small sealed run of ``sealed``, and on the five folds of ``accepted``. Synthetic: no value is a
result."""
from __future__ import annotations

import contextlib
import json
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from cascade_workbench import curves
from cascade_workbench import experiments as XP
from cascade_workbench import history as H
from cascade_workbench import presentation as show
from cascade_workbench import replay
from cascade_workbench import steps as T
from cascade_workbench.configuration import WorkbenchConfig as W
from cascade_workbench.experiments import Experiments
from cascade_workbench.history import SCORED, ExperimentError

from . import accepted, bench, sealed
from .test_experiments import go

quiet = dict(say=lambda line: None)


@pytest.fixture
def lab(opaque_run, tmp_path):
    with sealed.in_place(opaque_run) as world:
        out = Experiments(tmp_path / "lab", store=world.root, basis=world.basis)
        out.start = bench.inline
        yield out


@pytest.fixture
def x(lab):
    """Another class cut in Stage 4. It needs no fit, and it is an experiment like any other."""
    return lab.experiment(W.reference("opaque").override(stage4=dict(class_cuts=[.35])), fold=0)


@pytest.fixture
def scored(x):
    """The same, run and evaluated."""
    go(x)
    x.evaluate(**quiet)
    return x


def counted(lab):
    found = lab.counts().data["counts"]["opaque"]
    return found["K"], found["outer_scorings"]


def uses(lab):
    return [e for e in lab.folder.entries() if e["kind"] == SCORED]


def refused(x, *words):
    """No way of this module gives a label, and none of them enters anything."""
    before = x.lab.folder.entries()
    y, why = curves.labels(x, x.table(0).index)
    assert y is None and all(w in why for w in words), why
    for call in (curves.evidence, curves.enter, curves.completed):
        with pytest.raises(ExperimentError) as said:
            call(x)
        assert all(w in str(said.value) for w in words), said.value
    assert curves.entered(x) is None and x.lab.folder.entries() == before and not show.read(x).labelled
    return why


# =========================================================================== a finished evaluation allows them
def test_curves_come_after_an_evaluation_and_are_another_use_of_the_labels(lab, x):
    go(x)
    refused(x, "was not evaluated", "evaluate() comes first")
    assert counted(lab) == (0, 0)
    x.evaluate(**quiet)
    assert counted(lab) == (1, 1) and curves.entered(x) is None      # an evaluation alone allows no curve
    e = curves.evidence(x)
    assert counted(lab) == (1, 2), "one more use of outer labels, and the same configuration"
    one, two = uses(lab)
    assert (one["what"], two["what"]) == ("policy", curves.WHAT) and one["policy"] == two["policy"] and two["folds"] == [0]
    assert all(one[n] == two[n] for n in ("attempt", "execution", "arm", "configuration", "specification", "results"))
    before = lab.folder.entries()
    assert (curves.evidence(x).y == e.y).all() and lab.folder.entries() == before, "asked again for the same results: no new entry"
    f, y = x.table(0), lab.rows().y
    np.testing.assert_array_equal(e.y, y.loc[f.index])
    shown = show.ranking(e).frame("summary").set_index("name")
    for name, column in (("Stage 1 probability", "stage1_proba"), ("Stage 3 raw score", "stage3_raw"), ("Stage 4 score", "stage4_score")):
        assert shown.average_precision[name] == pytest.approx(average_precision_score(y.loc[f.index], f[column]), abs=1e-12)
        assert shown.roc_auc[name] == pytest.approx(roc_auc_score(y.loc[f.index], f[column]), abs=1e-12)
    for view in (show.calibration, show.changes, show.routes, show.scores, lambda e: show.stage(e, 4)):
        assert "synthetic fixture" in view(e).text
    stored, native = x.result().data["evaluation"]["folds"]["0"]["native"], f.native_call
    assert show.changes(e).frame("measures").set_index("measure").stage4["precision"] == pytest.approx(stored["precision"], abs=1e-12)
    assert stored["precision"] == pytest.approx(y.loc[f.index][native == 1].mean())


def test_a_finished_evaluation_names_its_entry_its_receipt_and_its_rows(lab, scored):
    done = curves.completed(scored)
    found = scored.work().found["evaluation"]
    assert done.receipt == found.receipt and done.entry == uses(lab)[0] and done.without == ()
    assert list(done.rows) == [0] and (done.ids == scored.table(0).index).all()
    assert done.entry["execution"] == lab.folder.attempt(found.source).start["execution"] and done.entry["specification"] == scored.specification


def test_no_label_is_read_before_the_entry_is_made(lab, scored):
    seen, real = [], T.population

    class Rows:
        def __init__(self, rows):
            self._rows = rows

        def __getattr__(self, name):
            if name == "y":
                seen.append([v["what"] for v in uses(lab)])
            return getattr(self._rows, name)
    with mock.patch.object(XP.T, "population", lambda basis: Rows(real(basis))):
        lab._population = None
        assert curves.labels(scored, scored.table(0).index)[0] is None and not seen, "asking whether there is an entry reads no label"
        curves.evidence(scored)
    assert seen and all(what == ["policy", "curves"] for what in seen)


# =========================================================================== an entry is no evaluation
@contextlib.contextmanager
def breaking(where, kind):
    """The evaluation ends with an error at a place of the engine. The history has its entry by then."""
    def stop(*_, **__):
        raise kind("the evaluation ends here")
    real = T._one
    if where == "before the step":
        with mock.patch.object(T, "_one", lambda run, attempt, name, say: stop() if name == T.EVALUATION else real(run, attempt, name, say)):
            yield
    else:
        with mock.patch.object(T.Steps, "_evaluation", stop):
            yield


@pytest.mark.parametrize("where, kind, state", [
    ("before the step", KeyboardInterrupt, "interrupted"), ("before the step", RuntimeError, "failed"), ("in the step", KeyboardInterrupt, "interrupted"),
    ("in the step", RuntimeError, "failed")])
def test_an_evaluation_that_did_not_finish_allows_nothing_and_stays_counted(lab, x, where, kind, state):
    """The entry is written, and then the evaluation is interrupted or fails. There is no result of it, so there is no curve. The entry counts all the same,
    and the evaluation that goes on is the same one."""
    go(x)
    with breaking(where, kind), pytest.raises(kind) if kind is KeyboardInterrupt else contextlib.nullcontext():
        x.evaluate(**quiet)
    attempt = lab.folder.attempts()[-1]
    assert attempt.state == state and not attempt.evaluated() and T.EVALUATION not in x.work().found
    assert counted(lab) == (1, 1) and [e["what"] for e in uses(lab)] == ["policy"], "counted as before: the entry comes first, and it stays"
    refused(x, "entered in the history and has no valid result", "The entry stays counted, and allows no curve")
    entry = uses(lab)[0]
    lab.folder.score(**{n: entry[n] for n in ("attempt", "execution", "arm", "configuration", "results", "specification", "folds")}, what=curves.WHAT,
                     policy=None)                                    # somebody goes around curves.enter
    refused(x, "has no valid result")
    x.evaluate(retry=bool(attempt.failures()), **quiet)              # it goes on, and the entry that is there counts
    assert [e["what"] for e in uses(lab)] == ["policy", "curves"] and curves.completed(x).entry == entry
    assert (curves.evidence(x).y == lab.rows().y.loc[x.table(0).index]).all() and counted(lab) == (1, 2)


@pytest.mark.parametrize("damage", ["gone", "altered", "cut off"])
def test_a_missing_or_altered_result_of_the_evaluation_takes_the_curves_back(lab, scored, damage):
    curves.evidence(scored)
    assert curves.labels(scored, scored.table(0).index)[0] is not None
    store = lab.folder.attempt(scored.work().found["evaluation"].source).store
    path = store.receipt_path("evaluation")
    kept = path.read_bytes()
    if damage == "gone":
        path.unlink()
    elif damage == "altered":
        body = json.loads(kept)
        body["record"]["folds"]["0"]["native"]["tp"] += 1
        path.write_text(json.dumps(body, indent=1), encoding="utf-8")
    else:
        path.write_bytes(kept[:-20])
    refused(scored, "has no valid result")
    path.write_bytes(kept)
    before = lab.folder.entries()
    assert curves.labels(scored, scored.table(0).index)[0] is not None and curves.evidence(scored).labelled and lab.folder.entries() == before


def test_damaged_results_behind_the_evaluation_take_the_curves_back(lab, scored):
    curves.evidence(scored)
    rows, at = scored.table(0).index, scored.work().found["policy.fold0"]
    held = next(at.store.node_dir("policy.fold0").rglob("*.npz"))
    kept = held.read_bytes()
    held.write_bytes(kept[:100] + bytes([kept[100] ^ 1]) + kept[101:])
    y, why = curves.labels(scored, rows)
    assert y is None and "is not complete: policy.fold0" in why
    with pytest.raises(ExperimentError, match="is not complete"):
        curves.evidence(scored)
    held.write_bytes(kept)
    assert curves.labels(scored, rows)[0] is not None


def test_results_that_were_made_again_need_an_evaluation_of_their_own(lab, scored):
    curves.enter(scored)
    old = scored.work().found["policy.fold0"].receipt
    go(scored, fresh=True)                                           # the same configuration, made again. The rows and the calls are the same
    assert scored.work().found["policy.fold0"].receipt != old and counted(lab) == (1, 2)
    refused(scored, "made again after the evaluation", "evaluate() makes and counts it")
    scored.evaluate(**quiet)
    assert curves.entered(scored) is None and counted(lab) == (1, 3)
    assert curves.evidence(scored).labelled and counted(lab) == (1, 4), "another evaluation and other curves, and still one configuration"


def test_a_repeated_evaluation_is_another_one_and_so_are_its_curves(lab, scored):
    curves.evidence(scored)
    scored.evaluate(fresh=True, **quiet)
    one, two = [e for e in uses(lab) if e["what"] == "policy"]
    assert one["results"] == two["results"] and one["execution"] != two["execution"] and curves.completed(scored).entry == two
    assert curves.entered(scored) is None and "enter(...) enters it" in curves.labels(scored, scored.table(0).index)[1]
    assert curves.enter(scored)["execution"] == two["execution"] and counted(lab) == (1, 4)


def test_an_evaluation_that_the_history_does_not_know_or_of_another_specification_is_refused(lab, scored):
    known = lab.folder.entries()
    with mock.patch.object(H.Folder, "entries", lambda self: [e for e in known if e["kind"] != SCORED]):
        refused(scored, "the history does not know the evaluation")
    other = [dict(e, specification="0" * 64) if e["kind"] == SCORED else e for e in known]
    with mock.patch.object(H.Folder, "entries", lambda self: other):
        refused(scored, "evaluated under another specification")
    assert curves.completed(scored).entry in known


def test_the_reference_and_an_unfinished_experiment_have_no_such_entry(lab, x):
    with pytest.raises(ExperimentError, match="is not complete"):
        curves.evidence(x)
    reference = lab.experiment(W.reference("opaque"), fold=0)
    with pytest.raises(ExperimentError, match="curves of the accepted reference need no entry"):
        curves.evidence(reference)
    assert curves.labels(reference, reference.table(0).index)[0] is None
    assert lab.folder.entries() == [] and show.read(lab.experiment(W.reference("opaque"), fold=0)).labelled


# =========================================================================== the rows that have a label here
def test_some_of_the_evaluated_rows_are_enough_and_come_back_in_the_order_asked(lab, scored):
    curves.enter(scored)
    rows, y = scored.table(0).index, lab.rows().y
    for some in (rows, rows[:1], rows[[7, 3, 5]], rows[::-1], list(map(int, rows[:4])), tuple(rows[2:4]), pd.Series(rows[5:9]), rows.to_numpy(np.int32)):
        found, why = curves.labels(scored, some)
        assert why == "" and found.dtype == np.int8 and list(found) == list(y.loc[list(some)])


def test_rows_that_were_not_evaluated_are_refused(lab, scored):
    """The rows of the other folds, the rows of the fold that no model has scored, and ids that belong to nobody here."""
    curves.enter(scored)
    pop, own = lab.rows(), scored.table(0).index
    fold = pd.Series(np.asarray(pop.fold), index=pop.X.index)
    other, without = fold.index[fold == 1], fold.index[fold == 0].difference(own)
    assert len(other) and len(without), "this world has rows of other folds and rows without enough history"
    nobody = int(pop.X.index.max()) + 1
    for rows, words in ((other, f"{len(other):,} of {len(other):,} rows"), (other, "of folds that this evaluation does not cover"),
                        ([*own, other[0]], f"1 of {len(own) + 1:,} rows"), (without[:1], "1 without enough history"), ([nobody], "none of the training rows"),
                        ([-1], "none of the training rows"), ([own[0], other[0], without[0], nobody], "3 of 4 rows"), (pop.X.index, "does not cover")):
        with pytest.raises(ExperimentError, match="were not evaluated") as said:
            curves.labels(scored, rows)
        assert words in str(said.value)
    text = str(said.value)
    assert not any(str(i) in text.replace(",", "") for i in (nobody, *own[:3])), "counts, and no id of a customer"


@pytest.mark.parametrize("make, words", [
    (lambda r: [r[0], r[1], r[0]], "1 row of 3 are there more than once"), (lambda r: np.repeat(r, 3), "more than once"),
    (lambda r: r.astype(float), "whole number"), (lambda r: [int(r[0]), float(r[1])], "whole number"), (lambda r: r.astype(str), "whole number"),
    (lambda r: [True], "whole number"), (lambda r: [np.bool_(True), int(r[0])], "whole number"), (lambda r: np.array([True, False]), "whole number"),
    (lambda r: [int(r[0]), True], "whole number"), (lambda r: [None], "whole number"), (lambda r: pd.Series([r[0], None], dtype="Int64"), "whole number"),
    (lambda r: [[r[0]], [r[1]]], "whole number"), (lambda r: np.array([[r[0], r[1]]]), "whole number"), (lambda r: [], "no row"),
    (lambda r: [2 ** 70], "too large"), (lambda r: np.array([2 ** 63 + 5], dtype=np.uint64), "too large"), (lambda r: int(r[0]), "name a list of row ids"),
    (lambda r: str(r[0]), "name a list of row ids"), (lambda r: {int(r[0])}, "name a list of row ids"), (lambda r: None, "name a list of row ids")])
def test_an_id_that_is_none_or_that_is_named_twice_is_refused(lab, scored, make, words):
    curves.enter(scored)
    with pytest.raises(ExperimentError, match=words):
        curves.labels(scored, make(scored.table(0).index.to_numpy()))


def test_an_exhibit_gets_labels_only_for_all_evaluated_rows_in_their_order(lab, scored):
    """An exhibit puts labels beside the lines of a table. Another order, or a line too few, would give customers the labels of others."""
    curves.enter(scored)
    rows = scored.table(0).index.to_numpy()
    assert curves.labels(scored, rows, whole=True)[0] is not None
    for wrong in (rows[::-1], rows[:-1], np.r_[rows[1], rows[0], rows[2:]]):
        assert curves.labels(scored, wrong)[0] is not None
        with pytest.raises(ExperimentError, match="not all of the evaluated rows in their stored order"):
            curves.labels(scored, wrong, whole=True)


def test_stored_rows_that_are_not_those_of_the_record_allow_nothing(lab, scored):
    """The rows come from the stored results. If they were others than the record of the evaluation says, nobody could say what was evaluated."""
    curves.enter(scored)
    rows, other = scored.table(0).index, lab.rows().X.index[np.asarray(lab.rows().fold) == 1][:1].to_numpy()
    real = T.Results.load_arrays
    for change in (lambda r: r[:-1], lambda r: np.r_[r[:-1], r[0]], lambda r: np.r_[r[:-1], other]):
        with mock.patch.object(T.Results, "load_arrays", lambda self, name, digest="": dict(real(self, name, digest), rows=change(real(self, name)["rows"]))):
            y, why = curves.labels(scored, rows)
        assert y is None and "scored other rows than those that are stored" in why
    assert curves.labels(scored, rows)[0] is not None


def test_one_context_has_the_labels_of_its_own_block(lab):
    """Stages 1 to 3 on one block. Its evaluation is one of single stages, and its curves are too."""
    x = lab.experiment(W.reference("opaque"), context="outer_0", again="scores")
    go(x)
    x.evaluate(**quiet)
    e, done = curves.evidence(x), curves.completed(x)
    assert [u["what"] for u in uses(lab)] == ["stage diagnostics", "curves"] and list(done.rows) == [0] and done.entry["folds"] == [0]
    assert (e.y == lab.rows().y.loc[e.frame.row]).all() and "native_call" not in e.frame
    assert show.ranking(e).frame("summary").set_index("name").roc_auc["Stage 1 probability"] == pytest.approx(
        x.result().data["evaluation"]["stages"]["stage1"]["roc_auc"], abs=1e-12)
    with pytest.raises(ExperimentError, match="does not cover"):
        curves.labels(x, lab.rows().X.index[np.asarray(lab.rows().fold) == 2])


# =========================================================================== folds without a cut
@pytest.fixture(scope="module")
def mixed(accepted_run, tmp_path_factory):
    """An experiment on all five folds whose policy finds a cut in some of them only. Its class cut is so high that some folds have no positive call on their
    fitting rows, and a share of none is no cut."""
    with pytest.MonkeyPatch.context() as mp:
        accepted.install(accepted_run, mp)
        lab = Experiments(tmp_path_factory.mktemp("mixed") / "experiments")
        lab.start = bench.inline
        x = lab.experiment(W.reference("opaque").override(stage4=dict(class_cuts=[.9]), policy=dict(
            family="class_retention", positive_retention=.65, negative_retention=.8), name="a high cut"))
        go(x)
        x.evaluate(**quiet)
        yield x
        accepted_run.leave()


def test_folds_without_a_cut_are_no_part_of_the_evaluation_and_have_no_curve(mixed):
    lab, stored = mixed.lab, mixed.result().data
    states = {int(k): v["status"] for k, v in stored["folds"].items()}
    inside, out = ([k for k, s in states.items() if (s == "locked") == ok] for ok in (True, False))
    assert inside and out and list(map(int, stored["evaluation"]["infeasible"])) == out and sorted(map(int, stored["evaluation"]["folds"])) == inside
    done = curves.completed(mixed)
    assert (sorted(done.rows), list(done.without)) == (inside, out) and uses(lab)[0]["folds"] == [0, 1, 2, 3, 4]
    e = curves.evidence(mixed)
    assert uses(lab)[-1]["what"] == "curves" and uses(lab)[-1]["folds"] == inside, "the entry names the folds that were evaluated"
    assert e.folds == tuple(inside) and set(e.frame.fold) == set(inside) and not e.complete and f"folds {', '.join(map(str, inside[:-1]))}" in e.population
    np.testing.assert_array_equal(e.y, lab.rows().y.loc[e.frame.row])
    assert not np.isnan(e.actions).any() and e.without_action == {}
    for k in inside:
        assert curves.labels(mixed, mixed.table(k).index[:9])[0] is not None
    for k in out:
        with pytest.raises(ExperimentError, match="where no cut met the policy and nothing was evaluated"):
            curves.labels(mixed, mixed.table(k).index[:9])
    assert show.ranking(e, 4).scope.rows == len(e.frame) < sum(len(mixed.table(k)) for k in range(5))


def test_a_run_of_such_an_experiment_shows_all_folds_without_labels_and_says_where_there_are_some(mixed):
    curves.enter(mixed)
    run = replay.Replay(mixed)
    for call in ("open", "features", "stage1", "stage2", "stage3", "meta_features", "stage4"):
        getattr(run, call)()
    e = run.evidence()
    assert e.folds == (0, 1, 2, 3, 4) and not e.labelled and set(e.without_action) == set(curves.completed(mixed).without)
    assert "curves.evidence(...) has the rows that it covers with their labels" in e.why
    assert show.decisions(e) and show.states(e)
    with pytest.raises(show.PresentationError, match="No cut met the policy in fold"):
        show.ranking(e, 1)


# =========================================================================== nothing else knows of it
def test_nothing_that_identifies_an_experiment_knows_this_module(lab, scored):
    assert not any("curves" in f or "replay" in f or "kernels" in f for f in T.CODE)
    before = scored.specification
    curves.evidence(scored)
    again = lab.experiment(scored.config, fold=0)
    assert again.specification == before and not again.work().todo and again.result().data["evaluation"]
