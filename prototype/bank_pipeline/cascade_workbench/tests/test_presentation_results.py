"""The exhibits of experiments: curves and calibration on labelled rows, one customer through the cascade, and where labels may be used.

Most questions go to two sealed runs, as in ``test_sealed_results``: the small one that PR 47's code makes of synthetic rows, and PR 47's accepted
run where its store is. For the accepted run they check the exhibits of the stored rows against the record that PR 47 made of the same rows.
Elsewhere those cases are skipped and say what is missing. Nothing here is fitted on real rows, evaluated or written into a store."""
from __future__ import annotations

import dataclasses
import json
import re
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from cascade_workbench import experiments as XP
from cascade_workbench import manifest as M
from cascade_workbench import planning as PL
from cascade_workbench import presentation as show
from cascade_workbench import procedures as P
from cascade_workbench import steps as T
from cascade_workbench.configuration import WorkbenchConfig as W
from cascade_workbench.experiments import Experiments
from cascade_workbench.presentation import evidence as E
from cascade_workbench.presentation import exhibits as XH
from cascade_workbench.presentation import measures as D

from . import bench, sealed
from .test_experiments import go
from .test_presentation import unreadable
from .test_sealed_results import ACCEPTED, SMALL, asked

ARMS = ("glass", "opaque")
LABELLED = ("ranking", "calibration", "scores", "routes", "decisions", "changes")


@pytest.fixture(params=ARMS)
def arm(request):
    return request.param


@pytest.fixture(params=(SMALL, ACCEPTED))
def lab(request, arm, tmp_path):
    if request.param == ACCEPTED:
        yield Experiments(tmp_path / "lab")
        return
    with _small(request, arm, tmp_path) as out:
        yield out


@pytest.fixture
def small(request, arm, tmp_path):
    with _small(request, arm, tmp_path) as out:
        yield out


class _small:
    def __init__(self, request, arm, folder):
        self.run, self.folder = request.getfixturevalue(f"{arm}_run"), folder / "lab"

    def __enter__(self):
        self.place = sealed.in_place(self.run)
        world = self.place.__enter__()
        out = Experiments(self.folder, store=world.root, basis=world.basis)
        out.start, out.world = bench.inline, world
        return out

    def __exit__(self, *error):
        return self.place.__exit__(*error)


def reference(lab, arm, **more):
    return asked(lab, W.reference(arm), **{**(dict(fold=0) if lab.synthetic else {}), **more})


def exhibits(x):
    e = show.read(x)
    out = {n: getattr(show, n)(e) for n in LABELLED}
    out.update({f"stage{n}": show.stage(e, n) for n in (1, 2, 3, 4)}, stage1_calibration=show.calibration(e, "stage1"), stage3_scores=show.scores(e, 3),
               curve=show.risk_coverage(e, exploratory=True))
    return out


# =========================================================================== the accepted reference
def test_the_exhibits_of_the_rows_repeat_the_record(lab, arm):
    """Every number is worked out from the stored rows here, and the record holds what PR 47's evaluation got from the same rows."""
    x = reference(lab, arm)
    e, before = show.read(x), lab.folder.entries()
    record = P.pinned("step5b_evaluation")
    assert e.labelled and e.modes == {**{f"stage{n}": E.STORED for n in (1, 2, 3, 4)}, "policy": E.STORED}
    y = lab.rows().y.loc[e.frame.row].to_numpy()
    assert np.array_equal(e.y, y) and (e.rows, e.subscribers) == (len(y), int(y.sum()))
    t = show.ranking(e).frame("summary").set_index("channel")
    from sklearn.metrics import average_precision_score, roc_auc_score
    for name, c in (("stage1", "stage1_proba"), ("stage3_raw", "stage3_raw"), ("stage4", "stage4_score")):
        s = e.frame[c].to_numpy()
        assert (t.average_precision[name], t.roc_auc[name]) == (average_precision_score(y, s), roc_auc_score(y, s))
        if not lab.synthetic:
            known = record["systems"][f"corrected.{arm}{E.RECORDED[name]}"]["ranking"]["pooled"]
            assert (t.average_precision[name], t.roc_auc[name]) == pytest.approx((known["ap"], known["roc_auc"]), abs=1e-12)
    # what is drawn: ascending recall, and steps that take the height of their right end. That is the area which average precision adds up
    left, right = show.ranking(e).figure().axes
    for line, name in zip(right.lines[::2], ("stage1", "stage3_raw", "stage4")):
        recall, precision = line.get_data()
        assert line.get_drawstyle() == "steps-pre" and float((np.diff(recall) * precision[1:]).sum()) == pytest.approx(t.average_precision[name], abs=1e-9)
        assert np.trapezoid(*left.lines[2 * ["stage1", "stage3_raw", "stage4"].index(name)].get_data()[::-1]) == pytest.approx(t.roc_auc[name], abs=1e-9)
    if not lab.synthetic:
        assert e.stagewise["routes"] == record["arms"][arm]["stagewise"]["routes"]
        for name in ("routes", "decisions", "changes"):
            mine, known = getattr(show, name)(e), getattr(show, name)(arm)
            for table in known.tables:
                if table != "checks":
                    pd.testing.assert_frame_equal(mine.frame(table), known.frame(table), rtol=1e-12, atol=1e-12)
        pd.testing.assert_frame_equal(XH.cuts(e), XH.cuts(show.read(arm)), rtol=1e-15)
    assert lab.folder.entries() == before == [] and lab.folder.attempts() == []


def test_rows_and_a_record_of_them_give_the_same_exhibits(small, arm):
    """The two ways into an exhibit, on the same rows: the record is made here with PR 47's functions and in the form of its evaluation."""
    from selective5b import analysis
    from selective5b import selective as F
    e = show.read(reference(small, arm))
    f, y, call = e.frame, e.y, e.frame.native_call.to_numpy(np.int8)
    ranks = {n: D.ranking(y, f[c.column]) for n, c in show.CHANNELS.items()}
    ranked = lambda r: dict(ap=r["average_precision"], roc_auc=r["roc_auc"])
    body = dict(
        population=dict(rows=len(y), positives=int(y.sum()), folds=[1]), ap_intervals={f"corrected.{arm}{E.RECORDED[n]}": [0., 1.] for n in ranks},
        systems={f"corrected.{arm}{E.RECORDED[n]}": dict(ranking=dict(pooled=ranked(r), folds=[ranked(r)])) for n, r in ranks.items()},
        arms={arm: dict(policies=dict(native=dict(status="native", pooled=F.point(y, call, call))), stagewise=analysis.stagewise(y, f.fold.to_numpy(), dict(
            route=f.stage2_decision, s1flag=f.stage1_flag, s3flag=f.stage3_flag, d=f.native_call), None))})
    known = E.Evidence(arm, e.title, (0,), worth=e.worth, recorded=json.loads(json.dumps(body)), modes=e.modes, population=e.population)
    with mock.patch.object(XH, "cuts", lambda _, cuts=XH.cuts(e): cuts):
        for name in ("routes", "decisions", "changes", "ranking"):
            mine, other = getattr(show, name)(e), getattr(show, name)(known)
            for table in set(mine.tables) & set(other.tables) - {"checks"}:
                a, b = mine.frame(table), other.frame(table)
                shared = [c for c in a if c in b]
                assert len(shared) == len(b.columns) if name != "ranking" else len(shared) >= 4
                pd.testing.assert_frame_equal(a[shared], b[shared], rtol=1e-12, atol=1e-12)
            assert name == "ranking" or set(mine.tables) == set(other.tables) and mine.shown == other.shown and mine.scope == other.scope


def test_every_figure_of_an_experiment_can_be_read(lab, arm):
    for name, e in exhibits(reference(lab, arm)).items():
        assert e.text and e.html() and (e._draw is None or not unreadable(e.figure())), name


def test_calls_and_routes_agree_with_the_scores_and_the_cuts(lab, arm):
    """The cut that a figure shows is the cut that the calls were made with."""
    e = show.read(reference(lab, arm))
    f, cuts = e.frame, XH.cuts(e).pivot(index="fold", columns="channel", values="cut")
    at = lambda name: cuts[name].loc[f.fold].to_numpy()
    assert np.array_equal(f.stage1_flag, f.stage1_proba >= at("stage1")) and np.array_equal(f.stage3_flag, f.stage3_raw >= at("stage3_raw"))
    score = f.stage4_score.to_numpy()
    assert np.array_equal(f.native_call.astype(bool), score > 0 if arm == "glass" else score >= at("stage4"))


def test_the_panels_agree_with_the_diagnostics_of_the_engine(small, arm):
    """``steps.diagnostics`` is what ``evaluate`` stores. It has code of its own."""
    e = show.read(reference(small, arm))
    want = T.diagnostics(e.y, {c: e.frame[c].to_numpy() for c in e.frame if c not in ("fold", "row")})
    t = show.ranking(e).frame("summary").set_index("channel")
    for stage, name in (("stage1", "stage1"), ("stage3", "stage3_raw")):
        assert [t.loc[name, k] for k in ("average_precision", "roc_auc", "precision", "effective_recall")] == pytest.approx(
            [want[stage][k] for k in ("average_precision", "roc_auc", "precision_at_cut", "recall_at_cut")])
        assert show.calibration(e, stage).frame("summary").log_loss[0] == pytest.approx(want[stage]["log_loss"])
    r = show.routes(e).frame("routes").set_index("route")
    assert {k: (int(v.rows), int(v.subscribers)) for k, v in r.iterrows()} == {k: (v["rows"], v["subscribers"]) for k, v in want["stage2"].items()}


def test_raw_and_calibrated_scores_are_two_things(small, arm):
    e = show.read(reference(small, arm))
    both = show.ranking(e, ["stage3_raw", "stage3"]).frame("summary")
    assert both.name.tolist() == ["Stage 3 raw score", "Stage 3 probability"]
    assert both.precision.notna().tolist() == both.positive_calls.notna().tolist() == [True, False], "Stage 3 calls on its raw score alone"
    assert not unreadable(show.ranking(e, ["stage3_raw", "stage3"]).figure())
    c = show.calibration(e)
    assert "cut is not on this scale" in " ".join(c.notes) and not len(c.frame("cuts"))
    assert c.frame("summary").mean_probability[0] == pytest.approx(e.frame.stage3_calibrated.mean()) and c.frame("bins").rows.sum() == e.rows
    with pytest.raises(show.PresentationError, match="no probability"):
        show.calibration(e, "stage3_raw")


def test_the_map_of_the_stage_3_probability_is_the_recorded_one(arm):
    """Whether the isotonic map was applied is a fact of each fit. The record of the small run leaves it out, so this asks the real one."""
    kind, nodes = dict(glass="ebm_producer", opaque="xgb_producer")[arm], PL.seal()["nodes"]
    found = [nodes[f"outer_{k}.{kind}"]["calibration"]["calibration"] for k in range(5)]
    steps = [dict(step=f"outer_{k}.{kind}", facts=dict(calibration=c)) for k, c in enumerate(found)]
    e = SimpleNamespace(arm=arm, folds=tuple(range(5)), x=SimpleNamespace(stage=lambda n: SimpleNamespace(data=dict(steps=steps))))
    said = XH._calibrated(e)
    assert said.startswith(" Map in these folds: ") and all(c in said for c in found)


def test_pooled_folds_are_ranked_together_and_cuts_are_never_averaged(small, arm):
    """Five folds with cuts of their own, made from the one of the small run. The real five are in the accepted case above."""
    one = show.read(reference(small, arm))
    frame = pd.concat([one.frame.assign(fold=k, row=one.frame.row + k * 10**6, stage1_proba=lambda f: f.stage1_proba * (1 - k / 50)) for k in range(5)],
                      ignore_index=True)
    five = E.Evidence(arm, "Five folds", range(5), x=one.x, frame=frame, y=np.tile(one.y, 5), worth="fixture", result=one.result, modes=one.modes,
                      population="outer rows of all 5 folds")
    cuts = pd.concat([XH.cuts(one).assign(fold=k, cut=lambda c: c.cut + k / 100) for k in range(5)], ignore_index=True)
    with mock.patch.object(XH, "cuts", lambda e: cuts), mock.patch.object(XH, "_calibrated", lambda e: ""):
        made = [show.ranking(five), show.calibration(five), show.scores(five), show.routes(five), show.decisions(five), show.changes(five)]
        assert not [w for e in made for w in unreadable(e.figure())]
    from sklearn.metrics import average_precision_score
    assert made[0].frame("summary").average_precision[0] == average_precision_score(five.y, frame.stage1_proba)
    assert "Pooled: the scores of all folds" in " ".join(made[0].notes) and len(made[0].frame("cuts")) == 15
    assert made[3].frame("routes").rows.sum() == 5 * one.rows and any("cuts of the folds" in t.get_text() for t in made[2].figure().legends[0].get_texts())


# =========================================================================== where labels may be used
def test_labels_are_read_for_the_accepted_reference_alone(small, arm):
    """A change of the policy, a change of a stage and a refit of the reference are experiments. Only ``evaluate`` scores those, and it counts."""
    reads = []
    real = T.population

    class Rows:
        def __init__(self, rows):
            self._rows = rows

        def __getattr__(self, name):
            reads.extend([1] * (name == "y"))
            return getattr(self._rows, name)
    with mock.patch.object(XP.T, "population", lambda basis: Rows(real(basis))):
        x = small.experiment(W.profile(arm, "balanced"), fold=0)
        go(x)
        reads.clear()
        small._population, before = None, small.folder.entries()
        e = show.read(x)
        assert not e.labelled and e.y is None and "evaluate() makes and counts" in e.why
        for what in (show.ranking, show.calibration, lambda e: show.risk_coverage(e, exploratory=True)):
            with pytest.raises(show.PresentationError, match="needs? the labels of the outer rows"):
                what(e)
        with pytest.raises(show.PresentationError, match=r"There is no measure of .* Measures need evaluate\(\)"):
            show.risk_coverage(e)
        with pytest.raises(show.PresentationError, match="needs the labels"):
            show.customer(e, int(e.frame.row[0]), outcome=True)
        for name in ("routes", "decisions", "changes", "scores"):
            body = getattr(show, name)(e)
            assert not {c for t in body.tables for c in body.frame(t)} & {"subscribers", "subscriber_rate", "true_positives", "tp", "precision"}, name
            assert not unreadable(body.figure())
        assert "needs evaluate()" in show.stage(e, 1).text and not reads
        assert show.read(small.experiment(W.reference(arm), fold=0)).labelled and reads, "the accepted reference, whose evaluation is on record"
    assert small.folder.entries() == before and small.counts().data["counts"][arm]["K"] == 0, "nothing was scored, so nothing is counted"


def test_an_evaluated_experiment_shows_what_evaluate_stored(small, arm):
    x = small.experiment(W.profile(arm, "balanced"), fold=0)
    go(x)
    x.evaluate(say=lambda line: None)
    entries, attempts = len(small.folder.entries()), len(small.folder.attempts())
    e = show.read(x)
    stored = x.result().data["evaluation"]["folds"]["0"]
    m = show.decisions(e).frame("measures").set_index("measure")
    assert not e.labelled and entries and m.final["coverage"] == stored["policy"]["coverage"] < 1 == m.native["coverage"]
    assert m.final["precision"] == pytest.approx(stored["policy"]["precision"])
    points = show.risk_coverage(e).frame("points").set_index("look")
    assert points.coverage["own"] == stored["policy"]["coverage"] and points.selective_risk["native"] == stored["native"]["selective_risk"]
    assert (len(small.folder.entries()), len(small.folder.attempts())) == (entries, attempts), "looking adds no scoring and no attempt"


def test_the_lines_beside_an_experiment_are_said_to_be_the_references(small, arm):
    """On real rows the record of the accepted reference gives the background. It belongs to other models if a stage was fitted again."""
    x = small.experiment(W.profile(arm, "balanced"), fold=0)
    go(x)
    x.evaluate(say=lambda line: None)
    record = json.loads((M.BANK / M.PR47 / "c5_20261214_164848" / "step5b_evaluation.json").read_text(encoding="utf-8"))
    with mock.patch.object(XH, "_record_of", lambda e: record):
        e, own = show.risk_coverage(x), show.risk_coverage(show.read(small.experiment(W.reference(arm), fold=0)))
    said = "are those of the accepted reference, as PR 47 scored them"
    assert said in " ".join(e.notes) and said not in " ".join(own.notes)
    assert {"own", "native"} <= set(e.frame("points").look) and set(e.frame("curves").look) == {"margin", "reliability"} and not unreadable(e.figure())


def test_scores_that_were_made_again_need_to_be_the_accepted_ones(small, arm):
    x = small.experiment(W.reference(arm), context="outer_0", again="scores")
    go(x)
    e = show.read(x)
    assert e.labelled and e.modes["stage1"] == E.REPLAY and "replay: stored models scored these rows again" in show.ranking(e).text.replace("\n  ", " ")
    assert "stage4" not in e.modes
    for what in (show.decisions, show.changes, show.risk_coverage, lambda e: show.stage(e, 4), lambda e: show.ranking(e, 4), show.scores):
        with pytest.raises(show.PresentationError, match="one context has no Stage 4"):
            what(e)
    from corrected_cascade.streams import TOLERANCE
    real = E._tables
    for column, move, labelled in (("stage1_proba", TOLERANCE / 2, True), ("stage1_proba", 1e-6, False), ("stage2_decision", None, False)):
        def moved(y, folds, single):
            tables = real(y, folds, single)
            if single:
                t = tables[0].copy()
                t[column] = t[column] + move if move else np.roll(t[column].to_numpy(), 1)
                tables = [t]
            return tables
        with mock.patch.object(E, "_tables", moved):
            again = show.read(x)
        assert again.labelled == labelled and (labelled or f"do not repeat the accepted ones: {column} differs" in again.why)


# =========================================================================== one customer
def test_a_customer_is_followed_from_the_raw_row_to_the_final_action(lab, arm):
    x = reference(lab, arm)
    e = show.read(x)
    f = e.frame
    for route in ("pass1", "pass2", "uncertain"):
        some = f[f.stage2_decision == route]
        if not len(some):
            continue
        r = some.iloc[len(some) // 2]
        c = show.customer(e, int(r.row), outcome=True)
        path = c.frame("path").set_index("what").value
        assert path["probability"].iloc[0] == r.stage1_proba and path["raw score"] == r.stage3_raw
        steps = c.frame("path")
        assert steps.outcome.iloc[-1] == "final action: " + E.ACTIONS[int(r.action)] and f"fold {int(r.fold)}" in c.scope.population
        said = " ".join(steps[steps.step.str.startswith("Stage 2")].outcome)
        assert dict(pass1="leans negative", pass2="leans positive", uncertain="uncertain")[route] in said
        assert len(c.frame("features")) == 3 + 29 + 13 and len(c.frame("inputs")) == lab.rows().X.shape[1] and not unreadable(c.figure())
        assert c.frame("outcome").value[0] == ("subscribed" if lab.rows().y.loc[r.row] else "did not subscribe")
        assert "outcome" not in show.customer(e, int(r.row)).tables, "what happened is no part of the decision, and has to be asked for"
        (_glass if arm == "glass" else _opaque)(c, r, route)
    with pytest.raises(show.PresentationError, match="none of the"):
        show.customer(e, -5)
    assert lab.folder.entries() == lab.folder.attempts() == []


def _glass(c, r, route):
    """The terms are exact. They are worked out again from the stored model: weight times confidence, with the sign of the vote."""
    votes, ebm = c.frame("contributions"), c.frame("ebm_terms")
    assert votes.value.sum() == pytest.approx(r.stage4_score, abs=1e-9) and (route == "uncertain") == (votes.value[2] == 0)
    raw = 1 / (1 + np.exp(-ebm.value.sum()))
    assert raw == pytest.approx(r.stage3_raw, abs=1e-9), "base value and terms add up to the log-odds of the raw score"
    assert "exact" in " ".join(c.notes) and "not why the customer decided" in " ".join(c.notes)


def _opaque(c, r, route):
    assert "contributions" not in c.tables and "No contribution of a single input is stated" in " ".join(c.notes)
    seen = c.frame("stage4_inputs").set_index("input").value
    assert (seen["Stage 1 probability"], seen["Stage 3 probability"]) == pytest.approx((r.stage1_proba, r.stage3_calibrated), abs=1e-12)
    assert (seen["Router uncertain"], seen["Routed by Pass 1"], seen["Routed by Pass 2"]) == (route == "uncertain", route == "pass1", route == "pass2")


def test_an_abstention_is_shown_as_the_policys_and_not_as_a_route(small, arm):
    x = small.experiment(W.profile(arm, "balanced"), fold=0)
    go(x)
    t = x.table(0)
    held = t.index[t.action == -1]
    assert len(held) and set(t.stage2_decision[held]) - {"uncertain"}, "rows with a clear route abstain too"
    c = show.customer(x, int(held[0]))
    last = c.frame("path").iloc[-1]
    side = "positive" if t.native_call[held[0]] else "negative"
    cut = x.result().data["folds"]["0"]["cuts"][side]
    assert (last.step, last.outcome) == ("Policy", "final action: abstain") and f"a {side} call is kept at" in last.rule
    assert last.value == t.margin[held[0]] < cut
    assert "the policy abstains" in c.title and not unreadable(c.figure())
    if arm == "glass":
        assert last.value == pytest.approx(abs(t.stage4_score[held[0]]) / 2), "the ordering lies on the scale from 0 to 1, as the exhibit says"


def test_a_trace_that_gives_another_result_is_not_shown(small, arm):
    e = show.read(reference(small, arm))
    row = int(e.frame.row[0])
    assert show.customer(e, row).tables
    for column, value in (("stage1_proba", e.frame.stage1_proba + 1e-6), ("stage4_score", e.frame.stage4_score - 1e-6), (
            "native_call", 1 - e.frame.native_call)):
        other = E.Evidence(arm, e.title, e.folds, x=e.x, frame=e.frame.assign(**{column: value}), y=e.y, modes=e.modes, result=e.result)
        with pytest.raises(show.PresentationError, match=f"give another {column} than the stored scores"):
            show.customer(other, row)


# =========================================================================== the router, the work, and the same numbers again
def test_the_router_is_shown_as_it_decides(small, arm):
    e = show.read(reference(small, arm))
    r, router = show.router(e), e.x.load(f"outer_0.{dict(glass='glass_router', opaque='rf_router')[arm]}", "router").router
    if arm == "opaque":
        assert r.frame("bands").cut.tolist() == [router.thresholds_.t1, router.thresholds_.t2] and not unreadable(r.figure())
        assert not (r.frame("bands").right < r.frame("bands").least).any(), "the chosen band keeps its requirement"
        return
    rules = r.frame("rules")
    assert len(rules) == len(router.pass1_rules) + len(router.pass2_rules) and rules.number.tolist() == list(range(1, len(rules) + 1))
    # the listed rules, tried in this order by this test, give the stored routes
    bins = _bins(e)
    wanted = [[p.split(" = ") for p in c.split(" and ")] for c in rules.conditions]
    for i, row in enumerate(e.frame.row.head(40)):
        hit = next((s for s, c in zip(rules.step, wanted) if all(bins[k].loc[row] == int(v) for k, v in c)), None)
        assert {"Pass 1": "pass1", "Pass 2": "pass2", None: "uncertain"}[hit] == e.frame.stage2_decision[i], row


def _bins(e):
    rows = [int(r) for r in e.frame.row.head(40)]
    found = {r: show.customer(e, r).frame("features") for r in rows}
    return pd.DataFrame({r: f[f.stage == "Stage 2"].set_index("feature").value for r, f in found.items()}).T


def test_fits_and_time_are_those_of_the_records(small, arm):
    x = small.experiment(W.reference(arm).override(stage1=dict(threshold_beta=1.5)), context="outer_0")
    planned = show.cost(x)
    assert planned.frame("stages").fits_made.sum() == 0 and planned.frame("stages").measured_seconds.isna().all()
    go(x, "stage1")
    e, work = show.cost(x), x.work()
    t, (name,) = e.frame("stages").set_index("stage"), [n for n in x.blueprint.actions if T.group(n) == "stage1"]
    done = work.found[name].verify(name)["record"]
    assert t.fits_made["Stage 1"] == t.fits_planned["Stage 1"] == sum(done["fits"].values()) > 0 and t.measured_seconds["Stage 1"] == done["seconds"] > 0
    assert t.fits_made[["Stage 3", "Scoring"]].sum() == 0 and np.isnan(t.measured_seconds["Stage 3"]) and not unreadable(e.figure())
    with pytest.raises(show.PresentationError, match="did not run yet. settings\\(\\) and cost\\(\\) show the plan before a run"):
        show.read(x)
    assert {"measured_seconds", "peak_memory_mb"} <= set(e.metadata()["tables"]["stages"]["columns"])
    assert "measured_seconds" not in json.dumps(e.scientific())


def test_a_second_run_gives_the_same_scientific_numbers(small, arm, tmp_path):
    """Two folders, two attempts, other times. ``scientific`` agrees value by value, and what may differ is metadata."""
    records = []
    for i in range(2):
        lab = Experiments(tmp_path / f"run {i}", store=small.world.root, basis=small.world.basis)
        lab.start = bench.inline
        x = lab.experiment(W.profile(arm, "balanced"), fold=0)
        go(x)
        x.evaluate(say=lambda line: None)
        e = show.read(x)
        made = [show.routes(e), show.decisions(e), show.changes(e), show.risk_coverage(e), show.scores(e), show.cost(e), show.stage(e, 4),
                show.customer(e, int(e.frame.row[3])), show.settings(x)]
        records.append(json.loads(json.dumps(show.collect(made))))
        attempts = [a.id for a in x.attempts()]
        body = json.dumps(records[-1]["scientific"])
        assert attempts and str(tmp_path) not in body and not any(a in body for a in attempts)
    assert show.differences(*records) == [] and records[0]["sha256"] == records[1]["sha256"]
    assert set(records[0]["metadata"]["cost"]["tables"]["stages"]["columns"]) == {"measured_seconds", "peak_memory_mb"}


def test_without_a_router_every_row_counts_as_uncertain_and_no_pass_is_drawn():
    """The plan and the diagram of such a cascade. Its models would have to be fitted, which ``test_training`` does."""
    config = W.reference("opaque").bypass_stage2()
    assert PL.resolve(config).needs_fit and show.settings(config).frame("stages").set_index("stage").fits["Stage 3"] > 0


@pytest.mark.parametrize("case", ("nobody subscribed", "everybody subscribed", "one row", "one route"))
def test_an_odd_population_is_said_to_be_one(small, arm, case):
    """Undefined stays undefined up to the figure, and an empty route or bin is drawn as empty."""
    one = show.read(reference(small, arm))
    f, y = one.frame, one.y
    keep = f.stage2_decision == "pass1" if case == "one route" else f.index < 1 if case == "one row" else f.index >= 0
    f, y = f[keep].reset_index(drop=True), dict([("nobody subscribed", y * 0), ("everybody subscribed", y * 0 + 1)]).get(case, y)[keep]
    e = E.Evidence(arm, "An odd population", (0,), x=one.x, frame=f, y=y, worth="fixture", result=one.result, modes=one.modes, population="some rows")
    made = dict(ranking=show.ranking(e), calibration=show.calibration(e), scores=show.scores(e), routes=show.routes(e), decisions=show.decisions(e),
                changes=show.changes(e), curve=show.risk_coverage(e, exploratory=True), stage=show.stage(e, 4))
    for name, x in made.items():
        assert x.text and x.html() and (x._draw is None or not unreadable(x.figure())), name
    summary = made["ranking"].frame("summary")
    if case != "one route":
        assert summary.roc_auc.isna().all() and "undefined" in made["ranking"].text
        both = case == "nobody subscribed" or case == "one row" and not y.sum()
        assert ("ROC AUC and average precision are undefined: " if both else "ROC AUC is undefined: only") in " ".join(made["ranking"].notes)
        assert summary.average_precision.isna().all() if both else summary.average_precision.tolist() == pytest.approx([1.] * len(summary))
        assert not len(made["ranking"].frame("roc")) and "undefined" in made["stage"].text
    else:
        r = made["routes"].frame("routes").set_index("route")
        assert r.rows["pass1"] == len(f) and r.subscriber_rate[["pass2", "uncertain"]].isna().all() and "undefined" in made["routes"].text


# =========================================================================== corrections of the independent review
def undefined_words(x):
    """Every word a reader sees of an exhibit: text, page and figure."""
    from .test_presentation import texts
    said = " ".join([x.text, x.html(), *(x.only(t).text for t in x.tables), *([t for t, _ in texts(x.figure())] if x._draw else [])])
    return [w for w in re.findall(r"[\w%.-]+", said) if w.strip("%.-").lower() in ("nan", "nat", "none%", "inf")]


@pytest.mark.parametrize("empty", ("pass1", "pass2", "both"))
def test_an_empty_pass_is_explained_and_never_shown_as_a_number(small, arm, empty):
    one = show.read(reference(small, arm))
    gone = ("pass1", "pass2") if empty == "both" else (empty,)
    f = one.frame.assign(stage2_decision=lambda f: f.stage2_decision.where(~f.stage2_decision.isin(gone), "uncertain"))
    e = E.Evidence(arm, "An empty pass", (0,), x=one.x, frame=f, y=one.y, worth="fixture", result=one.result, modes=one.modes, population="some rows")
    routes, stage = show.routes(e), show.stage(e, 2)
    quality = stage.frame("summary").set_index("what").value["Quality"]
    m = routes.frame("measures").set_index("measure").value
    for r, name, key, measure in (("pass1", "Pass 1", "pass1_npv", "NPV"), ("pass2", "Pass 2", "pass2_precision", "precision")):
        said = f"{name} took no row, so its {measure} is undefined"
        assert (said in quality) == (said + "." in routes.notes) == np.isnan(m[key]) == (r in gone)
        assert (f"{name} {measure} {m[key]:.1%}" in quality) == (r not in gone)
    for x in (routes, stage, show.decisions(e), show.changes(e)):
        assert not undefined_words(x) and (x._draw is None or not unreadable(x.figure()))


@pytest.mark.parametrize("case", ("nobody subscribed", "everybody subscribed", "no positive call"))
def test_an_undefined_measure_is_named_in_every_exhibit(small, arm, case):
    one = show.read(reference(small, arm))
    f, y = one.frame, one.y if case == "no positive call" else one.y * 0 + (case == "everybody subscribed")
    if case == "no positive call":
        f = f.assign(stage1_flag=False, stage3_flag=False, native_call=0, action=0)
    e = E.Evidence(arm, "An odd population", (0,), x=one.x, frame=f, y=y, worth="fixture", result=one.result, modes=one.modes, population="some rows")
    made = [show.ranking(e), show.calibration(e), show.calibration(e, 1), show.scores(e), show.routes(e), show.decisions(e), show.changes(e),
            *(show.stage(e, n) for n in (1, 2, 3, 4))]
    assert not [w for x in made for w in undefined_words(x)]
    calls = show.stage(e, 4).frame("summary").set_index("what").value["Calls"]
    assert ("Nobody subscribed, so recall is undefined" in calls) == (case == "nobody subscribed")
    assert ("No positive call, so its precision is undefined" in calls) == (case == "no positive call")


# ----------------------------------------------------------------------------------------------- one choice of folds, one population
@pytest.mark.parametrize("folds, words", (
    ([0, 0, 0, 0, 0], "fold 0 is named more than once"), ([0, 0], "fold 0 is named more than once"), ([], "folds is empty"), ((), "folds is empty"),
    (True, "True is no fold"), ([False], "False is no fold"), ([0.], "0.0 is no fold"), (["0"], "'0' is no fold"), ([None], "None is no fold"), (
        "0", "name one fold, or a list of folds"), ({0: 1}, "name one fold, or a list"), (0., "name one fold, or a list"), (7, "this experiment has 0"), (
            [0, 1], "this experiment has 0"), (-1, "this experiment has 0"), (np.zeros((1, 1), int), "name one fold, or a list")), ids=repr)
def test_a_choice_of_folds_that_is_none_is_refused(small, arm, folds, words):
    """The finding of the review: five times fold 0 used to be shown as all five folds, with five times its rows."""
    x = reference(small, arm)
    with pytest.raises(show.PresentationError, match=words):
        show.read(x, folds=folds)


def test_a_valid_choice_of_folds_is_taken_as_it_is(small, arm, monkeypatch):
    """Five folds here are the one of the small run under other row ids, so that every choice can be asked for."""
    x = reference(small, arm)
    table, plan = E._tables(x, (0,), False)[0], x.plan
    monkeypatch.setattr(E, "_tables", lambda x, folds, single: [table.set_axis(pd.Index(table.index + k * 10**6, name="row")) for k in folds])
    monkeypatch.setattr(E, "_labels", lambda *a: (None, "no labels in this test"))
    monkeypatch.setattr(E, "_mode", lambda *a: E.STORED)
    five = SimpleNamespace(**{n: getattr(plan, n) for n in ("scope", "contexts", "needs_fit")}, folds={k: "reuse" for k in range(5)})
    monkeypatch.setattr(type(x), "plan", property(lambda self: five), raising=False) if isinstance(getattr(type(x), "plan", None), property) else setattr(
        x, "plan", five)
    n = len(table)
    for folds, where in ((3, "fold 3"), ([3], "fold 3"), (np.int64(3), "fold 3"), ([4, 1], "folds 4 and 1"), ((0, 1, 2, 3), "folds 0, 1, 2 and 3"), (
            range(5), "all 5 folds"), ([4, 3, 2, 1, 0], "all 5 folds"), (None, "all 5 folds")):
        e, where = show.read(x, folds=folds), f"outer rows of {where}"
        many = 5 if folds is None else np.size(folds) if not isinstance(folds, range) else len(folds)
        assert (e.population, e.rows, e.complete) == (where, many * n, many == 5) and set(e.frame.fold) == set(e.folds) and e.frame.row.is_unique
    setattr(x, "plan", plan)


def test_evidence_with_a_row_twice_or_a_fold_missing_cannot_be_made(small, arm):
    one = show.read(reference(small, arm))
    f, same = one.frame, dict(x=one.x, modes=one.modes, result=one.result)
    other = f.assign(fold=1, row=f.row + 10**6)
    for folds, frame, words in (((0, 1), pd.concat([f, f.assign(fold=1)]), "there more than once"), ((0, 1), f, "not those of fold 0 and 1"), (
            (0,), pd.concat([f, other]), "not those of fold 0"), ((0, 0), f, "named more than once"), ((0,), f.iloc[:0], "not those of fold 0"), (
                (0,), f.assign(native_call=f.native_call * .9), "the calls in native_call"), (
                    (0,), f.assign(stage2_decision="abstain"), "the routes: 278 of 278")):
        with pytest.raises(show.PresentationError, match=words):
            E.Evidence(arm, "x", folds, frame=frame.reset_index(drop=True), **same)
    with pytest.raises(show.PresentationError, match="the labels"):
        E.Evidence(arm, "x", (0,), frame=f, y=one.y * 1.8, **same)


def test_only_five_distinct_folds_are_compared_with_the_pooled_record(small, arm):
    """The pooled record of PR 47, and a pooled evaluation, belong to the complete set."""
    one, record = show.read(reference(small, arm)), {"any": "record"}
    seen = []
    parts = {k: one.frame.assign(fold=k, row=one.frame.row + k * 10**6) for k in range(5)}
    real = P.pinned("step5b_evaluation")
    lab = SimpleNamespace(synthetic=False)
    with mock.patch.object(XH, "_locked", lambda arm_, fold, name: seen.append(fold) or ([], [XH._point({}, point="p", look="native")])), mock.patch.object(
            P, "pinned", lambda name: real):
        for folds in ((0,), (3,), (0, 1), (0, 1, 2, 3), (4, 2, 0, 1, 3)):
            e = E.Evidence(arm, "x", folds, x=SimpleNamespace(lab=lab, config=one.x.config, plan=one.x.plan), modes=one.modes, frame=pd.concat(
                [parts[k] for k in folds], ignore_index=True))
            assert (XH._record_of(e) is not None) == (len(folds) in (1, 5))
            if len(folds) in (1, 5):
                show.risk_coverage(e)
    assert seen == [0, 3, None] and record


# ----------------------------------------------------------------------------------------------- a policy without a cut
def _without_a_cut(small):
    """The preset, on a Stage 4 whose cut lets no positive call through. So the policy finds no positive call to keep 80% of."""
    x = small.experiment(W.profile("opaque", "balanced").override(stage4=dict(class_cuts=[.99])), fold=0)
    go(x)
    assert x.result().data["folds"]["0"]["status"] == "infeasible" and "action" not in x.table(0)
    return x


@pytest.mark.parametrize("arm", ("opaque",), indirect=True)
def test_a_customer_of_a_fold_without_a_cut_has_a_native_call_and_no_final_action(small):
    """The finding of the review: this used to end in an AttributeError."""
    x = _without_a_cut(small)
    e = show.read(x)
    r = e.frame.iloc[0]
    c = show.customer(e, int(r.row))
    path = c.frame("path")
    assert path.step.tolist()[-2:] == ["Stage 4", "Policy"] and {"Stage 1", "Stage 3"} <= set(path.step)
    four, policy = path.iloc[-2], path.iloc[-1]
    assert four.outcome == f"native call: {'positive' if r.native_call else 'negative'}" and four.value == r.stage4_score
    assert (policy.outcome, policy.leans) == ("no final action", "none") and np.isnan(policy.value) and "no cut met the policy" in policy.rule
    assert "no final action, because no cut met the policy" in c.title and not unreadable(c.figure())
    said = " ".join(c.notes)
    assert "no fitting rows issued this class" in said and "It is not an abstention" in said and "abstains" not in c.title
    assert "final action: " not in " ".join(path.outcome), "nothing is made up"


@pytest.mark.parametrize("arm", ("opaque",), indirect=True)
def test_decisions_count_rows_without_a_final_action_apart_from_abstentions(small):
    x = _without_a_cut(small)
    e = show.read(x)
    d = show.decisions(e)
    t = d.frame("actions").set_index("action")
    assert t.rows.to_dict() == {"positive": 0, "negative": 0, "abstain": 0, "no final action": e.rows} and t.native_calls.sum() == e.rows
    assert "evaluate() refuses it" in " ".join(d.notes) and not unreadable(d.figure()) and "measures" not in d.tables
    with pytest.raises(show.PresentationError, match="There is no measure of .* No cut met the policy on the fitting rows of fold 0"):
        show.risk_coverage(e)
    for name in ("routes", "changes", "scores"):
        assert getattr(show, name)(e).text, "what needs no final action is shown as ever"
    assert "No cut met the policy, so evaluate() refuses" in show.stage(e, 4).text and "needs evaluate()" not in show.stage(e, 4).text


@pytest.mark.parametrize("evaluated", (False, True))
def test_folds_with_and_without_a_cut_can_be_looked_at_together(small, arm, evaluated):
    """As the engine joins them: the column is there, and it has no value for the rows of the fold without a cut."""
    x = small.experiment(W.profile(arm, "balanced"), fold=0)
    go(x)
    if evaluated:
        x.evaluate(say=lambda line: None)
    f, result = show.read(x).frame, x.result().data
    frame = pd.concat([f, f.drop(columns="action").assign(fold=1, row=f.row + 10**6)], ignore_index=True)
    folds = {"0": result["folds"]["0"], "1": dict(status="infeasible", reason="infeasible: no fitting rows issued this class")}
    e = E.Evidence(arm, "Two folds", (0, 1), x=x, frame=frame, modes=show.read(x).modes, result={**result, "folds": folds}, worth="fixture",
                   population="two folds")
    assert e.without_action == {1: "no fitting rows issued this class"} and not e.complete
    d = show.decisions(e)
    t, alone = d.frame("actions").set_index("action").rows, show.decisions(x).frame("actions").set_index("action").rows
    assert t[["positive", "negative", "abstain"]].equals(alone[["positive", "negative", "abstain"]]) and t["no final action"] == len(f)
    assert ("stores measures for each fold" if evaluated else "Measures need evaluate()") in " ".join(d.notes) and not unreadable(d.figure())
    c = show.customer(e, int(f.row.iloc[3]))
    assert c.frame("path").outcome.iloc[-1].startswith("final action: ") and "No cut met" not in " ".join(c.notes), "the fold of this row has its cut"
    with pytest.raises(show.PresentationError, match="some rows of a fold have a final action and others have none"):
        E.Evidence(arm, "x", (0,), x=x, frame=f.assign(action=f.action.where(f.index > 3)), modes=e.modes, result=result)


@pytest.mark.parametrize("arm", ("opaque",), indirect=True)
def test_a_side_whose_calls_are_all_kept_needs_no_cut_and_is_no_infeasible_policy(small):
    """With a native cut of .99 no fitting row is called positive. PR 47 then locks no cut for that side, which is no refusal if all of it is kept."""
    from cascade_workbench.presentation import customers as CU
    x = small.experiment(W.reference("opaque").override(
        stage4=dict(class_cuts=[.99]), policy=dict(family="class_retention", ordering="margin", positive_retention=1., negative_retention=.8)), fold=0)
    go(x)
    e = show.read(x)
    assert e.result["folds"]["0"]["cuts"]["positive"] is None and not e.without_action and not np.isnan(e.actions).any()
    assert CU._needed(e, 0, True) == "every positive call is kept" and CU._needed(e, 0, False).startswith("a negative call is kept at ")
    last = show.customer(e, int(e.frame.row.iloc[0])).frame("path").iloc[-1]
    assert last.rule == CU._needed(e, 0, False) and last.outcome == "final action: " + E.ACTIONS[int(e.actions[0])]


# ----------------------------------------------------------------------------------------------- whose subscribers a share counts
def _router(denominator, eligibility, floor=None):
    """A two-pass forest router on 900 made-up rows, by its own class."""
    from blackbox_pipeline.models.rf_router.config import RFRouterConfig
    from blackbox_pipeline.models.rf_router.constraints import OperatingConstraints
    from blackbox_pipeline.models.rf_router.router import RFRouter
    rng = np.random.default_rng(11)
    X = pd.DataFrame(rng.integers(0, 2, (900, 6)), columns=[f"b{i}" for i in range(6)])
    y = (rng.random(900) < .05 + .1 * X.b0 + .15 * X.b1 + .2 * X.b2 * X.b3).astype(int)
    forest = dict(n_estimators=12, max_depth=4, min_samples_leaf=5, max_features="sqrt", minority_weight=1., class_weight="balanced")
    limits = OperatingConstraints(
        min_precision_not_subscribe=.88, max_subscriber_leakage_rate=.3, max_subscriber_leakage_absolute=10**6, min_precision_subscribe=.3,
        min_recall_subscribe=floor, recall_denominator=denominator, min_band_support_pass1=20, min_band_support_pass2=20)
    config = RFRouterConfig(mode="two_pass", constraints=limits, rf_params=forest, n_oof_folds=3, eligibility=eligibility, eligibility_folds=3,
                            remainder_min_size=60, verbose=False)
    return RFRouter(config).fit(X, pd.Series(y)), y.to_numpy()


@pytest.mark.parametrize("eligibility", ("nested_t1", "global_t1"))
@pytest.mark.parametrize("denominator", ("global", "remainder"))
def test_the_recall_of_pass_2_names_the_denominator_it_was_made_with(denominator, eligibility):
    """The finding of the review. The expected counts are taken from the router's stored out-of-fold scores, and not from its report."""
    from cascade_workbench.presentation import stages as ST
    from cascade_workbench.presentation.exhibit import Scope
    r, y = _router(denominator, eligibility)
    evidence = SimpleNamespace(arm="opaque", about=lambda: {})
    x = ST._bands(r, "The router", Scope("S", "p", "m", "s"), evidence)
    t, left = r.thresholds_, r.remainder_mask_
    caught, found = int(y[r.oof_pass1_proba_ < t.t1].sum()), int(y[left][r.oof_pass2_proba_[left] > t.t2].sum())
    every, own = int(y.sum()), int(y[left].sum())
    s = x.frame("subscribers").set_index("step")
    assert (s.taken["Pass 1"], s["of"]["Pass 1"], s.share["Pass 1"]) == (caught, every, t.pass1.leakage_rate)
    assert (s.taken["Pass 2"], s["of"]["Pass 2"], s.share["Pass 2"]) == (found, every if denominator == "global" else own, t.pass2.recall)
    assert found / every < found / own, "an example in which the two differ"
    assert s.which["Pass 1"] == "all subscribers among the fitting rows" and s.which["Pass 2"] == {
        "global": "all subscribers among the fitting rows", "remainder": "the subscribers among Pass 2's own fitting rows"}[denominator]
    p = x.frame("populations").set_index("step")
    assert p.rows.tolist() == [len(y), int(left.sum())] and p.subscribers.tolist() == [every, own]
    # the rows of Pass 1 and the fitting rows of Pass 2 add up only where one cut made both
    b, together = x.frame("bands").set_index("step"), int((r.oof_pass1_proba_ < t.t1).sum() + left.sum())
    assert b.rows["Pass 1"] + p.rows["Pass 2"] == together and (eligibility == "nested_t1" or together == len(y))
    said = " ".join(x.notes)
    assert ("need not add up" in said) == (eligibility == "nested_t1") and ("the cut of Pass 1 leaves" in said) == (eligibility == "global_t1")
    from .test_presentation import texts
    drawn = " ".join(t for t, _ in texts(x.figure()))
    whose = f"all {every:,}" if denominator == "global" else f"the {own:,} it learned on"
    assert f"subscribers caught, of all {every:,}" in drawn and f"subscribers found, of {whose}" in drawn and not unreadable(x.figure())
    assert x.frame("sweeps").groupby("step").denominator.unique().map(list).tolist() == [["all"], ["all" if denominator == "global" else "own"]]
    assert "of all subscribers" not in x.text.lower().replace("of all subscribers among the fitting rows", ""), "no share without its population"


def test_the_two_denominators_give_other_values_for_the_same_band():
    a, b = _router("global", "nested_t1")[0].thresholds_.pass2, _router("remainder", "nested_t1")[0].thresholds_.pass2
    assert a.threshold == pytest.approx(b.threshold) and a.positives_in_band == b.positives_in_band and a.recall < b.recall


def test_a_share_that_its_denominator_does_not_give_is_refused():
    from cascade_workbench.presentation import stages as ST
    from cascade_workbench.presentation.exhibit import Scope
    r, _ = _router("remainder", "nested_t1")
    r.config.constraints = dataclasses.replace(r.config.constraints, recall_denominator="global")          # another denominator than the one it was made with
    with pytest.raises(show.PresentationError, match="the stored recall of Pass 2 is no share of all subscribers"):
        ST._bands(r, "x", Scope("S", "p", "m", "s"), SimpleNamespace(arm="opaque", about=lambda: {}))


@pytest.mark.parametrize("arm", ("opaque",), indirect=True)
def test_a_configured_denominator_is_followed_from_the_setting_to_the_figure(small):
    """Through the workbench: the setting, a small refit on synthetic rows, the stored router, the exhibit."""
    x = small.experiment(W.reference("opaque").override(stage2=dict(min_recall_subscribe=.5, recall_denominator="remainder")), context="outer_0")
    go(x)
    s = show.router(x).frame("subscribers").set_index("step")
    kept = show.router(reference(small, "opaque")).frame("subscribers").set_index("step")
    assert (s.denominator["Pass 2"], kept.denominator["Pass 2"]) == ("own", "all")
    assert (s.asked["Pass 2"], kept.asked["Pass 2"]) == ("at least 50.0%", "no floor")
    assert s["of"]["Pass 2"] < kept["of"]["Pass 2"] == s["of"]["Pass 1"] and s.share["Pass 2"] == s.taken["Pass 2"] / s["of"]["Pass 2"]


@pytest.mark.parametrize("arm", ("glass",), indirect=True)
def test_the_precision_of_a_glass_rule_names_the_rows_it_was_chosen_on(small):
    """Pass 2 of GLASS has fitting rows of its own as well, and the router declares that the precision of its rules belongs to them."""
    e = show.read(reference(small, "glass"))
    x, fit = show.router(e), e.x.load("outer_0.glass_router", "router")
    assert fit.router.fit_report_["pass2_precision_measured_on"] == "remainder" and "among the rows that the rule matches where its pass was chosen" in x.text
    y, left = e.x.load("outer_0.pool").y_fit, np.asarray(fit.router.fit_report_["remainder_mask"])
    p = x.frame("populations").set_index("step")
    assert p.rows.tolist() == [len(y), left.sum()] and p.subscribers.tolist() == [y.sum(), y.to_numpy()[left].sum()] and "need not add up" in " ".join(x.notes)
    assert x.frame("rules").precision.tolist() == [r.precision for r in (*fit.router.pass1_rules, *fit.router.pass2_rules)], "as stored"
