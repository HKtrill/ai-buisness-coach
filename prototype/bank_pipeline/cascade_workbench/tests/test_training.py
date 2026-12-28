"""Both cascades trained for real on synthetic rows, from raw rows to final actions, and compared with PR 47's own run of the same rows.

``sealed`` lets PR 47's code make that run. What follows is asked of the workbench:

* a fold learned from the raw rows repeats it, value by value;
* a change refits what depends on it and nothing else, counted by the fits that were made (the table in section 8 of ``pr49_planning.md``);
* labels of excluded blocks change no fitted value, no cut and no final action;
* both Stage 2 contracts judge the same router fits, and only one decides;
* a genuine CBC run gives the best set of rules there is, which a search over all sets confirms.

``bench`` says what is genuine here. In short: everything, except the GLASS rule search where a test says ``scripted``."""
from __future__ import annotations

import itertools
import json
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from cascade_workbench import gate
from cascade_workbench import history as H
from cascade_workbench import procedures as P
from cascade_workbench import results as RS
from cascade_workbench import steps as T
from cascade_workbench.configuration import WorkbenchConfig
from cascade_workbench.experiments import Experiments
from cascade_workbench.history import ExperimentError
from corrected_cascade import execution as EX
from corrected_cascade import graph as G
from corrected_cascade.store import NodeStore

from . import bench, sealed
from .test_experiments import go

CONTEXTS = ("outer_0", "pair_0_1", "pair_0_2", "pair_0_3", "pair_0_4")
#: The fits of one context with the folds of the bench, by PR 47's ledger. Stage 4 makes 37 with the registered proposals.
MLP, FOREST, XGB, META = dict(mlp_fits=13), dict(rf_forests=222), dict(xgb_fits=25), dict(stage4_fits=37)


def _lab(world, folder):
    lab = Experiments(folder, store=world.root, basis=world.basis)
    lab.start = bench.inline
    return lab


@pytest.fixture(params=("opaque", "glass"))
def world(request):
    """The sealed run of an arm, in place of PR 47's."""
    with sealed.in_place(request.getfixturevalue(f"{request.param}_run")) as w:
        yield w


@pytest.fixture
def opaque(opaque_run):
    with sealed.in_place(opaque_run) as w:
        yield w


@pytest.fixture
def glass(glass_run):
    with sealed.in_place(glass_run) as w:
        yield w


# =========================================================================== from raw rows to final actions
def test_an_opaque_fold_learned_from_raw_rows_repeats_pr47s_own_run(opaque, tmp_path):
    """Features, Stage 1, both router passes with their cross-fit, the Stage 3 choice and model, the scoring of five blocks, the Stage 4 search and
    the calls. Every estimator is a real one. PR 47's ``run_graph`` and Step 4A made the other side of the comparison."""
    lab = _lab(opaque, tmp_path / "lab")
    x = lab.experiment(WorkbenchConfig.reference("opaque"), fold=0, again="everything")
    report = go(x)
    assert report.data["state"] == H.COMPLETED and report.data["tally"] == dict(
        fits=dict(mlp_fits=65, rf_forests=1110, xgb_fits=125, stage4_fits=37), unfinished={}, reused={})
    assert all(not r["record"]["fits_outside_the_plan"] for r in report.data["steps"].values())
    found, compared = x.agreement(), [n for n in report.data["steps"] if not n.startswith("policy.")]
    assert found.data["verdict"] == f"an exact repetition: every value of the {len(compared)} steps compared is equal to the sealed one"
    assert sorted(found.data["compared"]) == sorted(compared)
    assert {f["status"] for s in found.data["stages"].values() for f in s["fields"]} == {"exact"} and found.data["left"] == []
    assert found.data["decides_the_gate"] is False and found.data["downstream_diagnostic"] == []
    assert max(len(str(p.relative_to(lab.folder.path))) for p in lab.folder.path.rglob("*")) < H.BELOW - 10, "short enough for Windows"
    bench.evidence("agreement", arm="opaque", part="fold 0", against="PR 47's run_graph, Step 4A and Step 5B on the same synthetic rows", verdict=found.data[
        "verdict"], fields=sum(len(s["fields"]) for s in found.data["stages"].values() if "fields" in s), fits=report.data["tally"]["fits"])
    rows, stored = x.table(0), sealed.stored(opaque)
    assert np.array_equal(rows.native_call, stored["opaque.native"]) and np.array_equal(rows.action, rows.native_call)
    assert rows.index.is_unique and not set(rows.index) & set(x.load("outer_0.pool", "fit_rows")), "no producer was fitted on a row it scores"
    # outer scoring: the only step that reads these labels, and one event
    assert lab.folder.counts()["opaque"]["K"] == 0
    e = x.evaluate(say=lambda line: None).data["steps"][T.EVALUATION]["record"]
    want = opaque.records["step5b_evaluation"]["arms"]["opaque"]["policies"]["native"]["pooled"]
    assert e["folds"]["0"]["policy"] == e["folds"]["0"]["native"] == json.loads(json.dumps(want)) and e["pooled"] is None
    c = lab.folder.counts()["opaque"]
    assert (c["outer_scorings"], c["K"], c["attempts"], c["executions"], c["fits"]["mlp_fits"]) == (1, 1, 2, 1, 65)
    # a change of XGBoost after that keeps this Stage 1 and this router, as it keeps sealed ones
    y = lab.experiment(WorkbenchConfig.reference("opaque").override(stage3=dict(max_depth=2)), fold=0, again="everything")
    assert {T.group(n) for n in y.review().data["todo"]} == {"stage3", "scores", "stage4", "policy"}
    report = go(y)
    assert _ran(report) == STAGE3 | SCORES | FOUR | POLICY and report.data["tally"]["fits"] == {**times(5, XGB), **META}
    _counted("opaque", "Stage 3, XGBoost alone, after a refit of the reference", "fold 0", report)


def test_a_glass_fold_learned_from_raw_rows_repeats_pr47s_own_run(glass, tmp_path):
    """The same for GLASS, with the scripted rule search: features, Stage 1, both router passes with their cross-fit, the Stage 3 choice and model,
    the scoring of five blocks, Stage 4 and the calls. ``test_a_glass_fold_with_the_real_solver`` runs the genuine search."""
    x = _lab(glass, tmp_path / "lab").experiment(WorkbenchConfig.reference("glass"), fold=0, again="everything")
    report = go(x)
    assert report.data["tally"]["fits"] == dict(lr_fits=65, glass_fits=30, ranker_forests=180, ebm_fits=185, stage4_fits=4)
    found = x.agreement()
    assert found.data["verdict"].startswith("an exact repetition") and found.data["left"] == [], found.text
    assert {f["status"] for s in found.data["stages"].values() for f in s["fields"]} == {"exact"}
    assert np.array_equal(x.table(0).action, sealed.stored(glass)["glass.native"])
    bench.evidence("agreement", arm="glass", part="fold 0", against="PR 47's run_graph, Step 4A and Step 5B on the same synthetic rows, with the scripted "
                   "rule search", verdict=found.data["verdict"], fields=sum(len(s["fields"]) for s in found.data["stages"].values() if "fields" in s),
                   fits=report.data["tally"]["fits"])
    assert RS.standing(x)[0] == RS.SYNTHETIC and x.result().data["evaluation"] is None


def test_the_agreement_report_finds_what_differs(opaque, tmp_path):
    """The same report on a sealed run whose Stage 1 was made to differ, and on one that was planned with other rows."""
    x = _lab(opaque, tmp_path / "lab").experiment(WorkbenchConfig.reference("opaque"), context="pair_0_1", again="everything")
    go(x, 1)
    part = x.agreement().data
    assert part["verdict"] == ("an exact repetition: every value of the 2 steps compared is equal to the sealed one. "
                               f"{len(part['left'])} steps of this experiment did not run yet") and part["compared"] == ["pair_0_1.pool", "pair_0_1.mlp"]
    real = T.sealed_results

    def moved(names, receipts, stores):
        out = real(names, receipts, stores)

        class Moved(type(out["pair_0_1.mlp"].store)):
            def load_arrays(self, name, digest):
                a = super().load_arrays(name, digest)
                if name.endswith("mlp"):
                    a["oof_proba"] = a["oof_proba"] + np.where(np.arange(len(a["oof_proba"])) < 7, 1e-6, 0)
                return a
        for r in out.values():
            r.store.__class__ = Moved
        return out
    with mock.patch.object(T, "sealed_results", moved):
        found = x.agreement()
    assert found.data["first_difference"] == dict(step="pair_0_1.mlp", field="oof_proba") and found.data["verdict"].startswith("not bit by bit")
    f = next(f for f in found.data["stages"]["stage1"]["fields"] if f["field"] == "oof_proba")
    assert (f["differing"], f["status"]) == (7, "differs") and f["largest"] == pytest.approx(1e-6, rel=1e-3)
    contract = lambda self, name, real=NodeStore.stored_contract: dict((c := real(self, name)), contract=dict(c["contract"], settings=dict(sha256="0")))
    with mock.patch.object(NodeStore, "stored_contract", contract):
        found = x.agreement()
    assert found.data["verdict"].startswith("not a repetition: settings differ")
    with pytest.raises(ExperimentError, match="refits with the reference settings. This configuration changes stage3.max_depth"):
        _lab(opaque, tmp_path / "lab").experiment(WorkbenchConfig.reference("opaque").override(stage3=dict(max_depth=4)), context="pair_0_1").agreement()


# =========================================================================== what a change refits, by the fits that were made
small = lambda arm, stage, **more: {stage: dict(bench.SMALL[arm][stage], **more)}
everywhere = lambda *kinds: {f"{c}.{k}" for c in CONTEXTS for k in kinds}
SCORES, CUT, FOUR, POLICY = everywhere("score"), {"class_cut.fold0"}, {"stage4.fold0", "class_cut.fold0"}, {"policy.fold0"}
STAGE3 = everywhere("xgb_lock", "xgb_producer")
times = lambda n, *fits: {k: v * n for f in fits for k, v in f.items()}
#: change -> (changes, bypass, the steps that run, the model fits they make). Everything else is reused.
OPAQUE = {
    "a policy PR 47 locked": (dict(policy=dict(family="class_retention", ordering="margin", positive_retention=.8, negative_retention=.8)), False, POLICY, {}),
    "a new policy": (dict(policy=dict(family="coverage", ordering="margin", coverage=.65)), False, POLICY, {}),
    "a policy by reliability": (dict(policy=dict(family="coverage", ordering="reliability", coverage=.65)), False, POLICY, {}),
    "Stage 4, the class cut": (dict(stage4=dict(class_cuts=[.3, .4])), False, CUT | POLICY, {}),
    "Stage 4": (small("opaque", "stage4"), False, FOUR | POLICY, dict(stage4_fits=7)),
    "Stage 3, XGBoost alone": (small("opaque", "stage3", max_depth=4), False, STAGE3 | SCORES | FOUR | POLICY, {**times(5, XGB), **META}),
    "Stage 2": (small("opaque", "stage2", max_depth=5), False, everywhere("rf_crossfit", "rf_router") | STAGE3 | SCORES | FOUR | POLICY,
                {**times(5, FOREST, XGB), **META}),
    "Stage 1": (small("opaque", "stage1", width=6), False, everywhere("mlp") | STAGE3 | SCORES | FOUR | POLICY, {**times(5, MLP, XGB), **META}),
    "the Stage 3 choice PR 47 had made": (dict(stage3=dict(weighting="balanced")), False, set(), {}),
    "another Stage 3 choice": (dict(stage3=dict(weighting="unweighted")), False, STAGE3 | SCORES | FOUR | POLICY, dict(xgb_fits=5, **META)),
    "Stage 1 with a fixed Stage 3 choice": (dict(small("opaque", "stage1", width=6), stage3=dict(weighting="balanced")), False,
                                             everywhere("mlp") | SCORES | FOUR | POLICY, {**times(5, MLP), **META}),
    "Stage 2 with a fixed Stage 3 choice": (dict(small("opaque", "stage2", max_depth=5), stage3=dict(weighting="balanced")), False,
                                             everywhere("rf_router") | SCORES | FOUR | POLICY, dict(rf_forests=5 * 37, **META)),
    "no router": ({}, True, everywhere("rf_crossfit", "rf_router") | STAGE3 | SCORES | FOUR | POLICY, {**times(5, XGB), **META}),
    "no router and a fixed Stage 3 choice": (dict(stage3=dict(weighting="balanced")), True, everywhere("rf_router") | SCORES | FOUR | POLICY, META)}


def _ran(report):
    """The steps an attempt computed, with a scored block named by its context."""
    return {n.split(".")[0] + ".score" if ".score_b" in n else n for n in report.data["steps"]}


def _as_planned(planned, report):
    """The review that came before the run named the same steps and the same sealed results."""
    given = {n: s["source"] for n, s in report.data["start"]["steps"].items()}
    parents = {n for n, source in given.items() if source == "sealed"}
    assert {n for n, source in given.items() if source == "to do"} == set(planned["todo"]) == set(report.data["steps"])
    assert not parents & set(report.data["steps"]) and set(planned["sealed"]) == parents


def _counted(arm, change, part, report):
    """The row of this change in the table of what was refitted: by stage the steps that ran, the fits the estimators made, and what was read."""
    ran = {}
    for step in report.data["steps"]:
        ran[T.group(step)] = ran.get(T.group(step), 0) + 1
    tally = report.data["tally"]
    bench.evidence("invalidation", arm=arm, change=change, part=part, steps_run=ran, fits=tally["fits"], reused=tally["reused"], sealed_parents=tally[
        "reused"].get("sealed", 0))


def _changed(arm, changes, bypass):
    config = WorkbenchConfig.reference(arm)
    config = config.bypass_stage2() if bypass else config
    return config.change(changes, name="changed") if changes else config


@pytest.mark.parametrize("change", OPAQUE)
def test_an_opaque_change_refits_what_depends_on_it_and_nothing_else(opaque, tmp_path, change):
    """From the sealed run, one whole fold. The plan said so before (``test_planning``). Here the models are fitted and the fits counted."""
    changes, bypass, steps, made = OPAQUE[change]
    lab = _lab(opaque, tmp_path / "lab")
    x = lab.experiment(_changed("opaque", changes, bypass), fold=0)
    planned = x.review().data
    if not steps:
        assert planned["todo"] == [] and lab.folder.attempts() == [] and x.result().data["standing"] == RS.SYNTHETIC
        bench.evidence("invalidation", arm="opaque", change=change, part="fold 0", steps_run={}, fits={}, reused={}, sealed_parents=0)
        return
    report = go(x)
    assert report.data["state"] == H.COMPLETED, report.data["end"]
    assert _ran(report) == steps and report.data["tally"]["fits"] == made
    meters = [json.loads((x.attempts()[0].store.receipt_path(n)).read_text())["record"]["meter"]["calls"] for n in report.data["steps"]]
    measured = {k: sum(m.get(k, 0) for m in meters) for k in ("mlp_fits", "forests")}
    assert measured == dict(mlp_fits=made.get("mlp_fits", 0), forests=made.get("rf_forests", 0)), "counted at the estimators themselves"
    _as_planned(planned, report)
    rows, chosen = x.table(0), changes.get("stage3", {}).get("weighting")
    assert np.array_equal(rows.index, sealed.stored(opaque)["rows"]), "the rows Step 4A scored for this fold"
    if chosen:                                                       # by the lock and by the model that scores, in every context
        assert {x.load(f"{c}.xgb_producer").identity["weighting"] for c in CONTEXTS} == {chosen}
        assert {x.load(f"{c}.xgb_lock")["lock"] for c in CONTEXTS if f"{c}.xgb_lock" in x.blueprint.actions} <= {chosen}
    if bypass:
        assert (rows.stage2_decision == "uncertain").all() and set(rows.action.unique()) <= {0, 1}, "uncertain at Stage 2, and nobody abstains"
        assert planned["specification"]["experiment"] == ("stage2_bypass_with_fixed_stage3" if changes else "stage2_bypass")
        crossfits = {e["state"] for e in x.stage(2).data["steps"] if e["step"].endswith(".rf_crossfit")}
        assert crossfits == ({"not used"} if changes else {"done"}), "a sealed cross-fit only served the choice that is fixed now"
    _counted("opaque", change, "fold 0", report)


LR, RULES, EBM = dict(lr_fits=13), dict(glass_fits=6, ranker_forests=36), dict(ebm_fits=37)
at0 = lambda *kinds: {f"outer_0.{k}" for k in kinds}
#: The same for one GLASS context, and for the parts of a fold that need no new context.
GLASS = {
    "Stage 1": (dict(stage1=dict(C=1.)), False, at0("lr", "ebm_lock", "ebm_producer", "score"), {**LR, **EBM}),
    "Stage 2": (small("glass", "stage2", ranker_max_depth=3), False, at0("glass_crossfit", "glass_router", "ebm_lock", "ebm_producer", "score"),
                {**RULES, **EBM}),
    "Stage 3, EBM alone": (small("glass", "stage3", learning_rate=.05), False, at0("ebm_lock", "ebm_producer", "score"), EBM),
    "another Stage 3 choice": (dict(stage3=dict(interactions="zero")), False, at0("ebm_lock", "ebm_producer", "score"), dict(ebm_fits=1)),
    "Stage 1 with a fixed Stage 3 choice": (dict(stage1=dict(C=1.), stage3=dict(interactions="fixed_two")), False, at0("lr", "score"), LR),
    "Stage 2 with a fixed Stage 3 choice": (dict(small("glass", "stage2", ranker_max_depth=3), stage3=dict(interactions="fixed_two")), False,
                                             at0("glass_router", "score"), dict(glass_fits=1, ranker_forests=6)),
    "no router": ({}, True, at0("glass_crossfit", "glass_router", "ebm_lock", "ebm_producer", "score"), EBM),
    "no router and a fixed Stage 3 choice": (dict(stage3=dict(interactions="fixed_two")), True, at0("glass_router", "score"), {})}


@pytest.mark.parametrize("change", GLASS)
def test_a_glass_change_refits_what_depends_on_it_and_nothing_else(glass, tmp_path, change):
    changes, bypass, steps, made = GLASS[change]
    assert {glass.records["step3b_streams"]["nodes"][f"{c}.ebm_lock"]["lock"]["lock"] for c in ("outer_0",)} == {"fixed_two"}
    x = _lab(glass, tmp_path / "lab").experiment(_changed("glass", changes, bypass), context="outer_0")
    planned = x.review().data
    report = go(x)
    assert report.data["state"] == H.COMPLETED, report.data["end"]
    assert _ran(report) == steps and report.data["tally"]["fits"] == made
    _as_planned(planned, report)
    chosen = changes.get("stage3", {}).get("interactions")
    if chosen:
        pairs = [t for t in x.load("outer_0.ebm_producer").identity["terms"] if " & " in t]
        assert len(pairs) == dict(zero=0, campaign=1, fixed_two=2)[chosen]
        assert "outer_0.ebm_lock" not in x.blueprint.actions or x.load("outer_0.ebm_lock")["lock"] == chosen
    _counted("glass", change, "outer_0", report)


def test_a_class_cut_or_a_policy_never_refits_a_stage_4_of_your_own(opaque, tmp_path):
    """The accepted Stage 4 keeps its scores, so another class cut needs no fit. A Stage 4 that was fitted here is no different."""
    lab = _lab(opaque, tmp_path / "lab")
    x = lab.experiment(WorkbenchConfig.reference("opaque").change(small("opaque", "stage4")), fold=0)
    go(x)
    y = lab.experiment(x.config.override(stage4=dict(class_cuts=[.65])), fold=0)
    z = lab.experiment(y.config.override(policy=dict(family="coverage", ordering="reliability", coverage=.7)), fold=0)
    for e, steps, made in ((y, CUT | POLICY, set()), (z, {"reliability.fold0"} | POLICY, {"reliability_fits"})):
        planned = e.review().data
        report = go(e)
        assert _ran(report) == steps and set(report.data["tally"]["fits"]) == made and (planned["confirmation"] is None) == (not made)
        _as_planned(planned, report)
    one, two = x.table(0), y.table(0)
    assert one.stage4_score.equals(two.stage4_score) and np.array_equal(two.native_call, two.stage4_score >= .65) and y.load("class_cut.fold0") == .65
    assert (one.native_call != two.native_call).any() and z.table(0).native_call.equals(two.native_call)
    for change, e in (("another class cut on that Stage 4", y), ("a policy by reliability on that Stage 4", z)):
        _counted("opaque", change, "fold 0", lab.attempt(e.attempts()[0].id))


def test_a_policy_never_refits_a_stage_4_of_your_own(glass, tmp_path):
    """Cuts are locked on the calls of that Stage 4. An order by reliability needs an estimate for them, and nothing else is fitted."""
    lab = _lab(glass, tmp_path / "lab")
    x = lab.experiment(WorkbenchConfig.reference("glass").override(stage4=dict(alpha=.3)), fold=0)
    report = go(x)
    assert _ran(report) == {"stage4.fold0"} | POLICY and report.data["tally"]["fits"] == dict(stage4_fits=4)
    y = lab.experiment(x.config.override(policy=dict(family="coverage", ordering="margin", coverage=.7)), fold=0)
    report = go(y)
    assert _ran(report) == POLICY and report.data["tally"] == dict(fits={}, unfinished={}, reused=dict(sealed=1, experiments=1)), "the other one's fit counts"
    assert set(y.table(0).action.unique()) == {-1, 0, 1}
    z = lab.experiment(x.config.override(policy=dict(family="coverage", ordering="reliability", coverage=.7)), fold=0)
    planned = z.review()
    assert "kept no time for the reliability estimates" in " ".join(planned.text.split()) and planned.data["mode"] == "training"
    report = go(z)
    assert _ran(report) == {"reliability.fold0"} | POLICY and set(report.data["tally"]["fits"]) == {"reliability_fits"}
    assert z.table(0).native_call.equals(x.table(0).native_call) and [s["step"] for s in z.stage(4).data["steps"]] == ["stage4.fold0", "reliability.fold0"]
    for change, e in (("Stage 4", x), ("a new policy on that Stage 4", y), ("a policy by reliability on that Stage 4", z)):
        _counted("glass", change, "fold 0", lab.attempt(e.attempts()[0].id))


def test_an_estimate_for_the_reference_calls_repeats_the_one_of_step_4a(world, tmp_path):
    """Stage 4 of the reference is learned again, and a policy asks for the reliability of its calls. Step 4A's own estimates are the measure."""
    config = WorkbenchConfig.reference(world.arm).override(policy=dict(family="coverage", ordering="reliability", coverage=.7))
    x = _lab(world, tmp_path / "lab").experiment(config, fold=0, again="stage4")
    steps = ["stage4.fold0", *["class_cut.fold0"] * (world.arm == "opaque"), "reliability.fold0"]
    assert _ran(go(x)) == {*steps} | POLICY
    found = x.agreement()
    assert found.data["verdict"].startswith("an exact repetition") and found.data["compared"] == steps, found.text
    eta, = (f for f in found.data["stages"]["stage4"]["fields"] if f["step"] == "reliability.fold0")
    assert (eta["field"], eta["status"]) == ("eta", "exact") and eta["rows"] == len(x.load("stage4.fold0", "score"))


def test_stage_4_and_every_policy_family_repeat_step_4a_and_step_5b(world, tmp_path):
    """The refitted Stage 4 against Step 4A's lock, the cuts against Step 5B's, and the final actions against the stored ones."""
    from selective5b import selective as F
    lab, reference = _lab(world, tmp_path / "lab"), WorkbenchConfig.reference(world.arm)
    x = lab.experiment(reference, fold=0, again="stage4")
    go(x)
    assert x.agreement().data["verdict"].startswith("an exact repetition")
    preset = lab.experiment(WorkbenchConfig.profile(world.arm, "balanced"), fold=0)
    go(preset)
    fresh = lab.experiment(WorkbenchConfig.profile(world.arm, "balanced"), fold=0, again="stage4")
    go(fresh)
    cuts = [e.result().data["folds"]["0"]["cuts"] for e in (preset, fresh)]
    assert cuts[0] == cuts[1] == P.registered_lock(world.arm, preset.config.values("policy"))["cuts"]["0"], "locked again, the cuts are Step 5B's"
    stored = sealed.stored(world)
    for e in (preset, fresh):
        a = e.table(0)
        assert np.array_equal(a.action, F.apply_class(stored[f"{world.arm}.native"], stored[f"{world.arm}.conf.margin"], cuts[0]["positive"],
                                                      cuts[0]["negative"]))
    assert fresh.result().data["folds"]["0"]["locked_on"] == "the fitting rows of this fold"


def test_an_estimate_of_reliability_belongs_to_the_calls_it_was_made_for(opaque, tmp_path):
    """Another class cut gives other calls. Then PR 47's estimate is not shown any more. A policy that orders by it gets one of these calls."""
    from corrected_stage4 import step4a as S
    from selective5b import selective as F
    lab, reference = _lab(opaque, tmp_path / "lab"), WorkbenchConfig.reference("opaque")
    x, before = lab.experiment(reference.override(stage4=dict(class_cuts=[.65])), fold=0), lab.experiment(reference, fold=0).table(0)
    go(x)
    table = x.table(0)
    assert (table.native_call != before.native_call).any() and table.reliability.isna().all() and before.reliability.notna().all()
    y = lab.experiment(x.config.override(policy=dict(family="coverage", ordering="reliability", coverage=.8)), fold=0)
    report = go(y)
    assert report.data["state"] == H.COMPLETED and set(report.data["tally"]["fits"]) == {"reliability_fits"}, report.data["end"]
    made, now = y.load("reliability.fold0"), y.table(0)
    eta = S.RR.predict(made["control"], now.stage4_score.to_numpy(), now.native_call.to_numpy(), now.stage2_decision.to_numpy(), made["regions"])["eta"]
    assert now.native_call.equals(table.native_call) and np.array_equal(now.reliability, F.reliability_confidence(eta))


# =========================================================================== stale parents
def test_after_a_parent_changed_every_dependent_result_is_refused_and_named(opaque, tmp_path):
    lab = _lab(opaque, tmp_path / "lab")
    x = lab.experiment(_changed("opaque", small("opaque", "stage3", max_depth=4), False), fold=0)
    go(x)
    assert x.review().data["todo"] == []
    go(x, 3, fresh=True)
    r = x.review(4)
    assert r.data["missing"] == [f"pair_0_{j}.opaque.score_b{j}" for j in (1, 2, 3, 4)], "what Stage 4 reads, and not the block it is scored on"
    assert "Stage 4 reads results of Scores that nobody has made yet" in r.text
    with pytest.raises(ExperimentError, match="Run Scores first"):
        x.run(4, say=lambda line: None)
    with pytest.raises(ExperimentError, match="did not run yet"):
        x.table(0)
    assert _ran(go(x)) == SCORES | FOUR | POLICY, "and then exactly those are made again"
    c = lab.folder.counts()["opaque"]
    assert (c["fits"], c["repeated"], c["executions"], c["attempts"]) == (dict(xgb_fits=250, stage4_fits=74), 1, 2, 3)


def test_an_altered_sealed_parent_stops_the_run_before_it_starts(opaque, tmp_path):
    import shutil
    copy = SimpleNamespace(**dict(vars(opaque), root=tmp_path / "store"))
    shutil.copytree(opaque.root, copy.root)
    lab = _lab(copy, tmp_path / "lab")
    x = lab.experiment(_changed("opaque", small("opaque", "stage3", max_depth=4), False), fold=0)
    code = x.review().data["confirmation"]
    target = next((copy.root / "research_logs" / "pr47" / sealed.RUN3 / "nodes" / "pair_0_1__mlp" / "outputs").glob("*.npz"))
    whole = target.read_bytes()
    target.write_bytes(whole[:-1] + b"x")
    with pytest.raises(ExperimentError, match="pair_0_1.mlp was refused"):
        x.run(confirm=code, say=lambda line: None)
    target.unlink()
    with pytest.raises(ExperimentError, match="refused|missing"):
        x.run(confirm=code, say=lambda line: None)
    assert lab.folder.attempts() == [] and lab.folder.entries() == []
    target.write_bytes(whole)                                        # altered after the check, while the worker runs
    real = T.Steps.run

    def alters(self, name):
        if name == "pair_0_1.xgb_lock":
            target.write_bytes(whole[:-1] + b"x")
        return real(self, name)
    with mock.patch.object(T.Steps, "run", alters):
        report = x.run(confirm=code, say=lambda line: None)
    assert report.data["state"] == H.FAILED and "pair_0_1.xgb_lock: lineage" in report.data["end"]["reason"]


# =========================================================================== excluded labels
def _arrays(x, steps):
    return {n: x.work().found[n].store.load_arrays(n, x.work().found[n].contract) for n in steps if x.work().found[n].verify(n)["streams"]}


@pytest.mark.parametrize("arm", ("opaque", "glass"))
def test_labels_of_excluded_blocks_change_nothing_that_is_fitted(tmp_path, arm):
    """Every producer of ``pair_0_1`` has to exclude blocks 0 and 1. With all their labels turned round, it learns the same. With those of a block
    it is fitted on, it does not, so the comparison can see a difference."""
    basis, found = bench.SCRIPTED if arm == "glass" else bench.GENUINE, {}
    for name, change in dict(as_they_are={}, excluded=dict(blocks=[0, 1]), fitted_on=dict(blocks=[2])).items():
        with bench.changed(**change):
            lab = bench.lab(tmp_path / name, basis)
            x = lab.experiment(bench.small(arm), context="pair_0_1")
            go(x) if name != "fitted_on" else go(x, 1)
            done = [n for n in x.blueprint.actions if n in x.work().found]
            found[name] = (x.blueprint, _arrays(x, done), {n: RS.facts(x.work().found[n].verify(n)) for n in done})
    (b, arrays, facts), (b2, arrays2, facts2), (b3, arrays3, _) = found.values()
    assert b.population["labels_sha256"] != b2.population["labels_sha256"] and b.rows == b2.rows and facts == facts2
    assert {n: b.digests[n] for n in b.actions if n != T.EVALUATION} == {n: b2.digests[n] for n in b2.actions if n != T.EVALUATION}
    for n, a in arrays.items():
        assert all(np.array_equal(v, arrays2[n][c]) for c, v in a.items()), n
    stage1 = f"pair_0_1.{'mlp' if arm == 'opaque' else 'lr'}"
    assert b.rows != b3.rows and b.digests[stage1] != b3.digests[stage1]
    assert not np.array_equal(arrays[stage1]["oof_proba"], arrays3[stage1]["oof_proba"])


def test_outer_labels_change_no_stage_4_fit_no_cut_and_no_action(world, tmp_path):
    """Fold 0's own labels are turned round. Stage 4, its class cut, the policy cuts and the final actions stay as they are. Only the evaluation moves."""
    config, out = WorkbenchConfig.reference(world.arm).override(policy=dict(family="joint", coverage=.6, keep_native_recall=True)), []     # reads labels
    for blocks in ([], [0]):
        with bench.changed(blocks=blocks):
            lab = _lab(world, tmp_path / f"lab {len(blocks)}")
            x = lab.experiment(config, fold=0, again="stage4")
            go(x)
            x.evaluate(say=lambda line: None)
            r = x.result().data
            out.append((r["folds"], x.table(0), x.load("stage4.fold0", "score"), r["evaluation"]["folds"]["0"]["policy"]["effective_recall"]))
    (one, rows, score, recall), (two, rows2, score2, recall2) = out
    assert one == two and rows.equals(rows2) and np.array_equal(score, score2) and recall != recall2


def test_stage_4_of_a_fold_learns_from_the_four_pair_contexts_alone(world):
    """Block j was scored by the pair context that leaves out j and the fold. Stage 3's own out-of-fold scores are not among the parents."""
    plan = T.planned(WorkbenchConfig.reference(world.arm), world.basis, dict(scope="fold", fold=0, context=None, again=["stage4"]))
    b = T.Blueprint(plan, world.basis, world.population)
    assert b.reads["stage4.fold0"] == tuple(f"pair_0_{j}.{world.arm}.score_b{j}" for j in (1, 2, 3, 4))
    s = T.Steps(b, world.population, T.Results({}), SimpleNamespace(path=lambda p: world.root / p))
    F, y, inner = s._fitting(0)
    fold = dict(zip(world.population.X.index, world.population.fold))
    assert sorted(set(F.block)) == [1, 2, 3, 4] and all(fold[r] == k for r, k in zip(F.index, F.block)) and set(inner) == {0, 1, 2}
    table = s._table("pair_0_3.%s.score_b3" % world.arm)
    assert set(table.producers) == {"pair_0_3"} and np.array_equal(y, world.population.y.loc[F.index])
    refused = {r for n in b.reads["stage4.fold0"] for r in s._streams().refused(n)}
    assert refused and not refused & set(F.index), "rows without history are never scored, so Stage 4 never sees them"


# =========================================================================== the two Stage 2 contracts
def test_both_contracts_judge_the_same_fits_and_the_effective_one_decides(tmp_path):
    """A leakage cap above the registered one. The router uses the room, its own contract accepts it, and the registered one would not."""
    lab = bench.lab(tmp_path / "lab")
    x = lab.experiment(bench.small("opaque", stage2=dict(max_subscriber_leakage_rate=.4)), context="pair_0_1")
    report = go(x, 2)
    assert report.data["state"] == H.COMPLETED
    v = report.data["steps"]["pair_0_1.rf_router"]["record"]["stage2_contract"]
    assert v["decides"] == "development" and v["effective"]["accepted"] and not v["registered"]["accepted"]
    assert v["effective"]["contract_id"] == "pr49-development" and v["registered"]["contract_id"] == "pr37-stage2-primary"
    why = v["registered"]["fits"][0]["reasons"]
    assert any(w.startswith("pass1: ContractViolation") and "leak" in w for w in why) and v["effective"]["fits"][0]["reasons"] == []
    start = report.data["start"]
    assert start["stage2_contract"]["registered"]["requirements"]["max_pass1_leakage_rate"] == .15
    assert start["stage2_contract"]["effective"]["requirements"]["max_pass1_leakage_rate"] == .4
    said = " ".join(x.stage(2).text.split())
    assert "meets registered false" in said and "does not decide here" in said and "a development contract with" in said


def test_a_router_that_is_refused_keeps_the_evidence_for_both_contracts(tmp_path):
    lab = bench.lab(tmp_path / "lab")
    x = lab.experiment(bench.small("opaque", stage2=dict(min_precision_subscribe=.42)), context="pair_0_1")
    report = go(x, 2)
    if report.data["state"] == H.COMPLETED:                          # the rows allow it: then it meets the weaker registered floor as well
        assert report.data["steps"]["pair_0_1.rf_router"]["record"]["stage2_contract"]["registered"]["accepted"]
    x = lab.experiment(bench.small("opaque", stage2=dict(min_precision_subscribe=.95)), context="pair_0_1")
    report = go(x, 2)
    assert report.data["state"] == H.FAILED
    a, step = x.attempts()[0], "pair_0_1.rf_crossfit"
    kept = json.loads(next(a.store.node_dir(step).glob("attempt_*.failed.json")).read_text())
    v = kept["record"]["stage2_contract"]
    assert kept["cause"] == "not_accepted" and kept["record"]["evidence"] and v["decides"] == "development" and v["effective"]["accepted"] is False
    # the registered contract asks for .30 and not for .95. There is no router to hold against it, so it is not said to have refused one
    assert v["registered"]["accepted"] is None and v["registered"]["fits"][-1]["status"] == "not assessed"
    shown = next(e for e in x.stage(2).data["steps"] if e["step"] == step)
    assert shown["state"] == "failed" and shown["stage2_contract"] == v and shown["facts"]["meets_registered"] == "not assessed"
    made, c = a.tally(), lab.folder.counts()["opaque"]
    assert made["fits"] == made["unfinished"] == dict(rf_forests=kept["record"]["fits"]["rf_forests"]) and c["K"] == 0
    assert 0 < made["fits"]["rf_forests"] < 185 and c["unfinished_fits"] == made["fits"], "forests that were trained before it stopped, and lost"


# =========================================================================== scoring, counting and what cannot be scored
def test_evaluations_are_counted_once_per_execution_and_an_impossible_policy_is_not_scored(opaque, tmp_path, monkeypatch):
    lab, quiet = _lab(opaque, tmp_path / "lab"), dict(say=lambda line: None)
    x = lab.experiment(WorkbenchConfig.profile("opaque", "balanced"), fold=0)
    with pytest.raises(ExperimentError, match="did not run yet"):
        x.evaluate(**quiet)
    go(x)
    real, crash = T.Steps._evaluation, [True]

    def once(self):                                                  # stops after the entry in the history and before the result
        if crash.pop() if crash else False:
            raise KeyboardInterrupt
        return real(self)
    monkeypatch.setattr(T.Steps, "_evaluation", once)
    with pytest.raises(KeyboardInterrupt):
        x.evaluate(**quiet)
    count = lambda: tuple(lab.folder.counts()["opaque"][k] for k in ("outer_scorings", "K"))
    assert count() == (1, 1), "the labels may have been read, so it counts"
    x.evaluate(**quiet)
    assert count() == (1, 1), "the resumed evaluation is the same one"
    x.evaluate(**quiet), x.result(), x.compare()
    assert count() == (1, 1), "showing a result is no evaluation"
    x.evaluate(fresh=True, **quiet)
    assert count() == (2, 1), "another evaluation of the same configuration"
    y = lab.experiment(x.config, fold=0)
    y.evaluate(**quiet)
    assert count() == (2, 1)
    impossible = lab.experiment(x.config.override(stage4=dict(class_cuts=[.99])), fold=0)              # no positive call is left to keep 80% of
    go(impossible)
    r = impossible.result()
    assert r.data["folds"]["0"]["status"] == "infeasible" and r.data["folds"]["0"]["reason"]
    for r in (impossible.compare(), x.compare(impossible)):
        assert "Fold 0: no cut met the policy of" in r.text and r.data["actions"] == {}, "a comparison says so and does not break"
    with pytest.raises(ExperimentError, match="found no cut on the fitting rows"):
        impossible.evaluate(**quiet)
    assert count() == (2, 1), "no label was read, so nothing was scored"


def _measured(y, action):
    """Step 5B's measures, written here from their definitions."""
    y, action = np.asarray(y).astype(bool), np.asarray(action)
    yes, no = action == 1, action == 0
    issued, wrong = int((yes | no).sum()), int((yes & ~y).sum()) + 2 * int((no & y).sum())
    return dict(coverage=issued / len(y), precision=(yes & y).sum() / yes.sum(), npv=(no & ~y).sum() / no.sum(), effective_recall=(yes & y).sum() / y.sum(),
                selective_accuracy=((yes & y) | (no & ~y)).sum() / issued, selective_risk=wrong / issued)


def test_a_pooled_result_takes_all_rows_of_five_folds_and_no_average(monkeypatch):
    """Folds of different sizes and made-up actions. A fold without a cut keeps its place empty: the others stay, and nothing is pooled."""
    rng = np.random.default_rng(0)
    sizes, y = (40, 80, 120, 60, 100), pd.Series(rng.random(400) < .3, index=3 * np.arange(400) + 1).astype(int)
    rows = np.split(rng.permutation(y.index.to_numpy()), np.cumsum(sizes)[:-1])
    stored = {f"policy.fold{k}": dict(rows=r, native=rng.integers(0, 2, len(r)).astype(np.int8), action=rng.integers(-1, 2, len(r)).astype(np.int8))
              for k, r in enumerate(rows)}

    def evaluated(arrays):
        s = T.Steps.__new__(T.Steps)
        s.plan, s.pop, s.b = SimpleNamespace(scope="development"), SimpleNamespace(y=y), SimpleNamespace(reads={T.EVALUATION: tuple(arrays)})
        s.results = SimpleNamespace(load_arrays=arrays.__getitem__)
        return s._evaluation()[2]
    found, joined = evaluated(stored), {c: np.concatenate([a[c] for a in stored.values()]) for c in ("rows", "action", "native")}
    for kind, column in (("policy", "action"), ("native", "native")):
        assert {k: found["pooled"][kind][k] for k in RS.MEASURES} == pytest.approx(_measured(y.loc[joined["rows"]], joined[column]))
        for k, a in stored.items():
            assert {m: found["folds"][k[-1]][kind][m] for m in RS.MEASURES} == pytest.approx(_measured(y.loc[a["rows"]], a[column]))
    assert found["pooled"]["policy"]["precision"] != pytest.approx(np.mean([f["policy"]["precision"] for f in found["folds"].values()]), abs=1e-4)
    del stored["policy.fold3"]["action"]
    found = evaluated(stored)
    assert found["pooled"] is None and found["infeasible"] == ["3"] and set(found["folds"]) == {"0", "1", "2", "4"}


def test_a_pooled_development_run_learns_all_fifteen_contexts(tmp_path):
    """The one experiment here that runs over all five folds: no router, and a fixed Stage 3 choice. Every context is learned once, from raw rows, and
    the pooled measures are those of all rows that any fold kept out."""
    few = {k: dict(v) for k, v in bench.SMALL["opaque"].items() if k != "stage2"}
    few["stage3"]["weighting"] = "balanced"
    lab = bench.lab(tmp_path / "lab")
    x = lab.experiment(WorkbenchConfig.reference("opaque").bypass_stage2().change(few))
    report = go(x)
    assert report.data["state"] == H.COMPLETED and report.data["tally"]["fits"] == dict(mlp_fits=15 * 13, xgb_fits=15 * 13, stage4_fits=5 * 7)
    assert report.data["start"]["specification"]["experiment"] == "stage2_bypass_with_fixed_stage3"
    tables, pop = [x.table(k) for k in range(5)], bench.population()
    for k, table in enumerate(tables):
        assert (pop.fold[pop.X.index.get_indexer(table.index)] == k).all() and not set(table.index) & set(x.load(f"outer_{k}.pool", "fit_rows"))
        assert (table.stage2_decision == "uncertain").all() and set(table.action) == {0, 1}, "uncertain at Stage 2 and a call at the end"
    x.evaluate(say=lambda line: None)
    rows, e = pd.concat(tables), x.result().data["evaluation"]
    assert rows.index.is_unique and {m: e["pooled"]["policy"][m] for m in RS.MEASURES} == pytest.approx(_measured(pop.y.loc[rows.index], rows.action))
    counts = lab.folder.counts()["opaque"]
    assert (counts["outer_scorings"], counts["K"]) == (1, 1) and lab.folder.entries()[-2]["folds"] == [0, 1, 2, 3, 4], "five folds, and one evaluation"


def test_a_comparison_with_the_reference_names_no_winner(opaque, tmp_path):
    lab, quiet = _lab(opaque, tmp_path / "lab"), dict(say=lambda line: None)
    x = lab.experiment(WorkbenchConfig.reference("opaque").override(policy=dict(family="coverage", ordering="margin", coverage=.65), name="surest"), fold=0)
    go(x)
    r = x.compare()
    assert r.data["measures"] == {} and "both experiments have to be evaluated" in r.text
    changed = int((x.table(0).action.to_numpy() != sealed.stored(opaque)["opaque.native"]).sum())
    assert sum(r.data["actions"]["0"].values()) == changed > 0
    x.evaluate(**quiet)
    r = x.compare()
    want = opaque.records["step5b_evaluation"]["arms"]["opaque"]["policies"]["native"]["pooled"]
    assert r.data["measures"]["0"]["precision"]["before"] == want["precision"] and "none of them is a finding" in r.text
    y = lab.experiment(WorkbenchConfig.reference("opaque").override(stage4=dict(class_cuts=[.2, .25])), fold=0)
    go(y), y.evaluate(**quiet)
    assert set(y.compare(x).data["measures"]) == {"0"} and y.compare(x).data["reference_claim_permitted"] is None
    assert lab.folder.counts()["opaque"]["K"] == 2


def test_a_comparison_refuses_rows_that_do_not_belong_together(opaque, tmp_path, monkeypatch):
    """Two actions are only a pair if they are about the same row. Other rows, another number, another order or a row that is there twice stop the
    comparison, the measures included. Nothing is paired by its place."""
    lab, quiet = _lab(opaque, tmp_path / "lab"), dict(say=lambda line: None)
    one, two = (lab.experiment(WorkbenchConfig.reference("opaque").override(stage4=dict(class_cuts=cuts)), fold=0) for cuts in ([.2, .25], [.3, .4]))
    for x in (one, two):
        go(x), x.evaluate(**quiet)
    good, real = one.compare(two), RS.table_of
    assert good.data["measures"] and sum(good.data["actions"]["0"].values()) == int((one.table(0).action != two.table(0).action).sum()) > 0
    far = int(one.table(0).index.max()) + 1
    renamed = lambda t: t.set_axis([far, *t.index[1:]])
    rows = len(one.table(0))
    harms = ((lambda t: t.iloc[::-1], ["hold the same rows in another order"] * 2),
             (lambda t: t.iloc[1:], [rf"0 rows are only in this one \({rows - 1:,} rows\), and 1 only in", rf"1 row is only in this one .*other one \({rows - 1:,}"]),
             (lambda t: t.iloc[[0, 0, *range(2, len(t))]], ["This one has 1 row more than once", "The other one has 1 row more than once"]),
             (renamed, ["1 row is only in this one .* and 1 only in the other"] * 2))
    for harm, said in harms:
        for side, why in zip((one, two), said):
            with monkeypatch.context() as m:
                m.setattr(RS, "table_of", lambda x, k, work=None: harm(real(x, k, work)) if x is side else real(x, k, work))
                with pytest.raises(ExperimentError, match="Fold 0: the two experiments cannot be compared.*" + why):
                    one.compare(two)
    with monkeypatch.context() as m:
        m.setattr(two.blueprint, "population", dict(two.blueprint.population, labels_sha256="0" * 64))
        with pytest.raises(ExperimentError, match="other rows or labels.*labels_sha256"):
            one.compare(two)
    assert one.compare(two).data == good.data


# =========================================================================== what a result is worth
def test_standing_follows_from_the_scope_and_the_gate(opaque, tmp_path, monkeypatch):
    lab = _lab(opaque, tmp_path / "lab")
    x = lab.experiment(WorkbenchConfig.reference("opaque").override(stage4=dict(class_cuts=[.3, .4])), fold=0)
    part = _lab(opaque, tmp_path / "another lab").experiment(x.config, fold=0)
    go(part, 4)
    with monkeypatch.context() as real, mock.patch.object(gate, "accepted", lambda r: (True, "passed")):
        real.setattr(type(lab), "synthetic", property(lambda self: False))
        for e, left in ((x, "2 steps"), (part, "1 step")):
            assert RS.standing(e) == (RS.DIAGNOSTIC, f"it is not complete: {left} did not run yet"), "what has not run is no evidence"
    go(x)
    assert RS.standing(x)[0] == RS.SYNTHETIC
    monkeypatch.setattr(type(lab), "synthetic", property(lambda self: False))                         # as if these were the real rows
    receipts = iter(({"state": gate.PASSED}, {"state": gate.PASSED}, {"state": gate.STALE}))
    assert RS.standing(x) == (RS.DIAGNOSTIC, f"attempt {x.attempts()[0].id}: it kept no state of the reproduction gate")
    monkeypatch.setattr(H.Store, "read", lambda self, name, real=H.Store.read, r=None: dict(gate=next(receipts)) if name == "worker" else real(self, name))
    monkeypatch.setattr(gate, "accepted", lambda r: (r["state"] == gate.PASSED, "the gate was " + r["state"]))
    assert RS.standing(x)[0] == RS.EVIDENCE
    with monkeypatch.context() as odd:                                # the same results, if a step had made one fit more than its plan
        odd.setattr(H.Attempt, "finished", lambda a, real=H.Attempt.finished: {d: dict(r, record=dict(r["record"], fits_outside_the_plan=dict(
            stage4_fits=[0, 0, 1]) if r["node"] == "class_cut.fold0" else {})) for d, r in real(a).items()})
        assert RS.standing(x) == (RS.DIAGNOSTIC, f"attempt {x.attempts()[0].id}: class_cut.fold0 did not make the fits that were planned")
    assert RS.standing(x) == (RS.DIAGNOSTIC, f"attempt {x.attempts()[0].id}: the gate was stale")
    # a statement about the reference needs a passed gate and two sides that are worth it
    monkeypatch.setattr(gate, "state", lambda arm, stores: dict(state=gate.PASSED, permits=[gate.CLAIM]))
    good, bad = (RS.EVIDENCE, "it is"), (RS.DIAGNOSTIC, "it is not")
    refit = lab.experiment(WorkbenchConfig.reference("opaque"), fold=0, again="stage4")
    for mine, other, may in ((good, good, True), (good, (RS.SEALED, "sealed"), True), (good, bad, False), (bad, good, False)):
        with mock.patch.object(RS, "standing", lambda e, work=None: mine if e is x else other):
            assert x.compare(refit).data["reference_claim_permitted"] is may
    one = lab.experiment(WorkbenchConfig.reference("opaque"), context="outer_0", again="scores")
    assert RS.standing(one)[0] == RS.DIAGNOSTIC and "never a result of the system" in RS.standing(one)[1]
    same = lab.experiment(WorkbenchConfig.reference("opaque").override(stage3=dict(weighting="balanced")), fold=0)
    assert RS.standing(same)[0] == RS.SEALED and "computes nothing of its own" in RS.standing(same)[1]
    assert "stays an experiment" in same.result().text and not same.config.sealed


# =========================================================================== the real solver
def test_the_solver_finds_the_best_set_of_rules_there_is():
    """One Pass 1 rule selection with candidates from the real search, solved by CBC through the sealed selector as this configuration sets it up.
    The candidates are few enough to try every set of them. The best one covers as many rows as CBC's, and CBC proved it."""
    from glass_pipeline.glass_router.ilp_rule_selector.utils import get_covered_array
    from glass_pipeline.glass_router.pipeline import GlassRouterPipeline
    from glass_pipeline.glass_router.rule_generator.rule_logger import RuleLogger
    from shared.features.fitting import FittingPool
    pop, config = bench.population(), bench.small("glass", stage2=dict(max_pass1_rules=4))
    m = G.contexts("excluded_block")["pair_0_1"].mask(pop.fold)
    pool = FittingPool(pop.X.loc[m], pop.y.loc[m], timeline=pop.timeline)
    bins = pool.router_engineer().fit(pool.X_fit, pool.y_fit).transform(pool.X_fit)
    y, given = pool.y_fit.to_numpy(), P.settings(config, "x:y", bench.settings()).stage2
    router = GlassRouterPipeline(given.glass_config, rule_logger=RuleLogger(enabled=False), feature_ranker_factory=lambda bins, y: None)
    selector, merged = router._new_selector(), {}
    merge = selector._merge_equivalent_rules
    selector._merge_equivalent_rules = lambda *a: merged.setdefault("rules", merge(*a))
    with EX._quiet(), EX.worker_environment(), EX.Meter() as meter:
        candidates = router._new_generator().generate_candidates(bins, pool.y_fit)
        found = selector.select_rules(router._new_evaluator().evaluate_candidates(candidates, bins, pool.y_fit), y_val=pool.y_fit, X_val=bins,
                                      segment_builder=router.segment_builder, passes=("pass1",))["pass1_rules"]
    report = selector.selection_report_["Pass 1 (NOT_SUBSCRIBE)"]
    for phase in ("phase1", "phase2"):
        log = report[phase]["solver_log"]
        assert (report[phase]["state"], report[phase]["status"], report[phase]["sol_status"]) == ("proven_optimal", "Optimal", 1)
        assert log["source"] == "cbc_log" and log["result"] == "Optimal solution found" and log["gap_abs"] == 0 and log["bound"] == log["objective"]
    assert meter.calls["cbc_solves"] == meter.calls["cbc_phases"] == 2 and report["source"] == "ilp"
    rules, v = merged["rules"], config.values("stage2")
    rows = {r.rule_id: np.isin(np.arange(len(y)), get_covered_array(r, len(y))) for r in rules}
    leak = int(np.floor(v["max_union_leakage_rate_pass1"] * y.sum() + 1e-9))

    def allowed(chosen):
        masks = [rows[r.rule_id] for r in chosen]
        union, seen = np.any(masks, axis=0), np.sum(masks, axis=0)
        own = [int((k & (seen == 1)).sum()) for k in masks]
        return (union.sum() >= v["min_union_support_pass1"] and y[union].sum() <= leak and (y[union] == 0).mean() >= v["min_union_npv_pass1"] and all(
            u >= max(1, v["min_novelty_ratio_pass1"] * k.sum()) for u, k in zip(own, masks))) and int(union.sum())
    sets = [c for n in range(v["min_pass1_rules"], v["max_pass1_rules"] + 1) for c in itertools.combinations(rules, n)]
    best = max(allowed(c) or 0 for c in sets)
    chosen = np.any([rows[r.rule_id] for r in found], axis=0)
    assert len(rules) >= 8 and len(sets) > 150, "a real choice"
    assert best == int(chosen.sum()) == report["union_rows"] == report["phase1"]["solver_log"]["objective"] > 0
    bench.evidence("solver", test="one rule selection against every allowed set", candidates=len(rules), sets_tried=len(sets), rows_covered=best,
                   phases={p: {k: report[p][k] for k in ("state", "status", "sol_status", "solver_log")} for p in ("phase1", "phase2")},
                   solves=meter.calls["cbc_solves"])


def test_a_glass_fold_with_the_real_solver(tmp_path):
    """From raw rows to final actions with the genuine rule search and CBC, in a real worker process. The Stage 3 design is fixed, so each of the five
    contexts needs one router fit and no cross-fit. The GLASS fold that repeats PR 47's own run covers the rest, with the scripted search."""
    from glass_pipeline.glass_router.pipeline import GlassRouterPipeline
    lab = bench.lab(tmp_path / "lab", worker=True)
    x = lab.experiment(bench.small("glass", stage3=dict(interactions="fixed_two")), fold=0)
    assert x.review().data["specification"]["experiment"] == "fixed_stage3"
    report = go(x)
    assert report.data["state"] == H.COMPLETED, report.data["end"]
    f = report.data["tally"]["fits"]
    assert (f["ebm_fits"], f["stage4_fits"], f["lr_fits"]) == (5 * 13, 4, 65) and 5 <= f["glass_fits"] <= 10, "an unproven fit is repeated once"
    contract = P.acceptance(x.config)["effective"]["requirements"]
    for c in CONTEXTS:
        fit, pool = x.load(f"{c}.glass_router"), x.load(f"{c}.pool")
        assert type(fit.router) is GlassRouterPipeline and fit.router.pass1_rules and fit.router.pass2_rules
        r = report.data["steps"][f"{c}.glass_router"]["record"]
        assert r["stage2_contract"]["registered"]["accepted"] and r["stage2_contract"]["effective"]["fits"][0]["status"].startswith("valid")
        phases = json.loads(x.attempts()[0].store.receipt_path(f"{c}.glass_router").read_text())["record"]["meter"]["details"]["cbc"]
        assert len(phases) >= 14 and {p["state"] for p in phases} <= {"proven_optimal", "feasible_unproven"} and all(p["seconds"] > 0 for p in phases)
        bench.evidence("solver", test="a GLASS fold with the genuine rule search", context=c, solves=len(phases), states=sorted({p["state"] for p in phases}),
                       seconds=round(sum(p["seconds"] for p in phases), 1), status=r["stage2_contract"]["effective"]["fits"][0]["status"],
                       rules=[len(fit.router.pass1_rules), len(fit.router.pass2_rules)])
        y = pool.y_fit.to_numpy()                                    # the floors, recounted from the rules and the rows
        _, _, route = fit.router.predict(fit.bins)
        one, two = np.asarray(route) == "pass1", np.asarray(route) == "pass2"
        assert (y[one] == 0).mean() >= contract["min_pass1_npv"] and one.sum() >= contract["min_pass1_support"]
        assert y[one].sum() <= contract["max_pass1_leakage_rate"] * y.sum() and y[two].mean() >= contract["min_pass2_precision"]
    rows = x.table(0)
    assert set(rows.stage2_decision) <= {"pass1", "pass2", "uncertain"} and set(rows.action.unique()) <= {0, 1} and len(rows) > 200
    x.evaluate(say=lambda line: None)
    assert lab.folder.counts()["glass"]["K"] == 1
