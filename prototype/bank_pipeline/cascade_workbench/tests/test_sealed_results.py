"""Experiments that fit nothing, on sealed results: scoring again, policies, inspection, and the preserved designs of PR 48.

Each question goes to two sealed runs: the small one that PR 47's code makes for these tests (``sealed``), and PR 47's accepted run where its
store is. For the accepted run these are acceptance tests. The machine that holds it has to run them, in real worker processes. Elsewhere they
are skipped and say what is missing. No test here reads an outer label."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from cascade_workbench import gate
from cascade_workbench import history as H
from cascade_workbench import manifest as M
from cascade_workbench import planning as PL
from cascade_workbench import procedures as P
from cascade_workbench import reference as R
from cascade_workbench import results as RS
from cascade_workbench import steps as T
from cascade_workbench.configuration import WorkbenchConfig
from cascade_workbench.experiments import Experiments
from cascade_workbench.history import ExperimentError

from . import bench, sealed
from .test_experiments import go

SMALL, ACCEPTED = "small run", "accepted run"


@pytest.fixture(params=("glass", "opaque"))
def arm(request):
    return request.param


@pytest.fixture(params=(SMALL, ACCEPTED))
def lab(request, arm, tmp_path):
    """The experiments of one test, on one of the two sealed runs."""
    if request.param == ACCEPTED:
        yield Experiments(tmp_path / "lab")
        return
    with sealed.in_place(request.getfixturevalue(f"{arm}_run")) as world:
        out = Experiments(tmp_path / "lab", store=world.root, basis=world.basis)
        out.start, out.world = bench.inline, world
        yield out


def asked(lab, config, **request):
    """The experiment, if the sealed results it reads are here. A result that is here and was altered is a failure, and not a reason to skip."""
    x = lab.experiment(config, **request)
    if not lab.synthetic:
        here = PL.availability(x.plan, lab.stores)
        assert not here["refused"], here["refused"]
        if here["missing"]:
            pytest.skip(f"PR 47's accepted run is not in {here['store']}: {here['missing'][0]} is missing")
    return x


def folds(lab):
    return dict(fold=0) if lab.synthetic else {}                     # the small run has one fold, and the accepted one has all five


def gated(lab, x):
    """The gate state that the worker kept is the present one, and the standing follows from it."""
    kept = x.attempts()[0].store.read("worker")["gate"]
    if lab.synthetic:
        assert kept is None and RS.standing(x)[0] == RS.SYNTHETIC
        return
    assert kept["state"] == gate.state(x.config.arm, stores=lab.stores)["state"] and not kept["settings_not_in_effect"]
    assert RS.standing(x)[0] == (RS.EVIDENCE if x.plan.scope != "context" and gate.accepted(kept)[0] else RS.DIAGNOSTIC)


def test_a_block_scored_again_by_the_sealed_models_repeats_the_sealed_scores(lab, arm):
    x = asked(lab, WorkbenchConfig.reference(arm), context="outer_0", again="scores")
    assert "PR 47" not in x.result().text and RS.standing(x) == (RS.SYNTHETIC if lab.synthetic else RS.DIAGNOSTIC, RS.standing(x)[1])
    planned = x.review().data
    assert planned["confirmation"] is None and planned["todo"] == [f"outer_0.{arm}.score_b0"], "nothing is fitted, so nothing needs a confirmation"
    report = go(x)
    assert report.data["state"] == H.COMPLETED and report.data["tally"]["fits"] == {}, report.data["end"]
    found = x.agreement()
    fields = [f for s in found.data["stages"].values() for f in s.get("fields", [])] + found.data["rows"]
    assert {"stage1_proba", "stage2_decision", "stage3_raw", "stage3_calibrated", "stage1_flag", "stage3_flag"} <= {f["field"] for f in fields}
    moved = [(f["field"], f["largest"]) for f in fields if f["status"] != "exact" and not (f["largest"] or 1.) <= 1e-9]
    assert not moved and all(i["equal"] for i in found.data["inputs"]), "PR 47's tolerance for a replay on the same machine"
    measured, = found.data["downstream_diagnostic"]
    assert measured["status"] == "measured" and measured["native_calls_that_differ"] == 0
    assert lab.counts().data["counts"][arm]["K"] == 0 and x.result().data["evaluation"] is None
    gated(lab, x)


def test_a_policy_pr47_locked_gives_its_final_actions(lab, arm):
    """The rule of the selective reference, as a setting of the workbench, against the calls, margins and cuts its own loader authenticates."""
    from selective5b import selective as F
    if lab.synthetic:
        keep, stored = (.8, .8), sealed.stored(lab.world)
    else:
        entry = M.current()["systems"][f"pr47_selective_reference.{arm}"]["policy"]
        keep = tuple(entry["requested_retention"][side] for side in ("positive", "negative"))
    config = WorkbenchConfig.reference(arm).override(policy=dict(family="class_retention", ordering="margin", positive_retention=keep[0],
                                                                 negative_retention=keep[1]))
    x = asked(lab, config, **folds(lab))
    report = go(x)
    assert report.data["state"] == H.COMPLETED and report.data["tally"]["fits"] == {}, report.data["end"]
    issued = []
    for k in x.plan.folds:
        if lab.synthetic:
            want = dict(rows=stored["rows"], native=stored[f"{arm}.native"], margin=stored[f"{arm}.conf.margin"], cuts=P.registered_lock(
                arm, config.values("policy"))["cuts"][str(k)])
        else:
            want = R.load(f"pr47_selective_reference.{arm}", "development", fold=k, stores=lab.stores).value
        table, cuts = x.table(k), want["cuts"]
        assert np.array_equal(table.index, want["rows"]) and np.array_equal(table.native_call, want["native"])
        assert np.array_equal(table.action, F.apply_class(want["native"], want["margin"], cuts["positive"], cuts["negative"]))
        assert x.result().data["folds"][str(k)]["cuts"] == cuts
        issued.append(table.action.to_numpy() != -1)
    recorded = P.pinned("step5b_evaluation")["arms"][arm]["policies"][P.policy_name(config.values("policy"))]["pooled"]["coverage"]
    assert np.concatenate(issued).mean() == pytest.approx(recorded, abs=1e-12) and 0 < recorded < 1
    gated(lab, x)


def test_a_policy_of_your_own_is_locked_on_fitting_rows(lab, arm):
    """A share that is not on PR 47's grid. The cut keeps it on the fitting-side calls, and a higher cut would not."""
    share = .6275
    x = asked(lab, WorkbenchConfig.reference(arm).override(policy=dict(family="coverage", ordering="margin", coverage=share)), fold=0)
    assert x.plan.policy == "lock" and {"fitting-side scores", "stored calls"} == {f["name"] for f in x.plan.files}
    report = go(x)
    assert report.data["tally"]["fits"] == {} and report.data["start"]["todo"] == ["policy.fold0"]
    learned, cut, table = RS.reader(x)._learned(0), x.result().data["folds"]["0"]["cuts"]["both"], x.table(0)
    sure = np.abs(learned["u"] - learned["cut"])
    assert (sure >= cut).mean() >= share > (sure > cut).mean() and learned["y"] is None, "this rule needs no label, so none is read"
    assert np.array_equal(table.action, np.where(table.margin >= cut, table.native_call, -1))
    again = lab.experiment(x.config, fold=0)
    assert again.review().data["todo"] == [] and len(lab.folder.attempts()) == 1, "the same request finds it"
    gated(lab, x)


@pytest.mark.parametrize("arm", ("glass",), indirect=True)
def test_folds_that_stay_sealed_are_part_of_the_result(lab, arm):
    """A fixed Stage 3 choice that PR 47 had made in some contexts and not in others: some folds change, and the rest keep every sealed result. The
    evaluation takes all five. Nothing is fitted here: the plan is checked, and the step that such a sealed fold gets."""
    reference = asked(lab, WorkbenchConfig.reference(arm), **folds(lab))
    x = lab.experiment(WorkbenchConfig.reference(arm).override(stage3=dict(interactions="fixed_two" if lab.synthetic else "zero")))
    b, kept, every = x.blueprint, [k for k, a in x.plan.folds.items() if a == PL.KEEP], tuple(f"policy.fold{k}" for k in range(5))
    assert 0 < len(kept) < 5 and {n for n in b.actions if n.startswith("stage4.")} == {f"stage4.fold{k}" for k in range(5) if k not in kept}
    assert b.reads[T.EVALUATION] == every and all(b.reads[f"policy.fold{k}"] == ("stored calls",) for k in kept)
    s = T.Steps(b, lab.rows(), T.Results({}), lab.stores)
    for k in kept:
        _, arrays, record = s._policy(k)
        table = reference.table(k)
        assert np.array_equal(arrays["rows"], table.index) and np.array_equal(arrays["action"], table.action) and record["status"] == "locked"


def test_sealed_models_can_be_looked_at_without_running_anything(lab, arm):
    """Also the stages that no step of this experiment computes: what they were made from, what they say, and the objects themselves."""
    x = asked(lab, WorkbenchConfig.reference(arm), fold=0)
    assert x.review().data["todo"] == [] and RS.standing(x)[0] in (RS.SEALED, RS.SYNTHETIC)
    seal, graph = PL.seal(), x.blueprint.graph
    for stage in (1, 2, 3, "scores"):
        for e in x.stage(stage).data["steps"]:
            node = graph.nodes.get(e["step"]) or graph.requests[e["step"]]
            assert e["parents"] == {q: seal["nodes"][q]["receipt_sha256"] for q in node.parents} and e["parents"] and e["holds"] and e["facts"], e["step"]
            assert e["receipt"] == seal["nodes"][e["step"]]["receipt_sha256"]
    four, = x.stage(4).data["steps"]
    lock = P.pinned("step4a_locks")["sites"][arm]["0"]
    held = x.load("stage4.fold0")
    assert (four["state"], four["facts"]["cut"], held["cut"]) == ("sealed", lock["native"]["cut"], lock["native"]["cut"]) and held["model"] is not None
    assert set(four["parents"]) == set(graph.stage4["folds"][0]["fit"][arm]) and four["facts"]["rows"] == lock["rows"]["fitting"]
    assert np.array_equal(x.load("policy.fold0").action, x.table(0).action) and "fusion" not in str(x.load("stage4.fold0", "reliability").keys())
    with pytest.raises(ExperimentError, match="no step of this experiment"):
        x.load(f"outer_1.{arm}.score_b1")
    one, three = dict(glass=("lr", "ebm_producer"), opaque=("mlp", "xgb_producer"))[arm]
    cuts = PL.seal()["streams"][f"outer_0.{arm}.score_b0"]["cuts"]
    assert {e["state"] for n in (1, 2, 3) for e in x.stage(n, "outer_0").data["steps"]} == {"sealed"}
    stage, producer, table = x.load(f"outer_0.{one}"), x.load(f"outer_0.{three}"), x.table(0)
    assert (float(stage.optimal_threshold), float(producer.cut)) == (cuts["stage1"], cuts["stage3"])
    assert np.array_equal(table.stage1_flag, table.stage1_proba >= cuts["stage1"]) and np.array_equal(table.stage3_flag, table.stage3_raw >= cuts["stage3"])
    assert set(table.action) <= {0, 1} and np.array_equal(table.action, table.native_call)
    assert lab.folder.attempts() == [] and lab.folder.entries() == []


def test_the_mode_says_what_a_run_does_to_the_models(opaque_run, tmp_path):
    ref = WorkbenchConfig.reference("opaque")
    with sealed.in_place(opaque_run) as world:
        lab = Experiments(tmp_path / "lab", store=world.root, basis=world.basis)
        lab.start = bench.inline
        again = lab.experiment(ref, context="outer_0", again="everything")
        policy = lab.experiment(WorkbenchConfig.profile("opaque", "balanced"), fold=0)
        for x, stage, mode in ((lab.experiment(ref, fold=0), None, "inspection"), (again, "features", "features"), (again, 1, "training"), (
                policy, None, "replay"), (lab.experiment(ref, context="outer_0", again="scores"), None, "inference"), (lab.experiment(ref.override(
                stage4=dict(class_cuts=[.3, .4])), fold=0), None, "replay"), (lab.experiment(ref.override(stage4=dict(proposals=ref.values("stage4")[
                "proposals"][:2])), fold=0), None, "training")):
            r = x.review(stage)
            assert r.data["mode"] == mode and f"Mode {mode}: " in " ".join(r.text.split()) and (stage or x.plan.mode == mode), (x, stage)
        run, scored = go(policy), policy.evaluate(say=lambda line: None)
        assert [a["mode"] for a in lab.list().data["attempts"]] == ["replay", "evaluation"] and "Mode replay: " in " ".join(run.text.split())
        assert scored.data["start"]["mode"] == "evaluation"


# =========================================================================== PR 48's designs
def _replayed_and_never_run(lab, name):
    """A design is a finished experiment. Its locks decide its stored scores again and give the actions that PR 48 evaluated: those of the locked
    system, or of the complete one if some fold has no lock. Nothing of it runs, and PR 48's count stays PR 48's."""
    from selective_cascade.closeout.record import EVALUATIONS
    x, load = lab.experiment(WorkbenchConfig.preserved(name)), lambda k: R.load(f"pr48.{name}", "development", fold=k, stores=lab.stores).value
    r, system = x.result(), f"action.{EVALUATIONS[name][1]}"
    assert r.data["standing"] == RS.SEALED and "qualified nothing" in r.text and r.data["evaluation"] is None and len(r.data["folds"]) == 5
    for k, shown in r.data["folds"].items():
        held, table = load(int(k)), x.table(int(k))
        stored = held["outer"][system]
        assert np.array_equal(table.index, held["outer"]["rows"]) and np.array_equal(table.action, stored)
        assert shown == dict(rows=len(table), actions={said: int((stored == v).sum()) for v, said in RS.ACTIONS.items()}, lock=held["lock"]["status"])
    complete = all(f["lock"] == "locked" for f in r.data["folds"].values())
    assert complete == ("action.locked" in load(0)["outer"]) == ("no operating point" not in " ".join(r.text.split()))
    for act, why in ((x.run, "nothing of it can be run"), (x.evaluate, "PR 48 evaluated it"), (lambda: x.stage(3), "own registration"),
                     (x.compare, "own rows and rules")):
        with pytest.raises(ExperimentError, match=why):
            act()
    assert lab.folder.attempts() == [] and all(c["K"] == 0 for c in lab.folder.counts().values())


def test_a_design_of_pr_48_is_replayed_from_its_store(tmp_path, monkeypatch, capsys):
    from cascade_workbench import __main__ as CLI
    from . import world as W
    store = W.install(W.build(tmp_path / "repository" / "prototype" / "bank_pipeline"), monkeypatch).root
    lab = Experiments(tmp_path / "lab", store=store)
    _replayed_and_never_run(lab, "OPAQUE-B0")
    said = " ".join(lab.experiment(WorkbenchConfig.preserved("OPAQUE-B0")).review().text.split())
    assert "experiment result pr48.OPAQUE-B0" in said, "the plan says how"
    capsys.readouterr()
    assert CLI.main(["experiment", "result", "pr48.OPAQUE-B0", "--folder", str(lab.folder.path), "--store", str(store)]) == 0
    assert "Replayed: the lock of each fold" in capsys.readouterr().out
    with pytest.raises(ExperimentError, match="never scored on outer rows"):
        lab.experiment(WorkbenchConfig.preserved("G-2")).result()


@pytest.mark.parametrize("name", ["GLASS-A0", "G-1", "R-1", "OPAQUE-B0", "OPAQUE-A0", "A0-L"])
def test_every_scored_design_of_pr_48_decides_again_under_its_real_locks(name, tmp_path, monkeypatch):
    """The locks are the committed ones and the scores made up. Three of these designs have no lock in some fold, and so no locked actions."""
    from . import world as W
    locks, rng = M.sources().policies48[name]["locks"]["folds"], np.random.default_rng(48)
    fold = np.repeat(np.arange(5), 400)
    outer = dict(rows=np.arange(len(fold)), fold=fold, **W.scored48(name, locks, fold, rng))
    held = lambda k: SimpleNamespace(value=dict(lock=locks[str(k)], outer={f: v[fold == k] for f, v in outer.items()}))
    monkeypatch.setattr(R, "load", lambda entry, purpose, fold, stores: held(fold))
    lab = Experiments(tmp_path / "lab")
    _replayed_and_never_run(lab, name)
    x, was = lab.experiment(WorkbenchConfig.preserved(name)), outer["trace.action"].copy()
    assert {-1, 0, 1} <= set(was), "the made-up scores lead to every action"
    read = next(f for f in ("trace.ebm_p", "trace.hp", "trace.p1") if f in outer)
    outer[read][fold == 1] = outer[read][fold == 1][::-1]             # the scores of other rows
    with pytest.raises(Exception, match="other actions|do not follow from the scores"):
        x.result()
    assert len(x.table(0)) == 400, "the other folds are not affected"


def test_the_accepted_designs_of_pr_48_are_replayed(tmp_path):
    from selective_cascade.model_evidence import dependencies as D
    lab = Experiments(tmp_path / "lab")
    for name in [n for n, p in D.POLICIES.items() if p.outer is not None]:
        try:
            _replayed_and_never_run(lab, name)
        except R.MissingArtifact as exc:
            pytest.skip(f"PR 48's accepted runs are not in {lab.stores.root}: {exc}")
