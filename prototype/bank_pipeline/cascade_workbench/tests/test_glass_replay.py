"""The stages of GLASS one after another on stored models (``replay``), and their exact terms (``exact``): the same bits as PR 47's own path, no fit and no
search for rules, terms that add up or an error, and no way past a missing, changed or wrong input.

What both cascades share is tested on OPAQUE in ``test_replay``. Here is what only GLASS has, and the guarantees that its other steps could have broken. On the
small accepted run of ``accepted``, whose rules a genuine solver has chosen. Synthetic: no value is a result."""
from __future__ import annotations

import contextlib
import copy
import json
import re

import numpy as np
import pandas as pd
import pytest

from cascade_workbench import curves, exact as X, failures, replay
from cascade_workbench import presentation as show
from cascade_workbench import reference as R
from cascade_workbench import replay_checks as K
from cascade_workbench import replay_steps as S
from cascade_workbench import rulebook as B
from cascade_workbench.configuration import WorkbenchConfig as W
from cascade_workbench.experiments import Experiments
from cascade_workbench.history import ExperimentError
from cascade_workbench.presentation import rules as RU
from cascade_workbench.replay import STEPS_OF, Mismatch, OutOfOrder, Replay, ReplayError

from . import accepted, bench
from .test_curves import breaking
from .test_experiments import go

ACTIVE = W.reference("glass")
KEPT = ACTIVE.override(policy=replay.kept_policy("glass"), name="selective reference")
STEPS = STEPS_OF["glass"]
CALLS = ("open", "features", "stage1", "stage2", "stage3", "votes", "stage4")
CALL = dict(zip(STEPS, CALLS))
#: What hangs on each step, by the arrows of the notebook. Written down here, and not worked out from the code.
AFTER = dict(models={"features", "stage1", "stage2", "stage3", "inputs", "stage4"}, features={"stage1", "stage2", "stage3", "inputs", "stage4"},
             stage1={"inputs", "stage4"}, stage2={"inputs", "stage4"}, stage3={"inputs", "stage4"}, inputs={"stage4"}, stage4=set())


@pytest.fixture(scope="module")
def world(accepted_glass_run):
    with pytest.MonkeyPatch.context() as mp:
        yield accepted.install(accepted_glass_run, mp)
        accepted_glass_run.leave()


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
        ref = R.load("corrected_glass", "development", fold=k).value
        want, found = inference.infer(one_job(ref["bundle"]), ref["X"]), done.staged(k)
        assert list(done.rows(k).index) == list(want["rows"]) and list(done.refused(k)) == list(ref["refused"])
        both, stored = set(found) & set(want), set(done._fold[k].stored)
        for name in both:
            np.testing.assert_array_equal(found[name], want[name], err_msg=f"fold {k}, {name}")
        assert {"stage1_proba", "stage1_flag", "stage2_decision", "stage2_confidence", "router_score", "stage3_calibrated", "stage3_flag", "formula_terms",
                "R.score", "R.u", "R.decision", "action"} <= both
        within = {"rule", "ebm_terms", "features1", "features2", "features3"}
        assert within <= set(found) & stored and not within & set(want), "one call does not give these. They were compared with what PR 47 stored"
        assert set(found) <= set(want) | stored, "every value has something of PR 47 that it was compared with"
        seen += len(both)
    assert seen >= 5 * 12 and {"pass1", "pass2", "uncertain"} == set(done.table().stage2_decision)


def test_the_values_are_made_from_the_raw_rows(run):
    """A changed raw value goes through features, rules and the comparison with what is stored. Nothing stored hides it."""
    run.open()
    row = run.rows(0).index[4]
    before = run._fold[0].X.loc[row, "campaign"]
    run._fold[0].X.loc[row, "campaign"] = 30 if before < 6 else 1    # an input of Stages 2 and 3
    with pytest.raises(Mismatch, match=r"features of fold 0 does not repeat the stored result: features2 differs in \d of .*features3 differs in"):
        run.features()


def test_no_step_fits_a_model_or_asks_a_solver(lab, monkeypatch):
    """Counted at the learners and the solver themselves, and not by the meter of the workbench. Only the as-of features fit scalers, as PR 47's always do."""
    import pulp
    import sklearn.ensemble
    import sklearn.isotonic
    import sklearn.linear_model
    from interpret.glassbox._ebm._ebm import EBMModel
    made = []

    def watch(owner, name):
        real = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *a, **k: (made.append(f"{owner.__name__}.{name}"), real(*a, **k))[1])
    for owner, name in ((sklearn.linear_model.LogisticRegression, "fit"), (sklearn.ensemble.RandomForestClassifier, "fit"), (
            sklearn.isotonic.IsotonicRegression, "fit"), (EBMModel, "fit"), (pulp.LpProblem, "solve")):
        watch(owner, name)
    run = through(Replay(lab.experiment(ACTIVE, fold=1)))
    run.verify()
    for stage in (1, 3, 4):
        run.explain(stage, 1, run.rows(1).index[:5])
    for shown in (show.rulebook(run, 1), show.searches(run), show.recovery(), show.importance(run), show.shapes(run, 1), show.boundary(run)):
        assert shown.text
    assert made == [] and (run.work().fits == 0).all() and len(run.work()) == 8 and lab.folder.attempts() == []
    with contextlib.suppress(pulp.PulpError):
        pulp.LpProblem("one").solve(pulp.PULP_CBC_CMD(msg=0))
    assert made == ["LpProblem.solve"], "the watch does notice a solver"


def test_one_fold_gives_what_the_same_fold_gives_among_five_whatever_the_threads_around(done, lab):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(4):
        one = through(Replay(lab.experiment(ACTIVE, fold=3)))
        a, b = one.staged(3), done.staged(3)
        assert set(a) == set(b) and all(np.array_equal(a[n], b[n], equal_nan=a[n].dtype.kind == "f") for n in a)
        ids = one.rows(3).index[:200]
        for stage in (1, 3, 4):
            x, y = one.explain(stage, 3, ids), done.explain(stage, 3, ids)
            assert x.checks == y.checks and np.array_equal(x.values, y.values), "the size of a rounding difference is shown, so it is made on one thread too"
    said = one.verify().text
    assert "4 of 4" in said and one.where() == "outer rows of fold 3"


# =========================================================================== order and state
@pytest.mark.parametrize("step", [s for s in STEPS if s != "models"])
def test_a_step_without_its_inputs_says_what_to_run(run, step):
    needed = STEPS[step].reads
    assert set(needed) == {n for n in AFTER if step in AFTER[n] and (step != "stage4" or n != "features") and (step != "inputs" or n != "features")}
    for i, lacking in enumerate(needed):
        run._parts.clear()
        if i:
            through(run, CALL[needed[i - 1]])
        with pytest.raises(OutOfOrder) as said:
            getattr(run, CALL[step])()
        s = STEPS[lacking]
        assert f"reads {s.what}, and this run has none yet. Run {s.call} (Section {s.section})" in str(said.value)


@pytest.mark.parametrize("how", ["comparison", "error"])
@pytest.mark.parametrize("name", [s for s in STEPS if s not in ("models", "inputs")])
def test_a_step_that_fails_has_no_result_and_takes_what_hangs_on_it_along(lab, monkeypatch, name, how):
    run = through(Replay(lab.experiment(ACTIVE, fold=0)))
    run.verify()
    before = {n: run.part(n).digests for n in STEPS}
    field = dict(features="features1", stage1="stage1_proba", stage2="router_score", stage3="ebm_terms", stage4="formula_terms")[name]
    held, right, real = run._fold[0].stored, run._fold[0].stored[field], getattr(S, CALL[name])
    if how == "comparison":
        held[field] = np.array(right, float, order="C")
        held[field].reshape(-1)[3] += 1e-3
    else:
        monkeypatch.setattr(S, CALL[name], lambda *a: (_ for _ in ()).throw(MemoryError("customer 4711")))
    with pytest.raises(Mismatch if how == "comparison" else MemoryError):
        getattr(run, CALL[name])()
    left = set(STEPS) - {name} - AFTER[name]
    assert set(run._valid()) == left and run.checked == {} and run.failed["step"] == name and run.outdated() == [STEPS[n].what for n in STEPS if n not in left]
    for call in (run.verify, lambda: run.evidence(KEPT), lambda: show.ballots(run), lambda: show.examples(run, KEPT)):
        with pytest.raises(OutOfOrder):
            call()
    held[field] = right
    monkeypatch.setattr(S, CALL[name], real)
    getattr(run, CALL[name])()
    assert all(run.part(n).digests == before[n] for n in STEPS) and run.failed is None and run.checked, "the verification was about exactly these values"


def test_what_belongs_to_the_other_cascade_is_refused_with_the_right_call(done, world):
    for call, said in ((lambda: done.meta_features(), r"In GLASS three voters speak: run.votes\(\)"), (lambda: done.forests(0), r"has rules and no forests. "
                                                                                                                                r"run.rules\(0\) has them")):
        with pytest.raises(ReplayError, match=said):
            call()
    for call in (lambda: done.terms(2, 0), lambda: done.explain(2, 0, [1])):
        with pytest.raises(ReplayError, match="a router of rules adds nothing up"):
            call()
    for draw, arm in ((show.network, "OPAQUE"), (show.meta_features, "OPAQUE")):
        with pytest.raises(show.PresentationError, match="Stage [14] of GLASS|OPAQUE"):
            draw(done, 0) if draw is show.network else draw(done)


# =========================================================================== the votes and the boundary
def test_the_votes_are_what_the_formula_makes_of_the_stages(done):
    """Worked out from the outputs, the cuts and the weights alone, and against the terms of the sealed formula."""
    for k in done.folds:
        table, votes, model = done.table().query("fold == @k").set_index("row"), done.ballots(k), done.models(k)[3]
        base = done.models(k)[1].router.training_base_rate
        routed = (table.stage2_decision != "uncertain").to_numpy()
        for voter, estimate in (("lr", table.stage1_proba), ("ebm", table.stage3_calibrated)):
            assert (votes[voter, "estimate"] == estimate).all() and (votes[voter, "vote"] == (estimate >= model[voter])).all()
            np.testing.assert_allclose(votes[voter, "confidence"], (estimate - model[voter]).abs(), atol=1e-15)
        rate = np.where(table.stage2_decision == "pass1", 1 - table.stage2_confidence, table.stage2_confidence)
        side = np.where(table.stage2_decision == "pass1", base - rate, rate - base)
        np.testing.assert_allclose(votes["router", "confidence"], np.where(routed, np.maximum(side, 0), 0), atol=1e-12)
        assert (votes["router", "vote"] == np.select([table.stage2_decision == "pass1", table.stage2_decision == "pass2"], [0, 1], -1)).all()
        w = pd.DataFrame({v: votes[v, "weight"] for v in S.VOTERS})
        np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-15)
        assert (w.router[~routed] == 0).all() and w[routed].drop_duplicates().shape[0] == 1 == w[~routed].drop_duplicates().shape[0]
        assert w.lr[~routed].iloc[0] / w.ebm[~routed].iloc[0] == pytest.approx(w.lr[routed].iloc[0] / w.ebm[routed].iloc[0]), "the two keep their proportion"
        parts = pd.DataFrame({v: votes[v, "weight"] * votes[v, "confidence"] * votes[v, "vote"].map({1: 1, 0: -1, -1: 0}) for v in S.VOTERS})
        np.testing.assert_allclose(parts, done.terms(4, k), atol=1e-15)
        np.testing.assert_allclose(parts.sum(axis=1), table.stage4_score, atol=1e-15)
        assert ((table.stage4_score > 0) == (table.native_call == 1)).all()


def test_votes_that_the_sealed_formula_does_not_repeat_are_refused(run, monkeypatch):
    """``votes`` is shown before Stage 4 and cannot be compared with anything stored. If it told another story than the formula, Stage 4 would say so."""
    through(run, "stage3")
    real = S.votes
    monkeypatch.setattr(S, "votes", lambda bundle, inputs: {**(v := real(bundle, inputs)), "weight": v["weight"][:, [1, 0, 2]]})
    run.votes()
    with pytest.raises(Mismatch, match=r"the formula gives [\d,]+ votes another part than votes\(\) has shown") as said:
        run.stage4()
    facts = failures.safe("Mismatch", said.value.facts)
    assert facts["step"] == "stage4" and [f["field"] for f in facts["fields"]] == ["formula_terms"] and facts["fields"][0]["limit"] == 1e-9


@pytest.mark.parametrize("margin, call", [(0., 0), (-0., 0), (np.nextafter(0, 1), 1), (np.nextafter(0, -1), 0), (.3, 1), (-.3, 0)])
def test_a_margin_of_exactly_0_is_a_negative_call(margin, call):
    """The registered boundary of the formula (PR 47 Step 4A). OPAQUE's cut is the other way round, and must not be used here."""
    from corrected_stage4 import step4a as A
    formula = dict(terms=np.array([[margin, 0., 0.]]), decision=np.array([call]))
    score, decided, u, seen = A.formula_margin(formula)
    assert decided[0] == call and not np.any(seen["vote_differs_from_margin"]) and (u[0] >= A.CUT_U) == bool(call)
    assert A.CUT_U == np.nextafter(.5, 1) and score[0] == margin


def test_a_tie_goes_through_the_stage_as_a_negative_call_and_the_exhibit_shows_it(done):
    k, model = 0, done.models(0)[3]
    base = float(done.models(0)[1].router.training_base_rate)
    tie = pd.DataFrame(dict(stage1_proba=[model["lr"]] * 2, stage3_proba=[model["ebm"], np.nextafter(model["ebm"], 1)], route=["uncertain"] * 2,
                            router_score=[base] * 2, router_base_rate=[base] * 2))
    out = S.stage4(done._fold[k].bundle, tie)
    assert out["R.score"][0] == 0 and list(out["R.decision"]) == [0, 1] and out["R.score"][1] > 0
    votes = S.votes(done._fold[k].bundle, tie)
    assert (votes["vote"][0] == [1, 1, -1]).all() and votes["confidence"][0].sum() == 0, "both vote yes, and nobody is sure"
    said = show.boundary(done)
    sides, margins = said.frame("sides"), done.table().stage4_score
    assert list(sides["rows"]) == [(margins > 0).sum(), (margins == 0).sum(), (margins < 0).sum()] and sides["rows"].sum() == len(margins)
    assert list(sides["as_said"]) == list(sides["rows"]) and list(sides["call"]) == ["positive", "negative", "negative"]
    assert "A margin of 0 is a negative call. OPAQUE is the other way round" in " ".join(said.text.split())
    assert done.cuts(0)["stage4"] == np.nextafter(.5, 1), "on PR 47's scale from 0 to 1"


# =========================================================================== the exact terms
def test_the_terms_are_those_of_the_models_and_add_up(done):
    """Against the models' own functions and a sum of my own, for every row of every fold."""
    from scipy.special import expit
    for k in done.folds:
        first, _, producer, _ = done.models(k)
        X1, X3 = done.frame(1, k), done.frame(3, k)
        by_hand = (X1.to_numpy(float) - first.scaler.mean_) / first.scaler.scale_ * first.model.coef_[0]
        np.testing.assert_allclose(done.terms(1, k), by_hand, atol=1e-13)
        linear = by_hand.sum(axis=1) + first.model.intercept_[0]
        np.testing.assert_allclose(done.output(1, k).linear, linear, atol=1e-12)
        cal = first.calibrated_model.calibrator
        np.testing.assert_allclose(done.output(1, k).stage1_proba, expit(-(cal.a_ * linear + cal.b_)), atol=1e-12)
        machine = producer.serving.model
        np.testing.assert_allclose(expit(done.terms(3, k).sum(axis=1) + machine.intercept_[0]), machine.predict_proba(X3)[:, 1], atol=1e-12)
        np.testing.assert_array_equal(done.output(3, k).stage3_raw, machine.predict_proba(X3)[:, 1])
        for stage, columns in ((1, list(X1)), (3, list(machine.term_names_)), (4, ["lr", "ebm", "router"])):
            found = done.explain(stage, k, done.rows(k).index)
            assert list(found.terms) == columns and list(found.rows) == list(done.rows(k).index)
            np.testing.assert_allclose(found.base + found.values.sum(axis=1), found.total, atol=1e-12)
            np.testing.assert_allclose(found.values, done.terms(stage, k), atol=1e-12)
            assert all(c["passed"] and c["tolerance"] <= 1e-9 for c in found.checks.values())


def test_the_limit_is_the_registered_one_and_not_a_wider_one():
    from corrected_cascade import stage3, streams
    assert (stage3.TRACE_TOLERANCE, streams.TOLERANCE) == (1e-9, 1e-9)
    source = (accepted.M.BANK / "cascade_workbench" / "exact.py").read_text(encoding="utf-8")
    assert not re.search(r"\b1e-[0-8]\b", re.sub(r'""".*?"""', "", source, flags=re.S)), "no limit of its own"


@pytest.mark.parametrize("stage, what, check", [(1, "intercept", "lr_additive"), (1, "probability", "lr_probability"), (1, "terms", "lr_terms"), (
    3, "intercept", "ebm_additive"), (3, "raw", "ebm_raw"), (3, "terms", "ebm_terms"), (4, "terms", "formula_terms"), (4, "margin", "R.score"), (
        4, "call", "R.decision")])
@pytest.mark.parametrize("size, fails", [(4e-10, False), (2.5e-9, True)])
def test_terms_that_miss_the_score_are_an_error_and_nothing_is_shown(done, monkeypatch, stage, what, check, size, fails):
    """One part is another one than the stage had, by less than the registered limit or by more. A call may not be another one at all."""
    from selective_cascade.model_evidence import contributions as T
    ids = done.rows(0).index[:40]
    if stage == 4:
        terms, votes, given = done.terms(4, 0, ids), done.ballots(0, ids), done.output(4, 0, ids)
        if what == "terms":
            votes[("lr", "confidence")] = votes["lr", "confidence"] + size / votes["lr", "weight"]
        elif what == "margin":
            given["R.score"] = given["R.score"] + size
        else:
            given.loc[ids[0], "R.decision"] = 1 - given.loc[ids[0], "R.decision"]
        make, fails = lambda: X.formula(ids, terms, votes, given), fails or what == "call"
    else:
        name = dict([(1, "lr_trace"), (3, "ebm_trace")])[stage]
        real, key = getattr(T, name), dict(intercept="native", probability="probability", raw="raw", terms="terms")[what]
        monkeypatch.setattr(T, name, lambda *a: {**(t := real(*a)), key: t[key] + size})
        make = lambda: done.explain(stage, 0, ids)
    if not fails:
        assert make().checks[check]["passed"]
        return
    with pytest.raises(X.TermsError, match=f"Stage {stage}: in .* rows the terms do not lead to what the stage gave .*Nothing is explained") as said:
        make()
    facts = failures.safe("TermsError", said.value.facts)
    assert check in [f["field"] for f in facts["fields"]] and "unknown" not in json.dumps(facts)
    assert facts["category"] == "the terms do not add up to the score"
    if stage != 4:
        with pytest.raises(X.TermsError):
            show.contributions(done, stage, int(ids[0]))


def test_a_model_that_was_changed_after_its_stage_explains_nothing(run):
    through(run)
    first, _, producer, _ = run.models(0)
    first.model.coef_[0, 2] += .25
    with pytest.raises(X.TermsError, match="Stage 1: in"):
        run.explain(1, 0, run.rows(0).index[:30])
    first.model.coef_[0, 2] -= .25
    producer.serving.model.term_scores_[0][:] += .1
    with pytest.raises(X.TermsError, match="Stage 3: in"):
        show.mean_contributions(run, 3)
    with pytest.raises(Mismatch, match="Stage 3 of fold 0 does not repeat the stored result"):
        run.stage3()


# =========================================================================== the whole path at once
def test_the_verification_settles_what_the_gate_owes_and_the_terms_of_every_row(done, world):
    from cascade_workbench import reproduce as P
    owed = P.obligations(R._trust(), "glass")
    for k in done.folds:
        blocks = {b["block"]: b for b in done.checked[f"Fold {k}"]}
        assert set(blocks) == {K.REQUEST, K.STEP4B, K.STEP4A, K.TRACE, K.TERMS} and f"outer_{k}.glass.score_b{k}: trace" in owed[f"outer_{k}"]
        terms = blocks[K.TERMS]
        assert terms["status"] in K.HOLDS and {f["field"] for f in terms["fields"]} == set(P.RESIDUALS) and terms["decides"]
        assert sum(f["values"] for f in terms["fields"]) == 6 * len(done.rows(k)), "every row, and every check of PR 48"
    text = done.verify().text
    assert "5 of 5" in text and "27 of 27" in text and "4 of 4" in text


def test_a_term_that_is_not_the_sealed_one_breaks_the_verification(run, monkeypatch):
    from selective_cascade.model_evidence import contributions as T
    through(run)
    real = T.ebm_trace
    monkeypatch.setattr(T, "ebm_trace", lambda producer, X_: {**(t := real(producer, X_)), "raw": t["raw"] + 1e-6})
    with pytest.raises(Mismatch, match="does not repeat") as said:
        run.verify()
    facts = failures.safe("Mismatch", said.value.facts)
    assert facts["step"] == "verify" and {(f["field"], f["comparison"]) for f in facts["fields"]} == {("ebm_raw", K.TERMS)}
    assert not run.evidence().labelled and "NOT VERIFIED" in show.stage(run.evidence(), 3).text, "no label comes along after a failed verification"


def test_the_order_in_which_a_process_reads_a_rule_changes_no_word_of_the_verification(done, lab, monkeypatch):
    """The trace that PR 47 stored lists the conditions as its process read them. Here both sides are turned round, as another hash seed would do it."""
    trust = R._trust()
    changed = copy.deepcopy(trust.sources.step4b["outer"]["sites"])
    turned = 0
    for site in changed.values():
        for rule in site["trace"]["rules"]:
            turned += len(rule["segment"]) > 1
            rule["segment"] = list(reversed(rule["segment"]))
    assert turned
    run = through(Replay(lab.experiment(ACTIVE)))
    monkeypatch.setitem(run._trust.sources.step4b["outer"], "sites", changed)
    mine, theirs = run.verify().scientific(), done.verify().scientific()
    assert json.dumps(mine, default=str) == json.dumps(theirs, default=str)
    blocks = {b["block"]: b for b in run.checked["Fold 0"]}
    assert blocks[K.TRACE]["status"] == "exact" and all(f["differing"] == 0 for f in blocks[K.TRACE]["fields"])


# =========================================================================== customers
def test_a_customer_can_be_chosen_by_whom_the_call_overrules(done):
    t = done.table()
    leans = t.stage2_decision.map(dict(pass1=0, pass2=1))
    for stage, own in ((1, t.stage1_flag.astype(int)), (2, leans), (3, t.stage3_flag.astype(int))):
        want = set(t.row[own.notna() & (own != t.native_call)])
        assert set(done.customers(overruled=stage)) == want and want
    assert set(done.customers(overruled=2, route="pass1")) == set(t.row[(t.stage2_decision == "pass1") & (t.native_call == 1)])
    assert done.choose(0, overruled=3) == done.customers(overruled=3)[0]
    for wrong in (0, 4, True, "3"):
        with pytest.raises(ReplayError, match="name Stage 1, 2 or 3"):
            done.customers(overruled=wrong)


def test_a_new_customer_is_scored_by_the_frozen_cascade_and_no_training_row_is(world, lab):
    frozen = R.load("corrected_glass", "inference", stores=lab.stores)
    from corrected_stage4 import inference
    new = show.new_row(lab, dict(age=34, job=4, marital="single", education="university.degree", default="no", housing="yes", loan="no", contact="cellular",
                                 month="nov", day_of_week="thu", campaign=1, previous=0, **{
                                     "emp.var.rate": -1.1, "cons.price.idx": 94.767, "cons.conf.idx": -50.8, "euribor3m": 1.03, "nr.employed": 4963.6}))
    out = replay.infer(frozen, new)
    want = inference.infer(frozen.value.bundle, new)
    assert all(np.array_equal(out[n], want[n], equal_nan=out[n].dtype.kind == "f") for n in set(out) & set(want)) and out["R.decision"].shape == (1, )
    said = show.inference(frozen, new, out).text
    assert "inference: a frozen cascade scored new raw rows" in said and "Its rules are" in said and "Only" not in said.split("\n")[0]
    with pytest.raises(ReplayError, match="training"):
        replay.infer(frozen, world.population.X.iloc[[3]])


# =========================================================================== experiments of one's own
def test_another_formula_is_an_experiment_without_labels_until_it_was_evaluated(lab):
    """Stage 4 learned again with other weights. Its votes are its own, everything before it is the accepted one, and no outcome comes along by itself."""
    config = ACTIVE.override(stage4=dict(alpha=.05), name="nearly by accuracy")
    mine = lab.experiment(config, fold=1)
    with pytest.raises(ReplayError, match="has no complete set of models"):
        Replay(mine)
    assert go(mine).data["state"] == "completed"
    run = through(Replay(mine))
    run.verify()
    reference = through(Replay(lab.experiment(ACTIVE, fold=1)))
    assert not run.accepted and run.models(1)[3]["weights"] != reference.models(1)[3]["weights"]
    same = lambda stage, name: (run.output(stage, 1)[name] == reference.output(stage, 1)[name]).all()
    assert same(3, "stage3_raw") and not same(4, "R.score")
    e = run.evidence()
    assert not e.labelled and "was not evaluated" in e.why
    lean = show.rules_outer(run, 1)
    columns = {c for t in lean.tables for c in lean.frame(t).columns}
    assert not columns & {"here", "right", "subscribers", "caught"}, "no outcome without an evaluation"
    with pytest.raises(show.PresentationError, match="was not evaluated"):
        show.ranking(e, 3)
    mine.evaluate(say=lambda line: None)
    with pytest.raises(show.PresentationError):
        show.ranking(run.evidence(), 3)                              # an evaluation alone allows no curve: its use of the labels is entered and counted first
    curves.enter(mine)
    assert run.evidence().labelled and "right" in show.rules_outer(run, 1).frame("passes").columns
    assert lab.counts().data["counts"]["glass"]["K"] == 1


@pytest.mark.parametrize("kind", [KeyboardInterrupt, RuntimeError])
def test_an_evaluation_that_did_not_finish_gives_no_view_an_outcome(lab, kind):
    """The entry in the history is made, and then the evaluation is interrupted or fails. No view of the rules, the votes or a customer has an outcome then.
    After the evaluation has gone on and finished, exactly its rows have them."""
    config = ACTIVE.override(stage4=dict(alpha=.2 if kind is RuntimeError else .3), name="cut off")
    mine = lab.experiment(config, fold=3)
    go(mine)
    with breaking("in the step", kind), pytest.raises(kind) if kind is KeyboardInterrupt else contextlib.nullcontext():
        mine.evaluate(say=lambda line: None)
    run = through(Replay(mine))
    asked = lambda: (show.rules_outer(run, 3), show.ballots(run), show.overruled(run), show.routes(run.evidence()), show.decisions(run.evidence()))
    known = {"subscribers", "right", "rate", "here", "caught", "up_right", "down_right"}
    seen = lambda shown: known & {c for x in shown for t in x.tables for c in x.frame(t).columns}
    assert not run.evidence().labelled and "has no valid result" in run.evidence().why and seen(asked()) == set()
    row = run.choose(0)
    for ask in (lambda: show.outcome(run, row), lambda: show.ranking(run.evidence(), 3), lambda: show.tally(run.evidence()), lambda: curves.enter(mine)):
        with pytest.raises((show.PresentationError, ExperimentError)):
            ask()
    mine.evaluate(retry=kind is RuntimeError, say=lambda line: None)
    curves.enter(mine)
    assert run.evidence().labelled and list(run.evidence().frame.row) == list(mine.table(3).index) and seen(asked()) == known
    assert show.outcome(run, row).text


def test_a_router_of_ones_own_is_described_by_its_own_searches(done, lab, monkeypatch):
    """A genuine search for other rules on made-up rows. Its proof comes from its own evidence, and never from PR 47's seal."""
    config = ACTIVE.override(stage2=dict(bench.SMALL["glass"]["stage2"], max_pass1_rules=2), stage3=dict(max_rounds=60, max_bins=32, interactions="zero"),
                             name="two rules at most")
    mine = lab.experiment(config, fold=4)
    assert mine.plan.recovered == () and go(mine).data["state"] == "completed"
    monkeypatch.setattr(B, "sealed", lambda *a: (_ for _ in ()).throw(AssertionError("the seal is about another router")))
    run = through(Replay(mine))
    run.verify()
    rules, theirs = run.rules(4), done.rules(4)
    assert sum(r.step == "pass1" for r in rules) == 2 < sum(r.step == "pass1" for r in theirs) and B.identity(rules) != B.identity(theirs)
    proof = B.proof(run.models(4)[1])
    assert proof.phases == 14 and RU.proofs(run) == {4: proof} == RU.proofs(run.evidence()) == RU.proofs(show.read(mine))
    for shown in (show.stage(show.read(mine), 2), show.routes(run.evidence()), show.rulebook(run, 4), show.router(mine), show.searches(run)):
        assert "proved optimal" in shown.text.lower() and "not proved" not in shown.text
    assert show.searches(run).frame("contexts").empty and "seal" not in show.searches(run).text, "PR 47's seal is about other routers"
    assert len(run.models(4)[2].serving.model.term_names_) == 13, "the fixed design has no pair"


def test_a_search_without_a_set_of_rules_ends_its_context_and_gives_nothing_to_show(lab):
    """The registered floors on these few rows: too many rules of Pass 2 would have to meet them. The genuine selector says that no set exists. Nothing is
    loosened, nothing is scored, no label is read, and there is no router to look at."""
    mine = lab.experiment(ACTIVE.override(stage2=dict(max_pass1_rules=2), stage3=dict(interactions="zero"), name="no set of rules"), fold=2)
    scored = lambda: {n: v for n, v in lab.counts().data["counts"]["glass"].items() if n == "K" or "evaluat" in n}
    before = scored()
    said = go(mine)
    assert said.data["state"] == "failed" and "SelectorInfeasibleError" in said.text and "not accepted" in said.text
    with pytest.raises(ReplayError, match="has no complete set of models"):
        Replay(mine)
    for ask in (lambda: mine.evaluate(say=lambda line: None), lambda: show.read(mine).labels, lambda: curves.enter(mine)):
        with pytest.raises(Exception) as why:
            ask()
        assert not isinstance(why.value, (AttributeError, KeyError, TypeError)), why.value
    assert scored() == before and before, "nothing was scored, and no outer look was used up"
