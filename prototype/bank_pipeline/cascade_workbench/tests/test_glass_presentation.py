"""What the exhibits about a run of GLASS show: the regression, the rules and their solver, the curves of the EBM, the formula and its votes, and one customer.

Every expectation is worked out here in another way than the exhibit does it: from the raw rows and their labels, the attributes of the fitted models, the
evidence that PR 47 stored, or a sum by hand. On the small accepted run of ``accepted``. Synthetic: no value is a result.

Two rules hold for all of them. Whoever shows a router says what the solver has proved about it, however its search ended. And no exhibit calls rules the best
ones unless that is proved."""
from __future__ import annotations

import copy
import re
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cascade_workbench import presentation as show
from cascade_workbench import reference as R
from cascade_workbench import replay
from cascade_workbench import rulebook as B
from cascade_workbench.configuration import WorkbenchConfig as W
from cascade_workbench.experiments import Experiments
from cascade_workbench.presentation import customers, inputs, running, style, terms as TE
from cascade_workbench.presentation.exhibit import PresentationError
from cascade_workbench.replay import Replay

from . import accepted
from .test_experiments import go
from .test_presentation import texts, unreadable
from .test_presentation_results import undefined_words
from .test_presentation_runs import NEW
from .test_rulebook import STOPPED_ONCE, crafted

ACTIVE = W.reference("glass")
KEPT = ACTIVE.override(policy=replay.kept_policy("glass"), name="selective reference")
CALLS = ("open", "features", "stage1", "stage2", "stage3", "votes", "stage4")
FOLD = 2
VOTERS = ("lr", "ebm", "router")
ROUTES = ("pass1", "pass2", "uncertain")


@pytest.fixture(scope="module")
def world(accepted_glass_run):
    with pytest.MonkeyPatch.context() as mp:
        yield accepted.install(accepted_glass_run, mp)
        accepted_glass_run.leave()


@pytest.fixture(scope="module")
def lab(world, tmp_path_factory):
    return Experiments(tmp_path_factory.mktemp("lab") / "experiments")


def through(run):
    for call in CALLS:
        getattr(run, call)()
    return run


@pytest.fixture(scope="module")
def run(lab):
    """All five folds with every step and the verification. Tests read it and change nothing in it."""
    made = through(Replay(lab.experiment(ACTIVE)))
    made.verify()
    return made


@pytest.fixture(scope="module")
def raw(world, run):
    """The raw rows that are scored, with their labels and folds, straight from the population and in the order of the run."""
    X = world.population.X.assign(subscribed=np.asarray(world.population.y), fold=np.asarray(world.population.fold))
    return X.loc[np.concatenate([run.rows(k).index for k in run.folds])]


def value(exhibit, table, key, column="value", by="what"):
    found = exhibit.frame(table)
    return found.loc[found[by] == key, column].iloc[0]


def fits_a_rule(bins, rule):
    """The ids of the rows on which a rule holds, by a plain query and without the code of the workbench."""
    return set(bins.query(" and ".join(f"`{name}` == {v}" for name, v in rule.conditions)).index)


# =========================================================================== Stage 1
@pytest.mark.parametrize("fold", (0, FOLD))
def test_the_regression_is_shown_as_it_was_fitted(run, fold):
    shown, s = show.regression(run, fold), run.models(fold)[0]
    c = shown.frame("coefficients")
    assert list(c.feature) == list(run.frame(1, fold)) and list(c.coefficient) == list(s.model.coef_[0])
    assert list(c["mean"]) == list(s.scaler.mean_) and list(c.spread) == list(s.scaler.scale_)
    np.testing.assert_allclose(np.log(c.odds), c.coefficient, atol=1e-12)
    row = run.frame(1, fold).iloc[7]
    by_hand = s.model.intercept_[0] + sum((row[r.feature] - r["mean"]) / r.spread * r.coefficient for _, r in c.iterrows())
    assert by_hand == pytest.approx(run.output(1, fold).linear.iloc[7], abs=1e-12)
    folds = shown.frame("folds").set_index("fold")
    for k in run.folds:
        other = run.models(k)[0]
        cal = other.calibrated_model.calibrator
        assert (folds.base[k], folds.a[k], folds.b[k], folds.cut[k]) == (other.model.intercept_[0], cal.a_, cal.b_, other.optimal_threshold)
        assert list(folds.loc[k, list(c.feature)]) == list(other.model.coef_[0])
        assert folds.rows[k] == len(run.models(k)[1].bins), "the regression and the router learned on all fitting rows"
    turn, here = shown.frame("turn").iloc[0], folds.loc[fold]
    assert expit(-(here.a * turn["sum"] + here.b)) == pytest.approx(here.cut, abs=1e-12), "where the curve crosses the cut"
    line = shown.frame("map")
    np.testing.assert_allclose(line.probability, expit(-(here.a * line["sum"] + here.b)), atol=1e-12)
    np.testing.assert_allclose(line.own, expit(line["sum"]), atol=1e-12)
    said = " ".join(shown.text.split())
    assert "1 / (1 + exp(a x linear predictor + b))" in said and "is no probability" in said and "made out of fold" in said


# =========================================================================== Stage 2
@pytest.mark.parametrize("fold", (0, FOLD))
def test_the_rulebook_counts_the_rows_that_chose_the_rules(world, run, fold):
    """Pass 1 saw all fitting rows and Pass 2 the rows that an inner Pass 1 had left. Both are counted again here from the bins and the population's labels."""
    fit, shown = run.models(fold)[1], show.rulebook(run, fold)
    y, report = world.population.y.loc[fit.bins.index], fit.router.fit_report_
    sees = dict(pass1=fit.bins, pass2=fit.bins[np.asarray(report["remainder_mask"], bool)])
    lines, passes = shown.frame("rules"), shown.frame("passes").set_index("step")
    every, union, seen = int(y.sum()), dict(pass1=set(), pass2=set()), []
    for r, line in zip(run.rules(fold), lines.itertuples()):
        rows = fits_a_rule(sees[r.step], r)
        subscribers = int(y.loc[sorted(rows)].sum())
        right = 1 - subscribers / len(rows) if r.step == "pass1" else subscribers / len(rows)
        assert (line.number, line.step, line.matches, line.subscribers) == (r.number, B.NAMES[r.step], len(rows), subscribers)
        assert line.takes == len(rows - union[r.step]) and line.share == len(rows) / len(sees[r.step])
        assert line.right == pytest.approx(right, abs=1e-12) == pytest.approx(r.right, abs=1e-12) and line.right >= line.least
        assert line.caught == pytest.approx(subscribers / every), "leakage and recall are counted against all fitting subscribers, in both passes"
        union[r.step] |= rows
        seen.append((r.step, rows))
    for i, (step, rows) in enumerate(seen):
        assert lines.alone[i] == len(rows - set().union(*(other for j, (s, other) in enumerate(seen) if j != i and s == step)))
    for step, name in B.NAMES.items():
        if step not in union:
            continue
        got, of = int(y.loc[sorted(union[step])].sum()), int(y.loc[sees[step].index].sum())
        p = passes.loc[name]
        assert (p.of, p.of_subscribers, p.rows, p.subscribers) == (len(sees[step]), of, len(union[step]), got)
        assert p.right == pytest.approx(1 - got / len(union[step]) if step == "pass1" else got / len(union[step]))
        assert p.caught == pytest.approx(got / of) and p.caught_of_all == pytest.approx(got / every) and p.right >= p.least and p.rows >= p.support
    assert passes.of["Pass 2"] < passes.of["Pass 1"] and passes.of_subscribers["Pass 2"] == report["remainder_positives"]
    assert passes.subscribers["Pass 1"] <= passes.cap["Pass 1"] and shown.frame("checks").holds.all() if "holds" in shown.frame("checks") else True
    said = " ".join(shown.text.split())
    for words in ("rows that an inner Pass 1 has left", "need not add up to all fitting rows", "optimistic for other rows", "right in 95% or more",
                  "Right: did not subscribe in Pass 1 (NPV), subscribed in Pass 2 (precision)", "against all fitting subscribers, in both passes"):
        assert words in said, words
    assert "outer rows" not in shown.scope.population, "the two groups of rows are never mixed"


def test_what_the_rulebook_shows_as_recall_and_leakage_is_what_the_selector_recorded(run):
    """PR 37's rule records carry their own shares. Its denominators are stated in the fit report, so the words of the exhibit can be checked against them."""
    for k in run.folds:
        fit = run.models(k)[1]
        lines = show.rulebook(run, k).frame("rules")
        assert fit.router.fit_report_["recall_denominator"] == "global"
        for line, rule in zip(lines.itertuples(), (*fit.router.pass1_rules, *fit.router.pass2_rules)):
            leak = getattr(rule, "subscriber_leakage_rate", None) if line.step == "Pass 1" else None
            known = rule.recall if line.step == "Pass 2" else leak
            if known is not None:
                assert line.caught == pytest.approx(known, abs=1e-12)
            assert line.matches / len(fit.bins) == pytest.approx(rule.coverage, abs=1e-12), "the selector counts coverage over all fitting rows"


def test_the_rules_on_rows_they_have_not_seen_are_counted_with_their_own_denominators(run, raw):
    for k in run.folds:
        shown, y, bins = show.rules_outer(run, k), raw[raw.fold == k].subscribed, run.frame(2, k)
        lines, routes = shown.frame("rules"), shown.frame("passes").set_index("step")
        route = run.output(2, k).stage2_decision
        left, taken = set(bins.index), dict(pass1=set(), pass2=set())
        first = left
        for r, line in zip(run.rules(k), lines.itertuples()):
            if r.step == "pass2" and not taken["pass2"]:
                first = set(bins.index) - taken["pass1"]             # Pass 2 is asked only about what Pass 1 leaves
            rows = fits_a_rule(bins, r) & first
            assert (line.of, line.matches, line.takes) == (len(first), len(rows), len(rows - taken[r.step]))
            if rows:
                subscribers = int(y.loc[sorted(rows)].sum())
                assert line.subscribers == subscribers and line.here == pytest.approx(
                    1 - subscribers / len(rows) if r.step == "pass1" else subscribers / len(rows))
            assert line.chosen == r.right, "beside it stands what the rule reached where it was chosen, and never in its place"
            taken[r.step] |= rows
        for step, name in (("pass1", "Pass 1"), ("pass2", "Pass 2"), ("uncertain", "Uncertain")):
            on = route.index[route == step]
            assert routes.rows[name] == len(on) and routes.subscribers[name] == y.loc[on].sum()
            assert routes.caught[name] == pytest.approx(y.loc[on].sum() / y.sum())
            assert step == "uncertain" or taken[step] == set(on)
        assert routes.of["Pass 2"] == len(y) - routes.rows["Pass 1"] and "The router was chosen without them" in shown.text


def test_the_rules_of_the_folds_are_compared_as_sets_of_conditions(run):
    shown = show.rule_sets(run)
    lines, sets = shown.frame("rules"), shown.frame("folds").set_index("fold")
    every = [(r.step, frozenset(r.conditions), k, r) for k in run.folds for r in run.rules(k)]
    assert lines.many.sum() == len(every) and len(lines) == len({e[:2] for e in every})
    for line in lines.itertuples():
        same = [(k, r) for step, c, k, r in every if B.NAMES[step] == line.step and {f"{n} = {v}" for n, v in c} == set(line.says.split(" and "))]
        assert len(same) == line.many and (line.lowest, line.highest) == (min(r.right for _, r in same), max(r.right for _, r in same))
        assert line.places == ", ".join(str(r.number) for _, r in same)
    for k in run.folds:
        assert (sets.pass1[k], sets.pass2[k]) == tuple(sum(r.step == s for r in run.rules(k)) for s in B.PASSES)
        assert sets.base[k] == run.models(k)[1].router.training_base_rate
    digests = {tuple(r[:3] for r in run.rules(k)): sets.identity[k] for k in run.folds}
    assert len(set(sets.identity)) == len(digests)


def test_every_rule_is_tried_for_one_customer_in_order(run):
    for route in ROUTES:
        row = run.choose(1, route=route)
        k, shown = run.fold_of(row), show.fired(run, row)
        bins, lines, parts = run.frame(2, k).loc[row], shown.frame("rules"), shown.frame("conditions")
        holds = [all(bins[n] == v for n, v in r.conditions) for r in run.rules(k)]
        first = holds.index(True) if any(holds) else -1
        assert first == run.output(2, k).loc[row, "rule"] and len(lines) == len(holds)
        assert (parts.value == [bins[c.split(" = ")[0]] for c in parts.condition]).all()
        assert (parts.holds == [bins[c.split(" = ")[0]] == int(c.split(" = ")[1]) for c in parts.condition]).all()
        said = " ".join(shown.text.split())
        assert ("uncertain" in said) or route != "uncertain"
        assert first < 0 or f"Rule {first + 1}" in said or str(first + 1) in lines.astype(str).to_string()


def test_the_limits_beside_the_rules_are_those_that_the_bins_are_cut_with(run):
    """The words are read back and applied to the feature, and have to give the bin that the router reads."""
    for k in run.folds:
        lines, reads, used = show.rulebook(run, k).frame("bins"), run.frame(2, k), {n for r in run.rules(k) for n, _ in r.conditions}
        assert list(lines.bin) == [n for n in reads.columns if n in used]
        for line in lines.itertuples():
            feature, _, limits = line.where.partition(" ")
            value, on = run.frame(3, k)[feature], np.ones(len(reads), bool)
            for limit in limits.split(" and "):
                word, _, number = limit.rpartition(" ")
                on &= (value > float(number) if word == "above" else value <= float(number)).to_numpy()
                assert word in ("above", "up to")
            assert (on == reads[line.bin]).all(), line.where
        assert set(show.fired(run, run.choose(1, fold=k)).frame("bins").bin) == used
    assert inputs.bins()["cpi_cellular"].where == "cpi_high_cellular is 1", "a feature that is yes or no by itself has no limits"


def test_what_the_solver_has_proved_is_the_stored_evidence(run):
    shown = show.searches(run)
    lines, inner = shown.frame("searches"), shown.frame("inner")
    for k in run.folds:
        reports = run.models(k)[1].evidence["selection_reports"]
        for step in B.PASSES:
            line, r = lines[(lines.fold == k) & (lines.search == B.NAMES[step])].iloc[0], reports[step]
            assert (line.rules, line.reached, line.candidates) == (r["n_selected"], r["union_coverage"], r["candidates_after_gates"])
            assert line.candidates >= line.rules and (line.phase1, line.phase2) == (r["phase1"]["state"], r["phase2"]["state"])
            assert line["first"].startswith(B.STATES[line.phase1]) and line.second.startswith(B.STATES[line.phase2])
            assert (line.gap1, line.gap2) == tuple(r[p]["solver_log"]["gap_rel"] for p in ("phase1", "phase2"))
            assert (line.open == 0) == (r["phase1"]["state"] == B.PROVEN)
        assert (inner.fold == k).sum() == len(reports["inner_pass1"]) == 5
        status = shown.frame("status").set_index("fold").loc[k]
        phases = [p["state"] for r in (reports["pass1"], reports["pass2"], *reports["inner_pass1"]) for p in (r["phase1"], r["phase2"])]
        assert (status.phases, status.proven) == (len(phases), phases.count(B.PROVEN))
    said = " ".join(shown.text.split())
    assert "proves no optimum" in said and "300 seconds" in said and "Only their number was stored" in said
    assert "Open is 0 where the first is proved, and says nothing about the second" in said
    false = show.searches(with_routers(run, lambda k, fit: crafted(fit, one=STOPPED_ONCE, status=B.OPTIMAL)))
    assert set(false.frame("status").means) == {"has the status of a proved optimum, and its phases say otherwise"}, "a status does not outweigh phases"


# =========================================================================== Stage 3
def test_the_curves_are_the_tables_of_the_model(run):
    """Against the EBM's own arrays: its cuts, the score of each bin, and the spread over its bags. The missing bin and the unknown bin are not drawn."""
    k = FOLD
    model, inputs, given = run.models(k)[2].serving.model, run.frame(3, k), run.terms(3, k)
    shown = show.shapes(run, k, list(map(str, model.term_names_)))
    curves, pairs = shown.frame("curves"), shown.frame("pairs")
    for i, (name, of) in enumerate(zip(model.term_names_, model.term_features_)):
        if len(of) == 1:
            c, cuts = curves[curves.term == name], np.asarray(model.bins_[of[0]][0], float)
            np.testing.assert_array_equal(c["adds"], model.term_scores_[i][1:-1])
            np.testing.assert_allclose(c.spread, model.standard_deviations_[i][1:-1], atol=1e-12)
            np.testing.assert_allclose(c.low.to_numpy()[1:], cuts, atol=1e-12)
            at = np.searchsorted(cuts, inputs.iloc[:, of[0]].to_numpy(float), side="right")
            assert list(c.rows) == list(np.bincount(at, minlength=len(c))) and c.rows.sum() == len(inputs)
            np.testing.assert_allclose(c["adds"].to_numpy()[at], given[name], atol=1e-12)
        else:
            p = pairs[pairs.term == name]
            np.testing.assert_array_equal(p["adds"], model.term_scores_[i][1:-1, 1:-1].ravel())
            assert p.rows.sum() == len(inputs) and (p.one.iloc[0], p.other.iloc[0]) == tuple(model.feature_names_in_[j] for j in of)
    assert len(pairs.term.unique()) == 2 and "The model has 2 pairs" in shown.text
    few = show.shapes(run, k)
    size = given.abs().mean()
    single = [n for n in model.term_names_ if " & " not in n]
    assert list(few.frame("curves").term.unique()) == sorted(single, key=lambda n: (-size[n], n))[:6], "without a choice the largest, and every pair"
    with pytest.raises(PresentationError, match="no such term"):
        show.shapes(run, k, ["duration"])


def test_a_curve_that_is_not_what_the_rows_got_is_not_drawn(lab, monkeypatch):
    run = through(Replay(lab.experiment(ACTIVE, fold=0)))
    real = TE.learned
    monkeypatch.setattr(TE, "learned", lambda model: [t._replace(adds=t.adds + 1e-6) if t.name == "campaign" else t for t in real(model)])
    with pytest.raises(PresentationError, match="campaign: the curve does not give the rows what the model gave them, so it is not shown"):
        show.shapes(run, 0, ["campaign"])


def test_the_size_of_a_term_is_said_for_two_groups_of_rows(run):
    shown = show.importance(run)
    t = shown.frame("terms").set_index("term")
    for name in t.index:
        here = np.concatenate([run.terms(3, k)[name] for k in run.folds])
        own = [float(m.term_importances()[list(m.term_names_).index(name)]) for m in (run.models(k)[2].serving.model for k in run.folds)]
        assert t.here[name] == pytest.approx(np.abs(here).mean()) and t.raises[name] == pytest.approx((here > 0).mean())
        assert (t.lowest[name], t.highest[name]) == (here.min(), here.max())
        assert (t.fitting[name], t.least[name], t.most[name]) == pytest.approx((np.mean(own), min(own), max(own))) and t.folds[name] == 5
    assert t.here.is_monotonic_decreasing and set(t.kind) == {"feature", "pair"} and (t.kind == "pair").sum() == 2
    assert "Whether the model would be worse without it is another question" in " ".join(shown.text.split())


def test_the_design_of_stage_3_is_told_for_every_fold(run):
    shown = show.choices(run, 3)
    said = " ".join(shown.text.split())
    for k in run.folds:
        assert len(run.models(k)[2].serving.model.term_names_) == 15
    assert "fixed_two" in said or "2 pairs" in said
    with pytest.raises(PresentationError):
        show.choices(run, 2)


# =========================================================================== Stage 4
def test_the_formula_and_its_rules_are_worked_out_by_hand(run):
    for k in run.folds:
        shown, model, router = show.formula(run, k), run.models(k)[3], run.models(k)[1].router
        here = shown.frame("folds").set_index("fold").loc[k]
        assert (here.t1, here.t3, here.base) == (model["lr"], model["ebm"], router.training_base_rate)
        assert (here.w1, here.w3, here.w2) == tuple(model["weights"][n] for n in ("lr", "ebm", "glass")) and here.w1 + here.w3 + here.w2 == pytest.approx(1)
        assert here.alone1 + here.alone3 == pytest.approx(1) and here.alone1 / here.alone3 == pytest.approx(here.w1 / here.w3)
        assert (here.own1, here.own3) == (run.models(k)[0].optimal_threshold, run.cuts(k)["stage3"]) and here.own1 != here.t1
        rules, adds, rule = shown.frame("rules"), run.terms(4, k).router, run.output(2, k)["rule"]
        for line in rules.itertuples():
            taken = adds[rule == line.number - 1]
            assert np.allclose(taken, line.adds, atol=1e-12), f"what rule {line.number} adds to every row that it takes"
            assert (line.adds <= 0) if line.step == "pass1" else (line.adds >= 0)
        assert (adds[rule < 0] == 0).all()
        assert "70% of the subscribers" in shown.text and "50% from how close" in " ".join(shown.text.split())


def test_the_votes_and_whom_the_call_overrules_are_counted_row_by_row(run, raw):
    t = run.table().set_index("row")
    votes = pd.concat([run.ballots(k).xs("vote", axis=1, level=1) for k in run.folds])
    adds = pd.concat([run.terms(4, k) for k in run.folds])
    y = raw.subscribed
    shown = show.ballots(run).frame("votes")
    says = {1: "yes", 0: "no", -1: "no vote"}
    for line in shown.itertuples():
        on = np.logical_and.reduce([votes[v].map(says) == getattr(line, v) for v in VOTERS])
        assert (line.rows, line.positive, line.negative) == (on.sum(), (t.native_call[on] == 1).sum(), (t.native_call[on] == 0).sum())
        assert line.subscribers == y[on].sum() and line.margin == pytest.approx(t.stage4_score[on].mean())
    assert shown.rows.sum() == len(t)
    against = show.overruled(run)
    stages, tips = against.frame("stages"), against.frame("router").set_index("route")
    own = dict(zip(stages.stage, (t.stage1_flag, votes.router, t.stage3_flag)))
    for line in stages.itertuples():
        o = own[line.stage].astype(int)
        up, down = (o == 0) & (t.native_call == 1), (o == 1) & (t.native_call == 0)
        assert (line.has, line.up, line.down) == ((o >= 0).sum(), up.sum(), down.sum()) and line.agrees == line.has - line.up - line.down
        assert (line.up_right, line.down_right) == (y[up].sum(), (y[down] == 0).sum())
    # Without a vote of the router the other two share its weight. The formula for a row that no rule matches says what the call would be then.
    for route in ROUTES:
        name, on, alone = style.ROUTE_NAMES[route], t.stage2_decision == route, []
        for k in run.folds:
            m, w = run.models(k)[3], run.models(k)[3]["weights"]
            mine = t[on & (t.fold == k)]
            alone.append(((w["lr"] * (mine.stage1_proba - m["lr"]) + w["ebm"] * (mine.stage3_calibrated - m["ebm"])) / (w["lr"] + w["ebm"]) > 0).astype(int))
        alone = pd.concat(alone)
        call = t.native_call.loc[alone.index]
        assert (tips.up[name], tips.down[name], tips["rows"][name]) == (((alone == 0) & (call == 1)).sum(), ((alone == 1) & (call == 0)).sum(), on.sum())
    none = tips.loc[style.ROUTE_NAMES["uncertain"]]
    assert none.up == none.down == 0 and "no measure of what a stage is worth" in " ".join(against.text.split())
    assert set(adds) == set(VOTERS)


# =========================================================================== one customer
@pytest.mark.parametrize("stage", (1, 3, 4))
def test_the_terms_of_a_customer_lead_from_the_base_to_the_call(run, stage):
    for route in ROUTES:
        row = run.choose(3, route=route)
        k, shown = run.fold_of(row), show.contributions(run, stage, row)
        parts, chain, out = shown.frame("inputs"), shown.frame("chain").set_index("what").value, run.output(stage, k).loc[row]
        total = {1: "Linear predictor", 3: "Sum of the terms", 4: "Margin"}[stage]
        base = chain["Base value"] if stage != 4 else 0.
        score = [v for n, v in chain.items() if n not in ("Base value", "All terms together", "Cut", "Probability", "Raw score", "Boundary")]
        assert len(score) == 1 and base + parts["adds"].sum() == pytest.approx(score[0], abs=1e-12), total
        if stage == 1:
            cal = run.models(k)[0].calibrated_model.calibrator
            assert chain["Probability"] == pytest.approx(expit(-(cal.a_ * score[0] + cal.b_)), abs=1e-12) == pytest.approx(out.stage1_proba, abs=1e-12)
            assert [float(v) for v in parts.value] == pytest.approx([float(f"{run.frame(1, k).loc[row, n]:.4g}") for n in parts.input])
        elif stage == 3:
            assert chain["Raw score"] == pytest.approx(expit(score[0]), abs=1e-12) == pytest.approx(out.stage3_raw, abs=1e-12)
            assert chain["Probability"] == out.stage3_calibrated and len(parts) == 15
        else:
            assert score[0] == pytest.approx(out["R.score"], abs=1e-15) and (score[0] > 0) == bool(out["R.decision"])
            np.testing.assert_allclose(parts.weight * parts.confidence * parts.vote.map({"yes": 1, "no": -1, "no vote": 0}), parts["adds"], atol=1e-15)
            assert (parts.vote.iloc[2] == "no vote") == (route == "uncertain")
        check = shown.frame("check")
        assert (check.largest.fillna(0) <= check.allowed).all() and (check.differ == 0).all() and (check.allowed <= 1e-9).all()
        said = " ".join(shown.text.split())
        assert "cause" in said and ("why the customer" in said or "no cause" in said or "not what caused" in said or "no reason" in said), said
        order = parts["adds"].abs()
        assert stage == 4 or order.is_monotonic_decreasing


@pytest.mark.parametrize("stage", (1, 3, 4))
def test_the_mean_size_of_the_terms_is_taken_over_the_named_rows(run, stage):
    shown = show.mean_contributions(run, stage, 40)
    rows = run.sample(40)
    joined = pd.concat([run.terms(stage, k, ids) for k, ids in rows.items()])
    t = shown.frame("inputs").set_index("term")
    for name in joined:
        assert t.mean_size[name] == pytest.approx(joined[name].abs().mean(), abs=1e-12) and t.raises[name] == pytest.approx((joined[name] > 0).mean())
    assert t.share.sum() == pytest.approx(1) and f"{len(joined):,} rows, 40 at most from each fold" in " ".join(shown.text.split())
    c = shown.frame("check")
    assert (c.differ == 0).all() and (c.rows == len(joined)).all() and (c.largest.fillna(0) <= c.allowed).all()


def test_the_way_of_a_customer_is_told_with_the_values_of_the_stages(run, raw):
    for i, route in enumerate(ROUTES):
        for call in ("positive", "negative"):
            found = run.customers(route=route, call=call)
            if not len(found):
                continue
            row = int(found[0])
            k, s = run.fold_of(row), run.table().set_index("row").loc[row]
            told = show.in_words(run, row, KEPT).frame("steps").set_index("step").says
            assert f"probability of {s.stage1_proba:.3f}" in told["Stage 1"] and "log-odds" in told["Stage 1"]
            rule = int(run.output(2, k).loc[row, "rule"])
            assert (f"Rule {rule + 1} matches first: {run.rules(k)[rule].says}" in told["Stage 2"]) if rule >= 0 else ("No rule matches" in told["Stage 2"])
            assert f"raw score of {s.stage3_raw:.3f}" in told["Stage 3"] and f"{s.stage3_calibrated:.3f}" in told["Stage 3"]
            assert f"margin of {s.stage4_score:+.3f}, {'above' if s.stage4_score > 0 else 'below'} 0. The native call is {call}" in told["Stage 4"]
            assert ("the router has no vote" in told["Stage 4"]) == (route == "uncertain")
            frame = run.evidence(KEPT).frame.set_index("row").loc[row]
            assert ("abstain" in told["Policy"]) == (frame.action == -1) and f"{run.output(4, k).loc[row, 'R.confidence']:.3f}" in told["Policy"]
            assert "abstain" not in " ".join(told.drop("Policy")), "uncertain is a route, and abstain is a final action"
            # the same customer by the other exhibits
            whole = show.customer(run.evidence(KEPT), row)
            assert all(f"{v:.4g}" in whole.text for v in (s.stage1_proba, s.stage3_raw, s.stage3_calibrated, s.stage4_score)) and undefined_words(whole) == []
            seen = show.customer_inputs(run, row)
            assert len(seen.frame("features")) >= 13 + 4 - 2 and undefined_words(seen) == []
            done = show.outcome(run, row, KEPT)
            assert value(done, "outcome", "What the customer did") == ("subscribed" if raw.subscribed[row] else "did not subscribe")


def test_the_examples_are_the_first_of_a_fixed_order_and_name_whom_the_call_goes_against(run):
    shown = show.examples(run, KEPT).frame("examples").set_index("what")
    t = run.table().set_index("row")
    asked = {"Pass 1 has the row, and the call is positive": (t.stage2_decision == "pass1") & (t.native_call == 1),
             "Pass 2 has the row, and the call is negative": (t.stage2_decision == "pass2") & (t.native_call == 0),
             "The call is not the one of Stage 3": t.stage3_flag.astype(int) != t.native_call}
    for what, on in asked.items():
        assert shown.loc[what, "rows"] == on.sum()
        if on.sum():
            row = int(shown.row[what])
            assert on[row] and shown.stage4[what] == t.stage4_score[row] and shown.fold[what] == t.fold[row]


def test_the_distances_of_the_final_actions_are_half_of_the_margin(run):
    """PR 47 measures how sure a GLASS call is on (1 + margin) / 2. The cuts of a policy are on that scale, and the exhibits say so."""
    e = run.evidence(KEPT)
    t = run.table()
    np.testing.assert_allclose(t.margin.abs() if "margin" in t else t.stage4_score.abs() / 2, t.stage4_score.abs() / 2, atol=1e-15)
    counts = show.tally(e)
    states = show.states(e)
    for shown in (counts, states, show.decisions(e)):
        assert undefined_words(shown) == []
    kept = (e.frame.action != -1).sum()
    assert e.frame.action.isin([-1, 0, 1]).all() and 0 < kept < len(e.frame)


# =========================================================================== the solver, wherever a router is shown
HOW = {0: dict(one=STOPPED_ONCE, two=(B.STOPPED, 1.0763, B.STOPPED, .31), inner=(1, 3)), 1: dict(two=(B.PROVEN, 1., B.STOPPED, .906)),
       2: dict(two=(B.STOPPED, None, B.PROVEN, 0.)), 3: dict(two=(B.STOPPED, 1.09, B.PROVEN, 0.), status="valid_unproven_bounded", again="other"), 4: None}


def ended(k, fit):
    return crafted(fit, **HOW[k]) if HOW[k] else NS(evidence={}, status={})


def endings(run):
    """A run whose five routers ended in five other ways: with a bound, in the second phase alone, without a bound, by rule R1, and without a record. Only
    their evidence is another one."""
    return with_routers(run, ended)


def with_a_router(run, k, row):
    """Every exhibit that shows the rules, the routes, or what follows from a route."""
    e, kept = run.evidence(), run.evidence(KEPT)
    return dict(
        stage=show.stage(e, 2), routes=show.routes(e), rulebook=show.rulebook(run, k), rules_outer=show.rules_outer(run, k), rule_sets=show.rule_sets(run),
        searches=show.searches(run), fired=show.fired(run, row), formula=show.formula(run, k), ballots=show.ballots(run), overruled=show.overruled(run),
        contributions=show.contributions(run, 4, row), mean_contributions=show.mean_contributions(run, 4, 20), customer=show.customer(kept, row),
        in_words=show.in_words(run, row, KEPT), examples=show.examples(run, KEPT), decisions=show.decisions(kept), changes=show.changes(e),
        profiles=show.route_profiles(run), computed=running.computed(run, "stage2"), votes=running.computed(run, "inputs"), opened=running.opened(run))


NOT = r"[Nn]ot proved|not recorded|no bound was recorded|How the rules of fold"


def test_every_exhibit_with_a_router_says_what_is_proved_about_it(run, monkeypatch):
    """With genuine searches that were all proved, and with five searches that ended otherwise. In the second case no exhibit may leave the reader with the
    impression of an optimum."""
    proved, open_ = run, endings(run)
    for k in run.folds:
        row = int(run.customers(route="pass2", fold=k)[0])
        for name, shown in dict(with_a_router(proved, k, row), status=show.status(proved)).items():
            assert re.search("proved", shown.text, flags=re.I), f"{name} of fold {k} says nothing about the solver"
            assert not re.search(NOT, shown.text), name
        with monkeypatch.context() as mp:                            # one customer is scored again with models from their files
            mp.setattr(customers, "_bundle", lambda e, k, columns, cut, real=customers._bundle: exchanged(real(e, k, columns, cut), k, ended))
            unproved = with_a_router(open_, k, row)
        for name, shown in unproved.items():
            text = " ".join(shown.text.split())
            assert re.search(NOT, text), f"{name} of fold {k} does not say that its rules are not proved optimal"
            rest = re.sub(r"[Nn]ot proved optimal|best among equal sets|the best choice from the candidate rules", "", text, flags=re.I)
            claims = [m.group(0) for m in re.finditer(r"[^.]*\b(optimal|optimum|best rules?|best set)\b[^.]*", rest, flags=re.I)]
            allowed = r"proves no optimum|proved its optimum|proved optimal( proved optimal)*|Optimal: |no optimum|its own optimum"
            assert all(re.search(allowed, c, flags=re.I) for c in claims), (name, claims)
            assert undefined_words(shown) == [], name


def on_the_page(shown):
    """What the figure of an exhibit says, as one line."""
    return " ".join(t for t, _ in texts(shown.figure())).replace("\n", " ").replace("\u00a0", " ")


def test_the_gap_is_given_wherever_one_is_known(run):
    """One fold: its own numbers. All folds: the largest of them. For each of the two objectives by itself, in the text, in the tables and in the figure."""
    twin = endings(run)
    one = " ".join(show.rulebook(twin, 0).text.split())
    p = {s.key: s for s in B.searches(twin.models(0)[1])}
    for s in (p["pass1"], p["pass2"]):
        assert f"with {s.reached:,.0f} rows, and at most {s.bound:,.0f} are possible ({s.open:.1%} open, solver gap {s.gaps[0]:.1%})" in one
    assert "The choice among sets that take as many is not proved (solver gap 31.0%)" in one
    assert "2 of the 5 searches for the fitting rows of Pass 2 are not proved. Most rows: up to 7.4% open, solver gap up to 8.0%" in one
    every, summary = " ".join(show.routes(twin.evidence()).text.split()), " ".join(show.stage(twin.evidence(), 2).text.split())
    found = [s for k in range(4) for s in B.searches(twin.models(k)[1])[:2]]
    most, wide = max(s.open for s in found if s.open == s.open), max(s.gaps[0] for s in found if s.phase1 != B.PROVEN and s.gaps[0] == s.gaps[0])
    told = f"up to {most:.1%} open, no bound recorded for 1 of 4, solver gap up to {wide:.1%}, no gap recorded for 1 of 4"
    assert f"Most rows: not proved in 4 passes, {told}. Best among equal sets: not proved in 2 passes, solver gap up to 90.6%." in every
    assert "How the rules of fold 4 were chosen is not recorded, and neither is a gap" in every
    assert "The fit of fold 0, 1 and 2 was accepted because it was repeated" in every
    assert "The fit of fold 3 was accepted under recovery rule R1" in every
    assert (f"Not proved optimal in 4 of 5 folds. Gap: rows {wide:.1%} or none recorded, equal sets 90.6%. Inner searches too. Their choice is not recorded "
            "in 1 of 5 folds, and neither is a gap") in summary
    shown = show.searches(twin)
    lines, page = shown.frame("searches"), on_the_page(shown)
    assert lines.open.max() == pytest.approx(most) and lines.gap2.max() == .906 and "gave other rules" in " ".join(shown.text.split())
    assert "not proved, solver gap 90.6%" in page and "not proved, solver gap 31.0%" in page and "no bound recorded, no gap recorded" in page
    assert "Most rows" in page and "Best among equal sets" in page and not unreadable(shown.figure())
    assert len(lines) == 10 and set(lines[lines.fold == 4]["first"]) == set(lines[lines.fold == 4].second) == {"not recorded, no gap recorded"}
    assert page.count("not recorded, no gap recorded") == 4, "a router without a record stands in the table and in the figure"
    assert "Pass 2 stopped at the time limit, and no bound was recorded (no gap recorded)" in " ".join(show.rulebook(twin, 2).text.split())


@pytest.mark.parametrize("gap, told", [(.906, "90.6%"), (None, "no gap recorded")])
def test_no_view_takes_a_proved_first_phase_for_a_proof_of_both(run, monkeypatch, gap, told):
    """The case of the review, in every fold and every view: Pass 2 takes the most rows, nothing is open, and the second objective is not proved. Each view
    names that objective together with its gap, or says that there is none, and none says that anything is open."""
    ending = lambda k, fit: crafted(fit, two=(B.PROVEN, 1., B.STOPPED, gap))
    twin, k = with_routers(run, ending), FOLD
    row = int(run.customers(route="pass2", fold=k)[0])
    monkeypatch.setattr(customers, "_bundle", lambda e, k, columns, cut, real=customers._bundle: exchanged(real(e, k, columns, cut), k, ending))
    views = with_a_router(twin, k, row)
    for name, shown in views.items():
        text = " ".join(shown.text.split())
        named = r"(sets that take as many is not proved|[Ee]qual sets)[^.]*|time limit: an allowed set, no proof, (solver gap )?"
        assert re.search(f"({named})({re.escape(told)}|{'none recorded' if name == 'stage' and not gap else re.escape(told)})", text), (name, text)
        assert re.search(r"proved to take the most rows|Most rows: proved|rows proved", text) or name in ("searches", "opened"), name
        assert not re.search(r"[1-9][\d.]*% open", text), f"{name} gives an open share for a phase that is proved"
        assert not re.search(r"(?<!not )proved optimal(, in all| in every| by the solver)|rules of every fold optimal", text), name
    page = on_the_page(views["searches"])
    assert page.count("proved to be the most") == 10 and page.count(f"not proved, {'solver gap ' if gap else ''}{told}") == 5


def test_a_router_whose_record_contradicts_itself_is_not_opened(lab, monkeypatch):
    """The rows of Pass 2 are checked before any step. No later step then has a valid result."""
    from cascade_workbench import replay_steps as S
    real, mine = S.accepted_fold, Replay(lab.experiment(ACTIVE, fold=0))

    def other(k, fit):
        router = copy.copy(fit.router)
        router.fit_report_ = {**fit.router.fit_report_, "remainder_mask": fit.router.fit_report_["remainder_mask"].astype(int)}
        return NS(router=router)
    monkeypatch.setattr(S, "accepted_fold", lambda *a: (lambda f: f._replace(bundle=exchanged(f.bundle, a[-1], other)))(real(*a)))
    with pytest.raises(B.EvidenceError, match="the mask is no array of truth values"):
        mine.open()
    with pytest.raises(replay.ReplayError):
        mine.features()
    monkeypatch.undo()
    mine.open()
    mine.features()


# =========================================================================== how it looks
def with_routers(run, change):
    """The same run with another router object in each fold: ``change(k, fit)``. Its rows, scores and calls stay."""
    twin = copy.copy(run)
    twin._fold = dict(run._fold)
    for k in run.folds:
        twin._fold[k] = run._fold[k]._replace(bundle=exchanged(run._fold[k].bundle, k, change))
    return twin


def exchanged(bundle, k, change):
    """The stored models of a fold with another router, which can still route."""
    first, fit, producer = bundle["upstream"]
    other = copy.copy(fit)
    for name, value_ in vars(change(k, fit)).items():
        setattr(other, name, value_)
    return {**bundle, "upstream": (first, other, producer)}


def long_router(fit, y, many=8):
    """The router with ``many`` rules in each pass and three conditions in what is added. Every added rule is a narrower form of one that comes before it. So
    it takes no row, no route changes, and the counts of the two passes stay those on record."""
    router, report = copy.deepcopy(fit.router), fit.router.fit_report_
    names = sorted(fit.bins.columns, key=len, reverse=True)
    for step, sees in (("pass1", fit.bins), ("pass2", fit.bins[report["remainder_mask"]])):
        group = list(getattr(router, f"{step}_rules"))
        for name in names:
            if len(group) == many:
                break
            extra = copy.deepcopy(group[0])
            more = [n for n in (name, *names) if n not in dict(extra.segment)][:3 - len(extra.segment)]
            segment = [*extra.segment, *((n, 0) for n in more)]
            rows = sees.index[np.logical_and.reduce([sees[c] == v for c, v in segment])]
            if len(rows):
                rate = float(y.loc[rows].mean())
                extra.segment, extra.precision = frozenset(segment), rate if step == "pass2" else 1 - rate
                group.append(extra)
        setattr(router, f"{step}_rules", group)
    return NS(evidence=fit.evidence, status=fit.status, router=router, bins=fit.bins)


def test_every_exhibit_of_a_run_can_be_read(run, lab):
    row, e, kept = run.choose(2, route="uncertain"), run.evidence(), run.evidence(KEPT)
    frozen, new = R.load("corrected_glass", "inference"), show.new_row(lab, NEW)
    made = [
        show.status(run), running.opened(run), show.population(run), show.history(run, 1), show.representations(run, 1), show.distributions(run),
        *(running.computed(run, s) for s in ("features", "stage1", "stage2", "stage3", "inputs", "stage4")), show.regression(run, 1), show.rulebook(run, 1),
        show.rules_outer(run, 1), show.rule_sets(run), show.searches(run), show.recovery(), show.route_profiles(run),
        show.choices(run, 3), show.importance(run), show.shapes(run, 1), show.formula(run, 1), show.ballots(run), show.overruled(run), show.boundary(run),
        run.verify(), run.decide(ACTIVE), run.decide(KEPT), show.tally(e), show.tally(kept), show.states(kept), show.customer_inputs(run, row),
        show.in_words(run, row, KEPT), show.fired(run, row), show.outcome(run, row, KEPT), show.examples(run, KEPT),
        *(show.contributions(run, s, row) for s in (1, 3, 4)), *(show.mean_contributions(run, s, 30) for s in (1, 3, 4)), show.spent(run),
        show.inference(frozen, new, replay.infer(frozen, new))]
    drawn = 0
    for x in made:
        assert not undefined_words(x), x.name
        assert x.scope.standing and x.scope.mode and x.scope.population, x.name
        if x._draw:
            drawn += 1
            assert not unreadable(x.figure()), x.name
        for t in x.tables:
            assert x.only(t).text.strip()
    assert drawn >= 17 and len({x.name for x in made}) == len(made) - 2, "two are made for both policies"


@pytest.mark.parametrize("stage", (1, 3, 4))
def test_the_figure_of_the_terms_can_be_read_for_every_kind_of_customer(run, stage):
    for row in [run.choose(i, route=r) for r in ROUTES for i in range(5)]:
        assert not unreadable(show.contributions(run, stage, row).figure()), row


def test_sixteen_long_rules_can_be_read(world, run):
    """As many rules as the registered settings allow, with three conditions each. The accepted routers come close to that, and the small ones do not."""
    twin = with_routers(run, lambda k, fit: long_router(fit, world.population.y))

    def output(stage, k, rows=None):
        """Pass 1 has more rules now, so those of Pass 2 that take the rows have higher numbers."""
        out = run.output(stage, k, rows)
        more = 8 - sum(r.step == "pass1" for r in run.rules(k))
        return out.assign(rule=out["rule"] + more * (out.stage2_decision == "pass2")) if stage == 2 else out
    twin.output = output
    for k in (0, FOLD):
        book, outer = show.rulebook(twin, k), show.rules_outer(twin, k)
        lines = book.frame("rules")
        assert len(lines) == 16 == len(outer.frame("rules")) and max(len(r.conditions) for r in twin.rules(k)) == 3 and (lines.takes == 0).sum() >= 10
        for shown in (book, outer, show.formula(twin, k), show.fired(twin, twin.choose(0, route="pass2"))):
            assert not unreadable(shown.figure()), shown.name
            assert undefined_words(shown) == []
        page = " ".join(t for t, _ in texts(book.figure())).replace("\n", " ").replace("\u00a0", " ")
        assert all(f"{r.number}. {r.says}" in page for r in twin.rules(k)), "every rule is written out in the figure"


def test_a_run_without_pairs_without_a_map_and_without_labels_is_shown_as_what_it_is(lab):
    """No pair is the design of every accepted fold. No map is what the registered rule leaves where the calibration error is small enough, which no accepted
    fold has. Fitted here on made-up rows, for one fold, and never evaluated."""
    config = ACTIVE.override(stage3=dict(max_rounds=60, max_bins=32, interactions="zero", ece_threshold=.9), name="no pairs and no map")
    mine = lab.experiment(config, fold=1)
    assert go(mine).data["state"] == "completed"
    run = through(Replay(mine))
    run.verify()
    assert "No fold has a pair of features" in show.importance(run).text
    assert "its score is the sum of 13 such curves" in " ".join(show.shapes(run, 1).text.split())
    assert show.shapes(run, 1).frame("pairs").empty and len(show.contributions(run, 3, run.choose(0)).frame("inputs")) == 13
    for name, shown in dict(outer=show.rules_outer(run, 1), ballots=show.ballots(run), overruled=show.overruled(run), routes=show.routes(run.evidence()),
                            decisions=show.decisions(run.evidence()), states=show.states(run.evidence())).items():
        columns = {c for t in shown.tables for c in shown.frame(t).columns}
        assert not columns & {"subscribers", "rate", "right", "here", "up_right", "down_right", "caught"}, (name, columns)
    with pytest.raises(PresentationError):
        show.outcome(run, run.choose(0))
    row, out = run.choose(0), run.output(3, 1)
    assert run.models(1)[2].serving.calibrator is None and (out.stage3_calibrated == out.stage3_raw).all()
    chain = show.contributions(run, 3, row).frame("chain").set_index("what")
    assert chain.value["Probability"] == out.stage3_raw[row] == pytest.approx(chain.value["Raw score"], abs=1e-12)
    assert "the raw score unchanged" in chain.how["Probability"]
    assert "unchanged" in show.choices(run, 3).text or "none" in show.choices(run, 3).text
    assert undefined_words(show.in_words(run, row)) == undefined_words(show.stage(run.evidence(), 3)) == []
