"""The rules of the GLASS router as data (``rulebook``): which rows they match and how they are counted, on which rows Pass 2 was chosen, one order for their
conditions in every process, and what the solver has proved about their choice, in every way a search can end.

The rules come from the small accepted run of ``accepted``, whose searches are genuine. Synthetic: no value is a result. The seal and the registered recovery
supplement are the real ones."""
from __future__ import annotations

import copy
import itertools
import json
import os
import re
import subprocess
import sys
from types import SimpleNamespace as NS

import joblib
import numpy as np
import pandas as pd
import pytest

from cascade_workbench import manifest as M
from cascade_workbench import planning as PL
from cascade_workbench import rulebook as B
from cascade_workbench.configuration import WorkbenchConfig as W
from cascade_workbench.presentation import rules as RU

from . import accepted, bench

FOLDS = range(5)


@pytest.fixture(scope="module")
def fits(accepted_glass_run):
    """The five routers of the small run, as PR 47 stored them. No test changes one."""
    from corrected_cascade import graph as G
    from corrected_cascade.store import NodeStore
    bench.narrow_class(accepted.BINS)
    store = NodeStore(accepted_glass_run.logs, accepted.RUN3)
    contracts = store.plan()["contracts"]
    assert G.REQUEST_PRODUCERS["glass"][1] == "glass_router"
    return [store.load_object(f"outer_{k}.glass_router", "router", contracts[f"outer_{k}.glass_router"]) for k in FOLDS]


# =========================================================================== the rules and their rows
def test_the_rules_route_every_fitting_row_as_the_router_does(fits):
    from corrected_cascade import execution as EX, stage2
    for fit in fits:
        found = B.rules(fit.router)
        _, confidence, said = EX._route_arrays("glass", stage2._route("glass", fit.router, fit.bins))
        matched = B.matches(found, fit.bins)
        first = B.routed(found, matched)
        route = np.where(first < 0, "uncertain", np.array([r.step for r in found])[first])
        assert (route == np.asarray(said, str)).all() and [r.number for r in found] == list(range(1, len(found) + 1))
        np.testing.assert_array_equal(np.where(first < 0, 0., np.array([r.right for r in found])[first]), np.asarray(confidence, float))
        assert {r.step for r in found} == set(B.PASSES) and [r.step for r in found] == sorted(r.step for r in found), "Pass 1 comes first"
        assert all(r.leans == dict(pass1="negative", pass2="positive")[r.step] for r in found)


def test_rows_are_counted_as_the_selector_defines_it(fits):
    """Raw, marginal, unique and union coverage, as the selector defines them in ``ilp_rule_selector.utils``, with sets of row ids. What each rule covers is
    what PR 47 recorded for it, and the union of a pass what its evidence says."""
    for fit in fits:
        found, at = B.rules(fit.router), B.populations(fit)
        each, unions = B.counted(found, B.matches(found, fit.bins), at), B.unions(found, B.matches(found, fit.bins), at).set_index("step")
        for step, group in (("pass1", fit.router.pass1_rules), ("pass2", fit.router.pass2_rules)):
            mine, sees = each[each.step == step], fit.bins[at[step]]
            sets = [set(sees.query(" and ".join(f"`{name}` == {int(v)}" for name, v in r.segment)).index) for r in group]
            assert [len(s) / len(fit.bins) for s in sets] == pytest.approx([r.coverage for r in group], abs=1e-12)
            assert unions.rows[step] == fit.evidence["counts"][step]["routed_rows"] and len(sees) == fit.evidence["counts"][step]["population_rows"]
            assert list(mine.matches) == [len(s) for s in sets] and unions.rows[step] == len(set().union(*sets))
            assert list(mine.takes) == [len(s - set().union(*sets[:i])) for i, s in enumerate(sets)]
            assert list(mine.alone) == [len(s - set().union(*(t for j, t in enumerate(sets) if j != i))) for i, s in enumerate(sets)]
            assert unions.twice[step] == sum(sum(row in s for s in sets) > 1 for row in set().union(*sets)) and mine.takes.sum() == unions.rows[step]
        pairs = B.overlaps(found, B.matches(found, fit.bins), at)
        assert (pairs.both >= 0).all() and len(pairs) == sum(n * (n - 1) // 2 for n in (len(fit.router.pass1_rules), len(fit.router.pass2_rules)))


def test_a_bin_that_the_rows_do_not_have_is_an_error_and_no_missing_match(fits):
    found = B.rules(fits[0].router)
    with pytest.raises(KeyError):
        B.matches(found, fits[0].bins.drop(columns=found[0].conditions[0][0]))
    assert B.routed((), np.zeros((3, 0), bool)).tolist() == [-1] * 3 and B.matches((), fits[0].bins).shape == (len(fits[0].bins), 0)


# =========================================================================== the rows that Pass 2 was chosen on
@pytest.fixture(scope="module")
def on_all_rows(fits, accepted_glass_run):
    """A genuine fit of PR 37's pipeline with its other population, ``full``, on the bins and labels of one of the small routers."""
    import dataclasses
    from fractions import Fraction
    from corrected_cascade import stage2
    from glass_pipeline.glass_router.pipeline import GlassRouterPipeline
    from stage2_crossfit import evidence as E
    from stage2_crossfit.runner import RuleLogger, make_rf_feature_ranker_factory
    fit, s = fits[0], stage2.settings()
    y = accepted_glass_run.population.y.loc[fit.bins.index]
    # so few subscribers are among all rows of this small run that Pass 2 has to ask for less
    config = dataclasses.replace(fit.router.config, pass2_population="full", min_precision_subscribe=.15, min_recall_subscribe=.02,
                                 min_union_precision_pass2=Fraction(3, 20))
    router = GlassRouterPipeline(config, rf_model=make_rf_feature_ranker_factory(
        s.rf_params, s.glass_config.random_state)(fit.bins, y), rule_logger=RuleLogger(enabled=False)).fit(fit.bins, y)
    return NS(router=router, bins=fit.bins, evidence=E.glass_fold_evidence(router, fit.bins, y, fold="pool"), status=fit.status)


def changed(fit, report=None, evidence=None, router=None, bins=None, drop=()):
    """The same fit with another record. ``drop``: ``report.name`` or ``evidence.name`` that is not there."""
    other, told = copy.copy(fit.router), copy.deepcopy(fit.evidence)
    other.fit_report_ = {**fit.router.fit_report_, **(report or {})}
    for name, value in (router or {}).items():
        setattr(other, name, value)
    for name, value in (evidence or {}).items():
        at, *path = name.split(".")[::-1]
        inside = told
        for step in path[::-1]:
            inside = inside[step]
        inside[at] = value
    for name in drop:
        where, _, name = name.partition(".")
        dict(report=other.fit_report_, evidence=told)[where].pop(name)
    return NS(router=other, bins=fit.bins if bins is None else bins, evidence=told, status=fit.status)


def test_the_rows_of_pass_2_are_those_that_the_fit_recorded(fits):
    for fit in fits:
        p, report = B.pass2_population(fit), fit.router.fit_report_
        assert (p.kind, p.learned_on, p.note) == ("oof_remainder", "rows that an inner Pass 1 has left", "")
        assert list(fit.bins.index[p.rows]) == list(fit.evidence["remainder"]["index"]) and p.rows is report["remainder_mask"], "nothing was converted"
        assert (p.size, p.subscribers, p.of, p.of_subscribers) == (report["remainder_rows"], report["remainder_positives"], len(fit.bins), fit.evidence[
            "train_positives"]) and p.size < p.of
        assert (B.populations(fit)["pass2"] == p.rows).all() and B.populations(fit)["pass1"].all()


def test_a_router_that_was_fitted_on_all_rows_is_shown_as_one(on_all_rows):
    """The other population that PR 37 supports. Its record is the word of the report and the counts of the evidence."""
    fit = on_all_rows
    assert fit.router.fit_report_ == {"pass2_population": "full"} and len(fit.router.pass2_rules)
    p = B.pass2_population(fit)
    assert p.kind == "full" and p.learned_on == "all fitting rows" and p.rows.all() and p.size == p.of == len(fit.bins) and p.note == ""
    book = RU._rulebook(fit, "the rules", RU.Scope("a fit", "its rows", "read", "made up"))
    passes = book.frame("passes").set_index("step")
    assert list(passes.chosen_on) == ["all fitting rows"] * 2 and list(passes.of) == [len(fit.bins)] * 2
    assert passes.rows["Pass 2"] == fit.evidence["counts"]["pass2"]["routed_rows"] and "rows of its own" not in book.text
    table, notes = RU.learned(fit)
    assert list(table.frame().learned_on) == ["all fitting rows"] * 2 and list(table.frame()["rows"]) == [len(fit.bins)] * 2 and notes == []


def silent(fit, asked="as it was"):
    """The fit without any record of the rows of Pass 2. Its configuration still asks for some."""
    out = changed(fit, drop=("evidence.pass2_population", "evidence.remainder", "evidence.inner_fold_rows"))
    out.router.fit_report_ = {}
    out.evidence["counts"].pop("pass2")
    if asked != "as it was":
        out.router.config = NS(**{**vars(fit.router.config), "pass2_population": asked})
        out.router.pass2_population = asked
    return out


@pytest.mark.parametrize("asked", ("as it was", "full", None))
def test_rows_that_were_not_recorded_are_never_all_fitting_rows(fits, asked):
    """Whatever the configuration asks for. A record that is missing is said to be missing, in every exhibit, and nothing is counted in its place."""
    fit = silent(fits[0], asked)
    p = B.pass2_population(fit)
    assert (p.kind, p.rows, p.size, p.subscribers, p.learned_on) == ("not recorded", None, None, None, "not recorded")
    assert "is not recorded" in p.note and ("says nothing about what was done" in p.note) is (asked is not None)
    assert B.populations(fit)["pass2"] is None and B.populations(fit)["pass1"].all()
    book, (table, notes) = RU._rulebook(fit, "the rules", RU.Scope("a fit", "its rows", "read", "made up")), RU.learned(fit)
    passes, rules = book.frame("passes").set_index("step"), book.frame("rules")
    assert passes.chosen_on["Pass 2"] == table.frame().learned_on[1] == "not recorded" and passes.of.isna()["Pass 2"] and np.isnan(table.frame()["rows"][1])
    assert rules[rules.step == "Pass 2"][["matches", "takes", "alone", "share"]].isna().all(axis=None) and rules[rules.step == "Pass 1"].matches.gt(0).all()
    assert "is not recorded" in " ".join(notes) and "On which fitting rows Pass 2 was chosen is not recorded" in " ".join(book.text.split())
    assert "undefined" not in book.text and "nan" not in book.text and book.figure() is not None


def test_a_report_that_is_empty_or_silent_does_not_make_a_population(fits, on_all_rows):
    fit = fits[0]
    for report in ({}, None):
        lost = changed(fit)
        lost.router.fit_report_ = report
        p = B.pass2_population(lost)                                 # the evidence still says which kind it was and how many rows, and the mask is gone
        assert p.kind == "oof_remainder" and p.rows is None and p.size == fit.evidence["remainder"]["rows"] and "cannot be counted on them" in p.note
        passes = RU._rulebook(lost, "the rules", RU.Scope("a fit", "its rows", "read", "made up")).frame("passes").set_index("step")
        assert passes.of["Pass 2"] == p.size and passes.rows["Pass 2"] == fit.evidence["counts"]["pass2"]["routed_rows"]
    alone = changed(on_all_rows)
    alone.router.fit_report_ = {}
    assert B.pass2_population(alone).kind == "not recorded", "that word is also what PR 38 writes into the evidence of a report that says nothing"
    with pytest.raises(B.EvidenceError, match="does not name the population"):
        B.pass2_population(changed(fit, drop=("report.pass2_population", )))


NAN = float("nan")
BROKEN = {
    "a name that nobody knows": (lambda f: dict(report=dict(pass2_population="remainder")), "the report names a population that PR 37 does not know"),
    "no name": (lambda f: dict(report=dict(pass2_population=None)), "the report names a population"),
    "the same in the evidence": (lambda f: dict(evidence=dict(pass2_population="all")), "the evidence names a population"),
    "the same in the configuration": (lambda f: dict(router=dict(config=NS(pass2_population="other"))), "the configuration names a population"),
    "another one in the report": (lambda f: dict(report=dict(pass2_population="full")), "do not name the same population"),
    "another one in the evidence": (lambda f: dict(evidence=dict(pass2_population="full")), "do not name the same population"),
    "another one in the configuration": (lambda f: dict(router=dict(config=NS(pass2_population="full"))), "do not name the same population"),
    "another one in the router": (lambda f: dict(router=dict(pass2_population="full")), "do not name the same population"),
    "whole numbers for a mask": (lambda f: dict(report=dict(remainder_mask=mask(f).astype(int))), "no array of truth values"),
    "a 2 in the mask": (lambda f: dict(report=dict(remainder_mask=np.where(mask(f), 2, 0))), "no array of truth values"),
    "a list for a mask": (lambda f: dict(report=dict(remainder_mask=list(mask(f)))), "no array of truth values"),
    "words for a mask": (lambda f: dict(report=dict(remainder_mask=np.where(mask(f), "True", "False"))), "no array of truth values"),
    "a gap in the mask": (lambda f: dict(report=dict(remainder_mask=np.where(mask(f), 1., NAN))), "no array of truth values"),
    "objects in the mask": (lambda f: dict(report=dict(remainder_mask=mask(f).astype(object))), "no array of truth values"),
    "a mask with covered entries": (lambda f: dict(report=dict(remainder_mask=np.ma.masked_array(mask(f), mask=mask(f)))), "no array of truth values"),
    "a mask of two dimensions": (lambda f: dict(report=dict(remainder_mask=mask(f)[:, None])), "has 2 dimensions and not one"),
    "one value for a mask": (lambda f: dict(report=dict(remainder_mask=np.array(True))), "has 0 dimensions and not one"),
    "a mask that is too short": (lambda f: dict(report=dict(remainder_mask=mask(f)[:-1])), "entries for"),
    "a mask that is too long": (lambda f: dict(report=dict(remainder_mask=np.append(mask(f), False))), "entries for"),
    "one row more": (lambda f: dict(report=dict(remainder_mask=mask(f) | (np.arange(len(mask(f))) == np.argmin(mask(f))))), "The rows of Pass 2 differ"),
    "as many other rows": (lambda f: dict(report=dict(remainder_mask=mask(f)[::-1].copy())), "marks other rows"),
    "the rows in another order": (lambda f: dict(bins=f.bins.iloc[::-1]), "marks other rows"),
    "other rows": (lambda f: dict(bins=f.bins.set_axis(f.bins.index + 1)), "marks other rows"),
    "rows that are missing": (lambda f: dict(bins=f.bins.iloc[1:]), "The fitting rows differ"),
    "another count": (lambda f: dict(report=dict(remainder_rows=f.router.fit_report_["remainder_rows"] - 1)), "The rows of Pass 2 differ"),
    "a count that is none": (lambda f: dict(report=dict(remainder_rows=1.5)), "is no count"),
    "a truth value for a count": (lambda f: dict(evidence={"remainder.rows": True}), "is no count"),
    "another count of subscribers": (lambda f: dict(evidence={"remainder.positives": 1}), "The subscribers of Pass 2 differ"),
    "another count in the evidence": (lambda f: dict(evidence={"counts.pass2.population_rows": 5}), "The rows of Pass 2 differ"),
    "another number of fitting rows": (lambda f: dict(evidence=dict(n_train=len(f.bins) + 1)), "The fitting rows differ"),
    "another share": (lambda f: dict(report=dict(remainder_fraction=.5)), "remainder_fraction is another share"),
    "a share that is no number": (lambda f: dict(report=dict(recall_scale=NAN)), "recall_scale is another share"),
    "other labels": (lambda f: dict(router=dict(train_label_fingerprint_="0" * 64)), "other fitting rows or labels"),
    "another share of subscribers": (lambda f: dict(router=dict(training_base_rate=.5)), "another share of subscribers"),
    "other inner folds": (lambda f: dict(report=dict(pass1_oof_folds=9)), "pass1_oof_folds is another one"),
    "inner folds that do not add up": (lambda f: dict(evidence=dict(inner_fold_rows=[1, 2, 3, 4, 5])), "do not add up"),
    "too few inner folds": (lambda f: dict(report=dict(inner_pass1_rule_counts=[3, 3])), "one count of rules for each inner fold"),
    "a precision on other rows": (lambda f: dict(report=dict(pass2_precision_measured_on="full")), "measured on other rows"),
    "another count of what the inner folds took": (lambda f: dict(evidence={"m6_inner_oof_pass1.routed_rows": 1}), "no Pass 2 rule was asked about differ"),
    "no mapping": (lambda f: dict(evidence=dict(remainder=[1, 2])), "remainder is no mapping"),
    "ids that are no list": (lambda f: dict(evidence={"remainder.index": "all"}), "no list")}


def mask(fit):
    return fit.router.fit_report_["remainder_mask"]


@pytest.mark.parametrize("name", BROKEN)
def test_a_record_that_contradicts_itself_is_refused_by_everyone(fits, name):
    """No exhibit makes something of it, and none has an answer of its own."""
    how, why = BROKEN[name]
    fit = changed(fits[0], **how(fits[0]))
    for ask in (B.pass2_population, B.populations, RU.learned, lambda f: RU._rulebook(f, "the rules", RU.Scope("a", "b", "c", "d"))):
        with pytest.raises(B.EvidenceError, match=why):
            ask(fit)
    assert B.pass2_population(fits[0]).kind == "oof_remainder", "the fit itself was left as it is"


def test_a_full_population_with_rows_of_its_own_is_refused(on_all_rows, fits):
    for how in (dict(report=dict(remainder_mask=mask(fits[0]))), dict(evidence=dict(remainder=fits[0].evidence["remainder"])), dict(evidence=dict(
            inner_fold_rows=[1, 2]))):
        with pytest.raises(B.EvidenceError, match="beside it stand rows of its own"):
            B.pass2_population(changed(on_all_rows, **how))
    with pytest.raises(B.EvidenceError, match="The rows of Pass 2 differ"):
        B.pass2_population(changed(on_all_rows, evidence={"counts.pass2.population_rows": 7}))


def test_what_could_not_be_checked_is_said(fits):
    """A mask without the ids beside it: its form and its counts hold, and that its order is the one of the rows cannot be shown."""
    p = B.pass2_population(changed(fits[0], drop=("evidence.remainder", )))
    assert p.kind == "oof_remainder" and p.rows.sum() == p.size and "their order was not" in p.note
    assert "their order was not" in " ".join(RU.learned(changed(fits[0], drop=("evidence.remainder", )))[1])


def test_no_other_module_reads_the_population_or_its_mask():
    """One place decides, so two exhibits cannot disagree. ``schema`` names the setting of the configuration, which is no record of a fit."""
    here = [p.relative_to(M.BANK).as_posix() for p in (M.BANK / "cascade_workbench").rglob("*.py") if "tests" not in p.parts and re.search(
        r"remainder_mask|\bpass2_population\"|fit_report_\[|\"remainder_rows\"", p.read_text(encoding="utf-8"))]
    assert sorted(here) == ["cascade_workbench/rulebook.py", "cascade_workbench/schema.py"], here
    assert "fit_report_" not in (M.BANK / "cascade_workbench/schema.py").read_text(encoding="utf-8")


def test_counting_takes_truth_values_alone(fits):
    found = B.rules(fits[0].router)
    matched, right = B.matches(found, fits[0].bins), B.populations(fits[0])
    for wrong in (right["pass2"].astype(int), right["pass2"][:-1], list(right["pass2"])):
        for count in (B.counted, B.unions, B.overlaps):
            with pytest.raises(B.EvidenceError, match="Pass 2 has no truth value for each row"):
                count(found, matched, dict(right, pass2=wrong))


SEGMENT = {("campaign_heavy", 0), ("behav_cold", 1), ("nsd_warm", 0), ("jed_transition", 1)}


def test_the_order_of_the_conditions_plays_no_part_and_the_order_of_the_rules_does():
    pairs = list(SEGMENT)
    assert {B.conditions(p) for p in itertools.permutations(pairs)} == {tuple(sorted(SEGMENT))}
    assert B.conditions([(np.str_("b"), np.int64(1)), ("a", np.int8(0))]) == (("a", 0), ("b", 1))
    one, two = B.Rule(1, "pass1", B.conditions(pairs), .97), B.Rule(2, "pass1", (("behav_hot", 0), ), .96)
    again = B.Rule(1, "pass1", B.conditions(reversed(pairs)), .97)
    assert B.identity([one, two]) == B.identity([again, two]) != B.identity([two, one])
    assert B.identity([one]) != B.identity([one._replace(step="pass2")]) != B.identity([two]), "a rule of the other pass is another rule"
    assert one.says == "behav_cold = 1 and campaign_heavy = 0 and jed_transition = 1 and nsd_warm = 0"


def test_every_process_gives_the_rules_in_the_same_words(fits, tmp_path):
    """PR 47 keeps the conditions of a rule as a set, so the order in which they are read depends on the hash seed. The plain order differs between the
    processes below, and what the workbench makes of it does not."""
    router = copy.deepcopy(fits[0].router)
    for i, r in enumerate((*router.pass1_rules, *router.pass2_rules)):
        object.__setattr__(r, "segment", frozenset((f"{name}_{i}", value) for name, value in SEGMENT) if i else frozenset(SEGMENT))
    path = tmp_path / "router.joblib"
    joblib.dump(router, path)
    code = (f"import json, sys\nsys.path.insert(0, {str(M.BANK)!r})\nimport joblib\nfrom cascade_workbench.tests import accepted, bench\n"
            f"bench.narrow_class(accepted.BINS)\nfrom cascade_workbench import rulebook as B\nr = joblib.load({str(path)!r})\nfound = B.rules(r)\n"
            "print(json.dumps([[r.says for r in found], B.identity(found), [str(list(q.segment)) for q in (*r.pass1_rules, *r.pass2_rules)]]))")
    said = [json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env={
        **os.environ, "PYTHONHASHSEED": seed}).stdout.splitlines()[-1]) for seed in ("0", "1", "2")]
    assert len({json.dumps(s[:2]) for s in said}) == 1 and len({json.dumps(s[2]) for s in said}) > 1, "the test has something to find"


# =========================================================================== what the solver has proved
def crafted(fit, one=None, two=None, inner=(), status="valid_unproven_documented", again="same"):
    """A router whose evidence says that some searches ended in another way: ``(state of phase 1, bound as a multiple of what was reached or None, state of
    phase 2, gap of phase 2)``. Everything else stays as the genuine fit has left it."""
    evidence, stated, picks = copy.deepcopy(fit.evidence), copy.deepcopy(fit.status), {}

    def end(report, key, ending):
        first, times, second, gap = ending
        report["phase1"]["state"], report["phase2"]["state"] = first, second
        report["lexicographic_guarantee"] = "proven" if first == second == B.PROVEN else "UNPROVEN"
        log = report["phase1"].setdefault("solver_log", {})
        log.pop("bound", None), log.pop("gap_rel", None)
        if times is not None:
            log.update(bound=report["union_coverage"] * times, gap_rel=times - 1)
        report["phase2"].setdefault("solver_log", {})["gap_rel"] = gap
        stated["by_key"][key] = status
        picks[key] = dict(rerun=None if again == "failed" else dict(source=report["source"], union_rows=report.get("union_rows"), selected_rule_ids=report[
            "selected_rule_ids"] if again == "same" else [-1]))
    reports = evidence["selection_reports"]
    for ending, report, key in ((one, reports["pass1"], "pass1"), (two, reports["pass2"], "pass2"), *(((B.STOPPED, 1.08, B.PROVEN, 0.), reports["inner_pass1"][
            j], f"inner_pass1[{j}]") for j in inner)):
        if ending:
            end(report, key, ending)
    if picks:
        stated["status"], evidence["m3_reproduction"] = status, dict(error=None, selections=picks)
    return NS(evidence=evidence, status=stated, router=fit.router, bins=fit.bins)


STOPPED_ONCE = (B.STOPPED, 1.041, B.PROVEN, 0.)
AGAIN = r"\. The fit was accepted because it was repeated and gave the same rules$"
#: how it ended, whether that is an optimum, the open share of phase 1, what a single router says, and what stands for each phase in a pooled line
ENDINGS = dict(
    proved=(dict(), True, 0., r"^Its rules are proved optimal, in all 14 solver phases$", None),
    first_pass=(dict(one=STOPPED_ONCE), False, .041 / 1.041, r"not proved optimal\. Pass 1 stopped at the time limit with [\d,]+ rows, and at most [\d,]+ are "
                r"possible \(3\.9% open, solver gap 4\.1%\)\. The choice among sets that take as many is proved" + AGAIN,
                ("up to 3.9% open, solver gap up to 4.1%", "proved")),
    both=(dict(one=STOPPED_ONCE, two=(B.STOPPED, 1.0763, B.STOPPED, .31)), False, .0763 / 1.0763, r"Pass 1 stopped .*\. Pass 2 stopped .*\(7\.1% open, solver "
          r"gap 7\.6%\)\. The choice among sets that take as many is not proved \(solver gap 31\.0%\)" + AGAIN,
          ("up to 7.1% open, solver gap up to 7.6%", "solver gap up to 31.0%")),
    second_phase=(dict(two=(B.PROVEN, 1., B.STOPPED, .906)), False, 0., r"^Its rules are not proved optimal\. Pass 2 is proved to take the most rows\. The "
                  r"choice among sets that take as many is not proved \(solver gap 90\.6%\)" + AGAIN, ("proved", "solver gap up to 90.6%")),
    second_phase_without_a_gap=(dict(two=(B.PROVEN, 1., B.STOPPED, None)), False, 0., r"Pass 2 is proved to take the most rows\. The choice among sets that "
                                r"take as many is not proved \(no gap recorded\)" + AGAIN, ("proved", "no gap recorded")),
    second_phase_of_both=(dict(one=(B.PROVEN, 1., B.STOPPED, .2), two=(B.PROVEN, 1., B.STOPPED, None)), False, 0., r"Pass 1 is proved .*\(solver gap 20\.0%\)"
                          r"\. Pass 2 is proved .*\(no gap recorded\)" + AGAIN, ("proved", "solver gap up to 20.0%, no gap recorded for 1 of 2")),
    second_phase_without_a_set=(dict(two=(B.PROVEN, 1., B.NOTHING, None)), False, 0., r"The choice among sets that take as many is not proved \(its search "
                                r"gave no usable set, so that of the first search was kept, no gap recorded\)" + AGAIN, ("proved", "no gap recorded")),
    no_bound=(dict(two=(B.STOPPED, None, B.PROVEN, 0.)), False, np.nan, r"Pass 2 stopped at the time limit, and no bound was recorded \(no gap recorded\)\. "
              r"The choice among sets that take as many is proved" + AGAIN, ("no bound recorded, no gap recorded", "proved")),
    inner_alone=(dict(inner=(1, 3)), False, 0., r"^Its rules are not proved optimal\. 2 of the 5 searches for the fitting rows of Pass 2 are not proved\. "
                 r"Most rows: up to 7\.4% open, solver gap up to 8\.0%\. Best among equal sets: proved" + AGAIN, ("proved", "proved")),
    bounded=(dict(two=(B.STOPPED, 1.09, B.PROVEN, 0.), status="valid_unproven_bounded", again="other"), False, .09 / 1.09, r"Pass 2 stopped .*8\.3% open, "
             r"solver gap 9\.0%\).*The fit was accepted under recovery rule R1, because both of its fits lie close to the bound$",
             ("up to 8.3% open, solver gap up to 9.0%", "proved")))


@pytest.mark.parametrize("name", ENDINGS)
def test_every_ending_of_a_search_is_called_by_its_name(fits, name):
    """In one router, in all folds together, in the line of a summary, in the cell of a table and in a receipt: always both phases, each with its own number,
    and never an optimum where one of them has no proof."""
    how, optimal, open_, said, phases = ENDINGS[name]
    fit = crafted(fits[0], **how)
    p, found = B.proof(fit), {s.key: s for s in B.searches(fit)}
    assert p.optimal is optimal and re.search(said, p.text), p.text
    assert p.open == pytest.approx(open_, nan_ok=True) and p.phases == 14
    assert p.proven == sum(x == B.PROVEN for s in found.values() for x in (s.phase1, s.phase2))
    assert ("not proved optimal" in p.text) is not optimal and "best" not in p.text
    moved = [s for s in found.values() if not s.proven]
    assert {s.repeated for s in moved} <= {dict(same="gave the same rules", other="gave other rules")[how.get("again", "same")]} and all(
        s.repeated == "" for s in found.values() if s.proven)
    for shown in (RU.said({0: p}), RU.said({0: p, 1: B.proof(fits[1])}), RU.said({0: p, 1: p})):
        assert ("not proved optimal" in shown) is not optimal and (optimal or "proved" in shown)
    if optimal:
        assert RU.brief(p) == "proved optimal" and "Proved optimal" in RU.short(NS(proofs={0: p, 1: B.proof(fits[1])}))
        return
    first, second = (f"{what}: {x}" for what, x in zip(RU.PHASES, phases))
    line, pooled = RU.short(NS(proofs={0: p, 1: B.proof(fits[1])})), RU.said({0: p, 1: B.proof(fits[1])})
    gap = lambda x: " or ".join(re.findall(r"gap up to ([\d.]+%)", x) + ["none recorded"] * ("no gap" in x)) or "proved"
    if name != "inner_alone":
        assert line == f"Not proved optimal in 1 of 2 folds. Gap: rows {gap(phases[0])}, equal sets {gap(phases[1])}"
        assert len(line) <= 70 or "none recorded" in line, "a summary has short lines"
        assert first in RU.brief(p) or phases[0] == "proved" and second in RU.brief(p)
    for what, x in zip(RU.PHASES, phases):
        assert re.search(f"{what}: " + ("proved in both passes" if x == "proved" else f"not proved in [12] pass(es)?, {re.escape(x)}"), pooled), pooled
    assert "not proved optimal" in RU.brief(p) and all(f"{what}: {x}" in RU.brief(p) for what, x in zip(RU.PHASES, phases) if x != "proved")
    assert all(f"{what}: {x}" in B.unproved(p) for what, x in zip(RU.PHASES, phases) if x != "proved")
    if name == "inner_alone":
        assert line == "Not proved optimal in 1 of 2 folds. Gap, inner searches: rows 8.0%, equal sets proved"
        assert all("solver gap up to 8.0%" in text for text in (pooled, RU.brief(p))), "the searches behind the fitting rows of Pass 2 have a gap as well"
    assert B.recorded(fit.evidence, fit.status) == p, "the receipt of the step says the same"


def test_a_zero_open_share_is_no_proof_of_the_second_phase(fits):
    """The case of the review: phase 1 is proved, phase 2 ended with a gap of 90.6%. The number stands wherever this router is shown, beside its objective."""
    fit = crafted(fits[1], two=(B.PROVEN, 1., B.STOPPED, .906))
    s = {x.key: x for x in B.searches(fit)}["pass2"]
    assert s.open == 0 and s.gaps[1] == .906 and not s.proven and s.phase(1) == "proved optimal"
    assert s.phase(2) == "time limit: an allowed set, no proof, solver gap 90.6%"
    p = B.proof(fit)
    assert (p.open, p.gap, p.optimal) == (0., .906, False) and p.main[0].many == 0 and (p.main[1].many, p.main[1].gap) == (1, .906)
    table = RU._searches_table([s], "one search")
    line = table.frame().iloc[0]
    assert (line.open, line.gap1, line.gap2, line.reached, line.bound) == (0., s.gaps[0], .906, s.reached, s.reached)
    shown = {c[0]: c[1] for c in table.columns}
    assert shown["first"] == "Most rows" and shown["second"] == "Best among equal sets" and "90.6%" in line.second and "90.6%" not in line["first"]
    for text in (p.text, RU.said({1: p}), RU.said({1: p, 2: B.proof(fits[2])}), RU.short(NS(proofs={1: p})), RU.brief(p)):
        before = text[:text.index("90.6%")]
        assert re.search(r"(sets that take as many|[Ee]qual sets)[^.]*$", before), text


def test_the_gap_of_each_phase_is_the_stored_one(fits):
    """Genuine searches: what CBC stated for each of the two, unchanged and never swapped."""
    for fit in fits:
        for s in B.searches(fit):
            r = fit.evidence["selection_reports"]
            r = r["inner_pass1"][int(s.key[12:-1])] if "[" in s.key else r[s.key]
            told = [(r[p].get("solver_log") or {}).get("gap_rel") for p in ("phase1", "phase2")]
            assert all((a == b) or (b is None and a != a) for a, b in zip(s.gaps, told))


def test_the_open_share_is_the_measure_of_pr_47(fits):
    """(bound - rows) / bound, as its rule R1 has it, and the numbers are those that the evidence holds."""
    fit = crafted(fits[2], two=(B.STOPPED, 1.25, B.STOPPED, .5))
    s = {x.key: x for x in B.searches(fit)}["pass2"]
    report = fit.evidence["selection_reports"]["pass2"]
    assert s.unit == report["union_weight"] == "rows", "the registered objective of both passes"
    counts = copy.deepcopy(fit)
    counts.evidence["selection_reports"]["pass2"]["union_weight"] = "positives"
    assert "subscribers, and at most" in B.proof(counts).text and "rows, and at most" not in B.proof(counts).text
    assert (s.reached, s.bound) == (report["union_coverage"], report["union_coverage"] * 1.25) and s.open == pytest.approx(.2)
    assert s.gaps == pytest.approx((.25, .5)) and s.asked["union_ratio_floor"] == report["union_ratio_floor"] and s.rows == s.reached


def test_a_search_that_found_nothing_or_was_replaced_is_no_optimum(fits):
    fit = crafted(fits[0], two=(B.PROVEN, 1., B.PROVEN, 0.))
    reports = fit.evidence["selection_reports"]
    reports["pass1"] = dict(reports["pass1"], source="infeasible", n_selected=0, union_coverage=None, phase1=dict(state=B.IMPOSSIBLE), phase2=None)
    reports["pass2"] = dict(reports["pass2"], source="greedy_fallback", phase1=dict(state=B.NOTHING), phase2=None)
    fit.status = dict(status="fallback_accepted_after_review", by_key=dict(pass1="pass1_empty_no_decision", pass2="fallback_accepted_after_review"))
    one, two = B.searches(fit)[:2]
    assert (one.rules, one.proven, two.proven) == (0, False, False) and one.open != one.open
    p = B.proof(fit)
    assert not p.optimal and "Pass 1 takes no row, because it is proved that no allowed set exists" in p.text
    assert "Pass 2 comes from the greedy search, because the solver had no set in time. So nothing is proved, and there is no gap" in p.text
    assert (one.empty, two.empty) == (True, False) and [one.phase(1), one.phase(2)] == ["proved: no allowed set exists", "not run"]
    assert [two.phase(1), two.phase(2)] == ["time limit: no usable set, no gap recorded", "not run"]
    assert (p.main[0].many, p.main[1].many, p.impossible) == (1, 1, 1), "an impossible search leaves nothing to prove, and a greedy one everything"
    reports["pass1"] = dict(source="infeasible", stage="quality gating")
    assert B.searches(fit)[0].empty, "too few rules were left before any solver ran, and PR 37 counts that as a proof too"
    kept = crafted(fits[0], two=(B.PROVEN, 1., B.IMPOSSIBLE, None))
    kept = {s.key: s for s in B.searches(kept)}["pass2"]
    assert not kept.empty and kept.rules > 0 and "that of the first search was kept" in kept.said, "phase 2 without a set does not empty the router"


def test_what_was_not_recorded_is_said_to_be_unknown(fits):
    lost = NS(evidence={}, status={}, router=fits[0].router, bins=fits[0].bins)
    p = B.proof(lost)
    assert (p.text, p.optimal, p.phases, p.status) == ("How its rules were chosen is not recorded, and neither is a gap", False, 0, "not recorded")
    assert p.open != p.open and p.gap != p.gap and RU.brief(p) == "not recorded"
    both = RU.said({0: p, 1: B.proof(crafted(fits[1], one=STOPPED_ONCE)), 2: B.proof(fits[2])})
    assert "not proved optimal in fold 1" in both and "How the rules of fold 0 were chosen is not recorded" in both
    assert RU.short(NS(proofs={0: p})) == "Their choice is not recorded, and neither is a gap"


def test_a_status_is_an_optimum_only_with_a_proof_for_every_phase(fits):
    """A record that calls itself optimal, and whose phases do not say so, is not believed. And no status but one is described as an optimum."""
    fit = crafted(fits[0], one=STOPPED_ONCE, status=B.OPTIMAL)
    assert B.proof(fit).status == B.OPTIMAL and not B.proof(fit).optimal and "not proved optimal" in B.proof(fit).text
    assert "The fit has the status of a proved optimum, and its phases say otherwise" in B.proof(fit).text and set(B.ACCEPTED) < set(B.STATUSES)
    from corrected_cascade import recovery as R
    assert set(R.accepted_statuses()) <= set(B.STATUSES) and [n for n, v in B.STATUSES.items() if "proved its optimum" in v] == [B.OPTIMAL]
    assert {B.STATES[s] for s in (B.PROVEN, )} == {"proved optimal"} and all("no proof" in B.STATES[s] or "optimal" not in B.STATES[s] for s in B.STATES if
                                                                             s != B.PROVEN)


# =========================================================================== the accepted run, from the records that a clone has
def test_the_seal_is_read_as_the_planning_record_states_it():
    names = [n for n, v in PL.seal()["nodes"].items() if n.split(".")[1] in ("glass_router", "glass_crossfit") and v.get("solver")]
    found = [B.sealed(*n.split(".")) for n in names]
    states = pd.DataFrame([s["states"] for s in found]).fillna(0).sum()
    assert len(found) == 32 and sum(s["phases"] for s in found) == 2682 == states.sum() and states[B.PROVEN] == 2368 and states[B.STOPPED] == 248
    assert all(s["states"].get(B.STOPPED, 0) + s["states"].get(B.NOTHING, 0) > 0 for s in found), "every one of them has a search that was not proved"
    for k in FOLDS:
        p = B.sealed_proof(f"outer_{k}")
        assert not p.optimal and "not proved optimal" in p.text and "in two identical fits" in p.text and p.status == "valid_unproven_documented"
        assert .25 < p.gap < .91 and f"The largest solver gap is {p.gap:.1%}, and PR 47's seal does not say for which phase" in p.text
        assert p.main is p.inner is None and p.open != p.open, "nobody can tell from the seal how much of phase 1 is open"
    assert "The rules are not proved optimal in any fold" in RU.said({k: B.sealed_proof(f"outer_{k}") for k in FOLDS})


def test_a_fresh_clone_has_it_from_the_seal(monkeypatch):
    """No model is at hand there. Every exhibit of the real accepted run that shows its routes says it, with the largest gap on record."""
    from cascade_workbench import presentation as show, reference as R
    monkeypatch.setattr(R, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no model is opened")))
    most = max(B.sealed(f"outer_{k}")["largest_gap"] for k in FOLDS)
    for shown in (show.routes("glass"), show.decisions("glass"), show.changes("glass"), show.stage("glass", 2)):
        said = " ".join(shown.text.split())
        assert "ot proved optimal in any fold" in said or "Not proved optimal in 5 of 5 folds" in said, shown.name
        assert f"{most:.1%}" in said, shown.name
    assert "proved" not in show.routes("opaque").text, "a forest needs no solver"


def test_the_steps_of_stage_2_say_what_their_status_means(tmp_path):
    """The view of an experiment, here for the accepted reference: no word of the seal stands there without its meaning."""
    from cascade_workbench.experiments import Experiments
    lab = Experiments(tmp_path / "lab")
    said = " ".join(lab.experiment(W.reference("glass")).stage(2).text.split())
    assert "valid_unproven_documented: not proved optimal. The same fit was repeated and gave the same rules." in said
    assert "pass1_empty_no_decision: it is proved that no allowed Pass 1 exists" in said and "valid_optimal" not in said
    steps = {e["step"]: e for e in lab.experiment(W.reference("glass")).stage(2).data["steps"]}
    chosen = {n: e["solver"] for n, e in steps.items() if "solver" in e}
    assert len(chosen) == 30 == len(steps) and "does not say which of the two it belongs to" in said
    for n, s in chosen.items():
        one = B.sealed(*n.split("."))
        assert (s["phases"], s["proven"], s["optimal"]) == (one["phases"], one["states"][B.PROVEN], False)
        assert s["impossible"] == one["states"].get(B.IMPOSSIBLE, 0) == 2 * (n in ("pair_1_2.glass_crossfit", "pair_1_3.glass_crossfit",
                                                                                  "pair_1_4.glass_crossfit"))
        assert s["unproved"] == f"solver gap up to {one['largest_gap']:.1%}, its phase not recorded" and s["unproved"] in said, n
    alone = lab.experiment(W.reference("glass")).stage(2, context="outer_0").text
    assert "valid_unproven_documented: " in alone and "pass1_empty_no_decision" not in alone
    assert "proved" not in lab.experiment(W.reference("opaque")).stage(2).text
    from cascade_workbench import results
    own = [dict(facts=dict(status="valid_optimal, valid_unproven_bounded and valid_unproven_documented")), dict(facts={}), dict(facts=dict(status=None))]
    assert [n.split(":")[0] for n in results._proved(own)] == ["valid_optimal", "valid_unproven_documented", "valid_unproven_bounded"], "of a fit of your own"


def test_the_steps_of_an_experiment_say_which_phase_has_which_gap(fits):
    """From the receipt of a step, without its files. A cross-fit has the searches of all its folds."""
    from cascade_workbench import results
    one, two = crafted(fits[0], two=(B.PROVEN, 1., B.STOPPED, .906)), crafted(fits[1], one=STOPPED_ONCE)
    said = results._solver("outer_0.glass_router", dict(evidence=one.evidence, status=one.status))
    assert said == dict(phases=14, proven=13, impossible=0, optimal=False, unproved="Best among equal sets: solver gap up to 90.6%", sealed=False)
    both = results._solver("outer_0.glass_crossfit", dict(evidence=[one.evidence, two.evidence, fits[2].evidence], statuses=[
        "valid_unproven_documented", "valid_unproven_documented", "valid_optimal"]))
    assert (both["phases"], both["proven"], both["optimal"]) == (42, 40, False)
    assert both["unproved"] == "Most rows: up to 3.9% open, solver gap up to 4.1%. Best among equal sets: solver gap up to 90.6%"
    done = results._solver("outer_2.glass_router", dict(evidence=fits[2].evidence, status=fits[2].status))
    assert done == dict(phases=14, proven=14, impossible=0, optimal=True, unproved="nothing", sealed=False)
    notes = results._proved([dict(facts={}, solver=s) for s in (said, both, done)])
    assert "a gap to its bound for each of the two" in " ".join(notes) and "seal" not in " ".join(notes)
    assert results._proved([dict(facts={}, solver=done)]) == []


def test_what_pr_47_had_to_recover_is_told_as_the_supplement_and_the_seal_have_it():
    """Rule R1 was registered for one router and used nowhere. Rule R2 was used in one fold each of three cross-fits. No other context is named."""
    from corrected_cascade import recovery as R
    known, found = R.registration(), B.recovered()
    assert list(found) == known["scope"]["failed"] and {n: v["rule"] for n, v in found.items()} == {
        "outer_1.glass_router": "R1", "pair_1_2.glass_crossfit": "R2", "pair_1_3.glass_crossfit": "R2", "pair_1_4.glass_crossfit": "R2"}
    nodes = PL.seal()["nodes"]
    statuses = {n: nodes[n].get("statuses") for n in nodes if nodes[n]["provenance"] == "recovered" and nodes[n].get("statuses")}
    assert not any(R.BOUNDED in np.atleast_1d(v) for v in statuses.values()), "R1 was not needed"
    empty = {n: [i for i, s in enumerate(v) if s == R.EMPTY] for n, v in statuses.items() if R.EMPTY in np.atleast_1d(v)}
    assert empty == {n: [v["fold"]] for n, v in found.items() if v["impossible"]} == {
        "pair_1_2.glass_crossfit": [0], "pair_1_3.glass_crossfit": [3], "pair_1_4.glass_crossfit": [0]}
    shown = RU.recovery()
    ended = dict(zip(shown.frame("stopped").fit, shown.frame("stopped").ended))
    assert "accepted by the ordinary rule" in ended["outer_1.glass_router"] and "R1 was not needed" in ended["outer_1.glass_router"]
    assert ended["pair_1_3.glass_crossfit"].startswith("R2 used in fold 3. The other 4 folds accepted by the ordinary rule")
    for fit, left in zip(shown.frame("stopped").fit, shown.frame("stopped").open):
        s = B.sealed(*fit.split("."))
        lost = s["phases"] - s["states"][B.PROVEN] - s["states"].get(B.IMPOSSIBLE, 0)
        assert left == f"{lost} of {s['phases']} solver phases, solver gap up to {s['largest_gap']:.1%}, its phase not recorded"
    folds = shown.frame("folds").set_index("fold")
    assert list(folds.index[folds.router == "made again"]) == [1] and folds.learned[0] == "none" and folds.learned[1] == "block 2, block 3 and block 4"
    kept = dict(zip(shown.frame("kept").what, shown.frame("kept").value))
    assert kept["Made again"].startswith("17 of 242 steps: the 4 that had stopped and 13") and kept["Left as they were"].startswith("the other 225 steps")
    assert R.PROCEDURE in shown.text and R.SHA256[:16] in shown.text and "The workbench does not use them" in shown.text


def test_the_workbench_does_not_install_the_recovery_rules():
    """Its steps run PR 47's registered runners. The two rules are installed by PR 47's recovery alone."""
    from corrected_cascade import execution as EX, recovery as R
    assert not R.installed() and EX.RUNNERS["glass_router"] is not R.RUNNERS["glass_router"]
    for path in (M.BANK / "cascade_workbench").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "recovery.install" not in text and "R.install(" not in text and "recovery.RUNNERS" not in text, path.name


@pytest.mark.parametrize("fold, contexts", [(0, ()), (1, ("outer_1", "pair_1_2", "pair_1_3", "pair_1_4")), (2, ("pair_1_2", )), (3, ("pair_1_3", )), (
    4, ("pair_1_4", ))])
def test_a_plan_says_what_had_to_be_recovered_before_it_gives_a_code(fold, contexts, tmp_path):
    from cascade_workbench.experiments import Experiments
    trial = W.reference("glass").override(stage2=dict(max_pass2_rules=12), name="more rules")
    p = PL.resolve(trial, fold=fold)
    assert tuple(sorted(n.split(".")[0] for n in p.recovered)) == contexts
    for said in (trial.preview(fold=fold).text, Experiments(tmp_path / "lab").experiment(trial, fold=fold).review(stage=2).text):
        said = " ".join(said.split())
        assert ("Recovery: " in said) is bool(contexts) and all(c in said for c in contexts)
        if contexts:
            told, rest = said.index("Recovery: "), said[said.index("Recovery: "):]
            assert "That supplement covers PR 47's run alone, and this workbench does not use it" in rest and "Rule R2: such a Pass 1 takes no row" in rest
            assert ("Rule R1" in rest) is ("outer_1" in contexts) and "Where yours leave Pass 1 as it is" in rest
            assert "confirm='" not in said or said.index("confirm='") > told, "first the explanation, then the code"


def test_a_plan_with_the_registered_settings_says_that_the_search_stops_again():
    said = " ".join(W.reference("glass").preview(fold=2, again="stage2").text.split())
    assert "With the registered settings of Stage 2 pair_1_2 will stop again, so fold 2 would get no result" in said
    assert "A fixed stage3.interactions needs no cross-fit, and is another experiment" in said
    fixed = W.reference("glass").override(stage3=dict(interactions="zero"))
    assert PL.resolve(fixed, fold=2, again="stage2").recovered == () and PL.resolve(fixed, fold=1, again="stage2").recovered == ("outer_1.glass_router", )
    alone = " ".join(W.reference("glass").preview(context="outer_1", again="stage2").text.split())
    assert "The router of outer_1 can go through or stop" in alone and "R2" not in alone


def test_a_recovered_router_that_is_used_again_is_named_and_nothing_else_changes():
    """Three explanations more, and the same plan: its specification does not know about them, so no code and no stored result is touched."""
    trial = W.reference("glass").override(stage3=dict(max_bins=64))
    p = PL.resolve(trial, fold=1)
    assert p.recovered == () and "Stage 2 of outer_1, pair_1_2, pair_1_3 and pair_1_4 is reused as PR 47's recovery run made it" in " ".join(trial.preview(
        fold=1).text.split())
    assert "recovery run" not in trial.preview(fold=0).text and "recovery run" not in W.reference("opaque").override(stage3=dict(max_depth=4)).preview().text
    assert "ecover" not in json.dumps(PL.plain(p.specification()) if hasattr(PL, "plain") else p.specification(), default=str)


# =========================================================================== the accepted routers themselves
def test_the_accepted_routers_say_what_the_seal_says_about_them():
    """Needs the store of the research machine. The stored evidence of the first fit against the seal, which counts both fits."""
    from cascade_workbench import reference as R
    here = PL.availability(PL.resolve(W.reference("glass").override(stage4=dict(alpha=.4)), fold=0), R.Stores())
    assert not here["refused"], here["refused"]
    if here["missing"]:
        pytest.skip(f"PR 47's accepted run is not in {here['store']}: {here['missing'][0]} is missing")
    for k in FOLDS:
        fit = R.load("corrected_glass", "development", fold=k).value["bundle"]["upstream"][1]
        p, sealed = B.proof(fit), B.sealed(f"outer_{k}")
        assert p.phases * sealed["fits"] == sealed["phases"] == 28 and 1 <= p.phases - p.proven <= sealed["phases"] - sealed["states"][B.PROVEN]
        assert not p.optimal and "not proved optimal" in p.text and p.gap <= sealed["largest_gap"] + 1e-12 and p.open == p.open and 0 <= p.open < 1
        assert all(s.repeated == "gave the same rules" and s.unit == "rows" for s in B.searches(fit) if not s.proven)
        shown = RU._rulebook(fit, "the rules", RU.Scope("GLASS reference", f"router of outer_{k}", "read", "sealed"))
        passes = shown.frame("passes").set_index("step")
        assert (passes.right >= passes.least).all() and (passes.rows >= passes.support).all() and passes.subscribers["Pass 1"] <= passes.cap["Pass 1"]
