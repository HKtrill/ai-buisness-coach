"""The rows of both passes (``stage2.populations``): made again from the raw rows, held against the sealed router, refused where something contradicts, and
never mixed between two systems. On the small accepted GLASS run and the small arbiter of ``workshop``. Synthetic: no value is a result."""
from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pandas as pd
import pytest

from cascade_workbench import failures, replay, rulebook as B
from cascade_workbench.configuration import WorkbenchConfig
from cascade_workbench.experiments import Experiments
from cascade_workbench.stage2 import exhibits as X, populations as P
from cascade_workbench.stage2.desk import Desk

from . import accepted, workshop

ACTIVE = WorkbenchConfig.reference("glass")


@pytest.fixture(scope="module")
def world(accepted_glass_run):
    folder = workshop.made(accepted_glass_run.root)
    with pytest.MonkeyPatch.context() as mp:
        yield accepted.install(accepted_glass_run, mp), workshop.install(mp, folder)
        accepted_glass_run.leave()


@pytest.fixture(scope="module")
def run(world, tmp_path_factory):
    run = replay.Replay(Experiments(tmp_path_factory.mktemp("lab") / "experiments").experiment(ACTIVE))
    run.open()
    return run


@pytest.fixture(scope="module")
def kept(world):
    kept = world[1]
    kept.open(kept.find())
    return kept


@pytest.fixture(scope="module")
def studies(run):
    return Desk(run).studies()


def again(run, fold, change, **how):
    """The study of a router after something in a copy of it was changed."""
    fit = copy.deepcopy(run.models(fold)[1])
    change(fit)
    return P.studied(fit, run.x, fold, "receipt", "fixture", "sealed", **how)


# =========================================================================== the corrected cascade
def test_every_fold_has_its_own_checked_rows(studies, run):
    for k, s in enumerate(studies):
        fit = run.models(k)[1]
        assert s.checks.holds.all() and len(s.checks) == 17 and (s.system, s.fold) == (P.CORRECTED, k)
        assert s.left.sum() == fit.evidence["remainder"]["rows"] and np.array_equal(s.left, np.asarray(fit.router.fit_report_["remainder_mask"]))
        assert not s.left.flags.writeable and not s.y.flags.writeable
        outer = run._opened(k).X.index
        assert not np.isin(s.X.index, outer).any()
    assert len({s.population for s in studies}) == 5


def test_the_rows_of_pass_2_are_what_the_inner_rules_leave_and_not_the_final_ones(studies, run):
    """Counted here once more by hand, from the frames of the inner folds."""
    differs = 0
    for s in studies:
        left = np.ones(len(s.y), bool)
        for j, rules in enumerate(s.inner_rules):
            for i in np.flatnonzero(s.inner == j):
                row = s.frames[j].iloc[i]
                left[i] = not any(all(row[c] == v for c, v in r.conditions) for r in rules)
        assert np.array_equal(left, s.left)
        o = s.other_way()
        assert o["recorded_rows"] == left.sum() and o["only_recorded_rows"] - o["only_final_rows"] == o["recorded_rows"] - o["final_rows"]
        differs += o["only_recorded_rows"] + o["only_final_rows"]
    assert differs                                                   # else the whole distinction would not be tested


def test_the_table_of_rows_adds_up(studies):
    f = P.table(studies)
    assert (f.taken + f.left == f.rows).all() and (f.taken_subscribers + f.left_subscribers == f.subscribers).all()
    assert (f.left_rate > f.rate).all()                              # Pass 1 takes away mostly others
    assert X.populations(studies).tables["rows"].frame().equals(f)


CONTRADICTIONS = dict(
    mask=(lambda f: f.router.fit_report_.update(remainder_mask=np.roll(f.router.fit_report_["remainder_mask"], 7)), "Pass 2|remainder|rows"),
    ids=(lambda f: f.evidence["remainder"].update(index=list(f.evidence["remainder"]["index"])[::-1]), "ids|Pass 2|order"),
    count=(lambda f: f.evidence["remainder"].update(rows=f.evidence["remainder"]["rows"] + 1), "rows|Pass 2"),
    taken=(lambda f: f.evidence["counts"]["pass2"].update(routed_rows=1), "The rows that Pass 2 takes"),
    leaked=(lambda f: f.evidence["counts"]["pass1"].update(routed_positives=0), "The subscribers that Pass 1 takes"),
    folds=(lambda f: setattr(f.router, "inner_fold_id_", np.roll(f.router.inner_fold_id_, 1)), "The inner fold of every row"),
    labels=(lambda f: f.evidence.update(train_label_fingerprint="0" * 64), "The labels of the fitting rows"),
    features=(lambda f: f.evidence["inner_feature_pathway"]["inner_folds"][2].update(bins_fingerprint="0" * 16), "The features of the inner folds"),
    config=(lambda f: setattr(f.router, "config", dataclasses.replace(f.router.config, min_union_precision_pass2=.2)), "The configuration of the router"),
    bins=(lambda f: f.bins.iloc.__setitem__((3, 0), 1 - f.bins.iloc[3, 0]), "The bins, made again from the raw rows"))


@pytest.mark.parametrize("what", CONTRADICTIONS)
def test_a_router_that_contradicts_its_rows_is_refused(run, what):
    change, said = CONTRADICTIONS[what]
    with pytest.raises((B.EvidenceError, ValueError), match=said) as e:
        again(run, 1, change)
    facts = getattr(e.value, "facts", {})
    if what not in ("mask", "ids", "count"):                         # these end in the check of the record itself (``rulebook``), which names no line
        told = failures.safe("EvidenceError", facts)
        assert (told["step"], told["fold"]) == ("stage2", 1) and told["check"] in P.CHECKED and f"What does not hold: {told['check']}" in failures.words(told)


def test_every_check_has_a_name_that_may_be_said_outside_and_no_other_name_is(studies, kept):
    """A failure on the research machine can name what did not hold, because the names are known here. Everything else stays in the message."""
    seen = {P.plainly(w)[1] for s in studies for w in s.checks.what} | {P.plainly(w)[1] for w in kept.extraction.checks.what}
    seen |= {P.plainly(w)[1] for name in ("GLASS-A0", "G-2", "R-1") for k in range(5) for w in kept.study(name, k).checks.what}
    assert seen == P.CHECKED and not any(c.isdigit() for w in seen - {"The digest of SHA256SUMS.txt", "The rows of Pass 2 in the mask and in the evidence"}
                                         for c in w.replace("Pass 1", "").replace("Pass 2", "").replace("GLASS-A0", ""))
    assert P.plainly("Fold 3: rows and subscribers") == (3, "rows and subscribers") and P.plainly("Rule 12: its rows") == (None, "its rows")
    said = P.Checks("customer 4711", 2)
    with pytest.raises(B.EvidenceError, match="4711") as e:
        said.holds("The bins of customer 4711", False)
    told = failures.safe("EvidenceError", e.value.facts)
    assert told["check"] == failures.UNKNOWN and told["fold"] == 2 and "4711" not in failures.words(told)


def test_other_inner_rules_are_found_because_they_are_asked_again(run):
    """The mask, the counts and the ids all agree with one another here. Only asking the inner rules once more shows that they did not make these rows."""
    def swap(f):
        rules = f.router.inner_pass1_rules_
        rules[0], rules[1] = rules[1], rules[0]
    fit = run.models(1)[1]
    assert [B.conditions(r.segment) for r in fit.router.inner_pass1_rules_[0]] != [B.conditions(r.segment) for r in fit.router.inner_pass1_rules_[1]]
    with pytest.raises(B.EvidenceError, match="asked again"):
        again(run, 1, swap)
    assert again(run, 1, swap, remake=False).frames is None         # without the features of the inner folds nobody can see it, and no Pass 1 can be tried


def test_a_router_without_the_evidence_says_what_is_missing_and_what_it_would_cost(run):
    def drop(f):
        f.router.fit_report_.pop("remainder_mask")
        f.evidence["remainder"].pop("index")
    with pytest.raises(B.EvidenceError) as e:
        again(run, 1, drop)
    said = str(e.value)
    assert "does not say on which rows" in said and "--context outer_1 --again stage2 --stage router" in said and "runs nothing" in said


# =========================================================================== PR 48's arbiter, and no mixing
def test_the_arbiter_has_rows_of_its_own(kept, studies):
    for k in range(5):
        a, r, s = kept.study("GLASS-A0", k), kept.study("R-1", k), studies[k]
        assert a.system == r.system == P.ARBITER and a.rows_of_pass1 == r.rows_of_pass1 != s.rows_of_pass1
        assert set(a.X.index) < set(s.X.index)                       # open rows are some of the fitting rows of the same fold
        assert len(a.y) < len(s.y) and any("prob" in c for c in a.X) and not any("prob" in c for c in s.X)
        assert np.array_equal(r.X.index[r.left], kept.run("R-1").fits[k]["record"]["evidence"]["remainder"]["index"])


def test_two_systems_two_folds_and_two_groups_of_pass_2_are_not_compared(kept, studies):
    with pytest.raises(P.OtherRows, match="belongs to the corrected cascade and R-1, fold 0 to the PR 48 arbiter"):
        P.same_rows(studies[0], kept.study("R-1", 0))
    with pytest.raises(P.OtherRows, match="are different folds"):
        P.same_rows(studies[0], studies[1])
    k = next(k for k in range(5) if not np.array_equal(kept.study("R-1", k).left, kept.study("GLASS-A0", k).left))
    with pytest.raises(P.OtherRows, match="Pass 2 of GLASS-A0, fold . was chosen on other rows than Pass 2 of R-1"):
        P.same_rows(kept.study("GLASS-A0", k), kept.study("R-1", k))
    s = studies[2]
    P.same_rows(s, dataclasses.replace(s))
    other = dataclasses.replace(s, y=np.roll(s.y, 1))
    with pytest.raises(P.OtherRows, match="different fitting rows"):
        P.same_rows(s, other)


def test_g1_has_no_rows_in_the_extraction(kept):
    with pytest.raises(ValueError, match="G-1 has another filter"):
        kept.study("G-1", 0)


def test_the_bins_are_counted_on_the_rows_of_each_pass(studies):
    s = studies[0]
    f = P.bins(s).set_index("bin")
    for c in s.X:
        v = s.X[c].to_numpy() == 1
        assert f.loc[c].tolist() == [v.sum(), s.y[v].sum(), (v & s.left).sum(), s.y[v & s.left].sum()]


def test_the_scales_turn_shares_of_pass_2_into_shares_of_all(studies):
    s = studies[0]
    r, c = s.scales()
    assert (r, c) == pytest.approx((s.y[s.left].sum() / s.y.sum(), s.left.mean()), abs=0)
    assert s.scales(np.ones(len(s.y), bool)) == (1., 1.)


def test_the_exhibits_name_system_fold_rows_and_way(studies, kept):
    for e in (X.checks(studies, 0), X.populations(studies), X.other_way(studies), X.bins(studies[0]), X.rules(studies[0], "pass2"), X.arbiter_rows(kept)):
        said = " ".join(e.scope.lines())
        assert "corrected cascade" in said or "PR 48 arbiter" in said
        assert "fold" in said and "Numbers: " in said and "Standing: " in said
    e = X.rules(studies[0], "pass2")
    f, u = e.tables["rules"].frame(), e.tables["set"].frame().iloc[0]
    s = studies[0]
    m = np.column_stack([pd.concat([s.X[c] == v for c, v in r.conditions], axis=1).all(axis=1) for r in s.rules if r.step == "pass2"]) & s.left[:, None]
    assert f.matches.tolist() == m.sum(axis=0).tolist() and f.alone.tolist() == (m & (m.sum(axis=1) == 1)[:, None]).sum(axis=0).tolist()
    assert f.takes.sum() == u.rows == m.any(axis=1).sum() and u.twice == (m.sum(axis=1) > 1).sum()
    assert u["share"] == pytest.approx(s.y[m.any(axis=1)].sum() / s.y.sum()) and u.right == pytest.approx(s.y[m.any(axis=1)].mean())
