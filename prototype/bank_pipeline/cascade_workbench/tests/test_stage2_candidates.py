"""The candidates of a pass and what was possible with them (``stage2.generation``, ``stage2.frontier``): every rule is accounted for, a question that was not
asked is no answer, and the sets and proofs are held against a count by hand. The searches are genuine ones of PR 37's generator and PR 47's solver on the
small worlds of ``workshop``. Synthetic: no value is a result."""
from __future__ import annotations

import dataclasses
import itertools
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cascade_workbench import replay, rulebook as B
from cascade_workbench.configuration import WorkbenchConfig
from cascade_workbench.experiments import Experiments
from cascade_workbench.stage2 import exhibits as X, frontier as F, generation as N, replays as R, work as W
from cascade_workbench.stage2.desk import Desk

from . import accepted, workshop
from .test_stage2_trials import Here

ACTIVE = WorkbenchConfig.reference("glass")


@pytest.fixture(scope="module")
def world(accepted_glass_run):
    folder = workshop.made(accepted_glass_run.root)
    with pytest.MonkeyPatch.context() as mp:
        yield accepted.install(accepted_glass_run, mp), workshop.install(mp, folder)
        accepted_glass_run.leave()


@pytest.fixture(scope="module")
def desk(world, tmp_path_factory):
    run = replay.Replay(Experiments(tmp_path_factory.mktemp("lab") / "experiments").experiment(ACTIVE))
    run.open()
    desk = Desk(run)
    desk.prepare(inner=True)
    return desk


@pytest.fixture(scope="module")
def deep(world):
    """A search of R-1 with rules of three conditions, on the rows of its fold 1."""
    kept = world[1]
    kept.open(kept.find())
    s = kept.study("R-1", 1)
    return s, N.run("pass2", *s.of("pass2"), s.config, "r1", s.scales())


def holds(rule: str, frame: pd.DataFrame) -> np.ndarray:
    """On which rows a rule holds, by hand."""
    out = np.ones(len(frame), bool)
    for part in rule.split(" & "):
        name, _, value = part.partition("=")
        out &= frame[name].to_numpy() == int(value)
    return out


# =========================================================================== the account
def test_every_rule_that_was_looked_at_is_accounted_for(desk, deep):
    for s in desk.studies():
        for p in B.PASSES:
            assert desk.generated(s, p).adds_up().holds.all()
    g = deep[1]
    assert g.adds_up().holds.all() and [d["depth"] for d in g.depths] == [2, 3]
    f = N.ledger(g, "r1")
    for depth, d in zip((2, 3), g.depths):
        at = f[f.depth == depth]
        asked = at[at.applied]
        assert asked.asked.iloc[0] == d["considered"] - d["empty"] and asked.passed.iloc[-1] == d["accepted"]
        assert asked.asked.tolist()[1:] == asked.passed.tolist()[:-1]             # each question is asked of what the one before let through
        assert asked.refused.sum() == sum(d["refused"].values())


def test_a_question_that_was_not_asked_is_told_from_one_that_was_passed(desk, deep):
    s = desk.study(0)
    g = desk.generated(s, "pass2")
    f = N.ledger(g).set_index(["depth", "check"])
    assert not f.loc[(2, "precision_range"), "applied"] and f.loc[(2, "precision_range"), "asked"] == 0
    assert f.loc[(2, "duplicate_base_features"), "applied"] and f.loc[(2, "duplicate_base_features"), "asked"] > 0
    below = g.candidates[(g.candidates.reason == "precision_low")]
    assert len(below)                                                # such a rule got through the search, and the gate has refused it
    way = N.follow(g, below.rule.iloc[0], *s.of("pass2"), s.config).set_index("station")
    assert way.loc["search: share of the right class", "ended"] == "not asked at this length" and way.loc["gate: precision_low", "ended"].startswith("refused")
    deep_ones = N.ledger(deep[1], "r1").set_index(["depth", "check"])
    assert deep_ones.loc[(3, "precision_range"), "applied"] and deep_ones.loc[(2, "insufficient_support"), "applied"]     # R-1 asks for rows at two conditions
    shown = X.funnel(s, "pass2", g).tables["search"].frame().set_index(["depth", "check"])
    assert shown.loc[(2, "Share of the right class"), "applied"] == "no"


def test_the_gates_overlap_and_the_first_reasons_do_not(desk):
    for s in desk.studies():
        for p in B.PASSES:
            g = desk.generated(s, p)
            f, c = N.gates(g), g.candidates
            assert f["first"].sum() == (~c.eligible).sum() and f.refused.sum() >= f["first"].sum() >= f.alone.sum()
            assert (f.asked[f.applied] == len(c)).all() and (f.refused[~f.applied] == 0).all()
            for r in f[f.applied].itertuples():                      # each gate once more, by hand, from the measures of the candidates
                v = c.subscribers if r.gate == "leakage_abs" else c[dict(leakage="recall").get(r.gate.split("_")[0], r.gate.split("_")[0])]
                bad = v < r.threshold - 1e-12 if r.gate.endswith("low") else v > r.threshold + 1e-12
                if r.gate != "leakage_rate":
                    assert int(bad.sum()) == r.refused, (p, r.gate)


def test_the_candidates_are_counted_on_the_rows_of_their_pass(desk):
    for p in B.PASSES:
        s = desk.study(3)
        rows, y = s.of(p)
        for r in desk.generated(s, p).candidates.itertuples():
            m = holds(r.rule, rows)
            assert (r.support, r.subscribers) == (m.sum(), y[m].sum())
            assert r.precision == pytest.approx((y[m] == 0).mean() if p == "pass1" else y[m].mean())


def test_the_counts_are_those_that_the_fits_recorded(desk):
    """For all 35 searches: as many candidates past the gates, and the rules of the router among them."""
    for s in desk.studies():
        for q in s.searches:
            g = desk.generated(s, q.key)
            assert g.candidates.eligible.sum() == q.candidates
            rules = [r for r in s.rules if r.step == q.key] if q.key in B.PASSES else s.inner_rules[int(q.key[-2])]
            assert {tuple(sorted(r.conditions)) for r in rules} <= {tuple(sorted(N.parsed(r))) for r in g.universe.rule}


def test_the_sealed_searches_of_r1_are_repeated_count_by_count(world):
    lines = R.searches(world[1], "R-1", {}, folds=(1, 3))
    assert lines.holds.all() and set(lines.part) == {"searches", "gates", "PR 48's replay"}


def test_a_rule_can_be_followed_to_where_it_ends(desk):
    s = desk.study(0)
    g, (rows, y) = desk.generated(s, "pass2"), s.of("pass2")
    at = g.candidates.set_index("rule")
    ends = {}
    for rule in at.index:
        way = N.follow(g, rule, rows, y, s.config)
        ends[rule] = way.ended.iloc[-1]
        assert (ends[rule] == "in") == bool(at.universe[rule])
    twice = N.follow(g, "behav_hot=1 & behav_cold=1", rows, y, s.config)
    assert twice.ended.tolist() == ["refused"] and "each feature is used once" in twice.station[0]


# =========================================================================== the language, and every set
def test_the_language_is_every_rule_with_one_to_three_conditions(desk):
    s = desk.study(2)
    g = desk.generated(s, "pass2")
    f, (rows, y) = F.language(s, g), s.of("pass2")
    from selective_cascade.corrections import pass2_frontier as PF
    assert f.attrs["language"] == len(PF.Language(list(rows)).depth)
    found = {}
    for n in (1, 2, 3):
        for names in itertools.combinations(sorted(rows), n):
            for values in itertools.product((0, 1), repeat=n):
                m = holds(" & ".join(f"{a}={v}" for a, v in zip(names, values)), rows)
                found[tuple(zip(names, values))] = (int(m.sum()), int(y[m].sum()))
    assert all(found[tuple(sorted(N.parsed(r.rule)))] == (r.support, r.subscribers) for r in f.itertuples())
    assert {N.parsed(r) for r in f.rule[f.state == "universe"]} == {N.parsed(r) for r in g.universe.rule}


def test_allowed_is_what_nothing_refuses_and_the_length_of_a_rule_counts(desk, deep):
    """Every rule that a search has made says what became of it. ``allowed`` has to say the same from the measures alone."""
    for s, p, g in [*((s, p, desk.generated(s, p)) for s in desk.studies() for p in B.PASSES), (deep[0], "pass2", deep[1])]:
        c = g.candidates
        assert (N.allowed(g, s.search, c.depth.to_numpy(), c.support.to_numpy(), c.subscribers.to_numpy()) == c.eligible).all()
    s = desk.study(2)
    g = desk.generated(s, "pass2")
    whole = g.candidates[g.candidates.support == g.rows]             # these hold on every row of Pass 2. Only rules with three conditions are asked for that
    assert whole.eligible.all() and whole.universe.any() and g.calls["search"]["coverage_cap"] < 1
    ask = lambda depth: N.allowed(g, "pr47", np.full(len(whole), depth), whole.support.to_numpy(), whole.subscribers.to_numpy())
    assert ask(2).all() and not ask(3).any()


def _by_hand(g, rows, y, r: F.Requirement):
    """The best allowed set of up to three rules, by trying all of them one after the other."""
    names = list(g.universe.rule)
    m = {n: holds(n, rows) for n in names}
    best, whole = (0, None), int(y.sum())
    for n in range(1, 4):
        for some in itertools.combinations(names, n):
            if not r.rules[0] <= n <= r.rules[1]:
                continue
            u = np.any([m[x] for x in some], axis=0)
            took, subs = int(u.sum()), int(y[u].sum())
            right = took - subs if r.step == "pass1" else subs
            ok = took >= r.rows and Fraction(right, max(took, 1)) >= r.right and (r.leakage is None or subs <= np.floor(r.leakage * whole + 1e-9))
            if ok and r.novelty is not None:
                for x in some:
                    own = int((m[x] & ~np.any([m[z] for z in some if z != x] or [np.zeros(len(u), bool)], axis=0)).sum())
                    ok &= own >= max(1, int(np.ceil(r.novelty * m[x].sum() - 1e-9)))
            if ok and took > best[0]:
                best = (took, subs)
    return best


def test_the_best_set_is_the_one_that_a_count_by_hand_finds(desk):
    for k, p in ((0, "pass1"), (0, "pass2"), (3, "pass2")):
        s = desk.study(k)
        g, (rows, y), r = desk.generated(s, p), s.of(p), F.requirement(s.config, p)
        for q in (r, r._replace(novelty=None), r._replace(right=Fraction(97, 100) if p == "pass1" else Fraction(1, 3)), r._replace(rows=r.rows * 2),
                  r._replace(leakage=.06) if p == "pass1" else r._replace(rules=(1, 2))):
            best = desk.sets(s, p).best(q)
            assert (best["rows"] if best else 0) == _by_hand(g, rows, y, q)[0]


def test_the_best_sets_are_those_that_the_solver_has_proved(desk):
    """Where the recorded search is proved and has at most three rules, both have to take as many rows. Where it has more, three rules give no more."""
    equal = 0
    for s in desk.studies():
        for q in s.searches:
            best = desk.sets(s, q.key).best(F.requirement(s.config, q.step))
            rows = best["rows"] if best else 0
            if q.phase1 == B.PROVEN:
                assert rows <= q.rows and (rows == q.rows or q.rules > 3)
                equal += rows == q.rows
    assert equal >= 15
    f = X.agreement(desk, desk.studies(), inner=True).tables["searches"].frame()
    assert len(f) == 35 and set(f.state) <= {"equal", "the recorded set has more rules"} and (f.there == f.rules).all() and (f.rules >= 1).all()
    assert len(X.agreement(desk, desk.studies()).tables["searches"].frame()) == 10


def test_what_holds_a_set_back(desk):
    s = desk.study(0)
    for p in B.PASSES:
        z, r = desk.sets(s, p), F.requirement(s.config, p)
        now = z.best(r)["rows"]
        free = dict(right=r._replace(right=Fraction(0)), rows=r._replace(rows=1), novelty=r._replace(novelty=None), leakage=r._replace(leakage=None))
        names = {**F.BINDS["both"], **F.BINDS[p]}
        want = [names[n] for n, q in free.items() if n in names and (z.best(q) or dict(rows=0))["rows"] > now]
        assert z.binding(r) == want
    assert desk.sets(s, "pass2").binding(F.requirement(s.config, "pass2")) == ["share of subscribers"]


def test_the_front_has_no_set_that_another_one_beats(desk):
    s = desk.study(0)
    one = desk.sets(s, "pass1").front(F.requirement(s.config, "pass1"))
    assert (np.diff(one.subscribers) > 0).all() and (np.diff(one.rows) > 0).all()
    two = desk.sets(s, "pass2").front(F.requirement(s.config, "pass2"))
    assert (np.diff(two.rows) > 0).all() and (np.diff(two.subscribers / two.rows) < 0).all()


# =========================================================================== what a finished search proves
def test_a_proof_holds_under_a_stricter_requirement_that_its_set_meets(desk):
    """``settled`` against a new search over all sets, for many other requirements. Only sets of up to three rules, so that the count by hand is the truth."""
    said = dict.fromkeys((F.SAME, F.BOUND, F.FLOOR, F.OPEN), 0)
    for s in desk.studies():
        for q in s.searches:
            old, z = F.requirement(s.config, q.step), desk.sets(s, q.key)
            best = z.best(old)
            if q.phase1 != B.PROVEN or best is None or best["rows"] != q.rows:
                continue
            rows, y = (s.of(q.key) if q.key in B.PASSES else (s.frames[int(q.key[-2])][s.inner != int(q.key[-2])], s.y[s.inner != int(q.key[-2])]))
            rules = [r for r in s.rules if r.step == q.key] if q.key in B.PASSES else s.inner_rules[int(q.key[-2])]
            novel = F.novelty(s, q.step, rows, rules)
            for new in (old._replace(right=old.right + Fraction(d, 200)) for d in (-4, -1, 1, 2, 4)):
                known, now = F.settled(q, old, new, novel), z.best(new)
                said[known.answer] += 1
                most = now["rows"] if now else 0
                if known.answer == F.SAME:
                    assert most == q.rows
                elif known.answer == F.BOUND:
                    assert most <= q.bound
                elif known.answer == F.FLOOR:
                    assert most >= q.rows
    assert said[F.SAME] and said[F.BOUND] and said[F.FLOOR]


def test_nothing_is_settled_by_a_search_that_ran_out_of_time_without_a_set(desk):
    s = desk.study(0)
    q, r = next(q for q in s.searches if q.key == "pass2"), F.requirement(s.config, "pass2")
    lost = q._replace(phase1="no_solution", found="infeasible", rows=0., subscribers=0., rules=0, reached=B.NAN, bound=B.NAN)
    assert F.settled(lost, r, r._replace(rows=r.rows + 1)).answer == F.OPEN
    proved = q._replace(phase1=B.IMPOSSIBLE, phase2=B.IMPOSSIBLE, found="infeasible", rows=0., subscribers=0., rules=0, reached=0., bound=0.)
    more = F.settled(proved, r, r._replace(rows=r.rows + 1))
    assert proved.empty and more.answer == F.NOTHING != F.SAME       # none stays none if more is asked, and that is no set that stays
    assert F.settled(proved, r, r._replace(rows=r.rows - 1)).answer == F.OPEN


def test_requirements_are_read_as_exact_fractions(desk):
    s = desk.study(0)
    r = F.requirement(dataclasses.replace(s.config, min_union_precision_pass2=.33, min_union_npv_pass1=.957), "pass2")
    assert r.right == Fraction(33, 100) and F.requirement(dataclasses.replace(s.config, min_union_npv_pass1=.957), "pass1").right == Fraction(957, 1000)
    z = desk.sets(s, "pass2")
    i = int(np.flatnonzero(z.allowed(r._replace(right=Fraction(0), rows=1, novelty=None, rules=(1, 3))))[0])
    exact = Fraction(int(z.found[i]), int(z.taken[i]))
    free = r._replace(rows=1, novelty=None, rules=(1, 3))
    assert z.allowed(free._replace(right=exact))[i] and not z.allowed(free._replace(right=exact + Fraction(1, 10**12)))[i]


# =========================================================================== which verdict belongs to which rule
def _twice(rule, i):
    """A rule with two bins of one feature, which the generator never makes and the selector has to leave out."""
    segment = {("behav_cold", 0), ("behav_hot", i % 2), *[c for c in rule.segment if not c[0].startswith("behav_")][:1]}
    return dataclasses.replace(rule, rule_id=10**6 + i, segment=frozenset(segment))


@pytest.mark.parametrize("solve", [False, True], ids=["without the solver", "with the solver"])
@pytest.mark.parametrize("step", B.PASSES)
@pytest.mark.parametrize("where", [("first",), ("middle",), ("last",), ("first", "middle", "last")], ids="-".join)
def test_a_rule_left_out_for_its_structure_moves_no_verdict(desk, monkeypatch, step, solve, where):
    from glass_pipeline.glass_router.rule_evaluator.rule_evaluator import RuleEvaluator
    s, real, put = desk.study(1), RuleEvaluator.evaluate_candidates, []
    rows, y = s.of(step)
    given = (step, rows, y, s.config, "pr47", s.scales() if step == "pass2" else (1., 1.), solve)
    clean = N.run(*given)

    def mixed(self, *a, **k):
        found = list(real(self, *a, **k))
        for at in where:
            place = dict(first=0, middle=len(found) // 2, last=len(found))[at]
            found.insert(place, _twice(found[min(place, len(found) - 1)], len(put)))
            put.append(found[place])
        return found
    monkeypatch.setattr(RuleEvaluator, "evaluate_candidates", mixed)
    g = N.run(*given)
    assert list(g.broken) == [N.definition(r) for r in put] and clean.broken == ()
    pd.testing.assert_frame_equal(g.candidates, clean.candidates)
    assert g.evaluated == clean.evaluated + len(where) and g.chosen == clean.chosen and (g.chosen is not None) == solve
    f = g.adds_up().set_index("what").holds
    assert f[[w for w in f.index if "gates" in w or "for the solver" in w]].all()


def _rule(name, **what):
    r = dict(dict(support=10, precision=.5, recall=.2, coverage=.1), **what)
    return SimpleNamespace(segment=frozenset({(name, 1)}), **r)


def _said(r, **what):
    c = dict(definition=N.definition(r), support=r.support, metrics=dict(precision=r.precision, recall=r.recall, coverage=r.coverage),
             gates=dict(precision_low=True), reason=None)
    return dict(c, **what)


def test_the_gates_need_one_verdict_for_each_rule_about_its_own_numbers():
    rules = [_rule(n, support=10 + i) for i, n in enumerate("abcd")]
    said, once = [_said(r) for r in rules], [{}]
    assert list(N.verdicts(rules, once, said)) == ["a=1", "b=1", "c=1", "d=1"] and N.verdicts([], [], []) == {}
    wrong = dict(
        missing=(rules, once, said[:1] + said[2:], "1 of 4 candidates did not come to the gates"),
        twice=(rules, once, [*said, said[2]], "the gates have two verdicts about 1 rules"),
        unexpected=(rules[:3], once, said, "a verdict about 1 rules that are no candidates"),
        turned=(rules, once, said[::-1], "in another order than the selector has"),
        exchanged=(rules, once, [said[0], dict(said[1], definition="c=1"), dict(said[2], definition="b=1"), said[3]], "in another order|other numbers"),
        numbers=(rules, once, [*said[:3], _said(rules[3], support=99)], "about other numbers than its rule has"),
        contradiction=(rules, once, [*said[:3], _said(rules[3], reason="precision_low")], "contradicts its own gates"),
        same=([*rules, rules[0]], once, [*said, said[0]], "1 rules stand twice among the candidates"),
        never=(rules, [], [], "asked 0 times, and 1 times were expected"),
        again=(rules, [{}, {}], [*said, *said], "asked 2 times, and 1 times were expected"),
        nobody=([], once, [], "asked 1 times, and 0 times were expected"))
    for name, (r, calls, lines, why) in wrong.items():
        with pytest.raises(B.EvidenceError, match=why):
            N.verdicts(r, calls, lines)
    moved = [said[0], dict(said[1], support=said[2]["support"]), *said[2:]]
    with pytest.raises(B.EvidenceError, match="about other numbers"):
        N.verdicts(rules, once, moved)


def test_searches_that_run_at_the_same_time_note_nothing_of_each_other(desk, monkeypatch):
    """The recorders replace methods for the whole process. On a computer with many processors the tests once ran four searches in four threads of one process,
    and each recorder noted the rules of the others."""
    s = desk.study(1)
    tasks = [desk._task(s, q.key) for q in s.searches]
    alone = {t.name: W.answer([t])[0][0] for t in tasks}
    monkeypatch.setattr(W, "START", Here)
    many = W.do(tasks, memory={}, at_once=len(tasks))
    with ThreadPoolExecutor(len(tasks)) as pool:
        threads = dict(zip(alone, pool.map(lambda t: N.run(t.step, t.X, t.y, t.config, t.search, t.scales, t.solve), tasks)))
    assert len(tasks) == 7
    for name, g in alone.items():
        for other in (many[name].result, threads[name]):
            pd.testing.assert_frame_equal(other.candidates, g.candidates)
            assert [d["considered"] for d in other.depths] == [d["considered"] for d in g.depths] and other.adds_up().holds.all()


# =========================================================================== the searches themselves
def test_a_solved_search_gives_the_sealed_rules_again(desk):
    s = desk.study(3)
    q = next(q for q in s.searches if q.key == "pass2")
    t = desk._task(s, "pass2")._replace(solve=True)
    done = W.do([t], shelf=desk.shelf, memory={})[t.name]
    assert sorted(N.parsed(r) for r in done.result.chosen["rules"]) == sorted(r.conditions for r in s.rules if r.step == "pass2")
    assert done.result.chosen["report"]["union_rows"] == q.rows and not done.reused
    again = W.do([t], shelf=desk.shelf, memory={})[t.name]
    assert again.reused and again.result.chosen == done.result.chosen


def test_the_same_search_is_the_same_in_another_process(desk):
    s = desk.study(4)
    t = desk._task(s, "pass2")
    here, there = W.answer([t])[0][0], desk.generated(s, "pass2")
    pd.testing.assert_frame_equal(here.candidates, there.candidates)
    assert [{k: v for k, v in d.items() if k != "rules"} for d in here.depths] == [{k: v for k, v in d.items() if k != "rules"} for d in there.depths]
