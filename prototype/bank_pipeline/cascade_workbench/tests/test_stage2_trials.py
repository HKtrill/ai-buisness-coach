"""Another setting for the router (``stage2.trials``, ``stage2.interplay``): what hangs on what is held against the code of the router, nothing starts without
a confirmation, a failed run leaves no outcome behind, and a change of the rows is told from a change of the setting. On the small accepted GLASS run and the
small arbiter of ``workshop``, with PR 47's own solver. Synthetic: no value is a result."""
from __future__ import annotations

import dataclasses
import json
import threading
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cascade_workbench import failures, replay, rulebook as B, schema
from cascade_workbench.configuration import WorkbenchConfig
from cascade_workbench.experiments import Experiments
from cascade_workbench.presentation.exhibit import cell
from cascade_workbench.stage2 import exhibits as X, frontier as F, generation as N, interplay as I, populations as P, trials as T, work as W
from cascade_workbench.stage2.desk import Desk

from . import accepted, workshop

ACTIVE = WorkbenchConfig.reference("glass")
CAREFUL = ACTIVE.override(stage2=dict(max_union_leakage_rate_pass1=.08))
LOOSER = ACTIVE.override(stage2=dict(min_union_precision_pass2=.27))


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
def prepared(run):
    """A desk with the candidates of every fold."""
    desk = Desk(run)
    desk.prepare(inner=True)
    return desk


@pytest.fixture
def desk(prepared, tmp_path):
    """The same candidates and studies with a shelf of its own."""
    out = Desk(prepared.run)
    out._studies, out._sets, out.memory, out.shelf = prepared._studies, prepared._sets, dict(prepared.memory), W.Shelf(tmp_path)
    return out


class Here:
    """What ``work`` takes for a process: the same work in this one. ``fails`` says from which search on it ends without an answer. ``work`` asks several
    processes at the same time, from threads. This is a single process, so they take turns: a recorder or a meter of one would else note what another does."""
    returncode = 0
    started = 0
    turn = threading.Lock()

    def __init__(self, fails=None):
        type(self).started += 1
        self.fail = fails is not None and type(self).started >= fails

    def communicate(self, given):
        if self.fail:
            self.returncode = 1
            return b"", b"Traceback\nValueError: customer 4711\n"
        with self.turn:
            return W.respond(given), None


@pytest.fixture
def here(monkeypatch):
    Here.started = 0
    monkeypatch.setattr(W, "START", Here)
    return Here


# =========================================================================== what hangs on what
def _made(step, s, router):
    """What a pass gives on fixed rows: its candidates, and its best sets."""
    rows, y = s.of(step)
    g = N.run(step, rows, y, router, "pr47", s.scales() if step == "pass2" else (1., 1.))
    best = F.Sets(g, rows, y).best(F.requirement(router, step))
    c = g.candidates
    return [c.rule.tolist(), c.eligible.tolist(), c.universe.tolist()], best and (best["rows"], sorted(best["rules"]))


OTHER = dict(max_complexity=3,
             enable_novelty_constraints=False,
             diversity_weight=0.,
             min_support_pass1=300,
             min_support_pass2=200,
             max_precision_not_subscribe=.985,
             max_precision_subscribe=.4,
             max_leakage_rate_depth2=.03,
             max_leakage_fraction_depth2=.03,
             min_recall_subscribe=.3,
             max_recall_subscribe=.5,
             max_subscriber_leakage_rate=.02,
             max_subscriber_leakage_absolute=2,
             min_precision_not_subscribe=.985,
             min_precision_subscribe=.33,
             min_union_npv_pass1=.99,
             max_union_leakage_rate_pass1=.05,
             min_union_support_pass1=900,
             min_pass1_rules=1,
             max_pass1_rules=1,
             min_novelty_ratio_pass1=.95,
             min_union_precision_pass2=.36,
             min_union_support_pass2=300,
             min_pass2_rules=3,
             max_pass2_rules=1,
             min_novelty_ratio_pass2=.9)


def test_every_setting_that_moves_a_part_is_listed_for_it(prepared):
    """Each setting of the router is changed by itself, and both passes are made on the same rows as before. A part that comes out in another way has to be
    marked. The opposite is allowed: a marked part may come out the same."""
    s = prepared.study(0)
    base = {p: _made(p, s, s.config) for p in B.PASSES}
    settings = [x.name for x in schema.settings("glass") if x.section == "stage2" and x.editable and not x.name.startswith("ranker_")]
    assert set(OTHER) == set(settings)
    moved = set()
    for name, value in OTHER.items():
        if name == "min_pass2_rules":
            router = dataclasses.replace(s.config, min_pass2_rules=3, max_pass2_rules=max(3, s.config.max_pass2_rules))
        elif name in ("max_pass1_rules", "max_pass2_rules"):
            router = dataclasses.replace(s.config, **{name: value, name.replace("max", "min"): 1})
        else:
            router = dataclasses.replace(s.config, **{name: value})
        f = T.needs(s.config, router).set_index("part").state
        for p, a, b in (("pass1", "candidates1", "set1"), ("pass2", "candidates2", "set2")):
            made, best = _made(p, s, router)
            if made != base[p][0]:
                assert f[a] == "again", (name, a)
                moved.add(name)
            if best != base[p][1]:
                assert f[b] == "again", (name, b)
                moved.add(name)
        if f["set1"] == "again" or f["candidates1"] == "again":
            assert f["rows"] == "again" and f["candidates2"] == "again" and f["set2"] == "again"
    assert len(moved) >= 14, sorted(set(OTHER) - moved)              # so few rows leave nothing for the others to do. The next test looks at all of them


class Read:
    """A configuration that notes what is read of it."""

    def __init__(self, config):
        self._config, self.names = config, set()

    def __getattr__(self, name):
        self.names.add(name)
        return getattr(self._config, name)


def test_no_part_of_the_router_reads_a_setting_that_is_not_listed_for_it(prepared):
    """The three makers of PR 47's router say themselves which settings they read. ``trials.PARTS`` has to know every one of them, for both passes where the
    maker serves both."""
    s = prepared.study(0)
    router = N._router(s.config, "pr47", len(s.X.columns))
    genuine, read = router.config, {}
    for name in ("_new_generator", "_new_evaluator", "_new_selector"):
        router.config = Read(genuine)
        getattr(router, name)()
        read[name] = router.config.names & {f.name for f in dataclasses.fields(genuine)}
    listed = {p: set(reads) for p, (_, reads) in T.PARTS.items()}
    both = listed["candidates1"] | listed["candidates2"]
    assert read["_new_evaluator"] <= listed["candidates1"] & listed["candidates2"]
    assert read["_new_generator"] - set(T.UNREAD) <= both
    assert read["_new_selector"] - set(T.UNREAD) <= both | listed["set1"] | listed["set2"]
    one = {n for n in read["_new_generator"] if not any(word in n for word in ("pass1", "pass2", "subscribe", "leakage"))}
    assert one <= listed["candidates1"] & listed["candidates2"]      # what names no pass reaches both


def test_a_change_of_pass_1_reaches_everything_and_one_of_pass_2_does_not(prepared):
    s = prepared.study(0)
    state = lambda c: T.needs(s.config, prepared.router_of(c, s)).set_index("part").state.tolist()
    assert state(CAREFUL) == ["kept", "again", "again", "again", "again"]
    assert state(LOOSER) == ["kept", "kept", "kept", "kept", "again"]
    assert state(ACTIVE.override(stage2=dict(min_precision_subscribe=.3))) == ["kept", "kept", "kept", "again", "again"]
    assert state(ACTIVE.override(stage2=dict(min_support_pass2=60))) == ["again"] * 5       # the evaluator takes the smaller of both supports for both passes
    assert state(ACTIVE) == ["kept"] * 5


def test_a_trial_is_about_the_router_alone(prepared):
    s = prepared.study(0)
    with pytest.raises(B.EvidenceError, match="also changes policy"):
        prepared.trial(s, ACTIVE.override(policy=replay.kept_policy("glass")))
    with pytest.raises(B.EvidenceError, match="the forest that orders the bins is not fitted here"):
        prepared.trial(s, ACTIVE.override(stage2=dict(ranker_n_estimators=10)))
    with pytest.raises(B.EvidenceError, match="needs a GLASS configuration with a router"):
        prepared.trial(s, WorkbenchConfig.reference("opaque"))


# =========================================================================== review, and nothing before a confirmation
def test_a_review_says_everything_and_starts_nothing(desk, monkeypatch):
    monkeypatch.setattr(W, "START", lambda: pytest.fail("something was started"))
    t = desk.trial(desk.study(0), CAREFUL)
    r = t.review()
    for said in ("max_union_leakage_rate_pass1", "0.15", "0.08", "the rows of Pass 2", "stands on the set of Pass 1", "Objective", "the most rows", "Solver",
                 "CBC", "300 s", "at most 0.08 of all subscribers", "1,190 fitting rows of the corrected cascade", "fold 0", "No model is fitted",
                 "PR 47's recovery rules", "an interrupted run".capitalize(), "To solve: run(confirm="):
        assert said in " ".join(str(r).split()), said
    assert r.data["confirmation"] and r.data["solve"] == t.open and r.data["limit"] == 600 * len(t.open)
    with pytest.raises(T.Unconfirmed, match="Nothing was run. review"):
        t.run()
    with pytest.raises(T.Unconfirmed, match="is not the code of this trial as it is now"):
        t.run(confirm="0123456789ab")
    with pytest.raises(W.WorkFailed, match="nothing was run yet"):
        t.outcome


def test_a_code_stands_for_rows_settings_and_code(desk, monkeypatch):
    code = lambda k, c: desk.trial(desk.study(k), c).review().data["confirmation"]
    one = code(0, CAREFUL)
    assert one == code(0, CAREFUL) and len({one, code(1, CAREFUL), code(0, LOOSER)}) == 3
    now = W.code_of()
    monkeypatch.setattr(W, "code_of", lambda: dict(now, files="other"))
    assert code(0, CAREFUL) != one


def test_a_change_that_the_records_settle_needs_nothing(desk, monkeypatch):
    """A stricter limit that every recorded set already meets, and whose sets are proved, leaves the router as it is."""
    monkeypatch.setattr(W, "START", lambda: pytest.fail("something was started"))
    s = desk.study(1)
    most = max(q.subscribers / q.of_subscribers for q in s.searches if q.step == "pass1")
    t = desk.trial(s, ACTIVE.override(stage2=dict(max_union_leakage_rate_pass1=round(most + .0005, 4))))
    assert t.open == [] and "Nothing is left to solve" in str(t.review())
    o = t.run()
    assert {c.way for c in o.searches} == {T.SETTLED} and o.same_rows and [r.conditions for r in o.rules] == [r.conditions for r in s.rules]


# =========================================================================== what comes out
def test_pass_2_alone_keeps_its_rows_and_its_candidates(desk, here):
    s = desk.study(0)
    o = desk.trial(s, LOOSER).look()
    assert o.same_rows and here.started == 0                         # the candidates of the study are used again
    ways = {c.key: c.way for c in o.searches}
    assert ways.pop("pass2") == T.UP_TO_THREE and set(ways.values()) == {T.SETTLED}
    before, now = next(q for q in s.searches if q.key == "pass2"), o.search("pass2")
    assert now.rows >= before.rows and now.subscribers / now.rows >= .27
    f = o.steps()
    assert f.iloc[0].tolist()[1:] == f.iloc[1].tolist()[1:] == [s.left.sum(), s.y[s.left].sum(), before.rows, before.subscribers]
    assert "so the difference comes from the setting alone" in " ".join(X.outcome(o).text.split())


def test_another_pass_1_changes_the_rows_and_the_steps_keep_both_effects_apart(desk):
    s = desk.study(0)
    o = desk.trial(s, CAREFUL).look()
    one = o.search("pass1")
    assert not o.same_rows and one.subscribers <= .08 * s.y.sum() + 1e-9
    left = np.ones(len(s.y), bool)                                   # the rows of Pass 2 once more, by hand, from the new inner rules
    for j in range(5):
        at = s.inner == j
        m = np.zeros(len(s.y), bool)
        for r in o.search(f"inner_pass1[{j}]").rules:
            m |= np.all([s.frames[j][c].to_numpy() == v for c, v in r.conditions], axis=0)
        left[at] = ~m[at]
    assert np.array_equal(left, o.left)
    f = o.steps().set_index("what")
    old = [r for r in s.rules if r.step == "pass2"]
    hit = np.any([np.all([s.X[c].to_numpy() == v for c, v in r.conditions], axis=0) for r in old], axis=0)
    assert f.loc["old rules, new rows"].tolist() == [left.sum(), s.y[left].sum(), (hit & left).sum(), s.y[hit & left].sum()]
    routes = o.routes()
    assert routes.rows.sum() == len(s.y) and routes.subscribers.sum() == s.y.sum()
    assert "differs for two reasons" in X.outcome(o).text


@pytest.mark.parametrize("fold, config", [(0, CAREFUL), (0, LOOSER), (3, ACTIVE.override(stage2=dict(min_precision_subscribe=.3)))])
def test_the_solver_finds_the_same_sizes_as_the_sets_of_up_to_three_rules(desk, fold, config, here):
    """Here all sets have at most three rules, so the count of all of them and PR 47's solver have to agree."""
    s = desk.study(fold)
    t = desk.trial(s, config)
    a = t.look()
    b = t.run(confirm=t.review().data["confirmation"], say=lambda text: None)
    for q in a.searches:
        r = b.search(q.key)
        if q.way == T.UP_TO_THREE and len(r.rules) <= 3 and r.search.phase1 == B.PROVEN:
            assert (q.rows, q.subscribers) == (r.rows, r.subscribers)
            assert r.search.phase1 == B.PROVEN and "proved" in r.said
    assert any(c.way == T.SOLVER for c in b.searches)


def test_an_arbiter_of_pr48_can_only_change_its_pass_2(desk, world):
    kept = world[1]
    kept.open(kept.find())
    s = kept.study("R-1", 1)
    base = desk.baseline(s)
    with pytest.raises(T.NotPossible, match="does not hold them. Only a fit of that arbiter could say it"):
        desk.trial(s, base.override(stage2=dict(max_union_leakage_rate_pass1=.02))).look()
    o = desk.trial(s, base.override(stage2=dict(min_union_precision_pass2=.4))).look()
    assert o.same_rows and o.study.system == P.ARBITER
    with pytest.raises(P.OtherRows, match="corrected cascade"):
        X.compare(o, desk.trial(desk.study(1), LOOSER).look())


def test_a_comparison_says_what_cannot_be_compared_and_names_no_winner(desk):
    s = desk.study(0)
    a, b = desk.trial(s, CAREFUL).look(), desk.trial(s, LOOSER).look()
    text = " ".join(X.compare(a, b).text.split())
    assert "Pass 2 has different rows in the two trials" in text and "No winner is named" in text
    same = " ".join(X.compare(b, desk.trial(s, ACTIVE.override(stage2=dict(min_union_precision_pass2=.33))).look()).text.split())
    assert "Pass 2 has the same rows in both" in same


# =========================================================================== failures, and what is used again
def test_a_failed_run_has_no_outcome_and_an_earlier_one_does_not_take_its_place(desk, monkeypatch):
    t = desk.trial(desk.study(0), CAREFUL)
    first = t.look()
    assert t.outcome is first and t.failed is None
    Here.started = 0
    monkeypatch.setattr(W, "START", lambda: Here(fails=3))
    with pytest.raises(W.WorkFailed, match="(?s)ended without a result .*Nothing earlier takes its place.*ValueError: customer 4711") as e:
        t.run(confirm=t.review().data["confirmation"], say=lambda text: None)
    told = failures.safe("WorkFailed", e.value.facts)
    assert (told["step"], told["fold"]) == ("stage2", 0) and "4711" not in json.dumps(told) + failures.words(told), "the message is for this computer"
    assert t.failed["error"] == "WorkFailed"
    with pytest.raises(W.WorkFailed, match="its last run ended with WorkFailed. Nothing earlier stands in for it"):
        t.outcome
    assert len(list(desk.shelf.at.glob("*.json"))) == 2              # what was finished is kept
    Here.started = 0
    monkeypatch.setattr(W, "START", Here)
    heard = []
    o = t.run(confirm=t.review().data["confirmation"], say=heard.append)
    assert t.outcome is o and sum("done in" in h for h in heard) == len(t.open) - 2             # the two that were finished are not solved again


def test_an_error_inside_a_helper_process_is_named_by_its_kind(desk, here):
    s = desk.study(2)
    bad = desk._task(s, "pass1")._replace(y=np.array(["customer 4711"] * len(s.y)))
    with pytest.raises(W.WorkFailed, match="ended with ValueError.*customer 4711") as e:
        W._parallel([bad], 1)
    told = failures.safe("WorkFailed", e.value.facts)
    assert told["cause"] == "ValueError" and told["fold"] == 2 and "4711" not in failures.words(told)
    assert f"The error in the helper process: {told['cause']}" in failures.words(told)
    assert failures.safe("WorkFailed", dict(cause="Customer4711Error"))["cause"] == failures.UNKNOWN


def test_a_finished_search_is_used_again_in_a_new_session_and_a_damaged_one_is_not(desk, prepared, here):
    s, say = desk.study(0), lambda text: None
    t = desk.trial(s, LOOSER)
    code = t.review().data["confirmation"]
    one = t.run(confirm=code, say=say)
    fresh = Desk(prepared.run)
    fresh._studies, fresh.shelf = prepared._studies, desk.shelf
    heard = []
    two = fresh.trial(s, LOOSER).run(confirm=code, say=heard.append)
    assert [c.rules for c in one.searches] == [c.rules for c in two.searches] and any("finished before" in h for h in heard)
    path = next(desk.shelf.at.glob("*.json"))
    body = json.loads(path.read_text(encoding="utf-8"))
    body["chosen"]["report"]["union_rows"] += 1
    path.write_text(json.dumps(body), encoding="utf-8")
    last = Desk(prepared.run)
    last._studies, last.shelf = prepared._studies, W.Shelf(desk.shelf.at.parent)
    heard = []
    three = last.trial(s, LOOSER).run(confirm=code, say=heard.append)
    assert last.shelf.damaged == [path.name] and not any("finished before" in h for h in heard)
    assert [c.rules for c in three.searches] == [c.rules for c in one.searches]


def test_a_search_is_another_one_as_soon_as_anything_it_reads_differs(prepared):
    s = prepared.study(0)
    t = prepared._task(s, "pass2")._replace(solve=True)
    code = W.code_of()
    base, y = t.contract(code), np.array(t.y)
    y[0] = 1 - y[0]
    others = [
        t._replace(y=y),
        t._replace(X=t.X.iloc[1:], y=t.y[1:]),
        t._replace(scales=(1., 1.)),
        t._replace(search="r1"),
        t._replace(solve=False),
        t._replace(config=dataclasses.replace(t.config, min_union_precision_pass2=.31)),
        t._replace(config=dataclasses.replace(t.config, min_precision_subscribe=.21))
    ]
    assert len({base, *(o.contract(code) for o in others)}) == len(others) + 1
    assert t.contract(dict(code, solver="other")) != base != t.contract(dict(code, packages="other"))
    assert t._replace(name="another name").contract(code) == base
    plain = t._replace(solve=False)                                  # no solver, so its version and the requirements for a set do not matter
    assert plain.contract(dict(code, solver="other")) == plain.contract(code) == plain._replace(config=dataclasses.replace(
        t.config, min_union_precision_pass2=.31)).contract(code)


def test_no_set_in_time_is_not_a_proof_that_none_exists(prepared):
    s = prepared.study(0)
    g, (rows, y) = prepared.generated(s, "pass2"), s.of("pass2")
    task = W.Task("x", "pass2", rows, y, s.config)
    asked = F.requirement(s.config, "pass2")
    told = lambda proven, phase: T._found("pass2", g._replace(chosen=dict(proven=proven, rules=[], report=dict(source="infeasible", phase1=dict(state=phase)))
                                                              ), task, asked, {})
    a, b = told(True, "proven_infeasible"), told(False, "no_solution")
    assert (a.way, a.ended, b.way, b.ended) == (T.SOLVER, T.IMPOSSIBLE, T.SOLVER, T.SILENT) and not a.there and not b.there
    assert a.said == "the solver proved that no allowed set exists" and b.said == "the solver found no allowed set in time"


# =========================================================================== both passes, one setting at a time
SOME = dict(max_union_leakage_rate_pass1=(.05, .10, .15), min_union_npv_pass1=(.95, .985), min_union_precision_pass2=(.27, .30, .33))


def test_the_analysis_of_both_passes_needs_a_code_and_then_adds_up(desk, monkeypatch):
    studies = [desk.study(0), desk.study(3)]
    r = I.review(desk, studies, SOME)
    assert "Nothing was run" in str(r) and "Nothing is combined, ranked or adopted" in str(r) and r.data["lists"] == 0
    with pytest.raises(T.Unconfirmed, match="Nothing was run"):
        I.table(desk, studies, SOME)
    with pytest.raises(T.Unconfirmed, match="is not the code"):
        I.table(desk, studies, SOME, confirm=I.review(desk, studies).data["confirmation"])
    from pulp import LpProblem
    monkeypatch.setattr(LpProblem, "solve", lambda *a, **k: pytest.fail("the solver was started"))
    f = I.table(desk, studies, SOME, confirm=r.data["confirmation"])
    assert len(f) == 2 * (3 + 2 + 3 + 1) and f.setting.nunique() == 4
    s, at = studies[0], f[(f.fold == 0)].set_index(["setting", "value"])
    for name, value in (("max_union_leakage_rate_pass1", .15), ("min_union_npv_pass1", .95), ("min_union_precision_pass2", .30)):
        same = at.loc[(name, value)]
        assert same.reference and same.added == same.removed == same.net_others == same.more == 0 and same.way1 == same.way2 == T.SETTLED
    tight = at.loc[("max_union_leakage_rate_pass1", .05)]
    o = desk.explore(s, ACTIVE.override(stage2=dict(max_union_leakage_rate_pass1=.05)))
    assert tight.left == o.left.sum() and tight.left_subscribers == s.y[o.left].sum() and tight.rows == o.search("pass2").rows
    assert tight.net_subscribers == s.y[o.left].sum() - s.y[s.left].sum() and tight.net_others == (o.left.sum() - s.left.sum()) - tight.net_subscribers
    end = f[(f.fold == 0) & (f.setting == I.WITHOUT)].iloc[0]
    assert end.left == len(s.y) and end.lost == 0 and end.added_subscribers == end.net_subscribers == s.y[~s.left].sum()
    assert end.ended1 == T.LEFT_OUT and not end.router and end.removed == 0
    k = I.summed(f)
    assert k.folds.tolist() == [2] * 9 and k[k.reference == "*"].added.tolist() == [0.] * 3
    e = I.exhibit(studies, f)
    assert "Nothing" not in e.title and len(e.tables["lines"].frame()) == len(f) and e.png()[:4] == b"\x89PNG"
    text = " ".join(I.text(f).split())
    assert "Nothing here is a proposal and no bound for the solver" in text and "No outer label was read" in text


def test_what_is_known_without_a_search_is_what_the_analysis_finds(desk):
    studies = [desk.study(1)]
    f, r = I.known(desk, studies, SOME), I.review(desk, studies, SOME)
    t = I.table(desk, studies, SOME, confirm=r.data["confirmation"]).set_index(["setting", "value"])
    for q in f.itertuples():
        line = t.loc[(q.setting, q.value)]
        if q.rows_stay:
            assert line.added == line.removed == 0
        if q.rows_stay and q.pass2 == F.SAME:
            assert line.way2 == T.SETTLED and line.more == 0
    held = I.sound(desk, studies)
    assert held[0] == held[1] > 0


def _fold(fold, was, now, y, setting="max_union_leakage_rate_pass1", value=.05, reference=False, **more):
    """One line of ``interplay.table`` from two selections of rows, by the code that makes the real ones. ``now`` None: Pass 1 gave no set."""
    y = np.array(y)
    s = SimpleNamespace(left=np.array(was, bool), y=y)
    line = dict(fold=fold, setting=setting, value=value, reference=reference, subscribers=int(y.sum()), all_rows=len(y), router=now is not None, final_lost=0,
                **I._rows(s, None if now is None else np.array(now, bool)), way1=T.UP_TO_THREE, ended1=T.THREE, inner=5, inner_failed=int(now is None),
                ended_inner="", way2=T.UP_TO_THREE, ended2=T.SKIPPED if now is None else T.THREE, **dict.fromkeys(I.FOUND, np.nan), held1="", held2="")
    if now is not None:
        line.update(rows=1, found=1, more=0, added_found=0, covered=1, uncertain=0, uncertain_subscribers=0)
    return dict(line, **more)


def test_the_examples_are_the_ones_of_the_brief_and_none_is_marked_as_better():
    assert dict(I.SETTINGS) == dict(max_union_leakage_rate_pass1=(.05, .075, .10, .125, .15), min_union_npv_pass1=(.95, .9525, .955, .957),
                                    min_union_precision_pass2=(.25, .275, .30, .325, .33))
    f = pd.DataFrame([_fold(0, [1, 0], [1, 0], [1, 0], setting="min_union_precision_pass2", value=.3, reference=True)])
    assert "best" not in I.text(f) and "winner" not in I.text(f)


# =========================================================================== added, removed and net: no selection has to contain the other
#: name: (rows of Pass 2 before, now, labels), and (added, their subscribers, removed, their subscribers), and the share among the added rows
MOVES = dict(
    nested=(([1, 1, 0, 0, 0], [1, 1, 1, 1, 0], [1, 0, 1, 0, 0]), (2, 1, 0, 0), .5),
    not_nested=(([1, 1, 1, 0, 0, 0], [1, 0, 0, 1, 1, 1], [0, 1, 0, 1, 0, 0]), (3, 1, 2, 1), 1 / 3),
    swapped=(([1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 1]), (2, 2, 2, 1), 1.),
    nothing_moved=(([1, 0, 1], [1, 0, 1], [1, 1, 0]), (0, 0, 0, 0), None),
    only_removed=(([1, 1, 1], [1, 0, 0], [0, 1, 0]), (0, 0, 2, 1), None),
    more_removed_than_added=(([1, 1, 1, 0], [1, 0, 0, 1], [0, 1, 0, 0]), (1, 0, 2, 1), 0.),
    reviewed=(([1, 0, 0, 1], [0, 1, 1, 1], [0, 1, 1, 0]), (2, 2, 1, 0), 1.))


@pytest.mark.parametrize("name", MOVES)
def test_rows_are_counted_where_they_went_and_not_by_the_difference_of_totals(name):
    (was, now, y), (added, subs, removed, gone), share = MOVES[name]
    m = P.moved(np.array(was, bool), np.array(now, bool), np.array(y))
    assert (m["added"], m["added_subscribers"], m["removed"], m["removed_subscribers"]) == (added, subs, removed, gone)
    assert m["stay"] + m["added"] == sum(now) and m["stay"] + m["removed"] == sum(was)
    assert m["net_rows"] == sum(now) - sum(was) and m["net_subscribers"] == subs - gone and m["net_others"] == m["net_rows"] - m["net_subscribers"]
    k = I.summed(pd.DataFrame([_fold(0, was, now, y)])).iloc[0]
    assert (k.added, k.added_subscribers, k.removed, k.net_subscribers) == (added, subs, removed, subs - gone)
    if share is None:
        assert np.isnan([k.added_share, k.added_least, k.added_most]).all(), "without an added row there is no share, and 0 would be one"
    else:
        assert k.added_share == k.added_least == k.added_most == pytest.approx(share)


def test_the_example_of_the_review_gives_a_whole_share_and_not_twice_as_much():
    """Net +2 subscribers and -1 other row. Their quotient is 200%, and both added rows are subscribers: 100%."""
    f = pd.DataFrame([_fold(0, *MOVES["reviewed"][0])])
    k = I.summed(f).iloc[0]
    assert (k.net_subscribers, k.net_others) == (2, -1) and k.net_subscribers / (k.net_subscribers + k.net_others) == 2 and k.added_share == 1
    e = I.exhibit([SimpleNamespace(baseline="GLASS reference", fold=0, standing="fixture")], f)
    said = [" ".join(v.split()) for v in (e.text, I.text(f))]
    assert all("100.0%" in v and "200" not in v for v in said)
    line = e.frame("lines").iloc[0]
    assert (line.added, line.removed, line.net_subscribers, line.net_others, line.added_share) == (2, 1, 2, -1, 1)


def test_a_share_over_the_folds_counts_the_added_rows_and_stays_between_0_and_1():
    """A fold that swaps rows, one that adds, one that removes and one that does nothing."""
    f = pd.DataFrame([_fold(k, *MOVES[n][0]) for k, n in enumerate(("swapped", "nested", "only_removed", "nothing_moved"))])
    k = I.summed(f).iloc[0]
    assert (k.added, k.added_subscribers, k.removed, k.removed_subscribers) == (1., .75, 1., .5)
    assert k.added_share == .75 and (k.added_least, k.added_most) == (.5, 1.) and (k.net_subscribers, k.net_others) == (.25, -.25)
    draw = np.random.default_rng(5)
    for _ in range(200):
        folds = [[draw.random(12) < draw.random() for _ in range(3)] for _ in range(5)]
        k = I.summed(pd.DataFrame([_fold(i, was, now, y.astype(int)) for i, (was, now, y) in enumerate(folds)])).iloc[0]
        new = [now & ~was for was, now, _ in folds]
        rows, subs = sum(n.sum() for n in new), sum((n & y).sum() for n, (_, _, y) in zip(new, folds))
        if rows:
            assert k.added_share == subs / rows == pytest.approx(k.added_subscribers / k.added) and 0 <= k.added_share <= 1
            assert 0 <= k.added_least <= k.added_share + 1e-12 and k.added_share - 1e-12 <= k.added_most <= 1
        else:
            assert np.isnan(k.added_share)


def test_a_mean_of_counts_is_written_out_and_a_missing_one_is_a_dash():
    assert [cell(v, "mean") for v in (10706., 248.84, -1.6, -.04, 0., np.nan)] == ["10,706.0", "248.8", "-1.6", "0.0", "0.0", "-"]
    f = pd.DataFrame([_fold(0, *MOVES["nested"][0])]).assign(added=12345, net_others=12344)
    text = I.exhibit([SimpleNamespace(baseline="GLASS reference", fold=0, standing="fixture")], f).text
    assert "12,345.0" in text and "12,344.0" in text and "e+04" not in text


def test_selections_that_are_not_aligned_are_refused():
    for was, now, y in (([True, False], [True], [1, 0]), ([True, False], [True, True], [1]), ([1, 0], [True, False], [1, 0])):
        with pytest.raises(B.EvidenceError, match="not aligned"):
            P.moved(np.array(was), np.array(now), np.array(y))


def test_on_real_searches_rows_go_both_ways_and_the_share_is_that_of_the_added_ones(desk):
    """The small routers take rows that they left before as soon as the limit moves a little. The quotient of the net changes is another number there."""
    settings, other = dict(max_union_leakage_rate_pass1=(.05, .125, .15)), 0
    studies = desk.studies()
    f = I.table(desk, studies, settings, confirm=I.review(desk, studies, settings).data["confirmation"])
    for r in f[f.setting != I.WITHOUT].itertuples():
        s = desk.study(r.fold)
        o = desk.explore(s, ACTIVE.override(stage2=dict(max_union_leakage_rate_pass1=r.value)))
        new, gone = o.left & ~s.left, s.left & ~o.left
        assert (r.added, r.added_subscribers, r.removed, r.removed_subscribers) == (new.sum(), s.y[new].sum(), gone.sum(), s.y[gone].sum())
        hit = np.zeros(len(s.y), bool)
        for rule in o.search("pass2").rules:
            hit |= np.all([s.X[c].to_numpy() == v for c, v in rule.conditions], axis=0)
        assert r.added_found == s.y[new & hit].sum() <= r.added_subscribers, "within reach is not found"
        net = r.net_subscribers / r.net_rows if r.net_rows else np.nan
        other += bool(new.any() and gone.any() and net != s.y[new].mean())
        m = X.outcome(o).frame("moved").set_index("what")
        assert m.loc["added", ["rows", "subscribers"]].tolist() == [r.added, r.added_subscribers] and m.loc["removed", "rows"] == r.removed
    assert other >= 3, "these rows have to show the difference"
    end = f[f.setting == I.WITHOUT]
    assert (end.removed == 0).all() and (end.added == [(~s.left).sum() for s in studies]).all()       # all rows hold every other selection


# =========================================================================== a search without a set is no search with an empty set
TIGHT = ACTIVE.override(stage2=dict(max_union_leakage_rate_pass1=.02))      # one inner search of fold 0 finds no set of up to three rules, the final one does
NEVER = ACTIVE.override(stage2=dict(max_union_leakage_rate_pass1=.001))     # no search of fold 0 finds one


def _says_that_there_is_no_router(o):
    """What every way out of an outcome has to say, and that none of them gives a number behind a search without a set."""
    assert o.left is None and not o.whole and not o.same_rows and o.search("pass2").ended == T.SKIPPED and o.search("pass2").rules == ()
    for ask in (o.steps, o.routes, o.moved):
        with pytest.raises(T.NotPossible, match="this configuration gives no router on these rows"):
            ask()
    e = X.outcome(o)
    assert set(e.tables) == {"searches", "rules"} and "gives no router on these rows" in " ".join(e.text.split())
    f = e.frame("searches").set_index("search")
    assert f.loc["Pass 2", ["rows", "subscribers", "right", "rules"]].isna().all()
    for c in o.failed:
        assert f.loc[c.name, "ended"] == c.ended and np.isnan(f.loc[c.name, "rows"]) and c.name in o.why
    return " ".join(e.text.split())


def test_an_inner_search_without_a_set_leaves_no_rows_for_pass_2(desk):
    """Its fold would go to Pass 2 as a whole, and nothing of this configuration has chosen that. PR 37's fit stops there."""
    s = desk.study(0)
    o = desk.trial(s, TIGHT).look()
    assert o.search("pass1").there and [c.key for c in o.failed] == ["inner_pass1[2]"] and o.failed[0].ended == T.NOT_FOUND
    text = _says_that_there_is_no_router(o)
    assert "Nothing is proved: another search may still find a set" in text and "recovery rule R2 would let all rows go on" in text
    other = desk.trial(s, LOOSER).look()
    both = X.compare(o, other)
    line = both.frame("trials").iloc[0]
    assert line.router == "no" and line[["leaves", "rate", "takes", "share", "finds", "uncertain"]].isna().all()
    assert "So the two cannot be compared" in " ".join(both.text.split())


def test_a_final_search_without_a_set_leaves_none_either(desk):
    o = desk.trial(desk.study(0), NEVER).look()
    assert len(o.failed) == 6 and not o.search("pass1").there and o.rules == ()
    _says_that_there_is_no_router(o)


def test_the_solver_proves_that_a_search_has_no_set_and_the_trial_ends_there(desk):
    """PR 47's solver itself, with its own proof. And no recovery rule is used, although R2 asks for exactly such a proof."""
    t = desk.trial(desk.study(0), NEVER)
    heard = []
    o = t.run(confirm=t.review().data["confirmation"], say=heard.append)
    assert {c.ended for c in o.failed} == {T.IMPOSSIBLE} and {c.way for c in o.failed} == {T.SOLVER} and len(o.failed) == 6
    assert "PR 37's fit would stop there" in _says_that_there_is_no_router(o) and not any("Pass 2" in h for h in heard)


@pytest.mark.parametrize("key, name", [("pass1", "Pass 1"), ("inner_pass1[2]", "Pass 1 without inner fold 2")])
def test_a_solver_that_runs_out_of_time_without_a_set_proves_nothing_and_gives_nothing(desk, monkeypatch, key, name):
    s, do = desk.study(0), W.do

    def late(tasks, **more):
        out = do(tasks, **more)
        for n, d in out.items():
            if n == f"{s.name}: {name}":
                g = d.result._replace(chosen=dict(proven=False, rules=[], report=dict(source="infeasible", phase1=dict(state=B.NOTHING))))
                out[n] = d._replace(result=g)
        return out
    monkeypatch.setattr(W, "do", late)
    o = desk.trial(s, CAREFUL)
    o = o.run(confirm=o.review().data["confirmation"], say=lambda text: None)
    assert [(c.key, c.ended) for c in o.failed] == [(key, T.SILENT)] and o.search(key).way == T.SOLVER
    assert "Nothing is proved" in _says_that_there_is_no_router(o)


def test_every_ending_has_its_name_and_only_a_set_lets_a_router_go_on(desk):
    q = next(q for q in desk.study(1).searches if q.key == "pass2" and q.proven)
    none = dict(found="infeasible", rows=0., subscribers=0., rules=0)
    ends = {
        T.PROVED: q,
        T.STOPPED: q._replace(phase1=B.STOPPED),
        T.GREEDY: q._replace(phase1=B.NOTHING, found="greedy_fallback"),
        T.RECOVERED: q._replace(phase1=B.IMPOSSIBLE, status=T.R2, **none),
        T.IMPOSSIBLE: q._replace(phase1=B.IMPOSSIBLE, status="infeasible", **none),
        T.SILENT: q._replace(phase1=B.NOTHING, **none)
    }
    assert {e: T.ended(s) for e, s in ends.items()} == {e: e for e in ends}
    assert T.ended(q._replace(phase2=B.STOPPED)) == T.STOPPED, "a choice among equal sets without a proof is no proved set"
    assert T.ended(ends[T.SILENT]._replace(status=T.R2)) == T.SILENT, "R2 asks for a proof"
    assert set(T.GIVES) == {T.PROVED, T.STOPPED, T.GREEDY, T.THREE, T.RECOVERED}
    assert set(ends) | {T.THREE, T.NOT_FOUND, T.SKIPPED, T.LEFT_OUT} == set(T.ENDINGS)


def test_a_full_count_of_a_short_list_is_a_proof_and_of_a_long_one_is_not(prepared):
    s = prepared.study(0)
    z, r = prepared.sets(s, "pass2"), F.requirement(s.config, "pass2")
    never = r._replace(right=Fraction(1))
    assert z.best(never) is None and len(z.rules) > 3 and not z.whole(never) and z.whole(never._replace(rules=(1, 3)))
    task = prepared._task(s, "pass2")
    found = lambda asked: T._found("pass2", prepared.generated(s, "pass2"), task, asked, {}, lambda key: z)
    assert found(never).ended == T.NOT_FOUND and found(never._replace(rules=(1, 3))).ended == T.IMPOSSIBLE and found(r).ended == T.THREE


@pytest.fixture
def recovered(desk):
    """The first fold with a record that PR 47 completed by its rule R2: Pass 1 without inner fold 1 has no rule, and all rows of that fold are left."""
    s = desk.study(0)
    none = dict(status=T.R2, found="infeasible", rules=0, rows=0., subscribers=0., reached=0., bound=0., phase1=B.IMPOSSIBLE, phase2=B.IMPOSSIBLE)
    searches = tuple(q._replace(**none) if q.key == "inner_pass1[1]" else q for q in s.searches)
    out = dataclasses.replace(s, inner_rules=tuple(() if j == 1 else r for j, r in enumerate(s.inner_rules)), left=s.left | (s.inner == 1))
    out.__dict__["searches"] = searches
    return out


def test_a_registered_recovery_stands_in_the_record_and_for_no_other_requirement(desk, recovered, monkeypatch):
    s = recovered
    o = desk.explore(s, ACTIVE.override(stage2=dict(min_union_precision_pass2=.2)))
    c = o.search("inner_pass1[1]")
    assert (c.ended, c.rules, c.way) == (T.RECOVERED, (), T.SETTLED) and c.there and np.array_equal(o.left, s.left) and o.left[s.inner == 1].all()
    assert "by recovery R2 of PR 47" in " ".join(X.outcome(o).text.split())
    known = I.known(desk, [s], dict(max_union_leakage_rate_pass1=(.10, .15))).set_index("value")
    assert known.rows_stay.tolist() == [False, True], "R2 was registered for the recorded requirement alone"
    monkeypatch.setattr(W, "START", lambda: pytest.fail("something was started"))
    t = desk.trial(s, ACTIVE.override(stage2=dict(min_union_npv_pass1=.951)))
    r = t.review()
    states = {q["search"]: q["state"] for q in r.data["searches"]}
    assert states["Pass 1 without inner fold 1"] == F.NOTHING and states["Pass 2"] == T.SKIPPED and "pass2" not in t.open
    if not t.open:
        assert "So this configuration gives no router" in " ".join(str(r).split())


def test_the_proof_behind_a_recovery_stops_a_stricter_trial(desk, recovered):
    o = desk.explore(recovered, ACTIVE.override(stage2=dict(max_union_leakage_rate_pass1=.10)))
    assert [(c.key, c.ended) for c in o.failed] == [("inner_pass1[1]", T.IMPOSSIBLE)]
    _says_that_there_is_no_router(o)


def test_the_count_of_both_passes_says_where_there_is_no_router_and_gives_no_mean_there(desk):
    studies = [desk.study(0), desk.study(2)]                         # at 2% an inner search of fold 0 has no set, and all of fold 2 have one
    settings = dict(max_union_leakage_rate_pass1=(.02, .10, .15), min_union_precision_pass2=(.3, .9))
    f = I.table(desk, studies, settings, confirm=I.review(desk, studies, settings).data["confirmation"])
    at = f.set_index(["fold", "setting", "value"])
    bad, good = (at.loc[(k, "max_union_leakage_rate_pass1", .02)] for k in (0, 2))
    assert bad.ended1 == T.THREE and (bad.inner, bad.inner_failed) == (5, 1) and "1 " + T.NOT_FOUND in bad.ended_inner and not bad.router
    assert bad[[*I.ROWS, *I.FOUND]].isna().all() and bad.ended2 == T.SKIPPED and bad.held2 == ""
    assert good.router and good.inner_failed == 0 and good[[*I.ROWS, *I.FOUND]].notna().all()
    none = at.loc[(0, "min_union_precision_pass2", .9)]
    assert none.ended2 == T.NOT_FOUND and none.added == 0 and none[list(I.FOUND)].isna().all(), "its rows are known, and what it finds is not"
    k = I.summed(f).set_index(["setting", "value"])
    one, two = (k.loc[(I.NAMES[n], v)] for n, v in (("max_union_leakage_rate_pass1", .02), ("min_union_precision_pass2", .9)))
    assert one.failed1 == 1 and one[["lost", "added", "added_share", "removed", "net_subscribers", "left", "more", "least", "most", "found"]].isna().all()
    assert (two.failed1, two.failed2) == (0, 2) and two.added == 0 and two[["more", "found", "right", "covered", "uncertain"]].isna().all()
    assert k.loc[(I.NAMES["max_union_leakage_rate_pass1"], .10)].notna().drop("added_share").all()
    e, text = I.exhibit(studies, f), " ".join(I.text(f).split())
    assert "Here that is so for Pass 1 in 1 of the" in " ".join(e.text.split()) and "a mean over the folds is missing" in text and e.png()[:4] == b"\x89PNG"
    json.dumps(f.replace({np.nan: None}).to_dict("records"))         # and it can leave as plain numbers


def test_what_is_used_again_is_no_promise_about_a_new_fit(desk):
    text = " ".join(I.settled(desk, desk.studies()).text.split())
    timed = sum(not q.proven for s in desk.studies() for q in s.searches if q.key == "pass2")
    assert "That is no promise about a new fit. Other sets can be equally good" in text
    assert (f"The search of Pass 2 has no proof in {timed} of the 5 folds" in text) == (timed > 0)
    r = desk.trial(desk.study(1), ACTIVE.override(stage2=dict(min_union_npv_pass1=.951))).review()
    assert "A new search could return another one that is as good" in " ".join(str(r).split())
