"""PR 48's arbiter made again (``stage2.replays``), a router fitted again beside the sealed one (``stage2.agreement``), and the commands for both. No fit, no
solver and no outer label for a replay, whatever contradicts its record is found, and a difference after a refit gets the cause that the records allow. On the
small accepted GLASS run and the small arbiter of ``workshop``. Synthetic: no value is a result, and this is no reproduction of R-1."""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cascade_workbench import __main__ as cli, manifest as M, replay, rulebook as B
from cascade_workbench.configuration import WorkbenchConfig
from cascade_workbench.experiments import Experiments, Unconfirmed
from cascade_workbench.history import ExperimentError
from cascade_workbench.stage2 import agreement as Q, archive as Z, command, exhibits as X, replays as R, work as W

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
def lab(world, tmp_path_factory):
    return Experiments(tmp_path_factory.mktemp("lab") / "experiments")


@pytest.fixture(scope="module")
def run(lab):
    run = replay.Replay(lab.experiment(ACTIVE))
    run.open()
    return run


@pytest.fixture
def kept(world):
    kept = Z.Archive.tracked()
    kept.open(kept.find())
    return kept


@pytest.fixture
def nothing_runs(monkeypatch):
    """Every fit and every start of the solver fails, and the searches run in this process, so that nothing can hide. The computer seems to have eight
    processors, so ``work`` asks for four searches at the same time here as it does on the research machine."""
    from pulp import LpProblem
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    monkeypatch.setattr(LpProblem, "solve", lambda *a, **k: pytest.fail("the solver was started"))
    for kind in (RandomForestClassifier, LogisticRegression):
        monkeypatch.setattr(kind, "fit", lambda *a, **k: pytest.fail("a model was fitted"))
    monkeypatch.setattr(W, "START", Here)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)


class Blind:
    """The rows of the study without their labels."""

    def __init__(self, given):
        self._given = given

    def __getattr__(self, name):
        if name == "y":
            pytest.fail("an outer label was read")
        return getattr(self._given, name)


# =========================================================================== R-1 once more
def test_r1_is_made_again_without_a_fit_a_solver_or_an_outer_label(kept, run, nothing_runs, monkeypatch):
    rows = run.x.lab.rows()
    monkeypatch.setattr(run.x.lab, "rows", lambda: Blind(rows))
    o = R.outer(kept, "R-1", run)
    monkeypatch.undo()
    monkeypatch.setattr(W, "START", Here)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    lines = pd.concat([R.fitting(kept, "R-1"), o.lines, R.searches(kept, "R-1", {}, folds=(0, 2)), R.frontier(kept)], ignore_index=True)
    assert lines.holds.all(), lines[~lines.holds].to_string()
    k = R.summed(lines).set_index("part")
    assert k.loc["outer, row by row"].compared == len(kept.run("R-1").outer["streams"]) and k.contradict.sum() == 0
    assert set(
        k.index) == {"rows", "rules", "sets", "routes", "points", "lock", "outer", "outer, row by row", "searches", "gates", "PR 48's replay", "frontier"}
    text = X.replayed(lines, "R-1", "synthetic").text
    assert "No model was fitted, no solver ran, and no outer label was read" in " ".join(text.split())


def other(kept, change, name="R-1", part="locks"):
    """The records with one of them changed."""
    runs = dict(kept.runs)
    body = copy.deepcopy(getattr(runs[name], part))
    change(body)
    runs[name] = runs[name]._replace(**{part: body})
    out = Z.Archive(runs, kept.registered, synthetic=True, frontier=kept.frontier, replayed=kept.replayed, floors=workshop.FLOORS)
    out.open(kept.extraction.folder)
    return out


def _fold(body, k):
    return body["folds"][str(k)]


def test_a_record_that_the_rows_contradict_stops_the_study(kept):
    def rule(b):
        _fold(b, 1)["rules"]["pass2"][0]["support_rows"] += 1

    def route(b):
        b[1]["record"]["arbiter"]["decisions_sha256"] = "0" * 64

    def left(b):
        e = b[1]["record"]["evidence"]["remainder"]
        e["index"] = [*e["index"][1:], e["index"][0]]

    for change, part, said in ((rule, "locks", "its rows and subscribers"), (route, "fits", "The route of every row"), (left, "fits",
                                                                                                                        "Their ids, in their order")):
        with pytest.raises(B.EvidenceError, match=said):
            R.fitting(other(kept, change, part=part), "R-1", folds=(1, ))


CHANGES = dict(path=(lambda b: _fold(b, 1)["fitting_paths"]["filter+pass1+pass2"]["pass2"].update(rows=1), "routes"),
               point=(lambda b: _fold(b, 1)["points"]["filter+pass1"].update(npv=.5), "points"),
               count=(lambda b: _fold(b, 1)["points"]["filter+pass1"].update(fn=0), "points"),
               status=(lambda b: _fold(b, 1).update(status="locked", candidate="filter"), "lock"))


@pytest.mark.parametrize("what", CHANGES)
def test_a_changed_count_measure_or_lock_is_a_contradiction(kept, what):
    change, part = CHANGES[what]
    lines = R.fitting(other(kept, change), "R-1", folds=(1, 2))
    k = R.summed(lines).set_index("part")
    assert k.loc[part].contradict >= 1 and set(lines[~lines.holds].fold) == {1}
    assert set(k.index[k.contradict > 0]) <= {part, *(["points"] if part == "routes" else [])}             # the points follow from the routes


def test_another_digest_of_the_outer_decisions_is_found(kept, run):
    assert R.outer(kept, "R-1", run).lines.holds.all()
    streams = other(kept, lambda b: b["streams"]["action.filter"].update(sha256="0" * 64), part="outer")
    bad = R.outer(streams, "R-1", run).lines
    assert bad[~bad.holds].what.tolist() == ["action.filter"] and R.summed(bad).contradict.sum() == 1


# =========================================================================== the streams of the outer rows
@pytest.fixture(scope="module")
def sealed_r1():
    """The receipt of R-1's outer node, as the repository tracks it. It holds counts and digests, and no row."""
    return Z._tracked("R-1").outer


def test_the_tracked_record_says_itself_which_digest_and_which_order_it_has(sealed_r1):
    """The folds of the outer rows follow from the counts beside them, so this stream can be made without any data. It decides both questions on a genuine
    record: the digest is that of the store, and the rows stand fold after fold. PR 47 has registered the very same stream with a digest of another kind."""
    from corrected_cascade.store import array_digest as of_the_store
    from selective_cascade import a0
    said, folds = sealed_r1["streams"]["fold"], sealed_r1["record"]["folds"]
    fold = np.repeat(np.arange(5), [folds[str(k)]["rows"] for k in range(5)]).astype(said["dtype"])
    assert said["sha256"] == of_the_store(fold) != a0.array_digest(fold) and [len(fold)] == said["shape"]
    common = json.loads((Path(M.__file__).parent / "records" / "comparison_manifest.json").read_text(encoding="utf-8"))["populations"][
        "common_development"]                                        # the published one. This module has a made-up one in its place
    assert common["digests"]["fold"] == a0.array_digest(fold) and common["order"] == "outer blocks 0 to 4, source order inside a block"
    assert common["folds"] == [folds[str(k)]["rows"] for k in range(5)]


STREAMS = dict(small=np.arange(-3, 9, dtype=np.int8), whole=np.arange(12, dtype=np.int64), yes=np.arange(12) % 3 == 0, bits=np.arange(12, dtype=np.uint64),
               share=np.linspace(0, 1, 12))


def test_a_genuine_store_writes_the_streams_that_the_fixture_writes_and_the_replay_reads(kept, sealed_r1, tmp_path):
    """The receipt comes from PR 47's store itself, as the one of R-1 did. So the fixture and the replay cannot agree on what no store has written."""
    from corrected_cascade.store import NodeStore, array_digest
    from feature_research.research_records import content_digest
    from selective_cascade import a0
    store, contract = NodeStore(tmp_path, "c3_20270101_000000"), dict(kind="made up")
    store.start(seeds=dict(numpy=0), plan=dict(what="made up"))
    digest = content_digest(dict(contract=contract))
    body = store.complete("outer", store.begin("outer", contract, digest, worker="test"), digest, objects={}, arrays=STREAMS, record={})
    read = store.load_arrays("outer", digest)
    for n, a in STREAMS.items():
        said = body["streams"][n]
        assert (said["dtype"], said["shape"]) == (a.dtype.str, list(a.shape)) and np.array_equal(read[n], a)
        assert said["sha256"] == array_digest(a) and said["sha256"] != a0.array_digest(a)
        assert len({array_digest(b) for b in (a, a[::-1], a.reshape(3, 4), a.astype(np.float32))}) == 4, "order, shape and type are part of it"
    ours = kept.run("R-1").outer["streams"]
    assert set(ours["rows"]) == set(body["streams"]["whole"]) == set(sealed_r1["streams"]["rows"])
    assert {n: s["dtype"] for n, s in ours.items()} == {n: s["dtype"] for n, s in sealed_r1["streams"].items() if n in ours}
    assert set(sealed_r1["streams"]) - set(ours) <= {"action.locked"}


def test_the_digest_of_another_store_contradicts_every_stream_and_nothing_else(kept, run, monkeypatch):
    """What the research machine showed: all counts agreed, and none of the streams did."""
    from corrected_cascade import store
    from selective_cascade import a0
    monkeypatch.setattr(store, "array_digest", a0.array_digest)
    bad = R.outer(kept, "R-1", run).lines
    assert set(bad[~bad.holds].part) == {"outer, row by row"} and (~bad.holds).sum() == len(kept.run("R-1").outer["streams"])


def test_rows_order_type_and_shape_are_told_apart(kept, run):
    k = kept.run("R-1").outer["record"]["folds"]
    sizes = [k[str(f)]["rows"] for f in range(5)]
    ids = np.concatenate([run.rows(f).index.to_numpy(np.int64) for f in range(5)])
    fold = np.repeat(np.arange(5, dtype=np.int8), sizes)

    def off(rows, folds=fold):
        lines = R.Lines()
        R._rows(lines, dict(rows=rows, fold=folds), k)
        f = lines.frame()
        return f.what[~f.holds].tolist()
    order, whole, after = "the ids in the order of PR 47's registration", "rows, each once", "the rows stand fold after fold"
    source = np.argsort(ids, kind="stable")                          # the order of the population, which the first delivery took
    assert off(ids) == [] and off(ids[source], fold[source]) == [order, after]
    assert off(np.r_[ids[1], ids[1:]]) == [whole, order] and off(ids[:-1], fold[:-1]) == [whole, order, after] and off(ids + 1) == [order]

    def form(b):
        b["streams"]["action.filter"].update(dtype="<i8")

    def shape(b):
        b["streams"]["trace.path"].update(shape=[1, len(ids)])

    def less(b):
        del b["streams"]["fold"]
    for change in (form, shape, less):
        lines = R.outer(other(kept, change, part="outer"), "R-1", run).lines
        assert lines[~lines.holds].what.tolist() == ["streams with the type and the shape of the record / others"]


def test_another_frontier_is_found(kept):
    f = copy.deepcopy(dict(kept.frontier))
    f["folds"][2]["rules"][0]["subscribers"] += 1
    f["folds"][4]["r1"]["rows"] += 1
    changed = Z.Archive(kept.runs, kept.registered, synthetic=True, frontier=f, replayed=kept.replayed, floors=workshop.FLOORS)
    changed.open(kept.extraction.folder)
    lines = R.frontier(changed)
    off = lines[~lines.holds]
    assert off.fold.tolist() == [2, 4] and "every allowed rule" in off.what.iloc[0] and "its best set" in off.what.iloc[1]


def test_g2_was_never_scored_on_outer_rows(kept, run):
    with pytest.raises(Z.RecordError, match="G-2 was never scored on outer rows"):
        R.outer(kept, "G-2", run)
    assert R.fitting(kept, "G-2").holds.all() and R.fitting(kept, "GLASS-A0").holds.all()


# =========================================================================== score predicates at their edges
LOCK = dict(edges=dict(lrprob=[.2, .4], ebmprob=[.1, .3]))


def test_an_edge_belongs_to_the_third_below_it():
    """The registered rule of PR 48: at most the first edge is low, above the second is high, and what lies between is mid."""
    from selective_cascade import glass_a0 as A
    e = LOCK["edges"]["lrprob"]
    p = np.array([0., np.nextafter(e[0], 0), e[0], np.nextafter(e[0], 1), .3, np.nextafter(e[1], 0), e[1], np.nextafter(e[1], 1), 1.])
    f = A.score_predicates(p, np.zeros(9), np.zeros(9), np.zeros(9), LOCK["edges"], pd.RangeIndex(9))
    assert f.lrprob_low.tolist() == [1, 1, 1, 0, 0, 0, 0, 0, 0] and f.lrprob_mid.tolist() == [0, 0, 0, 1, 1, 1, 1, 0, 0]
    assert f.lrprob_high.tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 1] and (f[["lrprob_low", "lrprob_mid", "lrprob_high"]].sum(axis=1) == 1).all()


def test_the_edges_are_placed_among_the_outer_scores():
    lr, ebm = np.array([.1, .2, .2, .39, .41, .9]), np.array([.35, .35, .35, .5, .5, .05])
    band = np.array([True, True, True, True, True, False])
    f = pd.DataFrame(R._edges(3, LOCK, [lr, ebm], band)).set_index(["score", "edge"])
    a = f.loc[("lrprob", "low to mid")]
    assert (a.at_or_below, a.above, a.equal, a.next_below, a.next_above, a.steps) == (3, 2, 2, .2, .39, 4) and a.inclusive
    b = f.loc[("ebmprob", "low to mid")]                             # no open row lies at or below this edge, so ebmprob_low is empty there
    assert b.at_or_below == 0 and np.isnan(b.next_below) and b.next_above == .35 and b.open_rows == 5


def test_a_rule_that_can_never_match_is_named_with_its_condition():
    lock = dict(LOCK,
                rules=dict(pass1=[], pass2=[dict(conditions=[["ebmprob_mid", 1], ["bin", 1]], precision=.4),
                                            dict(conditions=[["bin", 1]], precision=.4)]))
    lr, ebm, votes = np.full(4, .1), np.array([.05, .05, .5, .5]), np.zeros(4)
    f = pd.DataFrame(R._rules(0, lock, [lr, ebm, votes, votes], pd.DataFrame(dict(bin=[1, 1, 0, 1])), np.ones(4, bool)))
    assert f.never.tolist() == ["ebmprob_mid = 1", ""] and f.matches.tolist() == [0, 3] and f.scores.tolist() == [True, False]


def test_the_outer_edges_agree_with_the_predicates_of_the_replay(kept, run):
    o = R.outer(kept, "R-1", run)
    assert o.edges.inclusive.all() and (o.edges.at_or_below + o.edges.above == o.edges.open_rows).all()
    text = X.edges(o, "R-1", "synthetic").text
    assert "Between two steps there is no score at all" in " ".join(text.split()) and "The corrected cascade has no score predicates" in " ".join(text.split())


# =========================================================================== one router fitted again
@pytest.fixture(scope="module")
def refitted(lab):
    x = lab.experiment(ACTIVE, context="outer_0", again=["stage2"])
    r = x.review(stage="router")
    x.run(stage="router", confirm=r.data["confirmation"], say=lambda text: None)
    return x, r


def test_a_run_can_be_limited_to_the_one_router(lab, refitted):
    x, r = refitted
    assert r.data["todo"] == ["outer_0.glass_router"] and r.data["stage"] == "router" and "The router alone" in str(r)
    y = lab.experiment(ACTIVE, context="outer_1", again=["stage2"])
    both = y.review(stage=2)
    assert set(both.data["todo"]) == {"outer_1.glass_crossfit", "outer_1.glass_router"}
    one = y.review(stage="router")
    assert one.data["confirmation"] != both.data["confirmation"]
    with pytest.raises(Unconfirmed, match="Nothing was run"):
        y.run(stage="router")
    with pytest.raises(Unconfirmed, match="does not confirm this run"):
        y.run(stage="router", confirm=both.data["confirmation"])
    with pytest.raises(ExperimentError, match='"policy" or "router"'):
        y.review(stage="rooter")
    done = x.review(stage="router")
    assert done.data["todo"] == [] and done.data["confirmation"] is None and "is left to run" in str(done)
    assert x.stage("router").data["stage"] == "stage2"


def test_outer_agreement_keeps_each_route_and_detects_changed_rows(monkeypatch):
    from types import SimpleNamespace as NS

    sealed = np.array(["pass1", "pass2", "uncertain", "pass1"])
    study = NS(fold=0, rules=[], matched=None, y=np.array([0]), fit=NS(engineer=NS(transform=lambda x: x)))
    pair = NS(sealed=study, here=study)
    fold = NS(bundle={"upstream": (None, None)}, X=pd.DataFrame(index=range(4)), stored={"stage2_decision": sealed})
    opened = NS(_opened=lambda k: fold)
    monkeypatch.setattr(Q.B, "routed", lambda *args: np.array([0]))
    monkeypatch.setattr(Q.S, "formula_inputs", lambda a, index: a)
    monkeypatch.setattr(Q.S, "stage4", lambda b, a: {"R.score": np.zeros(4), "R.decision": np.zeros(4)})

    def compare(first, second):
        answers = iter([first, second])
        monkeypatch.setattr(Q.S, "stage2", lambda b, x: {"stage2_decision": next(answers)})
        return Q.routes(pair, opened)["outer"]

    same = compare(sealed, sealed)
    assert same.rows[same.sealed == same.here].tolist() == [2, 1, 1]
    moved = compare(sealed, np.array(["pass2", "pass2", "uncertain", "uncertain"]))
    assert {(r.sealed, r.here): r.rows for r in moved.itertuples() if r.rows} == {
        ("pass1", "pass2"): 1, ("pass2", "pass2"): 1, ("pass1", "uncertain"): 1, ("uncertain", "uncertain"): 1}
    for bad in (["PASS1"] * 4, ["unknown"] * 4, ["pass1"], [["pass1"]] * 4):
        with pytest.raises(ExperimentError, match="one known route"):
            compare(sealed, np.array(bad))
    with pytest.raises(ExperimentError, match="recorded outer routes"):
        compare(np.roll(sealed, 1), sealed)


def test_the_refitted_router_is_compared_with_the_sealed_one(refitted, run):
    x, _ = refitted
    r = Q.report(x, run)
    d = r.data["routers"][0]
    assert d["step"] == "outer_0.glass_router" and d["same_config"] and d["verdict"].startswith("The same router") and len(d["sets"]) == 7
    assert d["population"] == dict(sealed=438, here=438, both=438) and d["calls_differ"] == 0
    f = pd.DataFrame(d["fitting"])
    assert f.rows.sum() == d["rows"] and f.rows[f.sealed != f.here].sum() == 0
    assert "No label was read" in str(r) and "no tolerance" in str(r) and "outer_0" in str(r)


def test_without_a_refit_the_report_says_how_to_get_one(lab):
    with pytest.raises(ExperimentError, match='no router was fitted here yet. review\\(stage="router"\\)'):
        Q.report(lab.experiment(ACTIVE, context="outer_2", again=["stage2"]))
    with pytest.raises(ExperimentError, match="changes stage2.max_pass2_rules"):
        Q.report(lab.experiment(ACTIVE.override(stage2=dict(max_pass2_rules=3)), context="outer_2"))


@pytest.fixture(scope="module")
def pair(refitted):
    return Q.pairs(refitted[0])[0]


def _with(p, **what):
    return p._replace(here=dataclasses.replace(p.here, **what))


def test_differences_are_named_from_order_to_other_rows(pair):
    s = pair.here
    one, two = [r for r in s.rules if r.step == "pass1"], [r for r in s.rules if r.step == "pass2"]
    state = lambda p: Q.sets(p).set_index("key").state
    assert set(state(pair)) == {Q.SAME}
    swapped = _with(pair, rules=(one[1], one[0], *one[2:], *two))
    assert state(swapped)["pass1"] == Q.ORDER and state(swapped)["pass2"] == Q.SAME
    # a rule of its own that matches a part of what the first one does takes no other row
    part = B.Rule(9, "pass1", tuple(sorted((*one[0].conditions, ("behav_hot", 0)))), one[0].right)
    more = _with(pair, rules=(*one, part, *two))
    assert state(more)["pass1"] == Q.AS_MANY
    fewer = _with(pair, rules=(*one[1:], *two))
    f = Q.sets(fewer).set_index("key").loc["pass1"]
    assert f.state == Q.OTHER and f.only_here == 0 and f.only_sealed == f.rows_sealed - f.both > 0 and f.shared == len(one) - 1
    assert Q.verdict(Q.sets(fewer), 5).startswith("Another router. Pass 1: ")
    r = Q.rules(fewer)
    assert r[r.key == "pass1"].state.tolist().count("only sealed") == 1
    moved = Q.routes(fewer)["fitting"]
    assert moved.rows[moved.sealed != moved.here].sum() >= f.only_sealed - 1 and moved.rows.sum() == len(s.y)


def test_a_cause_is_named_only_where_the_records_allow_it(pair, monkeypatch):
    s = pair.here
    one, two = [r for r in s.rules if r.step == "pass1"], [r for r in s.rules if r.step == "pass2"]
    fewer = _with(pair, rules=(*one, two[0]))
    genuine = s.searches

    def ended(phase):
        q = [x._replace(phase1=phase) if x.key == "pass2" else x._replace(phase1=B.PROVEN, phase2=B.PROVEN) for x in genuine]
        fewer.here.__dict__["searches"] = q
        fewer.sealed.__dict__["searches"] = [x._replace(phase1=B.PROVEN, phase2=B.PROVEN) for x in genuine]
        return Q.sets(fewer).set_index("key").loc["pass2"]
    before = pair.sealed.__dict__.get("searches")
    try:
        assert ended(B.STOPPED).why == Q.CLOCK and ended(B.STOPPED).stopped == "here"
        assert ended(B.PROVEN).why == Q.UNKNOWN
    finally:
        pair.sealed.__dict__["searches"] = before
    left = np.array(s.left)
    left[np.flatnonzero(left)[:3]] = False
    given = Q.sets(_with(pair, rules=(*one, two[0]), left=left)).set_index("key").loc["pass2"]
    assert given.why == Q.GIVEN and not given.same_rows_given


# =========================================================================== the commands
def test_the_commands_fit_nothing_and_say_how_they_ended(world, nothing_runs, capsys, tmp_path, monkeypatch):
    assert cli.main(["stage2", "find", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "authenticated"
    out = tmp_path / "r1.json"
    assert cli.main(["stage2", "replay", "R-1", "--out", str(out)]) == 0
    said = capsys.readouterr().out
    assert "R-1 is reproduced: nothing contradicts its record" in said and "The rows are made up. Nothing here is a result" in said
    body = json.loads(out.read_text(encoding="utf-8"))
    assert (body["fits"], body["solver_runs"], body["contradict"], body["synthetic"]) == (0, 0, 0, True) and body["compared"] > 200
    count = body["counted"]
    assert count["complete"] and count["searches"] == count["generations"] >= 5 and count["counted"] == count["processes"] == 4
    assert set(count["calls"].values()) == {0} and {"forests", "lr_fits", "ebm_fits", "solver_runs", "cbc_solves"} <= set(count["calls"])
    assert count["began"] <= count["ended"] and "No model was fitted and no solver ran, counted here and in every process" in said
    monkeypatch.setenv(Z.PLACE, str(tmp_path))
    assert cli.main(["stage2", "replay"]) == 2
    assert "To look for it in PowerShell" in capsys.readouterr().err


def test_a_contradiction_says_nothing_about_fits(kept, nothing_runs, capsys, tmp_path, monkeypatch):
    """R-1 is not reproduced, and still no model was fitted and no solver ran. Both are said, each for itself."""
    changed = other(kept, lambda b: b["streams"]["action.filter"].update(sha256="0" * 64), part="outer")
    monkeypatch.setattr(Z.Archive, "tracked", classmethod(lambda cls: changed))
    out = tmp_path / "r1.json"
    assert cli.main(["stage2", "replay", "R-1", "--out", str(out)]) == 1
    said, body = capsys.readouterr().out, json.loads(out.read_text(encoding="utf-8"))
    assert "1 lines contradict the record." in said and "No model was fitted and no solver ran, counted here" in said
    assert (body["contradict"], body["fits"], body["solver_runs"], body["counted"]["complete"]) == (1, 0, 0, True)


def test_the_count_notices_a_fit_a_solver_and_a_process_that_did_not_count(kept, monkeypatch):
    from sklearn.linear_model import LogisticRegression
    s = kept.study("R-1", 1)
    t = W.Task("one", "pass2", *s.of("pass2"), s.config, s.search, s.scales())
    X_, y = np.arange(8.).reshape(-1, 1), np.arange(8) % 2
    with W.counting() as count:
        W.do([t], memory={})
    assert count.record()["complete"] and (count.record()["fits"], count.record()["solver_runs"]) == (0, 0)
    with W.counting() as count:
        LogisticRegression().fit(X_, y)
        W.do([t._replace(solve=True)], memory={})                    # in a process of its own
    c = count.record()
    assert c["complete"] and c["fits"] == c["calls"]["lr_fits"] == 1 and c["solver_runs"] > 0 and c["calls"]["rule_selections"] == 1

    class Silent(Here):
        def communicate(self, given):
            said, trouble = super().communicate(given)
            return pickle.dumps(dict(pickle.loads(said), count=None)), trouble
    monkeypatch.setattr(W, "START", Silent)
    with W.counting() as count:
        W.do([t], memory={})
    c = count.record()
    assert not c["complete"] and c["fits"] is None and c["solver_runs"] is None and (c["processes"], c["counted"]) == (1, 0)
    assert command.nothing_ran(c).startswith("NOT VERIFIED") and "WERE COUNTED" in command.nothing_ran(dict(c, complete=True, fits=1, solver_runs=0))
    open_ = W.Count()
    assert not open_.record()["complete"], "a count that was never closed says nothing"


def test_the_analysis_from_the_terminal_needs_its_code(world, nothing_runs, capsys, tmp_path):
    assert cli.main(["stage2", "interaction", "--fold", "0"]) == 0
    said = capsys.readouterr().out
    code = said.rsplit("--confirm ", 1)[1].split()[0]
    assert "Nothing was run" in said
    assert cli.main(["stage2", "interaction", "--fold", "0", "--confirm", "0" * 12]) == 1
    assert "refused" in capsys.readouterr().err
    out = tmp_path / "i.json"
    assert cli.main(["stage2", "interaction", "--fold", "0", "--confirm", code, "--out", str(out)]) == 0
    body = json.loads(out.read_text(encoding="utf-8"))
    assert body["folds"] == [0] and body["fits"] == body["solver_runs"] == 0 and body["synthetic"] and len(body["lines"]) == 15
    assert body["counted"]["complete"] and body["counted"]["searches"] == body["counted"]["generations"] > 6
    assert body["proved"] == body["proved_equal"] > 0
