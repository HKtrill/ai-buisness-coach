"""PR 48's records as ``stage2.archive`` reads them: the fold that every generation record names twice, the gates, and the extraction outside the repository.

The tracked records are the real ones. The extraction is the small one of ``workshop``, made by PR 48's own code from made-up rows."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import textwrap

import numpy as np
import pytest

from cascade_workbench import failures, manifest as M
from cascade_workbench.configuration import WorkbenchConfig
from cascade_workbench.stage2 import archive as Z
from cascade_workbench.stage2 import exhibits as X, generation as N

from . import workshop


O = M.BANK / "cascade_workbench" / "notebooks" / "glass_stage2.outputs.json"


@pytest.fixture(scope="module")
def tracked():
    return Z.Archive.tracked()


@pytest.fixture(scope="module")
def small(accepted_glass_run):
    return workshop.made(accepted_glass_run.root)


@pytest.fixture
def kept(small, monkeypatch):
    return workshop.install(monkeypatch, small)


def changed(run: Z.Sealed, **what) -> Z.Sealed:
    """A copy of a run with something else in the first generation record of fold 2. None takes the entry out."""
    locks = copy.deepcopy(dict(run.locks))
    record = locks["folds"]["2"]["generation"]["depths"][0]
    for k, v in what.items():
        if v is None:
            del record[k]
        else:
            record[k] = v
    return run._replace(locks=locks)


def test_the_registered_examples_stand_beside_the_active_settings():
    """The share of subscribers that a set of Pass 2 needs and the share of non-subscribers in Pass 1, for the three configurations of record."""
    f = X.settings(WorkbenchConfig.reference("glass")).frame("whole").set_index("setting")
    seen = f.loc[["min_union_precision_pass2", "min_union_npv_pass1"], ["now", "reference", "GLASS-A0", "R-1"]]
    assert seen.to_numpy().tolist() == [["0.3", "0.3", "0.33", "0.2"], ["0.95", "0.95", "0.957", "0.95"]]


# =========================================================================== the fold of a record
def test_the_expression_of_the_older_notebook_fails_on_every_tracked_record(tracked):
    """Cell g2dev-18 of PR 48's notebook builds ``dict(fold=k, **d)``, and every record names its fold itself. The cell stays as it is."""
    for name in ("G-2", "R-1"):
        for k, lock in tracked.run(name).locks["folds"].items():
            for d in lock["generation"]["depths"]:
                with pytest.raises(TypeError, match="multiple values for keyword argument 'fold'"):
                    dict(fold=k, **d)


@pytest.mark.parametrize("name", ["G-2", "R-1"])
def test_every_tracked_record_is_shown_once_with_its_own_fold(tracked, name):
    run = tracked.run(name)
    f = tracked.generation(name)
    assert len(f) == 10 and f.groupby("fold").size().tolist() == [2] * 5 and f.depth.tolist() == [2, 3] * 5
    for r in f.itertuples():
        d = next(d for d in run.locks["folds"][str(r.fold)]["generation"]["depths"] if d["depth"] == r.depth)
        assert (r.considered, r.accepted, r.distinct, r.beam) == (d["considered"], d["accepted"], d["distinct"], d["beam"])
        reasons = [getattr(r, c) for c in f if c.startswith("refused_")]
        assert r.considered == r.no_row + r.accepted + np.nansum(reasons) and {k: v for k, v in d["rejected"].items()} == {
            c[len("refused_"):]: getattr(r, c) for c in f if c.startswith("refused_") and getattr(r, c) > 0}
    e = X.recorded_generation(tracked, name)
    assert len(e.tables["depths"].frame()) == 10 and str(run.run) in e.text


def test_a_question_that_a_search_never_asked_is_no_zero(tracked):
    """R-1 asks a rule with two conditions for its rows and a rule feature alone, and G-2 for everything. The record has only numbers of refusals."""
    two = lambda f: f[f.depth == 2]
    r1, g2 = tracked.generation("R-1"), tracked.generation("G-2")
    never = [f"refused_{k}" for k in ("coverage_cap", "precision_range", "recall_min")]
    assert two(r1)[never].isna().all(axis=None) and r1[r1.depth == 3][never].notna().all(axis=None)
    assert g2[[c for c in g2 if c.startswith("refused_")]].notna().all(axis=None)
    page = X.recorded_generation(tracked, "R-1").text
    assert "A dash: it never asks that of a rule of this length" in page and " - " in page
    with pytest.raises(Z.RecordError, match="recall_min is recorded at a length where its search never asks for it"):
        Z.generation(changed(tracked.run("R-1"), rejected=dict(tracked.run("R-1").lock(2)["generation"]["depths"][0]["rejected"], recall_min=0)))


# What the records of made-up rows and those of PR 48 happened to count. A gate that refused nobody is in neither. The columns once came from here.
SEEN = dict(made_up=dict(insufficient_support=7, missing_rule_feature=5, precision_range=3, recall_cap=1),
            research_machine=dict(coverage_cap=1, insufficient_support=7, missing_rule_feature=5, precision_range=3, recall_min=2))
#: The table of a search, written out: what the generator of PR 37 can refuse, in its order. ``TWO`` are those that R-1 asks a rule with two conditions.
COLUMNS = ["duplicate_segment", "duplicate_base_features", "missing_rule_feature", "insufficient_support", "coverage_cap", "precision_range", "recall_min",
           "recall_cap"]
TWO = COLUMNS[:4]


def counted(run, *given):
    """The run with other refusals in both records of every fold. ``given``: those of rules with two conditions, and those with three."""
    locks = copy.deepcopy(dict(run.locks))
    for lock in locks["folds"].values():
        for d in lock["generation"]["depths"]:
            d["rejected"] = dict(given[d["depth"] - 2])
            d["considered"] = d["accepted"] + sum(d["rejected"].values()) + 11
    return run._replace(locks=locks)


def test_the_columns_of_a_search_follow_from_its_code_and_not_from_its_record(tracked, kept):
    inventory = {o["name"]: o["tables"]["depths"] for o in json.loads(O.read_text(encoding="utf-8"))["outputs"] if o["name"].startswith("generation.")}
    for name, out in (("G-2", "generation.g2"), ("R-1", "generation.r1")):
        both = [list(k.generation(name)) for k in (tracked, kept)]
        assert both[0] == both[1] == inventory[out] and [c[len("refused_"):] for c in both[0] if c.startswith("refused_")] == COLUMNS
        assert list(Z.reasons(Z.SEARCH[name])) == COLUMNS
        page = X.recorded_generation(kept, name).tables["depths"]
        assert list(page.frame()) == both[0] and "refused_" not in page.text()


def test_the_reasons_are_all_that_the_original_code_can_count():
    """Read from the code of PR 37 itself: what its checks give back, and what its search counts by itself."""
    import ast
    import inspect
    from glass_pipeline.glass_router.rule_generator.beam_search import BeamSearch
    from glass_pipeline.glass_router.rule_generator.rule_constraints import RuleConstraints
    words = lambda f: {n.value for n in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(f)))) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    gives = lambda f: {n.value.elts[1].value for n in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(f)))) if isinstance(n, ast.Return) and isinstance(
        n.value, ast.Tuple) and isinstance(n.value.elts[1], ast.Constant) and n.value.elts[1].value}
    every = {N.AGAIN, *N.FULL["pass1"], *N.FULL["pass2"]}
    own = {w for f in vars(BeamSearch).values() if inspect.isfunction(f) for w in words(f) if w.startswith("rejected_") and w != "rejected_"}
    assert {w[len("rejected_"):] for w in own} == {N.AGAIN}
    assert gives(RuleConstraints.check_depth3_constraints) | {N.AGAIN} == every
    assert gives(RuleConstraints.check_depth2_constraints) == {*N.LIGHT["pass1"], *N.LIGHT["pass2"], *N.NEVER["pass2"]}
    assert N.refusals("pass2", 3, "r1") == N.refusals("pass2", 2, "g2") == tuple(COLUMNS) and N.refusals("pass2", 2, "r1") == tuple(TWO)


@pytest.mark.parametrize("name", ["G-2", "R-1"])
@pytest.mark.parametrize("seen", [*SEEN, "nothing", "one", "backwards"])
def test_any_record_of_a_search_gives_the_same_table(tracked, name, seen):
    three = dict(SEEN, nothing={}, one=dict(recall_min=4), backwards=dict(reversed(SEEN["research_machine"].items())))[seen]
    asked = COLUMNS if name == "G-2" else TWO
    two = {k: n for k, n in three.items() if k in asked}
    f = Z.generation(counted(tracked.run(name), two, three))
    assert list(f) == list(tracked.generation(name)) and [str(t) for t in f.dtypes] == [str(t) for t in tracked.generation(name).dtypes]
    for r in f.itertuples():
        given, known = (two, asked) if r.depth == 2 else (three, COLUMNS)
        for c in COLUMNS:
            v = getattr(r, f"refused_{c}")
            assert v == given.get(c, 0) if c in known else np.isnan(v), (c, "a gate that was asked has a number, and one that was not has none")
        assert r.no_row == 11


@pytest.mark.parametrize("given, said", [
    (dict(insufficient_support=1, too_blue=1), "it counts refusals for too_blue, and this search knows no such reason"),
    (dict(leakage_rate=0), "refusals for leakage_rate, and this search knows no such reason"),                      # a gate of Pass 1
    (dict(precision_floor_depth2=2), "precision_floor_depth2, and this search knows no such reason"),               # no setting reaches it
    (dict(coverage_cap=0), "a refusal for coverage_cap is recorded at a length where its search never asks for it"),
    (dict(insufficient_support=2.), "its rejections are no counts"), (dict(insufficient_support=-1), "its rejections are no counts")])
def test_an_unknown_or_impossible_reason_is_refused(tracked, given, said):
    with pytest.raises(Z.RecordError, match=said):
        Z.generation(changed(tracked.run("R-1"), rejected=given))


def test_a_record_of_another_fold_is_refused_and_both_folds_are_named(tracked):
    with pytest.raises(Z.RecordError, match="record 1 in the lock of fold 2: it was recorded for fold 4. Both cannot be right") as e:
        Z.generation(changed(tracked.run("G-2"), fold=4))
    told = failures.safe("RecordError", e.value.facts)
    assert (told["error"], told["step"], told["fold"]) == ("RecordError", "stage2", 2)


MALFORMED = ((dict(fold=None), "it names no fold"), (dict(fold="2"), "is no whole number"), (dict(fold=True), "is no whole number"), (
    dict(fold=2.), "is no whole number"), (dict(depth=None), "names no depth"), (dict(considered="many"), "considered is no count"), (
        dict(accepted=-1), "accepted is no count"), (dict(rejected=None), "its rejections are no counts"), (dict(accepted=10**6), "do not add up"))


@pytest.mark.parametrize("what, said", MALFORMED)
def test_a_missing_or_malformed_entry_is_refused(tracked, what, said):
    with pytest.raises(Z.RecordError, match=said):
        Z.generation(changed(tracked.run("R-1"), **what))


def test_a_lock_in_the_place_of_another_fold_is_refused(tracked):
    run = tracked.run("R-1")
    locks = copy.deepcopy(dict(run.locks))
    locks["folds"]["1"], locks["folds"]["3"] = locks["folds"]["3"], locks["folds"]["1"]
    with pytest.raises(Z.RecordError, match="the lock in the place of fold 1 says fold 3"):
        Z.generation(run._replace(locks=locks))
    with pytest.raises(Z.RecordError, match="'7' is no fold"):
        Z.enclosing("R-1", "7", dict(fold=7))


def test_a_run_without_a_generation_record_has_an_empty_table(tracked):
    assert tracked.generation("GLASS-A0").empty


# =========================================================================== the gates
def test_the_recorded_gates_count_every_search(tracked):
    for name in ("G-1", "G-2", "R-1"):
        f = tracked.gates(name)
        assert set(f.fold) == set(range(5)) and set(f.step) <= {"pass1", "pass2"}
        assert (f.eligible <= f.candidates).all()
        reasons = f[[c for c in f if c.startswith("refused_")]].fillna(0)
        assert (reasons.max(axis=1) <= f.candidates - f.eligible).all()             # a refused rule can fail several gates, and never more than it was asked
        assert (reasons.sum(axis=1) >= f.candidates - f.eligible).all()
    g1 = tracked.gates("G-1")
    g1 = g1[g1.step == "pass2"]
    assert (g1.eligible == 0).all() and (g1.refused_precision_low == g1.candidates).all()             # nothing was left over for Pass 2


def test_gates_in_the_lock_of_another_fold_are_refused(tracked):
    run = tracked.run("R-1")
    locks = copy.deepcopy(dict(run.locks))
    a = locks["folds"]["0"]["gate_rejections"]["pass2"]["aggregate"]
    a["pass2|fold1|call0"] = a.pop(next(iter(a)))
    with pytest.raises(Z.RecordError, match="stand in the lock of fold 0"):
        Z.gates(run._replace(locks=locks))


def test_the_records_come_through_their_chain(tracked, monkeypatch):
    assert {n: r.run for n, r in tracked.runs.items()} == {"GLASS-A0": "c2_20261220_005121", "G-1": "c4_20261223_003417", "G-2": "c4_20261223_123922",
                                                           "R-1": "c4_20261223_213927"}
    from feature_research import research_records as records
    genuine = records.read_run_record

    def other(run, record, root=None):
        body = genuine(run, record, root=root)
        return dict(body, content_sha256="0" * 64) if record == "r1_locks" else body
    monkeypatch.setattr(records, "read_run_record", other)
    with pytest.raises(Exception, match="r1_locks|not the one"):
        Z.Archive.tracked()


# =========================================================================== the extraction
def test_the_extraction_is_known_by_its_digest_and_not_by_its_name(kept, small, tmp_path):
    folder = kept.find()
    assert folder == small / workshop.FOLDER
    other = tmp_path / "somewhere" / "copy of last year"
    shutil.copytree(folder, other)
    assert kept.find(places=[tmp_path]) == folder                   # the environment names one, so nothing else is searched
    assert kept.find(other) == other
    named = tmp_path / "wrong" / Z.REGISTERED["folder"]
    shutil.copytree(folder, named)
    (named / Z.SUMS).write_bytes((named / Z.SUMS).read_bytes() + b"\n")
    with pytest.raises(Z.NotFound, match="another one") as e:
        kept.find(named)
    assert "Nothing was made or changed" in str(e.value)


def test_without_an_extraction_the_message_says_how_to_look_for_it(kept, tmp_path, monkeypatch):
    monkeypatch.delenv(Z.PLACE)
    with pytest.raises(Z.NotFound) as e:
        kept.find(places=[tmp_path])
    text = str(e.value)
    assert "No extraction at all is there" in text and "Get-ChildItem $HOME\\projects -Recurse -Filter extract.json" in text and f"$env:{Z.PLACE} = " in text
    with pytest.raises(Z.NotFound, match="Open it first"):
        Z.Archive(kept.runs, kept.registered).study("R-1", 0)


def test_two_copies_are_the_same_files_so_the_first_will_do(kept, small, tmp_path):
    for n in ("a", "b"):
        shutil.copytree(small / workshop.FOLDER, tmp_path / "evidence" / n / "x")
    assert Z.find(places=[tmp_path / "evidence"], given=tmp_path / "evidence", registered=kept.registered) == tmp_path / "evidence" / "a" / "x"


def test_opening_checks_every_file_and_writes_nothing(kept, small):
    folder = small / workshop.FOLDER
    before = {p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in folder.iterdir()}
    e = kept.open(folder)
    assert e.checks.holds.all() and len(e.checks) == 4 + 6 * 5
    assert before == {p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in folder.iterdir()}


def _again(folder, small, change) -> dict:
    """A copy of the extraction with other content and a list of files that fits it, and what its registration would then be."""
    shutil.copytree(small / workshop.FOLDER, folder)
    change(folder)
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(folder.iterdir()) if p.name != Z.SUMS]
    (folder / Z.SUMS).write_text("\n".join(lines) + "\n", encoding="ascii")
    return dict(folder=folder.name, sums=hashlib.sha256((folder / Z.SUMS).read_bytes()).hexdigest(), frontier="synthetic")


def _npz(folder, k, **what):
    with np.load(folder / f"fold{k}.npz") as z:
        body = {n: z[n] for n in z.files}
    body.update({n: f(body[n]) for n, f in what.items()})
    np.savez(folder / f"fold{k}.npz", **body)


def test_changed_bytes_are_found(kept, small, tmp_path):
    folder = tmp_path / "x"
    shutil.copytree(small / workshop.FOLDER, folder)
    _npz(folder, 3, y=lambda y: 1 - y)
    with pytest.raises(Exception, match="fold3.npz|digest|hash|sha256"):
        kept.open(folder)


OTHERS = ((dict(X=lambda X: 1 - X), "the rows, the bins and the predicates"), (dict(rows=lambda r: r[::-1]), "the rows, the bins"), (
    dict(y=lambda y: np.roll(y, 1)), "rows of Pass 2|rows and subscribers|takes|Rule"), (dict(lr_p=lambda p: p * .5), "edges of the score predicates"), (
        dict(filter_honest=lambda f: 1 - f), "the decisions of the filter"), (dict(pass2_commit2=lambda f: 1 - f), "the rows of Pass 2 of GLASS-A0"))


@pytest.mark.parametrize("what, said", OTHERS)
def test_an_extraction_that_is_sound_in_itself_still_has_to_fit_the_tracked_records(kept, small, tmp_path, what, said):
    """Whoever writes a new list of files gets past the digests of the files. The records of PR 48 still say other rows."""
    folder = tmp_path / "x"
    other = Z.Archive(kept.runs, _again(folder, small, lambda f: _npz(f, 1, **what)), synthetic=True, frontier=kept.frontier, floors=workshop.FLOORS)
    with pytest.raises(Exception, match=said):
        other.open(folder)
        other.study("GLASS-A0", 1)


def test_the_registered_identity_is_the_one_that_pr48_tracks():
    body = json.loads((M.BANK / Z.FRONTIER).read_text(encoding="utf-8"))
    assert body["extract"] == dict(folder=Z.REGISTERED["folder"], sums_sha256=Z.REGISTERED["sums"]) and body["frontier_sha256"] == Z.REGISTERED["frontier"]


def test_every_acceptance_record_has_its_digest_and_the_last_one_names_what_was_accepted():
    from feature_research.research_records import content_digest
    folder = M.BANK / "cascade_workbench" / "records"
    records = {p.name[4:6]: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("step*_acceptance.json"))}
    assert set(records) == {"2b", "3b", "4a", "4b", "5a"}
    for name, body in records.items():
        assert content_digest({k: v for k, v in body.items() if k != "content_sha256"}) == body["content_sha256"], name
    five = records["5a"]
    assert len(five["accepted_state"]["files"]) == 43 and five["gate"] == {a: {k: v[k] for k in ("result", "state")} for a, v in records["4b"]["gate"].items()}
    assert five["accepted_state"]["committed"].startswith("no.") and all(v == "passed" for v in five["checks"].values())
