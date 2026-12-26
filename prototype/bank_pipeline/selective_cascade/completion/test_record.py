"""The completed metrics, the final record, its tables, the exit matrix and the report.

``rows`` builds row-level actions whose counts per fold and class are the ones the committed evaluations and the Commit 5
record hold. Everything that depends on those counts alone is therefore checked against the real committed values. What
depends on which rows two systems share is not (``changed_vs_C_ref`` and enrichment): its committed counterpart is taken out
of the inputs, and only the authoritative run, which reads the sealed rows, compares it."""
import copy
import functools
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pytest

from selective_cascade import contract as K
from selective_cascade import registry as G
from selective_cascade.closeout import record as C
from selective_cascade.completion import comparison, eligibility, exits, figures, handoff, panel, record, regression, replay, report
from selective_cascade.completion.test_regression import REQUIRED, diagnose, plant
from selective_cascade.model_evidence import dependencies as D

#: committed quantities that depend on which rows two systems share
SHARED_ROWS = ("enrichment", "changed_", "removed_", "abstained_native_")


def _context(y, native, a):
    from selective_cascade import opaque_run as P
    return P.context(y, native, a, None)


def _fill(y, p):
    """Actions of one fold with the counts tp, fp, fn, tn of ``p`` on labels ``y``."""
    a = np.full(len(y), -1, np.int8)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    a[pos[:p["tp"]]], a[pos[p["tp"]:p["tp"] + p["fn"]]] = 1, 0
    a[neg[:p["fp"]]], a[neg[p["fp"]:p["fp"] + p["tn"]]] = 1, 0
    return a


def rows(c5, tr):
    """The inputs of ``panel.build`` with the committed counts of every system, and the matching tracked records."""
    pop = c5["population"]["folds"]
    fold = np.concatenate([np.full(pop[str(k)]["rows"], k) for k in range(5)])
    y = np.concatenate([np.r_[np.ones(pop[str(k)]["subscribers"], int), np.zeros(pop[str(k)]["rows"] - pop[str(k)][
        "subscribers"], int)] for k in range(5)])

    def system(per):
        return np.concatenate([_fill(y[fold == k], per[str(k)]) for k in range(5)])

    def pooled(p):                                        # only pooled counts are committed: spread over the whole population
        return _fill(y, p)
    native = {a: pooled(c5["references"][a]["native"]["pooled"]) for a in ("glass", "opaque")}
    release = G.Registry().verify(inputs=False).find("comparator_release")["body"]["arms"]
    comps = {a: {c: dict(status=x["status"], actions=None if x["folds"] is None else system(x["folds"]))
                 for c, x in release[a].items()} for a in ("glass", "opaque")}
    seal = {}
    for a in ("glass", "opaque"):
        seal[f"{a}.native"] = native[a]
        seal[f"{a}.standalone.full"] = pooled(c5["references"][a]["standalone"]["pooled"])
    tr, actions = copy.deepcopy({p: {k: v for k, v in t.items() if k != "record"} for p, t in tr.items()}), {}
    for p in C.EVALUATIONS:
        ev = tr[p]["evaluation"]
        body = ev if "context" in ev else ev.get("descriptive") or ev
        nested = (body.get("candidates") or body.get("components") or {}).get("filter+pass1+pass2") or {}
        actions[p] = system(body.get("folds") or nested["folds"])
        body.pop("changed_vs_C_ref", None)                # shared rows: not a function of the counts
        if "context" in body:                             # the oracle keeps correct calls in row order, so its recall is too
            again = _context(y, native[D.POLICIES[p].arm], actions[p])["oracle"]["effective_recall"]
            body["context"]["oracle"]["effective_recall"] = again
        for q in (body.get("pooled"), nested.get("pooled")):
            for k in [k for k in q or {} if k.startswith(SHARED_ROWS)]:
                del q[k]
    return dict(y=y, fold=fold, seal=seal, comparators=comps, actions=actions), tr


@pytest.fixture(scope="module")
def spec():
    return C.specification()


@pytest.fixture(scope="module")
def c5():
    return record.commit5()


@pytest.fixture(scope="module")
def tracked():
    return C.tracked()


@pytest.fixture(scope="module")
def ratio(c5):
    chain = G.Registry().verify(inputs=False)
    fold = np.concatenate([np.full(v["rows"], int(k)) for k, v in sorted(c5["population"]["folds"].items())])
    return panel.ratios({a: chain.find("comparator_locks", a)["body"]["fitting_rows"] for a in ("glass", "opaque")}, fold)


def _outstanding(mp):
    """The panel's list of new items while the shared-row quantity has no committed counterpart here."""
    order = ("f1_f2", "deferral", "reviewer", "fitting_to_outer", "changed_vs_C_ref", "nadeau_bengio")
    mp.setattr(panel, "OUTSTANDING", {p: tuple(k for k in order if k in panel.OUTSTANDING.get(p, ()) + ("changed_vs_C_ref",))
                                      for p in C.EVALUATIONS})


@pytest.fixture(scope="module")
def built(c5, tracked, ratio):
    mp = pytest.MonkeyPatch()
    try:
        _outstanding(mp)
        return panel.build(*rows(c5, tracked), ratio)
    finally:
        mp.undo()


def _kept(policy, tp, fp, fn, tn):
    """The kept reference's committed pooled counts, spread over the folds by integer division (its folds are PR 47's)."""
    c = dict(tp=tp, fp=fp, fn=fn, tn=tn)
    return dict(policy=policy, counts=c, folds={str(k): {n: v // 5 + (k < v % 5) for n, v in c.items()} for k in range(5)})


#: from step5b_evaluation: coverage, precision, NPV and recall of the two kept policies, as counts
KEPT = dict(glass=_kept("F.grid.margin@0.60x0.70", 2370, 4681, 590, 13371),
            opaque=_kept("F.grid.margin@0.80x0.70", 1987, 2412, 896, 18202))


def replayed():
    ok = dict(passed=True)
    arms = {a: ok for a in ("glass", "opaque")}
    one = dict(passed=True, sealed_stream=dict(max_abs_diff=0.0, columns=9), stored_step4b=dict(max_abs_diff=0.0, columns=42))
    policy = dict(passed=True, lock_status="locked", locks_reproduced={str(k): True for k in range(5)}, outer=dict(
        columns=20, max_abs_diff=0.0, passed=True), actions=dict(positive=1, negative=2, abstained=3), abstention_reasons={},
        aggregates_equal=True)
    from selective_cascade.completion import replay
    body = dict(content_sha256="e" * 64, passed=True, csv=dict(passed=True, lf_digest=replay.CSV_LF), fits={},
                population=dict(passed=True, rows=32033, positives=3697, membership=dict(passed=True, training_rows=32950)),
                fitting_side=dict(passed=True, requests=50, arms={a: dict(requests=25, rows=158956, max_abs_diff=dict(
                    stage3_raw=0.0), mismatches={}) for a in arms}),
                upstream={a: dict(passed=True, folds={str(k): dict(one, rows=6400) for k in range(5)}) for a in arms},
                boundary=arms, registry=dict(passed=True, results={}), references={a: dict(
                    passed=True, step5b=dict(replayed=761), kept=dict(KEPT[a], passed=True), C_ref=dict(
                        status="near_feasible", passed=True)) for a in arms},
                standalone={a: dict(passed=True, raw_input_replayed=False, cell="cell", C_std=dict(status="unavailable", passed=True)) for a in arms},
                artifacts=dict(passed=True, arms={a: dict(fixture_rows=160, max_abs_diff=0.0, passed=True) for a in arms}),
                unavailable=replay.UNAVAILABLE, tolerance=1e-9, policies={
                    p: dict(passed=True, lock_status="infeasible", locks_reproduced=policy["locks_reproduced"],
                            outer="not scored (see unavailable)") if p == "G-2" else policy for p in D.POLICIES})
    return dict(body, scope=replay.scope(body))


@pytest.fixture(scope="module")
def final(c5, built, spec):
    from corrected_cascade.execution import jsonable
    body = jsonable(record.final_body(c5, replayed(), built, spec))
    return dict(json.loads(json.dumps(body)), content_sha256="f" * 64, run=dict(run_id="c6_20990101_000000"))


# --------------------------------------------------------------------------- eligibility
def test_the_qualifying_set_is_empty_and_nothing_is_trained(c5, spec):
    e = eligibility.dispose(c5, spec)
    assert e["qualifying"] == dict(glass=[], opaque=[]) and e["fits"] == 0
    assert e["reserves"]["glass"]["registered"]["seconds"] == 5400 and e["reserves"]["opaque"]["charged_seconds"] == 0
    assert e["designated_not_trained"] == ["OPAQUE-A0", "OPAQUE-B0"] and not any(v["eligible"] for v in e["policies"].values())
    a = eligibility.artifacts()
    assert a["deployment"] == "not cleared" and len({x["bundle"] for x in a["arms"].values()}) == 2


def _promoted(c5, p, **dispositions):
    c = copy.deepcopy(c5)
    c["policies"][p]["qualification"]["qualified"] = True
    c["policies"][p]["dispositions"].update(dispositions)
    return c


def test_a_qualified_policy_stops_before_any_training(c5, spec):
    yes = dict(statistical_qualification="qualified: x", full_training="eligible under full_training.rule")
    c = _promoted(c5, "R-1", **yes)
    c["selection"]["glass"]["qualified"] = ["R-1"]
    with pytest.raises(K.ContractError, match="Nothing was trained"):
        eligibility.dispose(c, spec)


@pytest.mark.parametrize("change, message", [
    (lambda c: _promoted(c, "OPAQUE-B0"), "contradict"),                                            # conclusion against its levels
    (lambda c: _promoted(c, "OPAQUE-B0", statistical_qualification="qualified: x"), "contradict"),
    (lambda c: _promoted(c, "OPAQUE-B0", statistical_qualification="qualified: x", full_training="eligible"),
     "different qualifying sets"),
    (lambda c: (c["policies"].pop("G-2"), c)[1], "seven executed policies"),
    (lambda c: (c["ledger"]["unspent"]["full_training"].update(charged=12), c)[1], "reserve was charged")])
def test_contradictory_dispositions_are_refused(c5, spec, change, message):
    with pytest.raises(K.ContractError, match=message):
        eligibility.dispose(change(copy.deepcopy(c5)), spec)


# --------------------------------------------------------------------------- the completed metrics
def test_the_panel_reproduces_every_committed_value_that_the_counts_determine(built):
    """Six policies: pooled and fold points, F1 and F2, random and oracle references, reviewer scenarios, shifts and
    sensitivity intervals all equal the committed evaluations (``policy_panel`` stops otherwise)."""
    assert set(built["policies"]) == set(D.POLICIES) - {"G-2"} and "G-2" in built["not_scored"]
    for p in ("G-1", "R-1", "A0-L"):
        assert {"deferral", "f1_f2", "fitting_to_outer", "nadeau_bengio", "reviewer"} <= set(built["policies"][p]["equal_to_committed"])
    a0 = built["policies"]["GLASS-A0"]
    assert a0["equal_to_committed"] == [] and len(a0["completed_here"]["items"]) == 6
    assert "post-registration" in a0["completed_here"]["status"] and len(a0["reviewer"]) == 9
    assert a0["fitting_to_outer"]["3"] is None                                  # no lock in fold 3: no fitting point, not zero
    assert built["policies"]["OPAQUE-B0"]["fitting_to_outer"]["0"]["coverage"] == pytest.approx(.7780 - .7746, abs=1e-3)


def test_all_rows_and_answered_rows_keep_their_denominators(built):
    v = built["policies"]["OPAQUE-A0"]
    c, n = v["counts"], v["rows"]
    assert v["of_all_rows"]["effective_recall"] == c["tp"] / v["subscribers"] and v["of_issued_rows"]["precision"] == c["tp"] / (
        c["tp"] + c["fp"])
    assert c["issued_positive"] + c["issued_negative"] + c["abstained"] == n == 32033
    assert v["of_issued_rows"]["f2"] > v["of_all_rows"]["effective_f2"]            # a retained F2 is not a population F2
    assert not set(panel.OF_ALL) & set(panel.OF_ISSUED)


def test_deferral_curves_run_from_the_native_calls_to_the_oracle(built, c5):
    for arm in ("glass", "opaque"):
        d, native = built["deferral"][arm], c5["references"][arm]["native"]["pooled"]
        assert d["random"]["1.00"]["selective_risk"] == pytest.approx(native["selective_risk"], abs=1e-9)
        assert d["oracle"]["1.00"] == pytest.approx({k: native[k] for k in d["oracle"]["1.00"]})
        assert all(d["oracle"][g]["selective_risk"] <= d["random"][g]["selective_risk"] + 1e-12 for g in d["random"])
        assert d["oracle"]["0.50"]["selective_risk"] == 0


@pytest.mark.parametrize("change, name", [
    (lambda e: e["context"]["reviewer"].update({"c0.25.perfect": .1}), "context.reviewer"),
    (lambda e: e["fitting_to_outer"]["2"].update(precision=.5), "fitting_to_outer"),
    (lambda e: e["nadeau_bengio"]["comparators"]["C_ref"].update(mean=.5), "nadeau_bengio"),
    (lambda e: e["pooled"].update(effective_f2=.9), "pooled.effective_f2")])
def test_a_committed_value_that_is_not_reproduced_stops_the_record(c5, tracked, ratio, monkeypatch, change, name):
    _outstanding(monkeypatch)
    inp, tr = rows(c5, tracked)
    ev = tr["R-1"]["evaluation"]
    change(ev if "context" in ev else ev["descriptive"])
    with pytest.raises(K.ContractError, match=name):
        panel.build(inp, tr, ratio)


def test_another_list_of_outstanding_items_is_refused(c5, tracked, ratio, monkeypatch):
    _outstanding(monkeypatch)
    inp, tr = rows(c5, tracked)
    del tr["OPAQUE-B0"]["evaluation"]["context"]
    with pytest.raises((K.ContractError, KeyError, TypeError, AttributeError)):
        panel.build(inp, tr, ratio)


# --------------------------------------------------------------------------- the final record
def test_the_final_record_binds_its_sources_and_promotes_nobody(final, c5):
    assert final["sources"]["commit5"] == c5["content_sha256"] and final["sources"]["comparison_amendment"] == comparison.SHA256
    for arm, kept in (("glass", "F.grid.margin@0.60x0.70"), ("opaque", "F.grid.margin@0.80x0.70")):
        s = final["selection"][arm]
        assert s["kept"] == kept and s["qualified"] == [] and s["rows"][kept]["metrics"]["effective_f2"] > .5
        mine = {p for p in D.POLICIES if D.POLICIES[p].arm == arm}
        assert mine <= set(s["rows"]) and {n for n, r in s["rows"].items() if r["role"] == "skipped"} == set(record.SKIPPED[arm])
        for p in mine:
            r = s["rows"][p]
            assert set(r["dispositions"]) >= set(exits.LEVELS) and r["decision"]["fallback"] == kept and r["limitations"]
    assert final["selection"]["glass"]["rows"]["G-2"]["metrics"] is None                  # unscored, never zero
    assert set(final["selection"]["glass"]["rows"]["R-1"]["strengths"]) == {
        f"{a} against C_ref" for a in ("coverage", "precision", "effective_recall", "selective_risk_fp1_fn2")}
    assert final["disclosed"]["loss"] == dict(false_positive=1, false_negative=2) and len(final["disclosed"]["reviewer_scenarios"]) == 9


def test_a_failed_replay_or_another_kept_reference_gives_no_final_record(c5, built, spec):
    with pytest.raises(K.ContractError, match="did not pass"):
        record.final_body(c5, dict(replayed(), passed=False), built, spec)
    r = replayed()
    r["references"]["glass"] = dict(r["references"]["glass"], kept=dict(_kept("x", 2371, 4681, 590, 13371), passed=True))
    with pytest.raises(K.ContractError, match="not the one Commit 5 kept"):
        record.final_body(c5, r, built, spec)


def test_records_are_written_once_side_by_side_and_compared_afterwards(tmp_path):
    a = record.write("one", dict(x=1), tmp_path)
    b = record.write("two", dict(y=[1.5, None]), tmp_path)
    assert (a["status"], b["status"]) == ("written", "written") and a["run_id"] == b["run_id"] and a["run_id"].startswith("c6_")
    assert record.write("one", dict(x=1), tmp_path)["status"] == "reproduced"
    with pytest.raises(K.ContractError, match="not reproduced"):
        record.write("one", dict(x=2), tmp_path)
    path = tmp_path / a["run_id"] / "two.json"
    path.write_text(path.read_text().replace("1.5", "2.5"))
    with pytest.raises(K.ContractError, match="incomplete or altered"):
        record.read("two", tmp_path)
    (tmp_path / "c6_20990101_000000").mkdir()
    with pytest.raises(K.ContractError, match="more than one"):
        record.read("one", tmp_path)


def test_another_commit5_record_is_refused(tmp_path):
    from feature_research import research_records as records
    with pytest.raises(K.ContractError, match="expected one"):
        record.commit5(tmp_path)
    run = records.start_run(commit=5, seeds={}, root=tmp_path, code_files=())
    records.write_run_record(run, record.COMMIT5[0], dict(selection="another"))
    with pytest.raises(K.ContractError, match="not the accepted"):
        record.commit5(tmp_path)


def test_a_failed_replay_names_the_deepest_broken_link():
    r = replayed()
    assert replay.failed(r) == []
    r["passed"] = False
    r["policies"] = dict(r["policies"], **{"R-1": dict(passed=False, outer=dict(passed=False))})
    assert [d["boundary"] for d in replay.failed(r)] == ["policies.R-1.outer"]


def test_a_failed_replay_writes_its_result_but_no_record(tmp_path, monkeypatch):
    from selective_cascade.completion import replay
    r = dict(replayed(), passed=False, csv=dict(passed=False), seconds=dict(a=1.0))
    monkeypatch.setattr(replay, "run", lambda fitting, progress=None: r)
    monkeypatch.setattr(K, "ROOT", tmp_path)
    with pytest.raises(K.ContractError, match="found 1 differences: csv: requirement, did not pass; all of them are in"):
        record.execute_replay("fitting.json", tmp_path / "replay_result.json")
    assert json.loads((tmp_path / "replay_result.json").read_text())["csv"]["passed"] is False and record.existing(tmp_path) == []


# --------------------------------------------------------------------------- tests, backup and the exit matrix
@functools.lru_cache(maxsize=None)
def _regression():
    """``regression.judge`` on complete evidence of every required suite, as ``test_regression`` lays it out."""
    with tempfile.TemporaryDirectory() as folder:
        for name in REQUIRED:
            plant(Path(folder), name)
        diagnose(Path(folder))
        return regression.judge(Path(folder))


def _run():
    return dict(audit=dict(status="clean", exceptions=[], records=525, output="audit.json", digest="a" * 64, tool="r3"),
                backup=dict(complete=True, reconciled=True, files=1626, commit5_files=1626, added=0, changed=0, missing=0,
                            manifest_digest="d" * 64),
                dependencies=dict(passed=True, records=147, bindings=3543), node_store=dict(passed=True, nodes=242, stored_files=306),
                regression=copy.deepcopy(_regression()),
                notebook=dict(passed=True, deterministic=True, fits=0), later_records=[], records_expected=525)


@pytest.fixture
def evidence(final, monkeypatch):
    """``record.exit_evidence`` on the real registries and Commit 5 record; the two Commit 6 records are the synthetic ones."""
    r = replayed()
    f = copy.deepcopy(final)
    f["sources"]["replay"] = r["content_sha256"]
    saved = {record.FINAL: f, record.REPLAY: r}
    monkeypatch.setattr(record, "read", lambda name, root=None: saved.get(name))
    return lambda **change: record.exit_evidence(dict(_run(), **change))


def test_the_exit_matrix_quotes_the_contract_and_closes_only_pr48(evidence, spec):
    m = exits.matrix(evidence())
    assert m["not_met"] == [] and m["pr48_closes"] and m["phase2_complete"] is False and "PR 50" in m["phase2_note"]
    assert [r["requirement"] for r in m["rows"][:6]] == spec["phase2_exit"]
    status = {r["id"]: r["status"] for r in m["rows"]}
    assert len(status) == len(m["rows"]) == 19 and all(r["facts"] for r in m["rows"])
    assert {n: s for n, s in status.items() if s != "met"} == {
        "archived-score replay of the standalone comparators": "met with a documented limitation",
        "regression": "met with a documented historical exception"}
    text = exits.markdown(m)
    assert text.count("\n") == 20 and "does not hold" not in text
    assert "raw-input fidelity is not shown for the standalone scores" in text and "says nothing about work outside" in text
    assert m["replay_scope"]["standalone comparators"]["raw_input_fidelity"] is False


@pytest.fixture
def accept(evidence, tmp_path, monkeypatch):
    """The final acceptance on complete evidence; what a test changes in the folder or the audit is what it sees."""
    from types import SimpleNamespace as NS
    from selective_cascade.closeout import audit_check
    from selective_cascade.completion import __main__ as M
    m = dict(exits.matrix(evidence()), content_sha256="e" * 64, evidence_of_the_run=_run())
    f, r = dict(record.read(record.FINAL), code=dict(head="d61c367")), record.read(record.REPLAY)
    saved = {record.FINAL: f, record.REPLAY: r, record.EXIT: m}
    monkeypatch.setattr(record, "read", lambda name, root=None: saved[name])
    monkeypatch.setattr(audit_check, "visible", lambda: dict(all=range(526)))
    for name in (*REQUIRED, "records"):
        plant(tmp_path, name)
    diagnose(tmp_path)

    def go(matrix=None, **audit):
        saved[record.EXIT] = dict(m, **(matrix or {}))
        monkeypatch.setattr(M, "_audit", lambda a: dict(dict(status="clean", exceptions=[], records=526), **audit))
        return M._summary(NS(evidence=tmp_path))
    return go


def test_the_final_acceptance_holds_and_counts_each_test_once(accept):
    s = accept()
    assert s["acceptance"]["accepted"] and s["acceptance"]["not_met"] == [] and s["phase2_complete"] is False
    t = s["tests"]
    n = sum(v["tests"] for v in t["required_suites"].values()) + t["final_suite"]["tests"]
    assert t["required_and_final"]["distinct"] == t["required_and_final"]["invocations"] == n and t["required_and_final"]["failed"] == 1
    assert t["diagnostics"]["gate"] == "diagnostic" and len(t["diagnostics"]["scenarios"]) == 5            # reported apart, not counted
    assert s["replay"]["scope"]["standalone comparators"]["raw_input_fidelity"] is False


RECORDS = "every test of the written records ran and passed"


@pytest.mark.parametrize("break_it, audit, why", [
    (lambda w: None, dict(status="exceptions", exceptions=["pr48: 1 files missing"]), "the audit after the last record is clean and covers it"),
    (lambda w: None, dict(records=525), "the audit after the last record is clean and covers it"),       # it predates the matrix
    (lambda w: (w / "tests_records.json").unlink(), {}, RECORDS),
    (lambda w: plant(w, "records", {regression.RECORD_TESTS[0]: ("skipped", "x")}), {}, RECORDS),
    (lambda w: plant(w, "records", {regression.RECORD_TESTS[1]: ("error", "x")}), {}, RECORDS),
    (lambda w: plant(w, "records", {regression.RECORD_TESTS[2]: ("failed", "x")}), {}, RECORDS),
    (lambda w: plant(w, "records", inventory=list(regression.RECORD_TESTS[:2])), {}, RECORDS),
    (lambda w: (w / "tests_stage2.xml").unlink(), {}, "every required regression suite of this run holds")])
def test_a_closing_matrix_is_not_enough_for_the_final_acceptance(accept, tmp_path, break_it, audit, why):
    break_it(tmp_path)
    s = accept(**audit)
    assert s["exit_matrix"]["pr48_closes"] and not s["acceptance"]["accepted"] and s["acceptance"]["not_met"] == [why]


def test_an_open_matrix_is_never_accepted(accept):
    assert accept(dict(pr48_closes=False))["acceptance"]["not_met"] == ["the recorded exit matrix closes"]


@pytest.mark.parametrize("change, row", [
    (dict(audit=dict(status="failed", exceptions=[], records=0)), "phase2_exit 5, bindings since Commit 5"),
    (dict(audit=dict(status="clean", exceptions=[], records=524)), "phase2_exit 5"),                  # older than the records
    (dict(audit=dict(status="exceptions", exceptions=[], records=525)), "phase2_exit 5, bindings since Commit 5"),    # not recorded
    (dict(backup=dict(complete=False, reconciled=True)), "phase2_exit 5"),
    (dict(backup=dict(complete=True, reconciled=False)), "phase2_exit 5"),
    (dict(dependencies=dict(passed=False)), "phase2_exit 3"),
    (dict(node_store={}), "phase2_exit 3"),
    (dict(regression={}), "regression"),
    (dict(regression=dict(_regression(), suites={n: v for n, v in _regression()["suites"].items() if n != "stage2"})), "regression"),
    (dict(regression=dict(_regression(), other_failures=["m::x"])), "regression"),
    (dict(regression=dict(_regression(), required=[])), "regression"), (dict(regression=dict(_regression(), store_tests={})), "regression"),
    (dict(regression=dict(_regression(), store_tests=dict(_regression()["store_tests"], **{regression.STORE_TESTS[0]: "skipped"}))),
     "regression"),
    (dict(regression=dict(_regression(), diagnostics=dict(_regression()["diagnostics"], complete=False))), "regression"),
    (dict(notebook=dict(passed=True, deterministic=False, fits=0)), "notebook"),
    (dict(later_records=["pr51"]), "no test-side comparison is recorded")])
def test_missing_or_failed_evidence_is_not_met(evidence, change, row):
    m = exits.matrix(evidence(**change))
    assert ", ".join(m["not_met"]) == row and m["pr48_closes"] is False
    assert "**does not hold:**" in exits.markdown(m)


def test_recorded_audit_exceptions_meet_exit_5_and_keep_pr48_open(evidence):
    m = exits.matrix(evidence(audit=dict(status="exceptions", exceptions=["pr43: 1 files missing"], records=525)))
    assert m["not_met"] == ["bindings since Commit 5"] and not m["pr48_closes"] and m["exceptions"] == ["pr43: 1 files missing"]
    assert {r["id"] for r in m["rows"] if r["status"] == "met with exceptions"} == {"phase2_exit 5"}


def test_contradictory_records_are_not_met(evidence):
    for change, row in (
            (lambda e: e["commit5"]["policies"]["G-1"].update(outcome="scored"), "phase2_exit 1"),
            (lambda e: e["commit5"]["policies"]["OPAQUE-A0"]["dispositions"].update(full_training="eligible"), "phase2_exit 4"),
            (lambda e: e["commit5"]["policies"]["A0-L"]["dispositions"].pop("phase3_designation"), "phase2_exit 4"),
            (lambda e: e["hypotheses"]["G-2"].update(mechanism="a new threshold search"), "phase2_exit 6"),
            (lambda e: e["commit5"]["unopened"]["GLASS-B"].update(status="scored"), "phase2_exit 6"),
            (lambda e: e["registry"].update(comparators_sealed=False), "phase2_exit 2"),
            (lambda e: e["final"]["eligibility"].update(fits=1), "full training"),
            (lambda e: e["replay"]["policies"].pop("R-1"), "raw-input replay of the PR 48 decisions"),
            (lambda e: e["replay"]["scope"]["standalone comparators"].update(raw_input_fidelity=True),
             "raw-input replay of the PR 48 decisions"),
            (lambda e: e["replay"]["standalone"]["glass"].update(raw_input_replayed=True),
             "archived-score replay of the standalone comparators"),
            (lambda e: e["replay"]["population"]["membership"].update(passed=False), "no test-side comparison is recorded"),
            (lambda e: e["replay"]["upstream"].pop("glass"), "raw-input replay of the corrected cascade"),
            (lambda e: e["replay"].update(references={}), "raw-input replay of the corrected cascade"),
            (lambda e: e["replay"].update(standalone={}), "archived-score replay of the standalone comparators"),
            (lambda e: e["final"]["eligibility"].update(reserves={}), "full training"),
            (lambda e: e["final"]["handoff"]["limitations"][0].update(owner=""), "limitations"),
            (lambda e: e["final"]["selection"]["glass"].update(kept="R-1"), "selection tables")):
        ev = copy.deepcopy(evidence())
        change(ev)
        if "scope" in ev["replay"] and ev["replay"]["scope"]["standalone comparators"]["raw_input_fidelity"] is False:
            ev["replay"]["scope"] = replay.scope(ev["replay"])                       # the scope a record with this change would hold
        assert exits.matrix(ev)["not_met"] == [row]


def test_the_exit_record_is_kept_and_a_worse_later_run_is_refused(final, tmp_path, monkeypatch):
    r = replayed()
    f = {k: v for k, v in copy.deepcopy(final).items() if k not in ("content_sha256", "run")}
    monkeypatch.setattr(K, "ROOT", tmp_path)
    real5 = record.commit5(record.Path(record.__file__).resolve().parents[2] / "research_logs" / "pr48")
    from selective_cascade.closeout.record import authority
    monkeypatch.undo()
    auth = authority()
    chain = G.Registry()
    monkeypatch.setattr(record, "commit5", lambda root=None: real5)
    monkeypatch.setattr("selective_cascade.closeout.record.authority", lambda: auth)
    monkeypatch.setattr(G, "Registry", lambda *a, **k: chain)
    monkeypatch.setattr(K, "ROOT", tmp_path)
    monkeypatch.setattr("selective_cascade.corrections.refinement.Ledger", lambda registry: type(
        "L", (), dict(verify=lambda self, inputs: [dict(kind=k) for k in ("amendment", "refinement_implementation",
                                                                           "refinement_outcome")]))())
    rep = record.write(record.REPLAY, {k: v for k, v in r.items() if k != "content_sha256"})
    f["sources"]["replay"] = rep["content_sha256"]
    record.write(record.FINAL, f)
    early = record.execute_exit(dict(_run(), backup=dict(complete=False, reconciled=False)))
    assert not early["pr48_closes"] and early["not_met"] == ["phase2_exit 5"] and early["status"].startswith("not recorded")
    assert record.read(record.EXIT) is None and len(early["matrix"]["rows"]) == 19      # shown in full, and nothing is sealed
    first = record.execute_exit(_run())
    assert first["status"] == "written" and first["pr48_closes"]
    later = _run()
    later["audit"]["digest"] = "b" * 64                                       # another audit file, equally clean
    assert record.execute_exit(later)["status"] == "confirmed"
    with pytest.raises(K.ContractError, match="'regression'"):
        record.execute_exit(dict(_run(), regression=dict(_regression(), other_failures=["m::x"])))
    text = report.render(real5, record.read(record.REPLAY), record.read(record.FINAL), record.read(record.EXIT))
    assert "The research exit matrix closes" in text and "expected at Commit 5 too" in text


# --------------------------------------------------------------------------- the backup against Commit 5's
def test_the_final_backup_is_reconciled_with_the_commit5_manifest(tmp_path, monkeypatch):
    import subprocess
    from selective_cascade.closeout import backup as B
    from selective_cascade.completion import reconcile as X
    monkeypatch.setattr(B, "RESERVE", 0)
    logs, dest = tmp_path / "repo", tmp_path / "copy"
    for n in ("pr47/c3_1/a.npz", "pr48/c2_1/b.npz", "pr48/c2_1/.x_session.lock"):
        (logs / n).parent.mkdir(parents=True, exist_ok=True)
        (logs / n).write_bytes(n.encode())
    subprocess.run(["git", "init", "-q"], cwd=logs, check=True)
    (logs / ".gitignore").write_text("*.npz\n*.lock\n")
    first = B.copy(dest, (), logs, say=lambda *_: None)["manifest_sha256"]
    r = X.reconcile(dest, first, before=first, logs=logs)
    assert r["complete"] and r["reconciled"] and (r["files"], r["added"], r["left_out"]) == (2, 0, dict(session_locks=1, caches=0))
    (logs / "pr48/c6_1").mkdir()
    (logs / "pr48/c6_1/new.npz").write_bytes(b"new")
    assert not X.reconcile(dest, first, before=first, logs=logs)["complete"]      # not extended yet: never called complete
    second = B.copy(dest, (), logs, say=lambda *_: None)["manifest_sha256"]
    r = X.reconcile(dest, second, before=first, logs=logs)                       # the first manifest is kept under its digest
    assert r["complete"] and r["reconciled"] and r["names"]["added"] == ["pr48/c6_1/new.npz"] and second != first
    (logs / "pr47/c3_1/a.npz").unlink()
    third = B.copy(dest, (), logs, say=lambda *_: None)["manifest_sha256"]
    r = X.reconcile(dest, third, before=first, logs=logs)
    assert not r["reconciled"] and r["names"]["missing"] == ["pr47/c3_1/a.npz"]
    with pytest.raises(K.ContractError, match="history is incomplete"):
        X.reconcile(dest, third, before="0" * 64, logs=logs)
    (tmp_path / "empty").mkdir()
    with pytest.raises(K.ContractError, match="history is incomplete"):
        X.earlier(tmp_path / "empty", first)
    assert X.earlier(tmp_path / "empty", first, [dest]).parent == dest          # the final backup went to another folder


# --------------------------------------------------------------------------- report, figures and notebook
def test_the_report_states_the_outcome_and_only_recorded_values(final, c5):
    text = report.render(c5, replayed(), final, None)
    for must in ("No selective architecture improves", "not recorded yet", "pr45.stage4.comparison", "What cannot be replayed",
                 "PR 48 closing does not complete Phase 2", "not scored"):
        assert must in text
    missing = re.findall(r"\bNone\b(?! (?:is|of|qualified|was)\b).{0,40}", text)      # an unrendered value, not the English word
    assert not missing and "nan" not in text.lower().split() and "| 0 of 5 |" not in text
    table_rows = [x for x in text.splitlines() if x.startswith("|")]
    widths, block = [], []
    for line in text.splitlines() + [""]:                                      # every table keeps one column count
        if line.startswith("|"):
            block.append(line.replace("\\|", "").count("|"))
        elif block:
            widths.append(set(block))
            block = []
    assert table_rows and all(len(w) == 1 for w in widths)


def test_every_figure_draws_from_the_records_and_draws_the_same_twice(final, c5):
    from io import BytesIO
    import matplotlib.pyplot as plt

    def png(fig):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=40, metadata={"Software": None})
        plt.close(fig)
        return buf.getvalue()
    for name, draw in figures.FIGURES.items():
        assert png(draw(c5, final)) == png(draw(c5, final)), name


def test_the_notebook_is_output_free_and_its_cells_run_on_the_records(final, c5, monkeypatch, capsys):
    import nbformat
    from selective_cascade.completion import notebook
    nb = nbformat.read(notebook.SOURCE, as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code) == notebook.CELLS and not any(c.get("outputs") or c.get("execution_count") for c in code)
    assert "no_fits" in code[0].source and nbformat.validate(nb) is None
    source = "\n".join(c.source for c in code)
    assert sum(source.count(f"figures.{n}(") for n in figures.FIGURES) == notebook.IMAGES
    import re
    assert not re.findall(r"\b0\.\d{3,}\b", "\n".join(c.source for c in nb.cells))       # no typed result
    monkeypatch.setattr(notebook, "load", lambda: dict(commit5=c5, replay=dict(replayed(), run=dict(run_id="c6")), final=final))
    shown = []
    monkeypatch.setattr("IPython.display.display", lambda *a, **k: shown.extend(a))
    space = {}
    try:
        for c in code:
            exec(compile(c.source, "cell", "exec"), space)
    finally:
        if "guard" in space:
            space["guard"].__exit__(None, None, None)
    assert sum(type(x).__name__ == "Image" for x in shown) == notebook.IMAGES and "32,033 outer rows" in capsys.readouterr().out


def _probe(tmp_path, *cells):
    import nbformat
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(c) for c in cells], metadata=dict(kernelspec=dict(
        display_name="Python 3", language="python", name="python3")))
    path = tmp_path / "probe.ipynb"
    nbformat.write(nb, path)
    return path


def test_the_notebook_runner_compares_two_clean_kernels(tmp_path):
    from selective_cascade.completion import notebook
    first = "import sys\nprint(sys.executable)"
    good = notebook.execute(tmp_path / "good", _probe(tmp_path, first, "print(1 + 1)"))
    assert good["passed"] and good["deterministic"] and (tmp_path / "good" / "probe_executed.ipynb").is_file()
    assert not notebook.execute(tmp_path / "other", _probe(tmp_path, first, "import time; print(time.time_ns())"))["deterministic"]
    with pytest.raises(Exception, match="ValueError"):
        notebook.execute(tmp_path / "bad", _probe(tmp_path, first, "raise ValueError('x')"))


def test_the_handoff_names_every_later_pull_request_and_keeps_the_open_items():
    h = handoff.body()
    assert list(h["owners"]) == ["PR 49", "PR 50", "PR 51", "PR 52", "PR 53", "PR 54", "Phase 3"]
    assert "contrasts.pr49" in h["owners"]["PR 51"]["owns"] and "past_density" in h["owners"]["PR 53"]["receives"]
    assert "Linear Arbiter L0" in h["owners"]["Phase 3"]["receives"] and "duration" in h["owners"]["Phase 3"]["receives"]
    assert all(x["what"] and x["reading"] and x["owner"] for x in h["limitations"]) and len(h["framing"]) == 7
