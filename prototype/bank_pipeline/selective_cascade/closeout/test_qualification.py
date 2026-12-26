"""Qualification is read from the committed records, and contradictory, missing or unexpected evidence is refused."""
import copy

import pytest

from selective_cascade import contract as K
from selective_cascade.closeout import qualification as Q
from selective_cascade.closeout import record as R
from selective_cascade.model_evidence import dependencies as D


@pytest.fixture(scope="module")
def committed():
    auth = R.authority()
    return auth, R.tracked(auth)


@pytest.fixture
def case(committed):
    auth, tr = committed
    keep = ("spec", "amendment", "refinement", "decisions")
    a = dict({k: auth[k] if k == "spec" else copy.deepcopy(auth[k]) for k in keep},
             commit2_locks=tr["GLASS-A0"]["digests"]["locks"])

    def make(policy):
        t = copy.deepcopy(tr[policy])
        if t["record"] is not None and "prototypes" in t["record"]:                   # keep the view and the record one object
            t["evaluation"] = t["record"]["prototypes"][policy]
        return t
    return a, make


def test_the_committed_records_establish_seven_non_qualifications(committed):
    _, tr = committed
    assert {p: t["qualification"]["code"] for p, t in tr.items()} == {
        "GLASS-A0": "infeasible", "G-1": "infeasible_S2", "G-2": "no_op_S3", "R-1": "scored", "OPAQUE-B0": "failed",
        "OPAQUE-A0": "failed", "A0-L": "infeasible_S2"}
    assert all(t["qualification"]["qualified"] is False for t in tr.values())


def put(path, value):
    def change(o, a):
        *head, last = path.split(".")
        for k in head:
            o = o[k]
        o[last] = value
    return change


def drop(path):
    def change(o, a):
        *head, last = path.split(".")
        for k in head:
            o = o[k]
        del o[last]
    return change


CONTRADICTIONS = [
    # contract 1.0.0 policies
    ("OPAQUE-B0", put("evaluation.disposition.code", "qualified"), "not a registered non-qualifying outcome"),
    ("OPAQUE-B0", put("evaluation.disposition.code", "pending required ablations"), "not a registered non-qualifying"),
    ("OPAQUE-A0", put("evaluation.disposition.criteria", ["R1"]), "does not follow from the recorded criteria"),
    ("OPAQUE-A0", put("evaluation.criteria.enrichment.met", True), "does not follow from the recorded criteria"),
    ("GLASS-A0", put("locks.status", "locked"), "disagree"),
    ("GLASS-A0", put("locks.folds.3.status", "locked"), "disagree"),
    ("GLASS-A0", put("evaluation.status", "locked"), "disagree"),
    ("GLASS-A0", lambda t, a: a["amendment"]["history"]["dispositions_under_1_0_0"].update({"GLASS-A0": "failed: x"}),
     "another final disposition"),
    ("OPAQUE-B0", put("digests.evaluation", "0" * 64), "not the record contract 1.1.0 binds"),
    # correction iterations
    ("G-1", put("outcome.outcome", "scored"), "not a registered non-qualifying outcome"),
    ("G-1", put("outcome.disposition", "qualified"), "rule, scoring and disposition disagree"),
    ("G-1", put("outcome.rule", "stopping.S3"), "rule, scoring and disposition disagree"),
    ("G-1", put("outcome.arm", "opaque"), "rule, scoring and disposition disagree"),
    ("A0-L", put("record.folds_infeasible", [0, 1]), "different infeasible folds"),
    ("A0-L", put("locks.folds.1.status", "locked"), "different infeasible folds"),
    ("A0-L", put("outcome.detail.run.locks", "0" * 64), "binds another run or lock record"),
    ("A0-L", put("outcome.detail.evaluation_record", "0" * 64), "binds another evaluation"),
    ("G-1", lambda t, a: a["decisions"]["glass"].update(qualified=True), "records a qualification"),
    ("A0-L", lambda t, a: a["decisions"]["opaque"].update(iteration1_outcome="scored"), "names another outcome"),
    ("G-2", put("outcome.detail.locks_equal_existing", False), "must be unscored and equal"),
    ("G-2", put("outcome.detail.commit2", "0" * 64), "must be unscored and equal"),
    # the refinement
    ("R-1", put("record.conditions.primary_claim_improved", True), "does not follow from its conditions"),
    ("R-1", put("record.qualification.qualified", True), "does not follow from its conditions"),
    ("R-1", put("record.dispositions.statistical_qualification", "qualified"), "does not follow from the evaluation"),
    ("R-1", put("outcome.qualified", True), "disagree on qualification"),
    ("R-1", put("locks.folds.2.status", "infeasible"), "outcome and its locks disagree"),
    ("R-1", lambda t, a: a["refinement"]["dispositions"].update(statistical_qualification="qualified"),
     "disagree on the primary claim"),
]
MISSING = [
    ("OPAQUE-B0", drop("evaluation.disposition"), "no disposition"),
    ("GLASS-A0", put("evaluation", None), "evaluation is missing"),
    ("GLASS-A0", put("locks", None), "lock record is missing"),
    ("GLASS-A0", drop("locks.folds.4"), "five folds"),
    ("G-1", put("outcome", None), "outcome record is missing"),
    ("G-1", drop("outcome.disposition"), "no disposition"),
    ("G-1", put("record", None), "different infeasible folds"),
    ("G-2", lambda t, a: a["decisions"].pop("glass"), "stopping decision is missing"),
    ("R-1", put("record", None), "evaluation is missing"),
    ("R-1", drop("record.conditions.support"), "incomplete qualification evidence"),
    ("R-1", drop("outcome.qualified"), "no qualified"),
]


@pytest.mark.parametrize("policy, change, message", CONTRADICTIONS + MISSING)
def test_contradictory_or_missing_evidence_is_refused(case, policy, change, message):
    a, make = case
    t = make(policy)
    assert Q.conclude(policy, t, a)["qualified"] is False                             # the committed evidence agrees
    change(t, a)
    with pytest.raises(K.ContractError, match=message):
        Q.conclude(policy, t, a)


def test_a_policy_that_did_qualify_is_reported_and_stops_the_selection(case):
    """A consistent qualifying record is not turned into a non-qualification: it is concluded, and the closeout refuses
    to keep the reference."""
    from selective_cascade import amendment as AM
    from selective_cascade import evaluation as E
    a, make = case
    t = make("R-1")
    ev = t["record"]
    ev["conditions"] = {k: True for k in ev["conditions"]}
    q = ev["qualification"] = t["outcome"]["detail"]["evaluation"]["qualification"] = AM.qualification(ev["conditions"],
                                                                                                         a["spec"])
    ev["dispositions"]["statistical_qualification"] = E.statistical_level("exact", ev["assessment"], q, True)
    t["outcome"]["qualified"] = True
    got = Q.conclude("R-1", t, a)
    assert got["qualified"] is True and got["statement"] == "qualified"
    policies = {"R-1": dict(arm="glass", qualification=got)}
    with pytest.raises(K.ContractError, match=r"\['R-1'\] qualified, so the corrected reference cannot be kept"):
        Q.selection(policies, dict(glass="reference"))


def test_the_selection_needs_a_conclusion_for_every_policy(committed):
    _, tr = committed
    policies = {p: dict(arm=D.POLICIES[p].arm, qualification=dict(t["qualification"])) for p, t in tr.items()}
    out = Q.selection(policies, dict(glass="g", opaque="o"))
    assert out["glass"]["qualified"] == [] and out["opaque"]["kept"] == "o"
    del policies["G-2"]["qualification"]["qualified"]
    with pytest.raises(K.ContractError, match="no conclusion"):
        Q.selection(policies, dict(glass="g", opaque="o"))


def test_designation_and_qualification_do_not_imply_each_other():
    no = dict(qualified=False, statement="failed: R1")
    d = R.dispositions("OPAQUE-B0", no, "unresolved_trade_off")
    assert d["phase3_designation"] == "designated" and d["statistical_qualification"] == "not qualified: failed: R1"
    d = R.dispositions("R-1", dict(qualified=True, statement="qualified"), "demonstrated_improvement")
    assert d["phase3_designation"] == "not designated" and d["statistical_qualification"].startswith("qualified")


def test_outcomes_are_read_only_through_the_verified_chains(monkeypatch):
    from selective_cascade import registry
    from selective_cascade.corrections import refinement

    def broken(*a, **k):
        raise registry.RegistryError("the chain does not verify")
    monkeypatch.setattr(registry.Registry, "verify", broken)
    with pytest.raises(registry.RegistryError):
        R.tracked()
    monkeypatch.undo()
    monkeypatch.setattr(refinement.Ledger, "find", lambda self, kind: None)
    with pytest.raises(K.ContractError, match="R-1: its outcome record is missing"):
        R.tracked()
