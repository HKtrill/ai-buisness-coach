"""PR 48's compute and its unopened branches, from the committed records: what adds up, and what must stop the record."""
import copy

import pytest

from selective_cascade import contract as K
from selective_cascade.closeout import accounting as A
from selective_cascade.closeout import record as R
from selective_cascade.model_evidence import dependencies as D

SPEC = R.specification()


@pytest.fixture(scope="module")
def committed():
    return R.tracked()


@pytest.fixture
def tr(committed):
    return copy.deepcopy(committed)


def test_every_charge_adds_up_and_stays_inside_its_registered_ceiling(committed):
    led = A.ledger(committed, SPEC)
    assert led["attempts"] == dict(total=35, failed=0, repeated=0)
    assert {p: (c["allocation"], c["fits"], c["seconds"]) for p, c in led["policies"].items()} == {
        "GLASS-A0": (A.FIRST, 5, 1363.4), "G-1": (A.ONE, 5, 1416.1), "G-2": (A.TWO, 5, 1364.9),
        "R-1": (A.REFINEMENT, 5, 2356.1), "OPAQUE-B0": (A.FIRST, 5, 31.4), "OPAQUE-A0": (A.FIRST, 5, 1089.9),
        "A0-L": (A.ONE, 5, 1147.1)}
    assert {p: c["estimators"] for p, c in led["policies"].items() if "estimators" in c} == {
        "OPAQUE-B0": 40, "OPAQUE-A0": 185, "A0-L": 185}
    assert {p: c["cbc"]["phases"] for p, c in led["policies"].items() if c["cbc"]} == {
        "GLASS-A0": 56, "G-1": 58, "G-2": 59, "R-1": 70}
    for arm in led["arms"].values():
        for x in arm["allocations"].values():
            assert x["seconds"] <= x["seconds_ceiling"] and x["configurations"] <= x["configuration_ceiling"]
    shared = led["arms"]["opaque"]["allocations"][A.FIRST]                  # B0 and A0 share one allocation
    assert shared["policies"] == ["OPAQUE-B0", "OPAQUE-A0"] and shared["seconds"] == pytest.approx(1121.3, abs=.1)


def test_the_ceilings_are_the_registered_ones_and_no_amendment_raised_them():
    from selective_cascade import contract
    first = contract.registration()["budgets"]                               # contract 1.0.0, Commit 1
    now = SPEC["budgets"]
    assert all(now[k] == first[k] for k in ("reserved", "discretionary_per_iteration", "units", "measurement", "optuna"))
    assert A.allowance("GLASS-A0", SPEC) == dict(configurations=1, two_pass_fits=10, seconds=16200)
    assert A.allowance("G-1", SPEC) == A.allowance("G-2", SPEC) == dict(configurations=2, two_pass_fits=10, seconds=16200)
    assert A.allowance("R-1", SPEC) == dict(configurations=1, two_pass_fits=10, seconds=16200)
    assert A.allowance("OPAQUE-B0", SPEC) == dict(configurations=2, estimators=60, seconds=3600)
    assert A.allowance("OPAQUE-A0", SPEC) == dict(configurations=2, estimators=200, seconds=3600)
    assert A.allowance("A0-L", SPEC) == dict(configurations=4, estimators=200, seconds=3600)


def test_both_cycles_are_closed_by_their_own_records(committed):
    closed = A.ledger(committed, SPEC)["closed"]
    assert (closed["glass"]["iterations_used"], closed["opaque"]["iterations_used"]) == (2, 1)
    assert closed["glass"]["second_iteration"].startswith("opened") and closed["opaque"]["second_iteration"].startswith("not opened")


def _set(path, value):
    def act(tr):
        *head, last = path
        x = tr
        for k in head:
            x = x[k]
        x[last] = value
    return act


LEDGER = ("GLASS-A0", "locks", "ledger")


@pytest.mark.parametrize("change, reason", [
    (_set((*LEDGER, "charges", 0, "seconds"), 5.), "do not add up"),
    (lambda tr: tr["GLASS-A0"]["locks"]["ledger"]["charges"].pop(), "do not add up"),
    (_set(("OPAQUE-A0", "locks", "ledger", "charges", 7, "estimators"), 30), "do not add up"),
    (_set(("G-1", "locks", "ceiling", "budget", "seconds"), 32400), "not the registered one"),
    (_set(("R-1", "locks", "ceiling", "budget", "two_pass_fits"), 20), "not the registered one"),
    (_set(("OPAQUE-B0", "locks", "ceiling", "budget", "estimators", "OPAQUE-B0", "ceiling"), 80), "not the registered one"),
    (_set(("G-2", "locks", "ceiling", "exceeded"), "seconds"), "a ceiling was reached"),
    (_set(("G-1", "locks", "folds", "2", "cbc", "phases", 0, "state"), "feasible_unproven"), "without a proof"),
    (_set(("G-1", "outcome", "charged", "fits"), 4), "charge different amounts"),
    (_set(("A0-L", "outcome", "charged", "seconds"), 900.), "charge different amounts"),
    (_set(("G-2", "outcome", "iteration"), 1), "another iteration"),
    (_set(("R-1", "outcome", "consumes_iteration"), True), "another iteration"),
    (_set(("OPAQUE-B0", "evaluation", "cost", "estimators"), 48), "reports another cost"),
    (_set(("OPAQUE-B0", "second_iteration", "decision"), "opened: iteration-2 hypothesis sealed"), "second iteration"),
    (_set(("GLASS-A0", "second_iteration", "qualified"), True), "second iteration")])
def test_a_record_that_does_not_add_up_or_names_another_ceiling_stops(tr, change, reason):
    change(tr)
    with pytest.raises(K.ContractError, match=reason):
        A.ledger(tr, SPEC)


def test_a_further_configuration_or_search_trial_in_the_ledger_stops(tr):
    led = tr["GLASS-A0"]["locks"]["ledger"]
    led["charges"].append(dict(attempt=1, node="trial_1", outcome="completed", seconds=10.))
    led["two_pass_fits"], led["seconds"] = 6, led["seconds"] + 10
    with pytest.raises(K.ContractError, match="not one fit of one configuration"):
        A.ledger(tr, SPEC)


def test_an_overspent_allocation_stops_even_when_the_record_claims_no_ceiling_was_reached(tr):
    led = tr["GLASS-A0"]["locks"]["ledger"]
    led["charges"][0]["seconds"] += 20000
    led["seconds"] += 20000
    with pytest.raises(K.ContractError, match="exceeds its registered ceiling"):
        A.ledger(tr, SPEC)


def test_a_failed_attempt_is_counted_and_charged(tr):
    led = tr["GLASS-A0"]["locks"]["ledger"]
    led["charges"].append(dict(attempt=2, node="fit_f4", outcome="interrupted", seconds=30.))
    led["two_pass_fits"], led["seconds"] = 6, led["seconds"] + 30
    got = A.charges("GLASS-A0", tr["GLASS-A0"]["locks"], SPEC)
    assert (got["fits"], got["completed"], got["failed"], got["repeated"]) == (6, 5, 1, 1) and got["seconds"] == 1393.4


def test_every_branch_was_closed_by_its_own_negative_screen(committed):
    got = A.branches(committed)
    assert set(got) == {"GLASS-B", "OPAQUE-C", "feature-conditioned abstention"}
    assert {x["record"] for x in got["feature-conditioned abstention"]["screens"].values()} == {10, 11, 12}
    assert got["feature-conditioned abstention"]["not_assessable"] == {"GLASS-A0": ["3"]}
    assert set(got["OPAQUE-C"]["screens"]) == {"OPAQUE-B0", "OPAQUE-A0"}


@pytest.mark.parametrize("policy, item, gate, reason", [
    ("GLASS-A0", "e3", "positive", "GLASS-B"), ("OPAQUE-A0", "e3", "not assessable", "OPAQUE-C"),
    ("OPAQUE-B0", "feature", "positive", "feature-conditioned")])
def test_a_screen_that_is_not_negative_cannot_leave_its_branch_silently_unopened(tr, policy, item, gate, reason):
    tr[policy]["screens"]["body"][item]["gate"] = gate
    with pytest.raises(K.ContractError, match=reason):
        A.branches(tr)


def test_a_missing_screen_stops(tr):
    tr["OPAQUE-B0"]["screens"] = None
    with pytest.raises(K.ContractError, match="missing or unexpected"):
        A.branches(tr)


def test_the_allocations_name_every_executed_policy():
    assert set(A.ALLOCATION) == set(D.POLICIES)
