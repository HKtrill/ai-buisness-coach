"""The field-level contracts against the sealed comparison functions that define them. Everything runs on made-up arrays."""
import numpy as np
import pytest

from cascade_workbench import contracts as C

ULP = np.nextafter(.4, 1) - .4
N = 6
ROWS = np.array([11, 12, 13, 14, 15, 16])
CUTS = dict(stage1=.4, stage3=.4)


def columns(comparison):
    """One made-up output with every kind of field the comparison knows."""
    rng = np.random.default_rng(3)
    f = lambda: rng.random(N) * .2 + .5
    out = dict(rows=ROWS, stage1_proba=f(), stage1_flag=np.ones(N, bool), stage2_pred=np.array([0, 1, -1, 0, 1, -1]), stage2_confidence=f(),
               stage2_decision=np.array(["pass1", "pass2", "uncertain"] * 2), stage3_raw=f(), stage3_calibrated=f(), stage3_flag=np.ones(N, bool),
               stage3_margin=f())
    if comparison in ("request", "outer", "serial", "other_batch"):
        out.update(router_base_rate=np.full(N, .11), router_score=f())
    if comparison == "request":
        out.pop("rows")
    if comparison in ("outer", "same_batch", "serial", "other_batch"):
        out.update({"R.score": f(), "R.u": f(), "R.cut": np.full(N, .5), "R.confidence": f(), "R.decision": np.ones(N, np.int8), "B.score": f(),
                    "action": np.ones(N, np.int8), "policy.primary.eta": f(), "policy.primary.review": np.zeros(N, np.int8)})
    if comparison in ("outer", "serial", "other_batch"):
        out.update(features1=rng.random((N, 3)), features3=np.where(rng.random((N, 4)) < .2, np.nan, 1.5), history1=np.arange(N), fallback1=np.zeros(
            (N, 2), bool), ebm_terms=rng.random((N, 4)), formula_terms=rng.random((N, 3)), rf_p1=f(), rf_p2=np.r_[np.nan, f()[1:]], rule=np.arange(N))
    return out


def moved(values, by):
    """``values`` with the first one changed: a float by ``by``, or by one rounding step if that is None."""
    out = np.array(values, copy=True)
    if out.dtype.kind == "f":
        at = tuple(np.argwhere(np.isfinite(out))[0])
        out[at] = np.nextafter(out[at], 9) if by is None else out[at] + by
    elif out.dtype.kind == "U":
        out[0] = "pass2"
    elif out.dtype.kind == "b":
        out.reshape(-1)[0] ^= True
    else:
        out[0] += 1
    return out


def status(fields, name):
    return next(f for f in fields if f["field"] == name)


SEALED = ("request", "outer", "same_batch", "fixture_upstream", "serial", "other_batch")


@pytest.mark.parametrize("comparison", SEALED)
def test_equal_arrays_are_exact_and_the_sealed_function_agrees(comparison):
    out = columns(comparison)
    fields = C.compare(comparison, out, {k: v.copy() for k, v in out.items()}, ROWS, cuts=CUTS)
    assert C.verdict(fields) == C.EXACT and all(f["digest_equal"] and f["differing"] == 0 for f in fields)
    assert C.registered(comparison, out, out, cuts=CUTS)["passed"] is True
    out = columns("request")
    assert C.registered("identity", out, out) is None and "fidelity" in C.registered("request", out, out, cuts=CUTS)["reader"]


@pytest.mark.parametrize("comparison", SEALED)
@pytest.mark.parametrize("by", [None, 4e-10, 4e-9])
def test_every_field_is_judged_as_the_sealed_function_judges_it(comparison, by):
    """One field moves at a time. The field-level verdict must be the sealed function's, for a rounding error, inside and outside 1e-9."""
    out, seen = columns(comparison), set()
    for name in out:
        fresh = dict(out, **{name: moved(out[name], by)})
        fields = C.compare(comparison, out, fresh, ROWS, cuts=CUTS)
        passed = C.verdict(fields) in (C.EXACT, C.QUALIFIED)
        assert passed == C.registered(comparison, out, fresh, cuts=CUTS)["passed"], (comparison, name, by)
        f = status(fields, name)
        assert f["differing"] == 1 and not f["digest_equal"] and f["row_ids"], name
        seen.add((out[name].dtype.kind == "f", f["status"]))
        if comparison == "serial" or out[name].dtype.kind != "f":
            assert f["status"] == C.FAILED, name
    assert (False, C.FAILED) in seen
    if comparison != "serial":
        assert (True, C.FAILED if by == 4e-9 else C.QUALIFIED) in seen


@pytest.mark.parametrize("comparison, name", [
    ("outer", "features1"), ("outer", "features3"), ("outer", "R.cut"), ("same_batch", "R.score"), ("same_batch", "R.cut"), ("same_batch", "B.score"),
    ("same_batch", "policy.primary.eta"), ("serial", "rf_p1"), ("serial", "ebm_terms"), ("serial", "R.score"), ("other_batch", "ebm_terms"),
    ("other_batch", "features1"), ("other_batch", "rf_p1"), ("other_batch", "router_score"), ("fixture_upstream", "stage2_confidence")])
def test_an_exact_float_fails_at_one_rounding_step(comparison, name):
    x = np.array([.4, .5])
    f = C.field(comparison, name, x, np.array([.4 + ULP, .5]), ROWS[:2])
    assert (f["status"], f["rule"], f["beyond"], f["row_ids"]) == (C.FAILED, "exact", 1, [11]) and 0 < f["largest"] < 1e-16


@pytest.mark.parametrize("comparison, name, limit", [
    ("request", "stage1_proba", 1e-9), ("outer", "R.score", 1e-9), ("outer", "ebm_terms", 1e-9), ("same_batch", "stage1_proba", 1e-9),
    ("other_batch", "R.score", 1e-9), ("aggregate", "coverage", 1e-12), ("residual", "additive", 1e-9)])
def test_a_tolerance_holds_just_inside_and_breaks_just_outside(comparison, name, limit):
    zero = np.zeros(3)
    inside, outside = (C.field(comparison, name, zero, np.array([0, x, 0])) for x in (np.nextafter(limit, 0), np.nextafter(limit, 1)))
    assert (inside["status"], inside["beyond"], inside["differing"], inside["digest_equal"]) == (C.QUALIFIED, 0, 1, False)
    assert (outside["status"], outside["beyond"], outside["largest"] > limit) == (C.FAILED, 1, True)
    assert C.field(comparison, name, zero, np.array([0, limit, 0]))["status"] == C.QUALIFIED


def test_one_field_has_different_rules_in_different_comparisons():
    kinds = {c: C.rule(c, "R.score", np.zeros(1)).kind for c in ("outer", "same_batch", "serial", "other_batch")}
    assert kinds == dict(outer="tolerance", same_batch="exact", serial="exact", other_batch="tolerance")
    assert {c: C.rule(c, "ebm_terms", np.zeros(1)).kind for c in ("outer", "serial", "other_batch")} == dict(
        outer="tolerance", serial="exact", other_batch="exact")
    with pytest.raises(ValueError):
        C.rule("anything", "R.score", np.zeros(1))


def test_nan_equals_nan_and_nothing_else():
    x = np.array([np.nan, .5])
    assert C.field("serial", "rf_p2", x, x.copy())["status"] == C.EXACT
    for other in ([.5, .5], [np.nan, np.nan]):
        f = C.field("outer", "R.score", x, np.array(other))
        assert f["status"] == C.FAILED and f["beyond"] == 1
    assert C.field("outer", "R.score", np.array([np.inf]), np.array([1.]))["status"] == C.FAILED


def test_equal_values_with_other_bytes_are_not_called_exact():
    f = C.field("serial", "R.score", np.array([0., 1.]), np.array([-0., 1.]))
    assert (f["status"], f["differing"], f["digest_equal"]) == (C.QUALIFIED, 0, False) and "signed zero" in f["reason"]
    odd = np.array([np.frombuffer(np.uint64(0x7ff8000000000001).tobytes())[0]])
    assert "NaN payload" in C.field("serial", "R.score", np.array([np.nan]), odd)["reason"]


def test_another_storage_type_of_the_same_values_is_noted_and_exact():
    f = C.field("identity", "actions", np.array([0, 1, -1], np.int8), np.array([0, 1, -1]))
    assert f["status"] == C.EXACT and f["storage"] == "int8 stored, int64 recomputed"
    f = C.field("outer", "stage2_decision", np.array(["pass1", "uncertain"]), np.array(["pass1", "uncertain"], object))
    assert f["status"] == C.EXACT and f["digest_equal"]


@pytest.mark.parametrize("change", ["missing", "unexpected", "shape", "text", "type"])
def test_a_wrong_set_of_columns_is_reported(change):
    out = columns("outer")
    fresh = dict(out)
    if change == "missing":
        fresh.pop("R.score")
    elif change == "unexpected":
        fresh["extra"] = np.zeros(N)
    elif change == "shape":
        fresh["features1"] = out["features1"][:, :2]
    elif change == "text":
        fresh["stage2_decision"] = np.array(["pass1"] * N)
    else:
        fresh["R.score"] = np.array(["a"] * N)
    fields = C.compare("outer", out, fresh, ROWS)
    want = C.MISSING if change == "missing" else C.FAILED
    assert C.verdict(fields) == want and not C.registered("outer", out, fresh)["passed"]


def flags(distance, where="stage1_proba", flag="stage1_flag"):
    out = columns("request")
    out[where] = np.r_[.4 + distance, out[where][1:]]
    fresh = dict(out, **{flag: np.r_[False, out[flag][1:]]})
    return out, fresh


@pytest.mark.parametrize("score, flag", [("stage1_proba", "stage1_flag"), ("stage3_raw", "stage3_flag")])
def test_a_flag_may_differ_only_at_its_own_cut_in_a_request(score, flag):
    out, fresh = flags(6e-10, score, flag)
    f = status(C.compare("request", out, fresh, ROWS, cuts=CUTS), flag)
    assert (f["status"], f["differing"], f["beyond"]) == (C.QUALIFIED, 1, 0)
    assert f["at_the_cut"]["cut"] == .4 and f["at_the_cut"]["score"] == score
    assert [r["row"] for r in f["at_the_cut"]["rows"]] == [11] and f["at_the_cut"]["rows"][0]["distance"] < 1e-9
    assert C.registered("request", out, fresh, cuts=CUTS)["passed"]
    out, fresh = flags(2e-9, score, flag)
    assert status(C.compare("request", out, fresh, ROWS, cuts=CUTS), flag)["status"] == C.FAILED
    assert not C.registered("request", out, fresh, cuts=CUTS)["passed"]


def test_the_cut_exception_reaches_no_other_field_or_comparison():
    out, fresh = flags(6e-10)
    assert status(C.compare("outer", out, fresh, ROWS), "stage1_flag")["status"] == C.FAILED
    assert status(C.compare("same_batch", out, fresh, ROWS), "stage1_flag")["status"] == C.FAILED
    out = columns("request")
    fresh = dict(out, stage2_pred=moved(out["stage2_pred"], 0))
    assert status(C.compare("request", out, fresh, ROWS, cuts=CUTS), "stage2_pred")["status"] == C.FAILED


def test_the_listed_rows_are_the_worst_ones_and_few():
    x = np.zeros(20)
    f = C.field("outer", "R.score", x, np.arange(20) * 1e-11, np.arange(100, 120))
    assert f["row_ids"] == [119, 118, 117, 116, 115] and f["differing"] == 19 and len(str(f)) < 900


def test_a_record_cannot_state_what_its_numbers_do_not_support():
    good = C.field("outer", "R.score", np.zeros(3), np.array([0, 5e-10, 0]))
    exact = C.field("serial", "R.score", np.zeros(3), np.zeros(3))
    assert not C.recheck(good, "outer") and not C.recheck(exact, "serial")
    for change in (dict(status=C.EXACT), dict(largest=1e-3), dict(beyond=1), dict(tolerance=1.), dict(rule="flag"), dict(status="fine")):
        assert C.recheck(dict(good, **change), "outer"), change
    assert C.recheck(good, "same_batch") and C.recheck(dict(exact, observed_digest="other"), "serial") and C.recheck(dict(exact, differing=1), "serial")


def test_moving_a_field_to_another_rule_changes_the_contract(monkeypatch):
    from selective_cascade.completion import replay as E
    before = C.described()
    assert before["rules"]["outer"]["features1"][0] == "exact" and before["rules"]["request"]["stage1_flag"] == ["flag", 1e-9, "stage1_proba"]
    monkeypatch.setattr(E, "EXACT_FLOATS", ("history", "fallback", "R.cut"))
    assert C.described() != before


def test_retraining_agreement_is_reported_apart_and_decides_nothing():
    r = C.retraining({}, "PR 49 Step 2B")
    assert r["decides_the_gate"] is False and all(s == dict(status="not measured") for s in r["stages"].values())
    f = C.field("outer", "stage1_proba", np.zeros(2), np.ones(2))
    r = C.retraining(dict(stage1=[f]), "a later refit")
    assert r["stages"]["stage1"]["status"] == "measured" and r["stages"]["stage1"]["equal"] == 0 and r["stages"]["stage4"]["status"] == "not measured"
    with pytest.raises(ValueError):
        C.retraining(dict(stage9=[]), "x")
