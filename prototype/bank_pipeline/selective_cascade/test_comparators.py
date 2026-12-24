"""Synthetic tests of the Step 4A fitting-locked comparators (selective_cascade.comparators): exact locks against
brute force, tie and threshold semantics, fail-closed alignment, statuses, the release gate and the registered
primary-claim decision. No archive, fit or outer label is used."""
import numpy as np
import pytest

from selective_cascade import amendment as A
from selective_cascade import comparators as C
from selective_cascade import contract as K
from selective_cascade import registry as R
from selective_cascade.step4a import brute_force_lock, synthetic

FLOORS = dict(precision=.40, npv=.93, effective_recall=.45)


@pytest.fixture(scope="module")
def spec():
    return A.specification()


@pytest.mark.parametrize("seed", range(16))
def test_lock_is_the_exact_optimum(seed):
    y, d, c = synthetic(260 + 20 * seed, seed, ties=6 + 4 * seed)
    got, want = C.lock_two_cut(y, d, c, FLOORS), brute_force_lock(y, d, c, FLOORS)
    assert (got["status"] == "locked") == (want is not None)
    if want is not None:
        assert (got["point"]["kept"], got["t_positive"], got["t_negative"]) == \
            (want["kept"], want["t_positive"], want["t_negative"])
        p = got["point"]
        assert p["precision"] >= .40 and p["npv"] >= .93 and p["effective_recall"] >= .45 and 2 * p["kept"] >= p["rows"]


def test_some_synthetic_locks_are_feasible():
    assert sum(C.lock_two_cut(*synthetic(300, s, ties=10 + s), FLOORS)["status"] == "locked" for s in range(16)) >= 8


def test_exact_floor_equality_is_feasible_and_one_row_short_is_not():
    # positive tie group: 40 TP + 60 FP (precision exactly 0.40), then one FP; negative group: 930 TN + 70 FN (0.93)
    y = np.r_[np.ones(40), np.zeros(60), np.zeros(1), np.zeros(930), np.ones(70)].astype(int)
    d = np.r_[np.ones(101), np.zeros(1000)].astype(int)
    c = np.r_[np.ones(100), [0.], np.ones(1000)]
    floors = dict(precision=.40, npv=.93, effective_recall=.3)
    lk = C.lock_two_cut(y, d, c, floors)
    assert lk["status"] == "locked" and lk["point"]["precision"] == .4 and lk["point"]["npv"] == .93
    assert lk["point"]["kept"] == 1100 and lk["t_positive"] == 1.0
    lk2 = C.lock_two_cut(y, d, c, dict(floors, npv=.9301))
    assert lk2["status"] == "infeasible" and lk2["reason"] == C.REASONS["negative"]


@pytest.mark.parametrize("floors, reason", [
    (dict(precision=1.0, npv=.5, effective_recall=.1), "positive"),
    (dict(precision=.1, npv=1.0, effective_recall=.1), "negative"),
    (dict(precision=.1, npv=.5, effective_recall=.99), "positive"),
])
def test_infeasibility_reasons(floors, reason):
    y, d, c = synthetic(400, 1)
    top_p = np.flatnonzero(d == 1)[np.argmax(c[d == 1])]
    top_n = np.flatnonzero(d == 0)[np.argmax(c[d == 0])]
    c = c.copy()
    c[top_p], c[top_n] = c.max() + 1, c.max() + 1               # a unique top row on each side
    y = y.copy()
    y[top_p], y[top_n] = 0, 1                                   # an FP leads the positives, an FN the negatives
    lk = C.lock_two_cut(y, d, c, floors)
    assert lk["status"] == "infeasible" and lk["reason"] == C.REASONS[reason]
    assert lk["report"]["positive"]["prefixes"] >= 1 and lk["report"]["negative"]["prefixes"] >= 1


def test_retained_class_and_coverage_conditions():
    y = np.array([1] * 15 + [0] * 200)                       # only 15 positives: < 20 retained positives always
    d = np.array([1] * 15 + [0] * 200)
    c = np.linspace(1, 0, 215)
    assert C.lock_two_cut(y, d, c, dict(precision=.1, npv=.5, effective_recall=.1))["reason"] == C.REASONS["retained"]
    y = np.r_[np.ones(30), np.zeros(170)].astype(int)
    d = np.r_[np.ones(30), np.zeros(170)].astype(int)
    c = np.r_[np.ones(30), np.linspace(.9, 0, 170)]
    y2 = y.copy()
    y2[30:100] = 1                                           # the top negatives are mostly positives: NPV cut deep
    lk = C.lock_two_cut(y2, d, c, dict(precision=.5, npv=.99, effective_recall=.2))
    assert lk["status"] == "infeasible" and lk["reason"] in (C.REASONS["coverage"], C.REASONS["negative"])


def test_whole_ties_and_none_cuts():
    d = np.array([1, 1, 1, 0, 0, 0])
    c = np.array([.5, .5, .2, .4, .4, .1])
    assert C.actions(d, c, .5, .4).tolist() == [1, 1, -1, 0, 0, -1]
    assert C.actions(d, c, None, None).tolist() == [-1] * 6
    assert C.actions(d, c, .2, .1).tolist() == [1, 1, 1, 0, 0, 0]


def test_choose_tie_chain():
    def res(kept, fp, fn, tp):
        return dict(status="locked", point=dict(kept=kept, fp=fp, fn=fn, tp=tp))
    order = ("reliability", "margin")
    assert C.choose(dict(reliability=res(10, 1, 1, 5), margin=res(11, 9, 9, 1)), order) == "margin"
    assert C.choose(dict(reliability=res(10, 2, 1, 5), margin=res(10, 1, 1, 5)), order) == "margin"
    assert C.choose(dict(reliability=res(10, 1, 1, 4), margin=res(10, 1, 1, 5)), order) == "margin"
    assert C.choose(dict(reliability=res(10, 1, 1, 5), margin=res(10, 1, 1, 5)), order) == "reliability"
    assert C.choose(dict(reliability=dict(status="infeasible"), margin=dict(status="infeasible")), order) is None


def _streams(seeds, infeasible=None):
    ys, streams = {}, {}
    for k in C.FOLDS:
        y, d, c = synthetic(400, seeds + k, ties=20)
        if k == infeasible:
            y = np.zeros_like(y)
            y[:3] = 1
        ys[k] = y
        streams[k] = dict(d=d, conf=dict(reliability=c, margin=np.round(c * 7) / 7))
    return ys, streams


def test_lock_comparator_locks_every_fold_or_is_unavailable():
    ys, st = _streams(40)
    rec, acts = C.lock_comparator(ys, st, C.C_REF_ORDERINGS, FLOORS)
    if rec["status"] == "locked":
        for k in C.FOLDS:
            assert C.action_point(ys[k], acts[k])["kept"] == rec["folds"][str(k)]["point"]["kept"]
    ys, st = _streams(40, infeasible=2)
    rec, acts = C.lock_comparator(ys, st, C.C_REF_ORDERINGS, FLOORS)
    assert rec["status"] == "unavailable" and "2" in rec["reason"] and 2 not in acts


def test_alignment_fails_closed():
    ids = np.array([5, 6, 7, 8])
    raw = np.array([.1, .2, np.nan, .4])
    take, ok = C.align(ids, raw, np.array([5, 6, 8]), np.array([1, 1, 2, 2]), 0)
    assert all(ok.values()) and take.tolist() == [0, 1, 3]
    assert not C.align(ids, raw, np.array([5, 9]), np.array([1, 1, 2, 2]), 0)[1]["present"]
    assert not C.align(ids, raw, np.array([5, 7]), np.array([1, 1, 2, 2]), 0)[1]["finite"]
    assert not C.align(np.array([5, 5, 6]), raw[:3], np.array([5]), np.array([1, 1, 2]), 0)[1]["unique"]
    assert not C.align(ids, raw, np.array([5]), np.array([0, 1, 2, 2]), 0)[1]["outside_block"]


def test_missing_or_inauthentic_archives_make_the_comparator_unavailable(monkeypatch, spec):
    def broken(inp, arm):
        raise K.ContractError("step4a_inner.npz is missing")

    def misaligned(inp, arm):
        return dict(aligned=False, reason="alignment failed in fold(s) 3", checks=[], binding={}, streams={},
                    cell="ebm_engineered", cut_scale="raw")
    monkeypatch.setattr(C, "c_ref_streams", broken)
    monkeypatch.setattr(C, "c_std_streams", misaligned)
    inp = dict(rows={k: np.arange(10) for k in C.FOLDS}, y={k: np.zeros(10, int) for k in C.FOLDS})
    body, arrays = C.lock_arm(inp, spec, "glass")
    assert body["comparators"]["C_ref"]["status"] == "unavailable" and "missing" in body["comparators"]["C_ref"]["reason"]
    assert body["comparators"]["C_std"]["status"] == "unavailable" and "fold(s) 3" in body["comparators"]["C_std"]["reason"]
    assert arrays == {} and body["estimator_fits"] == 0
    assert body["outer_access"]["outer_labels_used"] == 0 and body["outer_access"]["outer_rows_used"] == 0
    assert "structural" in body["outer_access"]


@pytest.mark.parametrize("pooled, want", [
    (dict(precision=.34, npv=.96, effective_recall=.64), "exact"),
    (dict(precision=.326, npv=.956, effective_recall=.64), "near_feasible"),
    (dict(precision=.32, npv=.96, effective_recall=.64), "materially_infeasible"),
    (dict(precision=.34, npv=.96, effective_recall=.62), "materially_infeasible"),
])
def test_status_rule(spec, pooled, want):
    floors = C.floors_of(spec, "glass")
    tol = spec["constraints"]["outer_achievement"]["tolerance"]["glass"]
    assert C.status_of(dict(status="locked"), pooled, floors, tol)["status"] == want
    assert C.status_of(dict(status="unavailable", reason="x"), None, floors, tol)["status"] == "unavailable"


def test_release_body_applies_each_folds_lock_to_its_own_block(spec):
    rng = np.random.default_rng(0)
    n = 1000
    fold = np.repeat(np.arange(5), n // 5)
    arrays = dict(rows=np.arange(n), y=(rng.random(n) < .2).astype(int), fold=fold)
    lock = dict(status="locked", folds={str(k): dict(ordering="margin", t_positive=.1 * k, t_negative=.5)
                                        for k in C.FOLDS})
    own = dict(status="locked", folds={str(k): dict(ordering="own", t_positive=.3, t_negative=.3) for k in C.FOLDS})
    for arm in C.ARMS:
        arrays[f"{arm}.native"] = (rng.random(n) < .3).astype(int)
        arrays[f"{arm}.conf.reliability"] = rng.random(n)
        arrays[f"{arm}.conf.margin"] = rng.random(n)
        arrays[f"{arm}.standalone.full"] = (rng.random(n) < .3).astype(int)
        arrays[f"{arm}.standalone.confidence"] = rng.random(n)
    locks = {a: dict(floors={k: str(v) for k, v in C.floors_of(spec, a).items()},
                     comparators=dict(C_ref=lock, C_std=own)) for a in C.ARMS}
    locks["opaque"]["comparators"]["C_std"] = dict(status="unavailable", reason="alignment failed in fold(s) 1")
    body, keep = C.release_body(spec, locks, arrays)
    a = keep["glass.C_ref.action"]
    for k in C.FOLDS:
        m = fold == k
        want = C.actions(arrays["glass.native"][m], arrays["glass.conf.margin"][m], .1 * k, .5)
        assert np.array_equal(a[m], want)
    assert body["opaque"]["C_std"]["status"] == "unavailable" and body["opaque"]["C_std"]["pooled"] is None
    assert body["glass"]["C_ref"]["status"] in A.STATUSES


def test_release_is_refused_before_both_hypotheses(tmp_path, spec):
    (tmp_path / "a.py").write_text("x\n")
    reg = R.Registry(tmp_path / "reg", bank=tmp_path, git=lambda _: dict(head="0" * 40))
    reg.register("methodology", None, {}, inputs=["a.py"])
    reg.register("comparator_implementation", None, {})
    for arm in C.ARMS:
        reg.register("comparator_locks", arm, dict(arm=arm))
    with pytest.raises(K.ContractError, match="hypothesis"):
        C.release(reg, spec)
    reg.register("hypothesis", "glass.iteration1", dict(id="G-1"))
    with pytest.raises(K.ContractError, match="hypothesis"):
        C.release(reg, spec)


def _contrast_data(extra_cov):
    rng = np.random.default_rng(5)
    n = 5000
    fold = np.repeat(np.arange(5), n // 5)
    y = (rng.random(n) < .15).astype(int)
    comp = np.where(rng.random(n) < .6, y, -1)
    cand = comp.copy()
    add = (comp == -1) & (rng.random(n) < extra_cov)
    cand[add] = y[add]
    return y, fold, cand, comp


def test_coverage_contrast_verdicts():
    y, fold, cand, comp = _contrast_data(.25)
    r = C.coverage_contrast(y, fold, cand, comp, m=4, margin=.01)
    assert r["verdict"] == "improved" and r["interval"][0] > .01 and r["positive_folds"] == 5 and r["replicates"] == 12000
    assert C.coverage_contrast(y, fold, comp, comp, m=4, margin=.01)["verdict"] == "comparable"
    assert C.coverage_contrast(y, fold, comp, cand, m=4, margin=.01)["verdict"] == "worse"
    y, fold, cand, comp = _contrast_data(.012)
    assert C.coverage_contrast(y, fold, cand, comp, m=4, margin=.01)["verdict"] in ("noninferior", "inconclusive",
                                                                                    "comparable")


def test_safeguards_and_the_intersection_union_decision(spec):
    y, fold, cand, comp = _contrast_data(.25)
    ok = dict(status="exact", actions=comp)
    unavailable = dict(status="unavailable", actions=None)
    res = C.assess("glass", "exact", cand, dict(C_ref=ok, C_std=unavailable), y, fold, 4, spec)
    assert res["claim"]["exact"] == ["C_ref"] and res["comparators"]["C_std"]["contrast"] is None
    assert res["primary_claim_met"] == res["safeguards"]["C_ref"]["all_met"]
    near = C.assess("glass", "near_feasible", cand, dict(C_ref=ok, C_std=unavailable), y, fold, 4, spec)
    assert near["primary_claim_met"] is False and near["comparators"]["C_ref"]["contrast"] is not None
    none = C.assess("glass", "exact", cand, dict(C_ref=dict(status="near_feasible", actions=comp), C_std=unavailable),
                    y, fold, 4, spec)
    assert none["primary_claim_met"] is False and none["claim"]["assessable"] is False
    worse = C.assess("glass", "exact", comp, dict(C_ref=dict(status="exact", actions=cand), C_std=unavailable),
                     y, fold, 4, spec)
    assert worse["primary_claim_met"] is False and worse["comparators"]["C_ref"]["contrast"]["verdict"] == "worse"


def test_safeguards_flag_a_class_retention_drop(spec):
    y = np.array([1] * 100 + [0] * 900)
    comp = np.where(np.arange(1000) < 900, y, -1)
    cand = comp.copy()
    cand[:10] = -1                                            # 10 of 100 positives deferred: retention drops 0.10
    g = C.safeguards(y, cand, comp, spec)
    assert g["met"]["class_retention"] is False and g["all_met"] is False


# =========================================================================== reporting: every status combination
@pytest.mark.parametrize("cand", A.STATUSES)
@pytest.mark.parametrize("comp", A.STATUSES)
def test_wording_never_claims_exact_floors_for_a_non_exact_candidate(spec, cand, comp):
    y, fold, ca, co = _contrast_data(.25)
    other = dict(status="unavailable", actions=None)
    res = C.assess("glass", cand, ca, dict(C_ref=dict(status=comp, actions=co), C_std=other), y, fold, 4, spec)
    text = res["comparators"]["C_ref"]["wording"]
    exact_claim = "both policies meet every floor exactly" in text
    assert exact_claim == (cand == "exact" and comp == "exact")
    pair = A.pairing(cand, comp, spec)
    assert (res["comparators"]["C_ref"]["contrast"] is not None) == pair["verdict_computed"]
    if cand == "unavailable":
        assert text.startswith("candidate unavailable") and res["comparators"]["C_ref"]["contrast"] is None
    elif cand != "exact":
        assert f"the candidate is {cand}" in text and "does not qualify" in text
    if res["comparators"]["C_ref"]["contrast"] is not None:
        assert text.startswith(res["comparators"]["C_ref"]["contrast"]["verdict"])
    assert res["primary_claim_met"] is False or (cand == "exact" and comp == "exact")


def test_a_near_feasible_candidate_against_an_exact_comparator_is_labelled(spec):
    y, fold, ca, co = _contrast_data(.25)
    res = C.assess("glass", "near_feasible", ca, dict(C_ref=dict(status="exact", actions=co),
                                                      C_std=dict(status="exact", actions=co)), y, fold, 4, spec)
    assert res["primary_claim_met"] is False
    for c in ("C_ref", "C_std"):
        w = res["comparators"][c]["wording"]
        assert "near_feasible" in w and "every floor exactly" in w and "does not meet" in w


# =========================================================================== sealed lock arrays
def _locked_arm(spec):
    ys, st = {}, {}
    for k in C.FOLDS:
        rng = np.random.default_rng(k)
        y = (rng.random(1500) < .2).astype(int)
        s = np.clip(np.where(y == 1, rng.normal(.72, .13, 1500), rng.normal(.28, .13, 1500)), 0, 1)
        ys[k], st[k] = y.astype(np.int8), dict(d=(s >= .5).astype(np.int8), conf=dict(
            reliability=np.round(np.abs(s - .5), 3), margin=np.round(np.abs(s - .5), 2), own=np.abs(s - .5)))
    inp = dict(rows={k: np.arange(1500, dtype=np.int64) + 10000 * k for k in C.FOLDS}, y=ys)
    stream = lambda i, arm: dict(streams=st, checks=[], aligned=True, reason=None, binding={}, cell="x",    # noqa
                                 cut_scale="raw")
    import unittest.mock as m
    with m.patch.object(C, "c_ref_streams", stream), m.patch.object(C, "c_std_streams", stream):
        return C.lock_arm(inp, spec, "glass")


def test_sealed_lock_arrays_must_agree_with_their_record(spec):
    body, arrays = _locked_arm(spec)
    assert body["comparators"]["C_ref"]["status"] == "locked"
    C.check_lock_arrays(body, arrays)
    a = arrays["C_ref.f2.action"].copy()
    a[np.flatnonzero(a != -1)[0]] = -1                                  # one issued call fewer
    with pytest.raises(K.ContractError, match="counts differ"):
        C.check_lock_arrays(body, dict(arrays, **{"C_ref.f2.action": a}))
    with pytest.raises(K.ContractError, match="missing"):
        C.check_lock_arrays(body, {k: v for k, v in arrays.items() if k != "C_std.f4.conf.own"})
    with pytest.raises(K.ContractError, match="sealed fitting rows"):
        C.check_lock_arrays(body, dict(arrays, **{"C_ref.f0.rows": arrays["C_ref.f0.rows"][::-1].copy()}))
    flipped = arrays["C_ref.f1.action"].copy()
    i = np.flatnonzero(flipped != -1)[0]
    flipped[i] = 1 - flipped[i]
    with pytest.raises(K.ContractError, match="inconsistent|counts differ"):
        C.check_lock_arrays(body, dict(arrays, **{"C_ref.f1.action": flipped}))
    unavailable = dict(body, comparators=dict(body["comparators"], C_std=dict(status="unavailable", reason="x")))
    with pytest.raises(K.ContractError, match="unavailable comparator has sealed arrays"):
        C.check_lock_arrays(unavailable, arrays)
