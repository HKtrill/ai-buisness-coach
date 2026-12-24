"""Synthetic tests of the registered candidate evaluation (selective_cascade.evaluation): status, the primary claim
against the sealed comparators, safeguards, stability, support, keyed predictive qualification, dispositions, and
the verified release inputs. No archive, fit or outer label is used."""
import numpy as np
import pytest

from selective_cascade import amendment as A
from selective_cascade import comparators as C
from selective_cascade import contract as K
from selective_cascade import curves as CV
from selective_cascade import evaluation as E
from selective_cascade import registry as R


@pytest.fixture(scope="module")
def spec():
    return A.specification()


def _rows(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < .15).astype(int)
    fold = np.repeat(np.arange(5), n // 5)
    return rng, y, fold


def _policy(rng, y, keep):
    """Correct calls on a random kept share; everything else abstains."""
    return np.where(rng.random(len(y)) < keep, y, -1)


def _comparators(comp, other=None):
    return dict(C_ref=dict(status="exact", actions=comp),
                C_std=other or dict(status="unavailable", actions=None))


def _outer(y, fold, comps, opaque=None):
    """outer_inputs' shape: the release's rows, labels and folds, and each arm's own comparators."""
    return dict(y=y, fold=fold, rows=np.arange(len(y), dtype=np.int64),
                comparators=dict(glass=comps, opaque=comps if opaque is None else opaque))


def _eval(arm, cand, y, fold, comps, spec, **kw):
    kw.setdefault("locks_feasible_every_fold", True)
    kw.setdefault("integrity_resolved", True)
    kw.setdefault("K_candidates", 2)
    return E.evaluate(arm, cand, rows=np.arange(len(y)), outer=_outer(y, fold, comps), spec=spec, **kw)


def test_support_flag():
    ok = C.point(40, 0, 0, 160, 300, 50)
    assert E.support_flag(ok)
    assert not E.support_flag(C.point(19, 0, 0, 160, 300, 50))            # < 20 retained positives
    assert not E.support_flag(C.point(40, 0, 0, 100, 300, 50))            # coverage < 0.5
    assert not E.support_flag(C.point(20, 0, 0, 200, 300, 50))            # positive retention < 0.5


def test_an_improved_exact_candidate_qualifies_predictively_only(spec):
    rng, y, fold = _rows()
    comp, cand = _policy(rng, y, .6), _policy(rng, y, .9)
    r = _eval("glass", cand, y, fold, _comparators(comp), spec)
    assert r["status"]["status"] == "exact" and r["assessment"]["claim"]["exact"] == ["C_ref"]
    assert r["qualification"]["qualified"] and r["dispositions"]["statistical_qualification"] == "qualified"
    assert r["contribution"].startswith("not established") and r["qualification"]["ablations_required"] is False
    assert r["dispositions"]["full_training"].startswith("eligible")
    assert r["dispositions"]["deployment_eligibility"].startswith("not conferred")
    assert r["m"] == 4 and r["selection_adjusted"]["level"] == pytest.approx(1 - .05 / 8)
    lo_primary = r["assessment"]["comparators"]["C_ref"]["contrast"]["interval"][0]
    assert r["selection_adjusted"]["intervals"]["C_ref"][0] <= lo_primary           # wider: descriptive only


def test_a_near_feasible_candidate_is_inconclusive_not_failed(spec):
    rng, y, fold = _rows(seed=1)
    comp = _policy(rng, y, .6)
    cand = _policy(rng, y, .95)
    neg = np.flatnonzero((y == 0) & (cand == 0))
    tp = int(((cand == 1) & (y == 1)).sum())
    cand[neg[:int(tp / .328 - tp)]] = 1                                    # precision about 0.328 (tolerance 0.006)
    r = _eval("glass", cand, y, fold, _comparators(comp), spec)
    assert r["status"]["status"] == "near_feasible" and not r["qualification"]["qualified"]
    assert r["dispositions"]["statistical_qualification"] == "inconclusive: near-feasible"
    assert "near_feasible" in r["assessment"]["comparators"]["C_ref"]["wording"]


def test_no_exact_comparator_unresolved_and_failed_dispositions(spec):
    rng, y, fold = _rows(seed=2)
    comp, cand = _policy(rng, y, .6), _policy(rng, y, .9)
    near = dict(C_ref=dict(status="near_feasible", actions=comp), C_std=dict(status="unavailable", actions=None))
    r = _eval("opaque", cand, y, fold, near, spec, K_candidates=3)
    assert r["dispositions"]["statistical_qualification"].startswith("inconclusive: no exact comparator")
    r = _eval("glass", cand, y, fold, _comparators(comp), spec, integrity_resolved=False)
    assert r["dispositions"]["statistical_qualification"] == "unresolved: incomplete"
    worse = _policy(rng, y, .75)                                          # meets every floor, less coverage
    r = _eval("glass", worse, y, fold, _comparators(cand), spec)
    assert r["status"]["status"] == "exact"
    assert r["dispositions"]["statistical_qualification"] == "failed: primary_claim_improved"
    assert r["dispositions"]["full_training"] == "not eligible"


def test_an_infeasible_candidate_is_never_scored(spec):
    rng, y, fold = _rows(seed=3)
    with pytest.raises(K.ContractError, match="infeasible"):
        _eval("glass", _policy(rng, y, .9), y, fold, _comparators(_policy(rng, y, .6)), spec,
              locks_feasible_every_fold=False)


def test_unstable_or_unsupported_candidates_do_not_qualify(spec):
    rng, y, fold = _rows(seed=4)
    comp = _policy(rng, y, .55)
    cand = _policy(rng, y, .95)
    cand[(fold == 0) & (rng.random(len(y)) < .5)] = -1                    # one fold far below the others
    r = _eval("glass", cand, y, fold, _comparators(comp), spec)
    assert r["stability"]["fold_coverage_sd"] > .05 and not r["conditions"]["stability"]
    assert not r["qualification"]["qualified"] and "stability" in r["qualification"]["blocking"]


# =========================================================================== the verified release inputs
def _release_registry(tmp_path, statuses=None, drop=None):
    (tmp_path / "a.py").write_bytes(b"x\n")
    reg = R.Registry(tmp_path / "reg", bank=tmp_path, git=lambda _: dict(head="0" * 40))
    reg.register("methodology", None, {}, inputs=["a.py"])
    reg.register("comparator_implementation", None, {})
    for a in C.ARMS:
        reg.register("comparator_locks", a, dict(arm=a))
    for a in C.ARMS:
        reg.register("hypothesis", f"{a}.iteration1", dict(id=a))
    n = 100
    arrays = dict(rows=np.arange(n, dtype=np.int64), fold=np.repeat(np.arange(5), 20).astype(np.int8))
    st = statuses or {a: dict(C_ref="exact", C_std="unavailable") for a in C.ARMS}
    for a in C.ARMS:
        for c in C.COMPARATORS:
            if st[a][c] != "unavailable" and (a, c) != drop:
                arrays[f"{a}.{c}.action"] = np.zeros(n, np.int8)
    reg.register("comparator_release", None, dict(statuses=st, binding=dict(seal_content="s" * 64),
                                                   exposure=dict(what="outer labels")), arrays=arrays)
    return reg, arrays


def test_outer_inputs_bind_the_release_and_the_seal(tmp_path, monkeypatch):
    reg, arrays = _release_registry(tmp_path)
    seal = dict(rows=arrays["rows"], fold=arrays["fold"], y=(np.arange(100) % 7 == 0).astype(np.int8))
    monkeypatch.setattr(CV, "bind", lambda *a, **k: dict(arrays=seal, content_sha256="s" * 64))
    got = E.outer_inputs(reg)
    assert got["y"].sum() == seal["y"].sum() and got["comparators"]["glass"]["C_std"]["actions"] is None
    monkeypatch.setattr(CV, "bind", lambda *a, **k: dict(arrays=dict(seal, rows=seal["rows"][::-1].copy()),
                                                       content_sha256="s" * 64))
    with pytest.raises(K.ContractError, match="rows or folds differ"):
        E.outer_inputs(reg)


def test_outer_inputs_refuse_a_status_without_its_arrays(tmp_path, monkeypatch):
    reg, arrays = _release_registry(tmp_path, drop=("opaque", "C_ref"))
    seal = dict(rows=arrays["rows"], fold=arrays["fold"], y=np.zeros(100, np.int8))
    monkeypatch.setattr(CV, "bind", lambda *a, **k: dict(arrays=seal, content_sha256="s" * 64))
    with pytest.raises(K.ContractError, match="disagree"):
        E.outer_inputs(reg)


def test_rows_and_arm_are_bound_to_the_release(spec):
    rng, y, fold = _rows(seed=5)
    comp, cand = _policy(rng, y, .6), _policy(rng, y, .9)
    outer = _outer(y, fold, _comparators(comp), opaque=dict(C_ref=dict(status="unavailable", actions=None),
                                                            C_std=dict(status="unavailable", actions=None)))
    kw = dict(spec=spec, locks_feasible_every_fold=True, integrity_resolved=True, K_candidates=2)
    with pytest.raises(K.ContractError, match="not the release's rows"):
        E.evaluate("glass", cand, rows=np.arange(len(y))[::-1], outer=outer, **kw)
    with pytest.raises(K.ContractError, match="not the release's rows"):
        E.evaluate("glass", cand[:-1], rows=np.arange(len(y) - 1), outer=outer, **kw)
    got = E.evaluate("opaque", cand, rows=np.arange(len(y)), outer=outer, **kw)        # its own comparators only
    assert got["assessment"]["claim"]["exact"] == []
    assert got["dispositions"]["statistical_qualification"].startswith("inconclusive: no exact comparator")
    assert E.evaluate("glass", cand, rows=np.arange(len(y)), outer=outer, **kw)["qualification"]["qualified"]


def test_a_materially_infeasible_candidate_fails_on_its_own_floors(spec):
    """Audit correction: with no exact comparator, an infeasible candidate was reported as 'inconclusive: no exact
    comparator'; its own floors decide first (primary_claim.candidate_not_met_exactly)."""
    rng, y, fold = _rows(seed=6)
    comp, low = _policy(rng, y, .6), _policy(rng, y, .5)                     # effective recall about 0.5 < 0.63
    near = dict(C_ref=dict(status="near_feasible", actions=comp), C_std=dict(status="unavailable", actions=None))
    r = _eval("glass", low, y, fold, near, spec)
    assert r["status"]["status"] == "materially_infeasible"
    assert r["dispositions"]["statistical_qualification"] == "failed: outer_floors_met_exactly"
    r = _eval("glass", low, y, fold, _comparators(comp), spec)
    assert r["dispositions"]["statistical_qualification"] == "failed: outer_floors_met_exactly"


def test_an_inconclusive_verdict_is_insufficient_evidence_not_failure(spec):
    rng, y, fold = _rows(n=2000, seed=7)
    comp, cand = _policy(rng, y, .9), _policy(rng, y, .9)                    # same keep rate, independent rows
    r = _eval("glass", cand, y, fold, _comparators(comp), spec)
    assert r["status"]["status"] == "exact"
    assert r["assessment"]["comparators"]["C_ref"]["contrast"]["verdict"] == "inconclusive"
    assert r["dispositions"]["statistical_qualification"] == "inconclusive: primary_claim_improved"


def _assessment(verdicts, exact=True):
    names = list(verdicts) if exact else []
    return dict(claim=dict(assessable=bool(names), exact=names),
                comparators={c: dict(contrast=dict(verdict=v)) for c, v in verdicts.items()})


def test_the_statistical_level_keeps_failed_inconclusive_and_unassessable_apart():
    lvl, q = E.statistical_level, lambda *b: dict(qualified=not b, blocking=list(b))
    inc = _assessment(dict(C_ref="inconclusive", C_std="improved"))
    assert lvl("exact", inc, q("primary_claim_improved"), True) == "inconclusive: primary_claim_improved"
    assert lvl("exact", inc, q("primary_claim_improved", "stability"), True) == "failed: stability"
    worse = _assessment(dict(C_ref="inconclusive", C_std="worse"))
    assert lvl("exact", worse, q("primary_claim_improved"), True) == "failed: primary_claim_improved"
    assert lvl("exact", _assessment(dict(C_ref="noninferior")), q("primary_claim_improved"), True) == \
        "failed: primary_claim_improved"
    none = _assessment(dict(C_ref="improved"), exact=False)
    assert lvl("exact", none, q("primary_claim_improved", "safeguards_met"), True) == \
        "inconclusive: no exact comparator (primary claim not assessable)"
    assert lvl("near_feasible", none, q("outer_floors_met_exactly", "primary_claim_improved", "safeguards_met"),
               True) == "inconclusive: near-feasible"
    assert lvl("near_feasible", none, q("outer_floors_met_exactly", "primary_claim_improved", "support"),
               True) == "failed: support"
    assert lvl("materially_infeasible", none, q("outer_floors_met_exactly", "primary_claim_improved"), True) == \
        "failed: outer_floors_met_exactly"
    assert lvl("exact", _assessment(dict(C_ref="improved")), q("safeguards_met"), True) == "failed: safeguards_met"
    assert lvl("exact", inc, q("primary_claim_improved"), False) == "unresolved: incomplete"
    assert lvl("exact", inc, q(), True) == "qualified"


class _Chain:
    def __init__(self, outcomes):
        self.outcomes = outcomes

    def all(self, kind):
        return self.outcomes if kind == "iteration_outcome" else []


def test_candidate_count_follows_the_registered_k_count(spec):
    assert spec["comparisons"]["multiplicity"]["k_count"]["at_registration"] == dict(glass=1, opaque=2)
    out = [dict(body=dict(arm="glass", scored=True, detail={})),
           dict(body=dict(arm="glass", scored="descriptive", detail={})),           # infeasible S2: counted
           dict(body=dict(arm="glass", scored=False, detail={})),                   # a no-op or failure: not
           dict(body=dict(arm="opaque", scored=True, detail=dict(candidates_scored=2)))]
    assert E.candidate_count(_Chain([]), "glass", spec) == 2
    assert E.candidate_count(_Chain(out), "glass", spec) == 4
    assert E.candidate_count(_Chain(out), "opaque", spec) == 5
    with pytest.raises(K.ContractError):
        E.candidate_count(_Chain(out), "opaque", spec, scoring=0)
