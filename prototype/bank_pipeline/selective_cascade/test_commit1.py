"""PR 48 Commit 1: the decision contract's pin, its pure rules and the fit-free reference record. Kept beside the
package, outside the hashed tests/ root, so the PR 47 executed trees stay reconstructible (pr47_validation.history)."""
import numpy as np
import pytest

from feature_research import research_records as records
from feature_research.review_reliability import REVIEWERS, row_loss
from selective_cascade import contract as K
from selective_cascade import references as R


@pytest.fixture(scope="module")
def reg():
    return K.registration()


@pytest.fixture(scope="module")
def body(reg):
    return R.build(reg)


def test_registration_is_pinned(reg):
    assert records.content_digest({"registration": reg}) == K.SHA256
    assert reg["id"] == "pr48-decision-contract" and reg["version"] == "1.0.0"


def test_pin_refuses_an_edited_registration(monkeypatch, reg, tmp_path):
    import json
    edited = dict(reg, version="1.0.1")
    path = tmp_path / "decision_contract_v1.json"
    path.write_text(json.dumps(edited), encoding="utf-8")
    monkeypatch.setattr(K, "REGISTRATION", path)
    with pytest.raises(K.ContractError, match="pin"):
        K.registration()


def test_round_up_and_tolerance():
    assert K.round_up(0.951887 + 0.005, 0.001) == 0.957
    assert K.round_up(0.63, 0.01) == 0.63                     # exact multiples stay put
    assert K.round_up(0.6289694, 0.01) == 0.63
    assert K.tolerance(0.33, 7051) == 0.006


def test_achievement_levels_and_disposition():
    floors = dict(precision=0.33, npv=0.957, effective_recall=0.63)
    tol = dict(precision=0.006, npv=0.002)
    point = dict(precision=0.326, npv=0.9555, effective_recall=0.6299)
    levels = K.achievement(point, floors, tol)
    assert levels == dict(precision="near-feasible", npv="near-feasible", effective_recall="not met")
    assert K.constraint_disposition(levels) == "not met"                      # recall has no tolerance
    near = K.achievement(dict(point, effective_recall=0.64), floors, tol)
    assert K.constraint_disposition(near) == "inconclusive: near-feasible"     # never an unqualified pass
    exact = K.achievement(dict(precision=0.33, npv=0.957, effective_recall=0.63), floors, tol)
    assert K.constraint_disposition(exact) == "met"
    assert K.achievement(dict(precision=None, npv=0.96, effective_recall=0.7), floors, tol)["precision"] == "not met"
    assert not K.meets(dict(precision=0.33, npv=0.957, effective_recall=None), floors)


def test_matching_is_tie_preserving_and_conservative():
    curves = dict(reliability=[(0.700, 0.20), (0.712, 0.25), (0.800, 0.30)],
                  margin=[(0.706, 0.26), (0.709, 0.18)])
    m = K.match(curves, 0.708)
    assert m["status"] == "matched"
    # neighbours within 0.005: reliability above (0.712), margin below (0.706) and above (0.709); reliability
    # below (0.700) is 0.008 away and not attainable; the lowest-risk attainable neighbour is chosen
    assert m["comparator"] == dict(ordering="margin", side="above", coverage=0.709, risk=0.18,
                                   discrepancy=pytest.approx(0.001))
    assert len(m["neighbours"]) == 4
    rising = K.match(dict(o=[(0.70, 0.30), (0.71, 0.10)]), 0.705)             # risk falling with coverage
    assert rising["comparator"]["risk"] == 0.10
    exact = K.match(dict(o=[(0.70, 0.30), (0.71, 0.10)]), 0.70)
    assert (exact["comparator"]["coverage"], exact["comparator"]["risk"]) == (0.70, 0.30)   # 0.71 is outside
    gap = K.match(dict(o=[(0.60, 0.2), (0.75, 0.3)]), 0.70)                   # a tie group spans the window
    assert gap["status"] == "infeasible_match" and "comparator" not in gap


def test_concession_counts_whole_subscribers():
    assert K.floor_concession(2695, 0.63, 3697) == dict(points=pytest.approx(9.8729, abs=1e-4), subscribers=365)
    assert K.floor_concession(2695, 0.59, 3697)["subscribers"] == 513


def test_counts_from_rates_round_trip_and_refusal():
    c = dict(tp=2370, fp=4681, fn=590, tn=13371)
    rows, pos = 32033, 3697
    kept = sum(c.values())
    point = dict(coverage=kept / rows, precision=c["tp"] / (c["tp"] + c["fp"]),
                 npv=c["tn"] / (c["tn"] + c["fn"]), effective_recall=c["tp"] / pos)
    assert K.counts_from_rates(point, rows, pos) == c
    with pytest.raises(K.ContractError):
        K.counts_from_rates(dict(point, precision=point["precision"] * 1.001), rows, pos)


def test_whole_system_loss_matches_row_loss():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    d = rng.integers(0, 2, 500)
    review = rng.random(500) < 0.3
    keep = ~review
    c = dict(tp=int(np.sum(keep & (d == 1) & (y == 1))), fp=int(np.sum(keep & (d == 1) & (y == 0))),
             fn=int(np.sum(keep & (d == 0) & (y == 1))), tn=int(np.sum(keep & (d == 0) & (y == 0))))
    ap, an = int(np.sum(review & (y == 1))), int(np.sum(review & (y == 0)))
    for cost in K.COSTS:
        for rv in REVIEWERS.values():
            want = row_loss(y, d, review, cost=cost, reviewer=rv).mean()
            assert K.whole_system_loss(c, ap, an, 500, cost, rv) == pytest.approx(want, abs=1e-12)


def test_reference_record_reproduces_the_registration(reg, body):
    assert body["zero_fits"] is True and body["registration"] == K.SHA256
    assert len(body["claims"]) == 10
    for arm in K.ARMS:
        a = body["arms"][arm]
        assert a["constraints"]["final"] == reg["constraints"]["floors"][arm]
        assert all(v == "met" for v in a["reference"]["achievement"].values())
        assert a["reference"]["disposition"] == "met"
        assert a["constraints"]["npv"]["starting_attainment"]["inspected_range"] is None
        assert a["constraints"]["effective_recall"]["final_concession"]["points"] < 10
    assert body["arms"]["glass"]["reference"]["policy"] == "F.grid.margin@0.60x0.70"
    assert body["arms"]["opaque"]["router_state"]["activated"] == [False] * 5


def test_every_promised_boundary_is_authenticated(reg, body, monkeypatch):
    auth = body["authenticated"]
    assert len(auth["standalone_archives"]) == 10 and auth["population_archive"]
    assert "research_logs/pr45/stage4_comparison_v1.json" in auth["governing"]
    assert all(body["budget_checks"].values()) and len(body["budget_checks"]) == 11
    tampered = {**reg, "governing": {**reg["governing"], "amendment": {**reg["governing"]["amendment"],
                                                                       "canonical_sha256": "0" * 64}}}
    with pytest.raises(K.ContractError, match="amendment"):
        K.authenticate(tampered)
    arch = dict(reg["parents"]["row_archives"]["step5b_arrays"], **{"glass.curve.margin.cuts": "0" * 64})
    tampered = {**reg, "parents": {**reg["parents"], "row_archives": {**reg["parents"]["row_archives"],
                                                                      "step5b_arrays": arch}}}
    with pytest.raises(K.ContractError, match="row-archive"):
        K.authenticate(tampered)


def test_sealed_record_matches_recomputation(body):
    found = sorted(p.parent.name for p in K.ROOT.glob("c1_*/reference_comparisons.json"))
    if not found:
        pytest.skip("no Commit 1 reference record written yet")
    rec = records.read_run_record(found[-1], "reference_comparisons", root=K.ROOT)
    assert records.content_digest(body) == rec["content_sha256"]
