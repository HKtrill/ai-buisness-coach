"""PR 48 Commit 4, Step 4A: pr48-decision-contract 1.1.0 (the amendment, its reader and pin). Fit-free and read-only.
Kept beside the package, outside the hashed tests/ root, so the PR 47 executed trees stay reconstructible."""
import builtins
import copy
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from feature_research import research_records as records
from selective_cascade import amendment as A
from selective_cascade import amendment_pin
from selective_cascade import contract as K
from selective_cascade import pin as base_pin

BASE_DIGEST = "8713035028ddb812e934261496fd32425c3c395dfa477ed9ede6e49fd138c8df"
PACKAGE = Path(A.__file__).resolve().parent
#: The Commit 1-3 runs whose recorded code identities must keep matching the tree.
HISTORICAL_RUNS = (("c1_20261219_171459", "reference_comparisons"), ("c2_20261220_004101", "plan"),
                   ("c2_20261220_005121", "plan"), ("c3_20261220_132028", "plan"))


@pytest.fixture(scope="module")
def triple():
    return A.read()


@pytest.fixture(scope="module")
def value(triple):
    return triple[0]


@pytest.fixture(scope="module")
def base(triple):
    return triple[1]


@pytest.fixture(scope="module")
def spec(triple):
    return triple[2]


def _raw():
    return json.loads(A.AMENDMENT.read_text(encoding="utf-8"))


def _write(tmp_path, obj, name="amendment.json"):
    path = tmp_path / name
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _change(v, path):
    return next(c for c in v["changes"] if c["path"] == path)


def _addition(v, path):
    return next(a for a in v["additions"] if a["path"] == path)


# =========================================================================== the original contract
def test_original_contract_authenticates_independently(base):
    body = json.loads(K.REGISTRATION.read_text(encoding="utf-8"))
    assert records.content_digest({"registration": body}) == base_pin.SHA256 == BASE_DIGEST
    assert A.same(body, base) and A.same(K.registration(), base)
    assert base["id"] == "pr48-decision-contract" and base["version"] == "1.0.0"
    assert A.sha256_lf(K.REGISTRATION) == _raw()["amendment"]["amends"]["file_sha256_lf"]


def test_original_contract_full_authentication():
    value, base, spec = A.read(full=True)                       # contract.authenticate: every governing file and parent
    assert base["version"] == "1.0.0" and spec["version"] == "1.1.0"


def test_an_edited_original_contract_is_refused(monkeypatch, tmp_path, value):
    edited = dict(json.loads(K.REGISTRATION.read_text(encoding="utf-8")), status="edited")
    path = tmp_path / "decision_contract_v1.json"
    path.write_text(json.dumps(edited, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setattr(K, "REGISTRATION", path)
    with pytest.raises(A.AmendmentError, match="pin"):
        A.authenticate_base(value)


def test_the_original_contract_is_bound_by_bytes_except_line_endings(monkeypatch, tmp_path, value):
    raw = K.REGISTRATION.read_bytes().replace(b"\r\n", b"\n")
    crlf = tmp_path / "crlf" / "decision_contract_v1.json"
    crlf.parent.mkdir()
    crlf.write_bytes(raw.replace(b"\n", b"\r\n"))                # a Windows checkout without .gitattributes
    monkeypatch.setattr(K, "REGISTRATION", crlf)
    assert A.authenticate_base(value)["version"] == "1.0.0"
    reformatted = tmp_path / "decision_contract_v1.json"         # same content, other bytes: refused
    reformatted.write_text(json.dumps(json.loads(raw), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setattr(K, "REGISTRATION", reformatted)
    with pytest.raises(A.AmendmentError, match="bytes differ"):
        A.authenticate_base(value)


def test_a_wrong_original_binding_is_refused(value, base):
    bad = copy.deepcopy(value)
    bad["amendment"]["amends"]["canonical_sha256"] = "0" * 64
    with pytest.raises(A.AmendmentError, match="1.0.0"):
        A.check(bad, base)
    bad = copy.deepcopy(value)
    bad["amendment"]["amends"]["version"] = "1.0.1"
    with pytest.raises(A.AmendmentError, match="does not name"):
        A.check(bad, base)


# =========================================================================== the amendment's identity and pin
def test_amendment_is_pinned_under_the_registration_convention(value):
    raw = _raw()
    assert A.canonical(raw) == amendment_pin.SHA256 == records.content_digest({"registration": raw})
    assert re.fullmatch(r"[0-9a-f]{64}", amendment_pin.SHA256)
    assert value["id"] == "pr48-decision-contract" and value["version"] == "1.1.0"
    assert value["amendment"]["amends"] == dict(
        id="pr48-decision-contract", version="1.0.0", path="research_logs/pr48/decision_contract_v1.json",
        canonical_sha256=BASE_DIGEST, file_sha256_lf=A.sha256_lf(K.REGISTRATION),
        convention=value["amendment"]["amends"]["convention"])
    pinfile = (PACKAGE / "amendment_pin.py").read_text(encoding="utf-8")
    assert pinfile == f'SHA256 = "{amendment_pin.SHA256}"\n'


def test_the_canonical_digest_ignores_formatting_only(tmp_path):
    raw = _raw()
    compact = tmp_path / "compact.json"
    compact.write_text(json.dumps(raw, separators=(",", ":")), encoding="utf-8")
    assert A.read(compact)[0]["version"] == "1.1.0"              # formatting is not content


@pytest.mark.parametrize("edit", ["reason", "value", "evidence", "history"])
def test_a_tampered_amendment_is_refused(tmp_path, edit):
    raw = _raw()
    if edit == "reason":
        raw["changes"][3]["reason"] += " (edited)"
    elif edit == "value":
        _addition(raw, "primary_claim")["value"]["margin"] = 0.02
    elif edit == "evidence":
        raw["evidence"]["external"][0]["sha256"] = "0" * 64
    else:
        raw["history"]["budget"] = "edited"
    with pytest.raises(A.AmendmentError, match="pin"):
        A.read(_write(tmp_path, raw))


def test_duplicate_keys_and_non_finite_values_are_refused(tmp_path):
    dup = tmp_path / "dup.json"
    dup.write_text('{"id": "a", "id": "b"}', encoding="utf-8")
    with pytest.raises(A.AmendmentError, match="duplicate JSON key"):
        A.load(dup)
    nan = tmp_path / "nan.json"
    nan.write_text('{"margin": NaN}', encoding="utf-8")
    with pytest.raises(A.AmendmentError, match="non-finite"):
        A.load(nan)


@pytest.mark.parametrize("key", ["provenance", "evidence", "history", "limitations", "changes"])
def test_missing_required_provisions_are_refused(value, base, key):
    bad = copy.deepcopy(value)
    del bad[key]
    with pytest.raises(A.AmendmentError, match="missing amendment provision"):
        A.check(bad, base)


def test_unexpected_top_level_keys_are_refused(value, base):
    bad = dict(copy.deepcopy(value), notes="x")
    with pytest.raises(A.AmendmentError, match="unexpected amendment key"):
        A.check(bad, base)


# =========================================================================== changes against 1.0.0
def test_every_change_records_the_exact_1_0_0_value(value, base):
    assert tuple(c["path"] for c in value["changes"]) == A.CHANGED
    for c in value["changes"]:
        assert A.same(A.get(base, A.split(c["path"])), c["v1_0_0"]), c["path"]
        assert not A.same(c["v1_0_0"], c["v1_1_0"]) and c["reason"].strip()


def test_an_incorrect_original_value_is_refused(value, base):
    bad = copy.deepcopy(value)
    _change(bad, "continuation.qualifies")["v1_0_0"][1] = "error enrichment >= 3.0"
    with pytest.raises(A.AmendmentError, match="does not amend 1.0.0 as written"):
        A.check(bad, base)
    bad = copy.deepcopy(value)
    _change(bad, "budgets.required_ablations")["v1_0_0"] += " "                  # one character is enough
    with pytest.raises(A.AmendmentError, match="does not amend 1.0.0 as written"):
        A.check(bad, base)


def test_type_changes_count_as_different_values():
    assert not A.same(1, 1.0) and not A.same(True, 1) and not A.same([1, 2], [2, 1])
    assert A.same({"a": 1, "b": [1]}, {"b": [1], "a": 1})


def test_missing_duplicate_and_unauthorized_changes_are_refused(value, base):
    bad = copy.deepcopy(value)
    bad["changes"] = [c for c in bad["changes"] if c["path"] != "continuation.otherwise"]
    with pytest.raises(A.AmendmentError, match="missing change"):
        A.check(bad, base)
    bad = copy.deepcopy(value)
    bad["changes"].append(copy.deepcopy(bad["changes"][-1]))
    with pytest.raises(A.AmendmentError, match="duplicate change"):
        A.check(bad, base)
    bad = copy.deepcopy(value)
    bad["changes"].append(dict(path="constraints.floors", v1_0_0=base["constraints"]["floors"],
                               v1_1_0=dict(base["constraints"]["floors"], glass=dict(precision=0.3, npv=0.95,
                                                                                    effective_recall=0.6)),
                               reason="unauthorized"))
    with pytest.raises(A.AmendmentError, match="unauthorized change"):
        A.check(bad, base)
    bad = copy.deepcopy(value)
    bad["changes"][0], bad["changes"][1] = bad["changes"][1], bad["changes"][0]
    with pytest.raises(A.AmendmentError, match="order"):
        A.check(bad, base)


def test_changes_that_change_nothing_or_lack_a_reason_are_refused(value, base):
    bad = copy.deepcopy(value)
    c = _change(bad, "roadmap")
    c["v1_1_0"] = c["v1_0_0"]
    with pytest.raises(A.AmendmentError, match="changes nothing"):
        A.check(bad, base)
    bad = copy.deepcopy(value)
    _change(bad, "roadmap")["reason"] = "  "
    with pytest.raises(A.AmendmentError, match="no reason"):
        A.check(bad, base)
    bad = copy.deepcopy(value)
    _change(bad, "roadmap")["note"] = "extra field"
    with pytest.raises(A.AmendmentError, match="fields"):
        A.check(bad, base)


def test_overlapping_paths_are_refused(monkeypatch, value, base):
    bad = copy.deepcopy(value)
    bad["changes"].append(dict(path="continuation", v1_0_0=base["continuation"], v1_1_0={}, reason="overlap"))
    monkeypatch.setattr(A, "CHANGED", A.CHANGED + ("continuation",))           # even if it were authorized
    with pytest.raises(A.AmendmentError, match="overlapping paths"):
        A.check(bad, base)


def test_additions_never_overwrite_and_need_a_parent(monkeypatch, value, base):
    added = A.ADDED
    bad = copy.deepcopy(value)
    bad["additions"].append(dict(path="constraints.floors", value={}, reason="overwrite"))
    monkeypatch.setattr(A, "ADDED", added + ("constraints.floors",))
    with pytest.raises(A.AmendmentError, match="may not overwrite"):
        A.check(bad, base)
    bad = copy.deepcopy(value)
    bad["additions"].append(dict(path="nowhere.child", value={"x": 1}, reason="orphan"))
    monkeypatch.setattr(A, "ADDED", added + ("nowhere.child",))
    with pytest.raises(A.AmendmentError, match="parent"):
        A.check(bad, base)


def test_unauthorized_and_missing_additions_are_refused(value, base):
    bad = copy.deepcopy(value)
    bad["additions"].append(dict(path="economics", value={"utility": 1}, reason="out of scope"))
    with pytest.raises(A.AmendmentError, match="unauthorized addition"):
        A.check(bad, base)
    bad = copy.deepcopy(value)
    bad["additions"] = [a for a in bad["additions"] if a["path"] != "screens"]
    with pytest.raises(A.AmendmentError, match="missing addition"):
        A.check(bad, base)


def test_malformed_paths_are_refused():
    for path in ("", "a..b", "a.b[0]", "a b", 3):
        with pytest.raises(A.AmendmentError):
            A.split(path)


# =========================================================================== the effective specification
def test_effective_specification_applies_every_change_and_addition(value, base, spec):
    for c in value["changes"]:
        assert A.same(A.get(spec, A.split(c["path"])), c["v1_1_0"])
    for a in value["additions"]:
        assert A.same(A.get(spec, A.split(a["path"])), a["value"])
        assert not A.has(base, A.split(a["path"]))
    assert spec["id"] == "pr48-decision-contract" and spec["version"] == "1.1.0"
    assert set(spec) == set(base) | set(value["amendment"]["sections"]["added"])
    assert "history" not in spec and "changes" not in spec            # historical records are not requirements


def test_building_the_specification_never_mutates_1_0_0(value):
    base = A.load(K.REGISTRATION)
    before = json.dumps(base, sort_keys=True)
    spec = A.check(value, base)
    spec["constraints"]["floors"]["glass"]["precision"] = 0.0        # editing the result touches nothing else
    spec["continuation"]["qualifies"].append("x")
    assert json.dumps(base, sort_keys=True) == before
    assert A.same(K.registration(), base) and K.registration()["version"] == "1.0.0"
    assert A.specification()["constraints"]["floors"]["glass"]["precision"] == 0.33


def test_unchanged_sections_are_byte_identical_in_content(value, base, spec):
    sections = value["amendment"]["sections"]
    assert sorted(sections["unchanged"]) == sorted(set(base) - set(sections["amended"]) - set(sections["extended"]))
    for k in sections["unchanged"]:
        assert A.same(spec[k], base[k]), k
    for k in sections["extended"]:                                    # extended: 1.0.0 keys kept, new keys added
        assert all(A.same(spec[k][key], v) for key, v in base[k].items())
        assert set(spec[k]) > set(base[k])


def test_a_misclassified_section_is_refused(value, base):
    bad = copy.deepcopy(value)
    bad["amendment"]["sections"]["extended"].remove("scope")
    bad["amendment"]["sections"]["unchanged"].append("scope")
    with pytest.raises(A.AmendmentError, match="sections"):
        A.check(bad, base)


def test_preserved_requirements_are_unchanged(base, spec):
    for path in ("constraints", "populations", "references", "prototypes", "feature_abstention", "full_training",
                 "evidence_roles", "boundaries", "decision", "governing", "parents",
                 "comparisons.uncertainty", "comparisons.ablation_outcomes", "comparisons.curves_gate",
                 "comparisons.endpoints.R1", "comparisons.endpoints.R2", "comparisons.endpoints.A_model",
                 "comparisons.endpoints.R_route", "comparisons.endpoints.F1", "comparisons.margins.R1",
                 "comparisons.margins.A_model", "comparisons.margins.risk_practical", "comparisons.matching.rule",
                 "comparisons.matching.window", "comparisons.multiplicity.arm", "comparisons.multiplicity.adaptive_reuse",
                 "continuation.selection", "continuation.correction_cycle", "budgets.measurement", "budgets.units",
                 "budgets.reserved", "budgets.discretionary_per_iteration", "budgets.stop", "budgets.priority",
                 "budgets.conditional_alternatives", "budgets.unresolved", "budgets.optuna", "reporting.every_policy",
                 "reporting.reviewer_scenarios", "scope.deferred_to_phase3", "scope.no_claims"):
        assert A.same(A.get(spec, A.split(path)), A.get(base, A.split(path))), path


def test_no_contradictory_1_0_0_wording_survives(base, spec):
    assert A.contradictions(spec) == []
    found = A.contradictions(base)                                    # what the changes had to remove
    assert {f["path"] for f in found} == {
        "continuation.qualifies[1]", "continuation.qualifies[2]", "continuation.full_coverage_policy",
        "continuation.otherwise", "comparisons.zero_reference_risk", "comparisons.matching.infeasible",
        "comparisons.multiplicity.candidate", "budgets.required_ablations"}


def test_reintroduced_conflicting_wording_is_refused(tmp_path):
    raw = _raw()
    _change(raw, "continuation.qualifies")["v1_1_0"].append(_change(raw, "continuation.qualifies")["v1_0_0"][2])
    path = _write(tmp_path, raw)
    with pytest.raises(A.AmendmentError, match="conflicting 1.0.0 wording|not represented"):
        A.read(path, pin=A.canonical(raw))


# =========================================================================== every accepted decision
def test_every_accepted_decision_is_represented(value, base, spec):
    got = A.decisions(value, spec, base)
    assert len(got) == 53 and all(got.values()), [k for k, v in got.items() if not v]


@pytest.mark.parametrize("decision, edit", [
    ("dominance_requires_all_axes", lambda s: s["retention"]["dominance_rule"].update(can_assign_dominated_in_pr48=True)),
    ("dominance_requires_all_axes", lambda s: s["retention"]["dominance_rule"]["margins"].update(precision=0.0)),
    ("dominance_requires_all_axes", lambda s: s["retention"]["dominance_rule"].update(missing_margin_or_evidence="ignore")),
    ("economic_illustrations_inert", lambda s: s["exposure_ledger"]["entries_at_registration"].pop()),
    ("economic_illustrations_inert", lambda s: s["exposure_ledger"]["entries_at_registration"][-1].update(
        selection_authority=True)),
    ("economic_illustrations_inert", lambda s: s["exposure_ledger"]["entries_at_registration"][-1].update(
        qualification_authority=True)),
    ("designation_cap_two", lambda s: s["retention"]["designation"].__setitem__("max_non_reference_per_arm", 3)),
    ("uncapped_preservation", lambda s: s["preservation"]["experimental"].__setitem__("cap", 50)),
    ("safeguards_in_their_roles", lambda s: s["primary_claim"]["safeguards"].__setitem__("effective_recall_drop_max", .03)),
    ("at_least_one_exact_comparator", lambda s: s["primary_claim"].__setitem__("min_exact_comparators", 0)),
    ("comparators_registered", lambda s: s["comparators"]["C_env"].__setitem__("verdict", True)),
    ("no_opaque_b0_correction", lambda s: s["correction_mechanisms"]["opaque_b0_correction"].__setitem__("planned", True)),
    ("g1_noop_stop_consumes_iteration", lambda s: s["stopping"]["S0"].__setitem__("consumes_iteration", False)),
    ("contribution_not_claimed",
     lambda s: s["ablations"].__setitem__("contribution", "established when the policy qualifies")),
    ("ablations_phase3_not_a_prerequisite", lambda s: s["continuation"].__setitem__(
        "otherwise", s["continuation"]["otherwise"] + "; inconclusive: ablation incomplete")),
    ("ablations_phase3_not_a_prerequisite", lambda s: s["phase2_exit"].__setitem__(2, "every required ablation")),
    ("ablations_phase3_not_a_prerequisite", lambda s: s["budgets"].__setitem__("required_ablations", "required")),
    ("qualification_conditions_keyed", lambda s: s["ablations"]["qualification_conditions"].pop()),
    ("traces_preserved_for_phase3", lambda s: s["ablations"].__setitem__("multiplicity", "reduced to m = 2")),
    ("ablation_definitions_kept_for_phase3", lambda s: s["comparisons"]["ablation_outcomes"].pop("incomplete")),
    ("phase3_hypothesis_inert",
     lambda s: s["diagnostics"]["ebm_reference_band_screen"]["phase3_hypothesis"]["influences"].__setitem__(
         "opening_conditions", True)),
    ("floors_preserved", lambda s: s["constraints"]["floors"]["opaque"].__setitem__("npv", 0.95)),
    ("bootstrap_preserved", lambda s: s["comparisons"].__setitem__("uncertainty", "8,000 replicates")),
    ("ceilings_preserved", lambda s: s["budgets"]["discretionary_per_iteration"]["glass"].__setitem__("configurations", 3)),
    ("no_ablation_charged_in_pr48", lambda s: s["budgets"].__setitem__("correction_candidates", "charged anywhere")),
    ("five_disposition_levels", lambda s: s["dispositions"]["levels"].pop()),
    ("screen_definitions_registered", lambda s: s["screens"]["bands"].__setitem__("band_0", "lowest")),
    ("feature_construction_accounted",
     lambda s: s["budgets"]["deterministic_feature_construction"]["charge"].__setitem__("estimator_fits", 1)),
    ("multiplicity_not_relaxed", lambda s: s["comparisons"]["multiplicity"].__setitem__("candidate", "m = 2")),
    ("primary_claim_is_constrained_coverage", lambda s: s["primary_claim"].__setitem__("margin", 0.005)),
    ("registration_local_write_once", lambda s: s["registration"]["kinds"].pop("hypothesis")),
    ("registration_local_write_once", lambda s: s["registration"].__setitem__("roadmap", "a commit per step")),
    ("registration_local_write_once", lambda s: s["timing"].__setitem__(
        "iteration_1", s["timing"]["iteration_1"].replace("before any code change or fit for that iteration", ""))),
    ("no_intermediate_commit_requirement", lambda s: s["comparators"]["order"].__setitem__(
        1, "code committed with results excluded")),
    ("no_intermediate_commit_requirement", lambda s: s["timing"].__setitem__(
        "new_mechanism", "in force from the commit that adds it")),
])
def test_each_decision_check_fails_when_its_provision_changes(value, base, spec, decision, edit):
    changed = copy.deepcopy(spec)
    edit(changed)
    got = A.decisions(value, changed, base)
    assert got[decision] is False
    assert [k for k, v in got.items() if not v] == [decision]          # each check isolates its own provision


def test_a_missing_provision_fails_its_decision(value, base, spec):
    changed = copy.deepcopy(spec)
    del changed["primary_claim"]["safeguards"]
    assert A.decisions(value, changed, base)["safeguards_in_their_roles"] is False


# =========================================================================== qualification rules
def test_r1_r2_and_enrichment_are_descriptive(base, spec):
    q = spec["continuation"]["qualifies"]
    assert len(q) == 5 and not any("R1" in i or "enrichment" in i for i in q)
    assert any("enrichment" in i for i in base["continuation"]["qualifies"])       # 1.0.0 is kept as it was
    assert spec["comparisons"]["margins"]["R1"] == spec["comparisons"]["margins"]["R2"] == 0.1
    assert not any("R1" in x["condition"] or "enrichment" in x["condition"]
                   for x in spec["ablations"]["qualification_conditions"])
    assert "R1 and R2" in spec["primary_claim"]["descriptive_only"][0]


def test_pairings_exact_versus_near_feasible_versus_unavailable(spec):
    exact = A.pairing("exact", "exact", spec)
    assert exact == dict(verdict_computed=True, qualifying=True, blocks_qualification=False, basis="exact")
    near = A.pairing("exact", "near_feasible", spec)
    assert near["verdict_computed"] and not near["qualifying"] and not near["blocks_qualification"]
    for s in ("materially_infeasible", "unavailable"):
        assert A.pairing("exact", s, spec)["verdict_computed"] is False
    assert A.pairing("near_feasible", "exact", spec) == dict(
        verdict_computed=True, qualifying=False, blocks_qualification=False, basis="candidate_not_met_exactly")
    assert A.pairing("unavailable", "exact", spec)["verdict_computed"] is False
    with pytest.raises(A.AmendmentError):
        A.pairing("met", "exact", spec)


def test_primary_claim_needs_improvement_against_every_exact_comparator(spec):
    out = A.primary_claim("exact", dict(C_ref=("exact", "improved"), C_std=("near_feasible", "improved")), spec)
    assert out["qualifies"] and out["exact"] == ["C_ref"]                 # near-feasible neither satisfies nor blocks
    out = A.primary_claim("exact", dict(C_ref=("exact", "improved"), C_std=("near_feasible", "worse")), spec)
    assert out["qualifies"]
    out = A.primary_claim("exact", dict(C_ref=("exact", "improved"), C_std=("exact", "comparable")), spec)
    assert not out["qualifies"] and out["reason"] == "not_improved_against_every_exact_comparator"
    out = A.primary_claim("exact", dict(C_ref=("exact", "improved"), C_std=("exact", "improved")), spec)
    assert out["qualifies"] and out["exact"] == ["C_ref", "C_std"]
    out = A.primary_claim("exact", dict(C_ref=("near_feasible", "improved"), C_std=("unavailable", None)), spec)
    assert out == dict(out, assessable=False, qualifies=False, reason="inconclusive: no exact comparator")
    out = A.primary_claim("near_feasible", dict(C_ref=("exact", "improved"), C_std=("exact", "improved")), spec)
    assert not out["qualifies"] and out["reason"] == "candidate_not_met_exactly"


def test_primary_claim_refuses_a_dropped_comparator_or_an_impossible_verdict(spec):
    with pytest.raises(A.AmendmentError, match="exactly"):
        A.primary_claim("exact", dict(C_ref=("exact", "improved")), spec)           # m is never relaxed
    with pytest.raises(A.AmendmentError, match="no verdict"):
        A.primary_claim("exact", dict(C_ref=("exact", "improved"), C_std=("unavailable", "improved")), spec)
    with pytest.raises(A.AmendmentError, match="one of"):
        A.primary_claim("exact", dict(C_ref=("exact", "better"), C_std=("exact", "improved")), spec)


def test_multiplicity_and_selection_adjustment(spec):
    assert A.primary_family_size("initial_design") == 4
    assert A.primary_family_size("four_stage") == 5
    assert A.primary_family_size("initial_design", feature_conditioned=True) == 5
    assert A.primary_family_size("four_stage", feature_conditioned=True) == 6
    assert A.selection_adjusted_level(4, 2) == pytest.approx(0.99375)            # Step 3B: m = 4, K = 2
    assert 1 - 0.05 / 4 == pytest.approx(0.9875)
    k = spec["comparisons"]["multiplicity"]["k_count"]
    assert k["at_registration"] == dict(glass=1, opaque=2)
    assert k["counted_at_registration"] == dict(glass=["GLASS-A0"], opaque=["OPAQUE-B0", "OPAQUE-A0"])
    assert spec["comparators"]["rules"]["counted_in_k"] is False
    assert spec["comparisons"]["multiplicity"]["axis_family"]["tests"] == 10
    with pytest.raises(A.AmendmentError):
        A.selection_adjusted_level(4, 0)


# =========================================================================== qualification (ablations: Phase 3)
def _conditions(spec, **override):
    out = {c["key"]: True for c in spec["ablations"]["qualification_conditions"]}
    out.update(override)
    return out


def test_qualification_is_predictive_and_keyed(spec):
    out = A.qualification(_conditions(spec), spec)
    assert out == dict(qualified=True, blocking=[], ablations_required=False,
                       contribution="not established in PR 48 (Phase 3: ablations)")
    for key in _conditions(spec):
        assert A.qualification(_conditions(spec, **{key: False}), spec)["blocking"] == [key], key


@pytest.mark.parametrize("evidence, match", [
    (dict(unrelated="degradation_shown"), "unregistered"),                       # the audit reproduction
    (dict(lr="degradation_shown", ebm="infeasible_proven"), "unregistered"),     # ablation results are not evidence
    (dict(r1_met=True), "unregistered"),                                         # R1 is descriptive
])
def test_arbitrary_evidence_cannot_establish_qualification(spec, evidence, match):
    with pytest.raises(A.AmendmentError, match=match):
        A.qualification(dict(_conditions(spec), **evidence), spec)
    with pytest.raises(A.AmendmentError, match=match):          # nor can it stand in for the registered conditions
        A.qualification(evidence, spec)


def test_incomplete_or_non_boolean_evidence_is_refused(spec):
    with pytest.raises(A.AmendmentError, match="incomplete"):
        A.qualification({k: True for k in list(_conditions(spec))[:-1]}, spec)
    with pytest.raises(A.AmendmentError, match="incomplete"):
        A.qualification({}, spec)
    with pytest.raises(A.AmendmentError, match="booleans"):
        A.qualification(_conditions(spec, stability=1), spec)
    with pytest.raises(A.AmendmentError, match="booleans"):
        A.qualification(_conditions(spec, support="yes"), spec)


def test_ablations_are_phase3_and_preserved(base, spec):
    ab = spec["ablations"]
    assert ab["phase"].startswith("Phase 3") and not hasattr(A, "ablations_required")
    assert [x.split(":")[0] for x in spec["continuation"]["qualifies"]][3:] == ["stability", "support flag on pooled and every fold"]
    assert not any("A_model" in x for x in spec["continuation"]["qualifies"])
    assert "ablation" not in spec["continuation"]["otherwise"]
    assert spec["budgets"]["correction_candidates"] == A.CANDIDATE_CHARGING
    assert A.same(spec["comparisons"]["ablation_outcomes"], base["comparisons"]["ablation_outcomes"])
    assert A.same(spec["comparisons"]["endpoints"]["A_model"], base["comparisons"]["endpoints"]["A_model"])
    assert A.same(spec["budgets"]["reserved"], base["budgets"]["reserved"])
    assert spec["budgets"]["required_ablations"].startswith("No ablation is required in PR 48")
    assert A.primary_family_size("initial_design") == 4 and ab["multiplicity"].startswith("unchanged")


# =========================================================================== retention, mechanisms and screens
def test_preservation_designation_and_full_training_are_distinct(base, spec):
    d = spec["dispositions"]
    assert d["levels"] == ["statistical_qualification", "experimental_preservation", "phase3_designation",
                           "full_training", "deployment_eligibility"]
    assert d["experimental_preservation"]["cap"] is None and spec["preservation"]["experimental"]["cap"] is None
    assert d["phase3_designation"]["max_non_reference_per_arm"] == 2
    assert spec["retention"]["designation"]["max_non_reference_per_arm"] == 2
    assert spec["retention"]["designation"]["order"] == ["demonstrated_improvement", "demonstrated_axis_advantage",
                                                         "unresolved_trade_off"]
    assert "before Phase 3 computes any economic scenario" in spec["retention"]["designation"]["frozen"]
    assert A.same(spec["full_training"], base["full_training"])
    assert d["deployment_eligibility"]["conferred_by_pr48"] is False
    assert "no level is inferred from another" in d["rule"]


def test_correction_mechanisms_are_restricted(spec):
    m = spec["correction_mechanisms"]
    assert m["recommended_first_iterations"]["glass"]["id"] == "G-1"
    assert m["recommended_first_iterations"]["opaque"]["id"] == "A0-L"
    for arm, families in m["permitted_families"].items():
        assert m["recommended_first_iterations"][arm]["mechanism"] in families
    assert m["opaque_b0_correction"]["planned"] is False
    assert m["currently_justified"] == {"B0 cut transfer": False, "B0 head differentiation": False}
    assert "its own pr48-decision-contract amendment" in m["new_mechanism"]
    assert "not authorized by this amendment" in m["authorization"]
    assert spec["reporting"]["gate_rejections"]["role"].startswith("reporting only")
    assert spec["stopping"]["S0"]["consumes_iteration"] is True


def test_conditional_screen_definitions(base, spec):
    s = spec["screens"]
    for path in s["opening_conditions"]:
        assert A.same(A.get(spec, A.split(path)), A.get(base, A.split(path))), path   # opening rules unchanged
    assert s["bands"]["count"] == 10 and s["bands"]["order"] == "descending" and s["bands"]["band_0"] == "highest"
    assert set(s["bands"]["score"]) == {"GLASS-A0", "OPAQUE-B0", "OPAQUE-A0"}
    assert s["e3_router_evidence"]["applies_to"] == ["GLASS-B", "OPAQUE-C"]
    assert s["e3_router_evidence"]["cross_fold"] == "positive with the same sign in >= 4 of 5 outer folds"
    assert "1 - 0.05/R" in s["feature_abstention"]["uncertainty"]
    assert "no new cut points" in s["feature_abstention"]["candidate_regions"]
    assert s["estimator_fits"] == 0 and "fitting rows" in s["population"]
    assert "GLASS-A0 infeasible" in s["opening_basis"] and "OPAQUE-A0 failed R1, R2" in s["opening_basis"]
    assert s["separate_from"].startswith("diagnostics.ebm_reference_band_screen")


def test_band_order_matches_stage_value():
    from feature_research.stage_value import groups_by_count
    band = groups_by_count(np.arange(20, dtype=float), 10)
    assert band[19] == 0 and band[0] == 9                         # band 0 holds the highest scores


def test_feature_construction_accounting(base, spec):
    f = spec["budgets"]["deterministic_feature_construction"]
    assert f["charge"] == dict(estimator_fits=0, configurations=0, iterations=0, k=0, reserve=0)
    assert "budgets.measurement" in f["seconds"] and "seconds ceiling still binds" in f["seconds"]
    assert "FittingPool.reference.digest()" in f["identity"]
    assert "feature_abstention.permitted.rule" in f["limits"]
    assert "no new feature engineering" in base["feature_abstention"]["permitted"]["rule"]
    from selective_cascade import glass_a0
    assert "zero fits" in glass_a0.prepare.__doc__


def test_completed_diagnostic_is_historical_and_inert(spec):
    d = spec["diagnostics"]["ebm_reference_band_screen"]
    assert d["outcome"]["kind"] == "historical" and d["outcome"]["glass"] == d["outcome"]["opaque"] == "negative"
    assert d["disposition"]["opaque"] == "informational"
    assert "band 0 holds the highest EBM scores" in d["bands"]
    assert d["phase3_hypothesis"]["stage"] == "Phase 3"
    assert set(d["phase3_hypothesis"]["influences"].values()) == {False}
    assert "continuous score-only controls" in d["phase3_hypothesis"]["required_controls"]
    assert all(e["kind"] == "historical" for e in spec["exposure_ledger"]["entries_at_registration"])


# =========================================================================== evidence
def test_tracked_evidence_is_re_derived_from_the_repository(value):
    got = A.tracked_evidence(value)
    assert got["registrations"] == ["decision_contract_v1", "step2a_glass_a0", "step3a_opaque"]
    assert len(got["records"]) == 8 and got["external_declared"] == len(value["evidence"]["external"])


def test_a_wrong_tracked_binding_is_refused(value):
    bad = copy.deepcopy(value)
    bad["evidence"]["tracked_records"][2]["content_sha256"] = "0" * 64
    with pytest.raises(A.AmendmentError, match="content digest"):
        A.tracked_evidence(bad)
    bad = copy.deepcopy(value)
    bad["evidence"]["tracked_registrations"][1]["canonical_sha256"] = "0" * 64
    with pytest.raises(A.AmendmentError, match="registration digest"):
        A.tracked_evidence(bad)


def test_external_evidence_is_found_by_digest(value, tmp_path):
    folder = tmp_path / "evidence"
    (folder / "sub").mkdir(parents=True)
    (folder / "sub" / "unrelated.txt").write_bytes(b"x")
    got = A.external_evidence(value, folder)
    required = sorted({e["file"] for e in value["evidence"]["external"] if e["required"]})
    assert got["verified"] == 0 and sorted(set(got["required_missing"])) == required
    payload = b"line one\nline two\n"
    fake = copy.deepcopy(value)
    fake["evidence"]["external"] = [dict(file="renamed.bin", sha256=hashlib.sha256(payload).hexdigest(),
                                         role="test", required=True, verification="test")]
    (folder / "sub" / "copy_with_crlf.bin").write_bytes(payload.replace(b"\n", b"\r\n"))
    got = A.external_evidence(fake, folder)
    assert got["required_missing"] == [] and got["items"][0]["found"] == ["sub/copy_with_crlf.bin".replace("/", os.sep)]
    other = tmp_path / "elsewhere"
    other.mkdir()
    got = A.external_evidence(fake, [other, folder])                      # several folders, e.g. an extracted package
    assert got["items"][0]["found"] == [f"[1] {Path('sub/copy_with_crlf.bin')}"]
    with pytest.raises(A.AmendmentError, match="no such folder"):
        A.external_evidence(fake, [folder, tmp_path / "missing"])


def test_every_external_digest_is_well_formed(value):
    for e in value["evidence"]["external"]:
        assert re.fullmatch(r"[0-9a-f]{64}", e["sha256"]) and isinstance(e["required"], bool)
    required = {e["file"] for e in value["evidence"]["external"] if e["required"]}
    assert {"pr48_step4a_methodology_supplement_r6a.md", "pr48_step4a_documentation_r5a.patch",
            "pr48_ebm_reference_band_diagnostic.json", "pr48_preservation_audit_r2.json"} <= required
    assert value["provenance"]["supplement"]["sha256"] == \
        "a076b9ffc4ce1462e7f3e07148ce2fde6cecd0e3343f1c7fdc0d55defab31814"
    assert value["provenance"]["documentation_baseline"]["sha256"] == \
        "ac9bfb0ae58bad3557aa03142da12a9cff04fbd4ef346e216d5fa95cfaec5bf8"


# =========================================================================== historical compatibility
def test_historical_readers_keep_reading_1_0_0(spec):
    assert K.registration()["version"] == "1.0.0"
    for commit in (1, 2, 3):
        assert A.governing(commit)["version"] == "1.0.0"
    for commit in (4, 5, 6):
        assert A.same(A.governing(commit), spec)
    for bad in (0, 7, True, "4"):
        with pytest.raises(A.AmendmentError):
            A.governing(bad)


def test_no_existing_module_is_redirected_to_the_amendment():
    pattern = re.compile(r"(from\s+\.\s+import\s+[^\n]*\bamendment\b|from\s+\.amendment|selective_cascade\.amendment|"
                         r"amendment_pin)")
    mine = {"amendment.py", "amendment_pin.py", "test_amendment.py"}
    # Commit 4 modules are governed by 1.1.0 and may read it; every other module is a Commit 1-3 module
    commit4 = {"registry.py", "comparators.py", "screens.py", "step4a.py", "traces.py", "evaluation.py",
               "test_registry.py", "test_comparators.py", "test_screens.py", "test_step4a.py", "test_evaluation.py"}
    historical = {"__init__.py", "__main__.py", "a0.py", "a0_pin.py", "contract.py", "curves.py", "glass_a0.py",
                  "opaque.py", "opaque_pin.py", "opaque_run.py", "pin.py", "references.py", "test_commit1.py",
                  "test_glass_a0.py", "test_opaque.py"}
    names = {f.name for f in PACKAGE.glob("*.py")}
    assert names - mine - commit4 == historical, sorted(names - mine - commit4 - historical)
    for f in sorted(PACKAGE.glob("*.py")):
        if f.name in historical:
            assert not pattern.search(f.read_text(encoding="utf-8")), f.name


def test_historical_runs_keep_their_recorded_code_identity():
    from upstream_regeneration.records import file_sha256_lf
    for run_id, name in HISTORICAL_RUNS:
        rec = records.read_run_record(run_id, name, root=K.ROOT)
        files = rec["code"]["files_sha256_lf"]
        assert files and not any(f.startswith("selective_cascade/amendment") for f in files)
        for f, digest in files.items():
            assert file_sha256_lf(K.BANK / f) == digest, f"{run_id}: {f}"


def test_pinned_registrations_are_unchanged():
    from selective_cascade import a0_pin, opaque_pin
    for path, pinned in (("decision_contract_v1.json", base_pin.SHA256), ("step2a_glass_a0_v1.json", a0_pin.SHA256),
                         ("step3a_opaque_v1.json", opaque_pin.SHA256)):
        body = json.loads((K.ROOT / path).read_text(encoding="utf-8"))
        assert records.content_digest({"registration": body}) == pinned, path


# =========================================================================== read-only behaviour and the CLI
def _snapshot(root: Path):
    return sorted((str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts)


def test_the_cli_is_read_only(monkeypatch, capsys):
    real_open = builtins.open

    def guarded(file, mode="r", *args, **kwargs):
        assert not any(m in mode for m in "wax+"), f"write attempted: {file} ({mode})"
        return real_open(file, mode, *args, **kwargs)

    for name in ("write_text", "write_bytes", "mkdir", "touch", "unlink", "rename", "replace"):
        monkeypatch.setattr(Path, name, lambda *a, _n=name, **k: pytest.fail(f"Path.{_n} called"))
    monkeypatch.setattr(builtins, "open", guarded)
    before = _snapshot(K.ROOT)
    assert A.main(["--authenticate", "--full"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["amendment"]["canonical_sha256"] == amendment_pin.SHA256 and out["base"]["canonical_sha256"] == BASE_DIGEST
    assert out["decisions"] == dict(checked=53, failed=[]) and out["contradictions"] == []
    assert out["fits"] == out["writes"] == out["outer_labels"] == 0
    assert A.main(["--digest"]) == 0
    assert json.loads(capsys.readouterr().out)["equal"] is True
    assert A.main(["--effective"]) == 0
    assert json.loads(capsys.readouterr().out)["version"] == "1.1.0"
    assert _snapshot(K.ROOT) == before


def test_the_cli_reports_a_failure_without_a_traceback(monkeypatch, capsys):
    monkeypatch.setattr(A, "SHA256", "0" * 64)
    assert A.main(["--authenticate"]) == 1
    assert json.loads(capsys.readouterr().err)["authenticated"] is False


# =========================================================================== registration timing (Step 4A correction)
def test_status_names_the_local_registration_not_a_commit(value):
    status = value["status"]
    assert "authoritative local registration" in status and "from the commit that adds" not in status
    assert "Commit 4 (Steps 4A and 4B) is one Git commit made after Step 4B" in status
    assert A.decisions(dict(value, status=status + "; in force from the commit that adds it"),
                       A.specification(), A.authenticate_base(value))["no_intermediate_commit_requirement"] is False


def test_registration_section_is_an_authorized_addition(value, spec):
    assert A.ADDED[-1] == "registration" and value["additions"][-1]["path"] == "registration"
    assert value["amendment"]["sections"]["added"][-1] == "registration"
    reg = spec["registration"]
    assert sorted(reg["kinds"]) == sorted(A.REGISTRATION_KINDS)
    assert spec["comparators"]["order"][1].startswith("implementation registered locally")
    assert "registration.kinds.comparator_release" in spec["comparators"]["order"][5]
    assert "not chronology to a third party" in value["limitations"][-1]


def test_registry_kinds_match_the_registered_kinds():
    from selective_cascade import registry as RG
    assert sorted(RG.KINDS) == sorted(A.REGISTRATION_KINDS)
