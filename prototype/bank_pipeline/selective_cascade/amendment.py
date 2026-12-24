"""PR 48 decision contract amendment 1.1.0 (``research_logs/pr48/decision_contract_amendment_v1_1.json``), read-only.

The amendment changes named paths of the registered 1.0.0 contract (``decision_contract_v1.json``, kept byte-identical)
and adds new provisions beside them. ``read`` authenticates 1.0.0 on its own first: its LF file digest, its canonical
digest against ``pin.SHA256`` and the binding the amendment declares, and agreement with the Commit 1 reader
(``contract.registration``). It then checks the amendment's canonical digest against ``amendment_pin.SHA256``, every
recorded previous value against an exact read of 1.0.0, the authorized paths (no missing, duplicate, overlapping or
unauthorized change), the section accounting, the required provisions (``decisions``), the absence of inherited
contradictions (``contradictions``) and the tracked evidence bindings. ``specification`` returns the effective 1.1.0:
1.0.0 with the changes applied and the additions inserted, built on a copy, so 1.0.0 is never mutated.

Historical readers are not redirected: ``contract.registration()`` keeps returning 1.0.0, every Commit 1-3 module keeps
reading it, and ``governing(commit)`` gives 1.0.0 to Commits 1-3 and the effective 1.1.0 to Commits 4-6.

The pure rules below (``pairing``, ``primary_claim``, ``qualification``, ``primary_family_size``,
``selection_adjusted_level``) state the registered decision logic; they read no data. Qualification is predictive only:
experimental model-removal ablations belong to Phase 3 (amendment ``ablations``) and no rule here accepts their
results or establishes a component contribution. Nothing
here fits an estimator, reads a row, releases a label or writes a file.

CLI (from ``prototype/bank_pipeline``; every command is read-only):
    python -m selective_cascade.amendment --authenticate [--full] [--evidence DIR [DIR ...]]
    python -m selective_cascade.amendment --digest
    python -m selective_cascade.amendment --effective
"""
import argparse
import copy
import hashlib
import importlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from feature_research import research_records as records
from . import contract as K
from . import pin as base_pin
from .amendment_pin import SHA256

AMENDMENT = K.ROOT / "decision_contract_amendment_v1_1.json"
ID = "pr48-decision-contract"
VERSION = "1.1.0"
BASE_VERSION = "1.0.0"
BASE_PATH = "research_logs/pr48/decision_contract_v1.json"

#: The authorized changed paths of 1.0.0, in their recorded order.
CHANGED = ("version", "status", "roadmap", "continuation.qualifies", "continuation.full_coverage_policy",
           "continuation.otherwise", "comparisons.zero_reference_risk", "comparisons.matching.infeasible",
           "comparisons.multiplicity.candidate", "budgets.required_ablations")
#: The authorized added paths (absent from 1.0.0), in their recorded order.
ADDED = ("scope.verdict_scope", "scope.outside_pr48", "comparisons.endpoints.constrained_coverage",
         "comparisons.margins.constrained_coverage", "comparisons.multiplicity.k_count",
         "comparisons.multiplicity.axis_family", "budgets.correction_candidates",
         "budgets.deterministic_feature_construction", "reporting.descriptive_panel", "reporting.gate_rejections",
         "primary_claim", "comparators", "ablations", "screens", "correction_mechanisms", "timing",
         "iteration_records", "stopping", "retention", "dispositions", "phase2_exit", "preservation", "diagnostics",
         "exposure_ledger", "registration")
TOP = ("id", "version", "status", "roadmap", "amendment", "provenance", "evidence", "history", "changes", "additions",
       "limitations")
AMENDS = ("id", "version", "path", "canonical_sha256", "file_sha256_lf", "convention")
SECTION_KINDS = ("unchanged", "amended", "extended", "added")
CHANGE_KEYS = frozenset(("path", "v1_0_0", "v1_1_0", "reason"))
ADDITION_KEYS = frozenset(("path", "value", "reason"))
_SEGMENT = re.compile(r"[A-Za-z0-9_\-]+")
_HEX64 = re.compile(r"[0-9a-f]{64}")

#: The verdict vocabulary of protocol 1.0.1.
VERDICTS = ("improved", "comparable", "noninferior", "worse", "inconclusive")
#: Comparator (and candidate) outer statuses of the status rule.
STATUSES = ("exact", "near_feasible", "materially_infeasible", "unavailable")
#: The keyed predictive qualification conditions (``ablations.qualification_conditions``), in registered order.
QUALIFICATION_KEYS = ("locks_feasible_every_fold", "outer_floors_met_exactly", "primary_claim_improved",
                      "safeguards_met", "stability", "support", "integrity_resolved")
#: The registration record kinds (amendment ``registration``, implemented by ``selective_cascade.registry``).
REGISTRATION_KINDS = ("methodology", "comparator_implementation", "implementation_revision", "comparator_locks",
                      "hypothesis", "exposure", "comparator_release", "screens", "correction_implementation",
                      "iteration_outcome", "second_iteration")
#: Wording that would require an intermediate Git commit inside Commit 4 (refused anywhere in force).
INTERMEDIATE_COMMIT_PHRASES = ("from the commit that adds", "code committed", "committed with results",
                               "commit the comparator", "separate commit", "intermediate commit")
#: The correction-candidate charging clause after the research decision on ablations (2026-12-22).
CANDIDATE_CHARGING = ("a correction-cycle candidate is charged to the discretionary iteration that produced it "
                      "(budgets.discretionary_per_iteration); no ablation is run or charged in PR 48 (ablations), so "
                      "the reserved ablation allowance stays unspent")
#: 1.0.0 wording that would contradict the reclassification if it survived into the effective specification.
CONFLICTS = (
    ("error enrichment >= 2.0: the corrected native calls'", "enrichment as a qualification criterion"),
    ("R1 and R2: a matched comparator", "R1/R2 as a qualification criterion"),
    ("judged on constraints, R1/R2 at coverage 1.0", "R1/R2 judging a full-coverage policy"),
    ("is undefined: not met", "a 'not met' outcome for a descriptive comparison"),
    ("the contrast is unavailable and the criterion is inconclusive", "an R1/R2 criterion outcome"),
    ("infeasible match or a named criterion", "an infeasible R1/R2 match setting a disposition"),
    ("(constraints met exactly, enrichment, R1, R2, stability, support)", "enrichment and R1/R2 in the ablation "
                                                                          "trigger"),
    ("has its own family: {R1, R2}", "R1/R2 in the primary family"),
)


class AmendmentError(K.ContractError):
    """The amendment, or the 1.0.0 contract it amends, does not authenticate; the reason is stated."""


def require(ok, message: str) -> None:
    if not ok:
        raise AmendmentError(message)


# =========================================================================== reading and paths
def _pairs(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _constant(name):
    raise AmendmentError(f"non-finite JSON constant {name}")


def load(path: Path) -> Any:
    """A JSON file, refusing duplicate keys and non-finite constants (``json`` would silently accept both)."""
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_pairs, parse_constant=_constant)


def canonical(value: Any) -> str:
    """The registration convention: ``content_digest({'registration': value})``."""
    return records.content_digest({"registration": value})


def _text(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def same(a: Any, b: Any) -> bool:
    """Exact JSON equality: 1, 1.0 and True differ, as do key sets and list order."""
    return _text(a) == _text(b)


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def split(path: Any) -> Tuple[str, ...]:
    require(isinstance(path, str) and path, f"path {path!r} is not a non-empty string")
    keys = tuple(path.split("."))
    require(all(_SEGMENT.fullmatch(k) for k in keys), f"path {path!r} is not a dot-separated key path")
    return keys


def has(obj: Any, keys: Sequence[str]) -> bool:
    for k in keys:
        if not isinstance(obj, dict) or k not in obj:
            return False
        obj = obj[k]
    return True


def get(obj: Any, keys: Sequence[str]) -> Any:
    for k in keys:
        require(isinstance(obj, dict) and k in obj, f"{'.'.join(keys)} does not exist")
        obj = obj[k]
    return obj


def _put(obj: dict, keys: Sequence[str], value: Any) -> None:
    get(obj, keys[:-1])[keys[-1]] = copy.deepcopy(value)


def _overlap(paths: Sequence[Tuple[str, ...]]) -> List[str]:
    out = []
    for i, a in enumerate(paths):
        for b in paths[i + 1:]:
            n = min(len(a), len(b))
            if a[:n] == b[:n]:
                out.append(f"{'.'.join(a)} / {'.'.join(b)}")
    return out


def _listed(kind: str, got: Sequence[str], allowed: Sequence[str]) -> None:
    dup = sorted({p for p in got if list(got).count(p) > 1})
    require(not dup, f"duplicate {kind} path(s): {dup}")
    extra = [p for p in got if p not in allowed]
    require(not extra, f"unauthorized {kind} path(s): {extra}")
    missing = [p for p in allowed if p not in got]
    require(not missing, f"missing {kind}(s): {missing}")
    require(tuple(got) == tuple(allowed), f"the {kind}s are not in their registered order")


# =========================================================================== the 1.0.0 contract, on its own
def authenticate_base(value: Mapping[str, Any], *, full: bool = False) -> Dict[str, Any]:
    """1.0.0 read independently of the amendment's claims, then checked against them and against the Commit 1
    reader. ``full`` also runs ``contract.authenticate`` (every governing file and parent record 1.0.0 binds)."""
    path = K.REGISTRATION
    base = load(path)
    digest = canonical(base)
    require(digest == base_pin.SHA256, "decision_contract_v1.json differs from its pin (selective_cascade/pin.py)")
    require(base.get("id") == ID and base.get("version") == BASE_VERSION, "1.0.0 identity")
    amends = value["amendment"]["amends"]
    require(digest == amends["canonical_sha256"], "the amendment is not bound to the registered 1.0.0 digest")
    require(sha256_lf(path) == amends["file_sha256_lf"], "decision_contract_v1.json bytes differ from the binding")
    require(same(K.registration(), base), "the Commit 1 reader and the independent read of 1.0.0 disagree")
    if full:
        K.authenticate(base)
    return base


# =========================================================================== the amendment against 1.0.0
def _check_identity(value: Mapping[str, Any]) -> None:
    require(isinstance(value, dict), "the amendment is not a JSON object")
    missing = [k for k in TOP if k not in value]
    require(not missing, f"missing amendment provision(s): {missing}")
    extra = [k for k in value if k not in TOP]
    require(not extra, f"unexpected amendment key(s): {extra}")
    require(value["id"] == ID and value["version"] == VERSION, "amendment identity (id and version)")
    a = value["amendment"]
    require(isinstance(a, dict) and isinstance(a.get("amends"), dict), "amendment.amends")
    amends = a["amends"]
    require(sorted(amends) == sorted(AMENDS), f"amendment.amends keys: {sorted(amends)}")
    require((amends["id"], amends["version"], amends["path"]) == (ID, BASE_VERSION, BASE_PATH),
            "the amendment does not name the registered 1.0.0 contract")
    require(amends["canonical_sha256"] == base_pin.SHA256, "the amendment's 1.0.0 digest is not the 1.0.0 pin")
    require(isinstance(a.get("sections"), dict) and sorted(a["sections"]) == sorted(SECTION_KINDS),
            "amendment.sections")


def _entries(value: Mapping[str, Any], key: str, fields: frozenset) -> List[Dict[str, Any]]:
    items = value[key]
    require(isinstance(items, list) and items, f"{key} is not a non-empty list")
    for item in items:
        require(isinstance(item, dict) and set(item) == fields, f"{key}: an entry's fields are not {sorted(fields)}")
        split(item["path"])
        require(isinstance(item["reason"], str) and item["reason"].strip(), f"{item['path']}: no reason")
    return items


def check(value: Mapping[str, Any], base: Mapping[str, Any]) -> Dict[str, Any]:
    """Every structural requirement of the amendment against an exact read of 1.0.0; returns the effective 1.1.0,
    built on a copy (1.0.0 is not mutated)."""
    _check_identity(value)
    changes = _entries(value, "changes", CHANGE_KEYS)
    additions = _entries(value, "additions", ADDITION_KEYS)
    _listed("change", [c["path"] for c in changes], CHANGED)
    _listed("addition", [a["path"] for a in additions], ADDED)
    keys = [split(c["path"]) for c in changes] + [split(a["path"]) for a in additions]
    clash = _overlap(keys)
    require(not clash, f"overlapping paths: {clash}")
    for c in changes:
        k = split(c["path"])
        require(has(base, k), f"{c['path']}: not a 1.0.0 path")
        require(same(get(base, k), c["v1_0_0"]), f"{c['path']}: the amendment does not amend 1.0.0 as written")
        require(not same(c["v1_0_0"], c["v1_1_0"]), f"{c['path']}: the change changes nothing")
    for a in additions:
        k = split(a["path"])
        require(not has(base, k), f"{a['path']}: an addition may not overwrite a 1.0.0 value")
        parent = get(base, k[:-1]) if len(k) > 1 and has(base, k[:-1]) else (base if len(k) == 1 else None)
        require(isinstance(parent, dict), f"{a['path']}: an addition needs an existing 1.0.0 object as its parent")
        require(a["value"] is not None, f"{a['path']}: an empty addition")
    before = _text(base)
    spec = copy.deepcopy(dict(base))
    for c in changes:
        _put(spec, split(c["path"]), c["v1_1_0"])
    for a in additions:
        _put(spec, split(a["path"]), a["value"])
    require(_text(base) == before, "building the effective specification mutated 1.0.0")
    _check_sections(value["amendment"]["sections"], base, spec, changes, additions)
    require(spec["id"] == ID and spec["version"] == VERSION, "effective identity")
    return spec


def _check_sections(sections, base, spec, changes, additions) -> None:
    amended = {split(c["path"])[0] for c in changes}
    added = {split(a["path"])[0] for a in additions if len(split(a["path"])) == 1}
    extended = {split(a["path"])[0] for a in additions if len(split(a["path"])) > 1} - amended
    unchanged = set(base) - amended - extended
    want = dict(unchanged=unchanged, amended=amended, extended=extended, added=added)
    for kind in SECTION_KINDS:
        got = sections[kind]
        require(isinstance(got, list) and len(got) == len(set(got)), f"amendment.sections.{kind}: not a list of names")
        require(set(got) == want[kind], f"amendment.sections.{kind} is {sorted(got)}, the paths give "
                                        f"{sorted(want[kind])}")
    for k in unchanged:
        require(same(spec[k], base[k]), f"{k}: listed as unchanged but differs")
    require(set(spec) == set(base) | added, "the effective sections are not 1.0.0's plus the added ones")


# =========================================================================== consistency of the effective 1.1.0
def _strings(obj: Any, path: str = ""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _strings(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        yield path, obj


def contradictions(spec: Mapping[str, Any]) -> List[Dict[str, str]]:
    """1.0.0 wording that conflicts with the reclassification, wherever it occurs (empty for the effective 1.1.0)."""
    return [dict(path=p, phrase=phrase, conflict=why)
            for p, s in _strings(spec) for phrase, why in CONFLICTS if phrase in s]


def decisions(value: Mapping[str, Any], spec: Mapping[str, Any], base: Mapping[str, Any]) -> Dict[str, bool]:
    """Every accepted methodological decision checked against its machine-readable representation."""
    c, b = spec, base
    pc = c.get("primary_claim", {})
    ab = c.get("ablations", {})
    q = c["continuation"]["qualifies"]
    margins = c["comparisons"]["margins"]
    checks = {
        # statistical qualification: preserved requirements
        "floors_preserved": lambda: same(c["constraints"]["floors"], b["constraints"]["floors"]) and
            c["constraints"]["floors"]["glass"] == dict(precision=0.33, npv=0.957, effective_recall=0.63) and
            c["constraints"]["floors"]["opaque"] == dict(precision=0.45, npv=0.952, effective_recall=0.52),
        "tolerances_preserved": lambda: same(c["constraints"]["outer_achievement"], b["constraints"]["outer_achievement"]),
        "support_preserved": lambda: same(c["constraints"]["support"], b["constraints"]["support"]) and
            same(c["feature_abstention"]["support"], b["feature_abstention"]["support"]),
        "populations_preserved": lambda: same(c["populations"], b["populations"]),
        "fitting_lock_preserved": lambda: same(c["constraints"]["fitting_lock"], b["constraints"]["fitting_lock"]),
        "stability_and_support_items_preserved": lambda: same([q[0], q[3], q[4]],
            [b["continuation"]["qualifies"][i] for i in (0, 4, 5)]),
        "bootstrap_preserved": lambda: same(c["comparisons"]["uncertainty"], b["comparisons"]["uncertainty"]) and
            "12,000 replicates, seed 4506" in c["comparisons"]["uncertainty"],
        "matching_rule_preserved": lambda: same({k: v for k, v in c["comparisons"]["matching"].items() if k != "infeasible"},
            {k: v for k, v in b["comparisons"]["matching"].items() if k != "infeasible"}) and
            c["comparisons"]["matching"]["window"] == 0.005 and
            "never widened, interpolated or relaxed" in c["comparisons"]["matching"]["infeasible"],
        "r1_r2_enrichment_descriptive": lambda: not any(("R1" in i or "R2" in i or "enrichment" in i) for i in q) and
            margins["R1"] == 0.1 and margins["R2"] == 0.1 and
            any("R1 and R2 computed exactly as registered" in i for i in c["reporting"]["descriptive_panel"]) and
            any("enrichment" in i for i in c["reporting"]["descriptive_panel"]) and
            not any(("R1" in x["condition"] or "R2" in x["condition"] or "enrichment" in x["condition"])
                    for x in ab["qualification_conditions"]),
        # the primary claim
        "primary_claim_is_constrained_coverage": lambda: pc["name"] == "improved constrained coverage" and
            pc["endpoint"] == "comparisons.endpoints.constrained_coverage" and
            "constrained_coverage" in c["comparisons"]["endpoints"] and
            pc["margin"] == 0.01 == margins["constrained_coverage"] == margins["A_model"] and
            pc["improved_requires"] == dict(lower_bound_above_margin=True, pooled_benefit_above_fold_sd=True,
                                            positive_folds_min=4, folds=5) and
            any("primary claim (primary_claim)" in i for i in q),
        "exact_candidate_floor_attainment": lambda: pc["candidate_floor_attainment"] == "met",
        "at_least_one_exact_comparator": lambda: pc["min_exact_comparators"] == 1 and pc["comparators"] == ["C_ref", "C_std"],
        "improvement_against_every_exact_comparator": lambda: pc["required_verdict"] == "improved" and
            pc["required_against"] == "every_exact_comparator",
        "safeguards_in_their_roles": lambda: pc["safeguards"]["class_retention_drop_max"] == 0.02 and
            pc["safeguards"]["effective_recall_drop_max"] == 0.02 and
            pc["safeguards"]["selective_risk_increase_max"] == 0.005 == margins["risk_practical"] and
            "0.02" in q[2] and "0.005" in q[2],
        "no_exact_comparator_no_route": lambda: pc["no_exact_comparator"]["qualification_route"] is False and
            pc["no_exact_comparator"]["primary_claim"] == "not assessable" and
            "no exact comparator (primary claim not assessable)" in c["continuation"]["otherwise"],
        "near_feasible_and_unavailable_classified": lambda: pc["pairings"]["near_feasible"]["qualifying"] is False and
            pc["pairings"]["near_feasible"]["blocks_qualification"] is False and
            pc["pairings"]["near_feasible"]["verdict_computed"] is True and
            pc["pairings"]["unavailable"]["verdict_computed"] is False and
            pc["pairings"]["materially_infeasible"]["verdict_computed"] is False and
            pc["pairings"]["exact"]["qualifying"] is True and sorted(pc["pairings"]) == sorted(STATUSES),
        "multiplicity_not_relaxed": lambda: "m does not change with the comparators' status" in
            c["comparisons"]["multiplicity"]["candidate"] and
            "(m = 4 for a candidate" in c["comparisons"]["multiplicity"]["candidate"] and
            "5 for GLASS-B and OPAQUE-C, +1 with F1" in c["comparisons"]["multiplicity"]["candidate"] and
            same(c["comparisons"]["multiplicity"]["arm"], b["comparisons"]["multiplicity"]["arm"]),
        "k_rule": lambda: c["comparisons"]["multiplicity"]["k_count"]["at_registration"] == dict(glass=1, opaque=2) and
            c["comparators"]["rules"]["counted_in_k"] is False,
        "axis_family_fixed": lambda: c["comparisons"]["multiplicity"]["axis_family"]["tests"] == 10 ==
            len(c["comparisons"]["multiplicity"]["axis_family"]["axes"]) *
            len(c["comparisons"]["multiplicity"]["axis_family"]["comparators"]),
        # comparators
        "comparators_registered": lambda: {"C_ref", "C_std", "C_env"} <= set(c["comparators"]) and
            c["comparators"]["C_env"] == dict(definition=c["comparators"]["C_env"]["definition"], role="descriptive",
                                              verdict=False, substitutes_for_unavailable_comparator=False) and
            sorted(c["comparators"]["status_rule"]["levels"]) == sorted(STATUSES) and
            c["comparators"]["rules"]["estimator_fits"] == 0 and
            c["comparators"]["rules"]["replaced_or_re_chosen"] is False and
            "fails closed" in c["comparators"]["C_std"]["alignment"],
        # conditional screens
        "screen_definitions_registered": lambda: c["screens"]["bands"]["count"] == 10 and
            c["screens"]["bands"]["order"] == "descending" and c["screens"]["bands"]["band_0"] == "highest" and
            c["screens"]["e3_router_evidence"]["applies_to"] == ["GLASS-B", "OPAQUE-C"] and
            all(c["screens"][s]["support"]["rows_min"] == 30 and c["screens"][s]["support"]["errors_min"] == 5 and
                c["screens"][s]["support"]["correct_min"] == 5 for s in ("e3_router_evidence", "feature_abstention")) and
            ">= 30 rows with >= 5 errors and >= 5 correct" in c["feature_abstention"]["support"] and
            c["screens"]["feature_abstention"]["tier"] == "gate only; opens nothing by itself" and
            "never an outer row or outer label" in c["screens"]["population"] and c["screens"]["estimator_fits"] == 0,
        "opening_conditions_preserved": lambda: same(c["prototypes"], b["prototypes"]) and
            same(c["feature_abstention"], b["feature_abstention"]) and
            all(has(b, split(p)) for p in c["screens"]["opening_conditions"]),
        "feature_construction_accounted": lambda: "not an estimator fit" in
            c["budgets"]["deterministic_feature_construction"]["classification"] and
            c["budgets"]["deterministic_feature_construction"]["charge"] ==
            dict(estimator_fits=0, configurations=0, iterations=0, k=0, reserve=0) and
            same(c["budgets"]["measurement"], b["budgets"]["measurement"]) and
            c["screens"]["feature_construction"] == "budgets.deterministic_feature_construction",
        "diagnostic_separate_from_screens": lambda: c["screens"]["separate_from"].startswith(
            "diagnostics.ebm_reference_band_screen") and
            "separate from screens.e3_router_evidence" in c["diagnostics"]["ebm_reference_band_screen"]["role"],
        # correction mechanisms
        "mechanism_families_preserved": lambda: c["correction_mechanisms"]["permitted_families"] == dict(
            glass=["filter level and selection", "Pass 2 gate calibration and instrumentation",
                   "integrated positive-side allocation"],
            opaque=["the A0 leakage cap and band allocation", "B0 cut transfer", "B0 head differentiation"]),
        "first_iterations_g1_a0l": lambda: c["correction_mechanisms"]["recommended_first_iterations"]["glass"]["id"] == "G-1"
            and c["correction_mechanisms"]["recommended_first_iterations"]["opaque"]["id"] == "A0-L",
        "no_opaque_b0_correction": lambda: c["correction_mechanisms"]["opaque_b0_correction"]["planned"] is False and
            set(c["correction_mechanisms"]["currently_justified"].values()) == {False},
        "rejection_reasons_reported": lambda: "per_candidate" in c["reporting"]["gate_rejections"] and
            "aggregate" in c["reporting"]["gate_rejections"] and
            c["reporting"]["gate_rejections"]["role"].startswith("reporting only"),
        "ceilings_preserved": lambda: all(same(c["budgets"][k], b["budgets"][k]) for k in b["budgets"]
                                          if k != "required_ablations") and
            same(c["continuation"]["correction_cycle"], b["continuation"]["correction_cycle"]),
        "g1_noop_stop_consumes_iteration": lambda: c["stopping"]["S0"]["applies_to"] == "G-1" and
            c["stopping"]["S0"]["consumes_iteration"] is True and c["stopping"]["S0"]["estimator_fits"] == 0 and
            c["stopping"]["coverage_futility_rule"] is False,
        # ablations: Phase 3 (research decision, 2026-12-22)
        "ablations_phase3_not_a_prerequisite": lambda: ab["phase"].startswith("Phase 3") and
            len(ab["not_a_prerequisite_for"]) == 4 and not any("A_model" in x or "ablation" in x for x in q) and
            "ablation" not in c["continuation"]["otherwise"] and
            c["budgets"]["required_ablations"].startswith("No ablation is required in PR 48") and
            not any("ablation" in x and "Phase 3" not in x for x in c["phase2_exit"]) and
            "required ablation" not in json.dumps(c["retention"]),
        "no_ablation_charged_in_pr48": lambda: c["budgets"]["correction_candidates"] == CANDIDATE_CHARGING and
            same(c["budgets"]["conditional_alternatives"], b["budgets"]["conditional_alternatives"]) and
            same(c["budgets"]["priority"], b["budgets"]["priority"]),
        "ablation_definitions_kept_for_phase3": lambda: same(c["comparisons"]["ablation_outcomes"],
                                                             b["comparisons"]["ablation_outcomes"]) and
            same(c["comparisons"]["endpoints"]["A_model"], b["comparisons"]["endpoints"]["A_model"]) and
            margins["A_model"] == b["comparisons"]["margins"]["A_model"],
        "qualification_conditions_keyed": lambda: tuple(x["key"] for x in ab["qualification_conditions"]) ==
            QUALIFICATION_KEYS and len(q) == 5 and [x.split(":")[0].split(" (")[0] for x in q] ==
            ["constraints", "primary claim", "safeguards against every exact comparator, at the same two locked points",
             "stability", "support flag on pooled and every fold"],
        "contribution_not_claimed": lambda: ab["contribution"].startswith("not established in PR 48") and
            "establishes no component contribution" in ab["qualification"],
        "traces_preserved_for_phase3": lambda: all(w in ab["preserved_for_phase3"] for w in (
            "row-level decision traces", "upstream evidence", "matched comparison")) and
            ab["multiplicity"].startswith("unchanged"),
        # retention and preservation
        "dominance_requires_all_axes": lambda: c["retention"]["dominance_rule"]["can_assign_dominated_in_pr48"] is False
            and c["retention"]["dominance_rule"]["missing_margin_or_evidence"] == "dominance_not_established"
            and same(c["retention"]["dominance_rule"]["margins"], {
                "coverage": 0.01, "effective_recall": 0.02, "selective_risk_fp1_fn2": 0.005,
                "precision": None, "npv": None}),
        "economic_illustrations_inert": lambda: sum(
            e["id"] == "step4a_economic_illustrations" for e in c["exposure_ledger"]["entries_at_registration"]) == 1
            and all(e["selection_authority"] is False and e["qualification_authority"] is False
                    and e["outer_labels"] == "none newly released"
                    and same(e["assumptions_usd"], {"subscription_value": 100, "contact_costs": [5, 4]})
                    for e in c["exposure_ledger"]["entries_at_registration"]
                    if e["id"] == "step4a_economic_illustrations"),
        "five_disposition_levels": lambda: c["dispositions"]["levels"] == [
            "statistical_qualification", "experimental_preservation", "phase3_designation", "full_training",
            "deployment_eligibility"] and c["dispositions"]["deployment_eligibility"]["conferred_by_pr48"] is False,
        "uncapped_preservation": lambda: c["dispositions"]["experimental_preservation"]["cap"] is None and
            c["preservation"]["experimental"]["cap"] is None,
        "designation_cap_two": lambda: c["retention"]["designation"]["max_non_reference_per_arm"] == 2 ==
            c["dispositions"]["phase3_designation"]["max_non_reference_per_arm"] and
            c["retention"]["designation"]["reference"].startswith("always designated"),
        "full_training_rule_preserved": lambda: same(c["full_training"], b["full_training"]) and
            same(c["budgets"]["reserved"]["full_training"], b["budgets"]["reserved"]["full_training"]),
        "phase2_exit_criteria": lambda: len(c["phase2_exit"]) == 6,
        "economic_scope_clauses": lambda: sorted(c["scope"]["verdict_scope"]) == [
            "consequence", "glass_configuration", "loss_and_floors"] and
            same({k: v for k, v in c["scope"].items() if k in b["scope"]}, b["scope"]),
        "deferrals": lambda: any("economic evaluation" in x for x in c["scope"]["outside_pr48"]["phase3"]) and
            any("architectural retirement" in x for x in c["scope"]["outside_pr48"]["phase3"]) and
            any("Stage 2 configuration study" in x for x in c["scope"]["outside_pr48"]["phase3"]) and
            any("developer experimentation environment" in x for x in c["scope"]["outside_pr48"]["pr49"]),
        "exposure_ledger": lambda: len(c["exposure_ledger"]["entries_at_registration"]) >= 1 and
            all(e["kind"] == "historical" for e in c["exposure_ledger"]["entries_at_registration"]),
        # completed diagnostics
        "band_0_is_highest": lambda: "band 0 holds the highest EBM scores" in
            c["diagnostics"]["ebm_reference_band_screen"]["bands"],
        "diagnostic_outcome_and_disposition": lambda: c["diagnostics"]["ebm_reference_band_screen"]["outcome"] == dict(
            kind="historical", glass="negative", opaque="negative",
            items=c["diagnostics"]["ebm_reference_band_screen"]["outcome"]["items"]) and
            c["diagnostics"]["ebm_reference_band_screen"]["disposition"]["opaque"] == "informational" and
            "not a universal absence" in c["diagnostics"]["ebm_reference_band_screen"]["interpretation"],
        "phase3_hypothesis_inert": lambda: c["diagnostics"]["ebm_reference_band_screen"]["phase3_hypothesis"][
            "influences"] == dict(qualification_thresholds=False, opening_conditions=False, correction_mechanisms=False),
        # registration timing: local write-once records inside the single Commit 4
        "registration_local_write_once": lambda: sorted(c["registration"]["kinds"]) == sorted(REGISTRATION_KINDS) and
            "one Git commit holding Step 4A and Step 4B" in c["registration"]["roadmap"] and
            "never overwritten, replaced or deleted" in c["registration"]["rules"]["write_once"] and
            "not chronology to a third party" in c["registration"]["limitations"][0] and
            "registration.kinds.hypothesis" in c["timing"]["iteration_1"] and
            "before any code change or fit for that iteration" in c["timing"]["iteration_1"],
        "no_intermediate_commit_requirement": lambda: not any(
            phrase in text.lower() for text in [value["status"], *[t for _, t in _strings(c)]]
            for phrase in INTERMEDIATE_COMMIT_PHRASES),
        # history (not requirements)
        "both_iterations_available": lambda: value["history"]["correction_cycle"]["glass"] ==
            dict(iterations_consumed=0, iterations_available=2) and
            value["history"]["correction_cycle"]["opaque"]["iterations_consumed"] == 0 and
            value["history"]["correction_cycle"]["opaque"]["iterations_available"] == 2,
        "historical_dispositions_stand": lambda: value["history"]["dispositions_under_1_0_0"]["status"] ==
            "final; unchanged by this amendment" and "history" not in spec,
    }
    out = {}
    for name, fn in checks.items():
        try:
            out[name] = bool(fn())
        except (KeyError, TypeError, IndexError, AttributeError):
            out[name] = False
    return out


# =========================================================================== evidence
def tracked_evidence(value: Mapping[str, Any]) -> Dict[str, Any]:
    """Every tracked binding re-derived from the repository: registrations by canonical digest and pin, run records
    through their sidecars and content digests."""
    ev = value["evidence"]
    regs = []
    for r in ev["tracked_registrations"]:
        body = load(K.BANK / r["path"])
        digest = canonical(body)
        module = importlib.import_module(r["pin"][:-3].replace("/", "."))
        require(digest == r["canonical_sha256"] == module.SHA256, f"{r['path']}: registration digest or pin")
        require((body.get("id"), body.get("version")) == (r["id"], r["version"]), f"{r['path']}: identity")
        regs.append(r["name"])
    recs = []
    for r in ev["tracked_records"]:
        rec = records.read_run_record(r["run_id"], r["name"], root=K.BANK / r["root"])
        require(rec["content_sha256"] == r["content_sha256"], f"{r['run_id']}/{r['name']}: content digest")
        recs.append(f"{r['run_id']}/{r['name']}")
    for e in ev["external"]:
        require(isinstance(e.get("sha256"), str) and _HEX64.fullmatch(e["sha256"]), f"{e.get('file')}: digest")
        require(isinstance(e.get("required"), bool), f"{e.get('file')}: required flag")
    return dict(registrations=regs, records=recs, external_declared=len(ev["external"]))


def external_evidence(value: Mapping[str, Any], folders, *, limit: int = 512 << 20) -> Dict[str, Any]:
    """The external evidence found under one or more folders by digest (raw bytes, then LF-normalised), whatever the
    files are called. Read-only. A path is reported relative to its folder (prefixed by the folder's index when
    several are given)."""
    folders = [Path(folders)] if isinstance(folders, (str, os.PathLike)) else [Path(f) for f in folders]
    require(folders, "no evidence folder given")
    for folder in folders:
        require(folder.is_dir(), f"no such folder: {folder}")
    seen: Dict[str, List[str]] = {}
    skipped = []
    for i, folder in enumerate(folders):
        for dirpath, _, files in os.walk(folder):
            for f in files:
                p = Path(dirpath) / f
                try:
                    if p.stat().st_size > limit:
                        skipped.append(str(p))
                        continue
                    data = p.read_bytes()
                except OSError:
                    skipped.append(str(p))
                    continue
                rel = str(p.relative_to(folder)) if len(folders) == 1 else f"[{i}] {p.relative_to(folder)}"
                for d in {hashlib.sha256(data).hexdigest(), hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()}:
                    seen.setdefault(d, []).append(rel)
    items = []
    for e in value["evidence"]["external"]:
        items.append(dict(file=e["file"], sha256=e["sha256"], required=e["required"], found=seen.get(e["sha256"], [])))
    missing = [i["file"] for i in items if i["required"] and not i["found"]]
    return dict(folders=[str(f) for f in folders], items=items, required_missing=missing, skipped=skipped,
                verified=sum(bool(i["found"]) for i in items), declared=len(items))


# =========================================================================== reading the amendment
def read(path: Optional[Path] = None, *, full: bool = False, pin: Optional[str] = None) -> Tuple[Dict, Dict, Dict]:
    """(amendment, 1.0.0, effective 1.1.0), after every check. ``pin`` defaults to ``amendment_pin.SHA256``."""
    value = load(AMENDMENT if path is None else path)
    require(canonical(value) == (SHA256 if pin is None else pin),
            "the amendment differs from its pin (selective_cascade/amendment_pin.py): register a new version")
    _check_identity(value)
    base = authenticate_base(value, full=full)
    spec = check(value, base)
    bad = [name for name, ok in decisions(value, spec, base).items() if not ok]
    require(not bad, f"accepted decisions not represented as registered: {bad}")
    found = contradictions(spec)
    require(not found, f"the effective specification keeps conflicting 1.0.0 wording: {found}")
    tracked_evidence(value)
    return value, base, spec


def specification(path: Optional[Path] = None, *, full: bool = False) -> Dict[str, Any]:
    """The effective pr48-decision-contract 1.1.0."""
    return read(path, full=full)[2]


def governing(commit: int) -> Dict[str, Any]:
    """The contract that governs a PR 48 commit: 1.0.0 for Commits 1-3 (historical, unchanged), the effective 1.1.0 for
    Commits 4-6 steps registered after the amendment."""
    require(isinstance(commit, int) and not isinstance(commit, bool) and 1 <= commit <= 6, f"no PR 48 commit {commit!r}")
    return K.registration() if commit <= 3 else specification()


# =========================================================================== the registered decision rules
def _claim(spec: Mapping[str, Any]) -> Mapping[str, Any]:
    return spec["primary_claim"]


def pairing(candidate: str, comparator: str, spec: Mapping[str, Any]) -> Dict[str, Any]:
    """What a candidate / comparator pairing establishes (primary_claim.pairings and the candidate cases)."""
    require(candidate in STATUSES and comparator in STATUSES, f"statuses must be among {STATUSES}")
    rule = dict(_claim(spec)["pairings"][comparator])
    if candidate == "unavailable":
        return dict(verdict_computed=False, qualifying=False, blocks_qualification=False,
                    basis="candidate_unavailable")
    qualifying = rule["qualifying"] and candidate == "exact"
    return dict(verdict_computed=rule["verdict_computed"], qualifying=qualifying,
                blocks_qualification=rule.get("blocks_qualification", False),
                basis=comparator if candidate == "exact" else "candidate_not_met_exactly")


def primary_claim(candidate: str, comparators: Mapping[str, Tuple[str, Optional[str]]],
                  spec: Mapping[str, Any]) -> Dict[str, Any]:
    """The primary-claim decision from the candidate's status and each comparator's (status, verdict). Every
    registered comparator must be given, whatever its status, so a lost comparator never loosens the rule."""
    pc = _claim(spec)
    require(sorted(comparators) == sorted(pc["comparators"]), f"comparators must be exactly {pc['comparators']}")
    exact = [n for n in pc["comparators"] if comparators[n][0] == "exact"]
    pairs = {}
    for n in pc["comparators"]:
        status, verdict = comparators[n]
        pairs[n] = pairing(candidate, status, spec)
        if pairs[n]["verdict_computed"]:
            require(verdict in VERDICTS, f"{n}: a computed verdict must be one of {VERDICTS}")
        else:
            require(verdict is None, f"{n}: no verdict is computed for this pairing")
    if candidate != "exact":
        return dict(assessable=bool(exact), qualifies=False, exact=exact, pairs=pairs,
                    reason="candidate_not_met_exactly")
    if len(exact) < pc["min_exact_comparators"]:
        return dict(assessable=False, qualifies=False, exact=exact, pairs=pairs,
                    reason=pc["no_exact_comparator"]["disposition"])
    ok = all(comparators[n][1] == pc["required_verdict"] for n in exact)
    return dict(assessable=True, qualifies=ok, exact=exact, pairs=pairs,
                reason="improved_against_every_exact_comparator" if ok else "not_improved_against_every_exact_comparator")


def qualification(conditions: Mapping[str, bool], spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Predictive qualification under continuation.qualifies (``ablations.qualification_conditions``). Every
    registered condition must be supplied by its registered key as a boolean: an unregistered key (an ablation result
    included) or a missing key is refused, so arbitrary or incomplete evidence cannot establish qualification. The
    result never establishes a component contribution (Phase 3)."""
    keys = tuple(x["key"] for x in spec["ablations"]["qualification_conditions"])
    require(keys == QUALIFICATION_KEYS, "the registered qualification conditions changed")
    unknown = sorted(set(conditions) - set(keys))
    missing = [k for k in keys if k not in conditions]
    require(not unknown, f"unregistered qualification evidence refused: {unknown}")
    require(not missing, f"incomplete qualification evidence: {missing}")
    require(all(isinstance(conditions[k], bool) for k in keys), "qualification conditions must be booleans")
    blocking = [k for k in keys if not conditions[k]]
    return dict(qualified=not blocking, blocking=blocking, ablations_required=False,
                contribution="not established in PR 48 (Phase 3: ablations)")


def primary_family_size(kind: str, *, feature_conditioned: bool = False) -> int:
    """m of comparisons.multiplicity.candidate: 4 for an initial-prototype design and its correction variants, 5 for a
    four-stage alternative, +1 with F1. Independent of the comparators' status."""
    require(kind in ("initial_design", "four_stage"), f"kind {kind!r}")
    return (4 if kind == "initial_design" else 5) + (1 if feature_conditioned else 0)


def selection_adjusted_level(m: int, k: int) -> float:
    """The descriptive selection-adjusted level 1 - 0.05 / (m K)."""
    require(isinstance(m, int) and isinstance(k, int) and m >= 1 and k >= 1, "m and K are positive integers")
    return 1 - 0.05 / (m * k)


# =========================================================================== CLI
def summary(value, base, spec, *, full: bool, evidence: Optional[Sequence[Path]]) -> Dict[str, Any]:
    out = dict(
        amendment=dict(path=str(AMENDMENT.relative_to(K.BANK)), id=value["id"], version=value["version"],
                       canonical_sha256=canonical(value), pinned=True),
        base=dict(path=BASE_PATH, version=base["version"], canonical_sha256=canonical(base),
                  file_sha256_lf=sha256_lf(K.REGISTRATION), pinned=True,
                  full_authentication="passed" if full else "not run (use --full)"),
        changes=len(value["changes"]), additions=len(value["additions"]),
        sections={k: len(v) for k, v in value["amendment"]["sections"].items()},
        decisions=dict(checked=len(decisions(value, spec, base)), failed=[]),
        contradictions=[], tracked_evidence=tracked_evidence(value),
        effective_sha256=records.content_digest({"specification": spec}),
        fits=0, writes=0, outer_labels=0)
    if evidence is not None:
        out["external_evidence"] = external_evidence(value, evidence)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m selective_cascade.amendment",
                                description="Authenticate pr48-decision-contract 1.1.0 (read-only).")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--authenticate", action="store_true", help="every check; print a summary")
    g.add_argument("--digest", action="store_true", help="the amendment's canonical digest and the pin")
    g.add_argument("--effective", action="store_true", help="print the effective 1.1.0 (canonical JSON)")
    p.add_argument("--full", action="store_true", help="with --authenticate: also contract.authenticate(1.0.0)")
    p.add_argument("--evidence", metavar="DIR", type=Path, nargs="+",
                   help="with --authenticate: find the external evidence under these folders")
    args = p.parse_args(argv)
    try:
        if args.digest:
            value = load(AMENDMENT)
            got = canonical(value)
            print(json.dumps(dict(path=str(AMENDMENT.relative_to(K.BANK)), canonical_sha256=got, pin=SHA256,
                                  equal=got == SHA256), indent=1))
            return 0 if got == SHA256 else 1
        value, base, spec = read(full=args.full)
        if args.effective:
            print(json.dumps(spec, indent=1, sort_keys=True, ensure_ascii=False))
            return 0
        out = summary(value, base, spec, full=args.full, evidence=args.evidence)
        print(json.dumps(out, indent=1, ensure_ascii=False))
        if args.evidence is not None and out["external_evidence"]["required_missing"]:
            return 2
        return 0
    except (K.ContractError, records.RecordError, OSError, ValueError) as exc:
        print(json.dumps(dict(authenticated=False, error=f"{type(exc).__name__}: {exc}"), indent=1), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
