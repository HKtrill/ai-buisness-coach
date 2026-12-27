"""PR 48 Commit 4, Step 4A: the registered evaluation of a correction-cycle candidate, shared by every correction
runner and sealed (registry kind comparator_implementation) before any candidate exists.

A runner supplies its candidate's outer actions with their row ids (which must be the release's rows, in its order),
whether its fitting locks were feasible in every fold, whether its integrity checks passed, and its descriptive panel
(R1/R2, enrichment: computed by the existing Commit 2-3 endpoint code). This module then:

* reads the sealed comparator release and verifies its arrays (statuses and outer actions of C_ref and C_std);
* binds the comparator-curve seal's outer labels, which are already released and recorded as exposed;
* computes the candidate's outer status under the comparators' status rule;
* forms the primary-claim pairings, protocol 1.0.1 verdicts, safeguards and intersection-union decision
  (``comparators.assess``, candidate-level Bonferroni at 1 - 0.05/m, m from ``comparisons.multiplicity.candidate``);
* reports the descriptive selection-adjusted interval at 1 - 0.05/(mK), K from ``candidate_count``;
* computes fold stability (SD, ddof 1, <= 0.05) and the support flag (pooled and every fold);
* evaluates the keyed predictive qualification (``amendment.qualification``) and the five disposition levels.

Qualification is predictive only. No component contribution or complementarity is claimed: that is Phase 3
(amendment ``ablations``). No level is inferred from another (``dispositions.rule``)."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np

from . import contract as K

ARMS = ("glass", "opaque")
FOLDS = tuple(range(5))


def require(ok, message: str) -> None:
    K.require(ok, f"evaluation: {message}")


def support_flag(point: Mapping[str, Any]) -> bool:
    """constraints.support at one point: coverage >= 0.50, each class retention >= 0.50, >= 20 retained rows of each
    class."""
    if point["coverage"] is None:
        return False
    rp, rn = point["retention_positive"], point["retention_negative"]
    return bool(point["coverage"] >= .5 and rp is not None and rn is not None and rp >= .5 and rn >= .5 and
                point["tp"] + point["fn"] >= 20 and point["fp"] + point["tn"] >= 20)


def outer_inputs(registry) -> Dict[str, Any]:
    """The verified comparator release (statuses, outer actions) and the seal's already-released outer labels on the
    same rows in the same order."""
    from . import comparators as C
    from . import curves as CV
    chain = registry.verify(inputs=True)
    rel = chain.find("comparator_release")
    require(rel is not None, "the comparators' outer release is not registered")
    arrays = registry.load_arrays(rel)
    bound = CV.bind(C.SEAL_RUN, root=K.ROOT, content_sha256=C.SEAL_CONTENT, arrays=True, only=("rows", "y", "fold"))
    require(bound["content_sha256"] == rel["body"]["binding"]["seal_content"], "the seal differs from the release's")
    b = bound["arrays"]
    require(np.array_equal(np.asarray(b["rows"], np.int64), arrays["rows"]) and
            np.array_equal(np.asarray(b["fold"]).astype(int), arrays["fold"].astype(int)),
            "the seal's rows or folds differ from the release's")
    comps = {a: {c: dict(status=rel["body"]["statuses"][a][c], actions=arrays.get(f"{a}.{c}.action"))
                 for c in C.COMPARATORS} for a in ARMS}
    for a in ARMS:
        for c, v in comps[a].items():
            require((v["status"] == "unavailable") == (v["actions"] is None),
                    f"{a} {c}: the release's status and arrays disagree")
    return dict(y=np.asarray(b["y"]).astype(int), fold=arrays["fold"].astype(int), rows=arrays["rows"],
                comparators=comps, release=rel["content_sha256"])


def candidate_count(chain, arm: str, spec: Mapping[str, Any], *, scoring: int = 1) -> int:
    """K (comparisons.multiplicity.k_count): the arm's candidates counted at registration, plus every Commit 4-5
    candidate the chain already records as having reached outer scoring (scored or descriptive outcomes, whatever their
    disposition), plus the ``scoring`` candidates being scored now. Comparator locks are never counted."""
    kc = spec["comparisons"]["multiplicity"]["k_count"]
    require(arm in ARMS and int(scoring) >= 1, "K needs an arm and at least the candidate being scored")
    done = sum(int(r["body"]["detail"].get("candidates_scored", 1)) for r in chain.all("iteration_outcome")
               if r["body"]["arm"] == arm and r["body"]["scored"])
    return int(kc["at_registration"][arm]) + done + int(scoring)


def statistical_level(status: str, assessment: Mapping[str, Any], q: Mapping[str, Any],
                      integrity_resolved: bool) -> str:
    """The statistical-qualification disposition (continuation.otherwise, primary_claim.candidate_not_met_exactly):
    a failed named criterion outweighs an inconclusive one, and insufficient evidence (near-feasible floors, no exact
    comparator, an inconclusive protocol verdict) is never reported as failed. The candidate's own floors decide
    before its claim: a near-feasible candidate is inconclusive, a materially infeasible one failed, and neither is
    judged on a claim or safeguards it cannot be assessed on."""
    if q["qualified"]:
        return "qualified"
    if not integrity_resolved:
        return "unresolved: incomplete"
    claim, failed, inconclusive = assessment["claim"], [], []
    for k in q["blocking"]:
        if k == "outer_floors_met_exactly":
            (inconclusive if status == "near_feasible" else failed).append(
                "near-feasible" if status == "near_feasible" else k)
        elif k in ("primary_claim_improved", "safeguards_met"):
            if status != "exact":
                continue
            if not claim["assessable"]:
                inconclusive.append("no exact comparator (primary claim not assessable)")
            elif k == "safeguards_met":
                failed.append(k)
            else:
                open_ = {assessment["comparators"][c]["contrast"]["verdict"] for c in claim["exact"]} - {"improved"}
                (inconclusive if open_ == {"inconclusive"} else failed).append(k)
        else:
            failed.append(k)
    if failed:
        return f"failed: {failed[0]}"
    require(inconclusive, f"no disposition for the blocking conditions {q['blocking']}")
    return f"inconclusive: {inconclusive[0]}"


def evaluate(arm: str, actions, *, rows, outer: Mapping[str, Any], spec: Mapping[str, Any],
             locks_feasible_every_fold: bool, integrity_resolved: bool, K_candidates: int,
             kind: str = "initial_design", feature_conditioned: bool = False,
             descriptive: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The registered evaluation of one candidate (module docstring); pure given its inputs. ``outer`` is
    ``outer_inputs``' result: the candidate is compared with its own arm's comparators on the release's rows only."""
    from . import amendment as AM
    from . import comparators as C
    require(arm in ARMS, f"unknown arm {arm!r}")
    y, fold, comparators = (np.asarray(outer["y"]).astype(int), np.asarray(outer["fold"]).astype(int),
                            outer["comparators"][arm])
    require(np.array_equal(np.asarray(rows, np.int64), np.asarray(outer["rows"], np.int64)),
            "the candidate's rows are not the release's rows in its order")
    a = np.asarray(actions).astype(int)
    require(len(a) == len(y) == len(fold) and np.isin(a, (-1, 0, 1)).all(), "candidate actions do not fit the rows")
    require(locks_feasible_every_fold, "a candidate without a feasible lock in every fold is recorded as infeasible "
                                       "(stopping.S2), never scored")
    floors = C.floors_of(spec, arm)
    tol = spec["constraints"]["outer_achievement"]["tolerance"][arm]
    pooled = C.action_point(y, a)
    folds = {str(k): C.action_point(y[fold == k], a[fold == k]) for k in FOLDS}
    status = C.status_of(dict(status="locked"), pooled, floors, tol)
    m = AM.primary_family_size(kind, feature_conditioned=feature_conditioned)
    assessment = C.assess(arm, status["status"], a, comparators, y, fold, m, spec)
    descriptive_level = AM.selection_adjusted_level(m, int(K_candidates))
    selection = {c: (None if v["contrast"] is None else
                     C.coverage_contrast(y, fold, a, comparators[c]["actions"], m * int(K_candidates),
                                         spec["primary_claim"]["margin"])["interval"])
                 for c, v in assessment["comparators"].items()}
    sd = float(np.std([folds[str(k)]["coverage"] for k in FOLDS], ddof=1))
    support = dict(pooled=support_flag(pooled), folds={k: support_flag(v) for k, v in folds.items()})
    support["met"] = bool(support["pooled"] and all(support["folds"].values()))
    conditions = dict(locks_feasible_every_fold=bool(locks_feasible_every_fold),
                      outer_floors_met_exactly=status["status"] == "exact",
                      primary_claim_improved=bool(assessment["claim"]["qualifies"]),
                      safeguards_met=bool(assessment["safeguards"]) and
                      all(g["all_met"] for g in assessment["safeguards"].values()),
                      stability=sd <= .05, support=support["met"], integrity_resolved=bool(integrity_resolved))
    q = AM.qualification(conditions, spec)
    level = statistical_level(status["status"], assessment, q, integrity_resolved)
    return dict(
        arm=arm, status=status, pooled=pooled, folds=folds, m=m, K=int(K_candidates), assessment=assessment,
        selection_adjusted=dict(level=descriptive_level, intervals=selection, role="descriptive"),
        stability=dict(fold_coverage_sd=sd, met=sd <= .05), support=support, conditions=conditions,
        qualification=q, descriptive=dict(descriptive or {}),
        dispositions=dict(
            statistical_qualification=level,
            experimental_preservation="preserved (automatic for every executed policy)",
            phase3_designation="not decided here (retention.designation; at most 2 non-reference policies per arm)",
            full_training="eligible under full_training.rule (Commit 6)" if q["qualified"] else "not eligible",
            deployment_eligibility="not conferred by PR 48 (Phase 3 only)"),
        contribution="not established in PR 48 (Phase 3: ablations)")
