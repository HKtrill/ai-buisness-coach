"""Whether each executed policy qualified, read from its authoritative records and never assumed.

Every conclusion needs at least two agreeing sources, and what can be derived again is derived again with the function
that wrote it:

* **GLASS-A0, OPAQUE-B0, OPAQUE-A0** (contract 1.0.0). The evaluation's disposition, derived again from its criteria
  (``a0.disposition``); the fold locks; and the final statement of it that contract 1.1.0 registers
  (``history.dispositions_under_1_0_0``). Both records must be the ones 1.1.0 binds by content digest.
* **G-1, A0-L, G-2** (contract 1.1.0). The iteration outcome from the verified registry chain, the stopping rule it
  names, the run records it binds, and the arm's stopping decision (``second_iteration``).
* **R-1** (amendment 1.2.0). The refinement outcome from the verified ledger; the evaluation's qualification derived again
  from its keyed conditions (``amendment.qualification``) and its statistical level (``evaluation.statistical_level``); and
  what the amendment itself says.

A missing source, an outcome outside the registered set or two sources that disagree is an error. A policy that did
qualify is reported as such, and the closeout then stops: retaining the reference would contradict
``continuation.otherwise``. Phase 3 designation is a separate decision and is not read here."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from .. import contract as K

#: dispositions under contract 1.0.0 that establish no qualification (``continuation.otherwise``; a0.disposition)
NOT_QUALIFYING_1_0_0 = ("infeasible", "failed", "inconclusive")
#: registered iteration outcomes that establish none: rule, whether outer rows were scored, and the disposition's opening
ITERATIONS = {"infeasible_S2": ("stopping.S2", "descriptive", "infeasible (stopping.S2)"),
              "no_op_S3": ("stopping.S3", False, "no-op (stopping.S3)")}


def _need(ok, policy: str, message: str) -> None:
    K.require(ok, f"closeout qualification: {policy}: {message}")


def _get(o: Any, path: str, policy: str) -> Any:
    """A field that must exist; a missing one is an error, never a default."""
    for part in path.split("."):
        _need(isinstance(o, Mapping) and part in o, policy, f"the record has no {path}")
        o = o[part]
    return o


def _infeasible_folds(locks: Mapping[str, Any], policy: str) -> List[int]:
    folds = _get(locks, "folds", policy)
    _need(sorted(folds) == [str(k) for k in range(5)], policy, "the lock record does not hold the five folds")
    status = {k: _get(f, "status", policy) for k, f in folds.items()}
    _need(set(status.values()) <= {"locked", "infeasible"}, policy, f"unexpected fold lock status {sorted(set(status.values()))}")
    return [int(k) for k in sorted(status) if status[k] == "infeasible"]


def _first_evaluation(policy: str, t: Mapping[str, Any], amendment: Mapping[str, Any]) -> Dict[str, Any]:
    from .. import a0 as A0
    ev, lock = t["evaluation"], _get(t["locks"], "status", policy)
    d = _get(ev, "disposition", policy)
    code = _get(d, "code", policy)
    _need(code in NOT_QUALIFYING_1_0_0, policy, f"the evaluation's disposition is {code!r}: not a registered "
                                                "non-qualifying outcome")
    _need(_get(ev, "status", policy) == lock and (code == "infeasible") == (lock == "infeasible") ==
          bool(_infeasible_folds(t["locks"], policy)), policy, "the locks, the evaluation status and the disposition disagree")
    again = A0.disposition(lock, ev.get("criteria") or {}, ev.get("comparisons") or {})
    _need(again == d, policy, "the recorded disposition does not follow from the recorded criteria")
    stated = _get(amendment, "history.dispositions_under_1_0_0", policy)
    _need(str(_get(stated, "status", policy)).startswith("final") and policy in stated and
          stated[policy].split(":")[0] == code, policy, "contract 1.1.0 states another final disposition")
    bound = {(x["run_id"], x["name"]): x["content_sha256"] for x in _get(amendment, "evidence.tracked_records", policy)}
    for name, digest in ((t["names"]["locks"], t["digests"]["locks"]),
                         (t["names"]["evaluation"], t["digests"]["evaluation"])):
        _need(bound.get((t["names"]["run"], name)) == digest, policy, f"{name} is not the record contract 1.1.0 binds")
    text = code + (f": {', '.join(d['criteria'])}" if d.get("criteria") else "") + (
        f"; {'; '.join(d['inconclusive'])}" if d.get("inconclusive") else "")
    return dict(qualified=False, code=code, statement=text,
                evidence=["evaluation disposition (derived again)", "fold locks", "contract 1.1.0 history"])


def _bound_run(policy: str, t: Mapping[str, Any]) -> Mapping[str, Any]:
    run = _get(t["outcome"], "detail.run", policy)
    _need(_get(run, "run_id", policy) == t["names"]["run"] and _get(run, "locks", policy) == t["digests"]["locks"], policy,
          "the outcome binds another run or lock record")
    if t["record"] is not None:
        _need(_get(run, "evaluation", policy) == t["digests"]["evaluation"] ==
              _get(t["outcome"], "detail.evaluation_record", policy), policy, "the outcome binds another evaluation")
    return run


def _iteration(policy: str, t: Mapping[str, Any], spec: Mapping[str, Any], arm: str,
               decision: Optional[Mapping[str, Any]], commit2_locks: str) -> Dict[str, Any]:
    from .. import step4a as W
    o = t["outcome"]
    code = _get(o, "outcome", policy)
    _need(code in ITERATIONS, policy, f"the outcome {code!r} is not a registered non-qualifying outcome")
    rule, scored, opening = ITERATIONS[code]
    _need(_get(o, "arm", policy) == arm and _get(o, "rule", policy) == rule and _get(o, "scored", policy) == scored and
          str(_get(o, "disposition", policy)).startswith(opening), policy, "the outcome's rule, scoring and disposition disagree")
    _bound_run(policy, t)
    folds = _infeasible_folds(t["locks"], policy)
    if code == "infeasible_S2":
        _need(folds and t["locks"]["status"] == "infeasible" and t["record"] is not None and
              _get(t["record"], "status", policy) == "infeasible" and
              folds == sorted(_get(t["record"], "folds_infeasible", policy)) ==
              sorted(_get(o, "detail.folds_infeasible", policy)), policy,
              "the locks, the evaluation and the outcome name different infeasible folds")
    else:
        _need(t["record"] is None and _get(o, "detail.locks_equal_existing", policy) is True and
              _get(o, "detail.commit2", policy) == commit2_locks, policy, "a no-op must be unscored and equal the Commit 2 locks")
    _need(W.recorded_qualification(o, spec) is False, policy, "the recorded outcome qualifies")
    _need(decision is not None and _get(decision, "qualified", policy) is False, policy,
          "the arm's stopping decision is missing or records a qualification")
    if o["iteration"] == 1:
        _need(_get(decision, "iteration1_outcome", policy) == code, policy, "the stopping decision names another outcome")
    return dict(qualified=False, code=code, statement=o["disposition"],
                evidence=["registry outcome", "run records it binds", "fold locks", "arm stopping decision"])


def _refinement(policy: str, t: Mapping[str, Any], spec: Mapping[str, Any], amendment: Mapping[str, Any]) -> Dict[str, Any]:
    from .. import amendment as AM
    from .. import evaluation as E
    o, ev = t["outcome"], t["record"]
    _need(ev is not None, policy, "the evaluation is missing")
    _need(_get(o, "outcome", policy) == "scored" and _get(o, "refinement", policy) == policy ==
          _get(amendment, "authorization.id", policy) and t["locks"]["status"] == "locked" and
          not _infeasible_folds(t["locks"], policy), policy, "the refinement outcome and its locks disagree")
    _bound_run(policy, t)
    conditions = _get(ev, "conditions", policy)
    q = AM.qualification(conditions, spec)
    _need(q == _get(ev, "qualification", policy), policy, "the recorded qualification does not follow from its conditions")
    level = E.statistical_level(_get(ev, "status.status", policy), _get(ev, "assessment", policy), q,
                                conditions["integrity_resolved"])
    _need(level == _get(ev, "dispositions.statistical_qualification", policy), policy,
          "the recorded statistical disposition does not follow from the evaluation")
    _need(isinstance(_get(o, "qualified", policy), bool) and o["qualified"] == q["qualified"], policy,
          "the ledger outcome and the evaluation disagree on qualification")
    _need(_get(o, "detail.evaluation.qualification", policy) == q, policy, "the ledger holds another evaluation")
    if not q["qualified"]:
        _need("not assessable" in _get(amendment, "dispositions.statistical_qualification", policy) and
              ev["assessment"]["claim"]["assessable"] is False, policy,
              "amendment 1.2.0 and the evaluation disagree on the primary claim")
    return dict(qualified=bool(q["qualified"]), code=o["outcome"], statement=level,
                evidence=["ledger outcome", "evaluation qualification and level (derived again)", "fold locks",
                          "amendment 1.2.0"])


def conclude(policy: str, t: Mapping[str, Any], authority: Mapping[str, Any]) -> Dict[str, Any]:
    """The policy's qualification. ``authority``: ``spec`` (effective 1.1.0), ``amendment`` (1.1.0 as registered),
    ``refinement`` (1.2.0), ``decisions`` (each arm's ``second_iteration`` body) and ``commit2_locks``."""
    from ..model_evidence.dependencies import POLICIES
    _need(t.get("locks") is not None, policy, "the lock record is missing")
    if policy in ("GLASS-A0", "OPAQUE-B0", "OPAQUE-A0"):
        _need(t.get("evaluation") is not None, policy, "the evaluation is missing")
        _need(t.get("outcome") is None, policy, "an iteration outcome exists for a first evaluation")
        return _first_evaluation(policy, t, authority["amendment"])
    _need(t.get("outcome") is not None, policy, "the outcome record is missing")
    if policy == "R-1":
        return _refinement(policy, t, authority["spec"], authority["refinement"])
    arm = POLICIES[policy].arm
    return _iteration(policy, t, authority["spec"], arm, authority["decisions"].get(arm), authority["commit2_locks"])


def selection(policies: Mapping[str, Mapping[str, Any]], references: Mapping[str, str]) -> Dict[str, Any]:
    """Per arm: the policies whose records qualify them, and the corrected reference that stays when none does."""
    out = {}
    for arm, reference in references.items():
        mine = {p: v["qualification"] for p, v in policies.items() if v["arm"] == arm}
        K.require(mine and all(isinstance(q.get("qualified"), bool) for q in mine.values()),
                  f"closeout qualification: {arm}: a policy has no conclusion")
        qualified = [p for p, q in mine.items() if q["qualified"]]
        K.require(not qualified, f"closeout qualification: {arm}: {qualified} qualified, so the corrected reference cannot be "
                                 "kept by this closeout (continuation.selection and full_training apply)")
        out[arm] = dict(qualified=qualified, kept=reference, policies_checked=sorted(mine),
                        reason="no executed policy qualifies, so the corrected PR 47 reference stays "
                               "(continuation.otherwise)")
    return out
