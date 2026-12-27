"""Which values have to be equal in each registered comparison, and how equal.

A contract belongs to the comparison that is repeated, not to a field: Stage 4 scores may differ by 1e-9 when an outer fold is
replayed, and not at all when Step 4B's own check repeats the batch. ``COMPARISONS`` names each comparison and the sealed function
that defines it. Tolerances and exact prefixes are read from those modules, never restated.

``compare`` gives the detail the sealed functions do not keep: per field the rule, how many values differ, by how much, in which rows,
and whether the digest of the recomputed array is the stored one. ``registered`` runs the sealed function on the same arrays. Both
must reach the same verdict, so this module can neither relax a contract nor drift away from it.

A field ends as one of:

* ``exact``: every value and the digest are equal;
* ``tolerance-qualified``: the contract holds, and something it permits differs. The reason says what;
* ``failed``: the contract is broken. In an exact field any difference breaks it, however small;
* ``missing``: the field was expected and is not there."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence

import numpy as np

VERSION = "1.0.0"
EXACT, QUALIFIED, FAILED, MISSING = "exact", "tolerance-qualified", "failed", "missing"
LISTED = 5
#: the tolerance of the recorded operating points, as ``selective_cascade.completion.replay.references`` applies it
AGGREGATE = 1e-12
#: flag -> (the score it follows, the producer whose cut decides it)
FLAGS = {"stage1_flag": ("stage1_proba", "stage1"), "stage3_flag": ("stage3_raw", "stage3")}

COMPARISONS = {
    "identity": "identities, rows, eligibility, folds, parents, counts and text: equal",
    "request": "a sealed scoring request, scored again on its training rows (corrected_cascade.streams.fidelity; the two derived router "
               "columns, which it does not read, by corrected_stage4.step4b.check_stream)",
    "outer": "an outer fold through the new-row path (selective_cascade.completion.replay.compare)",
    "same_batch": "Step 4B's own check against Step 4A's stored scores for the same batch (corrected_stage4.step4b.check_stream)",
    "fixture_upstream": "the 160 fixture rows against the stream seal (corrected_stage4.recovery4b.upstream_errors)",
    "serial": "the 160 fixture rows, serial, every channel (corrected_stage4.recovery4b.channels)",
    "other_batch": "fixture rows scored in another batch (corrected_stage4.recovery4b.channels, batch=True)",
    "residual": "an additive reconstruction against the model's own score (contributions.request_trace, verify4b.check_trace)",
    "aggregate": "a recorded operating point (selective_cascade.completion.replay.references)"}


class Rule(NamedTuple):
    """``exact``; ``tolerance`` with its limit; ``flag``: equal, except where ``score`` lies within the limit of its cut."""
    kind: str
    tolerance: float = 0.0
    score: Optional[str] = None


def rule(comparison: str, name: str, values: Any) -> Rule:
    """The registered rule of one field in one comparison. ``values`` decide only whether it is a floating-point field."""
    from corrected_cascade import stage3, streams
    from corrected_stage4 import recovery4b as R4
    from selective_cascade.completion import replay as E
    floating, near = np.asarray(values).dtype.kind == "f", Rule("tolerance", streams.TOLERANCE)
    sealed = name in streams.REQUEST_COLUMNS or name in streams.DERIVED
    if comparison == "request" and name in FLAGS:
        return Rule("flag", streams.TOLERANCE, FLAGS[name][0])
    if comparison not in COMPARISONS:
        raise ValueError(f"unknown comparison {comparison!r}")
    if not floating or comparison in ("identity", "serial"):
        return Rule("exact")
    if comparison == "residual":
        return Rule("tolerance", stage3.TRACE_TOLERANCE)
    if comparison == "aggregate":
        return Rule("tolerance", AGGREGATE)
    if comparison == "request":
        return near
    if comparison == "outer":
        return Rule("exact") if E._tolerance(name) is None else near
    serial_only = ("stage2_confidence", "router_base_rate", "router_score")
    if comparison == "same_batch":
        return near if sealed else Rule("exact")
    if comparison == "fixture_upstream":
        return near if sealed and name not in serial_only else Rule("exact")
    kept = name.startswith((*E.EXACT_FLOATS, "ebm_terms")) or name in (*R4.RF, *serial_only)          # other_batch
    return Rule("exact") if kept else near


def described() -> Dict[str, Any]:
    """The contract as data: what a gate result is bound to. Moving a field to another rule changes it."""
    from corrected_cascade import streams
    names = [*streams.REQUEST_COLUMNS, *streams.DERIVED, "rows", "refused", "features1", "features2", "features3", "history1", "history2",
             "history3", "fallback1", "fallback2", "fallback3", "ebm_terms", "formula_terms", "meta", "rf_p1", "rf_p2", "R.score", "R.u",
             "R.cut", "R.confidence", "R.decision", "B.score", "B.confidence", "B.decision", "action", "policy.primary.eta",
             "policy.primary.q", "policy.primary.review", "margin", "native", "coverage", "additive"]
    whole = {"stage1_flag", "stage3_flag", "rows", "refused", "refused_rows", "stage2_pred", "R.decision", "B.decision", "action", "native",
             "policy.primary.review", "fallback1", "fallback2", "fallback3", "history1", "history2", "history3"}
    table = {c: {n: list(rule(c, n, np.zeros(1, np.int64 if n in whole else "<U9" if n == "stage2_decision" else float))) for n in names}
             for c in COMPARISONS}
    return dict(version=VERSION, comparisons=dict(COMPARISONS), rules=table)


# =========================================================================== one field
def digest(values: Any, scheme: str = "archive") -> str:
    """The registered content digest of an array. PR 47 has two: ``stream`` in the stream seal, ``archive`` in every later archive."""
    if scheme == "stream":
        from corrected_cascade.store import array_digest as sealed
    else:
        from feature_research.stage4_nested import _array_digest as sealed
    return sealed(np.asarray(values))


def _same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Where two arrays of one shape hold the same value. NaN equals NaN; a missing text equals a missing text."""
    if all(x.dtype.kind in "fiub" for x in (a, b)):
        if "f" in (a.dtype.kind, b.dtype.kind):
            a, b = a.astype(float), b.astype(float)
            return (a == b) | (np.isnan(a) & np.isnan(b))
        return a == b
    return np.asarray(a.astype(object) == b.astype(object), bool)


def _as_stored(observed: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """``observed`` under the storage type of ``expected``, if no value changes by it."""
    if observed.dtype == expected.dtype:
        return observed
    try:
        cast = observed.astype(expected.dtype)
    except (TypeError, ValueError):
        return observed
    return cast if _same(cast, observed).all() else observed


def _shown(v: np.ndarray) -> Any:
    """A single identity as JSON can hold it, so a report can name both sides."""
    one = v.reshape(-1)[0]
    one = one.item() if isinstance(one, np.generic) else one
    return one[:200] if isinstance(one, str) else one if isinstance(one, (bool, int)) or isinstance(one, float) and np.isfinite(one) else repr(one)


def field(comparison: str, name: str, expected: Any, observed: Any, rows: Optional[Sequence[int]] = None, *, cut: Optional[float] = None,
          score: Any = None, scheme: str = "archive") -> Dict[str, Any]:
    """One field against its rule. ``rows``: row ids, when the first axis is one entry per row. ``cut`` and ``score``: a flag's."""
    from selective_cascade.completion import replay as E
    e, o = np.asarray(expected), np.asarray(observed)
    law = rule(comparison, name, e)
    said = E.agree(e, o, law.tolerance if law.kind == "tolerance" else None)
    out = dict(field=name, rule=law.kind, tolerance=law.tolerance, rows=int(e.shape[0]) if e.ndim else 1, values=int(e.size),
               expected_digest=digest(e, scheme))
    if comparison in ("identity", "aggregate") and e.size == o.size == 1:
        out.update(expected=_shown(e), observed=_shown(o))
    if said.get("difference") == "structural":
        return dict(out, differing=None, beyond=None, largest=None, row_ids=[], observed_digest=digest(o, scheme), digest_equal=False,
                    status=FAILED, reason=said["reason"])
    same = np.atleast_1d(_same(e, o))
    line = ~same.reshape(len(same), -1).all(axis=1)
    numeric = all(x.dtype.kind in "fiub" for x in (e, o)) and "f" in (e.dtype.kind, o.dtype.kind)
    gap = None
    if numeric:
        with np.errstate(invalid="ignore"):
            gap = np.abs(np.atleast_1d(e).astype(float) - np.atleast_1d(o).astype(float))
        gap[same] = 0.0
    at = np.flatnonzero(line)
    if gap is not None and len(at):                                     # the largest difference first
        size = np.where(np.isfinite(gap), gap, np.inf).reshape(len(gap), -1).max(axis=1)
        at = at[np.argsort(-size[at], kind="stable")]
    ids = [int(np.asarray(rows)[i]) if rows is not None and len(rows) == len(line) else int(i) for i in at[:LISTED]]
    finite = gap[np.isfinite(gap)] if gap is not None else np.zeros(0)
    stored = _as_stored(o, e)
    found = digest(stored, scheme)
    out.update(differing=int((~same).sum()), beyond=int(said["mismatched"]), largest=None if gap is None else float(finite.max(initial=0.0)),
               row_ids=ids, rows_are="row ids" if rows is not None and len(rows) == len(line) else "positions", observed_digest=found,
               digest_equal=found == out["expected_digest"])
    if o.dtype != e.dtype:
        out["storage"] = f"{e.dtype} stored, {o.dtype} recomputed"
    if law.kind == "flag" and not said["passed"]:
        near = np.abs(np.asarray(score, float) - float(cut)) <= law.tolerance
        exempt = np.flatnonzero(line & near)
        out.update(beyond=int((line & ~near).sum()), at_the_cut=dict(cut=float(cut), score=law.score, count=len(exempt), rows=[
            dict(row=int(np.asarray(rows)[i]) if rows is not None else int(i), distance=float(abs(np.asarray(score, float)[i] - cut)))
            for i in exempt]))
        if out["beyond"]:
            return dict(out, status=FAILED, reason="a flag differs away from its cut")
        return dict(out, status=QUALIFIED, reason=f"every differing flag lies within {law.tolerance:g} of its cut")
    if not said["passed"]:
        return dict(out, status=FAILED, reason="an exact field differs" if law.kind != "tolerance" else "a difference exceeds the tolerance")
    if out["differing"]:
        return dict(out, status=QUALIFIED, reason="differences within the registered tolerance")
    if not out["digest_equal"]:
        return dict(out, status=QUALIFIED, reason="every value is equal; the bytes differ (" + _bytes(e, stored) + ")")
    return dict(out, status=EXACT, reason="")


def _bytes(e: np.ndarray, o: np.ndarray) -> str:
    """Why arrays of equal values have different digests."""
    if e.dtype != o.dtype:
        return f"storage type {o.dtype} cannot be written as {e.dtype}"
    if e.dtype.kind == "f":
        zero = (e == 0) & (np.signbit(e) != np.signbit(o))
        return f"{int(zero.sum())} signed zeros" if zero.any() else "NaN payload"
    return "representation"


def absent(comparison: str, name: str, expected: Any = None, scheme: str = "archive") -> Dict[str, Any]:
    e = None if expected is None else np.asarray(expected)
    law = rule(comparison, name, np.zeros(1) if e is None else e)
    return dict(field=name, rule=law.kind, tolerance=law.tolerance, rows=0 if e is None or not e.ndim else int(e.shape[0]),
                values=0 if e is None else int(e.size), expected_digest=None if e is None else digest(e, scheme), differing=None, beyond=None,
                largest=None, row_ids=[], observed_digest=None, digest_equal=False, status=MISSING, reason="expected and not recomputed")


# =========================================================================== one comparison
def compare(comparison: str, expected: Mapping[str, Any], observed: Mapping[str, Any], rows: Optional[Sequence[int]] = None, *,
            cuts: Optional[Mapping[str, float]] = None, scheme: str = "archive") -> List[Dict[str, Any]]:
    """Every expected field, and every observed one that nobody expected (a failure)."""
    out = []
    for name in sorted(set(expected) | set(observed)):
        if name not in observed:
            out.append(absent(comparison, name, expected[name], scheme))
        elif name not in expected:
            v = np.asarray(observed[name])
            out.append(dict(absent(comparison, name), values=int(v.size), observed_digest=digest(v, scheme), status=FAILED,
                            reason="recomputed, but not part of the registered output"))
        else:
            law = rule(comparison, name, expected[name])
            flag = dict(cut=cuts[FLAGS[name][1]], score=observed[law.score]) if law.kind == "flag" else {}
            out.append(field(comparison, name, expected[name], observed[name], rows, scheme=scheme, **flag))
    return out


def registered(comparison: str, expected: Mapping[str, Any], observed: Mapping[str, Any], *,
               cuts: Optional[Mapping[str, float]] = None) -> Optional[Dict[str, Any]]:
    """The verdict of the sealed function that defines this comparison, on the same arrays. None where no sealed function returns one."""
    from corrected_cascade import streams
    from corrected_stage4 import recovery4b as R4, step4b as S
    from selective_cascade.completion import replay as E

    def fidelity():
        n = len(observed["stage1_proba"])
        limits = {f: cuts[stage] for f, (_, stage) in FLAGS.items()}
        S.check_stream("derived router columns", {c: expected[c] for c in streams.DERIVED if c in expected}, observed)
        return streams.fidelity(expected, observed, limits, np.arange(n))["passed"]
    calls: Dict[str, Callable[[], Any]] = {
        "request": fidelity, "outer": lambda: E.compare(expected, observed)["passed"],
        "same_batch": lambda: S.check_stream("Step 4A", expected, observed),
        "fixture_upstream": lambda: R4.upstream_errors("fixture", expected, observed),
        "serial": lambda: R4.channels("fixture", expected, observed),
        "other_batch": lambda: R4.channels("fixture", expected, observed, batch=True)}
    if comparison not in calls:
        return None
    try:
        passed, said = calls[comparison](), ""
    except (ValueError, KeyError, RuntimeError) as exc:                 # these functions raise at the first broken field
        passed, said = False, f"{type(exc).__name__}: {exc}"[:300]
    return dict(reader=COMPARISONS[comparison].partition("(")[2].rstrip(")"), passed=passed is not False, said=said)


def verdict(fields: Sequence[Mapping[str, Any]]) -> str:
    """The worst disposition of a comparison. One without a field is missing, never passed."""
    found = {f["status"] for f in fields}
    return next((s for s in (FAILED, MISSING, QUALIFIED) if s in found), EXACT if fields else MISSING)


def recheck(f: Mapping[str, Any], comparison: str) -> List[str]:
    """What is inconsistent in a field that was read back from a record: its rule, or a disposition its own numbers do not support."""
    out, status = [], f.get("status")
    if status in (FAILED, MISSING):
        return out
    allowed = {tuple(rule(comparison, f["field"], np.zeros(1, d))[:2]) for d in (float, np.int64)} | (
        {("condition order", 0.0)} if f["field"] == "trace" else {("flag", 1e-9)} if comparison == "residual" else set())
    if (f["rule"], f["tolerance"]) not in allowed:
        out.append(f"{f['field']}: rule {f['rule']} {f['tolerance']:g} is not the contract's")
    same = f["digest_equal"] in (True, None) and f["expected_digest"] == f["observed_digest"]
    if status not in (EXACT, QUALIFIED) or f["beyond"] != 0 or f["differing"] is None:
        out.append(f"{f['field']}: {status} with {f['beyond']} values beyond the rule")
    elif status == EXACT and (f["differing"] or not same):
        out.append(f"{f['field']}: stated exact, and {f['differing']} values or the digest differ")
    elif f["differing"] and (f["rule"] == "exact" or f["rule"] == "tolerance" and not (f["largest"] or 0) <= f["tolerance"]):
        out.append(f"{f['field']}: {f['differing']} values differ by up to {f['largest']}, which its rule does not permit")
    return out


# =========================================================================== retraining: reported apart, never a gate
STAGES = ("stage1", "stage2", "stage3", "stage4")


def retraining(stages: Mapping[str, Sequence[Mapping[str, Any]]], context: str) -> Dict[str, Any]:
    """The agreement of refitted models with the sealed ones, by stage: a record of its own kind that no gate reads. Step 2B fits
    nothing, so nothing here has been measured. The real refits belong to Steps 3B and 5B."""
    unknown = sorted(set(stages) - set(STAGES))
    if unknown:
        raise ValueError(f"unknown stages {unknown}")
    return dict(kind="pr49.retraining_agreement/1", context=context, decides_the_gate=False, stages={
        s: dict(status="measured", equal=sum(f["status"] == EXACT for f in stages[s]), fields=[dict(f) for f in stages[s]]) if s in stages else
        dict(status="not measured") for s in STAGES})
