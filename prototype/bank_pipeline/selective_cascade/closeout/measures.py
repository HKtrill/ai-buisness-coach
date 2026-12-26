"""Calculations of the Commit 5 record; pure given their inputs (labels ``y``, outer ``fold``, actions 1 / 0 / -1).

**Axis contrasts** (``comparisons.multiplicity.axis_family``, contract 1.1.0). A policy minus a comparator, both at
their own fitting-locked operating points, on five axes. Intervals come from the registered paired bootstrap
(``stage_value.Replicates``: 12,000 draws stratified by fold and class, seed 4506; every system shares the draws), two-sided at
1 - 0.05 / 10. The ten slots are fixed whatever the comparators' status. Benefit is positive when it favours the policy.

**Matched points** (descriptive). The policy stays at its own locked point. Only the comparator is read along its curve,
one issued class at a time, over whole-tie sets, never interpolated:

* precision at matched effective recall: the smallest set of positive calls that finds at least as many subscribers;
* effective recall at matched precision: the positive calls with the largest recall (then the most rows) whose precision
  is at least the policy's;
* NPV at matched negative issuance: the smallest set of negative calls with at least as many rows.

The first two are PR 47's ``selective5b.selective.best_at`` rule applied to one class; the third is the same idea for
negative calls. An unreachable target is unavailable, never relaxed. The comparator's sets are chosen on the outer rows
they describe, so they flatter the comparator, and none of them becomes a policy."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from .. import comparators as C
from .. import contract as K

FOLDS = tuple(range(5))
#: contract axis name -> key of ``comparators.action_point`` and the sign that makes a benefit positive
AXES = {"coverage": ("coverage", 1), "precision": ("precision", 1), "npv": ("npv", 1),
        "effective_recall": ("effective_recall", 1), "selective_risk_fp1_fn2": ("selective_risk", -1)}
CELLS = ("tp", "fp", "fn", "tn")
FRONTIER_GRID = tuple(round(.50 + .05 * i, 2) for i in range(11))


def require(ok, message: str) -> None:
    K.require(ok, f"closeout: {message}")


def exact_interval(k: int, n: int, level: float = .95) -> Optional[list]:
    """Clopper-Pearson interval of a binomial share (None without trials)."""
    from scipy.stats import beta
    k, n, a = int(k), int(n), (1 - level) / 2
    if not n:
        return None
    return [0. if k == 0 else float(beta.ppf(a, k, n - k + 1)), 1. if k == n else float(beta.ppf(1 - a, k + 1, n - k))]


def intervals(p: Mapping[str, Any]) -> Dict[str, Any]:
    """95% exact intervals of the four shares of a point (sampling of the rows only: the locks are taken as given)."""
    return dict(coverage=exact_interval(p["kept"], p["rows"]), precision=exact_interval(p["tp"], p["tp"] + p["fp"]),
                npv=exact_interval(p["tn"], p["tn"] + p["fn"]), effective_recall=exact_interval(p["tp"], p["positives"]))


# =========================================================================== paired axis contrasts
def _columns(y, a) -> Dict[str, np.ndarray]:
    return dict(tp=(a == 1) & (y == 1), fp=(a == 1) & (y == 0), fn=(a == 0) & (y == 1), tn=(a == 0) & (y == 0))


def _axes(c: Mapping[str, Any], rows, positives) -> Dict[str, Any]:
    kept = c["tp"] + c["fp"] + c["fn"] + c["tn"]
    return dict(coverage=kept / rows, precision=c["tp"] / (c["tp"] + c["fp"]), npv=c["tn"] / (c["tn"] + c["fn"]),
                effective_recall=c["tp"] / positives, selective_risk_fp1_fn2=(c["fp"] + 2 * c["fn"]) / kept)


def axis_contrasts(y, fold, policy, comparators: Mapping[str, Mapping[str, Any]], tests: int) -> Dict[str, Any]:
    """The policy against every available comparator on the five axes, from one set of shared draws."""
    from feature_research.stage_value import Replicates
    y, fold = np.asarray(y).astype(int), np.asarray(fold).astype(int)
    systems = {"policy": np.asarray(policy).astype(int)}
    systems.update({n: np.asarray(v["actions"]).astype(int) for n, v in comparators.items() if v["actions"] is not None})
    rep = Replicates(y, fold)
    rep.column("positives", y == 1)
    for n, a in systems.items():
        for c, v in _columns(y, a).items():
            rep.column(f"{n}.{c}", v)
    draws = rep.run()
    drawn = {n: _axes({c: draws[f"{n}.{c}"] for c in CELLS}, draws["__rows__"], draws["positives"]) for n in systems}
    level, tail = 1 - .05 / tests, .05 / tests / 2
    points = {n: C.action_point(y, a) for n, a in systems.items()}
    by_fold = {n: {k: C.action_point(y[fold == k], a[fold == k]) for k in FOLDS} for n, a in systems.items()}
    out: Dict[str, Any] = {}
    for n, v in comparators.items():
        if v["actions"] is None:
            out[n] = dict(status=v["status"], axes=None)
            continue
        axes = {}
        for axis, (key, sign) in AXES.items():
            diff = sign * (drawn["policy"][axis] - drawn[n][axis])
            require(np.isfinite(diff).all(), f"{axis} against {n}: an undefined ratio in the draws")
            folds = {str(k): sign * (by_fold["policy"][k][key] - by_fold[n][k][key]) for k in FOLDS}
            lo, hi = float(np.quantile(diff, tail)), float(np.quantile(diff, 1 - tail))
            axes[axis] = dict(policy=points["policy"][key], comparator=points[n][key],
                              benefit=sign * (points["policy"][key] - points[n][key]), interval=[lo, hi], folds=folds,
                              positive_folds=int(sum(f > 0 for f in folds.values())), demonstrated=lo > 0)
        out[n] = dict(status=v["status"], axes=axes)
    return dict(comparators=out, tests=int(tests), level=level, replicates=int(len(draws["__rows__"])),
                orientation="benefit positive favours the policy (selective risk: comparator minus policy)")


def advantages(contrasts: Mapping[str, Any], *, demonstrated: bool) -> list:
    """``axis against comparator`` for every demonstrated (lower bound above 0) or point advantage."""
    return [f"{axis} against {n}" for n, v in contrasts["comparators"].items() if v["axes"]
            for axis, x in v["axes"].items() if (x["demonstrated"] if demonstrated else x["benefit"] > 0)]


def retention_label(locked: bool, floors: Optional[Mapping[str, str]], contrasts: Optional[Mapping[str, Any]],
                    qualified: bool = False) -> Optional[str]:
    """``retention.labels`` of contract 1.1.0. ``dominated`` is never assigned in PR 48
    (``retention.dominance_rule.can_assign_dominated_in_pr48``). None: a locked policy with a floor not met and some
    point advantage, for which the contract registers no label (it is not eligible for designation)."""
    if not locked:
        return "unproductive"
    if qualified:
        return "demonstrated_improvement"
    require(contrasts is not None and floors is not None, "a locked policy needs its floors and contrasts")
    if not advantages(contrasts, demonstrated=False):
        return "no_observed_advantage"
    if "not met" in floors.values():
        return None
    return "demonstrated_axis_advantage" if advantages(contrasts, demonstrated=True) else "unresolved_trade_off"


# =========================================================================== matched points
def matched_points(y, policy: Mapping[str, Any], calls, confidence) -> Dict[str, Any]:
    """The comparator's full-coverage ``calls`` ranked by ``confidence``, read at the policy's own achieved recall,
    precision and negative issuance (module docstring). ``policy``: its pooled point."""
    P = int(np.sum(np.asarray(y) == 1))
    pos, neg = C.side_curve(y, calls, confidence, 1), C.side_curve(y, calls, confidence, 0)
    out: Dict[str, Any] = {}

    def entry(name, target, i, value, policy_value, detail, limit):
        if i is None:
            out[name] = dict(status="unavailable", target=target, policy=policy_value, reason=limit)
        else:
            out[name] = dict(status="matched", target=target, policy=policy_value, comparator=float(value),
                             difference=float(policy_value - value), **detail)

    issued, tp = policy["tp"] + policy["fp"], policy["tp"]
    ok = np.flatnonzero(pos["positives"] >= tp) if tp else []
    i = int(ok[0]) if len(ok) else None
    entry("precision_at_matched_effective_recall", policy["effective_recall"], i,
          None if i is None else pos["positives"][i] / pos["kept"][i], policy["precision"],
          {} if i is None else dict(achieved=float(pos["positives"][i] / P), issued_positive=int(pos["kept"][i])),
          f"the comparator's positive calls reach an effective recall of at most {pos['positives'][-1] / P:.4f}")
    # precision_i >= tp / issued, in integers
    ok = np.flatnonzero((pos["kept"] > 0) & (pos["positives"] * issued >= tp * pos["kept"])) if issued else []
    i = None
    if len(ok):
        order = np.lexsort((-pos["kept"][ok], -pos["positives"][ok]))
        i = int(ok[order[0]])
    entry("effective_recall_at_matched_precision", policy["precision"], i,
          None if i is None else pos["positives"][i] / P, policy["effective_recall"],
          {} if i is None else dict(achieved=float(pos["positives"][i] / pos["kept"][i]),
                                    issued_positive=int(pos["kept"][i])),
          "no set of the comparator's positive calls reaches that precision")
    n = policy["tn"] + policy["fn"]
    ok = np.flatnonzero(neg["kept"] >= n) if n else []
    i = int(ok[0]) if len(ok) else None
    entry("npv_at_matched_negative_issuance", int(n), i, None if i is None else neg["negatives"][i] / neg["kept"][i],
          policy["npv"], {} if i is None else dict(achieved=int(neg["kept"][i])),
          f"the comparator issues at most {int(neg['kept'][-1]):,} negative calls")
    return out


def envelope(per_ordering: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """C_env (contract 1.1.0, descriptive): per metric the better ordering of the corrected cascade; ties go to the
    first ordering in registered order."""
    out = {}
    for metric in next(iter(per_ordering.values())):
        best = None
        for o, m in per_ordering.items():
            if m[metric]["status"] == "matched" and (best is None or m[metric]["comparator"] > per_ordering[best][metric]
                                                     ["comparator"]):
                best = o
        out[metric] = dict(status="unavailable") if best is None else dict(per_ordering[best][metric], ordering=best)
    return out


# =========================================================================== feasible frontiers
def curve_frontier(counts, rows: int, positives: int, floors: Mapping[str, Any]) -> Dict[str, Any]:
    """One sealed comparator curve (sets x folds x cells; one shared threshold) over coverage 0.50 to 1.00: which
    whole-tie sets meet the arm's three pooled floors exactly, and the smallest set at each 0.05 of coverage."""
    c = np.asarray(counts).sum(axis=1).astype(np.int64)
    pts = [C.point(*(int(v) for v in row), rows, positives) for row in c]
    meet = np.array([K.meets(p, floors) for p in pts])
    kept = c.sum(axis=1)
    eligible = 2 * kept >= rows
    keys = ("coverage", "precision", "npv", "effective_recall", "selective_risk")

    def brief(i):
        return {k: pts[i][k] for k in keys}

    def span(mask):
        idx = np.flatnonzero(mask)
        if not len(idx):
            return dict(sets=0)
        top = int(idx[np.argmax(kept[idx])])
        low = int(min(idx, key=lambda i: (pts[i]["selective_risk"], -kept[i])))
        return dict(sets=int(len(idx)), coverage=[float(kept[idx].min() / rows), float(kept[idx].max() / rows)],
                    largest_coverage=brief(top), lowest_risk=brief(low))
    grid = {}
    for g in FRONTIER_GRID:
        at = np.flatnonzero(kept >= g * rows - 1e-9)
        if len(at):
            i = int(at[np.argmin(kept[at])])
            grid[f"{g:.2f}"] = dict(brief(i), floors_met=bool(meet[i]))
    return dict(sets=int(len(c)), any_coverage=span(meet), eligible_coverage=span(meet & eligible), grid=grid)


def nested_frontier(candidates: Mapping[str, Mapping[str, Any]], floors, tolerance) -> Dict[str, Any]:
    """A policy's own nested candidates at their locked cuts (no cut is moved): point, floor levels, coverage range."""
    keys = ("coverage", "precision", "npv", "effective_recall", "selective_risk")
    return {n: dict({k: v["pooled"][k] for k in keys}, floors=K.achievement(v["pooled"], floors, tolerance),
                    eligible_coverage=v["pooled"]["coverage"] >= .5) for n, v in candidates.items()}


# =========================================================================== error enrichment
def enrichment(y, policy, native) -> Dict[str, Any]:
    """The native calls' error rate on abstained rows over that on issued rows: pooled, within each native call class,
    and as the Mantel-Haenszel risk ratio over the two classes. Counts and denominators are kept; a ratio with an empty
    side or no issued error is None."""
    y, a, d = (np.asarray(v).astype(int) for v in (y, policy, native))
    wrong, off = d != y, a == -1

    def cell(m):
        x = dict(deferred_errors=int((m & off & wrong).sum()), deferred_rows=int((m & off).sum()),
                 issued_errors=int((m & ~off & wrong).sum()), issued_rows=int((m & ~off).sum()))
        ok = x["deferred_rows"] and x["issued_rows"] and x["issued_errors"]
        return dict(x, ratio=float(x["deferred_errors"] / x["deferred_rows"] / (x["issued_errors"] / x["issued_rows"]))
                    if ok else None)
    strata = dict(native_positive=cell(d == 1), native_negative=cell(d == 0))
    num = sum(s["deferred_errors"] * s["issued_rows"] / (s["deferred_rows"] + s["issued_rows"])
              for s in strata.values() if s["deferred_rows"] + s["issued_rows"])
    den = sum(s["issued_errors"] * s["deferred_rows"] / (s["deferred_rows"] + s["issued_rows"])
              for s in strata.values() if s["deferred_rows"] + s["issued_rows"])
    return dict(pooled=cell(np.ones(len(y), bool)), within_class=strata,
                mantel_haenszel=float(num / den) if den else None)


def class_support(p: Mapping[str, Any]) -> Dict[str, Any]:
    """Retained rows of each class, their share of the class and the PR 47 support flag of one point."""
    from ..evaluation import support_flag
    return dict(subscribers=int(p["tp"] + p["fn"]), non_subscribers=int(p["fp"] + p["tn"]),
                retention_positive=p["retention_positive"], retention_negative=p["retention_negative"],
                supported=bool(support_flag(p)))


def fold_sd(values: Sequence[float]) -> float:
    return float(np.std([float(v) for v in values], ddof=1))
