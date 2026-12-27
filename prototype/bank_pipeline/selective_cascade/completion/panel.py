"""The system-level metrics that were still outstanding after Commit 5, and the same view of every other scored policy.

**Outstanding** (``COMMIT5_COMPLETION_AUDIT.md``; roadmap, Commit 6, second item). GLASS-A0: F1 and F2, random and oracle
deferral, the reviewer scenarios. GLASS-A0, OPAQUE-B0 and OPAQUE-A0: the fitting-to-outer shift, the decisions changed
against C_ref and the Nadeau-Bengio sensitivity interval. The panel was registered with contract 1.1.0
(``reporting.descriptive_panel``), after those three evaluations, so its values for them are **post-registration and
descriptive**: they qualify, rank and change nothing.

Nothing here is a new definition. Points come from ``selective5b.selective`` through ``a0.point``; references, scenarios and
sensitivity checks from the functions Commits 2-4 used. Where a committed evaluation already holds a value, the value is
computed again and must equal it, which also shows that the outstanding ones were computed the same way.

**Denominators.** ``of_all_rows`` divides by all 32,033 common rows or all rows of a class; ``of_issued_rows`` by the rows a
policy answered. The two groups are kept apart so that a retained metric is never read as a population metric. Undefined
ratios are None, and a policy without outer actions has no entry."""
from __future__ import annotations

from math import ceil
from typing import Any, Dict, Mapping, Optional

import numpy as np

from ..closeout import measures as M
from ..closeout.record import EVALUATIONS, differences
from ..corrections import runs
from ..model_evidence import dependencies as D
from . import require

OF_ALL = ("coverage", "abstention_rate", "effective_recall", "effective_specificity", "positive_retention",
          "negative_retention", "effective_f1", "effective_f2", "automatic_loss")
OF_ISSUED = ("precision", "npv", "retained_recall", "specificity", "selective_accuracy", "selective_error", "selective_risk",
             "balanced_accuracy", "f1", "f2", "retained_prevalence")
COUNTS = ("tp", "fp", "fn", "tn", "abstained_positive", "abstained_negative", "issued_positive", "issued_negative", "abstained")
FOLD_KEYS = ("coverage", "precision", "npv", "effective_recall", "selective_risk", "f1", "f2", "effective_f1", "effective_f2",
             "positive_retention", "negative_retention")
GRID = tuple(round(.50 + .05 * i, 2) for i in range(11))
#: Commit 2 and 3 policies whose committed evaluation predates the descriptive panel, and what it lacks
OUTSTANDING = {"GLASS-A0": ("f1_f2", "deferral", "reviewer", "fitting_to_outer", "changed_vs_C_ref", "nadeau_bengio"),
               "OPAQUE-B0": ("fitting_to_outer", "changed_vs_C_ref", "nadeau_bengio"),
               "OPAQUE-A0": ("fitting_to_outer", "changed_vs_C_ref", "nadeau_bengio")}
STATUS = "post-registration, descriptive: qualifies, ranks and changes nothing"


def view(p: Mapping[str, Any]) -> Dict[str, Any]:
    """One point with its denominators spelled out."""
    return dict(rows=p["rows"], subscribers=p["positives"], prevalence=p["positives"] / p["rows"], answered=p["kept"],
                counts={k: p[k] for k in COUNTS}, of_all_rows={k: p[k] for k in OF_ALL},
                of_issued_rows={k: p[k] for k in OF_ISSUED}, supported=p["supported"])


def from_cells(cells: Mapping[str, int], rows: int, positives: int) -> Dict[str, Any]:
    """A point from its four counts, for a system whose actions are not read here (the kept PR 47 reference)."""
    from selective5b import selective as sel
    c = {k: int(cells[k]) for k in M.CELLS}
    held = dict(c, abstained_positive=positives - c["tp"] - c["fn"], abstained_negative=rows - positives - c["fp"] - c["tn"])
    return sel.from_counts([held.get(k, 0) for k in sel.COUNT_FIELDS], rows, positives)


def with_kept(panel: Mapping[str, Any], references: Mapping[str, Any], population: Mapping[str, Any]) -> Dict[str, Any]:
    """The panel with each arm's kept selective reference, from the counts the replay took from its actions."""
    refs = {a: dict(panel["references"][a], **{"kept selective reference": dict(
        view(from_cells(x["kept"]["counts"], population["rows"], population["subscribers"])), folds={
            k: {n: p[n] for n in FOLD_KEYS} for k, f in x["kept"]["folds"].items()
            for p in [from_cells(f, population["folds"][k]["rows"], population["folds"][k]["subscribers"])]})})
        for a, x in references.items()}
    return dict(panel, references=refs)


def deferral_curves(y, native) -> Dict[str, Any]:
    """The arm's full-coverage calls with random deferral (expected value) and with the oracle that defers errors first,
    at each 0.05 of coverage, computed as ``opaque_run.context`` computes them at one policy's coverage. They bound what an
    ordering of these calls can do; they are not policies."""
    from selective5b import selective as sel
    y, native = np.asarray(y).astype(int), np.asarray(native).astype(np.int8)
    n, pos = len(y), int(np.sum(y))
    keys = ("coverage", "precision", "npv", "effective_recall", "selective_risk")
    order = np.argsort(-sel.oracle_confidence(y, native), kind="mergesort")
    out: Dict[str, Any] = dict(random={}, oracle={})
    for g in GRID:
        kept = ceil(g * n - 1e-9)
        rnd = sel.from_counts(sel.random_counts(y, native, [kept / n])[0], n, pos)
        a = np.full(n, -1, np.int8)
        a[order[:kept]] = native[order[:kept]]
        orc = sel.from_counts(sel.count_vector(y, a), n, pos)
        out["random"][f"{g:.2f}"], out["oracle"][f"{g:.2f}"] = {k: rnd[k] for k in keys}, {k: orc[k] for k in keys}
    return out


def fitting_points(policy: str, locks: Mapping[str, Any]) -> Dict[str, Optional[Mapping[str, Any]]]:
    """Each fold's point of the locked candidate on its own fitting rows; None where the fold has no lock. The same places
    the committed evaluations of G-1, R-1 and A0-L read."""
    out = {}
    for k, f in locks["folds"].items():
        if D.POLICIES[policy].arm == "glass":
            out[k] = (f.get("points") or {}).get(f.get("candidate"))
        elif policy == "OPAQUE-B0":
            out[k] = f["fitting"]["points"]["joint"] if f["status"] == "locked" else None
        else:
            out[k] = ((f.get("lock") or {}).get("points") or {}).get("joint")
    return out


def _committed(t: Mapping[str, Any]) -> Mapping[str, Any]:
    """The part of a committed evaluation that holds the pooled point of the scored action, with F1 and F2 where it has
    them, and the descriptive panel where it has one."""
    ev = t["evaluation"]
    panel = ev if "context" in ev else ev.get("descriptive") or {}
    nested = (ev.get("candidates") or ev.get("components") or {}).get("filter+pass1+pass2") or {}
    return dict(pooled=ev.get("pooled") or panel.get("pooled") or nested.get("pooled"), context=panel.get("context"),
                fitting_to_outer=panel.get("fitting_to_outer"), changed_vs_C_ref=panel.get("changed_vs_C_ref"),
                nadeau_bengio=(panel.get("nadeau_bengio") or {}).get("comparators"))


def policy_panel(policy: str, y, fold, a, native, comparators: Mapping[str, Mapping[str, Any]], t: Mapping[str, Any],
                 ratio: float, m: int) -> Dict[str, Any]:
    """Every descriptive quantity of one scored policy, and where a committed one differs (nowhere, or the record stops)."""
    from .. import a0 as R
    from .. import opaque_run as P
    pt = R.point(y, a, native)
    folds = {str(k): R.point(y[fold == k], a[fold == k], native[fold == k]) for k in M.FOLDS}
    ctx = P.context(y, native, a, None)
    ref = comparators["C_ref"]["actions"]
    got = dict(
        fitting_to_outer=runs.fitting_to_outer(fitting_points(policy, t["locks"]), folds),
        changed_vs_C_ref=None if ref is None else runs.changed_subset(y, a, ref),
        nadeau_bengio={c: runs.nadeau_bengio(runs.fold_coverage_differences(a, v["actions"], fold), ratio, 1 - .05 / m)
                       for c, v in comparators.items() if v["actions"] is not None})
    saved, apart = _committed(t), []
    short = P.summarize(pt)
    apart += [f"pooled.{d}" for d in differences({k: saved["pooled"][k] for k in short if k in saved["pooled"]},
                                                 {k: short[k] for k in short if k in saved["pooled"]})]
    if saved["context"] is not None:
        apart += [f"context.{d}" for d in differences({k: saved["context"][k] for k in ("random", "oracle", "reviewer")},
                                                      {k: ctx[k] for k in ("random", "oracle", "reviewer")})]
    for k, v in got.items():
        if saved[k] is not None:
            apart += [f"{k}.{d}" for d in differences(saved[k], v)]
    require(not apart, f"{policy}: values differ from the committed evaluation: {apart[:5]}")
    already = dict(f1_f2="f1" in saved["pooled"], deferral=saved["context"] is not None,
                   reviewer=saved["context"] is not None, **{k: saved[k] is not None for k in got})
    new = tuple(k for k, there in already.items() if not there)
    require(new == OUTSTANDING.get(policy, ()), f"{policy}: the outstanding items are {new}, not {OUTSTANDING.get(policy, ())}")
    return dict(view(pt), action=EVALUATIONS[policy][1], folds={k: {n: f[n] for n in FOLD_KEYS} for k, f in folds.items()},
                random=ctx["random"], oracle=ctx["oracle"], reviewer=ctx["reviewer"], **got,
                completed_here=dict(items=list(new), status=STATUS) if new else None,
                equal_to_committed=sorted(k for k, there in already.items() if there))


def build(inp: Mapping[str, Any], tr: Mapping[str, Any], ratio: Mapping[str, float]) -> Dict[str, Any]:
    """All scored policies, both arms' references and curves. ``inp``: ``closeout.record.collect()``. ``ratio``: outer over
    fitting rows, averaged over the folds, per arm."""
    from .. import a0 as R
    from ..amendment import primary_family_size
    y, fold, seal = np.asarray(inp["y"]).astype(int), np.asarray(inp["fold"]).astype(int), inp["seal"]
    m, out = primary_family_size("initial_design"), {}
    for p in EVALUATIONS:
        arm = D.POLICIES[p].arm
        out[p] = policy_panel(p, y, fold, np.asarray(inp["actions"][p]).astype(np.int8),
                              np.asarray(seal[f"{arm}.native"]).astype(np.int8), inp["comparators"][arm], tr[p], ratio[arm], m)
    refs, curves = {}, {}
    for arm in ("glass", "opaque"):
        native = np.asarray(seal[f"{arm}.native"]).astype(np.int8)
        systems = {"corrected cascade, every row answered": native,
                   "standalone, every row answered": np.asarray(seal[f"{arm}.standalone.full"]).astype(np.int8),
                   **{c: np.asarray(v["actions"]).astype(np.int8) for c, v in inp["comparators"][arm].items()
                      if v["actions"] is not None}}
        refs[arm] = {n: view(R.point(y, a, native)) for n, a in systems.items()}
        curves[arm] = deferral_curves(y, native)
    return dict(policies=out, references=refs, deferral=curves, not_scored={"G-2": "no outer actions exist; it is reported by "
                                                                              "its locks and outcome only"},
                denominators=dict(of_all_rows="all common rows, or all rows of the class", of_issued_rows="rows with an "
                                  "automatic call"), nadeau_bengio=dict(m=m, level=1 - .05 / m, test_to_train=dict(ratio),
                                                                        quantity="fold coverage, policy minus comparator"))


def ratios(fitting_rows: Mapping[str, Mapping[str, Any]], fold) -> Dict[str, float]:
    """The average over folds of outer rows over fitting rows, from the sealed comparator locks' row counts."""
    n = [int(np.sum(np.asarray(fold) == k)) for k in M.FOLDS]
    return {a: float(np.mean([n[k] / rows[str(k)]["rows"] for k in M.FOLDS])) for a, rows in fitting_rows.items()}
