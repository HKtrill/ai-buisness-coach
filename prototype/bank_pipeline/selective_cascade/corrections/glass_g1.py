"""PR 48 Commit 4, Step 4A, GLASS iteration 1: G-1 (registry hypothesis record ``glass.iteration1``).

G-1 is GLASS-A0 with one change, taken verbatim from the sealed hypothesis: the positive filter's internal level grid
is 1...1000 thousandths instead of ceil(0.33 x 1000)...1000. The constraint is unchanged: a level is admissible only
if its pooled leave-one-block-out decisions meet precision 0.33 exactly; then the most issued rows win, ties going to
the lower level. The negative side, the arbiter (two-pass ILP, CBC settings, per-rule gates, predicates, nested
structure), the fold lock and the integrated floors are GLASS-A0's, called unchanged (``glass_a0``, ``a0``). Only the
level procedure and the fold preparation that calls it are restated here, with the grid's first level as a
parameter; at the registered first level they reproduce GLASS-A0 exactly (tests, and S0 on the Commit 2 inputs).

Order (amendment ``stopping``):

1. **S0, zero fits.** Every fold's GLASS-A0 filter is rebuilt and must equal the Commit 2 lock record
   (``c2_20261220_005121/a0_locks``, authenticated through its pinned evaluation), and the extended filter is run in
   every fold. If no positive cut changes in any fold (deployment or nested), the iteration is a no-op: no fit runs
   and ``no_op_S0`` consumes it.
2. **The run** (``runs.opened``): reserved, published with its plan, then fitted under the GLASS-A0 ledger and
   ceilings (at most 5 base two-pass fits and 5 M3 repeats; 10 fits and 16,200 s). Every base fit records the
   arbiter's per-rule quality-gate outcomes (reporting.gate_rejections, reporting only).
3. **Locks** from the verified receipts, by GLASS-A0's lock rule:
   * a ceiling stop is S1 (``ceiling_S1``, never scored);
   * an unresolved fold is a computational failure;
   * any infeasible fold is S2 (a descriptive frontier only);
   * every fold equal to its Commit 2 lock is S3 (no outer scoring).
4. **Outer actions** (zero fits, label-free) are sealed in the run before any label is read. Then comes the
   registered evaluation (``evaluation.evaluate``) against the release's fitting-locked comparators, with the
   descriptive panel. The outcome record carries the candidate's row-level actions and traces."""
from __future__ import annotations

import os
from fractions import Fraction
from math import ceil
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from feature_research import research_records as records
from .. import a0 as R
from .. import contract as K
from .. import glass_a0 as A
from . import runs

ARM = "glass"
SCOPE = runs.SCOPES[ARM]
FOLDS = tuple(range(5))
GRID = A.GRID
POSITIVE_START = 1                                     # G-1: the positive grid starts at 1 thousandth
COMMIT2_RUN = "c2_20261220_005121"                     # the GLASS-A0 first evaluation (screens.GLASS_RUN)
COMMIT2_EVALUATION = "fe6dad4085e2b08ef429b7a585d0079b46c13f52a75b8073305792e092020502"
LOCKS, OUTER, EVALUATION = "g1_locks", "g1_outer", "g1_evaluation"
SEEDS = dict(random_state=42, bootstrap=4506)
NOTEBOOK = "selective_cascade.corrections.glass_g1 (PR 48 Commit 4, Step 4A)"
STARTING_NPV = .967                                    # GLASS's roadmap starting NPV (reported descriptively)
IMPLEMENTATION_FILES = runs.SHARED_FILES + ("selective_cascade/corrections/glass_g1.py",
                                            "selective_cascade/corrections/test_glass_g1.py",
                                            "research_logs/pr48/step4a_glass_g1_v1.json")
#: every file a G-1 run's results depend on, whose LF digests the run records (and ``reopen`` re-checks)
RUN_CODE = tuple(dict.fromkeys(R.CODE + R.REUSED + IMPLEMENTATION_FILES + (
    "selective_cascade/evaluation.py", "selective_cascade/comparators.py", "selective_cascade/traces.py",
    "selective_cascade/step4a.py", "selective_cascade/registry.py", "selective_cascade/amendment.py",
    "selective_cascade/amendment_pin.py", "research_logs/pr48/decision_contract_amendment_v1_1.json")))


def require(ok, message: str) -> None:
    K.require(ok, f"G-1: {message}")


# =========================================================================== 1. the extended filter (zero fits)
def level_start(floor: Fraction, side: str, positive_start: int = POSITIVE_START) -> int:
    """The first level of a side's grid (thousandths): G-1's positive grid starts at ``positive_start``; the negative
    side keeps GLASS-A0's ceil(floor x 1000)."""
    base = int(ceil(floor * GRID))
    if side != "positive":
        return base
    A.require(1 <= int(positive_start) <= base, f"the positive grid must start between 1 and {base}")
    return int(positive_start)


def select_level(p, y, block, floor: Fraction, side: str, start: int) -> Dict[str, Any]:
    """``glass_a0.select_level`` with the grid starting at ``start``: every block of the pool is decided by the cuts
    fitted on the pool's other blocks at each level; the level is the one whose pooled decisions issue the most rows
    while their precision (positive side) or NPV (negative side) meets the floor exactly, ties to the lower level; the
    cut is that level's on the whole pool. No level meets the floor: the side issues nothing (cut +inf / -inf)."""
    blocks = sorted(int(b) for b in np.unique(block))
    A.require(len(blocks) >= 2, "the level procedure needs at least two blocks")
    levels = np.arange(int(start), GRID + 1, dtype=np.int64)
    issued = np.zeros(len(levels), np.int64)
    good = np.zeros(len(levels), np.int64)
    target = (y == 1) if side == "positive" else (y == 0)
    for j in blocks:
        out = block != j
        c = A._cuts_for_levels(p[out], y[out], levels, side)
        pj, tj = p[block == j], target[block == j]
        hit = (pj[None, :] >= c[:, None]) if side == "positive" else (pj[None, :] <= c[:, None])
        issued += hit.sum(axis=1)
        good += (hit & tj[None, :]).sum(axis=1)
    meets = (issued > 0) & (good * floor.denominator >= floor.numerator * issued)
    if not meets.any():
        return dict(level=None, cut=np.inf if side == "positive" else -np.inf, issued=0, good=0)
    best = int(np.lexsort((levels, -issued, ~meets))[0])     # feasible first, most issued, then the lower level
    q = int(levels[best])
    return dict(level=q, cut=float(A._cuts_for_levels(p, y, np.array([q]), side)[0]), issued=int(issued[best]),
                good=int(good[best]))


def _side(p, y, block, floor: Fraction, side: str, start: int) -> Dict[str, Any]:
    """``glass_a0._side`` with the grid's first level as a parameter (deployment level on the whole fitting pool; for
    every fitting block j the level and cut on the pool without block j, which decide block j)."""
    deploy = select_level(p, y, block, floor, side, start)
    blocks = {}
    for j in sorted(int(b) for b in np.unique(block)):
        out = block != j
        s = select_level(p[out], y[out], block[out], floor, side, start)
        blocks[j] = dict(level=s["level"], cut=s["cut"])
    return dict(level=deploy["level"], cut=deploy["cut"], status="on" if deploy["level"] is not None else "off",
                selection=dict(issued=deploy["issued"], good=deploy["good"]), blocks=blocks)


def fit_filter(p, y, block, floors: Mapping[str, Any], *, positive_start: int = POSITIVE_START) -> Dict[str, Any]:
    """``glass_a0.fit_filter`` with G-1's positive grid (the negative side is GLASS-A0's): the filter lock of one
    outer fold and its honest out-of-fit decisions on the fitting rows."""
    p, y, block = np.asarray(p, float), np.asarray(y).astype(int), np.asarray(block).astype(int)
    A.require(p.shape == y.shape == block.shape and np.isfinite(p).all() and np.isin(y, (0, 1)).all(),
              "filter inputs")
    A.require(len(np.unique(block)) >= 3, "the nested honest filter needs at least three fitting blocks")
    qp, qn = A._q(floors["precision"]), A._q(floors["npv"])
    pos = _side(p, y, block, qp, "positive", level_start(qp, "positive", positive_start))
    neg = _side(p, y, block, qn, "negative", level_start(qn, "negative"))
    honest = np.empty(len(p), np.int8)
    for j in pos["blocks"]:
        m = block == j
        honest[m] = A.filter_codes(p[m], pos["blocks"][j]["cut"], neg["blocks"][j]["cut"])
    up, down = honest == A.F_POS, honest == A.F_NEG
    metrics = dict(issued_positive=int(up.sum()), true_positive=int((up & (y == 1)).sum()),
                   issued_negative=int(down.sum()), true_negative=int((down & (y == 0)).sum()),
                   conflicts=int((honest == A.F_CONFLICT).sum()), unresolved=int((honest < 0).sum()))
    return dict(positive=pos, negative=neg, cut_positive=pos["cut"], cut_negative=neg["cut"], honest=honest,
                honest_metrics=metrics)


def prepare_fold(fold: int, pool, fit: pd.DataFrame, y_fit, floors: Mapping[str, Any], *,
                 positive_start: int = POSITIVE_START) -> Dict[str, Any]:
    """``glass_a0.prepare`` with G-1's filter: everything of outer fold ``fold`` that precedes the arbiter fit (zero
    fits). The router bins, edges, predicates and the inner-bins provider are built exactly as GLASS-A0 builds them,
    on the rows the G-1 honest filter leaves unresolved."""
    y = np.asarray(y_fit).astype(int)
    A.require(len(fit) == len(y) and fit.index.is_unique, "fitting rows and labels")
    block = fit[A.BLOCK].to_numpy().astype(int)
    A.require(fold not in set(block) and len(set(block)) == 4,
              f"fold {fold}: fitting rows are not the other four blocks")
    where = pd.Index(pool.X_fit.index).get_indexer(fit.index)
    A.require((where >= 0).all(), f"fold {fold}: Stage 4 fitting rows outside the pool's fitting rows")
    A.require(np.array_equal(pool.y_fit.to_numpy().astype(int)[where], y), f"fold {fold}: labels differ from the pool's")
    filt = fit_filter(fit[A.EBM_P].to_numpy(float), y, block, floors, positive_start=positive_start)
    rem = (filt["honest"] == A.F_OPEN) | (filt["honest"] == A.F_CONFLICT)
    router = pool.router_engineer()
    engineer = router.fit(pool.X_fit, pool.y_fit)
    base = pool.router_inner_features(router)(pool.X_fit, pool.y_fit)
    A.require(base.engineer is engineer, f"fold {fold}: the provider does not reuse the router's engineer")
    bins = base.base_bins.iloc[where]
    edges, X_rem, provider = None, None, None
    if rem.any():
        r = fit[rem]
        edges = dict(lrprob=A.tercile_edges(r[A.LR_P]), ebmprob=A.tercile_edges(r[A.EBM_P]))
        preds = A.score_predicates(r[A.LR_P], r[A.EBM_P], r[A.LR_FLAG], r[A.EBM_FLAG], edges, r.index)
        X_rem = pd.concat([bins.iloc[np.flatnonzero(rem)][list(A.RF_FEATURES_BINARY)], preds], axis=1)
        provider = A.RemainderInnerBins(base, pool.X_fit.index, pool.y_fit.to_numpy(), X_rem, y[rem], preds)
    return dict(fold=int(fold), floors=dict(floors), filter=filt, rows=fit.index, y=y, block=block, remainder=rem,
                edges=edges, engineer=engineer, base=base, bins=bins, X_rem=X_rem,
                y_rem=None if X_rem is None else y[rem], provider=provider, fit=fit)


def prepare(data: Mapping[str, Any], floors, k: int) -> Dict[str, Any]:
    t = data["tables"][k]
    return prepare_fold(k, data["pools"][k], t["fit"], data["y"][k], floors)


def _positive_cuts(filt: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    pos = filt["positive"]
    out = {"deployment": dict(level=pos["level"], cut=A._finite(pos["cut"]))}
    for j, b in sorted(pos["blocks"].items()):
        out[f"block_{j}"] = dict(level=b["level"], cut=A._finite(b["cut"]))
    return out


def commit2_locks() -> Dict[str, Any]:
    """The Commit 2 GLASS-A0 lock record, authenticated through the pinned Commit 2 evaluation that binds it."""
    ev = records.read_run_record(COMMIT2_RUN, "a0_evaluation", root=K.ROOT)
    require(ev["content_sha256"] == COMMIT2_EVALUATION, "the Commit 2 GLASS-A0 evaluation is not the accepted one")
    lr = records.read_run_record(COMMIT2_RUN, R.LOCKS, root=K.ROOT)
    require(lr["content_sha256"] == ev["binding"][R.LOCKS], "the Commit 2 lock record is not the evaluated one")
    return lr


def zero_fit_check(data: Mapping[str, Any], floors: Mapping[str, Any], commit2: Mapping[str, Any]) -> Dict[str, Any]:
    """S0 (zero fits): per fold, GLASS-A0's filter rebuilt from the authenticated inputs (it must equal the Commit 2
    record: identical decisions on the Commit 2 inputs) and the extended filter. The iteration is a no-op only when
    no positive cut changes in any fold, deployment or nested. The negative side must be GLASS-A0's."""
    folds, changed = {}, False
    for k in FOLDS:
        t = data["tables"][k]["fit"]
        y = np.asarray(data["y"][k]).astype(int)
        p, block = t[A.EBM_P].to_numpy(float), t[A.BLOCK].to_numpy().astype(int)
        base = A.fit_filter(p, y, block, floors)
        rec = commit2["folds"][str(k)]["prepare"]["filter"]
        require(R.digest(A.filter_record(base)) == R.digest(rec),
                f"fold {k}: GLASS-A0's filter is not reproduced from the Commit 2 lock record")
        ext = fit_filter(p, y, block, floors)
        require(R.digest(A.filter_record(ext)["negative"]) == R.digest(A.filter_record(base)["negative"]),
                f"fold {k}: the negative side differs from GLASS-A0's")
        before, after = _positive_cuts(base), _positive_cuts(ext)
        moved = sorted(key for key in before if before[key]["cut"] != after[key]["cut"])
        folds[str(k)] = dict(positive_before=before, positive_after=after, cuts_changed=moved,
                             honest_before=dict(base["honest_metrics"]), honest_after=dict(ext["honest_metrics"]))
        changed |= bool(moved)
    return dict(positive_cuts_changed=bool(changed), folds=folds, estimator_fits=0,
                grid=dict(positive=[POSITIVE_START, GRID], negative="ceil(npv floor x 1000)...1000, as GLASS-A0"),
                commit2=dict(run_id=COMMIT2_RUN, a0_locks=commit2["content_sha256"], reproduced=True),
                rule="stopping.S0: the extended filter lock is run in every fold before any ILP fit; it stops the "
                     "iteration only as a no-op, when no positive cut changes in any fold (nested or deployment)")


# =========================================================================== 2. gate rejections (reporting only)
PASS1_GATES = ("precision_low", "precision_high", "leakage_rate", "leakage_abs", "coverage_low", "coverage_high")
PASS2_GATES = ("precision_low", "precision_high", "recall_low", "recall_high", "coverage_low", "coverage_high")


def _definition(rule) -> str:
    return " & ".join(f"{f}={v}" for f, v in sorted((str(f), str(v)) for f, v in rule.segment))


def _pass1_gates(qf, rule, y_arr: np.ndarray, total: int):
    """``QualityGateFilter.apply_quality_gates_pass1``'s comparisons for one rule, restated (True: the gate holds)."""
    from glass_pipeline.glass_router.ilp_rule_selector.utils import get_covered_indices
    covered = get_covered_indices(rule)
    if covered:
        subs = int((y_arr[np.fromiter(covered, dtype=np.int64)] == 1).sum())
    else:
        subs = int(rule.support * (1 - rule.precision))
    leak = subs / total if total > 0 else 0.0
    gates = dict(precision_low=not (rule.precision < qf.min_precision_pass1),
                 precision_high=not (rule.precision > qf.max_precision_pass1),
                 leakage_rate=not (leak > qf.max_subscriber_leakage_rate_pass1),
                 leakage_abs=not (subs > qf.max_subscriber_leakage_absolute_pass1),
                 coverage_low=not (qf.min_coverage_pass1 is not None and rule.coverage < qf.min_coverage_pass1),
                 coverage_high=not (qf.max_coverage_pass1 is not None and rule.coverage > qf.max_coverage_pass1))
    return gates, dict(precision=float(rule.precision), recall=float(rule.recall), coverage=float(rule.coverage),
                       leakage_rate=float(leak), subscribers=float(subs))


def _pass2_gates(qf, rule):
    gates = dict(precision_low=not (rule.precision < qf.min_precision_pass2),
                 precision_high=not (rule.precision > qf.max_precision_pass2),
                 recall_low=not (rule.recall < qf.min_recall_pass2),
                 recall_high=not (rule.recall > qf.max_recall_pass2),
                 coverage_low=not (qf.min_coverage_pass2 is not None and rule.coverage < qf.min_coverage_pass2),
                 coverage_high=not (qf.max_coverage_pass2 is not None and rule.coverage > qf.max_coverage_pass2))
    return gates, dict(precision=float(rule.precision), recall=float(rule.recall), coverage=float(rule.coverage))


class GateRecorder:
    """reporting.gate_rejections for one arbiter fit: every call of the per-rule quality gates (Pass 1 and Pass 2;
    every nested OOF selection and the deployment selection, numbered in call order), each candidate rule's gate
    outcomes restated with the filter's own thresholds and checked against the verdict the call returned. Reporting
    only: the gates are wrapped for the duration of the fit (no PR 47 module is modified) and every call's result is
    returned unchanged; a recording problem is reported (``consistent`` False), never raised into the fit."""

    def __init__(self, fold: int):
        self.fold, self.calls, self.candidates = int(fold), [], dict(pass1=[], pass2=[])
        self.consistent, self.problems = True, []

    def __enter__(self):
        from glass_pipeline.glass_router.ilp_rule_selector.quality_gate_filter import QualityGateFilter as Q
        self.Q = Q
        self.orig = (Q.__dict__["apply_quality_gates_pass1"], Q.__dict__["apply_quality_gates_pass2"])
        rec, (o1, o2) = self, self.orig

        def pass1(qf, *args, **kwargs):
            out = o1(qf, *args, **kwargs)
            cand = args[0] if args else kwargs["candidates"]
            y_val = args[1] if len(args) > 1 else kwargs["y_val"]
            rec._record(qf, "pass1", cand, y_val, out)
            return out

        def pass2(qf, *args, **kwargs):
            out = o2(qf, *args, **kwargs)
            rec._record(qf, "pass2", args[0] if args else kwargs["candidates"], None, out)
            return out
        Q.apply_quality_gates_pass1, Q.apply_quality_gates_pass2 = pass1, pass2
        return self

    def __exit__(self, *exc):
        self.Q.apply_quality_gates_pass1, self.Q.apply_quality_gates_pass2 = self.orig
        return False

    def _record(self, qf, name: str, candidates, y_val, out) -> None:
        try:
            n = sum(c["pass"] == name for c in self.calls)
            call = f"{name}.call{n}"
            valid, rejected = out
            valid_ids = {id(r) for r in valid}
            rejected_rules = [r[0] if isinstance(r, tuple) else r for r in rejected]
            rejected_ids = {id(r) for r in rejected_rules}
            if name == "pass1":
                y_arr = np.asarray(y_val)
                total = int((y_arr == 1).sum())
                leak = {id(r[0]): (float(r[1]), int(r[2])) for r in rejected if isinstance(r, tuple)}
            order = PASS1_GATES if name == "pass1" else PASS2_GATES
            for i, rule in enumerate(candidates):
                gates, metrics = _pass1_gates(qf, rule, y_arr, total) if name == "pass1" else _pass2_gates(qf, rule)
                ok = all(gates.values())
                if ok != (id(rule) in valid_ids) or (not ok) != (id(rule) in rejected_ids):
                    self.consistent = False
                    self.problems.append(f"{call}: rule {i} verdict differs from the restated gates")
                if name == "pass1" and id(rule) in leak and (abs(leak[id(rule)][0] - metrics["leakage_rate"]) > 1e-12
                                                             or leak[id(rule)][1] != int(metrics["subscribers"])):
                    self.consistent = False
                    self.problems.append(f"{call}: rule {i} leakage differs from the call's")
                self.candidates[name].append(dict(
                    id=f"{call}.{i}", **{"pass": name}, fold=self.fold, call=call, definition=_definition(rule),
                    support=int(rule.support), metrics=metrics, gates=gates,
                    reason=None if ok else next(g for g in order if not gates[g])))
            self.calls.append(dict(pass_=name, call=call, candidates=len(candidates), valid=len(valid),
                                   rejected=len(rejected), **{"pass": name}))
        except Exception as exc:                            # reporting must never alter or stop the fit
            self.consistent = False
            self.problems.append(f"{name}: recording failed ({type(exc).__name__}: {exc})")

    def report(self) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        summary, arrays = {}, {}
        for name, gates in (("pass1", PASS1_GATES), ("pass2", PASS2_GATES)):
            s, a = runs.rejection_arrays(f"gates.{name}", self.candidates[name], gates)
            summary[name], arrays = s, dict(arrays, **a)
        calls = [{k: v for k, v in c.items() if k != "pass_"} for c in self.calls]
        return dict(summary, calls=calls, consistent=self.consistent, problems=self.problems[:20],
                    role="reporting only: selection and decisions are unchanged"), arrays


# =========================================================================== 3. the run: contracts, fits, locks
class Store(R.Store):
    """The Commit 2 store (write-once nodes, durable progress) started as a Commit 4 run."""

    def start(self, *, seeds: Mapping[str, int], plan: Mapping[str, Any], code_files=()):
        self._run = records.start_run(commit=runs.COMMIT, seeds=dict(seeds), root=self.root, run_id=self.run_id,
                                      notebook=NOTEBOOK, code_files=tuple(code_files))
        return records.write_run_record(self._run, runs.PLAN, dict(plan))


def base_contract(plan_sha: str, k: int, prep, settings_sha: str) -> Dict[str, Any]:
    return dict(kind="g1_base_fit", registration=runs.registration_pin(ARM), plan=plan_sha, fold=k,
                prepare=R.digest(R.prep_summary(prep)), settings=settings_sha)


def repeat_contract(k: int, base: Mapping[str, Any], keys: List[str]) -> Dict[str, Any]:
    return dict(kind="g1_m3_repeat", registration=runs.registration_pin(ARM), fold=k, base=base["content_sha256"],
                keys=list(keys))


def fit_folds(store: Store, data, ledger, s) -> None:
    """``a0.fit_folds`` with G-1's fold preparation and contracts, and the gate recorder around every base fit: each
    fold's base fit, then every needed M3 repeat; a completed or failed node is never run again, an interrupted one
    gets one retry. Raises ``a0.CeilingStop`` when a ceiling stops the configuration."""
    from corrected_cascade import execution as EX
    from stage2_crossfit import evidence as E
    plan_sha = store.plan()["content_sha256"]
    for k in FOLDS:
        t0 = perf_counter()
        prep = prepare(data, s["floors"], k)
        already = perf_counter() - t0
        if prep["X_rem"] is None:
            continue
        name, contract = R.base_node(k), base_contract(plan_sha, k, prep, s["sha"])
        status, _ = store.status(name, R.node_digest(contract))
        if status in ("completed", "failed"):
            continue
        R._admit(store, ledger, name, status)

        def work(meter, prep=prep, k=k):
            with GateRecorder(k) as gates:
                glass, ev, error = R._fit(prep, s["cfg"], s["rf"], s["ranker"], data["tables"][k]["outer"].index)
            g_summary, g_arrays = gates.report()
            rec = dict(fold=k, prepare=R.prep_summary(prep), evidence=ev, meter=R.meter_record(meter),
                       gate_rejections=g_summary)
            if glass is None:
                return "fail", "exception", error, rec
            outs = A.arbiter_outputs(glass, prep)
            arrays = dict(rows=np.asarray(prep["X_rem"].index, np.int64),
                          path=np.array([R.PATH_CODE[d] for d in outs["decisions"]], np.int8), **g_arrays)
            rec["arbiter"] = dict(rules=outs["rules"], empty_passes=glass.empty_passes(),
                                  pass2_refusal=getattr(glass, "pass2_refusal_", None),
                                  decisions_sha256=R.array_digest(arrays["path"]))
            return "complete", {"serving": EX.glass_serving_copy(glass, prep["X_rem"])}, arrays, rec
        R.attempt(store, ledger, name, contract, already, work)
        R._after(ledger)
    for k in FOLDS:
        base = store.receipt(R.base_node(k))
        if base is None:
            continue
        keys = E.unproven_selections(base["record"]["evidence"])
        if not keys:
            continue
        name, contract = R.repeat_node(k), repeat_contract(k, base, keys)
        status, _ = store.status(name, R.node_digest(contract))
        if status in ("completed", "failed"):
            continue
        t0 = perf_counter()
        prep = prepare(data, s["floors"], k)
        already = perf_counter() - t0
        require(R.digest(R.prep_summary(prep)) == R.digest(base["record"]["prepare"]),
                f"fold {k}: the rebuilt inputs differ from the base fit's")
        R._admit(store, ledger, name, status)

        def work(meter, prep=prep, k=k, keys=keys):
            glass, ev, error = R._fit(prep, s["cfg"], s["rf"], s["ranker"], data["tables"][k]["outer"].index)
            m3 = E.m3_record(keys, ev.get("selection_reports") if glass is not None else None, error=error)
            return "complete", {}, {}, dict(fold=k, keys=keys, m3=R.jsonable(m3), meter=R.meter_record(meter))
        R.attempt(store, ledger, name, contract, already, work)
        R._after(ledger)


def fold_lock(prep, store: Store, plan_sha: str, s, k: int) -> Dict[str, Any]:
    """``a0.fold_lock`` with G-1's contracts: fold k's lock from its verified receipts and outputs (no fit), with the
    base fit's gate-rejection summary."""
    from stage2_crossfit.evidence import M3_KEY, unproven_selections
    if prep["X_rem"] is None:
        return dict(A.lock_fold(prep), nodes={})
    name, contract = R.base_node(k), base_contract(plan_sha, k, prep, s["sha"])
    d = R.node_digest(contract)
    status, detail = store.status(name, d)
    if status != "completed":
        why = f"base fit {status}" + (f": {detail.get('cause')}: {detail.get('error')}" if status == "failed" else "")
        gates = ((detail.get("record") or {}).get("gate_rejections")) if status == "failed" else None
        return dict(fold=k, status="unresolved", candidate=None, reason=why, nodes={name: dict(status=status)},
                    gate_rejections=gates)
    base = detail["record"]
    require(R.digest(R.prep_summary(prep)) == R.digest(base["prepare"]), f"fold {k}: rebuilt inputs differ from the fit")
    arrays = store.load_arrays(name, d)
    served = store.load_object(name, "serving", d)
    arb = base["arbiter"]
    served_rules = {p: [r.record() for r in A.rules_of(getattr(served, f"{p}_rules"), prep["X_rem"], prep["y_rem"])]
                    for p in ("pass1", "pass2")}
    require(R.digest(served_rules) == R.digest(arb["rules"]), f"fold {k}: the serving copy's rules differ from the receipt's")
    require(R.array_digest(arrays["path"]) == arb["decisions_sha256"]
            and np.array_equal(arrays["rows"], np.asarray(prep["X_rem"].index, np.int64)),
            f"fold {k}: fitting arrays differ from the receipt")
    nodes = {name: dict(status="completed", content_sha256=detail["content_sha256"], attempt=detail["attempt"])}
    ev = dict(base["evidence"])
    keys = unproven_selections(ev)
    if keys:
        rname = R.repeat_node(k)
        rstatus, rdetail = store.status(rname, R.node_digest(repeat_contract(k, detail, keys)))
        nodes[rname] = dict(status=rstatus)
        if rstatus == "completed":
            ev[M3_KEY] = rdetail["record"]["m3"]
            nodes[rname].update(content_sha256=rdetail["content_sha256"], attempt=rdetail["attempt"])
    sel = A.classify_selections(ev, arb["empty_passes"], s["cfg"].pass1_oof_folds, s["cfg"].remainder_min_size)
    decisions = np.array(["uncertain", "pass1", "pass2"])[arrays["path"]]
    out = A.lock_fold(prep, dict(rules=arb["rules"], decisions=decisions), sel)
    cbc = dict(selections=sel.get("selections"), phases=(base.get("meter") or {}).get("cbc"), seconds=base.get("seconds"))
    return dict(out, nodes=nodes, cbc=cbc, gate_rejections=base.get("gate_rejections"))


def lock_record(store: Store, data, s, ledger, stop: Optional[str]) -> Dict[str, Any]:
    """The ``g1_locks`` body: every fold's lock, the ledger and its ceilings. Any ceiling overrun or stop makes the
    configuration unresolved, whatever the folds achieved."""
    plan_sha = store.plan()["content_sha256"]
    t = ledger.totals()
    over = ledger.exceeded(t)
    folds = {}
    for k in FOLDS:
        prep = prepare(data, s["floors"], k)
        folds[k] = dict(fold_lock(prep, store, plan_sha, s, k), prepare=R.prep_summary(prep))
    status = R.pooled_status(folds)
    if over or stop:
        status = "unresolved"
    return dict(registration=runs.registration_pin(ARM), plan=plan_sha, status=status,
                ceiling=dict(stop=stop, exceeded=over, budget=dict(store.plan()["budget"])),
                ledger=t, folds={str(k): R.jsonable(folds[k]) for k in FOLDS})


def same_lock(g1: Mapping[str, Any], c2: Mapping[str, Any]) -> bool:
    """S3: a G-1 fold lock equals its Commit 2 lock when both are locked with the same candidate, filter cuts,
    score-predicate edges and rules (the same decision function on the outer rows)."""
    if g1.get("status") != "locked" or c2.get("status") != "locked":
        return False

    def key(f):
        return dict(candidate=f["candidate"], cuts=[f["filter"]["cut_positive"], f["filter"]["cut_negative"]],
                    edges=f["edges"], rules=f["rules"])
    return R.digest(key(g1)) == R.digest(key(c2))


# =========================================================================== 4. outer actions and evaluation
def outer_actions(data, locks, status: str, floors, rows: np.ndarray, prepared: Mapping[int, Any]
                  ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """``a0.outer_actions`` with G-1's fold preparation: every fold's outer rows under its lock, aligned to ``rows``
    (the sealed common rows), label-free; the actions of all three nested candidates and the traced system (the
    locked candidate; descriptively, for a fold without a feasible lock, the complete candidate). ``action.locked``
    exists only when every fold locked. Every traced action is rebuilt from its trace and the lock."""
    require(status in ("locked", "infeasible"), "an unresolved configuration is never scored")
    pos = {int(r): i for i, r in enumerate(rows)}
    n = len(rows)
    out = {c: np.full(n, -9, np.int8) for c in A.CANDIDATES}
    trace = {f: None for f in R.TRACE_FIELDS}
    fold = np.full(n, -1, np.int8)
    summary = {}
    for k in FOLDS:
        lock = locks[k]
        traced = lock["candidate"] or A.CANDIDATES[2]
        prep = prepare(data, floors, k)
        require(R.digest(R.prep_summary(prep)) == R.digest(prepared[k]), f"fold {k}: rebuilt inputs differ from the lock")
        t = data["tables"][k]["outer"]
        bins = A.outer_frame(prep, data["pop"].X.loc[t.index], data["pop"].timeline)
        idx = np.array([pos.get(int(r), -1) for r in t.index])
        require((idx >= 0).all(), f"fold {k}: outer rows outside the sealed common rows")
        fold[idx] = k
        args = (t[A.LR_P], t[A.EBM_P], t[A.LR_FLAG], t[A.EBM_FLAG], bins)
        paths = {}
        reasons: List[int] = []
        for c in A.CANDIDATES:
            tr = A.decide(lock, c, *args)
            require(np.array_equal(A.reconstruct(tr, lock, c), tr["action"]),
                    f"fold {k}: {c} actions are not reconstructed from their traces")
            paths[c] = {p: int((tr["path"] == v).sum()) for p, v in A.PATH.items()}
            out[c][idx] = tr["action"]
            if c == traced:
                for f in R.TRACE_FIELDS:
                    if trace[f] is None:
                        trace[f] = np.zeros(n, np.asarray(tr[f]).dtype)
                    trace[f][idx] = tr[f]
                reasons = sorted(int(v) for v in np.unique(tr["reason"][tr["action"] == A.ABSTAIN]))
        summary[str(k)] = dict(rows=int(len(t)), candidate=lock["candidate"], traced=traced, paths=paths,
                               reconstructed=True, abstention_reasons=reasons,
                               engineer_reference_sha256=prep["engineer"].reference_.digest())
    require((fold >= 0).all() and all((v != -9).all() for v in out.values()), "outer rows not all scored")
    arrays = dict(rows=np.asarray(rows, np.int64), fold=fold, **{f"action.{c}": out[c] for c in A.CANDIDATES},
                  **{f"trace.{f}": trace[f] for f in R.TRACE_FIELDS})
    if status == "locked":
        arrays["action.locked"] = trace["action"].astype(np.int8)
    return arrays, summary


def outer_node(store: Store, data, s, locks_rec):
    """The ``g1_outer`` node (zero fits): every fold's outer actions and traces, renamed into place before its
    receipt; a completed node is verified and reused, an interrupted one recomputed from the sealed locks."""
    from .. import comparators as C
    from .. import curves as CV
    locks = {k: locks_rec["folds"][str(k)] for k in FOLDS}
    contract = dict(kind="g1_outer", registration=runs.registration_pin(ARM), locks=locks_rec["content_sha256"],
                    curves=dict(run_id=C.SEAL_RUN, content_sha256=C.SEAL_CONTENT))
    d = R.node_digest(contract)
    status, detail = store.status(OUTER, d)
    if status != "completed":
        common = CV.bind(C.SEAL_RUN, root=K.ROOT, content_sha256=C.SEAL_CONTENT, only=("rows",))
        arrays, summary = outer_actions(data, locks, locks_rec["status"], s["floors"],
                                        np.asarray(common["arrays"]["rows"]), {k: locks[k]["prepare"] for k in FOLDS})
        n = store.begin(OUTER, R.jsonable(contract), d, worker=f"pid{os.getpid()}")
        store.complete(OUTER, n, d, objects={}, arrays=arrays,
                       record=dict(registration=runs.registration_pin(ARM), status=locks_rec["status"],
                                   folds=summary))
        status, detail = store.status(OUTER, d)
    return detail, store.load_arrays(OUTER, d)


def descriptive(y, fold, a, outer_arrays, bound_arrays, locks_rec, comparators, contract, m: int, K_: int,
                ratio: float) -> Dict[str, Any]:
    """The descriptive panel (reporting.descriptive_panel and every_policy) of the traced G-1 system, computed with
    the existing Commit 2-3 code: pooled and per-fold summaries (F1 / F2 included), the nested candidates (stage
    contributions), issue paths, recall concession, the starting NPV, R1 and R2 (matched as registered, with their
    selection-adjusted intervals), error enrichment, random deferral, the D5 oracle and the reviewer scenarios; then
    contrasts at the locked points, the changed-decision subset against C_ref, per-fold attainment, fold coverage SD,
    the fitting-to-outer shift, gate rejections and a Nadeau-Bengio-type sensitivity interval. Descriptive only."""
    from .. import opaque_run as P
    native = np.asarray(bound_arrays[f"{ARM}.native"]).astype(np.int8)
    pooled = R.point(y, a, native)
    nat = R.point(y, native, native)
    folds = P.by_fold(y, fold, a, native)
    cov = pooled["coverage"]
    comps = {e: R.comparator(bound_arrays, ARM, e, cov, len(y)) for e in ("R1", "R2")}
    ends = R.endpoints(y, fold, a, comps, contract)
    ends["selection_adjusted"] = P.selection_adjusted(y, fold, a, comps, ends["m"], K_)
    fitting = {k: (f.get("points") or {}).get(f.get("candidate")) for k, f in locks_rec["folds"].items()}
    ref = comparators.get("C_ref", {}).get("actions")
    nb = {c: runs.nadeau_bengio(runs.fold_coverage_differences(a, v["actions"], fold), ratio, 1 - 0.05 / m)
          for c, v in comparators.items() if v["actions"] is not None}
    return dict(
        pooled=P.summarize(pooled), native=P.summarize(nat), folds=folds,
        candidates={c: dict(pooled=P.summarize(R.point(y, outer_arrays[f"action.{c}"], native)),
                            folds=P.by_fold(y, fold, outer_arrays[f"action.{c}"], native)) for c in A.CANDIDATES},
        paths=R.paths_table(y, a, outer_arrays["trace.path"], native),
        concession=K.concession(nat["tp"], pooled["tp"], pooled["positives"]),
        floor_concession=K.floor_concession(nat["tp"], contract["constraints"]["floors"][ARM]["effective_recall"],
                                            pooled["positives"]),
        starting_npv=dict(target=STARTING_NPV, met=bool(pooled["npv"] is not None and pooled["npv"] >= STARTING_NPV)),
        R1_R2=dict(ends, role="descriptive under amendment 1.1.0: R1 and R2 computed exactly as registered "
                              "(comparisons.matching); they gate nothing"),
        enrichment=pooled.get("enrichment"),
        context=P.context(y, native, a, runs_reference(ARM)),
        contrasts=runs.contrasts(y, a, comparators),
        changed_vs_C_ref=None if ref is None else runs.changed_subset(y, a, ref),
        stability=dict(fold_coverage_sd=float(np.std([folds[str(k)]["coverage"] for k in FOLDS], ddof=1))),
        fitting_to_outer=runs.fitting_to_outer(fitting, folds),
        gate_rejections={k: f.get("gate_rejections") and dict(
            pass1=f["gate_rejections"]["pass1"]["totals"], pass2=f["gate_rejections"]["pass2"]["totals"],
            consistent=f["gate_rejections"]["consistent"]) for k, f in locks_rec["folds"].items()},
        nadeau_bengio=dict(comparators=nb, quantity="fold coverage difference (candidate minus comparator)"),
        ranking="not reported: GLASS's final stage defines no ranking score (its rules and cuts are not scores)",
        not_computed=dict(runs.NOT_COMPUTED))


def runs_reference(arm: str) -> Optional[Dict[str, Any]]:
    """The PR 47 selective reference point of the arm (the Commit 1 reference record named by the Step 3A
    registration, authenticated at its digest), or None when the record does not hold the arm."""
    from .. import opaque_run as P
    r = P.registration()["reference_record"]
    rec = records.read_run_record(r["run_id"], "reference_comparisons", root=K.ROOT)
    require(rec["content_sha256"] == r["content_sha256"], "the Commit 1 reference record is not the registered one")
    ref = ((rec.get("arms") or {}).get(arm) or {}).get("reference")
    if not ref:
        return None
    mm = ref["metrics"]
    return dict(policy=ref.get("policy"), coverage=mm["coverage"], precision=mm["precision"], npv=mm["npv"],
                effective_recall=mm["effective_recall"], selective_risk=mm["selective_risk"])


def evaluate_candidate(registry, spec, chain, data, locks_rec, outer_rec, outer_arrays) -> Dict[str, Any]:
    """After the candidate's outer actions are sealed in its run: the release's outer inputs (rows, labels, folds and
    the comparators' locked outer actions), then the registered evaluation (a locked configuration) or the
    descriptive frontier (S2). The comparator-curve seal supplies the native calls and the R1 / R2 curves."""
    from .. import comparators as C
    from .. import curves as CV
    from .. import evaluation as E
    outer = E.outer_inputs(registry)
    rows = np.asarray(outer_arrays["rows"], np.int64)
    require(np.array_equal(rows, outer["rows"]) and np.array_equal(outer_arrays["fold"].astype(int), outer["fold"]),
            "the candidate's outer actions are not aligned to the release's rows")
    full = CV.bind(C.SEAL_RUN, root=K.ROOT, content_sha256=C.SEAL_CONTENT, arrays=True)
    arr = full["arrays"]
    y, fold = outer["y"], outer["fold"]
    require(np.array_equal(np.asarray(arr["y"]).astype(int), y), "the seal's labels differ from the release's")
    contract = data["contract"]
    m = 4                                                 # comparisons.multiplicity.candidate (initial design)
    ratio = float(np.mean([len(data["tables"][k]["outer"]) / len(data["tables"][k]["fit"]) for k in FOLDS]))
    binding = dict(locks=locks_rec["content_sha256"], outer=outer_rec["content_sha256"], release=outer["release"],
                   curves=full["content_sha256"])
    if locks_rec["status"] != "locked":
        a = np.asarray(outer_arrays["trace.action"]).astype(int)
        K_ = E.candidate_count(chain, ARM, spec)
        return dict(status="infeasible", binding=binding,
                    folds_infeasible=[int(k) for k, f in locks_rec["folds"].items() if f["status"] == "infeasible"],
                    descriptive=descriptive(y, fold, a, outer_arrays, arr, locks_rec, outer["comparators"][ARM],
                                            contract, m, K_, ratio),
                    note="stopping.S2: some fold has no feasible fitting lock; the complete candidate is traced where "
                         "a fold has none; every value is descriptive (no claim, no qualification)")
    a = np.asarray(outer_arrays["action.locked"]).astype(int)
    K_ = E.candidate_count(chain, ARM, spec)
    from ..amendment import primary_family_size
    require(primary_family_size("initial_design") == m, "m is not the registered candidate family size")
    panel = descriptive(y, fold, a, outer_arrays, arr, locks_rec, outer["comparators"][ARM], contract, m, K_, ratio)
    ev = E.evaluate(ARM, a, rows=rows, outer=outer, spec=spec, locks_feasible_every_fold=True, integrity_resolved=True,
                    K_candidates=K_, kind="initial_design", feature_conditioned=False, descriptive=panel)
    return dict(ev, binding=binding)


def execute(store: Store, data, s, registry, spec, chain, commit2) -> Dict[str, Any]:
    """Every remaining phase of the run, reusing verified work: fits, locks, then (stopping S1-S3 permitting) the
    sealed outer actions and the evaluation. The ledger is read (fail closed) before anything runs."""
    saved = store.plan()
    ledger = R.Ledger(store, saved["budget"])
    ledger.totals()
    lr = store.read(LOCKS)
    if lr is None:
        stop = None
        try:
            fit_folds(store, data, ledger, s)
        except R.CeilingStop as exc:
            stop = str(exc)
        store.write(LOCKS, lock_record(store, data, s, ledger, stop))
        lr = store.read(LOCKS)
    t = ledger.totals()
    require(R.digest(t) == R.digest(lr["ledger"]), "charged work changed after the locks were sealed")
    out = dict(charged=dict(fits=int(t["two_pass_fits"]), seconds=round(float(t["seconds"]), 1)), locks=lr,
               run=dict(run_id=store.run_id, plan=saved["content_sha256"], locks=lr["content_sha256"]))
    stop, over = lr["ceiling"]["stop"], lr["ceiling"]["exceeded"] or ledger.exceeded(t)
    if stop and "interrupted again after its single retry" in stop and not over:
        return dict(out, outcome="computational_failure", detail=dict(error=stop, retried="infrastructure, once"))
    if stop or over:
        return dict(out, outcome="ceiling_S1", detail=dict(ceiling=dict(stop=stop, exceeded=over)))
    if lr["status"] == "unresolved":
        why = {k: f.get("reason") for k, f in lr["folds"].items() if f["status"] == "unresolved"}
        return dict(out, outcome="computational_failure", detail=dict(error=why, retried=False))
    if lr["status"] == "locked" and all(same_lock(lr["folds"][str(k)], commit2["folds"][str(k)]) for k in FOLDS):
        return dict(out, outcome="no_op_S3", detail=dict(locks_equal_existing=True, commit2=commit2["content_sha256"]))
    outer_rec, outer_arrays = outer_node(store, data, s, lr)
    ev = store.read(EVALUATION)
    if ev is None:
        store.write(EVALUATION, R.jsonable(evaluate_candidate(registry, spec, chain, data, lr, outer_rec,
                                                              outer_arrays)))
        ev = store.read(EVALUATION)
    out["run"].update(outer=outer_rec["content_sha256"], evaluation=ev["content_sha256"])
    body = {k: v for k, v in ev.items() if k not in records.VOLATILE_KEYS}
    return dict(out, outcome="scored" if lr["status"] == "locked" else "infeasible_S2", evaluation=body,
                outer_arrays=outer_arrays)


def plan(reg: Mapping[str, Any], base: Mapping[str, Any], data, s, s0: Mapping[str, Any], b: Mapping[str, Any],
         files: Mapping[str, str], commit2: Mapping[str, Any]) -> Dict[str, Any]:
    """Everything fixed before any fit (no outer label, no outcome)."""
    from ..amendment_pin import SHA256 as AMENDMENT
    t = data["tables"]
    return R.jsonable(dict(
        registration=runs.registration_pin(ARM), base_registration=R.registration_pin(), decision_contract=K.SHA256,
        amendment=AMENDMENT, prototype="GLASS-G1 (a GLASS-A0 variant)", bindings=dict(b["binding"]),
        commit2=dict(run_id=COMMIT2_RUN, a0_locks=commit2["content_sha256"], a0_evaluation=COMMIT2_EVALUATION),
        s0=dict(digest=R.digest(s0), changed_folds=[k for k, f in s0["folds"].items() if f["cuts_changed"]]),
        inputs=dict(seal=data["seal"], population=R.jsonable(data["pop"].identity),
                    step4a_checks=[c["check"] for c in data["checks"]], references=data["references"],
                    folds={str(k): dict(fit_rows=int(len(t[k]["fit"])), fit_positives=int(data["y"][k].sum()),
                                        outer_rows=int(len(t[k]["outer"]))) for k in FOLDS}),
        arbiter=dict(settings_sha256=s["sha"]), filter=dict(reg["filter"]), fit_graph=R.fit_graph(reg),
        budget=dict(reg["budget"]), base_code=dict(sorted(files.items())),
        worker=dict(PYTHONHASHSEED=os.environ.get("PYTHONHASHSEED"))))


def _outcome_arrays(outer_arrays: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in outer_arrays.items()}


def run(*, registry, spec, scope: str) -> None:
    """Workflow stage 8's G-1 runner: authenticate, S0, then the run (started or resumed) and the arm's
    iteration_outcome record. Every opened iteration is consumed by exactly one outcome."""
    require(scope == SCOPE, f"the G-1 runner serves {SCOPE}, not {scope}")
    reg = runs.registration(ARM)
    b = runs.bound_records(registry, ARM, reg)
    base = R.registration()
    files = R.code_check(base)
    require(os.environ.get("PYTHONHASHSEED") == "0", "set PYTHONHASHSEED=0 before launching (PR 47 environment)")
    data = R.load(base)
    s = R.settings(base, data["contract"])
    require(s["sha"] == reg["arbiter"]["settings_sha256"], "the arbiter settings differ from the G-1 registration")
    commit2 = commit2_locks()
    s0 = zero_fit_check(data, s["floors"], commit2)
    if not s0["positive_cuts_changed"]:
        runs.record_outcome(registry, ARM, "no_op_S0", fits=0, seconds=0.0,
                            detail=dict(positive_cuts_changed=False, s0=s0),
                            disposition="no-op (stopping.S0): no positive cut changes; no fit ran; the iteration is "
                                        "consumed")
        return
    body = plan(reg, base, data, s, s0, b, files, commit2)
    with runs.opened(ARM, body, Store, seeds=SEEDS, code_files=RUN_CODE) as store:
        res = execute(store, data, s, registry, spec, b["chain"], commit2)
    o, fits, secs = res["outcome"], res["charged"]["fits"], res["charged"]["seconds"]
    common = dict(run=res["run"], s0=dict(positive_cuts_changed=True, changed_folds=body["s0"]["changed_folds"]))
    if o in ("ceiling_S1", "computational_failure", "no_op_S3"):
        label = {"ceiling_S1": "failed (stopping.S1): a ceiling stopped the configuration; it is never scored",
                 "computational_failure": "unresolved: computational failure; never scored",
                 "no_op_S3": "no-op (stopping.S3): every fold's lock equals its Commit 2 lock; no outer scoring"}[o]
        runs.record_outcome(registry, ARM, o, fits=fits, seconds=secs, detail=dict(common, **res["detail"]),
                            disposition=label)
        return
    ev = res["evaluation"]
    arrays = _outcome_arrays(res["outer_arrays"])
    if o == "infeasible_S2":
        runs.record_outcome(registry, ARM, o, fits=fits, seconds=secs, arrays=arrays, detail=dict(
            common, folds_infeasible=ev["folds_infeasible"], evaluation_record=res["run"]["evaluation"],
            descriptive=ev["descriptive"],
            exposure="outer labels of the 32,033 common outer rows (released at the comparator release): the "
                     "descriptive frontier of the infeasible G-1 candidate"),
            disposition="infeasible (stopping.S2): descriptive frontier only; no claim")
        return
    runs.record_outcome(registry, ARM, "scored", fits=fits, seconds=secs, arrays=arrays, detail=dict(
        common, evaluation=ev, evaluation_record=res["run"]["evaluation"],
        exposure="outer results of the G-1 candidate on the 32,033 common outer rows (labels released at the "
                 "comparator release)"),
        disposition=ev["dispositions"]["statistical_qualification"])
