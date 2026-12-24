"""PR 48 Commit 4, Step 4A, OPAQUE iteration 1: A0-L (registry hypothesis record ``opaque.iteration1``).

A0-L is OPAQUE-A0 with one change, taken verbatim from the sealed hypothesis: ``max_subscriber_leakage_rate`` is made
non-binding for the global t1 and every nested t1_j, with a full nested refit (5 folds x 37 forests). The cap is
set to 1.0: the share of the arbiter's subscribers that a Pass 1 band routes away can never exceed it.

Unchanged:
* Pass 1 NPV >= 0.952 and Pass 2 precision >= 0.45;
* band supports 125 / 75, and the remainder >= 500 rows with both classes;
* nested_t1, 5 OOF and 5 eligibility folds, and the PR 37 forest profile;
* the absolute leakage cap (unbounded in the PR 37 profile);
* the system-level recall floor at the fold lock.

The inputs are Step 3A's, called unchanged: each fold's 29 ordered router bins and 21 binary score predicates
(``opaque_run.prepare_a0``). So are the estimator accounting (Step 3A's shared ledger, with durable reservations
before every forest), the fit-node runner (``opaque_run.run_fit_node``) and the lock rule (``opaque.lock_a0``). Band
rejection reporting (reporting.gate_rejections) records every solve's sweep (the global t1, each nested t1_j and t2):
every candidate band's bounds, support, metrics, constraint outcomes and first binding constraint. It is reporting
only: the solver's results are returned unchanged.

Order (amendment ``stopping``; S0 applies to G-1 only):
1. the run: reserved, published, then fitted (S1 at any ceiling, never scored);
2. the locks: S2 at any infeasible fold (a descriptive frontier only); S3 when every fold equals its Commit 3 lock
   (no outer scoring);
3. the outer actions, sealed label-free;
4. the registered evaluation against the release's fitting-locked comparators, with the descriptive panel."""
from __future__ import annotations

import contextlib
import io
import os
from dataclasses import replace
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from corrected_cascade.store import slug
from feature_research import research_records as records
from .. import a0 as R
from .. import contract as K
from .. import opaque as O
from .. import opaque_run as P
from . import runs

ARM = "opaque"
SCOPE = runs.SCOPES[ARM]
FOLDS = tuple(range(5))
PROTOTYPE = "OPAQUE-A0"                               # the Step 3A prototype whose ledger slots A0-L uses
LEAKAGE_NON_BINDING = 1.0
COMMIT3_RUN = "c3_20261220_132028"                    # the OPAQUE first evaluation (screens.OPAQUE_RUN)
COMMIT3_EVALUATION = "fcf320a676c2fe4f533120e6ad62a70e5465c48af11a72ed1d8f027111d542f5"
LOCKS, OUTER, EVALUATION = "a0l_locks", "a0l_outer", "a0l_evaluation"
NOTEBOOK = "selective_cascade.corrections.opaque_a0l (PR 48 Commit 4, Step 4A)"
STARTING_NPV = .963                                   # OPAQUE's roadmap starting NPV (reported descriptively)
PASS1_GATES = ("support", "npv", "leak_rate", "leak_abs", "coverage")
PASS2_GATES = ("support", "precision", "recall")
IMPLEMENTATION_FILES = runs.SHARED_FILES + ("selective_cascade/corrections/opaque_a0l.py",
                                            "selective_cascade/corrections/test_opaque_a0l.py",
                                            "research_logs/pr48/step4a_opaque_a0l_v1.json")
RUN_CODE = tuple(dict.fromkeys(P.CODE + P.REUSED + IMPLEMENTATION_FILES + (
    "selective_cascade/evaluation.py", "selective_cascade/comparators.py", "selective_cascade/traces.py",
    "selective_cascade/step4a.py", "selective_cascade/registry.py", "selective_cascade/amendment.py",
    "selective_cascade/amendment_pin.py", "research_logs/pr48/decision_contract_amendment_v1_1.json")))


def require(ok, message: str) -> None:
    K.require(ok, f"A0-L: {message}")


# =========================================================================== settings
def a0l_config(cfg):
    """OPAQUE-A0's configuration with ``max_subscriber_leakage_rate`` non-binding; nothing else changes."""
    c = replace(cfg.constraints, max_subscriber_leakage_rate=LEAKAGE_NON_BINDING)
    return replace(cfg, constraints=c)


def settings(s3: Mapping[str, Any]) -> Dict[str, Any]:
    """A0-L's fixed configuration from Step 3A's authenticated settings (``opaque_run.settings``): its A0
    configuration with the cap non-binding. ``record`` is what the A0-L registration's ``settings_sha256`` digests."""
    cfg = a0l_config(s3["cfg"])
    base = s3["cfg"].constraints
    rec = dict(a0l=dict(config=cfg.to_dict(), inputs="RF_FEATURES_BINARY + score predicates",
                        score_predicates=O.score_predicate_names()),
               base_settings_sha256=s3["sha"],
               change=dict(max_subscriber_leakage_rate=[float(base.max_subscriber_leakage_rate), LEAKAGE_NON_BINDING]))
    return dict(floors=dict(s3["floors"]), cfg=cfg, record=rec, sha=R.digest(rec), base_sha=s3["sha"])


# =========================================================================== band rejections (reporting only)
class BandRecordingSolver(O.RecordingSolver):
    """``opaque.RecordingSolver`` (itself ``ThresholdSolver`` unchanged), additionally keeping every solve's complete
    sweep: one row per realisable band with its bounds, support, metrics and binding constraints. The solver is
    always asked to keep the sweep (as ``RecordingSolver`` already does internally); the caller's ``keep_sweep`` is
    then honoured, so each result is the one the unrecorded solver returns."""

    def __init__(self, constraints):
        super().__init__(constraints)
        self.sweeps: List[Dict[str, Any]] = []

    def solve_pass1(self, proba, y, keep_sweep: bool = True):
        res = super().solve_pass1(proba, y, keep_sweep=True)
        self._keep("pass1", res)
        if not keep_sweep:
            res.sweep = None
        return res

    def solve_pass2(self, proba, y, n_positives_global=None, keep_sweep: bool = True):
        res = super().solve_pass2(proba, y, n_positives_global=n_positives_global, keep_sweep=True)
        self._keep("pass2", res)
        if not keep_sweep:
            res.sweep = None
        return res

    def _keep(self, name: str, res) -> None:
        sw = getattr(res, "sweep", None)
        self.sweeps.append(dict(role=self.log[-1]["role"], **{"pass": name},
                                sweep=None if sw is None else sw.copy()))


def band_candidates(sweeps: List[Mapping[str, Any]], fold: int) -> Dict[str, List[Dict[str, Any]]]:
    """Every candidate band of every solve in the traces.rejection_report schema; the reason is the first binding
    constraint in the solver's order."""
    out = dict(pass1=[], pass2=[])
    for s in sweeps:
        sw, name = s["sweep"], s["pass"]
        if sw is None or not len(sw):
            continue
        gates = PASS1_GATES if name == "pass1" else PASS2_GATES
        metrics = ("coverage", "npv", "leakage_rate", "subscribers_routed") if name == "pass1" else \
            ("band_fraction", "precision", "recall", "positives_in_band")
        for i, row in enumerate(sw.itertuples(index=False)):
            r = row._asdict()
            binding = [b for b in str(r["binding"]).split(",") if b]
            g = {x: x not in binding for x in gates}
            out[name].append(dict(id=f"{s['role']}.{i}", **{"pass": name}, fold=int(fold), call=s["role"],
                                  definition=f"band_size={int(r['band_size'])} threshold={float(r['threshold']):.17g}",
                                  support=int(r["band_size"]), metrics={m: float(r[m]) for m in metrics}, gates=g,
                                  reason=None if not binding else next(x for x in gates if x in binding)))
    return out


def band_report(sweeps, fold: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    cands = band_candidates(sweeps, fold)
    summary, arrays = {}, {}
    for name, gates in (("pass1", PASS1_GATES), ("pass2", PASS2_GATES)):
        s, a = runs.rejection_arrays(f"bands.{name}", cands[name], gates)
        summary[name], arrays = s, dict(arrays, **a)
    summary["solves"] = [dict(role=s["role"], **{"pass": s["pass"]}, bands=0 if s["sweep"] is None else int(len(s["sweep"])))
                         for s in sweeps]
    summary["role"] = "reporting only: selection and decisions are unchanged"
    return summary, arrays


def fit_a0l(X: pd.DataFrame, y, provider, cfg, split_fp: str) -> Dict[str, Any]:
    """``opaque.fit_a0`` with the band-recording solver: one two-pass RF arbiter fit (37 forests when both passes are
    feasible), its outcome classified only from its own evidence exactly as ``opaque.fit_a0`` classifies it."""
    y = pd.Series(np.asarray(y).astype(int), index=X.index)
    router = O.ArbiterRF(cfg)
    router.solver = BandRecordingSolver(cfg.constraints)
    try:
        with O._quiet():
            router.fit(X, y, split_fp, inner_features=provider)
        return dict(outcome="fitted", router=router, solver=router.solver.log, sweeps=router.solver.sweeps,
                    remainder=getattr(router, "remainder_check_", None), error=None)
    except Exception as exc:                                            # classified from evidence
        log = router.solver.log
        chk = getattr(router, "remainder_check_", None)
        last_infeasible = bool(log) and not log[-1].get("feasible", True)
        refused = chk is not None and (chk["rows"] < chk["min_size"] or chk["positives"] in (0, chk["rows"]))
        if isinstance(exc, ValueError) and last_infeasible:
            outcome = "proven_infeasible"
        elif isinstance(exc, ValueError) and refused and log and all(e.get("feasible") for e in log):
            outcome = "population_refused"
        else:
            outcome = "failed"
        return dict(outcome=outcome, router=None, solver=log, sweeps=router.solver.sweeps, remainder=chk,
                    infeasible=[e["role"] for e in log if not e.get("feasible", True)],
                    error=f"{type(exc).__name__}: {exc}")


# =========================================================================== the run: contracts, fits, locks
class Store(P.Store):
    """The Commit 3 store (write-once nodes, durable progress and estimator counts) started as a Commit 4 run."""

    def start(self, *, seeds: Mapping[str, int], plan: Mapping[str, Any], code_files=()):
        self._run = records.start_run(commit=runs.COMMIT, seeds=dict(seeds), root=self.root, run_id=self.run_id,
                                      notebook=NOTEBOOK, code_files=tuple(code_files))
        return records.write_run_record(self._run, runs.PLAN, dict(plan))


def node_contract(plan_sha: str, k: int, summary, settings_sha: str) -> Dict[str, Any]:
    return dict(kind="opaque_a0l_fit", registration=runs.registration_pin(ARM), plan=plan_sha, fold=k,
                prepare=R.digest(summary), settings=settings_sha)


def _work(prep, s, k, outer_index):
    """``opaque_run._a0_work`` with ``fit_a0l`` and the band report (arrays in the node, aggregate in the receipt)."""
    from corrected_cascade import execution as EX
    from stage2_crossfit import evidence as E

    def work(meter):
        rec = dict(fold=k, prepare=P.prep_summary(PROTOTYPE, prep))
        with EX.worker_environment():
            res = fit_a0l(prep["X"], prep["y"], prep["provider"], s["cfg"], prep["split_fp"])
        b_summary, b_arrays = band_report(res["sweeps"], k)
        rec.update(outcome=res["outcome"], solver=R.jsonable(res["solver"]), remainder=res["remainder"],
                   error=res["error"], estimators=int(meter.calls.get(P.CATEGORY[PROTOTYPE], 0)),
                   meter=R.meter_record(meter), band_rejections=b_summary)
        if res["outcome"] == "failed":
            return "fail", "exception", res["error"], rec
        arrays = {"rows": np.asarray(prep["rows"], np.int64), **b_arrays}
        objects = {}
        if res["outcome"] == "fitted":
            router = res["router"]
            try:                                   # the PR 38 evidence recount and the serving copy (never a rescue)
                ev = E.rf_fold_evidence(router, prep["X"], pd.Series(prep["y"], index=prep["X"].index), fold=k,
                                        heldout_index=outer_index, inner_features=prep["provider"])
                dec = O.a0_fitting_decisions(router)
                serving = O.serving_copy(router)
                imp = O.importances(serving)
            except Exception as exc:
                return "fail", "evidence", f"{type(exc).__name__}: {exc}", rec
            arrays.update(p1=np.asarray(router.oof_pass1_proba_, float), p2=np.asarray(router.oof_pass2_proba_, float),
                          remainder=np.asarray(router.remainder_mask_).astype(np.int8), path=dec["path"])
            rec.update(thresholds=dict(t1=serving["t1"], t2=serving["t2"]), evidence=R.jsonable(ev),
                       importances=imp, features=serving["features"], path_sha256=R.array_digest(dec["path"]),
                       inner_feature_pathway=R.jsonable(router.inner_feature_pathway_))
            objects = {"serving": serving}
        else:
            rec["infeasible"] = res.get("infeasible")
        return "complete", objects, arrays, rec
    return work


def fit_folds(store: Store, data, ledger, s) -> None:
    """Every fold's A0-L fit in fold order under Step 3A's estimator reservations and ceilings; a completed or failed
    node is never run again, an interrupted one gets one retry. Raises ``a0.CeilingStop`` when a ceiling stops it."""
    plan_sha = store.plan()["content_sha256"]
    for k in FOLDS:
        t0 = perf_counter()
        prep = P.prepare_a0(data, k)
        already = perf_counter() - t0
        contract = node_contract(plan_sha, k, P.prep_summary(PROTOTYPE, prep), s["sha"])
        P.run_fit_node(store, ledger, PROTOTYPE, P.fit_node(PROTOTYPE, k), contract, already,
                       _work(prep, s, k, data["tables"][k]["outer"].index))


def fold_lock(prep, store: Store, plan_sha: str, s, k: int) -> Dict[str, Any]:
    """The A0 branch of ``opaque_run.fold_lock`` with A0-L's contract: fold k's lock from its verified receipt and
    outputs (no fit), with the band-rejection summary."""
    summary = P.prep_summary(PROTOTYPE, prep)
    name = P.fit_node(PROTOTYPE, k)
    d = R.node_digest(node_contract(plan_sha, k, summary, s["sha"]))
    status, detail = store.status(name, d)
    if status != "completed":
        why = f"fit {status}" + (f": {detail.get('cause')}: {detail.get('error')}" if status == "failed" else "")
        return dict(fold=k, status="unresolved", reason=why, nodes={name: dict(status=status)})
    rec = detail["record"]
    require(R.digest(rec["prepare"]) == R.digest(summary), f"{name}: rebuilt inputs differ from the fit")
    arrays = store.load_arrays(name, d)
    require(np.array_equal(arrays["rows"], np.asarray(prep["rows"], np.int64)), f"{name}: fitting rows differ")
    nodes = {name: dict(status="completed", content_sha256=detail["content_sha256"], attempt=detail["attempt"],
                        estimators=rec["estimators"], seconds=rec["seconds"])}
    y = prep["y"]
    if rec["outcome"] != "fitted":
        lock = O.lock_a0(rec["outcome"], y, None, s["floors"])
        return dict(fold=k, status=lock["status"], lock=R.jsonable(lock), outcome=rec["outcome"], solver=rec["solver"],
                    remainder=rec["remainder"], nodes=nodes, thresholds=None, band_rejections=rec["band_rejections"])
    th = rec["thresholds"]
    dec = O.decide_a0(arrays["p1"], arrays["p2"], th["t1"], th["t2"])
    require(np.array_equal(dec["path"], arrays["path"]) and R.array_digest(arrays["path"]) == rec["path_sha256"],
            f"{name}: fitting decisions are not rebuilt from the stored scores and cuts")
    lock = O.lock_a0("fitted", y, dec, s["floors"])
    return dict(fold=k, status=lock["status"], lock=R.jsonable(lock), outcome="fitted", thresholds=th,
                solver=rec["solver"], remainder=rec["remainder"], importances=rec["importances"],
                nested_remainder=dict(rows=int(arrays["remainder"].sum()),
                                      positives=int(np.asarray(y)[arrays["remainder"].astype(bool)].sum())),
                fitting_streams={n: detail["streams"][n]["sha256"] for n in ("p1", "p2", "remainder", "path")},
                nodes=nodes, band_rejections=rec["band_rejections"],
                evidence="inner-OOF forest scores and nested (honest) remainder; cuts selected on all fitting labels "
                         "(fitting diagnostics)")


def lock_record(store: Store, data, s, ledger, stop: Optional[str]) -> Dict[str, Any]:
    """The ``a0l_locks`` body: every fold's lock, the ledger and its ceilings. Any ceiling overrun or stop makes the
    configuration unresolved, whatever its folds achieved."""
    plan_sha = store.plan()["content_sha256"]
    t = ledger.totals(upto=PROTOTYPE)
    over = ledger.exceeded(t, upto=PROTOTYPE)
    folds = {k: fold_lock(P.prepare_a0(data, k), store, plan_sha, s, k) for k in FOLDS}
    status = P.pooled_status(folds)
    if over or stop:
        status = "unresolved"
    return dict(registration=runs.registration_pin(ARM), plan=plan_sha, prototype="OPAQUE-A0L", status=status,
                ceiling=dict(stop=stop, exceeded=over, budget=dict(store.plan()["budget"])),
                ledger=t, folds={str(k): R.jsonable(folds[k]) for k in FOLDS})


def commit3_locks() -> Dict[str, Any]:
    """The Commit 3 OPAQUE-A0 lock record and its run's fit receipts, authenticated through the pinned Commit 3
    evaluation that binds the lock record."""
    ev = records.read_run_record(COMMIT3_RUN, P.EVALUATION, root=K.ROOT)
    require(ev["content_sha256"] == COMMIT3_EVALUATION, "the Commit 3 OPAQUE evaluation is not the accepted one")
    name = P.LOCKS[PROTOTYPE]
    lr = records.read_run_record(COMMIT3_RUN, name, root=K.ROOT)
    require(lr["content_sha256"] == ev["binding"][name], "the Commit 3 OPAQUE-A0 lock record is not the evaluated one")
    receipts = {}
    for k in FOLDS:
        node = lr["folds"][str(k)]["nodes"]
        n = P.fit_node(PROTOTYPE, k)
        if n in node and node[n].get("status") == "completed":
            r = records.read_run_record(COMMIT3_RUN, f"node_{slug(n)}", root=K.ROOT)
            require(r["content_sha256"] == node[n]["content_sha256"], f"{n}: the Commit 3 receipt is not the locked one")
            receipts[str(k)] = {x: r["streams"][x]["sha256"] for x in ("p1", "p2", "remainder", "path")
                                if x in r["streams"]}
    return dict(lr, fitting_streams=receipts)


def same_lock(a0l: Mapping[str, Any], c3: Mapping[str, Any], c3_streams: Optional[Mapping[str, str]]) -> bool:
    """S3: an A0-L fold lock equals its Commit 3 lock when both are locked with the same thresholds and the same
    fitting scores, remainder and decisions (the same decision function on the fitting rows and, with identical
    forests, on the outer rows)."""
    if a0l.get("status") != "locked" or c3.get("status") != "locked" or not c3_streams:
        return False
    return (R.digest(a0l["thresholds"]) == R.digest(c3["thresholds"])
            and R.digest(a0l.get("fitting_streams")) == R.digest(dict(sorted(c3_streams.items()))))


# =========================================================================== outer actions and evaluation
def outer_actions(data, locks: Mapping[str, Any], store: Store, s, rows: np.ndarray
                  ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """The A0 branch of ``opaque_run.outer_actions`` with A0-L's node identities: the outer rows under the locks,
    aligned to ``rows`` (the sealed common rows), label-free; the component policies and the traced joint system
    (descriptively, for a fold without a feasible lock, its fitted bands). ``action.locked`` exists only when every
    fold locked. Every traced action is rebuilt from its trace fields and the fold's cuts."""
    require(locks["status"] in ("locked", "infeasible"), "an unresolved configuration is never scored")
    plan_sha = store.plan()["content_sha256"]
    pos = {int(r): i for i, r in enumerate(rows)}
    n = len(rows)
    out = {c: np.full(n, -9, np.int8) for c in O.A0_CANDIDATES}
    trace: Dict[str, Optional[np.ndarray]] = {f: None for f in P.A0_TRACE}
    fold = np.full(n, -1, np.int8)
    summary, timing = {}, {}
    for k in FOLDS:
        t0 = perf_counter()
        lk = locks["folds"][str(k)]
        prep = P.prepare_a0(data, k)
        name = P.fit_node(PROTOTYPE, k)
        d = R.node_digest(node_contract(plan_sha, k, P.prep_summary(PROTOTYPE, prep), s["sha"]))
        t = data["tables"][k]["outer"]
        idx = np.array([pos.get(int(r), -1) for r in t.index])
        require((idx >= 0).all(), f"fold {k}: outer rows outside the sealed common rows")
        fold[idx] = k
        fitted = lk.get("outcome") == "fitted"
        serving = store.load_object(name, "serving", d) if fitted else None
        Z = O.head_inputs(t)
        if fitted:
            from .. import glass_a0 as G
            bins = G.outer_frame(dict(engineer=prep["engineer"]), data["pop"].X.loc[t.index], data["pop"].timeline)
            bins.index = t.index
            X = O.arbiter_frame(bins, t, prep["edges"])
        sc = O.score_a0(serving, X) if fitted else \
            dict(p1=np.full(len(t), np.nan), p2=np.full(len(t), np.nan), t1=None, t2=None)
        dec = O.decide_a0(sc["p1"], sc["p2"], sc["t1"], sc["t2"])
        tr = dict(s1=Z[O.S1].to_numpy(float), s3=Z[O.S3].to_numpy(float), p1=sc["p1"], p2=sc["p2"], **dec)
        comp = O.a0_components(dec["path"])
        paths = {st: int((dec["path"] == v).sum()) for st, v in O.A0_PATH.items()}
        th = lk.get("thresholds") or {}
        rebuilt = O.decide_a0(tr["p1"], tr["p2"], th.get("t1"), th.get("t2"))
        require(np.array_equal(rebuilt["action"], dec["action"]) and np.array_equal(comp["joint"], dec["action"]),
                f"fold {k}: actions are not rebuilt from their traces")
        for c in O.A0_CANDIDATES:
            out[c][idx] = comp[c]
        for f in P.A0_TRACE:
            v = np.asarray(tr[f])
            if trace[f] is None:
                trace[f] = np.full(n, np.nan) if v.dtype.kind == "f" else np.zeros(n, v.dtype)
            trace[f][idx] = v
        reasons = sorted(int(v) for v in np.unique(dec["reason"][dec["action"] == O.ABSTAIN]))
        summary[str(k)] = dict(rows=int(len(t)), status=lk["status"], traced="joint", paths=paths,
                               reconstructed=True, abstention_reasons=reasons)
        timing[str(k)] = round(perf_counter() - t0, 6)
    require((fold >= 0).all() and all((v != -9).all() for v in out.values()), "outer rows not all scored")
    arrays = dict(rows=np.asarray(rows, np.int64), fold=fold, **{f"action.{c}": out[c] for c in O.A0_CANDIDATES},
                  **{f"trace.{f}": trace[f] for f in P.A0_TRACE})
    if locks["status"] == "locked":
        arrays["action.locked"] = arrays["action.joint"].copy()
    return arrays, dict(folds=summary, timing=dict(folds=timing, rule="wall-clock seconds per fold on this machine "
                                                                       "(replay, loading and serving together); "
                                                                       "recorded once, never compared"))


def outer_node(store: Store, data, s, locks_rec):
    """The ``a0l_outer`` node (zero fits), renamed into place before its receipt; a completed node is verified and
    reused, an interrupted one recomputed from the sealed locks."""
    from .. import comparators as C
    from .. import curves as CV
    contract = dict(kind="opaque_a0l_outer", registration=runs.registration_pin(ARM),
                    locks=locks_rec["content_sha256"], curves=dict(run_id=C.SEAL_RUN, content_sha256=C.SEAL_CONTENT))
    d = R.node_digest(contract)
    status, detail = store.status(OUTER, d)
    if status != "completed":
        rows = np.asarray(CV.bind(C.SEAL_RUN, root=K.ROOT, content_sha256=C.SEAL_CONTENT,
                                  only=("rows",))["arrays"]["rows"])
        arrays, summary = outer_actions(data, locks_rec, store, s, rows)
        n = store.begin(OUTER, R.jsonable(contract), d, worker=f"pid{os.getpid()}")
        store.complete(OUTER, n, d, objects={}, arrays=arrays,
                       record=dict(registration=runs.registration_pin(ARM), status=locks_rec["status"],
                                   folds=summary["folds"], timing=summary["timing"], scored_rows=int(len(rows))))
        status, detail = store.status(OUTER, d)
    return detail, store.load_arrays(OUTER, d)


def descriptive(y, fold, a, outer_arrays, bound_arrays, locks_rec, comparators, contract, m: int, K_: int,
                ratio: float, reference, ledger: Mapping[str, Any]) -> Dict[str, Any]:
    """The descriptive panel of the traced A0-L system, computed with the existing Commit 2-3 code: pooled and
    per-fold summaries (F1 / F2 included), the components (Pass 1 alone, Pass 2 alone, joint), issue paths, ranking
    (AP and ROC-AUC of the traced forest scores), recall concession, the starting NPV, R1 and R2 (matched as
    registered, with selection-adjusted intervals), error enrichment, random deferral, the D5 oracle, the PR 47
    reference and the reviewer scenarios; then contrasts at the locked points, the changed-decision subset against
    C_ref, fold coverage SD, the fitting-to-outer shift, band rejections, the cost and a Nadeau-Bengio-type
    sensitivity interval. Descriptive only."""
    native = np.asarray(bound_arrays[f"{ARM}.native"]).astype(np.int8)
    pooled = R.point(y, a, native)
    nat = R.point(y, native, native)
    folds = P.by_fold(y, fold, a, native)
    cov = pooled["coverage"]
    comps = {e: R.comparator(bound_arrays, ARM, e, cov, len(y)) for e in ("R1", "R2")}
    ends = R.endpoints(y, fold, a, comps, contract)
    ends["selection_adjusted"] = P.selection_adjusted(y, fold, a, comps, ends["m"], K_)
    pa = outer_arrays["trace.path"]
    fitting = {k: ((f.get("lock") or {}).get("points") or {}).get("joint") for k, f in locks_rec["folds"].items()}
    ref = comparators.get("C_ref", {}).get("actions")
    nb = {c: runs.nadeau_bengio(runs.fold_coverage_differences(a, v["actions"], fold), ratio, 1 - 0.05 / m)
          for c, v in comparators.items() if v["actions"] is not None}
    return dict(
        pooled=P.summarize(pooled), native=P.summarize(nat), folds=folds,
        components={c: dict(pooled=P.summarize(R.point(y, outer_arrays[f"action.{c}"], native)),
                            folds=P.by_fold(y, fold, outer_arrays[f"action.{c}"], native)) for c in O.A0_CANDIDATES},
        paths={st: dict(rows=int((pa == v).sum()), positives=int(y[pa == v].sum())) for st, v in O.A0_PATH.items()},
        ranking=P.ranking(PROTOTYPE, y, fold, outer_arrays),
        concession=K.concession(nat["tp"], pooled["tp"], pooled["positives"]),
        floor_concession=K.floor_concession(nat["tp"], contract["constraints"]["floors"][ARM]["effective_recall"],
                                            pooled["positives"]),
        starting_npv=dict(target=STARTING_NPV, met=bool(pooled["npv"] is not None and pooled["npv"] >= STARTING_NPV)),
        R1_R2=dict(ends, role="descriptive under amendment 1.1.0: R1 and R2 computed exactly as registered "
                              "(comparisons.matching); they gate nothing"),
        enrichment=pooled.get("enrichment"),
        context=P.context(y, native, a, reference),
        contrasts=runs.contrasts(y, a, comparators),
        changed_vs_C_ref=None if ref is None else runs.changed_subset(y, a, ref),
        stability=dict(fold_coverage_sd=float(np.std([folds[str(k)]["coverage"] for k in FOLDS], ddof=1))),
        fitting_to_outer=runs.fitting_to_outer(fitting, folds),
        band_rejections={k: f.get("band_rejections") and dict(pass1=f["band_rejections"]["pass1"]["totals"],
                                                              pass2=f["band_rejections"]["pass2"]["totals"])
                         for k, f in locks_rec["folds"].items()},
        cost=dict(fits=ledger["fits"], estimators=ledger["estimators"], category=P.CATEGORY[PROTOTYPE],
                  fit_seconds=round(float(ledger["seconds"]), 3)),
        nadeau_bengio=dict(comparators=nb, quantity="fold coverage difference (candidate minus comparator)"),
        not_computed=dict(runs.NOT_COMPUTED))


def evaluate_candidate(registry, spec, chain, data, base_reg, locks_rec, outer_rec, outer_arrays, ledger
                       ) -> Dict[str, Any]:
    """After the candidate's outer actions are sealed in its run: the release's outer inputs, then the registered
    evaluation (a locked configuration) or the descriptive frontier (S2)."""
    from .. import comparators as C
    from .. import curves as CV
    from .. import evaluation as E
    from ..amendment import primary_family_size
    outer = E.outer_inputs(registry)
    rows = np.asarray(outer_arrays["rows"], np.int64)
    require(np.array_equal(rows, outer["rows"]) and np.array_equal(outer_arrays["fold"].astype(int), outer["fold"]),
            "the candidate's outer actions are not aligned to the release's rows")
    full = CV.bind(C.SEAL_RUN, root=K.ROOT, content_sha256=C.SEAL_CONTENT, arrays=True)
    arr = full["arrays"]
    y, fold = outer["y"], outer["fold"]
    require(np.array_equal(np.asarray(arr["y"]).astype(int), y), "the seal's labels differ from the release's")
    contract = data["contract"]
    m = primary_family_size("initial_design")
    ratio = float(np.mean([len(data["tables"][k]["outer"]) / len(data["tables"][k]["fit"]) for k in FOLDS]))
    reference = P._reference(base_reg)
    binding = dict(locks=locks_rec["content_sha256"], outer=outer_rec["content_sha256"], release=outer["release"],
                   curves=full["content_sha256"])
    K_ = E.candidate_count(chain, ARM, spec)
    if locks_rec["status"] != "locked":
        a = np.asarray(outer_arrays["action.joint"]).astype(int)
        return dict(status="infeasible", binding=binding,
                    folds_infeasible=[int(k) for k, f in locks_rec["folds"].items() if f["status"] == "infeasible"],
                    descriptive=descriptive(y, fold, a, outer_arrays, arr, locks_rec, outer["comparators"][ARM],
                                            contract, m, K_, ratio, reference, ledger),
                    note="stopping.S2: some fold has no feasible fitting lock; its fitted bands are traced; every "
                         "value is descriptive (no claim, no qualification)")
    a = np.asarray(outer_arrays["action.locked"]).astype(int)
    panel = descriptive(y, fold, a, outer_arrays, arr, locks_rec, outer["comparators"][ARM], contract, m, K_, ratio,
                        reference, ledger)
    ev = E.evaluate(ARM, a, rows=rows, outer=outer, spec=spec, locks_feasible_every_fold=True, integrity_resolved=True,
                    K_candidates=K_, kind="initial_design", feature_conditioned=False, descriptive=panel)
    return dict(ev, binding=binding)


def execute(store: Store, data, s, registry, spec, chain, commit3, base_reg) -> Dict[str, Any]:
    """Every remaining phase of the run, reusing verified work: fits, locks, then (stopping S1-S3 permitting) the
    sealed outer actions and the evaluation. The shared ledger is read (fail closed) before anything runs."""
    saved = store.plan()
    ledger = P.Ledger(store, saved["budget"])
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
    t = ledger.totals(upto=PROTOTYPE)
    require(R.digest(t) == R.digest(lr["ledger"]), "charged work changed after the locks were sealed")
    v = t["prototypes"][PROTOTYPE]
    out = dict(charged=dict(fits=int(v["fits"]), seconds=round(float(t["seconds"]), 1), estimators=int(v["estimators"])),
               locks=lr, run=dict(run_id=store.run_id, plan=saved["content_sha256"], locks=lr["content_sha256"]))
    stop, over = lr["ceiling"]["stop"], lr["ceiling"]["exceeded"] or ledger.exceeded(t, upto=PROTOTYPE)
    if stop and "interrupted again after its single retry" in stop and not over:
        return dict(out, outcome="computational_failure", detail=dict(error=stop, retried="infrastructure, once"))
    if stop or over:
        return dict(out, outcome="ceiling_S1", detail=dict(ceiling=dict(stop=stop, exceeded=over)))
    if lr["status"] == "unresolved":
        why = {k: f.get("reason") for k, f in lr["folds"].items() if f["status"] in ("unresolved", "incomplete")}
        return dict(out, outcome="computational_failure", detail=dict(error=why, retried=False))
    if lr["status"] == "locked" and all(same_lock(lr["folds"][str(k)], commit3["folds"][str(k)],
                                                  commit3["fitting_streams"].get(str(k))) for k in FOLDS):
        return dict(out, outcome="no_op_S3", detail=dict(locks_equal_existing=True, commit3=commit3["content_sha256"]))
    outer_rec, outer_arrays = outer_node(store, data, s, lr)
    ev = store.read(EVALUATION)
    if ev is None:
        store.write(EVALUATION, R.jsonable(evaluate_candidate(registry, spec, chain, data, base_reg, lr, outer_rec,
                                                              outer_arrays, v)))
        ev = store.read(EVALUATION)
    out["run"].update(outer=outer_rec["content_sha256"], evaluation=ev["content_sha256"])
    body = {k: x for k, x in ev.items() if k not in records.VOLATILE_KEYS}
    return dict(out, outcome="scored" if lr["status"] == "locked" else "infeasible_S2", evaluation=body,
                outer_arrays=outer_arrays)


def fit_graph(reg: Mapping[str, Any]) -> Dict[str, Any]:
    b = reg["budget"]
    return dict(order=[PROTOTYPE + " slots (A0-L)"], folds=list(FOLDS), zero_fit=reg["fit_graph"]["zero_fit"],
                nodes=[dict(node=P.fit_node(PROTOTYPE, k), fold=k, estimators=b["estimators"][PROTOTYPE]["per_fold"],
                            category=P.CATEGORY[PROTOTYPE]) for k in FOLDS],
                per_fold=reg["fit_graph"]["per_fold"],
                maximum=dict(estimators=b["estimators"][PROTOTYPE]["ceiling"], seconds=b["seconds"]))


def plan(reg: Mapping[str, Any], base: Mapping[str, Any], data, s, b: Mapping[str, Any], files: Mapping[str, str],
         commit3: Mapping[str, Any]) -> Dict[str, Any]:
    """Everything fixed before any fit (no outer label, no outcome)."""
    from ..amendment_pin import SHA256 as AMENDMENT
    t = data["tables"]
    return R.jsonable(dict(
        registration=runs.registration_pin(ARM), base_registration=P.registration_pin(), decision_contract=K.SHA256,
        amendment=AMENDMENT, prototype="OPAQUE-A0L (an OPAQUE-A0 registration revision)", bindings=dict(b["binding"]),
        commit3=dict(run_id=COMMIT3_RUN, a0_locks=commit3["content_sha256"], evaluation=COMMIT3_EVALUATION),
        inputs=dict(seal=data["seal"], population=R.jsonable(data["pop"].identity),
                    step4a_checks=[c["check"] for c in data["checks"]], references=data["references"],
                    folds={str(k): dict(fit_rows=int(len(t[k]["fit"])), fit_positives=int(data["y"][k].sum()),
                                        outer_rows=int(len(t[k]["outer"]))) for k in FOLDS}),
        settings_sha256=s["sha"], base_settings_sha256=s["base_sha"], fit_graph=fit_graph(reg),
        budget=dict(reg["budget"]), base_code=dict(sorted(files.items())),
        worker=dict(PYTHONHASHSEED=os.environ.get("PYTHONHASHSEED"))))


def run(*, registry, spec, scope: str) -> None:
    """Workflow stage 8's A0-L runner: authenticate, the run (started or resumed), then the arm's iteration_outcome
    record. Every opened iteration is consumed by exactly one outcome."""
    require(scope == SCOPE, f"the A0-L runner serves {SCOPE}, not {scope}")
    reg = runs.registration(ARM)
    b = runs.bound_records(registry, ARM, reg)
    base = P.registration()
    files = P.code_check(base)
    require(os.environ.get("PYTHONHASHSEED") == "0", "set PYTHONHASHSEED=0 before launching (PR 47 environment)")
    data = P.load(base)
    s = settings(P.settings(base, data["contract"]))
    require(s["sha"] == reg["settings_sha256"], "the A0-L settings differ from the registration")
    commit3 = commit3_locks()
    body = plan(reg, base, data, s, b, files, commit3)
    with runs.opened(ARM, body, Store, seeds=P.SEEDS, code_files=RUN_CODE) as store:
        res = execute(store, data, s, registry, spec, b["chain"], commit3, base)
    o, fits, secs = res["outcome"], res["charged"]["fits"], res["charged"]["seconds"]
    common = dict(run=res["run"], estimators=res["charged"]["estimators"])
    if o in ("ceiling_S1", "computational_failure", "no_op_S3"):
        label = {"ceiling_S1": "failed (stopping.S1): a ceiling stopped the configuration; it is never scored",
                 "computational_failure": "unresolved: computational failure; never scored",
                 "no_op_S3": "no-op (stopping.S3): every fold's lock equals its Commit 3 lock; no outer scoring"}[o]
        runs.record_outcome(registry, ARM, o, fits=fits, seconds=secs, detail=dict(common, **res["detail"]),
                            disposition=label)
        return
    ev = res["evaluation"]
    arrays = {k: np.asarray(v) for k, v in res["outer_arrays"].items()}
    if o == "infeasible_S2":
        runs.record_outcome(registry, ARM, o, fits=fits, seconds=secs, arrays=arrays, detail=dict(
            common, folds_infeasible=ev["folds_infeasible"], evaluation_record=res["run"]["evaluation"],
            descriptive=ev["descriptive"],
            exposure="outer labels of the 32,033 common outer rows (released at the comparator release): the "
                     "descriptive frontier of the infeasible A0-L candidate"),
            disposition="infeasible (stopping.S2): descriptive frontier only; no claim")
        return
    runs.record_outcome(registry, ARM, "scored", fits=fits, seconds=secs, arrays=arrays, detail=dict(
        common, evaluation=ev, evaluation_record=res["run"]["evaluation"],
        exposure="outer results of the A0-L candidate on the 32,033 common outer rows (labels released at the "
                 "comparator release)"),
        disposition=ev["dispositions"]["statistical_qualification"])
