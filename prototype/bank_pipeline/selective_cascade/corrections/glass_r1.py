"""PR 48 Commit 4, Step 4A: R-1, the final two-pass feasibility refinement of GLASS (amendment 1.2.0): a diagnostic.

G-2 (registry record 21) ended ``no_op_S3``: admissible Pass 2 candidates reached the selector, but no selection met
the collective obligations. The exhaustive frontier (``pass2_frontier``, zero estimator fits, on G-2's extraction)
showed why: over every admissible rule of the depth-3 language no union of >= 75 rows reaches precision 0.33 in any
fold, and G-2's depth-2 gate could not reach the precise depth-3 rules. The loosened frontier then mapped where both
passes begin to contribute: Pass 2 at union precision 0.20 issues about 80-330 fitting rows per fold, and Pass 1 at
union NPV 0.95 routes several times its GLASS-A0 rows while the integrated NPV stays near 0.957.

R-1 is GLASS-A0 with exactly these changes (amendment 1.2.0, ``step4a_glass_r1_v1.json``), registered as a
diagnostic: the GLASS floors stay the fold lock's and the evaluation's references, but meeting them is not its aim.

1. **Pass 2 search breadth (registered separately).** The Pass 2 generator keeps EVERY structurally valid depth-2
   SUBSCRIBE rule with support >= ``min_support_pass2`` for depth-3 expansion (no depth-2 beam pruning). The depth-3
   constraints, the depth-3 beam (100), the beam score and the diversity weight are unchanged.
2. **Pass 2 thresholds.** Per-rule precision 0.20 -> 0.15 and support 25 -> 15; union precision 0.33 -> 0.20 and
   union support 75 -> 50; at least 1 rule (was 2). The recall bounds (0.01-0.35), coverage cap, novelty (0.25) and
   at most 8 rules are unchanged.
3. **Pass 1 threshold.** Union NPV 0.957 -> 0.95. The per-rule precision, leakage and support gates, the union
   support and leakage obligations and the OOF remainder procedure are unchanged.

The filter (GLASS-A0's Commit 2 locks), feature construction, the fold lock and its floors, the evaluation and the
comparators are unchanged. R-1 is not a correction iteration: it is recorded in its own write-once refinement ledger
(``refinement``), anchored to registry record 21, and cannot qualify (no exact comparator). Stopping: S0 (a zero-fit
screen: no fold of the Commit 2 Pass 2 population admits a selection under R-1's Pass 2 obligations), S1 (ceilings),
S3 (every fold equal to Commit 2), S2 (an infeasible fold: descriptive outer evaluation of every candidate),
otherwise a descriptive evaluation of the locked candidate (every candidate reported).

    python -m selective_cascade.corrections.glass_r1 --files      the files the refinement implementation seals"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from feature_research import research_records as records
from glass_pipeline.glass_router.pipeline.glass_router_pipeline import _OWN_RF
from glass_pipeline.glass_router.rule_generator.beam_search import BeamSearch
from glass_pipeline.glass_router.rule_generator.rule_constraints import RuleConstraints
from .. import a0 as R
from .. import contract as K
from .. import glass_a0 as A
from . import glass_g1 as G1
from . import glass_g2 as G2
from . import pass2_frontier as F
from . import runs

ARM = "glass"
REFINEMENT_ID = "R-1"
REGISTRATION_FILE = "research_logs/pr48/step4a_glass_r1_v1.json"
AMENDMENT_FILE = "research_logs/pr48/decision_contract_amendment_v1_2.json"
ID, VERSION = "pr48-step4a-glass-r1", "1.0.0"
FOLDS = tuple(range(5))
COMMIT2_RUN, COMMIT2_EVALUATION = G1.COMMIT2_RUN, G1.COMMIT2_EVALUATION
LOCKS, OUTER, EVALUATION = "r1_locks", "r1_outer", "r1_evaluation"
SEEDS = dict(random_state=42, bootstrap=4506)
NOTEBOOK = "selective_cascade.corrections.glass_r1 (PR 48 Commit 4, Step 4A, refinement R-1, amendment 1.2.0)"
#: R-1's thresholds: (registered GLASS-A0 value, R-1 value)
THRESHOLDS = dict(min_precision_subscribe=(0.2, 0.15), min_support_pass2=(25, 15), min_union_precision_pass2=(0.33, 0.2),
                  min_union_support_pass2=(75, 50), min_pass2_rules=(2, 1), min_union_npv_pass1=(0.957, 0.95))
#: the changes, as R-1's node contracts record them
SEARCH = ("Pass 2 generator: every structurally valid depth-2 SUBSCRIBE rule with support >= min_support_pass2 is kept "
          "for depth-3 expansion (no depth-2 beam pruning); depth-3 constraints, beam width, score and diversity "
          "unchanged")
#: the GLASS floors stay the lock's and the evaluation's references; R-1 measures, it does not aim to meet them
ROLE = "diagnostic: both passes' participation and the precision-coverage trade-off; floors are evaluation references"
CHANGE = dict(search=SEARCH, thresholds={k: dict(registered=a, r1=b) for k, (a, b) in THRESHOLDS.items()},
              role=ROLE)
R1_FILES = ("selective_cascade/corrections/glass_r1.py", "selective_cascade/corrections/test_glass_r1.py",
            "selective_cascade/corrections/refinement.py", "selective_cascade/corrections/test_refinement.py",
            "selective_cascade/corrections/pass2_frontier.py", "selective_cascade/corrections/test_pass2_frontier.py",
            "selective_cascade/corrections/r1_report.py", "selective_cascade/corrections/stage2_dev.py",
            "selective_cascade/corrections/test_stage2_dev.py", "selective_cascade/corrections/r1_pin.py",
            REGISTRATION_FILE, AMENDMENT_FILE)
#: the files the refinement_implementation record seals (R-1 reuses G-1's gate recorder and evaluation and G-2's
#: population helpers, both sealed already and unchanged)
IMPLEMENTATION_FILES = runs.SHARED_FILES + ("selective_cascade/corrections/glass_g1.py",
                                            "selective_cascade/corrections/glass_g2.py") + R1_FILES
#: every file an R-1 run's results depend on, whose LF digests the run records (``reopen`` re-checks them)
RUN_CODE = tuple(dict.fromkeys(G2.RUN_CODE + IMPLEMENTATION_FILES + (
    "glass_pipeline/glass_router/ilp_rule_selector/ilp_rule_selector.py",
    "glass_pipeline/glass_router/ilp_rule_selector/ilp_builder.py",
    "glass_pipeline/glass_router/ilp_rule_selector/quality_gate_filter.py",
    "glass_pipeline/glass_router/rule_generator/feature_validator.py")))


def require(ok, message: str) -> None:
    K.require(ok, f"R-1: {message}")


# =========================================================================== 1. the Pass 2 changes
class R1Constraints(RuleConstraints):
    """``RuleConstraints`` for R-1's Pass 2 generator: a depth-2 SUBSCRIBE rule must pass PR 47's depth-2 checks
    (structure, rule feature) and have support >= ``min_support_pass2`` (a necessary condition for any admissible
    child) to be kept for expansion. No precision or recall condition applies at depth 2, so a parent below the
    precision floor can still yield an admissible child. Depth 3 and Pass 1 keep PR 47's checks."""

    def check_depth2_constraints(self, segment, depth, predicted_class, metrics, validator):
        ok, why = super().check_depth2_constraints(segment, depth, predicted_class, metrics, validator)
        if ok and predicted_class == 1 and depth == 2 and metrics["support"] < self.min_support_pass2:
            return False, "insufficient_support"
        return ok, why


class R1BeamSearch(BeamSearch):
    """``BeamSearch`` for R-1's Pass 2 generator: the depth-2 SUBSCRIBE beam is not pruned (every rule the constraints
    accept is kept, in score order); every other beam (depth 3, and Pass 1 if this generator expands it) keeps PR 47's
    width-``beam_width`` pruning."""

    def prune_beam(self, rules):
        if rules and all(r.predicted_class == 1 and len(r.segment) == 2 for r in rules):
            return sorted(rules, key=lambda r: r._beam_score, reverse=True)
        return super().prune_beam(rules)


def calibrate(generator):
    """Give a Pass 2 generator R-1's constraints and beam: every threshold and setting copied unchanged."""
    c, b = generator.constraints, generator.beam_search
    require(type(c) is RuleConstraints and type(b) is BeamSearch,
            "the Pass 2 generator's constraints or beam are not PR 47's")
    g = R1Constraints.__new__(R1Constraints)
    g.__dict__.update(vars(c))
    nb = R1BeamSearch.__new__(R1BeamSearch)
    nb.__dict__.update(vars(b))
    generator.constraints, generator.beam_search = g, nb
    return generator


class R1ArbiterPipeline(A.ArbiterPipeline):
    """GLASS-A0's arbiter whose Pass 2 generator (``_new_generator(recall_scale=...)``, built by PR 47's
    ``_fit_oof_remainder``) carries R-1's constraints and beam; every other generator is GLASS-A0's."""

    def _new_generator(self, recall_scale=None, rf_model=_OWN_RF):
        if recall_scale is None:
            return super()._new_generator(rf_model=rf_model)
        return calibrate(super()._new_generator(recall_scale=recall_scale, rf_model=rf_model))


def r1_config(cfg):
    """GLASS-A0's arbiter configuration with R-1's thresholds; every other field unchanged."""
    for k, (registered, _) in THRESHOLDS.items():
        require(abs(float(getattr(cfg, k)) - registered) < 1e-12, f"{k} is {getattr(cfg, k)}, not GLASS-A0's {registered}")
    return dataclasses.replace(cfg, **{k: v for k, (_, v) in THRESHOLDS.items()})


def settings_digest(s: Mapping[str, Any]) -> str:
    """R-1's settings digest, computed as ``a0.settings`` computes GLASS-A0's."""
    return R.digest(dict(config=dataclasses.asdict(s["cfg"]), rf_params=s["rf"], ranker=s["ranker"]))


def fit_arbiter(X_rem: pd.DataFrame, y_rem, provider, glass_config, rf_params: Mapping[str, Any],
                ranker: str = "fold_rf", *, verbose: bool = False) -> R1ArbiterPipeline:
    """``glass_a0.fit_arbiter`` with R-1's pipeline (``glass_g2.fit_arbiter``'s construction, R-1's class)."""
    import contextlib
    from glass_pipeline.glass_router.pipeline.crossfit import _nested_ranker
    from glass_pipeline.glass_router.rf.feature_ranker import make_rf_feature_ranker_factory
    from glass_pipeline.glass_router.rule_generator.rule_logger import RuleLogger
    rs = glass_config.random_state
    y = pd.Series(np.asarray(y_rem).astype(int), index=X_rem.index)
    quiet = contextlib.nullcontext() if verbose else G2._quiet()
    with quiet:
        ordering = make_rf_feature_ranker_factory(rf_params, rs)(X_rem, y) if ranker == "fold_rf" else None
        kwargs = ({"feature_ranker_factory": make_rf_feature_ranker_factory(rf_params, rs)}
                  if _nested_ranker(glass_config, ranker) else {})
        glass = R1ArbiterPipeline(glass_config, rf_model=ordering, rule_logger=RuleLogger(enabled=False),
                                  segment_builder=A.A0SegmentBuilder(), **kwargs)
        glass.fit(X_rem, y, inner_features=provider)
    return glass


def _fit(prep, cfg, rf, ranker, outer_index):
    """``a0._fit`` with R-1's arbiter: one fit and its PR 47 evidence; a raised fit leaves stop evidence."""
    from corrected_cascade import execution as EX
    from stage2_crossfit import evidence as E
    y = pd.Series(prep["y_rem"], index=prep["X_rem"].index)
    try:
        with EX.worker_environment():
            glass = fit_arbiter(prep["X_rem"], prep["y_rem"], prep["provider"], cfg, rf, ranker)
        ev = E.glass_fold_evidence(glass, prep["X_rem"], y, fold=prep["fold"], heldout_index=outer_index,
                                   inner_features=prep["provider"])
        return glass, R.jsonable(ev), None
    except Exception as exc:                                    # recorded; the fold is then incomplete
        return None, R.jsonable(E.stop_evidence(E.ARM_GLASS, prep["fold"], exc)), f"{type(exc).__name__}: {exc}"


# =========================================================================== 2. instrumentation (reporting only)
class GenerationRecorder(G2.GenerationRecorder):
    """G-2's generation recorder for R-1's Pass 2 generator: every SUBSCRIBE depth it expands (parents, considered,
    accepted and rejected by reason, distinct and kept rules, precision and support). Reporting only."""

    def _record(self, bs, args, kwargs, out) -> None:
        try:
            call = dict(zip(self.NAMES, args))
            call.update(kwargs)
            if call.get("predicted_class") != 1 or not isinstance(call.get("constraints"), R1Constraints):
                return
            rules, stats = out
            distinct = bs.deduplicate_rules(list(rules))
            prec = [float(r.precision) for r in distinct]
            depth = int(call["depth"])
            self.depths.append(dict(
                fold=self.fold, depth=depth, parents=len(call["current_rules"]),
                considered=int(stats.get("total_considered", 0)), accepted=int(stats.get("accepted", 0)),
                rejected={k[len("rejected_"):]: int(v) for k, v in sorted(stats.items()) if k.startswith("rejected_")},
                distinct=len(distinct),
                beam=len(distinct) if depth == 2 else min(int(bs.beam_width), len(distinct)),
                precision=G2._summary(prec), support=G2._summary(int(r.support) for r in distinct),
                meets_union_precision=int(sum(p >= self.union_precision for p in prec)),
                meets_union_obligations_alone=int(sum(float(r.precision) >= self.union_precision
                                                      and int(r.support) >= self.union_support for r in distinct))))
        except Exception as exc:                            # reporting must never alter or stop the fit
            self.consistent = False
            self.problems.append(f"generation: recording failed ({type(exc).__name__}: {exc})")


# =========================================================================== 3. S0: the zero-fit feasibility check
def zero_fit_check(data: Mapping[str, Any], s: Mapping[str, Any], commit2: Mapping[str, Any]) -> Dict[str, Any]:
    """S0 (zero fits): per fold, GLASS-A0's inputs rebuilt (equal to the Commit 2 lock record's) and, on the Commit 2
    Pass 2 population, the exhaustive admissible Pass 2 rules (``pass2_frontier``) and the optimum under R-1's Pass 2
    obligations. A screen: R-1's own Pass 2 population is the remainder of its loosened Pass 1, so S0 stops R-1 only
    when not even the Commit 2 population admits a selection in any fold."""
    folds, feasible, lang = {}, 0, None
    for k in FOLDS:
        prep = R.prepare(data, s["floors"], k)
        c2 = commit2["folds"][str(k)]
        require(R.digest(R.prep_summary(prep)) == R.digest(c2["prepare"]),
                f"fold {k}: GLASS-A0's fold inputs are not reproduced from the Commit 2 lock record")
        if prep["X_rem"] is None:
            folds[str(k)] = dict(remainder_rows=0, feasible=None)
            continue
        pop = G2.commit2_population(commit2, k)
        where, scale = G2.fold_population(prep, pop, k)
        X = prep["X_rem"]
        lang = lang or F.Language(list(X.columns))
        y = np.asarray(prep["y_rem"]).astype(bool)
        p = F.Population(X.to_numpy()[where].astype(bool), y[where], int(y.sum()), lang)
        best = p.solve(**F.R1)
        feasible += best["status"] in ("optimal", "feasible")
        folds[str(k)] = dict(pass2_population=dict(rows=p.n, subscribers=p.P, receipt=pop["receipt"]),
                             recall_scale=scale, summary=p.summary(), r1_optimum=best)
    return dict(feasible_in_any_fold=bool(feasible), feasible_folds=int(feasible), folds=folds, estimator_fits=0,
                commit2=dict(run_id=COMMIT2_RUN, a0_locks=commit2["content_sha256"]),
                rule="R-1 S0 (screen): GLASS-A0's fold inputs and Commit 2 Pass 2 populations are reproduced; with no "
                     "selection meeting R-1's Pass 2 obligations over the exhaustive admissible set in any fold, R-1 "
                     "is a zero-fit no-op")


# =========================================================================== 4. registration and bound records
def registration() -> Dict[str, Any]:
    """The R-1 registration at its pinned canonical digest, bound to amendments 1.1.0 and 1.2.0, the decision
    contract and GLASS-A0's registration."""
    from ..amendment_pin import SHA256 as AMENDMENT
    from .r1_pin import AMENDMENT_LF, SHA256
    from .. import registry as G
    reg = json.loads((K.BANK / REGISTRATION_FILE).read_text(encoding="utf-8"))
    got = records.content_digest({"registration": reg})
    require(got == SHA256, f"{ID}: registration digest {got} is not the pinned {SHA256}")
    require((reg.get("id"), reg.get("version")) == (ID, VERSION), f"{ID}: unexpected identity")
    g = reg["governing"]
    require(g["amendment_1_1_0"]["canonical_sha256"] == AMENDMENT and g["decision_contract"] == K.SHA256,
            f"{ID}: bound to another amendment 1.1.0 or decision contract")
    require(g["amendment_1_2_0"]["path"] == AMENDMENT_FILE and g["amendment_1_2_0"]["sha256_lf"] == AMENDMENT_LF
            and G.file_sha256_lf(K.BANK / AMENDMENT_FILE) == AMENDMENT_LF,
            f"{ID}: amendment 1.2.0 is not the pinned file")
    require(reg["refinement"]["id"] == REFINEMENT_ID and reg["base_registration"] == R.registration_pin(),
            f"{ID}: not R-1, or not a GLASS-A0 variant")
    require({k: (v["registered"], v["r1"]) for k, v in reg["thresholds"]["changed"].items()} == THRESHOLDS,
            f"{ID}: the registered thresholds are not R-1's")
    return reg


def registration_pin() -> Dict[str, str]:
    from .r1_pin import SHA256
    return dict(id=ID, version=VERSION, canonical_sha256=SHA256)


def bound_records(registry, ledger) -> Dict[str, Any]:
    """The records R-1 binds, after the registry chain, every sealed input and the refinement ledger verify: the
    completed correction cycle (GLASS iteration 2's outcome, OPAQUE's S4 closure), the comparator release, and the
    ledger's amendment and implementation records naming this runner. No refinement outcome may exist yet."""
    chain = registry.verify(inputs=True)
    led = ledger.verify(inputs=True)
    out2, s4o, rel = (chain.find("iteration_outcome", f"{ARM}.iteration2"), chain.find("second_iteration", "opaque"),
                      chain.find("comparator_release"))
    require(out2 is not None and s4o is not None and rel is not None,
            "the correction cycle is not complete (GLASS iteration 2's outcome, OPAQUE's S4 record) or no release")
    kinds = [r["kind"] for r in led]
    require(kinds[:2] == ["amendment", "refinement_implementation"] and len(kinds) == 2,
            f"the refinement ledger must hold exactly its amendment and implementation records, not {kinds}")
    am, impl = led
    require(am["anchor"]["content_sha256"] == chain.head()["content_sha256"],
            "the amendment record is not anchored to the registry's current head")
    pin = lambda r: dict(seq=r["seq"], content_sha256=r["content_sha256"])
    return dict(chain=chain, ledger=led, release=rel,
                binding=dict(methodology=chain.find("methodology")["content_sha256"],
                             glass_iteration2_outcome=pin(out2), opaque_second_iteration=pin(s4o),
                             comparator_release=pin(rel), amendment=pin(am),
                             refinement_implementation=dict(pin(impl), runner=impl["body"]["runner"])))


# =========================================================================== 5. the run: store, fits, locks
class Store(G2.Store):
    """The Commit 2 store (write-once nodes, durable progress) started as a Commit 4 run (R-1's notebook label)."""

    def start(self, *, seeds: Mapping[str, int], plan: Mapping[str, Any], code_files=()):
        self._run = records.start_run(commit=runs.COMMIT, seeds=dict(seeds), root=self.root, run_id=self.run_id,
                                      notebook=NOTEBOOK, code_files=tuple(code_files))
        return records.write_run_record(self._run, runs.PLAN, dict(plan))


def base_contract(plan_sha: str, k: int, prep, settings_sha: str) -> Dict[str, Any]:
    return dict(kind="r1_base_fit", registration=registration_pin(), plan=plan_sha, fold=k,
                prepare=R.digest(R.prep_summary(prep)), settings=settings_sha, pass2=CHANGE)


def repeat_contract(k: int, base: Mapping[str, Any], keys: List[str]) -> Dict[str, Any]:
    return dict(kind="r1_m3_repeat", registration=registration_pin(), fold=k, base=base["content_sha256"],
                keys=list(keys))


def fit_folds(store: Store, data, ledger, s) -> None:
    """``glass_g2.fit_folds`` with R-1's arbiter, contracts and recorders; a completed or failed node is never run
    again, an interrupted one gets one retry. Raises ``a0.CeilingStop`` at a ceiling."""
    from corrected_cascade import execution as EX
    from stage2_crossfit import evidence as E
    plan_sha = store.plan()["content_sha256"]
    cfg = s["cfg"]
    for k in FOLDS:
        t0 = perf_counter()
        prep = R.prepare(data, s["floors"], k)
        already = perf_counter() - t0
        if prep["X_rem"] is None:
            continue
        name, contract = R.base_node(k), base_contract(plan_sha, k, prep, s["sha"])
        status, _ = store.status(name, R.node_digest(contract))
        if status in ("completed", "failed"):
            continue
        R._admit(store, ledger, name, status)

        def work(meter, prep=prep, k=k):
            with G1.GateRecorder(k) as gates, GenerationRecorder(k, cfg.min_union_precision_pass2,
                                                                 cfg.min_union_support_pass2) as gen:
                glass, ev, error = _fit(prep, cfg, s["rf"], s["ranker"], data["tables"][k]["outer"].index)
            g_summary, g_arrays = gates.report()
            rec = dict(fold=k, prepare=R.prep_summary(prep), evidence=ev, meter=R.meter_record(meter),
                       gate_rejections=g_summary, generation=gen.report())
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
        prep = R.prepare(data, s["floors"], k)
        already = perf_counter() - t0
        require(R.digest(R.prep_summary(prep)) == R.digest(base["record"]["prepare"]),
                f"fold {k}: the rebuilt inputs differ from the base fit's")
        R._admit(store, ledger, name, status)

        def work(meter, prep=prep, k=k, keys=keys):
            glass, ev, error = _fit(prep, cfg, s["rf"], s["ranker"], data["tables"][k]["outer"].index)
            m3 = E.m3_record(keys, ev.get("selection_reports") if glass is not None else None, error=error)
            return "complete", {}, {}, dict(fold=k, keys=keys, m3=R.jsonable(m3), meter=R.meter_record(meter))
        R.attempt(store, ledger, name, contract, already, work)
        R._after(ledger)


def fold_lock(prep, store: Store, plan_sha: str, s, k: int) -> Dict[str, Any]:
    """Fold k's lock from its verified receipts and outputs (no fit), by GLASS-A0's lock rule (``glass_g2.fold_lock``
    with R-1's contracts)."""
    from stage2_crossfit.evidence import M3_KEY, unproven_selections
    if prep["X_rem"] is None:
        return dict(A.lock_fold(prep), nodes={})
    name, contract = R.base_node(k), base_contract(plan_sha, k, prep, s["sha"])
    d = R.node_digest(contract)
    status, detail = store.status(name, d)
    if status != "completed":
        why = f"base fit {status}" + (f": {detail.get('cause')}: {detail.get('error')}" if status == "failed" else "")
        failed = (detail.get("record") or {}) if status == "failed" else {}
        return dict(fold=k, status="unresolved", candidate=None, reason=why, nodes={name: dict(status=status)},
                    gate_rejections=failed.get("gate_rejections"), generation=failed.get("generation"))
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
    return dict(out, nodes=nodes, cbc=cbc, gate_rejections=base.get("gate_rejections"),
                generation=base.get("generation"), pass2_population=(ev.get("remainder") or {}).get("rows"),
                pass2_selection=(ev.get("selection_reports") or {}).get("pass2"))


def lock_record(store: Store, data, s, ledger, stop: Optional[str]) -> Dict[str, Any]:
    """The ``r1_locks`` body: every fold's lock, the ledger and its ceilings. Any ceiling overrun or stop makes the
    configuration unresolved, whatever the folds achieved."""
    plan_sha = store.plan()["content_sha256"]
    t = ledger.totals()
    over = ledger.exceeded(t)
    folds = {}
    for k in FOLDS:
        prep = R.prepare(data, s["floors"], k)
        folds[k] = dict(fold_lock(prep, store, plan_sha, s, k), prepare=R.prep_summary(prep))
    status = R.pooled_status(folds)
    if over or stop:
        status = "unresolved"
    return dict(registration=registration_pin(), refinement=REFINEMENT_ID, plan=plan_sha, status=status,
                ceiling=dict(stop=stop, exceeded=over, budget=dict(store.plan()["budget"])),
                ledger=t, folds={str(k): R.jsonable(folds[k]) for k in FOLDS})


# =========================================================================== 6. outer actions, evaluation, outcome
def outer_node(store: Store, data, s, locks_rec):
    """The ``r1_outer`` node (zero fits): GLASS-A0's outer actions under R-1's locks (R-1 shares GLASS-A0's fold
    inputs), sealed in the run before any outer label is read; a completed node is verified and reused."""
    from .. import comparators as C
    from .. import curves as CV
    locks = {k: locks_rec["folds"][str(k)] for k in FOLDS}
    contract = dict(kind="r1_outer", registration=registration_pin(), locks=locks_rec["content_sha256"],
                    curves=dict(run_id=C.SEAL_RUN, content_sha256=C.SEAL_CONTENT))
    d = R.node_digest(contract)
    status, detail = store.status(OUTER, d)
    if status != "completed":
        common = CV.bind(C.SEAL_RUN, root=K.ROOT, content_sha256=C.SEAL_CONTENT, only=("rows",))
        arrays, summary = R.outer_actions(data, locks, locks_rec["status"], s["floors"],
                                          np.asarray(common["arrays"]["rows"]), {k: locks[k]["prepare"] for k in FOLDS})
        n = store.begin(OUTER, R.jsonable(contract), d, worker=f"pid{os.getpid()}")
        store.complete(OUTER, n, d, objects={}, arrays=arrays,
                       record=dict(registration=registration_pin(), status=locks_rec["status"], folds=summary))
        status, detail = store.status(OUTER, d)
    return detail, store.load_arrays(OUTER, d)


def execute(store: Store, data, s, registry, spec, chain, commit2) -> Dict[str, Any]:
    """Every remaining phase of the run, reusing verified work (``glass_g2.execute`` with R-1's records): fits, locks,
    then (S1, S3 and S2 permitting) the sealed outer actions and the evaluation."""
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
    if all(G2.same_lock(lr["folds"][str(k)], commit2["folds"][str(k)]) for k in FOLDS):
        return dict(out, outcome="no_op_S3", detail=dict(locks_equal_existing=True, commit2=commit2["content_sha256"],
                                                         via="every fold's lock equals its Commit 2 lock"))
    outer_rec, outer_arrays = outer_node(store, data, s, lr)
    ev = store.read(EVALUATION)
    if ev is None:
        store.write(EVALUATION, R.jsonable(G1.evaluate_candidate(registry, spec, chain, data, lr, outer_rec,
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
    from .r1_pin import AMENDMENT_LF
    t = data["tables"]
    return R.jsonable(dict(
        registration=registration_pin(), refinement=REFINEMENT_ID, base_registration=R.registration_pin(),
        decision_contract=K.SHA256, amendment_1_1_0=AMENDMENT, amendment_1_2_0=dict(path=AMENDMENT_FILE,
                                                                                    sha256_lf=AMENDMENT_LF),
        prototype="GLASS-R1 (a GLASS-A0 variant)", bindings=dict(b["binding"]),
        commit2=dict(run_id=COMMIT2_RUN, a0_locks=commit2["content_sha256"], a0_evaluation=COMMIT2_EVALUATION),
        s0=dict(digest=R.digest(s0), feasible={k: (f.get("r1_optimum") or {}).get("status")
                                               for k, f in s0["folds"].items()}),
        inputs=dict(seal=data["seal"], population=R.jsonable(data["pop"].identity),
                    step4a_checks=[c["check"] for c in data["checks"]], references=data["references"],
                    folds={str(k): dict(fit_rows=int(len(t[k]["fit"])), fit_positives=int(data["y"][k].sum()),
                                        outer_rows=int(len(t[k]["outer"]))) for k in FOLDS}),
        arbiter=dict(settings_sha256=s["sha"], thresholds=dict(reg["thresholds"]), pass2=dict(reg["pass2"]),
                     role=reg["role"]), filter=dict(reg["filter"]),
        fit_graph=R.fit_graph(reg), budget=dict(reg["budget"]), base_code=dict(sorted(files.items())),
        worker=dict(PYTHONHASHSEED=os.environ.get("PYTHONHASHSEED"))))


#: R-1's outcomes (amendment 1.2.0 stopping), their rules and what each needs in its detail
OUTCOMES = {
    "no_op_S0": dict(rule="amendment_1_2_0.stopping.S0", scored=False, needs=("s0",)),
    "ceiling_S1": dict(rule="stopping.S1", scored=False, needs=("ceiling",)),
    "computational_failure": dict(rule="budgets.stop", scored=False, needs=("error", "retried")),
    "no_op_S3": dict(rule="stopping.S3", scored=False, needs=("locks_equal_existing",)),
    "infeasible_S2": dict(rule="stopping.S2", scored="descriptive", needs=("folds_infeasible", "exposure")),
    "scored": dict(rule="amendment_1_2_0.dispositions", scored="descriptive", needs=("evaluation", "exposure")),
}


def outcome_body(outcome: str, *, fits: int, seconds: float, detail: Mapping[str, Any],
                 disposition: str) -> Dict[str, Any]:
    """The ``refinement_outcome`` body (``step4a.outcome_body``'s checks, for R-1: never a correction iteration, never
    qualifying)."""
    require(outcome in OUTCOMES, f"unknown outcome {outcome!r}")
    spec = OUTCOMES[outcome]
    missing = [k for k in spec["needs"] if k not in detail]
    require(not missing, f"{outcome} needs {missing}")
    require(int(fits) >= 0 and float(seconds) >= 0 and isinstance(disposition, str) and disposition.strip(),
            "charged work and a disposition are required")
    return dict(arm=ARM, refinement=REFINEMENT_ID, registration=registration_pin(), outcome=outcome, rule=spec["rule"],
                scored=spec["scored"], disposition=disposition, qualified=False, consumes_iteration=False,
                charged=dict(fits=int(fits), seconds=round(float(seconds), 1)), detail=runs.jsonable(dict(detail)),
                exposure=dict(what=detail.get("exposure")) if detail.get("exposure") else None)


def run(*, ledger, registry, spec) -> Dict[str, Any]:
    """The R-1 runner (``refinement run``): authenticate, S0, then the run (started or resumed) and the
    ``refinement_outcome`` record in the refinement ledger. Returns that record."""
    from . import refinement as RF
    reg = registration()
    b = bound_records(registry, ledger)
    base = R.registration()
    files = R.code_check(base)
    require(os.environ.get("PYTHONHASHSEED") == "0", "set PYTHONHASHSEED=0 before launching (PR 47 environment)")
    data = R.load(base)
    s0_settings = R.settings(base, data["contract"])
    s = dict(s0_settings, cfg=r1_config(s0_settings["cfg"]))
    s["sha"] = settings_digest(s)
    require(s["sha"] == reg["arbiter"]["settings_sha256"], "the arbiter settings differ from the R-1 registration")
    commit2 = G1.commit2_locks()
    s0 = zero_fit_check(data, s, commit2)
    record = lambda o, fits, secs, detail, disposition, arrays=None: ledger.register(
        "refinement_outcome", outcome_body(o, fits=fits, seconds=secs, detail=detail, disposition=disposition),
        arrays=arrays)
    if not s0["feasible_in_any_fold"]:
        return record("no_op_S0", 0, 0.0, dict(s0=s0, locks_equal_existing=True, commit2=commit2["content_sha256"]),
                      "no-op (amendment 1.2.0 S0, proved at zero fits): no fold's exhaustive admissible Pass 2 set "
                      "holds a selection meeting R-1's obligations; no fit ran")
    body = plan(reg, base, data, s, s0, b, files, commit2)
    with RF.opened(body, Store, seeds=SEEDS, code_files=RUN_CODE) as store:
        res = execute(store, data, s, registry, spec, b["chain"], commit2)
    o, fits, secs = res["outcome"], res["charged"]["fits"], res["charged"]["seconds"]
    common = dict(run=res["run"], s0=dict(feasible_folds=s0["feasible_folds"],
                                          feasible={k: (f.get("r1_optimum") or {}).get("status")
                                                    for k, f in s0["folds"].items()}))
    if o in ("ceiling_S1", "computational_failure", "no_op_S3"):
        label = {"ceiling_S1": "failed (stopping.S1): a ceiling stopped the configuration; it is never scored",
                 "computational_failure": "unresolved: computational failure; never scored",
                 "no_op_S3": "no-op (stopping.S3): every fold's lock equals its Commit 2 lock; no outer scoring"}[o]
        return record(o, fits, secs, dict(common, **res["detail"]), label)
    ev = res["evaluation"]
    arrays = {k: np.asarray(v) for k, v in res["outer_arrays"].items()}
    if o == "infeasible_S2":
        return record(o, fits, secs, dict(
            common, folds_infeasible=ev["folds_infeasible"], evaluation_record=res["run"]["evaluation"],
            descriptive=ev["descriptive"],
            exposure="outer labels of the 32,033 common outer rows (released at the comparator release): the "
                     "descriptive frontier of the infeasible R-1 candidate"),
            "infeasible (stopping.S2): descriptive frontier only; no claim (amendment 1.2.0: not qualifying)", arrays)
    return record("scored", fits, secs, dict(
        common, evaluation=ev, evaluation_record=res["run"]["evaluation"],
        exposure="outer results of the R-1 candidate on the 32,033 common outer rows (labels released at the "
                 "comparator release)"),
        "descriptive (amendment 1.2.0): locked in every fold; no exact comparator, so not qualifying; "
        + str(ev["dispositions"]["statistical_qualification"]), arrays)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m selective_cascade.corrections.glass_r1")
    ap.add_argument("--files", action="store_true", help="print the files the refinement implementation seals")
    a = ap.parse_args(argv)
    if a.files:
        print("\n".join(IMPLEMENTATION_FILES))
    return 0


if __name__ == "__main__":
    sys.exit(main())
