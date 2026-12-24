"""PR 48 Commit 4, Step 4A, GLASS iteration 2: G-2 (registry hypothesis record ``glass.iteration2``).

**The limitation G-2 addresses** (Run B, record 15). In every G-1 fold all 100 Pass 2 candidates that reached the
selector failed both the per-rule precision gate and the recall cap, so Pass 2 issued nothing; GLASS-A0's Pass 2
(Commit 2) failed at the same stage. The candidates were the beam's 100 rules capturing the most subscribers: PR 47's
Pass 2 beam score ``recall**3 * precision * coverage`` equals TP**4 / (P**3 N), so it ranks rules by captured
subscribers alone, and a depth-2 Pass 2 rule meets no quality constraint before the width-100 beam prunes (only depth 3
checks support, precision and recall, with the selector's thresholds).

**The change** (amendment family "Pass 2 gate calibration and instrumentation"). GLASS-A0, unchanged in its filter
(the Commit 2 locks, not G-1's extended grid), Pass 1, OOF remainder, selector, union obligations, CBC settings,
nested structure, fold lock and floors, with one change to its Pass 2 generator: a depth-2 Pass 2 rule must meet the
generator's own per-rule Pass 2 constraints (support >= 25, coverage <= 0.99, precision in [0.20, 1.00], recall in the
rescaled [0.01, 0.35]) before it enters the beam, as a depth-3 rule already must. No threshold value changes. Pass 1
generators (the full-population fit and the five inner fits) are returned unchanged, so Pass 1, the OOF remainder and
every Pass 1 rule id are GLASS-A0's.

Order (the G-2 registration ``stopping``):

1. **S0, zero fits.** Every fold's GLASS-A0 inputs are rebuilt and must equal the Commit 2 lock record; on the Commit
   2 Pass 2 population (read from the base-fit receipt the lock record binds) the generator's own depth-2 expansion is
   run with G-2's constraints. If no fold holds an admissible depth-2 Pass 2 rule, G-2's Pass 2 has no candidate in any
   fold, so every fold's arbiter is GLASS-A0's: the iteration is a zero-fit no-op (``no_op_S3``).
2. **The run** (``iteration2.opened``): reserved, published with its plan, fitted under GLASS-A0's ledger and ceilings
   (at most 5 base fits and 5 M3 repeats; 10 fits and 16,200 s). Every base fit records the selector's per-rule gate
   outcomes (G-1's recorder) and every Pass 2 generation depth (``GenerationRecorder``). Reporting only.
3. **Locks** from the verified receipts, by GLASS-A0's lock rule: a ceiling stop is S1; an unresolved fold is a
   computational failure; every fold equal to its Commit 2 lock (status, candidate, cuts, edges, rules; an infeasible
   fold included) is S3 (no outer scoring); otherwise any infeasible fold is S2 (a descriptive frontier only).
4. **Outer actions** (zero fits, label-free; GLASS-A0's ``outer_actions``, whose fold inputs G-2 shares) are sealed in
   the run before any label is read, then the registered evaluation (G-1's ``evaluate_candidate``, arm-generic).

Zero-fit extraction (``extract``) packages the fitting-side evidence of both iterations for inspection (the
development notebook's replay mode) outside the repository.

    python -m selective_cascade.corrections.glass_g2 extract --out DIR      zero fits; fitting rows only
    python -m selective_cascade.corrections.glass_g2 --files               the files the implementation seals"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from feature_research import research_records as records
from glass_pipeline.glass_router.pipeline.glass_router_pipeline import _OWN_RF
from glass_pipeline.glass_router.rule_generator.rule_constraints import RuleConstraints
from .. import a0 as R
from .. import contract as K
from .. import glass_a0 as A
from . import glass_g1 as G1
from . import runs

ARM = "glass"
ITERATION = 2
SCOPE = f"{ARM}.iteration{ITERATION}"
HYPOTHESIS_ID = "G-2"
MECHANISM = "Pass 2 gate calibration and instrumentation"
REGISTRATION_FILE = "research_logs/pr48/step4a_glass_g2_v1.json"
ID, VERSION = "pr48-step4a-glass-g2", "1.0.0"
DRAFT = "research_logs/pr48/step4a_iteration2_hypotheses.json"
FOLDS = tuple(range(5))
COMMIT2_RUN, COMMIT2_EVALUATION = G1.COMMIT2_RUN, G1.COMMIT2_EVALUATION
LOCKS, OUTER, EVALUATION = "g2_locks", "g2_outer", "g2_evaluation"
SEEDS = dict(random_state=42, bootstrap=4506)
NOTEBOOK = "selective_cascade.corrections.glass_g2 (PR 48 Commit 4, Step 4A, iteration 2)"
#: the rule G-2 changes, as its node contracts record it
CHANGE = ("Pass 2 generator: a depth-2 SUBSCRIBE rule must meet RuleConstraints.check_depth3_constraints (support, "
          "coverage cap, precision range, rescaled recall range) before beam pruning; thresholds unchanged")
G2_FILES = ("selective_cascade/corrections/glass_g2.py", "selective_cascade/corrections/test_glass_g2.py",
            "selective_cascade/corrections/iteration2.py", "selective_cascade/corrections/test_iteration2.py",
            "selective_cascade/corrections/g2_pin.py", REGISTRATION_FILE, DRAFT)
#: the files the correction_implementation record seals (G-2 reuses G-1's gate recorder and evaluation)
IMPLEMENTATION_FILES = runs.SHARED_FILES + ("selective_cascade/corrections/glass_g1.py",) + G2_FILES
GENERATOR_FILES = tuple(f"glass_pipeline/glass_router/rule_generator/{n}.py" for n in
                        ("rule_generator", "rule_constraints", "beam_search", "rule_scorer", "rule_metrics"))
#: every file a G-2 run's results depend on, whose LF digests the run records (and ``reopen`` re-checks)
RUN_CODE = tuple(dict.fromkeys(R.CODE + R.REUSED + IMPLEMENTATION_FILES + GENERATOR_FILES + (
    "selective_cascade/evaluation.py", "selective_cascade/comparators.py", "selective_cascade/traces.py",
    "selective_cascade/step4a.py", "selective_cascade/registry.py", "selective_cascade/amendment.py",
    "selective_cascade/amendment_pin.py", "research_logs/pr48/decision_contract_amendment_v1_1.json")))


def require(ok, message: str) -> None:
    K.require(ok, f"G-2: {message}")


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


# =========================================================================== 1. the Pass 2 change
class G2Constraints(RuleConstraints):
    """``RuleConstraints`` with G-2's one change: a Pass 2 (SUBSCRIBE) rule at depth 2 must meet the generator's own
    per-rule Pass 2 quality constraints (``check_depth3_constraints``: structure, rule feature, support, coverage cap,
    precision range, recall range), as a depth-3 rule already must, before it can enter the beam. Pass 1 rules and
    depth 3 keep PR 47's checks."""

    def check_depth2_constraints(self, segment, depth, predicted_class, metrics, validator):
        if predicted_class == 1 and depth == 2:
            return self.check_depth3_constraints(segment, depth, predicted_class, metrics, validator)
        return super().check_depth2_constraints(segment, depth, predicted_class, metrics, validator)


def calibrate(generator):
    """Give a Pass 2 generator G-2's constraints: every threshold copied unchanged, only the depth-2 Pass 2 rule
    differs."""
    c = generator.constraints
    require(type(c) is RuleConstraints, "the Pass 2 generator's constraints are not PR 47's RuleConstraints")
    g = G2Constraints.__new__(G2Constraints)
    g.__dict__.update(vars(c))
    generator.constraints = g
    return generator


class G2ArbiterPipeline(A.ArbiterPipeline):
    """GLASS-A0's arbiter whose Pass 2 generator carries G-2's constraints. PR 47's ``_fit_oof_remainder`` builds the
    Pass 2 generator as ``_new_generator(recall_scale=...)``; the full-population and inner Pass 1 generators are built
    without ``recall_scale`` and are returned exactly as GLASS-A0 builds them."""

    def _new_generator(self, recall_scale=None, rf_model=_OWN_RF):
        if recall_scale is None:
            return super()._new_generator(rf_model=rf_model)
        return calibrate(super()._new_generator(recall_scale=recall_scale, rf_model=rf_model))


def fit_arbiter(X_rem: pd.DataFrame, y_rem, provider, glass_config, rf_params: Mapping[str, Any],
                ranker: str = "fold_rf", *, verbose: bool = False) -> G2ArbiterPipeline:
    """``glass_a0.fit_arbiter`` with G-2's pipeline: the same ranker, nested inner rankers, logger, segment builder
    and fit (tests compare the two constructions)."""
    from glass_pipeline.glass_router.pipeline.crossfit import _nested_ranker
    from glass_pipeline.glass_router.rf.feature_ranker import make_rf_feature_ranker_factory
    from glass_pipeline.glass_router.rule_generator.rule_logger import RuleLogger
    rs = glass_config.random_state
    y = pd.Series(np.asarray(y_rem).astype(int), index=X_rem.index)
    quiet = contextlib.nullcontext() if verbose else _quiet()
    with quiet:
        ordering = make_rf_feature_ranker_factory(rf_params, rs)(X_rem, y) if ranker == "fold_rf" else None
        kwargs = ({"feature_ranker_factory": make_rf_feature_ranker_factory(rf_params, rs)}
                  if _nested_ranker(glass_config, ranker) else {})
        glass = G2ArbiterPipeline(glass_config, rf_model=ordering, rule_logger=RuleLogger(enabled=False),
                                  segment_builder=A.A0SegmentBuilder(), **kwargs)
        glass.fit(X_rem, y, inner_features=provider)
    return glass


def _fit(prep, cfg, rf, ranker, outer_index):
    """``a0._fit`` with G-2's arbiter: one fit and its PR 47 evidence; a raised fit leaves stop evidence."""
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
def _summary(values) -> Optional[Dict[str, float]]:
    v = np.asarray(list(values), float)
    if not len(v):
        return None
    q = np.quantile(v, [0, .25, .5, .75, 1])
    return dict(n=int(len(v)), min=float(q[0]), q1=float(q[1]), median=float(q[2]), q3=float(q[3]), max=float(q[4]))


def _definition(rule) -> str:
    return " & ".join(f"{f}={v}" for f, v in sorted((str(f), str(v)) for f, v in rule.segment))


class GenerationRecorder:
    """reporting.gate_rejections at the generation stage of one G-2 arbiter fit: for every depth G-2's Pass 2
    generator expands, the parents, the rules considered, accepted and rejected by reason (the generator's own counts),
    the distinct accepted rules and how many the beam keeps, and their precision and support, with the number meeting
    the union precision floor and, alone, the union obligations. ``BeamSearch.expand_depth`` is wrapped for the fit's
    duration (no PR 47 module is modified); only calls with G-2's constraints and the SUBSCRIBE class are recorded;
    every result is returned unchanged; a recording problem is reported (``consistent`` False), never raised."""

    NAMES = ("current_rules", "available_features", "depth", "predicted_class", "validator", "metrics_computer",
             "constraints", "scorer", "logger", "rule_id_counter")

    def __init__(self, fold: int, union_precision: float, union_support: int):
        self.fold, self.union_precision, self.union_support = int(fold), float(union_precision), int(union_support)
        self.depths: List[Dict[str, Any]] = []
        self.consistent, self.problems = True, []

    def __enter__(self):
        from glass_pipeline.glass_router.rule_generator.beam_search import BeamSearch as B
        self.B, self.orig = B, B.__dict__["expand_depth"]
        rec, orig = self, self.orig

        def expand_depth(bs, *args, **kwargs):
            out = orig(bs, *args, **kwargs)
            rec._record(bs, args, kwargs, out)
            return out
        B.expand_depth = expand_depth
        return self

    def __exit__(self, *exc):
        self.B.expand_depth = self.orig
        return False

    def _record(self, bs, args, kwargs, out) -> None:
        try:
            call = dict(zip(self.NAMES, args))
            call.update(kwargs)
            if call.get("predicted_class") != 1 or not isinstance(call.get("constraints"), G2Constraints):
                return
            rules, stats = out
            distinct = bs.deduplicate_rules(list(rules))
            prec = [float(r.precision) for r in distinct]
            self.depths.append(dict(
                fold=self.fold, depth=int(call["depth"]), parents=len(call["current_rules"]),
                considered=int(stats.get("total_considered", 0)), accepted=int(stats.get("accepted", 0)),
                rejected={k[len("rejected_"):]: int(v) for k, v in sorted(stats.items()) if k.startswith("rejected_")},
                distinct=len(distinct), beam=min(int(bs.beam_width), len(distinct)),
                precision=_summary(prec), support=_summary(int(r.support) for r in distinct),
                meets_union_precision=int(sum(p >= self.union_precision for p in prec)),
                meets_union_obligations_alone=int(sum(float(r.precision) >= self.union_precision
                                                      and int(r.support) >= self.union_support for r in distinct))))
        except Exception as exc:                            # reporting must never alter or stop the fit
            self.consistent = False
            self.problems.append(f"generation: recording failed ({type(exc).__name__}: {exc})")

    def report(self) -> Dict[str, Any]:
        return dict(depths=list(self.depths), consistent=self.consistent, problems=self.problems[:20],
                    role="reporting only: generation and selection are unchanged")


# =========================================================================== 3. S0: the zero-fit admissibility check
class _EqualOrder:
    """A stand-in feature ranker for zero-fit enumeration: equal importances, so the generator keeps the frame's
    column order. Which depth-2 rules the generator accepts does not depend on the order (every seed is expanded by
    every feature); only ties in the beam ranking would."""

    def __init__(self, n: int):
        self.feature_importances_ = np.full(int(n), 1.0 / max(int(n), 1))


def admissible_depth2(X: pd.DataFrame, y, glass_config, recall_scale: float) -> Dict[str, Any]:
    """Every depth-2 Pass 2 rule G-2's Pass 2 generator accepts on ``(X, y)``, before beam pruning (zero fits): the
    generator's own seeds, expansion, constraints and deduplication on the Pass 2 population, with the recall bounds
    rescaled by ``recall_scale`` (Pass 2 population subscribers / arbiter population subscribers), as in the fit."""
    from glass_pipeline.glass_router.rule_generator.rule_logger import RuleLogger
    from glass_pipeline.glass_router.rule_generator.rule_metrics import RuleMetrics
    y = pd.Series(np.asarray(y).astype(int), index=X.index)
    require(0 < float(recall_scale) <= 1, "recall_scale is the Pass 2 population's share of the arbiter's subscribers")
    with _quiet():
        pipe = G2ArbiterPipeline(glass_config, rf_model=_EqualOrder(X.shape[1]), rule_logger=RuleLogger(enabled=False),
                                 segment_builder=A.A0SegmentBuilder())
        gen = pipe._new_generator(recall_scale=float(recall_scale))
        features = gen._get_feature_order(X, y)
        metrics = RuleMetrics(X, y)
        gen.constraints.set_total_subscribers(int(y.sum()))
        gen.scorer.reset_tracking()
        counter = {"current": 0}
        seeds = gen._generate_seeds(metrics, counter)
        rules, stats = gen.beam_search.expand_depth(
            current_rules=seeds[1], available_features=features, depth=2, predicted_class=1,
            validator=gen.validator, metrics_computer=metrics, constraints=gen.constraints, scorer=gen.scorer,
            logger=gen.logger, rule_id_counter=counter)
        rules = gen.beam_search.deduplicate_rules(rules)
    c = gen.constraints
    floor, support = float(glass_config.min_union_precision_pass2), int(glass_config.min_union_support_pass2)
    table = sorted((dict(definition=_definition(r), support=int(r.support),
                         subscribers=int(round(float(r.precision) * int(r.support))), precision=float(r.precision),
                         recall_population=float(r.recall), recall_global=float(r.recall) * float(recall_scale))
                    for r in rules), key=lambda d: (-d["subscribers"], d["definition"]))
    return dict(rows=int(len(y)), subscribers=int(y.sum()), seeds=len(seeds[1]),
                considered=int(stats.get("total_considered", 0)), accepted=int(stats.get("accepted", 0)),
                rejected={k[len("rejected_"):]: int(v) for k, v in sorted(stats.items()) if k.startswith("rejected_")},
                admissible=len(table), meets_union_precision=sum(r["precision"] >= floor for r in table),
                meets_union_obligations_alone=sum(r["precision"] >= floor and r["support"] >= support for r in table),
                precision=_summary(r["precision"] for r in table), support=_summary(r["support"] for r in table),
                constraints=dict(min_support=int(c.min_support_pass2), max_coverage=float(c.max_coverage_subscribe),
                                 precision=[float(c.min_precision_subscribe), float(c.max_precision_subscribe)],
                                 recall_population=[float(c.min_recall_subscribe), float(c.max_recall_subscribe)],
                                 union_precision=floor, union_support=support),
                rules=table, estimator_fits=0)


def commit2_population(commit2: Mapping[str, Any], k: int) -> Dict[str, Any]:
    """Fold k's Commit 2 Pass 2 population: the OOF Pass 1 remainder of GLASS-A0's base fit, read from the base-fit
    receipt that the authenticated Commit 2 lock record binds (zero fits)."""
    node = R.base_node(k)
    want = commit2["folds"][str(k)]["nodes"][node]["content_sha256"]
    rec = records.read_run_record(COMMIT2_RUN, f"node_{node}", root=K.ROOT)
    require(rec["content_sha256"] == want, f"fold {k}: the Commit 2 base-fit receipt is not the one its lock binds")
    ev = rec["record"]["evidence"]
    rem = ev["remainder"]
    return dict(index=np.asarray(rem["index"], np.int64), rows=int(rem["rows"]), positives=int(rem["positives"]),
                receipt=want, selection=ev["selection_reports"]["pass2"], counts=ev.get("counts"))


def fold_population(prep: Mapping[str, Any], pop: Mapping[str, Any], k: int):
    """The Pass 2 population's rows of fold k's arbiter frame, checked against the receipt's counts."""
    X, y = prep["X_rem"], np.asarray(prep["y_rem"]).astype(int)
    where = X.index.get_indexer(pop["index"])
    require((where >= 0).all() and len(np.unique(where)) == len(where) == pop["rows"],
            f"fold {k}: the Commit 2 Pass 2 population is not a set of the arbiter's rows")
    require(int(y[where].sum()) == pop["positives"], f"fold {k}: the Pass 2 population's subscribers differ")
    return where, pop["positives"] / int(y.sum())


def zero_fit_check(data: Mapping[str, Any], s: Mapping[str, Any], commit2: Mapping[str, Any]) -> Dict[str, Any]:
    """S0 (zero fits): per fold, GLASS-A0's inputs rebuilt (they must equal the Commit 2 lock record's) and G-2's
    depth-2 Pass 2 expansion on the Commit 2 Pass 2 population. The iteration is a zero-fit no-op when no fold holds an
    admissible depth-2 Pass 2 rule: G-2's Pass 2 then has no candidate in any fold."""
    folds, admissible = {}, 0
    for k in FOLDS:
        prep = R.prepare(data, s["floors"], k)
        c2 = commit2["folds"][str(k)]
        require(R.digest(R.prep_summary(prep)) == R.digest(c2["prepare"]),
                f"fold {k}: GLASS-A0's fold inputs are not reproduced from the Commit 2 lock record")
        if prep["X_rem"] is None:
            folds[str(k)] = dict(remainder_rows=0, admissible=None)
            continue
        pop = commit2_population(commit2, k)
        where, scale = fold_population(prep, pop, k)
        found = admissible_depth2(prep["X_rem"].iloc[where], np.asarray(prep["y_rem"])[where], s["cfg"], scale)
        found["rules"] = found["rules"][:25]                 # the 25 rules with most subscribers (the count is whole)
        admissible += found["admissible"]
        folds[str(k)] = dict(arbiter_population=dict(rows=int(len(prep["X_rem"])),
                                                     subscribers=int(np.asarray(prep["y_rem"]).sum())),
                             pass2_population=dict(rows=pop["rows"], subscribers=pop["positives"],
                                                   rate=pop["positives"] / pop["rows"], receipt=pop["receipt"]),
                             recall_scale=scale, commit2_pass2=pop["selection"], admissible=found)
    return dict(admissible_in_any_fold=bool(admissible), admissible_total=int(admissible), folds=folds,
                estimator_fits=0, commit2=dict(run_id=COMMIT2_RUN, a0_locks=commit2["content_sha256"]),
                rule="G-2 S0: GLASS-A0's fold inputs and Commit 2 Pass 2 populations are reproduced; with no admissible "
                     "depth-2 Pass 2 rule in any fold, G-2 cannot change any fold's arbiter and no fit runs")


# =========================================================================== 4. registration and bound records
def registration() -> Dict[str, Any]:
    """The G-2 registration at its pinned canonical digest, bound to amendment 1.1.0, the decision contract, the
    iteration-2 hypothesis draft and GLASS-A0's registration."""
    from ..amendment_pin import SHA256 as AMENDMENT
    from .g2_pin import SHA256
    reg = json.loads((K.BANK / REGISTRATION_FILE).read_text(encoding="utf-8"))
    got = records.content_digest({"registration": reg})
    require(got == SHA256, f"{ID}: registration digest {got} is not the pinned {SHA256}")
    require((reg.get("id"), reg.get("version")) == (ID, VERSION), f"{ID}: unexpected identity")
    g = reg["governing"]
    require(g["amendment"]["canonical_sha256"] == AMENDMENT and g["decision_contract"] == K.SHA256,
            f"{ID}: bound to another amendment or decision contract")
    h = reg["hypothesis"]
    require((h["id"], h["scope"], h["mechanism"], h["draft"]["path"]) == (HYPOTHESIS_ID, SCOPE, MECHANISM, DRAFT),
            f"{ID}: bound to another hypothesis")
    require(reg["base_registration"] == R.registration_pin(), f"{ID}: not a GLASS-A0 variant")
    return reg


def registration_pin() -> Dict[str, str]:
    from .g2_pin import SHA256
    return dict(id=ID, version=VERSION, canonical_sha256=SHA256)


def bound_records(registry, reg: Mapping[str, Any]) -> Dict[str, Any]:
    """The records the G-2 run binds, after the chain and every sealed input verify: the iteration-2 hypothesis sealed
    from the registered draft, the S4 record that opens the iteration after it, the correction implementation naming
    that hypothesis after both, and the comparator release. No iteration-2 outcome may exist yet."""
    chain = registry.verify(inputs=True)
    hyp, s4 = chain.find("hypothesis", SCOPE), chain.find("second_iteration", ARM)
    impl, rel = chain.find("correction_implementation", SCOPE), chain.find("comparator_release")
    require(hyp is not None and s4 is not None and impl is not None and rel is not None,
            f"{SCOPE}: the hypothesis, the S4 record, the correction implementation and the comparator release must be "
            "registered first")
    require(hyp["body"]["id"] == HYPOTHESIS_ID and hyp["inputs"].get(DRAFT) == reg["hypothesis"]["draft"]["sha256_lf"],
            f"{SCOPE}: the sealed hypothesis is not the registered draft")
    require(str(s4["body"]["decision"]).startswith("opened") and s4["seq"] > hyp["seq"],
            f"{ARM}: stopping.S4 has not recorded the second iteration as opened after its hypothesis")
    require(impl["body"]["hypothesis"]["content_sha256"] == hyp["content_sha256"] and impl["seq"] > s4["seq"],
            f"{SCOPE}: the correction implementation names another hypothesis or precedes the S4 record")
    require(chain.find("iteration_outcome", SCOPE) is None, f"{SCOPE}: an outcome is already recorded")
    pin = lambda r: dict(seq=r["seq"], content_sha256=r["content_sha256"])
    return dict(chain=chain, hypothesis=hyp, implementation=impl, release=rel,
                binding=dict(methodology=chain.find("methodology")["content_sha256"], hypothesis=pin(hyp),
                             second_iteration=pin(s4), correction_implementation=dict(pin(impl),
                                                                                       runner=impl["body"]["runner"]),
                             comparator_release=pin(rel)))


# =========================================================================== 5. the run: store, fits, locks
class Store(R.Store):
    """The Commit 2 store (write-once nodes, durable progress) started as a Commit 4 run."""

    def start(self, *, seeds: Mapping[str, int], plan: Mapping[str, Any], code_files=()):
        self._run = records.start_run(commit=runs.COMMIT, seeds=dict(seeds), root=self.root, run_id=self.run_id,
                                      notebook=NOTEBOOK, code_files=tuple(code_files))
        return records.write_run_record(self._run, runs.PLAN, dict(plan))


def base_contract(plan_sha: str, k: int, prep, settings_sha: str) -> Dict[str, Any]:
    return dict(kind="g2_base_fit", registration=registration_pin(), plan=plan_sha, fold=k,
                prepare=R.digest(R.prep_summary(prep)), settings=settings_sha, pass2=CHANGE)


def repeat_contract(k: int, base: Mapping[str, Any], keys: List[str]) -> Dict[str, Any]:
    return dict(kind="g2_m3_repeat", registration=registration_pin(), fold=k, base=base["content_sha256"],
                keys=list(keys))


def fit_folds(store: Store, data, ledger, s) -> None:
    """``a0.fit_folds`` with G-2's arbiter and contracts and both recorders around every base fit; a completed or
    failed node is never run again, an interrupted one gets one retry. Raises ``a0.CeilingStop`` at a ceiling."""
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
    """Fold k's lock from its verified receipts and outputs (no fit), by GLASS-A0's lock rule, with the base fit's
    gate-rejection and generation records."""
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
    """The ``g2_locks`` body: every fold's lock, the ledger and its ceilings. Any ceiling overrun or stop makes the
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
    return dict(registration=registration_pin(), iteration=ITERATION, plan=plan_sha, status=status,
                ceiling=dict(stop=stop, exceeded=over, budget=dict(store.plan()["budget"])),
                ledger=t, folds={str(k): R.jsonable(folds[k]) for k in FOLDS})


def same_lock(g2: Mapping[str, Any], c2: Mapping[str, Any]) -> bool:
    """S3: a G-2 fold lock equals its Commit 2 lock when both have the same status (locked or infeasible) and the
    same candidate, filter cuts, score-predicate edges and rules: the same decision function on the outer rows, which
    Commit 2 already scored."""
    if g2.get("status") not in ("locked", "infeasible") or g2.get("status") != c2.get("status"):
        return False

    def key(f):
        return dict(status=f["status"], candidate=f["candidate"],
                    cuts=[f["filter"]["cut_positive"], f["filter"]["cut_negative"]], edges=f["edges"], rules=f["rules"])
    return R.digest(key(g2)) == R.digest(key(c2))


# =========================================================================== 6. outer actions, evaluation, outcome
def outer_node(store: Store, data, s, locks_rec):
    """The ``g2_outer`` node (zero fits): GLASS-A0's outer actions under G-2's locks (G-2 shares GLASS-A0's fold
    inputs), renamed into place before its receipt; a completed node is verified and reused."""
    from .. import comparators as C
    from .. import curves as CV
    locks = {k: locks_rec["folds"][str(k)] for k in FOLDS}
    contract = dict(kind="g2_outer", registration=registration_pin(), locks=locks_rec["content_sha256"],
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
    """Every remaining phase of the run, reusing verified work: fits, locks, then (S1, S3 and S2 permitting) the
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
    if all(same_lock(lr["folds"][str(k)], commit2["folds"][str(k)]) for k in FOLDS):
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
    t = data["tables"]
    return R.jsonable(dict(
        registration=registration_pin(), iteration=ITERATION, base_registration=R.registration_pin(),
        decision_contract=K.SHA256, amendment=AMENDMENT, prototype="GLASS-G2 (a GLASS-A0 variant)",
        bindings=dict(b["binding"]),
        commit2=dict(run_id=COMMIT2_RUN, a0_locks=commit2["content_sha256"], a0_evaluation=COMMIT2_EVALUATION),
        s0=dict(digest=R.digest(s0), admissible={k: (f.get("admissible") or {}).get("admissible")
                                                 for k, f in s0["folds"].items()}),
        inputs=dict(seal=data["seal"], population=R.jsonable(data["pop"].identity),
                    step4a_checks=[c["check"] for c in data["checks"]], references=data["references"],
                    folds={str(k): dict(fit_rows=int(len(t[k]["fit"])), fit_positives=int(data["y"][k].sum()),
                                        outer_rows=int(len(t[k]["outer"]))) for k in FOLDS}),
        arbiter=dict(settings_sha256=s["sha"], pass2=dict(reg["pass2"])), filter=dict(reg["filter"]),
        fit_graph=R.fit_graph(reg), budget=dict(reg["budget"]), base_code=dict(sorted(files.items())),
        worker=dict(PYTHONHASHSEED=os.environ.get("PYTHONHASHSEED"))))


def record_outcome(registry, outcome: str, *, fits: int, seconds: float, detail: Mapping[str, Any],
                   disposition: Optional[str] = None,
                   arrays: Optional[Mapping[str, np.ndarray]] = None) -> Dict[str, Any]:
    """The iteration-2 ``iteration_outcome`` record (write-once; ``step4a.outcome_body`` checks its facts)."""
    from .. import step4a as W
    body = W.outcome_body(ARM, ITERATION, outcome, fits=fits, seconds=seconds, detail=runs.jsonable(dict(detail)),
                          disposition=disposition)
    return registry.register("iteration_outcome", SCOPE, runs.jsonable(body), arrays=arrays)


def run(*, registry, spec, scope: str) -> None:
    """The G-2 runner (``iteration2 run``): authenticate, S0, then the run (started or resumed) and the
    ``iteration_outcome:glass.iteration2`` record. The iteration is consumed by exactly one outcome."""
    from . import iteration2 as I
    require(scope == SCOPE, f"the G-2 runner serves {SCOPE}, not {scope}")
    reg = registration()
    b = bound_records(registry, reg)
    base = R.registration()
    files = R.code_check(base)
    require(os.environ.get("PYTHONHASHSEED") == "0", "set PYTHONHASHSEED=0 before launching (PR 47 environment)")
    data = R.load(base)
    s = R.settings(base, data["contract"])
    require(s["sha"] == reg["arbiter"]["settings_sha256"], "the arbiter settings differ from the G-2 registration")
    commit2 = G1.commit2_locks()
    s0 = zero_fit_check(data, s, commit2)
    if not s0["admissible_in_any_fold"]:
        record_outcome(registry, "no_op_S3", fits=0, seconds=0.0, detail=dict(
            locks_equal_existing=True, commit2=commit2["content_sha256"], s0=s0,
            via="zero-fit proof (G-2 S0): no fold's Pass 2 population holds a depth-2 rule meeting the per-rule Pass 2 "
                "constraints, so G-2's Pass 2 generator has no candidate and every fold's arbiter is GLASS-A0's "
                "Commit 2 arbiter"),
            disposition="no-op (stopping.S3, proved at zero fits by G-2 S0): no admissible Pass 2 candidate exists; "
                        "no fit ran; the iteration is consumed")
        return
    body = plan(reg, base, data, s, s0, b, files, commit2)
    with I.opened(ARM, body, Store, seeds=SEEDS, code_files=RUN_CODE) as store:
        res = execute(store, data, s, registry, spec, b["chain"], commit2)
    o, fits, secs = res["outcome"], res["charged"]["fits"], res["charged"]["seconds"]
    common = dict(run=res["run"], s0=dict(admissible_total=s0["admissible_total"],
                                          admissible={k: (f.get("admissible") or {}).get("admissible")
                                                      for k, f in s0["folds"].items()}))
    if o in ("ceiling_S1", "computational_failure", "no_op_S3"):
        label = {"ceiling_S1": "failed (stopping.S1): a ceiling stopped the configuration; it is never scored",
                 "computational_failure": "unresolved: computational failure; never scored",
                 "no_op_S3": "no-op (stopping.S3): every fold's lock equals its Commit 2 lock; no outer scoring"}[o]
        record_outcome(registry, o, fits=fits, seconds=secs, detail=dict(common, **res["detail"]), disposition=label)
        return
    ev = res["evaluation"]
    arrays = {k: np.asarray(v) for k, v in res["outer_arrays"].items()}
    if o == "infeasible_S2":
        record_outcome(registry, o, fits=fits, seconds=secs, arrays=arrays, detail=dict(
            common, folds_infeasible=ev["folds_infeasible"], evaluation_record=res["run"]["evaluation"],
            descriptive=ev["descriptive"],
            exposure="outer labels of the 32,033 common outer rows (released at the comparator release): the "
                     "descriptive frontier of the infeasible G-2 candidate"),
            disposition="infeasible (stopping.S2): descriptive frontier only; no claim")
        return
    record_outcome(registry, "scored", fits=fits, seconds=secs, arrays=arrays, detail=dict(
        common, evaluation=ev, evaluation_record=res["run"]["evaluation"],
        exposure="outer results of the G-2 candidate on the 32,033 common outer rows (labels released at the "
                 "comparator release)"),
        disposition=ev["dispositions"]["statistical_qualification"])


# =========================================================================== 7. zero-fit extraction (inspection)
G1_RUN = "c4_20261223_003417"                           # the G-1 run (registry record 15)


def g1_gate_arrays(registry) -> Dict[str, Any]:
    """G-1's per-candidate gate arrays (every base fit's ``gates.*`` streams), authenticated down the chain: record 15
    names the run and its lock record, the lock record each fold's base-fit receipt, the receipt its archive. Local
    only (Git-ignored node stores); a missing archive is reported, not reconstructed."""
    chain = registry.verify(inputs=True)
    rec = chain.find("iteration_outcome", runs.SCOPES[ARM])
    require(rec is not None and rec["body"]["detail"]["run"]["run_id"] == G1_RUN, "record 15 does not name the G-1 run")
    store = G1.Store(runs.root(), G1_RUN)
    locks = store.read(G1.LOCKS)
    require(locks is not None and locks["content_sha256"] == rec["body"]["detail"]["run"]["locks"],
            "the G-1 lock record is not the one record 15 binds")
    out, missing = {}, []
    for k in FOLDS:
        name = R.base_node(k)
        receipt = store.receipt(name)
        require(receipt is not None and receipt["content_sha256"] == locks["folds"][str(k)]["nodes"][name]["content_sha256"],
                f"fold {k}: the G-1 base-fit receipt is not the one its lock binds")
        try:
            arrays = store.load_arrays(name, receipt["contract_sha256"])
        except Exception as exc:
            missing.append(f"fold {k}: {type(exc).__name__}: {exc}")
            continue
        out[k] = dict(arrays={n: v for n, v in arrays.items() if n.startswith("gates.")},
                      population=np.asarray(receipt["record"]["evidence"]["remainder"]["index"], np.int64),
                      receipt=receipt["content_sha256"])
    return dict(folds=out, missing=missing, run_id=G1_RUN, locks=locks["content_sha256"])


def _literals(defn: str) -> int:
    return 0 if not defn else len(defn.split(" & "))


def g1_candidate_summary(a: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    """What G-1's Pass 2 candidates were: their count per call, literal counts, metric ranges and the joint
    rejection pattern."""
    if "gates.pass2.definition" not in a:
        return dict(candidates=0)
    d = a["gates.pass2.definition"].astype(str)
    lit = np.array([_literals(x) for x in d])
    both = (a["gates.pass2.gate.precision_low"] == 0) & (a["gates.pass2.gate.recall_high"] == 0)
    base = {}
    for x in d:
        for lit_ in x.split(" & "):
            f = lit_.split("=")[0]
            base[f] = base.get(f, 0) + 1
    return dict(candidates=int(len(d)), eligible=int(a["gates.pass2.eligible"].sum()),
                rejected_both_precision_and_recall=int(both.sum()),
                literals={str(n): int((lit == n).sum()) for n in sorted(set(lit.tolist()))},
                precision=_summary(a["gates.pass2.metric.precision"]),
                recall_global=_summary(a["gates.pass2.metric.recall"]),
                coverage_global=_summary(a["gates.pass2.metric.coverage"]), support=_summary(a["gates.pass2.support"]),
                predicates_used=dict(sorted(base.items(), key=lambda t: -t[1])[:15]))


def homogeneity(X: pd.DataFrame, y, ebm_p, lr_p) -> Dict[str, Any]:
    """How much single predicates separate subscribers in a population: the rate, every predicate level's support and
    lift, and the calibrated EBM and LR probability ranges."""
    y = np.asarray(y).astype(int)
    rate = float(y.mean())
    levels = []
    for c in X.columns:
        for v in (1, 0):
            m = X[c].to_numpy() == v
            if m.sum() >= 25:
                levels.append(dict(predicate=f"{c}={v}", rows=int(m.sum()), rate=float(y[m].mean()),
                                   lift=float(y[m].mean() / rate) if rate else None))
    levels.sort(key=lambda d: -(d["lift"] or 0))
    return dict(rows=int(len(y)), subscribers=int(y.sum()), rate=rate, ebm_p=_summary(ebm_p), lr_p=_summary(lr_p),
                predicate_levels_lift_ge_2=sum((d["lift"] or 0) >= 2 for d in levels),
                predicate_levels_rate_ge_020=sum(d["rate"] >= .20 for d in levels),
                predicate_levels_rate_ge_033=sum(d["rate"] >= .33 for d in levels), top_levels=levels[:15])


def extract(out: Path, registry=None) -> Dict[str, Any]:
    """Zero-fit extraction of the fitting-side evidence for the G-2 decision and the development notebook: per fold
    the GLASS-A0 arbiter frame (37 binary predicates) with its fitting labels, row ids, score columns and the Commit 2
    and G-1 Pass 2 populations; G-2's admissible depth-2 Pass 2 rules (S0); population homogeneity; and G-1's
    per-candidate gate arrays. Written outside the repository with SHA256SUMS; no fit, no outer row or label."""
    from .. import registry as G
    out = Path(out)
    require(not str(out.resolve()).startswith(str(K.BANK.resolve())), "the extraction is written outside the repository")
    reg_ = registry or G.Registry()
    base = R.registration()
    R.code_check(base)
    data = R.load(base)
    s = R.settings(base, data["contract"])
    commit2 = G1.commit2_locks()
    g1 = g1_gate_arrays(reg_)
    stamp = records.new_run_id(4).split("_", 1)[1]
    dest = out / f"pr48_g2_extract_{stamp}"
    dest.mkdir(parents=True, exist_ok=False)
    summary = dict(kind="pr48_g2_extract", estimator_fits=0, outer_rows_read=0, rows="fitting rows only",
                   commit2=dict(run_id=COMMIT2_RUN, a0_locks=commit2["content_sha256"]),
                   g1=dict(run_id=g1["run_id"], locks=g1["locks"], missing=g1["missing"]), folds={})
    for k in FOLDS:
        prep = R.prepare(data, s["floors"], k)
        require(R.digest(R.prep_summary(prep)) == R.digest(commit2["folds"][str(k)]["prepare"]),
                f"fold {k}: GLASS-A0's fold inputs are not reproduced from the Commit 2 lock record")
        X, y = prep["X_rem"], np.asarray(prep["y_rem"]).astype(int)
        fit = prep["fit"].loc[X.index]
        pop = commit2_population(commit2, k)
        where, scale = fold_population(prep, pop, k)
        p2 = np.zeros(len(X), bool)
        p2[where] = True
        g = g1["folds"].get(k)
        found = admissible_depth2(X.iloc[where], y[where], s["cfg"], scale)
        arrays = dict(rows=np.asarray(X.index, np.int64), X=X.to_numpy().astype(np.int8), y=y.astype(np.int8),
                      columns=np.array(list(X.columns), dtype=str), pass2_commit2=p2.astype(np.int8),
                      ebm_p=fit[A.EBM_P].to_numpy(float), lr_p=fit[A.LR_P].to_numpy(float),
                      fitting_rows=np.int64(len(prep["y"])), fitting_subscribers=np.int64(prep["y"].sum()),
                      filter_honest=np.asarray(prep["filter"]["honest"], np.int8))
        if g is not None:
            arrays["pass2_g1_rows"] = g["population"]
        np.savez(dest / f"fold{k}.npz", **arrays)
        if g is not None:
            np.savez(dest / f"g1_gates_fold{k}.npz", **g["arrays"])
        summary["folds"][str(k)] = dict(
            arbiter_population=dict(rows=int(len(X)), subscribers=int(y.sum())),
            pass2_population=dict(rows=pop["rows"], subscribers=pop["positives"], rate=pop["positives"] / pop["rows"]),
            filter_cuts=dict(positive=prep["filter"]["cut_positive"], negative=prep["filter"]["cut_negative"]),
            homogeneity=homogeneity(X.iloc[where], y[where], fit[A.EBM_P].to_numpy(float)[where],
                                    fit[A.LR_P].to_numpy(float)[where]),
            g2_admissible_depth2={kk: v for kk, v in found.items() if kk != "rules"}, g2_rules=found["rules"][:40],
            g1_pass2=None if g is None else g1_candidate_summary(g["arrays"]),
            commit2_pass2=pop["selection"])
    (dest / "extract.json").write_text(json.dumps(R.jsonable(summary), indent=1) + "\n", encoding="utf-8")
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(dest.iterdir()) if p.is_file()]
    (dest / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="ascii")
    return dict(folder=str(dest), files=len(sums), estimator_fits=0,
                admissible={k: f["g2_admissible_depth2"]["admissible"] for k, f in summary["folds"].items()},
                g1_missing=g1["missing"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m selective_cascade.corrections.glass_g2",
                                 description="PR 48 Step 4A G-2 (GLASS iteration 2): zero-fit commands")
    sub = ap.add_subparsers(dest="cmd")
    e = sub.add_parser("extract", help="zero-fit extraction of the fitting-side evidence, outside the repository")
    e.add_argument("--out", type=Path, required=True)
    ap.add_argument("--files", action="store_true", help="the files G-2's correction_implementation record seals")
    a = ap.parse_args(argv)
    if a.files:
        print("\n".join(IMPLEMENTATION_FILES))
        return 0
    if a.cmd == "extract":
        require(os.environ.get("PYTHONHASHSEED") == "0", "set PYTHONHASHSEED=0 (PR 47 environment)")
        print(json.dumps(extract(a.out), indent=1, default=str))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
