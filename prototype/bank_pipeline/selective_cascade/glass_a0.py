"""PR 48 Commit 2, Step 2A: the GLASS-A0 decision procedure (LR -> EBM certainty filter -> symbolic arbiter).

Every row receives one action: 1 issue positive, 0 issue negative, -1 abstain. Issue order:

1. **EBM certainty filter.** Class-specific cuts on the authenticated PR 47 Stage 3 calibrated EBM probability.
   The positive cut is the largest whole-tie prefix {p >= t+} whose precision reaches a certainty level q+; the
   negative cut the largest whole-tie suffix {p <= t-} whose NPV reaches q-. The levels are chosen on honest
   out-of-fit decisions: each fitting block is decided by cuts fitted on the other fitting blocks only
   (leave-one-block-out inside the outer fold's fitting pool), and q+ / q- are the levels whose honest decisions
   issue the most rows while their pooled precision / NPV still meet the registered floors (ties: the lower
   level). The outer rows are decided by the cuts the selected levels give on the whole fitting pool.
2. **Symbolic arbiter** on the rows the filter leaves unresolved: the PR 47 two-pass ILP machinery
   (``GlassRouterPipeline``, the Step 2B amended PR 38 primary profile) with only its two union obligations set to
   the registered A0 floors (Pass 1 union NPV, Pass 2 union precision). Its predicates are the 29 ordered router
   bins of the outer fold's pool plus eight score-derived predicates (LR and EBM probability terciles of the
   remainder, the LR native vote and LR / EBM vote disagreement). Pass 1 issues negatives, then Pass 2 issues
   positives among the rows Pass 1 leaves, each in the rules' deployment order.
3. **Abstention** for every row neither stage issues (reason ``filter_uncertain_no_rule``).

Constraint decomposition. With honest filter decisions meeting precision and NPV floors on the fitting pool and
the arbiter's selected unions meeting the same floors on the remainder, the integrated issued classes meet them
(mediant inequality); automatic effective recall is integrated over all fitting positives. The lock evaluates the
integrated system and never relies on the decomposition alone.

A pass the ILP proves infeasible selects no rules (its rows abstain); any unresolved computation (time-limited
incumbent the M3 repeat does not reproduce, greedy fallback, solver stop, missing evidence) leaves the fold
incomplete. No fallback classification exists. Pure functions plus the arbiter fit; no file is read or written."""
from __future__ import annotations

import contextlib
import hashlib
import io
from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from glass_pipeline.glass_router.core.segment_builder import BankSegmentBuilder
from glass_pipeline.glass_router.pipeline.glass_router_pipeline import GlassRouterPipeline
from shared.stage2.binning import RF_FEATURES_BINARY
from stage2_crossfit.evidence import M3_KEY

ABSTAIN = -1
#: Filter codes: issued positive, issued negative, unresolved, unresolved because both cuts claim the row.
F_POS, F_NEG, F_OPEN, F_CONFLICT = 1, 0, -1, -2
#: Issue paths of the trace.
PATH = dict(abstain=0, filter_positive=1, filter_negative=2, pass1=3, pass2=4)
#: Abstention reasons (Commit 1 decision.reasons); ``feature_region`` is reserved for Commit 4 and never set here.
REASONS = dict(none=0, filter_uncertain_no_rule=1)
RESERVED_REASONS = ("feature_region",)
#: Score-derived predicates (names chosen so FeatureValidator maps each tercile family to one base feature).
SCORE_PREDICATES = ("lrprob_low", "lrprob_mid", "lrprob_high", "ebmprob_low", "ebmprob_mid", "ebmprob_high",
                    "lr_vote", "disagree")
PREDICATES = tuple(RF_FEATURES_BINARY) + SCORE_PREDICATES
GRID = 1000                                     # certainty levels in thousandths
CANDIDATES = ("filter", "filter+pass1", "filter+pass1+pass2")
COVERAGE_FLOOR = Fraction(1, 2)
MIN_RETAINED_PER_CLASS = 20


class A0Error(RuntimeError):
    """A registered A0 requirement does not hold; the reason is stated."""


def require(ok, message: str) -> None:
    if not ok:
        raise A0Error(message)


def _q(value) -> Fraction:
    return Fraction(str(value))


# =========================================================================== 1. the EBM certainty filter
def _prefix_counts(p: np.ndarray, y: np.ndarray, descending: bool):
    """Distinct values in issue order with cumulative issued rows and cumulative 'good' rows (positives for the
    positive side, negatives for the negative side): every entry is one whole-tie prefix."""
    values, inverse = np.unique(p, return_inverse=True)
    if descending:
        values, inverse = values[::-1], len(values) - 1 - inverse
    rows = np.bincount(inverse, minlength=len(values))
    good = np.bincount(inverse, weights=(y == 1) if descending else (y == 0), minlength=len(values))
    return values, np.cumsum(rows).astype(np.int64), np.cumsum(good).round().astype(np.int64)


def _cuts_for_levels(p, y, levels_milli: np.ndarray, side: str) -> np.ndarray:
    """For every level q (thousandths) the cut of the largest whole-tie prefix whose ratio reaches q; +inf (positive
    side) or -inf (negative side) when no prefix reaches it. Exact integer comparison: good * 1000 >= q * rows."""
    pos = side == "positive"
    values, n, good = _prefix_counts(np.asarray(p, float), np.asarray(y).astype(int), descending=pos)
    ok = good[None, :] * GRID >= levels_milli[:, None] * n[None, :]
    any_ok = ok.any(axis=1)
    last = np.where(any_ok, ok.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1), -1)
    return np.where(any_ok, values[np.maximum(last, 0)], np.inf if pos else -np.inf)


def filter_codes(p, cut_pos: float, cut_neg: float) -> np.ndarray:
    """Filter decisions on observed values: issue positive at p >= t+, negative at p <= t-, a conflict where both
    hold (never resolved by the filter), unresolved otherwise."""
    p = np.asarray(p, float)
    up, down = p >= cut_pos, p <= cut_neg
    return np.where(up & down, F_CONFLICT, np.where(up, F_POS, np.where(down, F_NEG, F_OPEN))).astype(np.int8)


def select_level(p, y, block, floor: Fraction, side: str) -> Dict[str, Any]:
    """The level-and-cut procedure of one side on one pool: every block of the pool is decided by the cuts fitted on
    the pool's other blocks at each level; the level is the one whose pooled decisions issue the most rows while
    their precision (positive side) or NPV (negative side) meets the floor exactly, ties to the lower level; the cut is
    that level's on the whole pool. No level meets the floor: the side issues nothing (cut +inf / -inf)."""
    blocks = sorted(int(b) for b in np.unique(block))
    require(len(blocks) >= 2, "the level procedure needs at least two blocks")
    levels = np.arange(ceil(floor * GRID), GRID + 1, dtype=np.int64)
    issued = np.zeros(len(levels), np.int64)
    good = np.zeros(len(levels), np.int64)
    target = (y == 1) if side == "positive" else (y == 0)
    for j in blocks:
        out = block != j
        c = _cuts_for_levels(p[out], y[out], levels, side)
        pj, tj = p[block == j], target[block == j]
        hit = (pj[None, :] >= c[:, None]) if side == "positive" else (pj[None, :] <= c[:, None])
        issued += hit.sum(axis=1)
        good += (hit & tj[None, :]).sum(axis=1)
    meets = (issued > 0) & (good * floor.denominator >= floor.numerator * issued)
    if not meets.any():
        return dict(level=None, cut=np.inf if side == "positive" else -np.inf, issued=0, good=0)
    best = int(np.lexsort((levels, -issued, ~meets))[0])     # feasible first, most issued, then the lower level
    q = int(levels[best])
    return dict(level=q, cut=float(_cuts_for_levels(p, y, np.array([q]), side)[0]), issued=int(issued[best]),
                good=int(good[best]))


def _side(p, y, block, floor: Fraction, side: str) -> Dict[str, Any]:
    """One side of the filter: the deployment level and cut (``select_level`` on the whole fitting pool, applied to the
    outer block), and for every fitting block j the level and cut of ``select_level`` on the pool without block j
    (nested), which decide block j. Block j's labels reach neither its level nor its cut."""
    deploy = select_level(p, y, block, floor, side)
    blocks = {}
    for j in sorted(int(b) for b in np.unique(block)):
        out = block != j
        s = select_level(p[out], y[out], block[out], floor, side)
        blocks[j] = dict(level=s["level"], cut=s["cut"])
    return dict(level=deploy["level"], cut=deploy["cut"], status="on" if deploy["level"] is not None else "off",
                selection=dict(issued=deploy["issued"], good=deploy["good"]), blocks=blocks)


def fit_filter(p, y, block, floors: Mapping[str, Any]) -> Dict[str, Any]:
    """The filter lock of one outer fold and its honest out-of-fit decisions on the fitting rows.

    ``p``: Stage 3 calibrated EBM probability of the fitting rows; ``block``: each row's outer block (the fold's
    fitting blocks). Each fitting block is decided by the whole level-and-cut procedure run on the other fitting
    blocks, so neither the level nor the cut that decides a block depends on its own labels; the outer block is
    decided by the procedure run on the whole pool."""
    p, y, block = np.asarray(p, float), np.asarray(y).astype(int), np.asarray(block).astype(int)
    require(p.shape == y.shape == block.shape and np.isfinite(p).all() and np.isin(y, (0, 1)).all(),
            "filter inputs")
    require(len(np.unique(block)) >= 3, "the nested honest filter needs at least three fitting blocks")
    pos = _side(p, y, block, _q(floors["precision"]), "positive")
    neg = _side(p, y, block, _q(floors["npv"]), "negative")
    honest = np.empty(len(p), np.int8)
    for j in pos["blocks"]:
        m = block == j
        honest[m] = filter_codes(p[m], pos["blocks"][j]["cut"], neg["blocks"][j]["cut"])
    up, down = honest == F_POS, honest == F_NEG
    metrics = dict(issued_positive=int(up.sum()), true_positive=int((up & (y == 1)).sum()),
                   issued_negative=int(down.sum()), true_negative=int((down & (y == 0)).sum()),
                   conflicts=int((honest == F_CONFLICT).sum()), unresolved=int((honest < 0).sum()))
    return dict(positive=pos, negative=neg, cut_positive=pos["cut"], cut_negative=neg["cut"], honest=honest,
                honest_metrics=metrics)


# =========================================================================== 2. predicates
def tercile_edges(values) -> Tuple[float, float]:
    """Label-free tercile edges on observed values (whole ties stay below or at an edge)."""
    v = np.sort(np.asarray(values, float))
    require(len(v) >= 3 and np.isfinite(v).all(), "tercile inputs")
    return float(v[ceil(len(v) / 3) - 1]), float(v[ceil(2 * len(v) / 3) - 1])


def score_predicates(lr_p, ebm_p, lr_flag, ebm_flag, edges: Optional[Mapping[str, Sequence[float]]], index
                     ) -> pd.DataFrame:
    """The eight binary score-derived predicates of rows (int8, the segment contract). ``edges`` None (the fold's
    fitting remainder was empty, so no rule exists): every predicate is 0."""
    if edges is None:
        return pd.DataFrame(0, index=index, columns=list(SCORE_PREDICATES), dtype=np.int8)
    out = {}
    for name, p in (("lrprob", lr_p), ("ebmprob", ebm_p)):
        e1, e2 = edges[name]
        p = np.asarray(p, float)
        out[f"{name}_low"], out[f"{name}_mid"], out[f"{name}_high"] = p <= e1, (p > e1) & (p <= e2), p > e2
    lv, ev = np.asarray(lr_flag).astype(bool), np.asarray(ebm_flag).astype(bool)
    out["lr_vote"], out["disagree"] = lv, lv != ev
    return pd.DataFrame({k: np.asarray(out[k]).astype(np.int8) for k in SCORE_PREDICATES}, index=index)


class A0SegmentBuilder(BankSegmentBuilder):
    """The router segment contract over the 29 router bins plus the eight score predicates."""
    SEGMENT_FEATURES = list(PREDICATES)


# =========================================================================== 3. the arbiter on the ILP machinery
class ProvenInfeasibleAsEmpty:
    """A selector whose requested pass, when the ILP or the candidate structure proves no selection exists, selects
    no rules instead of stopping the fit (A0 semantics: that class is not issued by rules). An unproven
    infeasibility still raises. Everything else is the wrapped ``ILPRuleSelector``."""

    def __init__(self, selector):
        self.__dict__["_selector"] = selector
        self.__dict__["proven_infeasible_"] = None

    def __getattr__(self, name):
        if name == "_selector":
            raise AttributeError(name)
        return getattr(self.__dict__["_selector"], name)

    def select_rules(self, *args, passes=("pass1", "pass2"), **kwargs):
        from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import SelectorInfeasibleError
        try:
            return self.__dict__["_selector"].select_rules(*args, passes=passes, **kwargs)
        except SelectorInfeasibleError as exc:
            if not exc.proven:
                raise
            self.__dict__["proven_infeasible_"] = dict(passes=list(passes), message=str(exc))
            return {"pass1_rules": [], "pass2_rules": []}


class ArbiterPipeline(GlassRouterPipeline):
    """``GlassRouterPipeline`` with ``ProvenInfeasibleAsEmpty`` selectors; generation, evaluation, the ILP, the OOF
    Pass 1 remainder and prediction are the PR 47 machinery unchanged.

    One A0 outcome is added: when the profile's own Pass 2 population check refuses the OOF Pass 1 remainder (fewer
    than ``remainder_min_size`` rows, or a single class; PR 38's ``insufficient`` outcome), Pass 2 selects no rules
    and the refusal is recorded instead of stopping the fit. The refusal is verified by recounting the remainder
    from the fit's own inner Pass 1 rules and inner bins; any other error still stops the fit."""

    def _new_selector(self):
        return ProvenInfeasibleAsEmpty(super()._new_selector())

    def _inner_pass1_fit(self, k, X_tr, y_tr, nested_ranker, provenance, seen, selectors):
        self._inner_lists_ = (provenance, seen)          # the lists PR 47's loop fills (kept for a refusal)
        return super()._inner_pass1_fit(k, X_tr, y_tr, nested_ranker, provenance, seen, selectors)

    def _fit_oof_remainder(self, X, y, inner_features=None):
        from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import SelectorInfeasibleError
        self.pass2_refusal_ = None
        try:
            try:
                return super()._fit_oof_remainder(X, y, inner_features)
            except SelectorInfeasibleError:
                raise
            except ValueError:
                refusal = self._pass2_refusal(X, y, inner_features)
                if refusal is None:
                    raise
            c, rem = self.config, refusal.pop("mask")
            self.pass2_rules, self.pass2_refusal_ = [], refusal
            self.fit_report_ = {
                "pass2_population": "oof_remainder", "pass1_oof_folds": c.pass1_oof_folds,
                "random_state": c.random_state, "inner_pass1_rule_counts": [len(r) for r in self.inner_pass1_rules_],
                "remainder_rows": refusal["rows"], "remainder_fraction": refusal["rows"] / len(rem),
                "remainder_positives": refusal["positives"], "recall_denominator": "global",
                "remainder_mask": rem, "inner_feature_ranker": self.inner_feature_ranker,
                "pass2_refusal": dict(refusal)}
            provenance, seen = self._inner_lists_
            if self.inner_feature_ranker == "fold_nested_rf":
                self.fit_report_["inner_ranker_provenance"] = provenance
                self.inner_rankers_ = seen
        finally:
            self.__dict__.pop("_inner_lists_", None)            # never kept with the fitted router

    def _pass2_refusal(self, X, y, inner_features) -> Optional[Dict[str, Any]]:
        """The profile's Pass 2 population refusal, recounted; None when the error was anything else."""
        c, plan = self.config, np.asarray(getattr(self, "inner_fold_id_", []))
        if (getattr(self, "pass2_ilp_selector_", None) is not None or plan.shape != (len(X),) or (plan < 0).any()
                or len(getattr(self, "inner_pass1_rules_", [])) != c.pass1_oof_folds):
            return None
        frames = inner_features(X, y, plan) if inner_features is not None else {}
        routed = np.zeros(len(X), dtype=bool)
        for j, rules in enumerate(self.inner_pass1_rules_):
            va = np.flatnonzero(plan == j)
            routed[va] = self._rules_mask(rules, frames.get(j, X).iloc[va])
        rem = ~routed
        n_rem, pos = int(rem.sum()), int(np.asarray(y).astype(int)[rem].sum())
        if n_rem >= c.remainder_min_size and 0 < pos < n_rem:
            return None
        reason = "below_remainder_min_size" if n_rem < c.remainder_min_size else "single_class"
        return dict(reason=reason, rows=n_rem, positives=pos, remainder_min_size=int(c.remainder_min_size),
                    mask=rem)

    def empty_passes(self) -> Dict[str, Optional[Dict[str, Any]]]:
        """Each selection slot that selected no rules by an A0 outcome, with its evidence (None: no such outcome):
        a proven infeasibility the proxy caught (``kind`` proven_infeasible, the selector's message) or the
        recounted Pass 2 population refusal (``kind`` population_refused, rows, positives, the profile minimum)."""
        def caught(selector):
            rec = getattr(selector, "proven_infeasible_", None) if selector is not None else None
            return None if not rec else dict(kind="proven_infeasible", message=rec["message"])
        p2 = getattr(self, "pass2_refusal_", None)
        out = {"pass1": caught(self.ilp_selector),
               "pass2": dict(kind="population_refused", **p2) if p2 else caught(getattr(self, "pass2_ilp_selector_",
                                                                                        None))}
        for j, sel in enumerate(getattr(self, "inner_pass1_selectors_", []) or []):
            out[f"inner_pass1[{j}]"] = caught(sel)
        return out


def arbiter_config(glass_config, floors: Mapping[str, Any]):
    """The amended PR 38 primary GLASS configuration with its two union obligations set to the A0 floors. The
    configuration no longer claims the frozen shared-contract obligations (``contract_provenance`` None)."""
    require(glass_config.pass2_population == "oof_remainder" and glass_config.min_union_npv_pass1 is not None
            and glass_config.min_union_precision_pass2 is not None, "the base GLASS profile is not the primary")
    return replace(glass_config, min_union_npv_pass1=float(floors["npv"]),
                   min_union_precision_pass2=float(floors["precision"]), contract_provenance=None)


class RemainderInnerBins:
    """The label-excluded inner-fold provider for an arbiter fitted on a subset (the filter remainder) of the
    outer fold pool's fitting rows.

    ``base`` is the pool's ``AsOfFoldLabelExcludedBins`` over every fitting row of the pool. For the arbiter's
    inner plan over remainder rows, every other pool row keeps plan -1 (its labels stay permitted history), each
    inner fold j's bins come from the context H u (fitting rows outside fold j), and the score predicates (label-free
    functions of the sealed streams) are appended unchanged."""

    PATHWAY = "pr48_a0_remainder_asof_fold_label_excluded"

    def __init__(self, base, pool_index: pd.Index, pool_y, X_rem: pd.DataFrame, y_rem, predicates: pd.DataFrame):
        self.base = base
        self.pool_index = pd.Index(pool_index)
        self.pool_y = np.asarray(pool_y).astype(int)
        self.X = X_rem
        self.y = np.asarray(y_rem).astype(int)
        self.predicates = predicates
        require(self.pool_index.equals(base.base_bins.index), "the pool index is not the provider's fit rows")
        self.where = self.pool_index.get_indexer(X_rem.index)
        require((self.where >= 0).all(), "remainder rows are not fitting rows of the pool")
        require(np.array_equal(self.pool_y[self.where], self.y), "remainder labels differ from the pool's")
        require(predicates.index.equals(X_rem.index), "predicates are not indexed like the remainder")
        self._prov: Dict[bytes, Dict[str, Any]] = {}
        self._frames: Dict[bytes, Dict[int, pd.DataFrame]] = {}

    def __call__(self, X: pd.DataFrame, y, plan) -> Dict[int, pd.DataFrame]:
        from stage2_crossfit.inner_features import frame_fingerprint
        require(X.index.equals(self.X.index) and list(X.columns) == list(self.X.columns)
                and X.astype("int64").equals(self.X.astype("int64")), "inner bins: not the arbiter's frame")
        require(np.array_equal(np.asarray(y).astype(int), self.y), "inner bins: not the arbiter's labels")
        plan = np.asarray(plan).astype(int)
        key = plan.tobytes()
        if key not in self._frames:
            full = np.full(len(self.pool_index), -1, dtype=int)
            full[self.where] = plan
            frames_full = self.base(self.base.base_bins, self.pool_y, full)
            bins_cols = [c for c in X.columns if c not in self.predicates.columns]
            frames = {}
            for j, f in frames_full.items():
                part = f.iloc[self.where][bins_cols]
                part.index = X.index
                frames[int(j)] = pd.concat([part, self.predicates], axis=1)[list(X.columns)].astype(X.dtypes.to_dict())
            self._frames[key] = frames
            base = self.base.provenance(full)
            self._prov[key] = dict(
                pathway=self.PATHWAY, base=base,
                plan_fingerprint=hashlib.sha256(plan.astype(np.int64).tobytes()).hexdigest()[:16],
                inner_folds=[dict(fold=int(j), labels_excluded=int((plan == j).sum()),
                                  bins_fingerprint=frame_fingerprint(frames[j])) for j in sorted(frames)])
        return self._frames[key]

    def provenance(self, plan) -> Dict[str, Any]:
        key = np.asarray(plan).astype(int).tobytes()
        require(key in self._prov, "inner bins: no frames were built for this plan")
        return dict(self._prov[key])


def fit_arbiter(X_rem: pd.DataFrame, y_rem, provider, glass_config, rf_params: Mapping[str, Any],
                ranker: str = "fold_rf", *, verbose: bool = False) -> ArbiterPipeline:
    """The arbiter fit: ``stage2.fit_glass``'s recipe (fold RF ordering, nested inner rankers) on the remainder."""
    from glass_pipeline.glass_router.pipeline.crossfit import _nested_ranker
    from glass_pipeline.glass_router.rf.feature_ranker import make_rf_feature_ranker_factory
    from glass_pipeline.glass_router.rule_generator.rule_logger import RuleLogger
    rs = glass_config.random_state
    y = pd.Series(np.asarray(y_rem).astype(int), index=X_rem.index)
    quiet = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    with quiet:
        ordering = make_rf_feature_ranker_factory(rf_params, rs)(X_rem, y) if ranker == "fold_rf" else None
        kwargs = ({"feature_ranker_factory": make_rf_feature_ranker_factory(rf_params, rs)}
                  if _nested_ranker(glass_config, ranker) else {})
        glass = ArbiterPipeline(glass_config, rf_model=ordering, rule_logger=RuleLogger(enabled=False),
                                segment_builder=A0SegmentBuilder(), **kwargs)
        glass.fit(X_rem, y, inner_features=provider)
    return glass


# =========================================================================== 4. selection outcomes
SELECTION_CLASSES = ("proven", "unproven_documented", "proven_infeasible", "population_refused",
                     "unproven_undocumented", "infeasible_unsupported", "refusal_unsupported", "greedy_unreviewed",
                     "unexpected", "missing", "stopped")
DETERMINATE = ("proven", "unproven_documented", "proven_infeasible", "population_refused")


def infeasibility_supported(rep: Mapping[str, Any]) -> bool:
    """The selector's own evidence of a proven infeasibility (``ilp_rule_selector``): a structural refusal
    (``require_min_rules``: fewer candidates than ``min_rules`` after a named stage; ``require_nonempty_union``: no
    candidate left after a named stage while the set-level obligations need a non-empty union), or CBC's proof
    (Phase 1 state ``infeasible``)."""
    structural = bool(rep.get("stage")) and (
        ("candidates" in rep and int(rep["candidates"]) < int(rep.get("min_rules", 0)))
        or rep.get("union_support_floor") is not None)
    return structural or (rep.get("phase1") or {}).get("state") == "infeasible"


def refusal_supported(why: Mapping[str, Any], ev: Mapping[str, Any], remainder_min_size: int) -> bool:
    """The recounted Pass 2 refusal agrees with the fit's own OOF remainder evidence and with the profile minimum."""
    rem = ev.get("remainder") or {}
    rows, pos = rem.get("rows"), rem.get("positives")
    return (why.get("rows") == rows and why.get("positives") == pos
            and why.get("remainder_min_size") == int(remainder_min_size) and rows is not None
            and (rows < remainder_min_size or pos in (0, rows)))


def classify_selections(ev: Mapping[str, Any], empty: Mapping[str, Optional[Mapping[str, Any]]], inner_folds: int,
                        remainder_min_size: int) -> Dict[str, Any]:
    """Each selection of an arbiter fit (pass1, inner_pass1[j], pass2) in one class.

    Determinate only: a proven ILP optimum; a time-limited incumbent whose CBC gap is recorded and whose M3 repeat
    selected the identical rules and union (``glass_router.contract._REPRODUCED_KEYS``); a proven infeasibility that
    the proxy caught (``SelectorInfeasibleError`` proven) and the selector's report supports
    (``infeasibility_supported``); the profile's Pass 2 population refusal, recounted and agreeing with the fit's
    remainder evidence. Everything else leaves the fit incomplete: an undocumented incumbent, an unsupported
    infeasibility or refusal, a greedy fallback, a missing report, a stop, and any other report. The PR 47 selector
    reports ``empty (min_rules = 0)`` only when ``min_rules`` is 0 and the pass has no set-level obligation; the A0
    profile has min_pass1_rules 1, min_pass2_rules 2 and a union obligation on both passes, so such a report is
    ``unexpected``. The fit is complete only when every expected selection is determinate.

    ``empty``: ``ArbiterPipeline.empty_passes()``; ``inner_folds``: the profile's ``pass1_oof_folds``."""
    from glass_pipeline.glass_router.contract import _REPRODUCED_KEYS
    if "stop" in ev:
        return dict(status="incomplete", reason=ev["stop"].get("reason"), selections={})
    reports = ev.get("selection_reports") or {}
    slots = {"pass1": reports.get("pass1"), "pass2": reports.get("pass2")}
    slots.update({f"inner_pass1[{j}]": r for j, r in enumerate(reports.get("inner_pass1") or [])})
    m3 = (ev.get(M3_KEY) or {}).get("selections") or {}
    out = {}
    for key, rep in slots.items():
        why = empty.get(key) or {}
        kind = why.get("kind")
        if rep is None:
            if key == "pass2" and kind == "population_refused":
                out[key] = ("population_refused" if refusal_supported(why, ev, remainder_min_size)
                            else "refusal_unsupported")
            else:
                out[key] = "missing"
        elif rep.get("source") == "infeasible":
            if kind == "proven_infeasible":
                out[key] = "proven_infeasible" if infeasibility_supported(rep) else "infeasible_unsupported"
            else:
                out[key] = "stopped"
        elif rep.get("source") == "greedy_fallback":
            out[key] = "greedy_unreviewed"
        elif rep.get("source") == "ilp" and rep.get("lexicographic_guarantee") == "proven":
            out[key] = "proven"
        elif rep.get("source") == "ilp":
            rerun = (m3.get(key) or {}).get("rerun")
            gap = ((rep.get("phase1") or {}).get("solver_log") or {}).get("gap_rel")
            same = isinstance(rerun, Mapping) and all(rerun.get(f) == rep.get(f) for f in _REPRODUCED_KEYS)
            out[key] = "unproven_documented" if same and gap is not None else "unproven_undocumented"
        else:
            out[key] = "unexpected"
    complete = len(out) == 2 + int(inner_folds) and all(v in DETERMINATE for v in out.values())
    return dict(status="complete" if complete else "incomplete", selections=out)


# =========================================================================== 5. the deployed decision and its trace
@dataclass
class Rule:
    """One selected rule: conditions (predicate, level), class, deployment position and fitting support."""
    rule_id: int
    conditions: Tuple[Tuple[str, int], ...]
    predicted_class: int
    precision: float
    support_rows: int
    support_positives: int

    def matches(self, X: pd.DataFrame) -> np.ndarray:
        m = np.ones(len(X), dtype=bool)
        for f, v in self.conditions:
            require(f in X.columns, f"missing predicate {f}")
            m &= X[f].to_numpy() == v
        return m

    def record(self) -> Dict[str, Any]:
        return dict(rule_id=int(self.rule_id), conditions=[[f, int(v)] for f, v in self.conditions],
                    predicted_class=int(self.predicted_class), precision=float(self.precision),
                    support_rows=int(self.support_rows), support_positives=int(self.support_positives))

    @classmethod
    def from_record(cls, r: Mapping[str, Any]) -> "Rule":
        return cls(int(r["rule_id"]), tuple((str(f), int(v)) for f, v in r["conditions"]), int(r["predicted_class"]),
                   float(r["precision"]), int(r["support_rows"]), int(r["support_positives"]))


def rules_of(selected, X_rem: pd.DataFrame, y_rem) -> List[Rule]:
    """The selected rules in deployment order, conditions sorted, with their support on the arbiter's rows."""
    y = np.asarray(y_rem).astype(int)
    out = []
    for r in selected:
        conds = tuple(sorted(((str(f), int(v)) for f, v in r.segment), key=lambda c: c))
        rule = Rule(int(r.rule_id), conds, int(r.predicted_class), float(r.precision), 0, 0)
        hit = rule.matches(X_rem)
        out.append(replace(rule, support_rows=int(hit.sum()), support_positives=int(y[hit].sum())))
    return out


def _hits(rules: Sequence[Rule], X: pd.DataFrame) -> np.ndarray:
    """Bit mask of the rules each row matches (bit i = deployment position i; at most 8 rules per pass)."""
    require(len(rules) <= 8, "at most eight rules per pass")
    mask = np.zeros(len(X), np.uint8)
    for i, r in enumerate(rules):
        mask |= (r.matches(X).astype(np.uint8) << i)
    return mask


def _first(mask: np.ndarray) -> np.ndarray:
    """Deployment position of the first matching rule, -1 when none."""
    out = np.full(len(mask), -1, np.int8)
    for i in range(7, -1, -1):
        out = np.where((mask >> i) & 1, i, out).astype(np.int8)
    return out


def decide(lock: Mapping[str, Any], candidate: str, lr_p, ebm_p, lr_flag, ebm_flag, bins: pd.DataFrame
           ) -> Dict[str, np.ndarray]:
    """The deployed A0 decision of rows under a fold lock, with its trace arrays.

    ``bins``: the rows' 29 router bins from the outer fold pool's engineer (same index order as the scores)."""
    require(candidate in CANDIDATES, f"unknown candidate {candidate!r}")
    require(lock["edges"] is not None or not (lock["rules"]["pass1"] or lock["rules"]["pass2"]),
            "rules without remainder edges")
    n = len(bins)
    codes = filter_codes(ebm_p, *cuts_of(lock))
    preds = score_predicates(lr_p, ebm_p, lr_flag, ebm_flag, lock["edges"], bins.index)
    X = pd.concat([bins[list(RF_FEATURES_BINARY)], preds], axis=1)
    rules1 = [Rule.from_record(r) for r in lock["rules"]["pass1"]] if candidate != "filter" else []
    rules2 = [Rule.from_record(r) for r in lock["rules"]["pass2"]] if candidate == CANDIDATES[2] else []
    open_ = (codes == F_OPEN) | (codes == F_CONFLICT)
    h1, h2 = _hits(rules1, X), _hits(rules2, X)
    h1, h2 = np.where(open_, h1, 0).astype(np.uint8), np.where(open_, h2, 0).astype(np.uint8)
    f1, f2 = _first(h1), _first(h2)
    path = np.full(n, PATH["abstain"], np.int8)
    path[codes == F_POS], path[codes == F_NEG] = PATH["filter_positive"], PATH["filter_negative"]
    p1 = open_ & (f1 >= 0)
    p2 = open_ & ~p1 & (f2 >= 0)
    path[p1], path[p2] = PATH["pass1"], PATH["pass2"]
    action = np.full(n, ABSTAIN, np.int8)
    action[(path == PATH["filter_positive"]) | (path == PATH["pass2"])] = 1
    action[(path == PATH["filter_negative"]) | (path == PATH["pass1"])] = 0
    reason = np.where(action == ABSTAIN, REASONS["filter_uncertain_no_rule"], REASONS["none"]).astype(np.int8)
    bits = np.zeros(n, np.uint64)
    for i, c in enumerate(RF_FEATURES_BINARY):
        bits |= (bins[c].to_numpy().astype(np.uint64) << np.uint64(i))
    pbits = np.zeros(n, np.uint8)
    for i, c in enumerate(SCORE_PREDICATES):
        pbits |= (preds[c].to_numpy().astype(np.uint8) << i)
    return dict(rows=np.asarray(bins.index, np.int64), lr_p=np.asarray(lr_p, float), ebm_p=np.asarray(ebm_p, float),
                lr_flag=np.asarray(lr_flag, bool), ebm_flag=np.asarray(ebm_flag, bool), filter_code=codes,
                remainder=open_, router_bits=bits, predicate_bits=pbits, pass1_hits=h1, pass2_hits=h2,
                pass1_first=np.where(p1, f1, -1).astype(np.int8), pass2_first=np.where(p2, f2, -1).astype(np.int8),
                path=path, action=action, reason=reason)


def reconstruct(trace: Mapping[str, np.ndarray], lock: Mapping[str, Any], candidate: str) -> np.ndarray:
    """Every action rebuilt from its trace fields and the lock alone (scores, cuts, predicate bits, rules); used to
    verify that each final decision is mathematically and symbolically traceable."""
    p = np.asarray(trace["ebm_p"], float)
    codes = filter_codes(p, *cuts_of(lock))
    require(np.array_equal(codes, trace["filter_code"]), "filter codes do not follow from the scores and cuts")
    n = len(p)
    cols = {c: ((trace["router_bits"] >> np.uint64(i)) & np.uint64(1)).astype(np.int8)
            for i, c in enumerate(RF_FEATURES_BINARY)}
    cols.update({c: ((trace["predicate_bits"] >> i) & 1).astype(np.int8) for i, c in enumerate(SCORE_PREDICATES)})
    edges = lock["edges"]
    check = score_predicates(trace["lr_p"], p, trace["lr_flag"], trace["ebm_flag"], edges, pd.RangeIndex(n))
    require(all(np.array_equal(check[c].to_numpy(), cols[c]) for c in SCORE_PREDICATES),
            "score predicates do not follow from the scores and edges")
    X = pd.DataFrame(cols)
    rules1 = [Rule.from_record(r) for r in lock["rules"]["pass1"]] if candidate != "filter" else []
    rules2 = [Rule.from_record(r) for r in lock["rules"]["pass2"]] if candidate == CANDIDATES[2] else []
    action = np.full(n, ABSTAIN, np.int8)
    action[codes == F_POS], action[codes == F_NEG] = 1, 0
    open_ = (codes == F_OPEN) | (codes == F_CONFLICT)
    taken = ~open_
    for rules, cls in ((rules1, 0), (rules2, 1)):
        for r in rules:
            hit = r.matches(X) & ~taken
            action[hit] = cls
            taken |= hit
    return action


# =========================================================================== 6. one outer fold, around its fit
#: Fitting-stream columns A0 reads (``corrected_stage4.step4a.assemble`` tables: PR 43-46 names plus flags).
LR_P, LR_FLAG, EBM_P, EBM_FLAG, BLOCK = "stage1_proba", "stage1_flag", "stage3_proba", "stage3_flag", "block"


def prepare(fold: int, pool, fit: pd.DataFrame, y_fit, floors: Mapping[str, Any]) -> Dict[str, Any]:
    """Everything of outer fold ``fold`` that precedes the arbiter fit (zero fits).

    ``pool``: the ``outer_<fold>`` ``FittingPool`` (its fitting rows E: every eligible row of the other four blocks);
    ``fit``: the fold's Stage 4 fitting rows F (a subset of E, honest pair-producer streams) with ``y_fit`` their
    authenticated labels. The router bins of every E row come from the pool's as-of engineer (context H u E), as for
    the PR 47 router of this fold; the arbiter's rows are the F rows the honest filter leaves unresolved."""
    y = np.asarray(y_fit).astype(int)
    require(len(fit) == len(y) and fit.index.is_unique, "fitting rows and labels")
    block = fit[BLOCK].to_numpy().astype(int)
    require(fold not in set(block) and len(set(block)) == 4, f"fold {fold}: fitting rows are not the other four blocks")
    where = pd.Index(pool.X_fit.index).get_indexer(fit.index)
    require((where >= 0).all(), f"fold {fold}: Stage 4 fitting rows outside the pool's fitting rows")
    require(np.array_equal(pool.y_fit.to_numpy().astype(int)[where], y), f"fold {fold}: labels differ from the pool's")
    filt = fit_filter(fit[EBM_P].to_numpy(float), y, block, floors)
    rem = (filt["honest"] == F_OPEN) | (filt["honest"] == F_CONFLICT)
    router = pool.router_engineer()
    engineer = router.fit(pool.X_fit, pool.y_fit)
    base = pool.router_inner_features(router)(pool.X_fit, pool.y_fit)
    require(base.engineer is engineer, f"fold {fold}: the provider does not reuse the router's engineer")
    bins = base.base_bins.iloc[where]
    edges, X_rem, provider = None, None, None
    if rem.any():
        r = fit[rem]
        edges = dict(lrprob=tercile_edges(r[LR_P]), ebmprob=tercile_edges(r[EBM_P]))
        preds = score_predicates(r[LR_P], r[EBM_P], r[LR_FLAG], r[EBM_FLAG], edges, r.index)
        X_rem = pd.concat([bins.iloc[np.flatnonzero(rem)][list(RF_FEATURES_BINARY)], preds], axis=1)
        provider = RemainderInnerBins(base, pool.X_fit.index, pool.y_fit.to_numpy(), X_rem, y[rem], preds)
    return dict(fold=int(fold), floors=dict(floors), filter=filt, rows=fit.index, y=y, block=block, remainder=rem,
                edges=edges, engineer=engineer, base=base, bins=bins, X_rem=X_rem,
                y_rem=None if X_rem is None else y[rem], provider=provider, fit=fit)


def outer_frame(prep: Mapping[str, Any], X_raw: pd.DataFrame, timeline) -> pd.DataFrame:
    """The outer rows' 29 router bins from the fold pool's engineer (training-population rows: canonical contact
    days authenticated), the same serving state as the fitting rows'."""
    from shared.features.asof import check_contact_days
    check_contact_days(X_raw, timeline)
    return prep["engineer"].transform(X_raw)[list(RF_FEATURES_BINARY)]


def _finite(v):
    return float(v) if np.isfinite(v) else None


def cuts_of(lock: Mapping[str, Any]) -> Tuple[float, float]:
    """The lock's filter cuts; a side that issues nothing is recorded as None (+inf / -inf)."""
    f = lock["filter"]
    pos, neg = f["cut_positive"], f["cut_negative"]
    return (np.inf if pos is None else float(pos)), (-np.inf if neg is None else float(neg))


def filter_record(filt: Mapping[str, Any]) -> Dict[str, Any]:
    """The filter lock without its row arrays (a side that issues nothing has cut None)."""
    def side(d):
        return dict(level=d["level"], cut=_finite(d["cut"]), status=d["status"], selection=dict(d["selection"]),
                    blocks={str(j): dict(level=b["level"], cut=_finite(b["cut"])) for j, b in d["blocks"].items()})
    return dict(cut_positive=_finite(filt["cut_positive"]), cut_negative=_finite(filt["cut_negative"]),
                positive=side(filt["positive"]), negative=side(filt["negative"]),
                honest=dict(filt["honest_metrics"]),
                rule="whole-tie class prefixes of the Stage 3 calibrated EBM probability; the level of each side is "
                     "the one whose leave-one-block-out decisions issue the most rows meeting the floor exactly "
                     "(ties to the lower level). Fitting block j is decided by that procedure run on the other "
                     "fitting blocks (nested); the outer block by the procedure run on the whole fitting pool")


def arbiter_outputs(glass, prep: Mapping[str, Any]) -> Dict[str, Any]:
    """What the lock needs from a fitted arbiter: its own first-issued decisions on the remainder rows (PR 47
    ``predict``) and its selected rules in deployment order with their remainder support."""
    _, _, decisions = glass.predict(prep["X_rem"])
    return dict(decisions=np.asarray(decisions).astype(str),
                rules=dict(pass1=[r.record() for r in rules_of(glass.pass1_rules, prep["X_rem"], prep["y_rem"])],
                           pass2=[r.record() for r in rules_of(glass.pass2_rules, prep["X_rem"], prep["y_rem"])]))


def replay(rules: Mapping[str, Sequence[Mapping[str, Any]]], X: pd.DataFrame) -> np.ndarray:
    """First-issued pass of each row under recorded rules (Pass 1 in order, then Pass 2 on what Pass 1 leaves):
    "pass1", "pass2" or "uncertain", as ``GlassRouterPipeline.predict`` decides."""
    out = np.full(len(X), "uncertain", dtype=object)
    for name in ("pass1", "pass2"):
        for r in rules[name]:
            hit = Rule.from_record(r).matches(X) & (out == "uncertain")
            out[hit] = name
    return out.astype(str)


def lock_fold(prep: Mapping[str, Any], arbiter: Optional[Mapping[str, Any]] = None,
              selections: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The fold's integrated fitting-side candidates and its lock (Commit 1 constraints.fitting_lock).

    Candidates (nested, in order of simplicity): the filter alone; + Pass 1; + Pass 1 + Pass 2. Fitting actions are
    the honest filter decisions plus the arbiter's own first-issued decisions on the remainder (``arbiter``:
    ``arbiter_outputs``, or the same fields read back from the fold's record, checked against the rules). A fold whose
    arbiter fit is incomplete (``selections['status'] != 'complete'``) is unresolved, whatever its filter alone
    achieves; an empty remainder needs no arbiter (every candidate is the filter)."""
    from .contract import meets
    floors = prep["floors"]
    y, rem, honest = prep["y"], prep["remainder"], prep["filter"]["honest"]
    rules = dict(pass1=[], pass2=[])
    decisions = None
    base = dict(fold=prep["fold"], filter=filter_record(prep["filter"]), edges=prep["edges"],
                remainder=dict(rows=int(rem.sum()), positives=int(y[rem].sum()),
                               conflicts=int((honest == F_CONFLICT).sum())),
                selections=None if selections is None else dict(selections))
    if prep["X_rem"] is not None:
        require(arbiter is not None and selections is not None, "a non-empty remainder needs its arbiter fit")
        if selections["status"] != "complete":
            pt = integrated(y, fitting_actions(honest, None, rem, "filter"))
            return dict(base, status="unresolved", candidate=None, rules=rules,
                        points={"filter": dict(pt, feasible=feasible(pt, floors))})
        rules = {k: [dict(r) for r in arbiter["rules"][k]] for k in ("pass1", "pass2")}
        decisions = np.asarray(arbiter["decisions"]).astype(str)
        require(np.array_equal(replay(rules, prep["X_rem"]), decisions),
                "the arbiter's decisions do not follow from its rules on the remainder")
    points = {}
    for c in CANDIDATES:
        pt = integrated(y, fitting_actions(honest, decisions, rem, c))
        points[c] = dict(pt, feasible=feasible(pt, floors),
                         floors_met=bool(meets(pt, {k: float(_q(v)) for k, v in floors.items()})))
    choice = choose(points, floors)
    return dict(base, status=choice["status"], candidate=choice["candidate"], rules=rules, points=points,
                fitting_paths={c: _paths(honest, decisions, rem, c, y) for c in CANDIDATES})


def _paths(honest, decisions, rem, candidate, y) -> Dict[str, Dict[str, int]]:
    """Fitting rows and positives by issue path of a candidate."""
    dec = np.full(len(y), "uncertain", dtype=object)
    if decisions is not None:
        dec[np.flatnonzero(rem)] = np.asarray(decisions).astype(str)
    path = np.where(honest == F_POS, "filter_positive", np.where(honest == F_NEG, "filter_negative", "abstain"))
    path = path.astype(object)
    if candidate != "filter":
        path[rem & (dec == "pass1")] = "pass1"
    if candidate == CANDIDATES[2]:
        path[rem & (dec == "pass2")] = "pass2"
    return {p: dict(rows=int((path == p).sum()), positives=int(y[path == p].sum())) for p in PATH}


# =========================================================================== 7. the integrated lock
def integrated(y, action) -> Dict[str, Any]:
    """Integrated point quantities of fitting actions over every fitting row (effective recall over all fitting
    positives, deferred ones included)."""
    from selective5b import selective as sel
    y, a = np.asarray(y).astype(int), np.asarray(action).astype(int)
    v = sel.count_vector(y, a)
    return sel.from_counts(v, len(y), int(y.sum()))


def feasible(point: Mapping[str, Any], floors: Mapping[str, Any]) -> bool:
    """Every floor met exactly on fitting rows, coverage >= 0.50 and >= 20 retained rows of each class."""
    from .contract import meets
    return bool(meets(point, {k: float(_q(v)) for k, v in floors.items()})
                and point["coverage"] is not None and Fraction(point["kept"], point["rows"]) >= COVERAGE_FLOOR
                and point["tp"] + point["fn"] >= MIN_RETAINED_PER_CLASS
                and point["fp"] + point["tn"] >= MIN_RETAINED_PER_CLASS)


def fitting_actions(honest: np.ndarray, remainder_pass: Optional[np.ndarray], remainder: np.ndarray, candidate: str
                    ) -> np.ndarray:
    """Fitting-side actions of a candidate: honest filter decisions, then the arbiter's in-sample first-issued
    decisions ("pass1" / "pass2" / "uncertain") on the remainder rows."""
    a = np.where(honest == F_POS, 1, np.where(honest == F_NEG, 0, ABSTAIN)).astype(np.int8)
    if candidate == "filter" or remainder_pass is None:
        return a
    dec = np.asarray(remainder_pass).astype(str)
    sub = np.full(len(dec), ABSTAIN, np.int8)
    sub[dec == "pass1"] = 0
    if candidate == CANDIDATES[2]:
        sub[dec == "pass2"] = 1
    a[np.flatnonzero(remainder)] = sub
    return a


def choose(points: Mapping[str, Mapping[str, Any]], floors: Mapping[str, Any]) -> Dict[str, Any]:
    """The Commit 1 lock rule over the nested candidates: the largest fitting coverage among feasible ones; ties to
    fewer FP + 2 FN, then more TP, then the simpler candidate. None feasible: the fold is infeasible."""
    ok = [(i, c) for i, c in enumerate(CANDIDATES) if c in points and feasible(points[c], floors)]
    if not ok:
        return dict(status="infeasible", candidate=None)
    key = lambda t: (-points[t[1]]["kept"], points[t[1]]["fp"] + 2 * points[t[1]]["fn"], -points[t[1]]["tp"], t[0])
    i, c = min(ok, key=key)
    return dict(status="locked", candidate=c)
