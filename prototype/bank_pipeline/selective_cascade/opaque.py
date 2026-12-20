"""PR 48 Commit 3, Step 3A: the OPAQUE-B0 and OPAQUE-A0 decision procedures (MLP -> XGBoost -> arbiter).

Both prototypes read the same authenticated PR 47 corrected OPAQUE evidence of an outer fold: the Stage 1 MLP and
Stage 3 XGBoost calibrated probabilities of the fold's Stage 4 fitting rows (honest excluded-block pair-producer
streams) and of its outer rows (outer producers). The PR 47 RF router state is routing evidence (OPAQUE-C only) and
is never read. Every row receives one action: 1 issue positive, 0 issue negative, -1 abstain.

**OPAQUE-B0 (primary): dual one-sided Meta-XGBoost.** Two Meta-XGBoost heads on the two upstream probabilities
(the PR 45/47 Meta-XGBoost feature contract without its router channels):

* the positive head targets y with class weights (1 - f+, f+) for (y = 1, y = 0), so the weighted posterior crosses
  1/2 where P(y = 1 | x) = f+ (the precision floor 0.45);
* the negative head targets 1 - y with weights (1 - f-, f-) for (non-subscriber, subscriber), so it crosses 1/2
  where P(y = 0 | x) = f- (the NPV floor 0.952): subscribers weigh about 20 times a non-subscriber.

Each head is fitted on the PR 47 inner plan (three folds) for honest inner out-of-fold scores and once on every
fitting row for deployment. Per head, the candidate eligibility sets are the largest whole-tie top sets of its
inner-OOF score reaching each certainty level (thousandths from the floor). The joint policy issues the unique
eligible action; a row eligible for both or for neither abstains (``eligibility_both`` / ``eligibility_neither``).
The lock (decision contract ``constraints.fitting_lock``) evaluates every pair of candidate sets on the JOINT
issued actions, after conflicts are removed: the largest fitting coverage meeting every floor exactly with >= 20
retained rows of each class; ties to fewer FP + 2 FN, more TP, then the higher cuts. In the population limit both
weighted heads are monotone in P(y = 1 | x), so the policy can collapse to two thresholds on one ranking;
``differentiation`` measures how far the fitted heads depart from that (a diagnostic, never a selection).

**OPAQUE-A0 (secondary): two-pass RF three-action arbiter.** The PR 37-47 two-pass RF machinery (``RFRouter``,
``eligibility = "nested_t1"``, the frozen PR 37 forest profile, 5 OOF folds, nested eligibility, remainder size
500) fitted as the FINAL stage on the fold's Stage 4 fitting rows: inputs are the 29 ordered router bins of the
fold pool (direct feature evidence, the RF router's own feature family) plus 21 binary score predicates (score
evidence): per upstream probability nine cumulative indicators of ten equal-count tie-preserving bands with
label-free fitting-row edges, the two producers' native votes and their disagreement. The RF machinery accepts
binary inputs only (its PR 36 F36 guard is kept), as GLASS-A0's score predicates are binary. Its solver constraints
are the inherited PR 37 set with the two floors replaced by the OPAQUE floors (Pass 1 NPV >= 0.952, Pass 2
precision >= 0.45). Pass 1 issues negatives ({p1 < t1}); the honest nested remainder (``nested_t1``) feeds
Pass 2, which issues positives ({p2 > t2}); every other row abstains (``band_uncertain``). Unlike the PR 47
router, nothing downstream re-decides its rows, and it consumes the upstream model scores.

Fitting-side decisions of both prototypes are inner out-of-fold SCORES with thresholds selected on all fitting
labels (in-sample selection): fitting diagnostics for the lock, not honest out-of-fit evidence. The outer rows are
the evaluation of record. Pure functions plus the estimator fits; no file is read or written."""
from __future__ import annotations

import contextlib
import io
from dataclasses import replace
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from blackbox_pipeline.models.rf_router import RFRouter
from blackbox_pipeline.models.rf_router.forest import ForestTrainer
from blackbox_pipeline.models.rf_router.thresholds import ThresholdSolver

from .contract import ContractError

ABSTAIN = -1
S1, S3, F1, F3, BLOCK = "stage1_proba", "stage3_proba", "stage1_flag", "stage3_flag", "block"
SCORES = (S1, S3)                                     # MLP and XGBoost calibrated probabilities (score evidence)
PROTOTYPES = ("OPAQUE-B0", "OPAQUE-A0")               # registered execution order (B0 has priority)
REASONS = dict(none=0, eligibility_both=1, eligibility_neither=2, band_uncertain=3)
RESERVED_REASONS = ("feature_region",)                # Commit 4 only
STATE = dict(neither=0, positive=1, negative=2, both=3)
A0_PATH = dict(abstain=0, pass1=1, pass2=2)
HEADS = ("positive", "negative")
INNER = (0, 1, 2)                                     # the PR 47 Step 4A inner plan (3 stratified folds, seed 42)
GRID = 1000                                           # certainty levels in thousandths
COVERAGE_FLOOR = Fraction(1, 2)
MIN_RETAINED_PER_CLASS = 20
B0_CANDIDATES = ("positive_head", "negative_head", "joint")     # component policies; only "joint" is locked
A0_CANDIDATES = ("pass1", "pass2", "joint")
FAIL_KEYS = ("precision", "npv", "effective_recall", "coverage", "support")


def require(ok, message: str) -> None:
    if not ok:
        raise ContractError(f"OPAQUE: {message}")


def _q(x) -> Fraction:
    """A registered floor as an exact fraction."""
    return Fraction(str(x))


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


# =========================================================================== shared accounting
def counts(y, a) -> Dict[str, int]:
    y, a = np.asarray(y).astype(int), np.asarray(a).astype(int)
    return dict(rows=int(len(y)), positives=int(y.sum()), tp=int(((a == 1) & (y == 1)).sum()),
                fp=int(((a == 1) & (y == 0)).sum()), fn=int(((a == 0) & (y == 1)).sum()),
                tn=int(((a == 0) & (y == 0)).sum()))


def fails(tp, fp, fn, tn, positives, rows, floors) -> Dict[str, np.ndarray]:
    """Vectorized exact floor checks (integers): which requirement each candidate misses. A ratio with an empty
    denominator fails; coverage must reach 1/2 and each class keep >= 20 retained rows."""
    tp, fp, fn, tn = (np.asarray(v, np.int64) for v in (tp, fp, fn, tn))
    p, n, r = _q(floors["precision"]), _q(floors["npv"]), _q(floors["effective_recall"])
    kept = tp + fp + fn + tn
    return dict(precision=~((tp + fp > 0) & (p.denominator * tp >= p.numerator * (tp + fp))),
                npv=~((tn + fn > 0) & (n.denominator * tn >= n.numerator * (tn + fn))),
                effective_recall=~((positives > 0) & (r.denominator * tp >= r.numerator * positives)),
                coverage=~(COVERAGE_FLOOR.denominator * kept >= COVERAGE_FLOOR.numerator * rows),
                support=~((tp + fn >= MIN_RETAINED_PER_CLASS) & (fp + tn >= MIN_RETAINED_PER_CLASS)))


def point(c: Mapping[str, int]) -> Dict[str, Any]:
    """A fitting point from counts (ratios None when undefined)."""
    tp, fp, fn, tn, P, n = c["tp"], c["fp"], c["fn"], c["tn"], c["positives"], c["rows"]
    kept = tp + fp + fn + tn
    div = lambda a, b: a / b if b else None            # noqa: E731
    return dict(c, kept=kept, coverage=div(kept, n), precision=div(tp, tp + fp), npv=div(tn, tn + fn),
                effective_recall=div(tp, P), selective_risk=div(fp + 2 * fn, kept),
                issued_positive=tp + fp, issued_negative=fn + tn,
                retained_positive=tp + fn, retained_negative=fp + tn)


def feasible(c: Mapping[str, int], floors) -> Tuple[bool, List[str]]:
    f = fails(c["tp"], c["fp"], c["fn"], c["tn"], c["positives"], c["rows"], floors)
    missed = [k for k in FAIL_KEYS if bool(f[k])]
    return not missed, missed


# =========================================================================== OPAQUE-B0: the heads
def head_target(y, head: str) -> np.ndarray:
    y = np.asarray(y).astype(int)
    require(head in HEADS, f"unknown head {head!r}")
    return y if head == "positive" else 1 - y


def head_weights(y, head: str, floors) -> np.ndarray:
    """Per-row weights of a head, normalized to mean 1: (1 - f, f) for (its target class, the other class), so the
    weighted posterior of the target crosses 1/2 where the target's probability equals the floor f."""
    t = head_target(y, head)
    f = float(_q(floors["precision"] if head == "positive" else floors["npv"]))
    w = np.where(t == 1, 1.0 - f, f)
    return w / w.mean()


def head_inputs(table: pd.DataFrame) -> pd.DataFrame:
    """The heads' inputs: the MLP and XGBoost calibrated probabilities (no router channel, no feature)."""
    require(set(SCORES) <= set(table.columns), "the table lacks an upstream probability")
    Z = table[list(SCORES)].astype(float)
    require(np.isfinite(Z.to_numpy()).all(), "non-finite upstream probabilities")
    return Z


def fit_heads(Z: pd.DataFrame, y, inner, params: Mapping[str, Any], floors, estimator=None) -> Dict[str, Any]:
    """Both heads: three inner fits each (inner-OOF scores of every fitting row) and one deployment fit each on all
    fitting rows: 8 boosters. Returns the OOF scores, the deployment models and the per-head fit records."""
    from blackbox_pipeline.models.meta_xgb.estimator import MetaXGBEstimator
    est = estimator or MetaXGBEstimator(random_state=42, n_jobs=1)
    y = np.asarray(y).astype(int)
    inner = np.asarray(inner).astype(int)
    require(len(Z) == len(y) == len(inner) and Z.index.is_unique, "head inputs, labels and inner plan")
    require(set(np.unique(inner)) == set(INNER), "the inner plan is not the registered three folds")
    out: Dict[str, Any] = dict(oof={}, models={}, records={})
    for head in HEADS:
        t, w = head_target(y, head), head_weights(y, head, floors)
        oof = np.full(len(y), np.nan)
        for j in INNER:
            tr = inner != j
            model = est.fit(dict(params), Z[tr], t[tr], sample_weight=w[tr] / w[tr].mean())
            oof[~tr] = est.positive_proba(model, Z[~tr])
        require(np.isfinite(oof).all(), f"{head} head: non-finite inner-OOF scores")
        out["oof"][head] = oof
        out["models"][head] = est.fit(dict(params), Z, t, sample_weight=w)
        out["records"][head] = dict(target="y" if head == "positive" else "1 - y",
                                    weights=dict(target_class=float(w[t == 1][0]), other_class=float(w[t == 0][0])),
                                    inner_rows=[int((inner == j).sum()) for j in INNER])
    return out


def head_scores(models: Mapping[str, Any], Z: pd.DataFrame, estimator=None) -> Dict[str, np.ndarray]:
    from blackbox_pipeline.models.meta_xgb.estimator import MetaXGBEstimator
    est = estimator or MetaXGBEstimator(random_state=42, n_jobs=1)
    return {h: est.positive_proba(models[h], Z) for h in HEADS}


# =========================================================================== OPAQUE-B0: candidates and the lock
def head_levels(score, good, floor) -> Dict[str, Any]:
    """Per certainty level q in {floor, ..., 1} (thousandths): the largest whole-tie top set {score >= cut} whose share
    of ``good`` rows reaches q (exact integers). Returns the attainable levels with their cut, set size and good
    count, and the distinct cuts in ascending order."""
    s, g = np.asarray(score, float), np.asarray(good, bool)
    require(len(s) == len(g) and len(s) > 0 and np.isfinite(s).all(), "head levels: scores")
    q0 = _q(floor) * GRID
    require(q0.denominator == 1, f"floor {floor} is not in thousandths")
    q0 = int(q0)
    order = np.argsort(-s, kind="mergesort")
    ss, gg = s[order], g[order]
    ends = np.flatnonzero(np.r_[ss[1:] < ss[:-1], True]) + 1           # whole-tie prefix sizes
    good_c = np.cumsum(gg)[ends - 1]
    best_level = (GRID * good_c) // ends                                   # the highest level each prefix meets
    best = np.full(GRID + 1, -1, dtype=np.int64)
    np.maximum.at(best, best_level, np.arange(len(ends)))
    largest = np.maximum.accumulate(best[::-1])[::-1]                      # largest prefix meeting level >= q
    levels = []
    for q in range(q0, GRID + 1):
        i = int(largest[q])
        if i >= 0:
            levels.append(dict(level=q, cut=float(ss[ends[i] - 1]), issued=int(ends[i]), good=int(good_c[i])))
    cuts = np.unique([v["cut"] for v in levels])
    return dict(floor_level=q0, levels=levels, cuts=cuts, attainable=bool(levels),
                top=dict(issued=int(ends[0]), good=int(good_c[0])))


def _depth(score, cuts) -> np.ndarray:
    """How many ascending candidate cuts a score reaches: candidate i holds the rows with depth > i."""
    return np.searchsorted(np.asarray(cuts, float), np.asarray(score, float), side="right").astype(np.int64)


def joint_grid(sp, sn, y, cuts_p, cuts_n) -> Dict[str, np.ndarray]:
    """Joint counts of every candidate pair (i, j) (positive set {sp >= cuts_p[i]}, negative set {sn >= cuts_n[j]})
    from two 2D histograms: the issued positives are the positive-only rows, the issued negatives the negative-only
    rows; rows eligible for both or neither abstain. Arrays of shape (len(cuts_p), len(cuts_n))."""
    y = np.asarray(y).astype(int)
    dp, dn = _depth(sp, cuts_p), _depth(sn, cuts_n)
    A, B = len(cuts_p), len(cuts_n)

    def suffix(cls):
        h = np.zeros((A + 1, B + 1), np.int64)
        np.add.at(h, (dp[y == cls], dn[y == cls]), 1)
        return h[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]               # T[a, b] = sum over a' >= a, b' >= b
    T1, T0 = suffix(1), suffix(0)
    both1, both0 = T1[1:, 1:], T0[1:, 1:]
    pos1, pos0 = T1[1:, 0][:, None], T0[1:, 0][:, None]
    neg1, neg0 = T1[0, 1:][None, :], T0[0, 1:][None, :]
    shape = both1.shape
    return dict(tp=pos1 - both1, fp=pos0 - both0, fn=neg1 - both1, tn=neg0 - both0, both_pos=both1, both_neg=both0,
                eligible_pos_pos=np.broadcast_to(pos1, shape), eligible_pos_neg=np.broadcast_to(pos0, shape),
                eligible_neg_pos=np.broadcast_to(neg1, shape), eligible_neg_neg=np.broadcast_to(neg0, shape))


def decide_b0(hp, hn, cut_p: Optional[float], cut_n: Optional[float]) -> Dict[str, np.ndarray]:
    """The registered joint table: positive only -> 1, negative only -> 0, both -> abstain (eligibility_both),
    neither -> abstain (eligibility_neither). A head without a cut qualifies no row. No score comparison."""
    hp, hn = np.asarray(hp, float), np.asarray(hn, float)
    ep = np.zeros(len(hp), bool) if cut_p is None else hp >= cut_p
    en = np.zeros(len(hn), bool) if cut_n is None else hn >= cut_n
    state = (ep.astype(np.int8) * STATE["positive"] + en.astype(np.int8) * STATE["negative"]).astype(np.int8)
    action = np.where(state == STATE["positive"], 1, np.where(state == STATE["negative"], 0, ABSTAIN)).astype(np.int8)
    reason = np.where(state == STATE["both"], REASONS["eligibility_both"],
                      np.where(state == STATE["neither"], REASONS["eligibility_neither"], REASONS["none"])
                      ).astype(np.int8)
    return dict(eligible_positive=ep, eligible_negative=en, state=state, action=action, reason=reason)


def component_actions(state) -> Dict[str, np.ndarray]:
    """The B0 component policies on identical rows: each head alone (its eligible rows issued, the rest abstain) and
    the joint policy."""
    st = np.asarray(state)
    ep = (st == STATE["positive"]) | (st == STATE["both"])
    en = (st == STATE["negative"]) | (st == STATE["both"])
    joint = np.where(st == STATE["positive"], 1, np.where(st == STATE["negative"], 0, ABSTAIN))
    return dict(positive_head=np.where(ep, 1, ABSTAIN).astype(np.int8),
                negative_head=np.where(en, 0, ABSTAIN).astype(np.int8), joint=joint.astype(np.int8))


def _levels_of(levels: List[Dict[str, Any]], cut: Optional[float]) -> Optional[List[int]]:
    q = [v["level"] for v in levels if cut is not None and v["cut"] == cut]
    return [min(q), max(q)] if q else None


def lock_b0(sp, sn, y, floors) -> Dict[str, Any]:
    """The fold's B0 lock from the heads' inner-OOF scores: every candidate pair evaluated on joint actions; the
    largest fitting coverage meeting every floor exactly with >= 20 retained rows per class; ties to fewer FP + 2 FN,
    more TP, then the higher positive and negative cuts. Also records why candidates fail and the traced pair of an
    infeasible fold (each head at its floor level, the descriptive policy)."""
    y = np.asarray(y).astype(int)
    P, n = int(y.sum()), int(len(y))
    lp = head_levels(sp, y == 1, floors["precision"])
    ln = head_levels(sn, y == 0, floors["npv"])
    heads = dict(positive=dict(floor_level=lp["floor_level"], attainable_levels=len(lp["levels"]),
                               distinct_cuts=int(len(lp["cuts"])), top_set=lp["top"],
                               floor_set=lp["levels"][0] if lp["levels"] and lp["levels"][0]["level"] ==
                               lp["floor_level"] else None),
                 negative=dict(floor_level=ln["floor_level"], attainable_levels=len(ln["levels"]),
                               distinct_cuts=int(len(ln["cuts"])), top_set=ln["top"],
                               floor_set=ln["levels"][0] if ln["levels"] and ln["levels"][0]["level"] ==
                               ln["floor_level"] else None))
    trace_p = heads["positive"]["floor_set"]["cut"] if heads["positive"]["floor_set"] else None
    trace_n = heads["negative"]["floor_set"]["cut"] if heads["negative"]["floor_set"] else None
    out = dict(heads=heads, rows=n, positives=P)
    if not (lp["attainable"] and ln["attainable"]):
        missing = [h for h, l in (("positive", lp), ("negative", ln)) if not l["attainable"]]
        out.update(status="infeasible", reason=f"no candidate set of the {' and '.join(missing)} head reaches its "
                                               f"floor", candidates=0, feasible=0, failing={},
                   cut_positive=None, cut_negative=None, traced=dict(cut_positive=trace_p, cut_negative=trace_n))
        return out
    g = joint_grid(sp, sn, y, lp["cuts"], ln["cuts"])
    f = fails(g["tp"], g["fp"], g["fn"], g["tn"], P, n, floors)
    bad = np.zeros(g["tp"].shape, bool)
    for k in FAIL_KEYS:
        bad |= f[k]
    pattern: Dict[str, int] = {}
    for k in FAIL_KEYS:                                                      # candidates failing each requirement
        pattern[k] = int(f[k].sum())
    kept = g["tp"] + g["fp"] + g["fn"] + g["tn"]
    near = {}
    for k in FAIL_KEYS:                                   # the largest-coverage candidate missing only that floor
        only = f[k] & ~np.logical_or.reduce([f[o] for o in FAIL_KEYS if o != k])
        if only.any():
            i, j = np.unravel_index(np.argmax(np.where(only, kept, -1)), kept.shape)
            near[k] = point(dict(rows=n, positives=P, tp=int(g["tp"][i, j]), fp=int(g["fp"][i, j]),
                                 fn=int(g["fn"][i, j]), tn=int(g["tn"][i, j])))
    out.update(candidates=int(bad.size), feasible=int((~bad).sum()), failing=pattern, near_misses=near)
    if bad.all():
        out.update(status="infeasible", reason="no candidate pair meets every floor on joint actions",
                   cut_positive=None, cut_negative=None, traced=dict(cut_positive=trace_p, cut_negative=trace_n))
        return out
    ii, jj = np.nonzero(~bad)
    key = np.lexsort((-jj, -ii, -g["tp"][ii, jj], g["fp"][ii, jj] + 2 * g["fn"][ii, jj], -kept[ii, jj]))
    i, j = int(ii[key[0]]), int(jj[key[0]])
    cp, cn = float(lp["cuts"][i]), float(ln["cuts"][j])
    out.update(status="locked", reason=None, cut_positive=cp, cut_negative=cn,
               levels=dict(positive=_levels_of(lp["levels"], cp), negative=_levels_of(ln["levels"], cn)),
               traced=dict(cut_positive=cp, cut_negative=cn))
    return out


def b0_fitting(sp, sn, y, lock: Mapping[str, Any]) -> Dict[str, Any]:
    """Fitting-side diagnostics of the lock's (or the traced) cuts: individual head eligibility, conflicts, the
    joint policy and the component policies (inner-OOF scores, in-sample cut selection)."""
    t = lock["traced"]
    d = decide_b0(sp, sn, t["cut_positive"], t["cut_negative"])
    comp = component_actions(d["state"])
    y = np.asarray(y).astype(int)
    by_state = {s: dict(rows=int((d["state"] == v).sum()), positives=int(y[d["state"] == v].sum()))
                for s, v in STATE.items()}
    return dict(points={c: point(counts(y, a)) for c, a in comp.items()}, states=by_state)


def differentiation(sp, sn, ep, en) -> Dict[str, Any]:
    """How far the two heads depart from one shared ranking (descriptive, label-free): the Spearman correlation of
    the positive score with the negated negative score, and the Jaccard overlap of each head's eligible set with the
    whole-tie set of the same size taken from the OTHER head's ranking. Both overlaps near 1 mean the joint policy is
    (close to) two thresholds on one ranking."""
    from scipy.stats import spearmanr
    sp, sn = np.asarray(sp, float), np.asarray(sn, float)
    ep, en = np.asarray(ep, bool), np.asarray(en, bool)

    def overlap(eligible, other_score):                 # the smallest whole-tie top set of other_score >= |eligible|
        k = int(eligible.sum())
        if k == 0:
            return None
        cut = np.sort(other_score)[::-1][k - 1]
        alt = other_score >= cut
        return dict(rows=k, alternative_rows=int(alt.sum()),
                    jaccard=float((eligible & alt).sum() / (eligible | alt).sum()))
    rho = spearmanr(sp, -sn).statistic if len(sp) > 2 else None
    return dict(spearman_positive_vs_negated_negative=None if rho is None or not np.isfinite(rho) else float(rho),
                negative_set_vs_positive_ranking=overlap(en, -sp),
                positive_set_vs_negative_ranking=overlap(ep, -sn),
                rule="jaccard of a head's eligible set with the equal-size whole-tie set of the other head's "
                     "ranking (descriptive; no decision depends on it)")


# =========================================================================== OPAQUE-A0: the RF arbiter
SCORE_BANDS = 10                                      # equal-count tie-preserving bands (contract D6 convention)
SCORE_FAMILIES = (("mlp", S1), ("xgb", S3))


def band_edges(values) -> List[float]:
    """Label-free edges of ten equal-count bands of a fitting-row score: e_i = the ceil(i n / 10)-th smallest value,
    i = 1..9 (observed values, so a cut never splits a tie)."""
    v = np.sort(np.asarray(values, float))
    require(len(v) >= SCORE_BANDS and np.isfinite(v).all(), "band edges need finite fitting scores")
    return [float(v[int(np.ceil(i * len(v) / SCORE_BANDS)) - 1]) for i in range(1, SCORE_BANDS)]


def score_predicate_names() -> List[str]:
    return [f"{f}_gt_b{i}" for f, _ in SCORE_FAMILIES for i in range(1, SCORE_BANDS)] + \
        ["mlp_vote", "xgb_vote", "disagree"]


def score_predicates(table: pd.DataFrame, edges: Mapping[str, List[float]]) -> pd.DataFrame:
    """The binary score evidence the RF arbiter reads (the RF machinery accepts binary inputs only): per upstream
    probability, nine cumulative band indicators (score > e_i: ordinal, so a split is a threshold on the score), the
    two producers' native votes and their disagreement."""
    require({S1, S3, F1, F3} <= set(table.columns), "the table lacks an upstream column")
    cols = {}
    for f, c in SCORE_FAMILIES:
        s = table[c].to_numpy(float)
        require(np.isfinite(s).all(), f"non-finite {c}")
        for i, e in enumerate(edges[f], start=1):
            cols[f"{f}_gt_b{i}"] = (s > e).astype(np.int8)
    v1, v3 = table[F1].to_numpy().astype(bool), table[F3].to_numpy().astype(bool)
    cols.update(mlp_vote=v1.astype(np.int8), xgb_vote=v3.astype(np.int8), disagree=(v1 != v3).astype(np.int8))
    return pd.DataFrame(cols, index=table.index)[score_predicate_names()]


def arbiter_frame(bins: pd.DataFrame, table: pd.DataFrame, edges: Mapping[str, List[float]]) -> pd.DataFrame:
    """The arbiter's inputs: the 29 ordered router bins (direct feature evidence) and the 21 binary score predicates
    (score evidence), rows aligned by id."""
    from shared.stage2.binning import RF_FEATURES_BINARY
    require(bins.index.equals(table.index), "bins and upstream table are not aligned")
    X = pd.concat([bins[list(RF_FEATURES_BINARY)].astype(np.int8), score_predicates(table, edges)], axis=1)
    require(not X.columns.duplicated().any(), "duplicate arbiter columns")
    return X


def a0_config(base_cfg, floors):
    """The PR 37 frozen RF configuration (two_pass, nested_t1, the forest profile) with only the two floors set to
    the OPAQUE floors; every other inherited constraint (leakage-rate cap, band supports, recall denominator) is
    kept."""
    c = replace(base_cfg.constraints, min_precision_not_subscribe=float(_q(floors["npv"])),
                min_precision_subscribe=float(_q(floors["precision"])))
    return replace(base_cfg, constraints=c, verbose=False, validate_nested=False)


def _sweep_summary(res, kind: str, constraints) -> Dict[str, Any]:
    """A solver result without its sweep: the chosen band and, from the sweep, how many realisable bands each
    constraint rejected and the closest bands (rejection diagnostics)."""
    out = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in res.to_dict().items()}
    sw = getattr(res, "sweep", None)
    if sw is None or not len(sw):
        return out
    bind = sw["binding"].astype(str)
    out["bands"] = int(len(sw))
    out["feasible_bands"] = int(sw["feasible"].sum())
    out["rejected_by"] = {k: int(bind.str.contains(k).sum()) for k in sorted({x for b in bind for x in b.split(",")
                                                                              if x})}
    if kind == "pass1":
        sup = sw[sw["band_size"] >= constraints.min_band_support_pass1]
        out["best_npv_supported"] = None if not len(sup) else float(sup["npv"].max())
        ok = sw[sw["npv"] >= constraints.min_precision_not_subscribe]
        out["largest_npv_band"] = None if not len(ok) else dict(
            band_size=int(ok["band_size"].max()),
            leakage_rate=float(ok.loc[ok["band_size"].idxmax(), "leakage_rate"]))
    else:
        sup = sw[sw["band_size"] >= constraints.min_band_support_pass2]
        out["best_precision_supported"] = None if not len(sup) else float(sup["precision"].max())
        ok = sw[sw["precision"] >= constraints.min_precision_subscribe]
        out["largest_precision_band"] = None if not len(ok) else int(ok["band_size"].max())
    return out


class RecordingSolver(ThresholdSolver):
    """``ThresholdSolver`` unchanged, keeping a compact record of every solve (global t1, each nested t1_j, t2)."""

    def __init__(self, constraints):
        super().__init__(constraints, verbose=False)
        self.log: List[Dict[str, Any]] = []

    def solve_pass1(self, proba, y, keep_sweep: bool = True):
        res = super().solve_pass1(proba, y, keep_sweep=True)
        nested = sum(e["role"].startswith("t1_nested") for e in self.log)
        role = "t1" if not any(e["role"] == "t1" for e in self.log) else f"t1_nested[{nested}]"
        self.log.append(dict(role=role, **_sweep_summary(res, "pass1", self.constraints)))
        if not keep_sweep:
            res.sweep = None
        return res

    def solve_pass2(self, proba, y, n_positives_global=None, keep_sweep: bool = True):
        res = super().solve_pass2(proba, y, n_positives_global=n_positives_global, keep_sweep=True)
        self.log.append(dict(role="t2", **_sweep_summary(res, "pass2", self.constraints)))
        if not keep_sweep:
            res.sweep = None
        return res


class ArbiterRF(RFRouter):
    """``RFRouter`` unchanged except that its remainder guard records what it checked (a refusal's evidence)."""

    def _check_remainder(self, remainder, y_arr, n_train):
        rem = np.asarray(remainder, bool)
        self.remainder_check_ = dict(rows=int(rem.sum()), positives=int(np.asarray(y_arr)[rem].sum()),
                                     min_size=int(self.config.remainder_min_size), population=int(n_train))
        return super()._check_remainder(remainder, y_arr, n_train)


def fit_a0(X: pd.DataFrame, y, provider, cfg, split_fp: str) -> Dict[str, Any]:
    """One two-pass RF arbiter fit (37 forests when both passes are feasible). A raised fit is classified only from
    its own evidence: ``proven_infeasible`` (the last recorded solve, an exhaustive whole-tie scan, found no feasible
    band, and the fit stopped there), ``population_refused`` (the recorded nested remainder is below the registered
    size or single-class after feasible cuts); anything else is ``failed`` (the fold is incomplete)."""
    y = pd.Series(np.asarray(y).astype(int), index=X.index)
    router = ArbiterRF(cfg)
    router.solver = RecordingSolver(cfg.constraints)
    try:
        with _quiet():
            router.fit(X, y, split_fp, inner_features=provider)
        return dict(outcome="fitted", router=router, solver=router.solver.log,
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
        return dict(outcome=outcome, router=None, solver=log, remainder=chk,
                    infeasible=[e["role"] for e in log if not e.get("feasible", True)],
                    error=f"{type(exc).__name__}: {exc}")


def serving_copy(router) -> Dict[str, Any]:
    """What serves the outer rows: both deployed forests, their cuts and the feature order (plain objects)."""
    return dict(pass1=router.pass1_model_, pass2=router.pass2_model_, features=list(router.feature_names_),
                t1=float(router.thresholds_.t1), t2=float(router.thresholds_.t2))


def a0_fitting_decisions(router) -> Dict[str, np.ndarray]:
    """The fitting-side decisions of a fitted arbiter: its stored inner-OOF Pass 1 scores and nested-remainder Pass 2
    scores cut at the deployed t1 / t2 (``RFRouter.predict_train_oof``; in-sample cut selection)."""
    p1 = np.asarray(router.oof_pass1_proba_, float)
    p2 = np.asarray(router.oof_pass2_proba_, float)
    return decide_a0(p1, p2, float(router.thresholds_.t1), float(router.thresholds_.t2))


def decide_a0(p1, p2, t1: Optional[float], t2: Optional[float]) -> Dict[str, np.ndarray]:
    """Pass 1 issues a negative where p1 < t1; Pass 2 a positive where Pass 1 did not issue and p2 > t2 (NaN: the
    row was never scored by Pass 2); every other row abstains (band_uncertain). No arbiter: every row abstains."""
    p1 = np.asarray(p1, float)
    n = len(p1)
    if t1 is None or t2 is None:
        path = np.zeros(n, np.int8)
    else:
        p2 = np.asarray(p2, float)
        neg = p1 < t1
        pos = ~neg & (np.where(np.isnan(p2), -np.inf, p2) > t2)
        path = np.where(neg, A0_PATH["pass1"], np.where(pos, A0_PATH["pass2"], A0_PATH["abstain"])).astype(np.int8)
    action = np.where(path == A0_PATH["pass1"], 0, np.where(path == A0_PATH["pass2"], 1, ABSTAIN)).astype(np.int8)
    reason = np.where(action == ABSTAIN, REASONS["band_uncertain"], REASONS["none"]).astype(np.int8)
    return dict(path=path, action=action, reason=reason)


def a0_components(path) -> Dict[str, np.ndarray]:
    path = np.asarray(path)
    return dict(pass1=np.where(path == A0_PATH["pass1"], 0, ABSTAIN).astype(np.int8),
                pass2=np.where(path == A0_PATH["pass2"], 1, ABSTAIN).astype(np.int8),
                joint=np.where(path == A0_PATH["pass1"], 0, np.where(path == A0_PATH["pass2"], 1, ABSTAIN)
                               ).astype(np.int8))


def lock_a0(fit_outcome: str, y, decisions: Optional[Mapping[str, np.ndarray]], floors) -> Dict[str, Any]:
    """The A0 lock: one candidate (both bands) per fold. Locked when its fitting actions meet every floor exactly with
    coverage >= 1/2 and >= 20 retained rows of each class; a proven-infeasible or refused fit, or a fitted one missing
    a requirement, leaves the fold infeasible (determinate); a failed fit leaves it incomplete."""
    y = np.asarray(y).astype(int)
    if fit_outcome == "failed":
        return dict(status="incomplete", reason="the arbiter fit failed")
    if fit_outcome != "fitted":
        return dict(status="infeasible", reason=fit_outcome, points={}, missed=[])
    comp = a0_components(decisions["path"])
    pts = {c: point(counts(y, a)) for c, a in comp.items()}
    ok, missed = feasible(pts["joint"], floors)
    return dict(status="locked" if ok else "infeasible", reason=None if ok else "joint fitting actions miss "
                + ", ".join(missed), points=pts, missed=missed)


def importances(serving: Mapping[str, Any]) -> Dict[str, Any]:
    """Impurity importances of the deployed forests, and the share carried by the upstream probabilities (evidence
    the arbiter consumes them; a descriptive, non-causal summary)."""
    out = {}
    cols = list(serving["features"])
    for name in ("pass1", "pass2"):
        model = serving[name]
        clf = model.named_steps["clf"] if hasattr(model, "named_steps") else model
        imp = np.asarray(clf.feature_importances_, float)
        require(len(imp) == len(cols), "importance length")
        score_cols = [c for c in score_predicate_names() if c in cols]
        out[name] = dict(score_share=float(sum(imp[cols.index(c)] for c in score_cols)),
                         families={f: float(sum(imp[cols.index(c)] for c in score_cols if c.startswith(f + "_")))
                                   for f in ("mlp", "xgb")},
                         agreement=float(sum(imp[cols.index(c)] for c in ("mlp_vote", "xgb_vote", "disagree")
                                             if c in cols)),
                         top_bins=[[c, float(v)] for c, v in sorted(((c, v) for c, v in zip(cols, imp)
                                                                     if c not in score_cols), key=lambda t: -t[1])[:5]])
    return out


def score_a0(serving: Mapping[str, Any], X: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Outer scores from the serving copy, single-threaded (a fixed summation order, so a replay reproduces them
    exactly): p1 for every row, p2 for the rows Pass 1 does not issue."""
    for model in (serving["pass1"], serving["pass2"]):
        model.set_params(**({"clf__n_jobs": 1} if hasattr(model, "named_steps") else {"n_jobs": 1}))
    require(set(serving["features"]) <= set(X.columns), "outer frame lacks an arbiter feature")
    Xa = X[list(serving["features"])]
    t1, t2 = float(serving["t1"]), float(serving["t2"])
    p1 = ForestTrainer.positive_proba(serving["pass1"], Xa)
    p2 = np.full(len(Xa), np.nan)
    rem = np.flatnonzero(~(p1 < t1))
    if rem.size:
        p2[rem] = ForestTrainer.positive_proba(serving["pass2"], Xa.iloc[rem])
    return dict(p1=p1, p2=p2, t1=t1, t2=t2)
