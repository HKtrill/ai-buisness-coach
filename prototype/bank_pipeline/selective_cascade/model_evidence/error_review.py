"""GLASS: do the observed errors depart from what the calibrated probabilities already predict? (outer rows, descriptive)

The roadmap starts GLASS with authenticated probabilities and allows a contribution-based change only if the error
pattern supports one. The review looks for such a pattern: it compares observed errors with the number the sealed
calibrated EBM probability implies, in total and along simple one-dimensional groupings:

* **By issued class and fold.** For issued positives the expected errors are sum(1 - p), for issued negatives sum(p).
* **Along both scores.** The same tallies in five equal-count groups of the EBM and of the LR probability.
* **By issue path and LR vote.** How far each path's subscribers depart from the EBM's own expectation, and whether LR's
  call explains part of the difference. This describes the paths; it is not evidence of incremental value.
* **Along every contribution axis.** Each additive term of either model is a function of one feature (an interaction term,
  of two). Each axis is split into five equal-count tie-preserving groups inside each fold (three by three for the two
  registered pairs), and the leftover error is tested for heterogeneity across the groups, within each issued class.

**What it cannot show.** These are marginal checks. Agreement within a group of rows does not mean that no further
information separates the errors inside it, and a combination of features can mark an error-prone region that leaves each
feature's own axis balanced. Only the two registered pairs are examined jointly. So a review in which no axis passes finds
no single-axis pattern; it does not establish that feature combinations hold no complementary predictive information.

**Reading.** The pattern supports a contribution-based change only if an axis is heterogeneous at 0.05 / (number of axis
tests) and its most deviant group departs in the same direction in at least four of the five folds (the registered fold
rule). The reading is not a registration: it was written after an exploratory look at the same rows (total chi-square
statistics per axis, and the LR-vote strata of the issue paths). The review selects nothing and opens nothing: a rule
could be learned only on fitting rows, where the registered E3 and feature-region screens (registry records 10-12) and
the EBM-reference band diagnostic were negative.

Zero fits. The rows are the 32,033 common outer rows. Their labels were already used by the Commit 2 and 3 evaluations;
they are read from the Commit 2 comparator-curve seal."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

from . import dependencies as D
from .dependencies import require

GROUPS, PAIR_GROUPS = 5, 3
ALPHA = .05
SAME_SIGN = 4                                            # of five folds
CLASSES = {1: "issued positive", 0: "issued negative"}


def tally(y, p, mask, issued: int) -> Dict[str, Any]:
    """Observed errors of the rows issued as ``issued`` against the number their calibrated probabilities imply."""
    m = np.asarray(mask, bool)
    q = (1.0 - np.asarray(p, float)[m]) if issued == 1 else np.asarray(p, float)[m]
    seen, expected, var = int((np.asarray(y)[m] != issued).sum()), float(q.sum()), float((q * (1 - q)).sum())
    return dict(rows=int(m.sum()), observed=seen, expected=expected, ratio=seen / expected if expected else None,
                z=(seen - expected) / var ** .5 if var else None)


def by_fold(y, p, mask, issued: int, fold) -> Dict[str, Any]:
    f = np.asarray(fold)
    folds = {str(k): tally(y, p, np.asarray(mask, bool) & (f == k), issued) for k in D.FOLDS}
    over = sum(t["observed"] > t["expected"] for t in folds.values())
    return dict(pooled=tally(y, p, mask, issued), folds=folds, folds_above=over)


def paths(y, p, path, lr_flag, fold, codes: Mapping[str, int]) -> Dict[str, Any]:
    """Subscribers of every issue path (abstentions included) against the EBM's expectation, whole and by LR vote."""
    path, lv = np.asarray(path), np.asarray(lr_flag, bool)
    out = {}
    for name, code in codes.items():
        m = path == code
        if m.any():                                      # observed "errors" of issued class 0 are the subscribers
            out[name] = dict(by_fold(y, p, m, 0, fold), lr_positive=by_fold(y, p, m & lv, 0, fold),
                             lr_negative=by_fold(y, p, m & ~lv, 0, fold))
    return out


def bands(y, p, action, fold, scores: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    """The errors of each issued class along each score: equal-count groups inside every fold, pooled (no test)."""
    out: Dict[str, Any] = {}
    for name, s in scores.items():
        s, out[name] = np.asarray(s, float), {}
        for c, label in CLASSES.items():
            g = _groups((s,), action == c, fold)
            groups = [dict(tally(y, p, g == i, c), low=float(s[g == i].min()), high=float(s[g == i].max()))
                      for i in np.unique(g[g >= 0])]
            out[name][label] = sorted(groups, key=lambda t: t["low"])                 # from the lowest scores up
    return out


# =========================================================================== contribution axes
def axes(lr_features, ebm_features) -> Dict[str, Tuple[np.ndarray, ...]]:
    """Every additive term's inputs: three LR features, thirteen EBM features and the two registered EBM pairs."""
    from corrected_cascade.stage3 import FIXED_TWO
    from shared.features.schemas import STAGE1_FEATURES, STAGE3_FEATURES
    a, b = np.asarray(lr_features, float), np.asarray(ebm_features, float)
    require(a.shape[1] == len(STAGE1_FEATURES) and b.shape[1] == len(STAGE3_FEATURES), "axes: feature counts")
    out = {f"LR {n}": (a[:, i],) for i, n in enumerate(STAGE1_FEATURES)}
    out.update({f"EBM {n}": (b[:, i],) for i, n in enumerate(STAGE3_FEATURES)})
    out.update({f"EBM {u} x {v}": (b[:, STAGE3_FEATURES.index(u)], b[:, STAGE3_FEATURES.index(v)]) for u, v in FIXED_TWO})
    return out


def _groups(values: Sequence[np.ndarray], mask, fold) -> np.ndarray:
    """Group of every selected row (-1 elsewhere): equal-count, tie-preserving, formed inside each fold."""
    from feature_research.stage_value import groups_by_count
    n = GROUPS if len(values) == 1 else PAIR_GROUPS
    g = np.full(len(mask), -1, np.int64)
    for k in D.FOLDS:
        i = np.flatnonzero(mask & (np.asarray(fold) == k))
        if len(i):
            code = np.zeros(len(i), np.int64)
            for v in values:
                code = code * n + np.asarray(groups_by_count(np.asarray(v, float)[i], n), np.int64)
            g[i] = code
    return g


def axis_test(y, p, mask, issued: int, fold, values: Sequence[np.ndarray]) -> Dict[str, Any]:
    """Heterogeneity of (observed - expected) errors across an axis's groups within one issued class. The class's
    overall excess is removed: it is tested on its own (``by_fold``)."""
    from scipy.stats import chi2
    y, p, mask, fold = np.asarray(y), np.asarray(p, float), np.asarray(mask, bool), np.asarray(fold)
    q = (1.0 - p) if issued == 1 else p
    excess, var = (y != issued).astype(float) - q, q * (1 - q)
    g = _groups(values, mask, fold)
    ids = [i for i in np.unique(g[mask]) if var[g == i].sum() > 0]
    e, v = np.array([excess[g == i].sum() for i in ids]), np.array([var[g == i].sum() for i in ids])
    if len(ids) < 2:
        return dict(groups=len(ids), statistic=0.0, p_value=1.0, deviant=None, same_sign=0)
    stat = float((e ** 2 / v).sum() - e.sum() ** 2 / v.sum())
    rest = e - v * e.sum() / v.sum()                     # each group's excess beyond the class's overall excess
    j = int(np.argmax(np.abs(rest) / np.sqrt(v)))
    m = g == ids[j]
    signs = [np.sign(excess[m & (fold == k)].sum() - var[m & (fold == k)].sum() * e.sum() / v.sum()) for k in D.FOLDS]
    return dict(groups=len(ids), statistic=stat, p_value=float(chi2.sf(stat, len(ids) - 1)),
                deviant=dict(rows=int(m.sum()), observed=int((y[m] != issued).sum()), expected=float(q[m].sum())),
                same_sign=int(sum(s == np.sign(rest[j]) for s in signs)))


def axis_review(y, p, action, fold, lr_features, ebm_features) -> Dict[str, Any]:
    """Every axis test of both issued classes, the smallest p-value and the axes that pass the reading above."""
    ax, action = axes(lr_features, ebm_features), np.asarray(action)
    tests = [dict(axis=name, issued=c, **axis_test(y, p, action == c, c, fold, v)) for c in CLASSES for name, v in ax.items()]
    level = ALPHA / len(tests)
    passing = [dict(axis=t["axis"], issued=t["issued"]) for t in tests if t["p_value"] <= level and t["same_sign"] >= SAME_SIGN]
    return dict(tests=len(tests), level=level, smallest=min(tests, key=lambda t: t["p_value"]), passing=passing, all=tests)


def review(y, p, lr_p, lr_flag, action, path, fold, codes: Mapping[str, int], lr_features=None, ebm_features=None
           ) -> Dict[str, Any]:
    """The full review of one policy (axis tests only when the features are given)."""
    action = np.asarray(action)
    out = dict(classes={CLASSES[c]: by_fold(y, p, action == c, c, fold) for c in CLASSES},
               scores=bands(y, p, action, fold, {"EBM probability": p, "LR probability": lr_p}),
               paths=paths(y, p, path, lr_flag, fold, codes))
    if lr_features is not None:
        out["axes"] = axis_review(y, p, action, fold, lr_features, ebm_features)
        out["supports_contribution_change"] = bool(out["axes"]["passing"])
    return out


# =========================================================================== sealed inputs
def _outer_node(policy: str) -> Dict[str, np.ndarray]:
    """The outer actions and traces an executed policy's run stored, authenticated by its tracked receipt."""
    from pathlib import PurePosixPath
    from corrected_cascade.store import NodeStore
    from feature_research import research_records as records
    from .. import contract as K
    p = D.POLICIES[policy]
    run = PurePosixPath(p.run)
    store = NodeStore(K.ROOT / run.parent, run.name)
    node = p.outer[len("node_"):]
    receipt = records.read_run_record(run.name, p.outer, root=K.ROOT / run.parent)
    return store.load_arrays(node, receipt["contract_sha256"])


def outer_labels() -> Dict[str, np.ndarray]:
    """Rows, folds and released labels of the common outer rows, from the Commit 2 comparator-curve seal."""
    from .. import comparators as C
    from .. import curves as CV
    return CV.bind(C.SEAL_RUN, content_sha256=C.SEAL_CONTENT, only=("rows", "y", "fold"))["arrays"]


def outer_features(rows, fold, population=None) -> Tuple[np.ndarray, np.ndarray]:
    """Both models' features of the outer rows, rebuilt from the tracked CSV: each outer block through the as-of engineers
    of its own training pool, whose reference must be the one PR 47 Step 2A recorded."""
    from corrected_cascade import execution as EX
    from corrected_cascade import graph as G
    from corrected_cascade.preflight import STEP2A_CONTENT, STEP2A_RUN
    from corrected_stage4 import step4a as S
    from feature_research import research_records as records
    from shared.features.fitting import FittingPool
    pop = population if population is not None else EX.training_population()
    asof = records.read_run_record(STEP2A_RUN, "asof_features", root=S.default_root())
    require(asof["content_sha256"] == STEP2A_CONTENT, "the PR 47 Step 2A feature record is not the accepted one")
    rows, fold = np.asarray(rows, np.int64), np.asarray(fold).astype(int)
    one, three = np.full((len(rows), 3), np.nan), np.full((len(rows), 13), np.nan)
    for k in D.FOLDS:
        m = G.contexts("excluded_block")[f"outer_{k}"].mask(pop.fold)
        pool = FittingPool(pop.X.loc[m], pop.y.loc[m], timeline=pop.timeline)
        want = asof["availability"]["contexts"][f"outer_{k}"]["reference"]["sha256"]
        require(pool.reference.digest() == want, f"outer_{k}: the pool reference differs from PR 47 Step 2A")
        at = fold == k
        X = pop.X.loc[rows[at]]
        one[at] = pool.stage1_engineer()().fit(pool.X_fit, pool.y_fit).transform(X).to_numpy(float)
        three[at] = pool.stage3_pipeline()().fit(pool.X_fit, pool.y_fit).transform(X).to_numpy(float)
    require(np.isfinite(one).all() and np.isfinite(three).all(), "outer features: rows without features")
    return one, three


def producer_features(folder, rows, fold) -> Tuple[np.ndarray, np.ndarray]:
    """The features the five outer producers actually read, from the arrays a full replay wrote (``replay --out``)."""
    from pathlib import Path
    rows, fold = np.asarray(rows, np.int64), np.asarray(fold).astype(int)
    one, three = np.full((len(rows), 3), np.nan), np.full((len(rows), 13), np.nan)
    for k in D.FOLDS:
        name, at = f"outer_{k}.glass.score_b{k}", np.flatnonzero(fold == k)
        with np.load(Path(folder) / f"outer_{k}.npz", allow_pickle=False) as z:
            theirs = {c: z[f"{name}/{c}"] for c in ("rows", "lr_features", "ebm_features")}
        order = np.argsort(theirs["rows"])
        require(np.array_equal(theirs["rows"][order], np.sort(rows[at])), f"outer_{k}: the replayed rows differ")
        where = order[np.searchsorted(theirs["rows"][order], rows[at])]
        one[at], three[at] = theirs["lr_features"][where], theirs["ebm_features"][where]
    return one, three


def run(policies: Sequence[str] = ("GLASS-A0", "R-1"), traces=None) -> Dict[str, Any]:
    """The review of the GLASS reference policy, and the issue paths of the R-1 diagnostic beside it. ``traces``: a replay
    folder; the features rebuilt from the tracked CSV must then equal the ones the producers read."""
    from .. import glass_a0 as A
    labels = outer_labels()
    rows, y, fold = labels["rows"], np.asarray(labels["y"]).astype(int), np.asarray(labels["fold"]).astype(int)
    require(len(rows) == 32033 and len(np.unique(rows)) == len(rows), "unexpected common outer rows")
    features = outer_features(rows, fold)
    if traces is not None:
        require(all(np.array_equal(x, z) for x, z in zip(features, producer_features(traces, rows, fold))),
                "the features rebuilt from the CSV are not the ones the producers read")
    out = {}
    for name in policies:
        a = _outer_node(name)
        require(np.array_equal(a["rows"], rows) and np.array_equal(np.asarray(a["fold"]).astype(int), fold),
                f"{name}: the outer rows are not the seal's")
        first = name == policies[0]
        out[name] = review(y, a["trace.ebm_p"], a["trace.lr_p"], a["trace.lr_flag"], a["trace.action"], a["trace.path"],
                           fold, A.PATH, *(features if first else ()))
    return dict(kind="pr48_step4b_error_review", fits=0, rows=int(len(rows)), subscribers=int(y.sum()),
                reference=policies[0], features_equal_the_producers=traces is not None, policies=out)
