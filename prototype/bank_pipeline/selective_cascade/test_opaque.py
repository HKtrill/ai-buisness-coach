"""PR 48 Commit 3, Step 3A: targeted checks of OPAQUE-B0 and OPAQUE-A0 on small deterministic fixtures (joint
eligibility, certainty levels, whole ties, the integrated lock, nested remainders, label invariance, traces) and of
their shared runner (registration, seal binding, the shared ledger, estimator ceilings, recovery, verification and
the scoring guards). Lightweight real XGBoost and random-forest fits on synthetic data; no authoritative input is read
or written. Kept beside the package, outside the hashed tests/ root."""
import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from selective_cascade import a0 as R
from selective_cascade import contract as K
from selective_cascade import curves as CV
from selective_cascade import opaque as O
from selective_cascade import opaque_run as P

FLOORS = dict(precision=0.45, npv=0.952, effective_recall=0.52)
SMALL = dict(learning_rate=0.2, max_depth=2, min_child_weight=2.0, n_estimators=25, reg_alpha=0.01, reg_lambda=1.0,
             subsample=1.0)


# =========================================================================== OPAQUE-B0: joint table and levels
def test_joint_table_issues_only_the_unique_eligible_action():
    hp = np.array([.9, .9, .1, .1, .5, .5])
    hn = np.array([.1, .9, .9, .1, .5, .49])
    d = O.decide_b0(hp, hn, .5, .5)
    assert d["state"].tolist() == [1, 3, 2, 0, 3, 1]
    assert d["action"].tolist() == [1, -1, 0, -1, -1, 1]
    r = O.REASONS
    assert d["reason"].tolist() == [0, r["eligibility_both"], 0, r["eligibility_neither"], r["eligibility_both"], 0]
    assert O.decide_b0(np.array([.99]), np.array([.51]), .5, .5)["action"].tolist() == [-1]   # no score comparison
    assert O.decide_b0(hp, hn, None, .5)["action"].tolist() == [-1, 0, 0, -1, 0, -1]          # a head without a cut
    comp = O.component_actions(d["state"])
    assert comp["positive_head"].tolist() == [1, 1, -1, -1, 1, 1]
    assert comp["negative_head"].tolist() == [-1, 0, 0, -1, 0, -1]
    assert np.array_equal(comp["joint"], d["action"])


def test_certainty_levels_keep_whole_ties_and_exact_boundaries():
    s = np.r_[np.full(20, .9), np.full(10, .5), np.full(30, .1)]
    g = np.r_[np.ones(9), np.zeros(11), np.ones(4), np.zeros(6), np.zeros(30)].astype(bool)
    lv = O.head_levels(s, g, .45)
    assert [(v["level"], v["issued"], v["good"]) for v in lv["levels"]] == [(450, 20, 9)]   # 9/20 = 0.45 exactly
    assert lv["levels"][0]["cut"] == .9                                                   # the tie group stays whole
    g2 = g.copy()
    g2[0] = False                                                                          # 8/20 misses 0.45
    assert not O.head_levels(s, g2, .45)["attainable"]
    s3 = np.r_[np.full(5, .8), np.full(95, .2)]
    g3 = np.r_[np.ones(5), np.r_[np.ones(4), np.zeros(91)]].astype(bool)
    lv3 = O.head_levels(s3, g3, .45)
    assert {v["issued"] for v in lv3["levels"]} == {5} and lv3["levels"][-1]["level"] == 1000
    with pytest.raises(K.ContractError):
        O.head_levels(s, g, .4505)                                                         # not in thousandths


def test_joint_grid_counts_equal_direct_counting():
    rng = np.random.default_rng(0)
    n = 900
    y = (rng.random(n) < .15).astype(int)
    sp = np.round(np.clip(.2 + .5 * y + rng.normal(0, .2, n), 0, 1), 2)
    sn = np.round(np.clip(.8 - .5 * y + rng.normal(0, .2, n), 0, 1), 2)
    cp, cn = np.unique(sp)[::7], np.unique(sn)[::5]
    g = O.joint_grid(sp, sn, y, cp, cn)
    for i in range(len(cp)):
        for j in range(len(cn)):
            c = O.counts(y, O.decide_b0(sp, sn, cp[i], cn[j])["action"])
            assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (g["tp"][i, j], g["fp"][i, j], g["fn"][i, j], g["tn"][i, j])


def _fold(n_pos_only, n_neg_only, n_both_pos, n_both_neg, n_neither_pos=0, n_neither_neg=0, pos_only_pos=None,
          neg_only_pos=0):
    """A handmade fitting fold: blocks of rows with fixed head scores (1 = above the floor-level cut)."""
    sp, sn, y = [], [], []
    pp = n_pos_only if pos_only_pos is None else pos_only_pos
    for cnt, a, b, pos in ((n_pos_only, .9, .1, pp), (n_neg_only, .1, .9, neg_only_pos),
                           (n_both_pos + n_both_neg, .9, .9, n_both_pos), (n_neither_pos + n_neither_neg, .1, .1,
                                                                           n_neither_pos)):
        sp += [a] * cnt
        sn += [b] * cnt
        y += [1] * pos + [0] * (cnt - pos)
    return np.array(sp), np.array(sn), np.array(y)


def test_the_lock_evaluates_joint_actions_after_conflicts():
    # Each head's candidate set meets its own floor individually (positive: 55 / 100; negative: 895 / 920); the
    # joint policy removes the 20 conflicting rows, which moves both ratios, and the lock reads the joint values.
    sp, sn, y = _fold(80, 900, 5, 15, pos_only_pos=50, neg_only_pos=20, n_neither_pos=5, n_neither_neg=5)
    lock = O.lock_b0(sp, sn, y, FLOORS)
    assert lock["status"] == "locked" and lock["cut_positive"] == .9 and lock["cut_negative"] == .9
    fit = O.b0_fitting(sp, sn, y, lock)
    pts = fit["points"]
    assert pts["positive_head"]["precision"] == pytest.approx(.55) and pts["joint"]["precision"] == pytest.approx(.625)
    assert pts["negative_head"]["npv"] == pytest.approx(895 / 920) and pts["joint"]["npv"] == pytest.approx(880 / 900)
    assert fit["states"]["both"] == dict(rows=20, positives=5)
    assert fit["states"]["neither"] == dict(rows=10, positives=5)
    assert pts["joint"]["effective_recall"] == pytest.approx(50 / 80)     # abstained subscribers stay in the recall
    # conflicts can also break a floor: each head alone meets its floor, the joint policy loses recall (25 / 70)
    sp2, sn2, y2 = _fold(30, 900, 30, 10, pos_only_pos=25, neg_only_pos=15)
    lock2 = O.lock_b0(sp2, sn2, y2, FLOORS)
    assert lock2["status"] == "infeasible" and lock2["failing"]["effective_recall"] >= 1
    assert lock2["heads"]["positive"]["floor_set"] is not None and lock2["heads"]["negative"]["floor_set"] is not None
    assert lock2["traced"] == dict(cut_positive=.9, cut_negative=.9)       # the descriptive floor-level pair
    assert O.b0_fitting(sp2, sn2, y2, lock2)["points"]["positive_head"]["effective_recall"] > .52


def test_lock_support_coverage_and_tie_breaks():
    sp, sn, y = _fold(30, 40, 0, 0, pos_only_pos=19, neg_only_pos=0)     # 19 retained subscribers < 20
    lock = O.lock_b0(sp, sn, y, FLOORS)
    assert lock["status"] == "infeasible" and lock["failing"]["support"] >= 1
    # two candidate positive cuts with equal coverage: the lock prefers fewer FP + 2 FN, then more TP, then the higher
    # cuts; here a lower positive cut adds rows that are already negative-eligible (conflicts): coverage ties
    sp = np.r_[np.full(60, .9), np.full(10, .6), np.full(400, .1)]
    sn = np.r_[np.full(60, .1), np.full(10, .9), np.full(400, .9)]
    y = np.r_[np.ones(40), np.zeros(20), np.zeros(10), np.zeros(398), np.ones(2)].astype(int)
    lock = O.lock_b0(sp, sn, y, FLOORS)
    assert lock["status"] == "locked" and lock["cut_positive"] == .9          # the .6 cut only adds conflicts
    assert lock["feasible"] >= 1 and lock["candidates"] >= lock["feasible"]


def test_heads_are_one_sided_and_inner_oof_is_label_invariant_given_the_plan_and_parameters():
    """Conditional on the inner plan and the hyperparameters (fixed inputs here, as in the registered run), flipping
    every label of inner fold 1 leaves fold 1's inner-OOF scores unchanged: no booster that scores a row was fitted on
    its label. In the registered run both inputs are fixed historical selections that read every fitting label (the
    stratified PR 47 inner plan; each fold's PR 47 Meta winner, chosen by mean inner F2 over all three inner folds),
    so a row's label can still reach its own score through them; this test does not show otherwise."""
    rng = np.random.default_rng(1)
    n = 1500
    y = (rng.random(n) < .15).astype(int)
    Z = pd.DataFrame({O.S1: np.clip(.1 + .4 * y + rng.normal(0, .2, n), 0, 1),
                      O.S3: np.clip(.1 + .4 * y + rng.normal(0, .2, n), 0, 1)}, index=np.arange(n) + 5000)
    inner = np.tile([0, 1, 2], n // 3)
    wp, wn = O.head_weights(y, "positive", FLOORS), O.head_weights(y, "negative", FLOORS)
    assert wp[y == 1][0] / wp[y == 0][0] == pytest.approx(.55 / .45)
    assert wn[y == 1][0] / wn[y == 0][0] == pytest.approx(.952 / .048)    # subscribers ~20x in the negative head
    assert wp.mean() == pytest.approx(1) and wn.mean() == pytest.approx(1)
    fit = O.fit_heads(Z, y, inner, SMALL, FLOORS)
    y2 = y.copy()
    y2[inner == 1] = 1 - y2[inner == 1]                                   # every label of inner fold 1 flipped
    fit2 = O.fit_heads(Z, y2, inner, SMALL, FLOORS)
    for h in O.HEADS:
        assert np.array_equal(fit["oof"][h][inner == 1], fit2["oof"][h][inner == 1])
        assert not np.array_equal(fit["oof"][h][inner == 0], fit2["oof"][h][inner == 0])
    # equal weights collapse the two heads into one ranking (an exact mirror); the registered weights do not
    eq = dict(precision=.5, npv=.5, effective_recall=.52)
    mirror = O.fit_heads(Z, y, inner, SMALL, eq)
    assert np.allclose(mirror["oof"]["positive"] + mirror["oof"]["negative"], 1, atol=1e-6)
    lock = O.lock_b0(fit["oof"]["positive"], fit["oof"]["negative"], y, dict(FLOORS, effective_recall=.3))
    d = O.decide_b0(fit["oof"]["positive"], fit["oof"]["negative"], lock["traced"]["cut_positive"],
                    lock["traced"]["cut_negative"])
    diff = O.differentiation(fit["oof"]["positive"], fit["oof"]["negative"], d["eligible_positive"],
                             d["eligible_negative"])
    assert -1 <= diff["spearman_positive_vs_negated_negative"] <= 1
    assert not np.allclose(fit["oof"]["positive"] + fit["oof"]["negative"], 1, atol=1e-3)


# =========================================================================== OPAQUE-A0
def test_a0_bands_and_components():
    p1 = np.array([.1, .2, .5, .6, .6, np.nan])
    p2 = np.array([np.nan, np.nan, .7, .4, .55, .9])
    d = O.decide_a0(p1, p2, .3, .55)
    assert d["path"].tolist() == [1, 1, 2, 0, 0, 2]                      # strict p1 < t1, strict p2 > t2
    assert d["action"].tolist() == [0, 0, 1, -1, -1, 1]
    assert set(d["reason"][d["action"] == -1].tolist()) == {O.REASONS["band_uncertain"]}
    assert O.decide_a0(p1, p2, None, None)["action"].tolist() == [-1] * 6
    c = O.a0_components(d["path"])
    assert c["pass1"].tolist() == [0, 0, -1, -1, -1, -1] and c["pass2"].tolist() == [-1, -1, 1, -1, -1, 1]


def test_score_predicates_are_binary_label_free_and_tie_preserving():
    t = pd.DataFrame({O.S1: np.r_[np.full(30, .2), np.linspace(.3, .9, 70)], O.S3: np.linspace(0, 1, 100),
                      O.F1: np.r_[np.zeros(50), np.ones(50)].astype(bool),
                      O.F3: np.r_[np.zeros(40), np.ones(60)].astype(bool)}, index=np.arange(100))
    e = {f: O.band_edges(t[c]) for f, c in O.SCORE_FAMILIES}
    assert e["mlp"][:2] == [.2, .2] and len(e["xgb"]) == 9
    P_ = O.score_predicates(t, e)
    assert list(P_.columns) == O.score_predicate_names() and P_.isin([0, 1]).all().all()
    assert P_["mlp_gt_b1"].iloc[:30].sum() == 0                          # the tie group falls on one side
    assert P_["disagree"].sum() == 10


def _a0_world(noise=.25, n_estimators=10, remainder_min_size=100, seed=4):
    from corrected_cascade import stage2
    from sklearn.model_selection import StratifiedKFold
    from tests.support import corrected_world as W
    X, y, T = W.population(rows_per_day=60)
    blocks = np.full(len(y), -1)
    for b, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        blocks[va] = b
    yy, rng = y.to_numpy(), np.random.default_rng(seed)
    s1 = np.clip(.10 + .45 * yy + rng.normal(0, noise, len(yy)), 0, 1)
    s3 = np.round(np.clip(.08 + .50 * yy + rng.normal(0, noise, len(yy)), 0, 1), 3)
    tab = pd.DataFrame({O.S1: s1, O.S3: s3, O.F1: s1 >= .3, O.F3: s3 >= .3, O.BLOCK: blocks}, index=X.index)
    base = stage2.settings().rf_config_factory()
    cfg = O.a0_config(dataclasses.replace(base, rf_params=dict(base.rf_params, n_estimators=n_estimators),
                                          remainder_min_size=remainder_min_size), FLOORS)
    return X, y, T, blocks, tab, cfg


@pytest.fixture(scope="module")
def a0_world():
    return _a0_world()


def _a0_prep(world, k=0, swap=None):
    """Fold k's A0 inputs; ``swap``: Stage 4 fitting-row positions of equally many subscribers and non-subscribers
    whose labels are exchanged (in the pool too: same class counts, different rows)."""
    from shared.features.fitting import FittingPool
    X, y, T, blocks, tab, cfg = world
    yp = y.loc[blocks != k].copy()
    F = X.index[blocks != k]
    if swap is not None:
        Fpool = FittingPool(X.loc[blocks != k], yp, timeline=T).X_fit.index[3:]
        rows = Fpool[np.asarray(swap)]
        yp.loc[rows] = 1 - yp.loc[rows]
    pool = FittingPool(X.loc[blocks != k], yp, timeline=T)
    F = pool.X_fit.index[3:]
    data = dict(tables={k: dict(fit=tab.loc[F], outer=tab.loc[X.index[blocks == k]])},
                pools={k: pool}, y={k: yp.loc[F].to_numpy()})
    return P.prepare_a0(data, k), cfg


def test_a0_fits_37_forests_on_upstream_evidence_and_consumes_it(a0_world):
    from corrected_cascade import execution as EX
    prep, cfg = _a0_prep(a0_world)
    assert set(O.score_predicate_names()) <= set(prep["X"].columns) and prep["X"].shape[1] == 50
    with EX.Meter() as meter:
        res = O.fit_a0(prep["X"], prep["y"], prep["provider"], cfg, prep["split_fp"])
    assert res["outcome"] == "fitted" and meter.calls.get("forests") == 37 and not meter.calls.get("xgb_fits")
    roles = [e["role"] for e in res["solver"]]
    assert roles == ["t1"] + [f"t1_nested[{j}]" for j in range(5)] + ["t2"]
    router = res["router"]
    assert router.config.constraints.min_precision_not_subscribe == .952
    assert router.config.constraints.min_precision_subscribe == .45
    assert router.config.constraints.max_subscriber_leakage_rate == .15            # inherited constraint kept
    serving = O.serving_copy(router)
    imp = O.importances(serving)
    assert imp["pass1"]["score_share"] > .2                                         # the arbiter reads the scores
    sc = O.score_a0(serving, prep["X"])
    shuffled = prep["X"].copy()
    cols = O.score_predicate_names()
    shuffled[cols] = shuffled[cols].sample(frac=1, random_state=0).to_numpy()
    assert not np.array_equal(O.score_a0(serving, shuffled)["p1"], sc["p1"])
    again = O.score_a0(serving, prep["X"])
    assert np.array_equal(again["p1"], sc["p1"]) and np.array_equal(again["p2"], sc["p2"], equal_nan=True)
    dec = O.a0_fitting_decisions(router)
    assert set(np.unique(dec["path"])) <= {0, 1, 2}
    assert router.inner_feature_pathway_["pathway"] == "pr48_a0_remainder_asof_fold_label_excluded"


def test_a0_nested_remainder_ignores_the_decided_folds_labels_under_unstratified_partitions(a0_world):
    """A diagnostic, NOT the registered configuration: with label-independent (unstratified) partitions, exchanging
    labels inside one Pass 1 OOF fold (in the pool as well) leaves that fold's Pass 1 scores and nested remainder
    membership unchanged. Under the registered stratified partitions the exchange re-draws the partitions (next
    test), so this alone shows invariance only for a label-independent partition."""
    prep, cfg = _a0_prep(a0_world)
    cfg = dataclasses.replace(cfg, stratify_oof=False)
    r1 = O.fit_a0(prep["X"], prep["y"], prep["provider"], cfg, prep["split_fp"])
    assert r1["outcome"] == "fitted"
    fold = np.asarray(r1["router"].oof_pass1_fold_id_)
    j = 2
    pos = np.flatnonzero((fold == j) & (prep["y"] == 1))[:6]
    neg = np.flatnonzero((fold == j) & (prep["y"] == 0))[:6]
    prep2, _ = _a0_prep(a0_world, swap=np.r_[pos, neg])
    assert (prep2["y"][fold == j] != prep["y"][fold == j]).sum() == 12
    assert np.array_equal(prep2["y"][fold != j], prep["y"][fold != j])
    r2 = O.fit_a0(prep2["X"], prep2["y"], prep2["provider"], cfg, prep2["split_fp"])
    assert r2["outcome"] == "fitted"
    assert np.array_equal(np.asarray(r2["router"].oof_pass1_fold_id_), fold)
    rem1, rem2 = np.asarray(r1["router"].remainder_mask_), np.asarray(r2["router"].remainder_mask_)
    assert np.array_equal(rem1[fold == j], rem2[fold == j])
    assert np.allclose(np.asarray(r1["router"].oof_pass1_proba_)[fold == j],
                       np.asarray(r2["router"].oof_pass1_proba_)[fold == j], rtol=0, atol=1e-12)


def _partitions(monkeypatch, recorded=None):
    """Record (``recorded`` None) or replay, in call order, the RF router's realized fold partitions
    (``oof.scorer.make_folds``: the Pass 1 OOF plan, the five nested eligibility plans, the Pass 2 plan). A replayed
    call must have the recorded population size; any other call is drawn as usual."""
    from blackbox_pipeline.models.rf_router.oof import scorer as SC
    original = SC.make_folds
    log = dict(calls=[] if recorded is None else recorded, replayed=[], n=0)

    def record(y, n_splits, random_state, stratify=True):
        f = original(y, n_splits, random_state, stratify)
        log["calls"].append((len(y), f))
        return f

    def replay(y, n_splits, random_state, stratify=True):
        i, log["n"] = log["n"], log["n"] + 1
        if i < len(log["calls"]) and log["calls"][i][0] == len(y):
            log["replayed"].append(i)
            return log["calls"][i][1]
        return original(y, n_splits, random_state, stratify)
    monkeypatch.setattr(SC, "make_folds", record if recorded is None else replay)
    return log


def test_a0_decided_fold_is_label_invariant_given_its_realized_partitions(a0_world, monkeypatch):
    """The registered configuration (stratified partitions). Exchanging six subscribers' and six non-subscribers'
    labels inside one decided Pass 1 OOF fold re-draws the stratified partitions (the inherited PR 37 design: a row's
    fold assignment is a function of the labels, its own included), and so moves the decided fold's scores. With the
    realized Pass 1 and nested eligibility partitions frozen, the decided fold's Pass 1 OOF scores, its cut t1_j and
    its remainder membership are unchanged: conditional on the partitions, no label of the decided fold reaches them
    (other rows' labels still reach their bins: PR 37 F17 L1). The global t1, the other folds' t1_e, Pass 2 and t2
    read every fitting label (in-sample)."""
    prep, cfg = _a0_prep(a0_world)
    assert cfg.stratify_oof and cfg.eligibility == "nested_t1"                     # the registered configuration
    log = _partitions(monkeypatch)
    r1 = O.fit_a0(prep["X"], prep["y"], prep["provider"], cfg, prep["split_fp"])
    assert r1["outcome"] == "fitted" and len(log["calls"]) == 7
    router1 = r1["router"]
    fold = np.asarray(router1.oof_pass1_fold_id_)
    j = 2
    pos = np.flatnonzero((fold == j) & (prep["y"] == 1))[:6]
    neg = np.flatnonzero((fold == j) & (prep["y"] == 0))[:6]
    prep2, _ = _a0_prep(a0_world, swap=np.r_[pos, neg])
    monkeypatch.undo()
    free = O.fit_a0(prep2["X"], prep2["y"], prep2["provider"], cfg, prep2["split_fp"])
    assert not np.array_equal(np.asarray(free["router"].oof_pass1_fold_id_), fold)   # partitions re-drawn
    replay = _partitions(monkeypatch, recorded=log["calls"])
    r2 = O.fit_a0(prep2["X"], prep2["y"], prep2["provider"], cfg, prep2["split_fp"])
    assert r2["outcome"] == "fitted" and replay["replayed"][:6] == list(range(6))
    router2 = r2["router"]
    assert np.array_equal(np.asarray(router2.oof_pass1_fold_id_), fold)
    inj = fold == j
    assert np.allclose(np.asarray(router1.oof_pass1_proba_)[inj], np.asarray(router2.oof_pass1_proba_)[inj],
                       rtol=0, atol=1e-12)
    assert np.array_equal(np.asarray(router1.remainder_mask_)[inj], np.asarray(router2.remainder_mask_)[inj])
    t1j = [np.asarray(router.fit_report_.remainder["eligibility_fold_t1"], float) for router in (router1, router2)]
    # The forests accumulate probabilities in parallel, so two fits can differ in the last bit (about 2.2e-16, seen on
    # Windows); a cut read from those scores inherits it. The tolerance is the one the scores use above, and the other
    # folds must move by more than it, so last-bit noise can neither fail invariance nor count as movement.
    assert abs(t1j[0][j] - t1j[1][j]) <= 1e-12                                      # the decided fold's cut
    assert (np.delete(np.abs(t1j[0] - t1j[1]), j) > 1e-12).any()                    # other folds' cuts move


def test_a0_outcomes_are_classified_from_their_own_evidence(a0_world):
    prep, cfg = _a0_prep(a0_world)
    strict = dataclasses.replace(cfg, constraints=dataclasses.replace(cfg.constraints, min_band_support_pass2=10**6))
    r = O.fit_a0(prep["X"], prep["y"], prep["provider"], strict, prep["split_fp"])
    assert r["outcome"] == "proven_infeasible" and r["infeasible"] == ["t2"] and r["router"] is None
    assert r["solver"][-1]["feasible_bands"] == 0 and r["solver"][-1]["rejected_by"]["support"] == \
        r["solver"][-1]["bands"]
    big = dataclasses.replace(cfg, remainder_min_size=10_000)
    r = O.fit_a0(prep["X"], prep["y"], prep["provider"], big, prep["split_fp"])
    assert r["outcome"] == "population_refused" and r["remainder"]["rows"] < 10_000
    bad = prep["X"].copy()
    bad.iloc[0, 0] = 2                                                     # non-binary input: the RF guard refuses
    r = O.fit_a0(bad, prep["y"], prep["provider"], cfg, prep["split_fp"])
    assert r["outcome"] == "failed"
    assert O.lock_a0("failed", prep["y"], None, FLOORS)["status"] == "incomplete"
    assert O.lock_a0("proven_infeasible", prep["y"], None, FLOORS)["status"] == "infeasible"


# =========================================================================== the shared ledger
BUDGET = dict(configurations={"OPAQUE-B0": 1, "OPAQUE-A0": 1},
              estimators={"OPAQUE-B0": dict(category="xgb_fits", ceiling=60, per_fold=8),
                          "OPAQUE-A0": dict(category="forests", ceiling=200, per_fold=37)},
              seconds=3600, unit_seconds={"OPAQUE-B0": 40, "OPAQUE-A0": 210})


def _store(tmp_path, run_id="c3_20990101_000010"):
    st = P.Store(tmp_path, run_id)
    st.start(seeds={}, plan=dict(budget=BUDGET), code_files=())
    return st


def _charge(st, name, seconds, estimators, outcome="completed", counted=None, allowed=None):
    """One fit attempt as the runner leaves it: its estimator reservation (count 0) before its progress and attempt
    files, its durable count (``counted``; None: no count file at all), then its receipt or failure."""
    contract = dict(kind="fixture", node=name)
    n = (st.attempts(name)[-1] + 1) if st.attempts(name) else 1
    p = P.prototype_of(name)
    cat = P.CATEGORY[p]
    allowed = BUDGET["estimators"][p]["per_fold"] if allowed is None else allowed
    if counted is not None:
        st.count(name, n, cat, allowed, 0)
    st.progress(name, n, 0.0)
    assert st.begin(name, contract, R.node_digest(contract), worker="test") == n
    if counted is not None:
        st.count(name, n, cat, allowed, counted)
    if outcome == "completed":
        st.complete(name, n, R.node_digest(contract), objects={}, arrays={},
                    record=dict(seconds=seconds, estimators=estimators))
    elif outcome == "interrupted":
        st.progress(name, n, seconds)
    elif outcome == "ceiling":
        st.fail(name, n, cause="ceiling", error="x", record=dict(seconds=seconds))
    else:
        st.fail(name, n, cause=outcome, error="x", record=dict(seconds=seconds, estimators=estimators))
    if outcome != "interrupted":
        st.progress(name, n, seconds)


def _raw_count(st, name, n, **fields):
    """An estimator-count file as found on disk (no validation)."""
    body = dict(node=name, attempt=n, category=P.CATEGORY[P.prototype_of(name)], allowed=8, count=0)
    body.update(fields)
    body = {k: v for k, v in body.items() if v is not ...}
    f = st.node_dir(name) / f"estimators_{n}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(body), encoding="utf-8")


def test_shared_ledger_charges_estimators_and_seconds_in_registered_order(tmp_path):
    st = _store(tmp_path)
    led = P.Ledger(st, BUDGET)
    for k in range(5):
        assert led.admit("OPAQUE-B0") is None
        _charge(st, P.fit_node("OPAQUE-B0", k), 30.0, 8, counted=8)
    t = led.totals()
    assert t["prototypes"]["OPAQUE-B0"] == dict(fits=5, estimators=40, seconds=150.0, longest=30.0)
    _charge(st, P.fit_node("OPAQUE-A0", 0), 200.0, 37, counted=37)
    _charge(st, P.fit_node("OPAQUE-A0", 1), 100.0, 37, outcome="interrupted", counted=12)   # 12 reserved
    _charge(st, P.fit_node("OPAQUE-A0", 2), 90.0, 37, outcome="interrupted", counted=0)     # died before forest 1
    _charge(st, P.fit_node("OPAQUE-A0", 3), 50.0, 9, outcome="ceiling", counted=9)         # stopped: its count
    _charge(st, P.fit_node("OPAQUE-A0", 4), 20.0, 4, outcome="exception", counted=4)
    t = led.totals()
    a = t["prototypes"]["OPAQUE-A0"]
    assert a["estimators"] == 37 + 12 + 0 + 9 + 4 and a["fits"] == 5
    assert t["seconds"] == 150 + 200 + 100 + R.HEARTBEAT + 90 + R.HEARTBEAT + 50 + 20
    assert led.totals(upto="OPAQUE-B0")["seconds"] == 150.0                 # B0's accounting never moves with A0
    assert led.exceeded(upto="OPAQUE-B0") is None and led.exceeded() is None
    assert led.admit("OPAQUE-A0") is None                                   # 62 charged + 37 <= 200
    again = P.Ledger(P.Store(tmp_path, st.run_id), BUDGET)
    assert again.totals() == t
    pending = P.fit_node("OPAQUE-B0", 0)                                    # completed: no further reservation
    assert P.Store(tmp_path, st.run_id).counted(pending) == {1: dict(category="xgb_fits", allowed=8, count=8)}


def test_estimator_and_seconds_ceilings_refuse_or_stop(tmp_path):
    st = _store(tmp_path)
    led = P.Ledger(st, BUDGET)
    for k in range(5):
        _charge(st, P.fit_node("OPAQUE-A0", k), 100.0, 37, counted=37)
    assert led.totals()["prototypes"]["OPAQUE-A0"]["estimators"] == 185
    assert led.admit("OPAQUE-A0") is not None                               # a retry would pass 200 forests
    st2 = _store(tmp_path, "c3_20990101_000011")
    for k in range(4):
        _charge(st2, P.fit_node("OPAQUE-B0", k), 900.0, 8, counted=8)
    led2 = P.Ledger(st2, BUDGET)
    assert "seconds" in led2.admit("OPAQUE-B0")                             # 3,600 + 900 expected > 3,600
    _charge(st2, P.fit_node("OPAQUE-B0", 4), 10.0, 61, counted=61)           # a recorded overrun: never clamped
    t = led2.totals(upto="OPAQUE-B0")
    assert t["prototypes"]["OPAQUE-B0"]["estimators"] == 32 + 61
    assert "exceed the 8 it was allowed" in led2.exceeded(upto="OPAQUE-B0")
    assert "exceed the 8" in led2.admit("OPAQUE-B0")
    with pytest.raises(R.CeilingStop):
        P._after(led2, "OPAQUE-B0")


def test_missing_or_inconsistent_evidence_fails_closed(tmp_path):
    st = _store(tmp_path)
    name = P.fit_node("OPAQUE-B0", 0)
    _charge(st, name, 30.0, 8, counted=8)
    (st.node_dir(name) / "attempt_1.json").unlink()
    (st.node_dir(name) / "progress_1.json").unlink()
    with pytest.raises(R.StateError, match="receipt names attempt 1"):     # a receipt never leaves the accounting
        P.Ledger(st, BUDGET).totals()
    st2 = _store(tmp_path, "c3_20990101_000012")
    name = P.fit_node("OPAQUE-A0", 0)
    _charge(st2, name, 30.0, 37, outcome="interrupted", counted=3)
    (st2.node_dir(name) / "estimators_1.json").write_text('{"node": "a0_fit_f0", "attempt": 2}', encoding="utf-8")
    with pytest.raises(R.StateError, match="exactly the fields"):
        P.Ledger(st2, BUDGET).totals()
    _raw_count(st2, name, 1, attempt=2)
    with pytest.raises(R.StateError, match="not this attempt's"):
        P.Ledger(st2, BUDGET).totals()
    (st2.node_dir(name) / "estimators_1.json").write_text("{", encoding="utf-8")
    with pytest.raises(R.StateError, match="unreadable"):
        P.Ledger(st2, BUDGET).totals()
    st3 = _store(tmp_path, "c3_20990101_000013")
    name = P.fit_node("OPAQUE-B0", 1)
    _charge(st3, name, 3.0, None, counted=0)
    with pytest.raises(R.StateError, match="no estimator count"):
        P.Ledger(st3, BUDGET).totals()


@pytest.mark.parametrize("fields, match", [
    (dict(count=-30), "impossible count"),                       # the review's case: charged -29 by v1.0.0
    (dict(count=3.0), "impossible count"),
    (dict(count=True), "impossible count"),
    (dict(count="3"), "impossible count"),
    (dict(allowed=-1), "impossible count"),
    (dict(category="forests"), "counts forests, not xgb_fits"),
    (dict(allowed=9), "above the registered 8"),
    (dict(count=..., extra=1), "exactly the fields"),
])
def test_impossible_estimator_counts_fail_closed(tmp_path, fields, match):
    st = _store(tmp_path)
    name = P.fit_node("OPAQUE-B0", 0)
    _charge(st, name, 30.0, 8, outcome="interrupted", counted=3)
    _raw_count(st, name, 1, **dict(dict(count=3), **fields))
    with pytest.raises(R.StateError, match=match):
        P.Ledger(st, BUDGET).totals()


def test_orphaned_missing_and_conflicting_estimator_evidence_fails_closed(tmp_path):
    def fresh(i):
        return _store(tmp_path, f"c3_20990101_0001{i:02d}")
    name = P.fit_node("OPAQUE-B0", 0)
    st = fresh(1)                                                # the review's case: a count with no other evidence
    _raw_count(st, name, 1, count=7)
    with pytest.raises(R.StateError, match="no attempt or progress evidence"):
        P.Ledger(st, BUDGET).totals()
    st = fresh(2)                                                # the next attempt's reservation: charged 0
    _raw_count(st, name, 1, count=0)
    assert P.Ledger(st, BUDGET).totals()["prototypes"]["OPAQUE-B0"] == dict(fits=0, estimators=0, seconds=0.0,
                                                                            longest=None)
    st = fresh(3)                                                # a reservation at the wrong attempt number
    _raw_count(st, name, 2, count=0)
    with pytest.raises(R.StateError, match="no attempt or progress evidence"):
        P.Ledger(st, BUDGET).totals()
    st = fresh(4)                                                # a later attempt's count beside a completed one
    _charge(st, name, 30.0, 8, counted=8)
    _raw_count(st, name, 3, count=2)
    with pytest.raises(R.StateError, match="no attempt or progress evidence"):
        P.Ledger(st, BUDGET).totals()
    st = fresh(5)                                                # an attempt without its count
    _charge(st, name, 30.0, 8, outcome="interrupted")
    with pytest.raises(R.StateError, match="left no estimator count"):
        P.Ledger(st, BUDGET).totals()
    st = fresh(6)                                                # the receipt and the durable count disagree
    _charge(st, name, 30.0, 8, counted=7)
    with pytest.raises(R.StateError, match="states 8 xgb_fits, its durable count 7"):
        P.Ledger(st, BUDGET).totals()
    st = fresh(7)                                                # a failure record and the durable count disagree
    _charge(st, name, 30.0, 4, outcome="exception", counted=6)
    with pytest.raises(R.StateError, match="states 4 xgb_fits, its durable count 6"):
        P.Ledger(st, BUDGET).totals()
    st = fresh(8)                                                # estimator evidence outside every fit node
    _raw_count(st, "b0_outer", 1, count=1, category="xgb_fits")
    with pytest.raises(R.StateError, match="outside every registered fit node"):
        P.Ledger(st, BUDGET).totals()


class _Crash(BaseException):
    """A session that dies (the process ends) inside a fit."""


def _estimator(p):
    if p == "OPAQUE-A0":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=2, max_depth=1, random_state=0, n_jobs=1)
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=1, max_depth=1, n_jobs=1, random_state=0)


def _simulate(tmp_path, monkeypatch, p, run_id, crash=(), fail=(), per_fit=None):
    """Sessions of prototype p's five fit nodes with real (tiny) estimator fits through the runner's node logic
    (``run_fit_node``: admission, reservation, ``R.attempt``). ``crash``: {(fold, attempt): j}, the session dies right
    after estimator j of that attempt ran; ``fail``: {(fold, attempt): j}, every reservation from j on fails to be
    written. Returns (estimators that actually ran, estimators charged, the stop)."""
    crash, fail = dict(crash), dict(fail)
    st = _store(tmp_path, run_id)
    cat = P.CATEGORY[p]
    per = per_fit or BUDGET["estimators"][p]["per_fold"]
    cls, attr = P._metered_entry(cat)
    original = getattr(cls, attr)
    now = dict(fold=None, attempt=None, ran=0)
    ran = [0]

    def counting(self, *args, **kwargs):                       # inside the Meter: counts estimators that ran
        ran[0] += 1
        now["ran"] += 1
        out = original(self, *args, **kwargs)
        if crash.get((now["fold"], now["attempt"])) == now["ran"]:
            raise _Crash()
        return out
    monkeypatch.setattr(cls, attr, counting)
    write = P.Store.count

    def count(self, name, n, category, allowed, value):
        j = fail.get((now["fold"], n))
        if j is not None and value >= j:
            raise OSError("no space left on device (simulated)")
        return write(self, name, n, category, allowed, value)
    monkeypatch.setattr(P.Store, "count", count)
    rng = np.random.default_rng(0)
    X, y = rng.random((40, 2)), np.tile([0, 1], 20)

    def inner(meter):
        for _ in range(per):
            _estimator(p).fit(X, y)
        return "complete", {}, {}, dict(estimators=int(meter.calls.get(cat, 0)))
    stop = None
    for _ in range(12):                                           # sessions: each resumes the same run
        try:
            for k in range(5):
                name = P.fit_node(p, k)
                a = st.attempts(name)
                now.update(fold=k, attempt=(a[-1] + 1) if a else 1, ran=0)
                P.run_fit_node(st, P.Ledger(st, BUDGET), p, name, dict(kind="sim", node=name), 0.0, inner)
            break
        except (_Crash, P.AccountingStop):
            continue
        except R.CeilingStop as exc:
            stop = str(exc)
            break
    monkeypatch.setattr(cls, attr, original)
    return ran[0], P.Ledger(st, BUDGET).totals()["prototypes"][p]["estimators"], stop, st


def test_a_failed_reservation_stops_before_the_estimator_starts(tmp_path, monkeypatch):
    """The review's scenario: the count is durable at 0, then every later write fails. v1.0.0 swallowed the
    failures, kept fitting, and charged one forest after an interruption. Now the estimator whose reservation fails
    never starts, so the durable count is exactly what ran, and the retry is charged on top."""
    from corrected_cascade import execution as EX
    for j, expect in ((1, 0), (21, 20)):                          # writes fail from the first or the 21st forest
        st = _store(tmp_path, f"c3_20990101_0000{40 + j}")
        name = P.fit_node("OPAQUE-A0", 0)
        cls, attr = P._metered_entry("forests")
        original = getattr(cls, attr)
        ran = [0]

        def counting(self, *args, _o=original, **kwargs):
            ran[0] += 1
            return _o(self, *args, **kwargs)
        monkeypatch.setattr(cls, attr, counting)
        write = P.Store.count
        monkeypatch.setattr(P.Store, "count", lambda self, nm, n, c, al, v, _j=j, _w=write: (
            (_ for _ in ()).throw(OSError("disk full")) if v >= _j else _w(self, nm, n, c, al, v)))
        rng = np.random.default_rng(1)
        X, y = rng.random((40, 2)), np.tile([0, 1], 20)

        def inner(meter):
            for _ in range(37):
                _estimator("OPAQUE-A0").fit(X, y)
            return "complete", {}, {}, dict(estimators=int(meter.calls.get("forests", 0)))
        with pytest.raises(P.AccountingStop, match="was not started"):
            P.run_fit_node(st, P.Ledger(st, BUDGET), "OPAQUE-A0", name, dict(kind="t"), 0.0, inner)
        assert ran[0] == expect and st.counted(name)[1]["count"] == expect
        led = P.Ledger(st, BUDGET)
        row = led.totals()["charges"][0]
        assert (row["outcome"], row["estimators"]) == ("interrupted", expect)
        monkeypatch.setattr(P.Store, "count", write)               # the disk recovers: one retry, charged on top
        assert P.run_fit_node(st, led, "OPAQUE-A0", name, dict(kind="t"), 0.0, inner) == "completed"
        assert ran[0] == expect + 37 and led.totals()["prototypes"]["OPAQUE-A0"]["estimators"] == expect + 37
        monkeypatch.setattr(cls, attr, original)
    with EX.Meter() as m:                                          # the guard is gone once the attempt ends
        _estimator("OPAQUE-A0").fit(X, y)
    assert m.calls.get("forests") == 1


@pytest.mark.parametrize("p, crash, fail", [
    ("OPAQUE-A0", {(0, 1): 36, (1, 1): 36}, {(1, 1): 2}),     # late deaths after failed writes (v1.0.0: 220 ran)
    ("OPAQUE-A0", {(0, 1): 37, (2, 1): 37, (3, 1): 1}, {}),    # deaths after the last forest of a fit
    ("OPAQUE-A0", {(4, 1): 30}, {(0, 1): 37, (2, 1): 10}),
    ("OPAQUE-B0", {(0, 1): 8, (1, 1): 7}, {(2, 1): 2}),        # boosters: the 60-booster ceiling
    ("OPAQUE-B0", {(k, 1): 8 for k in range(5)}, {}),
])
def test_late_interruptions_never_run_more_than_the_ceiling(tmp_path, monkeypatch, p, crash, fail):
    ran, charged, stop, st = _simulate(tmp_path, monkeypatch, p, "c3_20990101_000050", crash, fail)
    cap = BUDGET["estimators"][p]["ceiling"]
    assert ran <= cap and charged >= ran                           # never beyond the ceiling, never undercharged
    assert charged == ran                                          # deaths after an estimator: exactly what ran
    led = P.Ledger(st, BUDGET)
    done = [st.receipt(P.fit_node(p, k)) is not None for k in range(5)]
    assert all(done) or (stop is not None and "estimator ceiling" in stop)
    assert led.exceeded(upto=p) is None


@pytest.mark.parametrize("after_write, charged", [(False, 4), (True, 5)])
def test_an_interruption_around_a_reservation_write_is_charged_conservatively(tmp_path, monkeypatch, after_write,
                                                                              charged):
    """The session dies inside the write of estimator 5's reservation: before the file is replaced (count 4, four
    ran) or after it (count 5, four ran: one estimator charged that never started). Never fewer than ran."""
    write = P.Store.count
    hit = []

    def count(self, name, n, category, allowed, value):
        if value == 5 and n == 1 and not hit:
            hit.append(1)
            if after_write:
                write(self, name, n, category, allowed, value)
            raise _Crash()
        return write(self, name, n, category, allowed, value)
    monkeypatch.setattr(P.Store, "count", count)
    ran, total, stop, st = _simulate(tmp_path, monkeypatch, "OPAQUE-B0", "c3_20990101_000070")
    first = P.Ledger(st, BUDGET).totals()["charges"][0]
    assert (first["outcome"], first["estimators"]) == ("interrupted", charged)
    assert ran == 4 + 40 and total == charged + 40 and stop is None


def test_an_attempt_never_starts_an_estimator_beyond_its_allowance(tmp_path, monkeypatch):
    """A fit that tries more estimators than its node's registered count is stopped before the extra one starts
    (v1.0.0 let it run and stopped afterwards)."""
    ran, charged, stop, st = _simulate(tmp_path, monkeypatch, "OPAQUE-B0", "c3_20990101_000060", per_fit=9)
    assert (ran, charged) == (8, 8) and "would exceed the 8" in stop
    f = st.failure(P.fit_node("OPAQUE-B0", 0), 1)
    assert f["cause"] == "ceiling" and P.Ledger(st, BUDGET).exceeded() is None


# =========================================================================== the runner end to end
IMPL = dict(step2a=dict(id="fixture"), files_sha256_lf={"selective_cascade/curves.py": "0" * 64})
FILES = {"selective_cascade/opaque.py": "1" * 64}


def _arrays(rows, y, fold, native, conf):
    arr = dict(rows=rows, y=y, fold=fold)
    arr["opaque.native"] = native
    for o, c in (("reliability", conf), ("margin", np.round(1 - np.abs(conf - .5), 2))):
        arr[f"opaque.conf.{o}"] = c
        arr[f"opaque.{o}.cuts"], arr[f"opaque.{o}.counts"] = CV.curves_from_rows(y, fold, native, c)
    sc = np.round(np.abs(conf - .4), 2)
    arr["opaque.standalone.full"], arr["opaque.standalone.confidence"] = native, sc
    arr["opaque.standalone.cuts"], arr["opaque.standalone.counts"] = CV.curves_from_rows(y, fold, native, sc)
    return arr


@pytest.fixture(scope="module")
def base_world():
    from shared.features import asof
    from shared.features.fitting import FittingPool
    from sklearn.model_selection import StratifiedKFold
    X, y, T, blocks, tab, cfg = _a0_world()
    pools, tables, fit_y, inner = {}, {}, {}, {}
    for k in range(5):
        pool = FittingPool(X.loc[blocks != k], y.loc[blocks != k], timeline=T)
        F = pool.X_fit.index[3:]
        Oi = X.index[blocks == k]
        Oi = Oi[np.asarray(asof.encode(pool.reference, X.loc[Oi]).eligible)]
        pools[k], tables[k] = pool, dict(fit=tab.loc[F], outer=tab.loc[Oi])
        fit_y[k] = y.loc[F].to_numpy().astype(np.int8)
        inner[k] = np.full(len(F), -1, np.int8)
        for j, (_, va) in enumerate(StratifiedKFold(3, shuffle=True, random_state=42).split(np.zeros(len(F)),
                                                                                              fit_y[k])):
            inner[k][va] = j
    rows = np.concatenate([tables[k]["outer"].index.to_numpy() for k in range(5)])
    fold = np.concatenate([np.full(len(tables[k]["outer"]), k) for k in range(5)]).astype(np.int8)
    rng = np.random.default_rng(3)
    yr = y.loc[rows].to_numpy().astype(np.int8)
    native = np.where(rng.random(len(rows)) < .8, yr, 1 - yr).astype(np.int8)
    arr = _arrays(rows, yr, fold, native, np.round(rng.random(len(rows)), 2))
    return dict(X=X, y=y, T=T, cfg=cfg, pools=pools, tables=tables, fit_y=fit_y, inner=inner, arr=arr)


def _world(base, tmp_path, monkeypatch, budget=None):
    from corrected_stage4 import step4a as S
    root = tmp_path / "pr48"
    monkeypatch.setattr(K, "ROOT", root)
    seal = R.Store(root, "c2_20990101_000003")
    seal.start(seeds={}, plan=dict(kind="comparator_curve_seal", registration=K.SHA256), code_files=())
    body = dict(stage_format=CV.FORMAT, registration=K.SHA256, curves={"opaque": {"fixture": 1}},
                inputs=dict(fixture=1))
    bound = CV.write(seal, body, base["arr"], IMPL)
    reg = dict(budget=dict(budget or BUDGET), settings_sha256="fixture",
               curves=dict(run_id=seal.run_id, content_sha256=bound["content_sha256"],
                           contract_sha256=bound["contract_sha256"], implementation=IMPL),
               fit_graph=dict(zero_fit=["fixture"], per_fold=dict(fixture=1)),
               reference_record=dict(run_id="fixture", content_sha256="fixture"))
    contract = K.registration()
    monkeypatch.setattr(P, "settings", lambda reg_, contract_: dict(
        floors=dict(contract_["constraints"]["floors"]["opaque"]), params={k: SMALL for k in range(5)},
        winners={k: 0 for k in range(5)}, cfg=base["cfg"], sha="fixture", record={}))
    monkeypatch.setattr(P, "_reference", lambda reg_: dict(policy="fixture", coverage=.7, precision=.45, npv=.953,
                                                           effective_recall=.53, selective_risk=.18))
    labels = S.Labels(lambda arm, k: base["fit_y"][k], pd.Series(base["y"].to_numpy(), index=base["X"].index))
    data = dict(contract=contract, tables=base["tables"], y=base["fit_y"], inner=base["inner"], labels=labels,
                pools=base["pools"], checks=[], seal=dict(run_id="fixture"),
                pop=SimpleNamespace(X=base["X"], timeline=base["T"], identity=dict(fixture="corrected_world 60/5")),
                references={k: base["pools"][k].reference.digest() for k in range(5)})
    monkeypatch.setattr(P, "_authenticated", lambda fits=True: (reg, FILES))
    monkeypatch.setattr(P, "load", lambda reg_: data)
    return data, reg, root


def _start(data, reg, root, run_id="c3_20990101_000020"):
    st = P.Store(root, run_id)
    st.start(seeds={}, plan=P.plan(reg, data, P.implementation(reg, FILES)), code_files=())
    return st


def test_runner_runs_both_prototypes_verifies_and_resumes_without_refits(base_world, tmp_path, monkeypatch):
    from corrected_cascade.store import StateError
    data, reg, root = _world(base_world, tmp_path, monkeypatch)
    st = _start(data, reg, root)
    with pytest.raises(Exception):
        data["labels"].outer(data["tables"][0]["outer"].index)                # sealed before the evaluation
    out = P.execute(st, data, reg)
    assert set(out["status"]) == set(P.PROTOTYPES)
    assert all(v in ("locked", "infeasible") for v in out["status"].values())
    led = out["ledger"]
    assert led["OPAQUE-B0"] == dict(fits=5, estimators=40) and led["OPAQUE-A0"]["estimators"] <= 185
    ev = st.read(P.EVALUATION)
    assert ev["K"] == 2 and ev["scored"] == list(P.PROTOTYPES) and set(ev["prototypes"]) == set(P.PROTOTYPES)
    assert ev["candidates"]["counts"] == dict(authorized=2, attempted=2, completed=2, scored=2)
    for p in P.PROTOTYPES:
        e = ev["prototypes"][p]
        assert e["cost"]["estimators"] == led[p]["estimators"]
        assert e["cost"]["scored_rows"] == len(base_world["arr"]["rows"])
        tm = st.receipt(P.OUTER[p])["record"]["timing"]                     # recorded once, never recomputed
        assert set(tm["phases"]) == set(P.SERVING + P.REPLAY + P.LOADING) and tm["rows"] == e["cost"]["scored_rows"]
        assert sum(tm["folds"][str(k)]["rows"] for k in range(5)) == tm["rows"]
        assert tm["serving_seconds"] == pytest.approx(sum(tm["phases"][ph] for ph in P.SERVING), abs=1e-5)
        assert tm["total_seconds"] >= tm["serving_seconds"] + tm["replay_seconds"] + tm["loading_seconds"] - 1e-4
        assert ev["costs"][p]["serving_seconds"] == tm["serving_seconds"]
        if e["status"] == "locked":
            assert "selection_adjusted_sensitivity" not in e["comparisons"]   # K = 2 already
        assert set(e["context"]) == {"random", "oracle", "pr47_reference", "reviewer"}
        assert {"f1", "f2", "effective_f1", "effective_f2"} <= set(e["components"]["joint"]["pooled"])
        for name, _, _ in P.RANKING[p]:
            r = e["ranking"][name]["pooled"]
            assert r["rows"] > 0 and 0 <= r["roc_auc"] <= 1 and 0 <= r["average_precision"] <= 1
    b0 = st.read(P.LOCKS["OPAQUE-B0"])
    assert all(b0["folds"][str(k)]["differentiation"]["rule"] for k in range(5))
    oa = st.load_arrays(P.OUTER["OPAQUE-B0"], st.receipt(P.OUTER["OPAQUE-B0"])["contract_sha256"])
    abst = oa["trace.action"] == -1
    assert set(np.unique(oa["trace.reason"][abst])) <= {O.REASONS["eligibility_both"], O.REASONS["eligibility_neither"]}
    rebuilt = O.decide_b0(oa["trace.hp"], oa["trace.hn"], *_cuts(b0, oa["fold"]))
    assert np.array_equal(rebuilt["action"], oa["trace.action"])
    attempts = {n: st.attempts(n) for n in P.fit_nodes()}

    def no_fit(*args, **kwargs):
        raise AssertionError("an estimator fit after the run completed")
    monkeypatch.setattr(O, "fit_heads", no_fit)                               # resume and verify fit nothing
    monkeypatch.setattr(O, "fit_a0", no_fit)
    again = P.execute(P.Store(root, st.run_id), data, reg)                    # a resumed session: no refit
    assert again["status"] == out["status"] and {n: st.attempts(n) for n in P.fit_nodes()} == attempts
    res = P.verify(st.run_id)
    assert res["verified"]["evaluation"] == "reproduced"
    assert all(res["verified"][p]["outer"] == "reproduced" for p in P.PROTOTYPES)
    P.status(st.run_id)
    f = st.node_dir(P.OUTER["OPAQUE-A0"]) / "outputs" / "streams.npz"         # a tampered outer archive
    z = dict(np.load(f))
    z["trace.action"] = np.where(z["trace.action"] == 1, 0, z["trace.action"]).astype(np.int8)
    np.savez(f, **z)
    with pytest.raises(StateError):
        P.verify(st.run_id)


def _cuts(locks, fold):
    """The traced cuts of every row's fold (vectorized check helper)."""
    cp = np.array([locks["folds"][str(k)]["lock"]["traced"]["cut_positive"] or np.inf for k in range(5)])
    cn = np.array([locks["folds"][str(k)]["lock"]["traced"]["cut_negative"] or np.inf for k in range(5)])
    return cp[fold], cn[fold]


def test_an_interrupted_fit_is_retried_once_then_the_prototype_is_unresolved(base_world, tmp_path, monkeypatch):
    data, reg, root = _world(base_world, tmp_path, monkeypatch)
    st = _start(data, reg, root)
    s = P.settings(reg, data["contract"])
    plan_sha = st.plan()["content_sha256"]
    name = P.fit_node("OPAQUE-B0", 0)
    c = P.node_contract("OPAQUE-B0", plan_sha, 0, P.prep_summary("OPAQUE-B0", P.prepare_b0(data, 0)), s["sha"])
    for n in (1, 2):                                                          # two sessions died inside this fit
        st.count(name, n, "xgb_fits", 8, 0)
        st.progress(name, n, 0.0)
        st.begin(name, R.jsonable(c), R.node_digest(c), worker="t")
        st.count(name, n, "xgb_fits", 8, 3)
        st.progress(name, n, 5.0)
    out = P.execute(st, data, reg)
    assert out["status"]["OPAQUE-B0"] == "unresolved"
    b0 = st.read(P.LOCKS["OPAQUE-B0"])
    assert "interrupted again" in b0["ceiling"]["stop"]
    assert b0["ledger"]["prototypes"]["OPAQUE-B0"]["estimators"] == 6      # each interrupted attempt: 3 reserved
    assert st.receipt(P.OUTER["OPAQUE-B0"]) is None                          # never scored
    assert out["status"]["OPAQUE-A0"] in ("locked", "infeasible")          # the other prototype still evaluated
    ev = st.read(P.EVALUATION)
    assert ev["prototypes"]["OPAQUE-B0"]["disposition"]["code"].startswith("unresolved")
    assert ev["K"] == 1 and ev["scored"] == ["OPAQUE-A0"]                    # B0 never reached outer scoring
    assert ev["candidates"]["counts"] == dict(authorized=2, attempted=2, completed=1, scored=1)
    cmp = ev["prototypes"]["OPAQUE-A0"]["comparisons"]
    assert cmp["K"] == 1 and cmp["selection_adjusted"]["K"] == 1
    assert cmp["selection_adjusted"]["level"] == pytest.approx(1 - .05 / 4)
    sens = cmp["selection_adjusted_sensitivity"]                             # distinguished, never the registered K
    assert sens["K"] == 2 and sens["level"] == pytest.approx(1 - .05 / 8) and "sensitivity only" in sens["role"]
    assert ev["comparison"]["status"] == "unavailable"
    assert P.verify(st.run_id)["verified"]["OPAQUE-A0"]["outer"] == "reproduced"


def test_a_single_interruption_is_recovered_by_one_retry(base_world, tmp_path, monkeypatch):
    budget = dict(BUDGET, estimators=dict(BUDGET["estimators"], **{"OPAQUE-A0": dict(category="forests",
                                                                                     ceiling=36, per_fold=37)}))
    data, reg, root = _world(base_world, tmp_path, monkeypatch, budget=budget)
    st = _start(data, reg, root)
    s = P.settings(reg, data["contract"])
    name = P.fit_node("OPAQUE-B0", 2)
    c = P.node_contract("OPAQUE-B0", st.plan()["content_sha256"], 2,
                        P.prep_summary("OPAQUE-B0", P.prepare_b0(data, 2)), s["sha"])
    st.count(name, 1, "xgb_fits", 8, 0)                                      # died before its first booster
    st.progress(name, 1, 0.0)
    st.begin(name, R.jsonable(c), R.node_digest(c), worker="t")
    st.progress(name, 1, 7.0)
    out = P.execute(st, data, reg)
    assert st.attempts(name) == [1, 2] and out["status"]["OPAQUE-B0"] in ("locked", "infeasible")
    assert out["ledger"]["OPAQUE-B0"]["estimators"] == 40 + 0               # its reservation held no booster
    a0 = st.read(P.LOCKS["OPAQUE-A0"])                                       # 37 forests can never fit 36: refused
    assert a0["status"] == "unresolved" and "estimator ceiling" in a0["ceiling"]["stop"]
    assert a0["ledger"]["prototypes"]["OPAQUE-A0"]["fits"] == 0 and st.receipt(P.OUTER["OPAQUE-A0"]) is None
    assert st.read(P.EVALUATION)["prototypes"]["OPAQUE-B0"]["status"] == out["status"]["OPAQUE-B0"]


def test_the_actual_seconds_ceiling_stops_an_admitted_fit_unscored(base_world, tmp_path, monkeypatch):
    budget = dict(BUDGET, seconds=0.02, unit_seconds={"OPAQUE-B0": 0.001, "OPAQUE-A0": 0.001})
    data, reg, root = _world(base_world, tmp_path, monkeypatch, budget=budget)
    st = _start(data, reg, root)
    out = P.execute(st, data, reg)
    assert out["status"] == {"OPAQUE-B0": "unresolved", "OPAQUE-A0": "unresolved"}
    b0 = st.read(P.LOCKS["OPAQUE-B0"])
    assert b0["ceiling"]["stop"] and any(c["outcome"] == "ceiling" for c in b0["ledger"]["charges"])
    assert not any(st.receipt(P.OUTER[p]) for p in P.PROTOTYPES)
    ev = st.read(P.EVALUATION)
    assert ev["scored"] == [] and ev["K"] == 0 and ev["costs"] == {}
    assert ev["candidates"]["counts"] == dict(authorized=2, attempted=1, completed=0, scored=0)   # A0 refused
    assert all("comparisons" not in v for v in ev["prototypes"].values())     # no selection-adjusted interval


def test_seal_binding_refuses_other_identities(base_world, tmp_path, monkeypatch):
    data, reg, root = _world(base_world, tmp_path, monkeypatch)
    assert P.bind_seal(reg)["content_sha256"] == reg["curves"]["content_sha256"]
    for bad in (dict(content_sha256="0" * 64), dict(contract_sha256="0" * 64),
                dict(implementation=dict(IMPL, step2a=dict(id="other")))):
        with pytest.raises(Exception):
            P.bind_seal(dict(reg, curves=dict(reg["curves"], **bad)))
    seal = R.Store(root, "c2_20990101_000004")                               # a seal without the OPAQUE curves
    seal.start(seeds={}, plan=dict(kind="comparator_curve_seal", registration=K.SHA256), code_files=())
    b = CV.write(seal, dict(stage_format=CV.FORMAT, registration=K.SHA256, curves={"glass": {}}, inputs=dict(x=2)),
                 base_world["arr"], IMPL)
    with pytest.raises(K.ContractError, match="OPAQUE curves"):
        P.bind_seal(dict(reg, curves=dict(run_id=seal.run_id, content_sha256=b["content_sha256"],
                                          contract_sha256=b["contract_sha256"], implementation=IMPL)))


REAL_EXECUTE = P.execute


def _legit_folders(root):
    """The legitimate PR 48 folders: a Commit 1 record folder, the seal and a GLASS-A0 run (Commit 2)."""
    from feature_research import research_records as records
    run = records.start_run(commit=1, seeds={}, root=root, run_id="c1_20990101_000001", code_files=())
    records.write_run_record(run, "reference_comparisons", dict(fixture=1))
    R.Store(root, "c2_20990101_000029").start(seeds={}, plan=dict(registration=K.SHA256, kind="comparator_curve_seal"),
                                              code_files=())
    R.Store(root, "c2_20990101_000028").start(seeds={}, plan=dict(registration=R.registration_pin()), code_files=())
    (root / "figures").mkdir()


def test_existing_runs_classifies_every_run_folder(tmp_path):
    _legit_folders(tmp_path)
    assert P.existing_runs(tmp_path) == []
    P.Store(tmp_path, "c3_20990101_000030").start(seeds={}, plan=dict(registration=P.registration_pin()),
                                                  code_files=())
    assert P.existing_runs(tmp_path) == ["c3_20990101_000030"]
    old = dict(P.registration_pin(), version="1.0.0", canonical_sha256="9e1f6131" + "0" * 56)
    P.Store(tmp_path, "c3_20990101_000031").start(seeds={}, plan=dict(registration=old), code_files=())
    assert P.existing_runs(tmp_path) == ["c3_20990101_000030", "c3_20990101_000031"]   # any version spends it


def _damage(root, case):
    import shutil
    c3 = root / "c3_20990101_000040"
    if case == "empty_plan_with_nodes":                          # the review's case
        (c3 / "nodes").mkdir(parents=True)
        (c3 / "plan.json").write_text("{}", encoding="utf-8")
    elif case == "empty_sections":
        P.Store(root, c3.name).start(seeds={}, plan={}, code_files=())
    elif case == "partial_identity":
        P.Store(root, c3.name).start(seeds={}, plan=dict(registration=dict(id=P.ID)), code_files=())
    elif case == "opaque_in_commit2":
        R.Store(root, "c2_20990101_000040").start(seeds={}, plan=dict(registration=P.registration_pin()),
                                                  code_files=())
    elif case == "glass_in_commit3":
        P.Store(root, c3.name).start(seeds={}, plan=dict(registration=R.registration_pin()), code_files=())
    elif case == "copied_folder":
        P.Store(root, c3.name).start(seeds={}, plan=dict(registration=P.registration_pin()), code_files=())
        shutil.copytree(c3, root / "c3_20990101_000041")
    elif case == "tampered":
        P.Store(root, c3.name).start(seeds={}, plan=dict(registration=P.registration_pin()), code_files=())
        f = c3 / "plan.json"
        f.write_text(f.read_text(encoding="utf-8").replace('"1.', '"9.'), encoding="utf-8")
    elif case == "no_plan_commit3":
        c3.mkdir()
    elif case == "no_plan_with_receipt":
        (root / "c2_20990101_000042").mkdir()
        (root / "c2_20990101_000042" / "node_b0_fit_f0.json").write_text("{}", encoding="utf-8")
    elif case == "seal_naming_another_contract":
        R.Store(root, "c2_20990101_000043").start(
            seeds={}, plan=dict(registration="0" * 64, kind="comparator_curve_seal"), code_files=())


@pytest.mark.parametrize("case, match", [
    ("empty_plan_with_nodes", "does not authenticate"), ("empty_sections", "names no known registration"),
    ("partial_identity", "incomplete registration identity"), ("opaque_in_commit2", "outside Commit 3"),
    ("glass_in_commit3", "names no known registration"), ("copied_folder", "not this folder's"),
    ("tampered", "does not authenticate"), ("no_plan_commit3", "without an authenticated plan"),
    ("no_plan_with_receipt", "without an authenticated plan"),
    ("seal_naming_another_contract", "names no known registration"),
])
def test_damaged_incomplete_or_foreign_plans_fail_closed(tmp_path, case, match):
    from corrected_cascade.store import StateError
    _legit_folders(tmp_path)
    _damage(tmp_path, case)
    with pytest.raises(StateError, match=match):
        P.existing_runs(tmp_path)


def _sessions(base_world, tmp_path, monkeypatch, execute=None):
    data, reg, root = _world(base_world, tmp_path, monkeypatch)
    calls = []

    def fake(store, data_, reg_):
        calls.append(store.run_id)
        if execute is not None:
            execute(store)
        return dict(phase="fixture")
    monkeypatch.setattr(P, "execute", fake)
    return data, reg, root, calls


def test_the_allocation_is_reserved_once_and_duplicates_are_refused(base_world, tmp_path, monkeypatch):
    from corrected_cascade.store import StateError
    data, reg, root, calls = _sessions(base_world, tmp_path, monkeypatch)
    rid = P.start()
    held = P.reservation()
    assert held["run_id"] == rid and held["registration"] == P.registration_pin() and calls == [rid]
    assert P.existing_runs() == [rid] and P.Store(root, rid).plan()["registration"] == P.registration_pin()
    with pytest.raises(K.ContractError, match="already reserved or run"):
        P.start()
    with pytest.raises(K.ContractError, match="is not the reserved OPAQUE run"):
        P.resume("c3_20990101_000099")
    P.resume(rid)                                                    # the reserved run: reopened, not republished
    assert calls == [rid, rid] and P.existing_runs() == [rid]
    with pytest.raises(StateError, match="already reserved"):
        P._reserve("c3_20990101_000098")                             # a second reservation is never written
    assert P.publication()["run_id"] == rid and P.publication()["plan_sha256"] == P.Store(root, rid).plan()[
        "content_sha256"]
    (root / P.RESERVATION).unlink()                                  # a lost reservation: refused, never reset
    with pytest.raises(StateError, match="not the reserved run"):
        P.start()
    with pytest.raises(StateError, match="not the reserved run"):
        P.resume(rid)
    held2 = dict(held, run_id="c3_20990101_000097")                  # a reservation that does not authenticate
    (root / P.RESERVATION).write_text(json.dumps(held2), encoding="utf-8")
    with pytest.raises(StateError, match="does not authenticate"):
        P.start()


def test_concurrent_sessions_cannot_both_start(base_world, tmp_path, monkeypatch):
    import subprocess
    import sys
    import threading
    import time
    from corrected_cascade.store import StateError
    data, reg, root, calls = _sessions(base_world, tmp_path, monkeypatch, execute=lambda st: time.sleep(1.5))
    results = []

    def run():
        try:
            results.append(("started", P.start()))
        except (StateError, K.ContractError) as exc:
            results.append(("refused", str(exc)))
    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(r[0] for r in results) == ["refused", "started"] and len(calls) == 1
    assert any("another OPAQUE session" in r[1] for r in results if r[0] == "refused")
    # Make the lock owner exit without Python cleanup, even behind a Windows venv launcher.
    code = ("import os, sys; from pathlib import Path; from selective_cascade import opaque_run as P; "
            "s = P.session(Path(sys.argv[1])); s.__enter__(); print('held', flush=True); "
            "sys.stdin.buffer.read(1); os._exit(23)")
    proc = subprocess.Popen([sys.executable, "-c", code, str(root)], cwd=str(K.BANK),
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "held"
        assert not P.session_free(root)
        with pytest.raises(StateError, match="another OPAQUE session"):
            P.resume(results[[r[0] for r in results].index("started")][1])
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
            raise
        finally:
            proc.stdout.close()
    assert proc.returncode == 23, "the lock owner did not exit as expected"
    # Windows can release byte-range locks asynchronously after process exit.
    deadline = time.monotonic() + 5
    while not P.session_free(root):
        if time.monotonic() >= deadline:
            pytest.fail(f"OPAQUE session lock still held after child exit in {root}")
        time.sleep(0.05)


def test_an_interrupted_reservation_is_published_by_resume_without_duplicate_work(base_world, tmp_path,
                                                                                  monkeypatch):
    data, reg, root, calls = _sessions(base_world, tmp_path, monkeypatch)
    rid = "c3_20990101_000123"
    P._reserve(rid)                                                   # the session died after reserving ...
    stale = P.Store(root / P.STAGING, rid)                            # ... while its plan was being staged
    stale.start(seeds=P.SEEDS, plan=dict(stale=1), code_files=())
    with pytest.raises(K.ContractError, match=f"already reserved or run \\({rid}"):
        P.start()
    assert P.existing_runs() == [] and calls == []
    P.resume(rid)                                                     # published now, then executed once
    assert calls == [rid] and P.existing_runs() == [rid] and P.publication()["run_id"] == rid
    assert (root / P.STAGING / f"{rid}.abandoned_1" / "plan.json").is_file()   # set aside, never reused
    saved = P.Store(root, rid).plan()
    assert saved["content_sha256"] == records_digest(P.plan(reg, data, P.implementation(reg, FILES)))
    P.resume(rid)
    assert calls == [rid, rid] and P.reservation()["run_id"] == rid

    def boom(store):
        raise RuntimeError("the session failed")
    monkeypatch.setattr(P, "execute", lambda store, d, r: boom(store))
    with pytest.raises(RuntimeError):
        P.resume(rid)
    assert P.session_free(root)                                       # released when a session fails


# ---------------------------------------------------------------- recovery: attempt evidence and publication state
def _a0_node_with(st, counted=None, progress=None, attempt=False, n=1, allowed=37):
    """Evidence of attempt n of a0_fit_f0 as a damaged or interrupted session might leave it."""
    name = P.fit_node("OPAQUE-A0", 0)
    if counted is not None:
        st.count(name, n, "forests", allowed, counted)
    if progress is not None:
        st.progress(name, n, progress)
    if attempt:
        c = dict(kind="fixture", node=name)                                 # the contract _charge uses
        assert st.begin(name, c, R.node_digest(c), worker="t") == n
    return name


def _sim_inner(p, ran):
    rng = np.random.default_rng(0)
    X, y = rng.random((40, 2)), np.tile([0, 1], 20)
    cat, per = P.CATEGORY[p], BUDGET["estimators"][p]["per_fold"]

    def inner(meter):
        for _ in range(per):
            _estimator(p).fit(X, y)
            ran.append(1)
        return "complete", {}, {}, dict(estimators=int(meter.calls.get(cat, 0)))
    return inner


def _snapshot(st, name):
    d = st.node_dir(name)
    return {f.name: f.read_bytes() for f in sorted(d.iterdir())} if d.is_dir() else {}


def test_a_nonzero_count_without_its_attempt_file_fails_closed_before_anything_is_overwritten(tmp_path):
    """The review's evidence: estimators_1 records 20 of 37 forests, progress_1 90 s, no attempt_1, receipt or
    failure. The node reads as absent, and v1.1.0 re-initialized estimators_1 at zero on entry into R.attempt (20
    forests and 120 s dropped to 0 and 30 s). Estimators run only inside an attempt, after its attempt file exists,
    so a nonzero count without one fails closed: the ledger, --status and the fit path refuse, and nothing changes."""
    st = _store(tmp_path)
    name = _a0_node_with(st, counted=20, progress=90.0)
    contract = dict(kind="fixture", node=name)
    assert st.status(name, R.node_digest(contract))[0] == "absent"
    before = _snapshot(st, name)
    with pytest.raises(R.StateError, match="records 20 forests but left no attempt file"):
        P.Ledger(st, BUDGET).totals()
    ran = []
    with pytest.raises(R.StateError, match="records 20 forests but left no attempt file"):
        P.run_fit_node(st, P.Ledger(st, BUDGET), "OPAQUE-A0", name, contract, 0.0, _sim_inner("OPAQUE-A0", ran))
    assert ran == [] and _snapshot(st, name) == before                    # nothing overwritten, nothing fitted


@pytest.mark.parametrize("case, match", [
    ("after_interrupted", "records 15 forests but left no attempt file"),   # attempt 1 kept, attempt 2's file lost
    ("first_lost", "are not 1..1"),                                        # attempt_1 lost, attempt_2 kept
    ("lost_interrupted_retry_progress", "are not 1..1"),                   # attempt_1 lost below attempt_2's
    ("after_completed", "attempt evidence after the completed attempt 1"),
    ("after_failed", "records 0 forests but left no attempt file"),        # a failed node starts no attempt
    ("orphan_progress_count", "records 7 forests but left no attempt file"),
])
def test_missing_attempt_evidence_after_earlier_attempts_fails_closed(tmp_path, case, match):
    st = _store(tmp_path)
    name = P.fit_node("OPAQUE-A0", 0)
    c = dict(kind="fixture", node=name)
    if case == "after_interrupted":
        _a0_node_with(st, counted=0, progress=0.0)
        _a0_node_with(st, attempt=True)
        st.count(name, 1, "forests", 37, 12)
        st.progress(name, 1, 40.0)
        _a0_node_with(st, counted=15, progress=60.0, n=2)                  # no attempt_2
    elif case == "first_lost":
        for n in (1, 2):
            _a0_node_with(st, counted=0, progress=0.0, attempt=True, n=n)
            st.count(name, n, "forests", 37, 5)
        (st.node_dir(name) / "attempt_1.json").unlink()
    elif case == "lost_interrupted_retry_progress":
        for n in (1, 2):
            _a0_node_with(st, counted=0, progress=0.0, attempt=True, n=n)
        _a0_node_with(st, counted=0, progress=3.0, n=3)
        (st.node_dir(name) / "attempt_1.json").unlink()
    elif case == "after_completed":
        _charge(st, name, 30.0, 37, counted=37)
        _a0_node_with(st, counted=0, progress=1.0, n=2)
    elif case == "after_failed":
        _charge(st, name, 30.0, 4, outcome="exception", counted=4)
        _a0_node_with(st, counted=0, progress=1.0, n=2)
    elif case == "orphan_progress_count":
        _a0_node_with(st, counted=7, progress=5.0)
    with pytest.raises(R.StateError, match=match):
        P.Ledger(st, BUDGET).totals()
    assert st.status(name, R.node_digest(c))[0] in ("absent", "interrupted", "completed", "failed")


def test_a_genuine_pre_attempt_interruption_is_recovered_and_keeps_its_charge(tmp_path, monkeypatch):
    """A session stopped after the zero reservation and the progress, before the attempt file (it cannot have
    fitted anything). The node reads as absent; the ledger charges 0 forests and the progress plus a heartbeat; the
    resumed attempt reuses the number and carries that charge (v1.1.0 dropped it), and the retry is admitted
    against the ceilings as they stand."""
    st = _store(tmp_path)
    name = _a0_node_with(st, counted=0, progress=90.0)
    contract = dict(kind="fixture", node=name)
    assert st.status(name, R.node_digest(contract))[0] == "absent"
    led = P.Ledger(st, BUDGET)
    t = led.totals()
    assert (t["prototypes"]["OPAQUE-A0"]["estimators"], t["seconds"]) == (0, 90.0 + R.HEARTBEAT)
    ran = []
    assert P.run_fit_node(st, led, "OPAQUE-A0", name, contract, 0.0, _sim_inner("OPAQUE-A0", ran)) == "completed"
    t = P.Ledger(st, BUDGET).totals()
    assert st.attempts(name) == [1] and len(ran) == 37
    assert t["prototypes"]["OPAQUE-A0"]["estimators"] == 37 and t["seconds"] >= 90.0 + R.HEARTBEAT
    st2 = _store(tmp_path, "c3_20990101_000081")                           # the same before a retry: attempt 1
    _a0_node_with(st2, counted=0, progress=0.0, attempt=True)               # interrupted after 12 forests,
    st2.count(name, 1, "forests", 37, 12)
    st2.progress(name, 1, 40.0)
    _a0_node_with(st2, counted=0, progress=8.0, n=2)                       # then attempt 2 stopped pre-attempt
    led2 = P.Ledger(st2, BUDGET)
    t2 = led2.totals()
    assert t2["prototypes"]["OPAQUE-A0"]["estimators"] == 12 and t2["seconds"] == 40 + 8 + 2 * R.HEARTBEAT
    assert P.run_fit_node(st2, led2, "OPAQUE-A0", name, contract, 0.0, _sim_inner("OPAQUE-A0", ran)) == "completed"
    t2 = P.Ledger(st2, BUDGET).totals()
    assert st2.attempts(name) == [1, 2] and t2["prototypes"]["OPAQUE-A0"]["estimators"] == 12 + 37
    assert t2["seconds"] >= 40 + R.HEARTBEAT + 8 + R.HEARTBEAT              # both earlier charges kept
    st3 = _store(tmp_path, "c3_20990101_000082")                           # the retry still meets the ceilings:
    for k in range(1, 5):                                                  # 148 + 20 charged, + 37 > 200
        _charge(st3, P.fit_node("OPAQUE-A0", k), 10.0, 37, counted=37)
    _charge(st3, name, 10.0, 20, outcome="interrupted", counted=20)
    _a0_node_with(st3, counted=0, progress=3.0, n=2)
    before = _snapshot(st3, name)
    with pytest.raises(R.CeilingStop, match="estimator ceiling: 168 charged \\+ 37 > 200"):
        P.run_fit_node(st3, P.Ledger(st3, BUDGET), "OPAQUE-A0", name, contract, 0.0, _sim_inner("OPAQUE-A0", ran))
    assert _snapshot(st3, name) == before and st3.attempts(name) == [1]


def test_status_exposes_inconsistent_attempt_evidence_and_resume_refuses_it(base_world, tmp_path, monkeypatch,
                                                                           capsys):
    data, reg, root, calls = _sessions(base_world, tmp_path, monkeypatch)
    rid = P.start()
    st = P.Store(root, rid)
    name = _a0_node_with(st, counted=20, progress=90.0)
    out = P.status(rid)
    assert out["consistent"] is False and "left no attempt file" in out["ledger"]["error"]
    assert out["nodes"][name]["estimators"] == {1: dict(category="forests", allowed=37, count=20)}
    assert out["nodes"][name]["attempts"] == [] and out["nodes"][name]["progress"] == {1: 90.0}
    monkeypatch.setattr(P, "execute", REAL_EXECUTE)                       # the real session: reconciles first
    before = _snapshot(st, name)
    with pytest.raises(R.StateError, match="left no attempt file"):
        P.resume(rid)
    assert _snapshot(st, name) == before


def test_publication_state_distinguishes_unpublished_from_lost_runs(base_world, tmp_path, monkeypatch):
    """The six recovery states of the reservation and publication records."""
    import shutil
    from corrected_cascade.store import StateError
    data, reg, root, calls = _sessions(base_world, tmp_path, monkeypatch)
    rid = "c3_20990101_000201"
    # 1. stopped right after the reservation: no run folder, no publication -> published by --resume, run once
    P._reserve(rid)
    assert P.publication() is None and P.status(rid)["consistent"] is False
    P.resume(rid)
    pub = P.publication()
    assert calls == [rid] and pub["run_id"] == rid and pub["reservation_sha256"] == P.reservation()["content_sha256"]
    # 6. duplicate starts stay refused after the recovery
    with pytest.raises(K.ContractError, match="already reserved or run"):
        P.start()
    # 5. normal resume of the intact published run
    P.resume(rid)
    assert calls == [rid, rid] and P.status(rid)["consistent"] is True
    # 3./4. the published run's folder disappears (moved or removed, with or without consumed work): fail closed
    st = P.Store(root, rid)
    _a0_node_with(st, counted=0, progress=1.0, attempt=True)                # partially consumed
    st.count(P.fit_node("OPAQUE-A0", 0), 1, "forests", 37, 9)
    moved = tmp_path / "elsewhere"
    shutil.move(str(root / rid), str(moved))
    with pytest.raises(StateError, match="published .* but its run folder is missing"):
        P.resume(rid)
    with pytest.raises((StateError, K.ContractError)):
        P.start()
    assert calls == [rid, rid] and not (root / rid).exists() and P.status(rid)["consistent"] is False
    shutil.move(str(moved), str(root / rid))                                # restored: resumable again
    P.resume(rid)
    assert calls == [rid, rid, rid]


def test_interruptions_during_publication_recover_or_fail_closed(base_world, tmp_path, monkeypatch):
    from corrected_cascade.store import StateError
    data, reg, root, calls = _sessions(base_world, tmp_path, monkeypatch)
    real_rename, real_mark = P.os.rename, P._mark_published

    def crash(*a, **k):
        raise _Crash()
    # 2a. stopped after staging the plan, before the rename: the staging copy is set aside, published once
    monkeypatch.setattr(P.os, "rename", crash)
    with pytest.raises(_Crash):
        P.start()
    monkeypatch.setattr(P.os, "rename", real_rename)
    rid = P.reservation()["run_id"]
    assert not (root / rid).exists() and (root / P.STAGING / rid / "plan.json").is_file() and calls == []
    # 2b. stopped after the rename, before the publication record: the record is written now, before any fit
    monkeypatch.setattr(P, "_mark_published", crash)
    with pytest.raises(_Crash):
        P.resume(rid)
    monkeypatch.setattr(P, "_mark_published", real_mark)
    assert (root / rid / "plan.json").is_file() and P.publication() is None and calls == []
    assert (root / P.STAGING / f"{rid}.abandoned_1").is_dir()
    P.resume(rid)
    assert calls == [rid] and P.publication()["plan_sha256"] == P.Store(root, rid).plan()["content_sha256"]
    # 2c. a run folder with node evidence but no publication record: fail closed
    rec = (root / P.PUBLICATION).read_text(encoding="utf-8")
    (root / P.PUBLICATION).unlink()
    _a0_node_with(P.Store(root, rid), counted=0, progress=1.0)
    with pytest.raises(StateError, match="node evidence but no publication record"):
        P.resume(rid)
    # 2d. a torn or forged publication record: fail closed
    (root / P.PUBLICATION).write_text(rec[: len(rec) // 2], encoding="utf-8")
    with pytest.raises(StateError, match="does not authenticate"):
        P.resume(rid)
    forged = json.loads(rec)
    forged["plan_sha256"] = "0" * 64
    (root / P.PUBLICATION).write_text(json.dumps(forged), encoding="utf-8")
    with pytest.raises(StateError, match="does not authenticate"):
        P.resume(rid)
    assert calls == [rid]


def records_digest(body):
    from feature_research import research_records as records
    return records.content_digest(body)


def test_check_is_zero_fit_and_reserves_nothing(base_world, tmp_path, monkeypatch, capsys):
    """The Windows preflight: everything up to the first fit, with fits forbidden; no run, reservation or staging."""
    data, reg, root = _world(base_world, tmp_path, monkeypatch)

    def no_fit(*args, **kwargs):
        raise AssertionError("--check fitted an estimator")
    monkeypatch.setattr(O, "fit_heads", no_fit)
    monkeypatch.setattr(O, "fit_a0", no_fit)
    before = sorted(p.name for p in root.iterdir())
    out = P.check()
    assert out["existing_runs"] == [] and out["reservation"] is None and out["session"] == "free"
    assert sorted(out["folds"]) == [str(k) for k in range(5)]
    assert {p: v["retry_headroom"] for p, v in out["reconciliation"].items()} == {"OPAQUE-B0": 20, "OPAQUE-A0": 15}
    assert sorted(p.name for p in root.iterdir()) == sorted(before + [P.SESSION_LOCK])
    assert json.loads(capsys.readouterr().out)["registration"] == P.registration_pin()


def test_outer_labels_never_reach_the_locks(base_world, tmp_path, monkeypatch):
    """Fold k's locks read only its fitting rows: changing every outer label leaves both prototypes' fold inputs
    (and so their fits and locks) unchanged; outer labels are refused before the release."""
    data, reg, root = _world(base_world, tmp_path, monkeypatch)
    flipped = dict(data, labels=None)
    for p in P.PROTOTYPES:
        sums = {k: P.prep_summary(p, P.prepare(p, data, k)) for k in range(5)}
        assert {k: P.prep_summary(p, P.prepare(p, flipped, k)) for k in range(5)} == sums
    for k in range(5):
        outer = set(data["tables"][k]["outer"].index)
        assert not set(data["tables"][k]["fit"].index) & outer
        assert not set(data["pools"][k].X_fit.index) & outer                   # A0's bins: no block-k label
    with pytest.raises(Exception):
        data["labels"].outer(data["tables"][1]["outer"].index)


def test_commit1_and_commit2_verification_paths_are_untouched():
    reg = R.registration()
    assert R.code_check(reg)                                              # every Step 2A file at its registered digest
    assert K.registration()["id"]
    assert set(R.CODE) <= set(P.CODE)                                     # Step 3A reuses, never edits, those files


def test_registration_is_pinned_bound_to_the_reservation_and_registers_the_code(tmp_path, monkeypatch):
    reg = P.registration()
    assert P.code_check(reg) and reg["curves"]["content_sha256"] == \
        "f53555d95a863960967f03327913c692a6ec65f3e57e11211ce9c6aab55cd270"
    assert reg["a0"]["overrides"] == dict(min_precision_not_subscribe=.952, min_precision_subscribe=.45)
    assert reg["b0"]["inputs"] == list(O.SCORES) and reg["a0"]["inputs"]["score_predicates"] == \
        O.score_predicate_names()
    assert reg["curves"]["implementation"]["step2a"]["canonical_sha256"] == R.registration_pin()["canonical_sha256"]
    want = K.registration()["budgets"]["reserved"]["first_evaluation"]["opaque"]
    b = reg["budget"]
    assert (b["seconds"], b["estimators"]["OPAQUE-B0"]["ceiling"], b["estimators"]["OPAQUE-A0"]["ceiling"]) == \
        (want["seconds"], want["b0"]["boosters"], want["a0"]["forests"])
    assert 5 * b["estimators"]["OPAQUE-A0"]["per_fold"] <= b["estimators"]["OPAQUE-A0"]["ceiling"]
    assert 5 * b["estimators"]["OPAQUE-B0"]["per_fold"] <= b["estimators"]["OPAQUE-B0"]["ceiling"]
    for edit in (dict(budget=dict(b, seconds=7200)), dict(settings_sha256="0" * 64)):
        path = tmp_path / "edited.json"
        path.write_text(json.dumps(dict(reg, **edit)), encoding="utf-8")
        monkeypatch.setattr(P, "REGISTRATION_FILE", str(path))
        with pytest.raises(K.ContractError, match="pinned"):
            P.registration()
    s = P.settings_record(K.registration())                                # the registered settings, zero fits
    assert s["sha"] == reg["settings_sha256"] and s["winners"] == {0: 6, 1: 4, 2: 4, 3: 4, 4: 1}
