"""Synthetic tests of the Step 4A fitting-side screens (selective_cascade.screens): bands, the E3 router-evidence
gate, the feature-region gate with its Bonferroni level and support, the block and fold rules and the
dispositions. No archive, fit or outer row is used."""
import types

import numpy as np
import pandas as pd
import pytest

from feature_research import research_records as records
from selective_cascade import screens as S


def fold_data(k, rng, n=4000, uncertain_err=.35, routed_err=.10, region_err=None):
    a = np.where(rng.random(n) < .5, 1, 0)
    routed = rng.random(n) < .6
    region = rng.random(n) < .25
    p = np.where(routed, routed_err, uncertain_err)
    if region_err is not None:
        p = np.where(region, region_err, .10)
    y = np.where(rng.random(n) < p, 1 - a, a)
    block = np.array([j for j in range(5) if j != k])[rng.integers(0, 4, n)]
    score = rng.random(n)
    return dict(action=a, y=y, band=S.class_bands(score, a), block=block, routed=routed, region=region, score=score)


def test_class_bands_are_equal_count_within_each_issued_class():
    rng = np.random.default_rng(0)
    a = np.r_[np.ones(500), np.zeros(300), -np.ones(50)].astype(int)
    s = rng.random(850)
    b = S.class_bands(s, a)
    assert (b[a == -1] == -1).all()
    assert np.bincount(b[a == 1]).tolist() == [50] * 10 and np.bincount(b[a == 0]).tolist() == [30] * 10
    top = np.argmax(np.where(a == 1, s, -1))
    assert b[top] == 0                                          # band 0 holds the highest scores
    with pytest.raises(Exception):
        S.class_bands(np.where(a == 1, np.nan, s), a)


def test_e3_gate_positive_when_planted_and_negative_under_the_null():
    rng = np.random.default_rng(1)
    pos = S.e3_screen({k: fold_data(k, rng) for k in S.FOLDS})
    assert pos["gate"] == "positive" and pos["cross_fold"]["same_sign_folds"] >= 4
    assert all(f["blocks_present"] == 4 for f in pos["folds"].values())
    null = S.e3_screen({k: fold_data(k, rng, uncertain_err=.2, routed_err=.2) for k in S.FOLDS})
    assert null["gate"] == "negative"


def test_e3_needs_four_consistent_blocks():
    rng = np.random.default_rng(2)
    f = fold_data(0, rng)
    r = S.e3_fold(f["action"], f["y"], f["band"], f["block"], f["routed"])
    assert r["fold_result"] == "positive"
    flip = f["block"] == 1                                       # one block where routed rows err more
    y = f["y"].copy()
    y[flip] = np.where(rng.random(flip.sum()) < np.where(f["routed"][flip], .6, .02), 1 - f["action"][flip],
                       f["action"][flip])
    r2 = S.e3_fold(f["action"], y, f["band"], f["block"], f["routed"])
    assert r2["blocks_same_sign"] <= 3 and r2["fold_result"] == "negative"


def test_e3_insufficient_evidence_on_tiny_folds():
    rng = np.random.default_rng(3)
    f = fold_data(0, rng, n=60)
    assert S.e3_fold(f["action"], f["y"], f["band"], f["block"], f["routed"])["fold_result"] == "insufficient evidence"


def test_cross_fold_rule_counts_same_sign_positive_folds():
    mk = lambda r, d: dict(fold_result=r, weighted_delta=d)                     # noqa: E731
    assert S.cross_fold({str(k): mk("positive", .1) for k in range(4)} | {"4": mk("negative", .1)})["passed"]
    assert not S.cross_fold({str(k): mk("positive", .1 if k < 3 else -.1) for k in range(5)})["passed"]


def _regions(f):
    bins = pd.DataFrame({"b_hit": f["region"].astype(int), "b_rare": (np.arange(len(f["region"])) % 400 == 0)
                         .astype(int)})
    cat = pd.DataFrame({c: np.where(f["region"], "x", "y") if c == "job" else "a" for c in S.CATEGORICAL})
    return S.regions_of(bins, cat)


def test_feature_gate_finds_a_planted_region_with_bonferroni_intervals():
    rng = np.random.default_rng(4)
    folds = {}
    for k in S.FOLDS:
        f = fold_data(k, rng, region_err=.40)
        folds[k] = dict(f, regions=_regions(f))
    res = S.feature_screen(folds)
    assert "bin:b_hit|positive" in res["passing"] and "job=x|negative" in res["passing"]
    assert "bin:b_rare|positive" not in res["passing"]                       # unsupported in every fold
    R = res["R"]["0"]
    assert R == 2 + 2 + 8 and res["levels"]["0"] == pytest.approx(1 - .05 / R)
    assert res["gate"] == "positive"


def test_feature_gate_negative_under_the_null_and_when_a_fold_lacks_the_region():
    rng = np.random.default_rng(5)
    folds = {}
    for k in S.FOLDS:
        f = fold_data(k, rng, region_err=.10)
        folds[k] = dict(f, regions=_regions(f))
    assert S.feature_screen(folds)["gate"] == "negative"
    folds = {}
    for k in S.FOLDS:
        f = fold_data(k, rng, region_err=.40)
        reg = _regions(f)
        if k == 2:
            reg.pop("bin:b_hit")
        folds[k] = dict(f, regions=reg)
    res = S.feature_screen(folds)
    assert res["regions"]["bin:b_hit|positive"]["supported_every_fold"] is False
    assert "bin:b_hit|positive" not in res["passing"]


def test_regions_refuse_a_non_binary_bin():
    with pytest.raises(Exception, match="binary"):
        S.regions_of(pd.DataFrame({"b": [0, 2]}), pd.DataFrame({c: ["a", "b"] for c in S.CATEGORICAL}))


def test_dispositions_never_open_a_branch():
    neg = dict(e3=dict(gate="negative"), feature=dict(gate="negative", passing=[]))
    pos = dict(e3=dict(gate="positive"), feature=dict(gate="positive", passing=["job=x|negative"]))
    d = S.dispositions({"GLASS-A0": neg, "OPAQUE-B0": pos, "OPAQUE-A0": neg})
    assert d["GLASS-B"]["disposition"] == "unopened: gate negative"
    assert d["OPAQUE-C"]["disposition"] == "eligible: hypothesis required" and d["OPAQUE-C"]["basis"] == ["OPAQUE-B0"]
    assert d["feature_conditioned.OPAQUE-B0"]["regions"] == ["job=x|negative"]
    assert all("open" not in v["disposition"].split(":")[0] or v["disposition"].startswith("unopened")
               for v in d.values())


def test_compute_is_deterministic_and_fit_free():
    rng = np.random.default_rng(6)
    folds, regions = {}, {}
    for k in S.FOLDS:
        f = fold_data(k, rng, n=1500)
        f["rows"] = np.arange(1500) + 10000 * k
        folds[k] = f
        regions[k] = _regions(f)
    block_of = lambda rows: folds[int(rows[0] // 10000)]["block"]                    # noqa: E731
    b1, a1 = S.compute("OPAQUE-B0", folds, regions, block_of)
    b2, a2 = S.compute("OPAQUE-B0", folds, regions, block_of)
    assert records.content_digest(dict(b=b1)) == records.content_digest(dict(b=b2))
    assert b1["estimator_fits"] == 0 and b1["outer_access"]["outer_rows_used"] == 0 and set(a1) == set(a2)
    assert b1["outer_access"]["outer_labels_released"] is False and "structural" in b1["outer_access"]
    assert b1["decisions"]["0"]["issued_positive"] + b1["decisions"]["0"]["issued_negative"] == 1500


# =========================================================================== evidence limitations
def _mk(result, delta=.1, assessable=True):
    return dict(fold_result=result, weighted_delta=delta, assessable=assessable)


@pytest.mark.parametrize("folds, want", [
    (["positive"] * 4 + ["na"], "positive"),
    (["positive"] * 3 + ["na", "negative"], "not assessable"),
    (["positive"] * 2 + ["na", "negative", "negative"], "negative"),
    (["positive"] * 3 + ["na", "na"], "not assessable"),
    (["negative"] * 3 + ["na", "na"], "negative"),
    (["positive"] * 5, "positive"),
])
def test_conclusions_never_rest_on_missing_folds(folds, want):
    f = {str(k): (_mk("not assessable", None, False) if r == "na" else _mk(r)) for k, r in enumerate(folds)}
    assert S.cross_fold(f)["conclusion"] == want


def test_a_non_assessable_fold_carries_its_limitation_and_no_statistic():
    rng = np.random.default_rng(7)
    folds = {k: fold_data(k, rng) for k in S.FOLDS}
    folds[3] = dict(assessable=False, limitation="no lock in this fold, so no decisions at the locks")
    res = S.e3_screen(folds)
    assert res["folds"]["3"]["fold_result"] == "not assessable" and res["folds"]["3"]["weighted_delta"] is None
    assert res["gate"] == "positive" and res["cross_fold"]["non_assessable_folds"] == 1
    for k in (0, 1):
        folds[k] = fold_data(k, rng, uncertain_err=.2, routed_err=.2)
    assert S.e3_screen(folds)["gate"] == "negative"
    folds[0] = fold_data(0, rng)
    assert S.e3_screen(folds)["gate"] == "not assessable"


def test_feature_regions_cannot_pass_without_support_on_every_fold():
    rng = np.random.default_rng(8)
    folds = {}
    for k in S.FOLDS:
        f = fold_data(k, rng, region_err=.40)
        folds[k] = dict(f, regions=_regions(f))
    folds[3] = dict(assessable=False, limitation="no lock in this fold, so no decisions at the locks")
    res = S.feature_screen(folds)
    assert res["passing"] == [] and res["gate"] == "not assessable"
    assert res["regions"]["bin:b_hit|positive"]["conclusion"] == "not assessable"
    assert res["regions"]["bin:b_rare|positive"]["conclusion"] == "negative"      # unsupported where assessed
    d = S.dispositions({"GLASS-A0": dict(e3=dict(gate="not assessable"), feature=res)})
    assert d["GLASS-B"]["disposition"].startswith("unopened: screen not assessable")
    assert "not a negative finding" in d["feature_conditioned.GLASS-A0"]["disposition"]


# =========================================================================== GLASS-A0 out-of-fold provenance
class _Served:
    """A stand-in serving copy: rules are column names; a row is routed when any of its rule columns is 1."""

    def __init__(self, X, y, folds=5, seed=0, tamper=None):
        from sklearn.model_selection import StratifiedKFold
        self.config = types.SimpleNamespace(pass1_oof_folds=folds, random_state=seed)
        plan = np.full(len(y), -1)
        for j, (_, va) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)):
            plan[va] = j
        self.inner_fold_id_ = plan
        self.inner_pass1_rules_ = [["b1"] if j % 2 else ["b0"] for j in range(folds)]
        routed = np.zeros(len(y), bool)
        for j, r in enumerate(self.inner_pass1_rules_):
            routed[plan == j] = self._rules_mask(r, X.iloc[np.flatnonzero(plan == j)])
        self.fit_report_ = dict(remainder_mask=~routed)
        self.inner_feature_pathway_ = dict(pathway="t", plan=plan.tolist())
        if tamper == "plan":
            self.inner_fold_id_ = np.roll(plan, 1)
        if tamper == "mask":
            self.fit_report_ = dict(remainder_mask=routed)
        if tamper == "bins":
            self.inner_feature_pathway_ = dict(pathway="other")

    def _rules_mask(self, rules, X):
        return X[rules].to_numpy().astype(bool).any(axis=1)


class _Provider:
    def __init__(self, X):
        self.X = X

    def __call__(self, X, y, plan):
        return {j: self.X for j in range(5)}

    def provenance(self, plan):
        return dict(pathway="t", plan=np.asarray(plan).tolist())


def _glass_prep(n=600, seed=0):
    from selective_cascade import glass_a0 as GA0
    rng = np.random.default_rng(seed)
    honest = rng.choice([GA0.F_POS, GA0.F_NEG, GA0.F_OPEN], n, p=[.2, .4, .4])
    rem = honest == GA0.F_OPEN
    y = (rng.random(n) < .2).astype(int)
    X_rem = pd.DataFrame({"b0": (rng.random(rem.sum()) < .3).astype(int), "b1": (rng.random(rem.sum()) < .3)
                          .astype(int)}, index=np.flatnonzero(rem))
    prep = dict(rows=np.arange(n), y=y, block=np.array([1, 2, 3, 4])[rng.integers(0, 4, n)],
                filter=dict(honest=honest), remainder=rem, X_rem=X_rem, y_rem=y[rem], provider=_Provider(X_rem),
                bins=None)
    table = pd.DataFrame({GA0.EBM_P: rng.random(n), "route": np.where(rng.random(n) < .5, "pass1", "uncertain")})
    return prep, table


def test_glass_rule_decisions_are_the_out_of_fold_pass1_lineage():
    from selective_cascade import glass_a0 as GA0
    prep, table = _glass_prep()
    served = _Served(prep["X_rem"], prep["y_rem"])
    lk = dict(status="locked", candidate="filter+pass1", rules=dict(pass1=[{}], pass2=[]))
    f = S.glass_fold(0, prep, lk, table, lambda k: served)
    rem = np.flatnonzero(prep["remainder"])
    routed = ~served.fit_report_["remainder_mask"]
    assert f["assessable"] and np.array_equal(f["action"][rem], np.where(routed, 0, GA0.ABSTAIN))
    assert f["provenance"]["rule_decisions"].startswith("out-of-fold Pass 1")
    honest = prep["filter"]["honest"]
    assert (f["action"][honest == GA0.F_POS] == 1).all() and (f["action"][honest == GA0.F_NEG] == 0).all()


@pytest.mark.parametrize("tamper, match", [("plan", "inner plan"), ("mask", "recorded remainder"),
                                           ("bins", "fingerprints")])
def test_a_rebuilt_lineage_that_does_not_authenticate_is_refused(tamper, match):
    prep, table = _glass_prep()
    served = _Served(prep["X_rem"], prep["y_rem"], tamper=tamper)
    lk = dict(status="locked", candidate="filter+pass1", rules=dict(pass1=[{}], pass2=[]))
    with pytest.raises(Exception, match=match):
        S.glass_fold(0, prep, lk, table, lambda k: served)


@pytest.mark.parametrize("lk, why", [
    (dict(status="infeasible", candidate=None, rules=dict(pass1=[{}], pass2=[])), "no lock"),
    (dict(status="locked", candidate="filter+pass1+pass2", rules=dict(pass1=[{}], pass2=[{}])), "Pass 2"),
])
def test_glass_folds_without_honest_decisions_are_not_assessable(lk, why):
    prep, table = _glass_prep()
    f = S.glass_fold(0, prep, lk, table, lambda k: pytest.fail("no rule decisions are needed"))
    assert f["assessable"] is False and why in f["limitation"] and "action" not in f


def test_glass_feature_screen_cannot_be_positive_with_a_fold_without_a_lock():
    """GLASS-A0 fold 3 has no lock: support on every fold cannot be established, so the feature gate can only be
    negative or not assessable; E3 stays able to pass on four assessable positive folds."""
    rng = np.random.default_rng(11)
    folds = {}
    for k in S.FOLDS:
        f = fold_data(k, rng, region_err=.40)
        folds[k] = dict(f, regions=_regions(f))
    folds[3] = dict(assessable=False, limitation="no lock in this fold, so no decisions at the locks")
    feat = S.feature_screen(folds)
    assert feat["positive_possible"] is False and "fold(s) 3 not assessable" in feat["structural_limit"]
    assert feat["gate"] in ("negative", "not assessable") and feat["passing"] == []
    e3 = S.e3_screen({k: (v if v.get("assessable", True) is False else dict(v)) for k, v in folds.items()})
    assert e3["positive_possible"] is True and e3["fold_results"]["not assessable"] == 1
    d = S.dispositions({"GLASS-A0": dict(e3=e3, feature=feat)})
    assert "impossible for this prototype under the current evidence" in d["feature_conditioned.GLASS-A0"]["disposition"]
    folds[2] = dict(assessable=False, limitation="no lock in this fold, so no decisions at the locks")
    assert S.e3_screen(folds)["positive_possible"] is False


def test_fold_results_keep_insufficient_evidence_apart_from_non_assessable_and_negative():
    rng = np.random.default_rng(12)
    folds = {k: fold_data(k, rng, uncertain_err=.2, routed_err=.2) for k in S.FOLDS}
    folds[0] = fold_data(0, rng, n=60)                                        # assessable, no supported cell
    folds[4] = dict(assessable=False, limitation="no lock in this fold, so no decisions at the locks")
    tally = S.e3_screen(folds)["fold_results"]
    assert tally["insufficient evidence"] == 1 and tally["not assessable"] == 1 and tally["negative"] == 3
