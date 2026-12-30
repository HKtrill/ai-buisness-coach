"""What each input adds to the raw margin of a boosted-tree model (``attribution``). Synthetic rows: no value is a result.

The expected values come from the definition: every order in which the inputs of a row can become known, on every tree, with the cover of the training rows
for what is not known yet. Nothing of XGBoost's own explanation code takes part in them."""
from __future__ import annotations

import json
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
import pytest
import xgboost
from scipy.special import expit

from cascade_workbench import attribution as A

NAMES = ["stage1_proba", "stage2_proba", "stage2_pass1", "stage3_proba"]


def rows(n=400, seed=3):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"stage1_proba": rng.random(n), "stage2_proba": np.where(rng.random(n) < .2, np.nan, rng.random(n)),
                      "stage2_pass1": (rng.random(n) < .5).astype(float), "stage3_proba": rng.random(n)}, index=1000 + np.arange(n))
    score = X.stage1_proba + 2 * X.stage3_proba * X.stage2_pass1 + X.stage2_proba.fillna(.9)
    return X, (score + .3 * rng.standard_normal(n) > 1.9).astype(int)


def model_of(**changes):
    return xgboost.XGBClassifier(**dict(dict(n_estimators=6, max_depth=3, learning_rate=.4, random_state=0, n_jobs=1), **changes))


def fitted(X, y, **changes):
    return model_of(**changes).fit(X, y)


# =========================================================================== the definition, worked out by hand
def expected(model, X, trees):
    """The Shapley value of every input for every row, and the bias, from the trees as the model stores them. An input that is not known sends a row down both
    branches, weighted by the training rows that went there."""
    forest = json.loads(bytes(model.get_booster().save_raw("json")))["learner"]["gradient_booster"]["model"]["trees"][:trees]
    names = list(X)
    whole = {frozenset(s): np.zeros(len(X)) for n in range(len(names) + 1) for s in combinations(range(len(names)), n)}
    for tree in forest:
        for s in whole:
            whole[s] += [_value(tree, 0, row, s) for row in X.to_numpy(np.float32)]
    n, out = len(names), np.zeros((len(X), len(names)))
    for i in range(n):
        for s in (s for s in whole if i not in s):
            out[:, i] += factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n) * (whole[s | {i}] - whole[s])
    base = model.predict(X, output_margin=True, iteration_range=(0, trees)).astype(float) - whole[frozenset(range(n))]
    return out, base + whole[frozenset()]


def _value(t, node, row, known):
    left, right = t["left_children"][node], t["right_children"][node]
    if left == -1:
        return t["split_conditions"][node]                           # a leaf keeps its value here
    if t["split_indices"][node] in known:
        v = row[t["split_indices"][node]]
        go_left = bool(t["default_left"][node]) if np.isnan(v) else v < np.float32(t["split_conditions"][node])
        return _value(t, left if go_left else right, row, known)
    a, b = t["sum_hessian"][left], t["sum_hessian"][right]
    return (a * _value(t, left, row, known) + b * _value(t, right, row, known)) / (a + b)


def test_the_values_are_those_of_the_definition():
    X, y = rows()
    model, some = fitted(X, y), X.iloc[:25]
    assert some.stage2_proba.isna().any()                            # a missing input is part of the check
    found = A.explain(model, some)
    values, bias = expected(model, some, 6)
    assert np.abs(values).max() > .3                                 # there is something to explain
    np.testing.assert_allclose(found.values, values, atol=2e-5)
    np.testing.assert_allclose(found.bias, bias, atol=2e-5)
    assert found.inputs == tuple(NAMES) and list(found.rows) == list(some.index) and found.trees == 6


def test_they_add_up_to_the_margin_and_the_margin_to_the_score():
    X, y = rows()
    model = fitted(X, y, n_estimators=300, learning_rate=.05)
    found = A.explain(model, X)
    whole = found.frame()
    np.testing.assert_allclose(whole[[*NAMES, A.BIAS]].sum(axis=1), model.predict(X, output_margin=True), atol=1e-5)
    np.testing.assert_allclose(expit(whole.margin), model.predict_proba(X)[:, 1], atol=3e-7)
    said = found.diagnosis()
    assert said["rows"] == 400 and 0 < said["largest_gap"] <= said["criterion_there"] < 1e-3 and said["largest_share_of_criterion"] <= 1
    assert not np.allclose(whole[[*NAMES, A.BIAS]].sum(axis=1), found.score, atol=.01)      # they do not add up to the score


def test_they_add_up_with_the_registered_parameters_too():
    """The 1,600 trees of Stage 3, and all twelve sets of parameters that can win in Stage 4, learned on made-up rows. Every tree adds some rounding."""
    from cascade_workbench.configuration import WorkbenchConfig
    from corrected_stage4 import step4a as S
    X, y = rows(6000)
    three, fit = WorkbenchConfig.reference("opaque").values("stage3"), S.n.MetaXGB([]).estimator.fit
    names = ("n_estimators", "learning_rate", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "reg_lambda")
    models = [fitted(X, y, **{n: three[n] for n in names}), *(fit(p, X, y, sample_weight=np.where(y, 3., 1.)) for p in S.proposals())]
    found = [A.explain(m, X.iloc[:400]) for m in models]             # a sum that does not meet the criterion is an error here
    assert len(found) == 13 and found[0].trees == 1600 and max(f.trees for f in found[1:]) >= 500
    assert max(f.diagnosis()["largest_share_of_criterion"] for f in found) < .5, "the trials behind the criterion"


def test_only_the_trees_that_the_prediction_uses_are_explained():
    X, y = rows()
    model = model_of(n_estimators=200, learning_rate=.6, early_stopping_rounds=3)
    model.fit(X.iloc[:300], y.iloc[:300], eval_set=[(X.iloc[300:], y.iloc[300:])], verbose=False)
    used = model.best_iteration + 1
    assert used < model.get_booster().num_boosted_rounds()
    found = A.explain(model, X.iloc[:10])
    values, bias = expected(model, X.iloc[:10], used)
    assert found.trees == used
    np.testing.assert_allclose(found.values, values, atol=2e-5)
    np.testing.assert_allclose(found.bias, bias, atol=2e-5)


def test_a_model_fitted_on_a_bare_array_is_explained_by_place():
    X, y = rows()
    model = xgboost.XGBClassifier(n_estimators=6, max_depth=3, random_state=0, n_jobs=1).fit(X.to_numpy(), y)
    with pytest.raises(A.AttributionError, match="reads its inputs in the order"):
        A.explain(model, X)
    named = A.explain(model, X, as_array=True)
    np.testing.assert_allclose(named.values, A.explain(fitted(X, y, learning_rate=.3), X).values, atol=1e-6)


# =========================================================================== what it refuses to explain
@pytest.mark.filterwarnings("ignore:.*gblinear")
def test_other_inputs_and_other_models_are_refused():
    X, y = rows()
    model = fitted(X, y)
    for changed, said in ((X[NAMES[::-1]], "in the order"), (X.rename(columns={"stage1_proba": "p1"}), "in the order"), (X[NAMES[:3]], "reads 4 inputs"),
                          (X.iloc[:0], "at least one row"), (X.to_numpy(), "a table")):
        with pytest.raises(A.AttributionError, match=said):
            A.explain(model, changed)
    others = ((xgboost.XGBRegressor(n_estimators=2).fit(X, y), "no TreeSHAP values here"), (fitted(X.fillna(0), y, booster="gblinear", max_depth=None),
                                                                                              "gblinear booster"),
              (fitted(X, y, objective="binary:hinge"), "binary:hinge"))
    for other, said in others:
        with pytest.raises(A.AttributionError, match=said):
            A.explain(other, X)


@pytest.mark.parametrize("change, said", [(lambda parts: parts + np.array([[1e-3, 0, 0, 0, 0]]), "do not add up"), (lambda parts: parts[:, :-1], "gave"),
                                          (lambda parts: parts * np.nan, "not finite")])
def test_values_that_do_not_belong_to_the_margin_are_not_shown(monkeypatch, change, said):
    X, y = rows()
    model, real = fitted(X, y), xgboost.Booster.predict

    def other(self, data, **asked):
        out = real(self, data, **asked)
        return change(out) if asked.get("pred_contribs") else out
    monkeypatch.setattr(xgboost.Booster, "predict", other)
    with pytest.raises(A.AttributionError, match=said):
        A.explain(model, X)


def test_a_score_that_does_not_follow_from_the_margin_is_not_shown(monkeypatch):
    X, y = rows()
    model, real = fitted(X, y), xgboost.XGBClassifier.predict_proba
    monkeypatch.setattr(xgboost.XGBClassifier, "predict_proba", lambda self, data: real(self, data) * (1 - 1e-5))
    with pytest.raises(A.AttributionError, match="logistic function of the margin"):
        A.explain(model, X)


def test_the_criterion_is_the_stated_rule_and_an_error_in_the_sixth_digit_breaks_it(monkeypatch):
    X, y = rows()
    model, real = fitted(X, y), xgboost.Booster.predict
    found = A.explain(model, X)
    assert (found.criterion == 6 * 2. ** -24 * np.abs(np.column_stack([found.values, found.bias])).sum(axis=1)).all() and found.criterion.max() < 3e-6

    def other(self, data, **asked):
        out = real(self, data, **asked)
        if asked.get("pred_contribs"):
            out[7, 0] += 4e-6
        return out
    monkeypatch.setattr(xgboost.Booster, "predict", other)
    with pytest.raises(A.AttributionError, match="in 1 of 400 rows the contributions do not add up to the raw margin") as said:
        A.explain(model, X)
    assert said.value.facts["fields"] == [dict(field="raw margin", values=400, differing=1, largest=pytest.approx(4e-6, rel=.3))]


def test_the_criterion_is_no_proven_bound_of_the_sum_and_nobody_says_so():
    """The proven bound of a sum of 32-bit numbers has the absolute addends in it. Those are the leaf values of the trees. The criterion has the parts, which
    are sums of leaf values, and in some rows of this model these are smaller. So the criterion is a rule that rests on trials."""
    X, y = rows()
    model = fitted(X, y, n_estimators=250, learning_rate=.05)
    found, booster = A.explain(model, X), model.get_booster()
    trees = json.loads(bytes(booster.save_raw("json")))["learner"]["gradient_booster"]["model"]["trees"]
    leaves = booster.predict(xgboost.DMatrix(X), pred_leaf=True).astype(int)
    addends = sum(np.abs(np.asarray(t["split_conditions"], float)[leaves[:, i]]) for i, t in enumerate(trees))
    parts = np.abs(np.column_stack([found.values, found.bias])).sum(axis=1)
    assert (addends > parts).any() and (found.gap <= found.criterion / 2).all()
    assert "no proven bound" in A.__doc__ and "Rounding explains" not in A.__doc__


# =========================================================================== by stage
def test_the_stages_add_up_to_the_same_and_nothing_is_counted_twice():
    X, y = rows()
    found = A.explain(fitted(X, y), X)
    groups, single = A.by_stage(found), found.frame()
    assert list(groups) == ["Stage 1", "Stage 2", "Stage 3", A.BIAS]
    np.testing.assert_array_equal(groups["Stage 1"], single.stage1_proba)
    np.testing.assert_allclose(groups["Stage 2"], single.stage2_proba + single.stage2_pass1, atol=1e-15)
    np.testing.assert_allclose(groups.sum(axis=1), single[[*NAMES, A.BIAS]].sum(axis=1), atol=1e-14)
    names = A.groups_of(tuple(NAMES))
    assert sorted(n for v in names.values() for n in v) == sorted(NAMES)


def test_every_registered_input_of_stage_4_has_its_stage_and_an_unknown_one_stands_apart():
    from feature_research.stage4_nested import STAGE4_FEATURES
    assert set(STAGE4_FEATURES) == set(A.ORIGIN)
    assert A.groups_of(tuple(STAGE4_FEATURES)) == {"Stage 1": ["stage1_proba"], "Stage 2": [c for c in STAGE4_FEATURES if c.startswith("stage2_")],
                                                   "Stage 3": ["stage3_proba"]}
    X, y = rows()
    odd = X.rename(columns={"stage2_pass1": "something_else"})
    groups = A.by_stage(A.explain(fitted(odd, y), odd))
    assert list(groups) == ["Stage 1", "Stage 2", "Stage 3", A.OTHER, A.BIAS]


def test_the_mean_size_describes_the_rows_and_gives_shares_of_one():
    X, y = rows()
    found = A.explain(fitted(X, y), X)
    size = A.share(found).set_index("input")
    np.testing.assert_allclose(size.mean_size[NAMES], np.abs(found.values).mean(axis=0))
    assert size["share"].sum() == pytest.approx(1) and list(size.mean_size) == sorted(size.mean_size, reverse=True)
