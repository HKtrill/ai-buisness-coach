"""Every editable setting reaches the code that is said to read it, and that code uses it. The others do not, for the reason given.

Nothing is fitted and no solver starts: ``readers`` replaces them. ``test_parameters`` shows what a real fit does with every setting."""
from __future__ import annotations

import copy
import dataclasses
import functools
from unittest import mock

import numpy as np
import pytest

from cascade_workbench import procedures as P
from cascade_workbench import schema as S
from cascade_workbench.configuration import WorkbenchConfig

from . import readers

_CONFIG = dict(calibration_method="sigmoid", force_calibration=True, ece_threshold=.9, ece_bins=4, threshold_beta=.5, threshold_low=.3,
               threshold_high=.2, threshold_steps=5)
_forest = lambda prefix: {f"{prefix}{k}": v for k, v in dict(n_estimators=100, max_depth=3, min_samples_leaf=5, max_features="sqrt",
                                                             minority_weight=2.0).items()}
SETS = [dict(learning_rate=.1, max_depth=2, min_child_weight=1., n_estimators=60, reg_alpha=.1, reg_lambda=1., subsample=.8),
        dict(learning_rate=.05, max_depth=3, min_child_weight=5., n_estimators=90, reg_alpha=.2, reg_lambda=2., subsample=.9)]
#: Another allowed value for every editable setting, strong enough to matter on the small synthetic rows.
OTHER = dict(
    glass=dict(
        stage1=dict(C=1., penalty="l1", l1_ratio=.7, calibration_method="isotonic", threshold_beta=.5, threshold_grid=[.1, .4, .02]),
        stage2=dict(min_union_npv_pass1=.9, max_union_leakage_rate_pass1=.05, min_union_support_pass1=300, min_pass1_rules=2, max_pass1_rules=3,
                    min_union_precision_pass2=.4, min_union_support_pass2=150, min_pass2_rules=1, max_pass2_rules=3, min_precision_not_subscribe=.96,
                    max_precision_not_subscribe=.97, max_subscriber_leakage_rate=.02, max_subscriber_leakage_absolute=5, min_support_pass1=200,
                    min_precision_subscribe=.5, max_precision_subscribe=.6, min_recall_subscribe=.2, max_recall_subscribe=.2, min_support_pass2=100,
                    max_complexity=2, max_leakage_rate_depth2=.05, max_leakage_fraction_depth2=.05, diversity_weight=0.,
                    enable_novelty_constraints=False, min_novelty_ratio_pass1=.4, min_novelty_ratio_pass2=.5, **_forest("ranker_")),
        stage3=dict(interactions="zero", learning_rate=.02, max_rounds=500, max_bins=64, max_interaction_bins=16, **_CONFIG),
        stage4=dict(target_recall=.8, alpha=.2)),
    opaque=dict(
        stage1=dict(n_layers=1, width=8, activation="tanh", alpha=.01, learning_rate_init=.02, batch_size=64, pos_ratio=.5, max_epochs=7, patience=3,
                    val_fraction=.25, calibration_method="isotonic", threshold_beta=.5, threshold_grid=[.1, .4, .02]),
        stage2=dict(min_precision_not_subscribe=.99, max_subscriber_leakage_rate=.05, max_subscriber_leakage_absolute=3, min_pass1_coverage=.9,
                    min_band_support_pass1=900, min_precision_subscribe=.5, min_recall_subscribe=.95, recall_denominator="remainder",
                    min_band_support_pass2=900, class_weight=None, pass2_class_weight="balanced_subsample", **_forest(""), **_forest("pass2_")),
        stage3=dict(weighting="unweighted", n_estimators=300, learning_rate=.05, max_depth=3, min_child_weight=2., subsample=.5, colsample_bytree=.5,
                    reg_lambda=1., **_CONFIG),
        stage4=dict(proposals=SETS, class_cuts=[.3, .6])))
#: Other settings that make one of them matter, or read at all.
GIVEN = {("opaque", "stage2.recall_denominator"): dict(min_recall_subscribe=.5), ("opaque", "stage3.threshold_high"): dict(threshold_beta=.5),
         ("glass", "stage3.threshold_high"): dict(threshold_beta=.5)}
#: What arrives where the reader has its own words for the value.
ARRIVES = {"penalty": 1., "interactions": 0}
POLICIES = dict(
    ordering=(dict(family="class_retention", positive_retention=.6, negative_retention=.6), "reliability"),
    positive_retention=(dict(family="class_retention", positive_retention=.6, negative_retention=.6), .7),
    negative_retention=(dict(family="class_retention", positive_retention=.6, negative_retention=.6), .7),
    coverage=(dict(family="coverage", coverage=.6), .7), keep_native_recall=(dict(family="joint", coverage=.5), True),
    effective_recall=(dict(family="recall_target", effective_recall=.6), .7), family=({}, dict(family="recall_target", effective_recall=.6)))


@functools.lru_cache(maxsize=None)
def reference(arm: str) -> WorkbenchConfig:
    return WorkbenchConfig.reference(arm)


@functools.lru_cache(maxsize=None)
def before(arm: str, section: str, given: tuple = ()):
    config = reference(arm)
    return readers.FOLLOW[section](config.change({section: dict(given)}) if given else config)


def _cases():
    return [(arm, x) for arm in S.ARMS for x in S.settings(arm) if x.editable and x.section != "policy"]


@pytest.mark.parametrize("arm, x", _cases(), ids=lambda v: v if isinstance(v, str) else v.path)
def test_the_setting_reaches_its_reader_and_is_used(arm, x):
    given, value = GIVEN.get((arm, x.path), {}), OTHER[arm][x.section][x.name]
    config = reference(arm).change({x.section: {**given, x.name: value}})
    after, old = readers.FOLLOW[x.section](config), before(arm, x.section, tuple(given.items()))
    arrived = after.seen[x.reads.replace(".pass1.", ".").replace(".pass2.", ".")]
    assert ARRIVES.get(x.name, value) in arrived, f"{x.reads} got {arrived}"
    assert ARRIVES.get(x.name, value) not in old.seen.get(x.reads, [])
    assert after.digest != old.digest, "it arrived, and nothing came of it"


def test_the_table_of_other_values_covers_every_editable_setting():
    for arm in S.ARMS:
        assert {f"{s}.{k}" for s, v in OTHER[arm].items() for k in v} == {x.path for x in S.settings(arm) if x.editable and x.section != "policy"}
        assert set(POLICIES) == {x.name for x in S.settings(arm, "policy") if x.editable}


@pytest.mark.parametrize("arm", S.ARMS)
@pytest.mark.parametrize("name", POLICIES)
def test_the_policy_setting_changes_the_cuts(arm, name):
    base, value = POLICIES[name]
    one = reference(arm).override(policy=base) if base else reference(arm)
    two = one.override(policy=value if isinstance(value, dict) else {name: value})
    assert readers.policy(one).digest != readers.policy(two).digest


# =========================================================================== settings that are not offered
_CONFIGS = dict(mode="relaxed", max_jaccard_overlap=.1, max_high_overlap_rules=1, max_feature_reuse_pass1=1, max_feature_reuse_pass2=1)


def _with(arm, **router):
    """The registered settings with one stored router value changed behind the schema's back."""
    base = P.registered()
    if arm == "glass":
        changed = dataclasses.replace(base.stage2, glass_config=dataclasses.replace(base.stage2.glass_config, **router))
    else:
        made = base.stage2.rf_config_factory().to_dict()
        for k, v in router.items():
            (made["constraints"] if k in made["constraints"] else made)[k] = v
        kind = type(base.stage2.rf_config_factory())
        changed = dataclasses.replace(base.stage2, rf_config_factory=lambda: kind.from_dict(copy.deepcopy(made)))
    return mock.patch.object(P, "settings", lambda config: dataclasses.replace(base, stage2=changed))


@pytest.mark.parametrize("arm, name, value", [("glass", k, v) for k, v in _CONFIGS.items()] + [("opaque", "n_inner_folds", 7),
                                                                                             ("opaque", "require_band_ordering", False)])
def test_an_unread_setting_changes_nothing(arm, name, value):
    x = next(x for x in S.settings(arm, "stage2") if x.name == name)
    assert (x.use, x.why) == ("unsupported", "unread")
    with _with(arm, **{name: value}):
        after = readers.router(reference(arm))
    assert after.digest == before(arm, "stage2").digest


def test_the_ranking_forest_never_sees_its_registered_class_weight():
    base = P.registered()
    ranker = dict(base.stage2.ranker, rf_params=dict(base.stage2.ranker["rf_params"], class_weight=None))
    with mock.patch.object(P, "settings", lambda config: dataclasses.replace(base, stage2=dataclasses.replace(base.stage2, ranker=ranker))):
        after = readers.router(reference("glass"))
    assert after.seen["RandomForestClassifier.class_weight"] == ["balanced"] and after.digest == before("glass", "stage2").digest


def test_the_forest_penalties_only_add_a_constant():
    """Every rule of the corrected router carries the same forest confidence, so a penalty on it moves all rules alike."""
    from glass_pipeline.glass_router.ilp_rule_selector.ilp_builder import ILPBuilder
    rules = before("glass", "stage2").params["rules"]
    assert {r.predicted_class for r in rules} == {0, 1} and len({(r.rf_confidence, r.rf_alignment) for r in rules}) == 1
    off, on = ILPBuilder(0., 0.), ILPBuilder(.5, .25)
    for mode in ("precision_first", "recall_first"):
        gaps = [off.adjusted_quality(r, mode) - on.adjusted_quality(r, mode) for r in rules]
        assert gaps == pytest.approx([gaps[0]] * len(rules))


def test_a_seed_of_its_own_breaks_the_stopping_isolation():
    base = P.registered()
    changed = dataclasses.replace(base, mlp=dict(base.mlp, split_seed=7))
    with mock.patch.object(P, "settings", lambda config: changed), pytest.raises(Exception, match="stopping"):
        readers.stage1(reference("opaque"))


LEARNERS = dict(glass=dict(stage1="LogisticRegression", stage3="ExplainableBoostingClassifier"),
                opaque=dict(stage2="RandomForestClassifier", stage3="XGBClassifier"))


@pytest.mark.parametrize("arm, section, learner", [(a, s, n) for a in S.ARMS for s, n in LEARNERS[a].items()])
def test_the_inherited_arguments_stay_the_librarys_own(arm, section, learner):
    given = before(arm, section).params[learner]
    names = [x.name for x in S.settings(arm, section) if x.why == "inherited" and S.library(x)]
    assert names and given
    for x in S.settings(arm, section):
        if x.name in names:
            default = S.library_default(x)
            assert all(p[x.name] == (None if default == "library default" else default) for p in given), x.name


def test_the_hard_coded_arguments_are_what_the_catalogue_states():
    from blackbox_pipeline.models.mlp.estimator import Stage1MLPClassifier
    net = before("opaque", "stage1").params["MLPClassifier"][0]
    assert net["solver"] == "adam" and Stage1MLPClassifier().imbalance == S._lookup(
        next(x for x in S.settings("opaque", "stage1") if x.name == "imbalance").source, {}) == "oversample"
    lr = before("glass", "stage1").params["LogisticRegression"][0]
    known = S.reference_values("glass")["stage1"]
    assert {k: lr[k] for k in ("solver", "max_iter", "class_weight")} == {k: known[k] for k in ("solver", "max_iter", "class_weight")}
    assert before("glass", "stage3").seen["EBM weights"] == ["balanced"]
    xgb = before("opaque", "stage3").params["XGBClassifier"][0]
    assert xgb["tree_method"] == "hist" and xgb["objective"] == S.reference_values("opaque")["stage3"]["objective"]


# =========================================================================== the ends of the allowed ranges
def _ends(x: S.Setting):
    d = x.domain
    step = 1 if d.kind == "integer" else 1e-9
    low = d.low + step * ("low" in d.outside) if np.isfinite(d.low) else None
    high = d.high - step * ("high" in d.outside) if np.isfinite(d.high) else None
    return low, high


@pytest.mark.parametrize("arm", S.ARMS)
@pytest.mark.parametrize("end", (0, 1), ids=("lowest", "highest"))
def test_the_sealed_classes_accept_the_ends_of_every_range(arm, end):
    """All limits of the router at once, and each limit alone: the schema promises nothing that PR 37's own classes refuse."""
    pairs = [(f"min_{k}", f"max_{k}") for k in ("pass1_rules", "pass2_rules", "precision_not_subscribe", "precision_subscribe", "recall_subscribe")]
    for x in S.settings(arm, "stage2"):
        if not (x.editable and x.domain.kind in ("integer", "number")) or _ends(x)[end] is None:
            continue
        value, asked = _ends(x)[end], dict(GIVEN.get((arm, x.path), {}))
        partner = next((p[1 - p.index(x.name)] for p in pairs if x.name in p), None) if arm == "glass" else None
        asked.update({x.name: value}, **({partner: value} if partner else {}))
        built = P.settings(reference(arm).override(stage2=asked)).stage2
        got = built.glass_config.to_dict() if arm == "glass" else built.rf_config_factory().to_dict()
        assert value in (got.get(x.name), got.get("constraints", {}).get(x.name), got.get("rf_params", {}).get(x.name),
                         (got.get("pass2_rf_params") or {}).get(x.name.removeprefix("pass2_")),
                         built.ranker["rf_params"].get(x.name.removeprefix("ranker_"))), x.path


def test_scikit_learn_accepts_the_ends_of_the_first_stages():
    low = dict(glass=dict(C=1e-12, l1_ratio=0.), opaque=dict(n_layers=1, width=1, alpha=0., learning_rate_init=1e-12, batch_size=1, pos_ratio=0.,
                                                             max_epochs=1, patience=1))
    for arm in S.ARMS:
        readers.stage1(reference(arm).override(stage1=low[arm]))
    readers.stage1(reference("glass").override(stage1=dict(C=1e12, l1_ratio=1.)))


def test_the_later_stages_run_at_the_ends_of_their_ranges():
    """The sealed calibration, cut and arbiter code at the extreme values. The boosted models are recorders here and accept everything."""
    grid = dict(threshold_low=1e-9, threshold_high=1 - 1e-9, threshold_steps=2, ece_bins=2, threshold_beta=1e-9)
    low = dict(glass=dict(learning_rate=1e-9, max_rounds=1, max_bins=2, max_interaction_bins=2, ece_threshold=0., **grid),
               opaque=dict(n_estimators=1, learning_rate=1e-9, max_depth=0, min_child_weight=0., subsample=1e-9, colsample_bytree=1e-9, reg_lambda=0.,
                           ece_threshold=1., **grid))
    for arm in S.ARMS:
        assert readers.stage3(reference(arm).override(stage3=low[arm])).digest != before(arm, "stage3").digest
    for change in (dict(target_recall=1., alpha=0.), dict(target_recall=1e-9, alpha=1.)):
        readers.stage4(reference("glass").override(stage4=change))
    readers.stage4(reference("opaque").override(stage4=dict(proposals=SETS[:1], class_cuts=[1e-9, 1 - 1e-9])))
