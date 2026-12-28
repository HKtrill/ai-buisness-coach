"""The configuration schema, its profiles, and what a configuration refuses, keeps and identifies."""
from __future__ import annotations

import copy
import dataclasses
import json
import math

import pytest

from cascade_workbench import configuration as C
from cascade_workbench import manifest as M
from cascade_workbench import procedures as P
from cascade_workbench import schema as S
from cascade_workbench.configuration import WorkbenchConfig, profiles
from cascade_workbench.schema import ConfigurationError

from .test_consumption import OTHER

ARMS = S.ARMS


@pytest.fixture(scope="module")
def refs():
    return {a: WorkbenchConfig.reference(a) for a in ARMS}


def refused(run, *words):
    with pytest.raises(ConfigurationError) as exc:
        run()
    text = str(exc.value)
    for w in words:
        assert w in text, f"{w!r} is not in: {text}"
    return exc.value


# =========================================================================== the catalogue
@pytest.mark.parametrize("arm", ARMS)
def test_the_catalogue_is_complete_and_unambiguous(arm):
    paths = [x.path for x in S.settings(arm)]
    assert len(paths) == len(set(paths))
    for x in S.settings(arm):
        assert x.use in S.USES and x.what and (x.use not in ("frozen", "unsupported") or x.why in S.REASONS), x.path
        if x.editable:
            assert x.domain and x.reads and not x.why, x.path
            assert x.use == ("policy" if x.section == "policy" or x.name == "class_cuts" else "refit"), x.path
            assert set(x.when) <= {y.name for y in S.CATALOGUE[arm][x.section]}, x.path


def test_every_field_of_the_sealed_configuration_classes_has_a_disposition():
    """A setting that PR 37 or PR 47 stores cannot be missing from the catalogue: it is listed as editable, frozen or unsupported."""
    base = P.registered()
    names = lambda arm, section: {x.name for x in S.settings(arm, section)}
    router = set(base.stage2.glass_config.to_dict()) - {"contract_provenance"}
    assert router <= names("glass", "stage2")
    assert {f"ranker_{k}" for k in base.stage2.ranker["rf_params"]} <= names("glass", "stage2")
    rf = base.stage2.rf_config_factory().to_dict()
    forest = {*rf["rf_params"], *(f"pass2_{k}" for k in rf["rf_params"])}
    assert (set(rf) - {"rf_params", "pass2_rf_params", "constraints"}) | set(rf["constraints"]) | forest <= names("opaque", "stage2")
    renamed = dict(beta="threshold_beta")
    for arm, stage in (("glass", base.ebm), ("opaque", base.xgb)):
        assert {renamed.get(k, k) for k in (*stage["params"], *stage["config"])} <= names(arm, "stage3")
    for arm, stage in (("glass", base.lr), ("opaque", base.mlp)):
        stored = {*stage["params"], *stage.get("fixed", {}), *stage} - {"params", "fixed"}
        described = {"estimator", "stopping", "record", "warnings"}     # sentences of the registration, not values
        assert stored - described <= names(arm, "stage1"), stored - names(arm, "stage1")


def test_every_argument_of_the_sealed_stages_has_a_disposition():
    """An argument the corrected procedures leave at its default is a setting as well, even if no configuration can reach it."""
    import inspect
    from blackbox_pipeline.models.meta_xgb.estimator import MetaXGBEstimator
    from blackbox_pipeline.models.mlp.estimator import Stage1MLPClassifier
    from blackbox_pipeline.models.mlp.stage import CalibratedStage1MLP
    from blackbox_pipeline.models.rf_router.forest import ForestTrainer
    from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import ILPRuleSelector
    from glass_pipeline.glass_router.rule_generator.rule_generator import RuleGenerator
    from glass_pipeline.lr.lr_stage_calibrated import CalibratedLRStage
    from shared.stage3.calibration import Stage3Calibrator
    from shared.stage3.thresholding import F2ThresholdSelector
    named = {"pass1": "not_subscribe", "pass2": "subscribe"}
    ours = {f"{end}_precision_{p}": f"{end}_precision_{n}" for end in ("min", "max") for p, n in named.items()}
    ours |= {f"{end}_recall_pass2": f"{end}_recall_subscribe" for end in ("min", "max")}
    ours |= {f"max_subscriber_leakage_{k}_pass1": f"max_subscriber_leakage_{k}" for k in ("rate", "absolute")}
    ours |= dict(diversity_penalty="diversity_weight", max_base_reuse_pass1="max_feature_usage", max_base_reuse_pass2="max_feature_usage",
                 stabilize_balanced_saga="saga_guard", hidden_layer_sizes="width", method="calibration_method", force="force_calibration",
                 beta="threshold_beta", low="threshold_low", high="threshold_high", steps="threshold_steps")
    ours |= dict.fromkeys(("tune_hyperparameters", "n_trials", "tune_cv_folds", "pruner_startup_trials", "pruner_warmup_steps"), "tuning")
    parts = {"self", "segment_builder", "rf_model", "rule_logger", "rule_prefixes", "config", "config_overrides", "params", "space"}
    superseded = {"min_novelty_greedy", "greedy_hard_novelty_cutoff", "min_absolute_new_samples"}       # the selector says so itself
    for arm, section, classes in (("glass", "stage1", (CalibratedLRStage,)), ("glass", "stage2", (RuleGenerator, ILPRuleSelector)),
                                  ("opaque", "stage1", (CalibratedStage1MLP, Stage1MLPClassifier)), ("opaque", "stage2", (ForestTrainer,)),
                                  ("glass", "stage3", (Stage3Calibrator, F2ThresholdSelector)), ("opaque", "stage4", (MetaXGBEstimator,))):
        known = {x.name for x in S.settings(arm, section)}
        for made in classes:
            asked = {ours.get(k, k) for k in set(inspect.signature(made.__init__).parameters) - parts - superseded}
            assert asked <= known, f"{made.__name__}: {asked - known}"


@pytest.mark.parametrize("arm", ARMS)
def test_the_reference_values_come_from_the_registrations(arm, refs):
    """Read again here, by the shortest way, and compared value by value."""
    from corrected_cascade import registration as R
    from corrected_stage4 import step4a
    from feature_research import stage4_nested as N
    p, base, v = R.procedures(R.load()), P.registered(), refs[arm].values()
    one = p["stage1"]["lr" if arm == "glass" else "mlp"]
    fixed = {k: one["fixed"][k] for k in ("max_epochs", "patience", "val_fraction")} if arm == "opaque" else {}
    assert {**one["params"], **fixed}.items() <= v["stage1"].items()
    assert (v["stage1"]["threshold_beta"], v["stage1"]["threshold_grid"], v["stage1"]["calibration_method"]) == (
        one["threshold_beta"], one["threshold_grid"], one["calibration_method"])
    three = p["stage3"]["EBM" if arm == "glass" else "XGB"]
    assert three["params"].items() <= v["stage3"].items()
    if arm == "glass":
        router = base.stage2.glass_config.to_dict()
        assert all(v["stage2"][k] == router[k] for k in v["stage2"] if not k.startswith("ranker_"))
        assert v["stage4"] == N.FORMULA
    else:
        rf = base.stage2.rf_config_factory()
        assert all(v["stage2"][k] == rf.rf_params[k] == v["stage2"][f"pass2_{k}"] for k in P.FOREST)
        assert v["stage4"] == dict(proposals=step4a.proposals(), class_cuts=list(N.CLASS_THRESHOLDS))
    assert v["policy"] == dict(family="native")


@pytest.mark.parametrize("arm", ARMS)
def test_the_reference_gives_the_sealed_procedures_what_the_accepted_run_recorded(arm, refs):
    from corrected_cascade import graph as G
    from cascade_workbench.inspection import _plan_record
    given = P.settings(refs[arm])
    assert G.digest(given.describe) == _plan_record()["settings"]["describe_sha256"]
    assert given.provider == "corrected_cascade.execution:registered_settings"
    assert {v["provider"] for v in given.describe.values() if isinstance(v, dict)} == {given.provider}, "a contract asks the kind of its node for it"
    checks = refs[arm].validate().data["checks"]
    assert any("accepted PR 47 run" in c for c in checks)


def test_changed_settings_cannot_start_a_worker_by_accident(refs):
    """PR 47's workers load their settings by name. A changed configuration names nothing loadable, so no worker falls back to the registered
    settings unnoticed. ``steps`` names a provider of its own."""
    from corrected_cascade import execution as EX
    changed = refs["glass"].override(stage3=dict(learning_rate=.02))
    given = P.settings(changed)
    assert given.provider == given.describe["provider"] == given.describe["ebm_lock"]["provider"] == P.NO_WORKERS
    with pytest.raises(ModuleNotFoundError):
        EX.load_callable(given.provider)
    assert P.settings(changed, provider="my.module:mine").provider == "my.module:mine"
    base = P.registered()
    for arm in ARMS:                                                    # PR 47's own run would fit the router that a bypass leaves out
        given = P.settings(refs[arm].bypass_stage2())
        assert given.provider == given.describe["provider"] == P.NO_WORKERS and given.stage2.contract == base.stage2.contract
        assert {k: v for k, v in given.describe.items() if k != "provider"} == {k: v for k, v in base.describe.items() if k != "provider"}


# =========================================================================== refusals
WRONG = [
    ("glass", dict(stage2=dict(pass2_min_precision=.25)), ("stage2.pass2_min_precision = 0.25", "no such setting", "min_union_precision_pass2")),
    ("glass", dict(stage2=dict(max_depth=4)), ("OPAQUE Stage 2", "OPAQUE Stage 3")),
    ("opaque", dict(stage3=dict(max_depht=4)), ("Did you mean max_depth?",)),
    ("opaque", dict(stage3=dict(max_depth=4.5)), ("stage3.max_depth = 4.5", "whole number")),
    ("opaque", dict(stage3=dict(max_depth=4.)), ("without a decimal point",)),
    ("opaque", dict(stage3=dict(max_depth=True)), ("whole number",)),
    ("opaque", dict(stage3=dict(max_depth="4")), ("whole number",)),
    ("opaque", dict(stage3=dict(max_depth=None)), ("needs a value",)),
    ("opaque", dict(stage3=dict(max_depth=-1)), ("0 or more",)),
    ("opaque", dict(stage3=dict(subsample=0)), ("above 0",)),
    ("opaque", dict(stage3=dict(learning_rate=float("nan"))), ("number",)),
    ("opaque", dict(stage3=dict(learning_rate=float("inf"))), ("number",)),
    ("opaque", dict(stage3=dict(force_calibration=1)), ("true or false",)),
    ("opaque", dict(stage3=dict(weighting="none")), ("selected, balanced, unweighted",)),
    ("glass", dict(stage1=dict(solver="lbfgs")), ("stage1.solver = lbfgs", "unsupported", "sealed code")),
    ("glass", dict(stage2=dict(beam_width=200)), ("unsupported", "sealed code")),
    ("glass", dict(stage2=dict(mode="relaxed")), ("unsupported", "no code reads it")),
    ("glass", dict(stage2=dict(lambda_rf_uncertainty=1.)), ("cannot do what its name promises",)),
    ("glass", dict(stage2=dict(random_state=7)), ("frozen", "its own registration")),
    ("glass", dict(stage1=dict(cut=.2)), ("frozen", "derives it")),
    ("opaque", dict(stage3=dict(gamma=1.)), ("unsupported", "never pass")),
    ("opaque", dict(stage3=dict(grow_policy="lossguide")), ("unsupported. XGBClassifier has this argument", "no way to set it")),
    ("opaque", dict(stage1=dict(hidden_layer_sizes=[8], max_iter=50)), ("Stage 1 uses n_layers and width instead", "uses max_epochs instead")),
    ("glass", dict(stage2=dict(n_estimators=50)), ("no such setting", "Did you mean ranker_n_estimators?")),
    ("glass", dict(policy=dict(full_population_cut=.5)), ("unsupported", "New rows can use the native calls")),
    ("glass", dict(stage1=dict(threshold_grid=[.1, .1, .05])), ("start, stop, step",)),
    ("glass", dict(stage1=dict(threshold_grid=.1)), ("start, stop, step",)),
    ("opaque", dict(stage4=dict(class_cuts=[])), ("at least one cut",)),
    ("opaque", dict(stage4=dict(class_cuts=[.3, .3])), ("none twice",)),
    ("opaque", dict(stage4=dict(class_cuts=.3)), ("list of cuts",)),
    ("opaque", dict(stage4=dict(proposals=[dict(max_depth=3)])), ("parameter set 1",)),
    ("opaque", dict(stage4=dict(proposals=[])), ("at least one parameter set",)),
    ("glass", dict(stage2=5), ("stage2", "names and values")),
]
_named = lambda v: None if isinstance(v, (str, tuple)) else "-".join(f"{s}.{'.'.join(c) if isinstance(c, dict) else c}" for s, c in v.items())


@pytest.mark.parametrize("arm, asked, words", WRONG, ids=_named)
def test_a_wrong_request_is_refused_with_its_reason(refs, arm, asked, words):
    refused(lambda: refs[arm].override(**asked), *words)


def test_all_problems_of_a_request_are_named_together(refs):
    exc = refused(lambda: refs["glass"].override(stage1=dict(solver="x"), stage2=dict(beam_width=1, min_union_npv_pass1=95, foo=1)))
    assert len(exc.problems) == 4 and str(exc).startswith("4 problems:")


CONFLICTS = [
    ("glass", dict(stage1=dict(penalty="l2", l1_ratio=.5)), ("stage1.l1_ratio", "unless penalty is elasticnet")),
    ("glass", dict(stage2=dict(enable_novelty_constraints=False, min_novelty_ratio_pass1=.1)), ("unless enable_novelty_constraints is true",)),
    ("glass", dict(stage3=dict(interactions="zero", max_interaction_bins=16)), ("unless interactions is",)),
    ("opaque", dict(stage3=dict(force_calibration=True, ece_threshold=.1)), ("unless force_calibration is false",)),
    ("opaque", dict(stage2=dict(recall_denominator="global")), ("unless min_recall_subscribe is set",)),
    ("glass", dict(policy=dict(positive_retention=.7)), ("unless family is class_retention",)),
    ("glass", dict(policy=dict(family="class_retention", positive_retention=.7)), ("policy.negative_retention", "needs a value")),
    ("glass", dict(policy=dict(family="coverage", coverage=.7, effective_recall=.6)), ("effective_recall", "nothing reads it")),
    ("glass", dict(policy=dict(family="joint", coverage=.7, ordering="margin")), ("ordering", "nothing reads it")),
    ("glass", dict(stage2=dict(min_pass1_rules=9)), ("must be at most stage2.max_pass1_rules = 8",)),
    ("glass", dict(stage2=dict(min_recall_subscribe=.4)), ("must be at most stage2.max_recall_subscribe",)),
    ("opaque", dict(stage3=dict(threshold_low=.9)), ("must be below stage3.threshold_high",)),
    ("opaque", dict(stage1=dict(pos_ratio=.1)), ("would change nothing",)),
    ("opaque", dict(stage1=dict(batch_size=50_000)), ("clips",)),
]


@pytest.mark.parametrize("arm, asked, words", CONFLICTS, ids=_named)
def test_a_setting_nothing_would_read_and_a_contradiction_are_refused(refs, arm, asked, words):
    refused(lambda: refs[arm].override(**asked), *words)


def test_the_limits_of_oversampling_and_batches_follow_the_smallest_fit(refs):
    from cascade_workbench.configuration import _smallest_fit
    natural, rows = _smallest_fit(refs["opaque"].values("stage1")["val_fraction"])
    assert .13 < natural < .14 and 12_000 < rows < 13_500
    refs["opaque"].override(stage1=dict(pos_ratio=0, batch_size=rows))
    refused(lambda: refs["opaque"].override(stage1=dict(batch_size=rows + 1)))
    refused(lambda: refs["opaque"].override(stage1=dict(batch_size=rows, val_fraction=.45)))   # fewer gradient rows


def test_unknown_names_are_refused():
    refused(lambda: WorkbenchConfig.reference("ebm"), "glass, opaque")
    refused(lambda: WorkbenchConfig.profile("glass", "balance"), "Did you mean balanced?")
    refused(lambda: WorkbenchConfig.profile("glass", "custom"), "override")
    refused(lambda: WorkbenchConfig.preserved("R1"), "Did you mean R-1?")
    refused(lambda: WorkbenchConfig.reference("glass").describe(stage=5), "1, 2, 3, 4")
    refused(lambda: WorkbenchConfig.reference("glass").change({"stage9": {}}), "Known: stage1")


# =========================================================================== profiles
def test_the_presets_are_registered_policies_and_nothing_else():
    shares = dict(conservative=.6, balanced=.8, aggressive=.9)
    for arm in ARMS:
        for name, kept in shares.items():
            c = WorkbenchConfig.profile(arm, name)
            assert c.values("policy") == dict(family="class_retention", ordering="margin", positive_retention=kept, negative_retention=kept)
            assert {x.section for x in c.differences()} == {"policy"} and not c.sealed and c.role == "development example"
            lock = P.registered_lock(arm, c.values("policy"))
            assert lock["name"] == f"F.grid.margin@{kept:.2f}x{kept:.2f}" and set(lock["cuts"]) == set("01234")
            assert len({tuple(v.values()) for v in lock["cuts"].values()}) == 5, "every fold keeps its own cuts"
    seen = profiles().data
    assert [round(seen[n]["coverage"][a], 3) for n in shares for a in ARMS] == [.585, .6, .778, .832, .903, .913]


def test_the_presets_state_what_they_are_not():
    c = WorkbenchConfig.profile("glass", "balanced")
    s = c.status().data
    assert s["qualification"].startswith("none") and s["adoption"] == "not adopted" and s["transfer"].startswith("not evaluated")
    assert "77.8%" in s["operating_range"] and s["outer_exposure"].startswith("known")
    said = " ".join(s["restrictions"])
    assert "not probability thresholds" in said and "never averaged" in said and "do not make the two arms comparable" in said


@pytest.mark.parametrize("arm", ARMS)
def test_the_legacy_profile_shows_the_historical_records_and_can_do_nothing_new(arm):
    c = WorkbenchConfig.profile(arm, "legacy")
    entry = M.current()["systems"][f"pr39_cascade.{arm}"]
    assert c.role == "historical record" and c.architecture == "pr39_historical"
    assert not any(v["available"] for v in entry["capabilities"].values())
    s = c.status().data
    assert (s["qualification"], s["adoption"], s["transfer"]) == (entry["status"]["qualification"], entry["status"]["adoption"], entry["transfer"])
    assert set(s["execution"]) == {"verification"}
    features = lambda x: x._reference["stage3"]["features"]
    assert len(features(c)) == 13 and features(c) != features(WorkbenchConfig.reference(arm))
    refused(lambda: c.override(stage1=dict(calibration_method="isotonic")), "cannot be changed", "look ahead")
    assert c.preview().data["offered"] is False
    changed = {x["setting"] for x in WorkbenchConfig.reference(arm).compare(c).data["changed"]}
    assert {"stage1.features", "stage3.features"} <= changed


def test_a_preserved_design_keeps_its_status_and_its_limits(monkeypatch):
    from selective_cascade.model_evidence import dependencies as D
    now = M.current()                                                    # derived once here. Outside this test every use derives it again
    monkeypatch.setattr(M, "current", lambda: copy.deepcopy(now))
    for name in D.POLICIES:
        c, entry = WorkbenchConfig.preserved(name), M.current()["systems"][f"pr48.{name}"]
        s = c.status().data
        assert c.role == "executed PR 48 design" and s["qualification"] == entry["status"]["qualification"].strip() and s["adoption"] == "not adopted"
        assert s["qualification"].startswith("not qualified") and set(s["execution"]) == {"development"}
        refused(lambda: c.override(policy=dict(family="native")), "cannot be changed")
        refused(c.bypass_stage2, "cannot be changed")
        refused(lambda: c.describe(stage=1), "no settings")
        refused(lambda: c.compare(WorkbenchConfig.reference(c.arm)), "own registration")
    said = {n: WorkbenchConfig.preserved(n).describe().text for n in D.POLICIES}
    assert "infeasible" in said["G-1"] and "inconclusive" in said["R-1"] and "failed" in said["OPAQUE-A0"]
    assert "never scored" in WorkbenchConfig.preserved("G-2").status().text


def test_a_rule_needs_two_conditions(refs):
    """The search makes its candidates from two conditions on. A limit of one would be accepted, find nothing, and fail in the middle of a fit."""
    refused(lambda: refs["glass"].override(stage2=dict(max_complexity=1)), "stage2.max_complexity = 1", "2 to 8")
    assert refs["glass"].override(stage2=dict(max_complexity=2)).values("stage2")["max_complexity"] == 2


# =========================================================================== a configuration never changes
def test_an_override_leaves_every_other_configuration_alone(refs):
    ref = refs["opaque"]
    before = copy.deepcopy((ref.values(), ref.identity, ref.to_dict()))
    one = ref.override(stage3=dict(max_depth=4), name="one")
    two = ref.override(stage3=dict(max_depth=3), name="two")
    three = one.override(stage1=dict(width=32))
    assert (ref.values(), ref.identity, ref.to_dict()) == before
    assert [c.values("stage3")["max_depth"] for c in (ref, one, two, three)] == [5, 4, 3, 4]
    assert len({c.identity for c in (ref, one, two, three)}) == 4
    assert [c.name for c in (one, two, three, ref.override(stage1=dict(width=32)))] == ["one", "two", "one (changed)", "custom"]


def test_nothing_a_configuration_hands_out_can_change_it(refs):
    c = refs["opaque"].override(stage1=dict(threshold_grid=[.1, .4, .02]), stage4=dict(class_cuts=[.3, .5]))
    before = json.dumps(c.to_dict())
    c.values("stage1")["threshold_grid"].append(9)
    c.values()["stage3"]["max_depth"] = 99
    c.declared()["stage4"]["class_cuts"].clear()
    c.steps[0].changes["stage1"]["threshold_grid"].clear()
    c.complete("stage4")["proposals"][0]["max_depth"] = 99
    c.to_dict()["effective"]["stage3"].clear()
    P.stage4(c)["candidates"][0]["max_depth"] = 99
    P.settings(c).mlp["params"]["width"] = 99
    c.describe(stage=1).data["settings"].clear()
    assert json.dumps(c.to_dict()) == before and WorkbenchConfig.reference("opaque").identity == refs["opaque"].identity
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.arm = "glass"
    with pytest.raises(TypeError):
        c.registrations["stage2_contract"] = "x"
    given = dict(stage1=dict(threshold_grid=[.1, .4, .02]))
    d = refs["opaque"].override(**given)
    given["stage1"]["threshold_grid"].append(7)
    assert d.values("stage1")["threshold_grid"] == [.1, .4, .02]


# =========================================================================== identity
def test_equal_effective_settings_share_one_identity_and_nothing_else(refs):
    ref = refs["opaque"]
    same = ref.override(stage3=dict(max_depth=5), name="same", note="nothing new")
    assert same.identity == ref.identity and not same.sealed and same.role == "experiment"
    assert same.status().data["qualification"].startswith("none") and "gives it no status of its own" in same.describe().text
    assert "the reference itself" in ref.describe().text and "the reference itself" not in same.describe().text
    assert "reproduction" in ref.status().data["execution"] and "reproduction" not in same.status().data["execution"]
    back = ref.override(stage3=dict(max_depth=4)).override(stage3=dict(max_depth=5))
    assert back.identity == ref.identity and len(back.steps) == 2 and not back.sealed
    preset = WorkbenchConfig.profile("opaque", "balanced")
    typed = ref.override(policy=dict(family="class_retention", positive_retention=.8, negative_retention=.8))
    assert preset.identity == typed.identity and (preset.role, typed.role) == ("development example", "experiment")


def test_the_identity_covers_what_is_read_and_only_that(refs):
    ref = refs["opaque"]
    follows = ref.override(stage2=dict(max_depth=4))
    spelled = ref.override(stage2=dict(max_depth=4, pass2_max_depth=4))
    apart = ref.override(stage2=dict(max_depth=4, pass2_max_depth=6))
    assert follows.identity == spelled.identity != apart.identity, "'same' is resolved before the identity is taken"
    g, no_pairs = refs["glass"], dict(interactions="zero")
    zero, idle = g.override(stage3=no_pairs), g.override(stage3=dict(max_interaction_bins=16)).override(stage3=no_pairs)
    assert zero.identity == idle.identity, "a value nothing reads is no difference"
    assert g.identity != ref.identity and g.bypass_stage2().identity != g.identity
    assert ref.override(stage3=dict(learning_rate=1)).identity == ref.override(stage3=dict(learning_rate=1.)).identity
    one, two = [.2, .5], [.5, .2]
    assert ref.override(stage4=dict(class_cuts=one)).identity != ref.override(stage4=dict(class_cuts=two)).identity, "a tie goes to the first cut"
    sets = ref.values("stage4")["proposals"]
    assert ref.override(stage4=dict(proposals=sets[::-1])).identity != ref.identity, "a tie goes to the first set"


def test_an_identity_is_the_same_in_every_process(refs):
    import subprocess
    import sys
    code = ("from cascade_workbench.configuration import WorkbenchConfig as W; g=W.reference('glass'); "
            "print(g.identity, g.override(stage2=dict(max_pass2_rules=9, min_union_precision_pass2=.25)).identity)")
    got = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=_env(seed)).stdout.split() for seed in "01"]
    here = [refs["glass"].identity, refs["glass"].override(stage2=dict(min_union_precision_pass2=.25, max_pass2_rules=9)).identity]
    assert got[0] == got[1] == here


def _env(seed):
    import os
    return dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=os.pathsep.join([str(M.BANK), os.environ.get("PYTHONPATH", "")]))


# =========================================================================== files
@pytest.fixture
def saved(tmp_path, refs):
    c = refs["glass"].override(stage2=dict(min_union_precision_pass2=.25), name="looser", note="why").override(
        policy=dict(family="class_retention", positive_retention=.7, negative_retention=.8))
    return c, c.export(tmp_path / "trial.json")


def test_a_saved_configuration_comes_back_the_same(saved):
    c, path = saved
    d = WorkbenchConfig.load(path)
    assert (d.identity, d.values(), d.declared(), d.name) == (c.identity, c.values(), c.declared(), c.name)
    assert [(s.name, s.note, s.identity) for s in d.steps] == [(s.name, s.note, s.identity) for s in c.steps]
    assert d.compare(c).data["same"] and d.to_dict() == c.to_dict()
    assert path.read_bytes() == json.dumps(c.to_dict(), indent=1).encode() + b"\n", "the same bytes every time"


@pytest.mark.parametrize("make", [lambda: WorkbenchConfig.reference("glass"), lambda: WorkbenchConfig.profile("opaque", "aggressive"),
                                  lambda: WorkbenchConfig.profile("glass", "legacy"), lambda: WorkbenchConfig.preserved("R-1"),
                                  lambda: WorkbenchConfig.reference("opaque").bypass_stage2(name="none").override(stage3=dict(weighting="balanced"))])
def test_every_kind_of_configuration_can_be_saved(tmp_path, make):
    c = make()
    d = WorkbenchConfig.load(c.export(tmp_path / "c.json"))
    assert d.identity == c.identity and d.architecture == c.architecture and not d.sealed and d.values() == c.values()


def test_a_file_cannot_become_the_reference(tmp_path, refs):
    d = WorkbenchConfig.load(refs["glass"].export(tmp_path / "ref.json"))
    assert d.identity == refs["glass"].identity and not d.sealed and d.role == "experiment" and d.name == "custom"
    assert "read from a file" in d.status().text and set(d.status().data["execution"]) == {"planning", "experiments"}


def _edited(path, change):
    body = json.loads(path.read_text(encoding="utf-8"))
    change(body)
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


@pytest.mark.parametrize("change, words", [
    (lambda b: b.update(schema_version="0.9.0"), ("schema 0.9.0", S.VERSION)),
    (lambda b: b.update(format="other/1"), ("not a workbench configuration",)),
    (lambda b: b.update(role="sealed reference"), ("unknown field: role", "cannot state its own status")),
    (lambda b: b.update(qualification="qualified", adoption="adopted"), ("unknown field: adoption and qualification",)),
    (lambda b: b.pop("identity"), ("missing: identity",)),
    (lambda b: b["registrations"].update(step2b_procedures="0" * 64), ("other registrations", "step2b_procedures")),
    (lambda b: b["registrations"].pop("stage2_contract"), ("other registrations", "stage2_contract")),
    (lambda b: b["effective"]["stage3"].update(max_bins=99), ("effective", "edited")),
    (lambda b: b.update(identity="0" * 64), ("identity", "edited")),
    (lambda b: b["steps"][0]["changes"]["stage2"].update(min_union_precision_pass2=.2), ("step 1", "edited")),
    (lambda b: b["steps"][0]["changes"]["stage2"].update(beam_width=5), ("step 1", "beam_width", "unsupported")),
    (lambda b: b["steps"][0]["changes"].update(stage7={}), ("step 1", "stage7")),
    (lambda b: b["steps"][0].update(approved=True), ("not in the expected form",)),
    (lambda b: b["steps"][0].update(name=5), ("not in the expected form",)),
    (lambda b: b["steps"].pop(), ("effective",)),
    (lambda b: b.update(base="balanced"), ("edited",)),
    (lambda b: b.update(base="nonsense"), ("nonsense",)),
    (lambda b: b.update(arm="opaque"), ("other registrations", )),
    (lambda b: b.update(architecture="stage2_bypass"), ("architecture", "edited")),
    (lambda b: b.update(content_sha256="0" * 64), ("digest",)),
], ids=lambda v: None if isinstance(v, tuple) else "change")
def test_an_edited_file_is_refused(saved, change, words):
    if words == ("other registrations", ):
        words = ("step 1",)                                             # the registrations are common; the changes belong to GLASS
    refused(lambda: WorkbenchConfig.load(_edited(saved[1], change)), saved[1].name, *words)


def test_no_altered_file_gets_through_even_with_a_matching_digest(saved):
    """Every part of a file is replaced by wrong things, one at a time, and the digest is made to fit. Only names and notes are free text."""
    from feature_research.research_records import content_digest
    body, wrong = json.loads(saved[1].read_text(encoding="utf-8")), (None, 0, "x", [], {}, True, {"a": None})

    def places(x, at=()):
        yield at
        for k in x if isinstance(x, dict) else range(len(x)) if isinstance(x, list) else ():
            yield from places(x[k], (*at, k))
    tried, accepted = 0, []
    for at in places(body):
        if not at or at[0] == "content_sha256" or len(at) > 3 and at[0] == "effective":
            continue
        for value in wrong[:1] if at[0] == "effective" else wrong:
            new = copy.deepcopy(body)
            x = new
            for k in at[:-1]:
                x = x[k]
            if json.dumps(x[at[-1]]) == json.dumps(value):
                continue
            x[at[-1]] = value
            new["content_sha256"] = content_digest({k: v for k, v in new.items() if k != "content_sha256"})
            saved[1].write_text(json.dumps(new), encoding="utf-8")
            tried += 1
            try:
                WorkbenchConfig.load(saved[1])
                accepted.append(at[-1])
            except ConfigurationError:
                pass
    assert tried > 200 and accepted == ["name", "note", "name", "note"]


@pytest.mark.parametrize("text, words", [
    ("{", ("not readable",)), ("[]", ("not a workbench configuration",)), ('{"format": 1, "format": 2}', ("appears twice",)),
    ('{"format": NaN}', ("NaN is not a value",)), ("\x00", ("not readable",)), ("[" * 100_000, ("not readable",))],
    ids=("cut off", "a list", "twice", "nan", "binary", "deep"))
def test_a_file_that_is_not_plain_json_is_refused(tmp_path, text, words):
    path = tmp_path / "x.json"
    path.write_text(text, encoding="utf-8")
    refused(lambda: WorkbenchConfig.load(path), "x.json", *words)
    refused(lambda: WorkbenchConfig.load(tmp_path / "absent.json"), "no such file")


def test_export_never_replaces_a_file_or_enters_a_folder_with_evidence(tmp_path, refs, monkeypatch):
    c, path = refs["glass"], tmp_path / "a.json"
    c.export(path)
    before = path.read_bytes()
    refused(lambda: c.export(path), "exists already")
    assert path.read_bytes() == before
    refused(lambda: c.export(tmp_path / "a.txt"), ".json")
    refused(lambda: c.export(tmp_path / "no" / "a.json"), "does not exist")
    monkeypatch.setenv("HOME", str(tmp_path)), monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert WorkbenchConfig.load("~/a.json").identity == WorkbenchConfig.load(c.export("~/b.json")).identity == c.identity
    for folder in ("research_logs", "research_logs/pr47", "models", "data", "tests", "cascade_workbench", "cascade_workbench/records"):
        if (M.BANK / folder).is_dir():
            refused(lambda: c.export(M.BANK / folder / "new.json"), "holds records, artifacts or code")
            refused(lambda: c.export(M.BANK / "documentation" / ".." / folder / "new.json"), "holds records, artifacts or code")
            assert not (M.BANK / folder / "new.json").exists()


def test_export_follows_a_link_before_it_decides(tmp_path, refs):
    link = tmp_path / "mine"
    try:
        link.symlink_to(M.BANK / "research_logs", target_is_directory=True)
    except OSError:
        pytest.skip("this system does not let a normal user make a symbolic link")
    refused(lambda: refs["glass"].export(link / "new.json"), "holds records, artifacts or code")


# =========================================================================== the bypass
@pytest.mark.parametrize("arm", ARMS)
def test_the_bypass_leaves_stage_2_out_and_keeps_abstention_apart(arm, refs):
    b = refs[arm].bypass_stage2(name="no router")
    assert b.architecture == "stage2_bypass" and b.values("stage2") == {} and b.role == "experiment"
    assert all(b.values(s) == refs[arm].values(s) for s in ("stage1", "stage3", "stage4", "policy"))
    refused(lambda: b.override(stage2=dict(min_support_pass1=5) if arm == "glass" else dict(max_depth=3)), "bypassed", "nothing would read it")
    refused(b.bypass_stage2, "already bypassed")
    changed = refs[arm].override(stage2=dict(max_pass1_rules=4) if arm == "glass" else dict(max_depth=3))
    refused(changed.bypass_stage2, "nothing reads it once Stage 2 is bypassed")
    name = "max_pass1_rules" if arm == "glass" else "max_depth"
    same = refs[arm].override(stage2={name: refs[arm].values("stage2")[name]})
    assert same.bypass_stage2().identity == b.identity and same.bypass_stage2().declared() == {}, "asked for, and read no more"
    assert set(same.bypass_stage2().switched_off()["stage2"]) == {name} == set(same.declared()["stage2"])
    assert b.values("policy")["family"] == "native", "uncertain at Stage 2 is not a final abstention"
    assert b.override(stage1=dict(threshold_beta=1.)).architecture == "stage2_bypass"
    assert "Uncertain is a Stage 2 route" in b.preview().text


@pytest.mark.parametrize("arm, asked, words", [case for case in WRONG + CONFLICTS if "stage2" not in case[1]], ids=_named)
def test_the_bypass_refuses_the_same_requests_for_the_same_reasons(refs, arm, asked, words):
    """Leaving out Stage 2 takes its settings away and none of the checks of the other sections."""
    with_it, without = (refused(lambda: c.override(**asked), *words) for c in (refs[arm], refs[arm].bypass_stage2()))
    assert with_it.problems == without.problems


def _conditional():
    return [(arm, x) for arm in ARMS for x in S.settings(arm) if x.editable and x.when]


def _switches(x):
    """The settings that turn this one on, with everything they need, and a change that turns it off again."""
    (name, want), = x.when.items()
    other = next(y for y in S.CATALOGUE[x.arm][x.section] if y.name == name)
    if want is S.SET:
        return {name: .2}, {name: None}
    options = [True, False] if other.domain.kind == "switch" else other.domain.choices
    needed = dict.fromkeys(S.FAMILIES[want[0]][1], .7) if name == "family" else {}
    return {name: want[0], **needed}, {name: next(v for v in options if v not in want)}


@pytest.mark.parametrize("bypass", (False, True), ids=("with stage 2", "without"))
@pytest.mark.parametrize("arm, x", _conditional(), ids=lambda v: v if isinstance(v, str) else v.path)
def test_a_conditional_setting_follows_its_condition_everywhere(refs, arm, x, bypass):
    """Written from the catalogue, so a setting that is added later is covered too. Refused while nothing reads it, refused while it is needed
    and has no value, accepted where it is read, and not kept once a later change switches it off."""
    c, (on, off) = refs[arm].bypass_stage2() if bypass else refs[arm], _switches(x)
    ask = lambda config, **changes: config.change({x.section: changes})
    value = dict(ordering="reliability", keep_native_recall=True).get(x.name, .8) if x.section == "policy" else OTHER[arm][x.section][x.name]
    if bypass and x.section == "stage2":
        refused(lambda: ask(c, **{**on, x.name: value}), "Stage 2 is bypassed")
        return
    refused(lambda: ask(c, **{**off, x.name: value}), f"{x.path} = ", f"nothing reads it unless {x.condition()}")
    used = ask(c, **{**on, x.name: value})
    assert used.values(x.section)[x.name] == value == used.declared()[x.section][x.name] and used.validate().data["valid"]
    registered = refs[arm]._known(x.section).get(x.name)
    bare = {k: v for k, v in on.items() if k != x.name}
    if registered is None and not x.domain.none:
        refused(lambda: ask(c, **bare), f"{x.path}: needs a value, because {x.condition()}")
    else:
        assert ask(c, **bare).values(x.section)[x.name] == registered
    gone = ask(used, **off)
    assert x.name not in gone.values(x.section) and gone.complete(x.section)[x.name] == registered
    assert gone.switched_off()[x.section][x.name] == value and x.name not in gone.declared()[x.section]
    assert "Switched off by a later change, and not kept" in gone.describe().text
    if registered is None and not x.domain.none:
        refused(lambda: ask(gone, **bare), f"{x.path}: needs a value")
    else:
        assert ask(gone, **bare).values(x.section)[x.name] == registered, "an earlier value never comes back unasked"
    back = ask(gone, **{**on, x.name: value})
    assert back.identity == used.identity and x.name not in back.switched_off().get(x.section, {})


def test_every_condition_hangs_on_one_setting_that_is_always_read():
    """``_switches`` and the order in which idle settings are dropped rest on this."""
    for arm, x in _conditional():
        (name, want), = x.when.items()
        other = next(y for y in S.CATALOGUE[arm][x.section] if y.name == name)
        assert other.editable and not other.when and (want is S.SET or type(want) is tuple), x.path


@pytest.mark.parametrize("arm", ARMS)
def test_valid_requests_stay_possible_without_a_router(refs, arm):
    b = refs[arm].bypass_stage2()
    for family, (_, needs, _) in S.FAMILIES.items():
        asked = dict(family=family, **dict.fromkeys(needs, .8))
        c = b.override(policy=asked)
        assert c.values("policy") == refs[arm].override(policy=asked).values("policy") and c.architecture == "stage2_bypass"
        assert c.values("policy").items() >= asked.items() and c.validate().data["valid"]
        assert c.preview().data["policy"] == ("reuse" if family == "native" else "lock"), "other calls, so no cut of PR 47 applies"
    for section in ("stage1", "stage3", "stage4"):
        for name in OTHER[arm][section]:
            x = next(y for y in S.CATALOGUE[arm][section] if y.name == name)
            on = {**(_switches(x)[0] if x.when else {}), name: OTHER[arm][section][name]}
            on = dict(on, threshold_beta=.5, threshold_low=.1) if name == "threshold_high" else on
            one, two = b.change({section: on}), refs[arm].change({section: on})
            assert one.values(section) == two.values(section) and two.bypass_stage2().identity == one.identity, "the order makes no difference"
            assert one.values("stage2") == {} and one.identity != two.identity


@pytest.mark.parametrize("arm", ARMS)
def test_a_chain_of_requests_is_judged_alike_with_and_without_stage_2(refs, arm):
    """Random requests, right and wrong ones, on two configurations that differ in Stage 2 only. The seed is fixed."""
    import random
    from corrected_cascade import graph as G
    rng, handed, wrong = random.Random(7), {}, 0
    choices = lambda x: (S.FAMILIES if x.name == "family" else x.domain.choices if x.domain.kind == "choice" else (True, False) if
                         x.domain.kind == "switch" else (.3, .8) if x.section == "policy" else
                         (OTHER[arm][x.section][x.name], refs[arm].complete(x.section)[x.name]))
    for _ in range(40):
        pair = refs[arm], refs[arm].bypass_stage2()
        for _ in range(4):
            asked = {}
            for section in rng.sample(("stage1", "stage3", "stage4", "policy"), 2):
                can = [x for x in S.CATALOGUE[arm][section] if x.editable]
                asked[section] = {x.name: rng.choice(list(choices(x))) for x in rng.sample(can, min(len(can), 2))}
            got = []
            for c in pair:
                try:
                    got.append(c.change(asked))
                except ConfigurationError as exc:
                    got.append(exc.problems)
            if isinstance(got[0], list):
                assert got[0] == got[1], asked
                wrong += 1
                continue
            pair = tuple(got)
            for c in pair:
                assert not [x.path for x in S.settings(arm) if x.editable and (x.name in c.values(x.section)) is not x.active(c.complete(x.section))
                            and not (x.section == "stage2" and c.architecture == "stage2_bypass")]
                said = G.digest(P.settings(c, provider="any").describe), json.dumps(P.stage4(c), sort_keys=True), c.values("policy")
                assert handed.setdefault(c.identity, said) == said, "one identity hands over one set of settings"
            assert all(pair[0].complete(s) == pair[1].complete(s) for s in asked) and pair[0].bypass_stage2().identity == pair[1].identity
    assert wrong > 20 and len(handed) > 60


def test_a_value_that_nothing_reads_never_stays_behind(refs):
    """Otherwise two configurations with one identity would hand different settings to PR 47's procedures, and a policy could come back with a
    share nobody asked for any more."""
    from corrected_cascade import graph as G
    said = lambda c: G.digest(P.settings(c, provider="any").describe)
    for arm in ARMS:
        plain = refs[arm].override(stage3=dict(force_calibration=True))
        long = refs[arm].override(stage3=dict(ece_threshold=.1, ece_bins=4)).override(stage3=dict(force_calibration=True))
        assert plain.identity == long.identity and said(plain) == said(long)
    for start in (refs["glass"].override(policy=dict(family="coverage", coverage=.6)), WorkbenchConfig.profile("glass", "balanced")):
        native = start.override(policy=dict(family="native"))
        assert native.identity == refs["glass"].identity and not native.sealed
        refused(lambda: native.override(policy=dict(family="coverage")), "policy.coverage: needs a value")
        refused(lambda: native.override(policy=dict(family="class_retention")), "positive_retention: needs", "negative_retention: needs")


def test_a_file_without_a_router_is_checked_like_any_other(refs, tmp_path):
    """A file as an earlier version could have written it: consistent in every digest, and with a policy that lacks its value."""
    from feature_research.research_records import content_digest
    b = refs["glass"].bypass_stage2(name="no router").override(policy=dict(family="coverage", coverage=.8))
    path = b.export(tmp_path / "bypass.json")
    assert WorkbenchConfig.load(path).identity == b.identity
    body = json.loads(path.read_text(encoding="utf-8"))
    for changes, value, words in ((dict(family="coverage"), None, "policy.coverage: needs a value"),
                                  (dict(coverage=.8), "absent", "policy.coverage = 0.8: nothing reads it unless family is")):
        new = copy.deepcopy(body)
        new["steps"][1]["changes"]["policy"] = changes
        new["effective"]["policy"] = dict(family="native") if value == "absent" else dict(new["effective"]["policy"], coverage=value)
        new["identity"] = new["steps"][1]["identity"] = content_digest(dict(
            format=C.IDENTITY, arm="glass", architecture="stage2_bypass", design=None, registrations=new["registrations"], settings=new["effective"]))
        new["content_sha256"] = content_digest({k: v for k, v in new.items() if k != "content_sha256"})
        path.write_text(json.dumps(new), encoding="utf-8")
        refused(lambda: WorkbenchConfig.load(path), "step 2", words)


# =========================================================================== adapters
def test_a_changed_floor_is_recounted_against_the_same_floor(refs):
    """PR 38 recounts every router fit against its contract. With only the router told, a looser fit would always be refused."""
    name = "min_pass2_precision"
    for arm, setting in (("glass", "min_union_precision_pass2"), ("opaque", "min_precision_subscribe")):
        given = P.settings(refs[arm].override(stage2={setting: .25})).stage2
        assert getattr(given.contract, name) == .25 and given.contract.status == "working" and given.contract.contract_id == "pr49-development"
        frozen = P.registered().stage2.contract
        assert getattr(frozen, name) == .3 and frozen.status == "frozen" and given.contract.fingerprint() != frozen.fingerprint()
        rest = {k: v for k, v in frozen.to_dict().items() if k.startswith(("min_", "max_"))}
        assert {k: v for k, v in given.contract.to_dict().items() if k in rest and k != name} == {k: v for k, v in rest.items() if k != name}
    same = P.settings(refs["glass"].override(stage2=dict(max_pass2_rules=12))).stage2
    assert same.contract.fingerprint() == P.registered().stage2.contract.fingerprint(), "without a changed floor the frozen contract stays"


def test_every_floor_maps_to_its_field_of_the_contract(refs):
    known = P.registered().stage2.contract.to_dict()
    for arm in ARMS:
        assert set(P.FLOORS[arm]) <= {x.name for x in S.settings(arm, "stage2") if x.editable}
        for name, contract_field in P.FLOORS[arm].items():
            value = refs[arm].values("stage2")[name]
            assert value == known[contract_field] or (value is None and known[contract_field] is None), name


@pytest.mark.parametrize("arm, option", [("EBM", o) for o in ("zero", "campaign", "fixed_two")] + [("XGB", o) for o in ("balanced", "unweighted")])
def test_a_fixed_choice_uses_the_very_scores_the_full_lock_would_hold(arm, option):
    """``fixed_lock`` fits one option on the block alone. Its scores and identity equal those the sealed lock gives the same option."""
    import numpy as np
    from corrected_cascade import stage3 as S3
    from tests.support import corrected_world as W
    from . import readers
    block, base = readers.block(), P.registered()
    given = base.ebm if arm == "EBM" else base.xgb
    rows = S3.selection_rows(block, *W.streams(block.y_train.index))
    with readers.recording():
        full = (S3.ebm_interaction_lock(block, rows, given, W.policy(20), margin=base.margin) if arm == "EBM" else S3.xgb_training_lock(
            block, rows, given, W.policy(20), fit_times=dict(balanced=1., unweighted=1.)))
        alone = P.fixed_lock(block, arm, option, given)
        chosen = [S3.fit_producer(block, lock, given) for lock in (alone, P.decided_lock(full, option))]
    assert full["identities"][option] == alone["identities"][option] and set(alone["streams"]) == {option}
    assert np.array_equal(full["streams"][option]["raw"], alone["streams"][option]["raw"])
    assert chosen[0].identity == chosen[1].identity and chosen[0].cut == chosen[1].cut
    assert alone["lock"] == option and P.FIXED in (alone.get("status"), alone.get("reason"))
    refused(lambda: P.decided_lock(alone, "zero" if arm == "XGB" else "balanced"), "holds no scores")


@pytest.fixture(scope="module")
def wide_block():
    """The sealed Stage 3 block of a synthetic population with enough subscribers in every fold for PR 47's rules to decide."""
    from corrected_cascade import stage3 as S3
    from tests.support import corrected_world as W
    return S3.make_block(W.pool(rows_per_day=45))


@pytest.mark.parametrize("arm", ("EBM", "XGB"))
def test_stages_1_and_2_reach_stage_3_only_through_its_choice(arm, wide_block):
    """The sealed Stage 3 functions on one block, below four different routers and flags. The scores of every option, their identity and the
    model fitted with it are the same each time, so a model with a fixed choice may be reused without a router. Only the choice can differ,
    and the registered procedure does make it when every row is uncertain: that is the Stage 2 bypass."""
    import numpy as np
    import pandas as pd
    from corrected_cascade import stage3 as S3
    from tests.support import corrected_world as W
    from . import readers
    base, index = P.registered(), wide_block.y_train.index
    given, (flags, routed) = base.ebm if arm == "EBM" else base.xgb, W.streams(index)
    every = lambda value: pd.Series(value, index=index)
    above = dict(router=(flags, routed), bypass=(flags, every(True)), other_flags=(~flags, routed), all_covered=(flags, every(False)))
    locks, models = {}, {}
    with readers.recording():
        for name, (one, two) in above.items():
            rows = S3.selection_rows(wide_block, one, two)
            lock = locks[name] = (
                S3.ebm_interaction_lock(wide_block, rows, given, W.policy(20), margin=base.margin) if arm == "EBM" else S3.xgb_training_lock(
                    wide_block, rows, given, W.policy(20), fit_times=dict(balanced=1., unweighted=1.)))
            models[name] = {o: S3.fit_producer(wide_block, P.decided_lock(lock, o), given) for o in lock["streams"]}
    first = locks["router"]
    assert set(first["streams"]) == (set(S3.designs()) if arm == "EBM" else {"balanced", "unweighted"})
    for name, lock in locks.items():
        for option, scores in lock["streams"].items():
            assert all(np.array_equal(scores[k], first["streams"][option][k]) for k in ("raw", "calibrated")), (name, option)
            assert lock["identities"][option] == first["identities"][option]
            assert models[name][option].identity == models["router"][option].identity and models[name][option].cut == models["router"][option].cut
    assert locks["bypass"]["support"] == dict(first["support"], abstentions=len(index), sufficient=True, table=locks["bypass"]["support"]["table"])
    assert locks["bypass"]["lock"] in first["streams"] and "inconclusive" not in str(locks["bypass"].get("reason", ""))


def test_the_formula_without_a_router_is_the_two_voter_formula():
    import numpy as np
    from feature_research import stage4_nested as N
    from . import readers
    rows, given = readers.rows4(routed=False), dict(N.FORMULA)
    with pytest.raises(ValueError):
        N.Formula().fit(given, rows)
    fitted = P.formula(given, rows)
    assert fitted["weights"]["glass"] == 0 and fitted["weights"]["lr"] + fitted["weights"]["ebm"] == pytest.approx(1)
    calls = N.Formula().score(fitted, rows)
    assert set(np.unique(calls.decision)) <= {0, 1}, "a bypassed router makes no row abstain"
    routed = readers.rows4()
    assert P.formula(given, routed) == N.Formula().fit(given, routed)


def test_the_class_cut_is_pr_45s_own_rule_over_other_options():
    import numpy as np
    from feature_research import arbiter_predictors as pred, stage4_nested as N
    rng = np.random.default_rng(1)
    y = (rng.random(800) < .2).astype(int)
    r = np.clip(.35 * y + rng.random(800) * .7, 0, 1)
    assert P.class_cut(y, r, N.CLASS_THRESHOLDS) == pred.full_cut(y, r)
    options = [.45, .55, .65]
    cost = lambda c: (int(np.sum((r >= c) & (y == 0)) + 2 * np.sum((r < c) & (y == 1))), -int(np.sum((r >= c) & (y == 1))))
    before = N.CLASS_THRESHOLDS
    assert P.class_cut(y, r, options) == min(options, key=cost) and N.CLASS_THRESHOLDS is before


@pytest.mark.parametrize("policy, lock", [
    (dict(family="class_retention", positive_retention=.8, negative_retention=.7), "class"), (dict(family="coverage", coverage=.75), "shared"),
    (dict(family="coverage_split", coverage=.75), "split"), (dict(family="joint", coverage=.75), "joint"),
    (dict(family="joint", coverage=.75, keep_native_recall=True), "joint"), (dict(family="recall_target", effective_recall=.6), "recall")])
def test_a_policy_is_locked_by_pr_47s_own_functions(refs, policy, lock):
    import numpy as np
    from selective5b import selective as F
    rng = np.random.default_rng(2)
    y = (rng.random(3000) < .25).astype(int)
    s = 1 / (1 + np.exp(-(rng.normal(size=3000) + 1.4 * (y - .5))))
    d, c = (s >= .55).astype(int), F.margin_confidence(s, .55)
    got = P.lock_policy(refs["glass"].override(policy=policy).values("policy"), calls=d, confidence=c, score=s, y=y)
    share = lambda v: P.share(v)
    if lock == "class":
        want = F.class_lock(c, d, [share(.8)])["positive"][0]["threshold"], F.class_lock(c, d, [share(.7)])["negative"][0]["threshold"]
        assert (got["positive"], got["negative"]) == want
        kept = (d == 1) & (c >= got["positive"])
        assert kept.sum() >= math.ceil(.8 * (d == 1).sum())
    elif lock == "shared":
        assert got["both"] == F.shared_lock(c, [share(.75)])[0]["threshold"]
    elif lock == "split":
        want = F.split_lock(y, d, c, share(.75), F.OBJECTIVES["errors"])
        assert (got["positive"], got["negative"]) == (want["t_pos"], want["t_neg"])
    elif lock == "joint":
        weights, keep = F.JOINT["native_recall" if policy.get("keep_native_recall") else "errors"]
        want = F.joint_lock(s, y, share(.75), weights, int(np.sum((d == 1) & (y == 1))) if keep else 0)["policy"]
        assert (got["positive_from"], got["negative_to"]) == (want["upper"], want["lower"])
    else:
        assert got["positive_from"] == F.recut_er(s, y, share(.6))["cut"]


@pytest.mark.parametrize("arm", ARMS)
def test_a_joint_policy_for_every_row_also_calls_those_between_its_cuts(arm, refs):
    """PR 47 marks such a lock. Its two cuts are neighbours among the fitting scores, and the score of another row can lie between them."""
    import numpy as np
    rng = np.random.default_rng(2)
    y = (rng.random(3000) < .25).astype(int)
    s = 1 / (1 + np.exp(-(rng.normal(size=3000) + 1.4 * (y - .5))))
    every, some = (refs[arm].override(policy=dict(family="joint", coverage=share)).values("policy") for share in (1., .8))
    got = P.lock_policy(every, calls=(s >= .55).astype(int), confidence=s, score=s, y=y)
    between = np.array([(got["positive_from"] + got["negative_to"]) / 2])
    act = lambda cuts: int(P.apply_policy(every, cuts, calls=[0], confidence=[0.], score=between)[0])
    assert got["every_row"] is True and act(got) in (0, 1) and act(dict(got, every_row=False)) == -1
    for k, cuts in P.registered_lock(arm, every)["cuts"].items():
        assert cuts["every_row"] is True and P.registered_lock(arm, some)["cuts"][k]["every_row"] is False


@pytest.mark.parametrize("arm", ARMS)
def test_the_names_of_the_registered_policies_are_found(arm, refs):
    """Every policy PR 47 Step 5B locked is found under the settings that describe it, with the coverage it recorded."""
    points = P.pinned("step5b_evaluation")["arms"][arm]["policies"]
    asked = {"F.grid.margin@0.60x0.70": dict(family="class_retention", positive_retention=.6, negative_retention=.7),
             "F.grid.reliability@0.80x0.90": dict(family="class_retention", ordering="reliability", positive_retention=.8, negative_retention=.9),
             "F.shared.margin@0.85": dict(family="coverage", coverage=.85), "F.split.reliability.errors@0.90": dict(
                 family="coverage_split", ordering="reliability", coverage=.9), "J.errors@0.80": dict(family="joint", coverage=.8),
             "J.native_recall@0.95": dict(family="joint", coverage=.95, keep_native_recall=True),
             "C.er.0.70": dict(family="recall_target", effective_recall=.7)}
    for name, policy in asked.items():
        v = refs[arm].override(policy=policy).values("policy")
        said = P.policy_words(v)
        assert P.policy_name(v) == name and "None" not in said
        assert all(f"{100 * x:g}%" in said for x in v.values() if isinstance(x, float)) and ("reliability" in said) is ("reliability" in name)
        lock = P.registered_lock(arm, v)
        if points[name]["status"] == "locked":
            assert lock["coverage"] == points[name]["achieved_coverage"] and len(lock["cuts"]) == 5
        else:
            assert lock is None
    for policy in (dict(family="coverage", coverage=.777), dict(family="class_retention", positive_retention=.65, negative_retention=.8)):
        assert P.registered_lock(arm, refs[arm].override(policy=policy).values("policy")) is None


@pytest.mark.parametrize("arm", ARMS)
def test_the_locks_repeat_pr_47s_cuts_on_its_own_fitting_scores(arm):
    """On the research machine only: the stored fitting-side scores of the accepted run give the cuts it locked. No label is read."""
    from corrected_stage4 import step4a
    from selective5b import selective as F
    from cascade_workbench import reference as R
    locks = P.pinned("step4a_locks")
    folder = R.Stores.find().path(M.PR47) / locks["run"]["run_id"]
    if not (folder / "step4a_inner.npz").is_file():
        pytest.skip("the stored scores of PR 47 are not here")
    a = step4a._arrays_read(folder, "step4a_inner.npz", locks["archives"]["inner"]["arrays"])
    for name in ("conservative", "balanced", "aggressive"):
        policy = WorkbenchConfig.profile(arm, name).values("policy")
        for k, cuts in P.registered_lock(arm, policy)["cuts"].items():
            at, native = f"{arm}.{k}.R.inner.", locks["sites"][arm][k]["native"]["cut"]
            got = P.lock_policy(policy, calls=a[at + "decision"], confidence=F.margin_confidence(a[at + "u"], native))
            assert (got["positive"], got["negative"]) == (cuts["positive"], cuts["negative"]), f"{name}, fold {k}"
