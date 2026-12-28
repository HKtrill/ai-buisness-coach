"""Nobody can change what the next configuration is built from, and nothing but ``reference()`` returns the reference."""
from __future__ import annotations

import copy
import dataclasses
import json
import types
from collections.abc import Mapping

import pytest

from cascade_workbench import configuration as C
from cascade_workbench import inspection as I
from cascade_workbench import planning as PL
from cascade_workbench import procedures as P
from cascade_workbench import schema as S
from cascade_workbench import tables as T
from cascade_workbench import views as V
from cascade_workbench.configuration import PROFILES, Profile, WorkbenchConfig
from cascade_workbench.schema import ConfigurationError

ARMS = S.ARMS
PRESETS = ("conservative", "balanced", "aggressive")
#: The identities of the configurations that ship with the layer. They only move with the registrations or the schema, and then on purpose.
IDENTITIES = dict(
    glass=dict(reference="7231145172d63a7b", conservative="1914dfef4f66057f", balanced="0c693e1095438d52", aggressive="c8e484fe23a7357d",
               bypass="24a84eeae7215aae"),
    opaque=dict(reference="1b59c9584b8985f8", conservative="051cd03648d4dace", balanced="2f3b17ff7c1b37bf", aggressive="7eb7c0fd6f8207e1",
                bypass="d7c0f5e1d3eac3e0"))


def shipped():
    """Everything the layer offers, made now: its identity, its content and its status."""
    made = {(a, n): WorkbenchConfig.profile(a, n) for a in ARMS for n in ("reference", *PRESETS)}
    made.update({(a, "bypass"): WorkbenchConfig.reference(a).bypass_stage2() for a in ARMS})
    return {k: (c.identity, json.dumps(c.to_dict()), c.sealed, c.role, c.name) for k, c in made.items()}


@pytest.fixture(scope="module")
def before():
    return shipped()


def test_the_shipped_configurations_keep_their_identities(before):
    assert {a: {n: before[a, n][0][:16] for n in IDENTITIES[a]} for a in ARMS} == IDENTITIES
    assert [k for k, v in before.items() if v[2]] == [("glass", "reference"), ("opaque", "reference")]


# =========================================================================== what a module holds
def _containers(x, path, seen):
    """Every dict, list or set that can be reached from a value, with the way to it."""
    if id(x) in seen or isinstance(x, (type, types.ModuleType, types.FunctionType)):
        return
    seen.add(id(x))
    if isinstance(x, (dict, list, set, bytearray)):
        yield path
    if isinstance(x, Mapping):
        parts = x.items()
    elif isinstance(x, (list, tuple, set, frozenset)):
        parts = enumerate(x)
    elif dataclasses.is_dataclass(x):
        parts = vars(x).items()
    else:
        return
    for k, v in parts:
        yield from _containers(v, f"{path}.{k}", seen)


@pytest.mark.parametrize("module", (S, C, P, PL, I, V, T), ids=lambda m: m.__name__.rpartition(".")[2])
def test_no_module_holds_a_table_that_can_be_changed(module):
    """The catalogue, the conditions of its settings, the profiles and every other table serve all configurations of a process."""
    seen, found = set(), []
    for name, value in vars(module).items():
        if not name.startswith("__"):
            found += _containers(value, name, seen)
        if isinstance(value, types.FunctionType):
            for default in (*(value.__defaults__ or ()), *(value.__kwdefaults__ or {}).values()):
                found += _containers(default, f"{name}(...)", seen)
    assert not found


def test_a_configuration_a_step_a_profile_and_a_plan_hold_nothing_that_can_be_changed():
    c = WorkbenchConfig.reference("opaque").override(stage1=dict(threshold_grid=[.1, .4, .02]), policy=dict(family="coverage", coverage=.8))
    c = c.override(stage4=dict(class_cuts=[.3, .5]), policy=dict(family="native"))
    for x in (c, WorkbenchConfig.reference("glass"), WorkbenchConfig.profile("glass", "legacy"), PROFILES["balanced"], PL.resolve(c)):
        assert not list(_containers(x, type(x).__name__, set()))
        assert copy.copy(x) is copy.deepcopy(x) is x, "a copy of what cannot change is the thing itself"
    assert copy.deepcopy(c.differences()) == c.differences() and copy.deepcopy(c.steps) == c.steps
    assert len(c.steps) == 2 and c.steps[1].dropped == dict(policy=dict(coverage=.8))


# =========================================================================== profiles
def test_a_profile_definition_cannot_be_changed(before):
    """The finding of the review: this used to contaminate the next reference, which still called itself sealed."""
    for name, p in PROFILES.items():
        for change in (lambda: p.policy.update(family="coverage", coverage=.30), lambda: p.policy.clear(), lambda: p.policy.pop("family"),
                       lambda: p.policy.setdefault("family", "coverage")):
            with pytest.raises(AttributeError):
                change()
        with pytest.raises(TypeError):
            p.policy["family"] = "coverage"
        with pytest.raises(TypeError):
            PROFILES[name] = p
        for field in ("policy", "role", "what"):
            with pytest.raises(dataclasses.FrozenInstanceError):
                setattr(p, field, {})
            with pytest.raises(dataclasses.FrozenInstanceError):
                delattr(p, field)
    assert shipped() == before
    mine = dict(family="coverage", coverage=.8)
    p = Profile("mine", mine, "experiment")
    mine["coverage"] = .1
    assert p.policy["coverage"] == .8, "a profile keeps a copy of what it was given"


def test_the_reference_is_built_from_the_registrations_alone(before, monkeypatch):
    """Even another profile table cannot reach it. A preset does come from the table, and is checked like any other request."""
    odd = {n: Profile(p.what, dict(family="coverage", coverage=.3), p.role) for n, p in PROFILES.items()}
    monkeypatch.setattr(C, "PROFILES", types.MappingProxyType(dict(odd, aggressive=Profile("", dict(family="coverage"), "development example"))))
    for a in ARMS:
        c = WorkbenchConfig.reference(a)
        assert (c.identity, json.dumps(c.to_dict()), c.sealed) == before[a, "reference"][:3] and c.values("policy") == dict(family="native")
        known = S.reference_values(a)
        assert all(c.complete(s) == {x.name: known[s].get(x.name) for x in S.CATALOGUE[a][s] if x.editable} for s in S.SECTIONS)
        assert WorkbenchConfig.profile(a, "balanced").values("policy") == dict(family="coverage", ordering="margin", coverage=.3)
        with pytest.raises(ConfigurationError, match="policy.coverage: needs a value"):
            WorkbenchConfig.profile(a, "aggressive")


# =========================================================================== what is handed out
def _scribble(x, seen):
    """Overwrites everything that can be overwritten, all the way down, and counts it."""
    if id(x) in seen:
        return 0
    seen.add(id(x))
    n = 0
    if isinstance(x, (Mapping, list, tuple)):
        parts = list(x.values()) if isinstance(x, Mapping) else list(x)
        n += sum(_scribble(v, seen) for v in parts)
        if isinstance(x, dict):
            for k in x:
                x[k] = "SCRIBBLE"
            n += len(x)
        elif isinstance(x, list):
            x[:] = ["SCRIBBLE"]
            n += 1
    elif isinstance(x, V.Report) or dataclasses.is_dataclass(x) and not isinstance(x, type):
        n += sum(_scribble(v, seen) for v in list(vars(x).values()))
    return n


HANDED_OUT = dict(
    values=lambda c: c.values(), complete=lambda c: [c.complete(s) for s in S.SECTIONS], known=lambda c: [c._known(s) for s in S.SECTIONS],
    declared=lambda c: c.declared(), switched_off=lambda c: c.switched_off(), reference_values=lambda c: c.reference_values(),
    to_dict=lambda c: c.to_dict(), steps=lambda c: [(s, s.changes, s.dropped) for s in c.steps], differences=lambda c: c.differences(),
    describe=lambda c: c.describe(detail=True), stages=lambda c: [c.describe(stage=s, detail=True) for s in (1, 2, 3, 4, "policy")],
    status=lambda c: c.status(), validate=lambda c: c.validate(), preview=lambda c: c.preview(fold=0, detail=True),
    compare=lambda c: c.compare(WorkbenchConfig.reference(c.arm)), plan=lambda c: (PL.resolve(c, fold=0), PL.resolve(c, fold=0).specification()),
    acceptance=lambda c: P.acceptance(c), settings=lambda c: P.settings(c), stage4=lambda c: P.stage4(c), profiles=lambda c: C.profiles(c.arm),
    architectures=lambda c: C.architectures(), schema=lambda c: (S.settings(c.arm), S.reference_values(c.arm), S.counts(c.arm), S.registrations()),
    records=lambda c: (S.registered_sources(), S.historical_values(c.arm), PL.seal(), P.registered()))


@pytest.mark.parametrize("arm", ARMS)
def test_editing_what_one_configuration_hands_out_changes_no_other(before, arm):
    """Neither itself, nor its reference, nor a preset, nor the other arm, nor a table of a sealed module. A report used to hold such a table."""
    from blackbox_pipeline.models.meta_xgb.config import STAGE4_FEATURES
    from shared.stage2.binning import RF_FEATURES_BINARY
    names = list(RF_FEATURES_BINARY), list(STAGE4_FEATURES)
    trial = WorkbenchConfig.reference(arm).override(stage3=dict(ece_threshold=.1), policy=dict(family="coverage", coverage=.7), name="one")
    trial = trial.override(stage1=dict(threshold_grid=[.1, .4, .02]), stage3=dict(force_calibration=True))
    for c in (trial, WorkbenchConfig.reference(arm)):
        content, written = json.dumps(c.to_dict()), 0
        for what, get in HANDED_OUT.items():
            written += _scribble(get(c), set())
            assert json.dumps(c.to_dict()) == content, what
        assert written > 3000
    assert shipped() == before
    assert (list(RF_FEATURES_BINARY), list(STAGE4_FEATURES)) == names
    assert P.registered().stage2.contract.fingerprint() == S.registrations()["stage2_contract"]


def test_what_goes_in_is_copied_as_well():
    asked = dict(stage4=dict(proposals=[dict(learning_rate=.1, max_depth=2, min_child_weight=1., n_estimators=60, reg_alpha=.1, reg_lambda=1.,
                                             subsample=.8)], class_cuts=[.3, .5]))
    c = WorkbenchConfig.reference("opaque").change(asked)
    content = json.dumps(c.to_dict())
    _scribble(asked, set())
    assert json.dumps(c.to_dict()) == content


def test_a_report_is_the_readers_own():
    c = WorkbenchConfig.reference("glass")
    one, two = c.describe(), c.describe()
    _scribble(one.data, set())
    assert two.data == c.describe().data != one.data and one.text == two.text


# =========================================================================== who is the reference
def _forged():
    """What can be made of the reference, or made to look like it, without calling ``reference()``."""
    ref = WorkbenchConfig.reference("opaque")
    trial, equal = ref.override(stage3=dict(max_depth=4)), ref.override(stage3=dict(max_depth=5))
    replace = dataclasses.replace
    return dict(
        a_change=trial, an_equal_change=equal, a_change_taken_back=trial.override(stage3=dict(max_depth=5)), a_bypass=ref.bypass_stage2(),
        a_change_without_its_steps=replace(trial, steps=()), an_equal_one_without_its_steps=replace(equal, steps=()),
        the_reference_with_other_values=replace(ref, _values=trial._values), a_copy_by_replace=replace(ref),
        the_reference_as_a_bypass=replace(ref, architecture="stage2_bypass"), the_reference_as_the_other_arm=replace(ref, arm="glass"),
        a_preset_under_another_name=replace(WorkbenchConfig.profile("opaque", "balanced"), base="reference"),
        built_by_hand=WorkbenchConfig("opaque", "four_stage", "reference", (), ref.registrations, _reference=ref._reference, _values=ref._values))


@pytest.mark.parametrize("what", _forged())
def test_only_the_reference_is_sealed(what):
    c = _forged()[what]
    assert not c.sealed and c.role == "experiment" and c.name != "reference"
    if what != "the_reference_as_the_other_arm":                          # its values are those of another cascade, so there is nothing to show
        assert "reproduction" not in c.status().data["execution"] and "This is the reference itself" not in c.describe().text


def test_a_loaded_reference_stays_an_experiment_whatever_is_done_to_it(tmp_path):
    ref = WorkbenchConfig.reference("glass")
    d = WorkbenchConfig.load(ref.export(tmp_path / "ref.json"))
    for c in (d, dataclasses.replace(d, loaded=False), dataclasses.replace(d, loaded=False).override(), copy.copy(d)):
        assert c.identity == ref.identity and not c.sealed and c.role == "experiment"
    assert ref.sealed and copy.copy(ref).sealed and WorkbenchConfig.reference("glass") == ref, "a copy of it, unchanged, is still the reference"


def test_the_seal_does_not_survive_an_edit_by_force():
    """``object.__setattr__`` is no supported way to change anything. The seal looks at the values all the same."""
    other = WorkbenchConfig.reference("opaque").override(stage3=dict(max_depth=4))
    for name, value in (("_values", other._values), ("steps", other.steps), ("architecture", "stage2_bypass"), ("loaded", True)):
        ref = WorkbenchConfig.reference("opaque")
        object.__setattr__(ref, name, value)
        assert not ref.sealed, name


def test_equal_settings_and_the_reference_stay_two_things():
    """Computations can be shared, status cannot."""
    for a in ARMS:
        ref = WorkbenchConfig.reference(a)
        same = ref.override(stage3=dict(threshold_beta=2.))
        assert same.identity == ref.identity and same.compare(ref).data["same"] and "Their status is not" in same.compare(ref).text
        assert (ref.sealed, same.sealed) == (True, False) and ref.role != same.role
        assert ref.status().data["qualification"] != same.status().data["qualification"]


# =========================================================================== the schema
def test_the_schema_cannot_be_changed_through_a_setting():
    x = next(x for x in WorkbenchConfig.reference("glass").bypass_stage2().override(stage1=dict(penalty="l2")).differences() if x.name == "l1_ratio")
    with pytest.raises(TypeError):
        x.when["penalty"] = ("l2",)
    with pytest.raises(AttributeError):
        x.when.clear()
    for change in (lambda: setattr(x, "use", "frozen"), lambda: setattr(x.domain, "high", 9)):
        with pytest.raises(dataclasses.FrozenInstanceError):
            change()
    with pytest.raises(TypeError):
        S.CATALOGUE["glass"]["stage1"] = ()


def test_plain_and_frozen_say_the_same():
    value = dict(a=[1, dict(b=(2, [3]))], c=None, d="text", e=True)
    kept = S.frozen(value)
    value["a"][1]["b"][1].append(4)
    assert S.plain(kept) == dict(a=[1, dict(b=[2, [3]])], c=None, d="text", e=True) and not list(_containers(kept, "", set()))
    copied = S.plain(kept)
    copied["a"][1]["b"].clear()
    assert S.plain(kept)["a"][1]["b"] == [2, [3]]
