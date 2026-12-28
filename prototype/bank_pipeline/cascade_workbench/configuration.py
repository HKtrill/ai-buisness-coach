"""Configurations of the corrected cascades: choose one, change it, check it, compare it, preview it, save it.

    from cascade_workbench.configuration import WorkbenchConfig
    reference = WorkbenchConfig.reference("opaque")
    trial = reference.override(stage3={"max_depth": 4}, name="shallow trees")
    trial.describe(stage=3)        # its settings
    trial.compare(reference)       # what differs, and what that needs
    trial.preview()                # what would be refitted, and what is known about the time
    trial.export("shallow.json")   # and WorkbenchConfig.load("shallow.json")

A configuration never changes. ``override`` returns a new one, so no profile, reference or earlier trial is ever edited. What a
configuration, a profile or the schema holds is read-only all the way down, and what they hand out is a copy. Every request is checked
against ``schema`` when it is made: an unknown, frozen, unsupported, out-of-range or unused setting is refused with the reason, and so is one
that leaves a setting without the value it needs. Leaving out Stage 2 takes away Stage 2's settings and none of the other checks.

Reference values are read from PR 47's registrations through its own loaders, each against a pinned digest. The profile table adds nothing to
them. No file, name or equal value turns a configuration into the reference: only ``reference()`` returns it. Two configurations with the same
effective settings share one ``identity``, so their computations can be shared, and nothing else follows from it.

Nothing here fits a model, starts a solver, scores a row or writes a record, and none of it needs the reproduction gate."""
from __future__ import annotations

import difflib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from . import manifest as M
from . import schema as S
from .schema import ConfigurationError
from .views import Report, listed, short

FORMAT, IDENTITY = "pr49.workbench_configuration/1", "pr49.configuration_identity/1"
FOUR_STAGE, BYPASS, DESIGN, HISTORICAL = "four_stage", "stage2_bypass", "pr48_design", "pr39_historical"
ARCHITECTURES = MappingProxyType({
    FOUR_STAGE: "the corrected PR 47 cascade",
    BYPASS: "the corrected cascade without a router. Every eligible row is marked uncertain at Stage 2, and what reads Stage 2 is learned again",
    DESIGN: "a preserved PR 48 design. Its stored development results can be replayed, nothing more",
    HISTORICAL: "a PR 39 cascade of Phase 1. A record of its settings"})


@dataclass(frozen=True)
class Profile(S.ReadOnly):
    """A named starting point. ``policy`` is what it changes of the reference, read-only. ``reference`` itself is built without this table."""
    what: str
    policy: Mapping[str, Any]
    role: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "policy", S.frozen(self.policy))


def _preset(kept: float) -> Dict[str, Any]:
    return dict(family="class_retention", ordering="margin", positive_retention=kept, negative_retention=kept)


PROFILES: Mapping[str, Profile] = MappingProxyType(dict(
    legacy=Profile("The historical PR 39 cascade. Shown for comparison, never run here", {}, "historical record"),
    reference=Profile("The corrected PR 47 cascade. The only profile that reproduces sealed results", {}, "sealed reference"),
    conservative=Profile("The reference, keeping the surest 60% of its positive and of its negative calls", _preset(.6), "development example"),
    balanced=Profile("The reference, keeping the surest 80% of its positive and of its negative calls", _preset(.8), "development example"),
    aggressive=Profile("The reference, keeping the surest 90% of its positive and of its negative calls", _preset(.9), "development example"),
    custom=Profile("Any of these with your own changes, except legacy", {}, "experiment")))
SHARES = ("The shares are asked of the calls on each fold's fitting rows. They are not probability thresholds, and the share kept on other rows "
          "differs. The names promise nothing, and equal shares do not make the two arms comparable")


@dataclass(frozen=True)
class Step(S.ReadOnly):
    """One override: what it asked for, and the identity it led to."""
    _changes: Mapping[str, Mapping[str, Any]]
    identity: str
    name: str = ""
    note: str = ""
    bypass: bool = False
    _dropped: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("_changes", "_dropped"):
            object.__setattr__(self, name, S.frozen(getattr(self, name)))

    @property
    def changes(self) -> Dict[str, Dict[str, Any]]:
        """The settings it asked for, by stage. A copy."""
        return S.plain(self._changes)

    @property
    def dropped(self) -> Dict[str, Dict[str, Any]]:
        """Earlier values that nothing reads any more after it, by stage. They are not kept. A copy."""
        return S.plain(self._dropped)


@dataclass(frozen=True, repr=False)
class WorkbenchConfig(S.ReadOnly):
    """One configuration. Get it from ``reference``, ``profile``, ``preserved`` or ``load``, and change it with ``override``."""
    arm: str
    architecture: str
    base: str                                                       # the profile or the PR 48 design it started from
    steps: Tuple[Step, ...]
    registrations: Mapping[str, str]
    loaded: bool = False
    _reference: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    _values: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    _made_as: str = field(default="", init=False, repr=False, compare=False)    # the profile or design it was returned as (``_made``)

    def __post_init__(self) -> None:
        for name in ("registrations", "_reference", "_values"):
            object.__setattr__(self, name, S.frozen(getattr(self, name)))
        object.__setattr__(self, "steps", tuple(self.steps))

    # ------------------------------------------------------------------------------------------------ where a configuration comes from
    @classmethod
    def reference(cls, arm: str) -> "WorkbenchConfig":
        """The corrected PR 47 cascade of an arm, ``glass`` or ``opaque``, read from its registrations now."""
        return cls.profile(arm, "reference")

    @classmethod
    def profile(cls, arm: str, name: str) -> "WorkbenchConfig":
        """A named profile: ``legacy``, ``reference``, ``conservative``, ``balanced`` or ``aggressive``."""
        _arm(arm)
        if name not in PROFILES or name == "custom":
            raise ConfigurationError(f"profile = {name!r}: " + ("a custom configuration starts from another profile. Use override(...)"
                                     if name == "custom" else f"unknown. {_nearest(name, PROFILES)}Known: {', '.join(PROFILES)}"))
        if name == "legacy":
            values, records = S.historical_values(arm)
            return _made(cls(arm, HISTORICAL, name, (), records, _reference=values, _values=values), name)
        known = S.reference_values(arm)                                 # the registrations, and nothing else, make the reference
        values = {s: {x.name: known[s].get(x.name) for x in S.CATALOGUE[arm][s] if x.editable} for s in S.SECTIONS}
        config = cls(arm, FOUR_STAGE, name, (), S.registrations(), _reference=known, _values=values)
        if name != "reference":                                         # a preset is checked like any other change of it
            config = replace(config._step(dict(policy=PROFILES[name].policy), "", ""), steps=())
        return _made(config, name)

    @classmethod
    def preserved(cls, name: str) -> "WorkbenchConfig":
        """A preserved PR 48 design, for example ``R-1``. Its settings belong to its own registration and cannot be changed."""
        from selective_cascade.model_evidence import dependencies as D
        name = name.removeprefix("pr48.")
        if name not in D.POLICIES:
            raise ConfigurationError(f"design = {name!r}: PR 48 executed no such design. {_nearest(name, D.POLICIES)}Known: {', '.join(D.POLICIES)}")
        entry = M.current()["systems"][f"pr48.{name}"]
        return _made(cls(entry["arm"], DESIGN, f"pr48.{name}", (), {"lock": entry["policy"]["lock"]}), f"pr48.{name}")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "WorkbenchConfig":
        """A configuration that ``export`` wrote. It is built again from its profile and its changes, and refused unless everything the file
        states comes out the same. It is always an experiment: a file cannot make itself the reference."""
        return _loaded(Path(path))

    # ------------------------------------------------------------------------------------------------ changing it
    def override(self, *, stage1: Optional[Mapping[str, Any]] = None, stage2: Optional[Mapping[str, Any]] = None,
                 stage3: Optional[Mapping[str, Any]] = None, stage4: Optional[Mapping[str, Any]] = None,
                 policy: Optional[Mapping[str, Any]] = None, name: str = "", note: str = "") -> "WorkbenchConfig":
        """A new configuration with these settings changed. All problems of a request are reported together."""
        return self.change(dict(stage1=stage1, stage2=stage2, stage3=stage3, stage4=stage4, policy=policy), name=name, note=note)

    def change(self, changes: Mapping[str, Optional[Mapping[str, Any]]], *, name: str = "", note: str = "") -> "WorkbenchConfig":
        """``override`` for changes that come as one mapping, as from a file or a command line."""
        return self._step(changes, name, note)

    def bypass_stage2(self, *, name: str = "", note: str = "") -> "WorkbenchConfig":
        """A new configuration without a router: Stage 1 stays, every eligible row is marked uncertain at Stage 2, and PR 47's procedure
        learns Stages 3 and 4 again on that. If the configuration fixes the Stage 3 choice as well, that is another experiment, and the views
        say so. ``uncertain`` is a Stage 2 route. A row abstains only if the policy says so."""
        return self._step({}, name, note, bypass=True)

    def _step(self, asked: Mapping[str, Optional[Mapping[str, Any]]], name: str, note: str, bypass: bool = False) -> "WorkbenchConfig":
        if self.architecture in (DESIGN, HISTORICAL):
            raise ConfigurationError(f"{self.title}: it cannot be changed. " + (
                "It is a record of a finished experiment, with its own locks. " if self.architecture == DESIGN else
                "It is a historical record on features that look ahead. ") + "Start from WorkbenchConfig.reference(...)")
        if self.architecture == BYPASS and bypass:
            raise ConfigurationError(f"{self.title}: Stage 2 is already bypassed")
        architecture = BYPASS if bypass else self.architecture
        used = tuple(s for s in S.SECTIONS if s != "stage2" or architecture != BYPASS)
        values, given, problems = S.plain(self._values), {}, []
        for section, changes in asked.items():
            if section not in S.SECTIONS:
                problems.append(f"{section}: unknown. {_nearest(section, S.SECTIONS)}Known: {', '.join(S.SECTIONS)}")
                continue
            if changes is not None and not isinstance(changes, Mapping):
                problems.append(f"{section}: give the changes as names and values, for example {section}={{\"name\": value}}")
                continue
            for key, value in (changes or {}).items():
                try:
                    x = _find(self.arm, section, key, value)
                    try:
                        values[section][key] = x.domain.accept(value)
                    except ValueError as exc:
                        raise ConfigurationError(f"{x.path} = {short(value, True)}: {exc}") from None
                    given.setdefault(section, {})[key] = values[section][key]
                except ConfigurationError as exc:
                    problems += exc.problems
        if architecture == BYPASS:                                      # Stage 2 goes with its settings. Every other section keeps its rules
            problems += [f"stage2.{n}: Stage 2 is bypassed, so nothing would read it" for n in given.get("stage2", ())]
            problems += [f"{x.path}: this configuration changed it, and nothing reads it once Stage 2 is bypassed. Start from one without Stage 2 "
                         "changes" for x in (self.differences() if bypass else ()) if x.section == "stage2"]
        problems += _unused(self.arm, values, given, used)
        problems += [] if problems else _combinations(self.arm, values, given, used)
        if problems:
            raise ConfigurationError(problems)
        dropped = _drop_idle(self.arm, values, self._reference, self.declared(), used)
        new = replace(self, architecture=architecture, _values=values)
        return replace(new, steps=(*self.steps, Step(given, new.identity, str(name), str(note), bypass, dropped)))

    # ------------------------------------------------------------------------------------------------ what it states
    @property
    def sealed(self) -> bool:
        """Whether this is the reference itself: what ``reference()`` returned, with the registered values. Nothing else qualifies, neither
        equal settings, nor a file, nor a change taken back, nor what ``dataclasses.replace`` makes of a configuration."""
        return (self._made_as == self.base == "reference" and self.architecture == FOUR_STAGE and not self.steps and not self.loaded and
                self.values() == self.reference_values())

    @property
    def role(self) -> str:
        if self.architecture == DESIGN:
            return "executed PR 48 design"
        return PROFILES[self._made_as or "custom"].role

    @property
    def name(self) -> str:
        """The name of its last change, or the profile it is. A change without a name says which one it was made from."""
        if not self.steps:
            return self._made_as or "custom"
        given = next((s.name for s in reversed(self.steps) if s.name), "")
        return self.steps[-1].name or (f"{given} (changed)" if given else "custom")

    @property
    def title(self) -> str:
        return f"{self.arm.upper()} {self.name}"

    @property
    def identity(self) -> str:
        """Digest of the arm, the architecture, the registrations and every effective setting. Names, notes and origin are left out."""
        from feature_research.research_records import content_digest
        return content_digest(dict(format=IDENTITY, arm=self.arm, architecture=self.architecture, design=self.base if self.architecture == DESIGN
                                   else None, registrations=dict(self.registrations), settings=self.values()))

    def complete(self, section: str) -> Dict[str, Any]:
        """Every editable value of a section. A setting that nothing reads under this configuration has its registered value. A copy."""
        return S.plain(self._values[section])

    def values(self, section: Optional[str] = None) -> Dict[str, Any]:
        """The effective settings: everything the cascade would read, with inherited values filled in. A copy: editing it changes nothing."""
        out = {s: self._effective(s) for s in S.SECTIONS} if self._values else {}
        return out[section] if section else out

    def _effective(self, section: str) -> Dict[str, Any]:
        if section == "stage2" and self.architecture == BYPASS:
            return {}
        v = self._values[section]
        found = {x.name: v[x.name] for x in S.CATALOGUE[self.arm][section] if x.editable and x.name in v and x.active(v)}
        return S.plain({k: v[k.removeprefix("pass2_")] if value == S.SAME else value for k, value in found.items()})

    def _known(self, section: str) -> Dict[str, Any]:
        """Every registered value of a section, those that cannot be changed included. A copy."""
        return S.plain(self._reference[section])

    def reference_values(self) -> Dict[str, Dict[str, Any]]:
        """The effective settings of the reference this configuration was built from."""
        known = {s: {x.name: self._reference[s].get(x.name) for x in S.CATALOGUE[self.arm][s] if x.editable} for s in S.SECTIONS}
        return replace(self, architecture=FOUR_STAGE, base="reference", steps=(), _values=known).values()

    def differences(self, other: Optional["WorkbenchConfig"] = None) -> List[S.Setting]:
        """The settings whose effective value differs from ``other``, or from the reference."""
        mine, base = self.values(), other.values() if other is not None else self.reference_values()
        return [x for x in S.settings(self.arm) if mine[x.section].get(x.name, _NOTHING) != base[x.section].get(x.name, _NOTHING)]

    def declared(self) -> Dict[str, Dict[str, Any]]:
        """What was asked for since the profile and still counts, before anything is inherited or filled in. A later request replaces an
        earlier one, or switches it off."""
        return self._history()[0]

    def switched_off(self) -> Dict[str, Dict[str, Any]]:
        """Earlier values that a later change switched off, and that nobody asked for again. They are not kept."""
        return self._history()[1]

    def _history(self) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        asked: Dict[str, Dict[str, Any]] = {}
        off: Dict[str, Dict[str, Any]] = {}
        for step in self.steps:
            for changes, into, out_of in ((step.changes, asked, off), (step.dropped, off, asked)):
                for section, values in changes.items():
                    for name, value in values.items():
                        into.setdefault(section, {})[name] = value
                        out_of.get(section, {}).pop(name, None)
        return tuple({s: c for s, c in found.items() if c} for found in (asked, off))

    # ------------------------------------------------------------------------------------------------ looking at it
    def __hash__(self) -> int:                                       # two equal configurations always share an identity
        return hash(self.identity)

    def __repr__(self) -> str:
        said = "; ".join(f"{s}.{k}={short(v)}" for s, c in self.declared().items() for k, v in c.items())
        return (f"<WorkbenchConfig {self.title}, {self.architecture}, {self.role}, identity {self.identity[:12]}" +
                (f", from {self.base}: {said}" if said else "") + ">")

    def describe(self, stage: Union[None, int, str] = None, detail: bool = False) -> Report:
        """The configuration in a few lines, or the settings of one stage (1 to 4, or ``"policy"``). ``detail`` adds where each value comes
        from, what reads it, and why the other settings cannot be changed."""
        from . import inspection
        return inspection.stage(self, _section(stage), detail) if stage is not None else inspection.overview(self, detail)

    def status(self) -> Report:
        """What this configuration is, and what follows from that: provenance, exposure, qualification, adoption, transfer and uses."""
        from . import inspection
        return inspection.status(self)

    def compare(self, other: "WorkbenchConfig") -> Report:
        """What differs from ``other``, the earlier configuration, and what each difference needs."""
        from . import inspection
        return inspection.compare(self, other)

    def validate(self) -> Report:
        """Check the whole configuration again: the registrations as they are now, every value, and the sealed configuration classes."""
        from . import inspection
        return inspection.validate(self)

    def preview(self, scope: str = "development", *, fold: Optional[int] = None, context: Optional[str] = None, check: bool = False,
                detail: bool = False, stores=None, again: Union[str, Sequence[str]] = ()) -> Report:
        """What would be reused and refitted, and what is known about the time. Nothing runs. ``fold=0`` plans one complete fold,
        ``context="outer_0"`` one diagnostic context. ``check`` hashes the files the plan would reuse and reads the state of the gate.
        ``detail`` lists every step. ``again`` asks for work a sealed result would save: ``"scores"``, ``"stage3"`` or ``"everything"``."""
        from . import planning
        return planning.plan(self, scope, fold=fold, context=context, check=check, detail=detail, stores=stores, again=again)

    # ------------------------------------------------------------------------------------------------ keeping it
    def to_dict(self) -> Dict[str, Any]:
        """The content of an exported file."""
        from feature_research.research_records import content_digest
        body = dict(
            format=FORMAT, schema_version=S.VERSION, arm=self.arm, base=self.base, architecture=self.architecture, registrations=dict(
                self.registrations), steps=[dict(name=s.name, note=s.note, bypass_stage2=s.bypass, changes=s.changes, identity=s.identity)
                                            for s in self.steps],
            effective=self.values(), identity=self.identity)
        return dict(body, content_sha256=content_digest(body))

    def export(self, path: Union[str, Path]) -> Path:
        """Write the configuration to a new JSON file. An existing file is never replaced, and no folder that holds evidence is written to."""
        path = _destination(Path(path))
        try:
            with open(path, "x", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(self.to_dict(), indent=1) + "\n")
        except OSError as exc:
            raise ConfigurationError(f"{path} cannot be written: {exc}") from exc
        return path


_NOTHING = object()


def _made(config: WorkbenchConfig, name: str) -> WorkbenchConfig:
    """Marks what ``profile`` and ``preserved`` return. ``dataclasses.replace`` never carries the mark on, so nothing made from it has one."""
    object.__setattr__(config, "_made_as", name)
    return config


# =========================================================================== finding and refusing settings
def _arm(arm: str) -> str:
    if arm not in S.ARMS:
        raise ConfigurationError(f"arm = {arm!r}: unknown. Known: {', '.join(S.ARMS)}")
    return arm


def _section(stage: Union[int, str]) -> str:
    name = f"stage{stage}" if str(stage) in "1234" and str(stage) else str(stage)
    if isinstance(stage, bool) or name not in S.SECTIONS:
        raise ConfigurationError(f"stage = {stage!r}: unknown. Use 1, 2, 3, 4 or \"policy\"")
    return name


def _nearest(name: str, known) -> str:
    """The known name that shares most words and letters with this one."""
    words = set(str(name).split("_"))
    score = {k: len(words & set(k.split("_"))) / len(words | set(k.split("_"))) + difflib.SequenceMatcher(None, str(name), k).ratio() for k in known}
    best = max(score, key=score.get, default=None)
    return f"Did you mean {best}? " if best and score[best] >= .8 else ""


def _find(arm: str, section: str, key: str, value: Any) -> S.Setting:
    here = {x.name: x for x in S.CATALOGUE[arm][section]}
    what = f"{section}.{key} = {short(value, True)}"
    if key not in here:
        place = lambda a, s: f"{a.upper()} {s if s == 'policy' else 'Stage ' + s[-1]}"
        instead = [k for k in S.INSTEAD.get(key, ()) if k in here]
        if instead:
            raise ConfigurationError(f"{what}: {place(arm, section)} uses {listed(instead)} instead")
        learner = "" if f"ranker_{key}" in here else S.learner_with(arm, section, key)
        if learner:
            raise ConfigurationError(f"{what}: unsupported. {learner} has this argument, and the corrected procedures offer no way to set it")
        hint = _nearest(key, [k for k, x in here.items() if x.editable])
        same = list(dict.fromkeys(place(x.arm, x.section) for a in S.ARMS for x in S.settings(a) if x.name == key))
        others = f"{listed(same)} ha{'s' if len(same) == 1 else 've'} one. " if same else ""
        at = section[-1] if section != "policy" else '"policy"'
        raise ConfigurationError(f"{what}: {place(arm, section)} has no such setting. {others}{hint}describe(stage={at}) lists them")
    x = here[key]
    if not x.editable:
        raise ConfigurationError(f"{what}: {S.USES[x.use]}. {x.what}: {S.REASONS[x.why]}" + (f". {x.note}" if x.note else ""))
    return x


def _unused(arm: str, values, given, used) -> List[str]:
    """Overrides that nothing would read, and settings that are read and have no value, in the sections the architecture uses."""
    problems = []
    for section in used:
        v, changes = values[section], given.get(section, {})
        problems += [f"{x.path} = {short(changes[x.name], True)}: nothing reads it unless {x.condition()}" for x in S.CATALOGUE[arm][section]
                     if x.name in changes and not x.active(v)]
        problems += [f"{x.path}: needs a value, because {x.condition()}" for x in S.CATALOGUE[arm][section]
                     if x.editable and x.when and x.active(v) and v[x.name] is None and not x.domain.none]
    return problems


def _drop_idle(arm: str, values, known, asked, used) -> Dict[str, Dict[str, Any]]:
    """Gives every setting that nothing reads its registered value again, and returns what was given up. Otherwise a value could stay behind
    unseen, change nothing in the identity, and come back with a later change that never asked for it."""
    dropped: Dict[str, Dict[str, Any]] = {}
    for section in S.SECTIONS:
        v = values[section]
        for x in S.CATALOGUE[arm][section]:
            if x.editable and not (section in used and x.active(v)):
                registered = S.plain(known[section].get(x.name))
                if v[x.name] != registered or x.name in asked.get(section, {}):
                    dropped.setdefault(section, {})[x.name], v[x.name] = v[x.name], registered
    return dropped


ORDERED = S.frozen(dict(
    glass=(("stage2", "min_pass1_rules", "max_pass1_rules"), ("stage2", "min_pass2_rules", "max_pass2_rules"),
           ("stage2", "min_precision_not_subscribe", "max_precision_not_subscribe"), ("stage2", "min_precision_subscribe", "max_precision_subscribe"),
           ("stage2", "min_recall_subscribe", "max_recall_subscribe"), ("stage3", "threshold_low", "threshold_high")),
    opaque=(("stage3", "threshold_low", "threshold_high"),)))


def _combinations(arm: str, values, given, used) -> List[str]:
    """Values that are fine alone and not together, or that a fit would silently turn into another value."""
    problems = []
    for section, low, high in (p for p in ORDERED[arm] if p[0] in used):
        a, b, apart = values[section][low], values[section][high], section == "stage3"
        if a > b or (apart and a == b):
            problems.append(f"{section}.{low} = {short(a, True)}: must be {'below' if apart else 'at most'} {section}.{high} = {short(b, True)}")
    one = given.get("stage1", {})
    if "pos_ratio" in one or "batch_size" in one or "val_fraction" in one:
        v, (natural, fewest) = values["stage1"], _smallest_fit(values["stage1"]["val_fraction"])
        if 0 < v["pos_ratio"] <= natural:
            problems.append(f"stage1.pos_ratio = {short(v['pos_ratio'], True)}: would change nothing. The subscribers already are {natural:.3f} of "
                            "the non-subscribers in some contexts. Use a larger value, or 0 to switch oversampling off")
        if v["batch_size"] > fewest:
            problems.append(f"stage1.batch_size = {v['batch_size']}: the smallest fit has about {fewest:,} rows, and the estimator silently clips to "
                            "the rows it has")
    return problems


def _smallest_fit(val_fraction: float) -> Tuple[float, int]:
    """The highest subscriber ratio of a context, and the gradient rows of the smallest inner fit (two nested ten-fold splits)."""
    from .planning import seal
    pools = [b["pool"] for b in seal()["bundles"].values()]
    return (max(p["fitting_positives"] / (p["fitting_rows"] - p["fitting_positives"]) for p in pools),
            int(min(p["fitting_rows"] for p in pools) * .81 * (1 - val_fraction)))


# =========================================================================== files
PROTECTED = ("research_logs", "models", "data", "tests", "cascade_workbench")


def _destination(path: Path) -> Path:
    if path.suffix != ".json":
        raise ConfigurationError(f"{path}: name the file with .json at the end")
    real = path.expanduser().resolve()
    inside = real.relative_to(M.BANK).parts if real.is_relative_to(M.BANK) else ()
    if inside and any(part in PROTECTED for part in inside[:-1]):
        raise ConfigurationError(f"{path}: that folder holds records, artifacts or code. Keep configurations in a folder of your own")
    if not real.parent.is_dir():
        raise ConfigurationError(f"{path}: the folder does not exist")
    if real.exists():
        raise ConfigurationError(f"{path} exists already, and nothing is ever overwritten. Choose another name")
    return real


FIELDS = frozenset(("format", "schema_version", "arm", "base", "architecture", "registrations", "steps", "effective", "identity", "content_sha256"))
STEP_FIELDS = frozenset(("name", "note", "bypass_stage2", "changes", "identity"))


def _once(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"the name {k!r} appears twice")
        out[k] = v
    return out


def _constant(word):
    raise ValueError(f"{word} is not a value")


def _json(path: Path) -> Any:
    """A JSON file, read as data only: no name twice, no NaN, nothing executable. PowerShell's UTF-8 mark at the start is allowed."""
    try:
        return json.loads(path.expanduser().read_text(encoding="utf-8-sig"), object_pairs_hook=_once, parse_constant=_constant)
    except FileNotFoundError:
        raise ConfigurationError(f"{path}: no such file") from None
    except (OSError, ValueError, RecursionError) as exc:
        raise ConfigurationError(f"{path.name}: not readable: {exc}") from None


def changes_file(path: Union[str, Path]) -> Dict[str, Dict[str, Any]]:
    """Changes written by hand, by stage: ``{"stage3": {"max_depth": 4}}``. They go through ``change`` like any others."""
    path = Path(path)
    body = _json(path)
    if isinstance(body, dict) and "format" in body:
        raise ConfigurationError(f"{path.name}: this is an exported configuration. Use it as SPEC")
    if not isinstance(body, dict) or not all(isinstance(v, dict) for v in body.values()):
        raise ConfigurationError(f'{path.name}: write the changes by stage, for example {{"stage3": {{"max_depth": 4}}}}')
    return body


def _loaded(path: Path) -> WorkbenchConfig:
    from feature_research.research_records import content_digest

    def need(ok: Any, message: str) -> None:
        if not ok:
            raise ConfigurationError(f"{path.name}: {message}")
    body = _json(path)
    need(isinstance(body, Mapping) and body.get("format") == FORMAT, f"not a workbench configuration ({FORMAT})")
    need(body.get("schema_version") == S.VERSION, f"written for schema {body.get('schema_version')}, and this is schema {S.VERSION}. Settings may "
         "have changed their meaning. Make the configuration again from its changes")
    extra, lost = sorted(set(body) - FIELDS), sorted(FIELDS - set(body))
    need(not extra, f"unknown field: {listed(extra)}. A file states settings. It cannot state its own status, qualification or adoption")
    need(not lost, f"missing: {listed(lost)}")
    need(isinstance(body["base"], str) and isinstance(body["registrations"], Mapping), "its base or its registrations are not in the expected form")
    need(isinstance(body["steps"], list) and all(isinstance(s, Mapping) and set(s) == STEP_FIELDS and isinstance(s["changes"], Mapping) and
                                                 isinstance(s["bypass_stage2"], bool) and all(isinstance(s[k], str) for k in ("name", "note"))
                                                 for s in body["steps"]), "its steps are not in the expected form")
    try:
        config = WorkbenchConfig.preserved(body["base"]) if body["base"].startswith("pr48.") else WorkbenchConfig.profile(body["arm"], body["base"])
    except ConfigurationError as exc:
        raise ConfigurationError(f"{path.name}: {exc}") from None
    need(config.arm == body["arm"], f"{body['base']} belongs to the other arm")
    now, then = config.registrations, body["registrations"]
    old = sorted(k for k in {*now, *then} if now.get(k) != then.get(k))
    need(not old, f"it was made from other registrations: {listed(old)}. Its reference values are not the current ones. Make it again from its "
         "changes")
    for i, s in enumerate(body["steps"]):
        try:
            config = config._step(s["changes"], s["name"], s["note"], s["bypass_stage2"])
        except ConfigurationError as exc:
            raise ConfigurationError([f"{path.name}, step {i + 1}: {p}" for p in exc.problems]) from None
        need(config.identity == s["identity"], f"step {i + 1} does not lead to the identity the file states. The file was edited, or it is damaged")
    config = replace(config, loaded=True)
    again = config.to_dict()
    wrong = sorted(k for k in FIELDS - {"content_sha256"} if json.dumps(again[k], sort_keys=True) != json.dumps(body[k], sort_keys=True))
    need(not wrong, f"{listed(wrong)}: not what its own changes lead to. The file was edited, or it is damaged")
    need(content_digest({k: v for k, v in body.items() if k != "content_sha256"}) == body["content_sha256"], "its digest does not match its content")
    return config


# =========================================================================== what there is
def architectures() -> Report:
    from . import inspection
    return inspection.architectures()


def profiles(arm: Optional[str] = None) -> Report:
    """The profiles, what each needs, and what is known about it."""
    from . import inspection
    return inspection.profiles(arm)
