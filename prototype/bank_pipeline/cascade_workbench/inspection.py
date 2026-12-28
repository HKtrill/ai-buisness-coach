"""What a configuration is, in words and tables. ``WorkbenchConfig`` and the terminal show these views. Nothing here changes a configuration.

Every view answers a developer's question first and keeps technical details for ``detail=True``."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from . import manifest as M
from . import procedures as P
from . import schema as S
from .configuration import (ARCHITECTURES, BYPASS, DESIGN, FOUR_STAGE, HISTORICAL, PROFILES, SHARES, WorkbenchConfig)
from .schema import ConfigurationError
from .views import Report, bullets, counted, listed, pair, paragraph, short, table

NUMBER = S.frozen(dict(stage1="Stage 1", stage2="Stage 2", stage3="Stage 3", stage4="Stage 4", policy="Policy"))
ESTIMATE = "a reliability estimate for its own calls"


def _entry(config: WorkbenchConfig) -> Mapping[str, Any]:
    """The authenticated manifest entry of the system a configuration is or comes from."""
    own = {DESIGN: config.base, HISTORICAL: f"pr39_cascade.{config.arm}"}
    return M.current()["systems"][own.get(config.architecture, f"corrected_{config.arm}")]


def needs(config: WorkbenchConfig, x: S.Setting) -> str:
    """What changing one setting of this configuration leads to."""
    from . import planning
    if x.name not in config.values(x.section):
        return "nothing: it is no longer read"
    if x.name == "ordering" and planning.resolve(config).reliability:  # PR 47's own belongs to PR 47's calls
        return ESTIMATE
    if x.use == "policy":
        return "no fit: " + ("the class cut is chosen again" if x.section == "stage4" else "native calls need no cut" if config.values(
            "policy")["family"] == "native" else "other cuts")
    return "refit of " + _stages(planning.follows(config, x.section)) + ", where the choice changes" * (x.name == planning.CHOICE[config.arm][2])


def _stages(names) -> str:
    numbers = [n[-1] for n in names if n != "policy"]
    return ("Stage " if len(numbers) == 1 else "Stages ") + listed(numbers)


# =========================================================================== one configuration
def overview(config: WorkbenchConfig, detail: bool = False) -> Report:
    """``config.describe()``: what it is, what it changes, and what each stage offers."""
    if config.architecture in (DESIGN, HISTORICAL):
        return _record(config, detail)
    from . import planning
    changed = config.differences()
    known = config.reference_values()
    values = config.values()
    this, contract = planning.experiment(config), P.acceptance(config)
    rows = [("Status", config.role), ("Architecture", f"{config.architecture}: {ARCHITECTURES[config.architecture]}"),
            *([("Experiment", this["what"])] if this["what"] else []),
            *([("Router fits", "accepted by " + planning.accepted_by(contract))] if contract["decides"] == "development" else []),
            *([] if config.sealed else [("Starts from", config.base + _policy_words(config))]), ("Identity", config.identity),
            *(("Note", s.note) for s in config.steps if s.note)]
    lines = [config.title, "", table(rows), ""]
    bypassed = config.architecture == BYPASS
    if changed or bypassed:
        shown = [("stage2", "in use", "bypassed", "refit of " + _stages(planning.without_router(config)))] * bypassed
        shown += [(x.path, *_both(x, known, values), needs(config, x)) for x in changed if not (bypassed and x.section == "stage2")]
        lines += ["Different from the reference:", "", table(shown, ("Setting", "Reference", "Here", "Needs"), most={1: 24, 2: 24}), ""]
        moot = [f"{s}.{k} = {short(v)}" for s, c in config.declared().items() for k, v in c.items() if f"{s}.{k}" not in {x.path for x in changed}]
        lines += [paragraph(f"Asked for, and the same as in the reference: {', '.join(moot)}."), ""] if moot else []
    else:
        same = "Same effective settings as the reference, so its computations can be shared. That gives it no status of its own."
        lines += ["This is the reference itself." if config.sealed else same, ""]
    off = [f"{s}.{k} = {short(v)}" for s, c in config.switched_off().items() for k, v in c.items()]
    lines += [paragraph(f"Switched off by a later change, and not kept: {', '.join(off)}."), ""] if off else []
    stages, data = [], {}
    for s in S.SECTIONS:
        fit, free = (sum(x.use == u for x in S.CATALOGUE[config.arm][s]) for u in ("refit", "policy"))
        off = s == "stage2" and bypassed
        offers = "none: bypassed" if off else listed([f"{fit} with a refit"] * bool(fit) + [f"{free} without a fit"] * bool(free))
        after = "nothing" if s == "policy" or off else _stages(planning.follows(config, s))
        stages.append((NUMBER[s], S.STAGES[config.arm][s][0], offers, after))
        data[s] = dict(title=S.STAGES[config.arm][s][0], editable_with_refit=0 if off else fit, editable_without_fit=0 if off else free)
    lines += [table(stages, ("", "Model", "Settings you can change", "A change refits")), ""]
    if detail:
        for s in S.SECTIONS:
            mine = [(x.name, short(values[s][x.name], x.domain.kind != "proposals"), _reference_note(x, known, values))
                    for x in S.CATALOGUE[config.arm][s] if x.name in values[s]]
            head = ("Setting", "Effective value", "Reference, where it differs")
            lines += [f"{NUMBER[s]}: {S.STAGES[config.arm][s][0]}", "", table(mine or [("none", "", "bypassed")], head, most={1: 60}), ""]
    lines += ["describe(stage=2) lists the settings of a stage.", "preview() shows what this configuration needs."]
    return Report("\n".join(lines), dict(
        _head(config), changed=_changes(config, known, values), switched_off=config.switched_off(), stages=data, effective=values,
        experiment={k: this[k] for k in ("name", "stage3_choice")}, stage2_contract=contract))


def _head(config: WorkbenchConfig) -> Dict[str, Any]:
    return dict(arm=config.arm, name=config.name, role=config.role, architecture=config.architecture, base=config.base, identity=config.identity,
                declared=config.declared())


def _policy_words(config: WorkbenchConfig) -> str:
    asked = PROFILES[config.base].policy
    return f": {P.policy_words(asked)}" if asked else ""


def _both(x: S.Setting, before: Mapping[str, Mapping[str, Any]], after: Mapping[str, Mapping[str, Any]]):
    """An earlier and a later value for a table, told apart even where their short forms agree."""
    a, b = before[x.section], after[x.section]
    if x.name in a and x.name in b:
        return pair(a[x.name], b[x.name])
    return tuple(short(v[x.name]) if x.name in v else "not used" for v in (a, b))


def _reference_note(x: S.Setting, known, values) -> str:
    same = x.name in known[x.section] and known[x.section][x.name] == values[x.section][x.name]
    return "" if same else (short(known[x.section][x.name], True) if x.name in known[x.section] else "not used")


def _changes(config: WorkbenchConfig, before, after, other: Optional[WorkbenchConfig] = None) -> List[Dict[str, Any]]:
    return [dict(setting=x.path, before=before[x.section].get(x.name), used_before=x.name in before[x.section], after=after[x.section].get(x.name),
                 used_after=x.name in after[x.section], use=x.use, needs=needs(config, x)) for x in config.differences(other)
            if not (config.architecture == BYPASS and x.section == "stage2")]


def _record(config: WorkbenchConfig, detail: bool) -> Report:
    """A PR 48 design or the historical cascade: a record, not something to configure."""
    e = _entry(config)
    rows = [("Status", config.role), ("Architecture", f"{config.architecture}: {ARCHITECTURES[config.architecture]}"), ("What it is", e["title"]),
            ("Qualification", e["status"]["qualification"]), ("Adoption", e["status"]["adoption"]), ("Identity", config.identity)]
    if config.architecture == DESIGN:
        rows.insert(3, ("Lock", f"{e['policy']['lock_status']}: {e['policy']['rule']}"))
    lines = [config.title, "", table(rows), "", *bullets(e["restrictions"]), "",
             "Nothing in it can be changed. preview() says what may still be done with it."]
    if config.architecture == HISTORICAL:
        lines[-1] += " describe(stage=2) shows what its records state."
    return Report("\n".join(lines), dict(_head(config), qualification=e["status"]["qualification"], adoption=e["status"]["adoption"],
                                         restrictions=list(e["restrictions"]), effective=config.values()))


# =========================================================================== one stage
def stage(config: WorkbenchConfig, section: str, detail: bool = False) -> Report:
    """``config.describe(stage=2)``: its settings with their values, and why the others cannot be changed."""
    from . import planning
    if config.architecture == DESIGN:
        raise ConfigurationError(f"{config.title}: it has no settings to show. Its registration and locks are its own")
    title, sentence = S.STAGES[config.arm][section]
    known, values = config._known(section), config.complete(section)
    items = S.CATALOGUE[config.arm][section]
    lines = [f"{config.title}, {NUMBER[section]}: {title}", "", paragraph(sentence)]
    if config.architecture == BYPASS and section == "stage2":
        text = ("This configuration bypasses Stage 2, so none of its settings is used. Every eligible row is marked uncertain. No router is "
                "fitted, so no contract accepts or refuses one.")
        return Report("\n".join([*lines, "", paragraph(text)]), dict(_head(config), section=section, title=title, settings=[],
                                                                     stage2_contract=P.acceptance(config)))
    if config.architecture == HISTORICAL:
        said = dict(features="Its features. Some of them look ahead", interactions="Feature pairs", weighting="Class weights")
        shown = [(x.name, short(known[x.name]), said.get(x.name, x.what)) for x in items if x.name in known]
        lines += ["", "What the PR 39 records state. Nothing here can be changed.", "", table(shown, ("Setting", "Value", "Meaning"), most={1: 28})]
        return Report("\n".join(lines), dict(_head(config), section=section, title=title, settings=[dict(
            name=x.name, value=known[x.name], use="historical record", what=x.what) for x in items if x.name in known]))
    can = [x for x in items if x.editable]
    changed = {x.name for x in config.differences()}
    rows, group, idle = [], None, []
    for x in can:
        if not x.active(values):
            idle.append(x)
            continue
        if x.group != group:
            group = x.group
            rows += [(group,)] * bool(group)
        value = short(values[x.name]) + (f" (was {short(known.get(x.name))})" if x.name in changed and x.name in known else "")
        rows.append((x.name, value, str(x.domain), x.what))
    lines += ["", table(rows, ("Setting", "Value", "Allowed", "Meaning"), most={1: 24, 2: 30}), ""]
    if idle:
        lines += ["Read only under a condition:", "", table([(x.name, str(x.domain), f"{x.what}. Read when {x.condition()}") for x in idle],
                  ("Setting", "Allowed", "Meaning"), most={1: 30}), ""]
    fits = [x for x in can if x.use == "refit"]
    if fits:
        lines.append(f"Changing {'one of these' if len(fits) > 1 else fits[0].name} needs a refit of {_stages(planning.follows(config, section))}.")
    for x in can:
        if x.use == "policy" and section == "stage4":
            lines.append(f"Changing {x.name} needs {needs(config, x)}.")
    contract = P.acceptance(config) if section == "stage2" else None
    if contract:
        lines += ["", paragraph(f"A router fit is accepted by {planning.accepted_by(contract)}.")]
        lines += ["", planning.contracts(contract)] if detail or contract["decides"] == "development" else []
    if section == "policy":
        lines.append("Changing the policy needs no fit. New cuts are locked on the fitting rows of each fold, from stored scores.")
        families = [(name, listed(needed) or "nothing", what) for name, (_, needed, what) in S.FAMILIES.items()]
        lines += ["", table(families, ("Family", "Needs", "What it does"), most={1: 28})]
    fixed = [x for x in items if not x.editable]
    lines.append("")
    if detail:
        lines += _technical(can, fixed, known)
        sets = values.get("proposals")
        if sets:
            numbered = [(i + 1, *(short(p[k]) for k in sets[0])) for i, p in enumerate(sets)]
            lines += ["", "Parameter sets, in order:", "", table(numbered, ("", *sets[0]))]
    else:
        for use in ("frozen", "unsupported"):
            lines.append(paragraph(f"{use.capitalize()}: {', '.join(x.name for x in fixed if x.use == use)}."))
        at = section[-1] if section != "policy" else '"policy"'
        lines += ["", f"describe(stage={at}, detail=True) says why, where each value comes from, and what reads it."]
    data = [dict(name=x.name, use=x.use, value=values.get(x.name) if x.editable else known.get(x.name), reference=known.get(x.name),
                 active=x.active(values) if x.editable else None, changed=x.name in changed, allowed=str(x.domain) if x.domain else None,
                 type=x.domain.kind if x.domain else None, what=x.what, group=x.group, condition=x.condition(), note=x.note, reads=x.reads,
                 reference_from=S.origin(x), nodes=list(x.kinds), needs=needs(config, x) if x.editable and x.active(values) else None,
                 reason=S.REASONS.get(x.why)) for x in items]
    return Report("\n".join(lines).rstrip(), dict(_head(config), section=section, title=title, settings=data, **(
        dict(stage2_contract=contract) if contract else {})))


def _technical(can: List[S.Setting], fixed: List[S.Setting], known: Mapping[str, Any]) -> List[str]:
    """Readers, sources and notes of the settings that can change, and the reasons for the others."""
    out = [table([(x.name, x.reads, S.origin(x) or "-") for x in can], ("Setting", "Read by", "Reference value from")), ""]
    notes: Dict[str, List[str]] = {}
    for x in can:
        if x.note:
            notes.setdefault(x.note, []).append(x.name)
    out += [*bullets([f"{listed(names)}: {note}." for note, names in notes.items()]), ""] if notes else []
    for use in ("frozen", "unsupported"):
        for why in dict.fromkeys(x.why for x in fixed if x.use == use):
            mine = [(x.name, _fixed_value(x, known), x.what + (f". {x.note}" if x.note else "")) for x in fixed if x.use == use and x.why == why]
            out += [paragraph(f"{use.capitalize()}: {S.REASONS[why]}."), "", table(mine, ("Setting", "Value", "What it is"), most={1: 44}), ""]
    return out[:-1]


def _fixed_value(x: S.Setting, known: Mapping[str, Any]) -> str:
    if x.name in known:
        value = known[x.name]
        said = ", ".join(value) if isinstance(value, list) and value and isinstance(value[0], str) else short(value)
        return said + (f" ({S.origin(x)})" if x.source.startswith(("code:", "default:")) and not isinstance(value, list) else "")
    if S.library(x):
        try:
            return short(S.library_default(x))
        except Exception:                                               # a library version without this argument hides nothing else
            return "library default"
    return "learned" if x.why == "derived" else "-"


# =========================================================================== what it is worth
def status(config: WorkbenchConfig) -> Report:
    """Provenance, operating range, exposure, qualification, adoption, transfer and uses, each on its own. Being able to choose a
    configuration says nothing about any of them."""
    sealed, given = config.sealed, config.architecture in (DESIGN, HISTORICAL)
    e = _entry(config) if sealed or given else {}
    known = None if given else P.registered_lock(config.arm, config.values("policy"))
    stages = [] if given else [x for x in config.differences() if x.section != "policy"]
    learned = bool(stages) or config.architecture == BYPASS
    qualification, adoption, transfer = (e["status"]["qualification"], e["status"]["adoption"], e["transfer"]) if sealed or given else (
        "none: a development example" if not config.steps and not config.loaded else "none: an experiment", "not adopted",
        "not evaluated: nothing was fitted or locked on the full population")
    body = dict(
        architecture=config.architecture, provenance=dict(base=config.base, registrations=dict(config.registrations), from_file=config.loaded,
                                                          steps=[dict(name=s.name, note=s.note, identity=s.identity) for s in config.steps]),
        parent=None if not config.steps else config.steps[-2].identity if len(config.steps) > 1 else WorkbenchConfig.profile(
            config.arm, config.base).identity,
        operating_range=_range(config, e, known, learned), outer_exposure=_exposure(config, e, known, learned), qualification=qualification,
        adoption=adoption, transfer=transfer, execution=_modes(config, e), restrictions=_restrictions(config, e))
    rows = [("Status", config.role), ("Starts from", config.base + (f", with {counted(len(config.steps), 'change')}" if config.steps else "") +
                                             ", read from a file" * config.loaded),
            ("Values from", ", ".join(f"{k} {v[:12]}" for k, v in config.registrations.items())), ("Operating range", body["operating_range"]),
            ("Outer results", body["outer_exposure"]), ("Qualification", qualification), ("Adoption", adoption), ("Transfer", transfer),
            *((("Can be used for" if i == 0 else ""), f"{k}: {v}") for i, (k, v) in enumerate(body["execution"].items()))]
    return Report("\n".join([config.title, "", table(rows), "", *bullets(body["restrictions"])]), dict(_head(config), **body))


def _range(config, e, known, learned) -> str:
    if config.architecture in (DESIGN, HISTORICAL):
        r = e["operating_range"]
        return f"{r['coverage']:.1%} of {r['on']}" if isinstance(r, Mapping) and "coverage" in r else str(r)
    policy = config.values("policy")
    if policy["family"] in ("native", "recall_target"):
        return "every eligible row gets a call"
    kept = f"It kept {known['coverage']:.1%} of the development rows" if known and not learned else (
        "The share it keeps is not known: it depends on cuts that do not exist yet")
    return f"{P.policy_words(policy)}. {kept}"


def _exposure(config, e, known, learned) -> str:
    if config.architecture == DESIGN:
        never = "no outer scoring" in e["status"]["qualification"]
        return "none of its own: PR 48 never scored it" if never else "known: PR 48 scored its stored actions"
    if config.architecture == HISTORICAL:
        return "known, on rows whose features look ahead"
    if learned:
        return "none for this configuration. Its rows were used by every earlier result"
    if config.values("policy")["family"] == "native":
        return "known: PR 47 scored these settings on the development rows"
    if known:
        return "known: PR 47 scored this policy on the development rows"
    return "none for this policy. PR 47 scored the same calls at full coverage"


def _modes(config, e) -> Dict[str, str]:
    offers = {k: v["how"] for k, v in e["capabilities"].items() if v["available"]} if e else {}
    if config.sealed:
        given = {k: offers[k] for k in ("development", "fixture", "inference")}
        return dict(reproduction="the gate repeats its sealed results without a fit", **given)
    if config.architecture == DESIGN:
        return dict(development=offers["development"])
    if config.architecture == HISTORICAL:
        return dict(verification="its files can be checked by their bytes", **{k: v for k, v in offers.items()})
    return dict(planning="preview, comparison and export", experiments="one context, one fold or all five folds, in a folder of your own "
                "(experiments.py). Nothing is fitted before its plan is confirmed")


def _restrictions(config, e) -> List[str]:
    if config.architecture in (DESIGN, HISTORICAL) or config.sealed:
        return list(e["restrictions"])
    out = ["Development evidence only. Being selectable is not being qualified or adopted.",
           "The rows, folds, seeds, feature timing and the 917 rows without history stay as PR 47 registered them."]
    if config.values("policy")["family"] != "native":
        out += [SHARES + "."] * (config.values("policy")["family"] == "class_retention")
        out += ["New rows cannot get this policy. Its cuts belong to development folds and are never averaged."]
    if P.acceptance(config)["decides"] == "development":
        out += ["Its router fits are accepted by a development contract. Meeting it is not meeting the registered Stage 2 contract."]
    return out


# =========================================================================== two configurations
def compare(config: WorkbenchConfig, other: WorkbenchConfig) -> Report:
    """``new.compare(old)``: every effective setting that differs, and what each difference needs."""
    if not isinstance(other, WorkbenchConfig):
        raise ConfigurationError("compare with another WorkbenchConfig, the earlier one of the two")
    if config.arm != other.arm:
        raise ConfigurationError(f"{config.title} and {other.title}: the arms have different settings. Equal values would not make them comparable "
                                 "either")
    if DESIGN in (config.architecture, other.architecture):
        raise ConfigurationError("a PR 48 design has its own registration and none of these settings. describe() and status() show what it is")
    head = f"{config.title} compared with {other.title}"
    if HISTORICAL in (config.architecture, other.architecture):
        return _across_time(config, other, head)
    from . import planning
    before, after = other.values(), config.values()
    bypass = BYPASS in (config.architecture, other.architecture) and config.architecture != other.architecture
    found = [x for x in config.differences(other) if not (bypass and x.section == "stage2")]
    rows = []
    if bypass:
        router = "" if config.architecture == BYPASS else ", and of Stage 2 where its settings differ from the reference"
        rows.append(("architecture", other.architecture, config.architecture, "refit of " + _stages(planning.without_router(config)) + router))
    rows += [(x.path, *_both(x, before, after), needs(config, x)) for x in found]
    estimate = any(row[-1] == ESTIMATE for row in rows)
    body = [table(rows, ("Setting", "Before", "After", "Needs"), most={1: 28, 2: 28})] if rows else [
        "No effective difference: every value the cascade would read is the same, and so is the identity.",
        "Their computations can be shared. Their status is not: " + f"{other.title} is {_a(other.role)}, {config.title} is {_a(config.role)}."]
    refit = {s for c in (config, other) for s in planning.without_router(c)} if bypass else set()
    for x in found:
        if x.use == "refit" and x.name in after[x.section]:
            refit.update(*(planning.follows(c, x.section) for c in (config, other)))
    if rows:
        cuts = ", and other policy cuts" * (after["policy"]["family"] != "native" and any(x.section == "policy" for x in found))
        fits = ["refit of " + _stages(sorted(refit))] * bool(refit) + ["fits of a reliability estimate"] * estimate
        body += ["", f"Together: {listed(fits) or 'no fit'}{cuts}. preview() gives the exact plan against the sealed run."]
    rules = [P.acceptance(c) for c in (other, config)]
    if None not in (r["effective"] for r in rules) and rules[0]["effective"] != rules[1]["effective"]:
        body += ["", *(paragraph(f"Router fits of {c.title} are accepted by {planning.accepted_by(r)}.") for c, r in zip((other, config), rules))]
    kinds = {planning.experiment(c)["name"] for c in (config, other)}
    if kinds == {planning.BYPASS_ALONE, planning.BYPASS_AND_FIXED}:
        body += ["", "Two different experiments: one lets PR 47's registered procedure choose Stage 3 again, the other fixes that choice."]
    return Report("\n".join([head, "", *body]), dict(
        before=_head(other), after=_head(config), same=not rows, architecture=[other.architecture, config.architecture],
        changed=_changes(config, before, after, other), refitted=sorted(refit), stage2_contract=dict(before=rules[0], after=rules[1])))


def _across_time(config: WorkbenchConfig, other: WorkbenchConfig, head: str) -> Report:
    """The corrected cascade beside the historical one: what both records state, and nothing about computations."""
    rows, old, new = [], *({s: c._known(s) for s in S.SECTIONS} for c in (other, config))
    for x in S.settings(config.arm):
        before, after = old[x.section], new[x.section]
        if x.name in before and x.name in after and before[x.name] != after[x.name]:
            rows.append((x.path, *pair(before[x.name], after[x.name])))
    text = [head, "", table(rows, ("Setting", "Before", "After"), most={1: 48}), "",
            "The models are different ones, fitted on different features. Nothing can be shared between them.",
            "Settings that the PR 39 records do not state are left out."]
    return Report("\n".join(text), dict(before=_head(other), after=_head(config), changed=[
        dict(setting=name, before=a, after=b) for name, a, b in rows]))


def _a(role: str) -> str:
    return ("an " if role[0] in "aeiou" else "a ") + role if role != "sealed reference" else "the sealed reference"


# =========================================================================== is it sound?
def validate(config: WorkbenchConfig) -> Report:
    """``config.validate()``. Values were checked when they were set. This repeats it against the registrations as they are now, and lets the
    sealed configuration classes read everything."""
    from corrected_cascade import graph as G
    checks: List[str] = []
    if config.architecture == DESIGN:
        lock = _entry(config)["policy"]["lock"]
        if lock != config.registrations["lock"]:
            raise ConfigurationError(f"{config.title}: its lock record is not the one it was read from")
        checks.append("its lock is the one the decision records pin")
    elif config.architecture == HISTORICAL:
        if S.historical_values(config.arm)[1] != dict(config.registrations):
            raise ConfigurationError(f"{config.title}: the historical records changed since it was read")
        checks.append("its values are what the PR 39 to 44 records state")
    else:
        if S.registrations() != dict(config.registrations):
            raise ConfigurationError(f"{config.title}: the registrations changed since it was read. Make it again")
        checks.append("the PR 47 registrations authenticate, and the reference values are theirs")
        again = WorkbenchConfig.profile(config.arm, config.base)
        for step in config.steps:
            again = again._step(step.changes, step.name, step.note, step.bypass)
        if again.identity != config.identity:
            raise ConfigurationError(f"{config.title}: its changes no longer lead to its identity")
        checks.append(f"{counted(sum(len(v) for v in config.values().values()), 'effective setting')} are allowed, used and consistent")
        built = P.settings(config)
        P.stage4(config)
        checks.append("the sealed configuration classes accept them")
        if not any(x.section in ("stage1", "stage2", "stage3") for x in config.differences()):
            told = _plan_record()["settings"]["describe_sha256"]
            if G.digest(built.describe) != told:
                raise ConfigurationError(f"{config.title}: the settings of Stages 1 to 3 are not those the accepted PR 47 run recorded")
            checks.append("Stages 1 to 3 get exactly the settings the accepted PR 47 run recorded")
    text = [f"{config.title}: valid", "", *bullets(checks)]
    changed = set() if config.architecture in (DESIGN, HISTORICAL) else {x.section for x in config.differences()}
    router = "stage2" in changed and config.architecture != BYPASS
    if changed - {"policy"} or config.architecture == BYPASS:
        text += ["", "Not checked: whether the fits will succeed." + " A router can still find nothing that meets its floors." * router]
    elif "policy" in changed and P.registered_lock(config.arm, config.values("policy")) is None:
        text += ["", "Not checked: whether every fold has a cut that meets this policy."]
    return Report("\n".join(text), dict(_head(config), valid=True, checks=checks))


def _plan_record() -> Mapping[str, Any]:
    """The plan of the accepted PR 47 run, against the digest its recovery registration pins."""
    from corrected_cascade import recovery
    from feature_research import research_records as records
    from . import planning
    with M._sealed():
        plan = records.read_run_record(planning.seal()["run"]["run_id"], "plan", root=M.BANK / M.PR47)
        pinned = recovery.registration()["scope"]["plan_content_sha256"]
        M.require(plan["content_sha256"] == pinned, "the plan of the PR 47 run is not the registered one")
    return plan


# =========================================================================== what there is
def architectures() -> Report:
    from selective_cascade.model_evidence import dependencies as D
    start = {FOUR_STAGE: ('reference("glass")', "glass"), BYPASS: ('reference("glass").bypass_stage2()', "glass --bypass-stage2"),
             DESIGN: ('preserved("R-1")', "pr48.R-1"), HISTORICAL: ('profile("glass", "legacy")', "glass:legacy")}
    systems = M.current()["systems"]
    designs = {n: systems[f"pr48.{n}"] for n in D.POLICIES}
    stages = {a: {s: S.STAGES[a][s][0] for s in S.SECTIONS} for a in S.ARMS}
    kinds = [(k, what, *start[k]) for k, what in ARCHITECTURES.items()]
    models = [(a, *list(stages[a].values())[:-1]) for a in S.ARMS]
    results = [(n, e["arm"], e["policy"]["lock_status"], e["status"]["qualification"]) for n, e in designs.items()]
    lines = ["Two arms, glass and opaque, in these architectures:", "",
             table(kinds, ("Architecture", "What it is", "WorkbenchConfig.", "Terminal"), most={1: 42}), "",
             table(models, ("Arm", "Stage 1", "Stage 2", "Stage 3", "Stage 4")), "",
             "Preserved PR 48 designs. None qualified, and none was adopted:", "", table(results, ("Design", "Arm", "Lock", "Result"))]
    return Report("\n".join(lines), dict(arms=list(S.ARMS), architectures=dict(ARCHITECTURES), stages=stages, designs={
        n: dict(arm=e["arm"], lock_status=e["policy"]["lock_status"], **e["status"]) for n, e in designs.items()}))


def profiles(arm: Optional[str] = None) -> Report:
    arms = [arm] if arm else list(S.ARMS)
    if not set(arms) <= set(S.ARMS):
        raise ConfigurationError(f"arm = {arm!r}: unknown. Known: {', '.join(S.ARMS)}")
    rows, data = [], {}
    for name, p in PROFILES.items():
        kept = {a: 1. if name == "reference" else P.registered_lock(a, p.policy)["coverage"] if p.policy else None for a in arms}
        fit = dict(legacy="cannot be run here", custom="depends on the change").get(name, "nothing")
        rows.append((name, fit, *("-" if kept[a] is None else f"{kept[a]:.1%}" for a in arms), p.what))
        data[name] = dict(what=p.what, role=p.role, policy=dict(p.policy), needs_fit={"nothing": False}.get(fit), coverage=kept)
    head = ("Profile", "Fits needed", *(f"{a.upper()} kept" for a in arms), "What it is")
    text = ["Profiles" + (f" of {arm.upper()}" if arm else ""), "", table(rows, head), "", *bullets([
        "Kept: the share of the development rows that got a call when PR 47 scored the policy.", SHARES + ".",
        "None of these is qualified or adopted by being chosen. status() shows what is known about a configuration."])]
    return Report("\n".join(text), data)
