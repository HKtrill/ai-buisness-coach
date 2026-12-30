"""The exhibits about how a cascade is made: one stage in short, its router, a configuration and what it makes necessary, and what the work costs.

They read what the engine and the sealed records already state (``Experiment.stage``, ``planning``, PR 47's seal). None starts a step."""
from __future__ import annotations

from collections import Counter
from functools import partial
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd

from ..schema import frozen
from ..views import listed, short
from . import exhibits as X
from . import measures as D
from . import panels, style
from .diagrams import MODELS
from .evidence import CHANNELS, LEFT_OUT, MODES, ROUTES, STANDINGS, STORED, TRAINING, Evidence, _distinct_folds, outline, read
from .exhibit import Column, Exhibit, Scope, Table, count, need

PURPOSE = frozen(dict(stage1="A first probability for every row", stage2="Marks rows that clearly lean one way. It decides nothing",
                      stage3="A second score for every row, and a probability made from it", stage4="Weighs the three stages and makes the native call"))
KINDS = frozen(dict(glass=dict(stage1=("lr",), stage2=("glass_crossfit", "glass_router"), stage3=("ebm_lock", "ebm_producer")),
                    opaque=dict(stage1=("mlp",), stage2=("rf_crossfit", "rf_router"), stage3=("xgb_lock", "xgb_producer"))))
STAGES = ("stage1", "stage2", "stage3", "stage4")


def _title(section: str) -> str:
    return f"Stage {section[-1]}"


def _section(stage: Union[int, str]) -> str:
    name = f"stage{stage}" if str(stage) in ("1", "2", "3", "4") else str(stage)
    need(name in STAGES and not isinstance(stage, bool), f"stage = {stage!r}: name a stage, 1 to 4")
    return name


# =========================================================================== one stage in short
def stage(source: Any, number: Union[int, str]) -> Exhibit:
    """One stage at a glance: what it is for, what it reads, its settings and cut, and how it does where that is known.

    The rest is in the other tables. ``only("details")``: the features by name, the rows it learned from, how its cut was chosen, its fits.
    ``only("settings")``: every setting. ``only("steps")``: every step with its state, fits and time."""
    e, section = read(source), _section(number)
    need(section in e.modes, "one context has no Stage 4. Use a fold")
    config, model = _config(e), MODELS[e.arm][section][0]
    out = e.modes[section] == LEFT_OUT
    lines: List[Tuple[str, str]] = [("Purpose", PURPOSE[section])]
    if out:
        lines.append(("Left out", "Every row counts as uncertain"))
    else:
        lines += [("Reads", _reads(section)), ("Settings", _settings(config, section)), *_rule(e, section)]
    results, more = _result(e, section)
    details = [("Model", model), *([] if out else [("Inputs", _inputs(section)), *_fitted(e, section), *_how(e, section)]), *more, *_steps_said(e, section)]
    pair = (Column("what", ""), Column("value", ""))
    tables = dict(summary=Table(pd.DataFrame([*lines, *results], columns=["what", "value"]), pair),
                  details=Table(pd.DataFrame(details, columns=["what", "value"]), pair, "Details"), settings=_all_settings(config, section))
    steps = _steps(e, section)
    if steps is not None:
        tables["steps"] = steps
    notes = ["Diagnostics of one stage are no result of the cascade."] * (section != "stage4")
    return Exhibit(section, f"{style.NAME[e.arm]}, {_title(section)}: {model}", e.scope(section), tables, shown=["summary"], notes=notes, about=e.about())


def _config(e: Evidence):
    from ..configuration import WorkbenchConfig
    return e.x.config if e.x is not None else WorkbenchConfig.reference(e.arm)


def _reads(section: str) -> str:
    from shared.features import schemas as F
    as_of = lambda names: f"{len(names)} features as of the contact day"
    return dict(stage1=as_of(F.STAGE1_FEATURES), stage2=f"{len(F.STAGE2_BINS)} yes-or-no bins of {len(F.STAGE2_SOURCES)} features",
                stage3=as_of(F.STAGE3_FEATURES), stage4="Both probabilities, and the route and score of Stage 2")[section]


def _inputs(section: str) -> str:
    """The features by name, and what is read only while the stage is fitted."""
    from shared.features import schemas as F
    return dict(stage1=listed(F.STAGE1_FEATURES), stage2=f"bins of {listed(F.STAGE2_SOURCES)}", stage3=listed(
        F.STAGE3_FEATURES) + ". While it is fitted, also the calls of Stage 1 and the routes of Stage 2 for its rows, out of fold",
                stage4="the probabilities of Stages 1 and 3, and the route and score of Stage 2")[section]


def _fitted(e: Evidence, section: str) -> List[Tuple[str, str]]:
    """The rows a stage learned from, where that is on record for these rows."""
    if section == "stage4":
        if e.x is None:
            from .. import procedures as P
            rows = [P.pinned("step4a_locks")["sites"][e.arm][str(k)]["rows"]["fitting"] for k in e.folds]
        else:
            rows = [s["facts"].get("rows") for s in e.x.stage(4).data["steps"] if s["step"].startswith("stage4.") and int(s["step"][-1]) in e.folds]
        said = "the other four blocks, each scored by models that saw neither it nor the rows shown here"
    elif e.x is None or not e.x.lab.synthetic:
        from .. import planning as PL
        rows, said = [PL.seal()["bundles"][f"outer_{k}"]["pool"]["fitting_rows"]
                      for k in e.folds], "every row of the other four blocks that has enough history"
    else:
        return []
    rows = [int(r) for r in rows if r is not None]
    if not rows:
        return []
    many = f"{rows[0]:,}" if len(set(rows)) == 1 else f"{min(rows):,} to {max(rows):,}"
    return [("Fitted on", f"{many} rows in each fold: {said}" if len(e.folds) > 1 else f"{many} rows: {said}")]


def _settings(config, section: str) -> str:
    before, now = config.reference_values()[section], config.values(section)
    changed = [f"{k} {short(v)} (reference: {short(before.get(k))})" for k, v in now.items() if v != before.get(k)]
    return f"{len(now)}, all as in the reference" if not changed else f"{len(changed)} of {len(now)} changed: " + ", ".join(changed)


def _all_settings(config, section: str) -> Table:
    from .. import schema as S
    if not config.values(section):
        return Table(pd.DataFrame(dict(setting=[], value=[], reference=[], changed=[], meaning=[]), dtype=str), title="Settings")
    known, now = config.reference_values()[section], config.values(section)
    about = {x.name: x for x in S.settings(config.arm, section)}
    text = lambda v: None if v is None else short(v, True)
    return Table(
        pd.DataFrame([
            dict(setting=k, value=text(v), reference=text(known.get(k)), changed="changed" if v != known.get(k) else "", meaning=about[k].what)
            for k, v in now.items()
        ]), (("setting", "Setting"), ("value", "Value"), ("reference", "Reference"), ("changed", ""), ("meaning", "Meaning")), "Settings")


def _span(values: Sequence[float]) -> str:
    values = [v for v in values if v == v]
    if len(set(values)) < 2:
        return short(float(values[0])) if values else ""
    return f"{short(float(min(values)))} to {short(float(max(values)))}, one for each fold"


def _rule(e: Evidence, section: str) -> List[Tuple[str, str]]:
    if section == "stage2":
        return [("Rule", "Pass 1 sees every row, and Pass 2 what Pass 1 left")]
    if section == "stage4" and e.arm == "glass":
        return [("Rule", "Positive where the weighted margin is above 0")]
    c = X.cuts(e)
    return [("Cut", _span(list(c.cut[c.channel == dict(stage1="stage1", stage3="stage3_raw", stage4="stage4")[section]])))]


def _how(e: Evidence, section: str) -> List[Tuple[str, str]]:
    """Where the cut comes from."""
    if section == "stage2":
        return [("Its cuts", "router() shows the cuts or rules of a fold, and what they were chosen from. A row that no pass takes is uncertain")]
    if section == "stage4":
        return [] if e.arm == "glass" else [("Its cut", "a row is positive at or above it")]
    return [("Its cut", ("on the raw score, " if section == "stage3" else "") + "chosen on fitting rows by its F-score")]


def _calls_said(positive: int, precision: float, recall: float) -> str:
    """The calls at a cut in one line. A measure without a denominator is named, and gets no number."""
    right = f"{positive:,} positive, {precision:.1%} of them right" if positive else "No positive call, so its precision is undefined"
    return f"{right}. " + (f"{recall:.1%} of all subscribers found" if recall == recall else "Nobody subscribed, so recall is undefined")


def _result(e: Evidence, section: str) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """How the stage does, from the registered measures, and what belongs to the details. Without labels, what can be said without them."""
    if section == "stage2":
        t, out = X.routes(e), e.modes["stage2"] == LEFT_OUT
        rows = t.frame("routes").set_index("route")
        said = [("Routes", ", ".join(f"{k} {rows.share_of_rows[r]:.1%}" for r, k in zip(ROUTES, ("Pass 1", "Pass 2", "uncertain"))))] * (not out)
        if "measures" not in t.tables or out:
            return said, []
        m = t.frame("measures").set_index("measure").value
        right = [f"{name} {m[k]:.1%}" for k, name in (("pass1_npv", "Pass 1 NPV"), ("pass2_precision", "Pass 2 precision")) if m[k] == m[k]]
        gone = X.empty_passes(rows.rows)
        quality = ". ".join([*([", ".join(right)] if right else []), *(g.rstrip(".") for g in gone)])
        share = m["pass1_leakage_share"]
        caught = f"{share:.1%} of all subscribers" if share == share else "undefined, because nobody subscribed"
        return [*said, ("Quality", quality)], [("Pass 1 leakage", caught)]
    channel = dict(stage1="stage1", stage3="stage3_raw", stage4="stage4")[section]
    words = lambda v: "undefined" if v is None or v != v else f"{v:.4f}"
    if e.labelled:
        m = X.ranking(e, [channel]).frame("summary").iloc[0]
        return [("Ranking", f"Average precision {words(m.average_precision)}, ROC AUC {words(m.roc_auc)}"),
                ("Calls", _calls_said(int(m.positive_calls), m.precision, m.effective_recall))], []
    stored = (e.result.get("evaluation") or {}).get("stages")
    if stored and section in stored:
        m = stored[section]
        return [("Ranking", f"Average precision {words(m['average_precision'])}, ROC AUC {words(m['roc_auc'])}"),
                ("Calls", f"Precision {words(m['precision_at_cut'])}, recall {words(m['recall_at_cut'])} at its cut")], []
    positive = int(D.flags(e.frame[CHANNELS[channel].flag]).sum())
    right = "How many are right needs evaluate()" if len(e.without_action) < len(e.folds) else "No cut met the policy, so evaluate() refuses"
    return [("Calls", f"{positive:,} of {e.rows:,} rows positive. {right}")], []


def _nodes(e: Evidence, section: str) -> List[str]:
    return [f"outer_{k}.{kind}" for k in e.folds for kind in KINDS[e.arm].get(section, ())]


def _steps(e: Evidence, section: str) -> Optional[Table]:
    """Every step of the stage for the rows that are shown."""
    from .. import planning as PL
    if e.x is None:
        if section == "stage4":
            return None
        nodes = PL.seal()["nodes"]
        rows = [dict(step=n, state="sealed", action="reuse", facts=_facts(nodes[n]), recorded_seconds=float(nodes[n]["seconds"])) for n in _nodes(e, section)]
        return Table(pd.DataFrame(rows), (("step", "Step"), ("state", "State"), ("facts", "Result"), ("recorded_seconds", "Time in PR 47", "time")), "Steps")
    from ..results import _words
    from ..experiments import fits
    here = {f"outer_{k}" for k in e.folds} | {f"fold{k}" for k in e.folds}
    rows = []
    for s in e.x.stage(section).data["steps"]:
        if here & set(s["step"].split(".")):
            rows.append(dict(step=s["step"], state=s["state"], fits=fits(s["fits"]) if "fits" in s else "none here", facts=_words(s["facts"]),
                             seconds=s.get("seconds", D.NAN), attempt=s.get("attempt")))
    return Table(pd.DataFrame(rows), (("step", "Step"), ("state", "State"), ("fits", "Fits"), ("facts", "Result"), ("seconds", "Time", "time")), "Steps",
                 variable=("seconds", "attempt"))


def _facts(node: Mapping[str, Any]) -> str:
    lock, model, solver = (node.get(k) or {} for k in ("lock", "calibration", "solver"))
    status = node.get("statuses") or solver.get("statuses")
    status = listed(sorted(set(status))) if isinstance(status, list) else status
    found = dict(choice=lock.get("lock"), because=lock.get("reason") or lock.get("status"), cut=model.get("cut"), calibration=model.get("calibration"),
                 status=status)
    return ", ".join(f"{k} {short(v)}" for k, v in found.items() if v is not None)


def _steps_said(e: Evidence, section: str) -> List[Tuple[str, str]]:
    if e.modes[section] == LEFT_OUT:
        return []
    if e.x is None:
        return [("Fits", "none here. PR 47 fitted and sealed these models, and cost() shows what that took")]
    own = _own_cost(e.x)
    mine = own[own.stage == _title(section)] if len(own) else own
    plan, made = (int(mine[c].sum()) if len(mine) else 0 for c in ("fits_planned", "fits_made"))
    return [("Fits", f"{made:,} of {plan:,} made in this experiment" if plan else "none in this experiment. The accepted models are reused")]


# =========================================================================== the router itself
def router(source: Any, fold: Optional[int] = None) -> Exhibit:
    """How the router of one fold decides: the cuts of both forests with what they reached on fitting rows (OPAQUE), or its rules in the order they are
    tried (GLASS). It opens the fitted router, so it needs an experiment."""
    e = read(source)
    e.need_rows("The router itself")
    need(e.modes["stage2"] != LEFT_OUT, "Stage 2 is left out of this configuration, so there is no router")
    need(fold is not None or len(e.folds) == 1, f"every fold has a router of its own. Say which: fold = {listed(e.folds)}")
    k = e.folds[0] if fold is None else _distinct_folds(fold)[0]
    need(k in e.folds, f"fold = {fold!r}: this evidence has {listed(e.folds)}")
    found = e.x.load(f"outer_{k}.{KINDS[e.arm]['stage2'][1]}", "router").router
    scope = Scope(e.title, f"router of outer_{k}, on its fitting rows", MODES[TRAINING if e.modes["stage2"] == TRAINING else STORED], e.scope().standing)
    title = f"{style.NAME[e.arm]}: how the router of fold {k} decides"
    return (_rules if e.arm == "glass" else _bands)(found, title, scope, e)


#: The two registered denominators of the recall of a Pass 2 forest (``OperatingConstraints.recall_denominator``), in words.
DENOMINATORS = frozen({"global": ("all", "all subscribers among the fitting rows"), "remainder": ("own", "the subscribers among Pass 2's own fitting rows")})


def _learned_on(rows: int, subscribers: float, own_rows: Optional[int], own_subscribers: Optional[int]) -> pd.DataFrame:
    """The rows each pass was chosen on. ``own``: the rows that Pass 2 learned on, if they are not all fitting rows."""
    out = [("Pass 1", "all fitting rows", rows, subscribers), ("Pass 2", "all fitting rows", rows, subscribers) if own_rows is None else (
        "Pass 2", "its own fitting rows", own_rows, own_subscribers)]
    out = pd.DataFrame(out, columns=["step", "learned_on", "rows", "subscribers"])
    out["rows"], out["subscribers"] = [count(v, "a number of fitting rows") for v in out.rows], [_near(v) for v in out.subscribers]
    return out.assign(subscriber_rate=[D.ratio(a, b) for a, b in zip(out.subscribers, out.rows)])


def _near(value: float) -> int:
    """A count that was stored as a rate times the rows. It has to be a whole number again, apart from rounding."""
    need(abs(value - round(value)) < 1e-6, "the stored subscriber rate of the fitting rows belongs to another number of rows")
    return round(value)


POPULATIONS = (("step", "Pass"), ("learned_on", "Learned on"), ("rows", "Rows", "count"), ("subscribers", "Subscribers", "count"), (
    "subscriber_rate", "Subscribed", "share"))
OWN_ROWS = ("Pass 2 has fitting rows of its own. Each was let through by a Pass 1 that was learned without its label, and not by the Pass 1 shown here. So "
            "these rows and the rows that Pass 1 takes need not add up to all fitting rows.")


def _rules(r, title: str, scope: Scope, e: Evidence) -> Exhibit:
    """The conditions of a rule are a set. They are sorted here, because their order would change with the hash seed of the process."""
    rows, report = [], r.fit_report_ or {}
    for name, group in (("Pass 1", r.pass1_rules), ("Pass 2", r.pass2_rules)):
        for rule in group:
            rows.append(
                dict(number=len(rows) + 1, step=name, conditions=" and ".join(f"{c} = {int(v)}" for c, v in sorted(rule.segment)),
                     leans="negative" if name == "Pass 1" else "positive", precision=float(r._get_rule_precision(rule))))
    own = report.get("pass2_population") == "oof_remainder"
    fitting = len(report["remainder_mask"]) if own else None
    tables = dict(rules=Table(pd.DataFrame(rows), (("number", "Rule", "count"), ("step", "Pass"), ("conditions", "Matches where"), ("leans", "Leans"), (
        "precision", "Right, where it was chosen", "share")), "Rules, in the order they are tried"))
    if own:
        tables["populations"] = Table(_learned_on(fitting, float(r.training_base_rate) * fitting, report["remainder_rows"], report["remainder_positives"]),
                                      POPULATIONS, "What each pass learned on")
    return Exhibit(
        "router", title, scope, tables, notes=[
            "The first rule that matches decides the route. A row that no rule matches is uncertain. Right: did not subscribe in Pass 1, subscribed in Pass "
            "2, among the rows that the rule matches where its pass was chosen.", *[OWN_ROWS] * own], about=e.about())


def _bands(r, title: str, scope: Scope, e: Evidence) -> Exhibit:
    """The two cuts, the shares of the subscribers with their denominators, and the sweeps the cuts were chosen from (``rf_router.reporting`` shows the
    same in its own style). Every value is the stored one. The denominators are recounted, and have to give it."""
    from blackbox_pipeline.models.rf_router.config import ELIGIBILITY_NESTED_T1
    from blackbox_pipeline.models.rf_router.reporting import binding_after
    t, limits, report = r.thresholds_, r.config.constraints, r.fit_report_
    one, two, left = t.pass1, t.pass2, report.remainder
    need(one.sweep is not None and two.sweep is not None, "this router was stored without its sweeps")
    learned = _learned_on(report.n_train, float(report.training_base_rate) * report.n_train, left["n_rows"], left["n_positives"])
    every, own = learned.subscribers
    nested = r.config.eligibility == ELIGIBILITY_NESTED_T1
    code, words = DENOMINATORS[limits.recall_denominator]
    percent = lambda v: f"{v:.1%}"
    subscribers = pd.DataFrame([
        dict(step="Pass 1", measure="leakage", taken=int(one.positives_in_band), of=every, share=float(one.leakage_rate), denominator="all",
             which=DENOMINATORS["global"][1], limit=float(limits.max_subscriber_leakage_rate),
             asked=f"at most {percent(limits.max_subscriber_leakage_rate)}" + f", and {limits.max_subscriber_leakage_absolute:,} subscribers" * bool(
                 limits.max_subscriber_leakage_absolute < every)),
        dict(step="Pass 2", measure="recall", taken=int(two.positives_in_band), of=every if code == "all" else own, share=float(two.recall), denominator=code,
             which=words, limit=D.NAN if limits.min_recall_subscribe is None else float(limits.min_recall_subscribe),
             asked="no floor" if limits.min_recall_subscribe is None else f"at least {percent(limits.min_recall_subscribe)}")
    ])
    for s in subscribers.itertuples():
        need(abs(s.taken - s.share * s.of) < 1e-6, f"the stored {s.measure} of {s.step} is no share of {s.which}")
    if not nested:                                                   # one cut made both: it takes a row, or leaves it for Pass 2
        D.Check()("the rows of Pass 1 and the fitting rows of Pass 2", [one.band_size, left["n_rows"]], report.n_train)
    bands = pd.DataFrame([
        dict(step="Pass 1", rule="score below", cut=float(t.t1), rows=int(one.band_size), of=int(learned.rows[0]), right=float(one.band_precision),
             least=float(limits.min_precision_not_subscribe), stopped=binding_after(one.sweep, one.band_size)),
        dict(step="Pass 2", rule="score above", cut=float(t.t2), rows=int(two.band_size), of=int(learned.rows[1]), right=float(two.band_precision),
             least=float(limits.min_precision_subscribe), stopped=binding_after(two.sweep, two.band_size))
    ])
    sweeps = pd.concat([
        pd.DataFrame(
            dict(step="Pass 1", share_routed=one.sweep.coverage, right=one.sweep.npv, subscribers=one.sweep.leakage_rate, denominator="all",
                 cut=one.sweep.threshold, allowed=one.sweep.feasible)),
        pd.DataFrame(
            dict(step="Pass 2", share_routed=two.sweep.band_fraction, right=two.sweep.precision, subscribers=two.sweep.recall, denominator=code,
                 cut=two.sweep.threshold, allowed=two.sweep.feasible))
    ])
    chosen = pd.DataFrame(dict(step=["Pass 1", "Pass 2"], share_routed=[float(one.band_fraction), float(two.band_fraction)]))
    return Exhibit(
        "router", title, scope,
        dict(
            bands=Table(bands, (("step", "Pass"), ("rule", "Takes a row with a"), ("cut", "Cut", "value"), ("rows", "Rows taken", "count"),
                                ("of", "Of", "count"), ("right", "Right", "share"), ("least", "At least", "share"),
                                ("stopped", "What stops a larger band")), "The two cuts on fitting rows"),
            subscribers=Table(subscribers, (("step", "Pass"), ("measure", "Measure"), ("taken", "Subscribers taken", "count"), ("of", "Of", "count"),
                                            ("which", "Which are"), ("share", "Share", "share"), ("asked", "Asked for")), "Subscribers in the two bands"),
            populations=Table(learned, POPULATIONS, "What each pass learned on"), sweeps=Table(sweeps), chosen=Table(chosen)),
        draw=partial(panels.router, arm=e.arm), shown=["bands", "subscribers", "populations"], notes=[
            "Out-of-fold scores of the fitting rows. Right: did not subscribe in Pass 1, subscribed in Pass 2. Each cut takes the largest band that keeps "
            "its requirements, so what is reached here is optimistic for other rows.",
            OWN_ROWS if nested else "Pass 2 learned on the fitting rows that the cut of Pass 1 leaves.",
            "Leakage and recall are both shares of all subscribers among the fitting rows." if code == "all" else
            f"Leakage is a share of all subscribers among the fitting rows, and recall is set here to be a share of {words}. These are two denominators."
        ], about=e.about())


# =========================================================================== a configuration, and what it makes necessary
def settings(what: Any, other: Any = None, *, fold: Optional[int] = None, context: Optional[str] = None) -> Exhibit:
    """What a configuration changes, and what that makes necessary: the settings that differ, and for each stage whether it is reused or fitted again.

    ``what`` is a configuration, or an experiment with its own part of the data. ``other`` is the configuration to compare with, by default the reference.
    ``only("all")`` lists every effective setting. Nothing is run or authorized by looking."""
    from .. import planning as PL
    from ..configuration import WorkbenchConfig
    from ..experiments import Experiment
    x = what if isinstance(what, Experiment) else None
    config = x.config if x else what
    need(isinstance(config, WorkbenchConfig), "pass a configuration or an experiment")
    need(x is None or (fold is None and context is None), "an experiment has its own part of the data")
    before = getattr(other, "config", other) or WorkbenchConfig.reference(config.arm)
    compared = config.compare(before).data
    p = x.plan if x else PL.resolve(config, fold=fold, context=context)
    need(p, f"{config.title} is a design of PR 48. Nothing in it can be changed")
    need("refitted" in compared, "a historical cascade shares no settings that could be compared here")
    changed = pd.DataFrame(_differences(compared, config), columns=["setting", "before", "after", "before_shown", "after_shown", "needs"])
    count = Counter(c["setting"].split(".")[0] for c in compared["changed"])
    stages = pd.DataFrame(_consequences(p, count))
    known = config.reference_values()["policy"]
    policy = pd.DataFrame([dict(stage="Policy", setting=k, value=short(v, True), reference=short(known.get(k)), changed="changed" if v != known.get(k) else "",
                                meaning="") for k, v in config.values("policy").items()])
    every = pd.concat([*(_all_settings(config, s).frame().assign(stage=_title(s)) for s in STAGES if config.values(s)), policy])
    names = pd.DataFrame([dict(what="Configuration", identity=config.identity), dict(what="Compared with", identity=before.identity), dict(
        what="Plan", identity=p.specification()["plan_sha256"])] + ([dict(what="Execution specification", identity=x.specification)] if x else []))
    where = PL._said(p)
    scope = Scope(config.title, f"compared with {before.title}. Plan for the {where}", "read from the configurations and the plan, and nothing was run", "")
    notes = [
        "Refit and reuse are stated against the sealed run of PR 47." +
        (" Expected time is unknown: " + listed(p.unknown_time) + " can change how long a fit takes." if p.unknown_time else "")
    ]
    notes += ["Fits start only after review() and run(confirm=...). This view authorizes none."] * p.needs_fit
    return Exhibit(
        "settings", f"{config.title}: what changes and what follows", scope,
        dict(
            changed=Table(changed, (("setting", "Setting"), ("before_shown", "Before"), ("after_shown", "Now"), ("needs", "Needs")), "Changed settings"),
            stages=Table(stages, (("stage", "Stage"), ("state", "What happens"), ("reused", "Accepted results reused", "count"),
                                  ("fits", "Fits needed", "count"), ("recorded_seconds", "PR 47's time for them", "time")), "What follows"),
            all=Table(every, (("stage", "Stage"), ("setting", "Setting"), ("value", "Value"), ("reference", "Reference"), ("changed", "")),
                      "All effective settings"),
            identities=Table(names, (("what", ""), ("identity", "Identity")), "Identities")),
        draw=partial(panels.settings, arm=config.arm), shown=["changed", "stages"], notes=notes)


def _differences(compared: Mapping[str, Any], config) -> List[Dict[str, Any]]:
    """The changed settings with their full values, and as a reader sees them. A router that is left out is a change of the architecture."""
    from .. import planning as PL
    from ..views import pair
    full, out = lambda v: "not used" if v is None else short(v, True), []
    was, now = compared["architecture"]
    if was != now:
        out.append(dict(setting="architecture", before=was, after=now, before_shown=was, after_shown=now, needs="refit of " + listed(
            [_title(s) for s in PL.without_router(config)])))
    for c in compared["changed"]:
        a, b = ("not used" if v is None else v for v in (c["before"], c["after"]))
        one, two = pair(a, b)
        out.append(dict(setting=c["setting"], before=full(c["before"]), after=full(c["after"]), before_shown=one, after_shown=two, needs=c["needs"]))
    return out


def _consequences(p, changed: Mapping[str, int]) -> List[Dict[str, Any]]:
    from .. import planning as PL
    out, arm, sealed = [], p.config.arm, PL.seal()["nodes"]
    for s in STAGES[:3]:
        mine = {n: a for n, a in p.nodes.items() if PL._stage_of(arm, n) == s}
        acts = set(mine.values())
        out_ = PL.UNUSED in acts or s == "stage2" and not p.config.values("stage2")
        state = "left out" if out_ else "refit" if PL.FIT in acts else "decide again" if PL.DECIDE in acts else "reuse"
        work, seconds = PL._ledger(p.config, {n: a for n, a in mine.items() if a == PL.FIT}, {}, {}, sealed, p.fixed)
        out.append(dict(stage=_title(s), state=state, changed=int(changed.get(s, 0)), reused=sum(a == PL.KEEP for a in mine.values()), fits=int(sum(
            work.get(k, 0) for k in PL.FITS)), recorded_seconds=float(sum(seconds.values())) or D.NAN))
    if p.folds:
        acts = set(p.folds.values())
        sites = {k: a for k, a in p.folds.items() if a == PL.FIT}
        work, seconds = PL._ledger(p.config, {}, {}, sites, sealed, p.fixed)
        out.append(
            dict(stage="Stage 4", state="refit" if PL.FIT in acts else "decide again" if PL.DECIDE in acts else "reuse", changed=int(changed.get("stage4", 0)),
                 reused=sum(a == PL.KEEP for a in p.folds.values()), fits=int(work.get("stage4_fits", 0)),
                 recorded_seconds=float(sum(seconds.values())) or D.NAN))
        out.append(dict(stage="Policy", state=dict(lock="lock new cuts").get(p.policy, "reuse sealed cuts" if p.policy != PL.KEEP else "native, no cut"),
                        changed=int(changed.get("policy", 0)), reused=0, fits=0, recorded_seconds=D.NAN))
    return out


# =========================================================================== what the work costs
#: What a part of the data can show, by what was fitted for it.
SUPPORTS = (("one context", "context", "diagnostics of Stages 1 to 3, and never a result of the cascade"),
            ("one fold, five contexts", "fold", "a development result for that fold"), ("all 15 contexts", "development", "a pooled development result"))


def cost(source: Any) -> Exhibit:
    """How many models were fitted and how long that took: planned beside made, and PR 47's record beside this experiment.

    A time that was measured here differs from run to run, so it is metadata: it is shown, and no comparison of two runs looks at it. An experiment does
    not have to have run: then this is what it would take."""
    e = outline(source)
    if e.x is not None and e.x.blueprint.actions:
        stages, by = _own_cost(e.x), e.x.lab.recorded_by
        about = f"{e.population}, with everything it was made from"
        notes = [
            f"Recorded: {by}, for the steps that this experiment computes, with the reference settings, one thread and up to two steps at once. "
            "Measured: the steps that were made here, on this machine. The two are only comparable on a machine like that one."
        ]
    else:
        need(e.x is None or not e.x.lab.synthetic, "this experiment computes nothing, and nobody recorded what these synthetic rows would take")
        stages, notes = _recorded_cost(e), ["Recorded by PR 47 on Windows with one thread for each step. Nothing was fitted for this view."]
        about = "learning the whole cascade from the raw rows"
    scopes = {} if e.x is not None and e.x.lab.synthetic else dict(scopes=Table(pd.DataFrame(_scopes(e.arm)), (
        ("scope", "Part of the data"), ("contexts", "Contexts", "count"), ("fits", "Fits", "count"), ("recorded_seconds", "Recorded time", "time"), (
            "supports", "What it can show")), "What a complete refit of the reference takes"))
    mode = "read from stored records, and no model ran"
    measured = "measured_seconds" in stages
    columns = [("stage", "Step"), ("kinds", "Models"), ("fits_planned", "Fits planned", "count"), *[("fits_made", "Fits made", "count")] * measured,
               ("recorded_seconds", "Recorded time", "time"), *[("measured_seconds", "Measured time", "time")] * measured,
               ("peak_memory_mb", "Peak memory, MB", "number")]
    notes.append("Computing only. No cost of a wrong or a missing call is part of it.")
    return Exhibit("cost", f"{style.NAME[e.arm]}: fits and time", Scope(e.title, about, mode, STANDINGS.get(e.worth, e.worth)), dict(
        stages=Table(stages, columns, "By stage", variable=("measured_seconds", "peak_memory_mb") if measured else ()), **scopes),
        draw=partial(panels.cost, arm=e.arm), shown=["stages", *scopes], notes=notes,
        about=e.about())


GROUPS = (("features", "Features"), ("stage1", "Stage 1"), ("stage2", "Stage 2"), ("stage3", "Stage 3"), ("scores", "Scoring"), ("stage4", "Stage 4"),
          ("policy", "Policy"), ("evaluation", "Evaluation"))


def _own_cost(x) -> pd.DataFrame:
    from .. import planning as PL
    from .. import steps as T
    from ..experiments import STEP_FITS
    b, work, out = x.blueprint, x.work(), []
    recorded = PL.seal()["nodes"] if x.lab.basis.sealed else {}
    four = PL.stage4_seconds(x.config.arm) if x.lab.basis.sealed and not x.lab.synthetic else {}
    for group, name in GROUPS:
        mine = [n for n in b.actions if T.group(n) == group]
        if not mine:
            continue
        done = {n: work.found[n].verify(n)["record"] for n in mine if n in work.found}
        plan, made = Counter(), Counter()
        for n in mine:
            plan.update({k: low for k, (low, _) in b.expected(n).items()})
        for r in done.values():
            made.update(r["fits"])
        past = [recorded[n]["seconds"] for n in mine if n in recorded] + [four[int(n[-1])] for n in mine if n.startswith("stage4.") and four]
        out.append(
            dict(stage=name, steps=len(mine), steps_done=len(done), kinds=listed([f"{v:,} {STEP_FITS[k]}" for k, v in plan.items() if v]) or "none",
                 fits_planned=int(sum(plan.values())), fits_made=int(sum(made.values())), recorded_seconds=float(sum(past)) if past else D.NAN,
                 measured_seconds=float(sum(r["seconds"] for r in done.values())) if done else D.NAN, peak_memory_mb=max(
                     (r["peak_memory_bytes"] or 0 for r in done.values()), default=0) / 2**20 or D.NAN))
    return pd.DataFrame(out)


def _recorded_cost(e: Evidence) -> pd.DataFrame:
    """What PR 47 needed to learn this arm in all 15 contexts, by stage."""
    from .. import planning as PL
    from ..configuration import WorkbenchConfig
    p, sealed, out = PL.resolve(WorkbenchConfig.reference(e.arm), again="everything"), PL.seal()["nodes"], []
    for s, name in (("shared", "Features"), *((s, _title(s)) for s in STAGES[:3]), ("scores", "Scoring"), ("stage4", "Stage 4")):
        nodes = {n: a for n, a in p.nodes.items() if PL._stage_of(e.arm, n) == s}
        scored = p.requests if s == "scores" else {}
        work, seconds = PL._ledger(p.config, nodes, scored, p.folds if s == "stage4" else {}, sealed, None)
        named = {**PL.FITS, "stage4_fits": "Stage 4"}
        found = {k: work[k] for k in named if work.get(k)}
        out.append(
            dict(stage=name, kinds=listed([f"{v:,} {named[k]}" for k, v in found.items()]) or "none", fits_planned=int(sum(found.values())), fits_made=D.NAN,
                 recorded_seconds=float(sum(seconds.values())), peak_memory_mb=max(
                     (sealed[n].get("peak_memory_bytes") or 0 for n in (*nodes, *scored)), default=0) / 2**20 or D.NAN))
    return pd.DataFrame(out)


def _scopes(arm: str) -> List[Dict[str, Any]]:
    from .. import planning as PL
    from ..configuration import WorkbenchConfig
    out = []
    for said, scope, supports in SUPPORTS:
        p = PL.resolve(WorkbenchConfig.reference(arm), again="everything", **dict(context=dict(context="outer_0"), fold=dict(fold=0), development={})[scope])
        out.append(
            dict(scope=said, contexts=len(p.contexts), fits=int(sum(p.work.get(k, 0) for k in (*PL.FITS, "stage4_fits"))), recorded_seconds=float(
                sum(p.seconds.values())), supports=supports))
    return out
