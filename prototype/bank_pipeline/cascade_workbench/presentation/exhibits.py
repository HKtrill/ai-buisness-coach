"""The exhibits about results: how the scores rank, whether probabilities hold, where the router sends rows, what is decided in the end, what Stage 4
changes, and what abstaining costs and gives. Each function takes an experiment, the name of an arm, or an ``Evidence`` that was read before."""
from __future__ import annotations

from functools import partial
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ..views import listed
from . import measures as D
from . import panels, rules, style
from .evidence import CHANNELS, LEFT_OUT, NO_ACTION, RECORDED, ROUTES, Evidence, channel, read
from .exhibit import Column, Exhibit, Table, need

UNCERTAIN_IS_NOT_ABSTAIN = "Uncertain is a route of Stage 2, and abstain is a final action. One does not lead to the other."
OWN_CUT = "Every stage is shown at its own cut."
LOCKED = "Locked: cuts chosen on the fitting rows of each fold and applied once to its outer rows."
EXPLORATORY = "Exploratory: cuts chosen on the rows that are shown. This describes them and is no policy that anybody could use."
NO_CALL = MappingProxyType(dict.fromkeys(("positive_calls", "precision", "effective_recall", "specificity"), D.NAN))
MEASURES = (("precision", "Positive calls that are right"), ("npv", "Negative calls that are right"), ("effective_recall", "Subscribers found, of all"),
            ("selective_accuracy", "Calls that are right"), ("selective_risk", "FP + 2 FN per call"), ("coverage", "Rows with a call"))


def _named(route: str) -> str:
    return style.ROUTE_NAMES[route]


def empty_passes(rows: Mapping[str, int]) -> List[str]:
    """What cannot be said of a pass that took no row."""
    return [f"{step} took no row, so its {measure} is undefined." for r, step, measure in (("pass1", "Pass 1", "NPV"), ("pass2", "Pass 2", "precision")) if
            not rows[r]]


def without_action(e: Evidence, fold: Optional[int] = None) -> List[str]:
    """Which folds, or whether this one, have no final action, and why. That is a fact about the policy and says nothing about a row."""
    gone = {k: v for k, v in e.without_action.items() if fold in (None, k)}
    if not gone:
        return []
    why = "; ".join(dict.fromkeys(v for v in gone.values() if v))
    many = len(gone) > 1
    return [f"No cut met the policy on the fitting rows of fold{'s' * many} {listed(gone)}{f' ({why})' if why else ''}. So the rows of "
            f"{'these folds' if many else 'this fold'} have a native call and no final action. It is not an abstention, and no action is made up."]


# =========================================================================== cuts
def cuts(e: Evidence, folds: Sequence[int] = ()) -> pd.DataFrame:
    """The cut of each stage in each fold, or in ``folds``, on the scale of the score that is shown."""
    from .. import planning as PL
    from .. import procedures as P
    out = []
    for k in folds or e.folds:
        if e.x is None:
            at, four = PL.seal()["streams"][f"outer_{k}.{e.arm}.score_b{k}"]["cuts"], P.pinned("step4a_locks")["sites"][e.arm][str(k)]["native"]["cut"]
            found = dict(stage1=at["stage1"], stage3_raw=at["stage3"], stage4=four)
        else:
            step, = (s for s in e.x.stage("scores", f"outer_{k}").data["steps"] if s["step"] == e.x.blueprint.outer(k))
            found = dict(stage1=step["facts"]["stage1_cut"], stage3_raw=step["facts"]["stage3_cut"])
            if "stage4" in e.modes:
                found["stage4"] = next(s["facts"]["cut"] for s in reversed(e.x.stage(4).data["steps"]) if s["step"].endswith(f"fold{k}") and
                                       s["facts"].get("cut") is not None)
        if e.arm == "glass" and "stage4" in found:                   # the formula calls a row positive where its margin is above zero
            found["stage4"] = 0.
        out += [dict(fold=k, channel=c, cut=float(v)) for c, v in found.items()]
    return pd.DataFrame(out)


def _cuts_table(e: Evidence, *channels: str) -> Table:
    c = cuts(e)
    c = c[c.channel.isin(channels)] if channels else c
    c = c.assign(name=[CHANNELS[n].name for n in c.channel])
    return Table(c, (Column("fold", "Fold", "count"), Column("name", "Score"), Column("cut", "Cut", "value")), "Cuts")


# =========================================================================== ranking
def ranking(source: Any, scores: Union[None, int, str, Sequence[Union[int, str]]] = None) -> Exhibit:
    """How well the scores put subscribers first: ROC and precision-recall curves, with the calls of each stage at its own cut.

    ``scores``: ``1``, ``3``, ``4``, or a name of ``CHANNELS``. All stages by default. For an arm by name the curves are not on record, so this is the
    table of its measures."""
    e = read(source)
    if scores is None:
        scores = [1, 3, 4] if "stage4" in e.modes else [1, 3]
    names = [channel(s) for s in ([scores] if isinstance(scores, (int, str)) else scores)]
    need(len(set(names)) == len(names) and names, "name each score once")
    need("stage4" not in names or "stage4" in e.modes, "one context has no Stage 4. Use a fold")
    stages = [f"stage{CHANNELS[n].stage}" for n in names]
    notes = [
        "Average precision is the step-wise sum over the curve, not a trapezoidal area. Precision, recall and the dots are the calls of a stage at its "
        "own cut."
    ]
    if len(e.folds) > 1:
        notes.append("Pooled: the scores of all folds are ranked together, though every fold has models and cuts of its own.")
    head = (Column("name", "Score"), Column("roc_auc", "ROC AUC", "score"), Column("average_precision", "Average precision", "score"),
            Column("precision", "Precision", "score"), Column("effective_recall", "Recall", "score"), Column("positive_calls", "Positive calls", "count"),
            Column("base_rate", "Base rate", "score"))
    notes += ["The Stage 3 probability makes no call of its own: Stage 3 has its cut on the raw score."] * ("stage3" in names)
    if e.recorded is not None:
        return _recorded_ranking(e, names, stages, head, notes)
    frame, y = e.need_labels("A ranking")
    rows, one, two = [], [], []
    for n in names:
        c, s = CHANNELS[n], frame[CHANNELS[n].column].to_numpy(float)
        call = D.at_cut(y, frame[c.flag]) if c.flag else NO_CALL
        rows.append(dict(channel=n, stage=c.stage, name=c.name, **D.ranking(y, s), positive_calls=call["positive_calls"], precision=call["precision"],
                         effective_recall=call["effective_recall"], false_positive_rate=1 - call["specificity"]))
        one.append(D.roc(y, s).assign(channel=n))
        two.append(D.precision_recall(y, s).assign(channel=n))
    summary = pd.DataFrame(rows)
    notes += _undefined(rows[0])
    return Exhibit("ranking", f"{style.NAME[e.arm]}: how the scores rank", e.scope(*stages), dict(
        summary=Table(summary, head), roc=Table(pd.concat(one)), precision_recall=Table(pd.concat(two)), cuts=_cuts_table(e, *names)),
        draw=partial(panels.ranking, arm=e.arm), shown=["summary"], notes=notes, about=e.about())


def _undefined(row: Mapping[str, Any]) -> List[str]:
    """Which of the two measures of a ranking are undefined, and why."""
    gone = [name for k, name in (("roc_auc", "ROC AUC"), ("average_precision", "average precision")) if row[k] != row[k]]
    return [f"{listed(gone)[0].upper()}{listed(gone)[1:]} {'is' if len(gone) == 1 else 'are'} undefined: {row['undefined']}."] if gone else []


def _recorded_ranking(e: Evidence, names, stages, head, notes) -> Exhibit:
    calls, found, rows, folds = e.stagewise["stages"], e.recorded["systems"], [], []
    for n in names:
        s, c = found[f"corrected.{e.arm}{RECORDED[n]}"]["ranking"], D.confusion(calls[f"stage{CHANNELS[n].stage}"]) if CHANNELS[n].flag else NO_CALL
        low, high = e.recorded["ap_intervals"][f"corrected.{e.arm}{RECORDED[n]}"]
        rows.append(dict(channel=n, stage=CHANNELS[n].stage, name=CHANNELS[n].name, roc_auc=s["pooled"]["roc_auc"], average_precision=s["pooled"]["ap"],
                         ap_low=low, ap_high=high, base_rate=D.ratio(e.subscribers, e.rows), precision=c["precision"], effective_recall=c["effective_recall"],
                         positive_calls=c["positive_calls"]))
        folds += [dict(fold=k, name=CHANNELS[n].name, roc_auc=v["roc_auc"], average_precision=v["ap"]) for k, v in enumerate(s["folds"])]
    more = (Column("ap_low", "95% from", "score"), Column("ap_high", "to", "score"))
    return Exhibit("ranking", f"{style.NAME[e.arm]}: how the scores rank", e.scope(*stages), dict(
        summary=Table(pd.DataFrame(rows), (*head[:3], *more, *head[3:])), folds=Table(pd.DataFrame(folds), (
            Column("fold", "Fold", "count"), *head[:3]), "By fold"), cuts=_cuts_table(e, *names)), shown=["summary"], notes=[
                *notes, "The curves need the scores of single rows. Pass an experiment on the accepted reference to draw them."], about=e.about())


# =========================================================================== calibration and scores
def calibration(source: Any, score: Union[int, str] = "stage3", bins: int = D.BINS) -> Exhibit:
    """Whether a probability means what it says: the share of subscribers in bins of the predicted probability, and the scores of both classes.

    Only the two probabilities of the cascade can be asked for, ``"stage1"`` and ``"stage3"``. Raw scores, margins, votes and confidences claim none."""
    name = channel(score) if score != 3 else "stage3"
    c = CHANNELS[name]
    need(c.probability, f"{c.name} is no probability: {c.what}. Calibration is defined for {listed([v.name for v in CHANNELS.values() if v.probability])}. "
                        f"scores({name!r}) shows how it is distributed")
    e = read(source)
    frame, y = e.need_labels("Calibration")
    p = frame[c.column].to_numpy(float)
    check, table, found = D.Check(), D.calibration(y, p, bins), D.reliability(y, p, bins)
    check("the rows of the bins", table.rows, len(y))
    check("the subscribers of the bins", table.subscribers, int(y.sum()))
    summary = pd.DataFrame([dict(name=c.name, **found)])
    how = _calibrated(e) if name == "stage3" else ""
    return Exhibit(
        f"calibration_{name}", f"{style.NAME[e.arm]}: calibration of the {c.name}", e.scope(f"stage{c.stage}"),
        dict(
            summary=Table(summary,
                          (Column("name", "Probability"), Column("calibration_error", "Calibration error", "score"), Column(
                              "brier", "Brier score", "score"), Column("log_loss", "Log loss", "score"), Column(
                                  "mean_probability", "Mean probability", "score"), Column("base_rate", "Share that subscribed", "score"))),
            bins=Table(table, (Column("low", "Above", "value"), Column("high", "Up to", "value"), Column(
                "rows", "Rows", "count"), Column("subscribers", "Subscribers", "count"), Column(
                    "mean_probability", "Mean probability", "score"), Column("subscriber_rate", "Subscribed", "score"), Column("gap", "Gap", "score")),
                       "Bins"), scores=Table(D.distribution(p, y)),
            cuts=_cuts_table(e, name) if name == "stage1" else Table(pd.DataFrame(dict(fold=[], cut=[]), dtype=float)),
            checks=Table(check.frame(), title="Sums")), draw=partial(panels.calibration, arm=e.arm), shown=["summary"],
        notes=[
            f"The {c.name} is {c.what}.{how} Calibration error: the gap between the two rates in {bins} bins of equal width, weighted by their rows. Below "
            "the diagonal a probability is too high. A bin with few rows says little.",
            *["Stage 3 makes its call on the raw score, so its cut is not on this scale."] * (name == "stage3")
        ], about=e.about())


def _calibrated(e: Evidence) -> str:
    """Whether the map was applied, by fold, as the producers recorded it."""
    kind = dict(glass="ebm_producer", opaque="xgb_producer")[e.arm]
    steps = {s["step"]: s["facts"].get("calibration") for s in e.x.stage(3).data["steps"]}
    found = {steps.get(f"outer_{k}.{kind}") for k in e.folds} - {None}
    return f" Map in {'this fold' if len(e.folds) == 1 else 'these folds'}: {listed(sorted(found))}." if found else ""


def scores(source: Any, score: Union[int, str] = 4) -> Exhibit:
    """How one score is distributed, by class where the labels may be used, with the cut of its stage."""
    name = channel(score)
    c, e = CHANNELS[name], read(source)
    need("stage4" not in name or "stage4" in e.modes, "one context has no Stage 4. Use a fold")
    s = e.need_rows("A distribution")[c.column].to_numpy(float)
    low = -1. if (e.arm, name) == ("glass", "stage4") else 0.
    notes = [f"{c.name}: {c.what}."] + [e.why] * (not e.labelled)
    return Exhibit(f"scores_{name}", f"{style.NAME[e.arm]}: distribution of the {c.name}", e.scope(f"stage{c.stage}"), dict(
        scores=Table(D.distribution(s, e.y, low)), cuts=_cuts_table(e, name) if name != "stage3" else Table(pd.DataFrame(dict(fold=[], cut=[]), dtype=float))),
        draw=partial(panels.scores, name=c.name), shown=[], notes=notes, about=e.about())


# =========================================================================== the router
def routes(source: Any) -> Exhibit:
    """Where Stage 2 sends the rows, pass by pass, and how many of them subscribed where that is known."""
    e, check = read(source), D.Check()
    if e.stagewise is not None:
        found = {r: e.stagewise["routes"][r] for r in ROUTES}
        rows, subscribers = {r: v["rows"] for r, v in found.items()}, {r: v["positives"] for r, v in found.items()}
    else:
        frame = e.need_rows("Routing")
        route = frame.stage2_decision.to_numpy().astype(str)
        need(np.isin(route, ROUTES).all(), "a row has an unknown route")
        rows, subscribers = {r: int((route == r).sum()) for r in ROUTES}, _by_route(e, route)
    check("the rows of the three routes", rows.values(), e.rows)
    if subscribers is not None and e.subscribers is not None:
        check("the subscribers of the three routes", subscribers.values(), e.subscribers)
    all_, steps = D.routes(rows, subscribers, check), D.passes(rows, subscribers, check)
    count = [Column("rows", "Rows", "count"), Column("share_of_rows", "Of all rows", "share")]
    if subscribers is not None:
        count += [
            Column("subscribers", "Subscribers", "count"),
            Column("subscriber_rate", "Subscribed", "share"),
            Column("share_of_subscribers", "Of all subscribers", "share")
        ]
    tables = dict(
        passes=Table(steps, (Column("step", ""), Column("sees", "Sees", "count"), Column(
            "routes", "Routes", "count"), Column("share_of_seen", "Of those it sees", "share"), Column("share_of_all", "Of all rows", "share")),
                     "Pass by pass"), routes=Table(all_.assign(name=[_named(r) for r in all_.route]), (Column("name", "Route"), *count), "Routes"))
    if subscribers is not None:
        tables["measures"] = Table(D.router_measures(rows, subscribers), (Column("what", "Measure"), Column("value", "Value", "share"), Column(
            "numerator", "Rows", "count"), Column("denominator", "Of", "count"), Column("of", "Which are")), "Measures of the router")
    tables["checks"] = Table(check.frame(), title="Sums")
    out = e.modes.get("stage2") == LEFT_OUT
    notes = ["Stage 2 is left out of this configuration, so every row counts as uncertain and no pass ran."] if out else [
        "A route is evidence for Stage 4 and removes no row: every row is scored by Stages 3 and 4, whatever its route. " + UNCERTAIN_IS_NOT_ABSTAIN]
    notes += rules.solved(e) if e.arm == "glass" and not out else []
    notes += empty_passes(rows) if subscribers is not None and not out else [e.why] * bool(e.why and subscribers is None)
    return Exhibit("routes", f"{style.NAME[e.arm]}: where Stage 2 sends the rows", e.scope("stage2"), tables,
                   draw=None if out else partial(panels.routes, arm=e.arm), shown=["routes"] if out else ["routes", *["measures"] * (subscribers is not None)],
                   notes=notes, about=e.about())


def _by_route(e: Evidence, route: np.ndarray) -> Optional[Dict[str, int]]:
    """Subscribers by route: from labels, or from what ``evaluate`` stored for a single context."""
    if e.y is not None:
        return {r: int(e.y[route == r].sum()) for r in ROUTES}
    stored = (e.result.get("evaluation") or {}).get("stages")
    return {r: int(stored["stage2"][r]["subscribers"]) for r in ROUTES} if stored else None


# =========================================================================== native calls and final actions
def decisions(source: Any) -> Exhibit:
    """The final action of every row, by the route it took in Stage 2, and how the policy changed the native calls. Rows of a fold in which no cut met
    the policy have none. They are counted apart, and not as abstentions."""
    e, check = read(source), D.Check()
    need("stage4" in e.modes, "one context has no Stage 4 and no final action. Use a fold")
    if e.recorded is not None:
        c = D.calls_by_route(e.stagewise, check)
        c = c[c.stage == "Stage 4"]
        by = pd.DataFrame([dict(route=r.route, action=a, rows=int(n), native_positive=int(n) * (a == "positive"), native_negative=int(n) * (a == "negative"),
                                subscribers=int(s)) for r in c.itertuples() for a, n, s in (("positive", r.positive, r.tp), ("negative", r.negative, r.fn),
                                                                                           ("abstain", 0, 0))])
    else:
        f = e.frame
        by = D.actions_by_route(f.stage2_decision, f.native_call, e.actions, check, e.y)
    check("the rows of all final actions", by.rows, e.rows)
    total = by.groupby("action", sort=False)[["rows", "native_positive", "native_negative"]].sum().reset_index()
    total["share"] = [D.ratio(n, e.rows) for n in total.rows]
    native = {"positive": int(total.native_positive.sum()), "negative": int(total.native_negative.sum()), "abstain": 0, NO_ACTION: 0}
    total.insert(1, "native_calls", [native[a] for a in total.action])
    check("the native calls", native.values(), e.rows)
    policy = "every row gets its native call" if e.x is None else _policy(e)
    tables = dict(
        actions=Table(total, (Column("action", "Final action"), Column("native_calls", "Native calls", "count"), Column(
            "rows", "Final", "count"), Column("share", "Of all rows", "share")), "Native calls and final actions"), by_route=Table(
                by.assign(name=[_named(r) for r in by.route]),
                (Column("name", "Route"), Column("action", "Final action"), Column("rows", "Rows", "count"), *[Column("subscribers", "Subscribers", "count")] *
                 ("subscribers" in by)), "By route"))
    measured = _measured(e)
    if measured is not None:
        tables["measures"] = Table(measured, (Column("what", "Measure"), Column("native", "Native calls", "score"), Column("final", "Final actions", "score")),
                                   "Measures")
    tables["checks"] = Table(check.frame(), title="Sums")
    notes = [f"Policy: {policy}. A native call is what Stage 4 says at its cut. Only the policy can withhold it. " + UNCERTAIN_IS_NOT_ABSTAIN]
    notes += without_action(e) + [_not_measured(e)] * (measured is None) + (rules.solved(e) if e.arm == "glass" else [])
    return Exhibit("decisions", f"{style.NAME[e.arm]}: final actions by Stage 2 route", e.scope(), tables, draw=partial(panels.decisions, arm=e.arm),
                   shown=["actions", *["measures"] * (measured is not None)], notes=notes, about=e.about())


def _policy(e: Evidence) -> str:
    from .. import procedures as P
    policy = e.x.config.values("policy")
    if policy["family"] == "native":
        return "every row gets its native call"
    return P.policy_words(policy) + (". The cuts are locked on the fitting rows of each fold" if e.modes["policy"] != LEFT_OUT else "")


def _measured(e: Evidence) -> Optional[pd.DataFrame]:
    """Native calls and final actions by the registered measures: from the record, from labels of the reference, or as ``evaluate`` stored them."""
    if e.recorded is not None:
        native = final = e.recorded["arms"][e.arm]["policies"]["native"]["pooled"]
    elif e.y is not None:
        from selective5b import selective as F
        f = e.frame
        native, final = (F.point(e.y, a.to_numpy(np.int8), f.native_call.to_numpy(np.int8)) for a in (f.native_call, f.action))
    else:
        found = e.result.get("evaluation")
        if not found or not found.get("folds"):
            return None
        at = found["pooled"] if e.complete else found["folds"].get(str(e.folds[0])) if len(e.folds) == 1 else None
        if not at:
            return None
        native, final = at["native"], at["policy"]
    return pd.DataFrame([
        dict(measure=k, what=said, native=D.NAN if native[k] is None else float(native[k]), final=D.NAN if final[k] is None else float(final[k]))
        for k, said in MEASURES
    ])


def _not_measured(e: Evidence) -> str:
    """Why there are no measures here."""
    gone = e.without_action
    if len(gone) == len(e.folds):
        return "Without a final action there is nothing to measure, and evaluate() refuses it before it reads a label."
    if gone and e.complete:
        return "There is no pooled measure, because not every fold has final actions. Folds that have them are measured one by one."
    if (e.result.get("evaluation") or {}).get("folds") and len(e.folds) > 1:
        return "evaluate() stores measures for each fold and for all five together, and not for other choices of folds."
    return "Measures need evaluate(), which reads the outer labels and is counted."


# =========================================================================== Stage 3 against Stage 4
def changes(source: Any) -> Exhibit:
    """What the last stage changes: the calls it turns over, by route, and the measures of both stages."""
    e, check = read(source), D.Check()
    need("stage4" in e.modes, "one context has no Stage 4. Use a fold")
    count, known = lambda *keys: [Column(k, h, "count") for k, h in keys], lambda *keys: count(*keys) if e.stagewise is not None else []
    if e.stagewise is not None:
        table, s = D.changes(e.stagewise, check), e.stagewise["stages"]
        cells = pd.DataFrame([dict(stage=n, **{k: int(s[key][k]) for k in D.CELLS}) for key, n in D.STAGES[1:]])
        cells["positive_calls"] = cells.tp + cells.fp
        a, b = (cells.iloc[i] for i in (0, 1))
        delta = {k: int(b[k] - a[k]) for k in (*D.CELLS, "positive_calls")}
        check("true positives before, found and lost", [a.tp, table.subscribers_found.sum(), -table.subscribers_lost.sum()], b.tp)
        check("false positives before, added and removed", [a.fp, table.false_positives_added.sum(), -table.false_positives_removed.sum()], b.fp)
        cells = pd.concat([cells, pd.DataFrame([dict(stage="Change", **delta)])])
        calls = {n: D.confusion(s[key]) for key, n in D.STAGES[1:]}
        rank = _ranks(e)
        lines = [("precision", "Precision at its cut"), ("effective_recall", "Recall at its cut"), ("average_precision", "Average precision"),
                 ("roc_auc", "ROC AUC")]
        measured = pd.DataFrame(
            [dict(measure=k, what=w, stage3={**calls["Stage 3"], **rank[0]}[k], stage4={**calls["Stage 4"], **rank[1]}[k]) for k, w in lines])
        measured["difference"] = measured.stage4 - measured.stage3
    else:
        f, cells, measured = e.need_rows("This comparison"), None, None
        table = D.changes_without_labels(f.stage2_decision, f.stage3_flag, f.native_call, check)
    check("the rows of the three routes", table.rows, e.rows)
    head = (Column("name", "Route"), *count(("rows", "Rows"), ("unchanged", "Same call"), ("to_positive", "Now positive")),
            *known(("subscribers_found", "of them right")), *count(("to_negative", "Now negative")), *known(("false_positives_removed", "of them right")))
    tables = dict(changes=Table(table.assign(name=[_named(r) for r in table.route]), head, "Calls that Stage 4 changed"))
    if measured is not None:
        signed = lambda k: Column(k, k.upper(), "count")
        tables["measures"] = Table(measured, (Column("what", "Measure"), Column("stage3", "Stage 3", "score"), Column("stage4", "Stage 4", "score"), Column(
            "difference", "Difference", "signed")), "Measures")
        tables["cells"] = Table(cells, (Column("stage", ""), *(signed(k) for k in D.CELLS), Column("positive_calls", "Positive calls", "count")), "Counts")
    tables.update(cuts=_cuts_table(e, "stage3_raw", "stage4"), checks=Table(check.frame(), title="Sums"))
    notes = [
        OWN_CUT + " So a changed call can come from the cut alone and is no sign of more information. Average precision and ROC AUC do not depend on a cut. "
        "Shown as it is, without an interval, so no difference here is a finding."
    ]
    notes += [e.why] * (measured is None) + (rules.solved(e) if e.arm == "glass" else [])
    return Exhibit("changes", f"{style.NAME[e.arm]}: what Stage 4 changes after Stage 3", e.scope("stage3", "stage4"), tables, draw=partial(
        panels.changes, arm=e.arm), shown=["changes", *["measures", "cells"] * (measured is not None)], notes=notes, about=e.about())


def _ranks(e: Evidence) -> List[Dict[str, float]]:
    if e.recorded is not None:
        found = [e.recorded["systems"][f"corrected.{e.arm}{RECORDED[n]}"]["ranking"]["pooled"] for n in ("stage3_raw", "stage4")]
        return [dict(average_precision=r["ap"], roc_auc=r["roc_auc"]) for r in found]
    return [{k: D.ranking(e.y, e.frame[CHANNELS[n].column])[k] for k in ("average_precision", "roc_auc")} for n in ("stage3_raw", "stage4")]


# =========================================================================== risk and coverage
POINT = ("coverage", "selective_risk", "selective_accuracy", "precision", "npv", "effective_recall")


def _point(m: Mapping[str, Any], **more) -> Dict[str, Any]:
    return dict(more, **{k: D.NAN if m.get(k) is None else float(m[k]) for k in POINT})


def risk_coverage(source: Any, exploratory: bool = False) -> Exhibit:
    """What abstaining gives and costs: risk, precision, NPV and recall against the share of rows that get a call.

    For an accepted reference these are the operating points PR 47 locked and scored. An evaluated experiment adds its own point. ``exploratory`` adds
    the curve of the rows themselves, which needs the labels of an accepted reference."""
    e = read(source)
    need("stage4" in e.modes, "one context has no Stage 4 and no policy. Use a fold")
    lines, points = [], []
    known = e.recorded if e.recorded is not None else _record_of(e)
    if known is not None:
        lines, points = _locked(known["arms"][e.arm], None if e.complete else e.folds[0], e.arm)
    mine = (e.result.get("evaluation") or {}).get("folds") and _measured(e)
    if mine is not None and mine is not False and len(mine):
        own = mine.set_index("measure")
        if e.x.config.values("policy")["family"] != "native":
            points.append(_point(own.final.to_dict(), point=f"this experiment, {e.x.config.name}", look="own"))
        if not any(p["look"] == "native" for p in points) or e.x.plan.needs_fit:
            points = [p for p in points if p["look"] != "native"] + [_point(own.native.to_dict(), point="its native calls", look="native")]
    elif e.y is not None and known is None:
        own = _measured(e).set_index("measure")
        points.append(_point(own.native.to_dict(), point="native calls, every row", look="native"))
    if exploratory:
        frame, y = e.need_labels("An exploratory curve")
        lines += _explored(frame, y)
    need(lines or points, " ".join([f"There is no measure of {e.title} for {e.population}.", *without_action(e), _not_measured(e)]))
    curves = pd.DataFrame(lines, columns=["line", "look", "requested", *POINT])
    head = [Column(k, h, "share" if k == "coverage" else "score") for k, h in (("coverage", "Coverage"), ("selective_risk", "Selective risk"), (
        "selective_accuracy", "Calls that are right"), ("precision", "Precision"), ("npv", "NPV"), ("effective_recall", "Effective recall"))]
    kinds = {"locked": LOCKED if known is not None or mine is not None else "", "exploratory": EXPLORATORY if exploratory else ""}
    theirs = known is not None and e.recorded is None and e.y is None
    notes = [
        " ".join(v for v in kinds.values() if v),
        "The lines, the presets and the selective reference are those of the accepted reference, as PR 47 scored them on the same rows." if theirs else "",
        *without_action(e),
        "Selective risk is (FP + 2 FN) / rows with a call, by registration a count of errors and no cost. Effective recall counts "
        "every subscriber without a call as not found, so a low risk can come from answering few subscribers. The cuts of the folds are never averaged, and "
        "none of these policies has a cut for new customers. Shaded: a coverage below one half, which PR 47 registered as diagnostic only."
    ]
    return Exhibit("risk_coverage", f"{style.NAME[e.arm]}: risk and coverage", e.scope(), dict(
        points=Table(pd.DataFrame(points), (Column("point", "Operating point"), *head), "Operating points"),
        curves=Table(curves, (Column("line", "Line"), Column("requested", "Requested", "share"), *head), "Lines")),
        draw=partial(panels.risk_coverage, arm=e.arm), shown=["points"], notes=[n for n in notes if n], about=e.about())


def _record_of(e: Evidence) -> Optional[Mapping[str, Any]]:
    """PR 47's record, if it is about these very rows: one fold or all five, and real ones."""
    from .. import procedures as P
    return P.pinned("step5b_evaluation") if not e.x.lab.synthetic and (e.complete or len(e.folds) == 1) else None


def _locked(arm: Mapping[str, Any], fold: Optional[int], name: str):
    """The locked landscape of an arm, pooled or in one fold. In one fold PR 47 recorded every tenth of coverage."""
    from .. import manifest as M
    from ..configuration import PROFILES
    from ..procedures import policy_name
    lines, points, known = [], [], arm["policies"]

    def at(entry):
        if entry["status"] not in ("native", "locked"):
            return None
        return entry.get("pooled") if fold is None else {k: v[fold] for k, v in entry["folds"].items()} if entry.get("folds") else None
    for ordering in ("margin", "reliability"):
        for label, entry in sorted((n.split("@")[1], v) for n, v in known.items() if n.startswith(f"F.shared.{ordering}@")):
            m = at(entry)
            if m:
                lines.append(_point(m, line=f"by {ordering} (locked)", look=ordering, requested=float(label)))
    points.append(_point(at(known["native"]), point="native calls, every row", look="native"))
    if fold is None:
        chosen = M.current()["systems"][f"pr47_selective_reference.{name}"]["policy"]["name"]
        points.append(_point(at(known[chosen]), point=f"selective reference {chosen.split('@')[1]}", look="selective"))
        for p in ("conservative", "balanced", "aggressive"):
            points.append(_point(at(known[policy_name(PROFILES[p].policy)]), point=f"preset {p}", look="preset"))
        for kind, said in (("random", "random deferral (expected)"), ("oracle", "errors deferred first (oracle)")):
            found = arm["exploratory"][kind]
            lines += [_point(m if "coverage" in m else dict(m, coverage=float(g)), line=said, look=kind, requested=float(g)) for g, m in sorted((
                found.get("points") or found["outer_matched"]).items()) if m]
    return lines, points


def _explored(frame: pd.DataFrame, y: np.ndarray) -> List[Dict[str, Any]]:
    """The smallest set of rows with the surest calls that reaches each coverage of PR 47's grid."""
    from selective5b import selective as F
    _, found = F.fixed_curve(y, frame.native_call.to_numpy(int), frame.margin.to_numpy(float))
    with np.errstate(invalid="ignore"):                              # recall is undefined where nobody subscribed, and is shown as that
        m = F.curve_metrics(found, int(y.sum()), len(y))
        at = {float(g): F.best_at(found, int(y.sum()), len(y), coverage=float(g)) for g in F.GRID}
    return [_point({k: m[k][i] for k in POINT}, line="by margin (exploratory)", look="exploratory", requested=g) for g, i in at.items() if i is not None]
