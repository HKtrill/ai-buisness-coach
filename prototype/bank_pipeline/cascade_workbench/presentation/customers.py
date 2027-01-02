"""One customer from the raw row to the final action.

The stored models of the fold score this one row again, and PR 47's own trace (``corrected_stage4.inference.trace``) gives what happened inside: the
features, both passes of the router, the inputs of Stage 4 and, for GLASS, the exact terms. The result has to agree with the stored scores of the
row, by PR 47's rule for a row that is scored in another batch, or nothing is shown.

**What a contribution is.** In GLASS the terms of the EBM and of the formula are the model itself and add up to the score, so they are exact. The
forests, the network and the boosted trees of OPAQUE have no such terms. An attribution would need a method that somebody has chosen and named, so this
module shows their inputs and outputs and states no contribution. An exact term says how this model came to this score. It is no cause, and no proof
that the feature is useful."""
from __future__ import annotations

from functools import partial
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from .. import rulebook as B
from ..schema import frozen
from ..views import listed, short
from . import exhibits as X
from . import measures as D
from . import panels, rules, style
from .evidence import ACTIONS, LEFT_OUT, MODES, NO_ACTION, REPLAY, Evidence, read
from .exhibit import Exhibit, Scope, Table, need

INPUTS = frozen(dict(stage1_proba="Stage 1 probability", stage2_proba="Router score", stage2_pass1="Routed by Pass 1", stage2_pass2="Routed by Pass 2",
                     stage2_abstain="Router uncertain", stage3_proba="Stage 3 probability"))
VOTERS = ("Stage 1, logistic regression", "Stage 3, EBM", "Stage 2, router")
CALLS = frozen({True: "positive", False: "negative"})


def customer(source: Any, row: int, *, outcome: bool = False) -> Exhibit:
    """The way of one row through the cascade. ``row`` is its id, as in ``read(x).frame["row"]`` or in the index of ``x.table(fold)``.

    ``outcome`` adds whether the customer subscribed, where the labels may be used. It is no part of the decision. Where no cut met the policy in the fold
    of this row, the way ends with the native call, and the exhibit says that there is no final action."""
    e = read(source)
    frame = e.need_rows("The way of one customer")
    need("stage4" in e.modes, "one context has no Stage 4. Use a fold")
    need(isinstance(row, (int, np.integer)) and not isinstance(row, bool), f"row = {row!r}: a row id is a whole number")
    at = frame[frame.row == row]
    need(
        len(at) == 1,
        f"row {row}: none of the {len(frame):,} rows of this evidence. Its ids are in read(x).frame[\"row\"], for example {int(frame.row.iloc[0])}")
    r, k = at.iloc[0], int(at.fold.iloc[0])
    cut = X.cuts(e, (k,)).set_index("channel").cut
    inside = None if e.modes["stage2"] == LEFT_OUT else _inside(e, k, int(row), r, float(cut["stage4"]))
    value = e.actions[at.index[0]]
    final = NO_ACTION if np.isnan(value) else ACTIONS[int(value)]
    steps, policy = _path(e, k, r, cut, inside, final)
    raw = e.x.lab.rows().X.loc[row]
    tables = dict(
        path=Table(pd.DataFrame(steps), (("step", "Step"), ("what", "What it gives"), ("value", "Value", "value"), ("rule", "Rule"), ("outcome", "So"))),
        inputs=Table(pd.DataFrame(dict(column=[str(c) for c in raw.index], value=[short(_plain(v), True) for v in raw])),
                     (("column", "Raw column"), ("value", "Value")), "The raw row"))
    notes = ["The mark under a scale is the cut of the step.", f"Policy: {policy}. " + X.UNCERTAIN_IS_NOT_ABSTAIN, *X.without_action(e, k)]
    if inside:
        tables.update(inside["tables"])
        notes += inside["notes"]
        if "proof" in inside:
            notes.append(rules.said({k: inside["proof"]}))
    shown, about = ["path"] + ["contributions"] * ("contributions" in tables), e.about()
    if outcome:
        _, y = e.need_labels("The outcome of a customer")
        tables["outcome"] = Table(pd.DataFrame([dict(what="What happened", value="subscribed" if y[at.index[0]] else "did not subscribe")]),
                                  (("what", ""), ("value", "")))
        shown.append("outcome")
    ends = {"abstain": "no call, the policy abstains", NO_ACTION: "no final action, because no cut met the policy"}
    scope = Scope(e.title, f"row {row}, kept out by fold {k}", MODES[REPLAY] if inside else e.scope().mode, e.scope().standing)
    return Exhibit("customer", f"{style.NAME[e.arm]}, one customer: {ends.get(final, final)}", scope, tables,
                   draw=partial(panels.customer, arm=e.arm), shown=shown, notes=notes, about=about)


def _plain(v: Any) -> Any:
    v = v.item() if isinstance(v, np.generic) else v
    return v if isinstance(v, (bool, int, float, str)) or v is None else str(v)


# =========================================================================== inside the models
def _bundle(e: Evidence, k: int, columns: List[str], cut: float) -> Dict[str, Any]:
    """The stored models of a fold in the form that PR 47's inference reads (``completion.replay.bundle``). Every one is hashed before it is opened."""
    from corrected_cascade import graph as G
    from corrected_stage4 import step4a as S
    from corrected_stage4.inference import FORMAT
    from ..reproduce import one_job
    x = e.x
    upstream = tuple(x.load(f"outer_{k}.{kind}") for kind in G.REQUEST_PRODUCERS[e.arm])
    model = x.load(f"stage4.fold{k}", "classifier")["model"]
    return one_job(
        dict(format=FORMAT, arm=e.arm, context=f"outer_{k}", policy="full_coverage", schema=columns, upstream=upstream,
             B=dict(matching=dict(status="not used")), models=dict(reference=dict(model=model, cut=S.CUT_U if e.arm == "glass" else cut))))


def _inside(e: Evidence, k: int, row: int, stored: pd.Series, cut: float) -> Dict[str, Any]:
    """The row scored again, one thread and one job as in every registered run, with the trace of PR 47."""
    from corrected_cascade.streams import TOLERANCE
    from corrected_stage4 import inference
    from threadpoolctl import threadpool_limits
    raw = e.x.lab.rows().X.loc[[row]]
    b = _bundle(e, k, list(raw), cut)
    with threadpool_limits(1):
        out = inference.infer(b, raw)
        info = inference.trace(b, raw, out)
    same = dict(stage2_decision="stage2_decision", native_call="R.decision", stage1_flag="stage1_flag")
    near = dict(stage1_proba="stage1_proba", stage3_raw="stage3_raw", stage3_calibrated="stage3_calibrated", stage4_score="R.score")
    differs = [c for c, o in same.items() if stored[c] != out[o][0]]
    differs += [c for c, o in near.items() if not abs(float(stored[c]) - float(out[o][0])) <= TOLERANCE]
    need(
        not differs, f"row {row}: scored alone, the stored models give another {listed(differs)} than the stored scores. Nothing is shown, because this trace "
        "would explain another result")
    names = ("Stage 1", "Stage 2", "Stage 3")
    features = pd.DataFrame(
        [dict(stage=names[i], feature=str(c), value=float(v)) for i in range(3) for c, v in zip(info["columns"][i], out[f"features{i + 1}"][0])])
    history = pd.DataFrame([dict(stage=names[i], earlier_rows=int(np.ravel(out[f"history{i + 1}"])[0])) for i in range(3)])
    tables = dict(features=Table(features, (("stage", "Read by"), ("feature", "Feature"), ("value", "Value", "value")), "Features as of the contact day"),
                  history=Table(history, (("stage", "Read by"), ("earlier_rows", "Rows of earlier days", "count")), "What was known before that day"))
    return dict(_glass(out, info, tables), proof=B.proof(b["upstream"][1])) if e.arm == "glass" else _opaque(out, info, tables)


def _opaque(out, info, tables) -> Dict[str, Any]:
    seen = {c: float(v) for c, v in zip(info["meta_columns"], out["meta"][0])}
    tables["stage4_inputs"] = Table(pd.DataFrame([dict(input=INPUTS[c], value=v) for c, v in seen.items()]), (("input", "Input"), ("value", "Value", "value")),
                                    "What Stage 4 reads")
    return dict(
        tables=tables, first=float(out["rf_p1"][0]), second=float(out["rf_p2"][0]), cuts=info["rf_cuts"], rule="", notes=[
            "The forests, the network and the boosted trees are shown by what they read and give. No contribution of a single input is stated, because these "
            "models have no terms of their own that add up to the score."
        ])


def _glass(out, info, tables) -> Dict[str, Any]:
    fired = int(out["rule"][0])
    rule = info["rules"][fired] if fired >= 0 else None
    said = "" if rule is None else " and ".join(f"{c} = {v}" for c, v in B.conditions(rule["segment"]))
    votes, terms = out["formula_terms"][0], out["ebm_terms"][0]
    parts = [dict(part="Stage 4 formula", term=n, value=float(v)) for n, v in zip(VOTERS, votes)]
    ebm = [dict(part="Stage 3 EBM", term="base value", value=float(info["intercept"]))] + sorted(
        (dict(part="Stage 3 EBM", term=str(n), value=float(v)) for n, v in zip(info["terms"], terms)), key=lambda d: (-abs(d["value"]), d["term"]))
    gap = abs(sum(p["value"] for p in parts) - float(out["R.score"][0]))
    need(gap <= 1e-9, "the terms of the formula do not add up to its margin")
    tables["contributions"] = Table(pd.DataFrame(parts), (("term", "Vote"), ("value", "Adds to the margin", "score")),
                                    "What each vote adds. Exact: the sum is the margin")
    tables["ebm_terms"] = Table(pd.DataFrame(ebm), (("term", "Term"), ("value", "Adds to the score", "score")),
                                "Terms of the EBM, on the log-odds scale. Exact")
    return dict(tables=tables, first=None, second=None, cuts=None, rule=said, number=fired + 1, notes=[
        "The terms are exact: they add up to the score of the model. A term says how the model came to its score, and not why the customer decided."])


# =========================================================================== the way of the row
def _path(e: Evidence, k: int, r: pd.Series, cut: pd.Series, inside: Optional[Mapping[str, Any]], final: str) -> Tuple[List[Dict[str, Any]], str]:
    """One line for each step. ``low``, ``high`` and ``cut`` place the value on its scale, and ``leans`` is the side it lies on. ``final`` is the final
    action, or that there is none."""
    route, out = str(r.stage2_decision), []

    def line(step, what, value, rule, outcome, leans, low=0., high=1., at=D.NAN, kind="track"):
        out.append(
            dict(step=step, what=what, value=D.NAN if value is None else float(value), rule=rule, outcome=outcome, leans=leans, low=low, high=high,
                 cut=float(at), kind=kind))
    flag = bool(r.stage1_flag)
    line("Stage 1", "probability", r.stage1_proba, f"positive at {short(float(cut['stage1']))} or more", f"own call: {CALLS[flag]}", CALLS[flag],
         at=cut["stage1"])
    routed = dict(pass1="negative", pass2="positive", uncertain="uncertain")[route]
    if inside is None:
        line("Stage 2", "left out", None, "every row counts as uncertain", "uncertain", "uncertain", kind="text")
    elif inside["cuts"]:
        (one, two), first = inside["cuts"], inside["first"] < inside["cuts"][0]
        line("Stage 2, Pass 1", "forest score", inside["first"], f"takes the row below {short(one)}", "leans negative" if first else "goes on to Pass 2",
             "negative" if first else "none", at=one)
        if not first:
            line("Stage 2, Pass 2", "forest score", inside["second"], f"takes the row above {short(two)}",
                 "leans positive" if route == "pass2" else "uncertain", routed, at=two)
    else:
        line("Stage 2", "first rule that matches", None, f"rule {inside['number']}: {inside['rule']}" if inside["rule"] else "no rule matches",
             "uncertain" if route == "uncertain" else f"{'Pass 1' if route == 'pass1' else 'Pass 2'}, leans {routed}", routed, kind="text")
    flag = bool(r.stage3_flag)
    line("Stage 3", "raw score", r.stage3_raw, f"positive at {short(float(cut['stage3_raw']))} or more", f"own call: {CALLS[flag]}", CALLS[flag],
         at=cut["stage3_raw"])
    line("Stage 3", "probability", r.stage3_calibrated, "read by Stage 4", "", "none")
    call, glass = bool(r.native_call), e.arm == "glass"
    line("Stage 4", "weighted margin" if glass else "score", r.stage4_score,
         "positive above 0" if glass else f"positive at {short(float(cut['stage4']))} or more", f"native call: {CALLS[call]}", CALLS[call],
         low=-1. if glass else 0., at=cut["stage4"])
    policy, said = e.x.config.values("policy"), X._policy(e)
    ordering = policy.get("ordering")
    if final == NO_ACTION:
        line("Policy", "no cut in this fold", None, "no cut met the policy on the fitting rows of this fold", NO_ACTION, "none", kind="text")
    elif policy["family"] == "native":
        line("Policy", "no condition", None, "every row keeps its native call", f"final action: {final}", final, kind="text")
    else:
        said_ = "margin (half the weighted one)" if glass and ordering == "margin" else ordering or "Stage 4 score"
        line("Policy", said_, r[ordering] if ordering else r.stage4_score, _needed(e, k, call), f"final action: {final}", final,
             kind="text")
    return out, said


def _needed(e: Evidence, k: int, call: bool) -> str:
    """What the locked cuts of this fold ask of such a call."""
    found = (e.result["folds"].get(str(k)) or {}).get("cuts") or {}
    side = found.get(CALLS[call], found.get("both"))
    if side is not None:
        return f"a {CALLS[call]} call is kept at {short(float(side))} or more"
    if CALLS[call] in found:                                         # PR 47 locks no cut for a side whose calls are all kept
        return f"every {CALLS[call]} call is kept"
    return ", ".join(f"{n.replace('_', ' ')} {short(v)}" for n, v in found.items() if v is not None and v is not False) or "by the cuts of this fold"
