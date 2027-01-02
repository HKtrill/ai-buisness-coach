"""One customer on the way through the cascade: what is known before the first stage, the way to the decision in words, further examples, and a new customer
who is in no table. ``customer`` (Step 4A) draws the way itself, ``explained`` shows what the inputs of a stage add, and ``rules.fired`` goes through the rules
of GLASS."""
from __future__ import annotations

import re
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Tuple

import pandas as pd

from .. import attribution as A
from .. import exact as X
from .. import rulebook as B
from ..views import listed
from . import style
from .evidence import ACTIONS, INFERENCE, MODES
from .exhibit import Exhibit, Scope, Table, need
from .inputs import FEATURES, bins
from .rules import proofs, said as proved, solved_fold


# =========================================================================== the raw row and what is known of it
def _codes() -> Dict[str, Dict[int, str]]:
    """The words behind the numbers of a raw row, from the statement that encodes the source table."""
    from pathlib import Path
    from data.preprocessing import bank_preprocessing as B
    text = (Path(B.__file__).parent / "sql" / "transform.sql").read_text(encoding="utf-8")
    out = {}
    for body, name in re.findall(r"CASE r\.\"?[\w.]+\"?\s(.*?)END AS \"?([\w.]+)\"?", text, flags=re.S):
        out[name] = {int(code): word for word, code in re.findall(r"WHEN '([^']+)'\s+THEN (-?\d+)", body)}
    out.pop("y", None)
    return out


LABELS = MappingProxyType({
    "age": "Age", "job": "Kind of work, a code", "marital": "Marital status", "education": "Education", "default": "Credit in default",
    "housing": "Housing loan", "loan": "Personal loan", "contact": "Reached on", "month": "Month", "day_of_week": "Weekday",
    "campaign": "Contacts in this campaign", "previous": "Contacts in earlier campaigns", "emp.var.rate": "Change of employment, quarterly",
    "cons.price.idx": "Consumer price index", "cons.conf.idx": "Consumer confidence index", "euribor3m": "Interest rate, three months",
    "nr.employed": "People employed, in thousands", "contact_day": "Contact day, counted from "
    "the first"
})
ABOUT = MappingProxyType(dict(customer=("age", "job", "marital", "education", "default", "housing", "loan"), contact=("contact", "month", "day_of_week",
                                                                                                                     "contact_day", "campaign", "previous"),
                              economy=("emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed")))


def words(row: pd.Series) -> pd.DataFrame:
    """A raw row for a reader: what each column is about, its name, and its value in words where the source had one."""
    known, out = _codes(), []
    for about, names in ABOUT.items():
        for n in names:
            v = row[n]
            text = known[n].get(int(v), str(v)) if n in known else f"{float(v):g}"
            out.append(dict(about=about, column=n, what=LABELS[n], value=text))
    need({o["column"] for o in out} == set(row.index), "the raw row has other columns than the registered ones")
    return pd.DataFrame(out)


def encoded(asked: Mapping[str, Any]) -> Dict[str, Any]:
    """The same the other way round: a customer in words becomes a raw row with the codes that the models know. A word they do not know is refused."""
    known, out = _codes(), {}
    for n, v in asked.items():
        need(n in LABELS, f"{n!r} is no raw column. They are {listed(LABELS)}")
        if n in known and isinstance(v, str):
            back = {w: c for c, w in known[n].items()}
            need(v in back, f"{n} = {v!r}: use {listed(back)}")
            v = back[v]
        out[n] = v
    lost = [n for n in LABELS if n not in out]
    need(not lost, f"{listed(lost)}: a raw row needs every column")
    return {n: out[n] for n in LABELS}


def customer_inputs(run, row: int) -> Exhibit:
    """What is known about one customer before the first stage: the raw row in words, the history of its contact day, and what each stage reads of it."""
    k = run.fold_of(row)
    raw, lines = run.rows(k).loc[row], []
    names = {1: "Stage 1", 2: "Stage 2", 3: "Stage 3"}
    for i, name in names.items():
        lines.append(dict(stage=name, day=int(raw.contact_day), earlier=int(run.known(i, k)[run.rows(k).index.get_loc(row)]), refused="no"))
    parts: List[Tuple[str, str, float, str]] = []
    for i in (1, 3):
        parts += [(names[i], c, float(v), FEATURES[c][0]) for c, v in run.frame(i, k).loc[row].items()]
    on = pd.DataFrame(dict(bin=[c for c, v in run.frame(2, k).loc[row].items() if v]))
    known = bins()
    on["feature"] = [known[b].feature for b in on.bin]
    on["says"] = [FEATURES[f][0] for f in on.feature]
    features = pd.DataFrame(parts, columns=["stage", "feature", "value", "says"])
    said = words(raw)
    said["about"] = said.about.where(~said.about.duplicated(), "")
    return Exhibit(
        "customer_inputs", f"Customer {row}: what is known before the first stage", run.scope("the raw row and its features as of the contact day",
                                                                                              fold=k),
        dict(
            raw=Table(said, (("about", "About the"), ("what", ""), ("value", "Value")), "The raw row in words"), history=Table(
                pd.DataFrame(lines), (("stage", "Read by"), ("day", "Contact day", "count"), ("earlier", "Rows of earlier days", "count")),
                "What was known on that day"),
            features=Table(features, (("stage", "Read by"), ("feature", "Feature"), ("value", "Value", "value"), ("says", "What it says")),
                           "Features of Stages 1 and 3"), bins=Table(
                               on, (("bin", "Bin that is on"), ("feature", "Of the feature"), ("says", "Which says")), "Bins of Stage 2")),
        shown=["raw", "history"], notes=["only(\"features\", \"bins\") shows what the stages read of it."])


# =========================================================================== the way in words
def in_words(run, row: int, policy=None) -> Exhibit:
    """The way of one customer in plain sentences, each made from the values of this run. It gives no outcome. ``policy``: the configuration whose policy
    decides."""
    k = run.fold_of(row)
    s4, cut = run.output(4, k).loc[row], run.cuts(k)
    out: List[Tuple[str, str]] = [(
        "Before Stage 1",
        f"The contact was on day {int(run.rows(k).loc[row, 'contact_day'])}. The features may use {int(run.known(2, k)[run.rows(k).index.get_loc(row)]):,} "
        "rows of earlier days, and nothing of this day or later.")]
    out += (_sums_said if run.arm == "glass" else _trees_said)(run, k, row, cut)
    out.append(("Policy", _policy_said(run, k, policy or run.config, s4, run.evidence(policy).frame.set_index("row").loc[row])))
    return Exhibit("in_words", f"Customer {row}: the way to the decision, in words", run.scope(fold=k),
                   dict(steps=Table(pd.DataFrame(out, columns=["step", "says"]), (("step", ""), ("says", "")))),
                   notes=["It says how the models came to their decision. It does not say why the customer would decide in one way or the other.", *(
                       solved_fold(run, k) if run.arm == "glass" else [])])


def _call(value: Any) -> str:
    return ACTIONS[int(value)]


def _side(value: float, cut: float) -> str:
    return "at or above" if value >= cut else "below"


def _trees_said(run, k: int, row: int, cut: Mapping[str, float]) -> List[Tuple[str, str]]:
    """The four stages of OPAQUE for one row."""
    s1, s2, s3, s4 = (run.output(n, k).loc[row] for n in (1, 2, 3, 4))
    call, side, out = _call, _side, []
    out.append(
        ("Stage 1",
         f"The network gives a probability of {s1.stage1_proba:.3f}, {side(s1.stage1_proba, cut['stage1'])} its cut of {cut['stage1']:.3g}. Its own call "
         f"would be {call(s1.stage1_flag)}. Only the probability goes on."))
    route = str(s2.stage2_decision)
    first = f"The first forest scores {s2.rf_p1:.3f}"
    second = f"{first}, not below {cut['pass1']:.3g}, so the row goes on to Pass 2. The second forest scores {s2.rf_p2:.3f}"
    out.append(("Stage 2", {
        "pass1": f"{first}, below {cut['pass1']:.3g}. Pass 1 takes the row: it leans negative. The second forest is not asked.",
        "pass2": f"{second}, above {cut['pass2']:.3g}. Pass 2 takes the row: it leans positive.",
        "uncertain": f"{second}, not above {cut['pass2']:.3g}. No pass takes the row, so it is uncertain."
    }[route] + " Whatever the route, Stages 3 and 4 score the row."))
    three, four = run.explain(3, k, [row]), run.explain(4, k, [row])
    out.append((
        "Stage 3",
        f"XGBoost comes to a raw margin of {three.margin[0]:+.3f}, a ranking score of {s3.stage3_raw:.3f}, {side(s3.stage3_raw, cut['stage3'])} its cut of "
        f"{cut['stage3']:.3g}: its own call would be {call(s3.stage3_flag)}. {_pushes(three)} The probability made of the score is {s3.stage3_calibrated:.3f}."
    ))
    groups = A.by_stage(four).iloc[0]
    said = ", ".join(f"{g} {groups[g]:+.3f}" for g in groups.index)
    out.append(
        ("Stage 4", f"The arbiter weighs both probabilities and the route. Its margin is {four.margin[0]:+.3f} ({said}), its score {s4['R.score']:.3f}, "
         f"{side(s4['R.score'], cut['stage4'])} the cut of {cut['stage4']:.3g}. The native call is {call(s4['R.decision'])}."))
    return out


def _sums_said(run, k: int, row: int, cut: Mapping[str, float]) -> List[Tuple[str, str]]:
    """The four stages of GLASS for one row. Its numbers are sums, so every part can be named."""
    s1, s2, s3, s4 = (run.output(n, k).loc[row] for n in (1, 2, 3, 4))
    one, three, b, terms = run.explain(1, k, [row]), run.explain(3, k, [row]), run.ballots(k, [row]).iloc[0], run.terms(4, k, [row]).iloc[0]
    out: List[Tuple[str, str]] = []
    out.append((
        "Stage 1",
        f"The regression adds up to {one.total[0]:+.3f} in log-odds. {_pushes(one)} Its map makes a probability of {s1.stage1_proba:.3f} of that, "
        f"{_side(s1.stage1_proba, cut['stage1'])} its cut of {cut['stage1']:.3g}. Its own call would be {_call(s1.stage1_flag)}. Only the probability goes on."
    ))
    if int(s2["rule"]) >= 0:
        r = run.rules(k)[int(s2["rule"])]
        share = 1 - r.right if r.step == "pass1" else r.right
        lean = (f"Rule {r.number} matches first: {r.says}. {B.NAMES[r.step]} takes the row: it leans {r.leans}. Where the rule was chosen, {share:.1%} of its "
                f"rows subscribed, against {s2.router_base_rate:.1%} of all.")
    else:
        lean = "No rule matches, so the row is uncertain and the router has no vote."
    out.append(("Stage 2", lean + " Whatever the route, Stages 3 and 4 score the row."))
    out.append((
        "Stage 3", f"The EBM adds up to {three.total[0]:+.3f} in log-odds. {_pushes(three)} That is a raw score of {s3.stage3_raw:.3f}, "
        f"{_side(s3.stage3_raw, cut['stage3'])} its cut of {cut['stage3']:.3g}: its own call would be {_call(s3.stage3_flag)}. The probability made of the "
        f"score is {s3.stage3_calibrated:.3f}."))
    says = {1: "votes yes", 0: "votes no", -1: "has no vote"}
    voters = [
        f"{name} {says[int(b[v, 'vote'])]}" + (f" ({terms[v]:+.3f})" if int(b[v, "vote"]) >= 0 else "")
        for v, name in zip(X.VOTERS, ("Stage 1", "Stage 3", "the router"))
    ]
    margin = float(s4["R.score"])
    out.append(("Stage 4", f"{voters[0]}, {voters[1]}, and {voters[2]}. The parts add up to a margin of {margin:+.3f}, "
                f"{'above' if margin > 0 else 'exactly' if margin == 0 else 'below'} 0. The native call is {_call(s4['R.decision'])}."))
    return out


def _policy_said(run, k: int, config, s4: pd.Series, frame: pd.Series) -> str:
    """What the decision policy does with the native call of one row."""
    from .. import procedures as P
    kept = "positive" if s4["R.decision"] else "negative"
    limit = run.limits(config, k)[kept]
    if config.values("policy")["family"] == "native":
        return f"Every native call is kept. The final action is {_call(frame.action)}."
    if frame.action != frame.action:
        return "No cut met the policy on the fitting rows of this fold. So there is no final action, and that is no abstention."
    rule = f"This policy keeps a {kept} call from {limit:.3f} on. " if limit == limit else (
        f"The rule of this policy: {P.policy_words(config.values('policy'))}. ")
    far = f"The score is {s4['R.confidence']:.3f} away from the cut of Stage 4" if run.arm == "opaque" else (
        f"Half the margin, {s4['R.confidence']:.3f}, says how sure the call is")
    return f"{far}. {rule}" + ("So the call is withheld, and the final action is to abstain." if frame.action == -1 else
                               f"So the final action is {_call(frame.action)}.")


def _pushes(found: Any) -> str:
    """The inputs that raise and lower a sum most: of ``attribution.Explained`` or ``exact.Exact``."""
    names = found.terms if isinstance(found, X.Exact) else found.inputs
    order = sorted(zip(names, found.values[0]), key=lambda p: (-abs(p[1]), p[0]))
    up, down = ([f"{n} ({v:+.3f})" for n, v in order if (v > 0) == sign and v][:2] for sign in (True, False))
    return " ".join([f"Raised most by {listed(up)}."] * bool(up) + [f"Lowered most by {listed(down)}."] * bool(down))


def outcome(run, row: int, config=None) -> Exhibit:
    """What the customer did in the end, beside the call and the final action. It is kept apart from the explanation, because no model knew it. It is shown
    only where the labels of the outer rows may be used (``Replay.evidence``)."""
    k, e = run.fold_of(row), run.evidence(config)
    frame, y = e.need_labels("What a customer did")
    at = int((frame.row == row).to_numpy().argmax())
    did, call, final = bool(y[at]), int(frame.native_call[at]), e.actions[at]
    judged = lambda v: "right" if bool(v) == did else "wrong"
    lines = [("What the customer did", "subscribed" if did else "did not subscribe"), ("Native call", f"{ACTIONS[call]}: {judged(call)}"),
             ("Final action", "abstain: no call was given" if final == -1 else "none" if final != final else f"{ACTIONS[int(final)]}: {judged(final)}")]
    return Exhibit("outcome", f"Customer {row}: what happened", Scope(e.title, f"row {row}, kept out by fold {k}", e.scope().mode, e.scope().standing), dict(
        outcome=Table(pd.DataFrame(lines, columns=["what", "value"]), (("what", ""), ("value", "")))), notes=[
            "One customer is an example and no evidence. Section 9 counts all of them."], about=e.about())


# =========================================================================== further examples
#: What the examples of GLASS show beside the three routes and a call that is withheld: whom the native call goes against.
OVERRULED = MappingProxyType({
    "Pass 1 has the row, and the call is positive": MappingProxyType(dict(route="pass1", call="positive")),
    "Pass 2 has the row, and the call is negative": MappingProxyType(dict(route="pass2", call="negative")),
    "The call is not the one of Stage 3": MappingProxyType(dict(overruled=3))})


def examples(run, config) -> Exhibit:
    """One customer for each thing that can happen on the way. Each is the first in the fixed order of ``Replay.customers`` that meets the condition, so
    nobody has picked them, and what they did in the end plays no part."""
    asked = [("Pass 1 takes the row", dict(route="pass1")), ("Pass 2 takes the row", dict(route="pass2")), ("No pass takes the row", dict(route="uncertain")),
             *(OVERRULED.items() if run.arm == "glass" else ()), ("The policy withholds the call", dict(action="abstain", config=config))]
    frame, lines = run.evidence(config).frame.set_index("row"), []
    for what, condition in asked:
        found = run.customers(**condition)
        line = dict(what=what, rows=len(found))
        if len(found):
            r = frame.loc[found[0]]
            line.update(row=int(found[0]), fold=int(r.fold), stage1=float(r.stage1_proba), route=style.ROUTE_NAMES[r.stage2_decision], stage3=float(
                r.stage3_calibrated), stage4=float(r.stage4_score), native=ACTIONS[int(r.native_call)], final=ACTIONS[int(r.action)])
        lines.append(line)
    head = (("what", "Example of"), ("rows", "Such rows", "count"), ("row", "Row", "number"), ("fold", "Fold", "number"), ("stage1", "Stage 1", "value"),
            ("route", "Route"), ("stage3", "Stage 3", "value"), ("stage4", "Margin" if run.arm == "glass" else "Stage 4 score",
                                                                 "value"), ("native", "Native call"), ("final", "Final action"))
    return Exhibit(
        "examples", f"{style.NAME[run.arm]}: one customer for each way", run.scope(),
        dict(examples=Table(pd.DataFrame(lines, columns=[c[0] for c in head]), head)), notes=[
            "Each is the first row that meets the condition, in an order that depends on nothing but the ids. Put its id into the cell that chooses "
            "a customer to see its way.", *[proved(proofs(run))] * (run.arm == "glass")
        ])


# =========================================================================== somebody new
def new_row(lab, asked: Mapping[str, Any]) -> pd.DataFrame:
    """A customer who is in no table, as a raw row. The words of the source are allowed (``encoded``). The id is the first one after the source table, and the
    contact day the one after the last known day, so that all training rows are its history."""
    from .. import manifest as M
    known = lab.rows().X
    need("contact_day" not in asked, "the contact day is not asked for: it is the one after the last known day")
    raw = encoded({**asked, "contact_day": int(known.contact_day.max()) + 1})
    free = int(M.current()["populations"]["training"]["source_rows"])
    return pd.DataFrame([raw], index=[max(free, int(known.index.max()) + 1)], columns=list(known)).astype(known.dtypes.to_dict())


def inference(frozen, rows: pd.DataFrame, found: Mapping[str, Any]) -> Exhibit:
    """What the frozen cascade says about new rows. ``frozen`` is ``reference.load("corrected_opaque", "inference")``, or the same with ``corrected_glass``,
    and
    ``found`` is what ``replay.infer(frozen, rows)`` gave."""
    need(len(rows) == len(found["rows"]) and (rows.index == found["rows"]).all(), "these answers are for other rows")
    arm, bundle = frozen.value.bundle["arm"], frozen.value.bundle
    steps = (("Stage 1", "probability", lambda i: f"{found['stage1_proba'][i]:.4f}"), ("Stage 2", "route",
                                                                                       lambda i: style.ROUTE_NAMES[str(found["stage2_decision"][i])]),
             ("Stage 3", "ranking score", lambda i: f"{found['stage3_raw'][i]:.4f}"), ("Stage 3", "probability",
                                                                                       lambda i: f"{found['stage3_calibrated'][i]:.4f}"),
             ("Stage 4", "weighted margin" if arm == "glass" else "score",
              lambda i: f"{found['R.score'][i]:.4f}"), ("Stage 4", "native call", lambda i: ACTIONS[int(found["R.decision"][i])]))
    lines = pd.DataFrame([dict(row=int(r), step=step, what=what, value=value(i)) for i, r in enumerate(rows.index) for step, what, value in steps])
    said = pd.concat([words(r).assign(row=int(i)) for i, r in rows.iterrows()])
    exact = pd.DataFrame([
        dict(row=int(r), **{c: float(found[c][i])
                            for c in ("stage1_proba", "stage3_raw", "stage3_calibrated", "R.score")}) for i, r in enumerate(rows.index)
    ])
    first, router, producer = bundle["upstream"]
    fitted = int(first.corrected_fit_record()["fitting_rows"] if arm == "opaque" else producer.identity["fitting_rows"])
    return Exhibit(
        "inference", f"{style.NAME[arm]}: a new customer",
        Scope(f"{style.NAME[arm]}, frozen on all training rows", "invented, in no table", MODES[INFERENCE],
              "a demonstration. It is no result and says nothing about anybody", len(rows)),
        dict(answer=Table(lines, (("row", "Row", "number"), ("step", "Step"), ("what", "What it gives"), ("value", "Value")), "The answer"),
             customer=Table(said, (("row", "Row", "number"), ("what", ""), ("value", "Value")), "The customer"), exact=Table(exact)), shown=["answer"],
        notes=[
            f"These four models learned on all {fitted:,} training rows that have enough history. Nobody has measured how well they do on new customers.",
            "The native call is the whole answer. A selective policy needs a cut that was chosen for these models, and none was registered. The cuts of the "
            "five folds belong to other models.", *[f"The router of this cascade. {B.proof(router).text}."] * (arm == "glass")
        ])
