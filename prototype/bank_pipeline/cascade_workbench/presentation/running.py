"""The exhibits about a run of the stages (``replay.Replay``): what it stands on, what each step has made and how that compares with what is stored, which
final actions a policy gives, and what it all took."""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Dict, Mapping, Sequence

import numpy as np
import pandas as pd

from .. import rulebook as B
from ..views import counted, listed
from . import measures as D
from .evidence import MODES, REPLAY, STANDINGS
from .exhibit import Exhibit, Scope, Table, need
from .rules import brief, solved
from .style import NAME

CASCADES = MappingProxyType(dict(opaque="OPAQUE, the black-box cascade: the corrected four stages of PR 47",
                                 glass="GLASS, the interpretable cascade: the corrected four stages of PR 47"))
#: How a comparison ended, in words. The names are those of ``contracts``.
ENDED = MappingProxyType({"exact": "the same bits", "tolerance-qualified": "within the registered tolerance", "failed": "does not repeat it",
                          "missing": "not made"})


class Computed(Exhibit):
    """An exhibit with the arrays that a step has made, by fold and name. Two runs are compared by them too (``outputs``), and nothing shows them."""

    def __init__(self, *args, arrays: Mapping[str, np.ndarray], **kwargs):
        super().__init__(*args, **kwargs)
        self.arrays = dict(arrays)

    def only(self, *what: str) -> "Computed":
        fewer = super().only(*what)
        return Computed(fewer.name, fewer.title, fewer.scope, fewer.tables, draw=fewer._draw, shown=fewer.shown, notes=fewer.notes, about=fewer.about,
                        arrays=self.arrays)


def _arrays(run, name: str) -> Dict[str, np.ndarray]:
    return {f"fold{k}.{c}": v for k, arrays in run.part(name).arrays.items() for c, v in arrays.items()}


# =========================================================================== what a run stands on
def status(run) -> Exhibit:
    """What this run is: its configuration, its rows, its models, the state of the reproduction gate, and what its numbers may be used for."""
    from .. import environment as V
    from .. import gate, reference
    x, arm = run.x, run.config.arm
    found, receipt = reference.verify(f"corrected_{arm}", x.lab.stores), gate.receipt(arm, stores=x.lab.stores)
    lost, differ = [a["name"] for a in found if a["status"] != "verified"], V.differences(V.reference(), V.current())
    identity, worth = x.lab.rows().identity, run.standing()[0]
    said, passed = STANDINGS.get(worth, worth), gate.permits(receipt["state"], gate.EVIDENCE)
    lines = [
        ("Project", "ChurnBot. Which bank customers subscribe to a term deposit after a call"),
        ("Cascade", CASCADES[arm]),
        ("Configuration", f"{run.config.title}, {run.config.identity[:16]}"),
        ("Training rows", f"{identity['rows']:,}, {identity['rows_sha256'][:16]}"),
        ("This run", run.where()),
        ("Numbers", MODES[REPLAY]),
        ("Fits", "none. Training starts only in Section 11, and only with a code that you enter there"),
        ("Stored models", f"{len(found) - len(lost)} of {len(found)} files are here with their registered bytes" +
         f". Missing or changed: {listed(lost[:3])}" * bool(lost)),
        ("Reproduction gate", receipt["state"] + (f", result {receipt['result'][:16]}" if receipt["result"] else "") +
         f". python -m cascade_workbench gate status {arm} says why" * (not passed)),
        ("Python and packages", "not as recorded: " + listed([f"{d['item']} {d['here'] or 'missing'}" for d in differ[:4]]) if differ else "as recorded"),
        ("Standing", said)]
    if arm == "glass" and run.accepted:
        lines.insert(-2, ("Rules of Stage 2", _searched(run.folds)))
    whole = [("Configuration", run.config.identity), ("Training rows", identity["rows_sha256"]), ("Labels", identity["labels_sha256"]),
             ("Inputs", identity["inputs_sha256"]), ("Gate result", receipt["result"] or ""), ("Gate binding", receipt["binding"] or "")]
    pairs = lambda rows, head="": Table(pd.DataFrame(rows, columns=["what", "value"]), (("what", ""), ("value", head)))
    return Exhibit("status", f"{NAME[arm]} cascade: what this notebook runs",
                   Scope(run.config.title, run.where(), "read from records and files. No stage has run yet", said),
                   dict(status=pairs(lines), identities=pairs(whole, "SHA-256")), shown=["status"],
                   notes=["Development evidence on rows that earlier work has already used. It says nothing about new customers."])


def _searched(folds: Sequence[int]) -> str:
    """How many of the routers rest on rules that a solver has proved to be the best choice, and the largest gap that it left, from PR 47's seal."""
    found = [B.sealed_proof(f"outer_{k}") for k in folds]
    proved, gaps = sum(p.optimal for p in found), [p.gap for p in found if not p.optimal and p.gap == p.gap]
    if proved == len(folds):
        return "proved optimal in every fold"
    return (f"proved optimal in {proved} of {len(folds)} folds" if proved else f"proved optimal in none of the {len(folds)} folds" if len(folds) > 1 else
            "not proved optimal") + ". Their searches ended at a time limit, " + (
                f"with a solver gap of up to {max(gaps):.1%} in one of their two phases" if gaps else "and no gap is recorded") + " (Section 6)"


# =========================================================================== the steps
def _parts_of(run, k: int) -> Dict[str, str]:
    """What the four models of a fold are made of, in a few words each."""
    first, router, producer, last = run.models(k)
    if run.arm == "opaque":
        sizes = [first.model.net_.coefs_[0].shape[0], *(b.shape[0] for b in first.model.net_.intercepts_)]
        return dict(stage1="-".join(map(str, sizes)), stage2=" + ".join(f"{f.n_estimators:,}" for f in run.forests(k)), stage3=_trees(
            producer.serving.model), stage4=_trees(last))
    pairs, rules, weights = sum(len(t) > 1 for t in producer.serving.model.term_features_), run.rules(k), last["weights"]
    chosen = B.proof(router)
    return dict(stage1=str(int(np.size(first.model.coef_))), stage2=" + ".join(str(sum(r.step == p for r in rules)) for p in B.PASSES),
                solver=brief(chosen),
                stage3=f"{len(producer.serving.model.term_features_) - pairs} + {pairs}", stage4=" / ".join(
                    f"{weights[n]:.2f}" for n in ("lr", "ebm", "glass")))


#: The heads of these columns for each cascade.
PARTS = MappingProxyType(
    dict(
        opaque=(("stage1", "Stage 1: units"), ("stage2", "Stage 2: trees"), ("stage3", "Stage 3: trees"), ("stage4", "Stage 4: trees")),
        glass=(("stage1", "Stage 1: coefficients"), ("stage2", "Stage 2: rules of Pass 1 + 2"), ("solver", "Their choice"),
               ("stage3", "Stage 3: features + pairs"), ("stage4", "Stage 4: weights of LR / EBM / router"))))


def opened(run) -> Computed:
    """The models and rows of every fold after they were opened, with the receipts of the models."""
    lines, receipts = [], []
    for k in run.folds:
        lines.append(dict(fold=k, rows=len(run.rows(k)), refused=len(run.refused(k)), learned=run.fitting_rows(k), **_parts_of(run, k)))
        receipts += [dict(fold=k, model=n, receipt=r) for n, r in run.receipts(k).items()]
    names = (("fold", "Fold", "count"), ("rows", "Rows to score", "count"), ("refused", "Refused", "count"), ("learned", "Models learned on", "count"),
             *PARTS[run.arm])
    return Computed(
        "opened", f"{NAME[run.arm]}: the stored models of each fold, and the rows they may score",
        run.scope("read from the stored models, and nothing was scored yet"),
        dict(folds=Table(pd.DataFrame(lines), names), receipts=Table(
            pd.DataFrame(receipts), (("fold", "Fold", "count"), ("model", "Model"), ("receipt", "Receipt, SHA-256")), "Receipts"), work=_work(
                run, "models")), shown=["folds"], arrays=_arrays(run, "models"), notes=[
                    "Every fold has models of its own, which learned on rows of the other four blocks. No model here has learned on a row that it scores.",
                    "only(\"receipts\") names the receipt of every model. Each file was hashed against it before it was opened."
                ])


def _trees(model: Any) -> str:
    """How many trees a boosted model adds up, and how deep they may be."""
    from ..attribution import _described
    return f"{_described(model)[2]:,}, depth {model.max_depth}"


def computed(run, name: str) -> Computed:
    """What a step has made in every fold, and how it compares with what is stored."""
    from ..replay_checks import NOTHING
    from ..replay_steps import BESIDE
    step, part = run.steps[name], run.part(name)
    lines, fields, stored = [], {}, True
    for k, b in part.blocks.items():
        stored = b["status"] != NOTHING
        size = [f["largest"] for f in b["fields"] if f["largest"] is not None]
        lines.append(dict(fold=k, rows=b["rows"], fields=len(b["fields"]), values=sum(f["values"] for f in b["fields"]), differing=sum(
            f["differing"] for f in b["fields"]) if stored else None, largest=max(size) if size else None, result=ENDED.get(b["status"], b["status"])))
        for f in b["fields"]:
            fields.setdefault(f["field"], []).append(f)
    each = [dict(field=n, rule="equal" if v[0]["rule"] == "exact" else f"within {v[0]['tolerance']:g}", values=sum(f["values"] for f in v), differing=sum(
        f["differing"] for f in v), largest=max((f["largest"] or 0. for f in v), default=0.), result=_worst(v)) for n, v in fields.items()]
    beside = [c for c in part.arrays[run.folds[0]] if c not in fields]
    count, value = lambda key, head: (key, head, "count"), lambda key, head: (key, head, "value")
    tables = dict(
        folds=Table(pd.DataFrame(lines), (count("fold", "Fold"), count("rows", "Rows"), count("fields", "Fields"), count("values", "Values compared"),
                                          count("differing", "Not bit-equal"), value("largest", "Largest difference"), ("result", "Result")),
                    "Against the stored result"),
        fields=Table(pd.DataFrame(each, columns=["field", "rule", "values", "differing", "largest", "result"]),
                     (("field", "Field"), ("rule", "Registered rule"), count("values", "Values"), count("differing", "Not bit-equal"),
                      value("largest", "Largest difference"), ("result", "Result")), "Every field, all folds together"), work=_work(run, name))
    if set(part.arrays[run.folds[0]]) <= set(BESIDE[run.arm]):       # the votes of GLASS: PR 47 stored what they lead to, and not the votes
        return _voted(run, name)
    said = "Every value was made in this run, from the raw rows and the stored models." + (
        "" if stored else " For an experiment of your own nothing is stored for this step, so there is nothing to compare it with.")
    return Computed(
        f"computed_{name}", f"{NAME[run.arm]}: {step.what} computed, no fit", run.scope(), tables, shown=["folds"], arrays=_arrays(run, name), notes=[
            said + " only(\"fields\") lists the fields with their rules.",
            *[f"Not stored by PR 47, and so not compared: {listed(beside)}."] * bool(beside and stored and run.accepted),
            *(solved(run) if run.arm == "glass" and name == "stage2" else [])
        ])


def _voted(run, name: str) -> Computed:
    """The votes of GLASS's formula, counted. They are a step on the way that nobody stored, so there is no comparison to show here."""
    lines = []
    for k, a in run.part(name).arrays.items():
        yes = (a["vote"] == 1).sum(axis=0)
        lines.append(dict(fold=k, rows=len(a["vote"]), lr=int(yes[0]), ebm=int(yes[1]), router=int(yes[2]), routed=int((a["vote"][:, 2] >= 0).sum()),
                          without=int((a["vote"][:, 2] < 0).sum())))
    count = lambda key, head: (key, head, "count")
    return Computed(
        f"computed_{name}", f"{NAME[run.arm]}: {run.steps[name].what} computed, no fit", run.scope(),
        dict(
            folds=Table(pd.DataFrame(lines),
                        (count("fold", "Fold"), count("rows", "Rows"), count("lr", "Stage 1 votes yes"), count("ebm", "Stage 3 votes yes"),
                         count("router", "Router votes yes"), count("routed", "Router has a vote"), count("without", "Router has none")), "The votes"),
            work=_work(run, name)), shown=["folds"], arrays=_arrays(run, name),
        notes=[
            "Every vote was made in this run, from the outputs of Stages 1 to 3 and the cuts and weights of the formula. PR 47 did not store the single "
            "votes. So the next step compares: the sealed formula has to give each vote the part that is shown here for it.", *solved(run)
        ])


def _worst(fields: Sequence[Mapping[str, Any]]) -> str:
    from ..contracts import verdict
    return ENDED[verdict(fields)]


def _work(run, name: str) -> Table:
    part = run.part(name)
    return Table(pd.DataFrame([dict(fits=part.fits, seconds=part.seconds)]), (("fits", "Models fitted", "count"), ("seconds", "Time here", "time")), "Work",
                 variable=("seconds", ))


# =========================================================================== the final actions
#: The registered confidence of GLASS lies on a scale from 0 to 1, on which its boundary is at one half.
HALF = ", on PR 47's scale from 0 to 1. That is half the weighted margin"


def decided(run, config) -> Computed:
    """The final action of every row under a decision policy, counted in each fold, with the cuts of that fold."""
    from .. import procedures as P
    actions, _ = run.decided(config)
    policy, lines = config.values("policy"), []
    for k in run.folds:
        call, action, limits = run.output(4, k)["R.decision"].to_numpy(), actions[k], run.limits(config, k)
        need(np.array_equal(action[action >= 0], call[action >= 0]), "a policy may withhold a call, and never change it")
        n = lambda of, value: int((of == value).sum())
        lines.append(dict(fold=k, rows=len(action), positive_cut=limits["positive"], negative_cut=limits["negative"], positive=n(action, 1), native_positive=n(
            call, 1), negative=n(action, 0), native_negative=n(call, 0), abstained=n(action, -1), without=int(np.isnan(action).sum()), coverage=D.ratio(
                int((action >= 0).sum()), len(action))))
    lines, count = pd.DataFrame(lines), lambda key, head: (key, head, "count")
    margins = [("positive_cut", "Positive kept from margin", "value"), ("negative_cut", "Negative kept from margin", "value")]
    head = [count("fold", "Fold"), count("rows", "Rows"), *margins * bool(lines[["positive_cut", "negative_cut"]].notna().any(axis=None)),
            count("native_positive", "Native positive"), count("positive", "kept"), count("native_negative", "Native negative"), count("negative", "kept"),
            count("abstained", "Abstain"), *[count("without", "No final action")] * bool(lines.without.any()), ("coverage", "Coverage", "share")]
    words, whose = P.policy_words(policy), "PR 47" if run.accepted else "This experiment"
    notes = ["Every native call is kept, so there is an action for every row."] if policy["family"] == "native" else [
        f"The margin is the distance of the score from the cut of Stage 4{HALF * (run.arm == 'glass')}. {whose} chose these cuts on the fitting rows of each "
        "fold. They are not averaged, and are used for no other rows.", "A policy withholds calls. It never turns a call into the other one."
    ]
    notes += ["No final action: no cut met the policy on the fitting rows of that fold. That is no abstention."] * bool(lines.without.any())
    return Computed("decided", f"{NAME[run.arm]}: the final actions. {words[0].upper()}{words[1:]}", run.scope(), dict(folds=Table(lines, head)), arrays={
        f"fold{k}.action": a for k, a in actions.items()}, notes=notes)


# =========================================================================== the whole path at once
def compared(run) -> Exhibit:
    """The outcome of ``Replay.verify``: the single stages against PR 47's own path in one call, the registered comparisons on the values of this run, and the
    recorded ranking measures."""
    from ..replay import OutOfOrder
    from ..replay_checks import HOLDS, MEASURES, ONE_CALL
    lines, fields, checked = [], [], run.checked
    if not checked:
        raise OutOfOrder("No verification counts for the values of this run as they are now. Run verify() (Section 8)")
    for unit, blocks in checked.items():
        for b in blocks:
            size, result = [f["largest"] for f in b["fields"] if f["largest"] is not None], ENDED[b["status"]]
            lines.append(dict(unit=unit, comparison=b["block"], fields=len(b["fields"]), values=sum(f["values"] for f in b["fields"]), differing=sum(
                f["differing"] or 0 for f in b["fields"]), largest=max(size) if size else None, result=result if b["decides"] else f"reported only: {result}"))
            fields += [dict(unit=unit, comparison=b["block"], field=f["field"], rule="equal" if f["rule"] == "exact" else f"{f['rule']} {f['tolerance']:g}",
                            values=f["values"], differing=f["differing"], largest=f["largest"], result=ENDED[f["status"]]) for f in b["fields"]]
    asked = dict(one=list(checked[ONE_CALL]), gate=[b for u, v in checked.items() if u not in (ONE_CALL, MEASURES) for b in v if b["decides"]], measures=list(
        checked.get(MEASURES, ())))
    held = lambda blocks: f"{sum(b['status'] in HOLDS for b in blocks)} of {len(blocks)}"
    summary = [("Folds in which the single stages and PR 47's path in one call give the same bits", held(asked["one"]))]
    if run.accepted:
        inside = [f for b in asked["gate"] for f in b["fields"]]
        summary += [("Registered comparisons that hold on the values of this run", held(asked["gate"])),
                    ("Values in them", f"{sum(f['values'] for f in inside):,}"),
                    ("Largest difference in them", f"{max((f['largest'] or 0. for f in inside), default=0.):.3g}"),
                    ("Scores whose recorded ranking measures come out again", held(asked["measures"]))]
    count = lambda key, name: (key, name, "count")
    tail = [count("values", "Values"), count("differing", "Not bit-equal"), ("largest", "Largest difference", "value"), ("result", "Result")]
    notes = [
        "The first line compares two ways of computing the same thing here, so nothing may differ. The others compare this run with what PR 47 stored, under "
        "the rules that the reproduction gate registered.", "The gate is a run of its own. This neither replaces it nor changes its result.",
        "only(\"comparisons\") lists every comparison, and only(\"fields\") every field."
    ] if run.accepted else [
        "This is an experiment of your own, so there is no accepted result to compare it with. Its own stored values were compared at each stage."
    ]
    pair = pd.DataFrame(summary, columns=["what", "value"])
    name = NAME[run.arm]
    return Exhibit("compared", f"{name}: does this run repeat the accepted cascade?" if run.accepted else f"{name}: do the single stages agree with one call?",
                   run.scope(), dict(summary=Table(pair, (("what", ""), ("value", ""))), comparisons=Table(pd.DataFrame(lines), (
                       ("unit", ""), ("comparison", "Comparison"), count("fields", "Fields"), *tail), "Every comparison"), fields=Table(
                           pd.DataFrame(fields), (("unit", ""), ("comparison", "Comparison"), ("field", "Field"), ("rule", "Rule"), *tail), "Every field")),
                   shown=["summary"], notes=notes)


# =========================================================================== what it took
def spent(run) -> Exhibit:
    """The steps of this run with the fits they made, which are none, and the time they took here. Beside them what the run stands on. A step that has no valid
    result now is named, and its time is not listed."""
    from .. import gate
    work, gone, counts = run.work(), run.outdated(), run.x.lab.folder.counts()[run.config.arm]
    total = [("Models that scored", f"{4 * len(run.folds)}, four for each of {counted(len(run.folds), 'fold')}, opened from their files"),
             ("Models fitted by this run", f"{int(work.fits.sum()):,}"), ("Reproduction gate", gate.receipt(run.config.arm, stores=run.x.lab.stores)["state"]),
             ("Attempts in the experiment folder", f"{counts['attempts']:,}"), ("Evaluations with outer labels there", f"{counts['outer_scorings']:,}"),
             ("K, configurations scored on outer rows there", f"{counts['K']:,}")]
    return Exhibit(
        "spent", f"{NAME[run.arm]}: what this run took", run.scope(),
        dict(
            steps=Table(work, (("step", "Step"), ("rows", "Rows", "count"), ("fits", "Fits", "count"), ("seconds", "Time here", "time")),
                        "The steps of this run", variable=("seconds", )),
            total=Table(pd.DataFrame(total, columns=["what", "value"]), (("what", ""), ("value", "")), "Accounts")), notes=[
                f"{counted(len(work), 'step')} on one processor core. This is the time to score rows. The time that training these models took is in "
                "cost().", *[f"Not listed, because it failed or is outdated: {listed(gone)}."] * bool(gone)
            ])


# =========================================================================== what is known about training
def refit(arm: str = "opaque") -> Exhibit:
    """The one real refit that was made and accepted so far, from its acceptance record: what it learned again, how close that came, and what it does not
    show."""
    import json
    from .. import manifest as M
    from .exhibit import PresentationError
    if arm != "opaque":
        raise PresentationError("the accepted refit is one of OPAQUE")
    r = json.loads((M.BANK / "cascade_workbench" / "records" / "step3b_acceptance.json").read_text(encoding="utf-8"))["refit"]
    fits, last = r["fits"], r["sealed_stage4_on_both_scores"]
    lines = [("Experiment", r["experiment"]), ("Models fitted", f"{fits['mlp_fits']} networks, {fits['rf_forests']} forests and {fits['xgb_fits']} XGBoost "
                                                              f"models, {sum(fits.values())} in all"),
             ("What the fits read", f"{r['inputs']['equal']} of {r['inputs']['compared']} comparisons exact"),
             ("What they gave", f"{r['fields']['equal']} of {r['fields']['compared']} comparisons of features, scores, cuts and models exact"),
             ("Stage 4", f"not fitted. The sealed one gave the same score for all {last['rows']:,} rows" if not last["scores_that_differ"] else
              f"not fitted. The sealed one gave another score for {last['scores_that_differ']:,} rows"),
             ("Time", f"{r['seconds'] / 60:.0f} minutes. The same steps took PR 47 {r['seconds_in_pr47'] / 60:.0f} minutes"),
             ("Outer labels", f"not used. {r['outer_scoring_events']} outer scorings, K = {r['k']}"), ("Standing", r["standing"])]
    counts = pd.DataFrame([dict(what=k, value=int(v)) for k, v in dict(**fits, inputs=r["inputs"]["compared"], inputs_equal=r["inputs"][
        "equal"], fields=r["fields"]["compared"], fields_equal=r["fields"]["equal"], outer_scorings=r["outer_scoring_events"], k=r["k"]).items()])
    return Exhibit(
        "refit", "OPAQUE: the refit that was accepted with Commit 3", Scope("OPAQUE reference", "context outer_0, Stages 1 to 3", "read from the acceptance "
                                                                                                     "record. Nothing was fitted here", "labelled diagnostic"),
        dict(refit=Table(pd.DataFrame(lines, columns=["what", "value"]), (("what", ""), ("value", ""))), counts=Table(counts)), shown=["refit"], notes=[
            "One context of fifteen, and three stages of four. It shows that the engine repeats PR 47's training on this computer. It is no refit of the "
            "whole cascade, and no measurement of how good it is."])
