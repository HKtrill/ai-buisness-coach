"""The exhibits about the inside of the stages of a run (``replay.Replay``): how its network is built, who is on which route, what the fitting rows decided,
what Stage 4 of OPAQUE reads, and what the decisions rest on. The numbers come from the models and rows of that run. What only GLASS has is in ``regression``,
``rules``, ``shapes`` and ``formula``."""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .. import attribution as A
from ..views import counted
from . import measures as D
from . import style
from .customers import INPUTS
from .evidence import NO_ACTION, ROUTES, Evidence
from .exhibit import Exhibit, Table, need
from .rules import solved
from .style import NAME
from .terms import DESIGNS


# =========================================================================== Stage 1: the network
def network(run, fold: int) -> Exhibit:
    """The network of a fold as it was fitted: its layers and weights, when its training stopped in every fold, and the map and cut behind it."""
    need(run.arm == "opaque", "Stage 1 of GLASS is a regression and no network. regression(run, fold) shows it")
    net, stage, inputs = run.models(fold)[0].model.net_, run.models(fold)[0], list(run.frame(1, fold))
    sizes = [net.coefs_[0].shape[0], *(b.shape[0] for b in net.intercepts_)]
    need(sizes[0] == len(inputs), "the network reads another number of inputs than there are features")
    activation = [*[net.activation] * (len(sizes) - 2), net.out_activation_]
    layers = [dict(layer="Inputs", units=sizes[0], activation="scaled to mean 0 and spread 1", parameters=0)]
    for i, (w, b, act) in enumerate(zip(net.coefs_, net.intercepts_, activation)):
        layers.append(
            dict(layer=f"Hidden {i + 1}" if i < len(net.coefs_) - 1 else "Output", units=w.shape[1], activation=act, parameters=int(w.size + b.size)))
    weights = pd.concat([pd.DataFrame(dict(layer=i + 1, source=np.repeat(np.arange(w.shape[0]), w.shape[1]), target=np.tile(np.arange(w.shape[1]), w.shape[
        0]), weight=w.ravel())) for i, w in enumerate(net.coefs_)])
    training = []
    for k in run.folds:
        s = run.models(k)[0]
        r, m = s.corrected_fit_record(), s.calibrated_model.calibrator
        training.append(
            dict(fold=k, rows=r["fitting_rows"], learned=len(s.model.gradient_rows_), stopped_on=len(s.model.stopping_rows_), epochs=r["epochs_run"],
                 kept=r["best_epoch"], auc=r["best_val_roc_auc"], a=float(m.a_), b=float(m.b_), cut=float(s.optimal_threshold)))
    names = pd.DataFrame(dict(input=inputs))
    return Exhibit(
        "network", f"OPAQUE, Stage 1: the network of fold {fold}", run.scope("read from the stored model", fold=fold),
        dict(
            training=Table(
                pd.DataFrame(training),
                (("fold", "Fold", "count"), ("rows", "Fitting rows", "count"), ("learned", "To learn on", "count"), ("stopped_on", "To stop on", "count"),
                 ("epochs", "Epochs run", "count"), ("kept", "Epoch kept", "count"), ("auc", "ROC AUC there", "score"), ("a", "Map: slope", "value"),
                 ("b", "Map: shift", "value"), ("cut", "Cut", "value")), "How the network of each fold was trained"), layers=Table(
                     pd.DataFrame(layers),
                     (("layer", "Layer"), ("units", "Units", "count"), ("activation", "Activation"), ("parameters", "Weights", "count")), "Layers"),
            weights=Table(weights), inputs=Table(names)), draw=_network, shown=["training"],
        notes=[
            f"{sum(v['parameters'] for v in layers):,} weights in all. The darker a line, the larger its weight in that layer.",
            f"The {stage.calibration_method} map was fitted on scores of the fitting rows that were made out of fold, and the cut was chosen on them. The "
            "epoch is the one with the best ROC AUC on the rows set aside for stopping."
        ])


def _network(f: Mapping[str, pd.DataFrame]) -> Any:
    layers, weights, inputs = f["layers"], f["weights"], list(f["inputs"].input)
    fig, ax = style.canvas(2.9)
    ax.axis("off")
    ax.set_xlim(-1.35, len(layers) + 1.35)
    ax.set_ylim(-1.32, 1.2)
    at = lambda layer, i: (layer, 0. if layers.units[layer] == 1 else 1 - 2 * i / (layers.units[layer] - 1)
                           if layers.units[layer] > 4 else .62 - 1.24 * i / max(1, layers.units[layer] - 1))
    for n, w in weights.groupby("layer"):
        most = float(np.abs(w.weight).max()) or 1.
        for r in w.itertuples():
            (x0, y0), (x1, y1) = at(n - 1, r.source), at(n, r.target)
            ax.plot([x0, x1], [y0, y1], color=style.STAGES["opaque"][2], alpha=.04 + .8 * abs(r.weight) / most, linewidth=.7, zorder=1)
    for i, layer in enumerate(layers.itertuples()):
        for unit in range(layer.units):
            ax.plot(*at(i, unit), "o", ms=7.5 if layer.units > 4 else 11, color=style.STAGES["opaque"][1] if i else style.PAPER,
                    mec=style.STAGES["opaque"][2], mew=1.1, zorder=3)
        said = f"{layer.layer}\n{layer.units} unit{'s' * (layer.units != 1)}" + (f", {layer.activation}" if i else "")
        ax.text(i, -1.12, said, ha="center", va="top", fontsize=8)
    for unit, name in enumerate(inputs):
        x, y = at(0, unit)
        ax.text(x - .1, y, name.replace("_by_", "\nby_"), ha="right", va="center", fontsize=7.4)
    last = len(layers) - 1
    for i, text in enumerate(("sigmoid map:\nprobability", "cut:\nown call")):
        ax.annotate("", (last + .55 + .72 * i, 0), (last + .1 + .72 * i, 0), arrowprops=dict(arrowstyle="-|>", color=style.MUTED, linewidth=1.1))
        ax.text(last + .58 + .72 * i, .1, text, ha="left", va="bottom", fontsize=7.8)
    return fig


# =========================================================================== Stage 2: who is on which route
def route_profiles(run) -> Exhibit:
    """What the rows of each route have in common, from their raw columns and the probability of Stage 1. The uncertain rows are those that no pass took."""
    e = run.evidence()
    frame, y, raw = e.frame, e.y, pd.concat([run.rows(k) for k in run.folds])
    raw = raw.loc[frame.row]
    out = []
    for r in ROUTES:
        m = (frame.stage2_decision == r).to_numpy()
        have, x = bool(m.any()), raw[m]
        out.append(
            dict(route=r, name=style.ROUTE_NAMES[r], rows=int(m.sum()), share=D.ratio(int(m.sum()), len(m)),
                 age=float(x.age.median()) if have else D.NAN, mobile=D.ratio(int((x.contact == 0).sum()), len(x)), before=D.ratio(
                     int((x.previous >= 1).sum()), len(x)), contacts=float(x.campaign.mean()) if have else D.NAN,
                 rate=float(x.euribor3m.median()) if have else D.NAN, probability=float(frame.stage1_proba[m].mean()) if have else D.NAN,
                 **({} if y is None else dict(subscribed=D.ratio(int(y[m].sum()), int(m.sum()))))))
    head = [("name", "Route"), ("rows", "Rows", "count"), ("share", "Of all", "share"), ("age", "Median age", "value"),
            ("mobile", "Mobile phone", "share"), ("before", "Contacted before", "share"), ("contacts", "Contacts, mean", "value"),
            ("rate", "Interest rate, median", "value"), ("probability", "Stage 1 probability, mean", "score")]
    glass = run.arm == "glass"
    return Exhibit(
        "route_profiles", f"{NAME[run.arm]}, Stage 2: who is on which route", e.scope("stage2"),
        dict(routes=Table(pd.DataFrame(out), [*head, *[("subscribed", "Subscribed", "share")] * (y is not None)])), notes=[
            "Uncertain means that no rule matches. These rows go on like all others. In Stage 4 the router has no vote on them. That is not yet an abstention."
            if glass else
            "Uncertain means that neither pass was sure enough. These rows go on like all others, and Stage 4 reads that no pass took them. That is not yet "
            "an abstention.",
            "A description of the routes. The reason for a route is the rule that matched: rules_outer() counts them." if glass else
            "A description of the routes. It shows no reason for a route: that lies in the bins and the two forests.", *solved(run) * glass
        ])


# =========================================================================== what the fitting rows decided
WEIGHTS = MappingProxyType({"balanced": "balanced: both classes count the same in sum", "unweighted": "none: every row counts the same"})


def choices(run, stage: int) -> Exhibit:
    """What was left to a rule on the fitting rows of each fold, and how it came out. In Stage 3 the class weights of the boosted trees, or the pairs of
    features of the EBM, then the map and the cut. In Stage 4 of OPAQUE the parameters and the cut. ``formula`` shows what Stage 4 of GLASS has learned."""
    if run.arm == "glass":
        return _designs(run, stage)
    need(stage in (3, 4), f"stage = {stage!r}: Stages 3 and 4 make such choices. network() and router() show what Stages 1 and 2 have learned")
    facts, lines = {s["step"]: s["facts"] for s in run.x.stage(stage).data["steps"]}, []
    for k in run.folds:
        cut = run.cuts(k)[f"stage{stage}"]
        if stage == 3:
            producer, lock = run.models(k)[2], facts.get(f"outer_{k}.xgb_lock") or {}
            lines.append(
                dict(fold=k, weights=WEIGHTS.get(producer.weighting, producer.weighting), because=lock.get("because") or "", map="none: the error was "
                     "within the limit" if producer.serving.calibrator is None else "isotonic", cut=cut))
        else:
            model, lock = run.models(k)[3], facts.get(f"stage4.fold{k}") or {}
            lines.append(
                dict(fold=k, rows=lock.get("rows"), won=lock.get("proposal") or "", trees=int(model.n_estimators), depth=int(model.max_depth),
                     rate=float(model.learning_rate), cut=cut, found=lock.get("subscribers_found")))
    head = [("fold", "Fold", "count"), ("weights", "Class weights"), ("because", "Because"), ("map", "Map to a probability"), ("cut", "Cut", "value")] if (
        stage == 3) else [("fold", "Fold", "count"), ("rows", "Learned on", "count"), ("won", "Set that won"), ("trees", "Trees", "count"),
                          ("depth", "Depth", "count"), ("rate", "Step size", "value"), ("cut", "Cut", "value"),
                          ("found", "Subscribers found among them", "share")]
    note = "Because: the reason that PR 47's rule gave for the weights, in its own words." if stage == 3 else (
        "Every set was tried on inner folds of the fitting rows, and the best mean F2 at a cut of 0.5 won. The last column is optimistic for other rows.")
    return Exhibit(f"choices_stage{stage}", f"OPAQUE, Stage {stage}: what its fitting rows decided",
                   run.scope("read from the stored models and their records"), dict(choices=Table(pd.DataFrame(lines), head)),
                   notes=[note, "No outer row took part in any of it."])


#: What the registered rule says when it takes a design (``feature_research.stage3_r6``).
BECAUSE = MappingProxyType({
    "qualified simplification": "it was as good as the design with two pairs, within the registered margin, and it is simpler",
    "simplification gate failed: fixed-two experimental fallback": "no simpler design passed the registered check, so both fixed pairs stay"})


def _designs(run, stage: int) -> Exhibit:
    """Which pairs of features the EBM of each fold may use, with its map and its cut."""
    need(stage == 3, f"stage = {stage!r}: Stage 3 of GLASS makes such choices. regression(), rulebook() and formula() show what the other stages have learned")
    facts, lines = {s["step"]: s["facts"] for s in run.x.stage(3).data["steps"]}, []
    for k in run.folds:
        producer, lock = run.models(k)[2], facts.get(f"outer_{k}.ebm_lock") or {}
        pairs, said = producer.contract["pairs"], str(lock.get("because") or "")
        name = lock.get("choice") or {0: "zero", 1: "campaign", 2: "fixed_two"}[len(pairs)]
        lines.append(
            dict(fold=k, design=DESIGNS.get(name, name), pairs="; ".join(" x ".join(p) for p in pairs) or "none", because=BECAUSE.get(said, said),
                 map=("none: the error was within the limit") if producer.serving.calibrator is None else "isotonic", cut=run.cuts(k)["stage3"]))
    return Exhibit(
        "choices_stage3", "GLASS, Stage 3: what its fitting rows decided", run.scope("read from the stored models and their records"),
        dict(choices=Table(pd.DataFrame(lines), (("fold", "Fold", "count"), ("design", "Terms"), ("pairs", "Pairs"), ("because", "Because"),
                                                 ("map", "Map to a probability"), ("cut", "Cut", "value")))),
        notes=[
            "Three designs were compared on scores that were made out of fold: no pair, one, and two. The comparison reads the calls of Stage 1 and the "
            "routes of Stage 2 for the fitting rows. That is the only way in which they reach Stage 3.", "No outer row took part in any of it."
        ])


# =========================================================================== Stage 4: where its inputs come from
def meta_features(run) -> Exhibit:
    """The six inputs of OPAQUE's Stage 4 with the stage each comes from, how it is made, and what it was over these rows."""
    need(run.arm == "opaque", "Stage 4 of GLASS is a formula with three voters. formula() and ballots() show it")
    made = dict(stage1_proba="the calibrated probability of the network",
                stage2_proba="the route's score: below the base rate for Pass 1, above it for Pass 2. Missing if "
                "uncertain", stage2_pass1="1 if Pass 1 took the row", stage2_pass2="1 if Pass 2 took the row", stage2_abstain="1 if no pass took the row",
                stage3_proba="the calibrated probability of XGBoost")
    frame = pd.concat([run.frame(4, k) for k in run.folds])
    need(set(frame) == set(made), "Stage 4 reads other inputs than the registered six")
    lines = [
        dict(input=c, name=INPUTS[c], stage=A.ORIGIN[c], made=made[c], missing=int(frame[c].isna().sum()), different=int(frame[c].nunique()),
             lowest=float(frame[c].min()), mean=float(frame[c].mean()), highest=float(frame[c].max())) for c in frame
    ]
    combined = int(len(frame[["stage2_pass1", "stage2_pass2", "stage2_abstain"]].drop_duplicates()))
    return Exhibit(
        "meta_features", "OPAQUE, Stage 4: what it reads, and where that comes from", run.scope(),
        dict(inputs=Table(pd.DataFrame(lines), (("input", "Input"), ("stage", "From"), ("made", "What it is"), ("missing", "Missing", "count"),
                                                ("different", "Different values", "count"), ("lowest", "Lowest", "value"), ("mean", "Mean", "value"),
                                                ("highest", "Highest", "value")))),
        notes=[
            f"The four router inputs take only {counted(combined, 'combination')} in a fold, one for each route, because the confidence of a route is one "
            "number for the whole band. The arbiter never sees the calls of Stages 1 and 3, only their probabilities."
        ])


# =========================================================================== decisions with their denominators
def tally(e: Evidence) -> Exhibit:
    """The four counts and what became of the rows without a call, for the native calls and for the final actions, and every measure with its denominator."""
    from selective5b import selective as F
    frame, y = e.need_labels("An account of the decisions")
    native, final, check = frame.native_call.to_numpy(np.int8), e.actions, D.Check()
    need(not np.isnan(final).any(), "some rows have no final action, so there is no account of them. decisions() counts them apart")
    final, rows, found = final.astype(np.int8), len(y), int(y.sum())
    counts = {n: dict(zip(F.COUNT_FIELDS, map(int, F.count_vector(y, a, native)))) for n, a in (("native", native), ("final", final))}
    cells = [("tp", "Subscribers called positive"), ("fp", "Others called positive"), ("fn", "Subscribers called negative"),
             ("tn", "Others called negative"), ("abstained_positive", "Subscribers without a call"), ("abstained_negative", "Others without a call")]
    for n, c in counts.items():
        check(f"{n}: all rows", [c[k] for k, _ in cells], rows)
        check(f"{n}: all subscribers", [c["tp"], c["fn"], c["abstained_positive"]], found)
    lines = []
    for key, what, of, top, low in (("coverage", "Coverage", "all rows", lambda c: c["tp"] + c["fp"] + c["fn"] + c["tn"],
                                     lambda c: rows), ("precision", "Precision", "positive calls", lambda c: c["tp"], lambda c: c["tp"] + c["fp"]),
                                    ("npv", "NPV", "negative calls", lambda c: c["tn"], lambda c: c["tn"] + c["fn"]),
                                    ("effective_recall", "Effective recall", "all subscribers", lambda c: c["tp"],
                                     lambda c: found), ("selective_accuracy", "Right calls, of the rows with a call", "rows with a call",
                                                        lambda c: c["tp"] + c["tn"], lambda c: c["tp"] + c["fp"] + c["fn"] + c["tn"]),
                                    ("right_of_all", "Right calls, of all rows", "all rows", lambda c: c["tp"] + c["tn"],
                                     lambda c: rows), ("selective_risk", "Selective risk, FP + 2 FN", "rows with a call", lambda c: c["fp"] + 2 * c["fn"],
                                                       lambda c: c["tp"] + c["fp"] + c["fn"] + c["tn"])):
        line = dict(measure=key, what=what, of=of)
        for n, a in (("native", native), ("final", final)):
            a_, b_ = top(counts[n]), low(counts[n])
            line.update({f"{n}_top": a_, f"{n}_low": b_, n: D.ratio(a_, b_)})
            known = F.point(y, a, native).get(key)
            need(known is None or abs(known - line[n]) < 1e-12, f"{what}: the counts give another value than the registered measure")
        lines.append(line)
    measures = pd.DataFrame(lines)
    table = pd.DataFrame(
        [dict(cell=k, what=w, native=counts["native"][k], final=counts["final"][k], change=counts["final"][k] - counts["native"][k]) for k, w in cells])
    return Exhibit(
        "tally", f"{NAME[e.arm]}: calls and what they rest on", e.scope(),
        dict(
            measures=Table(measures, (("what", "Measure"), ("of", "Of"), ("native", "Native calls", "score"), ("native_top", "Counted", "count"),
                                      ("native_low", "Of", "count"), ("final", "Final actions", "score"), ("final_top", "Counted", "count"),
                                      ("final_low", "Of", "count")), "Every measure with its numerator and denominator"),
            cells=Table(table, (("what", ""), ("native", "Native", "count"), ("final", "Final", "count"), ("change", "Change", "signed")),
                        "Rows"), checks=Table(check.frame(), title="Sums")), shown=["measures", "cells"],
        notes=[
            "Precision, NPV and risk look only at rows with a call, so they can rise by giving fewer calls. Read them with coverage and effective recall.",
            "Selective risk counts errors, a missed subscriber twice. It is no amount of money."
        ], about=e.about())


def states(e: Evidence) -> Exhibit:
    """The five things that can be said about a row, which are easily mixed up, and how many rows each is true of here."""
    f = e.need_rows("This account")
    native, final, glass = f.native_call.to_numpy(), e.actions, e.arm == "glass"
    lines = [
        ("Uncertain", "Stage 2", "No rule of the router matches. The row goes on like the others, and the router has no vote on it in Stage 4" if glass
         else "No pass of the router took the row. It goes on like the others, and Stage 4 reads that", int((f.stage2_decision == "uncertain").sum())),
        ("Native negative", "Stage 4", "The weighted margin is 0 or below" if glass else "The arbiter's score is below its cut", int((native == 0).sum())),
        ("Native positive", "Stage 4", "The weighted margin is above 0" if glass else "The arbiter's score is at its cut or above it",
         int((native == 1).sum())), ("Abstain", "Decision policy", "There is a native call, and the policy withholds it", int((final == -1).sum())),
        (NO_ACTION[0].upper() + NO_ACTION[1:], "Decision policy",
         "No cut met the policy on the fitting rows of the fold, so it says nothing about any row of it", int(np.isnan(final).sum()))
    ]
    both = int(((f.stage2_decision == "uncertain") & (final == -1)).sum())
    return Exhibit(
        "states", f"{NAME[e.arm]}: five things that are said about a row", e.scope(),
        dict(states=Table(pd.DataFrame(lines, columns=["state", "by", "means", "rows"]), (("state", "State"), ("by", "Said by"), ("means", "It means"),
                                                                                          ("rows", "Rows here", "count")))),
        notes=[f"{both:,} rows are both uncertain in Stage 2 and without a call in the end. One does not follow from the other."], about=e.about())
