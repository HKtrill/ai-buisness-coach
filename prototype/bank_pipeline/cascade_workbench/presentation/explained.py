"""What the inputs of a stage add to what it says: for one customer, and on average over a fixed sample. Every value was checked against the model's own score
before it is shown.

In GLASS, Stages 1, 3 and 4 are sums. Their terms are numbers of the model, so they are exact (``exact``). The boosted trees of OPAQUE have no such terms.
Their raw margin is divided among the inputs by XGBoost's own TreeSHAP values (``attribution``)."""
from __future__ import annotations

from functools import partial
from types import MappingProxyType
from typing import Any, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .. import attribution as A
from .. import exact as X
from ..views import short
from . import panels, style
from .customers import INPUTS, VOTERS
from .evidence import ACTIONS, MODES, REPLAY
from .exhibit import Exhibit, Table, need
from .rules import solved, solved_fold

SAMPLE = 400                                                         # rows of each fold behind the mean size of the contributions
ADDITIVE = ("The parts add up to the raw margin, on the log-odds scale. They do not add up to a score or a probability, and they are no cause: they say how "
            "this model came to this number.")
SHARED = ("The four router inputs are one route in four forms. They cannot vary on their own, so how their effect is split among them says little, and their "
          "sum says more. No stage is judged by it.")


def contributions(run, stage: int, row: int) -> Exhibit:
    """What each input adds to what a stage says about one customer. Below the inputs stands the way from their sum to the score, the call and the probability.

    GLASS: the exact terms of Stage 1, 3 or 4 (``exact``). OPAQUE: the raw margin of Stage 3 or 4, divided by XGBoost's own TreeSHAP values
    (``attribution``)."""
    if run.arm == "glass":
        return _exact(run, stage, row)
    need(
        stage in (3, 4),
        f"stage = {stage!r}: Stages 3 and 4 are boosted trees and have these values. For the network and the forests the inputs, the scores and the cuts "
        "are shown, and no attribution")
    k = run.fold_of(row)
    found, inputs = run.explain(stage, k, [row]), run.frame(stage, k).loc[row]
    values, bias, margin, score = found.values[0], float(found.bias[0]), float(found.margin[0]), float(found.score[0])
    parts = pd.DataFrame(dict(input=list(found.inputs), value=[float(v) for v in inputs], adds=values))
    parts["size"] = parts["adds"].abs()
    parts = parts.sort_values(["size", "input"], ascending=[False, True], kind="stable").drop(columns="size").reset_index(drop=True)
    if stage == 4:
        parts.insert(1, "stage", [A.ORIGIN.get(c, A.OTHER) for c in parts.input])
        parts["name"] = [INPUTS.get(c, c) for c in parts.input]
    output, cuts = run.output(stage, k).loc[row], run.cuts(k)
    flag = bool(output["stage3_flag" if stage == 3 else "R.decision"])
    cut = cuts["stage3"] if stage == 3 else cuts["stage4"]
    chain = [("Bias", bias, "the margin before any input is known"), ("All inputs together", float(values.sum()), "the bars"),
             ("Raw margin", margin, "their sum, in log-odds"), ("Ranking score" if stage == 3 else "Score", score, "the logistic function of the margin"),
             ("Cut", cut, f"{'at or above' if flag else 'below'} it: {'own' if stage == 3 else 'native'} call {ACTIONS[int(flag)]}")]
    if stage == 3:
        mapped = run.models(k)[2].serving.calibrator is not None
        chain.append(("Probability", float(output["stage3_calibrated"]), "an isotonic map of the ranking score" if mapped else
                      "the ranking score unchanged: its calibration error was within the limit in this fold"))
    tables = dict(
        inputs=Table(parts, [("input", "Input"), *[("stage", "From")] * (stage == 4), ("value", "Its value", "value"),
                             ("adds", "Adds to the margin", "signed")], "What each input adds"), chain=Table(
                                 pd.DataFrame(chain, columns=["what", "value", "how"]), (("what", ""), ("value", "Value", "score"), ("how", "")),
                                 "From the margin to the call"))
    if stage == 4:
        groups = A.by_stage(found).iloc[0]
        tables["stages"] = Table(pd.DataFrame(dict(stage=list(groups.index), adds=[float(v) for v in groups])),
                                 (("stage", "From"), ("adds", "Adds to the margin", "signed")), "Added up by stage. The same total")
    check = found.diagnosis()
    said = dict(rows="Rows", trees="Trees", largest_gap="Gap between the sum and the margin", criterion_there="Accepted up to",
                largest_share_of_criterion="The gap as a share of that", link_gap="Gap between its logistic function and the score",
                link_criterion="Accepted up to that")
    tables["check"] = Table(pd.DataFrame([dict(key=n, what=said[n], value=float(v)) for n, v in check.items()]), (("what", ""), ("value", "Value", "value")),
                            "How well the sum meets the margin")
    return Exhibit(f"contributions_stage{stage}", f"OPAQUE, Stage {stage}: how customer {row} got a margin of {margin:+.3f}",
                   run.scope(MODES[REPLAY], fold=k), tables, draw=partial(_contributions, stage=stage), shown=["chain"],
                   notes=[ADDITIVE, *[SHARED] * (stage == 4)])


def _contributions(f: Mapping[str, pd.DataFrame], stage: int) -> Any:
    parts, two = f["inputs"], "stages" in f
    fig, axes = style.canvas(.75 + .27 * max(len(parts), 6), 1, 2 if two else 1, width_ratios=[1.35, 1] if two else [1])
    ax = axes[0] if two else axes
    said = lambda v: "missing" if v != v else f"{v:g}" if float(v).is_integer() else short(v).lstrip("~")
    names = [f"{n} = {said(v)}" for n, v in zip(parts["name"] if two else parts.input, parts.value)]
    _signed(ax, names, parts["adds"], "What each input adds to the raw margin", "Raw margin, in log-odds. Right raises it, left lowers it")
    if two:
        groups = f["stages"]
        _signed(axes[1], list(groups.stage), groups["adds"], "Added up by stage", "Raw margin, in log-odds", bias=True, room=1.55)
    return fig


def _signed(ax, names: Sequence[str], values: Sequence[float], title: str, scale: str, bias: bool = False, room: float = 1.32) -> None:
    """Bars to both sides of zero. ``room``: how far the axis goes beyond the longest bar, so that its number stands inside."""
    values = np.asarray(values, float)
    colours = [style.REFERENCE if bias and n == A.BIAS else style.POSITIVE if v > 0 else style.NEGATIVE for n, v in zip(names, values)]
    ax.barh(range(len(values)), values, height=.62, color=colours)
    most = max(.02, float(np.abs(values).max()))
    for i, v in enumerate(values):
        ax.text(v + most * .02 * (1 if v >= 0 else -1), i, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.6)
    ax.axvline(0, color=style.INK, linewidth=1)
    style.axis(ax, scale, "", title, grid="x")
    ax.set_xlim(-most * room, most * room)
    panels._names(ax, list(names))
    ax.tick_params(axis="y", labelsize=7.8)


def mean_contributions(run, stage: int, rows: int = SAMPLE) -> Exhibit:
    """How large the contributions of each input are over a fixed sample of every fold, and how well the sums meet the scores there. The sample is the first
    ``rows`` rows of each fold in the order that ``choose`` uses."""
    if run.arm == "glass":
        return _mean_exact(run, stage, rows)
    need(stage in (3, 4), f"stage = {stage!r}: Stages 3 and 4 have these values")
    found = {k: run.explain(stage, k, ids) for k, ids in run.sample(rows).items()}
    first = found[run.folds[0]]
    joined = first._replace(rows=np.concatenate([f.rows for f in found.values()]), values=np.concatenate([f.values for f in found.values()]),
                            bias=np.concatenate([f.bias for f in found.values()]), margin=np.concatenate([f.margin for f in found.values()]),
                            score=np.concatenate([f.score for f in found.values()]), gap=np.concatenate(
                                [f.gap for f in found.values()]), criterion=np.concatenate([f.criterion for f in found.values()]))
    size = A.share(joined)
    tables = dict(inputs=Table(size, (("input", "Input"), ("mean_size", "Mean size", "score"), ("share", "Share of all", "share"),
                                      ("raises", "Raises the margin", "share")), "Mean size of what each input adds"))
    if stage == 4:
        groups = A.by_stage(joined).drop(columns=A.BIAS)
        mean = groups.abs().mean()
        tables["stages"] = Table(pd.DataFrame(dict(stage=list(mean.index), mean_size=[float(v) for v in mean])),
                                 (("stage", "From"), ("mean_size", "Mean size", "score")), "The same, after the inputs of a stage were added up")
    checks = pd.DataFrame([dict(fold=k, **f.diagnosis()) for k, f in found.items()])
    tables["check"] = Table(checks, (("fold", "Fold", "count"), ("rows", "Rows", "count"), ("trees", "Trees", "count"),
                                     ("largest_gap", "Largest gap found", "value"), ("criterion_there", "Accepted there", "value"),
                                     ("link_gap", "Score: largest gap found", "value"), ("link_criterion", "Accepted", "value")),
                            "Sum of the parts against the raw margin, and its logistic function against the score")
    return Exhibit(
        f"mean_contributions_stage{stage}", f"OPAQUE, Stage {stage}: how much its inputs add, on average", run.scope(), tables,
        draw=partial(_mean_contributions, stage=stage), shown=["check"], notes=[
            f"{len(joined.rows):,} rows, {rows:,} at most from each fold, taken in an order that depends on nothing but their ids. Size: without the sign.",
            "A row is explained only if its parts meet its margin within trees x 2^-24 x the sum of their sizes. That is a rule for accepting them, which "
            "rests on trials, and no proven bound. It has nothing to do with the tolerances by which a run repeats the stored results.",
            "It describes these models. A feature with small parts can still matter through another one that says the same, and nothing here says how a model "
            "without it would do.", *[SHARED] * (stage == 4)
        ])


def _mean_contributions(f: Mapping[str, pd.DataFrame], stage: int) -> Any:
    parts, two = f["inputs"], "stages" in f
    fig, axes = style.canvas(.6 + .25 * max(len(parts), 6), 1, 2 if two else 1, width_ratios=[1.35, 1] if two else [1])
    draws = [(axes[0] if two else axes, [INPUTS.get(n, n) for n in parts.input], parts.mean_size, "Each input")]
    if two:
        draws.append((axes[1], list(f["stages"].stage), f["stages"].mean_size, "Added up by stage first"))
    for ax, names, values, title in draws:
        ax.barh(range(len(names)), values, height=.6, color=style.STAGES["opaque"][1 if stage == 3 else 2])
        most = max(.01, float(max(values)))
        for i, v in enumerate(values):
            ax.text(v + most * .015, i, f"{v:.3f}", va="center", fontsize=7.6)
        style.axis(ax, "Mean size, in log-odds", "", title, grid="x")
        ax.set_xlim(0, most * 1.16)
        panels._names(ax, names)
        ax.tick_params(axis="y", labelsize=7.8)
    return fig


# =========================================================================== GLASS: terms that are the model itself
#: What the terms of each stage add up to, and what the stage makes of it.
SUMS = MappingProxyType(
    {1: ("linear predictor", "in log-odds"), 3: ("log-odds of the raw score", "in log-odds"), 4: ("weighted margin", "in units of the margin")})
GOT = MappingProxyType({1: "a linear predictor of", 3: "log-odds of", 4: "a weighted margin of"})
EXACT = MappingProxyType({
    1: "Exact: these are the terms of the regression, and with the base value they add up to its linear predictor. They do not add up to a probability. The "
       "map to a probability is a straight line in log-odds, so there they keep their proportions.",
    3: "Exact: these are the terms of the EBM, and with the base value they add up to the log-odds of its raw score. They do not add up to a probability. The "
       "map to one has steps, and no term can be followed through it.",
    4: "Exact: these are the terms of the formula, and they add up to the margin. Each is the weight of the voter times its confidence, positive for a vote "
       "of yes."
})
NO_CAUSE = "A term says how the model came to its number. It is no cause, and no proof that the input is useful."


def _stage_of(stage: int) -> int:
    need(stage in SUMS and not isinstance(stage, bool),
         f"stage = {stage!r}: Stages 1, 3 and 4 of GLASS are sums and have terms. fired(run, row) shows the rules of "
         "Stage 2")
    return int(stage)


def _exact(run, stage: int, row: int) -> Exhibit:
    k, stage = run.fold_of(row), _stage_of(stage)
    found, output, cuts = run.explain(stage, k, [row]), run.output(stage, k).loc[row], run.cuts(k)
    parts = pd.DataFrame(dict(input=list(found.terms), adds=[float(v) for v in found.values[0]]))
    parts["value"] = _read(found, stage)
    if stage == 4:                                                   # three voters, always in the order of the formula
        parts = _with_votes(parts, run.ballots(k, [row]), [cuts["vote_lr"], cuts["vote_ebm"], float(run.output(2, k).loc[row, "router_base_rate"])])
    else:
        parts["size"] = parts["adds"].abs()
        parts = parts.sort_values(["size", "input"], ascending=[False, True], kind="stable").drop(columns="size").reset_index(drop=True)
    total, score, flag = float(found.total[0]), float(found.score[0]), bool(output[{1: "stage1_flag", 3: "stage3_flag", 4: "R.decision"}[stage]])
    where = "at or above" if flag else "below"
    chain = [] if stage == 4 else [("Base value", found.base, "the intercept: what the model says before it reads anything")]
    chain += [("All terms together", float(found.values.sum()), "the bars"),
              (SUMS[stage][0][0].upper() + SUMS[stage][0][1:], total, f"their sum, {SUMS[stage][1]}")]
    if stage == 1:
        chain += [("Probability", score, f"its sigmoid map: 1 / (1 + exp({found.about['a']:.4f} x sum {found.about['b']:+.4f}))"),
                  ("Cut", cuts["stage1"], f"{where} it: own call {ACTIONS[int(flag)]}")]
    elif stage == 3:
        mapped = run.models(k)[2].serving.calibrator is not None
        chain += [("Raw score", score, "the logistic function of the sum"), ("Cut", cuts["stage3"], f"{where} it: own call {ACTIONS[int(flag)]}"),
                  ("Probability", float(output["stage3_calibrated"]), "an isotonic map of the raw score" if mapped else
                   "the raw score unchanged: its calibration error was within the limit in this fold")]
    else:
        chain.append(("Boundary", 0., f"{'above' if flag else 'not above'} it: native call {ACTIONS[int(flag)]}. A margin of exactly 0 is a negative call"))
    head = [("name", "Voter"), ("value", "Its estimate", "value"), ("against", "Its cut or base rate", "value"), ("vote", "Votes"),
            ("confidence", "Confidence", "value"), ("weight", "Weight here", "value")] if stage == 4 else [("input", "Term"),
                                                                                                           ("value", "Value of the input")]
    check = found.diagnosis()
    tables = dict(
        inputs=Table(parts, [*head, ("adds", f"Adds, {SUMS[stage][1]}", "signed")], "What each vote adds" if stage == 4 else "What each term adds"),
        chain=Table(pd.DataFrame(
            chain, columns=["what", "value", "how"]), (("what", ""), ("value", "Value", "score"), ("how", "")), "From the sum to the call"), check=Table(
                check, (("what", "Checked for this row"), ("largest", "Difference", "value"), ("allowed", "Allowed", "value")), "Whether it adds up"))
    return Exhibit(f"contributions_stage{stage}", f"GLASS, Stage {stage}: how customer {row} got {GOT[stage]} {total:+.3f}",
                   run.scope(MODES[REPLAY], fold=k), tables, draw=partial(_waterfall, base=None if stage == 4 else found.base, total=total, stage=stage),
                   shown=["inputs", "chain"] if stage == 4 else ["chain", "check"], notes=[EXACT[stage], NO_CAUSE, *solved_fold(run, k) * (stage == 4)])


def _read(found: X.Exact, stage: int) -> List[Any]:
    """What each term reads of the row: the value of its feature, or both values of a pair."""
    if stage == 4:
        return [float(v) for v in found.inputs.iloc[0]]
    seen = found.inputs.iloc[0]
    return [", ".join(f"{float(seen[n]):.4g}" for n in term.split(" & ")) for term in found.terms]


def _with_votes(parts: pd.DataFrame, ballots: pd.DataFrame, against: Sequence[float]) -> pd.DataFrame:
    """The votes behind the terms of the formula, with the point from which each voter counts."""
    b = ballots.iloc[0]
    says = {1: "yes", 0: "no", -1: "no vote"}
    parts["name"], parts["against"] = list(VOTERS), list(against)
    parts["vote"] = [says[int(b[v, "vote"])] for v in parts.input]
    parts["confidence"], parts["weight"] = [float(b[v, "confidence"]) for v in parts.input], [float(b[v, "weight"]) for v in parts.input]
    return parts


def _waterfall(f: Mapping[str, pd.DataFrame], base: Optional[float], total: float, stage: int) -> Any:
    """From the base value through every term to the sum. Each bar starts where the one above it ends."""
    p = f["inputs"]
    names = [f"{n} = {v}" for n, v in zip(p.input, p.value)] if stage != 4 else [n.replace(", ", ",\n") for n in p["name"]]
    steps, at = ([(X.BASE, 0., base)] if base is not None else []), base or 0.
    for n, v in zip(names, p["adds"]):
        steps.append((n, at, v))
        at += v
    fig, ax = style.canvas(.8 + .3 * (len(steps) + 1) + .12 * (stage == 4))
    ends = [0., total, *(s for _, s, _ in steps), *(s + v for _, s, v in steps)]
    room = max(max(ends) - min(ends), 1e-6)
    for i, (n, start, v) in enumerate(steps):
        colour = style.REFERENCE if n == X.BASE else style.POSITIVE if v > 0 else style.NEGATIVE
        ax.barh(i, v, left=start, height=.6, color=colour)
        ax.plot([start + v] * 2, [i - .3, i + 1.3], color=style.MUTED, linewidth=.7, zorder=0)
        ax.text(
            max(start, start + v) + room * .012, i, f"{v:+.3f}" if v else "0", va="center", fontsize=7.6, zorder=5, bbox=dict(
                facecolor=style.PAPER, edgecolor="none", pad=.8))
    ax.barh(len(steps), total, height=.6, color=style.STAGES["glass"][2])
    ax.text(max(total, 0) + room * .012, len(steps), f"{total:+.3f}", va="center", fontsize=8, fontweight="bold")
    ax.axvline(0, color=style.INK, linewidth=1)
    style.axis(ax, f"{SUMS[stage][0][0].upper()}{SUMS[stage][0][1:]}. Green raises it, red lowers it" + ". Above 0 the call is positive" * (stage == 4),
               "", "", grid="x")
    ax.set_xlim(min(ends) - room * .04, max(ends) + room * .13)
    panels._names(ax, [*[n for n, *_ in steps], SUMS[stage][0][0].upper() + SUMS[stage][0][1:]])
    ax.tick_params(axis="y", labelsize=7.8)
    return fig


def _mean_exact(run, stage: int, rows: int) -> Exhibit:
    stage = _stage_of(stage)
    found = {k: run.explain(stage, k, ids) for k, ids in run.sample(rows).items()}
    terms = list(dict.fromkeys(t for f in found.values() for t in f.terms))
    column = lambda f, t: f.values[:, f.terms.index(t)] if t in f.terms else np.zeros(len(f.rows))
    joined = pd.DataFrame({t: np.concatenate([column(f, t) for f in found.values()]) for t in terms})
    size = X.sizes(next(iter(found.values()))._replace(terms=tuple(terms), values=joined.to_numpy()))
    size["fits"] = [sum(t in f.terms for f in found.values()) for t in size.term]
    size["name"] = [dict(zip(X.VOTERS, VOTERS)).get(t, t) for t in size.term]
    folds = pd.DataFrame([dict(fold=k, **d) for k, f in found.items() for d in f.diagnosis().to_dict("records")])
    checks = folds.groupby("check", sort=False).agg(what=("what", "first"), rows=("rows", "sum"), largest=("largest", "max"), allowed=("allowed", "first"),
                                                    differ=("differ", "sum")).reset_index()
    said = (("what", "Checked in every row"), ("rows", "Rows", "count"), ("largest", "Largest difference", "value"), ("allowed", "Allowed", "value"), (
        "differ", "Rows beyond it", "count"))
    some = bool(size.fits.min() < len(found))
    return Exhibit(
        f"mean_contributions_stage{stage}", f"GLASS, Stage {stage}: how much each {'vote' if stage == 4 else 'term'} adds, on average", run.scope(),
        dict(
            inputs=Table(size, [("name", "Voter" if stage == 4 else "Term"), ("mean_size", "Mean size", "score"), ("share", "Share of all", "share"),
                                ("raises", "Raises the sum", "share"), *[("fits", "Folds that have it", "count")] * some],
                         "Mean size of what each term adds"), check=Table(checks, said, "Whether it adds up"), check_by_fold=Table(
                             folds, (("fold", "Fold", "count"), *said), "Whether it adds up, by fold")), draw=partial(_mean_exact_drawn, stage=stage),
        shown=["check"], notes=[
            f"{len(joined):,} rows, {rows:,} at most from each fold, taken in an order that depends on nothing but their ids. Size: without the sign. This is "
            "about these rows as a whole. What a term does for one customer is in contributions().", EXACT[stage],
            "The limit is PR 48's registered one for these traces. A row beyond it, and nothing is shown.", *solved(run) * (stage == 4)
        ])


def _mean_exact_drawn(f: Mapping[str, pd.DataFrame], stage: int) -> Any:
    p = f["inputs"]
    fig, ax = style.canvas(.6 + .25 * max(len(p), 5))
    ax.barh(range(len(p)), p.mean_size, height=.6, color=style.STAGES["glass"][{1: 0, 3: 1, 4: 2}[stage]])
    most = max(1e-6, float(p.mean_size.max()))
    for i, v in enumerate(p.mean_size):
        ax.text(v + most * .01, i, f"{v:.3f}", va="center", fontsize=7.6)
    style.axis(ax, f"Mean size, {SUMS[stage][1]}", "", "", grid="x")
    ax.set_xlim(0, most * 1.12)
    panels._names(ax, list(p["name"]))
    ax.tick_params(axis="y", labelsize=7.8)
    return fig
