"""What the inputs of the boosted trees add to their raw margin: for one customer, and on average over a fixed sample. The values are XGBoost's own TreeSHAP
values for the models and inputs of a run (``attribution``), and every one was checked against the model's margin and score before it is shown."""
from __future__ import annotations

from functools import partial
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .. import attribution as A
from ..views import short
from . import panels, style
from .customers import INPUTS
from .evidence import ACTIONS, MODES, REPLAY
from .exhibit import Exhibit, Table, need

SAMPLE = 400                                                         # rows of each fold behind the mean size of the contributions
ADDITIVE = ("The parts add up to the raw margin, on the log-odds scale. They do not add up to a score or a probability, and they are no cause: they say how "
            "this model came to this number.")
SHARED = ("The four router inputs are one route in four forms. They cannot vary on their own, so how their effect is split among them says little, and their "
          "sum says more. No stage is judged by it.")


def contributions(run, stage: int, row: int) -> Exhibit:
    """What each input adds to the raw margin of Stage 3 or Stage 4 for one customer, by XGBoost's own TreeSHAP values (``attribution``). Below the inputs
    stands the way from the margin to the score, the call and, for Stage 3, the probability."""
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
    """How large the contributions of each input are over a fixed sample of every fold, and how well the sums meet the margins there. The sample is the first
    ``rows`` rows of each fold in the order that ``choose`` uses."""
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
