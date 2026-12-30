"""How a corrected cascade is put together, as a diagram that is drawn from its description.

``describe`` lists the parts and what flows between them. What the code can state is read from it: the producers a row is scored with and what the
Stage 3 choice reads (PR 47's partition graph), the features of each stage (their contracts), and the inputs of Stage 4. The tests compare the
description with the code. The diagram shows these parts and arrows and nothing else.

Three things in it are easy to get wrong:

* Stages 1, 2 and 3 score **every** row, each from features of its own. No stage passes a row on or ends its way, and no route is a decision;
* Stage 3 reads Stages 1 and 2 only **while it is fitted**, to choose its class weights or feature pairs. Those arrows are dashed;
* the native call is made by Stage 4. The **decision policy** comes after it, is no model, and is the only part that can make a row abstain."""
from __future__ import annotations

import textwrap
from functools import partial
from typing import Any, List, Mapping, Tuple, Union

import pandas as pd

from ..schema import frozen
from . import style as S
from .exhibit import Column, Exhibit, Scope, Table, need

#: What each model is and what it gives, in the words of the diagram.
MODELS = frozen(dict(
    glass=dict(
        stage1=("Logistic regression", "Gives a probability (sigmoid map)"),
        stage2=("Two-pass symbolic rules, chosen by ILP", "The first Pass 1 rule that matches", "The first Pass 2 rule that matches"),
        stage3=("Explainable boosting machine", "Gives a raw score and a probability"),
        stage4=("Weighted formula", "Stages 1 and 3 always vote", "The router votes only where a rule matched", "Margin above 0: positive")),
    opaque=dict(
        stage1=("Multilayer perceptron", "Gives a probability (sigmoid map)"),
        stage2=("Two-pass random forest router", "The first forest's score is below its cut", "The second forest's score is above its cut"),
        stage3=("XGBoost", "Gives a raw score and a probability"),
        stage4=("Meta-XGBoost", "Reads both probabilities, the route and its score", "Uncertain rows have no such score", "At or above the cut: positive"))))
CHOOSES = frozen(dict(glass="feature pairs", opaque="class weights"))


def describe(config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """The parts of a configuration and the arrows between them."""
    from corrected_cascade import graph as G
    from shared.features import schemas as F
    from .. import planning as PL
    from .. import procedures as P
    from ..configuration import BYPASS, DESIGN, HISTORICAL
    need(config.architecture not in (DESIGN, HISTORICAL), f"{config.title} has another architecture. The diagram shows the corrected four-stage cascades")
    arm, off, text = config.arm, config.architecture == BYPASS, MODELS[config.arm]
    bins, sources = len(F.STAGE2_BINS), len(F.STAGE2_SOURCES)
    policy, actions = config.values("policy"), P.actions(config.values("policy"))
    native = policy["family"] == "native"
    parts = [("row", "data", "One customer row", "Raw columns and the day of the contact"),
             ("history", "data", "Earlier contact days", "Features use only what was known before that day. A row without enough history is refused"),
             ("features1", "features", f"{len(F.STAGE1_FEATURES)} features", "as of the contact day"),
             *([] if off else [("features2", "features", f"{bins} yes-or-no bins", f"from {sources} features")]),
             ("features3", "features", f"{len(F.STAGE3_FEATURES)} features", "as of the contact day"), ("stage1", "model", "Stage 1", ". ".join(
                 text["stage1"])),
             ("stage2", "model" if not off else "left out", "Stage 2", "Left out. Every row counts as uncertain" if off else text["stage2"][0]),
             ("stage3", "model", "Stage 3", ". ".join(text["stage3"])), ("stage4", "model", "Stage 4", ". ".join(text["stage4"])),
             ("native", "decision", "Native call", "Positive or negative, for every row"),
             ("policy", "policy", "Decision policy",
              "Not a model. " + ("Native: every call is kept" if native else f"{P.policy_words(policy)[0].upper()}{P.policy_words(policy)[1:]}")),
             ("action", "decision", "Final action", "Positive, negative or abstain" if "-1" in actions else "Positive or negative")]
    if not off:
        parts[[p[0] for p in parts].index("stage3"):0] = [("pass1", "route", "Pass 1, every row", f"{text['stage2'][1]}. Leans negative"),
                      ("pass2", "route", "Pass 2, the rows that are left", f"{text['stage2'][2]}. Leans positive"),
                      ("uncertain", "route", "Uncertain", "No pass took the row. It goes on like the others")]
    # which stages a row is scored with, and which the choice of Stage 3 reads while fitting, from PR 47's graph
    lock, _, _ = PL.CHOICE[arm]
    kinds = {k: f"stage{n}" for n, k in enumerate(G.REQUEST_PRODUCERS[arm], 1)}
    own = lambda kind: kinds.get(kind) or f"stage{PL._stage_of(arm, 'x.' + kind)[-1]}"
    reads = [own(n.split(".")[1]) for n in PL._reads(config, G.build("excluded_block"))[f"outer_0.{lock}"] if not n.endswith(("stage3_block", "pool"))]
    used = [n for n in (1, 2, 3) if not (off and n == 2)]
    flows = [(a, f"features{n}", "", "scoring") for a in ("row", "history") for n in used]
    flows += [(f"features{n}", s, "", "scoring") for n, s in enumerate(kinds.values(), 1) if n in used]
    carries = dict(stage1="probability", stage2="uncertain for every row" if off else "route and score", stage3="probability")
    flows += [(s, "stage4", carries[s], "scoring") for s in kinds.values()]
    flows += [(s, "stage3", f"chooses {CHOOSES[arm]}", "fitting only") for s in sorted(reads) if not (off and s == "stage2")]
    flows += [("stage4", "native", "", "scoring"), ("native", "policy", "call" if native else f"call and {policy.get('ordering', 'score')}", "decision"),
              ("policy", "action", "", "decision")]
    return (pd.DataFrame(parts, columns=["part", "kind", "name", "text"]), pd.DataFrame(flows, columns=["source", "target", "carries", "when"]))


def architecture(what: Union[str, Any]) -> Exhibit:
    """The diagram of an arm, or of a configuration with its own policy or without a router. It opens no model and reads no customer."""
    from ..configuration import WorkbenchConfig
    config = WorkbenchConfig.reference(what) if isinstance(what, str) else getattr(what, "config", what)
    need(isinstance(config, WorkbenchConfig), "pass an arm, a configuration or an experiment")
    parts, flows = describe(config)
    name = S.NAME[config.arm]
    fixed = not len(flows[flows.when == "fitting only"])
    return Exhibit(
        "architecture", f"{name}: how the cascade is put together",
        Scope(config.title, "every row takes this way", "drawn from the description of the "
              "implementation, and no model was opened", ""),
        dict(
            parts=Table(parts, (Column("name", "Part"), Column("text", "What it is")), "Parts"),
            flows=Table(flows, (Column("source", "From"), Column("target", "To"), Column("carries", "Carries"), Column("when", "When")),
                        "What flows between them")), draw=partial(draw, arm=config.arm), shown=[], notes=[
                            "Stages 1, 2 and 3 score every row, each from features of its own. No row leaves early, whatever its route. " +
                            ("The Stage 3 choice is fixed here, so nothing reads Stages 1 and 2 for it." if fixed else
                             f"Dashed: read only while Stage 3 is fitted, to choose its {CHOOSES[config.arm]}, on fitting rows and out of fold."),
                            "Uncertain is a route of Stage 2. Only the decision policy can make a row abstain."
                        ])


# =========================================================================== drawing
#: The place of each part: left, bottom, width and height on a field of 112 by 58.
PLACES = frozen(dict(row=(0, 37, 15.5, 11), history=(0, 14, 15.5, 17), features1=(20.5, 46, 14, 9), features2=(20.5, 23.8, 14, 9),
                     features3=(20.5, 1.5, 14, 9), stage1=(42, 44.5, 27, 12), stage2=(42, 14.6, 27, 27.4), stage3=(42, 0, 27, 12), stage4=(79, 17.5, 17, 23),
                     native=(99.5, 41.5, 12.5, 11), policy=(99.5, 23.5, 12.5, 13), action=(99.5, 7.5, 12.5, 11), pass1=(43.2, 30.1, 24.6, 6.7),
                     pass2=(43.2, 22.9, 24.6, 6.7), uncertain=(43.2, 15.7, 24.6, 6.7)))
FIELD = (112, 58)


def _box(ax, at, face, edge, line=1.2, dashes="-") -> None:
    from matplotlib.patches import FancyBboxPatch
    x, y, w, h = at
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", facecolor=face, edgecolor=edge, linewidth=line, linestyle=dashes, zorder=2))


def _words(ax, at, head: str, body: str, ink: str, size: float = 8., wide: float = 1.) -> None:
    """A heading and wrapped lines in the middle of a box."""
    x, y, w, h = at
    fit = max(10, int(w * 1.52 * wide * 8 / size))
    lines = [line for part in body.split(". ") if part for line in textwrap.wrap(part, fit)] if body else []
    step = size * .235
    top = y + h / 2 + step * len(lines) / 2
    ax.text(x + w / 2, top, head, ha="center", va="center", fontsize=size + .9, fontweight="bold", color=ink, zorder=3)
    for i, line in enumerate(lines, 1):
        ax.text(x + w / 2, top - i * step, line, ha="center", va="center", fontsize=size, color=ink, zorder=3)


def draw(f: Mapping[str, pd.DataFrame], arm: str) -> Any:
    parts, flows, colour = f["parts"].set_index("part"), f["flows"], S.ARM[arm]
    fig, ax = S.canvas(6.1, width=11.6)
    ax.set_xlim(-.6, FIELD[0] + .6)
    ax.set_ylim(-1.2, FIELD[1] + 2.6)
    ax.axis("off")
    ink = S.on(colour)
    for name, p in parts.iterrows():
        at = PLACES[name]
        if p.kind == "route":
            tint = S.ROUTES[name]
            _box(ax, at, tint, S.PAPER, .8)
            _words(ax, at, p["name"], p.text, S.on(tint), 7.2, 1.12)
        elif name == "stage2" and p.kind == "model":
            _box(ax, at, S.PAPER, colour, 1.8)
            ax.text(at[0] + at[2] / 2, at[1] + at[3] - 1.7, "Stage 2", ha="center", va="center", fontsize=8.9, fontweight="bold", zorder=3)
            ax.text(at[0] + at[2] / 2, at[1] + at[3] - 3.7, p.text, ha="center", va="center", fontsize=7.8, zorder=3)
        elif p.kind == "model":
            _box(ax, at, colour if name == "stage4" else S.PAPER, colour, 1.8)
            _words(ax, at, p["name"], p.text, ink if name == "stage4" else S.INK)
        elif p.kind == "left out":
            _box(ax, at, S.PAPER, S.REFERENCE, 1.4, (0, (4, 3)))
            _words(ax, at, p["name"], p.text, S.MUTED)
        elif p.kind == "policy":
            _box(ax, at, S.PAPER, S.ABSTAIN, 1.5, (0, (5, 2.5)))
            _words(ax, at, p["name"], p.text, S.INK)
        else:
            _box(ax, at, S.SHADE if p.kind in ("data", "features") else S.PAPER, S.REFERENCE if p.kind != "decision" else S.INK)
            _words(ax, at, p["name"], p.text, S.INK)
    for title, x in (("What is known", 7.7), ("Features", 27.5), ("Stages 1 to 3, side by side", 55.5), ("Arbiter", 87.5), ("Decision", 105.7)):
        ax.text(x, FIELD[1] + 1.6, title, ha="center", va="center", fontsize=8.4, color=S.MUTED)
    fitting: List[str] = []
    for r in flows.itertuples():
        if r.when == "fitting only":
            fitting.append(r.source)
        elif r.source not in ("row", "history"):
            _flow(ax, r.source, r.target, r.carries, r.when, colour)
    _gathered(ax, sorted(flows.target[flows.source == "row"]))
    if fitting:
        _fitting(ax, fitting, flows.carries[flows.when == "fitting only"].iloc[0])
    return fig


def _arrow(ax, a, b, colour=S.MUTED, dashes="-", line=1.25, head=True) -> None:
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(
        FancyArrowPatch(a, b, arrowstyle="-|>" if head else "-", mutation_scale=9, color=colour, linewidth=line, linestyle=dashes, shrinkA=0, shrinkB=0,
                        zorder=1))


def _flow(ax, a: str, b: str, carries: str, when: str, colour: str) -> None:
    (x, y, w, h), (u, v, p, q) = PLACES[a], PLACES[b]
    line = dict(colour=S.ABSTAIN if when == "decision" else S.INK, dashes=(0, (5, 2.5)) if when == "decision" else "-")
    if a in ("native", "policy"):                                    # downwards
        _arrow(ax, (x + w / 2, y), (u + p / 2, v + q), **line)
        if carries:
            ax.text(x + w / 2 + .7, (y + v + q) / 2, "\n".join(textwrap.wrap(carries, 9)), fontsize=7.4, color=S.MUTED, va="center", ha="left")
        return
    if b == "stage4":                                                # three channels into one box
        at = dict(stage1=v + q - 3.5, stage2=v + q / 2, stage3=v + 3.5)[a]
        start = (x + w, y + h / 2)
        if a == "stage2":
            _arrow(ax, start, (u, start[1]), **line)
            at = start[1]
        else:
            turn = 76.4
            _arrow(ax, start, (turn, start[1]), head=False, **line)
            _arrow(ax, (turn, start[1]), (turn, at), head=False, **line)
            _arrow(ax, (turn, at), (u, at), **line)
        for i, word in enumerate(textwrap.wrap(carries, 12)[::-1]):
            ax.text(x + w + .7, start[1] + .9 + 1.9 * i, word, fontsize=7.4, color=S.MUTED, va="bottom", ha="left")
        return
    if a == "stage4":
        _arrow(ax, (x + w, v + q / 2 if y <= v + q / 2 <= y + h else y + h - 2.5), (u, v + q / 2 if y <= v + q / 2 <= y + h else y + h - 2.5), **line) if (
            v <= y + h - 2.5 <= v + q) else _bent(ax, (x + w / 2, y + h), (u, v + q / 2), line)
        return
    _arrow(ax, (x + w, y + h / 2), (u, y + h / 2), **line)


def _bent(ax, a, b, line) -> None:
    """Up, then to the right."""
    _arrow(ax, a, (a[0], b[1]), head=False, **line)
    _arrow(ax, (a[0], b[1]), b, **line)


def _gathered(ax, targets) -> None:
    """The row and its history feed all three feature sets, over one common line."""
    turn = 18.
    for a in ("row", "history"):
        x, y, w, h = PLACES[a]
        _arrow(ax, (x + w, y + h / 2), (turn, y + h / 2), S.INK, head=False)
    ends = [PLACES[t][1] + PLACES[t][3] / 2 for t in targets]
    _arrow(ax, (turn, min(ends)), (turn, max(ends)), S.INK, head=False)
    for t, y in zip(targets, ends):
        _arrow(ax, (turn, y), (PLACES[t][0], y), S.INK)


def _fitting(ax, sources, carries: str) -> None:
    """Dashed, along the left side of the three stages: what the choice of Stage 3 reads while it is fitted."""
    turn, three, look = 38.6, PLACES["stage3"], dict(colour=S.MUTED, dashes=(0, (3, 2.2)), line=1.2)
    for s in sources:
        x, y, w, h = PLACES[s]
        _arrow(ax, (x, y + 2.6), (turn, y + 2.6), head=False, **look)
    at, top = three[1] + three[3] - 2.4, max(PLACES[s][1] + 2.6 for s in sources)
    _arrow(ax, (turn, top), (turn, at), head=False, **look)
    _arrow(ax, (turn, at), (three[0], at), **look)
    ax.text(turn - .6, 16.2, "\n".join(["while fitting:", *textwrap.wrap(carries, 11)]), fontsize=7.2, color=S.MUTED, ha="right", va="center", linespacing=1.3)
