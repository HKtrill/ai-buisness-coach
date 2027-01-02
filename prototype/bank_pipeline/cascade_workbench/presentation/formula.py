"""The exhibits about Stage 4 of GLASS: the weighted formula, how the votes fall, whom the native call overrules, and the boundary at a margin of 0.

**The formula in one line.** Each voter that has a vote adds its weight times the distance of its estimate from the point where it changes sides:

    margin = w1 (p1 - t1) + w3 (p3 - t3) + w2 (r - b)          the call is positive if the margin is above 0, and negative at 0 and below

``p1`` and ``p3`` are the calibrated probabilities of Stages 1 and 3 with the cuts ``t1`` and ``t3`` of the formula, which are not the cuts of the stages.
``r`` is the share of subscribers behind the rule that took the row, and ``b`` the base rate of the router's fitting rows. The router counts only on the side
of its route: a Pass 1 rule with more subscribers than the base rate adds 0, and so does a Pass 2 rule with fewer. The weights of the voters that have a vote
add up to 1."""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..replay_steps import VOTERS as KEYS
from . import measures as D
from . import panels, style
from .evidence import ACTIONS, ROUTES
from .exhibit import Exhibit, Table, need
from .rules import solved, solved_fold

SAYS = MappingProxyType({1: "yes", 0: "no", -1: "no vote"})
SHORT = MappingProxyType(dict(lr="Stage 1", ebm="Stage 3", router="Router"))
#: What the formula reads, where it comes from, and what it does with it.
READS = (("Stage 1 probability", "Stage 1", "the regression after its sigmoid map",
          "votes yes at or above the first cut of the formula. Its distance from the cut is "
          "its confidence"), ("Stage 3 probability", "Stage 3", "the EBM after its isotonic map",
                              "votes yes at or above the second cut of the formula, in the same way"),
         ("Route", "Stage 2", "Pass 1, Pass 2 or uncertain", "Pass 1 votes no, Pass 2 votes yes, and an uncertain row gets no vote of the router"),
         ("Router score", "Stage 2", "the rule's share right, on a scale around the base rate",
          "read back as the share of subscribers behind the rule"), ("Base rate", "Stage 2", "share of subscribers among the fitting rows of the router",
                                                                     "the point from which the router counts: a rule at the base rate says "
                                                                     "nothing"))


def _glass(run) -> None:
    need(run.arm == "glass", "Stage 4 of OPAQUE is a set of boosted trees and no formula. meta_features() and choices(run, 4) show it")


# =========================================================================== the formula itself
def formula(run, fold: int) -> Exhibit:
    """What the formula reads, its cuts and weights in every fold, and how an estimate becomes a part of the margin in one of them."""
    _glass(run)
    facts, folds = {s["step"]: s["facts"] for s in run.x.stage(4).data["steps"]}, []
    for k in run.folds:
        model, w = run.models(k)[3], run.models(k)[3]["weights"]
        two = w["lr"] + w["ebm"]
        folds.append(
            dict(fold=k, rows=(facts.get(f"stage4.fold{k}") or {}).get("rows"), t1=float(model["lr"]), t3=float(model["ebm"]), base=float(
                run.models(k)[1].router.training_base_rate), w1=float(w["lr"]), w3=float(w["ebm"]), w2=float(w["glass"]), alone1=float(w["lr"] / two),
                 alone3=float(w["ebm"] / two), own1=run.cuts(k)["stage1"], own3=run.cuts(k)["stage3"]))
    folds = pd.DataFrame(folds)
    here = folds[folds.fold == fold].iloc[0]
    rules = pd.DataFrame([dict(number=r.number, step=r.step, estimate=1 - r.right if r.step == "pass1" else r.right) for r in run.rules(fold)])
    distance = rules.estimate - here.base
    rules["adds"] = here.w2 * np.where(rules.step == "pass1", np.minimum(distance, 0), np.maximum(distance, 0))
    p = run.config.values("stage4")
    return Exhibit(
        "formula", f"GLASS, Stage 4: the formula of fold {fold}", run.scope("read from the stored models", fold=fold),
        dict(
            folds=Table(folds,
                        (("fold", "Fold", "count"), ("rows", "Learned on", "count"), ("t1", "Cut, Stage 1", "value"), ("t3", "Cut, Stage 3", "value"),
                         ("base", "Base rate", "value"), ("w1", "Weight, Stage 1", "value"), ("w3", "Stage 3", "value"), ("w2", "Router", "value"),
                         ("alone1", "Without the router: Stage 1", "value"), ("alone3", "Stage 3", "value")), "Cuts and weights of every fold"),
            reads=Table(pd.DataFrame(READS, columns=["input", "stage", "what", "use"]),
                        (("input", "It reads"), ("stage", "From"), ("what", "Which is"), ("use", "And uses it so")), "What it reads"), rules=Table(rules)),
        draw=lambda f: _formula(f, fold), shown=["reads", "folds"], notes=[
            "Margin: the sum of weight x (estimate - cut), and for the router weight x (share of subscribers behind its rule - base rate), counted on the "
            "side of its route alone. Above 0 the call is positive. At 0 and below it is negative.",
            f"The two cuts are the formula's own: each is the highest one at which the stage alone finds {p['target_recall']:.0%} of the subscribers among "
            "the fitting rows. The stages make their own calls at other cuts, and the formula does not read those calls.",
            f"The weights: {p['alpha']:.0%} from how close each voter's estimates are to what happened (Brier score), {1 - p['alpha']:.0%} from how often its "
            "votes are right. Where the router has no vote, the other two share all the weight. All of it was learned on fitting "
            "rows.", *solved_fold(run, fold)
        ])


def _formula(f: Mapping[str, pd.DataFrame], fold: int) -> Any:
    here, rules = f["folds"].set_index("fold").loc[fold], f["rules"]
    fig, (left, right) = style.canvas(3.2, 1, 2, width_ratios=[1.9, 1])
    x, looks = np.linspace(0, .6, 61), (("Stage 1", here.t1, here.w1, here.alone1, style.STAGES["glass"][0]), ("Stage 3", here.t3, here.w3, here.alone3,
                                                                                                           style.STAGES["glass"][2]))
    for name, cut, weight, alone, colour in looks:
        left.plot(x, weight * (x - cut), color=colour, linewidth=2, label=f"{name}, weight {weight:.2f}, cut {cut:.3f}")
        left.plot(x, alone * (x - cut), color=colour, linewidth=1.2, linestyle=(0, (4, 2)), label=f"{name} without the router, {alone:.2f}")
    for step, name in (("pass1", "Pass 1"), ("pass2", "Pass 2")):
        r = rules[rules.step == step]
        left.plot(r.estimate, r["adds"], "D", ms=6.5, color=style.ROUTES[step], mec=style.INK, mew=.8, label=f"rules of {name}, weight {here.w2:.2f}",
                  zorder=4)
    left.axhline(0, color=style.INK, linewidth=1)
    left.plot([here.base] * 2, [-.011, .011], color=style.UNCERTAIN, linewidth=2.6, label=f"base rate of the router, {here.base:.3f}", zorder=5)
    style.axis(left, "Estimate of the voter: probability, or share of subscribers behind the rule", "Adds to the margin",
               "From an estimate to its part of the margin")
    panels._legend(left, "upper left", fontsize=7.2)
    left.set_ylim(1.15 * min(-.05, *(-w * t for _, t, *w_ in looks for w in w_[:2]), float(rules["adds"].min())), .36)
    right.set_xlim(0, 1)
    fig.draw_without_rendering()
    parts = (("the router votes", (here.w1, here.w3, here.w2)), ("no rule matches", (here.alone1, here.alone3, 0.)))
    colours = (style.STAGES["glass"][0], style.STAGES["glass"][2], style.UNCERTAIN)
    for i, (_, weights) in enumerate(parts):
        at = 0.
        for name, w, colour in zip(("Stage 1", "Stage 3", "Router"), weights, colours):
            if w:
                panels._part(right, i, at, w, colour, f"{name} {w:.2f}", f"{w:.2f}")
                at += w
    style.axis(right, "Share of the weight", "", "Who weighs how much", grid="")
    panels._names(right, [n.replace("router ", "router\n").replace("rule ", "rule\n") for n, _ in parts])
    return fig


# =========================================================================== how the votes fall
def _rows(run) -> pd.DataFrame:
    """Every scored row with its votes, the parts they add, the margin, its native call, what each stage would have said itself, and its label where
    allowed."""
    e, out = run.evidence(), []
    for k in run.folds:
        b, t, four, route = run.ballots(k), run.terms(4, k), run.output(4, k), run.output(2, k).stage2_decision
        out.append(
            pd.DataFrame(
                dict(fold=k, route=route.to_numpy(), margin=four["R.score"].to_numpy(), call=four["R.decision"].to_numpy(int),
                     **{f"vote_{v}": b[v, "vote"].to_numpy(int)
                        for v in KEYS}, **{f"adds_{v}": t[v].to_numpy()
                                           for v in KEYS}, own_lr=run.output(1, k).stage1_flag.to_numpy(int), own_ebm=run.output(
                                               3, k).stage3_flag.to_numpy(int)), index=b.index))
    out = pd.concat(out)
    need((out.index.to_numpy() == e.frame.row.to_numpy()).all(), "the votes are not in the order of the rows")
    out["own_router"] = out.vote_router
    return out if e.y is None else out.assign(subscribed=e.y)


def ballots(run) -> Exhibit:
    """How the three votes fall, and what the native call is then. Every row is in one line."""
    _glass(run)
    rows, check, lines = _rows(run), D.Check(), []
    known = "subscribed" in rows
    for votes, g in rows.groupby([f"vote_{v}" for v in KEYS], sort=True):
        yes, no = sum(v == 1 for v in votes), sum(v == 0 for v in votes)
        line = dict(**{v: SAYS[int(s)] for v, s in zip(KEYS, votes)}, rows=len(g), positive=int(g.call.sum()), negative=int((g.call == 0).sum()), margin=float(
            g.margin.mean()), split="one-voiced" if not (yes and no) else "split")
        lines.append(line if not known else dict(line, subscribers=int(g.subscribed.sum()), rate=D.ratio(int(g.subscribed.sum()), len(g))))
    lines = pd.DataFrame(lines).sort_values(["rows", *KEYS], ascending=[False, True, True, True], kind="stable").reset_index(drop=True)
    check("all rows, once", lines.rows, len(rows))
    check("the native calls", [lines.positive.sum(), lines.negative.sum()], len(rows))
    return Exhibit(
        "ballots", "GLASS, Stage 4: how the votes fall", run.scope(),
        dict(
            votes=Table(lines, [
                *((v, SHORT[v] + " votes") for v in KEYS), ("rows", "Rows", "count"), ("positive", "Native positive", "count"),
                ("negative", "Native negative", "count"), ("margin", "Mean margin", "signed"), *[("rate", "Subscribed", "share")] * known
            ], "Every combination of votes"), checks=Table(check.frame(), title="Sums")), draw=_ballots, shown=["votes"], notes=[
                "A majority does not decide. Weight and distance from the cut do, so one sure voter can outweigh two that are close to their cuts.",
                "A vote is about the cut of the formula, and not about the cut at which the stage makes its own call.", *solved(run)
            ])


def _ballots(f: Mapping[str, pd.DataFrame]) -> Any:
    v = f["votes"]
    fig, ax = style.canvas(.75 + .32 * max(len(v), 4))
    ax.set_xlim(0, float(max(v.rows.max(), 1)) * 1.16)
    style.axis(ax, "Rows", "", "", grid="x")
    style.counts(ax.xaxis)
    fig.draw_without_rendering()
    for i, r in enumerate(v.itertuples()):
        at = 0
        for n, colour in ((r.positive, style.POSITIVE), (r.negative, style.NEGATIVE)):
            if n:
                panels._part(ax, i, at, n, colour, f"{n:,}")
                at += n
        ax.text(r.rows + v.rows.max() * .01, i, f"{r.rows:,}", va="center", fontsize=7.8)
    panels._names(ax, [f"Stage 1 {r.lr}, Stage 3 {r.ebm}, router {r.router if r.router != 'no vote' else 'has none'}" for r in v.itertuples()])
    ax.tick_params(axis="y", labelsize=7.8)
    style.legend_below(
        fig, [style.swatch(style.POSITIVE, "native call positive", dashes=None),
              style.swatch(style.NEGATIVE, "native call negative", dashes=None)])
    return fig


# =========================================================================== whom the native call overrules
def overruled(run) -> Exhibit:
    """How often the native call is another one than what a stage says itself, and in how many rows the vote of the router tips it."""
    _glass(run)
    rows, check, lines, tips = _rows(run), D.Check(), [], []
    known = "subscribed" in rows
    names = dict(lr="Stage 1, its own call", router="Stage 2, what the route leans to", ebm="Stage 3, its own call")
    for v in ("lr", "router", "ebm"):
        own = rows[f"own_{v}"]
        has = own >= 0
        up, down = has & (own == 0) & (rows.call == 1), has & (own == 1) & (rows.call == 0)
        line = dict(stage=names[v], has=int(has.sum()), agrees=int((has & (own == rows.call)).sum()), up=int(up.sum()), down=int(down.sum()))
        check(f"{names[v]}", [line["agrees"], line["up"], line["down"]], line["has"])
        if known:
            line.update(up_right=int(rows.subscribed[up].sum()), down_right=int((rows.subscribed[down] == 0).sum()))
        lines.append(line)
    without = (rows.adds_lr + rows.adds_ebm > 0).astype(int)
    for route in ROUTES:
        at = rows.route == route
        up, down = at & (without == 0) & (rows.call == 1), at & (without == 1) & (rows.call == 0)
        line = dict(route=style.ROUTE_NAMES[route], rows=int(at.sum()), same=int((at & (without == rows.call)).sum()), up=int(up.sum()), down=int(down.sum()))
        check(f"rows on {style.ROUTE_NAMES[route]}", [line["same"], line["up"], line["down"]], line["rows"])
        if known:
            line.update(up_right=int(rows.subscribed[up].sum()), down_right=int((rows.subscribed[down] == 0).sum()))
        tips.append(line)
    need(tips[2]["up"] == tips[2]["down"] == 0, "the router has tipped a call on a row where it has no vote")
    right = [("up_right", "of which subscribed", "count")], [("down_right", "of which did not", "count")]
    head = lambda first: [*first, ("up", "Made positive", "count"), *right[0] * known, ("down", "Made negative", "count"), *right[1] * known]
    return Exhibit(
        "overruled", "GLASS, Stage 4: whom the native call overrules", run.scope(),
        dict(
            stages=Table(pd.DataFrame(lines),
                         head([("stage", "What it says"), ("has", "Rows with an opinion", "count"),
                               ("agrees", "The call agrees", "count")]), "Against each stage"), router=Table(
                                   pd.DataFrame(tips),
                                   head([("route", "Route"), ("rows", "Rows", "count"), ("same", "The same call without its vote", "count")]),
                                   "What the vote of the router tips"), checks=Table(check.frame(), title="Sums")), shown=["stages", "router"],
        notes=[
            "Own call: the stage at its own cut, which was chosen by its F2, where a missed subscriber counts more. The formula has cuts of its own, so a "
            "stage can say no and still vote yes.",
            "Without its vote: the other two votes alone, as in a row that no rule matches. Exact, because the weights of the two keep their proportion.",
            "This is what the formula does with the votes. It is no measure of what a stage is worth.", *solved(run)
        ])


# =========================================================================== the boundary
def boundary(run) -> Exhibit:
    """What happens at a margin of exactly 0: how many rows are there, how close the others come, and the sealed formula on a tie that was made for this."""
    _glass(run)
    from corrected_stage4 import step4a as S
    margins, calls = (np.concatenate([run.output(4, k)[c].to_numpy() for k in run.folds]) for c in ("R.score", "R.decision"))
    sides = (("above 0", margins > 0), ("exactly 0", margins == 0), ("below 0", margins < 0))
    lines = [
        dict(margin=name, call=ACTIONS[int(name == "above 0")], rows=int(at.sum()), as_said=int((calls[at] == int(name == "above 0")).sum()),
             closest=float(np.abs(margins[at]).min()) if at.any() else D.NAN) for name, at in sides
    ]
    need(all(v["rows"] == v["as_said"] for v in lines), "a native call does not follow from the sign of its margin")
    model = run.models(run.folds[0])[3]
    tie = pd.DataFrame(dict(stage1_proba=[model["lr"]], stage3_proba=[model["ebm"]], route=["uncertain"], router_score=[.1], router_base_rate=[.1]))
    made = S.pred.formula(model, tie, False)
    m, d, u, _ = S.formula_margin(made)
    trial = pd.DataFrame([("Both estimates", "exactly at their cuts, so both vote yes with a confidence of 0"), ("Router", "no rule matches, no vote"),
                          ("Margin", f"{float(m[0]):g}"), ("Native call", ACTIONS[int(d[0])]),
                          ("On PR 47's scale", f"{float(u[0]):g}, and positive begins above one half")], columns=["what", "value"])
    return Exhibit(
        "boundary", "GLASS, Stage 4: the boundary at 0", run.scope(),
        dict(
            sides=Table(pd.DataFrame(lines),
                        (("margin", "Margin"), ("call", "Native call"), ("rows", "Rows here", "count"), ("closest", "Closest to 0", "value")),
                        "The rows of this run"), tie=Table(trial, (("what", ""), ("value", "")), "A tie, made for this, through the sealed formula")),
        notes=[
            "GLASS calls a row positive only if its margin is above 0. A margin of 0 is a negative call. OPAQUE is the other way round: a score that is "
            "exactly at its cut is a positive call.",
            "PR 47 measures how sure a call is on a scale from 0 to 1, (1 + margin) / 2, from the boundary at one half. So the margin that a decision policy "
            "reads is half of the weighted margin."
        ])
