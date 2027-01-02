"""The exhibits about the two stages of GLASS that are sums of terms: the regression of Stage 1, and the Explainable Boosting Machine of Stage 3.

Everything is read from the fitted models themselves: coefficients, the curve that the EBM has learned for each feature, the table that it has learned for a
pair. Two things are easily mixed up. A curve and its size say what the **model** has learned, for all customers. What a term adds for **one** customer is one
point of its curve, and ``contributions`` shows that."""
from __future__ import annotations

from functools import partial
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..views import listed
from . import measures as D
from . import panels, style
from .exhibit import Exhibit, Table, need
from .inputs import FEATURES

#: The three designs that PR 47 compared for the EBM (``corrected_cascade.stage3.designs``).
DESIGNS = MappingProxyType(dict(zero="13 features, no pair", campaign="13 features and 1 pair", fixed_two="13 features and 2 pairs"))
MOST = 6                                                             # so many curves are drawn if nobody names any


def _glass(run) -> None:
    need(run.arm == "glass", "the network and the trees of OPAQUE have no terms of their own. network() and mean_contributions() show them")


# =========================================================================== Stage 1
def regression(run, fold: int) -> Exhibit:
    """The regression of a fold as it was fitted: how each feature is scaled, its coefficient, the intercept, the sigmoid map behind it, and the cut. Beside it
    the regressions of the other folds."""
    _glass(run)
    folds, lines = [], []
    for k in run.folds:
        s = run.models(k)[0]
        coef, m = np.asarray(s.model.coef_, float)[0], s.calibrated_model.calibrator
        folds.append(dict(fold=k, rows=run.fitting_rows(k), base=float(np.asarray(s.model.intercept_, float).ravel()[0]), **{
            n: float(c) for n, c in zip(s.feature_names, coef)}, a=float(m.a_), b=float(m.b_), cut=float(s.optimal_threshold)))
        if k == fold:
            lines = [dict(feature=n, says=FEATURES[n][0], mean=float(mean), spread=float(spread), coefficient=float(c), odds=float(np.exp(c)))
                     for n, mean, spread, c in zip(s.feature_names, s.scaler.mean_, s.scaler.scale_, coef)]
    names, folds = [v["feature"] for v in lines], pd.DataFrame(folds)
    here = folds[folds.fold == fold].iloc[0]
    from scipy.special import expit, logit
    turn = float(-(logit(here.cut) + here.b) / here.a) if here.a and 0 < here.cut < 1 else D.NAN
    wide = 4 * float(np.sqrt(sum(v["coefficient"] ** 2 for v in lines))) or 1.
    grid = np.linspace(here.base - wide, here.base + wide, 121)
    curve = pd.DataFrame(dict(sum=grid, probability=np.clip(expit(-(here.a * grid + here.b)), 0., 1.), own=expit(grid)))
    weighted = run.models(fold)[0].model.class_weight == "balanced"
    return Exhibit(
        "regression", f"GLASS, Stage 1: the regression of fold {fold}", run.scope("read from the stored model", fold=fold),
        dict(
            coefficients=Table(pd.DataFrame(lines), (("feature", "Feature"), ("mean", "Mean", "value"), ("spread", "Spread", "value"),
                                                     ("coefficient", "Coefficient", "signed"), ("odds", "Times the odds", "value")),
                               "One spread more of a feature adds its coefficient, in log-odds"), folds=Table(
                                   folds, [("fold", "Fold", "count"), ("rows", "Learned on", "count"),
                                           ("base", "Intercept", "signed"), *[(n, n, "signed") for n in names], ("a", "Map: a", "value"),
                                           ("b", "Map: b", "value"), ("cut", "Cut", "value")], "Every fold"), map=Table(curve), turn=Table(
                                               pd.DataFrame([dict(cut=float(here.cut), sum=turn)]))), draw=partial(_regression, fold=fold),
        shown=["coefficients", "folds"], notes=[
            "Each feature is scaled first: minus the mean, divided by the spread, both over the fitting rows. The linear predictor is the intercept plus "
            "coefficient x scaled feature, summed over the features.",
            "Its map: probability = 1 / (1 + exp(a x linear predictor + b)). It was fitted on scores of the fitting rows that were made out of fold." +
            (" The model learned with class weights, so the dashed curve, its own logistic function, is no probability. The map puts that right."
             if weighted else "")
        ])


def _regression(f: Mapping[str, pd.DataFrame], fold: int) -> Any:
    c, folds, curve, turn = f["coefficients"], f["folds"], f["map"], f["turn"].iloc[0]
    fig, (left, right) = style.canvas(2.9, 1, 2, width_ratios=[1.35, 1])
    left.barh(range(len(c)), c.coefficient, height=.5, color=[style.POSITIVE if v > 0 else style.NEGATIVE for v in c.coefficient])
    most = max(1e-6, float(np.abs(folds[list(c.feature)].to_numpy()).max()))
    for i, n in enumerate(c.feature):
        others = folds[folds.fold != fold][n]
        left.plot(others, [i] * len(others), "o", ms=5, color=style.PAPER, mec=style.INK, mew=1., zorder=3)
        left.text(most * 1.62, i, f"{c.coefficient[i]:+.3f}", va="center", ha="right", fontsize=8)
    left.axvline(0, color=style.INK, linewidth=1)
    style.axis(left, f"Coefficient, in log-odds. Bar: fold {fold}. Dots: other folds", "", "What one spread more adds", grid="x")
    left.set_xlim(-most * 1.15, most * 1.65)
    panels._names(left, [n.replace("_by_", "\nby_") for n in c.feature])
    left.tick_params(axis="y", labelsize=7.6)
    right.plot(curve["sum"], curve.own, color=style.REFERENCE, linewidth=1.3, linestyle=(0, (5, 3)), label="logistic function")
    right.plot(curve["sum"], curve.probability, color=style.STAGES["glass"][2], linewidth=2, label="after the sigmoid map")
    right.axhline(turn.cut, color=style.INK, linewidth=1.1, linestyle=(0, (2, 2)), label=f"cut {turn.cut:.3g}")
    if turn["sum"] == turn["sum"] and curve["sum"].min() <= turn["sum"] <= curve["sum"].max():
        right.plot(turn["sum"], turn.cut, "o", ms=7, color=style.STAGES["glass"][2], mec=style.PAPER, mew=1.2, zorder=4)
    style.axis(right, "Linear predictor, in log-odds", "Probability", "From the sum to the probability")
    right.set_ylim(0, min(1., max(.3, float(curve[["own", "probability"]].to_numpy().max()) * 1.08)))
    panels._legend(right, "upper left")
    return fig


# =========================================================================== Stage 3: what the EBM has learned
class Term(NamedTuple):
    """One term of a fitted EBM as it scores. ``edges`` are the limits of its bins, one list for each feature it reads, and ``adds`` what each bin adds."""
    name: str
    features: Tuple[str, ...]
    edges: Tuple[np.ndarray, ...]
    adds: np.ndarray
    spread: Optional[np.ndarray]


def learned(model: Any) -> List[Term]:
    """The terms of a fitted EBM, from the explanation that it gives of itself (``explain_global``). Nothing is fitted for it."""
    told, out = model.explain_global(), []
    for i, of in enumerate(model.term_features_):
        d = told.data(i)
        names = tuple(str(model.feature_names_in_[j]) for j in of)
        if len(of) == 1:
            high = d.get("upper_bounds")
            adds = np.asarray(d["scores"], float)
            out.append(Term(str(model.term_names_[i]), names, (np.asarray(d["names"]),), adds, None if high is None else np.asarray(high, float) - adds))
        else:
            out.append(
                Term(str(model.term_names_[i]), names, (np.asarray(d["left_names"]), np.asarray(d["right_names"])), np.asarray(d["scores"], float), None))
    return out


def _bin(edges: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The bin of each value. A bin holds its lower limit, and values beyond the ends belong to the outermost bins, as when the model scores."""
    return np.searchsorted(np.asarray(edges, float)[1:-1], values, side="right")


def _checked(term: Term, inputs: pd.DataFrame, given: np.ndarray) -> np.ndarray:
    """The bins of the scored rows, after a look at whether the drawn curve gives each row what the model gave it."""
    at = tuple(_bin(e, inputs[f].to_numpy(float)) for e, f in zip(term.edges, term.features))
    need(np.abs(term.adds[at] - given).max(initial=0.) <= 1e-9, f"{term.name}: the curve does not give the rows what the model gave them, so it is not shown")
    return at if len(at) > 1 else at[0]


def importance(run) -> Exhibit:
    """How large each term of the EBM is: over the fitting rows, as the model states it, and over the rows that this run has scored. It describes the models
    and not a customer."""
    _glass(run)
    sizes: Dict[str, Dict[str, Any]] = {}
    for k in run.folds:
        model, here = run.models(k)[2].serving.model, run.terms(3, k)
        for name, of, size in zip(map(str, model.term_names_), model.term_features_, model.term_importances()):
            s = sizes.setdefault(name, dict(kind="feature" if len(of) == 1 else "pair", fitting=[], sums=0., up=0, rows=0, low=[], high=[]))
            v = here[name].to_numpy()
            s["fitting"].append(float(size))
            s.update(sums=s["sums"] + float(np.abs(v).sum()), up=s["up"] + int((v > 0).sum()), rows=s["rows"] + len(v))
            s["low"].append(float(v.min()))
            s["high"].append(float(v.max()))
    lines = pd.DataFrame([dict(term=n, kind=s["kind"], folds=len(s["fitting"]), here=s["sums"] / s["rows"], fitting=float(np.mean(s["fitting"])), least=min(
        s["fitting"]), most=max(s["fitting"]), raises=D.ratio(s["up"], s["rows"]), lowest=min(s["low"]), highest=max(s["high"])) for n, s in sizes.items()])
    lines = lines.sort_values(["here", "term"], ascending=[False, True], kind="stable").reset_index(drop=True)
    pairs, some = lines[lines.kind == "pair"], bool(lines.folds.min() < len(run.folds))
    said = "No fold has a pair of features: the design without pairs was good enough on its fitting rows (choices(run, 3))." if not len(pairs) else (
        f"{listed(list(pairs.term))}: a term for two features together, beside the terms that each of them has alone.")
    return Exhibit(
        "importance", "GLASS, Stage 3: how large the terms of the EBM are", run.scope(),
        dict(terms=Table(lines, [("term", "Term"), ("kind", "Of a"), ("here", "Mean size here", "score"), (
            "fitting", "On fitting rows", "score"), ("raises", "Raises the sum",
                                                     "share"), ("lowest", "Adds from",
                                                                "signed"), ("highest", "to",
                                                                            "signed"), *[("folds", "Folds that have it", "count")] * some], "Every term")),
        draw=_importance, shown=["terms"], notes=[
            "Mean size: what a term adds on average, without the sign, in log-odds. Here: over the rows that were scored. On fitting rows: as the model "
            "states it itself, with its class weights, averaged over the folds.", said,
            "A large term moves many scores. Whether the model would be worse without it is another question, and not answered here."
        ])


def _importance(f: Mapping[str, pd.DataFrame]) -> Any:
    t = f["terms"]
    fig, ax = style.canvas(.6 + .26 * max(len(t), 6))
    ax.barh(range(len(t)), t.here, height=.6, color=style.STAGES["glass"][1])
    ax.hlines(range(len(t)), t.least, t.most, color=style.INK, linewidth=1.3)
    ax.plot(t.fitting, range(len(t)), "o", ms=5.5, color=style.PAPER, mec=style.INK, mew=1.3)
    most = float(max(t.here.max(), t.most.max(), 1e-6))
    for i, v in enumerate(t.here):
        ax.text(max(v, t.most[i]) + most * .012, i, f"{v:.3f}", va="center", fontsize=7.6)
    style.axis(ax, "Mean size, in log-odds. Bar: rows scored here. Dot: fitting rows, with the span of the folds", "", "", grid="x")
    ax.set_xlim(0, most * 1.12)
    panels._names(ax, [n.replace(" & ", "\n& ") for n in t.term])
    ax.tick_params(axis="y", labelsize=7.6)
    return fig


def shapes(run, fold: int, terms: Optional[Sequence[str]] = None) -> Exhibit:
    """The curves that the EBM of a fold has learned: what every value of a feature adds, with the spread over its bags and the rows scored here. Without
    ``terms`` the largest ones, and every pair that the model has. Each curve was checked against what the model gave these rows."""
    _glass(run)
    model, inputs, given = run.models(fold)[2].serving.model, run.frame(3, fold), run.terms(3, fold)
    known = {t.name: t for t in learned(model)}
    if terms is None:
        size = given.abs().mean()
        single = sorted((n for n, t in known.items() if len(t.features) == 1), key=lambda n: (-size[n], n))
        terms = [*single[:MOST], *(n for n, t in known.items() if len(t.features) == 2)]
    lost = [n for n in terms if n not in known]
    need(not lost, f"{listed(lost)}: this model has no such term. It has {listed(known)}")
    curves, tables = [], []
    for n in terms:
        t = known[n]
        at = _checked(t, inputs, given[n].to_numpy())
        if len(t.features) == 1:
            e = np.asarray(t.edges[0], float)
            curves.append(pd.DataFrame(dict(term=n, low=e[:-1], high=e[1:], adds=t.adds, spread=np.nan if t.spread is None else t.spread, rows=np.bincount(
                at, minlength=len(t.adds)))))
        else:
            (left, right), rows = (np.asarray(e, float) for e in t.edges), np.zeros(t.adds.shape, int)
            np.add.at(rows, at, 1)
            a, b = np.indices(t.adds.shape)
            tables.append(
                pd.DataFrame(
                    dict(term=n, one=t.features[0], other=t.features[1], one_low=left[a.ravel()], one_high=left[a.ravel() + 1], other_low=right[b.ravel()],
                         other_high=right[b.ravel() + 1], adds=t.adds.ravel(), rows=rows.ravel())))
    curves = pd.concat(curves) if curves else pd.DataFrame(columns=["term", "low", "high", "adds", "spread", "rows"])
    pairs = pd.concat(tables) if tables else pd.DataFrame(columns=["term", "one", "other", "one_low", "one_high", "other_low", "other_high", "adds", "rows"])
    has = sum(len(t.features) == 2 for t in known.values())
    return Exhibit(
        "shapes", f"GLASS, Stage 3: what the EBM of fold {fold} has learned",
        run.scope("read from the stored model, with the rows that were scored", fold=fold),
        dict(
            curves=Table(curves, (("term", "Term"), ("low", "From", "value"), ("high", "to", "value"), ("adds", "Adds", "signed"),
                                  ("spread", "Spread of its bags", "value"), ("rows", "Rows here", "count")), "Every bin of the curves"),
            pairs=Table(pairs, (("term", "Pair"), ("one_low", "From", "value"), ("one_high", "to", "value"), ("other_low", "and from", "value"),
                                ("other_high", "to", "value"), ("adds", "Adds", "signed"), ("rows", "Rows here", "count")), "Every cell of the pairs")),
        draw=_shapes, shown=[], notes=[
            "Every value of a feature adds what its curve says, in log-odds, whatever the other features are. Shaded: one spread over the bags that the model "
            "was averaged from. Bars below: rows scored here. Where there are few, the curve says little.",
            "The model has no pair, so its score is the sum of 13 such curves and the intercept."
            if not has else f"The model has {has} pair{'s' * (has > 1)}. A cell adds to what both curves of its features say already.",
            f"{listed(terms)} of {len(known)} terms. shapes(run, fold, [names]) draws others, and only(\"curves\") has the numbers."
        ])


def _shapes(f: Mapping[str, pd.DataFrame]) -> Any:
    curves, pairs = list(f["curves"].groupby("term", sort=False)), list(f["pairs"].groupby("term", sort=False))
    many = len(curves) + len(pairs)
    cols = min(3, many)
    fig, axes = style.canvas(2.15 * -(-many // cols) + .2, -(-many // cols), cols, squeeze=False)
    flat = list(axes.flat)
    reach = max((float(np.nanmax(np.abs(c.adds) + c.spread.fillna(0))) for _, c in curves), default=1.)
    for ax, (name, c) in zip(flat, curves):
        edges = np.r_[c.low, c.high.iloc[-1:]]
        spread = c.spread.fillna(0).to_numpy()
        ax.stairs(c.adds + spread, edges, baseline=c.adds - spread, fill=True, color=style.STAGES["glass"][0], alpha=.45, linewidth=0)
        ax.stairs(c.adds, edges, baseline=None, color=style.STAGES["glass"][2], linewidth=1.8)
        ax.axhline(0, color=style.MUTED, linewidth=.9)
        most = max(int(c.rows.max()), 1)
        floor = -reach * 1.42
        ax.bar((c.low + c.high) / 2, c.rows / most * reach * .3, width=(c.high - c.low), bottom=floor, color=style.REFERENCE, alpha=.55, linewidth=0)
        style.axis(ax, "", "", name, grid="y")
        ax.set_ylim(floor, reach * 1.12)
        ax.set_xlim(edges[0], edges[-1])
        ax.locator_params(axis="x", nbins=5)
        ax.locator_params(axis="y", nbins=5)
        ax.title.set_fontsize(8.2)
    for ax, (name, p) in zip(flat[len(curves):], pairs):
        one, other = p.one.iloc[0], p.other.iloc[0]
        left, right = np.unique(np.r_[p.one_low, p.one_high]), np.unique(np.r_[p.other_low, p.other_high])
        cells = p["adds"].to_numpy().reshape(len(left) - 1, len(right) - 1)
        most = max(float(np.abs(cells).max()), 1e-9)
        mesh = ax.pcolormesh(np.arange(len(left)), np.arange(len(right)), cells.T, cmap=_diverging(), vmin=-most, vmax=most, edgecolors=style.PAPER,
                             linewidth=.6)
        for limits, of in ((left, ax.xaxis), (right, ax.yaxis)):
            keep = range(0, len(limits), max(1, -(-len(limits) // 5)))
            of.set_ticks(list(keep), [f"{limits[i]:.3g}" for i in keep])
        style.axis(ax, one, other, "Pair", grid="")
        ax.title.set_fontsize(8.2)
        ax.xaxis.label.set_fontsize(7.4)
        ax.yaxis.label.set_fontsize(7.4)
        bar = fig.colorbar(mesh, ax=ax, fraction=.05, pad=.02)
        bar.ax.tick_params(labelsize=7)
        bar.outline.set_visible(False)
    for ax in flat[many:]:
        ax.axis("off")
    for i in range(0, len(curves), cols):
        flat[i].set_ylabel("Adds, in log-odds")
    return fig


def _diverging() -> Any:
    """From the colour of a negative call over a neutral grey to that of a positive one."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("workbench", [style.NEGATIVE, "#f0efec", style.POSITIVE])
