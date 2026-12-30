"""What each input adds to the raw margin of a boosted-tree model: XGBoost's own TreeSHAP values, checked before anybody sees them.

    found = attribution.explain(model, inputs)       # ``inputs``: the very table that the model scored
    found.values, found.bias                         # one column for each input, and what is left without any input
    found.margin, found.score                        # the raw margin of the model, and the score it makes of it
    attribution.by_stage(found)                      # the same for Stage 4, added up by the stage an input comes from

**What the numbers are.** The model adds one leaf value of every tree to a constant. That sum is the raw margin, on the log-odds scale. TreeSHAP divides it
among the inputs: the value of an input is what it adds on average, over all orders in which the inputs of this row could become known, where an unknown
input follows the training rows down each tree. The bias is the margin before anything is known. The method is XGBoost's own
(``Booster.predict(pred_contribs=True)``), so nothing is installed or fitted for it, and the model that is explained is the stored one.

**What they are not.** They are no cause, no independent value of an input, and no answer to what the model would do without it. Inputs that say the same
share their effect among them. That holds above all for the four router inputs of Stage 4, which come from one route.

**What is checked for every row** before a value is returned: that the model is an ordinary boosted-tree classifier with a logistic link, that it reads
these inputs in this order, that the values use the trees that its prediction uses, that they add up to its raw margin, and that the logistic function of
that margin is its score. A model for which one of this does not hold is refused. There is no other method to fall back on.

**How close is close enough.** XGBoost adds in 32-bit numbers, so the parts and the margin meet only up to rounding. The values of a row are shown if their
sum is within T x 2^-24 x (sum of the absolute parts) of the margin, for T trees (``criterion``). This is a rule for accepting numbers, and no proven bound of
the error. Its form follows how rounding grows in a sum. But the proven bound of such a sum has its addends in it, the leaf values of the trees, which can add
up to more than the parts. A bound that uses the parts alone is not derived here. The rule was tried out on made-up rows: over 25,600 of them, with the
registered parameters of Stage 3 and all twelve sets of Stage 4, the largest gap was 19% of it. For the logistic function the rule is 4 x 2^-24 (``LINK``),
of the same kind.

Four things are easily mixed up. The **criterion** above accepts contributions and nothing else. The **gap** is what was measured here, and ``diagnosis``
gives it beside the criterion. The **registered tolerances** of the reproduction gate say how close a fresh value of the cascade has to come to the stored one.
They are others, they do not know this one, and no value of a cascade passes a comparison because of it. And **two clean runs** of the notebook have to agree
exactly, on contributions and gaps too, without any tolerance."""
from __future__ import annotations

import json
import math
from types import MappingProxyType
from typing import Any, Dict, List, NamedTuple, Tuple

import numpy as np
import pandas as pd

from . import failures

UNIT = 2. ** -24                                                     # half a step between two 32-bit numbers just above 1
LINK = 4 * UNIT                                                      # the rule for the logistic function, which rounds a few times
BIAS = "Bias"
#: The stage that every input of Stage 4 comes from (``feature_research.stage4_nested.meta_features``). The four of Stage 2 are one route in four forms.
ORIGIN = MappingProxyType(dict(stage1_proba="Stage 1", stage2_proba="Stage 2", stage2_pass1="Stage 2", stage2_pass2="Stage 2", stage2_abstain="Stage 2",
                               stage3_proba="Stage 3"))
OTHER = "Other inputs"


class AttributionError(RuntimeError):
    """These numbers would not explain this model."""


def need(ok: Any, message: str) -> None:
    if not ok:
        raise AttributionError(message)


class Explained(NamedTuple):
    """The contributions of some rows. ``values`` has one line for each row and one column for each input, and everything is on the scale of the margin."""
    rows: np.ndarray
    inputs: Tuple[str, ...]
    values: np.ndarray
    bias: np.ndarray
    margin: np.ndarray
    score: np.ndarray
    trees: int
    gap: np.ndarray                                                  # how far the sum is from the margin
    criterion: np.ndarray                                            # how far it may be, by the rule of the module docstring

    def frame(self) -> pd.DataFrame:
        """One line for each row: every input, the bias, and the margin they add up to."""
        return pd.DataFrame(self.values, columns=list(self.inputs), index=pd.Index(self.rows, name="row")).assign(**{BIAS: self.bias, "margin": self.margin})

    def diagnosis(self) -> Dict[str, Any]:
        """How well the sums meet the margins: what was measured, beside the rule that it had to meet. No value of a row is in it."""
        return dict(rows=len(self.rows), trees=self.trees, largest_gap=float(self.gap.max()), criterion_there=float(self.criterion[self.gap.argmax()]),
                    largest_share_of_criterion=float((self.gap / self.criterion).max()), link_gap=float(np.abs(_logistic(self.margin) - self.score).max()),
                    link_criterion=LINK)


def _logistic(margin: np.ndarray) -> np.ndarray:
    from scipy.special import expit
    return expit(np.asarray(margin, float))


def _described(model: Any) -> Tuple[Any, Tuple[int, int], int]:
    """The booster, the trees its predictions use, and their number, if this is a model that the values are defined for."""
    import xgboost
    need(isinstance(model, xgboost.XGBClassifier),
         f"a {type(model).__name__} has no TreeSHAP values here. This explains the XGBoost classifiers of the cascade")
    booster = model.get_booster()
    learner = json.loads(booster.save_config())["learner"]
    kind, link = learner["gradient_booster"]["name"], learner["objective"]["name"]
    need(kind == "gbtree", f"the model is a {kind} booster. TreeSHAP values of ordinary boosted trees are meant here")
    need(link == "binary:logistic", f"the model was trained for {link}. The margin becomes a score by a logistic function only for binary:logistic")
    stopped = booster.attr("best_iteration")                         # only a fit with early stopping leaves one, and its predictions stop there too
    used = (0, int(stopped) + 1) if stopped is not None else (0, booster.num_boosted_rounds())
    return booster, used, used[1]


def explain(model: Any, inputs: pd.DataFrame, *, as_array: bool = False) -> Explained:
    """The contributions behind the model's scores of these rows, after every check of the module docstring. ``as_array``: the model was fitted on a bare
    array (``Stage3ServingModel.as_array``), so it knows its inputs by their place."""
    import xgboost
    booster, used, trees = _described(model)
    need(isinstance(inputs, pd.DataFrame) and len(inputs), "the inputs are a table with at least one row, as the model read them")
    names = tuple(map(str, inputs.columns))
    known = booster.feature_names
    need(len(names) == booster.num_features(), f"the model reads {booster.num_features()} inputs, and these are {len(names)}")
    need(as_array or known is not None and tuple(known) == names, f"the model reads its inputs in the order {list(known or ())}, and not {list(names)}")
    data = np.asarray(inputs, dtype=float) if as_array else inputs
    matrix = xgboost.DMatrix(data, missing=model.missing, feature_names=known, nthread=1)
    parts = booster.predict(matrix, pred_contribs=True, iteration_range=used).astype(float)
    margin = np.asarray(model.predict(data, output_margin=True), float)
    score = np.asarray(model.predict_proba(data)[:, 1], float)
    need(parts.shape == (len(inputs), len(names) + 1), f"XGBoost gave {parts.shape} values for {len(inputs)} rows and {len(names)} inputs with a bias")
    need(np.isfinite(parts).all() and np.isfinite(margin).all(), "a contribution or a margin is not finite")
    gap, criterion = np.abs(parts.sum(axis=1) - margin), trees * UNIT * np.abs(parts).sum(axis=1)
    _within("raw margin", gap, criterion, "in {lost:,} of {all:,} rows the contributions do not add up to the raw margin: they are up to {most:.3g} apart, "
            "and the criterion there is {limit:.3g}. Nothing is shown")
    off = np.abs(_logistic(margin) - score)
    _within("score", off, np.full(len(off), LINK), "in {lost:,} of {all:,} rows the logistic function of the margin is not the model's score: they are up to "
            "{most:.3g} apart, and the criterion is {limit:.3g}. Nothing is shown")
    return Explained(inputs.index.to_numpy(), names, parts[:, :-1], parts[:, -1], margin, score, trees, gap, criterion)


def _within(what: str, gap: np.ndarray, criterion: np.ndarray, said: str) -> None:
    lost = int((~(gap <= criterion)).sum())
    if lost:
        most = float(gap.max())
        error = AttributionError(said.format(lost=lost, all=len(gap), most=most, limit=float(criterion[gap.argmax()])))
        raise failures.attach(error, fields=[dict(field=what, values=len(gap), differing=lost, largest=most)])


def by_stage(found: Explained) -> pd.DataFrame:
    """The contributions of Stage 4 added up by the stage that each input comes from, with the bias. One line for each row.

    Every input is in one group, so a line has the sum it had before, and nothing is counted twice. A group is the sum of the attributions of its inputs. It
    is not what the stage is worth, and not what would happen without it."""
    groups = groups_of(found.inputs)
    need(sum(len(v) for v in groups.values()) == len(found.inputs), "an input is in two groups")
    out = {g: _sums(found.values[:, [found.inputs.index(c) for c in names]]) for g, names in groups.items()}
    out = pd.DataFrame(out, index=pd.Index(found.rows, name="row")).assign(**{BIAS: found.bias})
    whole = _sums(np.column_stack([found.values, found.bias]))
    gap = np.abs(_sums(out.to_numpy()) - whole)
    need((gap <= 1e-12 * np.maximum(1., np.abs(whole))).all(), "the groups do not add up to what the single inputs add up to")
    return out


def groups_of(inputs: Tuple[str, ...]) -> Dict[str, List[str]]:
    """Which inputs belong to which stage. One whose stage is not known stands apart, under its own name, so that it is not lost."""
    out: Dict[str, List[str]] = {}
    for c in inputs:
        out.setdefault(ORIGIN.get(c, OTHER), []).append(c)
    return {g: out[g] for g in ("Stage 1", "Stage 2", "Stage 3", OTHER) if g in out}


def _sums(values: np.ndarray) -> np.ndarray:
    """The sum of each line, rounded once and not at every step."""
    return np.array([math.fsum(line) for line in np.asarray(values, float)])


def share(found: Explained) -> pd.DataFrame:
    """How large the contributions of each input are on average, whatever their sign, over the rows that were explained. It describes this model on these
    rows and ranks no input by its use."""
    size = np.abs(found.values).mean(axis=0)
    up = (found.values > 0).mean(axis=0)
    whole = float(size.sum())
    return pd.DataFrame(dict(input=list(found.inputs), mean_size=size, share=size / whole if whole else np.nan, raises=up)).sort_values(
        ["mean_size", "input"], ascending=[False, True], kind="stable").reset_index(drop=True)
