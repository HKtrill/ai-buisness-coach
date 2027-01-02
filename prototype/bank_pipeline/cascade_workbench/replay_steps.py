"""What the stages of a cascade compute, on the rows of one fold, and where the models of a fold come from. ``replay`` puts these steps in order.

Nothing scientific is written here a second time. Every function calls what the sealed inference path itself calls (``corrected_stage4.inference.infer``), with
one difference: the features are built once and handed on, where the sealed path builds them again for every stage. ``Replay.verify`` shows on every row that
this changes no bit.

Both cascades have the same steps. Where they differ, the bundle of a fold says which one it is (``bundle["arm"]``), as in the sealed path. The fourth stage of
OPAQUE reads a table of six inputs (``meta_features``). The formula of GLASS lets three voters speak (``votes``).

A stage gives a dictionary of arrays by PR 47's own names. ``BESIDE`` names the values that a step makes on the way and PR 47 did not store: what the network
of OPAQUE says before its map, and for GLASS the linear predictor of the regression with its terms, and the parts of every vote."""
from __future__ import annotations

import hashlib
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Tuple

import numpy as np
import pandas as pd

from . import reference as R

#: What a step makes on the way and PR 47 did not store, so that there is nothing to compare it with.
VOTES = ("estimate", "vote", "confidence", "weight")
BESIDE = MappingProxyType(dict(opaque=("network",), glass=("linear", "lr_terms", *VOTES)))
#: The voters of GLASS's formula in the order of its terms.
VOTERS = ("lr", "ebm", "router")
#: The columns of a table of rows, by the names that ``Experiment.table`` and the exhibits use, with PR 47's name of each.
COLUMNS = MappingProxyType(dict(
    stage1=dict(stage1_proba="stage1_proba", stage1_flag="stage1_flag"),
    stage2=dict(stage2_decision="stage2_decision", stage2_pred="stage2_pred", stage2_confidence="stage2_confidence",
                router_base_rate="router_base_rate", router_score="router_score"),
    stage3=dict(stage3_raw="stage3_raw", stage3_calibrated="stage3_calibrated", stage3_flag="stage3_flag", stage3_margin="stage3_margin"),
    stage4=dict(stage4_score="R.score", native_call="R.decision", margin="R.confidence")))
Arrays = Dict[str, np.ndarray]
#: The models of a fold that a step uses, by their stage. The features are built by those of Stages 1 to 3, each for itself. Only the votes of GLASS need
#: the model of Stage 4 before the stage itself: its cuts and weights.
USES = MappingProxyType(dict(features=(1, 2, 3), stage1=(1,), stage2=(2,), stage3=(3,), inputs=(4,), stage4=(4,)))
#: The cuts that belong to the model of each stage.
OWN = MappingProxyType(dict(opaque=MappingProxyType({1: ("stage1",), 2: ("pass1", "pass2"), 3: ("stage3",), 4: ("stage4",)}),
                            glass=MappingProxyType({1: ("stage1",), 2: (), 3: ("stage3",), 4: ("vote_lr", "vote_ebm", "stage4")})))


class Fold(NamedTuple):
    """What one fold brings: its models in the form that PR 47's inference reads, the raw rows it may score and those it refuses, the stored values to
    compare with, and the receipts by which the four models were authenticated, by stage. ``whole``: a stored value has to be there for everything that a step
    makes. The accepted reference has them all. An experiment keeps the outputs of its stages and not their features. ``known``: the digest of every stored
    value as it was opened."""
    bundle: Mapping[str, Any]
    X: pd.DataFrame
    refused: np.ndarray
    stored: Mapping[str, np.ndarray]
    receipts: Mapping[str, str]
    whole: bool
    known: Mapping[str, str]


def digest(arrays: Mapping[str, np.ndarray]) -> str:
    """One digest for some arrays with their names, types and shapes."""
    out = hashlib.sha256()
    for name in sorted(arrays):
        a = np.asarray(arrays[name])
        a = np.ascontiguousarray(a.astype(str) if a.dtype.kind == "O" else a)      # the bytes of an object are where it lies, and not what it says
        out.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
        out.update(a.tobytes())
    return out.hexdigest()


def cuts(bundle: Mapping[str, Any]) -> Dict[str, float]:
    """The cuts of a fold: of Stage 1, of both passes, of Stage 3 on its raw score, and of Stage 4. The router of GLASS has rules and no cut. Its formula has
    a cut for each of the two probabilities that vote (``vote_lr``, ``vote_ebm``), and calls a row positive if the weighted margin is above 0. ``stage4`` is
    that boundary on PR 47's scale from 0 to 1 (``step4a.CUT_U``)."""
    first, router, producer = bundle["upstream"]
    last = bundle["models"]["reference"]
    if bundle["arm"] == "glass":
        return dict(stage1=float(first.optimal_threshold), stage3=float(producer.cut), vote_lr=float(last["model"]["lr"]), vote_ebm=float(
            last["model"]["ebm"]), stage4=float(last["cut"]))
    t = router.router.thresholds_
    return dict(stage1=float(first.optimal_threshold), pass1=float(t.t1), pass2=float(t.t2), stage3=float(producer.cut), stage4=float(last["cut"]))


def basis(fold: Fold, step: str, made: Iterable[str]) -> Dict[str, Any]:
    """What a step stands on in an opened fold: the receipts of the models that it uses, their cuts, and the stored values that it is compared with. A model of
    another stage is no part of it. ``made``: the names of the values that the step gives."""
    names, own = list(fold.receipts), OWN[fold.bundle["arm"]]
    at = cuts(fold.bundle)
    return dict(models={names[s - 1]: fold.receipts[names[s - 1]] for s in USES[step]}, cuts={c: at[c].hex() for s in USES[step] for c in own[s]}, stored={
        c: fold.known.get(c) for c in sorted(made)})


class View(NamedTuple):
    """How the plain numbers of a feature table become the table that a model reads: its columns, and the type of each."""
    columns: List[str]
    types: Dict[str, Any]


# =========================================================================== the features
def features(bundle: Mapping[str, Any], X: pd.DataFrame) -> Tuple[Arrays, Dict[int, View]]:
    """The features of Stages 1 to 3 as of the contact day of each row, by PR 47's ``inference.features``. Beside them, for each stage: how many rows of
    earlier days stand behind a row (``history``), and which of its features had to take a fallback (``fallback``)."""
    from corrected_stage4 import inference
    stage, router, producer = bundle["upstream"]
    builders = (stage.feature_state_.serving_builder, router.engineer, producer.serving.pipeline)
    arrays, views = {}, {}
    for i, (frame, builder) in enumerate(zip(inference.features(bundle, X), builders), start=1):
        known = builder.encode(X).require_eligible().availability
        arrays[f"features{i}"] = frame.to_numpy(float)
        arrays[f"history{i}"] = known.history_rows.to_numpy()
        arrays[f"fallback{i}"] = known.select_dtypes(include="bool").to_numpy()
        views[i] = View(list(frame), dict(frame.dtypes))
    return arrays, views


# =========================================================================== the stages
def stage1(bundle: Mapping[str, Any], inputs: pd.DataFrame) -> Arrays:
    """The model of Stage 1 on its scaled inputs, the sigmoid map of what it says, and the call at the cut of the stage. What it says is a probability for
    the network of OPAQUE. For the regression of GLASS it is the linear predictor, in log-odds, and beside it the terms: coefficient x scaled feature."""
    stage = bundle["upstream"][0]
    scaled = stage.scaler.transform(inputs)
    said = dict(network=stage.model.predict_proba(scaled)[:, 1]) if bundle["arm"] == "opaque" else dict(
        linear=stage.model.decision_function(scaled), lr_terms=np.asarray(scaled, float) * stage.model.coef_[0])
    probability = np.asarray(stage.predict_proba(inputs), float)
    return dict({n: np.asarray(v, float) for n, v in said.items()}, stage1_proba=probability, stage1_flag=probability >= stage.optimal_threshold)


def stage2(bundle: Mapping[str, Any], bins: pd.DataFrame) -> Arrays:
    """Both passes over the bins, in one call of the router: Pass 2 looks at the rows that Pass 1 has left. In OPAQUE two forests score and two cuts give the
    route. In GLASS the first rule that matches gives it (``rule`` is its place, and -1 where none does), as PR 47's trace finds it."""
    from corrected_cascade import execution as EX
    from corrected_cascade import stage2 as sealed
    from corrected_cascade import streams
    from corrected_stage4 import inference
    arm, router = bundle["arm"], bundle["upstream"][1].router
    call, confidence, route = EX._route_arrays(arm, sealed._route(arm, router, bins))
    route, confidence, base = np.asarray(route, str), np.asarray(confidence, float), float(router.training_base_rate)
    out = dict(stage2_decision=route, stage2_pred=np.asarray(call, np.int64), stage2_confidence=confidence, router_base_rate=np.full(len(route), base),
               router_score=streams.route_transform(route, confidence, base))
    if arm == "opaque":
        return dict(rf_p1=np.asarray(router.last_scores_["p1"]), rf_p2=np.asarray(router.last_scores_["p2"]), **out)
    inference.rules(router, bins, out)                               # it adds the rule, and raises where a rule gives another route or confidence
    return out


def stage3(bundle: Mapping[str, Any], inputs: pd.DataFrame) -> Arrays:
    """The raw score of the boosted trees or of the EBM, the probability that the calibration makes of it, and the call. The call is made on the raw score.
    For the EBM also its terms, which with the intercept add up to the log-odds of that score."""
    from shared.stage3.estimator import _apply_calibrator, positive_proba
    producer = bundle["upstream"][2]
    raw = positive_proba(producer.serving.model, inputs, producer.serving.as_array)
    out = dict(stage3_raw=raw, stage3_calibrated=_apply_calibrator(producer.serving.calibrator, raw), stage3_flag=raw >= producer.cut,
               stage3_margin=raw - producer.cut)
    return out if bundle["arm"] == "opaque" else dict(out, ebm_terms=np.asarray(producer.serving.model.eval_terms(inputs), float))


def _upstream(before: Mapping[str, np.ndarray], rows: pd.Index) -> pd.DataFrame:
    """The outputs of the first three stages under the names that both fourth stages know."""
    from corrected_cascade import streams
    return pd.DataFrame({theirs: before[ours] for theirs, ours in streams.HISTORICAL.items()}, index=rows)


def meta_features(before: Mapping[str, np.ndarray], rows: pd.Index) -> pd.DataFrame:
    """The six inputs of OPAQUE's Stage 4, from the outputs of the three stages before it."""
    from corrected_stage4 import step4a as S
    return S.n.meta_features(_upstream(before, rows))


#: What the formula of GLASS reads of a row: two probabilities, the route, and the score and base rate from which the router's evidence is read back.
FORMULA = ("stage1_proba", "stage3_proba", "route", "router_score", "router_base_rate")


def formula_inputs(before: Mapping[str, np.ndarray], rows: pd.Index) -> pd.DataFrame:
    """The five values that the formula of GLASS reads, from the outputs of the three stages before it."""
    return _upstream(before, rows)[list(FORMULA)]


def votes(bundle: Mapping[str, Any], inputs: pd.DataFrame) -> Arrays:
    """What the three voters of the formula say about every row, in the order LR, EBM, router, by the functions that the formula itself uses:

    * ``estimate``: the probability of Stage 1, the probability of Stage 3, and the share of subscribers behind the rule that took the row;
    * ``vote``: 1 at or above the voter's cut and 0 below it. The router votes 0 for Pass 1 and 1 for Pass 2, and has no vote (-1) where no rule took the row;
    * ``confidence``: how far the estimate is from the cut, and for the router from the base rate, on the side of its vote. On the wrong side it is 0;
    * ``weight``: the learned weights, divided by the sum of those that vote here.

    The part that a voter adds to the margin is weight x confidence, positive for a vote of 1. ``stage4`` gets it from the sealed formula, and both have to
    agree (``Replay.stage4``)."""
    from corrected_stage4 import step4a as S
    from glass_pipeline.glass_arbiter.router_evidence import directional_confidence, rule_positive_rate
    model = bundle["models"]["reference"]["model"]
    one, three, score, first, second = S.pred.comp.FORMULA._voters(inputs)
    base, routed, w = inputs.router_base_rate.to_numpy(float), first | second, model["weights"]
    rate = rule_positive_rate(score, first, second, base)
    vote = np.column_stack([one >= model["lr"], three >= model["ebm"], second]).astype(np.int8)
    vote[~routed, 2] = -1
    shares = {voting: np.array([w[n] for n in names]) for voting, names in ((True, ("lr", "ebm", "glass")), (False, ("lr", "ebm")))}
    weight = np.where(routed[:, None], shares[True] / shares[True].sum(), np.r_[shares[False] / shares[False].sum(), 0.])
    return dict(estimate=np.column_stack([one, three, rate]), vote=vote, confidence=np.column_stack([
        np.abs(one - model["lr"]), np.abs(three - model["ebm"]), directional_confidence(rate, first, second, base)]), weight=weight)


def stage4(bundle: Mapping[str, Any], inputs: pd.DataFrame) -> Arrays:
    """The native call of every row. OPAQUE: the arbiter's score of the six inputs, and the call at its cut or above. GLASS: the terms of the formula, the
    margin that they add up to, and a positive call only where the margin is above 0. A margin of exactly 0 gives a negative call. ``R.u`` is the margin on
    the scale from 0 to 1 on which PR 47 measures the distance from the boundary (``step4a.formula_margin``)."""
    from corrected_stage4 import step4a as S
    model, cut = bundle["models"]["reference"]["model"], float(bundle["models"]["reference"]["cut"])
    out: Arrays = {}
    if bundle["arm"] == "glass":
        formula = S.pred.formula(model, inputs, False)
        score, call, u, seen = S.formula_margin(formula)
        S.require(not seen["vote_differs_from_margin"], "the vote of the formula and its margin disagree")
        out["formula_terms"] = formula["terms"]
    else:
        score = S.n.MetaXGB([]).estimator.positive_proba(model, inputs)
        u, call = score.copy(), (score >= cut).astype(np.int8)
    return {**out, "R.score": score, "R.u": u, "R.cut": np.full(len(score), cut), "R.decision": call, "R.confidence": np.abs(u - cut), "action": call.copy()}


# =========================================================================== where a fold comes from
def accepted_fold(trust, stores, arm: str, k: int) -> Fold:
    """A fold of the accepted reference, as ``reference.load`` gives it for development. Its records and files are authenticated before one is opened, its rows
    have to be the registered ones in their order, and its models have to have learned on rows of the other four blocks alone."""
    from .reproduce import one_job
    ref = R._load(trust, f"corrected_{arm}", "development", k, None, stores)
    receipts = dict(ref.provenance["parents"], **{"Stage 4": ref.provenance["artifacts"]["stage4 fold models"]["sha256"]})
    return _fold(one_job(ref.value["bundle"]), ref.value["X"], np.asarray(ref.value["refused"]), ref.value["stored"], receipts, True)


def _fold(bundle, X, refused, stored, receipts, whole) -> Fold:
    return Fold(bundle, X, refused, stored, receipts, whole, {n: digest({n: v}) for n, v in stored.items()})


def experiment_fold(x, k: int) -> Fold:
    """A fold of an experiment that has models of its own: those it has fitted, and the sealed ones it stands on, each hashed before it is opened."""
    from corrected_cascade import graph as G
    from corrected_stage4 import step4a as S
    from corrected_stage4.inference import FORMAT
    from . import planning
    from .reproduce import one_job
    arm = x.config.arm
    names, pop, steps = [f"outer_{k}.{kind}" for kind in G.REQUEST_PRODUCERS[arm]], x.lab.rows(), {}
    for stage in (1, 2, 3, 4):
        steps.update({s["step"]: s for s in x.stage(stage).data["steps"]})
    upstream, model = tuple(x.load(n) for n in names), x.load(f"stage4.fold{k}", "classifier")["model"]
    cut = S.CUT_U if arm == "glass" else next(s["facts"]["cut"] for n, s in reversed(steps.items()) if n.endswith(f"fold{k}") and s["facts"].get(
        "cut") is not None)
    block, table = pop.X.loc[np.asarray(pop.fold) == k], x.table(k)
    allowed = upstream[1].engineer.encode(block).eligible
    R.check_rows(f"fold {k}: the rows that this experiment has scored", block.index[allowed], table.index)
    stored = {theirs: table[ours].to_numpy() for named in COLUMNS.values() for ours, theirs in named.items() if ours in table}
    bundle = dict(format=FORMAT, arm=arm, context=f"outer_{k}", policy="full_coverage", schema=list(block), upstream=upstream,
                  B=dict(matching=dict(status="not used")), models=dict(reference=dict(model=model, cut=float(cut))))
    receipts = {n: str(steps[n]["receipt"]) for n in names}
    # Step 4A keeps the sealed Stage 4 models of all folds in one file, so that file is what authenticates one of them
    receipts[f"stage4.fold{k}"] = str(steps[f"stage4.fold{k}"].get("receipt") or planning.stage4_models()["sha256"])
    return _fold(one_job(bundle), block.loc[allowed], block.index[~allowed].to_numpy(np.int64), stored, receipts, False)


def results_of(x) -> Dict[str, str]:
    """The receipt of every result that an experiment has now, without its evaluation. A run on them compares with these results, and reads their cuts."""
    from . import steps
    return {n: r.receipt for n, r in x.work().found.items() if n != steps.EVALUATION}
