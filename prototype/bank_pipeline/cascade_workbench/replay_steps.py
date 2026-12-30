"""What the stages of OPAQUE compute, on the rows of one fold, and where the models of a fold come from. ``replay`` puts these steps in order.

Nothing scientific is written here a second time. Every function calls what the sealed inference path itself calls (``corrected_stage4.inference.infer``), with
one difference: the features are built once and handed on, where the sealed path builds them again for every stage. ``Replay.verify`` shows on every row that
this changes no bit.

A stage gives a dictionary of arrays by PR 47's own names. ``network`` is the one value that PR 47 did not store: what the network says before its map."""
from __future__ import annotations

import hashlib
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Tuple

import numpy as np
import pandas as pd

from . import reference as R

ARM = "opaque"
#: What a step makes on the way and PR 47 did not store, so that there is nothing to compare it with.
BESIDE = ("network",)
#: The columns of a table of rows, by the names that ``Experiment.table`` and the exhibits use, with PR 47's name of each.
COLUMNS = MappingProxyType(dict(
    stage1=dict(stage1_proba="stage1_proba", stage1_flag="stage1_flag"),
    stage2=dict(stage2_decision="stage2_decision", stage2_pred="stage2_pred", stage2_confidence="stage2_confidence",
                router_base_rate="router_base_rate", router_score="router_score"),
    stage3=dict(stage3_raw="stage3_raw", stage3_calibrated="stage3_calibrated", stage3_flag="stage3_flag", stage3_margin="stage3_margin"),
    stage4=dict(stage4_score="R.score", native_call="R.decision", margin="R.confidence")))
Arrays = Dict[str, np.ndarray]
#: The models of a fold that a step uses, by their stage. The features are built by those of Stages 1 to 3, each for itself.
USES = MappingProxyType(dict(features=(1, 2, 3), stage1=(1,), stage2=(2,), stage3=(3,), stage4=(4,)))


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
    """The cuts of a fold: of Stage 1, of both passes, of Stage 3 on its raw score, and of Stage 4."""
    network, router, producer = bundle["upstream"]
    t = router.router.thresholds_
    return dict(stage1=float(network.optimal_threshold), pass1=float(t.t1), pass2=float(t.t2), stage3=float(producer.cut), stage4=float(
        bundle["models"]["reference"]["cut"]))


def basis(fold: Fold, step: str, made: Iterable[str]) -> Dict[str, Any]:
    """What a step stands on in an opened fold: the receipts of the models that it uses, their cuts, and the stored values that it is compared with. A model of
    another stage is no part of it. ``made``: the names of the values that the step gives."""
    names, own = list(fold.receipts), {1: ("stage1",), 2: ("pass1", "pass2"), 3: ("stage3",), 4: ("stage4",)}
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
    """The network on its scaled inputs, the sigmoid map of what it says, and the call at the cut of the stage."""
    stage = bundle["upstream"][0]
    network = stage.model.predict_proba(stage.scaler.transform(inputs))[:, 1]
    probability = stage.predict_proba(inputs).to_numpy(float)
    return dict(network=np.asarray(network, float), stage1_proba=probability, stage1_flag=probability >= stage.optimal_threshold)


def stage2(bundle: Mapping[str, Any], bins: pd.DataFrame) -> Arrays:
    """Both passes over the bins, in one call of the router: Pass 2 scores the rows that Pass 1 has left, and the two cuts give the route."""
    from corrected_cascade import execution as EX
    from corrected_cascade import streams
    router = bundle["upstream"][1].router
    call, confidence, route = EX._route_arrays(ARM, router.predict_with_proba(bins))
    route, confidence, base = np.asarray(route, str), np.asarray(confidence, float), float(router.training_base_rate)
    return dict(
        rf_p1=np.asarray(router.last_scores_["p1"]), rf_p2=np.asarray(router.last_scores_["p2"]), stage2_decision=route,
        stage2_pred=np.asarray(call, np.int64), stage2_confidence=confidence, router_base_rate=np.full(len(route), base),
        router_score=streams.route_transform(route, confidence, base))


def stage3(bundle: Mapping[str, Any], inputs: pd.DataFrame) -> Arrays:
    """The raw score of the boosted trees, the probability that the calibration makes of it, and the call. The call is made on the raw score."""
    from shared.stage3.estimator import _apply_calibrator, positive_proba
    producer = bundle["upstream"][2]
    raw = positive_proba(producer.serving.model, inputs, producer.serving.as_array)
    return dict(stage3_raw=raw, stage3_calibrated=_apply_calibrator(producer.serving.calibrator, raw), stage3_flag=raw >= producer.cut,
                stage3_margin=raw - producer.cut)


def meta_features(before: Mapping[str, np.ndarray], rows: pd.Index) -> pd.DataFrame:
    """The six inputs of Stage 4, from the outputs of the three stages before it."""
    from corrected_cascade import streams
    from corrected_stage4 import step4a as S
    return S.n.meta_features(pd.DataFrame({theirs: before[ours] for theirs, ours in streams.HISTORICAL.items()}, index=rows))


def stage4(bundle: Mapping[str, Any], inputs: pd.DataFrame) -> Arrays:
    """The arbiter's score of the six inputs, and the native call at its cut."""
    from corrected_stage4 import step4a as S
    model, cut = bundle["models"]["reference"]["model"], float(bundle["models"]["reference"]["cut"])
    score = S.n.MetaXGB([]).estimator.positive_proba(model, inputs)
    call = (score >= cut).astype(np.int8)
    return {"R.score": score, "R.u": score.copy(), "R.cut": np.full(len(score), cut), "R.decision": call, "R.confidence": np.abs(score - cut),
            "action": call.copy()}


# =========================================================================== where a fold comes from
def accepted_fold(trust, stores, k: int) -> Fold:
    """A fold of the accepted reference, as ``reference.load`` gives it for development. Its records and files are authenticated before one is opened, its rows
    have to be the registered ones in their order, and its models have to have learned on rows of the other four blocks alone."""
    from .reproduce import one_job
    ref = R._load(trust, f"corrected_{ARM}", "development", k, None, stores)
    receipts = dict(ref.provenance["parents"], **{"Stage 4": ref.provenance["artifacts"]["stage4 fold models"]["sha256"]})
    return _fold(one_job(ref.value["bundle"]), ref.value["X"], np.asarray(ref.value["refused"]), ref.value["stored"], receipts, True)


def _fold(bundle, X, refused, stored, receipts, whole) -> Fold:
    return Fold(bundle, X, refused, stored, receipts, whole, {n: digest({n: v}) for n, v in stored.items()})


def experiment_fold(x, k: int) -> Fold:
    """A fold of an experiment that has models of its own: those it has fitted, and the sealed ones it stands on, each hashed before it is opened."""
    from corrected_cascade import graph as G
    from corrected_stage4.inference import FORMAT
    from . import planning
    from .reproduce import one_job
    names, pop, steps = [f"outer_{k}.{kind}" for kind in G.REQUEST_PRODUCERS[ARM]], x.lab.rows(), {}
    for stage in (1, 2, 3, 4):
        steps.update({s["step"]: s for s in x.stage(stage).data["steps"]})
    upstream, model = tuple(x.load(n) for n in names), x.load(f"stage4.fold{k}", "classifier")["model"]
    cut = next(s["facts"]["cut"] for n, s in reversed(steps.items()) if n.endswith(f"fold{k}") and s["facts"].get("cut") is not None)
    block, table = pop.X.loc[np.asarray(pop.fold) == k], x.table(k)
    allowed = upstream[1].engineer.encode(block).eligible
    R.check_rows(f"fold {k}: the rows that this experiment has scored", block.index[allowed], table.index)
    stored = {theirs: table[ours].to_numpy() for named in COLUMNS.values() for ours, theirs in named.items() if ours in table}
    bundle = dict(format=FORMAT, arm=ARM, context=f"outer_{k}", policy="full_coverage", schema=list(block), upstream=upstream,
                  B=dict(matching=dict(status="not used")), models=dict(reference=dict(model=model, cut=float(cut))))
    receipts = {n: str(steps[n]["receipt"]) for n in names}
    # Step 4A keeps the sealed Stage 4 models of all folds in one file, so that file is what authenticates one of them
    receipts[f"stage4.fold{k}"] = str(steps[f"stage4.fold{k}"].get("receipt") or planning.stage4_models()["sha256"])
    return _fold(one_job(bundle), block.loc[allowed], block.index[~allowed].to_numpy(np.int64), stored, receipts, False)


def results_of(x) -> Dict[str, str]:
    """The receipt of every result that an experiment has now, without its evaluation. A run on them compares with these results, and reads their cuts."""
    from . import steps
    return {n: r.receipt for n, r in x.work().found.items() if n != steps.EVALUATION}
