"""What a configuration hands to the sealed procedures.

PR 47's procedures take their settings as arguments, so a changed configuration needs no change to a sealed file. ``settings`` builds the
object that every Stage 1 to 3 node reads, ``stage4`` the arguments of the fourth stage, and ``lock_policy`` calls the fitting-side lock of
PR 47 Step 5B. Inspecting, validating and planning a configuration uses only these arguments. It fits nothing and reads no customer row.

Some settings need an adapter, because a sealed function offers no argument for them. Each one runs sealed code:

* ``development_contract``: a changed Stage 2 floor. PR 38 recounts every router fit against the frozen contract and refuses the fit when the
  union misses a floor, whatever the router was told. The recount needs the same floors as the router.
* ``decided_lock`` and ``fixed_lock``: a fixed Stage 3 design or weighting. The sealed lock already holds the scores of every option. If they
  have to be fitted again, the chosen option is enough.
* ``class_cut``: other options for the Stage 4 class cut.
* ``fit_formula`` and ``lineage``: the Stage 4 formula with other parameters, in PR 47's own order of inner and outer fits.
* ``formula``: the weighted formula when Stage 2 is bypassed. Its own fit stops when the router covers no row.

``apply_policy`` applies the cuts that ``lock_policy`` or PR 47 locked, through the functions PR 47 applied them with."""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import math
from fractions import Fraction
from pathlib import PurePosixPath
from types import FunctionType, SimpleNamespace
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from . import manifest as M
from . import schema as S

#: PR 47's workers load their settings by name. Whoever starts a worker names the function that rebuilds them. Until then no worker can start.
NO_WORKERS = "unset: these settings are for this process only"
#: What a lock record states when the configuration made the choice.
FIXED = "fixed by the configuration, not chosen on fitting rows"
#: The Stage 2 floors of both arms and the contract field each one is recounted against.
FLOORS = S.frozen(dict(
    glass=dict(min_union_npv_pass1="min_pass1_npv", max_union_leakage_rate_pass1="max_pass1_leakage_rate",
               min_union_support_pass1="min_pass1_support", min_union_precision_pass2="min_pass2_precision",
               min_union_support_pass2="min_pass2_support"),
    opaque=dict(min_precision_not_subscribe="min_pass1_npv", max_subscriber_leakage_rate="max_pass1_leakage_rate",
                max_subscriber_leakage_absolute="max_pass1_leakage_count", min_band_support_pass1="min_pass1_support",
                min_precision_subscribe="min_pass2_precision", min_band_support_pass2="min_pass2_support")))
#: What a Stage 2 contract asks of a router fit.
REQUIREMENTS = ("min_pass1_npv", "max_pass1_leakage_rate", "max_pass1_leakage_count", "min_pass1_support", "min_pass2_precision",
                "min_pass2_support")
FOREST = tuple(name for name, *_ in S._FOREST)
_STAGE3 = S.frozen(dict(
    calibration_method="calibration_method", force_calibration="force_calibration", ece_threshold="ece_threshold", ece_bins="ece_bins",
    threshold_beta="beta", threshold_low="threshold_low", threshold_high="threshold_high", threshold_steps="threshold_steps"))


# =========================================================================== Stages 1 to 3
def registered():
    """PR 47's registered ``execution.Settings``."""
    from corrected_cascade import execution as EX
    with contextlib.redirect_stdout(io.StringIO()):
        return EX.registered_settings()


def settings(config, provider: str = NO_WORKERS, base=None):
    """PR 47's ``execution.Settings`` for this configuration. Without a change in Stages 1 to 3 it is ``registered_settings()`` itself, with
    the settings digest the accepted run recorded. Otherwise the kinds of node that read a changed setting state it in ``describe``, and
    the others keep their sealed text. A bypassed Stage 2 has no settings, so its part stays the registered one. PR 47's own run would fit
    that router all the same, so a bypass names no provider either. The sealed configuration classes check every value again. ``base``
    stands in for the registered settings in a test on few rows."""
    base, read = base or registered(), config.values()
    changed = {x.section for x in config.differences() if x.section in ("stage1", "stage2", "stage3") and x.name in read[x.section]}
    if not changed and read["stage2"]:
        return base
    describe = copy.deepcopy(base.describe)
    describe["provider"], out = provider, dict(describe=describe, provider=provider)
    for section in sorted(changed):
        new, described = dict(stage1=_stage1, stage2=_stage2, stage3=_stage3)[section](config, base)
        out.update(new)
        for kind in S.CATALOGUE[config.arm][section][0].kinds:
            describe[kind].update(described, provider=provider)
    return dataclasses.replace(base, **out)


def _stage1(config, base):
    v, key = config.complete("stage1"), dict(glass="lr", opaque="mlp")[config.arm]
    old = getattr(base, key)
    new = dict(old, params={k: v[k] for k in old["params"]}, calibration_method=v["calibration_method"], threshold_beta=v["threshold_beta"],
               threshold_grid=list(v["threshold_grid"]))
    if key == "mlp":
        new["fixed"] = dict(old["fixed"], **{k: v[k] for k in ("max_epochs", "patience", "val_fraction")})
    return {key: new}, {key: new}


def _stage2(config, base):
    v, arm = config.complete("stage2"), config.arm
    floors = _floors(config)
    contract = development_contract(base.stage2.contract, floors) if floors else base.stage2.contract
    if arm == "glass":
        fields = {f.name for f in dataclasses.fields(base.stage2.glass_config)}
        router = dataclasses.replace(base.stage2.glass_config, **{k: x for k, x in v.items() if k in fields},
                                     **(dict(contract_provenance=None) if floors else {}))
        ranker = dict(base.stage2.ranker, rf_params=dict(base.stage2.ranker["rf_params"], **{
            k: v[f"ranker_{k}"] for k in FOREST if f"ranker_{k}" in v}))
        new = dataclasses.replace(base.stage2, glass_config=router, ranker=ranker, contract=contract)
        said = dict(router=router.to_dict(), ranker=ranker)
    else:
        given = _forest_config(v, base.stage2.rf_config_factory())
        _build = lambda: type(base.stage2.rf_config_factory()).from_dict(copy.deepcopy(given))
        new, said = dataclasses.replace(base.stage2, rf_config_factory=_build, contract=contract), dict(rf=_build().to_dict())
    old = base.describe[S.CATALOGUE[arm]["stage2"][0].kinds[0]]["stage2"]
    return dict(stage2=new), dict(stage2=dict(old, workbench=dict(said, contract=[contract.contract_id, contract.contract_version,
                                                                                 contract.fingerprint()])))


def _forest_config(v: Mapping[str, Any], old) -> Dict[str, Any]:
    one = {k: v[k] for k in FOREST}
    two = {k: one[k] if v[f"pass2_{k}"] == S.SAME else v[f"pass2_{k}"] for k in FOREST}
    bounds = {k: v[k] for k in old.constraints.to_dict() if k in v}
    if bounds["max_subscriber_leakage_absolute"] is None:
        bounds["max_subscriber_leakage_absolute"] = S._no_count_cap()
    return dict(old.to_dict(), rf_params=one, pass2_rf_params=None if two == one else two, constraints=dict(old.constraints.to_dict(), **bounds))


def _stage3(config, base):
    v, arm = config.complete("stage3"), config.arm
    key, kind, choice = dict(glass=("ebm", "EBM", "interactions"), opaque=("xgb", "XGB", "weighting"))[arm]
    old = getattr(base, key)
    new = dict(params={k: v[k] for k in old["params"]}, config=dict(old["config"], **{to: v[name] for name, to in _STAGE3.items()}))
    said = dict(base.describe[f"{key}_lock"][kind], **new)
    return {key: new}, {kind: said if v[choice] == "selected" else dict(said, fixed_choice=v[choice])}


def _floors(config) -> Dict[str, Any]:
    """The requirements of the Stage 2 contract that this configuration replaces, with its values."""
    v, fields = config.values("stage2"), FLOORS[config.arm]
    return {fields[x.name]: v[x.name] for x in config.differences() if x.section == "stage2" and x.name in fields and x.name in v}


def acceptance(config) -> Dict[str, Any]:
    """Which Stage 2 contract accepts or refuses a router fit of this configuration, beside the registered one.

    * ``registered``: PR 37's frozen contract, with its identity and requirements. No configuration changes it.
    * ``effective``: the contract every router fit is recounted against. It is the registered one, or a development contract that carries the
      changed floors, or None where Stage 2 is bypassed and no router is fitted.
    * ``decides``: which of the two that is, ``registered`` or ``development``.
    * ``changed``: each requirement that differs, with both values.

    A fit that meets a development contract has not met the registered one. Whether it does is a question of its own, and PR 38's
    ``evidence.fold_status`` answers it from the same counts when it is given the registered contract."""
    old, floors = registered().stage2.contract, _floors(config)
    if not config.values("stage2"):
        return dict(registered=_stated(old), effective=None, decides=None, changed=[])
    now, names = development_contract(old, floors) if floors else old, {field: name for name, field in FLOORS[config.arm].items()}
    return dict(registered=_stated(old), effective=_stated(now), decides="development" if floors else "registered", changed=[
        dict(requirement=k, setting=f"stage2.{names[k]}", registered=getattr(old, k), effective=getattr(now, k))
        for k in REQUIREMENTS if getattr(old, k) != getattr(now, k)])


def _stated(contract) -> Dict[str, Any]:
    return dict(contract_id=contract.contract_id, contract_version=contract.contract_version, status=contract.status,
                fingerprint=contract.fingerprint(), content_sha256=contract.content_sha256(),
                requirements={k: getattr(contract, k) for k in REQUIREMENTS})


def development_contract(frozen, floors: Mapping[str, Any]):
    """The Stage 2 contract with other floors, for one development configuration. It is a schema-2 contract in status ``working``, so
    nothing takes it for the frozen one, which stays as it is."""
    record = frozen.to_dict()
    proof = record["provenance_record"]
    for name, value in sorted(floors.items()):
        proof["rationale"][name] = dict(basis="substantive_requirement", text=(
            f"Chosen for one development configuration of the PR 49 workbench: {value} instead of {record[name]}. The label is the nearest one "
            "the schema offers. This is not a registered requirement and nobody approved it."))
        record[name] = value
    proof["approval"] = dict(state="working", approved_by=None, approved_on=None, note="A development contract. It cannot govern a registered run.")
    proof["relation_to_pr38"] = "None. The frozen contract is unchanged, and PR 38 never ran under this one."
    proof["limitations"] = [*proof["limitations"], "The workbench cannot know why a developer chose a value. The statements about exposure and "
                            "derivation describe the frozen contract this one was copied from."]
    record.update(contract_id="pr49-development", contract_version="0.0.0-development", status="working",
                  provenance="The frozen Stage 2 contract with the floors of one PR 49 development configuration.")
    return type(frozen).from_dict(record)


def decided_lock(lock: Mapping[str, Any], choice: str) -> Dict[str, Any]:
    """A Stage 3 lock whose decision comes from the configuration instead of PR 47's rule. The scores of all options stay, so
    ``stage3.fit_producer`` authenticates the chosen ones as it always does."""
    from corrected_cascade import stage3
    if choice not in lock["streams"]:
        raise S.ConfigurationError(f"the Stage 3 lock holds no scores for {choice!r}. It has {', '.join(sorted(lock['streams']))}")
    if lock["arm"] == "EBM":
        return dict(lock, lock=choice, choice=None if choice == stage3.REFERENCE else choice, status=FIXED)
    return dict(lock, lock=choice, reason=FIXED, result=dict(lock["result"], choice=choice, reason=FIXED))


def fixed_lock(block, arm: str, choice: str, settings: Mapping[str, Any], *, ledger: Optional[list] = None, context: Optional[dict] = None):
    """The lock of a fixed Stage 3 design or weighting whose scores have to be fitted. PR 47's lock fits every option and compares them on
    the outputs of Stages 1 and 2. With one option there is nothing to compare, so only its own 12 fits remain, and only the block is read."""
    from corrected_cascade import stage3
    from feature_research import stage3_r5, stage3_weighting
    if arm == "EBM":
        contract, weighting, use = stage3.designs()[choice], "balanced", block
    else:
        contract, weighting = stage3.xgb_contract(), choice
        use = stage3_weighting.unit_weight_block(block) if choice == "unweighted" else block
    scores, made = stage3_r5.fit_option(use, arm, contract, settings, [] if ledger is None else ledger, math.inf, context)
    lock = dict(arm=arm, lock=choice, streams={choice: scores}, metadata={choice: made}, identities={
        choice: stage3.stream_identity(block, arm, contract, weighting, scores["raw"])})
    return decided_lock(lock if arm == "EBM" else dict(lock, result={}), choice)


# =========================================================================== the designs of PR 48
def decided_again(design: str, lock: Mapping[str, Any], stored: Mapping[str, np.ndarray]) -> np.ndarray:
    """The final actions of a PR 48 design on the rows a fold kept out: the cuts and rules of its lock, applied once more to the scores and
    predicates in its stored traces, by PR 48's own functions. They have to be the stored actions that PR 48 evaluated: the locked system, or the
    complete one of a design that found no lock in some fold."""
    from selective_cascade import glass_a0, opaque
    from selective_cascade.closeout.record import EVALUATIONS
    system, trace = EVALUATIONS[design][1], {k[len("trace."):]: v for k, v in stored.items() if k.startswith("trace.")}
    if "ebm_p" in trace:
        action = glass_a0.reconstruct(trace, lock, lock["candidate"] if system == "locked" else system)
    elif "hp" in trace:
        cuts = lock["lock"]["traced"]
        action = opaque.decide_b0(trace["hp"], trace["hn"], cuts["cut_positive"], cuts["cut_negative"])["action"]
    else:
        cuts = lock["thresholds"] or {}
        action = opaque.decide_a0(trace["p1"], trace["p2"], cuts.get("t1"), cuts.get("t2"))["action"]
    if not np.array_equal(action, stored[f"action.{system}"]):
        raise S.ConfigurationError(f"{design}: its lock gives other actions for its stored scores than PR 48 stored")
    return action


# =========================================================================== Stage 4
def stage4(config) -> Dict[str, Any]:
    """The arguments of the fourth stage: ``candidate`` for ``formula``, or ``candidates`` for ``step4a.fit_meta`` with the ``class_cuts``."""
    v = config.complete("stage4")
    return dict(candidate=dict(target_recall=v["target_recall"], alpha=v["alpha"])) if config.arm == "glass" else dict(
        candidates=copy.deepcopy(v["proposals"]), class_cuts=list(v["class_cuts"]))


def formula(candidate: Mapping[str, float], rows) -> Dict[str, Any]:
    """PR 45's formula, its cuts and weights learned on ``rows``. It scores each voter on the rows it voted on, so its own fit stops when the
    router routed none. The same weighting function then gets a router with the worst possible record, which leaves it no weight."""
    from feature_research import stage4_nested as N
    from glass_pipeline.glass_arbiter.calibration import compute_calibration
    from glass_pipeline.glass_arbiter.meta_stage import find_recall_threshold
    from glass_pipeline.glass_arbiter.weighting import compute_hybrid_weights
    if rows.route.ne("uncertain").any():
        return N.Formula().fit(dict(candidate), rows)
    y, one, three = rows.y.to_numpy(), rows.stage1_proba.to_numpy(), rows.stage3_proba.to_numpy()
    cuts = {k: find_recall_threshold(y, p, candidate["target_recall"]) for k, p in (("lr", one), ("ebm", three))}
    w = compute_hybrid_weights(compute_calibration(y, one), compute_calibration(y, three), dict(brier=math.inf), y, one, three, 1 - y,
                               cuts["lr"], cuts["ebm"], alpha=candidate["alpha"])
    return {**cuts, "weights": {k: w[k] for k in ("lr", "ebm", "glass")}}


def _with(function, **names):
    """A sealed function that reads its options from module constants: its own code, in a namespace that holds these instead."""
    return FunctionType(function.__code__, dict(function.__globals__, **names), function.__name__, function.__defaults__)


def class_cut(y, ranking, options: Sequence[float]) -> float:
    """PR 45's ``full_cut`` over other options: the fewest FP + 2 FN on fitting rows, then the most subscribers found, then the first listed."""
    from feature_research import arbiter_predictors as pred
    return float(_with(pred.full_cut, n=SimpleNamespace(CLASS_THRESHOLDS=tuple(options)))(y, ranking))


def _voting(candidate: Mapping[str, float]) -> Dict[str, Any]:
    """What the sealed GLASS functions call ``n`` and ``pred``: the formula with these parameters, and with ``formula`` as its fit."""
    from feature_research import arbiter_predictors as pred
    learned = SimpleNamespace(fit=lambda given, rows: formula(given, rows))
    n = SimpleNamespace(FORMULA=dict(candidate))
    return dict(n=n, pred=SimpleNamespace(formula=pred.formula, comp=SimpleNamespace(FORMULA=learned), n=n))


def fit_formula(k: int, F, y, inner, ledger, candidate: Mapping[str, float]):
    """PR 47's ``step4a.fit_formula`` with these parameters: three inner fits for the fitting-side calls, then one on all fitting rows."""
    from corrected_stage4 import step4a
    return _with(step4a.fit_formula, **_voting(candidate))("glass", k, F, y, inner, ledger)


def lineage(arm: str, k: int, F, y, inner, ref, ledger, candidate: Optional[Mapping[str, float]] = None):
    """PR 47's ``step4a.lineage``: the fitting-side calls that a reliability estimate learns from, made by the classifier of this configuration."""
    from corrected_stage4 import step4a
    if arm == "opaque":                                              # its subfits take the winning parameters and the class cut from ``ref``
        return step4a.lineage(arm, k, F, y, inner, ref, ledger)
    subfit = _with(step4a.RR.formula_subfit, pred=_voting(candidate)["pred"])
    names = SimpleNamespace(**dict(vars(step4a.RR), formula_subfit=subfit))
    return _with(step4a.lineage, RR=names)(arm, k, F, y, inner, ref, ledger)


# =========================================================================== the decision policy
def share(value: float) -> Fraction:
    """The decimal number a developer wrote, exactly. PR 47 locks shares as fractions, and 0.8 is not one in binary."""
    return Fraction(repr(float(value)))


def policy_name(policy: Mapping[str, Any]) -> str:
    """PR 47 Step 5B's name of a policy, for example ``F.grid.margin@0.80x0.80``."""
    family, needs, _ = S.FAMILIES[policy["family"]]
    if family is None:
        return "native full coverage"
    lock = family.format(ordering=policy.get("ordering"), objective="native_recall" if policy.get("keep_native_recall") else "errors")
    at = "x".join(f"{policy[n]:.2f}" if share(policy[n]) * 100 % 1 == 0 else repr(policy[n]) for n in needs)
    return f"{lock}.{at}" if policy["family"] == "recall_target" else f"{lock}@{at}"


def policy_words(policy: Mapping[str, Any]) -> str:
    """The same policy for a reader, for example ``keep the surest 80% of the positive and 90% of the negative calls``."""
    share_of = {k: f"{100 * v:g}%" for k, v in policy.items() if isinstance(v, float)}
    sure = " by the reliability estimate" * (policy.get("ordering") == "reliability")
    return dict(
        native="a call for every eligible row",
        class_retention=f"keep the surest {share_of.get('positive_retention')} of the positive and {share_of.get('negative_retention')} of the "
                        f"negative calls{sure}",
        coverage=f"keep the surest {share_of.get('coverage')} of all calls{sure}",
        coverage_split=f"keep {share_of.get('coverage')} of all calls, split between the classes, the surest first{sure}",
        joint=f"decide anew, and give {share_of.get('coverage')} of the rows a call" +
              ", finding at least as many subscribers as the native calls" * bool(policy.get("keep_native_recall")),
        recall_target=f"move the class cut until {share_of.get('effective_recall')} of the subscribers are found")[policy["family"]]


def actions(policy: Mapping[str, Any]) -> Dict[str, str]:
    """The final actions this policy can give a row, by the codes of PR 48's decision contract: 1, 0 and -1. Stage 2's ``uncertain`` is not
    one of them, and an abstention is never turned into a call."""
    from selective_cascade import contract as K
    with M._sealed():
        codes = K.registration()["decision"]["actions"]
    every = policy["family"] in ("native", "recall_target")
    return {code: what.partition(":")[0] for code, what in codes.items() if not (every and code == "-1")}


def pinned(name: str) -> Dict[str, Any]:
    """A PR 47 record that PR 48's decision contract pins by digest, read now."""
    from feature_research import research_records as records
    from selective_cascade import contract as K
    with M._sealed():
        pin = K.registration()["parents"]["records"][name]
        path = PurePosixPath(pin["path"])
        rec = records.read_run_record(path.parent.name, path.stem, root=M.BANK / path.parents[1])
        M.require(rec["content_sha256"] == pin["content_sha256"], f"{name} is not the record the decision contract pins")
    return rec


def registered_lock(arm: str, policy: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The cuts PR 47 Step 5B locked for this policy in every fold, with the coverage it reached. None for a policy it never locked."""
    name = policy_name(policy)
    if policy["family"] == "native":
        return None
    point = pinned("step5b_evaluation")["arms"][arm]["policies"].get(name)
    if point is None or point["status"] != "locked":
        return None
    family, _, asked = name.rpartition("@") if "@" in name else (name, "", "")
    cuts = {}
    for k, locks in pinned("step5b_locks")["locks"]["arms"][arm].items():
        at = lambda rows, want: next(r for r in rows if r["requested"] == want)
        if policy["family"] == "class_retention":
            cuts[k] = {side: at(locks[family][side], want)["threshold"] for side, want in zip(("positive", "negative"), asked.split("x"))}
        elif policy["family"] == "coverage":
            cuts[k] = dict(both=at(locks[family], asked)["threshold"])
        elif policy["family"] == "coverage_split":
            r = at(locks[family], asked)
            cuts[k] = dict(positive=r["t_pos"], negative=r["t_neg"])
        elif policy["family"] == "joint":
            r = at(locks[family], asked)["policy"]
            cuts[k] = dict(positive_from=r["upper"], negative_to=r["lower"], every_row=r["full"])
        else:
            cuts[k] = dict(positive_from=locks[name]["cut"])
    return dict(name=name, cuts=cuts, coverage=point["achieved_coverage"], diagnostic=point["diagnostic"])


def lock_policy(policy: Mapping[str, Any], *, calls, confidence, score=None, y=None) -> Dict[str, Any]:
    """The cuts of a policy on one fold's fitting rows, through PR 47 Step 5B's own lock functions. ``confidence`` is the margin or the
    reliability of each call, ``score`` the Stage 4 score and ``y`` the fitting labels, which only the last three families read. ``fitting``
    keeps what the lock function returned, and ``unlocked`` why it found no cut."""
    out = _locked(policy, calls=calls, confidence=confidence, score=score, y=y)
    found = out["fitting"]
    if policy["family"] == "class_retention":                        # PR 47 needs no cut for a class whose calls are all kept
        bad = [v["status"] for side, v in found.items() if v["threshold"] is None and share(policy[f"{side}_retention"]) != 1]
    else:
        bad = [found.get("reason") or found["status"]] if found.get("status", "locked") not in ("locked", "attained") else []
    return dict(out, unlocked=bad[0] if bad else None)


def _locked(policy: Mapping[str, Any], *, calls, confidence, score, y) -> Dict[str, Any]:
    from selective5b import selective as F
    family = policy["family"]
    if family == "class_retention":
        found = {side: F.class_lock(confidence, calls, [share(policy[f"{side}_retention"])])[side][0] for side in ("positive", "negative")}
        return dict(positive=found["positive"]["threshold"], negative=found["negative"]["threshold"], fitting=found)
    if family == "coverage":
        found = F.shared_lock(confidence, [share(policy["coverage"])])[0]
        return dict(both=found["threshold"], fitting=found)
    if family == "coverage_split":
        found = F.split_lock(y, calls, confidence, share(policy["coverage"]), F.OBJECTIVES["errors"])
        return dict(positive=found.get("t_pos"), negative=found.get("t_neg"), fitting=found)
    if family == "joint":
        weights, keep = F.JOINT["native_recall" if policy["keep_native_recall"] else "errors"]
        found_now = int(np.sum((np.asarray(calls) == 1) & (np.asarray(y) == 1))) if keep else 0
        found = F.joint_lock(score, y, share(policy["coverage"]), weights, found_now)
        cuts = found.get("policy") or {}
        return dict(positive_from=cuts.get("upper"), negative_to=cuts.get("lower"), every_row=cuts.get("full"), fitting=found)
    if family == "recall_target":
        found = F.recut_er(score, y, share(policy["effective_recall"]))
        return dict(positive_from=found["cut"], fitting=found)
    raise S.ConfigurationError("the native policy has no cut to lock")


def apply_policy(policy: Mapping[str, Any], cuts: Mapping[str, Any], *, calls, confidence, score=None) -> np.ndarray:
    """The final action of every row: 1, 0 or -1. ``cuts`` are one fold's own, from ``lock_policy`` or ``registered_lock``. They act on that
    fold's rows through the functions PR 47 Step 5B used, and an abstention is never turned into a call."""
    from selective5b import selective as F
    family = policy["family"]
    if family == "native":
        return np.asarray(calls).astype(np.int8)
    if family == "class_retention":
        kept = {side: 0. if cuts[side] is None and share(policy[f"{side}_retention"]) == 1 else cuts[side] for side in ("positive", "negative")}
        return F.apply_class(calls, confidence, kept["positive"], kept["negative"])
    if family == "coverage":
        return F.apply_threshold(calls, confidence, cuts["both"])
    if family == "coverage_split":
        return F.apply_class(calls, confidence, cuts["positive"], cuts["negative"])
    if family == "joint":
        return F.apply_joint(score, dict(upper=cuts["positive_from"], lower=cuts["negative_to"], full=cuts["every_row"]))
    return F.apply_recut(score, dict(status="attained", cut=cuts["positive_from"])).astype(np.int8)
