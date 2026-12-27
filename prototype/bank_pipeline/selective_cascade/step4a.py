"""PR 48 Commit 4, Step 4A: the resumable workflow (``python -m selective_cascade.step4a run``).

Every authorized stage in the registered order, each one a separate write-once registry record
(``selective_cascade.registry``) that the next stage verifies before it runs. A completed stage is skipped after
verification, so the command can be re-run after any interruption; nothing is ever replaced. No Git commit is made:
Commit 4 (Steps 4A and 4B) is one commit, made by the person after Step 4B.

=====  ==================  ==================================================================  ===================
stage  name                what                                                                record
=====  ==================  ==================================================================  ===================
1      amendment           authenticate 1.1.0 and 1.0.0 (full), every decision check, no      (read-only)
                           contradiction, tracked and (with --evidence) external evidence
2      methodology         the amendment's authoritative local registration                   methodology
3      implementation      comparator, screen, registry and workflow code and definitions,    comparator_implementation
                           after the built-in synthetic self-checks
4      locks               C_ref and C_std aligned and locked on fitting rows (zero fits)     comparator_locks x2
5      hypotheses          G-1 and A0-L iteration-1 hypothesis records with exposure records  hypothesis x2
6      release             comparators' outer points and frozen statuses (outer labels)       comparator_release
7      screens             E3 and feature-region screens per prototype; dispositions          screens x3
8      corrections         run each sealed correction implementation                          iteration_outcome
9      dispositions        the iteration dispositions                                         (from outcomes)
10     second_iteration    stopping: qualified -> not opened; otherwise the person's S4 call  second_iteration
=====  ==================  ==================================================================  ===================

Stage 8 needs each arm's ``correction_implementation`` record. The amendment (``timing.iteration_1``) bars any code
change of an iteration before its hypothesis record is sealed, so the G-1 and A0-L code is written after stage 5 and
sealed as that record (``python -m selective_cascade.step4a implement``); until then the workflow stops at stage 8
and says so."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import contract as K
from . import registry as R

ARMS = ("glass", "opaque")
HYPOTHESES = "research_logs/pr48/step4a_iteration1_hypotheses.json"
CONTENTS = ("limitation", "evidence", "change", "expected_effect", "adverse_effects", "configurations", "estimators",
            "reused_artifacts", "runtime_and_charging", "stopping_rules", "remaining_resources")
METHODOLOGY_INPUTS = (
    "research_logs/pr48/decision_contract_amendment_v1_1.json", "selective_cascade/amendment.py",
    "selective_cascade/amendment_pin.py", "research_logs/pr48/decision_contract_v1.json", "selective_cascade/pin.py",
    "selective_cascade/contract.py", "selective_cascade/registry.py", "selective_cascade/test_amendment.py",
    "selective_cascade/test_registry.py")
IMPLEMENTATION_INPUTS = (
    "selective_cascade/comparators.py", "selective_cascade/screens.py", "selective_cascade/step4a.py",
    "selective_cascade/traces.py", "selective_cascade/evaluation.py", "selective_cascade/test_evaluation.py",
    "selective_cascade/test_comparators.py", "selective_cascade/test_screens.py",
    "selective_cascade/test_step4a.py", "selective_cascade/curves.py", "selective_cascade/a0.py",
    "selective_cascade/glass_a0.py", "selective_cascade/opaque.py", "selective_cascade/opaque_run.py",
    "selective5b/selective.py", "standalone5a/cells.py", "corrected_stage4/step4a.py",
    "feature_research/stage_value.py", "feature_research/metrics.py")
#: Git-ignored local inputs of stages 4, 6 and 7 (checked before anything is registered)
LOCAL_INPUTS = {
    "research_logs/pr47/c3_20261211_013655/step3b_streams.npz": "stages 4 and 7: the PR 47 Step 3B stream seal",
    "research_logs/pr47/c4_20261213_152316/step4a_inner.npz": "stage 4: C_ref fitting-side streams",
    **{f"research_logs/pr47/c5_20261214_130252/step5a_f{k}_{c}_inner.npz": "stage 4: C_std inner scores"
       for c in ("ebm_engineered", "xgb_engineered") for k in range(5)},
    "research_logs/pr48/c2_20261220_004101/nodes": "stage 6: the Commit 2 comparator-curve seal store",
    "research_logs/pr48/c2_20261220_005121/nodes": "stage 7: the Commit 2 GLASS-A0 node store (serving copies)",
    "research_logs/pr48/c3_20261220_132028/nodes": "stage 7: the Commit 3 OPAQUE node store",
}
#: iteration outcomes (stopping and reporting.gate_rejections): an infeasible candidate, a computational failure and
#: an exhausted allowance are distinct; every opened iteration is consumed, S0's zero-fit no-op included
OUTCOMES = {
    "no_op_S0": dict(rule="stopping.S0", scored=False, needs=("positive_cuts_changed",)),
    "no_op_S3": dict(rule="stopping.S3", scored=False, needs=("locks_equal_existing",)),
    "ceiling_S1": dict(rule="stopping.S1", scored=False, needs=("ceiling",)),
    "allowance_exhausted": dict(rule="budgets.discretionary_per_iteration", scored=False, needs=("allowance",)),
    "computational_failure": dict(rule="budgets.measurement", scored=False, needs=("error", "retried")),
    "infeasible_S2": dict(rule="stopping.S2", scored="descriptive", needs=("folds_infeasible", "exposure")),
    "scored": dict(rule="continuation.qualifies", scored=True, needs=("evaluation", "exposure")),
}


def require(ok, message: str) -> None:
    K.require(ok, f"step4a: {message}")


# =========================================================================== records built by the stages
def load_hypotheses(spec: Mapping[str, Any], bank: Path = K.BANK) -> Dict[str, Any]:
    """The iteration-1 drafts, checked against iteration_records and the recommended first iterations."""
    draft = R.parse((bank / HYPOTHESES).read_bytes())
    rec = spec["correction_mechanisms"]["recommended_first_iterations"]
    require(len(spec["iteration_records"]["contents"]) == len(CONTENTS) + 1, "iteration_records.contents changed")
    for arm in ARMS:
        h = draft["arms"][arm]
        missing = [c for c in CONTENTS if not h.get(c)]
        require(not missing, f"{arm}: the hypothesis draft lacks {missing}")
        require(h["id"] == rec[arm]["id"] and h["mechanism"] == rec[arm]["mechanism"],
                f"{arm}: the draft is not the recommended first iteration")
        require(rec[arm]["change"] in h["change"], f"{arm}: the draft's change is not the registered change")
        require(h["mechanism"] in spec["correction_mechanisms"]["permitted_families"][arm],
                f"{arm}: the mechanism is outside the permitted families")
    return draft


def exposure_record(chain: "R.Chain", spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Every outer result exposed before sealing (amendment exposure_ledger): the registered historical entries and
    the chain's exposing records."""
    return dict(entries_at_registration=[e["id"] for e in spec["exposure_ledger"]["entries_at_registration"]],
                chain=chain.exposures(),
                comparators_outer="not released: this record is sealed before the comparator release",
                rule=spec["exposure_ledger"]["rule"])


def hypothesis_body(draft: Mapping[str, Any], arm: str, chain: "R.Chain", spec: Mapping[str, Any]) -> Dict[str, Any]:
    h = dict(draft["arms"][arm])
    h["exposure"] = exposure_record(chain, spec)
    h["iteration"] = 1
    h["bindings"] = dict(comparator_locks={a: chain.find("comparator_locks", a)["content_sha256"] for a in ARMS},
                         methodology=chain.find("methodology")["content_sha256"])
    h["timing"] = spec["timing"]["iteration_1"]
    return h


def outcome_body(arm: str, iteration: int, outcome: str, *, fits: int, seconds: float, detail: Mapping[str, Any],
                 disposition: Optional[str] = None) -> Dict[str, Any]:
    """The iteration_outcome record body: one registered outcome with its required facts and charges."""
    require(outcome in OUTCOMES, f"unknown outcome {outcome!r}")
    o = OUTCOMES[outcome]
    missing = [k for k in o["needs"] if k not in detail]
    require(not missing, f"{outcome}: missing {missing}")
    if outcome == "no_op_S0":
        require(detail["positive_cuts_changed"] is False and fits == 0, "S0 stops only as a zero-fit no-op")
    if outcome == "computational_failure":
        require(detail["retried"] in (False, "infrastructure, once"), "one retry, for infrastructure failure only")
    if o["scored"]:
        require(isinstance(detail["exposure"], str) and detail["exposure"].strip(),
                f"{outcome}: outer scoring names what it exposed (exposure_ledger)")
    require(fits >= 0 and seconds >= 0, "charges are non-negative")
    return dict(arm=arm, iteration=iteration, outcome=outcome, rule=o["rule"], scored=o["scored"],
                consumes_iteration=True, charged=dict(fits=int(fits), seconds=float(seconds)), detail=dict(detail),
                disposition=disposition, exposure=dict(what=detail.get("exposure")) if detail.get("exposure") else None)


def recorded_qualification(outcome: Mapping[str, Any], spec: Mapping[str, Any]) -> bool:
    """Whether an iteration outcome qualified, re-derived from its recorded conditions by the registered keyed rule
    (amendment.qualification): a recorded flag alone never establishes qualification, and only a scored outcome can
    qualify. Its disposition must be the evaluation's statistical disposition."""
    from . import amendment as AM
    if outcome["outcome"] != "scored":
        return False
    ev = outcome["detail"]["evaluation"]
    require(isinstance(ev, Mapping) and "conditions" in ev, f"{outcome['arm']}: the scored outcome has no conditions")
    q = AM.qualification(ev["conditions"], spec)
    require(ev.get("qualification") == q, f"{outcome['arm']}: the recorded qualification does not follow from its "
                                          "conditions (amendment.qualification)")
    require(outcome["disposition"] == (ev.get("dispositions") or {}).get("statistical_qualification"),
            f"{outcome['arm']}: the outcome's disposition is not the evaluation's")
    return bool(q["qualified"])


# =========================================================================== synthetic self-checks
def brute_force_lock(y, d, c, floors) -> Optional[Dict[str, Any]]:
    """Every (positive, negative) prefix pair, for the self-check and the tests."""
    from fractions import Fraction
    from .comparators import COVERAGE_FLOOR, MIN_RETAINED, side_curve
    fl = {k: Fraction(str(v)) for k, v in floors.items()}
    pos, neg = side_curve(y, d, c, 1), side_curve(y, d, c, 0)
    n, P, best = len(y), int(np.sum(y)), None
    for i in range(len(pos["kept"])):
        tp, fp = int(pos["positives"][i]), int(pos["negatives"][i])
        for j in range(len(neg["kept"])):
            fn, tn = int(neg["positives"][j]), int(neg["negatives"][j])
            ok = (tp + fp > 0 and Fraction(tp, tp + fp) >= fl["precision"] and tn + fn > 0 and
                  Fraction(tn, tn + fn) >= fl["npv"] and P > 0 and Fraction(tp, P) >= fl["effective_recall"] and
                  tp + fn >= MIN_RETAINED and fp + tn >= MIN_RETAINED and
                  Fraction(tp + fp + fn + tn, n) >= COVERAGE_FLOOR)
            if ok:
                key = (-(tp + fp + fn + tn), fp + 2 * fn, -tp)
                if best is None or key < best[0]:
                    best = (key, i, j)
    if best is None:
        return None
    return dict(kept=-best[0][0], t_positive=float(pos["cut"][best[1]]), t_negative=float(neg["cut"][best[2]]))


def synthetic(n: int, seed: int, ties: int = 40):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < .18).astype(int)
    score = np.clip(.18 + .5 * (y - .18) + rng.normal(0, .25, n), 0, 1)
    d = (score >= .35).astype(int)
    c = np.round(np.abs(score - .35) * ties) / ties
    return y, d, c


def selfcheck() -> Dict[str, Any]:
    """Fast synthetic checks of the definitions this stage registers (lock exactness against brute force, tie
    semantics, the screens' engine, the registry's write-once and tamper refusal, the trace rules)."""
    import tempfile
    from . import comparators as C
    from . import screens as S
    from . import traces as T
    out = {}
    floors = dict(precision=.40, npv=.93, effective_recall=.45)
    agree = []
    for seed in range(6):
        y, d, c = synthetic(300, seed, ties=12 + 6 * seed)
        got, want = C.lock_two_cut(y, d, c, floors), brute_force_lock(y, d, c, floors)
        agree.append((got["status"] == "locked") == (want is not None) and
                     (want is None or (got["point"]["kept"], got["t_positive"], got["t_negative"]) ==
                      (want["kept"], want["t_positive"], want["t_negative"])))
    out["lock_equals_brute_force"] = all(agree)
    y, d, c = synthetic(500, 11)
    lk = C.lock_two_cut(y, d, c, floors)
    if lk["status"] == "locked":
        a = C.actions(d, c, lk["t_positive"], lk["t_negative"])
        out["whole_ties_kept"] = bool(all(((a[(d == k) & (c == v)] != -1).all() or (a[(d == k) & (c == v)] == -1).all())
                                          for k in (0, 1) for v in np.unique(c)))
    rng = np.random.default_rng(3)
    folds = {}
    for k in range(5):
        m = 4000
        a = np.where(rng.random(m) < .5, 1, 0)
        routed = rng.random(m) < .6
        y = np.where(rng.random(m) < np.where(routed, .1, .35), 1 - a, a)
        blocks = np.array([j for j in range(5) if j != k])[rng.integers(0, 4, m)]
        folds[k] = dict(action=a, y=y, band=S.class_bands(rng.random(m), a), block=blocks, routed=routed)
    out["e3_planted_positive"] = S.e3_screen(folds)["gate"] == "positive"
    for k in folds:
        folds[k]["y"] = np.where(rng.random(len(folds[k]["y"])) < .2, 1 - folds[k]["action"], folds[k]["action"])
    out["e3_null_negative"] = S.e3_screen(folds)["gate"] == "negative"
    with tempfile.TemporaryDirectory() as tmp:
        bank = Path(tmp)
        (bank / "a.txt").write_text("x\n")
        reg = R.Registry(bank / "reg", bank=bank, git=lambda _: dict(head="0" * 40))
        reg.register("methodology", None, dict(x=1), inputs=["a.txt"])
        try:
            reg.register("methodology", None, dict(x=2))
            out["registry_refuses_second"] = False
        except R.RegistryError:
            out["registry_refuses_second"] = True
        (bank / "a.txt").write_text("y\n")
        try:
            reg.verify()
            out["registry_detects_change"] = False
        except R.RegistryError:
            out["registry_detects_change"] = True
    cols = dict(lr_p=["lr"], ebm_p=["ebm"], disagree=["lr", "ebm"], bin_age=[])
    out["ablation_removes_proxies"] = T.ablation_columns(cols, "glass", "lr")["kept"] == ["bin_age", "ebm_p"]
    out["passed"] = all(out.values())
    return out


# =========================================================================== the workflow
class Stop(Exception):
    """A genuine dependency: the stage cannot run until the person or a registered step supplies it."""


class Workflow:
    STAGES = ("amendment", "methodology", "implementation", "locks", "hypotheses", "release", "screens",
              "corrections", "dispositions", "second_iteration")

    def __init__(self, registry: Optional["R.Registry"] = None, *, evidence: Sequence[Path] = (),
                 log: Callable[[str], None] = print, replay: bool = False, seal_hypotheses: Optional[str] = None,
                 close_second: Sequence[str] = ()):
        self.registry = registry or R.Registry()
        self.evidence, self.log, self.replay = list(evidence), log, replay
        self.seal_hypotheses, self.close_second = seal_hypotheses, tuple(close_second)
        require(set(self.close_second) <= set(ARMS), f"--close-second-iteration takes {ARMS}")
        self.spec = None
        self.report: Dict[str, Any] = dict(stages={}, started=R.utc_now())

    def chain(self) -> "R.Chain":
        return self.registry.verify(inputs=True)

    def sealed_arrays(self, *records) -> None:
        """Dependent execution refuses absent, corrupted or inconsistent sealed arrays."""
        from . import comparators as C
        for rec in records:
            if rec is None or not rec.get("arrays"):
                continue
            try:
                if rec["kind"] == "comparator_locks":
                    C.sealed_lock_arrays(self.registry, rec)
                else:
                    self.registry.load_arrays(rec)
            except K.ContractError as exc:
                raise K.ContractError(f"step4a: record {rec['seq']} ({rec['kind']} {rec['scope'] or ''}): {exc}; "
                                      "restore its arrays from the evidence package, then rerun") from None

    # ------------------------------------------------------------------ stages
    def amendment(self):
        from . import amendment as AM
        value, base, spec = AM.read(full=True)
        dec = AM.decisions(value, spec, base)
        require(all(dec.values()), f"decision checks failed: {[k for k, v in dec.items() if not v]}")
        require(not AM.contradictions(spec), "the effective specification keeps a contradicted 1.0.0 passage")
        missing = [f"{p} ({why})" for p, why in LOCAL_INPUTS.items() if not (self.registry.bank / p).exists()]
        if self.registry.root.resolve() == R.default_root().resolve():          # the authoritative registry
            require(not missing, "local inputs missing (restore them before registering anything): " +
                    "; ".join(missing))
        summ = AM.summary(value, base, spec, full=True, evidence=self.evidence or None)
        if self.evidence:
            require(not summ["external_evidence"]["required_missing"],
                    f"external evidence missing: {summ['external_evidence']['required_missing']}")
        self.spec, self._summary, self._decisions = spec, summ, dec
        return dict(canonical_sha256=summ["amendment"]["canonical_sha256"], decisions=len(dec),
                    external="checked" if self.evidence else "not requested (pass --evidence)")

    def methodology(self):
        chain = self.chain()
        rec = chain.find("methodology")
        if rec is None:
            body = dict(statement="pr48-decision-contract 1.1.0 is in force for PR 48 Commit 4-6 steps from this "
                                  "record (amendment registration)",
                        roadmap="Commit 4 is one Git commit with Steps 4A and 4B, made after Step 4B",
                        summary=self._summary, decisions=self._decisions,
                        effective_sha256=self._summary["effective_sha256"])
            rec = self.registry.register("methodology", None, body, inputs=METHODOLOGY_INPUTS)
            return dict(status="registered", seq=rec["seq"], content_sha256=rec["content_sha256"])
        require(rec["body"]["summary"]["amendment"]["canonical_sha256"] ==
                self._summary["amendment"]["canonical_sha256"], "the registered amendment is not the authenticated one")
        return dict(status="verified", seq=rec["seq"], content_sha256=rec["content_sha256"])

    def implementation(self):
        from . import comparators as C
        from . import traces as T
        chain = self.chain()
        rec = chain.find("comparator_implementation")
        if rec is None:
            check = selfcheck()
            require(check["passed"], f"self-checks failed: {check}")
            sp = self.spec
            body = dict(definitions=dict(comparators=sp["comparators"], status_rule=sp["comparators"]["status_rule"],
                                         lock=dict(rule=sp["constraints"]["fitting_lock"], ties=list(C.TIES),
                                                   coverage_min=str(C.COVERAGE_FLOOR),
                                                   retained_per_class_min=C.MIN_RETAINED,
                                                   c_ref_orderings=list(C.C_REF_ORDERINGS),
                                                   standalone=C.STANDALONE, seal=dict(run=C.SEAL_RUN,
                                                                                      content=C.SEAL_CONTENT)),
                                         primary_claim=sp["primary_claim"], screens=sp["screens"],
                                         iteration_records=sp["iteration_records"], stopping=sp["stopping"],
                                         outcomes=OUTCOMES, traces=T.TRACE_FIELDS,
                                         gate_rejections=sp["reporting"]["gate_rejections"]),
                        selfcheck=check, results="none: no lock, screen statistic or outer value exists yet")
            rec = self.registry.register("comparator_implementation", None, body, inputs=IMPLEMENTATION_INPUTS)
            return dict(status="registered", seq=rec["seq"])
        return dict(status="verified", seq=rec["seq"])

    def locks(self):
        from . import comparators as C
        chain, out, inp = self.chain(), {}, None
        for arm in ARMS:
            rec = chain.find("comparator_locks", arm)
            if rec is None:
                inp = inp or C.fitting_inputs()
                body, arrays = C.lock_arm(inp, self.spec, arm)
                rec = self.registry.register("comparator_locks", arm, body, arrays=arrays)
                state = "registered"
            else:
                state = "verified"
                if self.replay:
                    inp = inp or C.fitting_inputs()
                    body, _ = C.lock_arm(inp, self.spec, arm)
                    require(C.replay_matches(rec["body"], body), f"{arm}: the zero-fit replay differs from the seal")
                    state = "verified and replayed"
            self.sealed_arrays(rec)
            out[arm] = dict(status=state, seq=rec["seq"],
                            comparators={c: rec["body"]["comparators"][c]["status"] for c in C.COMPARATORS})
        return out

    def hypotheses(self):
        chain, out = self.chain(), {}
        self.sealed_arrays(*[chain.find("comparator_locks", a) for a in ARMS])
        draft = load_hypotheses(self.spec, self.registry.bank)
        digest = R.file_sha256_lf(self.registry.bank / HYPOTHESES)
        pending = [a for a in ARMS if chain.find("hypothesis", f"{a}.iteration1") is None]
        if pending and self.seal_hypotheses != digest:
            raise Stop(f"review {HYPOTHESES} before it is sealed write-once (irreversible); its LF SHA-256 is {digest}. "
                       f"To seal exactly that file, rerun with --seal-hypotheses {digest}"
                       + ("" if self.seal_hypotheses is None else
                          f" (the digest given, {self.seal_hypotheses}, is not the file's)"))
        for arm in ARMS:
            scope = f"{arm}.iteration1"
            rec = chain.find("hypothesis", scope)
            if rec is None:
                rec = self.registry.register("hypothesis", scope, hypothesis_body(draft, arm, chain, self.spec),
                                             inputs=[HYPOTHESES])
                chain = self.chain()
                out[arm] = dict(status="sealed", seq=rec["seq"], id=rec["body"]["id"])
            else:
                out[arm] = dict(status="verified", seq=rec["seq"], id=rec["body"]["id"])
        return out

    def release(self):
        from . import comparators as C
        rec = self.chain().find("comparator_release")
        state = "verified"
        if rec is None:
            rec = C.release(self.registry, self.spec)
            state = "released"
        self.sealed_arrays(rec)
        return dict(status=state, seq=rec["seq"], statuses=rec["body"]["statuses"])

    def screens(self):
        from . import screens as S
        res = dict(dispositions=S.run_all(self.registry))
        chain = self.chain()
        self.sealed_arrays(*[chain.find("screens", p) for p in S.PROTOTYPES])
        return res

    def corrections(self):
        import importlib
        chain, out, waiting = self.chain(), {}, []
        self.sealed_arrays(chain.find("comparator_release"), *[chain.find("comparator_locks", a) for a in ARMS])
        for arm in ARMS:
            scope = f"{arm}.iteration1"
            if chain.find("iteration_outcome", scope):
                out[arm] = "outcome recorded"
                continue
            impl = chain.find("correction_implementation", scope)
            if impl is None:
                waiting.append(arm)
                continue
            mod, _, fn = impl["body"]["runner"].partition(":")
            require(f"{mod.replace('.', '/')}.py" in impl["inputs"], f"{arm}: the runner is not a sealed input")
            getattr(importlib.import_module(mod), fn)(registry=self.registry, spec=self.spec, scope=scope)
            rec = self.chain().find("iteration_outcome", scope)
            require(rec, f"{arm}: the runner recorded no outcome")
            recorded_qualification(rec["body"], self.spec)
            out[arm] = "outcome recorded"
        if waiting:
            ids = {a: self.chain().find("hypothesis", f"{a}.iteration1")["body"]["id"] for a in waiting}
            raise Stop("correction code is written only after its hypothesis record is sealed (timing.iteration_1): "
                       + ", ".join(f"{a} {ids[a]} needs its correction_implementation record" for a in waiting))
        return out

    def dispositions(self):
        chain = self.chain()
        return {a: (chain.find("iteration_outcome", f"{a}.iteration1") or {}).get("body", {}).get("disposition")
                for a in ARMS}

    def second_iteration(self):
        """stopping.S4: a second iteration opens only on a newly observed, named limitation written as a hypothesis.
        Qualification closes it automatically; otherwise the person decides: a sealed iteration-2 hypothesis opens
        it, and --close-second-iteration ARM records that none is opened. Nothing is assumed either way."""
        chain, out, waiting = self.chain(), {}, []
        for arm in ARMS:
            rec = chain.find("second_iteration", arm)
            if rec:
                out[arm] = rec["body"]["decision"]
                continue
            o = chain.find("iteration_outcome", f"{arm}.iteration1")["body"]
            qualified = recorded_qualification(o, self.spec)
            if qualified:
                decision = "not opened: qualified at iteration 1"
            elif chain.find("hypothesis", f"{arm}.iteration2"):
                decision = "opened: iteration-2 hypothesis sealed"
            elif arm in self.close_second:
                decision = "not opened: no newly observed, named limitation (the person's decision)"
            else:
                waiting.append(arm)
                continue
            rec = self.registry.register("second_iteration", arm, dict(
                decision=decision, rule="stopping.S4", iteration1_outcome=o["outcome"],
                iterations_remaining=1 if decision.startswith("opened") else 0, qualified=qualified))
            out[arm] = decision
        if waiting:
            raise Stop("a second iteration opens only on a newly observed, named limitation written as a hypothesis "
                       f"(stopping.S4): {', '.join(waiting)} need your decision: seal an iteration-2 hypothesis, or rerun "
                       f"with --close-second-iteration {' '.join(waiting)}")
        return out

    # ------------------------------------------------------------------ the loop
    def run(self, through: Optional[str] = None) -> Dict[str, Any]:
        last = self.STAGES.index(through) if through else len(self.STAGES) - 1
        for i, name in enumerate(self.STAGES[:last + 1]):
            t0 = time.monotonic()
            self.log(f"[{i + 1}/{len(self.STAGES)}] {name} ...")
            try:
                res = getattr(self, name)()
                self.report["stages"][name] = dict(state="done", seconds=round(time.monotonic() - t0, 1),
                                                   result=res)
                self.log(f"      done ({self.report['stages'][name]['seconds']} s)")
            except Stop as exc:
                self.report["stages"][name] = dict(state="waiting", dependency=str(exc))
                self.report["stopped_at"] = name
                self.log(f"      waiting: {exc}")
                break
            except Exception as exc:                       # recorded, never hidden; nothing later runs
                import traceback
                self.report["stages"][name] = dict(state="failed", error=f"{type(exc).__name__}: {exc}",
                                                   trace=traceback.format_exc()[-3000:])
                self.report["stopped_at"] = name
                self.log(f"      FAILED: {type(exc).__name__}: {exc}")
                break
        self.report["finished"] = R.utc_now()
        states = [v["state"] for v in self.report["stages"].values()]
        self.report["outcome"] = ("failed" if "failed" in states else "waiting" if "waiting" in states else
                                  "complete" if len(states) == last + 1 else "partial")
        try:
            chain = self.chain()
            self.report["registry"] = [dict(seq=r["seq"], kind=r["kind"], scope=r["scope"],
                                            content_sha256=r["content_sha256"]) for r in chain.records]
        except K.ContractError as exc:
            self.report["registry"] = f"not verifiable: {exc}"
            self.report["outcome"] = "failed"
        self.report["report_complete"] = True
        return self.report


EXIT = dict(complete=0, partial=0, waiting=3, failed=1)


def write_report(path: Path, report: Mapping[str, Any]) -> None:
    """Write the report atomically: a reader sees either the whole report or none."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    import os
    os.replace(tmp, path)


def replay_results(registry: "R.Registry", spec: Mapping[str, Any], *, detail: bool = False) -> Dict[str, Any]:
    """Recompute every sealed result record from its authenticated inputs (zero fits) and compare its body AND every
    array (names, digest, dtype, shape and values in row order) with the sealed identities and the verified local
    arrays: comparator locks, the comparator release (outer labels already released by it) and the screens. A
    record whose local arrays are absent or corrupted does not replay. ``detail`` returns the comparison of each."""
    from . import comparators as C
    from . import curves as CV
    from . import screens as S
    chain = registry.verify(inputs=False)
    out: Dict[str, Any] = {}

    def compare(key, rec, body, arrays, part=None):
        try:
            local = registry.load_arrays(rec)
        except K.ContractError as exc:
            out[key] = dict(ok=False, body=None, arrays=f"sealed arrays unavailable: {exc}")
            return
        sealed_body = rec["body"] if part is None else rec["body"][part]
        b = C.replay_matches(sealed_body, body)
        a = R.same_arrays(rec, local, arrays)
        out[key] = dict(ok=bool(b and a["ok"]), body=b, arrays=a)
    locks = {a: chain.find("comparator_locks", a) for a in ARMS}
    if any(locks.values()):
        inp = C.fitting_inputs()
        for arm, rec in locks.items():
            if rec:
                body, arrays = C.lock_arm(inp, spec, arm)
                compare(f"comparator_locks:{arm}", rec, body, arrays)
    rel = chain.find("comparator_release")
    if rel:
        bound = CV.bind(C.SEAL_RUN, root=K.ROOT, content_sha256=C.SEAL_CONTENT, arrays=True, only=C.SEAL_ARRAYS)
        arms, keep = C.release_body(spec, {a: locks[a]["body"] for a in ARMS}, bound["arrays"])
        compare("comparator_release", rel, arms, keep, part="arms")
    done = [p for p in S.PROTOTYPES if chain.find("screens", p)]
    if done:
        for p, (body, arrays) in S.bodies(done).items():
            compare(f"screens:{p}", chain.find("screens", p), body, arrays)
    return out if detail else {k: v["ok"] for k, v in out.items()}


def revise(registry: "R.Registry", spec: Mapping[str, Any], *, files: Sequence[str], reason: str,
           failure: str) -> Dict[str, Any]:
    """A registered implementation revision (registry kind implementation_revision): only implementation files
    sealed by the comparator implementation, after the self-checks pass and every sealed result replays
    identically under the revised code. Refused otherwise; nothing is replaced."""
    chain = registry.verify(inputs=False)
    require(chain.find("comparator_implementation"), "nothing to revise: the implementation is not registered")
    require(reason.strip() and failure.strip(), "a revision names its reason and the failure that prompted it")
    owner, sealed = {}, chain.sealed()
    for r in chain.records:
        for f in r["inputs"]:
            owner[f] = r["kind"]
    for f in files:
        require(owner.get(f, "comparator_implementation") in ("comparator_implementation", "implementation_revision"),
                f"{f} is sealed by the {owner.get(f)} record: not a revisable implementation file")
    changed = [f for f in files if f not in sealed or R.file_sha256_lf(registry.bank / f) != sealed[f][0]]
    require(changed, "nothing to revise: every listed file equals its seal")
    check = selfcheck()
    require(check["passed"], f"self-checks fail under the revised code: {check}")
    replays = replay_results(registry, spec, detail=True)
    require(all(v["ok"] for v in replays.values()),
            f"a sealed result does not replay under the revised code: {replays}")
    scope = f"r{len(chain.all('implementation_revision')) + 1}"
    return registry.register("implementation_revision", scope, dict(
        reason=reason, failure=failure, modifies=sorted(files), selfcheck=check, replays=replays,
        results_replaced=0), inputs=files)


def implement(registry: "R.Registry", *, arm: str, runner: str, files: Sequence[str], reason: str,
              modifies: Sequence[str] = ()) -> Dict[str, Any]:
    """Register an arm's iteration-1 correction implementation (stage 8's dependency): the runner and its files,
    sealed after the arm's hypothesis record (timing.iteration_1). A file sealed earlier is re-sealed only when it is
    listed in ``modifies`` and the registry permits it; nothing is replaced."""
    import importlib
    require(arm in ARMS, f"unknown arm {arm!r}")
    scope = f"{arm}.iteration1"
    chain = registry.verify(inputs=True)
    hyp = chain.find("hypothesis", scope)
    require(hyp is not None, f"{scope}: the hypothesis record is not sealed, and correction code comes only after it "
                             "(timing.iteration_1)")
    require(chain.find("iteration_outcome", scope) is None, f"{scope}: an outcome is already recorded")
    require(reason.strip(), "an implementation names its reason")
    mod, sep, fn = runner.partition(":")
    require(sep and mod.startswith("selective_cascade.") and fn.isidentifier(),
            "the runner is 'selective_cascade.<module>:<function>'")
    files = sorted(set(files))
    require(f"{mod.replace('.', '/')}.py" in files, f"the runner's module {mod} must be among the sealed files")
    require(set(modifies) <= set(files), "every modified file is sealed by this record")
    require(callable(getattr(importlib.import_module(mod), fn, None)), f"{runner} is not callable")
    return registry.register("correction_implementation", scope, dict(
        runner=runner, modifies=sorted(modifies), reason=reason,
        hypothesis=dict(id=hyp["body"]["id"], seq=hyp["seq"], content_sha256=hyp["content_sha256"])), inputs=files)


def status(registry: Optional["R.Registry"] = None) -> Dict[str, Any]:
    reg = registry or R.Registry()
    chain = reg.verify(inputs=True)
    have = [(r["kind"], r["scope"]) for r in chain.records]
    return dict(records=len(have), present=[f"{k}{':' + s if s else ''}" for k, s in have])


def package(out: Path, registry: Optional["R.Registry"] = None) -> Dict[str, Any]:
    """Copy the verified registry (records and local arrays) to ``out`` (outside the repository) with SHA256SUMS."""
    import hashlib
    reg = registry or R.Registry()
    if not reg.root.is_dir():
        return dict(records=0, note="no registry yet: nothing to package")
    chain = reg.verify(inputs=True, arrays=True)
    out = Path(out)
    require(not str(out.resolve()).startswith(str(K.BANK.resolve())), "package outside the repository")
    dest = out / f"step4a_registry_{time.strftime('%Y%m%d_%H%M%S')}"
    shutil.copytree(reg.root, dest)
    sums = []
    for p in sorted(dest.rglob("*")):
        if p.is_file():
            sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(dest).as_posix()}")
    (dest / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="ascii")
    archive = shutil.make_archive(str(dest), "zip", dest)
    return dict(folder=str(dest), zip=archive, zip_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
                records=len(chain.records), files=len(sums))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m selective_cascade.step4a", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run every authorized stage in order, resuming after the last completed one")
    r.add_argument("--evidence", type=Path, nargs="*", default=[], help="external evidence folders (stage 1)")
    r.add_argument("--through", choices=Workflow.STAGES, default=None, help="stop after this stage")
    r.add_argument("--replay", action="store_true", help="recompute sealed comparator locks and compare (zero fits)")
    r.add_argument("--report", type=Path, default=None, help="also write the JSON report here (outside the repo)")
    r.add_argument("--close-second-iteration", nargs="*", default=[], choices=ARMS, metavar="ARM",
                   help="record that no second iteration is opened for these arms (stopping.S4)")
    r.add_argument("--seal-hypotheses", metavar="SHA256", default=None,
                   help="seal the reviewed hypothesis drafts: their LF SHA-256 (printed when stage 5 waits)")
    sub.add_parser("status", help="list the registered records (read-only)")
    sub.add_parser("selfcheck", help="the synthetic self-checks (read-only)")
    p = sub.add_parser("package", help="copy the verified registry with SHA256SUMS and a zip to a folder")
    p.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("revise", help="register a corrected implementation file (after a stage failure)")
    v.add_argument("--files", nargs="+", required=True, help="repository-relative implementation files")
    v.add_argument("--reason", required=True)
    v.add_argument("--failure", required=True, help="the stage failure that prompted the revision")
    sub.add_parser("replay", help="recompute every sealed result, arrays included, and compare (zero fits)")
    m = sub.add_parser("implement", help="register an arm's correction implementation (after its hypothesis)")
    m.add_argument("--arm", required=True, choices=ARMS)
    m.add_argument("--runner", required=True, help="selective_cascade.<module>:<function>")
    m.add_argument("--files", nargs="+", required=True, help="repository-relative files to seal (the runner's included)")
    m.add_argument("--modifies", nargs="*", default=[], help="files sealed earlier that this record re-seals")
    m.add_argument("--reason", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "implement":
        rec = implement(R.Registry(), arm=a.arm, runner=a.runner, files=a.files, reason=a.reason, modifies=a.modifies)
        print(json.dumps(dict(status="registered", seq=rec["seq"], scope=rec["scope"]), indent=1))
        return 0
    if a.cmd in ("revise", "replay"):
        from . import amendment as AM
        spec = AM.read(full=False)[2]
        if a.cmd == "replay":
            res = replay_results(R.Registry(), spec, detail=True)
            print(json.dumps(res, indent=1, default=str))
            return 0 if all(v["ok"] for v in res.values()) else 1
        rec = revise(R.Registry(), spec, files=a.files, reason=a.reason, failure=a.failure)
        print(json.dumps(dict(status="registered", seq=rec["seq"], scope=rec["scope"]), indent=1))
        return 0
    if a.cmd == "run":
        rep = Workflow(evidence=a.evidence, replay=a.replay, seal_hypotheses=a.seal_hypotheses,
                       close_second=a.close_second_iteration).run(a.through)
        if a.report:
            write_report(a.report, rep)
        print(json.dumps(rep, indent=1, default=str))
        return EXIT[rep["outcome"]]
    if a.cmd == "status":
        print(json.dumps(status(), indent=1))
        return 0
    if a.cmd == "selfcheck":
        res = selfcheck()
        print(json.dumps(res, indent=1))
        return 0 if res["passed"] else 1
    print(json.dumps(package(a.out), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
