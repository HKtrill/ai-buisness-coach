"""The Commit 5 record: authenticated inputs, tracked facts, checks and one write-once record. Zero estimator fits.

``collect`` reads the sealed stores through the readers the earlier steps wrote (each authenticates what it loads):
the registry and its comparator release, the Commit 2 comparator-curve seal, and every scored policy's outer node.
``tracked`` reads the committed lock, evaluation and outcome records. ``build`` computes the record from both and
refuses to return one whose points differ from the committed evaluations. ``execute`` writes it once, under
``research_logs/pr48/c5_<time>/``; with a record present it recomputes and compares instead.

The labels were released before (registry record 8 and earlier); nothing here releases one, fits a model, moves a cut or
reads the closed test population. The record names its sources by content digest and binds no file or array."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from .. import contract as K
from ..model_evidence import dependencies as D
from . import measures as M
from .measures import require

RECORD = "operating_policies"
#: evaluation record of every policy that reached outer scoring, and the action the evaluation describes
EVALUATIONS = {"GLASS-A0": ("a0_evaluation", "filter+pass1+pass2"), "G-1": ("g1_evaluation", "filter+pass1+pass2"),
               "R-1": ("r1_evaluation", "locked"), "OPAQUE-B0": ("opaque_evaluation", "locked"),
               "OPAQUE-A0": ("opaque_evaluation", "locked"), "A0-L": ("a0l_evaluation", "joint")}
#: registry scope of each correction iteration (R-1's outcome is in the refinement ledger)
ITERATIONS = {"G-1": "glass.iteration1", "G-2": "glass.iteration2", "A0-L": "opaque.iteration1"}
COMMITS = {"GLASS-A0": "Commit 2", "OPAQUE-B0": "Commit 3", "OPAQUE-A0": "Commit 3"}
CURVES = ("reliability", "margin", "standalone")
CODE = tuple(f"selective_cascade/closeout/{n}.py" for n in (
    "__init__", "__main__", "accounting", "measures", "qualification", "record")) + (
    "selective_cascade/a0.py", "selective_cascade/amendment.py", "selective_cascade/step4a.py",
    "selective_cascade/corrections/refinement.py", "selective_cascade/comparators.py", "selective_cascade/contract.py",
    "selective_cascade/evaluation.py",
    "selective_cascade/curves.py", "selective_cascade/registry.py", "selective_cascade/model_evidence/dependencies.py",
    "selective_cascade/model_evidence/error_review.py", "feature_research/stage_value.py", "selective5b/selective.py",
    "corrected_cascade/store.py", "research_logs/pr48/decision_contract_v1.json",
    "research_logs/pr48/decision_contract_amendment_v1_1.json",
    "research_logs/pr48/decision_contract_amendment_v1_2.json")
#: Phase 3 designation (retention.designation): the person's decision of 2026-12-24, before any economic scenario.
#: Each rationale says why the policy is distinct; the axes are filled in from the computed contrasts.
DESIGNATED = {
    "OPAQUE-B0": "dual one-sided heads that answer more rows: the largest automatic coverage of the executed OPAQUE "
                 "policies, at an NPV just under its floor",
    "OPAQUE-A0": "two-pass forest that defers more: the highest NPV of the executed policies and about half as many "
                 "subscribers issued as negatives as OPAQUE-B0, at much lower coverage"}
NOT_DESIGNATED = {
    "R-1": "not designated by PR 48 (decision-contract amendment 1.2.0, dispositions.designation); Phase 3 can add it "
           "by its own registration"}
#: Inherited settings that were not chosen on fitting rows alone, already disclosed by earlier commits.
INHERITED = {
    "OPAQUE-A0": "the PR 37 forest profile was tuned on all training rows, the outer rows included",
    "A0-L": "the PR 37 forest profile was tuned on all training rows, the outer rows included",
    **{p: "the inherited rule gates were set by hand in PRs 33-36 with historical out-of-fold results visible"
       for p in ("GLASS-A0", "G-1", "G-2", "R-1")}}


# =========================================================================== inputs
def specification() -> Dict[str, Any]:
    """The effective decision contract 1.1.0 (authenticated by its pins)."""
    from .. import amendment as AM
    return AM.specification()


def aligned(outer: Mapping[str, Any], seal: Mapping[str, Any], common: Mapping[str, Any]) -> None:
    """The release, the seal and every array read from them describe the same rows, in the same order, with the same folds
    and labels: the contract's common rows (``populations.common_rows``)."""
    rows, y, fold = (np.asarray(outer[k]) for k in ("rows", "y", "fold"))
    sizes = [int((fold == k).sum()) for k in M.FOLDS]
    require(len(rows) == common["rows"] == len(np.unique(rows)) and int((y == 1).sum()) == common["positives"]
            and int((y == 0).sum()) == common["negatives"] and sizes == list(common["folds"]),
            "the outer rows are not the contract's common rows")
    require(all(np.array_equal(np.asarray(seal[k]).astype(np.int64), np.asarray(outer[k]).astype(np.int64))
                for k in ("rows", "y", "fold")), "the comparator curves and the release describe different rows, folds or labels")
    per_row = [k for k in seal if k.endswith((".native", ".reliability", ".margin", ".full", ".confidence"))]
    require(all(np.shape(seal[k]) == (len(rows),) for k in per_row), "a sealed row-level array has another length")
    held = [[int(((fold == k) & (y == 1)).sum()), int(((fold == k) & (y == 0)).sum())] for k in M.FOLDS]
    for k in (k for k in seal if k.endswith(".counts")):
        tp, fp, fn, tn = np.asarray(seal[k])[-1].T                         # the full-coverage set, folds x cells
        require([[int(a), int(b)] for a, b in zip(tp + fn, fp + tn)] == held, f"{k} does not cover the common rows")
    for arm in ("glass", "opaque"):
        for c, x in outer["comparators"][arm].items():
            require(x["actions"] is None or np.shape(x["actions"]) == (len(rows),), f"{arm} {c}: another length")


def collect() -> Dict[str, Any]:
    """The local arrays, each through the reader that authenticates it."""
    from .. import comparators as C
    from .. import curves as CV
    from .. import evaluation as E
    from .. import registry as R
    from ..model_evidence.error_review import _outer_node
    outer = E.outer_inputs(R.Registry())
    names = ("rows", "y", "fold") + tuple(f"{a}.{x}" for a in E.ARMS for x in
                                          ("native", "conf.reliability", "conf.margin", "standalone.full",
                                           "standalone.confidence", *(f"{c}.counts" for c in CURVES)))
    seal = CV.bind(C.SEAL_RUN, root=K.ROOT, content_sha256=C.SEAL_CONTENT, arrays=True, only=names)["arrays"]
    require(set(seal) == set(names), f"the comparator-curve seal lacks {sorted(set(names) - set(seal))}")
    aligned(outer, seal, specification()["populations"]["common_rows"])
    actions = {}
    for p, (_, key) in EVALUATIONS.items():
        node = _outer_node(p)
        require(np.array_equal(np.asarray(node["rows"], np.int64), outer["rows"]) and
                np.array_equal(np.asarray(node["fold"]).astype(int), outer["fold"]) and
                ("y" not in node or np.array_equal(np.asarray(node["y"]).astype(int), outer["y"])),
                f"{p}: the stored outer actions are not aligned to the common rows, folds and labels")
        actions[p] = np.asarray(node[f"action.{key}"]).astype(int)
    return dict(y=outer["y"], fold=outer["fold"], rows=outer["rows"], comparators=outer["comparators"], seal=seal,
                actions=actions, release=outer["release"], curves=C.SEAL_CONTENT)


def authority() -> Dict[str, Any]:
    """The registered statements a qualification is checked against, each authenticated by its own reader: contract 1.1.0
    (pins), amendment 1.2.0 (pin), the registry chain and the refinement ledger (digests, sidecars, sealed inputs)."""
    from .. import amendment as AM
    from .. import registry as R
    from ..corrections import refinement as F
    registry = R.Registry()
    chain, ledger = registry.verify(inputs=True), F.Ledger(registry=registry)
    ledger.verify(inputs=True)
    amendment, _, spec = AM.read()
    return dict(spec=spec, amendment=amendment, refinement=F.amendment(), chain=chain,
                outcomes=dict({p: chain.find("iteration_outcome", s) for p, s in ITERATIONS.items()},
                              **{"R-1": ledger.find("refinement_outcome")}),
                screens={p: chain.find("screens", p) for p in D.POLICIES},
                decisions={a: (chain.find("second_iteration", a) or {}).get("body") for a in ("glass", "opaque")})


def tracked(auth: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The committed lock, evaluation and outcome records of every executed policy, authenticated, with the qualification
    they establish (``qualification.conclude``)."""
    from feature_research import research_records as records
    from . import qualification as Q
    auth = dict(auth or authority())
    out: Dict[str, Any] = {}
    for p, pol in D.POLICIES.items():
        run = PurePosixPath(pol.run)

        def read(name):
            return records.read_run_record(run.name, name, root=K.ROOT / run.parent)
        ev = read(EVALUATIONS[p][0]) if p in EVALUATIONS else None
        body = None if ev is None else (ev["prototypes"][p] if "prototypes" in ev else ev.get("descriptive") or ev)
        locks, outcome = read(pol.locks), auth["outcomes"].get(p)
        require((p in COMMITS) == (outcome is None), f"{p}: its outcome record is missing or unexpected")
        out[p] = dict(locks=locks, evaluation=body, outcome=None if outcome is None else outcome["body"], record=ev,
                      screens=auth["screens"][p], second_iteration=auth["decisions"][pol.arm],
                      names=dict(run=run.name, locks=pol.locks, evaluation=EVALUATIONS.get(p, (None,))[0]),
                      digests=dict(locks=locks["content_sha256"], evaluation=None if ev is None else ev["content_sha256"],
                                   outcome=None if outcome is None else outcome["content_sha256"]))
    auth["commit2_locks"] = out["GLASS-A0"]["digests"]["locks"]
    for p, t in out.items():
        t["qualification"] = Q.conclude(p, t, auth)
    require(auth["refinement"]["dispositions"]["designation"] == "not designated by PR 48" and not set(DESIGNATED) &
            set(NOT_DESIGNATED), "amendment 1.2.0 no longer leaves R-1 undesignated")
    return out


# =========================================================================== facts from the tracked records
def _rule(r: Mapping[str, Any]) -> str:
    return " & ".join(f"{n}={v}" for n, v in r["conditions"])


def fold_choices(policy: str, locks: Mapping[str, Any]) -> Dict[str, Any]:
    """What each fold locked: status, cuts and (GLASS) the selected rules with their fitting rows / subscribers."""
    out = {}
    for k in map(str, M.FOLDS):
        f = locks["folds"][k]
        if D.POLICIES[policy].architecture == "glass_arbiter":
            out[k] = dict(status=f["status"], issues_through=f.get("candidate"),
                          cuts=dict(positive=f["filter"]["cut_positive"], negative=f["filter"]["cut_negative"]),
                          rules={s: [f"{_rule(r)} ({r['support_rows']}/{r['support_positives']})"
                                     for r in f["rules"].get(s) or []] for s in ("pass1", "pass2")})
        elif D.POLICIES[policy].architecture == "opaque_heads":
            out[k] = dict(status=f["status"], cuts=dict(positive=f["lock"]["cut_positive"],
                                                        negative=f["lock"]["cut_negative"]))
        else:
            out[k] = dict(status=f["status"], cuts=dict(pass1=f["thresholds"]["t1"], pass2=f["thresholds"]["t2"]))
    return out


def _closing(tr: Mapping[str, Any]) -> Dict[str, List[str]]:
    """The candidates that count in K (``comparisons.multiplicity.k_count``): every one that reached outer scoring,
    infeasible ones included, held against the K that the arm's last committed evaluation used."""
    out = {}
    for arm, last in (("glass", "R-1"), ("opaque", "A0-L")):
        out[arm] = [p for p in EVALUATIONS if D.POLICIES[p].arm == arm]
        ev = tr[last]["evaluation"]
        recorded = (ev.get("comparisons") or ev["R1_R2"])["selection_adjusted"]["K"]
        require(recorded == len(out[arm]), f"{arm}: K is {len(out[arm])}, but {last}'s evaluation recorded {recorded}")
    return out


def designation(policies: Mapping[str, Any], spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Phase 3 designation per arm. A designated policy must hold an eligible label with every floor met or
    near-feasible and recall met; the cap and the order are the contract's."""
    rule, out = spec["retention"]["designation"], {}
    for arm in ("glass", "opaque"):
        ref = spec["references"]["corrected_selective"]["operating_point"][arm]
        chosen = {}
        for p, why in DESIGNATED.items():
            if policies[p]["arm"] != arm:
                continue
            v = policies[p]
            require(v["label"] in rule["order"] and set(v["floors"].values()) <= {"met", "near-feasible"} and
                    v["floors"]["effective_recall"] == "met", f"{p} is not eligible for designation ({v['label']})")
            shown = v["label"] == "demonstrated_axis_advantage"
            chosen[p] = dict(label=v["label"], rationale=why, inherited=INHERITED.get(p),
                             axes=M.advantages(v["contrasts"], demonstrated=shown))
        require(len(chosen) <= rule["max_non_reference_per_arm"], f"{arm}: more than the designation cap")
        others = {p: NOT_DESIGNATED.get(p) or (
            "not eligible: retention label " + v["label"].replace("_", " ")) for p, v in policies.items()
                  if v["arm"] == arm and p not in chosen}
        out[arm] = dict(reference=ref, designated=chosen, not_designated=others,
                        reference_note="always designated; PR 47 locked it per outer fold, and no full-population lock "
                                       "of it exists")
    return dict(arms=out, rule="retention.designation (contract 1.1.0)", cap=rule["max_non_reference_per_arm"],
                decided="the repository owner on 2026-12-24", frozen="before any Phase 3 economic scenario",
                meaning="designation keeps a predictive trade-off available to the economic evaluation. It is not a "
                        "qualification: neither OPAQUE policy improved on its reference under the registered criteria, "
                        "and failing them does not establish economic inferiority")


def dispositions(p: str, qualification: Mapping[str, Any], label: Optional[str]) -> Dict[str, Any]:
    """The five levels of ``dispositions`` for one policy. The first comes from the policy's authoritative records
    (``qualification.conclude``); designation is the person's separate decision, and neither implies the other."""
    q = qualification["qualified"]
    return dict(statistical_qualification=f"{'qualified' if q else 'not qualified'}: {qualification['statement']}",
                experimental_preservation="preserved (automatic, uncapped)",
                phase3_designation="designated" if p in DESIGNATED else "not designated",
                full_training="eligible under full_training.rule" if q else "not eligible (qualifying architectures only)",
                deployment_eligibility="not conferred by PR 48 (Phase 3 only)", retention_label=label)


# =========================================================================== the record
def _same_counts(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    return all(int(a[k]) == int(b[k]) for k in M.CELLS)


def differences(recorded: Any, computed: Any, where: str = "") -> List[str]:
    """Where a recomputed value differs from its committed one: the same keys, exact integers and text, and floats within
    an absolute 1e-12 (every quantity compared here is a share, a share's difference or a level)."""
    if isinstance(recorded, Mapping) and isinstance(computed, Mapping):
        keys = sorted(set(recorded) | set(computed))
        return [d for k in keys for d in ([f"{where}{k}: only in one"] if (k in recorded) != (k in computed)
                                          else differences(recorded[k], computed[k], f"{where}{k}."))]
    if isinstance(recorded, (list, tuple)) and isinstance(computed, (list, tuple)):
        if len(recorded) != len(computed):
            return [f"{where[:-1]}: {len(recorded)} items against {len(computed)}"]
        return [d for i, (a, b) in enumerate(zip(recorded, computed)) for d in differences(a, b, f"{where}{i}.")]
    if isinstance(recorded, float) and isinstance(computed, float):
        return [] if abs(recorded - computed) <= 1e-12 else [f"{where[:-1]}: {recorded} against {computed}"]
    return [] if type(recorded) is type(computed) and recorded == computed else [f"{where[:-1]}: {recorded} against {computed}"]


def r1_differences(inp: Mapping[str, Any], tr: Mapping[str, Any]) -> List[str]:
    """R-1's committed coverage contrast against C_ref (every field, the five fold benefits included) against the same
    contrast computed from the stored actions by the sealed function."""
    from ..comparators import coverage_contrast
    saved = tr["R-1"]["record"]["assessment"]["comparators"]["C_ref"]["contrast"]
    return differences(saved, coverage_contrast(inp["y"], inp["fold"], inp["actions"]["R-1"],
                                                inp["comparators"]["glass"]["C_ref"]["actions"], saved["m"], saved["margin"]))


def references(inp: Mapping[str, Any], tr: Mapping[str, Any], spec: Mapping[str, Any]) -> Dict[str, Any]:
    """The full-coverage calls and the kept reference of each arm, in their registered roles (contract ``references``).
    The kept reference's values are PR 47's, as the arm's committed evaluations carry them."""
    from ..comparators import action_point
    from ..curves import STANDALONE
    out = {}
    for arm in ("glass", "opaque"):
        kept = [t["evaluation"]["context"]["pr47_reference"] for p, t in tr.items()
                if D.POLICIES[p].arm == arm and (t["evaluation"] or {}).get("context")]
        name = spec["references"]["corrected_selective"]["operating_point"][arm]
        require(kept and all(k == kept[0] for k in kept) and kept[0]["policy"] == name,
                f"{arm}: the committed evaluations disagree on the corrected reference")
        out[arm] = dict(native=dict(pooled=action_point(inp["y"], inp["seal"][f"{arm}.native"]),
                                    role="full-coverage corrected calls: the base of the recall concession and of error "
                                         "enrichment"),
                        standalone=dict(cell=STANDALONE[arm], pooled=action_point(inp["y"], inp["seal"][f"{arm}.standalone.full"]),
                                        role="full-coverage calls of the designated standalone"),
                        kept=dict(kept[0], role="the arm's fallback; always designated"))
    return out


def _risk(ends: Mapping[str, Any], seal, arm, y) -> Dict[str, Any]:
    """R1 and R2 as the committed evaluations recorded them, with the matched comparator's own shares."""
    out = {}
    for e, x in ends.items():
        m = x["match"]
        if m["status"] != "matched":
            out[e] = dict(status=m["status"])
            continue
        c = m["comparator"]
        counts = np.asarray(seal[f"{arm}.{c['ordering']}.counts"]).sum(axis=1)
        i = int(np.argmin(np.abs(counts.sum(axis=1) / len(y) - c["coverage"])))
        from ..comparators import point
        pt = point(*(int(v) for v in counts[i]), len(y), int(np.sum(y)))
        out[e] = dict(status="matched", comparator=c["ordering"], coverage=pt["coverage"], policy=x["candidate_risk"],
                      reference=x["reference_risk"], relative_reduction=x["relative_reduction"],
                      reference_precision=pt["precision"], reference_npv=pt["npv"],
                      reference_effective_recall=pt["effective_recall"],
                      same_risk=abs(pt["selective_risk"] - x["reference_risk"]) < 1e-12)
    return out


def build(inp: Mapping[str, Any], tr: Mapping[str, Any], spec: Mapping[str, Any]) -> Dict[str, Any]:
    """The record's content; raises when a recomputed value differs from its committed record."""
    from ..comparators import action_point
    from . import accounting as A
    from . import qualification as Q
    y, fold, seal = np.asarray(inp["y"]).astype(int), np.asarray(inp["fold"]).astype(int), inp["seal"]
    P, n, checks = int(y.sum()), len(y), []
    aligned(inp, seal, spec["populations"]["common_rows"])
    refs, counted = references(inp, tr, spec), _closing(tr)

    def check(name, ok):
        checks.append(dict(check=name, passed=bool(ok)))
    check("rows, folds and labels: the release, the sealed curves and every row-level array describe the contract's common "
          "rows", True)                                                      # aligned() stops the record otherwise
    tests = spec["comparisons"]["multiplicity"]["axis_family"]["tests"]
    policies: Dict[str, Any] = {}
    for p, t in tr.items():
        arm = D.POLICIES[p].arm
        floors, tol = spec["constraints"]["floors"][arm], spec["constraints"]["outer_achievement"]["tolerance"][arm]
        locked = t["locks"]["status"] == "locked" and p in EVALUATIONS
        v: Dict[str, Any] = dict(arm=arm, commit=COMMITS.get(p, "Commit 4"), scored=p in EVALUATIONS, locked=locked,
                                 outcome=t["outcome"]["outcome"] if t["outcome"] else t["locks"]["status"],
                                 source=t["digests"], fold_choices=fold_choices(p, t["locks"]), contrasts=None,
                                 matched=dict(status="undefined", reason="no locked operating point in every fold"
                                              if p in EVALUATIONS else "never scored on outer rows"))
        if p in EVALUATIONS:
            a, ev = np.asarray(inp["actions"][p]).astype(int), t["evaluation"]
            pt = action_point(y, a)
            folds = {str(k): action_point(y[fold == k], a[fold == k]) for k in M.FOLDS}
            nested = ev.get("candidates") or ev.get("components")
            recorded = ev.get("pooled") or nested["filter+pass1+pass2"]["pooled"]
            rec_folds = ev.get("folds") or nested["filter+pass1+pass2"]["folds"]
            check(f"{p}: pooled and fold counts equal the committed evaluation",
                  _same_counts(pt, recorded) and all(_same_counts(folds[k], rec_folds[k]) for k in folds))
            enr = M.enrichment(y, a, seal[f"{arm}.native"])
            check(f"{p}: pooled enrichment equals the committed evaluation",
                  abs(enr["pooled"]["ratio"] - recorded["enrichment"]) < 1e-12)
            if "native" in ev:
                check(f"{p}: the native calls equal the committed evaluation's", _same_counts(refs[arm]["native"]["pooled"],
                                                                                             ev["native"]))
            given = K.concession(int(refs[arm]["native"]["pooled"]["tp"]), int(pt["tp"]), P)
            if "concession" in ev:
                check(f"{p}: the recall concession equals the committed evaluation's", not differences(ev["concession"], given))
            sd = M.fold_sd([f["coverage"] for f in folds.values()])
            v.update(pooled=pt, recall_concession=given, intervals=M.intervals(pt), floors=K.achievement(pt, floors, tol),
                     folds={k: dict(coverage=f["coverage"], precision=f["precision"], npv=f["npv"],
                                    effective_recall=f["effective_recall"], selective_risk=f["selective_risk"],
                                    support=M.class_support(f)) for k, f in folds.items()},
                     stability=dict(fold_coverage_sd=sd, met=sd <= .05), support=M.class_support(pt), enrichment=enr,
                     starting_npv=dict(target=dict(glass=.967, opaque=.963)[arm],
                                       attained=pt["npv"] >= dict(glass=.967, opaque=.963)[arm]),
                     frontier=M.nested_frontier(dict(nested, **({"as locked": dict(pooled=pt)} if p == "R-1" else {})),
                                                floors, tol))
            if locked:
                v["contrasts"] = M.axis_contrasts(y, fold, a, inp["comparators"][arm], tests)
                ends = (ev.get("comparisons") or ev.get("R1_R2"))["endpoints"]
                per = {o: M.matched_points(y, pt, seal[f"{arm}.native"], seal[f"{arm}.conf.{o}"])
                       for o in ("reliability", "margin")}
                v["matched"] = dict(status="descriptive", corrected_cascade=per, envelope=M.envelope(per),
                                    standalone=M.matched_points(y, pt, seal[f"{arm}.standalone.full"],
                                                                seal[f"{arm}.standalone.confidence"]),
                                    risk_at_matched_coverage=_risk(ends, seal, arm, y))
                check(f"{p}: the matched-risk comparators are the committed ones",
                      all(x.get("same_risk", True) for x in v["matched"]["risk_at_matched_coverage"].values()))
        v["label"] = M.retention_label(locked, v.get("floors"), v["contrasts"], t["qualification"]["qualified"])
        v["qualification"] = t["qualification"]
        v["dispositions"] = dispositions(p, t["qualification"], v["label"])
        policies[p] = v
    apart = r1_differences(inp, tr)
    checks.append(dict(check="R-1: every field of the committed coverage contrast against C_ref is reproduced (verdict, "
                             "benefit, interval, the five fold benefits, their SD, positive folds, level, margin, m and "
                             "replicates)", passed=not apart, differences=apart))
    comps = {arm: {c: dict(status=x["status"], pooled=None if x["actions"] is None else action_point(y, x["actions"]))
                   for c, x in inp["comparators"][arm].items()} for arm in ("glass", "opaque")}
    for arm in comps:
        for x in comps[arm].values():
            x["intervals"] = None if x["pooled"] is None else M.intervals(x["pooled"])
    check("no comparator is exact, as R-1's committed assessment states",
          not any(x["status"] == "exact" for arm in comps.values() for x in arm.values())
          and tr["R-1"]["record"]["assessment"]["claim"]["exact"] == [])
    failing = [c["check"] + (f" {c['differences']}" if c.get("differences") else "") for c in checks if not c["passed"]]
    require(not failing, f"the recomputed values differ from the committed records: {failing}")
    return dict(
        kind="pr48.commit5_operating_policies/1", contract=dict(id=spec["id"], version=spec["version"]),
        scope="zero estimator fits; no new cut, rule or policy; labels released by earlier records only; development "
              "evidence on exposed rows",
        source=dict(comparator_release=inp["release"], comparator_curves=inp["curves"]),
        population=dict(rows=n, subscribers=P, folds={str(k): dict(rows=int((fold == k).sum()),
                                                                  subscribers=int(y[fold == k].sum())) for k in M.FOLDS}),
        floors=spec["constraints"]["floors"], candidates_scored={a: len(ps) for a, ps in counted.items()},
        candidates_counted=counted,
        policies=policies, comparators=comps, references=refs, unopened=A.branches(tr),
        frontiers={arm: {c: M.curve_frontier(seal[f"{arm}.{c}.counts"], n, P, spec["constraints"]["floors"][arm])
                         for c in CURVES} for arm in ("glass", "opaque")},
        ledger=A.ledger(tr, spec), designation=designation(policies, spec),
        selection=Q.selection(policies, {arm: spec["references"]["corrected_selective"]["operating_point"][arm]
                                         for arm in ("glass", "opaque")}),
        checks=checks)


# =========================================================================== writing and verifying
def existing(root: Optional[Path] = None) -> List[str]:
    return sorted(p.parent.name for p in Path(root or K.ROOT).glob(f"c5_*/{RECORD}.json"))


def content(inp=None, tr=None, spec=None) -> Dict[str, Any]:
    from corrected_cascade.execution import jsonable
    return jsonable(build(inp or collect(), tr or tracked(), spec or specification()))


def execute(root: Optional[Path] = None, body: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Write the record once; when it exists, recompute and compare (nothing is rewritten)."""
    from feature_research import research_records as records
    root = Path(root or K.ROOT)
    prior = existing(root)
    require(len(prior) <= 1, f"more than one Commit 5 record exists: {prior}")
    body = body or content()
    if prior:
        aside = f"move the folder {prior[0]} out of {root} (keep it) and run again"
        try:
            saved = records.read_run_record(prior[0], RECORD, root=root)
        except (OSError, ValueError, records.RecordError) as exc:
            raise K.ContractError(f"closeout: {prior[0]} is incomplete or altered ({exc}): {aside}") from None
        require(records.content_digest(body) == saved["content_sha256"],
                f"{prior[0]}: the record is not reproduced; if an earlier package wrote it, {aside}")
        return dict(run_id=prior[0], status="reproduced", content_sha256=saved["content_sha256"])
    run = records.start_run(commit=5, seeds=dict(bootstrap=4506), root=root, code_files=CODE,
                            notebook="selective_cascade.closeout (PR 48 Commit 5)")
    records.write_run_record(run, RECORD, body)
    return dict(run_id=run.run_id, status="written",
                content_sha256=records.read_run_record(run.run_id, RECORD, root=root)["content_sha256"])
