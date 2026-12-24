"""PR 48 Step 4A: helpers of the GLASS Stage 2 development notebook (``research_logs/pr48/glass_stage2_development.ipynb``).

A focused utility for inspecting the corrected symbolic router (the comprehensive developer environment is PR 49).
It reuses the project's router, candidate generator, gates and ILP; nothing here re-implements them.

* **Profiles.** ``legacy`` and ``recommended`` are read from the original notebook's Cell 13
  (``glass_pipeline/glass_cascade.ipynb``, read-only; ``recommended`` is context only: it was never run in the
  historical baseline); ``pr47_corrected`` is the corrected PR 47 Stage 2 configuration (the PR 38 primary with the
  registered PR 47 amendment); ``glass_a0`` is GLASS-A0's arbiter (PR 47 with the A0 union floors; G-1 uses the same
  arbiter with another filter grid); ``g2`` is GLASS-A0's arbiter with G-2's Pass 2 candidate-stage gates; ``r1``
  is R-1 (amendment 1.2.0, a diagnostic: GLASS-A0's arbiter with an unpruned depth-2 Pass 2 search, Pass 2 rules of
  precision >= 0.15 and support >= 15, a Pass 2 union of precision >= 0.20 and >= 50 rows from one rule up, and a
  Pass 1 union NPV of 0.95); ``custom`` starts as ``g2`` with the person's overrides.
* **Two modes.** *Replay* (default) reads a zero-fit extraction (``glass_g2 extract``) and regenerates Pass 2
  candidates on the population each profile fits Pass 2 on (the recorded OOF Pass 1 remainder, or the whole arbiter
  population for ``legacy``) with the real generator and gates: zero estimator fits (a stand-in
  ranker with equal importances orders the features; the fit orders them by its fold forest, which changes only ties in
  the beam). The Pass 2 ILP can be re-solved on demand (CBC, not an estimator). *Experimental execution* fits the
  arbiter on fitting rows only after an explicit confirmation; every fit is written to an append-only ledger outside
  the repository (research accounting). Neither mode writes a registry record, touches a sealed artifact or reads an
  outer row; results are development evidence, outside the registered iterations.
* **What a change needs** (``REQUIRES``): a new remainder (filter), a router refit (Pass 1 or the remainder procedure),
  regenerated Pass 2 candidates (generation thresholds) or a re-solved Pass 2 selection (selection settings)."""
from __future__ import annotations

import ast
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .. import contract as K

NOTEBOOK_SOURCE = "glass_pipeline/glass_cascade.ipynb"
PROFILES = ("legacy", "recommended", "pr47_corrected", "glass_a0", "g2", "r1", "custom")
KIND = dict(legacy="historical (full training population, no EBM filter)",
            recommended="historical preset, context only (never run in the historical baseline)",
            pr47_corrected="corrected PR 47 Stage 2 (OOF remainder, union obligations of the frozen contract)",
            glass_a0="corrected: GLASS-A0's arbiter on the EBM-filter remainder (G-1 shares it)",
            g2="corrected: G-2 (GLASS-A0's arbiter with Pass 2 candidate-stage gates)",
            r1="corrected: R-1 diagnostic (unpruned depth-2 Pass 2 search; Pass 2 rule 0.15/15, union 0.20/50, one rule; Pass 1 union NPV 0.95)",
            custom="corrected: G-2 with the person's overrides")
CONFIRM = "I am running fitting-side development fits"
#: what a change of each GlassRouterConfig field needs before its effect can be seen
REQUIRES = {
    **{f: "router refit (Pass 1 selection and the OOF remainder change)" for f in (
        "min_support_pass1", "min_pass1_rules", "max_pass1_rules", "min_precision_not_subscribe",
        "max_precision_not_subscribe", "max_subscriber_leakage_rate", "max_subscriber_leakage_absolute",
        "max_leakage_rate_depth2", "max_leakage_fraction_depth2", "min_novelty_ratio_pass1",
        "max_feature_reuse_pass1", "max_union_leakage_rate_pass1", "min_union_npv_pass1", "min_union_support_pass1",
        "pass2_population", "pass1_oof_folds", "random_state", "remainder_min_size", "inner_feature_ranker")},
    **{f: "regenerated Pass 2 candidates (generation thresholds; no estimator fit with the Pass 2 population reused)"
       for f in ("min_support_pass2", "min_precision_subscribe", "max_precision_subscribe", "min_recall_subscribe",
                 "max_recall_subscribe", "max_complexity", "diversity_weight", "max_feature_reuse_pass2")},
    **{f: "re-solved Pass 2 selection only (the candidates are reusable)" for f in (
        "min_pass2_rules", "max_pass2_rules", "min_novelty_ratio_pass2", "enable_novelty_constraints",
        "min_union_precision_pass2", "min_union_support_pass2", "pass2_union_objective", "lambda_rf_uncertainty",
        "lambda_rf_misalignment")},
    **{f: "no effect (stored only; no code path reads it)" for f in ("mode", "max_jaccard_overlap",
                                                                     "max_high_overlap_rules")},
    "contract_provenance": "no effect on decisions (a provenance record)",
}
WHERE = {
    "min_support_pass2": "generation depth 3 (and depth 2 under G-2 and R-1); the evaluator keeps >= min(pass1, pass2) "
                         "// 2",
    "min_precision_subscribe": "generation depth 3 (depth 2 under G-2) and the selector's per-rule gate, on the Pass 2 "
                               "population",
    "max_recall_subscribe": "the same places; recall of the arbiter population's subscribers, rescaled for generation",
    "min_recall_subscribe": "the same places as max_recall_subscribe",
    "min_union_precision_pass2": "the Pass 2 ILP: union positives / union rows on the Pass 2 population",
    "min_union_support_pass2": "the Pass 2 ILP: union rows on the Pass 2 population",
    "min_pass2_rules": "the Pass 2 ILP cardinality (proven infeasible below it)",
    "min_novelty_ratio_pass2": "the Pass 2 ILP: each selected rule's unique share of its rows",
    "pass2_population": "where Pass 2 is generated and selected (the OOF Pass 1 remainder in every corrected profile)",
}


def require(ok, message: str) -> None:
    K.require(ok, f"stage 2 development: {message}")


# =========================================================================== profiles
def _call_value(node):
    """A literal, or ``dict(...)`` of literals (the notebook's profile cell); anything else is refused."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict" and not node.args:
        return {kw.arg: _call_value(kw.value) for kw in node.keywords}
    if isinstance(node, ast.Dict):
        return {ast.literal_eval(k): _call_value(v) for k, v in zip(node.keys, node.values)}
    return ast.literal_eval(node)


def historical_profiles(bank: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """``legacy`` and ``recommended`` as the original notebook's Cell 13 defines them (``_SHARED`` with
    ``_PROFILES[name]``), parsed without executing the notebook."""
    nb = json.loads(Path(bank or K.BANK, NOTEBOOK_SOURCE).read_text(encoding="utf-8"))
    src = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
               and "_PROFILES = {" in "".join(c["source"]) and "CONFIG_PROFILE" in "".join(c["source"]))
    found = {}
    for node in ast.parse("\n".join(l for l in src.splitlines() if not l.startswith("%%"))).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("_SHARED", "_PROFILES"):
            found[node.targets[0].id] = _call_value(node.value)
    require(set(found) == {"_SHARED", "_PROFILES"}, "the notebook's profile cell was not found")
    return {name: dict(found["_SHARED"], **found["_PROFILES"][name]) for name in ("legacy", "recommended")}


def config_for(profile: str, overrides: Optional[Mapping[str, Any]] = None):
    """The profile's ``GlassRouterConfig`` and its Pass 2 depth-2 rule (``"pr47"``, ``"g2"`` or ``"r1"``). Overrides
    apply to ``custom`` only, so a named profile always means what it says."""
    from glass_pipeline.glass_router.core.config import GlassRouterConfig
    from corrected_cascade import stage2
    from .. import glass_a0 as A
    require(profile in PROFILES, f"unknown profile {profile!r}; one of {PROFILES}")
    require(not overrides or profile == "custom", "overrides apply to the custom profile only")
    if profile in ("legacy", "recommended"):
        return GlassRouterConfig(**historical_profiles()[profile]), "pr47"
    with contextlib.redirect_stdout(io.StringIO()):
        base = stage2.settings().glass_config
    if profile == "pr47_corrected":
        return base, "pr47"
    floors = K.registration()["constraints"]["floors"]["glass"]
    cfg = A.arbiter_config(base, floors)
    if profile == "glass_a0":
        return cfg, "pr47"
    if profile == "r1":
        from .glass_r1 import r1_config
        return r1_config(cfg), "r1"
    if profile == "custom" and overrides:
        cfg = dataclasses.replace(cfg, **dict(overrides))
    return cfg, "g2"


def parameter_table(profiles: Sequence[str] = ("legacy", "recommended", "pr47_corrected", "glass_a0", "g2")
                    ) -> pd.DataFrame:
    """Every GlassRouterConfig field by profile, with where it applies and what a change needs."""
    from glass_pipeline.glass_router.core.config import GlassRouterConfig
    cols = {}
    for p in profiles:
        cfg, d2 = config_for(p)
        cols[p] = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(GlassRouterConfig)}
        cols[p]["contract_provenance"] = bool(cols[p]["contract_provenance"])
        cols[p]["pass2_depth2_rule"] = {"g2": "per-rule Pass 2 constraints before pruning (G-2)",
                                        "r1": "structure and support >= 25, no depth-2 pruning (R-1)"}.get(
            d2, "structure only (PR 47)")
    t = pd.DataFrame(cols)
    t["where"] = [WHERE.get(i, "") for i in t.index]
    t["a change needs"] = [REQUIRES.get(i, "regenerated Pass 2 candidates" if i == "pass2_depth2_rule" else "")
                           for i in t.index]
    t["differs"] = [len({json.dumps(v, default=str) for v in t.loc[i, list(profiles)]}) > 1 for i in t.index]
    return t


# =========================================================================== replay (zero estimator fits)
def load_extract(folder: Path) -> Dict[str, Any]:
    """A ``glass_g2 extract`` folder, every file checked against its SHA256SUMS."""
    folder = Path(folder)
    sums = {}
    for line in (folder / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines():
        h, name = line.split("  ", 1)
        sums[name] = h
    for name, h in sums.items():
        require(hashlib.sha256((folder / name).read_bytes()).hexdigest() == h, f"{name} does not match SHA256SUMS")
    summary = json.loads((folder / "extract.json").read_text(encoding="utf-8"))
    require(summary.get("kind") == "pr48_g2_extract" and summary.get("estimator_fits") == 0, "not a zero-fit extract")
    folds = {}
    for k in range(5):
        with np.load(folder / f"fold{k}.npz", allow_pickle=False) as z:
            a = {n: z[n] for n in z.files}
        X = pd.DataFrame(a["X"], columns=[str(c) for c in a["columns"]], index=a["rows"])
        g1 = None
        if (folder / f"g1_gates_fold{k}.npz").is_file():
            with np.load(folder / f"g1_gates_fold{k}.npz", allow_pickle=False) as z:
                g1 = {n: z[n] for n in z.files}
        folds[k] = dict(X=X, y=a["y"].astype(int), pass2=a["pass2_commit2"].astype(bool), ebm_p=a["ebm_p"],
                        lr_p=a["lr_p"], fitting_rows=int(a["fitting_rows"]),
                        fitting_subscribers=int(a["fitting_subscribers"]), filter_honest=a["filter_honest"],
                        pass2_g1_rows=a.get("pass2_g1_rows"), g1_gates=g1, summary=summary["folds"][str(k)])
    return dict(summary=summary, folds=folds, folder=str(folder))


def populations(ex: Mapping[str, Any]) -> pd.DataFrame:
    """Per fold: the fitting pool, the EBM-filter remainder (the arbiter's population) and the OOF Pass 1 remainder
    (the Pass 2 population), with subscriber rates and the calibrated EBM range of the Pass 2 population."""
    rows = []
    for k, f in ex["folds"].items():
        p2 = f["pass2"]
        rows.append(dict(fold=k, fitting_rows=f["fitting_rows"], fitting_rate=f["fitting_subscribers"] / f["fitting_rows"],
                         filter_issued=int((f["filter_honest"] >= 0).sum()), remainder_rows=len(f["y"]),
                         remainder_rate=float(f["y"].mean()), pass2_rows=int(p2.sum()), pass2_rate=float(f["y"][p2].mean()),
                         ebm_min=float(f["ebm_p"][p2].min()), ebm_max=float(f["ebm_p"][p2].max())))
    return pd.DataFrame(rows).set_index("fold")


def g1_candidates(ex: Mapping[str, Any]) -> pd.DataFrame:
    """G-1's recorded Pass 2 candidates (the base fits' gate arrays), one row each."""
    out = []
    for k, f in ex["folds"].items():
        a = f["g1_gates"]
        if a is None or "gates.pass2.definition" not in a:
            continue
        d = dict(fold=k, definition=a["gates.pass2.definition"].astype(str), support=a["gates.pass2.support"],
                 precision=a["gates.pass2.metric.precision"], recall_global=a["gates.pass2.metric.recall"],
                 coverage_global=a["gates.pass2.metric.coverage"], eligible=a["gates.pass2.eligible"].astype(bool),
                 reason=a["gates.pass2.reason"].astype(str))
        for g in ("precision_low", "precision_high", "recall_low", "recall_high", "coverage_low", "coverage_high"):
            d[f"fails_{g}"] = a[f"gates.pass2.gate.{g}"] == 0
        out.append(pd.DataFrame(d))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def replay_pass2(fold: Mapping[str, Any], profile: str = "g2", *, overrides=None, solve: bool = False) -> Dict[str, Any]:
    """Pass 2 of one fold regenerated with ``profile``'s generation settings on the population that profile fits Pass 2
    on: the recorded OOF Pass 1 remainder (``oof_remainder``), or the whole arbiter population (``full``, the legacy
    profile, whose Pass 2 needs no Pass 1 fit). The real evaluator (rescaled to the arbiter population's denominators,
    as the fit does) and the selector's Pass 2 gates follow; with ``solve`` the Pass 2 ILP is re-solved on the gated
    candidates (CBC). Zero estimator fits. Every profile is applied to the same fold population (GLASS-A0's filter
    remainder), so the historical notebook's own population (no EBM filter) is not rebuilt."""
    from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import SelectorInfeasibleError
    from glass_pipeline.glass_router.rule_evaluator.rule_evaluator import RuleEvaluator
    from glass_pipeline.glass_router.rule_generator.rule_logger import RuleLogger
    from .. import glass_a0 as A
    from . import glass_g2 as G2
    cfg, depth2 = config_for(profile, overrides)
    require(cfg.pass2_population in ("oof_remainder", "full"), f"unknown pass2_population {cfg.pass2_population!r}")
    X, y = fold["X"], fold["y"]
    p2 = fold["pass2"] if cfg.pass2_population == "oof_remainder" else np.ones(len(X), bool)
    Xp, yp = X.loc[p2], pd.Series(y[p2], index=X.index[p2])
    scale = float(yp.sum()) / float(y.sum())
    from . import glass_r1 as R1
    cls = {"g2": G2.G2ArbiterPipeline, "r1": R1.R1ArbiterPipeline}.get(depth2, A.ArbiterPipeline)
    with contextlib.redirect_stdout(io.StringIO()):
        pipe = cls(cfg, rf_model=G2._EqualOrder(X.shape[1]), rule_logger=RuleLogger(enabled=False),
                   segment_builder=A.A0SegmentBuilder())
        gen = pipe._new_generator(recall_scale=scale)
        cands = [r for r in gen.generate_candidates(Xp, yp) if r.predicted_class == 1]
        ev = RuleEvaluator(segment_builder=A.A0SegmentBuilder(),
                           min_support=min(cfg.min_support_pass1, cfg.min_support_pass2)).evaluate_candidates(cands, Xp, yp)
    for r in ev:
        r.recall, r.coverage = r.recall * scale, r.coverage * len(Xp) / len(X)
    with contextlib.redirect_stdout(io.StringIO()):
        sel = pipe._new_selector()
        qf = sel.quality_filter
        valid, _ = qf.apply_quality_gates_pass2(ev)
    valid_ids = {id(r) for r in valid}
    table = pd.DataFrame([dict(definition=G2._definition(r), depth=int(r.complexity), support=int(r.support),
                               subscribers=int(round(r.precision * r.support)), precision=float(r.precision),
                               recall_global=float(r.recall), coverage_global=float(r.coverage),
                               eligible=id(r) in valid_ids,
                               fails_precision=r.precision < qf.min_precision_pass2,
                               fails_recall=r.recall > qf.max_recall_pass2 or r.recall < qf.min_recall_pass2)
                          for r in ev])
    out = dict(profile=profile, depth2=depth2, pass2_population=cfg.pass2_population, pass2_rows=int(len(Xp)),
               pass2_subscribers=int(yp.sum()),
               recall_scale=scale, candidates=table, estimator_fits=0, selection=None)
    if solve:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                res = sel.select_rules(evaluated_rules=ev, y_val=yp, X_val=Xp, segment_builder=A.A0SegmentBuilder(),
                                       passes=("pass2",))
            rules, why = res["pass2_rules"], getattr(sel, "proven_infeasible_", None)
            report = (getattr(sel, "selection_report_", None) or {}).get("Pass 2 (SUBSCRIBE)")
            if why:                                     # A0 semantics: a proven infeasibility selects no rules
                out["selection"] = dict(status="proven infeasible", message=why["message"].splitlines()[0],
                                        report=report)
                return out
            union = np.zeros(len(Xp), bool)
            for r in A.rules_of(rules, Xp, yp.to_numpy()):
                union |= r.matches(Xp)
            out["selection"] = dict(status="selected", rules=[G2._definition(r) for r in rules],
                                    union_rows=int(union.sum()), union_subscribers=int(yp.to_numpy()[union].sum()),
                                    report=report)
        except SelectorInfeasibleError as exc:
            out["selection"] = dict(status="proven infeasible" if exc.proven else "infeasible (unproven)",
                                    message=str(exc).splitlines()[0])
    return out


# =========================================================================== experimental execution (explicit)
class Ledger:
    """The append-only research-accounting ledger of development fits (JSON lines), outside the repository."""

    def __init__(self, path: Path):
        self.path = Path(path)
        require(not str(self.path.resolve()).startswith(str(K.BANK.resolve())),
                "the development ledger is kept outside the repository")

    def append(self, **entry) -> Dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **entry,
                     role="development evidence outside the registered iterations; not a registry record")
        with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
        return entry

    def entries(self) -> List[Dict[str, Any]]:
        if not self.path.is_file():
            return []
        return [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]


def run_experiment(profile: str, *, folds: Sequence[int] = (0,), overrides=None, ledger: Ledger,
                   confirm: Optional[str] = None) -> Dict[int, Dict[str, Any]]:
    """Fit the arbiter of each fold on its GLASS-A0 filter remainder with ``profile`` (fitting rows and labels only)
    and return its rules, fitting-side paths and integrated fitting points. Refused without ``confirm=CONFIRM``. Each
    fit is written to ``ledger`` before and after it runs. Unproven ILP selections are not repeated here."""
    from .. import a0 as R
    from .. import glass_a0 as A
    from . import glass_g2 as G2
    require(confirm == CONFIRM, f"experimental execution fits estimators: pass confirm={CONFIRM!r}")
    require(os.environ.get("PYTHONHASHSEED") == "0", "set PYTHONHASHSEED=0 before starting the kernel")
    cfg, depth2 = config_for(profile, overrides)
    digest = hashlib.sha256(json.dumps(dataclasses.asdict(cfg), sort_keys=True, default=str).encode()).hexdigest()
    base = R.registration()
    R.code_check(base)
    data = R.load(base)
    s = R.settings(base, data["contract"])
    from . import glass_r1 as R1
    fit = {"g2": G2.fit_arbiter, "r1": R1.fit_arbiter}.get(depth2, A.fit_arbiter)
    out = {}
    for k in folds:
        prep = R.prepare(data, s["floors"], int(k))
        provider = prep["provider"] if cfg.pass2_population == "oof_remainder" else None
        ledger.append(event="start", profile=profile, depth2=depth2, config_sha256=digest, fold=int(k),
                      unit="glass_two_pass_fit")
        t0 = time.perf_counter()
        glass = fit(prep["X_rem"], prep["y_rem"], provider, cfg, s["rf"], s["ranker"])
        secs = time.perf_counter() - t0
        outs = A.arbiter_outputs(glass, prep)
        dec = np.asarray(outs["decisions"]).astype(str)
        honest, rem, y = prep["filter"]["honest"], prep["remainder"], prep["y"]
        points = {c: A.integrated(y, A.fitting_actions(honest, dec, rem, c)) for c in A.CANDIDATES}
        for c, p in points.items():
            p["feasible"] = A.feasible(p, s["floors"])
        out[int(k)] = dict(rules=outs["rules"], empty_passes=glass.empty_passes(), points=points,
                           paths={c: A._paths(honest, dec, rem, c, y) for c in A.CANDIDATES},
                           selection_reports=glass.selection_reports(), seconds=secs)
        ledger.append(event="end", profile=profile, config_sha256=digest, fold=int(k), seconds=round(secs, 1),
                      pass2_rules=len(outs["rules"]["pass2"]), two_pass_fits=1)
    return out
