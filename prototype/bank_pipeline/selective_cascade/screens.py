"""PR 48 Commit 4, Step 4A: the fitting-side screens (amendment 1.1.0 ``screens``; 1.0.0 ``feature_abstention`` and
``prototypes.four_stage_alternatives``).

Computed once per prototype (GLASS-A0, OPAQUE-B0, OPAQUE-A0), on each outer fold's Stage 4 fitting rows only, from
the prototypes' authenticated Commit 2-3 fitting-side decisions; never an outer row or outer label; zero fits.

* **Response and bands.** e = 1[issued call != y]; abstentions are excluded from the response and counted. Issued
  positives and issued negatives are screened separately, each in ten equal-count tie-preserving bands of the issued
  class's own decision score (``stage_value.groups_by_count``, band 0 the highest): GLASS-A0 the calibrated EBM
  probability; OPAQUE-B0 hp for issued positives and hn for issued negatives; OPAQUE-A0 p2 and p1.
* **E3 router evidence (GLASS-B, OPAQUE-C).** First stratum: rows the corrected PR 47 router left uncertain; second:
  rows it routed. The PR 46 D6 cell rule (``stage_value.band_screen``): a cell is supported when both strata are
  ``stage_value.supported_cell``; strong when supported, |delta| >= 0.05 and the 95% Wilson intervals are apart. A
  fold is positive with >= 3 strong cells and the registered consistency rule read on the fold's four fitting blocks
  (the block-weighted deltas share the pooled sign in >= 4 blocks, so all four). The gate needs a positive fold
  result with the same sign in >= 4 of the 5 outer folds.
* **Feature-conditioned abstention.** Pre-declared regions only: each of the 29 locked router bins and each level of
  the nine permitted categorical fields present in the fold's fitting rows (R regions, fixed per fold before any
  statistic). Per region and issued class: inside the region against the other rows of the same band x class cell;
  supported cells, Wilson intervals at 1 - 0.05/R; a fold passes with >= 1 supported cell whose intervals are apart
  with elevated error inside the region, a positive pooled weighted difference and the block rule; the gate passes
  with the same sign in >= 4 of 5 folds and the region supported (>= 30 rows, >= 5 errors, >= 5 correct calls of the
  class) on every fold's fitting rows. Every passing region is reported; the gate opens nothing by itself.

**Decision provenance.** Only honest out-of-fit decisions at the locks are screened. GLASS-A0: the honest
leave-one-block-out filter decisions and, on the filter's remainder, the out-of-fold Pass 1 decisions of the
arbiter's own inner-fold Pass 1 rules, rebuilt with zero fits from each fold's authenticated serving copy and checked
against the fit's recorded OOF remainder (``oof_pass1``); Pass 2 has no out-of-fold lineage, so a fold whose locked
candidate issues Pass 2 calls is not assessable. OPAQUE-B0 and OPAQUE-A0: the registered out-of-fold scores at the
locked cuts. A fold without a lock is not assessable. In-sample decisions are never substituted.

**Conclusions.** A gate is ``positive`` only on >= 4 positive same-sign folds of assessable evidence, ``negative``
only when it could not pass even if every non-assessable fold were positive (or, for a region, when an assessable
fold lacks support), and otherwise ``not assessable``. Dispositions: ``eligible: hypothesis required``,
``unopened: gate negative`` or ``unopened: screen not assessable`` (an evidence limitation, not a negative finding).
The screens never open a branch.

**Outer access.** The authenticated loaders (``corrected_stage4.step4a.assemble``, ``a0.load``, ``opaque_run.load``)
structurally hold outer-row tables and, in the training population, every training label; the screens use fitting
rows and fitting labels only, and no outer label is released."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import contract as K

PROTOTYPES = ("GLASS-A0", "OPAQUE-B0", "OPAQUE-A0")
ARM_OF = {"GLASS-A0": "glass", "OPAQUE-B0": "opaque", "OPAQUE-A0": "opaque"}
FOLDS = tuple(range(5))
BANDS = 10
STRONG_DELTA = .05
CATEGORICAL = ("job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week")
GLASS_RUN, GLASS_EVALUATION = "c2_20261220_005121", "fe6dad4085e2b08ef429b7a585d0079b46c13f52a75b8073305792e092020502"
OPAQUE_RUN, OPAQUE_EVALUATION = "c3_20261220_132028", "fcf320a676c2fe4f533120e6ad62a70e5465c48af11a72ed1d8f027111d542f5"
FULL_DESIGN = "filter+pass1+pass2"


def require(ok, message: str) -> None:
    K.require(ok, f"screens: {message}")


def wilson(k: int, n: int, level: float) -> List[Optional[float]]:
    from feature_research.metrics import wilson_ci
    return [float(x) for x in wilson_ci(int(k), int(n), confidence=level)] if n else [None, None]


def supported(rows: int, errors: int) -> bool:
    from feature_research.stage_value import supported_cell
    return bool(supported_cell(int(rows), int(errors)))


def class_bands(score, action) -> np.ndarray:
    """Band of every issued row within its issued class (-1 for abstentions)."""
    from feature_research.stage_value import groups_by_count
    a, s = np.asarray(action).astype(int), np.asarray(score, float)
    band = np.full(len(a), -1, np.int64)
    for c in (1, 0):
        m = a == c
        if m.any():
            require(np.isfinite(s[m]).all(), f"non-finite decision scores of issued class {c}")
            band[m] = groups_by_count(s[m], BANDS)
    return band


# =========================================================================== the pure screen engine
def _cells(a, y, band, inside, cls_set=(1, 0)):
    """Per cell (band, class): rows and errors inside and outside the stratum mask."""
    err = (a != -1) & (a != y)
    out = {}
    for c in cls_set:
        for b in range(BANDS):
            at = (a == c) & (band == b)
            A, B = at & inside, at & ~inside
            out[(b, c)] = (A, B, int(A.sum()), int((A & err).sum()), int(B.sum()), int((B & err).sum()))
    return out, err


def stratified_fold(a, y, band, block, first, *, level: float, cls_set=(1, 0)) -> Dict[str, Any]:
    """One fold's D6 cell table for a first stratum (E3: router uncertain; feature: inside the region)."""
    a, y, band = np.asarray(a).astype(int), np.asarray(y).astype(int), np.asarray(band).astype(int)
    block, first = np.asarray(block).astype(int), np.asarray(first, bool)
    cells, err = _cells(a, y, band, first, cls_set)
    table, masks = [], []
    for (b, c), (A, B, nA, eA, nB, eB) in cells.items():
        ok = supported(nA, eA) and supported(nB, eB)
        ca, cb = wilson(eA, nA, level), wilson(eB, nB, level)
        delta = None if not nA or not nB else eA / nA - eB / nB
        apart = bool(ok and (ca[1] < cb[0] or cb[1] < ca[0]))
        table.append(dict(band=b, issued=c, first=dict(rows=nA, errors=eA, interval=ca),
                          second=dict(rows=nB, errors=eB, interval=cb), delta=delta, supported=ok, apart=apart,
                          strong=bool(ok and abs(delta) >= STRONG_DELTA and apart)))
        if ok:
            masks.append((A, B, delta))
    size = sum(int(A.sum() + B.sum()) for A, B, _ in masks)
    pooled = sum(d * int(A.sum() + B.sum()) for A, B, d in masks) / size if size else None
    blocks = {}
    for j in sorted(set(np.asarray(block).astype(int).tolist())):
        w = sz = 0.
        for A, B, _ in masks:
            Aj, Bj = A & (block == j), B & (block == j)
            if Aj.any() and Bj.any():
                w += (err[Aj].mean() - err[Bj].mean()) * (Aj.sum() + Bj.sum())
                sz += Aj.sum() + Bj.sum()
        blocks[str(j)] = float(w / sz) if sz else None
    agree = sum(v is not None and pooled is not None and np.sign(v) == np.sign(pooled) != 0 for v in blocks.values())
    return dict(cells=table, supported_cells=len(masks), strong_cells=sum(c["strong"] for c in table),
                apart_elevated=sum(c["apart"] and c["delta"] is not None and c["delta"] > 0 for c in table),
                weighted_delta=pooled, block_weighted_delta=blocks, blocks_same_sign=int(agree),
                blocks_present=len(blocks), abstentions=int((np.asarray(a) == -1).sum()))


def e3_fold(a, y, band, block, routed) -> Dict[str, Any]:
    r = stratified_fold(a, y, band, block, ~np.asarray(routed, bool), level=.95)
    r["fold_result"] = "insufficient evidence" if not r["supported_cells"] else (
        "positive" if r["strong_cells"] >= 3 and r["blocks_same_sign"] >= 4 else "negative")
    return r


def cross_fold(folds: Mapping[str, Mapping[str, Any]], key: str = "fold_result") -> Dict[str, Any]:
    """Positive with the same sign of the pooled weighted difference in >= 4 of the 5 outer folds, counting
    assessable folds only. ``conclusion``: positive when that holds; negative only when it could not hold even if
    every non-assessable fold were positive with that sign; otherwise not assessable."""
    missing = len(FOLDS) - sum(1 for v in folds.values() if v.get("assessable", True))
    signs = [np.sign(v["weighted_delta"]) for v in folds.values() if v.get("assessable", True) and
             v.get(key) == "positive" and v["weighted_delta"] is not None]
    best = max((sum(s == t for s in signs) for t in (1., -1.)), default=0)
    sign = None
    if signs:
        sign = 1 if sum(s == 1. for s in signs) >= sum(s == -1. for s in signs) else -1
    passed = bool(best >= 4)
    conclusion = "positive" if passed else ("negative" if best + missing < 4 else "not assessable")
    return dict(positive_folds=len(signs), same_sign_folds=int(best), sign=sign, non_assessable_folds=int(missing),
                passed=passed, conclusion=conclusion)


def _not_assessable(limitation: str) -> Dict[str, Any]:
    return dict(assessable=False, limitation=limitation, fold_result="not assessable", weighted_delta=None)


def e3_screen(folds_in: Mapping[int, Mapping[str, np.ndarray]]) -> Dict[str, Any]:
    folds = {str(k): (dict(e3_fold(v["action"], v["y"], v["band"], v["block"], v["routed"]), assessable=True)
                      if v.get("assessable", True) else _not_assessable(v["limitation"]))
             for k, v in folds_in.items()}
    cf = cross_fold(folds)
    return dict(item="E3_router_support", folds=folds, cross_fold=cf, gate=cf["conclusion"],
                fold_results=_tally(folds), positive_possible=cf["non_assessable_folds"] <= len(FOLDS) - 4)


def _tally(folds: Mapping[str, Mapping[str, Any]]) -> Dict[str, int]:
    """Fold results kept apart: positive, negative, insufficient evidence (assessable, no supported cell) and not
    assessable (no honest decisions at a lock)."""
    keys = ("positive", "negative", "insufficient evidence", "not assessable")
    return {k: sum(1 for v in folds.values() if v.get("fold_result") == k) for k in keys}


def regions_of(bins, categorical) -> Dict[str, np.ndarray]:
    """The pre-declared regions of one fold (``bins``: the 29 locked 0/1 router bins of the fitting rows;
    ``categorical``: the nine fields): masks over the fold's fitting rows; ids are stable across folds."""
    out = {}
    for col in bins.columns:
        v = np.asarray(bins[col])
        require(np.isin(v, (0, 1)).all(), f"router bin {col} is not binary")
        out[f"bin:{col}"] = v == 1
    for f in CATEGORICAL:
        v = np.asarray(categorical[f]).astype(str)
        for level in sorted(set(v.tolist())):
            out[f"{f}={level}"] = v == level
    return out


def feature_fold(a, y, band, block, regions: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    R = len(regions)
    level = 1 - 0.05 / R
    a, y = np.asarray(a).astype(int), np.asarray(y).astype(int)
    err = (a != -1) & (a != y)
    out = {}
    for rid, m in regions.items():
        for c in (1, 0):
            r = stratified_fold(a, y, band, block, m, level=level, cls_set=(c,))
            inside = (a == c) & m
            r = {x: r[x] for x in ("supported_cells", "apart_elevated", "weighted_delta", "blocks_same_sign",
                                   "block_weighted_delta")}
            r["support"] = dict(rows=int(inside.sum()), errors=int((inside & err).sum()),
                                supported=supported(int(inside.sum()), int((inside & err).sum())))
            r["fold_result"] = "insufficient evidence" if not r["supported_cells"] else (
                "positive" if r["apart_elevated"] >= 1 and (r["weighted_delta"] or 0) > 0 and r["blocks_same_sign"] >= 4
                else "negative")
            out[f"{rid}|{'positive' if c == 1 else 'negative'}"] = r
    return dict(R=R, level=level, regions=out)


def feature_screen(folds_in: Mapping[int, Mapping[str, Any]]) -> Dict[str, Any]:
    per = {str(k): feature_fold(v["action"], v["y"], v["band"], v["block"], v["regions"])
           for k, v in folds_in.items() if v.get("assessable", True)}
    limited = {str(k): v["limitation"] for k, v in folds_in.items() if not v.get("assessable", True)}
    keys = sorted(set().union(*[set(f["regions"]) for f in per.values()])) if per else []
    passing, summary = [], {}
    for key in keys:
        folds = {k: dict(f["regions"][key], assessable=True) for k, f in per.items() if key in f["regions"]}
        folds.update({k: _not_assessable(why) for k, why in limited.items()})
        cf = cross_fold(folds)
        present = [v for v in folds.values() if v.get("assessable", True)]
        unsupported = len(present) < len(per) or any(not v["support"]["supported"] for v in present)
        every = not limited and not unsupported
        ok = bool(cf["passed"] and cf["sign"] == 1 and every)
        conclusion = "positive" if ok else ("negative" if unsupported or cf["conclusion"] == "negative" or
                                            (cf["passed"] and cf["sign"] != 1) else "not assessable")
        summary[key] = dict(cross_fold=cf, supported_every_fold=every, passed=ok, conclusion=conclusion)
        if ok:
            passing.append(key)
    concl = [v["conclusion"] for v in summary.values()]
    gate = ("positive" if passing else "negative" if (concl and all(c == "negative" for c in concl)) else
            "not assessable")
    structural = None
    if limited:
        structural = ("a positive result is impossible for this prototype under the current evidence: fold(s) "
                      f"{', '.join(sorted(limited))} not assessable ({'; '.join(sorted(set(limited.values())))}), so "
                      "support on every fold's fitting rows cannot be established (feature_abstention.support); the "
                      "gate can only be negative or not assessable, and not assessable is not a negative finding")
    return dict(R={k: f["R"] for k, f in per.items()}, levels={k: f["level"] for k, f in per.items()},
                folds=per, non_assessable_folds=limited, regions=summary, passing=passing, gate=gate,
                positive_possible=not limited, structural_limit=structural)


DISPOSITION = {"positive": "eligible: hypothesis required", "negative": "unopened: gate negative",
               "not assessable": "unopened: screen not assessable (evidence limitation, not a negative finding)"}


def dispositions(results: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Opening dispositions from the computed screens (never an opening)."""
    out = {}
    g = results.get("GLASS-A0")
    if g is not None:
        out["GLASS-B"] = dict(gate=g["e3"]["gate"], basis=["GLASS-A0"], disposition=DISPOSITION[g["e3"]["gate"]])
    o = [p for p in ("OPAQUE-B0", "OPAQUE-A0") if p in results]
    if o:
        gates = {p: results[p]["e3"]["gate"] for p in o}
        pos = [p for p in o if gates[p] == "positive"]
        gate = "positive" if pos else ("negative" if all(v == "negative" for v in gates.values()) else
                                       "not assessable")
        out["OPAQUE-C"] = dict(gate=gate, basis=pos or o, per_prototype=gates, disposition=DISPOSITION[gate])
    for p, r in results.items():
        f = r["feature"]
        d = DISPOSITION[f["gate"]]
        if f.get("structural_limit"):
            d += f" ({f['structural_limit']})"
        if f["gate"] == "positive":
            d += (" (it names the regions, the affected class, their support and the expected coverage and recall "
                  "change, with the matched score-only comparison of feature_abstention.score_based_comparator)")
        out[f"feature_conditioned.{p}"] = dict(gate=f["gate"], regions=f["passing"], disposition=d)
    return out


# =========================================================================== the prototypes' fitting-side decisions
def _node_arrays(store, name: str, want_content: str):
    stored = store.stored_contract(name)
    require(stored is not None, f"{name}: no node contract in the local store")
    rec = store.verify(name, stored["digest"])
    require(rec["content_sha256"] == want_content, f"{name}: receipt differs from the tracked binding")
    return stored["digest"], store.load_arrays(name, stored["digest"])


def oof_pass1(served, prep: Mapping[str, Any]) -> Dict[str, Any]:
    """The arbiter's out-of-fold Pass 1 routing of the filter remainder, rebuilt with zero fits from the fit's own
    lineage (``GlassRouterPipeline._fit_oof_remainder``): each remainder row decided by the Pass 1 rules fitted
    without its inner fold (``inner_pass1_rules_``, ``inner_fold_id_``) on its fold's label-excluded inner bins (the
    fold's provider; deterministic feature construction). Authenticated three ways: the inner plan is the fit's own
    stratified split, the rebuilt bins carry the fit's recorded fingerprints, and the routing reproduces the fit's
    recorded OOF remainder exactly."""
    from sklearn.model_selection import StratifiedKFold
    from . import a0 as GA
    rules = list(getattr(served, "inner_pass1_rules_", None) or [])
    plan = np.asarray(getattr(served, "inner_fold_id_", []), dtype=int)
    X, y = prep["X_rem"], np.asarray(prep["y_rem"]).astype(int)
    c = served.config
    require(len(rules) == c.pass1_oof_folds and plan.shape == (len(X),) and (plan >= 0).all(),
            "the serving copy lacks its out-of-fold Pass 1 lineage")
    want = np.full(len(y), -1, dtype=int)
    for j, (_, va) in enumerate(StratifiedKFold(n_splits=len(rules), shuffle=True,
                                                random_state=c.random_state).split(np.zeros(len(y)), y)):
        want[va] = j
    require(np.array_equal(want, plan), "the stored inner plan is not the fit's own split")
    frames = prep["provider"](X, y, plan)
    recorded = getattr(served, "inner_feature_pathway_", None)
    require(recorded is not None and GA.digest(recorded) == GA.digest(prep["provider"].provenance(plan)),
            "the rebuilt inner bins differ from the fit's recorded fingerprints")
    routed = np.zeros(len(y), dtype=bool)
    for j, rj in enumerate(rules):
        va = np.flatnonzero(plan == j)
        routed[va] = np.asarray(served._rules_mask(rj, frames[j].iloc[va]), bool)
    require(np.array_equal(~routed, np.asarray(served.fit_report_["remainder_mask"], bool)),
            "the rebuilt out-of-fold Pass 1 routing differs from the fit's recorded remainder")
    return dict(routed=routed, inner_folds=len(rules), inner_rules=[len(r) for r in rules])


def glass_fold(k: int, prep: Mapping[str, Any], lk: Mapping[str, Any], table, served_for) -> Dict[str, Any]:
    """One GLASS-A0 fold's honest decisions at its lock (``glass_decisions``); ``served_for(k)`` returns the fold's
    authenticated serving copy (only called when rule decisions are needed)."""
    from . import glass_a0 as A
    cand = lk.get("candidate")
    f = dict(rows=np.asarray(prep["rows"], np.int64), y=np.asarray(prep["y"]).astype(int),
             score=table[A.EBM_P].to_numpy(float), block=np.asarray(prep["block"]).astype(int),
             routed=table["route"].to_numpy().astype(str) != "uncertain",
             bins=prep["bins"][list(A.RF_FEATURES_BINARY)] if prep.get("bins") is not None else None,
             candidate=cand, locked=lk.get("status") == "locked")
    honest = np.asarray(prep["filter"]["honest"])
    act = np.where(honest == A.F_POS, 1, np.where(honest == A.F_NEG, 0, A.ABSTAIN)).astype(np.int8)
    prov = dict(filter_positive=int((act == 1).sum()), filter_negative=int((act == 0).sum()),
                remainder=int(np.asarray(prep["remainder"]).sum()), rule_decisions="none")
    if not f["locked"] or cand is None:
        return dict(f, assessable=False, provenance=prov, limitation="no lock in this fold, so no decisions at the "
                                                                     "locks")
    if cand == FULL_DESIGN and lk["rules"]["pass2"]:
        return dict(f, assessable=False, provenance=prov,
                    limitation="the locked candidate issues Pass 2 calls, which have no out-of-fold lineage (one "
                               "Pass 2 selection on the OOF remainder)")
    if cand != "filter" and prep["X_rem"] is not None:
        o = oof_pass1(served_for(k), prep)
        act[np.flatnonzero(prep["remainder"])] = np.where(o["routed"], 0, A.ABSTAIN).astype(np.int8)
        prov.update(rule_decisions="out-of-fold Pass 1 (inner-fold rules on their held-out rows)",
                    oof_pass1_negative=int(o["routed"].sum()), inner_folds=o["inner_folds"],
                    inner_rules=o["inner_rules"],
                    checks=["inner plan", "inner-bin fingerprints", "recorded OOF remainder", "serving rules = lock"])
    return dict(f, assessable=True, action=act, provenance=prov, limitation=None)


def glass_decisions() -> Dict[str, Any]:
    """GLASS-A0's honest out-of-fit actions at the locks (screens.decisions): the honest leave-one-block-out filter
    decisions and, on the remainder, the arbiter's out-of-fold Pass 1 decisions (``oof_pass1``) from each fold's
    authenticated serving copy, whose rules must equal the tracked lock's. Pass 2 has no out-of-fold lineage: a fold
    whose locked candidate issues Pass 2 calls is not assessable, as is a fold without a lock. The in-sample
    deployment decisions of ``glass_a0.fitting_actions`` are never used. Also the fold's 29 locked router bins."""
    from feature_research import research_records as records
    from . import a0 as GA
    from . import glass_a0 as A
    gev = records.read_run_record(GLASS_RUN, "a0_evaluation", root=K.ROOT)
    require(gev["content_sha256"] == GLASS_EVALUATION, "the GLASS-A0 evaluation differs from its pinned digest")
    locks = records.read_run_record(GLASS_RUN, "a0_locks", root=K.ROOT)
    require(gev["binding"]["a0_locks"] == locks["content_sha256"], "GLASS-A0 locks differ from the evaluation binding")
    greg, _ = GA._authenticated(fits=False)
    data = GA.load(greg)
    floors = data["contract"]["constraints"]["floors"]["glass"]
    store = GA.Store(K.ROOT, GLASS_RUN)
    out = dict(binding=dict(run=GLASS_RUN, evaluation=gev["content_sha256"], locks=locks["content_sha256"]),
               folds={}, data=data)
    for k in FOLDS:
        prep = GA.prepare(data, floors, k)
        lk = locks["folds"][str(k)]

        def served_for(k, prep=prep, lk=lk):
            name = GA.base_node(k)
            stored = store.stored_contract(name)
            require(stored is not None, f"{name}: no node contract in the local GLASS-A0 store")
            rec = store.verify(name, stored["digest"])
            require(rec["content_sha256"] == lk["nodes"][name]["content_sha256"],
                    f"{name}: the receipt differs from the tracked lock's binding")
            served = store.load_object(name, "serving", stored["digest"])
            rules = {q: [r.record() for r in A.rules_of(getattr(served, f"{q}_rules"), prep["X_rem"], prep["y_rem"])]
                     for q in ("pass1", "pass2")}
            require(GA.digest(rules) == GA.digest(lk["rules"]), f"fold {k}: serving rules differ from the lock")
            return served
        out["folds"][k] = glass_fold(k, prep, lk, data["tables"][k]["fit"], served_for)
    return out


def _opaque_screen_routes(data, OR):
    """Read only the sealed PR 47 fitting routes for the E3 screens.
    Commit 3's model tables deliberately exclude the upstream RF router."""
    from corrected_cascade.streams import Streams
    from corrected_stage4 import step4a as S
    require(OR.ARM == "opaque", "unexpected arm for OPAQUE E3")
    seal = data["seal"]
    require(seal["run_id"] == S.SEAL["run_id"], "unexpected OPAQUE route stream run")
    st = Streams(S.default_root(), seal["run_id"])
    require(st.record["content_sha256"] == seal["content_sha256"] == S.SEAL["content_sha256"]
            and st.record["archive"]["sha256"] == seal["npz_sha256"] == S.SEAL["npz_sha256"],
            "OPAQUE screen routes differ from the authenticated stream seal")
    flags = {}
    for k in FOLDS:
        fit = st.site(OR.ARM, f"fold{k}")["fit"]
        t = data["tables"][k]["fit"]
        require(fit.index.is_unique and fit.index.equals(t.index), f"fold {k}: route rows differ")
        view = S._table(st, fit)
        require(view.loc[:, t.columns].equals(t), f"fold {k}: OPAQUE fitting evidence differs")
        route = fit["stage2_decision"]
        require(route.isin(["pass1", "pass2", "uncertain"]).all(), f"fold {k}: invalid PR 47 route")
        flags[k] = route.isin(["pass1", "pass2"]).to_numpy(dtype=bool)
    return flags


def opaque_decisions() -> Dict[str, Any]:
    """OPAQUE-B0 (inner out-of-fold heads at the locked cuts) and OPAQUE-A0 (out-of-fold p1 and p2 at the locked
    thresholds) from the authenticated Commit 3 node store, each checked against its lock's fitting point."""
    from feature_research import research_records as records
    from corrected_cascade.store import NodeStore
    from . import opaque as O
    from . import opaque_run as OR
    ev = records.read_run_record(OPAQUE_RUN, "opaque_evaluation", root=K.ROOT)
    require(ev["content_sha256"] == OPAQUE_EVALUATION, "the OPAQUE evaluation differs from its pinned digest")
    b0 = records.read_run_record(OPAQUE_RUN, "opaque_b0_locks", root=K.ROOT)
    a0 = records.read_run_record(OPAQUE_RUN, "opaque_a0_locks", root=K.ROOT)
    require(ev["binding"]["opaque_b0_locks"] == b0["content_sha256"] and
            ev["binding"]["opaque_a0_locks"] == a0["content_sha256"], "OPAQUE locks differ from the evaluation binding")
    reg, _ = OR._authenticated(fits=False)
    data = OR.load(reg)
    route_flags = _opaque_screen_routes(data, OR)
    store = NodeStore(K.ROOT, OPAQUE_RUN)
    out = {"OPAQUE-B0": {}, "OPAQUE-A0": {}}
    for k in FOLDS:
        t = data["tables"][k]["fit"]
        rows = np.asarray(t.index, np.int64)
        y = np.asarray(data["y"][k]).astype(int)
        routed = route_flags[k]
        name = f"b0_fit_f{k}"
        lk = b0["folds"][str(k)]
        _, arr = _node_arrays(store, name, lk["nodes"][name]["content_sha256"])
        require(np.array_equal(np.asarray(arr["rows"], np.int64), rows), f"{name}: rows differ from the site table")
        sp, sn = np.asarray(arr["oof.positive"], float), np.asarray(arr["oof.negative"], float)
        tr = lk["lock"]["traced"]
        dec = O.decide_b0(sp, sn, tr["cut_positive"], tr["cut_negative"])
        want = lk["fitting"]["points"]["joint"]
        got = O.counts(y, dec["action"])
        require(all(got[x] == want[x] for x in ("tp", "fp", "fn", "tn")), f"fold {k}: B0 fitting point not rebuilt")
        a = np.asarray(dec["action"]).astype(np.int8)
        ok = lk["lock"].get("status") == "locked"
        out["OPAQUE-B0"][k] = dict(rows=rows, y=y, action=a, score=np.where(a == 1, sp, sn), routed=routed,
                                   locked=ok, assessable=ok, limitation=None if ok else "no lock in this fold",
                                   provenance=dict(decisions="inner out-of-fold heads at the locked cuts"))
        name = f"a0_fit_f{k}"
        lk = a0["folds"][str(k)]
        _, arr = _node_arrays(store, name, lk["nodes"][name]["content_sha256"])
        require(np.array_equal(np.asarray(arr["rows"], np.int64), rows), f"{name}: rows differ from the site table")
        p1, p2 = np.asarray(arr["p1"], float), np.asarray(arr["p2"], float)
        dec = O.decide_a0(p1, p2, lk["thresholds"]["t1"], lk["thresholds"]["t2"])
        require(np.array_equal(np.asarray(dec["path"]), np.asarray(arr["path"])), f"{name}: fitting path not rebuilt")
        a = np.asarray(dec["action"]).astype(np.int8)
        ok = lk.get("status") == "locked"
        out["OPAQUE-A0"][k] = dict(rows=rows, y=y, action=a, score=np.where(a == 1, p2, p1), routed=routed,
                                   locked=ok, assessable=ok, limitation=None if ok else "no lock in this fold",
                                   provenance=dict(decisions="out-of-fold p1 and p2 at the locked thresholds"))
    out["binding"] = dict(run=OPAQUE_RUN, evaluation=ev["content_sha256"], b0_locks=b0["content_sha256"],
                          a0_locks=a0["content_sha256"])
    return out


OUTER_ACCESS = dict(
    structural="the authenticated loaders (corrected_stage4.step4a.assemble via a0.load and opaque_run.load) hold "
               "outer-row tables, and the training population holds every training label; neither is used",
    outer_rows_used=0, outer_labels_used=0, outer_labels_released=False,
    used="fitting rows of each outer fold and their fitting labels only")


def compute(prototype: str, folds: Mapping[int, Mapping[str, Any]], regions: Mapping[int, Mapping[str, np.ndarray]],
            block_of) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Both screens of one prototype from its per-fold decisions (non-assessable folds carry their limitation and
    no statistic); returns the record body and its arrays."""
    e3_in, fe_in, arrays, decided = {}, {}, {}, {}
    for k in FOLDS:
        f = folds[k]
        arrays[f"f{k}.rows"] = np.asarray(f["rows"], np.int64)
        if not f.get("assessable", True):
            e3_in[k] = fe_in[k] = dict(assessable=False, limitation=f["limitation"])
            decided[str(k)] = dict(assessable=False, limitation=f["limitation"], locked=bool(f.get("locked")),
                                   candidate=f.get("candidate"), provenance=f.get("provenance"))
            continue
        band = class_bands(f["score"], f["action"])
        block = block_of(f["rows"])
        require(len(set(block.tolist())) == 4 and k not in set(block.tolist()),
                f"fold {k}: the fitting rows are not the four other blocks")
        e3_in[k] = dict(action=f["action"], y=f["y"], band=band, block=block, routed=f["routed"])
        fe_in[k] = dict(action=f["action"], y=f["y"], band=band, block=block, regions=regions[k])
        arrays.update({f"f{k}.action": np.asarray(f["action"]).astype(np.int8), f"f{k}.band": band.astype(np.int8)})
        decided[str(k)] = dict(assessable=True, locked=bool(f.get("locked")), candidate=f.get("candidate"),
                               provenance=f.get("provenance"),
                               issued_positive=int((f["action"] == 1).sum()),
                               issued_negative=int((f["action"] == 0).sum()),
                               abstained=int((f["action"] == -1).sum()))
    body = dict(prototype=prototype, arm=ARM_OF[prototype], population="each outer fold's Stage 4 fitting rows",
                decisions=decided, e3=e3_screen(e3_in), feature=feature_screen(fe_in), estimator_fits=0,
                outer_access=OUTER_ACCESS,
                rule_reading=dict(
                    e3_block_rule="the registered D6 consistency count read on the fold's four fitting blocks: >= 4 "
                                  "agreeing blocks, so all four",
                    feature_cells="a fold passes with >= 1 supported cell whose Bonferroni Wilson intervals are apart "
                                  "with elevated error inside the region",
                    conclusions="positive on >= 4 same-sign positive folds of assessable evidence; negative only "
                                "when non-assessable folds could not change it; otherwise not assessable"))
    return body, arrays


def bodies(prototypes: Sequence[str] = PROTOTYPES) -> Dict[str, Tuple[Dict[str, Any], Dict[str, np.ndarray]]]:
    """The screens of the given prototypes, computed from the authenticated inputs (nothing is written)."""
    g = glass_decisions()
    pop = g["data"]["pop"]
    from .comparators import pd_fold
    block_of = pd_fold(pop)
    regions = {}
    for k in FOLDS:
        rows = g["folds"][k]["rows"]
        cat = pop.X.loc[rows, list(CATEGORICAL)]
        require(cat.notna().all().all(), f"fold {k}: a categorical field is missing")
        regions[k] = regions_of(g["folds"][k]["bins"], cat)
    o = opaque_decisions() if any(p != "GLASS-A0" for p in prototypes) else None
    out = {}
    for p in prototypes:
        folds = g["folds"] if p == "GLASS-A0" else o[p]
        for k in FOLDS:
            require(np.array_equal(folds[k]["rows"], g["folds"][k]["rows"]),
                    f"{p} fold {k}: fitting rows differ from the region rows")
        body, arrays = compute(p, folds, regions, block_of)
        body["binding"] = g["binding"] if p == "GLASS-A0" else o["binding"]
        out[p] = (body, arrays)
    return out


def run_all(registry) -> Dict[str, Any]:
    """Every prototype's screens (one write-once record each, skipped when present), then the dispositions."""
    chain = registry.verify(inputs=True)
    todo = [p for p in PROTOTYPES if chain.find("screens", p) is None]
    if todo:
        for p, (body, arrays) in bodies(todo).items():
            registry.register("screens", p, body, arrays=arrays)
        chain = registry.verify(inputs=True)
    return dispositions({p: chain.find("screens", p)["body"] for p in PROTOTYPES})
