"""Additive traces of the corrected GLASS models, rebuilt from the preserved producers and compared with every sealed
score. Zero fits, no labels.

**Reconstruction** (one producing context; every quantity from the row's own engineered features).

* LR (``stage1-features`` 3.0.0, three features). With the stage's scaler (mean m, scale s), coefficients w and
  intercept b0: contribution_j = w_j (x_j - m_j) / s_j, and score = b0 + sum_j contribution_j is the model's decision
  function. The calibrated probability is the stage's sigmoid map of that score, p = expit(-(A score + B)), so the
  decomposition survives calibration on the log-odds scale: logit p = -(A b0 + B) + sum_j (-A) contribution_j.
* EBM (``stage3-features`` 2.0.0, the 13 ordered ``jed_alone`` columns). score = intercept + sum_t term_t(x) is the
  model's decision function; ``eval_terms`` gives one column per main effect and per registered interaction. The raw
  score is expit(score). The calibrated probability is an isotonic map of the raw score, which is monotone but not
  additive: the certainty filter and the terciles read the calibrated value, and the contributions explain the raw score
  only.

**Checks, for every row of every request the GLASS decision stages use** (20 fitting-side, 5 outer): the feature names
and order are the corrected contracts'; the training-row and serving frames are identical; the additive score equals the
model's own decision function on the same input (1e-9, ``stage3.TRACE_TOLERANCE``); the LR probability and the EBM raw
score rebuilt from it equal the sealed stream (1e-9, ``streams.TOLERANCE``); the flags follow, exactly away from their
cut. For the five outer requests the terms and features must also equal those PR 47 Step 4B stored (1e-9). Errors are
reported as a distribution with the affected rows. One row beyond a tolerance fails the request: its traces are never used.

The calibrated EBM value rebuilt from the additive score is reported apart and decides nothing: an isotonic step can turn
a last-bit difference of the raw score into a visible one. The sealed calibrated value stays the value of record.

A contribution is an additive decomposition of one fitted score. It is not evidence that the model, the feature or the
term adds predictive value: that needs the Phase 3 ablations."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
from scipy.special import expit

from . import dependencies as D
from .dependencies import require

QUANTILES = (.5, .9, .99, .999)
#: Differences at or below this are the rounding of the last bits of float64 sums, not a disagreement.
ROUNDING = 1e-12
LISTED = 50                                              # affected rows listed in full; the count is always exact


def discrepancy(expected, actual, rows, tolerance: float) -> Dict[str, Any]:
    """The distribution of |expected - actual| and the affected rows. A non-finite difference is beyond any tolerance."""
    e, a, rows = np.asarray(expected, float), np.asarray(actual, float), np.asarray(rows, np.int64)
    require(e.shape == a.shape == rows.shape, f"discrepancy: shapes {e.shape}, {a.shape} and {rows.shape}")
    d = np.abs(e - a)
    bad = ~(d <= tolerance)
    finite = d[np.isfinite(d)]
    q = np.quantile(finite, QUANTILES) if len(finite) else [None] * len(QUANTILES)
    return dict(rows=int(len(d)), tolerance=float(tolerance), max=float(finite.max()) if len(finite) else None,
                mean=float(finite.mean()) if len(finite) else None,
                quantiles={str(k): None if v is None else float(v) for k, v in zip(QUANTILES, q)},
                nonzero=int((d != 0).sum()), above_rounding=int((~(d <= ROUNDING)).sum()), mismatched=int(bad.sum()),
                mismatched_rows=[int(r) for r in rows[bad][:LISTED]], passed=not bad.any())


def flags(expected, score, cut: float, rows, tolerance: float) -> Dict[str, Any]:
    """The stored flag against score >= cut: exact away from the cut (PR 47 ``streams.fidelity``), with the rows that
    differ and how many of them sit on the cut."""
    e, s = np.asarray(expected, bool), np.asarray(score, float)
    require(e.shape == s.shape, f"flags: shapes {e.shape} and {s.shape}")
    differs = e != (s >= cut)
    bad = differs & ~(np.abs(s - cut) <= tolerance)
    return dict(rows=int(len(e)), at_the_cut=int((differs & ~bad).sum()), mismatched=int(bad.sum()),
                mismatched_rows=[int(r) for r in np.asarray(rows)[bad][:LISTED]], passed=not bad.any())


# =========================================================================== the two models
def lr_trace(stage, X) -> Dict[str, Any]:
    """The Stage 1 additive trace of training-population rows (contact days authenticated by the stage's engineer)."""
    from shared.features.schemas import STAGE1_CONTRACT
    from shared.stage1.oof_calibration import PlattCalibrator
    frame = stage.transform_rows(X)
    names = list(STAGE1_CONTRACT["features"])
    require(list(frame.columns) == names == list(stage.feature_names), "LR: the features are not the corrected contract's")
    require(np.array_equal(frame.to_numpy(float), stage.transform_new_rows(X).to_numpy(float)),
            "LR: the training-row and serving features differ")
    model, mapped = stage.model, stage.calibrated_model
    require(mapped.base is model and isinstance(mapped.calibrator, PlattCalibrator),
            "LR: the calibrated model is not the sigmoid map of the stage's own model")
    z = np.asarray(stage.scaler.transform(frame), float)
    terms = z * np.asarray(model.coef_, float)[0]
    intercept = float(np.asarray(model.intercept_, float).ravel()[0])
    score = terms.sum(axis=1) + intercept
    a, b = float(mapped.calibrator.a_), float(mapped.calibrator.b_)
    return dict(names=names, features=frame.to_numpy(float), terms=terms, intercept=intercept, score=score,
                native=np.asarray(model.decision_function(z), float), calibration=dict(a=a, b=b),
                probability=np.clip(expit(-(a * score + b)), 0.0, 1.0), cut=float(stage.optimal_threshold))


def ebm_trace(producer, X) -> Dict[str, Any]:
    """The Stage 3 additive trace of training-population rows: main effects and the producer's own interactions."""
    from shared.features.schemas import STAGE3_CONTRACT
    from shared.stage3.estimator import _apply_calibrator
    names = list(STAGE3_CONTRACT["features"])
    serving, model = producer.serving, producer.serving.model
    require(producer.arm == "EBM" and list(serving.features) == names == list(producer.contract["features"]),
            "EBM: the features are not the 13 ordered jed_alone columns")
    frame = serving.cleaner.transform(producer.engineer.transform(X)[serving.features])
    require(np.array_equal(frame.to_numpy(float), serving.engineer(X).to_numpy(float)),
            "EBM: the training-row and serving features differ")
    pairs = [tuple(int(i) for i in t) for t in model.term_features_ if len(t) > 1]
    want = sorted(tuple(sorted(names.index(f) for f in q)) for q in producer.contract["pairs"])
    require(sorted(tuple(sorted(q)) for q in pairs) == want and
            [tuple(t) for t in model.term_features_ if len(t) == 1] == [(i,) for i in range(len(names))],
            "EBM: the fitted terms are not the locked design's")
    terms = np.asarray(model.eval_terms(frame), float)
    intercept = float(np.asarray(model.intercept_, float).item())
    score = terms.sum(axis=1) + intercept
    raw = expit(score)
    return dict(names=names, terms_names=[str(t) for t in model.term_names_], interactions=len(pairs),
                features=frame.to_numpy(float), terms=terms, intercept=intercept, score=score,
                native=np.asarray(model.decision_function(frame), float), raw=raw,
                calibrated=np.asarray(_apply_calibrator(serving.calibrator, raw), float), cut=float(producer.cut))


def request_trace(name: str, seal: Mapping[str, Any], stage, producer, X, stored: Mapping[str, np.ndarray]
                  ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """(arrays, record) of one GLASS request: both additive traces and every check against the sealed columns."""
    from corrected_cascade import stage3, streams
    s = seal["streams"][name]
    rows = np.asarray(X.index, np.int64)
    lr, ebm = lr_trace(stage, X), ebm_trace(producer, X)
    require((lr["cut"], ebm["cut"]) == (s["cuts"]["stage1"], s["cuts"]["stage3"]), f"{name}: the cuts are not the seal's")
    same, tol = stage3.TRACE_TOLERANCE, streams.TOLERANCE
    checks = dict(
        lr_additive=discrepancy(lr["native"], lr["score"], rows, same),
        lr_probability=discrepancy(stored["stage1_proba"], lr["probability"], rows, tol),
        lr_flag=flags(stored["stage1_flag"], lr["probability"], lr["cut"], rows, tol),
        ebm_additive=discrepancy(ebm["native"], ebm["score"], rows, same),
        ebm_raw=discrepancy(stored["stage3_raw"], ebm["raw"], rows, tol),
        ebm_flag=flags(stored["stage3_flag"], ebm["raw"], ebm["cut"], rows, tol))
    record = dict(
        request=name, context=s["context"], block=int(s["block"]), purpose=s["purpose"], rows=int(len(rows)), checks=checks,
        passed=all(c["passed"] for c in checks.values()),
        calibrated=discrepancy(stored["stage3_calibrated"], ebm["calibrated"], rows, tol),
        lr=dict(features=lr["names"], intercept=lr["intercept"], calibration=lr["calibration"], cut=lr["cut"]),
        ebm=dict(terms=ebm["terms_names"], interactions=ebm["interactions"], intercept=ebm["intercept"], cut=ebm["cut"],
                 distinct=dict(raw=int(len(np.unique(stored["stage3_raw"]))),
                               calibrated=int(len(np.unique(stored["stage3_calibrated"]))))))
    arrays = dict(rows=rows, lr_features=lr["features"], lr_terms=lr["terms"], ebm_features=ebm["features"],
                  ebm_terms=ebm["terms"])
    return arrays, record


# =========================================================================== PR 47's stored traces and the coverage
def stored_outer_traces(root) -> Dict[str, np.ndarray]:
    """The outer-row arrays PR 47 Step 4B stored (EBM terms and both models' features), authenticated by its record."""
    from pathlib import Path
    from corrected_stage4 import step4a as S
    from feature_research import research_records as records
    rec = records.read_run_record(D.REPLAY_RUN, "step4b_outer", root=Path(root))
    folder = Path(root) / D.REPLAY_RUN / "step4b_local"
    require(S._file_sha(folder / rec["archive"]["file"]) == rec["archive"]["sha256"],
            "PR 47's stored outer traces are not the recorded archive")
    return S._arrays_read(folder, rec["archive"]["file"], rec["archive"]["arrays"])


def against_stored(fold: int, arrays: Mapping[str, np.ndarray], saved: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    """The rebuilt outer traces of a fold against PR 47's stored ones (the same producers and rows; 1e-9)."""
    from corrected_cascade.stage3 import TRACE_TOLERANCE
    pre = f"glass.fold{fold}."
    require(np.array_equal(saved[pre + "rows"], arrays["rows"]), f"fold {fold}: PR 47's stored rows differ")
    out = {}
    for mine, theirs in (("ebm_terms", "ebm_terms"), ("lr_features", "features1"), ("ebm_features", "features3")):
        x, y = np.asarray(saved[pre + theirs], float), np.asarray(arrays[mine], float)
        require(x.shape == y.shape, f"fold {fold}: {mine} has shape {y.shape}, PR 47 stored {x.shape}")
        d = np.abs(x - y)
        out[mine] = dict(max=float(d.max(initial=0.0)), differing_rows=int((x != y).any(axis=1).sum()),
                         passed=bool((d <= TRACE_TOLERANCE).all()))
    return out


def coverage(seal: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """What each outer fold's GLASS decision stage needs (four fitting requests and one outer request) and whether every
    one has a trace, and whether the term sets agree. A term that exists only in some producers cannot support a rule:
    the fold's fitting rows and outer rows would not share it."""
    by = {r["request"]: r for r in records}
    folds, needed = {}, set()
    for k in D.FOLDS:
        site = seal["sites"][f"glass.fold{k}"]
        names = [*site["fit"], site["outer"]]
        needed |= set(names)
        got = [n for n in names if n in by]
        terms = {n: tuple(by[n]["ebm"]["terms"]) for n in got}
        main = {n: tuple(t for t in v if " & " not in t) for n, v in terms.items()}
        folds[str(k)] = dict(
            requests=len(names), traced=len(got), rows=int(sum(by[n]["rows"] for n in got)),
            passed=len(got) == len(names) and all(by[n]["passed"] for n in got),
            main_effects_shared=len(set(main.values())) == 1,
            interactions={n: by[n]["ebm"]["interactions"] for n in got if by[n]["ebm"]["interactions"]},
            intercepts=dict(fitting=[by[n]["ebm"]["intercept"] for n in site["fit"] if n in by],
                            outer=by[site["outer"]]["ebm"]["intercept"] if site["outer"] in by else None))
    return dict(needed=len(needed), traced=len(needed & set(by)), producers=len({n.split(".")[0] for n in needed}),
                folds=folds, main_effects=all(f["passed"] and f["main_effects_shared"] for f in folds.values()),
                interactions=all(not f["interactions"] or len(f["interactions"]) == f["requests"] for f in folds.values())
                and any(f["interactions"] for f in folds.values()))


def pooled(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Each check over every request: rows, the largest error, rows beyond rounding and beyond the tolerance."""
    out: Dict[str, Any] = {}
    for r in records:
        for name, c in (*r["checks"].items(), ("ebm_calibrated (reported)", r["calibrated"])):
            t = out.setdefault(name, dict(rows=0, max=None, nonzero=0, above_rounding=0, mismatched=0, requests=0, failed=[]))
            t["rows"] += c["rows"]
            t["requests"] += 1
            t["mismatched"] += c["mismatched"]
            if not c["passed"]:
                t["failed"].append(r["request"])
            if "max" in c:
                t["max"] = max(v for v in (t["max"], c["max"], 0.0) if v is not None)
                t["nonzero"] += c["nonzero"]
                t["above_rounding"] += c["above_rounding"]
    for name, t in out.items():
        if t["max"] is None:                             # flags: exact comparisons have no error size
            for key in ("max", "nonzero", "above_rounding"):
                t.pop(key)
    return out
