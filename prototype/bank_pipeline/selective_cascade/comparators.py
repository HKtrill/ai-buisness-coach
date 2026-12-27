"""PR 48 Commit 4, Step 4A: the fitting-locked comparators C_ref and C_std (amendment 1.1.0 ``comparators``).

Both are class-specific two-cut policies on fixed native calls: a row with native call c in {1, 0} is issued when
its confidence reaches the cut of its class (whole ties, ``selective5b.selective.apply_class``) and abstains
otherwise.

* **C_ref** (corrected cascade reference): the arm's corrected PR 47 native calls with the Step 4A fitting-side
  streams of ``step4a_inner.npz`` (``R.inner.decision``, ``R.inner.u`` and ``oof.primary.eta``, bound by the PR 47
  ``step4a_locks`` record), ordered by reliability ``expit(-eta)`` or by margin ``|u - cut|``
  (``references.corrected_selective``); the lock chooses between the two orderings.
* **C_std** (designated standalone under equivalent selection opportunities): GLASS ``ebm_engineered``, OPAQUE
  ``xgb_engineered``, scored through its frozen Step 5A lock (``standalone5a.cells.issue``: its map, cut and own
  confidence ``|score - cut|`` on the cut's scale) on its Step 5A inner out-of-fold scores, restricted to the PR 48
  fitting rows by row id. A missing row or a non-finite score makes C_std unavailable for the arm (fail closed).

**The lock** (decision contract ``constraints.fitting_lock``, the candidates' rule): on each fold's Stage 4
fitting rows, the largest fitting coverage whose precision, NPV and effective recall (over every fitting positive)
meet the arm's floors exactly (integer arithmetic), with coverage >= 1/2 and >= 20 retained rows of each class (the
candidates' support conditions, ``glass_a0.feasible`` and ``opaque.fails``); ties to fewer FP + 2 FN, more TP, then
the ordering listed first. Precision and recall depend on the positive cut only and NPV on the negative cut only, so
the optimum takes the largest NPV-feasible negative prefix and the largest positive prefix that is feasible with it
(the retained-class conditions are monotone in both prefixes): exact, with no grid and no search tolerance. A fold
without a feasible pair cannot lock; the comparator is then unavailable for the arm (no fold is dropped).

Zero estimator fits. The lock stage uses fitting rows and fitting labels only; the authenticated loaders structurally
hold outer-row tables and every training label (``OUTER_ACCESS``), which the lock never uses. The release stage
(``release``) reads the comparator-curve seal's outer arrays, labels included, only after both arms' iteration-1
hypothesis records are sealed, and fixes each comparator's status from its sealed lock alone
(``comparators.status_rule``). ``assess`` is the registered primary-claim decision for a later candidate."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import contract as K

ARMS = ("glass", "opaque")
FOLDS = tuple(range(5))
COMPARATORS = ("C_ref", "C_std")
C_REF_ORDERINGS = ("reliability", "margin")          # registered order: ties go to the first
STANDALONE = dict(glass="ebm_engineered", opaque="xgb_engineered")
COVERAGE_FLOOR = Fraction(1, 2)
MIN_RETAINED = 20
#: the Commit 2 comparator-curve seal (outer arrays of both arms, bound by every Commit 2-3 evaluation)
SEAL_RUN = "c2_20261220_004101"
SEAL_CONTENT = "f53555d95a863960967f03327913c692a6ec65f3e57e11211ce9c6aab55cd270"
TIES = ("largest fitting coverage", "fewer fitting FP + 2 FN", "more fitting TP",
        "the ordering listed first (C_ref: reliability, then margin)")
REASONS = dict(positive="no positive cut meets precision and effective recall",
               negative="no negative cut meets NPV",
               retained="no feasible pair keeps >= 20 retained rows of each class",
               coverage="the largest feasible pair covers less than half of the fitting rows")


def require(ok, message: str) -> None:
    K.require(ok, f"comparators: {message}")


def _q(x) -> Fraction:
    return Fraction(str(x))


def floors_of(spec: Mapping[str, Any], arm: str) -> Dict[str, Fraction]:
    return {k: _q(v) for k, v in spec["constraints"]["floors"][arm].items()}


def _finite(x) -> Optional[float]:
    return None if x is None or not np.isfinite(x) else float(x)


def point(tp: int, fp: int, fn: int, tn: int, rows: int, positives: int) -> Dict[str, Any]:
    kept = tp + fp + fn + tn
    div = lambda a, b: (a / b) if b else None                                  # noqa: E731
    return dict(rows=int(rows), positives=int(positives), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                kept=int(kept), coverage=div(kept, rows), precision=div(tp, tp + fp), npv=div(tn, tn + fn),
                effective_recall=div(tp, positives), selective_risk=div(fp + 2 * fn, kept),
                retention_positive=div(tp + fn, positives), retention_negative=div(fp + tn, rows - positives))


def counts(y, a) -> Tuple[int, int, int, int]:
    y, a = np.asarray(y).astype(int), np.asarray(a).astype(int)
    return (int(((a == 1) & (y == 1)).sum()), int(((a == 1) & (y == 0)).sum()),
            int(((a == 0) & (y == 1)).sum()), int(((a == 0) & (y == 0)).sum()))


def action_point(y, a) -> Dict[str, Any]:
    y = np.asarray(y).astype(int)
    return point(*counts(y, a), rows=len(y), positives=int(y.sum()))


def _meets(num, den, q: Fraction):
    num, den = np.asarray(num, np.int64), np.asarray(den, np.int64)
    return (den > 0) & (q.denominator * num >= q.numerator * den)


# =========================================================================== the lock (pure)
def side_curve(y, d, c, cls: int) -> Dict[str, np.ndarray]:
    """Whole-tie prefixes of the rows natively called ``cls``, by descending confidence (index 0: none issued)."""
    from selective5b.selective import _class_curve
    y, d, c = np.asarray(y).astype(int), np.asarray(d).astype(int), np.asarray(c, float)
    m = d == cls
    tot, pos, cut = _class_curve(y[m], c[m])
    return dict(kept=tot, positives=pos, negatives=tot - pos, cut=cut)


def _largest(mask: np.ndarray) -> Optional[int]:
    idx = np.flatnonzero(mask)
    return int(idx[-1]) if len(idx) else None


def lock_two_cut(y, d, c, floors: Mapping[str, Any]) -> Dict[str, Any]:
    """The fitting lock of one two-cut policy (module docstring), with its rejection report."""
    y, d, c = np.asarray(y).astype(int), np.asarray(d).astype(int), np.asarray(c, float)
    require(len(y) == len(d) == len(c) and len(y) > 0, "lock inputs differ in length")
    require(np.isin(d, (0, 1)).all() and np.isfinite(c).all() and (c >= 0).all(),
            "native calls must be 0/1 and confidences finite and non-negative")
    fl = {k: _q(v) for k, v in floors.items()}
    n, P = int(len(y)), int(y.sum())
    pos, neg = side_curve(y, d, c, 1), side_curve(y, d, c, 0)
    tp, fp = pos["positives"], pos["negatives"]
    fn, tn = neg["positives"], neg["negatives"]
    prec = _meets(tp, tp + fp, fl["precision"])
    rec = (P > 0) & (fl["effective_recall"].denominator * tp >= fl["effective_recall"].numerator * P)
    npv = _meets(tn, tn + fn, fl["npv"])
    ok_p, ok_n = prec & rec, npv
    i_prec, i_rec = _largest(prec), (int(np.flatnonzero(rec)[0]) if rec.any() else None)
    brief = lambda side, i: None if i is None else dict(                            # noqa: E731
        prefix=int(i), kept=int(side["kept"][i]), positives=int(side["positives"][i]),
        cut=_finite(side["cut"][i]))
    report = dict(
        rows=n, positives=P,
        positive=dict(native=int((d == 1).sum()), prefixes=int(len(tp) - 1), feasible=int(ok_p[1:].sum()),
                      precision_failures=int((~prec[1:]).sum()), recall_failures=int((~rec[1:]).sum()),
                      largest_precision_feasible=brief(pos, i_prec), smallest_recall_feasible=brief(pos, i_rec)),
        negative=dict(native=int((d == 0).sum()), prefixes=int(len(tn) - 1), feasible=int(ok_n[1:].sum()),
                      npv_failures=int((~npv[1:]).sum()), largest_npv_feasible=brief(neg, _largest(npv))))
    out = dict(status="infeasible", reason=None, t_positive=None, t_negative=None, point=None, report=report)
    if not ok_p.any():
        return dict(out, reason=REASONS["positive"])
    j = _largest(ok_n)
    if j is None:
        return dict(out, reason=REASONS["negative"])
    cand = np.flatnonzero(ok_p & (tp + fn[j] >= MIN_RETAINED) & (fp + tn[j] >= MIN_RETAINED))
    report["retained_coupling_failures"] = int(ok_p.sum() - len(cand))
    if not len(cand):
        return dict(out, reason=REASONS["retained"])
    i = int(cand[-1])                                     # kept strictly increases with the prefix: unique optimum
    p = point(int(tp[i]), int(fp[i]), int(fn[j]), int(tn[j]), n, P)
    if COVERAGE_FLOOR.denominator * p["kept"] < COVERAGE_FLOOR.numerator * n:
        return dict(out, reason=REASONS["coverage"], point=p)
    return dict(status="locked", reason=None, t_positive=float(pos["cut"][i]), t_negative=float(neg["cut"][j]),
                prefixes=dict(positive=i, negative=j), point=p, report=report)


def choose(results: Mapping[str, Mapping[str, Any]], order: Sequence[str]) -> Optional[str]:
    """The lock across orderings: the ``TIES`` chain over the locked ones (None when none locks)."""
    locked = [o for o in order if results[o]["status"] == "locked"]
    if not locked:
        return None
    key = lambda o: (-results[o]["point"]["kept"], results[o]["point"]["fp"] + 2 * results[o]["point"]["fn"],  # noqa
                     -results[o]["point"]["tp"], list(order).index(o))
    return min(locked, key=key)


def actions(d, c, t_pos: Optional[float], t_neg: Optional[float]) -> np.ndarray:
    from selective5b.selective import apply_class
    return np.asarray(apply_class(np.asarray(d), np.asarray(c, float), t_pos, t_neg)).astype(np.int8)


def lock_comparator(y_by_fold, streams: Mapping[int, Mapping[str, Any]], orderings: Sequence[str],
                    floors) -> Dict[str, Any]:
    """Every fold's lock of one comparator; ``streams[k]``: ``d`` and ``conf[ordering]`` on fold k's fitting rows.
    Returns the per-fold record and the fitting-side actions of the chosen policy."""
    folds, acts = {}, {}
    for k in FOLDS:
        s = streams[k]
        res = {o: lock_two_cut(y_by_fold[k], s["d"], s["conf"][o], floors) for o in orderings}
        sel = choose(res, orderings)
        folds[str(k)] = dict(status="locked" if sel else "infeasible", ordering=sel, orderings=res,
                             t_positive=res[sel]["t_positive"] if sel else None,
                             t_negative=res[sel]["t_negative"] if sel else None,
                             point=res[sel]["point"] if sel else None)
        if sel:
            acts[k] = actions(s["d"], s["conf"][sel], res[sel]["t_positive"], res[sel]["t_negative"])
            got = action_point(y_by_fold[k], acts[k])
            require(all(got[x] == res[sel]["point"][x] for x in ("tp", "fp", "fn", "tn")),
                    f"fold {k}: applying the locked cuts does not reproduce the lock's counts")
    bad = [k for k, v in folds.items() if v["status"] != "locked"]
    return dict(status="locked" if not bad else "unavailable",
                reason=None if not bad else f"cannot lock in fold(s) {', '.join(bad)}", folds=folds), acts


# =========================================================================== fitting-side inputs (zero fits)
OUTER_ACCESS = dict(
    structural="corrected_stage4.step4a.assemble builds both arms' fitting and outer site tables, and the training "
               "population loader holds every training label; both are dropped after the fitting rows and fitting "
               "labels are taken, and neither is used",
    outer_rows_used=0, outer_labels_used=0, outer_labels_released=False,
    used="each fold's Stage 4 fitting rows and their fitting labels (assemble's authenticated accessor)")


def _guard_closed(labels) -> Optional[bool]:
    rel = getattr(labels, "released", None)
    rel = rel() if callable(rel) else rel
    return None if labels is None else rel is None


def fitting_inputs() -> Dict[str, Any]:
    """The Commit 1 boundaries, the accepted PR 47 stream seal and the Step 4A site tables (identical fitting rows
    for both arms). Only the fitting rows, their fitting labels and the row-to-block map are kept; the outer tables
    and the population are dropped, and the outer-label guard must still be closed."""
    from corrected_cascade import execution as EX
    from corrected_cascade.streams import Streams
    from corrected_stage4 import step4a as S
    contract = K.registration()
    auth = K.authenticate(contract)
    st = Streams(S.default_root(), S.SEAL["run_id"])
    require(st.record["content_sha256"] == S.SEAL["content_sha256"] ==
            contract["parents"]["records"]["step3b_streams"]["content_sha256"], "the stream seal is not the accepted one")
    require(st.record["archive"]["sha256"] == S.SEAL["npz_sha256"], "the stream archive is not the accepted one")
    pop = EX.training_population()
    data = S.assemble(st, pop, S.registration())
    rows, y = {}, {}
    for k in FOLDS:
        g, o = data["tables"]["glass"][k]["fit"], data["tables"]["opaque"][k]["fit"]
        require(np.array_equal(g.index.to_numpy(), o.index.to_numpy()), f"fold {k}: the arms' fitting rows differ")
        rows[k] = np.asarray(g.index.to_numpy(), np.int64)
        y[k] = np.asarray(data["y"][k]).astype(np.int8)
        require(len(y[k]) == len(rows[k]), f"fold {k}: fitting labels and rows differ in length")
    fold_of = pd_fold(pop)
    closed = _guard_closed(data.get("labels"))
    require(closed is not False, "the outer-label guard was opened")
    del data, pop
    for k in FOLDS:
        require(not np.any(fold_of(rows[k]) == k), f"fold {k}: fitting rows include outer-block rows")
    return dict(contract=contract, auth=auth, rows=rows, y=y, fold_of=fold_of,
                outer_access=dict(OUTER_ACCESS, label_guard_closed=closed),
                seal=dict(run_id=S.SEAL["run_id"], content_sha256=st.record["content_sha256"]))


def pd_fold(pop):
    """The row-to-block map of the training population (row ids and blocks only; no label is kept)."""
    import pandas as pd
    index = pd.Index(np.asarray(pop.y.index).copy())
    fold = np.asarray(pop.fold).astype(int).copy()

    def of(rows):
        pos = index.get_indexer(pd.Index(np.asarray(rows)))
        require((pos >= 0).all(), "rows outside the training population")
        return fold[pos]
    return of


def c_ref_streams(inp: Mapping[str, Any], arm: str) -> Dict[str, Any]:
    """C_ref's fitting-side streams from the authenticated PR 47 Step 4A inner archive, with the alignment checks:
    lengths and positives equal the site record, native calls are 0/1 and follow ``u >= cut``, every value finite."""
    from corrected_stage4 import step4a as S
    from selective5b import selective as sel
    contract, auth = inp["contract"], inp["auth"]
    locks = auth["parents"]["step4a_locks"]
    spec = contract["parents"]["records"]["step4a_locks"]
    folder = K.BANK / Path(spec["path"]).parent
    arc = locks["archives"]["inner"]
    name = arc.get("file", "step4a_inner.npz")
    require((folder / name).is_file(), f"{name} is missing (Git-ignored PR 47 archive: run on the accepted machine)")
    if "sha256" in arc:
        require(S._file_sha(folder / name) == arc["sha256"], f"{name} does not match its authenticated SHA-256")
    inner = S._arrays_read(folder, name, arc["arrays"])
    checks, streams = [], {}
    for k in FOLDS:
        site = locks["sites"][arm][str(k)]
        p = f"{arm}.{k}."
        n, y = len(inp["rows"][k]), inp["y"][k]
        u, d = np.asarray(inner[p + "R.inner.u"], float), np.asarray(inner[p + "R.inner.decision"]).astype(int)
        eta, cut = np.asarray(inner[p + "oof.primary.eta"], float), float(site["native"]["cut"])
        ok = dict(site_locked=site["status"] == "locked",
                  rows=len(u) == len(d) == len(eta) == n == site["rows"]["fitting"],
                  positives=int(y.sum()) == site["rows"]["fitting_positives"],
                  finite=bool(np.isfinite(u).all() and np.isfinite(eta).all()),
                  calls=bool(np.isin(d, (0, 1)).all()))
        ok["native_rule"] = bool(ok["rows"] and ok["finite"] and np.array_equal(d, (u >= cut).astype(int)))
        checks.append(dict(fold=k, **ok))
        if not all(ok.values()):
            continue
        streams[k] = dict(d=d.astype(np.int8), cut=cut,
                          conf=dict(reliability=sel.reliability_confidence(eta), margin=sel.margin_confidence(u, cut)))
    bad = [c for c in checks if not all(v for key, v in c.items() if key != "fold")]
    return dict(streams=streams, checks=checks, aligned=not bad,
                reason=None if not bad else "alignment failed in fold(s) " + ", ".join(str(c["fold"]) for c in bad),
                binding=dict(step4a_locks=locks["content_sha256"], archive=name, archive_sha256=arc.get("sha256")))


def c_std_streams(inp: Mapping[str, Any], arm: str) -> Dict[str, Any]:
    """C_std's fitting-side streams: the designated cell's Step 5A inner out-of-fold raw scores (authenticated
    through the Step 5A handoff, the cell record and its lock record), issued through the frozen lock and aligned to
    the PR 48 fitting rows by row id. Every PR 48 fitting row must be present once with a finite score."""
    import pandas as pd
    from standalone5a import cells as C
    from . import curves as CV
    contract, auth = inp["contract"], inp["auth"]
    reg = contract["parents"]["standalone_cells"]
    cell = STANDALONE[arm]
    require(cell in reg["cells"], f"{cell} is not a registered standalone cell")
    folder = K.BANK / reg["folder"]
    units = auth["parents"]["step5a_handoff"]["body"]["units"]
    spec = C.specifications()[cell]
    checks, streams, binding = [], {}, {}
    for k in FOLDS:
        unit = f"f{k}_{cell}"
        rec = K._record_at(folder / f"step5a_{unit}.json", units[unit])
        lock = K._record_at(folder / f"step5a_{unit}_lock.json", rec["lock"])
        arr = CV._read(folder, lock["archive"])
        ids, raw = np.asarray(arr["rows"], np.int64), np.asarray(arr["raw"], float)
        binding[unit] = dict(record=rec["content_sha256"], lock=lock["content_sha256"],
                             inner_sha256=lock["archive"]["sha256"])
        take, ok = align(ids, raw, inp["rows"][k], inp["fold_of"](ids), k)
        checks.append(dict(fold=k, inner_rows=int(len(ids)), fitting_rows=int(len(take)),
                           missing=int((take < 0).sum()), **ok))
        if not all(ok.values()):
            continue
        out = C.issue(spec, lock["frozen"], raw[take])
        streams[k] = dict(d=np.asarray(out["full"]).astype(np.int8), cut=float(lock["frozen"]["cut"]),
                          conf=dict(own=np.asarray(out["confidence"], float)))
    bad = [c for c in checks if not (c["unique"] and c["present"] and c["outside_block"] and c["finite"])]
    return dict(streams=streams, checks=checks, aligned=not bad, cell=cell, cut_scale=spec.get("cut_scale"),
                reason=None if not bad else "alignment failed in fold(s) " + ", ".join(str(c["fold"]) for c in bad),
                binding=binding)


def align(ids, raw, rows, blocks, k: int) -> Tuple[np.ndarray, Dict[str, bool]]:
    """C_std's row alignment (fail closed): the archive's rows unique, every PR 48 fitting row present once with a
    finite score, and no archive row from outer block k."""
    import pandas as pd
    index = pd.Index(np.asarray(ids))
    take = index.get_indexer(pd.Index(np.asarray(rows))) if not index.has_duplicates else np.full(len(rows), -1)
    ok = dict(unique=not index.has_duplicates, present=bool((take >= 0).all()),
              outside_block=not bool(np.any(np.asarray(blocks) == k)))
    ok["finite"] = bool(ok["present"] and np.isfinite(np.asarray(raw, float)[take]).all())
    return take, ok


def lock_arm(inp: Mapping[str, Any], spec: Mapping[str, Any], arm: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Both comparators of one arm: the record body and its local arrays (fitting-side calls, confidences and
    actions by row id, for replay and Step 4B)."""
    import hashlib
    floors = floors_of(spec, arm)
    y = inp["y"]
    body: Dict[str, Any] = dict(
        arm=arm, floors={k: str(v) for k, v in floors.items()},
        constraints=dict(rule="constraints.fitting_lock", coverage_min=str(COVERAGE_FLOOR),
                         retained_per_class_min=MIN_RETAINED, arithmetic="exact integers", ties=list(TIES),
                         family="class-specific two cuts on fixed native calls (whole ties)"),
        fitting_rows={str(k): dict(rows=int(len(inp["rows"][k])), positives=int(y[k].sum()),
                                   rows_sha256=hashlib.sha256(np.ascontiguousarray(inp["rows"][k]).tobytes()).hexdigest(),
                                   labels_sha256=hashlib.sha256(np.ascontiguousarray(y[k]).tobytes()).hexdigest())
                      for k in FOLDS},
        estimator_fits=0, outer_access=inp.get("outer_access", OUTER_ACCESS), comparators={})
    arrays: Dict[str, np.ndarray] = {}
    for comp, getter, orderings in (("C_ref", c_ref_streams, C_REF_ORDERINGS), ("C_std", c_std_streams, ("own",))):
        try:
            s = getter(inp, arm)
        except K.ContractError as exc:                     # a missing or inauthentic archive: fail closed, recorded
            body["comparators"][comp] = dict(status="unavailable", reason=f"inputs: {exc}", checks=None)
            continue
        entry = dict(orderings=list(orderings), checks=s["checks"], binding=s["binding"])
        if comp == "C_std":
            entry.update(cell=s["cell"], cut_scale=s["cut_scale"],
                         known_differences=spec["comparators"]["C_std"]["known_differences"])
        if not s["aligned"]:
            body["comparators"][comp] = dict(entry, status="unavailable", reason=s["reason"])
            continue
        rec, acts = lock_comparator(y, s["streams"], orderings, floors)
        body["comparators"][comp] = dict(entry, **rec)
        for k in FOLDS:
            st = s["streams"][k]
            arrays[f"{comp}.f{k}.rows"] = inp["rows"][k]
            arrays[f"{comp}.f{k}.native"] = st["d"]
            for o in orderings:
                arrays[f"{comp}.f{k}.conf.{o}"] = np.asarray(st["conf"][o], float)
            if k in acts:
                arrays[f"{comp}.f{k}.action"] = acts[k]
    return body, arrays


def replay_matches(old: Mapping[str, Any], new: Mapping[str, Any]) -> bool:
    """A recomputed lock body equals the sealed one (the zero-fit replay)."""
    from feature_research import research_records as records
    return records.content_digest(dict(b=old)) == records.content_digest(dict(b=new))


# =========================================================================== release and status (outer rows)
def status_of(lock_entry: Mapping[str, Any], pooled: Optional[Mapping[str, Any]], floors, tolerance) -> Dict[str, Any]:
    """comparators.status_rule from the sealed comparator alone."""
    if lock_entry["status"] != "locked":
        return dict(status="unavailable", reason=lock_entry.get("reason"), achievement=None)
    lv = K.achievement(pooled, {k: float(v) for k, v in floors.items()}, tolerance)
    if set(lv.values()) == {"met"}:
        st = "exact"
    elif lv["effective_recall"] == "met" and "not met" not in lv.values():
        st = "near_feasible"
    else:
        st = "materially_infeasible"
    return dict(status=st, reason=None, achievement=lv)


def outer_actions(lock_entry: Mapping[str, Any], d, conf: Mapping[str, np.ndarray], fold) -> np.ndarray:
    """The sealed per-fold cuts applied to the outer rows' native calls and confidences (fold k's lock on outer
    block k only)."""
    fold = np.asarray(fold).astype(int)
    a = np.full(len(fold), -2, np.int8)
    for k in FOLDS:
        f = lock_entry["folds"][str(k)]
        m = fold == k
        a[m] = actions(np.asarray(d)[m], np.asarray(conf[f["ordering"]])[m], f["t_positive"], f["t_negative"])
    require((a != -2).all(), "an outer row received no comparator action")
    return a


def check_lock_arrays(body: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> None:
    """The sealed fitting-side arrays of one arm's lock record agree with its body, label-free: per comparator and
    fold, the rows are the sealed fitting rows (digest), calls are 0/1, confidences finite for every ordering, and
    a locked fold has actions and an infeasible fold has only its fitting inputs. Comparators
    unavailable before fold evaluation have neither. No unavailable comparator can be released."""
    import hashlib
    for comp in COMPARATORS:
        entry = body["comparators"][comp]
        names = {n for n in arrays if n.startswith(f"{comp}.")}
        if "folds" not in entry:
            require(entry["status"] == "unavailable" and not names,
                    f"{comp}: an unavailable comparator has sealed arrays or a missing fold record")
            continue
        folds = entry["folds"]
        require(set(folds) == {str(k) for k in FOLDS}, f"{comp}: incomplete fold records")
        bad = [k for k in FOLDS if folds[str(k)]["status"] == "infeasible"]
        require(entry["status"] == ("unavailable" if bad else "locked"),
                f"{comp}: comparator and fold statuses disagree")
        expected = set()
        for k in FOLDS:
            p = f"{comp}.f{k}."
            fold = folds[str(k)]
            locked = fold["status"] == "locked"
            require(locked or fold["status"] == "infeasible", f"{p}unknown fold status")
            need = [p + "rows", p + "native"] + [p + f"conf.{o}" for o in entry["orderings"]]
            if locked:
                need.append(p + "action")
            expected.update(need)
            missing = [n for n in need if n not in arrays]
            require(not missing, f"sealed lock arrays missing: {missing}")
            rows = np.ascontiguousarray(arrays[p + "rows"])
            require(hashlib.sha256(rows.tobytes()).hexdigest() == body["fitting_rows"][str(k)]["rows_sha256"],
                    f"{p}rows: not the sealed fitting rows")
            d = np.asarray(arrays[p + "native"])
            require(d.shape == rows.shape and rows.ndim == 1 and np.isin(d, (0, 1)).all(),
                    f"{p}: invalid native calls")
            for o in entry["orderings"]:
                c = np.asarray(arrays[p + f"conf.{o}"], float)
                require(c.shape == rows.shape and np.isfinite(c).all(), f"{p}conf.{o}: not finite or misaligned")
            if not locked:
                require(all(fold[x] is None for x in ("ordering", "point", "t_positive", "t_negative"))
                        and all(fold["orderings"][o]["status"] == "infeasible" for o in entry["orderings"])
                        and p + "action" not in names, f"{p}inconsistent infeasible fold")
                continue
            a = np.asarray(arrays[p + "action"])
            require(a.shape == d.shape and np.isin(a, (-1, 0, 1)).all()
                    and ((a == -1) | (a == d)).all(), f"{p}: calls and actions are inconsistent")
            pt = entry["folds"][str(k)]["point"]
            require(int((a != -1).sum()) == pt["kept"] and int((a == 1).sum()) == pt["tp"] + pt["fp"] and
                    int((a == 0).sum()) == pt["fn"] + pt["tn"], f"{p}action: counts differ from the sealed lock")
        require(names == expected, f"{comp}: unexpected arrays for the recorded folds")


def sealed_lock_arrays(registry, record: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    """A lock record's local arrays, refused when absent, corrupted or inconsistent with the record."""
    arrays = registry.load_arrays(record)
    check_lock_arrays(record["body"], arrays)
    return arrays


SEAL_ARRAYS = ("rows", "y", "fold") + tuple(f"{a}.{x}" for a in ARMS for x in (
    "native", "conf.reliability", "conf.margin", "standalone.full", "standalone.confidence"))


def release_body(spec: Mapping[str, Any], locks: Mapping[str, Mapping[str, Any]],
                 arrays: Mapping[str, np.ndarray]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Outer points and frozen statuses of both comparators of both arms (``arrays``: the seal's outer arrays)."""
    y, fold = np.asarray(arrays["y"]).astype(int), np.asarray(arrays["fold"]).astype(int)
    tol = spec["constraints"]["outer_achievement"]["tolerance"]
    out, keep = {}, dict(rows=np.asarray(arrays["rows"], np.int64), fold=fold.astype(np.int8))
    for arm in ARMS:
        floors = {k: _q(v) for k, v in locks[arm]["floors"].items()}
        streams = dict(C_ref=(arrays[f"{arm}.native"], {"reliability": arrays[f"{arm}.conf.reliability"],
                                                        "margin": arrays[f"{arm}.conf.margin"]}),
                       C_std=(arrays[f"{arm}.standalone.full"], {"own": arrays[f"{arm}.standalone.confidence"]}))
        out[arm] = {}
        for comp in COMPARATORS:
            entry = locks[arm]["comparators"][comp]
            if entry["status"] != "locked":
                out[arm][comp] = dict(status_of(entry, None, floors, tol[arm]), pooled=None, folds=None)
                continue
            d, conf = streams[comp]
            a = outer_actions(entry, d, conf, fold)
            pooled = action_point(y, a)
            out[arm][comp] = dict(status_of(entry, pooled, floors, tol[arm]), pooled=pooled,
                                  folds={str(k): action_point(y[fold == k], a[fold == k]) for k in FOLDS})
            keep[f"{arm}.{comp}.action"] = a
    return out, keep


def release(registry, spec: Mapping[str, Any]) -> Dict[str, Any]:
    """The comparator release (one write-once record): refused until both comparator lock records and both arms'
    iteration-1 hypothesis records exist and verify. Releases the common outer rows' labels (an exposure)."""
    from . import curves as CV
    chain = registry.verify(inputs=True)
    got = {a: chain.find("comparator_locks", a) for a in ARMS}
    hyp = {a: chain.find("hypothesis", f"{a}.iteration1") for a in ARMS}
    require(all(got.values()), "both arms' comparator locks must be sealed before the release")
    require(all(hyp.values()), "both arms' iteration-1 hypothesis records must be sealed before the comparators' "
                               "outer results are released (timing.iteration_1)")
    for a in ARMS:                               # the sealed lock evidence must be present and intact
        sealed_lock_arrays(registry, got[a])
    bound = CV.bind(SEAL_RUN, root=K.ROOT, content_sha256=SEAL_CONTENT, arrays=True, only=SEAL_ARRAYS)
    require(set(SEAL_ARRAYS) <= set(bound["arrays"] or {}),
            f"the curve seal lacks {sorted(set(SEAL_ARRAYS) - set(bound['arrays'] or {}))}")
    body_arms, keep = release_body(spec, {a: got[a]["body"] for a in ARMS}, bound["arrays"])
    body = dict(binding=dict(seal_run=SEAL_RUN, seal_content=bound["content_sha256"],
                             seal_contract=bound["contract_sha256"],
                             comparator_locks={a: got[a]["content_sha256"] for a in ARMS},
                             hypotheses={a: hyp[a]["content_sha256"] for a in ARMS}),
                arms=body_arms, statuses={a: {c: body_arms[a][c]["status"] for c in COMPARATORS} for a in ARMS},
                rule="comparators.status_rule, fixed from the sealed comparator alone before any Commit 4 candidate "
                     "result exists; never replaced or re-chosen",
                estimator_fits=0,
                exposure=dict(what="outer labels of the 32,033 common outer rows released for the comparators' outer "
                                   "points (both arms, C_ref and C_std)", outer_rows=int(len(keep["rows"]))))
    return registry.register("comparator_release", None, body, arrays=keep)


# =========================================================================== the primary claim (for candidates)
def coverage_contrast(y, fold, cand, comp, m: int, margin: float) -> Dict[str, Any]:
    """Protocol 1.0.1 verdict of the constrained-coverage difference (candidate - comparator) on the same rows:
    paired bootstrap stratified by outer fold x class (stage_value.Replicates: 12,000 draws, seed 4506), two-sided
    interval at 1 - 0.05/m, fold benefits, their SD (ddof 1) and the >= 4 of 5 positive folds of primary_claim."""
    from feature_research.stage_value import Replicates
    y, fold = np.asarray(y).astype(int), np.asarray(fold).astype(int)
    kc, kr = (np.asarray(cand) != -1).astype(float), (np.asarray(comp) != -1).astype(float)
    rep = Replicates(y, fold)
    rep.column("cand", kc)
    rep.column("comp", kr)
    draws = rep.run()
    rows = draws["__rows__"]
    diff = (draws["cand"] - draws["comp"]) / rows
    a = 0.05 / m / 2
    lo, hi = (float(np.quantile(diff, a)), float(np.quantile(diff, 1 - a)))
    benefit = float(kc.mean() - kr.mean())
    folds = {str(k): float(kc[fold == k].mean() - kr[fold == k].mean()) for k in FOLDS}
    sd = float(np.std(list(folds.values()), ddof=1))
    positive = sum(v > 0 for v in folds.values())
    if lo > margin and benefit > sd and positive >= 4:
        v = "improved"
    elif lo >= -margin and hi <= margin:
        v = "comparable"
    elif hi < -margin:
        v = "worse"
    elif lo >= -margin:
        v = "noninferior"
    else:
        v = "inconclusive"
    return dict(verdict=v, benefit=benefit, interval=[lo, hi], level=1 - 0.05 / m, m=m, margin=margin,
                folds=folds, fold_sd=sd, positive_folds=int(positive), replicates=int(len(diff)))


def safeguards(y, cand, comp, spec: Mapping[str, Any]) -> Dict[str, Any]:
    """primary_claim.safeguards on pooled point estimates at the two locked points."""
    g = spec["primary_claim"]["safeguards"]
    pc, pr = action_point(y, cand), action_point(y, comp)
    drop = dict(retention_positive=pr["retention_positive"] - pc["retention_positive"],
                retention_negative=pr["retention_negative"] - pc["retention_negative"],
                effective_recall=pr["effective_recall"] - pc["effective_recall"],
                selective_risk=pc["selective_risk"] - pr["selective_risk"])
    ok = dict(class_retention=max(drop["retention_positive"], drop["retention_negative"]) <= g["class_retention_drop_max"]
              + 1e-12, effective_recall=drop["effective_recall"] <= g["effective_recall_drop_max"] + 1e-12,
              selective_risk=drop["selective_risk"] <= g["selective_risk_increase_max"] + 1e-12)
    return dict(changes=drop, met=ok, all_met=all(ok.values()))


def pairing_wording(candidate: str, comparator: str, name: str, contrast: Optional[Mapping[str, Any]],
                    spec: Mapping[str, Any]) -> str:
    """The report wording of one candidate / comparator pairing. The registered pairing wording describes an exact
    candidate; for any other candidate the wording states the candidate's own status, so a near-feasible candidate
    is never reported as meeting every floor exactly."""
    pc = spec["primary_claim"]
    verdict = None if contrast is None else contrast["verdict"]
    if candidate == "unavailable":
        return f"candidate unavailable: no verdict against {name} ({pc['candidate_unavailable']})"
    if candidate == "exact":
        text = pc["pairings"][comparator]["wording"].replace("C_x", name)
        return text if verdict is None else f"{verdict}: {text}"
    if verdict is None:
        return (f"no verdict against {name} ({comparator}); the candidate is {candidate} and does not meet every "
                f"floor exactly, so it does not qualify")
    return (f"{verdict} constrained coverage against {name} ({comparator}), labelled with the candidate's shortfall: "
            f"the candidate is {candidate}, does not meet every floor exactly and does not qualify "
            f"({pc['candidate_not_met_exactly']})")


def assess(arm: str, candidate_status: str, cand_actions, comparators: Mapping[str, Mapping[str, Any]], y, fold,
           m: int, spec: Mapping[str, Any]) -> Dict[str, Any]:
    """The registered primary-claim decision of one candidate: per comparator its pairing (amendment.pairing),
    the computed verdict where the pairing computes one, then the intersection-union decision
    (amendment.primary_claim) and the safeguards against every exact comparator. ``comparators[c]``: ``status``
    (from the release) and ``actions`` (outer actions on the same rows) or None when unavailable."""
    from . import amendment as AM
    margin = spec["primary_claim"]["margin"]
    per, given = {}, {}
    for c in spec["primary_claim"]["comparators"]:
        st = comparators[c]["status"]
        pair = AM.pairing(candidate_status, st, spec)
        res = None
        if pair["verdict_computed"]:
            res = coverage_contrast(y, fold, cand_actions, comparators[c]["actions"], m, margin)
        per[c] = dict(status=st, pairing=pair, contrast=res, wording=pairing_wording(candidate_status, st, c, res, spec))
        given[c] = (st, None if res is None else res["verdict"])
    claim = AM.primary_claim(candidate_status, given, spec)
    guards = {c: safeguards(y, cand_actions, comparators[c]["actions"], spec) for c in claim["exact"]}
    qualifies = bool(claim["qualifies"] and guards and all(g["all_met"] for g in guards.values()))
    return dict(arm=arm, candidate_status=candidate_status, m=m, comparators=per, claim=claim, safeguards=guards,
                primary_claim_met=qualifies,
                reason=claim["reason"] if not claim["qualifies"] else
                ("improved_with_safeguards" if qualifies else "safeguard_not_met"))
