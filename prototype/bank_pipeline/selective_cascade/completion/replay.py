"""The development scoring path, from the raw rows to the recorded actions wherever the stored models allow it.

Zero fits, no label released. The path has five links, and each one takes what the link before it computed here:

1. **Rows.** The tracked CSV gives the training population. Each outer block's rows are encoded as of their contact day
   against that fold's own fitting pool; the eligible ones must be the contract's common rows, with the same folds and
   labels, in the same order.
2. **Upstream.** The preserved PR 47 producers of each outer context score those raw rows through PR 47's ordinary new-row
   path (``corrected_stage4.inference.infer``), and ``trace`` rebuilds features, histories, rules and additive terms. Both
   are compared with the sealed stream and with everything PR 47 Step 4B stored for the same rows.
3. **PR 47 Stage 4.** The locked formula and Meta-XGBoost turn the fresh scores into the full-coverage calls, and the
   Step 5B locks into every selective policy of each arm, the kept reference among them. The registry re-derives its
   comparator locks, their outer release and its screens.
4. **PR 48 decisions.** The fresh columns replace the sealed ones in each fold's outer table. Every policy's own
   ``outer_actions`` runs on them under its sealed locks: filter, rules or heads, conflicts, precedence, reasons, trace.
5. **Aggregates.** The counts of the replayed actions must be those of the committed evaluations.

**The fitting side** (what the locks were made from) is a separate segment: ``model_evidence replay`` scores all 50
sealed requests, the ten pair contexts included, from the raw rows. Its result file is read here and must name the same
seal, cover every request and hold no fit. Each lock is then re-derived from the sealed fitting-side tables.

**What cannot be replayed** is stated by ``UNAVAILABLE``: G-2 has no outer actions, and PR 47 Step 5A never stored the
fitted standalone models, so that path starts at their authenticated raw scores. ``scope`` says for each path where it starts,
where it ends and whether raw-input fidelity is shown. ``passed`` means that every path was reproduced from its own starting
point; it does not say that the standalone scores follow from the raw rows.

Discrete values (rows, folds, routes, flags, calls, actions, reasons, rule indices) must be equal. Scores must agree
within PR 47's registered 1e-9; the largest difference is always reported. The storage type of an equal column is reported
and decides nothing (``agree``). A difference is recorded and the replay goes on, so one run names every failing link. A
broken identity (another model, fitting reference, lock, cut or archive) stops it.

**Diagnostics.** ``Progress`` appends one line per unit (a fold, a policy) to a file and flushes it to the disk before the next
unit starts. Whatever stops the replay later, what was found before is kept."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from time import perf_counter
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .. import contract as K
from ..model_evidence import dependencies as D
from . import require

FOLDS = tuple(range(5))
ARMS = ("glass", "opaque")
#: the registered LF digest of the tracked CSV (contract 1.1.0, preservation.audit.csv)
CSV_LF = "233e260d5d1d506a2c10381da5b8c2f75f2c08d1b373ca7b825e39ebe1bd30df"
STEP4B = "c4_20261213_173854"
#: PR 47 requires these stored columns exactly (``step4b.check_stream``); the EBM terms have the 1e-9 trace rule
EXACT_FLOATS = ("features", "history", "fallback", "R.cut")
#: the paths of ``scope`` in reading order; a record's keys are sorted
PATHS = ("corrected cascade producers", "PR 48 decisions", "standalone comparators", "unscored policies", "full-training artifacts",
         "deployment validation")
STANDALONE_REASON = (
    "PR 47 Step 5A kept each cell's raw scores, locks and fit journal, but never the fitted models. Scoring the raw rows "
    "again would need refits, which this commit may not run")
UNAVAILABLE = {
    "G-2": dict(part="outer actions", reason="never scored: its locks equal GLASS-A0's in every fold (no_op_S3), so the "
                                              "registered workflow stopped before outer scoring",
                population="none", evidence="its five locks are re-derived here and equal the Commit 2 locks",
                implication="none: its decision function is GLASS-A0's, which is replayed"),
    "standalone": dict(part="raw rows to raw scores of ebm_engineered and xgb_engineered", reason=STANDALONE_REASON,
                       population="the 32,033 common outer rows, and the fitting rows behind C_std",
                       evidence="the row ids, folds, labels, eligibility, archived raw scores (record and archive "
                                "digests), frozen locks, issued calls and C_std's outer actions are verified",
                       implication="R2 and C_std rest on authenticated stored scores, not on a raw replay. OPAQUE-B0 and "
                                   "OPAQUE-A0 each also fail R1 and the enrichment criterion, whose comparator is "
                                   "replayed from the raw rows. For GLASS, C_std has no feasible lock in any fold, which "
                                   "is one of the two reasons R-1 has no exact comparator; the other, C_ref, is replayed")}


# =========================================================================== comparing two arrays
def _missing(v) -> bool:
    import pandas as pd
    return v is None or v is pd.NA or isinstance(v, (float, np.floating)) and v != v


def _text(a: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The strings of a text column and where one is missing; None when it is not a text column. An object array is one only
    if each of its values is a string or missing: nothing is converted."""
    if a.dtype.kind == "U":
        return a.astype(object), np.zeros(a.shape, bool)
    if a.dtype.kind != "O":
        return None
    gone = np.array([_missing(v) for v in a.ravel()], bool).reshape(a.shape)
    if not all(isinstance(v, str) for v in a[~gone]):
        return None
    out = a.copy()
    out[gone] = ""
    return out, gone


def _plain(v):
    """One value as JSON can hold it."""
    v = "missing" if v is None else v.item() if isinstance(v, np.generic) else v
    return v if isinstance(v, (bool, int, str)) or isinstance(v, float) and np.isfinite(v) else repr(v)


def _cells(v: np.ndarray) -> np.ndarray:
    """One line per row, whatever the other axes; a column without rows stays one."""
    return v.reshape(len(v), int(np.prod(v.shape[1:], dtype=int)))


def _sample(a, b, bad, delta, rows, limit: int = 5) -> List[Dict[str, Any]]:
    """A few differing rows with their values: the first ones, and the one that differs most."""
    flat, a_, b_ = _cells(bad), _cells(a), _cells(b)
    at = [int(i) for i in np.flatnonzero(flat.any(axis=1))]
    if delta is not None and len(at) > limit:
        size = _cells(np.where(np.isnan(delta), np.inf, delta)).max(axis=1)
        worst = at[int(np.argmax(size[at]))]
        at = [worst, *(i for i in at if i != worst)]
    out = []
    for i in sorted(at[:limit]):
        cell = int(np.argmax(flat[i]))
        one = dict(position=i, row=None if rows is None else _plain(np.asarray(rows)[i]),
                   expected=_plain(a_[i, cell]), actual=_plain(b_[i, cell]))
        out.append(dict(one, cell=cell) if a.ndim > 1 else one)
    return out


def agree(stored, fresh, tolerance: Optional[float] = None, rows=None) -> Dict[str, Any]:
    """Whether ``fresh`` holds the values of ``stored``.

    * Floats: within ``tolerance``, exactly without one; NaN only where the other is NaN.
    * Integers and flags: exactly, whatever their width.
    * Text: exactly, and missing only where the other is missing. One text column has two storage types here: PR 47's
      inference returns fixed-width Unicode (``<U9``), and the same column read through a pandas table
      (``streams.request_table``) is an object array of strings. PR 47 compares them by value (``inference.compare``), and so
      does this. No value is converted: an object array with anything else than strings and missing values fails.

    A failure says what kind it is: ``structural`` (shape, or types that cannot hold the same values) or ``substantive`` (the
    values differ). Equal values under another storage type pass, and ``storage`` names both types. ``rows`` are the row ids
    the reported examples are named by."""
    a, b = np.asarray(stored), np.asarray(fresh)
    about = dict(expected_dtype=str(a.dtype), actual_dtype=str(b.dtype), expected_shape=list(a.shape), actual_shape=list(b.shape),
                 tolerance=float(tolerance or 0.0))

    def structural(reason: str) -> Dict[str, Any]:
        return dict(passed=False, mismatched=None, max_abs_diff=None, first=[], difference="structural", reason=reason, **about)
    if a.shape != b.shape:
        return structural(f"shape {a.shape} against {b.shape}")
    a, b = np.atleast_1d(a), np.atleast_1d(b)               # a single number is compared like a column of one
    number, delta, peak = all(x.dtype.kind in "fiub" for x in (a, b)), None, 0.0
    if number and "f" in (a.dtype.kind, b.dtype.kind):
        x, y = a.astype(float), b.astype(float)
        with np.errstate(invalid="ignore"):                  # inf - inf; settled on the next line
            delta = np.abs(x - y)
        delta[(x == y) | (np.isnan(x) & np.isnan(y))] = 0.0
        bad = ~np.isfinite(delta) | (delta > (tolerance or 0.0))
        finite = delta[np.isfinite(delta)]
        peak = float(finite.max()) if finite.size else 0.0
    elif number:
        bad = np.asarray(a != b)
    else:
        left, right = _text(a), _text(b)
        if left is None or right is None:
            return structural(f"{a.dtype} against {b.dtype}: not two columns of text, nor two of numbers")
        bad = np.asarray(left[0] != right[0], bool) | (left[1] != right[1])
        a, b = (np.where(gone, None, v) for v, gone in (left, right))
    at = np.flatnonzero(_cells(bad).any(axis=1))
    out = dict(passed=not len(at), mismatched=int(len(at)), max_abs_diff=peak, first=[int(i) for i in at[:5]])
    if len(at):
        out.update(about, difference="substantive", reason="the values differ", sample=_sample(a, b, bad, delta, rows),
                   max_abs_diff=peak if delta is not None else None)
    elif about["expected_dtype"] != about["actual_dtype"]:
        out["storage"] = f"{about['expected_dtype']} against {about['actual_dtype']}"
    return out


def _tolerance(name: str) -> Optional[float]:
    from corrected_cascade import streams
    return None if name.startswith(EXACT_FLOATS) else streams.TOLERANCE


def compare(stored: Mapping[str, Any], fresh: Mapping[str, Any], rows=None) -> Dict[str, Any]:
    """Every column of two sets, which must be the same set: how many agree, and each one that does not, with what differs.
    ``rows``: the row ids, for the columns that have one value or line per row.
    ``storage`` names the equal columns held under two types; ``within_tolerance`` the scores that are equal only within the
    registered tolerance."""
    names = sorted(set(stored) | set(fresh))
    failing, peaks, storage, exact = {}, {}, {}, 0
    for n in names:
        if n not in stored or n not in fresh:
            have, side = (fresh, "actual") if n in fresh else (stored, "expected")
            v, reason = np.asarray(have[n]), "only in the " + ("replay" if n in fresh else "sealed output")
            failing[n] = {"passed": False, "difference": "structural", "reason": reason, f"{side}_dtype": str(v.dtype),
                          f"{side}_shape": list(v.shape)}
            continue
        r = agree(stored[n], fresh[n], _tolerance(n), rows if np.shape(stored[n])[:1] == np.shape(rows) else None)
        if not r["passed"]:
            failing[n] = r
        elif "storage" in r:
            storage[n] = r["storage"]
        if np.asarray(stored[n]).dtype.kind == "f":
            peaks[n] = r["max_abs_diff"]
        else:
            exact += 1
    known = [v for v in peaks.values() if v is not None]
    return dict(columns=len(names), discrete=exact, scores=len(peaks), max_abs_diff=max(known) if known else 0.0,
                different=failing, storage=storage, within_tolerance={n: v for n, v in peaks.items() if v and n not in failing},
                passed=not failing)


# =========================================================================== what failed, kept as it happens
#: values that are false by nature, not by failure, and the summaries made from the other parts
_FACTS, _DERIVED = ("passed", "raw_input_replayed"), ("scope", "unavailable")


def failed(result: Any, boundary: str = "") -> List[Dict[str, Any]]:
    """Every failed comparison of a result as one flat entry: the boundary, the column and ``agree``'s account of it. A
    requirement without a column is named by its key."""
    if not isinstance(result, Mapping) or result.get("passed") is True:
        return []
    if "difference" in result:
        return [dict(boundary=boundary, **{k: v for k, v in result.items() if k != "passed"})]
    out: List[Dict[str, Any]] = []
    for key, v in result.items():
        here = f"{boundary}.{key}" if boundary else str(key)
        if key in _DERIVED:
            continue
        if key == "different" and isinstance(v, Mapping):
            for column, d in v.items():
                found = failed(dict(d, passed=False), boundary) or [dict(boundary=boundary, difference="requirement")]
                out += [dict(x, column=".".join(str(c) for c in (column, x.get("column")) if c)) for x in found]
        elif isinstance(v, Mapping):
            out += failed(v, here)
        elif v is False and key not in _FACTS:
            out.append(dict(boundary=boundary, requirement=str(key), difference="requirement", reason="does not hold"))
    if not out and result.get("passed") is False:
        out.append(dict(boundary=boundary, difference="requirement", reason=str(result.get("error", "did not pass"))))
    return out


def noted(result: Any, key: str, boundary: str = "") -> Dict[str, Any]:
    """The ``storage`` or ``within_tolerance`` entries of every comparison in a result, by boundary and column."""
    out: Dict[str, Any] = {}
    if isinstance(result, Mapping):
        for k, v in result.items():
            here = f"{boundary}.{k}" if boundary else str(k)
            if k == key and isinstance(v, Mapping):
                out.update({f"{boundary}.{c}" if boundary else str(c): x for c, x in v.items()})
            elif k == key:
                out[boundary] = v
            else:
                out.update(noted(v, key, here))
    return out


def describe(d: Mapping[str, Any]) -> str:
    """One entry of ``failed`` as a line of the log."""
    name = ".".join(str(d[c]) for c in ("boundary", "column", "requirement") if d.get(c))
    if d.get("mismatched") is None:
        return f"{name}: {d['difference']}, {d.get('reason', 'did not pass')}"
    size = "" if d.get("max_abs_diff") is None else f", largest {d['max_abs_diff']:.3g} (allowed {d['tolerance']:.0e})"
    count = d["expected_shape"][0] if d["expected_shape"] else 1
    seen = "".join(f"; row {x['position'] if x['row'] is None else x['row']}: {x['expected']!r} against {x['actual']!r}"
                   for x in d.get("sample", [])[:1])
    return f"{name}: {d['mismatched']:,} of {count:,} rows differ{size}{seen}"


class Progress:
    """The diagnostics of a replay as it runs: one JSON object per line, each on the disk before the next unit starts. The file
    is only ever appended to, so a second attempt keeps the lines of the first."""

    def __init__(self, path: Optional[Path] = None, say: Callable[[str], None] = print):
        self.path, self.say, self.now, self.done = None if path is None else Path(path), say, {}, 0
        self.write(event="replay started")

    def write(self, **line) -> None:
        if self.path is None:
            return
        from corrected_cascade.execution import jsonable
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(jsonable(dict(at=datetime.now(timezone.utc).isoformat(timespec="seconds"), **line)), sort_keys=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(text + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def start(self, step: str, **where) -> None:
        self.now = dict(step=step, **where)
        self.write(event="unit started", **self.now)

    def finish(self, result: Mapping[str, Any], label: str, lines: int = 4) -> None:
        """Keep what a unit found, then say it. Whether the unit passed is the unit's own verdict."""
        bad, passed = failed(result), bool(result["passed"])
        self.write(event="unit finished", **self.now, passed=passed, differences=bad, storage=noted(result, "storage"),
                   within_tolerance=noted(result, "within_tolerance"))
        self.done, self.now = self.done + 1, {}
        self.say(f"  {label}{'reproduced' if passed else 'NOT REPRODUCED'}")
        for d in bad[:lines]:
            self.say(f"      {describe(d)}")
        if len(bad) > lines:
            self.say(f"      and {len(bad) - lines} more" + ("" if self.path is None else f" in {self.path.name}"))

    def stopped(self, exc: BaseException) -> None:
        self.write(event="replay stopped", during=self.now, units_finished=self.done, error=f"{type(exc).__name__}: {exc}")


# =========================================================================== 1. the raw rows
def csv_identity(spec: Mapping[str, Any]) -> Dict[str, Any]:
    from data.bank_database import DEFAULT_CSV_PATH
    require(CSV_LF in spec["preservation"]["audit"]["csv"], "the contract registers another CSV digest")
    digest = hashlib.sha256(Path(DEFAULT_CSV_PATH).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return dict(source="data/raw/bank-additional-full.csv", lf_digest=digest, passed=digest == CSV_LF)


def rows_of(pop, pools: Mapping[int, Any], seal: Mapping[str, Any], per_fold: Mapping[str, Mapping[str, int]],
            registered: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[int, Any]]:
    """Each outer block encoded from the CSV against its own fold's pool: the eligible rows, their folds and labels
    against the sealed common rows, and the counts against PR 47's registered ones. Returns the raw rows too.

    ``registered``: the identity of the training population the stream seal was made on (digests of its row ids, labels,
    blocks and timeline). ``membership`` holds when the population drawn here has that identity and every replayed row is one
    of its rows. A matching row count alone would not show that."""
    from shared.features import asof
    fold, sealed = np.asarray(pop.fold).astype(int), np.asarray(seal["fold"]).astype(int)
    out, raw, ids = {}, {}, pop.X.index
    for k in FOLDS:
        block = pop.X.loc[fold == k]
        enc = asof.encode(pools[k].reference, block)
        X, want = block.loc[enc.eligible], np.asarray(seal["rows"])[sealed == k]
        y = pop.y.loc[X.index].to_numpy().astype(int)
        reg = per_fold[str(k)]
        counts = dict(eligible=len(X), eligible_positives=int(y.sum()), refused=int((~enc.eligible).sum()),
                      refused_positives=int(pop.y.loc[block.index[~enc.eligible]].sum()))
        checks = dict(rows=np.array_equal(X.index.to_numpy(), want), folds=int((sealed == k).sum()) == len(X),
                      labels=np.array_equal(y, np.asarray(seal["y"])[sealed == k].astype(int)),
                      registered_counts=all(counts[c] == reg[c] for c in counts),
                      no_outer_row_in_the_fitting_pool=not np.isin(np.asarray(pools[k].X_fit.index), block.index).any())
        out[str(k)] = dict(counts, checks=checks, passed=all(checks.values()))
        raw[k] = X
    used = np.concatenate([x.index.to_numpy() for x in raw.values()])
    checks = dict(population_identity=dict(pop.identity) == dict(registered), unique_rows=len(set(used)) == len(used),
                  every_row_is_a_training_row=bool(np.isin(used, ids.to_numpy()).all()))
    member = dict(training_rows=len(ids), row_ids_digest=pop.identity["rows_sha256"], checks=checks, passed=all(checks.values()),
                  test_rows="the CSV holds the test rows too. As in PR 47, their labels only take part in redrawing the stratified "
                            "split; no test row is scored or evaluated")
    return dict(folds=out, rows=int(sum(len(x) for x in raw.values())), membership=member,
                positives=int(sum(v["eligible_positives"] for v in out.values())),
                passed=member["passed"] and all(v["passed"] for v in out.values())), raw


# =========================================================================== 2. the corrected producers and PR 47 Stage 4
#: the three producers of a context, in the order PR 47 stores and traces them
PRODUCERS = ("stage1", "router", "stage3")


def expected_references(arm: str, pool) -> Dict[str, Dict[str, Any]]:
    """The as-of reference each producer of an outer context was fitted with, built again from the raw rows and the registered
    settings. Nothing is taken from the producers.

    The logistic regression, both routers and both Stage 3 models use the whole pool: its history-only and its fitting rows.
    The MLP does not. It stops early on part of its fitting rows, and PR 47 keeps those rows' labels out of its features:
    its reference holds the history-only rows and the gradient rows (``corrected_cascade.stage1.fit_mlp``,
    ``shared.features.fitting.HistoryBoundEngineer.fit``). So its digest is not the pool's, by design."""
    out = {n: dict(reference=pool.reference, fitted_on="history-only and fitting rows") for n in PRODUCERS}
    if arm == "opaque":
        from corrected_cascade import registration, stage1
        rule = stage1.stopping_split(registration.procedures()["stage1"]["mlp"])
        gradient, stopping = rule.split(pool.y_fit.to_numpy().astype(int))
        reference = pool.stage1_engineer(stopping=rule)().fit(pool.X_fit, pool.y_fit).serving_builder.reference_
        context = np.concatenate([pool.X_history.index.to_numpy(), pool.X_fit.index.to_numpy()[gradient]])
        require(np.array_equal(np.sort(np.asarray(reference.row_ids)), np.sort(context)),
                "PR 47's engineer did not build the MLP's reference from the history-only and gradient rows")
        out["stage1"] = dict(reference=reference, rule=rule, gradient=gradient, stopping=stopping,
                             fitted_on="history-only and gradient rows, without the early-stopping rows")
    return out


def authenticate(objects, arm: str, k: int, pool, pop, recorded: Sequence[str]) -> Dict[str, Any]:
    """The fitting reference of each producer of one outer context: rows of the training context only, none of the outer
    block, exactly the reference ``expected_references`` builds, and the digest PR 47 Step 4B recorded for the same producer
    (``recorded``, in ``PRODUCERS`` order). For the MLP also the early-stopping split: the registered one, in the feature
    engineer and in the network, a partition of the fitting rows, with no stopping row in the reference. Any other identity
    stops the replay, and the message names each requirement that does not hold."""
    from corrected_cascade import graph as G
    from shared.features.fitting import rows_sha256
    s, r, p = objects
    fold, ids = np.asarray(pop.fold).astype(int), pop.X.index.to_numpy()
    allowed, outer = ids[np.isin(fold, G.contexts_for(f"outer_{k}").blocks)], ids[fold == k]
    want, state, out, wrong = expected_references(arm, pool), s.feature_state_, {}, []
    require(len(recorded) == len(PRODUCERS), f"outer_{k}.{arm}: PR 47 recorded {len(recorded)} fitting references, not three")
    for name, builder, digest in zip(PRODUCERS, (state.serving_builder, r.engineer, p.serving.pipeline), recorded):
        ref, w = builder.reference_, want[name]
        held, found = np.asarray(ref.row_ids), ref.digest()
        checks = dict(only_training_context_rows=bool(np.isin(held, allowed).all()), no_outer_row=not np.isin(held, outer).any(),
                      equals_the_rebuilt_reference=found == w["reference"].digest(), equals_the_recorded_reference=found == digest)
        if name == "stage1" and "rule" not in w:
            checks["fitted_without_early_stopping"] = state.stopping is None
        elif name == "stage1":
            g, t, fitting = w["gradient"], w["stopping"], pool.X_fit.index.to_numpy()
            same = lambda x: np.array_equal(x.gradient_rows_, g) and np.array_equal(x.stopping_rows_, t)
            checks.update(
                registered_early_stopping_rule=state.stopping is not None and state.stopping.record() == w["rule"].record(),
                the_engineer_used_that_split=same(state), the_network_used_that_split=same(s.model),
                the_split_is_a_partition=np.array_equal(np.sort(np.concatenate([g, t])), np.arange(len(fitting))),
                same_fitting_rows=state.fit_rows_sha256_ == rows_sha256(pool.X_fit.index),
                no_early_stopping_row=not np.isin(held, fitting[t]).any())
        out[name] = dict(digest=found, rows=int(len(held)), fitted_on=w["fitted_on"], checks={c: bool(v) for c, v in checks.items()})
        lost = [c for c, ok in checks.items() if not ok]
        if lost:
            wrong.append(f"{name}: {', '.join(lost)} (found {found[:12]} with {len(held):,} rows, rebuilt "
                         f"{w['reference'].digest()[:12]} with {len(w['reference'].row_ids):,}, recorded {str(digest)[:12]})")
    require(not wrong, f"outer_{k}.{arm}: a producer's fitting reference is not the registered one. {'; '.join(wrong)}")
    return out


def bundle(objects, arm: str, k: int, models: Mapping[str, Any], site: Mapping[str, Any], cuts: Mapping[str, float], X
           ) -> Dict[str, Any]:
    """``corrected_stage4.step4b.bundle`` for an outer context, from producers the preserved store authenticated: the router
    and Stage 3 arms, the cuts the stream seal recorded for these producers, and the sealed native cut of Stage 4."""
    from corrected_stage4.inference import FORMAT
    s, r, p = objects
    require((r.arm, p.arm) == dict(glass=("glass", "EBM"), opaque=("rf", "XGB"))[arm], f"outer_{k}: wrong router or Stage 3")
    found = dict(stage1=float(s.optimal_threshold), stage3=float(p.cut))
    require(dict(cuts) == found, f"outer_{k}.{arm}: the producers' cuts {found} are not the sealed ones {dict(cuts)}")
    require(site["site"] == f"{arm}.fold{k}" and site["native"]["cut"] == models["reference"]["cut"],
            f"outer_{k}.{arm}: the Stage 4 model is not this site's lock")
    return dict(format=FORMAT, arm=arm, context=f"outer_{k}", policy="full_coverage", schema=list(X), upstream=tuple(objects),
                models=models, B=site["controls"]["B"])


def score(b: Mapping[str, Any], X) -> Dict[str, np.ndarray]:
    """One fold's raw rows through the three producers and the locked Stage 4, with the full trace (PR 47's code)."""
    from corrected_stage4.inference import infer, trace
    out = infer(b, X)
    trace(b, X, out, training=True)                         # raises when a rebuilt score, route or call differs
    return out


def upstream(p, arm: str, k: int, b, X, refused, stored: Mapping[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """The fresh columns of one arm and fold. They are compared as PR 47 Step 4B did (``step4b.outer``): with every column of
    the sealed request, the two derived router columns included, and with everything Step 4B stored for the same rows. Row
    ids are a column of both. ``refused``: the block's rows before the pool's first eligible day, which are never scored."""
    name = f"outer_{k}.{arm}.score_b{k}"
    p.request(name)                                         # its rows are this block's, and no producer was fitted on them
    table = p.streams.request(name)
    sealed = dict(rows=table.index.to_numpy(), refused=p.streams.refused(name),
                  **{c: table[c].to_numpy() for c in table if c not in ("block", "producers")})
    out = score(b, X)
    fresh = dict(out, refused=np.asarray(refused))
    seal = compare(sealed, {c: fresh[c] for c in sealed if c in fresh}, fresh["rows"])
    step4b = compare(stored, fresh, fresh["rows"])
    return out, dict(rows=len(X), sealed_stream=seal, stored_step4b=step4b, passed=seal["passed"] and step4b["passed"])


def site_table(out: Mapping[str, np.ndarray], k: int):
    """The fold's outer site table (``step4a._table``) from the fresh columns alone."""
    import pandas as pd
    from corrected_cascade import streams
    t = pd.DataFrame({new: out[old] for new, old in streams.HISTORICAL.items()}, index=pd.Index(out["rows"]))
    t["block"] = k
    for c in ("stage1_flag", "stage3_flag"):
        t[c] = out[c]
    return t


def substitute(data: Mapping[str, Any], fresh: Mapping[int, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """``data`` with every fold's outer table rebuilt from the replayed columns. The sealed table is only compared."""
    tables, report = {}, {}
    for k in FOLDS:
        old = data["tables"][k]["outer"]
        require(set(old) <= set(fresh[k]), f"fold {k}: the replay lacks {sorted(set(old) - set(fresh[k]))}")
        new = fresh[k][list(old)].astype({"block": old["block"].dtype})
        new.index.name = old.index.name
        report[str(k)] = compare(*({"rows": t.index.to_numpy(), **{c: t[c].to_numpy() for c in t}} for t in (old, new)),
                                 new.index.to_numpy())
        tables[k] = dict(data["tables"][k], outer=new)
    return dict(data, tables=tables), dict(folds=report, passed=all(r["passed"] for r in report.values()))


def aligned(fresh: Mapping[int, Mapping[str, np.ndarray]], column: str, rows, fold) -> np.ndarray:
    """One replayed column of all folds in the order of the common rows."""
    out = None
    for k in FOLDS:
        v, at = np.asarray(fresh[k][column]), np.flatnonzero(np.asarray(fold).astype(int) == k)
        require(np.array_equal(np.asarray(fresh[k]["rows"]), np.asarray(rows)[at]), f"fold {k}: another row order")
        out = np.empty((len(rows),), v.dtype) if out is None else out
        out[at] = v
    return out


# =========================================================================== 3. the PR 47 references
def references(arm: str, cols: Mapping[str, np.ndarray], y, fold, *, seal, locks, archive, kept: str, evaluation,
               comparator, comparator_lock, rows=None) -> Dict[str, Any]:
    """The full-coverage calls and confidences, all Step 5B policies under their locks, and C_ref's outer actions."""
    from selective5b import analysis
    from selective5b import selective as sel
    from .. import comparators as C
    from ..closeout.measures import CELLS
    d = np.asarray(cols["R.decision"]).astype(np.int8)
    conf = dict(reliability=sel.reliability_confidence(cols["policy.primary.eta"]),
                margin=sel.margin_confidence(cols["R.u"], cols["R.cut"]))
    native = compare({"native": seal[f"{arm}.native"], **{o: seal[f"{arm}.conf.{o}"] for o in conf}}, dict(conf, native=d), rows)
    A = dict(d=d, score=cols["R.score"], u=cols["R.u"], cut=cols["R.cut"], confidence=cols["R.confidence"],
             eta=dict(primary=cols["policy.primary.eta"], control=cols["policy.control.eta"]))
    mark = f"{arm}.names."
    stored = {str(name): archive[f"{arm}.counts.{n[len(mark):]}"][i]
              for n in archive if n.startswith(mark) for i, name in enumerate(archive[n])}
    replayed, different, actions = set(), {}, {}
    for pol in analysis.policies(dict(arms={arm: A}, fold=np.asarray(fold)), locks, arm):
        if not pol.available:
            continue
        replayed.add(pol.name)
        saved = archive.get(f"{arm}.actions.{pol.name}")
        counts = analysis.fold_counts(np.asarray(y), np.asarray(fold), pol.a, d)
        found = compare(*({n: v for n, v in side.items() if v is not None} for side in (
            dict(counts=stored.get(pol.name), actions=saved), dict(counts=counts, actions=None if saved is None else pol.a))))
        if not found["passed"]:
            different[pol.name] = found
        if pol.name == kept:
            actions[kept] = pol.a
    require(kept in actions, f"{arm}: the kept reference {kept} was not replayed")
    different.update({n: dict(passed=False, difference="structural", reason="stored, not replayed")
                      for n in sorted(set(stored) - replayed)})
    a, y, at = actions[kept], np.asarray(y), np.asarray(fold)
    pt, saved = C.action_point(y, a), evaluation["policies"][kept]["pooled"]
    moved = {k: agree(saved[k], pt[k], 1e-12) for k in ("coverage", "precision", "npv", "effective_recall", "selective_risk")}
    moved = {k: r for k, r in moved.items() if not r["passed"]}
    if comparator["actions"] is None:
        cref = dict(status=comparator["status"], passed=True, note="no outer actions are registered")
    else:
        got = C.outer_actions(comparator_lock, d, conf, fold)
        cref = dict(agree(comparator["actions"], got, rows=rows), status=comparator["status"])
    return dict(native=native, step5b=dict(replayed=len(replayed), different=different, passed=not different),
                kept=dict(policy=kept, counts={c: int(pt[c]) for c in CELLS}, folds={
                    str(k): {c: int(v) for c, v in C.action_point(y[at == k], a[at == k]).items() if c in CELLS}
                    for k in FOLDS}, different=moved, passed=not moved),
                C_ref=cref, passed=native["passed"] and not different and not moved and cref["passed"])


def standalone(arm: str, spec, sites: Mapping[int, Tuple[Mapping, Mapping]], rows, fold, seal, comparator, comparator_lock
               ) -> Dict[str, Any]:
    """The designated standalone cell from its archived raw scores (``UNAVAILABLE``): the frozen lock issues the calls
    again, and C_std's sealed cuts are applied to them. ``sites``: fold -> (frozen lock, stored outer arrays)."""
    from standalone5a import cells
    from .. import comparators as C
    from .. import curves as CV
    fresh, report = {}, {}
    for k in FOLDS:
        frozen, arrays = sites[k]
        fresh[k] = dict(rows=arrays["rows"], **cells.issue(spec, frozen, arrays["raw"]))
        report[str(k)] = compare(arrays, fresh[k], fresh[k]["rows"])
    full, conf = CV.standalone_curve_arrays(fresh, np.asarray(rows))
    sealed = compare({"full": seal[f"{arm}.standalone.full"], "confidence": seal[f"{arm}.standalone.confidence"]},
                     dict(full=full, confidence=conf), rows)
    cstd = (dict(status=comparator["status"], passed=True, note="no outer actions are registered")
            if comparator["actions"] is None else
            dict(agree(comparator["actions"], C.outer_actions(comparator_lock, full, dict(own=conf), fold), rows=rows),
                 status=comparator["status"]))
    return dict(cell=CV.STANDALONE[arm], start="archived raw scores", raw_input_replayed=False, folds=report,
                sealed_curves=sealed, C_std=cstd,
                passed=sealed["passed"] and cstd["passed"] and all(r["passed"] for r in report.values()))


# =========================================================================== 4. the PR 48 policies
class Decision:
    """One executed policy: its sealed locks, how a fold's lock is derived again and how its outer rows are decided."""

    def __init__(self, name: str, locks: Mapping[str, Any], lock: Callable[[int], Mapping], outer: Optional[Callable],
                 stored: Optional[Mapping[str, np.ndarray]], action: Optional[str], digest: Callable[[Any], str]):
        self.name, self.locks, self.lock, self.outer, self.stored = name, locks, lock, outer, stored
        self.action, self.digest = action, digest


def decide(dec: Decision, rows, y, fold, committed: Optional[Tuple[Mapping, Mapping]], reasons: Mapping[int, str]
           ) -> Dict[str, Any]:
    """The policy's locks again from their receipts, its outer actions and traces from the replayed scores, and the
    aggregates. ``committed``: the pooled and per-fold counts of its evaluation record."""
    from .. import comparators as C
    from ..closeout.measures import CELLS
    locked = {str(k): dec.digest(dec.lock(k)) == dec.digest(dec.locks["folds"][str(k)]) for k in FOLDS}
    out = dict(lock_status=dec.locks["status"], locks_reproduced=locked, passed=all(locked.values()))
    if dec.outer is None:
        return dict(out, outer="not scored (see unavailable)")
    arrays, _ = dec.outer(np.asarray(rows))
    r = compare(dec.stored, arrays, rows)
    a = np.asarray(arrays[f"action.{dec.action}"]).astype(int)
    order = np.array_equal(arrays["rows"], rows) and np.array_equal(np.asarray(arrays["fold"]).astype(int), fold)
    pooled, folds = committed
    same = lambda u, v: all(int(u[c]) == int(v[c]) for c in CELLS)
    counts = same(C.action_point(y, a), pooled) and all(
        same(C.action_point(y[fold == k], a[fold == k]), folds[str(k)]) for k in FOLDS)
    why = np.asarray(arrays["trace.reason"]).astype(int)[np.asarray(arrays["trace.action"]).astype(int) == -1]
    seen = {reasons.get(int(v), str(int(v))): int((why == v).sum()) for v in np.unique(why)}
    return dict(out, outer=dict(r, rows_and_folds=order), actions=dict(
        positive=int((a == 1).sum()), negative=int((a == 0).sum()), abstained=int((a == -1).sum())),
        abstention_reasons=seen, aggregates_equal=counts, passed=out["passed"] and r["passed"] and order and counts)


def decisions(glass: Mapping[str, Any], opaque: Mapping[str, Any], stored: Callable[[str], Optional[Mapping]]
              ) -> List[Decision]:
    """The seven executed policies with their own modules, settings, stores and sealed locks. ``glass`` and ``opaque``
    are the loaded inputs whose outer tables hold the replayed scores."""
    from feature_research import research_records as records
    from .. import a0 as R
    from .. import opaque_run as P
    from ..closeout.record import EVALUATIONS
    from ..corrections import glass_g1 as G1
    from ..corrections import glass_g2 as G2
    from ..corrections import glass_r1 as R1
    from ..corrections import opaque_a0l as A0L

    def opened(name, store_cls):
        pol, run = D.POLICIES[name], PurePosixPath(D.POLICIES[name].run)
        store = store_cls(K.ROOT / run.parent, run.name)
        return store, store.plan()["content_sha256"], records.read_run_record(run.name, pol.locks, root=K.ROOT / run.parent)
    s = R.settings(R.registration(), glass["contract"])
    r1 = dict(s, cfg=R1.r1_config(s["cfg"]))
    r1["sha"] = R1.settings_digest(r1)
    out = []
    for name, mod, prep, st in (("GLASS-A0", R, R.prepare, s), ("G-1", G1, G1.prepare, s), ("G-2", G2, R.prepare, s),
                                ("R-1", R1, R.prepare, r1)):
        store, plan, lr = opened(name, mod.Store)
        locks = {k: lr["folds"][str(k)] for k in FOLDS}

        def lock(k, mod=mod, prep=prep, st=st, store=store, plan=plan):
            q = prep(glass, st["floors"], k)
            return R.jsonable(dict(mod.fold_lock(q, store, plan, st, k), prepare=R.prep_summary(q)))

        def outer(rows, fn=(G1 if name == "G-1" else R).outer_actions, st=st, lr=lr, locks=locks):
            return fn(glass, locks, lr["status"], st["floors"], rows, {k: locks[k]["prepare"] for k in FOLDS})
        scored = name in EVALUATIONS
        out.append(Decision(name, lr, lock, outer if scored else None, stored(name) if scored else None,
                            EVALUATIONS[name][1] if scored else None, R.digest))
    s3 = P.settings(P.registration(), opaque["contract"])
    for name in P.PROTOTYPES:
        store, plan, lr = opened(name, P.Store)

        def lock(k, name=name, store=store, plan=plan):
            return P.jsonable(P.fold_lock(name, P.prepare(name, opaque, k), store, plan, s3, k))

        def outer(rows, name=name, store=store, lr=lr):
            return P.outer_actions(name, opaque, lr, store, s3, rows)
        out.append(Decision(name, lr, lock, outer, stored(name), EVALUATIONS[name][1], R.digest))
    sl = A0L.settings(s3)
    store, plan, lr = opened("A0-L", A0L.Store)
    out.append(Decision("A0-L", lr, lambda k: R.jsonable(A0L.fold_lock(P.prepare_a0(opaque, k), store, plan, sl, k)),
                        lambda rows: A0L.outer_actions(opaque, lr, store, sl, rows), stored("A0-L"),
                        EVALUATIONS["A0-L"][1], R.digest))
    return out


# =========================================================================== the fitting-side segment and the bundles
def fitting_segment(path: Path, p) -> Dict[str, Any]:
    """The result of ``model_evidence replay``: made by the present code in this environment on the accepted seal, every
    sealed request replayed in full, no fit, every score within the registered tolerance."""
    from ..model_evidence.__main__ import _identity
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    names = p.requests()
    now = json.loads(json.dumps(_identity(p.seal)))
    totals = body["replay"]
    checks = dict(kind=body["kind"] == "pr48_step4b_replay", identity=body["identity"] == now, passed=body["passed"] is True,
                  no_fit=body["fits"] == {}, no_failed_request=body["failed_requests"] == [],
                  every_request=sum(t["requests"] for t in totals.values()) == len(names)
                  and all(t["passed"] == t["requests"] for t in totals.values()))
    return dict(requests=len(names), arms={a: dict(requests=t["requests"], rows=t["rows"], max_abs_diff=t["max_abs_diff"],
                                                   mismatches=t["mismatches"]) for a, t in totals.items()},
                seal=body["identity"]["seal_content_sha256"], checks=checks, passed=all(checks.values()))


def bundles(pop) -> Dict[str, Any]:
    """The two frozen full-population PR 47 artifacts: digest and binding on reload, then their sealed fixture rows from
    the CSV through the ordinary path. This is artifact fidelity, not development scoring and not a deployment check."""
    from corrected_stage4 import recovery4b as B
    saved = {n: B.b.read(B.SOURCE, f"step4b_{n}") for n in ("frozen",)}
    require(saved["frozen"]["content_sha256"] == B.registration()["content"]["frozen"], "the frozen record is not the pinned one")
    from corrected_stage4.verify4b import RECOVER
    replay = B.read(RECOVER, "replay")
    arc, out = replay["archive"], {}
    folder = B.ROOT / RECOVER / "step4br_local"
    require(B._file_sha(folder / arc["file"]) == arc["sha256"], "the fixture archive differs from its record")
    sealed = B._arrays_read(folder, arc["file"], arc["arrays"])
    for arm in ARMS:
        man = saved["frozen"]["artifacts"][arm]
        want = {n.split(".", 1)[1]: v for n, v in sealed.items() if n.startswith(arm + ".")}
        got, _, _ = B.score(B.load(man), pop.X.loc[want["rows"]], training=True)
        r = compare(want, got, want["rows"])
        out[arm] = dict(artifact=man["sha256"], locks=man["locks"], fixture_rows=int(len(want["rows"])), **r)
    return dict(arms=out, passed=all(v["passed"] for v in out.values()),
                role="PR 47 full-population artifacts, unchanged; PR 48 froze none")


# =========================================================================== everything together
def _inputs() -> Dict[str, Any]:
    """Every authenticated input, each through the reader the earlier steps wrote."""
    from corrected_stage4 import recovery4b as B
    from corrected_stage4 import step4a as S
    from .. import a0 as R
    from .. import comparators as C
    from .. import curves as CV
    from .. import evaluation as E
    from .. import opaque_run as P
    from .. import registry as REG
    from ..closeout import record as CR
    from ..model_evidence.error_review import _outer_node
    from ..model_evidence.replay import Preserved
    preserved = Preserved()
    glass, opaque = R.load(R.registration()), P.load(P.registration())
    auth, contract = glass["auth"], glass["contract"]
    parents, root = auth["parents"], S.default_root()
    locks4a = parents["step4a_locks"]
    folder4a = K.BANK / Path(contract["parents"]["records"]["step4a_locks"]["path"]).parent
    outer4b = B.b.read(STEP4B, "step4b_outer")
    require(outer4b["content_sha256"] == B.registration()["content"]["outer"], "the Step 4B outer record is not the pinned one")
    reg = REG.Registry()
    chain = reg.verify(inputs=True)
    e5 = parents["step5b_evaluation"]
    locks5 = B.b.read("c5_20261214_164848", "step5b_locks")
    require(locks5["content_sha256"] == e5["release"], "the Step 5B locks are not the ones its evaluation released against")
    return dict(preserved=preserved, glass=glass, opaque=opaque, contract=contract, auth=auth, spec=CR.specification(),
                models=S._models_read(folder4a, locks4a["archives"]["models"]["sha256"]), sites=locks4a["sites"],
                step4b=S._arrays_read(root / STEP4B / B.b.BINARY, outer4b["archive"]["file"], outer4b["archive"]["arrays"]),
                step4b_content=outer4b["content_sha256"], step4b_references={a: {k: [
                    x["identity"]["reference"]["sha256"] for x in outer4b["sites"][f"{a}.fold{k}"]["trace"]["references"]]
                    for k in FOLDS} for a in ARMS}, outer=E.outer_inputs(reg), comparator_locks={
                    a: chain.find("comparator_locks", a)["body"] for a in ARMS},
                seal=CV.bind(C.SEAL_RUN, root=K.ROOT, content_sha256=C.SEAL_CONTENT, arrays=True)["arrays"],
                locks5b=locks5["locks"], evaluation5b=e5, archive5b=S._arrays_read(
                    K.BANK / Path(contract["parents"]["records"]["step5b_evaluation"]["path"]).parent,
                    e5["archive"]["file"], e5["archive"]["arrays"]),
                tracked=CR.tracked(), stored=_outer_node, registry_replay=lambda: _registry(reg))


def _registry(registry) -> Dict[str, Any]:
    """The registry's own zero-fit replay: comparator locks from the fitting rows, their outer release and the screens."""
    from .. import amendment as AM
    from ..step4a import replay_results
    results = replay_results(registry, AM.specification())
    return dict(results=results, passed=bool(results) and all(results.values()))


def _standalone_sites(inp: Mapping[str, Any], cell: str) -> Dict[int, Tuple[Mapping, Mapping]]:
    from .. import curves as CV
    auth, reg = inp["auth"], inp["contract"]["parents"]["standalone_cells"]
    folder, units, out = K.BANK / reg["folder"], auth["parents"]["step5a_handoff"]["body"]["units"], {}
    for k in FOLDS:
        unit = f"f{k}_{cell}"
        rec = K._record_at(folder / f"step5a_{unit}.json", units[unit])
        lock = K._record_at(folder / f"step5a_{unit}_lock.json", rec["lock"])
        out[k] = (lock["frozen"], CV._read(folder, rec["archive"]))
    return out


def _committed(t: Mapping[str, Any]) -> Optional[Tuple[Mapping, Mapping]]:
    ev = t["evaluation"]
    if not ev:
        return None
    nested = (ev.get("candidates") or ev.get("components") or {}).get("filter+pass1+pass2") or {}
    return ev.get("pooled") or nested["pooled"], ev.get("folds") or nested["folds"]


def _reasons(arm: str) -> Dict[int, str]:
    from .. import glass_a0 as G
    from .. import opaque as O
    return {int(v): n for n, v in (G if arm == "glass" else O).REASONS.items()}


def run(fitting: Path, inp: Optional[Mapping[str, Any]] = None, say=print, progress: Optional[Path] = None) -> Dict[str, Any]:
    """Every link for every policy and reference. ``fits`` counts whatever PR 47's meter saw; it must be empty. ``progress`` is
    the diagnostics file: whatever stops this function, it holds every unit that finished and the reason of the stop."""
    log = Progress(progress, say)
    try:
        body = _links(Path(fitting), log, inp)
    except BaseException as exc:                            # an interruption too: the file says where it was
        log.stopped(exc)
        raise
    log.write(event="replay finished", passed=body["passed"], units_finished=log.done, seconds=body["seconds"])
    return body


def _producers(p, inp: Mapping[str, Any], raw: Mapping[int, Any], log: Progress) -> Tuple[Dict[str, Dict], Dict[str, Dict]]:
    """The ten producer folds: fresh columns and comparisons, each fold kept before the next one starts. A broken identity stops
    here. When PR 47's own inference or trace refuses a fold, that is the fold's result; the other folds are still scored, and
    the replay stops after them, because the later links need every fold."""
    from corrected_stage4.step4a import Step4AError
    pop, blocks = p.pop, np.asarray(p.pop.fold).astype(int)
    fresh, up = {a: {} for a in ARMS}, {a: {} for a in ARMS}
    for i, (arm, k) in enumerate(((a, k) for a in ARMS for k in FOLDS), start=1):
        log.start("corrected producers and PR 47 Stage 4", arm=arm, fold=k)
        context, name, pool = f"outer_{k}", f"{arm}.fold{k}.", inp["glass"]["pools"][k]
        require(inp[arm]["references"][k] == pool.reference.digest(), f"{context}.{arm}: the arm's pool is another one")
        objects = p.producers(context, arm)
        owned = authenticate(objects, arm, k, pool, pop, inp["step4b_references"][arm][k])
        b = bundle(objects, arm, k, inp["models"][arm][k], inp["sites"][arm][str(k)],
                   p.seal["streams"][f"{context}.{arm}.score_b{k}"]["cuts"], raw[k])
        block = pop.X.index[blocks == k]
        try:
            fresh[arm][k], found = upstream(p, arm, k, b, raw[k], block[~block.isin(raw[k].index)].to_numpy(), {
                n[len(name):]: v for n, v in inp["step4b"].items() if n.startswith(name)})
        except (ValueError, AssertionError, Step4AError) as exc:
            found = dict(rows=len(raw[k]), error=f"{type(exc).__name__}: {exc}"[:2000], passed=False)
        up[arm][str(k)] = dict(found, references=owned)
        log.finish(up[arm][str(k)], f"[{i:2d}/10] {arm} fold {k}: {len(raw[k]):,} raw rows, ")
    lost = [f"{a} fold {k}" for a in ARMS for k in FOLDS if k not in fresh[a]]
    require(not lost, f"PR 47's inference refused {', '.join(lost)}: the later links need every fold")
    return fresh, up


def _links(fitting: Path, log: Progress, inp: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    from corrected_cascade import execution as EX
    from standalone5a import cells
    from .. import curves as CV
    from ..model_evidence.__main__ import FITS
    clock, seconds = perf_counter(), {}

    def lap(name):
        nonlocal clock
        now = perf_counter()
        seconds[name], clock = round(now - clock, 1), now
        log.say(f"  {name}: {seconds[name]:.0f} s")

    def unit(step, label, work, **where):
        """One unit: announced, done, and kept in the diagnostics before anything else runs."""
        log.start(step, **where)
        result = work()
        log.finish(result, label)
        return result
    log.start("authenticated inputs")
    inp = dict(inp or _inputs())
    p, seal, y = inp["preserved"], inp["seal"], np.asarray(inp["seal"]["y"]).astype(int)
    rows, fold = np.asarray(seal["rows"]), np.asarray(seal["fold"]).astype(int)
    lap("authenticated inputs")
    body: Dict[str, Any] = dict(kind="pr48.end_to_end_replay/2", tolerance=1e-9)
    with EX.Meter() as meter, EX.worker_environment():
        body["csv"] = csv_identity(inp["spec"])
        per_fold = inp["auth"]["registrations"]["pr47_development_comparisons"]["populations"]["corrected_outer"]["per_fold"]
        log.start("raw rows")
        body["population"], raw = rows_of(p.pop, inp["glass"]["pools"], seal, per_fold, p.seal["plan"]["population"])
        log.finish(body["population"], f"{body['population']['rows']:,} raw rows, their folds and labels: ")
        lap("raw rows, folds, labels and as-of eligibility")
        body["fitting_side"] = unit("fitting side", "the 50 sealed requests of the fitting side: ", lambda: fitting_segment(fitting, p))
        fresh, up = _producers(p, inp, raw, log)
        body["upstream"] = {a: dict(folds=up[a], passed=all(v["passed"] for v in up[a].values())) for a in ARMS}
        lap("corrected producers and PR 47 Stage 4")
        replaced, body["boundary"] = {}, {}
        for arm in ARMS:
            log.start("Stage 4 input tables", arm=arm)
            replaced[arm], body["boundary"][arm] = substitute(inp[arm], {k: site_table(fresh[arm][k], k) for k in FOLDS})
            log.finish(body["boundary"][arm], f"{arm}: the tables PR 48 decides on: ")
        body["references"], body["standalone"] = {}, {}
        columns = ("R.decision", "R.score", "R.u", "R.cut", "R.confidence", "policy.primary.eta", "policy.control.eta")
        for arm in ARMS:
            comps, cl = inp["outer"]["comparators"][arm], inp["comparator_locks"][arm]["comparators"]
            cell = CV.STANDALONE[arm]
            body["references"][arm] = unit("PR 47 references", f"{arm}: PR 47's selective policies and C_ref: ", lambda: references(
                arm, {c: aligned(fresh[arm], c, rows, fold) for c in columns}, y, fold, seal=seal, locks=inp["locks5b"],
                archive=inp["archive5b"], kept=inp["spec"]["references"]["corrected_selective"]["operating_point"][arm],
                evaluation=inp["evaluation5b"]["arms"][arm], comparator=comps["C_ref"], comparator_lock=cl["C_ref"], rows=rows),
                arm=arm)
            body["standalone"][arm] = unit("standalone comparators", f"{arm}: {cell} from its archived scores, and C_std: ",
                                           lambda: standalone(arm, cells.specifications()[cell], _standalone_sites(inp, cell), rows,
                                                              fold, seal, comps["C_std"], cl["C_std"]), arm=arm)
        body["registry"] = unit("registry results", "the registry's comparator locks and screens: ", inp["registry_replay"])
        lap("PR 47 references, comparators and registry results")
        body["policies"] = {}
        for i, dec in enumerate(decisions(replaced["glass"], replaced["opaque"], inp["stored"]), start=1):
            log.start("PR 48 policy", policy=dec.name)
            r = decide(dec, rows, y, fold, _committed(inp["tracked"][dec.name]), _reasons(D.POLICIES[dec.name].arm))
            body["policies"][dec.name] = r
            log.finish(r, f"[{i}/{len(D.POLICIES)}] {dec.name}: ")
        lap("PR 48 locks, actions and traces")
        body["artifacts"] = unit("PR 47 full-population artifacts", "the two full-population artifacts after reload: ",
                                 lambda: bundles(p.pop))
        lap("PR 47 full-population artifacts")
    body["fits"] = {c: meter.calls[c] for c in FITS if meter.calls.get(c)}
    body["unavailable"] = UNAVAILABLE
    body["sources"] = dict(stream_seal=p.seal["content_sha256"], step4b_outer=inp["step4b_content"],
                           step5b_locks=inp["evaluation5b"]["release"], comparator_release=inp["outer"]["release"],
                           policies={n: t["digests"] for n, t in inp["tracked"].items()})
    body["scope"], body["passed"] = scope(body), verdict(body)
    return dict(body, seconds=seconds)


def scope(body: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """For each path: where it starts and ends, whether raw-input fidelity is shown, and whether it was reproduced.
    ``raw_input_fidelity`` is None where no scoring from raw rows was attempted or none exists."""
    every = lambda part: set(body[part]) == set(ARMS) and all(v["passed"] for v in body[part].values())
    scored = {p: v for p, v in body["policies"].items() if "actions" in v}
    raw = body["csv"]["passed"] and body["population"]["passed"] and every("upstream")
    return {
        "corrected cascade producers": dict(
            starts_from="raw rows", ends_at="PR 47 Stage 4 calls, the kept selective references and C_ref", raw_input_fidelity=bool(raw),
            reproduced=bool(raw and every("references") and body["fitting_side"]["passed"])),
        "PR 48 decisions": dict(
            starts_from="raw rows, through the corrected producers", ends_at="actions, reasons and traces", policies=sorted(scored),
            raw_input_fidelity=bool(raw and every("boundary")), reproduced=all(v["passed"] for v in scored.values())),
        "standalone comparators": dict(
            starts_from="archived raw scores", ends_at="full-coverage calls (R2) and C_std", raw_input_fidelity=False,
            reproduced=every("standalone"), limitation=UNAVAILABLE["standalone"]["reason"]),
        "unscored policies": dict(
            starts_from="stored fitting-side tables", ends_at="locks only: no outer action exists", policies=sorted(
                set(body["policies"]) - set(scored)), raw_input_fidelity=None,
            reproduced=all(v["passed"] for p, v in body["policies"].items() if p not in scored)),
        "full-training artifacts": dict(
            starts_from="fixture rows from the CSV", ends_at="scores of the two PR 47 bundles after reload", raw_input_fidelity=None,
            reproduced=body["artifacts"]["passed"], limitation="PR 48 froze no artifact"),
        "deployment validation": dict(starts_from=None, ends_at=None, raw_input_fidelity=None, reproduced=None,
                                      limitation="not done: no evidence on unexposed or later rows exists for any system")}


def verdict(body: Mapping[str, Any]) -> bool:
    """Every link reproduced from its own starting point (``scope``), all seven policies present, and no fit."""
    arms = [body[part][a]["passed"] for part in ("upstream", "boundary", "references", "standalone") for a in ARMS]
    return bool(body["csv"]["passed"] and body["population"]["passed"] and body["fitting_side"]["passed"] and all(arms)
                and set(body["policies"]) == set(D.POLICIES) and all(v["passed"] for v in body["policies"].values())
                and body["registry"]["passed"] and body["artifacts"]["passed"] and not body["fits"])
