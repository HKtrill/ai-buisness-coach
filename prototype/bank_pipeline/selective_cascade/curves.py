"""PR 48 comparator-curve seal (decision contract ``comparisons.curves_gate``): zero fits, before any PR 48 outer score.

``seal(reg, auth)`` returns the record body and its local arrays:

* the PR 47 Step 5B row archive is read only after its file digest equals the authenticated Step 5B manifest (itself
  cross-bound to the Commit 1 registration by ``contract.authenticate``) and every array equals its manifest digest;
* the Step 5A archives of the designated standalone cells (one per fold) and the Step 5A population archive are read
  only after their file and array digests equal their authenticated Step 5A records;
* rows are aligned by row id: the Step 5B rows are the registered common outer rows (unique), each cell's fold archive
  holds exactly the eligible rows of that outer block, every common row is eligible, and labels and folds agree with
  the population archive;
* every curve is rebuilt from row-level arrays with per-fold counts (``arbiter_landscape.tie_curve``: whole ties, one
  shared threshold); the corrected_selective curves must reproduce the archived Step 5B curves exactly.

The seal is one node of a run's store (``corrected_cascade.store.NodeStore``, PR 47's): its arrays are renamed into
place before its receipt is written, and every read verifies the receipt, the output file digest and every array
digest. Its contract binds the Commit 1 registration, the implementation that sealed it (the Step 2A registration and
its registered file digests) and the authenticated input archives.

``bind(run_id)`` is the gate of every later R1/R2 evaluation: it refuses a seal under another decision contract, a
receipt or output that does not authenticate, and (when given) another content digest or implementation. It returns
the implementation identity, so an OPAQUE evaluation can bind the same seal under its own registration."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from . import contract as K

RECORD = NODE = "comparator_curves"
FORMAT = "pr48.comparator_curves/1"
ORDERINGS = ("reliability", "margin")
STANDALONE = dict(glass="ebm_engineered", opaque="xgb_engineered")
FOLDS = 5


def require(ok, message: str) -> None:
    K.require(ok, f"comparator curves: {message}")


def _read(folder: Path, arc: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    """An archive whose file digest and every array digest equal the authenticated manifest."""
    from corrected_stage4 import step4a as S
    path = folder / arc["file"]
    require(path.is_file(), f"{path.name} is missing (Git-ignored PR 47 archive: run on the accepted Windows machine)")
    require(S._file_sha(path) == arc["sha256"], f"{path.name} does not match its authenticated SHA-256")
    return S._arrays_read(folder, arc["file"], arc["arrays"])


def standalone_curve_arrays(cell_arrays: Mapping[int, Mapping[str, np.ndarray]], rows: np.ndarray) -> Tuple:
    """A cell's full-coverage calls and confidences aligned to ``rows`` by row id (each row exactly once)."""
    ids = np.concatenate([np.asarray(cell_arrays[k]["rows"]) for k in range(FOLDS)])
    require(len(ids) == len(rows) and len(np.unique(ids)) == len(ids) and set(ids.tolist()) == set(rows.tolist()),
            "a standalone cell's fold archives do not hold exactly the common rows")
    pos = {int(r): i for i, r in enumerate(ids)}
    take = np.array([pos[int(r)] for r in rows])
    full = np.concatenate([np.asarray(cell_arrays[k]["full"]) for k in range(FOLDS)])[take].astype(np.int8)
    conf = np.concatenate([np.asarray(cell_arrays[k]["confidence"], float) for k in range(FOLDS)])[take]
    require(np.isin(full, (0, 1)).all() and np.isfinite(conf).all() and (conf >= 0).all(),
            "standalone calls must be 0/1 and confidences finite and non-negative")
    return full, conf


def curves_from_rows(y, fold, d, c) -> Tuple[np.ndarray, np.ndarray]:
    """Cuts and per-fold counts (sets x folds x [tp, fp, fn, tn]) of every whole-tie retained set {c >= cut}."""
    from feature_research.arbiter_landscape import tie_curve
    cuts, counts = tie_curve(np.asarray(y), np.asarray(d), np.asarray(c, float), strata=np.asarray(fold).astype(int))
    require(counts.shape[1] == FOLDS, "every fold must be present in the curve strata")
    return cuts, counts


def check_alignment(rows, y, fold, population: Mapping[str, np.ndarray], cells: Mapping[str, Mapping[int, Any]],
                    common: Mapping[str, Any]) -> list:
    """The fit-free alignment checks of the seal (each one must pass); ``common``: the registered common rows."""
    checks = []

    def need(name, ok, detail=None):
        checks.append(dict(check=name, passed=bool(ok), detail=detail))
    need("common rows: registered count, positives and fold sizes, unique",
         len(rows) == common["rows"] and int(np.sum(y)) == common["positives"]
         and [int((fold == k).sum()) for k in range(FOLDS)] == list(common["folds"])
         and len(np.unique(rows)) == len(rows), [int(len(rows)), int(np.sum(y))])
    prow = np.asarray(population["rows"])
    where = {int(r): i for i, r in enumerate(prow)}
    idx = np.array([where.get(int(r), -1) for r in rows])
    need("common rows are population rows", (idx >= 0).all())
    idx = np.where(idx >= 0, idx, 0)
    elig = np.asarray(population["eligible"]).astype(bool)
    need("common rows are exactly the eligible population rows", elig[idx].all() and int(elig.sum()) == len(rows))
    need("labels agree with the population archive", np.array_equal(np.asarray(population["y"])[idx], y))
    need("folds agree with the population archive", np.array_equal(np.asarray(population["fold"])[idx], fold))
    for cell, by_fold in cells.items():
        for k in range(FOLDS):
            r = np.asarray(by_fold[k]["rows"])
            want = set(prow[elig & (np.asarray(population["fold"]) == k)].tolist())
            need(f"{cell} fold {k}: rows are the eligible rows of block {k}", set(r.tolist()) == want
                 and len(np.unique(r)) == len(r), int(len(r)))
    return checks


def seal(reg: Mapping[str, Any], auth: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """The sealed comparator curves of both arms and their local arrays (nothing is written here)."""
    spec5b = reg["parents"]["records"]["step5b_evaluation"]
    folder5b = K.BANK / Path(spec5b["path"]).parent
    manifest = auth["parents"]["step5b_evaluation"]["archive"]
    handoff = auth["parents"]["step5b_handoff"]["archive"]
    require(handoff["sha256"] == manifest["sha256"] == reg["parents"]["row_archives"]["step5b_arrays"]["sha256"],
            "Step 5B archive digests differ between the handoff, the evaluation and the registration")
    a5 = _read(folder5b, dict(file=handoff["file"], sha256=manifest["sha256"], arrays=manifest["arrays"]))
    rows, y, fold = np.asarray(a5["rows"]), np.asarray(a5["y"]).astype(np.int8), np.asarray(a5["fold"]).astype(np.int8)
    folder5a = K.BANK / reg["parents"]["standalone_cells"]["folder"]
    population = _read(folder5a, auth["population"])
    cells = {cell: {k: _read(folder5a, auth["standalone"][f"f{k}_{cell}"]) for k in range(FOLDS)}
             for cell in reg["parents"]["standalone_cells"]["cells"]}
    require(set(cells) == set(STANDALONE.values()), "the designated standalone cells differ from the registration")
    checks = check_alignment(rows, y, fold, population, cells, reg["populations"]["common_rows"])
    arrays: Dict[str, np.ndarray] = dict(rows=rows, y=y, fold=fold)
    curves: Dict[str, Any] = {}
    for arm, cell in STANDALONE.items():
        native = np.asarray(a5[f"{arm}.native"]).astype(np.int8)
        checks.append(dict(check=f"{arm}: native calls 0/1", passed=bool(np.isin(native, (0, 1)).all()), detail=None))
        arrays[f"{arm}.native"] = native
        curves[arm] = {}
        for o in ORDERINGS:
            c = np.asarray(a5[f"{arm}.conf.{o}"], float)
            cuts, counts = curves_from_rows(y, fold, native, c)
            same = (np.array_equal(cuts, np.asarray(a5[f"{arm}.curve.{o}.cuts"], float))
                    and np.array_equal(counts.sum(axis=1), np.asarray(a5[f"{arm}.curve.{o}.counts"])))
            checks.append(dict(check=f"{arm}.{o}: rebuilt curve equals the archived Step 5B curve "
                                     "(cuts, pooled counts)", passed=bool(same), detail=int(len(cuts))))
            arrays[f"{arm}.conf.{o}"], arrays[f"{arm}.{o}.cuts"], arrays[f"{arm}.{o}.counts"] = c, cuts, counts
            curves[arm][o] = _summary(cuts, counts, "corrected_selective", y, fold)
        full, conf = standalone_curve_arrays(cells[cell], rows)
        cuts, counts = curves_from_rows(y, fold, full, conf)
        arrays[f"{arm}.standalone.full"], arrays[f"{arm}.standalone.confidence"] = full, conf
        arrays[f"{arm}.standalone.cuts"], arrays[f"{arm}.standalone.counts"] = cuts, counts
        curves[arm]["standalone"] = dict(_summary(cuts, counts, "standalone", y, fold), cell=cell)
    failing = [c["check"] for c in checks if not c["passed"]]
    require(not failing, f"seal checks failed: {failing}")
    per_fold = {str(k): dict(rows=int((fold == k).sum()), positives=int(y[fold == k].sum())) for k in range(FOLDS)}
    body = dict(stage_format=FORMAT, registration=K.SHA256,
                gate=reg["comparisons"]["curves_gate"], matching=reg["comparisons"]["matching"],
                inputs=dict(step5b=dict(file=handoff["file"], sha256=manifest["sha256"],
                                        record=spec5b["path"], record_content_sha256=spec5b["content_sha256"]),
                            step5a=dict(folder=reg["parents"]["standalone_cells"]["folder"],
                                        population=dict(file=auth["population"]["file"],
                                                        sha256=auth["population"]["sha256"]),
                                        cells={cell: {str(k): dict(file=auth["standalone"][f"f{k}_{cell}"]["file"],
                                                                   sha256=auth["standalone"][f"f{k}_{cell}"]["sha256"])
                                                      for k in range(FOLDS)} for cell in cells})),
                population=dict(rows=int(len(rows)), positives=int(y.sum()), per_fold=per_fold),
                curves=curves, checks=checks,
                orderings=dict(R1=[f"corrected_selective.{o}" for o in ORDERINGS], R2=["standalone"]),
                fits=0, labels="outer labels of PR 47 archives (already-evaluated reference rows); no PR 48 action")
    return body, arrays


def _summary(cuts, counts, family, y, fold) -> Dict[str, Any]:
    from selective5b import selective as sel
    pooled = counts.sum(axis=1)
    full = sel.from_counts(np.r_[pooled[-1], np.zeros(len(sel.COUNT_FIELDS) - 4, int)], len(y), int(y.sum()))
    return dict(family=family, sets=int(len(cuts)), pooled_full=[int(v) for v in pooled[-1]],
                full_coverage=dict(precision=full["precision"], npv=full["npv"],
                                   effective_recall=full["effective_recall"], selective_risk=full["selective_risk"]),
                per_fold_full={str(k): [int(v) for v in counts[-1, k]] for k in range(FOLDS)})


def risk_points(cuts, counts, rows: int) -> list:
    """(coverage, selective risk) of every non-empty retained set, pooled, for ``contract.match``."""
    pooled = np.asarray(counts).sum(axis=1)
    kept = pooled.sum(axis=1)
    return [(float(kept[i] / rows), float((pooled[i, 1] + 2 * pooled[i, 2]) / kept[i]))
            for i in range(len(cuts)) if kept[i] > 0]


def contract_of(body: Mapping[str, Any], implementation: Mapping[str, Any]) -> Dict[str, Any]:
    """The seal node's contract: what it is, under which registration, made by which implementation from which
    authenticated inputs."""
    return dict(kind=FORMAT, registration=K.SHA256, implementation=dict(implementation), inputs=body["inputs"])


def write(store, body, arrays, implementation: Mapping[str, Any]) -> Dict[str, Any]:
    """The seal as the ``comparator_curves`` node of ``store`` (a started run): arrays renamed into place, then the
    receipt (exclusive). An interruption before the receipt leaves an attempt that is never bound."""
    import json
    from feature_research.research_records import content_digest
    contract = json.loads(json.dumps(contract_of(body, implementation), default=str))
    digest = content_digest({"contract": contract})
    n = store.begin(NODE, contract, digest, worker=f"pid{os.getpid()}")
    store.complete(NODE, n, digest, objects={}, arrays=arrays, record=dict(body, implementation=contract[
        "implementation"]))
    return bind(store.run_id, root=store.root, implementation=implementation)


def bind(run_id: str, *, root: Path = None, content_sha256: str = None, arrays: bool = True,
         only: Tuple[str, ...] = None, implementation: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The sealed curves an R1/R2 evaluation may use. The node's contract must be a seal under the current decision
    contract (and, when given, by ``implementation``); its receipt, output file and every array must authenticate
    (``NodeStore.verify`` / ``load_arrays``, which raise ``StateError``); ``content_sha256``, when given, must be the
    receipt's. ``arrays`` False returns no array; ``only`` returns just the named ones."""
    import json
    from corrected_cascade.store import NodeStore
    store = NodeStore(Path(root or K.ROOT), run_id)
    stored = store.stored_contract(NODE)
    require(stored is not None, f"{run_id} holds no comparator-curve seal")
    c = stored["contract"]
    require(c.get("kind") == FORMAT and c.get("registration") == K.SHA256,
            "the record is not a seal under the current decision contract")
    if implementation is not None:
        require(c.get("implementation") == json.loads(json.dumps(dict(implementation), default=str)),
                "the seal was made by another implementation")
    status, rec = store.status(NODE, stored["digest"])
    require(status == "completed", f"{run_id}: the comparator-curve seal is {status}, not completed")
    if content_sha256 is not None:
        require(rec["content_sha256"] == content_sha256, "the sealed record differs from the bound digest")
    loaded = store.load_arrays(NODE, stored["digest"]) if arrays else None
    keep = None if loaded is None else {k: v for k, v in loaded.items() if only is None or k in only}
    return dict(run_id=run_id, content_sha256=rec["content_sha256"], contract_sha256=stored["digest"],
                implementation=c.get("implementation"), record=rec["record"], arrays=keep)
