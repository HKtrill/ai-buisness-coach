"""A small sealed run, so that reuse can be tested where the real artifacts are not.

``build`` lets PR 47's own code make it from the rows of ``bench``: ``execution.run_graph`` for the 5 contexts of fold 0, ``step4a.lock_site`` and
``score_site`` for its Stage 4, and Step 5B's lock functions for a few policies. The records have the real ones' form, with the real record as
the template for everything these rows do not cover. ``in_place`` puts them where the workbench looks for PR 47's records. Nothing of the
workbench takes part in building it, so a refit that agrees with it was compared with something independent."""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict
from unittest import mock

import numpy as np
import pandas as pd

from corrected_cascade import execution as EX
from corrected_cascade import graph as G
from corrected_cascade.store import NodeStore

from .. import manifest as M
from .. import planning as PL
from .. import procedures as P
from .. import steps as T
from . import bench

RUN3, RUN4, RUN5 = "c3_20270101_000000", "c4_20270101_000000", "c5_20270101_000000"
#: A folder in which several test processes share the small runs. Each is made once, in two to three minutes.
KEPT_ENV = "CASCADE_WORKBENCH_SMALL_RUNS"
RECORDS = dict(step3b_streams=RUN3, step4a_locks=RUN4, step5b_evaluation=RUN5, step5b_locks=RUN5)


def _registered(arm: str, base: EX.Settings) -> EX.Settings:
    """What counts as registered in this small world: the bounded settings with the small values already in them. Every kind of node names the same
    provider, as in PR 47's registered settings."""
    out, provider = P.settings(bench.small(arm), f"{__name__}:{arm}", base), f"{__name__}:{arm}"
    return dataclasses.replace(out, provider=provider, describe={k: dict(v, provider=provider) if isinstance(v, dict) else provider for k, v in
                                                                 out.describe.items()})


def opaque() -> EX.Settings:
    return _registered("opaque", bench.settings())


def glass() -> EX.Settings:
    return _registered("glass", bench.scripted())


def basis(arm: str) -> T.Basis:
    return T.Basis("fixture", bench.GENUINE.source, f"{__name__}:{arm}")


def made(root: Path, arm: str) -> SimpleNamespace:
    """``build``, or a copy of the run that another test process built with the same code and packages."""
    from upstream_regeneration.records import file_sha256_lf
    kept = os.environ.get(KEPT_ENV)
    if not kept:
        return build(root, arm)
    of = {f: file_sha256_lf(M.BANK / "cascade_workbench" / "tests" / f) for f in ("bench.py", "sealed.py")}
    key = G.digest(dict(arm=arm, code=T.code(), environment=G.environment(), tests=of))[:16]
    folder = Path(kept) / f"{arm}_{key}"
    if not (folder / "FINISHED").is_file():
        part = Path(kept) / f"{arm}_{key}_{os.getpid()}"
        build(part, arm)
        (part / "FINISHED").write_text(key + "\n", encoding="utf-8")
        try:
            part.rename(folder)
        except OSError:                                              # another process was quicker
            folder = part
    shutil.copytree(folder, root, dirs_exist_ok=True)
    return opened(root, arm)


def opened(root: Path, arm: str) -> SimpleNamespace:
    """A run that ``build`` made, from its own records. Their digests are checked, and those of the node receipts whenever one is read."""
    from feature_research import research_records as records
    logs = Path(root) / "research_logs" / "pr47"
    return SimpleNamespace(root=Path(root), arm=arm, basis=basis(arm), population=EX.load_callable(basis(arm).source)(), records={
        name: records.read_run_record(run, name, root=logs) for name, run in RECORDS.items()})


def build(root: Path, arm: str) -> SimpleNamespace:
    """The sealed run of one arm's fold 0 below ``root``, which then serves as an artifact store."""
    logs = Path(root) / "research_logs" / "pr47"
    logs.mkdir(parents=True)
    graph, k = G.build("excluded_block"), 0
    wanted = [*graph.stage4["folds"][k]["fit"][arm], graph.stage4["folds"][k]["outer"][arm]]
    b = basis(arm)
    EX.plan_run(graph, root=logs, run_id=RUN3, source=b.source, settings=b.settings, limits=EX.Limits(workers=0))
    done = EX.run_graph(graph, root=logs, run_id=RUN3, names=wanted)
    assert not done["failed"] and not done["blocked"], done
    pop = EX.load_callable(b.source)()
    seal = _seal(logs, graph, arm, wanted, pop)
    locks, evaluation, five = _stage4(logs, seal, arm, k, pop)
    return SimpleNamespace(root=Path(root), arm=arm, basis=b, population=pop, records={"step3b_streams": seal, "step4a_locks": locks,
                                                                                       "step5b_evaluation": evaluation, "step5b_locks": five})


def _record(folder: Path, run: str, commit: int, name: str, body: Dict[str, Any]) -> Dict[str, Any]:
    from feature_research import research_records as records
    if (folder / run).is_dir():
        store = NodeStore(folder, run)
        store.reopen()
        handle = store._run
    else:
        handle = records.start_run(commit=commit, seeds={}, root=folder, run_id=run, notebook="cascade_workbench.tests.sealed", code_files=())
    records.write_run_record(handle, name, body)
    return records.read_run_record(run, name, root=folder)


def _seal(logs: Path, graph, arm: str, wanted, pop) -> Dict[str, Any]:
    """The stream record of the small run, with PR 47's own checks of every request."""
    from corrected_cascade import step3b, streams
    store, real = NodeStore(logs, RUN3), PL.seal()
    plan = store.plan()
    out = {k: copy.deepcopy(real[k]) for k in ("nodes", "streams", "bundles", "full", "design")}
    arrays: Dict[str, np.ndarray] = {}
    for name in graph.subgraph(wanted).order():
        r = store.verify(name, plan["contracts"][name])
        node = dict(state="completed", provenance="original", receipt_sha256=r["content_sha256"], seconds=r["record"]["seconds"],
                    kind=graph.nodes[name].kind if name in graph.nodes else "request")
        if name.endswith("_lock"):
            node["lock"] = {q: r["record"].get(q) for q in ("lock", "choice", "status", "reason", "floor", "support")}
        out["nodes"][name] = node
        if name in graph.requests:
            request, a = graph.requests[name], store.load_arrays(name, plan["contracts"][name])
            stage, router, producer = (store.load_object(f"{request.context}.{q}", next(iter(G.KINDS[q]["outputs"])), plan["contracts"][
                f"{request.context}.{q}"]) for q in G.REQUEST_PRODUCERS[arm])
            cuts = dict(stage1=float(stage.optimal_threshold), stage3=float(producer.cut))
            checks, derived = streams.check_request(name, request, a, pop, first_day=r["record"]["first_eligible_day"], base_rate=float(
                router.router.training_base_rate), stage1_cut=cuts["stage1"], stage3_cut=cuts["stage3"], receipt_record=r["record"])
            assert not checks.failing, checks.failing
            arrays.update({f"request/{name}/{c}": v for c, v in {**a, **derived}.items()})
            out["streams"][name] = dict(usable=True, block=request.target, context=request.context, cuts=cuts, rows=len(a["rows"]), refused=len(
                a["refused_rows"]))
    path = logs / RUN3 / "step3b_streams.npz"
    np.savez_compressed(path, **arrays)
    out.update(archive=dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size, arrays={
        c: dict(sha256=streams.array_digest(v)) for c, v in arrays.items()}), stream_format=streams.FORMAT, registration=step3b.registration_pin(),
        plan=dict(population=pop.identity), sites={})
    return _record(logs, RUN3, 3, "step3b_streams", out)


def _stage4(logs: Path, seal, arm: str, k: int, pop):
    """Step 4A's lock and scores of the fold, and Step 5B's cuts and stored calls."""
    from corrected_cascade.streams import Streams, fitting_labels
    from corrected_stage4 import step4a as S
    from selective5b import selective as F
    graph, found = G.build("excluded_block"), Streams(logs, RUN3)
    raw = pd.concat([found.request(r) for r in sorted(graph.stage4["folds"][k]["fit"][arm], key=lambda r: graph.requests[r].target)])
    outer = found.request(graph.stage4["folds"][k]["outer"][arm])
    y = fitting_labels(raw, pop, fitting_blocks=[b for b in range(G.BLOCKS) if b != k]).to_numpy(np.int8)
    tables = {arm: {k: dict(fit=S._table(found, raw), outer=S._table(found, outer))}}
    proposals = S.proposals()
    tree = {arm: dict(classifier_selection=4 if arm == "glass" else 3 * len(proposals) + 1, classifier_subfits=3, fusion=14, reliability=11)}
    ledger = S.Ledger(tree, dict(classifier_selection=118, classifier_subfits=9, fusion=30, reliability=60), 3600., 0.)
    with EX.worker_environment():
        part, models, arrays = S.lock_site(arm, k, dict(tables=tables, y={k: y}, inner={k: S.inner_folds(y, k)}, proposals=proposals), ledger)
        assert part["status"] == "locked", part["status"]
        scored, _ = S.score_site(arm, k, tables[arm][k]["outer"], models)
    four = _record(logs, RUN4, 4, "plan", dict(what="the small world"))
    inner = "step4a_inner.npz"
    locks = dict(sites={**P.pinned("step4a_locks")["sites"], arm: {str(k): S._jsonable(part)}}, archives=dict(
        inner=dict(file=inner, arrays=S._arrays_write(logs / RUN4, inner, arrays)), models=dict(file=S.MODELS, sha256=S._models_write(
            logs / RUN4, {arm: {k: models}}))), plan=four["content_sha256"])
    locks = _again(logs, RUN4, "step4a_locks", locks)
    cut, u, d = part["native"]["cut"], arrays[f"{arm}.{k}.R.inner.u"], arrays[f"{arm}.{k}.R.inner.decision"]
    margin, rows = F.margin_confidence(scored["R.u"], cut), tables[arm][k]["outer"]
    stored = {"rows": rows.index.to_numpy(np.int64), "fold": np.full(len(rows), k, np.int8), "y": pop.y.loc[rows.index].to_numpy(np.int8),
              f"{arm}.native": scored["R.decision"].astype(np.int8), f"{arm}.score": scored["R.score"], f"{arm}.route": rows.route.to_numpy().astype(
                  "<U9"), f"{arm}.conf.margin": margin, f"{arm}.conf.reliability": F.reliability_confidence(scored["policy.primary.eta"])}
    grid = F.class_lock(F.margin_confidence(u, cut), d, F.DECILES)
    at = lambda side, want: next(r for r in grid[side] if r["requested"] == want)["threshold"]
    kept = F.apply_class(stored[f"{arm}.native"], margin, at("positive", "0.80"), at("negative", "0.80"))
    def point(a):
        found = S._jsonable(F.point(stored["y"], a, stored[f"{arm}.native"]))
        return dict(pooled=found, status="locked" if found["abstained"] else "native", diagnostic=False, achieved_coverage=found["coverage"], folds={
            m: [found[m], *[None] * 4] for m in ("coverage", "precision", "npv", "effective_recall", "selective_accuracy", "selective_risk")})
    _record(logs, RUN5, 5, "plan", dict(what="the small world"))
    archive = "step5b_arrays.npz"
    manifest = S._arrays_write(logs / RUN5, archive, stored)
    evaluation = _again(logs, RUN5, "step5b_evaluation", dict(arms={**P.pinned("step5b_evaluation")["arms"], arm: dict(policies={
        "native": point(stored[f"{arm}.native"]), "F.grid.margin@0.80x0.80": point(kept)})}, archive=dict(file=archive, arrays=manifest, sha256=S._file_sha(
            logs / RUN5 / archive))))
    five = _again(logs, RUN5, "step5b_locks", dict(locks=dict(arms={**P.pinned("step5b_locks")["locks"]["arms"], arm: {str(k): S._jsonable({
        "F.grid.margin": grid})}})))
    return locks, evaluation, five


def _again(logs: Path, run: str, name: str, body) -> Dict[str, Any]:
    """One more record of a run that exists."""
    return _record(logs, run, int(run[1]), name, body)


def stored(world: SimpleNamespace) -> Dict[str, np.ndarray]:
    """The calls that Step 5B's archive of the small run holds."""
    with np.load(world.root / M.PR47 / RUN5 / "step5b_arrays.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@contextmanager
def in_place(world: SimpleNamespace):
    """The workbench reads the small run's records where it reads PR 47's."""
    real = P.pinned
    pinned = lambda name: copy.deepcopy(world.records[name]) if name in world.records else real(name)
    contracts = NodeStore(world.root / M.PR47, RUN3).plan()["contracts"]
    with mock.patch.object(P, "pinned", pinned), mock.patch.object(PL, "_contracts", lambda run: (contracts, ())), mock.patch.object(
            PL, "stage4_seconds", lambda arm: {k: 1. for k in range(G.BLOCKS)}):
        yield world
