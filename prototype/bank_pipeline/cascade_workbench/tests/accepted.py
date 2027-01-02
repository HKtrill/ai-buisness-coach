"""A small accepted run of either arm with genuine models, complete enough to execute its notebook on. Synthetic: no value is a result.

PR 47's own code makes it from dated rows like those of ``bench``, in the forms the accepted artifacts have: ``execution.run_graph`` for the 15 contexts,
their 25 scoring requests and the full population; Step 4A's ``lock_site`` and ``score_site`` for Stage 4 in five folds and at the end; Step 4B's bundles,
inference, traces and freeze; Step 5B's locks and evaluation functions. So the authenticated loader, the reproduction gate, the experiment engine and the
notebook meet what they meet on the research machine, with other values. Nothing of the workbench takes part in making it.

The rules of GLASS are searched for and chosen by the genuine code and CBC, on 6 of the 29 bins (``BINS``), so that a router takes seconds.

``made`` builds it once, in about ten minutes, or copies the one in ``$CASCADE_WORKBENCH_SMALL_RUNS``. ``install`` makes it the registered run for a test,
and ``enter`` does so for the rest of a process, which is how a notebook kernel gets it. Compare ``sealed`` (one fold, no trust layer) and ``scoring``
(trust layer, hand-written learners)."""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Mapping, Tuple

import joblib
import numpy as np
import pandas as pd

from corrected_cascade import execution as EX
from corrected_cascade import graph as G

from .. import manifest as M
from .. import procedures as P
from .. import steps as T
from . import bench, sealed, world

ARMS = ("opaque", "glass")
RUN3, RUN4, RUN5, FROZEN, REPLAY = sealed.RUN3, sealed.RUN4, sealed.RUN5, "c4_20270102_000000", "c4_20270103_000000"
#: The policy that PR 47 kept for each arm, by its name in Step 5B.
SELECTIVE = dict(opaque="F.grid.margin@0.80x0.70", glass="F.grid.margin@0.60x0.70")
KEYS = ("stage", "router", "producer")
STATE = "gate_state"                                                 # a folder in the store for the gate's own files
#: Contacts on each day. With the 60 of ``bench`` some forests of the smaller contexts miss the registered contract, and all 15 are needed here. The rule
#: search finds its rules on them.
ROWS_PER_DAY = dict(opaque=110, glass=60)
#: What the rule search may read: its rules overlap, and every outer block has rows on all three routes.
BINS = ("behav_cold", "behav_baseline", "behav_warm", "behav_hot", "campaign_fresh", "campaign_heavy")
#: The share of the subscribers of ``bench`` that stay subscribers. With all of them Pass 2 takes everything that Pass 1 leaves, and no row is uncertain.
SUBSCRIBERS = .6


def population(arm: str = "opaque") -> EX.Population:
    from shared.features.asof import contact_day_index
    from tests.support.asof_timeline import split
    X, y = split(bench._frame(ROWS_PER_DAY[arm], 5))
    y = (y.astype(int) * (np.random.default_rng(11).random(len(y)) < SUBSCRIBERS)).astype(y.dtype)
    return EX.make_population(X, y, contact_day_index(X.drop(columns=["contact_day"])))


def population_of_glass() -> EX.Population:
    return population("glass")


def glass() -> EX.Settings:
    """What counts as registered for the small GLASS run: the small values of ``sealed``, with the genuine rule search and solver on fewer bins."""
    out, provider = sealed._registered("glass", bench.narrow(BINS)), f"{__name__}:glass"
    return dataclasses.replace(out, provider=provider, describe={k: dict(v, provider=provider) if isinstance(v, dict) else provider for k, v in
                                                                 out.describe.items()})


def basis(arm: str) -> T.Basis:
    return dict(opaque=T.Basis("fixture", f"{__name__}:population", f"{sealed.__name__}:opaque"),
                glass=T.Basis("fixture", f"{__name__}:population_of_glass", f"{__name__}:glass"))[arm]


def made(root: Path, arm: str) -> NS:
    """``build``, or a copy of the run that another process built with the same code and packages."""
    from upstream_regeneration.records import file_sha256_lf
    root, kept = Path(root), os.environ.get(sealed.KEPT_ENV)
    if not kept:
        return build(root, arm)
    of = {f: file_sha256_lf(M.BANK / "cascade_workbench" / "tests" / f) for f in ("bench.py", "sealed.py", "accepted.py")}
    folder = Path(kept) / f"accepted_{arm}_{G.digest(dict(code=T.code(), environment=G.environment(), tests=of))[:16]}"
    if not (folder / "FINISHED").is_file():
        part = Path(kept) / f"{folder.name}_{os.getpid()}"
        build(part, arm)
        (part / "FINISHED").write_text("synthetic\n", encoding="utf-8")
        try:
            part.rename(folder)
        except OSError:                                              # another process was quicker, or a file in it is still open, which Windows minds
            if not (folder / "FINISHED").is_file():
                copy_ = part.with_name(part.name + "_copy")
                shutil.copytree(part, copy_)
                copy_.rename(folder)
    shutil.copytree(folder, root, dirs_exist_ok=True)
    return opened(root)


def opened(root: Path) -> NS:
    """A run that ``build`` made, from its own records."""
    from feature_research import research_records as records
    root, logs = Path(root), Path(root) / "research_logs" / "pr47"
    held = joblib.load(root / "world.joblib")
    if held["arm"] == "glass":                                       # the class of its routers has to be there before one is opened
        bench.narrow_class(BINS)
    return NS(root=root, basis=basis(held["arm"]), population=population(held["arm"]), logs=logs, csv=root / "raw.csv",
              records={name: records.read_run_record(run, name, root=logs) for name, run in sealed.RECORDS.items()}, **held)


# =========================================================================== making it
def build(root: Path, arm: str) -> NS:
    logs, graph, b = Path(root) / "research_logs" / "pr47", G.build("excluded_block"), basis(arm)
    logs.mkdir(parents=True)
    folds = graph.stage4["folds"]
    wanted = [r for k in M.FOLDS for r in (*folds[k]["fit"][arm], folds[k]["outer"][arm])]
    EX.plan_run(graph, root=logs, run_id=RUN3, source=b.source, settings=b.settings, limits=EX.Limits(workers=0))
    done = EX.run_graph(graph, root=logs, run_id=RUN3, names=[*wanted, *(f"full.{kind}" for kind in G.REQUEST_PRODUCERS[arm])])
    assert not done["failed"] and not done["blocked"], done
    pop = population(arm)
    w = NS(root=Path(root), arm=arm, logs=logs, population=pop, graph=graph, wanted=wanted)
    _seal(w)
    _stage4(w)
    _step4b(w)
    _step5b(w)
    (w.root / "raw.csv").write_bytes(b"header\r\n" + b"row\r\n" * (int(pop.X.index.max()) + 51))
    w.manifest = _manifest(w)
    source = NS(seal=w.seal, replay=w.replay, handoff=dict(content_sha256="handoff"), contract=dict(fixture=1), amendment=dict(fixture=2), recovery=dict(
        fixture=3), step4b=w.step4b, parents=dict(step4a_locks=w.locks, step5b_locks=w.five, step5b_evaluation=w.evaluation))
    joblib.dump(dict(arm=arm, source=source, manifest=w.manifest, step4a=w.step4a, per_fold=_per_fold(w)), w.root / "world.joblib")
    return opened(root)


def _store(w: NS):
    from corrected_cascade.store import NodeStore
    store = NodeStore(w.logs, RUN3)
    return store, store.plan()["contracts"]


def _trio(w: NS, context: str) -> Tuple[Any, ...]:
    store, contracts = _store(w)
    return tuple(store.load_object(n, key, contracts[n]) for n, key in zip((f"{context}.{kind}" for kind in G.REQUEST_PRODUCERS[w.arm]), KEYS))


def _cuts(trio) -> Dict[str, float]:
    return dict(stage1=float(trio[0].optimal_threshold), stage3=float(trio[2].cut))


def _seal(w: NS) -> None:
    """The stream record and its archive, after PR 47's own checks of every request."""
    from corrected_cascade import step3b, streams
    from .. import planning as PL
    (store, contracts), real, pop = _store(w), PL.seal(), w.population
    arrays: Dict[str, np.ndarray] = {}
    nodes, found, bundles = {}, {}, {}
    names = w.graph.subgraph([*w.wanted, *(f"full.{kind}" for kind in G.REQUEST_PRODUCERS[w.arm])]).order()
    for name in names:
        r = store.verify(name, contracts[name])
        kind = w.graph.nodes[name].kind if name in w.graph.nodes else "request"
        nodes[name] = dict(state="completed", provenance="original", receipt_sha256=r["content_sha256"], seconds=r["record"]["seconds"], kind=kind,
                           peak_memory_bytes=r["record"].get("peak_memory_bytes"))
        if name.endswith("_lock"):
            nodes[name]["lock"] = {q: r["record"].get(q) for q in ("lock", "choice", "status", "reason", "floor", "support")}
        if kind.startswith("glass_"):                                # what PR 47's seal says about the solver of a rule search
            nodes[name]["solver"] = streams.node_report(name, kind, r, None)["solver"]
        if kind == "pool":
            bundles[name.split(".")[0]] = dict(pool=r["record"]["identity"])
    for name in w.wanted:
        q, a, r = w.graph.requests[name], store.load_arrays(name, contracts[name]), store.verify(name, contracts[name])["record"]
        trio = _trio(w, q.context)
        base = float(trio[1].router.training_base_rate)
        checks, derived = streams.check_request(name, q, a, pop, first_day=r["first_eligible_day"], base_rate=base, stage1_cut=_cuts(trio)["stage1"],
                                                stage3_cut=_cuts(trio)["stage3"], receipt_record=r)
        assert not checks.failing, checks.failing
        arrays.update({f"request/{name}/{c}": v for c, v in {**a, **derived}.items()})
        found[name] = dict(usable=True, context=q.context, block=q.target, arm=w.arm, purpose=q.purpose, rows=len(a["rows"]), refused=len(a["refused_rows"]),
                           router_base_rate=base, cuts=_cuts(trio), producers={n: nodes[n]["receipt_sha256"] for n in (
                               f"{q.context}.{x}" for x in ("pool", *G.REQUEST_PRODUCERS[w.arm]))})
    trio, fold = _trio(w, "full"), np.asarray(pop.fold)
    eligible = trio[1].engineer.encode(pop.X).eligible
    w.fixture_rows = np.concatenate([pop.X.index[(fold == k) & eligible][:streams.REPLAY_ROWS_PER_BLOCK] for k in M.FOLDS]).astype(np.int64)
    arrays.update(
        {f"full/{w.arm}/{c}": np.asarray(v)
         for c, v in dict(streams._rescore(*trio, w.arm, pop.X.loc[w.fixture_rows]), rows=w.fixture_rows).items()})
    path = w.logs / RUN3 / streams.ARCHIVE
    np.savez_compressed(path, **arrays)
    w.seal = sealed._record(w.logs, RUN3, 3, streams.RECORD, EX.jsonable(dict(
        stream_format=streams.FORMAT, registration=step3b.registration_pin(), plan=dict(population=pop.identity), design=copy.deepcopy(real["design"]),
        nodes={**copy.deepcopy(real["nodes"]), **nodes}, streams={**copy.deepcopy(real["streams"]), **found}, bundles=bundles, sites={},
        full={w.arm: dict(usable=True, rows=len(w.fixture_rows), cuts=_cuts(trio))}, archive=dict(file=path.name, sha256=world.sha(path),
                                                                                             bytes=path.stat().st_size, arrays={
            c: dict(sha256=streams.array_digest(v), shape=list(v.shape), dtype=v.dtype.str) for c, v in arrays.items()}))))


def _tables(w: NS) -> Dict[int, Dict[str, pd.DataFrame]]:
    """The fitting rows and the outer rows of Stage 4 at every site, from the sealed streams. The last site is the full population's."""
    from corrected_cascade.streams import Streams
    from corrected_stage4 import step4a as S, step4b as SB
    found, four = Streams(w.logs, RUN3), w.graph.stage4
    joined = lambda names: S._table(found, pd.concat([found.request(r) for r in sorted(names, key=lambda r: w.graph.requests[r].target)]))
    out = {k: dict(fit=joined(four["folds"][k]["fit"][w.arm]), outer=joined([four["folds"][k]["outer"][w.arm]])) for k in M.FOLDS}
    last = joined(four["final"]["fit"][w.arm])
    return {**out, SB.FINAL: dict(fit=last, outer=last.iloc[:0])}


def _stage4(w: NS) -> None:
    """Step 4A's locks and outer scores, and the last fit on all five blocks."""
    from corrected_stage4 import recovery4b as R4, step4a as S, step4b as SB
    w.tables, w.y, w.models, parts, inner = _tables(w), {}, {}, {}, {}
    proposals, scored = S.proposals(), {}
    with EX.worker_environment():
        for k, t in w.tables.items():
            y = w.y[k] = w.population.y.loc[t["fit"].index].to_numpy(np.int8)
            tree = {w.arm: dict(classifier_selection=4 if w.arm == "glass" else 3 * len(proposals) + 1, classifier_subfits=3, fusion=14, reliability=11)}
            ledger = S.Ledger(tree, dict(classifier_selection=118, classifier_subfits=9, fusion=30, reliability=60), 3600., 0.)
            part, w.models[k], arrays = S.lock_site(w.arm, k, dict(tables={w.arm: {k: t}}, y=w.y, inner={k: S.inner_folds(y, k)}, proposals=proposals), ledger)
            assert part["status"] == "locked", part["status"]
            parts[k] = json.loads(json.dumps(S._jsonable(part)))
            inner.update(arrays)
            if k in M.FOLDS:
                scored[k] = _scored(w.arm, k, t["outer"], w.models[k], parts[k])
    w.final = parts.pop(SB.FINAL)
    sealed._record(w.logs, RUN4, 4, "plan", dict(what="the small world"))
    folder = w.logs / RUN4
    fold = {k: w.models[k] for k in M.FOLDS}
    w.locks = sealed._again(w.logs, RUN4, "step4a_locks", dict(
        sites={**P.pinned("step4a_locks")["sites"], w.arm: {str(k): v for k, v in parts.items()}}, archives=dict(
            inner=dict(file="step4a_inner.npz", arrays=S._arrays_write(folder, "step4a_inner.npz", inner)), models=dict(
                file=S.MODELS, sha256=S._models_write(folder, {w.arm: fold})))))
    w.inner = inner
    outer = {f"{w.arm}.{c}": np.concatenate([scored[k][c] for k in M.FOLDS]) for c in scored[0]}
    manifest = S._arrays_write(folder, S.OUTER_ARCHIVE, outer)
    record = sealed._again(w.logs, RUN4, "step4a_scores", dict(archive=dict(file=S.OUTER_ARCHIVE, arrays=manifest)))
    path = folder / S.OUTER_ARCHIVE
    w.step4a = dict(record=record["content_sha256"], arrays=record["archive"]["arrays"], artifact=dict(
        name="Step 4A outer scores", path=path.relative_to(w.root).as_posix(), sha256=world.sha(path), bytes=None, opened_by="fixture", pinned_by="fixture"))
    assert R4.b.FINAL == SB.FINAL


def _scored(arm: str, k: int, outer: pd.DataFrame, models: Mapping[str, Any], part: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    """What ``step4a.score_phase`` stores for one fold of one arm."""
    from corrected_stage4 import step4a as S
    found, _ = S.score_site(arm, k, outer, models)
    raw, matching = outer.stage3_raw.to_numpy(float), part["controls"]["B"]["matching"]
    out = {**{c: v for c, v in found.items() if c.startswith(("R.", "policy."))}, "B.score": raw}
    assert matching["status"] == "attained", matching
    out.update({"B.decision": np.asarray(S.V.apply_cut(raw, matching), np.int8), "B.confidence": np.abs(raw - matching["cut"])})
    n = len(outer)
    return dict(out, **{"R.cut": np.full(n, models["reference"]["cut"], float), "rows": outer.index.to_numpy(np.int64), "fold": np.full(n, k, np.int8),
                        "route": outer.route.to_numpy().astype("U9"), "p1": outer.stage1_proba.to_numpy(float)})


def _step4b(w: NS) -> None:
    """Step 4B: every outer fold from its raw rows with its trace, the frozen bundle, and the replay of its fixture rows."""
    from corrected_stage4 import recovery4b as R4, step4a as S, step4b as SB
    from corrected_stage4.inference import FORMAT, infer, trace
    from selective_cascade.completion import replay as E
    from shared.features.schemas import schema_record
    from upstream_regeneration.records import canonical
    pop, stored, sites = w.population, {}, {}
    for k in M.FOLDS:
        trio, block = _trio(w, f"outer_{k}"), pop.X.loc[np.asarray(pop.fold) == k]
        ok = trio[1].engineer.encode(block).eligible
        X, site = block.loc[ok], w.locks["sites"][w.arm][str(k)]
        b = E.bundle(trio, w.arm, k, w.models[k], site, w.seal["streams"][f"outer_{k}.{w.arm}.score_b{k}"]["cuts"], X)
        out = infer(b, X)
        info = trace(b, X, out, training=True)
        stored.update({f"{w.arm}.fold{k}.{c}": v for c, v in out.items()}, **{f"{w.arm}.fold{k}.refused": block.index[~ok].to_numpy(np.int64)})
        sites[f"{w.arm}.fold{k}"] = dict(trace=canonical(info))
    local = w.logs / FROZEN / SB.BINARY
    local.mkdir(parents=True)
    outer = dict(archive=dict(file="outer.npz", arrays=S._arrays_write(local, "outer.npz", stored), sha256=world.sha(local / "outer.npz")), sites=sites,
                 content_sha256="outer")
    trio, names = _trio(w, "full"), [f"full.{kind}" for kind in G.REQUEST_PRODUCERS[w.arm]]
    frozen = SB.freeze(local, dict(
        format=FORMAT, arm=w.arm, context="full", registration=SB.SHA256, policy="full_coverage", schema=list(pop.X), contracts=schema_record(), parents={
            n: w.seal["nodes"][n]["receipt_sha256"] for n in names}, upstream=trio, models=w.models[SB.FINAL], B=w.final["controls"]["B"]), "fixture-locks")
    from ..reproduce import one_job
    again, info, _ = R4.score(one_job(SB.reload_bundle(local, frozen)), pop.X.loc[w.fixture_rows], training=True)
    path = w.logs / REPLAY / "step4br_local" / "fixture.npz"
    path.parent.mkdir(parents=True)
    kept = S._arrays_write(path.parent, path.name, {f"{w.arm}.{c}": v for c, v in again.items()})
    from corrected_cascade.streams import array_digest
    w.replay = dict(content_sha256="replay", report={w.arm: dict(trace=canonical(info), rows_sha256=array_digest(again["rows"]))}, archive=dict(
        file=path.name, arrays=kept, sha256=world.sha(path)))
    w.step4b = dict(plan=dict(population=pop.identity, content_sha256="plan"), frozen=dict(artifacts={w.arm: frozen}, content_sha256="frozen"), locks=dict(
        sites={w.arm: w.final}, content_sha256="locks"), outer=outer)


def _step5b(w: NS) -> None:
    """Step 5B for one arm: every family of locks, the stored actions and counts, and the recorded measures. The three anchors that need the other arm or
    PR 45 are infeasible here."""
    from corrected_stage4 import step4a as S
    from selective5b import analysis as A, selective as sel
    channels = lambda t: dict(p1=t.stage1_proba.to_numpy(float), p3=t.stage3_proba.to_numpy(float), r3=t.stage3_raw.to_numpy(float), route=t.route.to_numpy(
    ).astype(str), s1flag=t.stage1_flag.to_numpy().astype(np.int8), s3flag=t.stage3_flag.to_numpy().astype(np.int8))
    with np.load(w.logs / RUN4 / S.OUTER_ARCHIVE) as z:
        four = {c.partition(".")[2]: z[c] for c in z.files}
    fold, rows = four["fold"], four["rows"]
    y = w.population.y.loc[rows].to_numpy(np.int8)
    outer = dict(score=four["R.score"], u=four["R.u"], cut=four["R.cut"], d=four["R.decision"].astype(np.int8), confidence=four["R.confidence"], eta=dict(
        primary=four["policy.primary.eta"], control=four["policy.control.eta"]), **channels(pd.concat([w.tables[k]["outer"] for k in M.FOLDS])))
    locks = {}
    for k in M.FOLDS:
        at = lambda name: w.inner[f"{w.arm}.{k}.{name}"]
        locks[str(k)] = _locks(dict(score=at("R.inner.score"), u=at("R.inner.u"), d=at("R.inner.decision").astype(np.int8), cut=w.models[k]["reference"][
            "cut"], eta=dict(primary=at("oof.primary.eta"))), w.y[k])
    locks = json.loads(json.dumps(S._jsonable(locks)))
    inp = dict(fold=fold, rows=rows, arms={w.arm: outer})
    entries, counts, acts = A.evaluate_arm(inp, dict(arms={w.arm: locks}), w.arm, y, outer["route"])
    descriptive, _ = A.exploratory(y, fold, outer)
    primary = {n.split("@")[1]: v for n, v in acts.items() if n.startswith("F.shared.reliability@")}
    arrays = {"rows": rows, "fold": fold, "y": y, f"{w.arm}.native": outer["d"], f"{w.arm}.score": outer["score"], f"{w.arm}.conf.reliability":
              sel.reliability_confidence(outer["eta"]["primary"]), f"{w.arm}.conf.margin": outer["confidence"], f"{w.arm}.route": outer["route"].astype("U9"),
              **{f"{w.arm}.actions.{n}": v for n, v in acts.items()}}
    for family in sorted({e["family"] for e in entries.values()}):
        names = [n for n, e in entries.items() if e["family"] == family and n in counts]
        if names:
            arrays[f"{w.arm}.counts.{family}"], arrays[f"{w.arm}.names.{family}"] = np.stack([counts[n] for n in names]), np.asarray(names, dtype="U64")
    columns = {"": (outer["score"], outer["d"]), ".stage1": (outer["p1"], outer["s1flag"]), ".stage3_raw": (outer["r3"], outer["s3flag"]),
               ".stage3_calibrated": (outer["p3"], None)}
    sealed._record(w.logs, RUN5, 5, "plan", dict(what="the small world"))
    folder, file = w.logs / RUN5, "step5b_arrays.npz"
    manifest = S._arrays_write(folder, file, arrays)
    real, plain = P.pinned("step5b_evaluation"), lambda v: json.loads(json.dumps(S._jsonable(v)))
    statistics = {f"corrected.{w.arm}{n}": A.column_statistics(y, fold, dict(score=s, d=d)) for n, (s, d) in columns.items()}
    w.evaluation = sealed._again(w.logs, RUN5, "step5b_evaluation", plain(dict(
        population=dict(rows=len(y), positives=int(y.sum()), negatives=int(len(y) - y.sum()), folds=[int((fold == k).sum()) for k in M.FOLDS]),
        arms={**real["arms"], w.arm: dict(policies=entries, exploratory=descriptive, stagewise=A.stagewise(y, fold, outer, primary))}, systems=statistics,
        ap_intervals={n: [s["ranking"]["pooled"]["ap"]] * 2 for n, s in statistics.items()}, archive=dict(file=file, arrays=manifest, sha256=world.sha(
            folder / file)))))
    w.five = sealed._again(w.logs, RUN5, "step5b_locks", dict(locks=dict(arms={**P.pinned("step5b_locks")["locks"]["arms"], w.arm: locks})))
    assert entries[SELECTIVE[w.arm]]["status"] == "locked"


def _locks(F: Mapping[str, Any], y: np.ndarray) -> Dict[str, Any]:
    """``selective5b.analysis.lock_arm_fold`` without what the other arm and PR 45 would add."""
    from math import ceil
    from selective5b import analysis as A, selective as sel
    c, d, s = A._confidences(F), F["d"], F["score"]
    recall = A.RR.recall_target(d, y, np.ones(len(y), bool))
    out: Dict[str, Any] = dict(native=dict(T=recall, precision=sel.precision_of(d, y), cut=F["cut"]))
    for o in sel.ORDERINGS:
        out[f"F.shared.{o}"], out[f"F.grid.{o}"] = sel.shared_lock(c[o], sel.GRID), sel.class_lock(c[o], d, sel.DECILES)
        out.update({f"F.split.{o}.{obj}": [sel.split_lock(y, d, c[o], g, v) for g in sel.GRID] for obj, v in sel.OBJECTIVES.items()})
    out.update({f"C.er.{sel.label(t)}": sel.recut_er(s, y, t) for t in sel.ER_TARGETS}, **{n: dict(status="infeasible") for n in A.ANCHORS})
    out.update({f"J.{obj}": [sel.joint_lock(s, y, g, v, ceil(recall * int(y.sum()) - 1e-9) if keep else 0) for g in sel.GRID] for obj, (v, keep) in
                sel.JOINT.items()})
    return out


def _manifest(w: NS) -> Dict[str, Any]:
    """The real manifest with this run's identities in OPAQUE's corrected entries."""
    from corrected_stage4 import step4a as S, step4b as SB
    from feature_research.stage4_nested import _array_digest
    store, contracts = _store(w)
    body = copy.deepcopy({k: v for k, v in M.build().items() if k != "content_sha256"})
    below, local = lambda p: Path(p).relative_to(w.root).as_posix(), w.logs / FROZEN / SB.BINARY
    places = {"bundle": local / f"{w.arm}.joblib", "stage4 fold models": w.logs / RUN4 / S.MODELS, "sealed streams": w.logs / RUN3 / w.seal["archive"]["file"],
              "stored outer scores": local / "outer.npz", "replay fixture": w.logs / REPLAY / "step4br_local" / "fixture.npz"}
    entry, kept = body["systems"][f"corrected_{w.arm}"], []
    for a in entry["artifacts"]:
        if a["name"] in places:
            path = places[a["name"]]
            kept.append(dict(a, path=below(path), sha256=world.sha(path), bytes=path.stat().st_size))
            continue
        node, _, key = a["name"].rpartition(".")
        receipt = store.verify(node, contracts[node])
        f = receipt["outputs"][key]
        kept.append(dict(a, path=below(store.node_dir(node) / "outputs" / f["file"]), sha256=f["sha256"], bytes=f["bytes"], receipt=below(
            store.receipt_path(node)), receipt_sha256=receipt["content_sha256"]))
    entry["artifacts"], entry["input"]["schema"] = kept, list(w.population.X)
    entry = body["systems"][f"pr47_selective_reference.{w.arm}"]
    path, asked = w.logs / RUN5 / w.evaluation["archive"]["file"], dict(zip(("positive", "negative"), SELECTIVE[w.arm].split("@")[1].split("x")))
    grid = {k: w.five["locks"]["arms"][w.arm][str(k)][SELECTIVE[w.arm].split("@")[0]] for k in M.FOLDS}
    entry["artifacts"] = [dict(entry["artifacts"][0], path=below(path), sha256=world.sha(path), bytes=path.stat().st_size)]
    entry["policy"].update(name=SELECTIVE[w.arm], cuts={str(k): {side: next(r for r in v[side] if r["requested"] == want)["threshold"] for side, want in
                                                          asked.items()} for k, v in grid.items()})
    with np.load(path) as z:
        rows, fold = z["rows"], z["fold"]
    body["populations"]["training"].update(identity=w.population.identity, source_rows=int(w.population.X.index.max()) + 51)
    body["populations"]["common_development"].update(rows=len(rows), positives=w.evaluation["population"]["positives"], folds=w.evaluation["population"][
        "folds"], digests=dict(function="", rows=_array_digest(rows), fold=_array_digest(fold)))
    return world.publish(w, body)


def _per_fold(w: NS) -> Dict[str, Dict[str, int]]:
    """The registered counts of the outer blocks (``development_comparisons_v1.json`` in the real run)."""
    fold, out = np.asarray(w.population.fold), {}
    for k in M.FOLDS:
        rows = w.tables[k]["outer"].index
        left = w.population.X.index[fold == k].difference(rows)
        out[str(k)] = dict(eligible=len(rows), eligible_positives=int(w.population.y.loc[rows].sum()), refused=len(left), refused_positives=int(
            w.population.y.loc[left].sum()))
    return out


# =========================================================================== making it the registered one
def install(w: NS, mp) -> NS:
    """Point the manifest, the sealed sources and records, the training rows and the engine at this run. ``mp`` is pytest's ``MonkeyPatch``. The
    notebook and the engine then need no word about it: a new ``Experiments`` stands on these rows, and its folders are marked as synthetic."""
    from corrected_stage4 import step4a as S
    from data import bank_database
    from selective_cascade.completion import replay as E
    from upstream_regeneration.records import file_sha256_lf
    from .. import experiments, reproduce
    import glass_pipeline.glass_router.pipeline.crossfit as crossfit
    mp.setattr(crossfit, "GlassRouterPipeline", crossfit.GlassRouterPipeline)      # a small rule search exchanges it, and this puts it back
    published = w.root / "comparison_manifest.json"
    published.write_text(M.text(w.manifest), encoding="utf-8", newline="\n")
    mp.setattr(M, "FILE", published)
    mp.setattr(M, "sources", lambda: copy.deepcopy(w.source))
    mp.setattr(M, "_derive", lambda sources: copy.deepcopy(w.manifest))
    seal = w.source.seal
    mp.setattr(S, "SEAL", dict(run_id=RUN3, content_sha256=seal["content_sha256"], npz_sha256=seal["archive"]["sha256"]))
    mp.setattr(EX, "training_population", lambda: w.population)
    mp.setattr(reproduce, "step4a", lambda t: copy.deepcopy(w.step4a))
    mp.setattr(reproduce, "_per_fold", lambda t: copy.deepcopy(w.per_fold))
    mp.setattr(bank_database, "DEFAULT_CSV_PATH", w.csv)
    mp.setattr(E, "CSV_LF", file_sha256_lf(w.csv))
    mp.setenv("CASCADE_WORKBENCH_STORE", str(w.root))
    mp.setenv("CASCADE_WORKBENCH_STATE", str(w.root / STATE))
    mp.setitem(experiments.Experiments.__init__.__kwdefaults__, "basis", w.basis)
    mp.setattr(experiments, "start_worker", bench.inline)
    held = sealed.in_place(w)
    held.__enter__()
    w.leave = lambda: held.__exit__(None, None, None)
    return w


def enter(root: os.PathLike) -> NS:
    """This run for the rest of the process, for a notebook kernel."""
    import pytest
    return install(opened(Path(root)), pytest.MonkeyPatch())


def gate(w: NS, say=lambda *a, **k: None) -> Mapping[str, Any]:
    """The reproduction gate of the installed run, kept in its store. This process has to state the registered settings (``scoring.here``)."""
    from .. import gate as GA
    from .. import reference as R
    return GA.reproduce(w.arm, stores=R.Stores(w.root), root=w.root / STATE, say=say)


def problems(result: Mapping[str, Any]) -> List[str]:
    return [f"{u}: {b['block']}: {b['status']}: {b['note']}" for u, v in result["units"].items() for b in v["blocks"] if b["decides"] and b[
        "status"] in ("failed", "missing")]
