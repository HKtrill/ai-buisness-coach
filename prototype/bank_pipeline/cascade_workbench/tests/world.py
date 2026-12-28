"""A small artifact store in the formats PR 45 to PR 48 wrote, for the loader tests. Synthetic: no value is a result.

The training rows are the PR 47 fixtures' dated population. The as-of feature states, node receipts, stream seal, archives and
bundles are made and read by the real code of those pull requests. Only the estimators are stand-ins: plain objects that carry a
cut and the real feature state. So no estimator is fitted here, and no loader test can score anything.

``install`` points the manifest, the sealed sources and the pins at this store. A test that then changes a file, a receipt or a
record leaves those expected identities as they are, which is the situation of the accepted store."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import joblib
import numpy as np

from cascade_workbench import manifest as M

SEAL_RUN, STAGE4_RUN, FROZEN_RUN, STEP5B_RUN = "c3_20990101_000001", "c4_20990101_000002", "c4_20990101_000003", "c5_20990101_000004"
PR48_RUN, PR45_RUN, REPLAY_RUN = "c3_20990102_000005", "c6_20990102_000006", "c4_20990101_000008"
STANDALONE_RUN = "c5_20990101_000009"
CUTS = dict(stage1=.21, stage3=.43)
NATIVE = dict(glass=.5, opaque=.375)


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def producers(pool, arm: str):
    """The three producers of a context: real feature states of ``pool`` behind stand-in estimators."""
    from corrected_cascade import registration, stage1
    rule = stage1.stopping_split(registration.procedures()["stage1"]["mlp"]) if arm == "opaque" else None
    state = pool.stage1_engineer(stopping=rule)().fit(pool.X_fit, pool.y_fit)
    stage = NS(feature_state_=state, optimal_threshold=CUTS["stage1"], model=NS(gradient_rows_=state.gradient_rows_,
                                                                                 stopping_rows_=state.stopping_rows_))
    router = NS(arm=dict(glass="glass", opaque="rf")[arm], engineer=pool.router_engineer().fit(pool.X_fit, pool.y_fit))
    pipeline = pool.stage3_pipeline()().fit(pool.X_fit, pool.y_fit).serving_builder
    return stage, router, NS(arm=dict(glass="EBM", opaque="XGB")[arm], cut=CUTS["stage3"], serving=NS(pipeline=pipeline))


def scored48(design: str, locks, fold, rng) -> dict:
    """What PR 48 stored about the outer rows of a design: its actions and traces. The scores are made up. PR 48's own functions decide them under
    the given locks, in the form of ``a0.outer_actions`` and ``opaque_run.outer_actions``."""
    import pandas as pd
    from selective_cascade import a0, glass_a0 as A, opaque as O
    from selective_cascade.model_evidence.dependencies import POLICIES
    parts = []
    for k in np.unique(fold):
        n, lock = int((fold == k).sum()), locks[str(k)]
        if POLICIES[design].arm == "glass":
            bins = pd.DataFrame(rng.integers(0, 2, (n, len(A.RF_FEATURES_BINARY))), columns=list(A.RF_FEATURES_BINARY))
            given = (rng.uniform(0, .6, n), rng.uniform(0, .15, n), rng.random(n) < .4, rng.random(n) < .4, bins)
            made = {c: A.decide(lock, c, *given) for c in A.CANDIDATES}
            trace, actions = made[lock["candidate"] or A.CANDIDATES[2]], {c: t["action"] for c, t in made.items()}
            trace = {f: trace[f] for f in a0.TRACE_FIELDS}
        elif design == "OPAQUE-B0":
            given, cuts = dict(hp=rng.uniform(.2, .8, n), hn=rng.uniform(.2, .8, n)), lock["lock"]["traced"]
            made = O.decide_b0(given["hp"], given["hn"], cuts["cut_positive"], cuts["cut_negative"])
            trace, actions = dict(given, **made), O.component_actions(made["state"])
        else:
            cuts, one = lock["thresholds"], rng.uniform(.2, .6, n)
            given = dict(p1=one, p2=np.where(one < cuts["t1"], np.nan, rng.uniform(.3, .9, n)))
            made = O.decide_a0(given["p1"], given["p2"], cuts["t1"], cuts["t2"])
            trace, actions = dict(given, **made), O.a0_components(made["path"])
        locked = {"action.locked": trace["action"]} if all(v["status"] == "locked" for v in locks.values()) else {}
        parts.append({**{f"action.{c}": v for c, v in actions.items()}, **{f"trace.{f}": np.asarray(v) for f, v in trace.items()}, **locked})
    out = {name: np.zeros(len(fold), v.dtype) for name, v in parts[0].items()}
    for k, part in zip(np.unique(fold), parts):
        for name, v in part.items():
            out[name][fold == k] = v
    return out


def build(root: Path) -> NS:
    """The store below ``root`` (laid out like ``bank_pipeline``) with the sources and manifest entries that register it."""
    from corrected_cascade import execution as EX, graph as G, step3b, streams
    from corrected_cascade.store import NodeStore
    from corrected_stage4 import step4a as S, step4b as SB
    from corrected_stage4.inference import FORMAT
    from feature_research import arbiter_freeze as F, research_records as records
    from feature_research.stage4_nested import _array_digest
    from shared.features.fitting import FittingPool
    from shared.features.schemas import schema_record
    from tests.support import corrected_world as CW
    pop = EX.make_population(*CW.population())
    logs = root / "research_logs" / "pr47"
    pools, objects, contracts = {}, {}, {}
    for context in ("outer_0", "outer_1", "full"):
        m = G.contexts("excluded_block")[context].mask(pop.fold)
        pools[context] = FittingPool(pop.X.loc[m], pop.y.loc[m], timeline=pop.timeline)
        for arm in M.ARMS:
            for kind, key, obj in zip(G.REQUEST_PRODUCERS[arm], ("stage", "router", "producer"), producers(pools[context], arm)):
                objects[f"{context}.{kind}"] = (key, obj)
    for node in objects:
        contract = dict(node=node, fixture=True)
        contracts[node] = (contract, records.content_digest({"contract": contract}))
    store = NodeStore(logs, SEAL_RUN)
    store.start(seeds={}, plan=dict(contracts={n: d for n, (_, d) in contracts.items()}))
    nodes, checkpoints = {}, {}
    for node, (key, obj) in objects.items():
        contract, digest = contracts[node]
        store.complete(node, store.begin(node, contract, digest, worker="fixture"), digest, objects={key: obj}, arrays={}, record={})
        receipt = store.verify(node, digest)
        nodes[node] = dict(receipt_sha256=receipt["content_sha256"], state="completed")
        checkpoints[node] = dict(directory=store.node_dir(node).relative_to(logs).as_posix(), outputs=receipt["outputs"],
                                 receipt_sha256=receipt["content_sha256"])
    # the sealed requests of the outer folds 0 and 1
    arrays, requests, raw = {}, {}, {}
    rng = np.random.default_rng(0)
    for k in (0, 1):
        block = pop.X.loc[pop.fold == k]
        ok = objects[f"outer_{k}.glass_router"][1].engineer.encode(block).eligible
        raw[k] = NS(X=block.loc[ok], refused=block.index[~ok].to_numpy(np.int64))
        for arm in M.ARMS:
            name, n = f"outer_{k}.{arm}.score_b{k}", int(ok.sum())
            columns = dict(rows=raw[k].X.index.to_numpy(np.int64), refused_rows=raw[k].refused, stage2_decision=np.full(n, "uncertain", "<U9"),
                           stage2_pred=np.full(n, -1, np.int64), stage1_flag=np.zeros(n, bool), stage3_flag=np.zeros(n, bool),
                           **{c: rng.random(n) for c in ("stage1_proba", "stage2_confidence", "stage3_raw", "stage3_calibrated",
                                                         "stage3_margin", "router_base_rate", "router_score")})
            arrays.update({f"request/{name}/{c}": v for c, v in columns.items()})
            requests[name] = dict(usable=True, context=f"outer_{k}", block=k, arm=arm, cuts=CUTS)
    archive = logs / SEAL_RUN / streams.ARCHIVE
    np.savez_compressed(archive, **arrays)
    records.write_run_record(store._run, streams.RECORD, dict(
        stream_format=streams.FORMAT, registration=step3b.registration_pin(), plan=dict(population=pop.identity), nodes=nodes,
        streams=requests, full={a: dict(cuts=CUTS) for a in M.ARMS},
        bundles={c: dict(pool=dict(reference_sha256=p.reference.digest())) for c, p in pools.items()},
        archive=dict(file=archive.name, sha256=sha(archive), arrays={k: dict(sha256=streams.array_digest(v)) for k, v in arrays.items()})))
    seal = records.read_run_record(SEAL_RUN, streams.RECORD, root=logs)
    # Stage 4: the fold models, the stored outer scores, the frozen bundles
    models = {a: {k: dict(reference=dict(cut=NATIVE[a], model=f"{a}{k}")) for k in M.FOLDS} for a in M.ARMS}
    (logs / STAGE4_RUN).mkdir()
    joblib.dump(models, logs / STAGE4_RUN / S.MODELS)
    site = lambda arm, k: dict(site=f"{arm}.fold{k}", native=dict(cut=NATIVE[arm]), controls=dict(B=dict(matching=dict(status="none"))))
    local = logs / FROZEN_RUN / SB.BINARY
    local.mkdir(parents=True)
    stored = {}
    for k in (0, 1):
        for arm in M.ARMS:
            stored.update({f"{arm}.fold{k}.rows": raw[k].X.index.to_numpy(np.int64), f"{arm}.fold{k}.refused": raw[k].refused,
                           f"{arm}.fold{k}.R.score": rng.random(len(raw[k].X))})
    manifest = S._arrays_write(local, "outer.npz", stored)
    frozen = {}
    for arm in M.ARMS:
        names = [f"full.{kind}" for kind in G.REQUEST_PRODUCERS[arm]]
        frozen[arm] = SB.freeze(local, dict(
            format=FORMAT, arm=arm, context="full", registration=SB.SHA256, policy="full_coverage", schema=list(pop.X),
            parents={n: nodes[n]["receipt_sha256"] for n in names}, contracts=schema_record(), upstream=tuple(objects[n][1] for n in names),
            models=models[arm][0], B={}), "fixture-locks")
    references = lambda arm, k: dict(references=[dict(identity=dict(reference=dict(sha256=b.reference_.digest()))) for b in (
        objects[f"outer_{k}.{G.REQUEST_PRODUCERS[arm][0]}"][1].feature_state_.serving_builder,
        objects[f"outer_{k}.{G.REQUEST_PRODUCERS[arm][1]}"][1].engineer, objects[f"outer_{k}.{G.REQUEST_PRODUCERS[arm][2]}"][1].serving.pipeline)])
    step4b = dict(plan=dict(population=pop.identity), frozen=dict(artifacts=frozen), locks=dict(sites={a: site(a, 5) for a in M.ARMS}), outer=dict(
        archive=dict(file="outer.npz", sha256=sha(local / "outer.npz"), arrays=manifest),
        sites={f"{a}.fold{k}": dict(trace=references(a, k)) for a in M.ARMS for k in (0, 1)}))
    # the rows PR 47 replayed through the frozen bundles
    replayed = {f"{a}.rows": pop.X.index.to_numpy(np.int64)[5:21][::-1].copy() for a in M.ARMS}
    replayed.update({f"{a}.R.score": rng.random(16) for a in M.ARMS})
    (logs / REPLAY_RUN / "step4br_local").mkdir(parents=True)
    fixture = logs / REPLAY_RUN / "step4br_local" / "fixture.npz"
    replay = dict(content_sha256="replay", report={a: dict(rows_sha256=streams.array_digest(replayed[f"{a}.rows"])) for a in M.ARMS}, archive=dict(
        file=fixture.name, arrays=S._arrays_write(fixture.parent, fixture.name, replayed), sha256=sha(fixture)))
    # the stored policies on the common development rows (here: folds 0 and 1)
    rows = np.concatenate([raw[k].X.index.to_numpy(np.int64) for k in (0, 1)])
    fold = np.concatenate([np.full(len(raw[k].X), k, np.int8) for k in (0, 1)])
    folder = logs / STEP5B_RUN
    folder.mkdir()
    policies = dict(rows=rows, fold=fold, y=np.zeros(len(rows), np.int8))
    for a in M.ARMS:
        policies.update({f"{a}.native": rng.integers(0, 2, len(rows)).astype(np.int8), f"{a}.conf.margin": rng.random(len(rows))})
    step5b = dict(file="step5b_arrays.npz", arrays=S._arrays_write(folder, "step5b_arrays.npz", policies), sha256=sha(folder / "step5b_arrays.npz"))
    # one fold of a standalone comparator
    run = records.start_run(commit=5, seeds={}, root=logs, run_id=STANDALONE_RUN, notebook="fixture", code_files=())
    records.write_run_record(run, "step5a_f0_ebm_engineered_lock", dict(frozen=dict(cut=.53)))
    lock = records.read_run_record(STANDALONE_RUN, "step5a_f0_ebm_engineered_lock", root=logs)["content_sha256"]
    scored = dict(rows=raw[0].X.index.to_numpy(np.int64), raw=rng.random(len(raw[0].X)))
    cell = dict(file="step5a_f0_ebm_engineered.npz", arrays=S._arrays_write(logs / STANDALONE_RUN, "step5a_f0_ebm_engineered.npz", scored))
    standalone = logs / STANDALONE_RUN / cell["file"]
    records.write_run_record(run, "step5a_f0_ebm_engineered", dict(lock=lock, archive=dict(cell, sha256=sha(standalone))))
    unit = records.read_run_record(STANDALONE_RUN, "step5a_f0_ebm_engineered", root=logs)["content_sha256"]
    selective = NodeStore(root / "research_logs" / "pr48", PR48_RUN)
    contract = dict(node="b0_outer", fixture=True)
    digest = records.content_digest({"contract": contract})
    selective.start(seeds={}, plan={})
    b0_locks = {str(k): dict(fold=k, status="locked", lock=dict(traced=dict(cut_positive=.6 + k / 50, cut_negative=.5 + k / 50))) for k in M.FOLDS}
    selective.complete("b0_outer", selective.begin("b0_outer", contract, digest, worker="fixture"), digest, objects={}, arrays=dict(
        rows=rows, fold=fold, **scored48("OPAQUE-B0", b0_locks, fold, rng)), record={})
    receipt = selective.verify("b0_outer", digest)
    # PR 45 and PR 46: the fourth stage alone
    from shared.stage4.full_coverage import INPUTS
    locks45, frozen45 = {a: dict(native=dict(kind="native", cut=.5)) for a in M.HISTORICAL.values()}, {}
    for arm, old in M.HISTORICAL.items():
        path = root / "models" / "pr45" / PR45_RUN / f"{old}_stage4_baseline.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(dict(schema=F.SCHEMA, arm=old, run=PR45_RUN, inputs=list(INPUTS), locks=locks45[old], adopted_policy="native", training=dict(
            rows=32950, positives=3712, upstream_table_sha256=f"table-{old}")), path)
        frozen45[arm] = path
    ebm = root / "models" / "ebm" / "ebm_stage3_fixture.joblib"
    ebm.parent.mkdir(parents=True)
    ebm.write_bytes(b"a pickle that holds held-out labels: opening it is a failure")
    policy46, p46 = {}, root / "research_logs" / "pr46" / "c5_20990102_000007"
    p46.mkdir(parents=True)
    for arm, architecture, model, columns in (("glass", "glass.B", ebm, [*INPUTS, "stage3_raw"]),
                                              ("opaque", "blackbox.meta", frozen45["opaque"], list(INPUTS))):
        path = p46 / f"{M.HISTORICAL[arm]}_full_coverage.json"
        path.write_text(json.dumps(dict(schema="pr46_full_coverage/1", architecture=architecture, inputs=columns, cut=.4, review=None, model=dict(
            path=model.relative_to(root).as_posix(), sha256=sha(model), bytes=model.stat().st_size))), encoding="utf-8", newline="\n")
        policy46[arm] = (path, model)
    source = NS(
        seal=seal, step4b=step4b, replay=replay, parents=dict(
            step4a_locks=dict(archives=dict(models=dict(file=S.MODELS, sha256=sha(logs / STAGE4_RUN / S.MODELS))),
                              sites={a: {str(k): site(a, k) for k in M.FOLDS} for a in M.ARMS}), step5b_evaluation=dict(archive=step5b),
            step5a_handoff=dict(body=dict(units=dict(f0_ebm_engineered=unit)))),
        policies48={"OPAQUE-B0": dict(locks=dict(folds=b0_locks, status="locked", content_sha256="b0-locks"),
                                      outer=dict(contract_sha256=digest, content_sha256=receipt["content_sha256"])),
                    "G-2": dict(outer=None, locks=dict(status="infeasible", content_sha256="g2-locks", folds={
                        str(k): dict(fold=k, candidate="filter", points=[dict(cuts=dict(positive=.31, negative=.22))]) for k in M.FOLDS}))},
        freeze45=dict(run=dict(run_id=PR45_RUN)), fit45=dict(arms={a: dict(locks=v) for a, v in locks45.items()}, content_sha256="fit45"),
        pr45=dict(upstream=dict(population=dict(train_rows=32950, train_positives=3712), tables_sha256={
            a: f"table-{a}" for a in M.HISTORICAL.values()})))
    w = NS(root=root, pop=pop, pools=pools, objects=objects, raw=raw, rows=rows, fold=fold, logs=logs, local=local, store=store,
           archive=archive, fixture=fixture, standalone=standalone,
           selective=selective, source=source, frozen45=frozen45, policy46=policy46, checkpoints=checkpoints, folder5b=folder, arrays=arrays,
           digests={k: _array_digest(v) for k, v in dict(rows=rows, fold=fold).items()})
    w.manifest = _manifest(w)
    return w


def _manifest(w: NS) -> dict:
    """The real manifest with the identities of this store in place of the accepted ones."""
    from corrected_cascade import graph as G
    body = copy.deepcopy({k: v for k, v in M.build().items() if k != "content_sha256"})
    systems, below = body["systems"], lambda p: Path(p).relative_to(w.root).as_posix()

    def put(entry, name, path, **more):
        a = next(x for x in entry["artifacts"] if x["name"] == name)
        a.update(path=below(path), sha256=sha(path), bytes=Path(path).stat().st_size, **more)
    for arm in M.ARMS:
        e = systems[f"corrected_{arm}"]
        put(e, "bundle", w.local / f"{arm}.joblib")
        put(e, "stage4 fold models", w.logs / STAGE4_RUN / "step4a_models.joblib")
        put(e, "sealed streams", w.archive)
        put(e, "stored outer scores", w.local / "outer.npz")
        put(e, "replay fixture", w.fixture)
        keep = []
        for a in e["artifacts"]:
            context = a.get("context")
            if context is None:
                keep.append(a)
            elif context in w.pools and not a["name"].endswith(".streams"):
                node = a["name"].rpartition(".")[0]
                f = next(iter(w.checkpoints[node]["outputs"].values()))
                path = w.logs / w.checkpoints[node]["directory"] / "outputs" / f["file"]
                keep.append(dict(a, path=below(path), sha256=f["sha256"], bytes=f["bytes"],
                                 receipt=below(w.store.receipt_path(node)), receipt_sha256=w.checkpoints[node]["receipt_sha256"]))
        e["artifacts"] = keep
        assert {n for c in ("outer_0", "full") for n in (f"{c}.{kind}" for kind in G.REQUEST_PRODUCERS[arm])} <= {
            a["name"].rpartition(".")[0] for a in keep}
        put(systems[f"pr47_selective_reference.{arm}"], "stored policies", w.folder5b / "step5b_arrays.npz")
        put(systems[f"pr45_baseline.{arm}"], "stage4", w.frozen45[arm])
        e, (path, model) = systems[dict(glass="pr46_glass_b", opaque="pr46_opaque_meta")[arm]], w.policy46[arm]
        put(e, "model", model)
        e["records"][0].update(path=below(path), file_sha256=sha(path))
        e["policy"]["cuts"] = dict(cut=.4)
    put(systems["normalized_formula"], "stage4", w.frozen45["glass"])
    put(systems["standalone.ebm_engineered"], "fold 0 scores", w.standalone)
    b0 = systems["pr48.OPAQUE-B0"]
    outputs = w.selective.node_dir("b0_outer") / "outputs"
    b0["artifacts"] = [a for a in b0["artifacts"] if a["name"] == "b0_outer.streams"]
    put(b0, "b0_outer.streams", outputs / "streams.npz", receipt=below(w.selective.receipt_path("b0_outer")),
        receipt_sha256=w.source.policies48["OPAQUE-B0"]["outer"]["content_sha256"])
    body["populations"]["training"].update(identity=w.pop.identity, source_rows=int(w.pop.X.index.max()) + 51)
    body["populations"]["common_development"].update(rows=len(w.rows), digests=dict(w.digests))
    return publish(w, body)


def clone(w: NS, root: Path) -> NS:
    """The same store in another folder, for a test that changes it."""
    import shutil
    from corrected_cascade.store import NodeStore

    def move(v):
        if isinstance(v, Path) and v.is_relative_to(w.root):
            return root / v.relative_to(w.root)
        if isinstance(v, NodeStore):
            return NodeStore(move(v.root), v.run_id)
        return {k: move(x) for k, x in v.items()} if isinstance(v, dict) else tuple(map(move, v)) if type(v) is tuple else v
    shutil.copytree(w.root, root, dirs_exist_ok=True)
    out = NS(**{k: v if k in ("objects", "raw", "arrays") else move(v) for k, v in vars(w).items()})
    out.root = root
    out.manifest, out.source = copy.deepcopy(w.manifest), copy.deepcopy(w.source)
    return out


def publish(w: NS, body: dict) -> dict:
    """``body`` with the digest of its content, as ``manifest.build`` would return it."""
    from feature_research.research_records import content_digest
    body = json.loads(json.dumps({k: v for k, v in body.items() if k != "content_sha256"}))
    return dict(body, content_sha256=content_digest(body))


def register(w: NS, system: str, name: str, path: Path, **more) -> None:
    """State ``path`` as it is now as the registered artifact. With it a test passes the byte check and reaches the check behind it."""
    a = next(x for x in w.manifest["systems"][system]["artifacts"] if x["name"] == name)
    a.update(path=Path(path).relative_to(w.root).as_posix(), sha256=sha(path), bytes=Path(path).stat().st_size, **more)
    w.manifest = publish(w, w.manifest)


def install(w: NS, monkeypatch) -> NS:
    """Make this store the registered one for one test. The policy table's run folder is the only other thing that moves.

    Every call gets the same source and manifest objects, unlike the real ones, which are derived for each call. That is the hard
    case for isolation: whatever a loader hands out without copying it would reach the next call."""
    from dataclasses import replace
    from corrected_cascade import execution as EX
    from corrected_stage4 import step4a as S
    from selective_cascade.model_evidence import dependencies as D
    copy_ = w.root / "comparison_manifest.json"
    copy_.write_text(M.text(w.manifest), encoding="utf-8", newline="\n")
    monkeypatch.setattr(M, "FILE", copy_)
    monkeypatch.setattr(M, "BANK", w.root)
    monkeypatch.setattr(M, "sources", lambda: w.source)
    monkeypatch.setattr(M, "_derive", lambda sources: w.manifest)
    seal = w.source.seal
    monkeypatch.setattr(S, "SEAL", dict(run_id=SEAL_RUN, content_sha256=seal["content_sha256"], npz_sha256=seal["archive"]["sha256"]))
    monkeypatch.setattr(EX, "training_population", lambda: w.pop)
    monkeypatch.setitem(D.POLICIES, "OPAQUE-B0", replace(D.POLICIES["OPAQUE-B0"], run=PR48_RUN))
    return w
