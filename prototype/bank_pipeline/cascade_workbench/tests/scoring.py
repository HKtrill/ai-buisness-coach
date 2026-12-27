"""A small PR 47 run that can really be scored, for the gate tests. Synthetic: no value is a result, and nothing is fitted.

Everything around the models is real: the as-of feature states, the producers' classes, the 15 contexts and 50 requests of the
partition graph, ``streams._rescore``, ``inference.infer`` and ``trace``, the node store, the stream seal, the archives, the frozen
bundles, the selective policies and their counts. Only the learners are stand-ins with coefficients written by hand. The stored
values come from scoring with them, so the gate must reproduce this run exactly, and a test can then break one thing at a time.

``build`` makes the run once, ``copy_of`` gives a test its own store, and ``install`` makes it the registered one."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import joblib
import numpy as np
from scipy.special import expit

from cascade_workbench import manifest as M
from cascade_workbench import reproduce as P
from cascade_workbench.tests import world

SEAL_RUN, STAGE4_RUN, FROZEN_RUN = world.SEAL_RUN, world.STAGE4_RUN, world.FROZEN_RUN
REPLAY_RUN, STEP5B_RUN = world.REPLAY_RUN, world.STEP5B_RUN
KEPT = dict(glass="F.grid.margin@0.60x0.70", opaque="F.grid.margin@0.80x0.70")
RETAINED = {k: (.02 + .01 * k, .03 + .01 * k) for k in M.FOLDS}


# =========================================================================== learners with coefficients written by hand
class Rules:
    """A GLASS router with one rule per pass. ``predict`` is the real one."""
    training_base_rate, is_fitted = .18, True

    def __init__(self, first, second):
        self.pass1_rules, self.pass2_rules = [NS(segment=((first, 1),))], [NS(segment=((second, 1), (first, 0)))]

    def _get_rule_precision(self, rule):
        return .8

    def predict(self, X):
        from glass_pipeline.glass_router.pipeline.glass_router_pipeline import GlassRouterPipeline
        return GlassRouterPipeline.predict(self, X)


class Bands:
    def assign(self, routes):
        return np.where(np.asarray(routes) == "pass1", .8, np.where(np.asarray(routes) == "pass2", .7, 0.))


class Forests:
    """An RF router. Its two pipelines hold unfitted forests that ask for every core, as the stored ones do."""
    training_base_rate = .18

    def __init__(self):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        self.thresholds_, self.fit_report_, self.bands_ = NS(t1=.35, t2=.6), NS(bands={"pass1": .8, "pass2": .7}), Bands()

        def forest():
            clf = RandomForestClassifier(n_estimators=1, n_jobs=-1)
            clf.estimators_, clf.classes_ = [None], np.array([0, 1])
            return Pipeline([("clf", clf)])
        self.pass1_model_, self.pass2_model_ = forest(), forest()

    def predict_with_proba(self, bins):
        from blackbox_pipeline.models.rf_router.router.base import apply_cuts
        raw = bins.to_numpy(float)
        p = expit(raw[:, 0] * .6 - raw[:, 1] * .4 + .1 * np.sin(raw[:, 2]))
        q = np.where(p < self.thresholds_.t1, np.nan, expit(raw[:, 3] * .5 - .1))
        self.last_scores_ = dict(p1=p, p2=q)
        pred, route = apply_cuts(p, q, self.thresholds_.t1, self.thresholds_.t2)
        return pred, self.bands_.assign(route), route, None


class Keep:
    def transform(self, X):
        return X


class Additive:
    """An additive model. Its own score adds the terms in another order than the trace does, so the residual is not zero."""
    classes_ = np.array([0, 1])

    def __init__(self, names, pairs, shift):
        self.names, self.pairs, self.shift = names, pairs, shift
        self.term_names_ = [*names, *(" & ".join(p) for p in pairs)]
        self.term_features_ = [*((i,) for i in range(len(names))), *(tuple(names.index(f) for f in p) for p in pairs)]
        self.intercept_ = np.array([-1.1 + shift])

    def eval_terms(self, X):
        x = np.asarray(X, float)
        x = np.sin(x * .37 + self.shift)
        return np.column_stack([*(x[:, t[0]] * (.31 + .07 * i) for i, t in enumerate(self.term_features_) if len(t) == 1),
                                *(x[:, t[0]] * x[:, t[1]] * .23 for t in self.term_features_ if len(t) == 2)])

    def decision_function(self, X):
        return self.eval_terms(X)[:, ::-1].sum(axis=1) + float(self.intercept_[0])

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])


class Meta:
    classes_ = np.array([0, 1])

    def __init__(self, shift):
        self.shift = shift

    def predict_proba(self, X):
        x = np.nan_to_num(X.to_numpy(float), nan=.15)
        p = expit(x @ np.array([1.7, 1.1, -.6, .8, .1, 1.3]) - 1.6 + self.shift)
        return np.column_stack([1 - p, p])


def _linear(names, shift):
    """The scaler, the linear model and the sigmoid map of a Stage 1 producer, with their parameters written in."""
    from shared.stage1.oof_calibration import PlattCalibrator, Stage1CalibratedModel
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    n, scaler, model, platt = len(names), StandardScaler(), LogisticRegression(), PlattCalibrator()
    scaler.mean_, scaler.scale_, scaler.var_ = np.full(n, .3), np.full(n, 1.7), np.full(n, 2.89)
    scaler.n_features_in_, scaler.feature_names_in_, scaler.n_samples_seen_ = n, np.array(names, object), 100
    model.coef_, model.intercept_, model.classes_ = np.linspace(.4, .9, n)[None], np.array([-.7 + shift]), np.array([0, 1])
    model.n_features_in_ = n
    platt.a_, platt.b_ = -1.1, .2
    return scaler, model, Stage1CalibratedModel(model, platt, "sigmoid")


def producers(pool, arm: str, shift: float):
    """The three producers of a context: the real classes on the real feature states of ``pool``, around the stand-in learners."""
    from blackbox_pipeline.models.mlp.stage import CalibratedStage1MLP
    from corrected_cascade import registration, stage1, stage2, stage3
    from glass_pipeline.lr.lr_stage_calibrated import CalibratedLRStage
    from shared.features.schemas import STAGE1_CONTRACT, STAGE3_CONTRACT
    from shared.stage3.estimator import Stage3ServingModel
    glass = arm == "glass"
    rule = None if glass else stage1.stopping_split(registration.procedures()["stage1"]["mlp"])
    first = object.__new__(CalibratedLRStage if glass else CalibratedStage1MLP)
    names = list(STAGE1_CONTRACT["features"])
    first.feature_state_ = state = pool.stage1_engineer(stopping=rule)().fit(pool.X_fit, pool.y_fit)
    first.scaler, first.model, first.calibrated_model = _linear(names, shift)
    first.fitted, first.optimal_threshold = True, .3
    if glass:
        first.feature_names = names
    else:
        first.model.gradient_rows_, first.model.stopping_rows_ = state.gradient_rows_, state.stopping_rows_
    engineer = pool.router_engineer().fit(pool.X_fit, pool.y_fit)
    bins = engineer.transform(pool.X_fit)
    rare = [c for c in bins if .1 < bins[c].mean() < .5]
    second = stage2.RouterFit("glass" if glass else "rf", Rules(*rare[:2]) if glass else Forests(), engineer, None, None, {}, {},
                              timeline=pool.timeline)
    features = list(STAGE3_CONTRACT["features"])
    pairs = [("campaign", "emp_var_rate_sigmoid_slope")] if glass else []
    bound = pool.stage3_pipeline()().fit(pool.X_fit, pool.y_fit)
    serving = Stage3ServingModel(bound.serving_builder, Keep(), Additive(features, pairs, shift), None, False, features)
    third = stage3.Stage3Producer("EBM" if glass else "XGB", dict(features=features, pairs=pairs), "", serving, .4, False, engineer=bound)
    return first, second, third


def _stage4(arm: str, shift: float):
    """(models, controls) of a decision stage: the real formula or a stand-in Meta model, and three real review locks."""
    from corrected_stage4 import step4a as S
    from feature_research import review_reliability as RR
    cut = S.CUT_U if arm == "glass" else .5
    reference = dict(model=dict(lr=.08 + shift / 10, ebm=.075, weights=dict(ebm=.38, glass=.26, lr=.36)) if arm == "glass" else Meta(shift), cut=cut)
    control = RR.Control(coef={"1": [-.4, -.9], "0": [-.6, .7]}, rows={}, errors={}, iterations={}, identity="fixture")
    policies = {n: RR.Lock(stream=arm, cut=cut, control=control, tau=(.6, .5)) for n in ("primary", "control", "sensitivity")}
    return dict(reference=reference, policies=policies), dict(B=dict(matching=dict(status="attained", cut=.42)))


# =========================================================================== the run
def build(root: Path) -> NS:
    from corrected_cascade import execution as EX, graph as G, step3b, streams
    from corrected_cascade.store import NodeStore
    from corrected_stage4 import recovery4b as R4, step4a as S, step4b as SB
    from corrected_stage4.inference import FORMAT, infer, trace
    from feature_research import research_records as records
    from selective_cascade.completion import replay as E
    from shared.features.fitting import FittingPool
    from shared.features.schemas import schema_record
    from tests.support import corrected_world as CW
    from upstream_regeneration.records import canonical
    pop, graph = EX.make_population(*CW.population(40)), G.build("excluded_block")
    logs, contexts, fold = root / "research_logs" / "pr47", sorted(graph.contexts), np.asarray(pop.fold)
    pools, objects = {}, {}
    for i, c in enumerate(contexts):
        inside = graph.contexts[c].mask(pop.fold)
        pools[c] = FittingPool(pop.X.loc[inside], pop.y.loc[inside], timeline=pop.timeline)
        for arm in M.ARMS:
            objects.update(zip((f"{c}.{kind}" for kind in G.REQUEST_PRODUCERS[arm]), producers(pools[c], arm, i / 40)))
    # the node store
    store, contracts, nodes, checkpoints = NodeStore(logs, SEAL_RUN), {}, {}, {}
    names = [f"{c}.pool" for c in contexts] + list(objects)
    for n in names:
        contracts[n] = dict(node=n, fixture=True), records.content_digest({"contract": dict(node=n, fixture=True)})
    store.start(seeds={}, plan=dict(contracts={n: d for n, (_, d) in contracts.items()}))
    keys = dict(lr="stage", mlp="stage", glass_router="router", rf_router="router", ebm_producer="producer", xgb_producer="producer")
    for n in names:
        kind, (contract, digest) = n.split(".")[1], contracts[n]
        store.complete(n, store.begin(n, contract, digest, worker="fixture"), digest, record={}, arrays={}, objects=dict(
            pool=pools[n.split(".")[0]].identity()) if kind == "pool" else {keys[kind]: objects[n]})
        receipt = store.verify(n, digest)
        nodes[n] = dict(receipt_sha256=receipt["content_sha256"], state="completed")
        checkpoints[n] = dict(directory=store.node_dir(n).relative_to(logs).as_posix(), outputs=receipt["outputs"],
                              receipt_sha256=receipt["content_sha256"])
    trio = lambda c, arm: tuple(objects[f"{c}.{kind}"] for kind in G.REQUEST_PRODUCERS[arm])
    # the sealed requests
    arrays, sealed, raw = {}, {}, {}
    for name, q in graph.requests.items():
        s, r, p = trio(q.context, q.arm)
        block = pop.X.loc[fold == q.target]
        ok = r.engineer.encode(block).eligible
        X, base = block.loc[ok], float(r.router.training_base_rate)
        raw[q.context, q.target] = X, block.index[~ok].to_numpy(np.int64)
        out = streams._rescore(s, r, p, q.arm, X)
        out.update(rows=X.index.to_numpy(np.int64), refused_rows=raw[q.context, q.target][1], router_base_rate=np.full(len(X), base),
                   router_score=streams.route_transform(out["stage2_decision"], out["stage2_confidence"], base))
        arrays.update({f"request/{name}/{c}": v for c, v in out.items()})
        sealed[name] = dict(usable=True, context=q.context, block=q.target, arm=q.arm, purpose=q.purpose, rows=len(X), router_base_rate=base,
                            cuts=dict(stage1=s.optimal_threshold, stage3=p.cut), producers={
                                n: nodes[n]["receipt_sha256"] for n in (f"{q.context}.{x}" for x in ("pool", *G.REQUEST_PRODUCERS[q.arm]))})
    eligible = np.concatenate([raw[f"outer_{k}", k][0].index.to_numpy(np.int64)[:32] for k in M.FOLDS])
    for arm in M.ARMS:
        s, r, p = trio("full", arm)
        X = pop.X.loc[eligible]
        out = dict(streams._rescore(s, r, p, arm, X), rows=eligible)
        arrays.update({f"full/{arm}/{c}": v for c, v in out.items()})
    archive = logs / SEAL_RUN / streams.ARCHIVE
    np.savez_compressed(archive, **arrays)
    described = lambda v, digest: dict(sha256=digest(v), shape=list(v.shape), dtype=v.dtype.str)
    records.write_run_record(store._run, streams.RECORD, EX.jsonable(dict(
        stream_format=streams.FORMAT, registration=step3b.registration_pin(), plan=dict(population=pop.identity), nodes=nodes, streams=sealed,
        full={a: dict(usable=True, rows=len(eligible), cuts=dict(stage1=.3, stage3=.4)) for a in M.ARMS},
        bundles={c: dict(pool=q.identity()) for c, q in pools.items()}, archive=dict(file=archive.name, sha256=world.sha(archive), arrays={
            k: described(v, streams.array_digest) for k, v in arrays.items()}))))
    seal = records.read_run_record(SEAL_RUN, streams.RECORD, root=logs)
    # Stage 4 on the outer folds: Step 4A's scores, then Step 4B's replay of them
    models, controls = {a: {} for a in M.ARMS}, {a: {} for a in M.ARMS}
    for i, arm in enumerate(M.ARMS):
        for k in (*M.FOLDS, 5):
            models[arm][k], controls[arm][k] = _stage4(arm, k / 50)
    run = records.start_run(commit=4, seeds={}, root=logs, run_id=STAGE4_RUN, notebook="fixture", code_files=())
    records.write_run_record(run, "step4a_plan", {})                      # makes the folder
    joblib.dump({a: {k: models[a][k] for k in M.FOLDS} for a in M.ARMS}, logs / STAGE4_RUN / S.MODELS)
    site = lambda arm, k: dict(site=f"{arm}.fold{k}", native=dict(cut=models[arm][k]["reference"]["cut"]), controls=controls[arm][k])
    stored, four, sites, native = {}, {}, {}, {a: {} for a in M.ARMS}
    for arm in M.ARMS:
        parts = []
        for k in M.FOLDS:
            X, refused = raw[f"outer_{k}", k]
            b = E.bundle(trio(f"outer_{k}", arm), arm, k, models[arm][k], site(arm, k), sealed[f"outer_{k}.{arm}.score_b{k}"]["cuts"], X)
            out = infer(b, X)
            info = trace(b, X, out, training=True)
            stored.update({f"{arm}.fold{k}.{c}": v for c, v in out.items()}, **{f"{arm}.fold{k}.refused": refused})
            sites[f"{arm}.fold{k}"] = dict(trace=canonical(info))
            parts.append(out)
        pairs = P._same_batch(parts[0])
        four.update({f"{arm}.{old}": np.concatenate([o[c] for o in parts]) for c, old in pairs.items()})
        four[f"{arm}.fold"] = np.concatenate([np.full(len(o["rows"]), k, np.int8) for k, o in enumerate(parts)])
        native[arm] = {c: np.concatenate([o[c] for o in parts]) for c in ("rows", "R.decision", "R.u", "R.cut")}
    saved = dict(file=S.OUTER_ARCHIVE, arrays=S._arrays_write(logs / STAGE4_RUN, S.OUTER_ARCHIVE, four))
    records.write_run_record(run, "step4a_scores", dict(archive=saved))
    scores = records.read_run_record(STAGE4_RUN, "step4a_scores", root=logs)
    registration = dict(id="fixture", archives={f"{STAGE4_RUN}/{S.OUTER_ARCHIVE}": world.sha(logs / STAGE4_RUN / S.OUTER_ARCHIVE)},
                        records={STAGE4_RUN: dict(step4a_scores=scores["content_sha256"])})
    (logs / SB.REG).write_text(json.dumps(registration), encoding="utf-8")
    local = logs / FROZEN_RUN / SB.BINARY
    local.mkdir(parents=True)
    outer = dict(file="outer.npz", arrays=S._arrays_write(local, "outer.npz", stored), sha256=world.sha(local / "outer.npz"))
    # the frozen bundles and PR 47's replay of them
    frozen, replayed, report = {}, {}, {}
    for arm in M.ARMS:
        kinds = [f"full.{kind}" for kind in G.REQUEST_PRODUCERS[arm]]
        frozen[arm] = SB.freeze(local, dict(
            format=FORMAT, arm=arm, context="full", registration=SB.SHA256, policy="full_coverage", schema=list(pop.X), contracts=schema_record(),
            parents={n: nodes[n]["receipt_sha256"] for n in kinds}, upstream=trio("full", arm), models=models[arm][5], B=controls[arm][5]["B"]),
            "fixture-locks")
        out, info, _ = R4.score(P.one_job(SB.reload_bundle(local, frozen[arm])), pop.X.loc[eligible], training=True)
        replayed.update({f"{arm}.{c}": v for c, v in out.items()})
        report[arm] = dict(trace=canonical(info), rows_sha256=streams.array_digest(out["rows"]))
    fixture = logs / REPLAY_RUN / "step4br_local" / "fixture.npz"
    fixture.parent.mkdir(parents=True)
    kept = S._arrays_write(fixture.parent, fixture.name, replayed)
    replay = dict(content_sha256="replay", report=report, archive=dict(file=fixture.name, arrays=kept, sha256=world.sha(fixture)))
    w = NS(root=root, pop=pop, logs=logs, local=local, archive=archive, fixture=fixture, store=store, checkpoints=checkpoints, eligible=eligible,
           registration=registration, csv=root / "raw.csv")
    w.csv.write_bytes(b"header\r\n" + b"row\r\n" * (int(pop.X.index.max()) + 51))
    five = _policies(w, pop, raw, native)
    w.source = NS(seal=seal, replay=replay, handoff=dict(content_sha256="handoff"), contract=dict(fixture=1), amendment=dict(fixture=2),
                  recovery=dict(fixture=3), step4b=dict(
                      plan=dict(population=pop.identity, content_sha256="plan"), frozen=dict(artifacts=frozen, content_sha256="frozen"),
                      locks=dict(sites={a: site(a, 5) for a in M.ARMS}, content_sha256="locks"),
                      outer=dict(archive=outer, sites=sites, content_sha256="outer")),
                  parents=dict(step4a_locks=dict(content_sha256="step4a", archives=dict(models=dict(
                      file=S.MODELS, sha256=world.sha(logs / STAGE4_RUN / S.MODELS))), sites={
                          a: {str(k): site(a, k) for k in M.FOLDS} for a in M.ARMS}), **five))
    w.manifest = _manifest(w)
    return w


def _policies(w: NS, pop, raw, native) -> dict:
    """PR 47 Step 5B: locks for every family the registered analysis reads, the stored arrays, and the recorded operating points."""
    from corrected_stage4 import step4a as S
    from selective5b import analysis, selective as sel
    folds = np.concatenate([np.full(len(raw[f"outer_{k}", k][0]), k, np.int8) for k in M.FOLDS])
    rows = native["glass"]["rows"]
    y = pop.y.loc[rows].to_numpy().astype(np.int8)
    locks, arrays, arms = {}, dict(rows=rows, fold=folds, y=y), {}
    never, w.common = dict(status="infeasible"), dict(rows=rows, fold=folds, y=y)
    for arm in M.ARMS:
        locks[arm] = {}
        for k in M.FOLDS:
            grid = {side: [dict(requested=sel.label(g), threshold=v) for g in sel.DECILES] for side, v in zip(("positive", "negative"), RETAINED[k])}
            at = locks[arm][str(k)] = {**{f"F.shared.{o}": [dict(threshold=0.)] * len(sel.GRID) for o in sel.ORDERINGS},
                                       **{f"F.grid.{o}": grid for o in sel.ORDERINGS},
                                       **{f"J.{j}": [never] * len(sel.GRID) for j in sel.JOINT}}
            at.update({f"F.split.{o}.{j}": [never] * len(sel.GRID) for o in sel.ORDERINGS for j in sel.OBJECTIVES})
            at.update({n: never for n in (*(f"C.er.{sel.label(t)}" for t in sel.ER_TARGETS), *analysis.ANCHORS)})
        q = native[arm]
        d, margin = q["R.decision"].astype(np.int8), sel.margin_confidence(q["R.u"], q["R.cut"])
        a = np.concatenate([sel.apply_class(d[folds == k], margin[folds == k], *RETAINED[k]) for k in M.FOLDS])
        point = lambda v: sel.from_counts(sel.count_vector(y, v, d), len(y), int(y.sum()))
        arrays.update({f"{arm}.native": d, f"{arm}.conf.margin": margin, f"{arm}.names.F.grid.margin": np.array(["other", KEPT[arm]]),
                       f"{arm}.counts.F.grid.margin": np.stack([np.zeros((6, 14), np.int64), analysis.fold_counts(y, folds, a, d)])})
        arms[arm] = dict(policies={"native": dict(pooled=point(d)), KEPT[arm]: dict(pooled={
            k: point(a)[k] for k in ("coverage", "effective_recall", "npv", "precision", "selective_accuracy", "selective_risk", "supported")})})
    folder = w.logs / STEP5B_RUN
    folder.mkdir()
    file = "step5b_arrays.npz"
    archive = dict(file=file, arrays=S._arrays_write(folder, file, arrays), sha256=world.sha(folder / file))
    w.policies = folder / file
    return dict(step5b_locks=dict(content_sha256="5b-locks", locks=dict(arms=locks)),
                step5b_evaluation=dict(content_sha256="5b-evaluation", archive=archive, arms=json.loads(json.dumps(arms))))


def _manifest(w: NS) -> dict:
    """The real manifest with this run's identities in the entries the gate reads."""
    body = copy.deepcopy({k: v for k, v in M.build().items() if k != "content_sha256"})
    below = lambda p: Path(p).relative_to(w.root).as_posix()
    for arm in M.ARMS:
        e, places = body["systems"][f"corrected_{arm}"], {
            "bundle": w.local / f"{arm}.joblib", "stage4 fold models": w.logs / STAGE4_RUN / "step4a_models.joblib",
            "sealed streams": w.archive, "stored outer scores": w.local / "outer.npz", "replay fixture": w.fixture}
        keep = []
        for a in e["artifacts"]:
            node = a["name"].rpartition(".")[0]
            if a["name"] in places:
                path = places[a["name"]]
                keep.append(dict(a, path=below(path), sha256=world.sha(path), bytes=path.stat().st_size))
            elif not a["name"].endswith(".streams"):
                f = next(iter(w.checkpoints[node]["outputs"].values()))
                keep.append(dict(a, path=below(w.logs / w.checkpoints[node]["directory"] / "outputs" / f["file"]), sha256=f["sha256"], bytes=f["bytes"],
                                 receipt=below(w.store.receipt_path(node)), receipt_sha256=w.checkpoints[node]["receipt_sha256"]))
        e.update(artifacts=keep)
        e["input"]["schema"] = list(w.pop.X)
        e = body["systems"][f"pr47_selective_reference.{arm}"]
        e["artifacts"] = [dict(e["artifacts"][0], path=below(w.policies), sha256=world.sha(w.policies), bytes=w.policies.stat().st_size)]
        e["policy"].update(name=KEPT[arm], cuts={str(k): dict(zip(("positive", "negative"), RETAINED[k])) for k in M.FOLDS})
    from feature_research.stage4_nested import _array_digest
    body["populations"]["training"].update(identity=w.pop.identity, source_rows=int(w.pop.X.index.max()) + 51)
    body["populations"]["common_development"].update(rows=len(w.common["rows"]), folds=[
        int((w.common["fold"] == k).sum()) for k in M.FOLDS], digests=dict(
        function="", rows=_array_digest(w.common["rows"]), fold=_array_digest(w.common["fold"])))
    return world.publish(w, body)


def copy_of(w: NS, root: Path = None) -> NS:
    """The same run for one test: in another folder if the test changes files, else in the same one with its own records in memory."""
    import shutil
    from corrected_cascade.store import NodeStore
    out = NS(**vars(w))
    if root is not None:
        shutil.copytree(w.root, root, dirs_exist_ok=True)
        out = NS(**{k: root / v.relative_to(w.root) if isinstance(v, Path) else v for k, v in vars(w).items()})
        out.store = NodeStore(out.logs, SEAL_RUN)
    out.manifest, out.source, out.registration = copy.deepcopy(w.manifest), copy.deepcopy(w.source), copy.deepcopy(w.registration)
    return out


def per_fold(w: NS) -> dict:
    """The registered counts of the outer blocks (``development_comparisons_v1.json`` in the real run)."""
    fold, out = np.asarray(w.pop.fold), {}
    for k in M.FOLDS:
        rows = w.common["rows"][w.common["fold"] == k]
        left = w.pop.X.index[fold == k].difference(rows)
        out[str(k)] = dict(eligible=len(rows), eligible_positives=int(w.pop.y.loc[rows].sum()), refused=len(left),
                           refused_positives=int(w.pop.y.loc[left].sum()))
    return out


def here() -> dict:
    """This machine's environment as it would be in a worker with the registered settings."""
    from cascade_workbench import environment as V
    from corrected_cascade.execution import WORKER_ENV
    now = V.current()
    now["settings"] = dict(requested=dict(WORKER_ENV), native_threads=1, parallel_jobs=1, hash_seed_zero=True)
    return now


def install(w: NS, monkeypatch, now=None) -> NS:
    """Make this run the registered one for a test, in a process that states the registered execution settings."""
    from cascade_workbench import environment as V
    from corrected_stage4 import pin4b, step4b as SB
    from data import bank_database
    from feature_research import research_records as records
    from selective_cascade.completion import replay as E
    from upstream_regeneration.records import file_sha256_lf
    w.now = now or here()
    monkeypatch.setattr(M, "BANK", w.root)
    monkeypatch.setattr(M, "FILE", w.root / "comparison_manifest.json")
    world.install(w, monkeypatch)
    monkeypatch.setattr(SB, "C4", STAGE4_RUN)
    monkeypatch.setattr(pin4b, "SHA256", records.content_digest({"registration": w.registration}))
    monkeypatch.setattr(P, "_per_fold", lambda t: per_fold(w))
    monkeypatch.setattr(bank_database, "DEFAULT_CSV_PATH", w.csv)
    monkeypatch.setattr(E, "CSV_LF", file_sha256_lf(w.csv))
    monkeypatch.setattr(V, "current", lambda: copy.deepcopy(w.now))
    return w


# =========================================================================== changing what is stored, with every digest stated again
def rewrite(w: NS, archive: str, name: str, change) -> None:
    """Replace one stored array by ``change(array)`` and state every digest again. The files then authenticate, and only the comparison
    can notice. ``archive``: streams, step4a, step4b, step5b or fixture."""
    from corrected_cascade.streams import array_digest
    from corrected_stage4 import step4a as S
    from feature_research import research_records as records
    path = dict(streams=w.archive, step4a=w.logs / STAGE4_RUN / "step4a_outer.npz", step4b=w.local / "outer.npz", step5b=w.policies,
                fixture=w.fixture)[archive]
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    arrays[name] = np.asarray(change(arrays[name].copy()))
    path.unlink()
    systems = w.manifest["systems"]

    def restate(label, stated, body):
        if label:
            for e in systems.values():
                for a in e["artifacts"]:
                    if a["path"] == path.relative_to(w.root).as_posix():
                        a.update(sha256=world.sha(path), bytes=path.stat().st_size)
        stated.update(sha256=world.sha(path), arrays=body)
    if archive == "streams":
        np.savez_compressed(path, **arrays)
        stated = {k: dict(sha256=array_digest(v), shape=list(v.shape), dtype=v.dtype.str) for k, v in arrays.items()}
        restate(True, w.source.seal["archive"], stated)
        record = {k: v for k, v in w.source.seal.items() if k not in records.VOLATILE_KEYS}
        w.source.seal["content_sha256"] = records.content_digest(record)
        file = w.logs / SEAL_RUN / "step3b_streams.json"
        file.write_text(json.dumps(w.source.seal, indent=1), encoding="utf-8", newline="\n")
        file.with_name(file.name + ".sha256").write_text(world.sha(file) + "\n", encoding="ascii")
    elif archive == "step4a":
        body, file = S._arrays_write(path.parent, path.name, arrays), w.logs / STAGE4_RUN / "step4a_scores.json"
        record = json.loads(file.read_text(encoding="utf-8"))
        record["archive"]["arrays"] = body
        record["content_sha256"] = records.content_digest({k: v for k, v in record.items() if k not in records.VOLATILE_KEYS})
        file.write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
        file.with_name(file.name + ".sha256").write_text(world.sha(file) + "\n", encoding="ascii")
        w.registration["records"][STAGE4_RUN]["step4a_scores"] = record["content_sha256"]
        w.registration["archives"][f"{STAGE4_RUN}/{path.name}"] = world.sha(path)
        (w.logs / "step4b_execution_v1.json").write_text(json.dumps(w.registration), encoding="utf-8")
    else:
        stated = dict(step4b=w.source.step4b["outer"], step5b=w.source.parents["step5b_evaluation"], fixture=w.source.replay)[archive]["archive"]
        restate(True, stated, S._arrays_write(path.parent, path.name, arrays))
    w.manifest = world.publish(w, w.manifest)
