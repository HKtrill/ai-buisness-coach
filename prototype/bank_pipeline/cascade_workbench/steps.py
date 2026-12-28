"""The steps of an experiment, and the worker process that runs them.

A step is one piece of the cascade that has a result of its own: a node or a scoring request of PR 47's graph, the Stage 4 fit, the class cut or
the reliability estimate of a fold, its policy, or the evaluation. The sealed procedures do the work. Stages 1 to 3 go through PR 47's own node
runners (``execution.RUNNERS`` and ``run_request``), Stage 4 through Step 4A's functions and the policy through Step 5B's. This module gives each
step its inputs and adds what no sealed run needed: a Stage 3 choice made by the configuration, a Stage 2 that is left out, and settings that are
constants elsewhere (``procedures``).

``Blueprint`` binds a plan to everything its results depend on: settings, rows, code, environment and the results it reads. Each step gets a
contract, in PR 47's own form for its nodes, and a result is only ever used for the contract it was made under. Whoever asks for an experiment
and the worker that runs it both make the blueprint, each from what it loaded itself. The worker refuses to start unless they agree, so it
cannot fall back to other settings, rows, code or packages.

A worker is a new Python process with PR 47's registered execution settings (``environment.worker_env``). It never imports the script or the
notebook that started it. It ends when that process ends its attempt, and also when that process is killed, except on Windows without psutil
(``_gone``). Every step has its own receipt, written last."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import sys
import threading
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from corrected_cascade import execution as EX
from corrected_cascade import graph as G
from corrected_cascade.store import StateError

from . import environment as V
from . import history as H
from . import manifest as M
from . import planning as PL
from . import procedures as P
from . import reference as R
from .configuration import WorkbenchConfig
from .planning import DECIDE, FIT, KEEP, UNUSED

#: The function that rebuilds the settings of a configuration in a worker. PR 47's contracts name it.
PROVIDER = "cascade_workbench.steps:configured"
STEP = "pr49.step/1"
EVALUATION = H.EVALUATION
#: The groups of steps a developer can run on their own, in order. Features fit no estimator and come along with the stage that needs them.
GROUPS = ("features", "stage1", "stage2", "stage3", "scores", "stage4", "policy", EVALUATION)
#: The workbench files that take part in a computation. The views and the bookkeeping do not.
CODE = ("cascade_workbench/procedures.py", "cascade_workbench/steps.py")


class Basis(NamedTuple):
    """What an experiment stands on: its rows and the registered settings, each by the name of the function that loads it, the kind of history it
    belongs to, and whether the sealed run was made from these rows. Without that there is no sealed result to reuse."""
    kind: str = "development"
    source: str = EX.PRODUCTION_SOURCE
    settings: str = EX.PRODUCTION_SETTINGS
    sealed: bool = True


DEVELOPMENT = Basis()


def planned(config: WorkbenchConfig, basis: Basis, asked: Mapping[str, Any]) -> PL.Plan:
    """The plan of a request, for whoever makes it and for the worker that runs it."""
    return PL.resolve(config, asked["scope"], fold=asked["fold"], context=asked["context"], again=asked["again"] if basis.sealed else "everything")


def configured(config: WorkbenchConfig, basis: Basis = DEVELOPMENT):
    """The settings every node of this configuration reads, built on the registered ones."""
    with EX._quiet():
        return P.settings(config, PROVIDER, EX.load_callable(basis.settings)())


def population(basis: Basis = DEVELOPMENT):
    return EX.load_callable(basis.source)()


def code() -> Dict[str, str]:
    """The code a result depends on, with line endings normalised."""
    from upstream_regeneration.records import file_sha256_lf
    return dict(pr47=G.code_sha256(), stage4=G.code_sha256(roots=("corrected_stage4", "selective5b")),
                workbench=G.digest({f: file_sha256_lf(M.BANK / f) for f in CODE}))


def group(step: str) -> str:
    """The group a step belongs to."""
    kind = step.split(".")[1] if "." in step else step
    if kind.startswith("fold") or step == EVALUATION:
        return dict(class_cut="stage4", reliability="stage4").get(step.split(".")[0], step.split(".")[0])
    if kind in ("pool", "stage3_block"):
        return "features"
    return next((s for a in PL.CHOICE for s in ("stage1", "stage2", "stage3") if kind in PL.S.CATALOGUE[a][s][0].kinds), "scores")


# =========================================================================== a plan with everything it depends on
class Blueprint:
    """A plan bound to its settings, rows, code, environment and parents (module docstring)."""

    def __init__(self, plan: PL.Plan, basis: Basis, pop):
        self.plan, self.config, self.basis, self.graph = plan, plan.config, basis, G.build("excluded_block")
        self.settings = configured(plan.config, basis)
        self.code, self.environment = code(), G.environment()
        self.rows = {c: G.context_identity(self.graph.contexts[c], pop.X, pop.y, pop.fold) for c in plan.contexts}
        self.blocks = {k: G.target_identity(pop.X, pop.fold, k) for k in range(G.BLOCKS)}
        self.population = pop.identity
        self.actions = self._actions()
        self.reads = self._reads()
        self.digests: Dict[str, str] = dict(plan.parents)             # a sealed result is known by its receipt
        self.digests.update({f["name"]: f["sha256"] for f in plan.files})
        self.contracts: Dict[str, Dict[str, Any]] = {}
        for name in self.actions:
            contract = json.loads(json.dumps(self._contract(name), default=str))
            self.contracts[name], self.digests[name] = contract, G.digest(contract)

    # ------------------------------------------------------------------------------------------------ what is computed, and from what
    def outer(self, k: int) -> str:
        """The scoring request of the rows that fold ``k`` keeps out."""
        return self.graph.stage4["folds"][k]["outer"][self.config.arm]

    def _actions(self) -> Dict[str, str]:
        """Every step that computes something, parents first. The evaluation is never part of a run that did not ask for it."""
        p, every = self.plan, {**self.plan.nodes, **self.plan.requests}
        out = {n: every[n] for n in self.graph.order() if every.get(n, KEEP) != KEEP}
        # Step 4A made these three in one go. Apart, a class cut or a policy that is changed later finds the fit of Stage 4 again
        out.update({f"stage4.fold{k}": FIT for k, a in p.folds.items() if a == FIT})
        out.update({f"class_cut.fold{k}": DECIDE for k, a in p.folds.items() if a != KEEP and self.config.arm == "opaque"})
        out.update({f"reliability.fold{k}": FIT for k, a in p.folds.items() if a != KEEP and p.reliability})
        if p.policy != KEEP or any(a != KEEP or self.outer(k) in out for k, a in p.folds.items()):
            out.update({f"policy.fold{k}": p.policy for k in p.folds})   # also where every result is sealed: an evaluation takes all folds
        if any(s.startswith("policy.") for s in out) or (p.scope == "context" and p.contexts[0].startswith("outer_") and
                                                         any(r in out for r in p.requests)):
            out[EVALUATION] = "outer labels"
        return out

    def _reads(self) -> Dict[str, Tuple[str, ...]]:
        """What each step reads: PR 47's edges as this configuration uses them, then Stage 4 and what follows. Sealed files count as parents."""
        p, arm, edges = self.plan, self.config.arm, PL._reads(self.config, self.graph)
        out = {n: edges[n] if a != UNUSED else (f"{n.split('.')[0]}.pool",) for n, a in self.actions.items() if n in edges}
        files = {f["name"] for f in p.files}
        for k, a in p.folds.items():
            fit, stored = tuple(self.graph.stage4["folds"][k]["fit"][arm]), tuple(sorted(files & {"stored calls"}))
            four, cut, sure = (f"{n}.fold{k}" for n in ("stage4", "class_cut", "reliability"))
            rows = fit if a == FIT else ("sealed streams",)          # they name the fitting rows
            if four in self.actions:
                out[four] = fit
            if cut in self.actions:
                out[cut] = (four if a == FIT else "fitting-side scores", *rows)
            if sure in self.actions:
                out[sure] = (*(n for n in (four, cut) if n in self.actions), *rows)
            if f"policy.fold{k}" in self.actions:
                own = tuple(n for n in (four, cut, sure) if n in self.actions) if a != KEEP else tuple(
                    sorted(files & {"fitting-side scores", "sealed streams"})) * (p.policy == "lock")
                scored = self.outer(k) in p.requests
                model = ("Stage 4 fold models",) * (a != FIT and self.outer(k) in self.actions)
                out[f"policy.fold{k}"] = (*own, *((self.outer(k),) if scored else stored), *model)
        if EVALUATION in self.actions:
            out[EVALUATION] = tuple(n for n in self.actions if n.startswith("policy.")) or tuple(r for r in p.requests if r in self.actions)
        return out

    def _contract(self, name: str) -> Dict[str, Any]:
        """Everything the result of a step depends on. The nodes and requests of PR 47's graph have PR 47's own contract inside."""
        plan, action, env = self.plan, self.actions[name], {k: v for k, v in self.environment.items() if k != "cbc_sha256"}
        parents = {p: self.digests[p] for p in self.reads[name]}
        body = dict(format=STEP, step=name, action=action, workbench=self.code["workbench"])
        if name in self.graph.nodes and action in (UNUSED, DECIDE):
            node = self.graph.nodes[name]
            body.update(context=self.rows[node.context], parents=parents, code=self.code["pr47"], environment=env)
            return dict(body, procedure="Stage 2 is left out: every fitting or scored row is uncertain") if action == UNUSED else dict(
                body, procedure="procedures.decided_lock on the sealed lock", choice=plan.fixed, sealed=plan.parents[name])
        if name in self.graph.nodes:
            node = self.graph.nodes[name]
            unread = {p: "not read: the configuration makes the Stage 3 choice" for p in node.parents if p not in parents}
            said = self.settings.describe                            # only the kinds of node that read a change name its provider
            return dict(body, pr47=G.node_contract(node, self.rows[node.context], dict(said, provider=said[node.kind]["provider"]), {
                **unread, **parents}, code=self.code["pr47"], env=self.environment))
        if name in self.graph.requests:
            request = self.graph.requests[name]
            return dict(body, pr47=G.request_contract(request, self.blocks[request.target], parents, code=self.code["pr47"], env=self.environment))
        body.update(parents=parents, code=[self.code["pr47"], self.code["stage4"]], environment=env)
        if name == EVALUATION:
            return dict(body, folds=sorted(plan.folds), labels=self.population["labels_sha256"], policy=self.config.values("policy"))
        k = int(name[-1])
        if group(name) == "stage4":
            from corrected_stage4 import step4a
            mine = lambda setting: (setting == "class_cuts") == name.startswith("class_cut.")
            return dict(body, settings={} if name.startswith("reliability.") else {q: v for q, v in P.stage4(self.config).items() if mine(q)},
                        seeds=step4a.SEEDS, rows=self.rows[f"outer_{k}"])
        policy, given = self.config.values("policy"), None
        if plan.policy == "sealed cuts":
            given = P.registered_lock(self.config.arm, policy)["cuts"][str(k)]
        return dict(body, policy=policy, cuts=given, rows=self.rows[f"outer_{k}"], block=self.blocks[k])

    # ------------------------------------------------------------------------------------------------ the execution specification
    @property
    def specification(self) -> Dict[str, Any]:
        """The execution specification: the plan's, completed by the rows, the code and the environment. It does not say who asked, from where,
        when, or where the results go."""
        said = {k: v for k, v in self.plan.specification().items() if k not in ("plan_sha256", "completed_by_an_attempt")}
        said.update(format="pr49.execution_specification/1", population=self.population, code=dict(self.code), environment=dict(self.environment),
                    settings=dict(provider=self.settings.provider, sha256=G.digest(self.settings.describe), registered=self.basis.settings))
        said = json.loads(json.dumps(said, sort_keys=True, default=str))
        return dict(said, sha256=G.digest(said))

    def expected(self, name: str) -> Dict[str, Tuple[int, int]]:
        """The model fits this step owes: the fewest and the most, by PR 47's ledger."""
        plan, action, arm = self.plan, self.actions[name], self.config.arm
        if action != FIT:
            return {}
        if group(name) == "stage4":
            return {"stage4_fits": (_searched(self.config),) * 2} if name.startswith("stage4.") else {"reliability_fits": (1, sum(RELIABILITY.values()))}
        kind = self.graph.nodes[name].kind
        share = PL.options_compared(arm) if plan.fixed and kind == PL.CHOICE[arm][0] else 1
        e = G.expand(kind, shape(self.settings, arm))
        return {c: (e["fixed"][c] // share, (e["fixed"][c] + e["conditional_max"][c]) // share) for c in PL.FITS if e["fixed"][c]}


def shape(settings, arm: str) -> G.Shape:
    """The folds that decide how many fits a node makes."""
    forest, rules = settings.stage2.rf_config_factory(), settings.stage2.glass_config
    return G.Shape(cv_folds=int((settings.lr if arm == "glass" else settings.mlp)["cv_folds"]), pass1_oof_folds=int(rules.pass1_oof_folds),
                   rf_oof_folds=int(forest.n_oof_folds), rf_eligibility_folds=int(forest.eligibility_folds))


#: The most fits of a reliability estimate in one fold: Step 4A's registered numbers.
RELIABILITY = dict(classifier_subfits=3, reliability=11)


def _searched(config) -> int:
    """The Stage 4 fits of a fold: three inner fits per parameter set, then one on all fitting rows."""
    return 4 if config.arm == "glass" else 3 * len(P.stage4(config)["candidates"]) + 1


# =========================================================================== the results a step reads
class Results:
    """Finds each parent where it was authenticated. PR 47's runners read their parents through ``load_object`` and ``load_arrays``."""

    def __init__(self, places: Mapping[str, H.Result]):
        self.places = dict(places)

    def _at(self, name: str) -> H.Result:
        if name not in self.places:
            raise StateError(f"{name} has no result here, and this step reads it")
        self.places[name].verify(name)                               # hashed now, not only when the experiment was planned
        return self.places[name]

    def load_object(self, name: str, key: str, digest: str = ""):
        at = self._at(name)
        return at.store.load_object(name, key, at.contract)

    def load_arrays(self, name: str, digest: str = "") -> Dict[str, np.ndarray]:
        at = self._at(name)
        return at.store.load_arrays(name, at.contract)


def sealed_results(names: Sequence[str], receipts: Mapping[str, str], stores: R.Stores) -> Dict[str, H.Result]:
    """Nodes of PR 47's accepted run, each under the contract it was made with."""
    from corrected_cascade import recovery
    run = PL.seal()["run"]["run_id"]
    contracts, authorized = PL._contracts(run)
    store = recovery.RecoveryStore(stores.path(M.PR47), run, authorized)
    return {n: H.Result(store, contracts[n], receipts[n], "sealed") for n in names}


class LeftOut:
    """Stands where a router would, when Stage 2 is left out. Every row is uncertain, with the prediction and the confidence PR 47 gives such a
    row. The base rate is the pool's, as it is for a fitted router."""

    def __init__(self, arm: str, base_rate: float):
        self.arm, self.training_base_rate = arm, base_rate

    @property
    def router(self) -> "LeftOut":
        return self

    def route_rows(self, X: pd.DataFrame):
        pred, confidence, route = _uncertain(len(X))
        return dict(pred=pred, confidence=confidence, decisions=route) if self.arm == "glass" else (pred, confidence, route, None)


def _uncertain(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.full(n, -1, np.int64), np.zeros(n), np.full(n, "uncertain", "<U9")


# =========================================================================== one step after another
class Steps:
    """Computes the steps of a blueprint in this process. ``run`` returns what PR 47's runners return: objects, arrays and a record."""

    def __init__(self, blueprint: Blueprint, pop, results: Results, stores: R.Stores):
        self.b, self.plan, self.config, self.pop, self.results, self.stores = blueprint, blueprint.plan, blueprint.config, pop, results, stores
        self.arm, self._kept, self.ledger = blueprint.config.arm, {}, None

    def _once(self, key: str, make: Callable[[], Any]) -> Any:
        if key not in self._kept:
            self._kept[key] = make()
        return self._kept[key]

    def run(self, name: str) -> EX.Result:
        if name in self.b.graph.nodes:
            return self._node(name)
        if name in self.b.graph.requests:
            return self._request(name)
        return self._evaluation() if name == EVALUATION else dict(stage4=self._stage4, class_cut=self._class_cut, reliability=self._estimate,
                                                                  policy=self._policy)[name.split(".")[0]](int(name[-1]))

    # ------------------------------------------------------------------------------------------------ Stages 1 to 3
    def _job(self, name: str) -> EX.Job:
        node = self.b.graph.nodes.get(name) or self.b.graph.requests[name]
        return EX.Job(name, node, self.pop, self.b.settings, self.results, self.b.digests)

    def _node(self, name: str) -> EX.Result:
        job, action = self._job(name), self.b.actions[name]
        lock, crossfit, _ = PL.CHOICE[self.arm]
        if action == UNUSED:
            pool = job.parent("pool")
            if job.node.kind == crossfit:
                return {}, EX._routes_arrays(pool.y_fit.index, *_uncertain(len(pool.y_fit))), dict(left_out=True)
            return dict(router=LeftOut(self.arm, float(pool.y_fit.mean()))), {}, dict(left_out=True)
        if action == DECIDE:
            sealed = sealed_results([name], self.plan.parents, self.stores)[name]
            sealed.verify(name)
            found = P.decided_lock(sealed.store.load_object(name, "lock", sealed.contract), self.plan.fixed)
            return dict(lock=found), {}, EX._lock_record(found, [])
        if job.node.kind == lock and self.plan.fixed:
            block, given, made = job.parent("stage3_block"), self.b.settings.ebm if self.arm == "glass" else self.b.settings.xgb, []
            with EX._quiet():
                found = P.fixed_lock(block, dict(glass="EBM", opaque="XGB")[self.arm], self.plan.fixed, given, ledger=made)
            return dict(lock=found), {}, EX._lock_record(found, made)
        objects, arrays, record = EX.RUNNERS[job.node.kind](job)
        if job.node.kind in PL.S.CATALOGUE[self.arm]["stage2"][0].kinds:
            evidence = [objects["router"].evidence] if objects else record["evidence"]
            record = dict(record, stage2_contract=verdicts(evidence, self.b.settings.stage2, self.b.basis))
        return objects, arrays, record

    def _request(self, name: str) -> EX.Result:
        """A block scored by PR 47's runner, its checks of a sealed stream, and the two columns Stage 4 reads beside them."""
        from corrected_cascade import streams
        job = self._job(name)
        objects, arrays, record = EX.run_request(job)
        stage, router, producer = (job.parent(k) for k in G.REQUEST_PRODUCERS[self.arm])
        base = float(router.router.training_base_rate)
        checks, derived = streams.check_request(name, job.node, arrays, self.pop, first_day=record["first_eligible_day"], base_rate=base,
                                                stage1_cut=float(stage.optimal_threshold), stage3_cut=float(producer.cut), receipt_record=record)
        if checks.failing:
            raise StateError(f"{name}: not a valid stream of PR 47's kind: {'; '.join(checks.failing[:3])}")
        cuts = dict(stage1=float(stage.optimal_threshold), stage3=float(producer.cut))
        return objects, {**arrays, **derived}, dict(record, cuts=cuts, router_base_rate=base, checks=len(checks.items))

    # ------------------------------------------------------------------------------------------------ Stage 4
    def _streams(self):
        from corrected_cascade.streams import Streams
        sealed = PL.seal()

        def read():
            found = Streams(self.stores.path(M.PR47), sealed["run"]["run_id"])
            H.need(found.record["content_sha256"] == sealed["content_sha256"], "the store holds another stream seal than the registered one")
            return found
        return self._once("streams", read)

    def _table(self, request: str) -> pd.DataFrame:
        """One scored block, from this experiment or from the sealed streams."""
        from corrected_cascade import streams
        if request not in self.b.actions:
            return self._streams().request(request)
        r, a = self.b.graph.requests[request], self.results.load_arrays(request)
        return streams.request_table({f"request/{request}/{c}": v for c, v in a.items()}, dict(block=r.target, context=r.context), request)

    def _view(self, raw: pd.DataFrame) -> pd.DataFrame:
        """The columns Stage 4 reads, under the names its procedures use."""
        from corrected_cascade.streams import Streams
        from corrected_stage4 import step4a
        return step4a._table(SimpleNamespace(historical_view=lambda t: Streams.historical_view(None, t)), raw)

    def _fitting(self, k: int) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """The rows Stage 4 of fold ``k`` learns from, their labels and their inner folds. Each other block was scored by the pair context that
        excluded both that block and ``k``. The rows of ``k`` itself are neither here nor in any of its parents."""
        from corrected_cascade import streams
        from corrected_stage4 import step4a
        names = sorted(self.b.graph.stage4["folds"][k]["fit"][self.arm], key=lambda r: self.b.graph.requests[r].target)
        raw = pd.concat([self._table(r) for r in names])
        _, checks = streams.stage4_streams(self.arm, f"fold{k}", raw)
        if checks.failing:
            raise StateError(f"fold {k}: the fitting rows break PR 47's Stage 4 contract: {'; '.join(checks.failing[:3])}")
        y = streams.fitting_labels(raw, self.pop, fitting_blocks=[b for b in range(G.BLOCKS) if b != k]).to_numpy(np.int8)
        return self._view(raw), y, step4a.inner_folds(y, k)

    def _stored(self, name: str) -> Dict[str, np.ndarray]:
        """A sealed archive of Step 4A or 5B, checked array by array."""
        from corrected_stage4 import step4a
        file = next(f for f in self.plan.files if f["name"] == name)

        def read():
            path = self.stores.path(file["path"])
            if "arrays" not in file:
                R.check_file(PL.S.plain(file), self.stores)
            manifest = file.get("arrays") or P.pinned("step5b_evaluation")["archive"]["arrays"]
            return step4a._arrays_read(path.parent, path.name, PL.S.plain(manifest))
        return self._once(name, read)

    def _stage4(self, k: int) -> EX.Result:
        """The Stage 4 classifier of a fold, on fitting rows only. The formula of GLASS makes calls of its own. For OPAQUE the class cut does."""
        from corrected_stage4 import step4a as S
        (F, y, inner), given, ledger = self._fitting(k), P.stage4(self.config), self._charged()
        entry, found = P.fit_formula(k, F, y, inner, ledger, given["candidate"]) if self.arm == "glass" else S.fit_meta(
            self.arm, k, F, y, inner, ledger, given["candidates"])
        if found is None:
            raise RuntimeError(f"the Stage 4 classifier of fold {k} could not be fitted: {entry['reason']}")
        arrays = dict(rows=EX._ids(F.index), block=F.block.to_numpy(np.int64), inner_fold=inner, score=found["score"], u=found["u"])
        record = dict(classifier=EX.jsonable(entry), rows=len(F), positives=int(y.sum()), blocks=sorted(set(F.block)))
        if self.arm == "opaque":                                     # with PR 45's own cut, which only the registered options lead to
            del record["classifier"]["cut"]
            return dict(classifier=dict(model=found["model"], params=found["params"])), arrays, record
        return dict(classifier=dict(model=found["model"], params=found["params"], cut=found["cut"])), dict(arrays, decision=found["d"]), dict(
            record, **self._issued(found["d"], found["cut"], y))

    def _issued(self, calls: np.ndarray, cut: float, y: np.ndarray) -> Dict[str, Any]:
        """A cut of Stage 4 with what it does on the fitting rows, as Step 4A records it."""
        from corrected_stage4 import step4a as S
        return dict(cut=float(cut), effective_recall=float(S.RR.recall_target(calls, y, np.ones(len(y), bool))), issued_positive=int(calls.sum()))

    def _class_cut(self, k: int) -> EX.Result:
        """The class cut of OPAQUE's Stage 4 and the calls it gives, chosen on the fitting-side scores of this experiment's fit or of the sealed one."""
        F, y, inner = self._fitting(k)
        if self.plan.folds[k] == FIT:
            a = self.results.load_arrays(f"stage4.fold{k}")
            if not (np.array_equal(a["rows"], EX._ids(F.index)) and np.array_equal(a["inner_fold"], inner)):
                raise StateError(f"stage4.fold{k} was fitted on other rows or inner folds")
        else:
            a = {n: self._stored("fitting-side scores")[f"{self.arm}.{k}.R.inner.{n}"] for n in ("score", "u")}
        cut = P.class_cut(y, a["score"], P.stage4(self.config)["class_cuts"])
        calls = (a["score"] >= cut).astype(np.int8)
        return dict(cut=cut), dict(rows=EX._ids(F.index), inner_fold=inner, score=a["score"], u=a["u"], decision=calls), dict(
            self._issued(calls, cut, y), rows=len(F))

    def _own(self, k: int) -> Tuple[Dict[str, np.ndarray], float, Mapping[str, Any]]:
        """The Stage 4 of this experiment in a fold: its fitting-side scores and calls, its cut, and the fitted classifier or PR 47's record of it."""
        four, cut = f"stage4.fold{k}", f"class_cut.fold{k}"
        fitted = self.results.load_object(four, "classifier") if self.plan.folds[k] == FIT else P.pinned("step4a_locks")["sites"][self.arm][str(k)][
            "reference"]
        if cut in self.b.actions:
            return self.results.load_arrays(cut), self.results.load_object(cut, "cut"), fitted
        return self.results.load_arrays(four), fitted["cut"], fitted

    def _charged(self):
        """Step 4A's ledger with room for the fits of one step. It is asked how many there were (``fits``)."""
        from corrected_stage4 import step4a as S
        tree = dict(classifier_selection=_searched(self.config), **RELIABILITY)
        self.ledger = S.Ledger({self.arm: tree}, tree, float("inf"), 0.)
        return self.ledger

    def _estimate(self, k: int) -> EX.Result:
        """PR 47's reliability estimate for the calls of this experiment's own Stage 4, on the same fitting rows. Only a policy that orders the calls
        by it asks for one, and Stage 4 does not depend on it."""
        from corrected_stage4 import step4a as S
        (F, y, inner), (a, cut, fitted), ledger = self._fitting(k), self._own(k), self._charged()
        if not (np.array_equal(a["rows"], EX._ids(F.index)) and np.array_equal(a["inner_fold"], inner)):
            raise StateError(f"the Stage 4 calls of fold {k} are of other rows or inner folds")
        found = dict(params=fitted["params"], cut=cut, score=a["score"], u=a["u"], d=a["decision"])
        calls = P.lineage(self.arm, k, F, y, inner, found, ledger, P.stage4(self.config).get("candidate"))
        open_ = self.arm == "glass" or S.h3_screen(k, F, y, calls["outer"], calls["score"])["activated"]
        made, oof, models = S.fit_reliability(self.arm, k, F, y, inner, calls, ledger, open_)
        if oof is None:
            raise RuntimeError(f"the reliability estimate of fold {k} could not be fitted: {made.get('reason') or made['regions']['reason']}")
        return dict(reliability=models), dict(rows=a["rows"], eta=oof["primary"]["eta"]), dict(estimate=made["primary"], rows=len(F))

    def fits(self, name: str, kind: str, meter: EX.Meter) -> Dict[str, int]:
        """The model fits of a step so far, by PR 47's own ledgers. A fit counts from its start."""
        if group(name) == "stage4":
            of = lambda e: "stage4_fits" if e["component"] == "classifier_selection" else "reliability_fits"
            return dict(Counter(of(e) for e in self.ledger.events if e["charged"])) if self.ledger else {}
        found = G.measured(kind, meter.summary()) if name in self.b.graph.nodes else {}
        return {c: found[c] for c in PL.FITS if found.get(c)}

    # ------------------------------------------------------------------------------------------------ the decision policy
    def _learned(self, k: int) -> Dict[str, Any]:
        """The fitting side of a fold: the calls and scores a cut may be locked on. Labels only where the policy needs them."""
        out: Dict[str, Any] = dict(y=None)
        needs_labels = self.config.values("policy")["family"] in PL.LABELLED
        if self.plan.folds[k] != KEEP:
            a, cut, _ = self._own(k)
            out.update({n: a[n] for n in ("score", "u", "decision")}, cut=cut, eta=self.results.load_arrays(f"reliability.fold{k}")[
                "eta"] if self.plan.reliability else None)
            if needs_labels:
                out["y"] = self.pop.y.loc[a["rows"]].to_numpy(np.int8)
            return out
        a, at = self._stored("fitting-side scores"), f"{self.arm}.{k}."
        out.update({n: a[f"{at}R.inner.{n}"] for n in ("score", "u", "decision")}, eta=a[at + "oof.primary.eta"],
                   cut=P.pinned("step4a_locks")["sites"][self.arm][str(k)]["native"]["cut"])
        if needs_labels:
            out["y"] = self._fitting(k)[1]
        return out

    def _called(self, k: int) -> Dict[str, np.ndarray]:
        """The rows fold ``k`` kept out, with their Stage 4 score, native call and confidence. No label is read. The model of the fold scores
        them, or PR 47's stored calls are taken where neither the model nor the scores before it have changed."""
        from corrected_stage4 import step4a as S
        from selective5b import selective as F
        action, request, sealed = self.plan.folds[k], self.b.outer(k), P.pinned("step4a_locks")["sites"][self.arm][str(k)] if (
            self.plan.folds[k] != FIT) else None
        _, cut, fitted = self._own(k) if action != KEEP else (None, sealed["native"]["cut"], None)
        if action != FIT and request not in self.b.actions:
            a = self._stored("stored calls")
            at = a["fold"] == k
            n = lambda name: a[f"{self.arm}.{name}"][at]
            score = n("score")
            out = dict(rows=a["rows"][at], route=n("route").astype("<U9"), score=score, native=n("native"), margin=n("conf.margin"),
                       reliability=n("conf.reliability"))
            if action == KEEP:
                return out
            native = (score >= cut).astype(np.int8)                  # another class cut: other calls, margins and estimates, and the same scores
            return dict(out, native=native, margin=F.margin_confidence(score, cut), reliability=self._reliability(k, score, native, out["route"]))
        E = self._view(self._table(request))
        if action == FIT:
            model, rel = fitted["model"], None
        else:
            stored = self.sealed_stage4(k)
            model, rel = stored["reference"]["model"], stored["reliability"] if action == KEEP else None
        if self.arm == "glass":
            score, native, u, checks = S.formula_margin(S.pred.formula(model, E, False))
            H.need(not checks["vote_differs_from_margin"], f"fold {k}: the formula's vote and its margin disagree")
        else:
            u = score = S.n.MetaXGB([]).score(model, E).ranking.to_numpy(dtype=float)
            native = (score >= cut).astype(np.int8)
        route = E.route.to_numpy().astype("<U9")
        return dict(rows=EX._ids(E.index), route=route, score=score, native=native, margin=F.margin_confidence(u, cut),
                    reliability=self._reliability(k, u, native, route, rel))

    def _reliability(self, k: int, u: np.ndarray, native: np.ndarray, route: np.ndarray, rel: Optional[Mapping[str, Any]] = None) -> np.ndarray:
        """How reliable each call is, by the estimate ``rel`` or by the one this experiment made for its own calls. Without one nothing is known, and
        an estimate that was made for other calls is never shown."""
        from corrected_stage4 import step4a as S
        from selective5b import selective as F
        if rel is None and self.plan.reliability:
            rel = self.results.load_object(f"reliability.fold{k}", "reliability")
        return F.reliability_confidence(S.RR.predict(rel["control"], u, native, route, rel["regions"])["eta"]) if rel else np.full(len(u), np.nan)

    def sealed_stage4(self, k: int) -> Dict[str, Any]:
        """The Stage 4 models that Step 4A sealed for a fold, after checking the file they are in."""
        from corrected_stage4 import step4a
        file = PL.stage4_models()
        return self._once("fold models", lambda: step4a._models_read(R.check_file(file, self.stores).parent, file["sha256"]))[self.arm][k]

    def _policy(self, k: int) -> EX.Result:
        """The policy of a fold. First its cuts, on fitting rows or as PR 47 locked them. Then the final action of every row the fold kept out."""
        from selective5b import selective as F
        policy, how = self.config.values("policy"), self.plan.policy
        ordering, cuts, lock = policy.get("ordering", "margin"), {}, None
        if how == "lock":
            fit = self._learned(k)
            sure = F.margin_confidence(fit["u"], fit["cut"]) if ordering == "margin" else F.reliability_confidence(fit["eta"])
            lock = P.lock_policy(policy, calls=fit["decision"], confidence=sure, score=fit["score"], y=fit["y"])
            cuts = {n: v for n, v in lock.items() if n not in ("fitting", "unlocked")}
        elif how == "sealed cuts":
            cuts = P.registered_lock(self.arm, policy)["cuts"][str(k)]
        rows, record = self._called(k), dict(policy=policy, cuts=cuts, locked_on=dict(zip(
            (KEEP, "sealed cuts", "lock"), ("no cut: every row gets its native call", "the fitting rows of this fold, by PR 47",
                                            "the fitting rows of this fold")))[how], fitting=EX.jsonable(lock and lock["fitting"]))
        if lock and lock["unlocked"]:
            return {}, rows, dict(record, status="infeasible", reason=lock["unlocked"], rows=len(rows["rows"]))
        action = P.apply_policy(policy, cuts, calls=rows["native"], confidence=rows[ordering], score=rows["score"])
        named = {-1: "abstain", 0: "negative", 1: "positive"}
        return {}, dict(rows, action=action), dict(
            record, status="locked", rows=len(action), actions={named[v]: int((action == v).sum()) for v in named},
            native=dict(positive=int((rows["native"] == 1).sum()), negative=int((rows["native"] == 0).sum())),
            uncertain_at_stage2=int((rows["route"] == "uncertain").sum()), coverage=float((action != -1).mean()))

    # ------------------------------------------------------------------------------------------------ the only step that reads outer labels
    def _evaluation(self) -> EX.Result:
        """The measures of the locked configuration on the rows each fold kept out. The caller has entered it in the history before."""
        from selective5b import selective as F
        labels = lambda rows: self.pop.y.loc[rows].to_numpy(np.int8)
        if self.plan.scope == "context":
            request = self.b.reads[EVALUATION][0]
            a = self.results.load_arrays(request)
            return {}, {}, dict(what="Stages 1 to 3 on one block", stages=diagnostics(labels(a["rows"]), a))
        every = {n[-1]: self.results.load_arrays(n) for n in self.b.reads[EVALUATION]}
        parts = {k: a for k, a in every.items() if "action" in a}    # a fold without a cut has no action, and none is made up for it
        point = lambda y, a, native: {k: EX.jsonable(v) for k, v in F.point(y, a, native).items()}
        folds = {k: dict(policy=point(labels(a["rows"]), a["action"], a["native"]), native=point(labels(a["rows"]), a["native"], a["native"]))
                 for k, a in parts.items()}
        y, joined = np.concatenate([labels(a["rows"]) for a in parts.values()]), lambda c: np.concatenate([a[c] for a in parts.values()])
        pooled = dict(policy=point(y, joined("action"), joined("native")), native=point(y, joined("native"), joined("native")))
        return {}, {}, dict(what="the system on " + ("all five folds" if len(folds) == G.BLOCKS else f"fold {', '.join(folds)}"), folds=folds,
                            pooled=pooled if len(folds) == G.BLOCKS else None, infeasible=sorted(set(every) - set(parts)))


def diagnostics(y: np.ndarray, a: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    """How each of the first three stages does on one scored block. It says nothing about the cascade."""
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
    y, share = np.asarray(y).astype(int), lambda hit, of: float(hit.sum() / of.sum()) if of.any() else None

    def scored(score, flag, probability=None):
        flag = np.asarray(flag).astype(bool)
        out = dict(average_precision=float(average_precision_score(y, score)), roc_auc=float(roc_auc_score(y, score)),
                   precision_at_cut=share(flag & (y == 1), flag), recall_at_cut=share(flag & (y == 1), y == 1))
        return out if probability is None else dict(out, log_loss=float(log_loss(y, np.clip(probability, 1e-15, 1 - 1e-15))))
    route, routed = np.asarray(a["stage2_decision"]).astype(str), {}
    for name in ("pass1", "pass2", "uncertain"):
        at = route == name
        routed[name] = dict(rows=int(at.sum()), subscribers=int(y[at].sum()), subscriber_rate=share(at & (y == 1), at))
    return dict(rows=len(y), subscribers=int(y.sum()), stage1=scored(a["stage1_proba"], a["stage1_flag"], a["stage1_proba"]), stage2=routed,
                stage3=scored(a["stage3_raw"], a["stage3_flag"], a["stage3_calibrated"]))


def verdicts(evidence: Sequence[Mapping[str, Any]], effective, basis: Basis) -> Dict[str, Any]:
    """What both Stage 2 contracts say about the same router fits, by PR 38's own procedure, with every requirement a fit misses. Only the
    effective one decides. A fit that stopped under it left no router, so nobody can say what the other contract would have made of one."""
    from stage2_crossfit import evidence as E, runner
    with EX._quiet():
        registered = EX.load_callable(basis.settings)().stage2.contract
    same = registered.fingerprint() == effective.contract.fingerprint()

    def one(ev, contract) -> Dict[str, Any]:
        if "stop" in ev and contract.fingerprint() != effective.contract.fingerprint():
            return dict(status="not assessed", accepted=None, reasons=["the fit stopped under the contract that decides, so there is no router"])
        found = runner.fit_status(ev, dataclasses.replace(effective, contract=contract))
        missed = [] if found["accepted"] or "stop" in ev else [
            f"{r.key}: {r.outcome['invalid']}" for r in E.selection_records(ev, contract) if isinstance(r.outcome, Mapping) and "invalid" in r.outcome]
        return dict(status=found["status"], accepted=found["accepted"], reasons=missed or EX.jsonable(found["problems"]))

    def said(contract) -> Dict[str, Any]:
        fits = [one(ev, contract) for ev in evidence]
        return dict(contract_id=contract.contract_id, contract_version=contract.contract_version, fingerprint=contract.fingerprint(), fits=fits,
                    accepted=None if any(f["accepted"] is None for f in fits) else bool(fits) and all(f["accepted"] for f in fits))
    return dict(decides="registered" if same else "development", effective=said(effective.contract), registered=said(registered))


# =========================================================================== the worker
class Mismatch(StateError):
    """The worker did not load what the experiment was planned with."""


def _same_environment(planned: Mapping[str, Any]) -> None:
    from upstream_regeneration.records import environment
    here = environment()
    wrong = sorted(k for k in here if k != "executable" and here[k] != planned.get(k))
    if wrong:
        raise Mismatch(f"the worker runs in another environment than the one the experiment was planned in: {', '.join(wrong)} differ")


def work(folder: Path, say: Callable[[Mapping[str, Any]], None]) -> int:
    """Run the steps an attempt was started with, each in its order. 0: every step has its receipt. Another code: one step stopped, and its
    failure is recorded beside it."""
    path = Path(folder)
    start = H.Attempt(None, path).start
    H.need(start, f"{path.name} has no start record")
    basis, asked, stores = Basis(**start["basis"]), start["request"], R.Stores(Path(start["store"]))
    home = H.open_folder(path.parents[1], kind=basis.kind, stores=(stores.root,), create=False)
    attempt = H.Attempt(home, path)
    H.need(not attempt.closed.exists(), f"{path.name} has ended")
    attempt.store.reopen(check_environment=False)                     # the same code, file by file
    _same_environment(start["environment"])
    seen = V.current()
    wrong = V.setting_problems(seen)
    if wrong:
        raise Mismatch("the worker does not have the registered execution settings: " + "; ".join(wrong))
    receipt = None
    if basis == DEVELOPMENT:
        from . import gate
        say(dict(event="note", text="reading the state of the reproduction gate"))
        receipt = gate.receipt(start["configuration"]["arm"], stores=stores)
    config = WorkbenchConfig.load(path / "configuration.json")
    if config.identity != start["configuration"]["identity"]:
        raise Mismatch("the worker read another configuration than the one that was confirmed")
    plan = planned(config, basis, asked)
    pop = population(basis)
    b = Blueprint(plan, basis, pop)
    differ = [n for n, s in start["steps"].items() if b.digests.get(n) != s["contract_sha256"]]
    if b.specification["sha256"] != start["specification"]["sha256"] or differ:
        raise Mismatch("the worker's own specification is not the confirmed one" + (f" (first: {differ[0]})" if differ else ""))
    attempt.store.write("worker", dict(process=dict(pid=os.getpid(), python=seen["python"], packages=seen["packages"], settings=seen["settings"],
                                                    thread_pools=seen["thread_pools"], machine=seen["machine"]),
                                       settings=dict(provider=b.settings.provider, sha256=G.digest(b.settings.describe)), gate=receipt))
    places = _places(b, start, home, stores)
    run = Steps(b, pop, Results(places), stores)
    for name in start["todo"]:
        if name == EVALUATION:
            what = "stage diagnostics" if plan.scope == "context" else "policy"
            entry, new = home.score(
                attempt=attempt.id, execution=start["execution"], arm=config.arm, configuration=config.identity, what=what, results=G.digest(
                    {n: places[n].receipt for n in b.reads[EVALUATION]}), specification=start["specification"]["sha256"],
                folds=sorted(plan.folds) or [int(plan.contexts[0][-1])], policy=P.policy_name(config.values("policy")) if what == "policy" else None)
            say(dict(event="note", text=f"outer labels: {'entered' if new else 'already entered'} in the history as number {entry['seq']}"))
        done = _one(run, attempt, name, say)
        if done:
            return done
    return 0


def _places(b: Blueprint, start: Mapping[str, Any], home: H.Folder, stores: R.Stores) -> Dict[str, H.Result]:
    """Where the results lie that this attempt was given."""
    given = start["steps"]
    places = sealed_results([n for n in b.plan.parents if n in b.graph.nodes and b.plan.nodes[n] == KEEP], b.plan.parents, stores) if (
        b.plan.parents) else {}
    for name, s in given.items():
        if s["source"] not in ("to do", "sealed"):
            at = H.Attempt(home, home.attempts_at / s["source"])
            places[name] = H.Result(at.store, s["contract_sha256"], s["receipt"], s["source"])
    return places


def _one(run: Steps, attempt: H.Attempt, name: str, say) -> int:
    """One step: its attempt, its work under PR 47's meter, and its receipt. It reports every fit, so that a step which never ends is counted too."""
    from threadpoolctl import threadpool_limits
    b, store = run.b, attempt.store
    digest, owed = b.digests[name], b.expected(name)
    kind = b.graph.nodes[name].kind if name in b.graph.nodes else "request" if name in b.graph.requests else name.split(".")[0]
    goal, said, run.ledger = sum(low for low, _ in owed.values()), [{}], None

    def progress(meter, category):
        now = run.fits(name, kind, meter)
        if now != said[0]:
            said[0] = now
            say(dict(event="progress", step=name, done=sum(now.values()), of=goal, fits=now, seconds=round(perf_counter() - t0, 1)))
    say(dict(event="started", step=name, fits=goal))
    n, t0 = store.begin(name, b.contracts[name], digest, worker=f"pid {os.getpid()}"), perf_counter()
    parents = {p: run.results.places[p].receipt if p in run.results.places else b.digests[p] for p in b.reads[name]}
    meter = EX.Meter(listener=progress)
    failed = lambda cause, error, **more: store.fail(name, n, cause=cause, error=error, record=dict(more, fits=run.fits(name, kind, meter)))
    try:
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(1), meter:
            warnings.simplefilter("always")
            objects, arrays, record = run.run(name)
        summary, fits = meter.summary(), run.fits(name, kind, meter)
        planned = {c: owed.get(c, (0, 0)) for c in {*owed, *fits}}
        outside = {c: [low, high, fits.get(c, 0)] for c, (low, high) in planned.items() if not low <= fits.get(c, 0) <= high}
        record = dict(record, made_by=attempt.id, kind=kind, action=b.actions[name], parents=parents, fits=fits, owed_fits={
            c: list(v) for c, v in owed.items()}, fits_outside_the_plan=outside, seconds=round(perf_counter() - t0, 3),
            peak_memory_bytes=EX.peak_memory_bytes(), meter=summary, warnings=dict(count=len(caught), distinct=sorted({
                f"{w.category.__name__}: {w.message}" for w in caught})[:40]))
        store.complete(name, n, digest, objects=objects, arrays=arrays, record=EX.jsonable(record))
    except EX.NotAccepted as exc:
        evidence = exc.evidence or []
        failed("not_accepted", str(exc), evidence=evidence, stage2_contract=verdicts(evidence, b.settings.stage2, b.basis))
        return _stopped(say, name, "not_accepted", str(exc), 3)
    except StateError as exc:
        failed("lineage", str(exc))
        return _stopped(say, name, "lineage", str(exc), 4)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        failed("exception", error, traceback=traceback.format_exc()[-6000:])
        return _stopped(say, name, "exception", error, 2)
    receipt = store.verify(name, digest)
    run.results.places[name] = H.Result(store, digest, receipt["content_sha256"], attempt.id)
    say(dict(event="finished", step=name, fits=fits, seconds=record["seconds"], outside=outside))
    return 0


def _stopped(say, name: str, cause: str, error: str, code: int) -> int:
    say(dict(event="stopped", step=name, cause=cause, error=error[:2000]))
    return code


def _gone(parent: int, born: Optional[float], closed: Path, psutil, windows: bool) -> bool:
    """Whether the process that started this worker has closed the attempt or is gone. An ordinary end, Ctrl+C and a notebook's stop button close it.
    A process that is killed, or whose console is closed, closes nothing and can only be missed. On Windows that takes psutil. Without it this says
    no, and the worker goes on until its last step is done."""
    if closed.exists():
        return True
    if not windows:                                                  # a process gets another parent when its own has ended
        return os.getppid() != parent
    if psutil is None:                                               # the parent is Python's launcher there, so its number says nothing
        return False
    try:
        return abs(psutil.Process(parent).create_time() - born) > 1 if born else not psutil.pid_exists(parent)
    except psutil.Error:
        return True


def unwatched() -> bool:
    """Whether a worker here could not see that the process which started it was killed: Windows without psutil."""
    return os.name == "nt" and importlib.util.find_spec("psutil") is None


def _outlive(parent: int, born: Optional[float], closed: Path) -> None:
    """Ends this worker soon after ``_gone`` says that nobody waits for it any more. What it has started, such as a solver, is only found with
    psutil. Without it a solver that runs at that moment goes on to the end of its solve. An interrupted run does not depend on this:
    ``experiments._end`` ends the worker with everything it has started."""
    try:
        import psutil
    except ImportError:
        psutil = None
    while not _gone(parent, born, closed, psutil, os.name == "nt"):
        time.sleep(2)
    if psutil is not None:
        for child in psutil.Process().children(recursive=True):
            try:
                child.kill()
            except psutil.Error:
                pass
    os._exit(9)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``ATTEMPT_FOLDER PARENT_PID PARENT_BIRTH``. What it says goes to its log, one JSON object per line."""
    folder, parent, born = (argv or sys.argv[1:])[:3]
    EX.own_process_group()
    threading.Thread(target=_outlive, args=(int(parent), float(born) or None, H.Attempt(None, Path(folder)).closed), daemon=True).start()
    log = sys.stdout                                                 # PR 47's runners silence the name while they fit, and not this object
    say = lambda event: print(json.dumps(event), file=log, flush=True)
    try:
        return work(Path(folder), say)
    except (StateError, H.ExperimentError, M.ManifestError, R.AccessError, PL.ConfigurationError) as exc:
        return _stopped(say, "", "lineage", f"{type(exc).__name__}: {exc}", 4)
    except Exception as exc:
        traceback.print_exc()
        return _stopped(say, "", "exception", f"{type(exc).__name__}: {exc}", 2)
