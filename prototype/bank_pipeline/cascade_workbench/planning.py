"""The plan of a configuration: what can be reused, what has to be learned again, and what is known about the time.

``resolve`` walks PR 47's own partition graph (``corrected_cascade.graph``), node by node. A node is refitted when a setting its procedure
reads has changed, or when something it reads was refitted. Everything else keeps its sealed result. The graph is not copied. A
configuration can only take two kinds of edges out of it:

* a fixed Stage 3 design or weighting. The Stage 3 choice is the only thing in Stage 3 that reads Stages 1 and 2, so a fixed one reads
  neither;
* a bypassed Stage 2. No router is fitted, and every row is marked uncertain.

Both together are an experiment of their own (``experiment``). The Stage 2 bypass lets PR 47's procedure choose Stage 3 again, on rows that
are all uncertain, and fits every Stage 3 model again. With the choice fixed, a Stage 3 model is a function of the block, the settings and
that choice. A sealed model with the same three is the same model, so it is reused, and only Stage 4 has to learn that the router is gone.

A result needs more than one context. PR 47 trains Stage 4 of fold k on rows scored by the four pair contexts that leave out k and the
row's own block, and scores fold k with ``outer_k``. The scopes keep these apart:

* ``context``: one fitting context. Stage 1 to 3 diagnostics, never a result of the system;
* ``fold``: one fold with its five contexts. A development result of the system for that fold;
* ``development``: all 15 contexts and five folds. A pooled development result;
* ``full_population``: what a bundle for new rows would need. PR 49 fits none.

``again`` asks for work that a sealed result would make unnecessary (``AGAIN``): to score the rows again with the sealed models, to fit one
stage again, or to learn everything from the raw rows.

A plan states what the sealed records say can be reused. Whether the files are here is a separate question, which ``check`` answers by
hashing them. Planning runs nothing, writes nothing and needs no gate."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from . import manifest as M
from . import procedures as P
from . import schema as S
from .configuration import BYPASS, DESIGN, HISTORICAL, WorkbenchConfig
from .schema import ConfigurationError
from .views import Report, bullets, counted, duration, listed, short, table

#: What happens to a node, a scoring request, the Stage 4 fit of a fold, or the policy.
KEEP, FIT, DECIDE, SCORE, UNUSED = "reuse", "refit", "decide again", "score again", "not used"
SCOPES = ("development", "fold", "context", "full_population")
#: What can be computed again although a sealed result exists.
AGAIN = MappingProxyType(dict(
    scores="the sealed models score their rows again. Nothing is fitted",
    **{f"stage{n}": f"Stage {n} is fitted again, and everything after it" for n in (1, 2, 3, 4)},
    everything="everything is learned again from the raw rows. No sealed result is read"))
PLAN = "pr49.planned_specification/1"
#: Each arm's Stage 3 choice and router cross-fit, and the setting that fixes the choice.
CHOICE = MappingProxyType(dict(glass=("ebm_lock", "glass_crossfit", "interactions"), opaque=("xgb_lock", "rf_crossfit", "weighting")))
#: The trainer calls worth naming, from the ledger of PR 47's graph.
FITS = MappingProxyType(dict(lr_fits="logistic regression", mlp_fits="neural network", glass_fits="rule router", ranker_forests="ranking forest",
                             rf_forests="random forest", ebm_fits="EBM", xgb_fits="XGBoost"))
TIMES4 = "step4a_runtime_locks"
#: The experiments that could be taken for one another (``experiment``).
BYPASS_ALONE, BYPASS_AND_FIXED, FIXED_CHOICE = "stage2_bypass", "stage2_bypass_with_fixed_stage3", "fixed_stage3"


# =========================================================================== the sealed records a plan reads
def seal() -> Dict[str, Any]:
    """PR 47's stream seal: every node with its receipt, its recorded time and its Stage 3 decision. Read now, against its pinned digest."""
    return P.pinned("step3b_streams")


def solver() -> str:
    """The SHA-256 of the CBC program that PR 47 solved its rule searches with, from a record that its registered design pins."""
    from corrected_cascade import design, glass_continuation
    from feature_research import research_records as records
    with M._sealed():
        found = records.read_run_record(design.CONTINUATION["run_id"], glass_continuation.RECORD, root=M.BANK / M.PR47)
        M.require(found["content_sha256"] == design.CONTINUATION["content_sha256"], "the record that names PR 47's solver is not the registered one")
    return found["node_environment"]["cbc_sha256"]


def stage4_seconds(arm: str) -> Dict[int, float]:
    """What the four-stage classifier took in each fold. The run record authenticates itself, and no registration pins it: it gives times,
    nothing else."""
    from feature_research import research_records as records
    run, out = P.pinned("step4a_locks")["run"]["run_id"], Counter()
    with M._sealed():
        for e in records.read_run_record(run, TIMES4, root=M.BANK / M.PR47)["events"]:
            if e["arm"] == arm and e["key"].startswith("R."):
                out[e["site"]] += e["seconds"] or 0.
    return dict(out)


def _graph():
    from corrected_cascade import graph as G
    return G.build("excluded_block")


# =========================================================================== which node needs what
@dataclass(frozen=True)
class Plan(S.ReadOnly):
    """What an execution engine needs to know. ``nodes`` and ``requests`` hold everything the scope still needs with its action, ``folds`` the
    Stage 4 fit of each fold, and ``parents`` the receipt of every sealed result that is read. ``files`` are the archives beside them."""
    config: WorkbenchConfig
    scope: str
    contexts: Tuple[str, ...]
    folds: Mapping[int, str]
    policy: str
    nodes: Mapping[str, str] = field(default_factory=dict)
    requests: Mapping[str, str] = field(default_factory=dict)
    parents: Mapping[str, str] = field(default_factory=dict)
    files: Tuple[Mapping[str, Any], ...] = ()
    changed: Tuple[S.Setting, ...] = ()
    fixed: Optional[str] = None                                      # the one Stage 3 design or weighting, if the configuration sets it
    reliability: bool = False                                        # whether the policy needs new reliability estimates
    final: bool = False                                              # full population: whether the frozen bundle no longer fits
    work: Mapping[str, int] = field(default_factory=dict)            # PR 47's ledger of the refitted nodes, plus the Stage 4 fits
    seconds: Mapping[str, float] = field(default_factory=dict)
    recovered: Tuple[str, ...] = ()
    population: Mapping[str, Any] = field(default_factory=dict)
    contract: Mapping[str, Any] = field(default_factory=dict)        # who accepts a router fit (``procedures.acceptance``)
    again: Tuple[str, ...] = ()                                      # what is computed again although a sealed result exists

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if isinstance(value, (Mapping, tuple)):
                object.__setattr__(self, name, S.frozen(value))

    @property
    def needs_fit(self) -> bool:
        return self.final or self.reliability or FIT in self.nodes.values() or FIT in self.folds.values()

    @property
    def mode(self) -> str:
        """The strongest thing the whole plan does, in the words that ``experiments.MODES`` explains. A run of a part of it can do less."""
        return "training" if self.needs_fit else "inference" if SCORE in self.requests.values() else "replay" if (
            self.policy != KEEP or DECIDE in self.folds.values()) else "inspection"

    @property
    def unknown_time(self) -> List[str]:
        """The changed settings that can make a fit of this plan longer or shorter than the recorded one."""
        busy = {_stage_of(self.config.arm, n) for n in self.at(FIT)} | ({"stage4"} if FIT in self.folds.values() else set())
        return [x.path for x in self.changed if x.effort and x.section in busy]

    def at(self, action: str, kinds: Sequence[str] = ()) -> List[str]:
        return [n for n, a in self.nodes.items() if a == action and (not kinds or n.split(".")[1] in kinds)]

    def specification(self) -> Dict[str, Any]:
        """The part of an execution specification that is known before anything runs. Code, environment and time come with an attempt, so
        ``plan_sha256`` names a plan and not yet an execution. It keeps the registered and the effective Stage 2 contract, and says which
        experiment this is, so that no record of an attempt has to work either out again."""
        from corrected_cascade import graph as G
        from corrected_stage4 import step4a
        work = {**self.nodes, **self.requests, **{f"stage4.fold{k}": a for k, a in self.folds.items()}, "policy": self.policy}
        this = experiment(self.config)
        return _specification(
            self.config, self.mode, self.scope, experiment=this["name"], stage3_choice=this["stage3_choice"], stage2_contract={
                k: self.contract[k] for k in ("registered", "effective")}, contexts=list(self.contexts), folds=sorted(self.folds),
            population=self.population, partition=dict(design="excluded_block", fingerprint=G.FOLD_FINGERPRINT),
            seeds=dict(outer=G.OUTER_SEED, **step4a.SEEDS), work={n: a for n, a in work.items() if a != KEEP},
            parents=dict(self.parents, **{f["name"]: f["sha256"] for f in self.files}))


def _specification(config: WorkbenchConfig, mode: str, scope: str, **body) -> Dict[str, Any]:
    body = S.plain(dict(format=PLAN, configuration=config.identity, mode=mode, scope=scope, **body))
    return dict(body, plan_sha256=plan_digest(body), completed_by_an_attempt=["code", "environment"])


def plan_digest(body: Mapping[str, Any]) -> str:
    """The digest of a whole plan. ``content_digest`` passes over the top-level names that a run record fills in by itself, such as ``seeds`` and
    ``format``. A plan's own seeds are part of what is planned, so the plan is digested one level down."""
    from feature_research.research_records import content_digest
    return content_digest(dict(plan=body))


def changes(config: WorkbenchConfig) -> List[S.Setting]:
    """The settings that differ from the reference and are read here. One that is no longer read costs nothing: what switched it off does."""
    values = config.values()
    return [x for x in config.differences() if x.name in values[x.section]]


def fixed_choice(config: WorkbenchConfig) -> Optional[str]:
    """The one Stage 3 design or weighting of this configuration, or None where PR 47's rule chooses."""
    value = config.values("stage3")[CHOICE[config.arm][2]]
    return None if value == "selected" else value


def experiment(config: WorkbenchConfig) -> Dict[str, Optional[str]]:
    """Which experiment a configuration is, where two could be taken for one another. ``name`` and ``stage3_choice`` go into every
    specification, and ``what`` says it to a reader (None where there is nothing to tell apart)."""
    fixed, bypass = fixed_choice(config), config.architecture == BYPASS
    name = BYPASS_AND_FIXED if bypass and fixed else BYPASS_ALONE if bypass else FIXED_CHOICE if fixed else "four_stage"
    return dict(name=name, stage3_choice=f"fixed by the configuration: {fixed}" if fixed else "registered procedure of PR 47", what={
        BYPASS_ALONE: "Stage 2 bypass. PR 47's registered procedure chooses Stage 3 again, with every row uncertain",
        BYPASS_AND_FIXED: f"Stage 2 bypass combined with a fixed Stage 3 choice, {fixed}. Not the Stage 2 bypass on its own, in which PR 47's "
                          "registered procedure chooses Stage 3 again",
        FIXED_CHOICE: f"fixed Stage 3 choice, {fixed} in every context. PR 47's registered procedure chooses for each context on its fitting rows"
    }.get(name))


def _reads(config: WorkbenchConfig, graph) -> Dict[str, Tuple[str, ...]]:
    """What every node and request of the arm reads under this configuration: PR 47's edges, without those a fixed choice makes idle."""
    from corrected_cascade import graph as G
    lock, crossfit, _ = CHOICE[config.arm]
    idle = (G.REQUEST_PRODUCERS[config.arm][0], crossfit) if fixed_choice(config) else ()
    out = {n.name: tuple(p for p in n.parents if n.kind != lock or p.split(".")[1] not in idle) for n in graph.nodes.values()
           if n.arm in (None, config.arm)}
    return dict(out, **{r.name: r.parents for r in graph.requests.values() if r.arm == config.arm})


def _actions(config: WorkbenchConfig, graph, sealed: Mapping[str, Any], reads: Mapping[str, Tuple[str, ...]],
             again: Sequence[str] = ()) -> Dict[str, str]:
    """The action of every node and request of the arm, parents first."""
    from corrected_cascade import graph as G
    fixed, (lock, crossfit, choice) = fixed_choice(config), CHOICE[config.arm]
    off = (crossfit, G.REQUEST_PRODUCERS[config.arm][1]) if config.architecture == BYPASS else ()
    own = {k for x in changes(config) if x.section in ("stage1", "stage2", "stage3") and x.name != choice for k in x.kinds}
    own |= {k for s in again if s in ("stage1", "stage2", "stage3") for k in S.CATALOGUE[config.arm][s][0].kinds}
    out: Dict[str, str] = {}
    for n in graph.nodes.values():
        if n.name not in reads:
            continue
        above = {out[p] for p in reads[n.name]}
        if n.kind in off:
            out[n.name] = UNUSED
        elif "everything" in again or n.kind in own or above & {FIT, DECIDE, UNUSED}:
            out[n.name] = FIT
        elif n.kind == lock and fixed and sealed[n.name]["lock"]["lock"] != fixed:
            out[n.name] = DECIDE
        else:
            out[n.name] = KEEP
    for r in graph.requests.values():
        if r.name in reads:
            out[r.name] = SCORE if any(out[p] in (FIT, UNUSED) for p in r.parents) else KEEP
    return out


def _stage_of(arm: str, node: str) -> str:
    kind = node.split(".")[1]
    return next((s for s in ("stage1", "stage2", "stage3") if kind in S.CATALOGUE[arm][s][0].kinds), "shared")


def follows(config: WorkbenchConfig, section: str) -> List[str]:
    """The stages that are learned again when a setting of this one changes, from the edges this configuration uses."""
    if section in ("stage4", "policy"):
        return [section]
    graph = _graph()
    reads, after = _reads(config, graph), {f"outer_0.{k}" for k in S.CATALOGUE[config.arm][section][0].kinds}
    for n in graph.nodes:                                            # parents come first
        if after & set(reads.get(n, ())):
            after.add(n)
    return [s for s in ("stage1", "stage2", "stage3") if any(_stage_of(config.arm, n) == s for n in after)] + ["stage4"]


def without_router(config: WorkbenchConfig) -> List[str]:
    """The stages that are learned again because Stage 2 is left out: those that read it under this configuration."""
    return [s for s in follows(config, "stage2") if s != "stage2"]


def resolve(config: WorkbenchConfig, scope: str = "development", *, fold: Optional[int] = None, context: Optional[str] = None,
            again: Sequence[str] = ()) -> Plan:
    """The plan of a four-stage or bypass configuration (module docstring)."""
    from corrected_cascade import graph as G
    if config.architecture in (DESIGN, HISTORICAL):
        raise ConfigurationError(f"{config.title}: it has no nodes in the PR 47 graph, so there is nothing to resolve")
    arm, graph, record, diff = config.arm, _graph(), seal(), changes(config)
    scope, contexts, folds = _scope(graph, scope, fold, context)
    again = _again(config, scope, again)
    sealed, fixed, reads = record["nodes"], fixed_choice(config), _reads(config, graph)
    action = _actions(config, graph, sealed, reads, again)
    four = {x.use for x in diff if x.section == "stage4"} | {"refit" for a in again if a in ("stage4", "everything")}
    feeds = {k: [*graph.stage4["folds"][k]["fit"][arm], graph.stage4["folds"][k]["outer"][arm]] for k in folds}
    sites = {k: FIT if "refit" in four or any(action[r] == SCORE for r in feeds[k]) else DECIDE if "policy" in four else KEEP for k in folds}
    # what the scope asks for: the streams of every Stage 4 fit that runs, or the outputs of the one context
    goals, final = [r for k in folds if sites[k] == FIT for r in feeds[k]], False
    if "scores" in again:                                            # the models stay as they are, so nothing after them is fitted again
        goals += [feeds[k][-1] for k in folds if sites[k] != FIT]
        action.update({r: SCORE for r in ([f for k in folds for f in feeds[k][-1:]] if scope != "context" else [
            r.name for r in graph.requests.values() if r.arm == arm and r.context == contexts[0]])})
    if scope == "context":
        goals = [r.name for r in graph.requests.values() if r.arm == arm and r.context == contexts[0]] or [
            f"{contexts[0]}.{k}" for k in G.REQUEST_PRODUCERS[arm]]
    if scope == "full_population":
        goals = [*graph.stage4["final"]["fit"][arm], *graph.stage4["final"]["deployment"][arm]]
        final = bool(four) or any(action[g] != KEEP for g in goals)
        goals = goals if final else []
    nodes, requests, parents, todo = {}, {}, {}, list(goals)
    while todo:
        n = todo.pop()
        mine = requests if n in graph.requests else nodes
        if n in mine:
            continue
        mine[n] = action[n]
        if action[n] in (KEEP, DECIDE):                              # a decision is taken again on what the sealed lock already holds
            parents[n] = sealed[n]["receipt_sha256"]
        elif action[n] != UNUSED:
            todo += reads[n]
    ordered = lambda names: {n: names[n] for n in graph.order() if n in names}
    nodes, requests = ordered(nodes), ordered(requests)
    policy, moved = config.values("policy"), any(a != KEEP for a in sites.values())
    lock = KEEP if policy["family"] == "native" or not folds else "lock" if moved or P.registered_lock(arm, policy) is None else "sealed cuts"
    work, seconds = _ledger(config, nodes, requests, sites, sealed, fixed)
    return Plan(
        config, scope, contexts, sites, lock, nodes, requests, ordered(parents), _archives(config, sites, requests, lock), tuple(diff), fixed,
        policy.get("ordering") == "reliability" and moved, final, work, seconds, tuple(
            n for n in nodes if nodes[n] == FIT and sealed[n]["provenance"] == "recovered" and _stage_of(arm, n) == "stage2"),
        record["plan"]["population"], P.acceptance(config), again)


def _again(config: WorkbenchConfig, scope: str, asked: Union[str, Sequence[str]]) -> Tuple[str, ...]:
    """What to compute again, in the order of ``AGAIN``. ``"stage3"``, ``["stage1", "stage3"]`` and ``"everything"`` are all accepted."""
    asked = list(asked) if isinstance(asked, (list, tuple, set, frozenset)) else [asked]
    unknown = [a for a in asked if not isinstance(a, str) or a not in AGAIN]
    if unknown:
        raise ConfigurationError(f"again = {listed(map(repr, unknown))}: unknown. Known: {', '.join(AGAIN)}")
    if "stage2" in asked and config.architecture == BYPASS:
        raise ConfigurationError("again = 'stage2': Stage 2 is bypassed, so there is no router to fit")
    if "stage4" in asked and scope == "context":
        raise ConfigurationError("again = 'stage4': one context has no Stage 4. Plan a fold")
    if asked and scope == "full_population":
        raise ConfigurationError("again: PR 49 fits no full-population bundle")
    if "everything" in asked and len(asked) > 1:
        raise ConfigurationError("again = 'everything' already covers the others")
    return tuple(a for a in AGAIN if a in asked)


def _scope(graph, scope: str, fold: Optional[int], context: Optional[str]) -> Tuple[str, Tuple[str, ...], List[int]]:
    """The scope a request means, its contexts, and the folds whose Stage 4 it includes."""
    from corrected_cascade import graph as G
    if scope not in SCOPES:
        raise ConfigurationError(f"scope = {scope!r}: unknown. Known: {', '.join(SCOPES)}")
    if scope == "development" and (fold is not None) + (context is not None) == 1:
        scope = "fold" if fold is not None else "context"
    if (fold is not None) != (scope == "fold") or (context is not None) != (scope == "context"):
        raise ConfigurationError('give fold=0 to 4 for one fold, or context="outer_0" for one context, and neither for the other scopes')
    if scope == "context":
        if context not in graph.contexts:
            raise ConfigurationError(f"context = {context!r}: unknown. Known: {', '.join(graph.contexts)}")
        return scope, (context,), []
    if scope == "fold" and (isinstance(fold, bool) or fold not in range(G.BLOCKS)):
        raise ConfigurationError(f"fold = {fold!r}: use one outer fold, 0 to {G.BLOCKS - 1}")
    if scope == "full_population":
        return scope, tuple(c for c in graph.contexts if not c.startswith("pair_")), []
    folds = [int(fold)] if scope == "fold" else list(range(G.BLOCKS))
    used = {r.split(".")[0] for k in folds for r in (*graph.stage4["folds"][k]["fit"]["glass"], graph.stage4["folds"][k]["outer"]["glass"])}
    return scope, tuple(c for c in graph.contexts if c in used), folds


def options_compared(arm: str) -> int:
    """How many designs or weightings PR 47's Stage 3 rule compares. A fixed choice fits one of them."""
    return len(S.editable(arm)[f"stage3.{CHOICE[arm][2]}"].domain.choices) - 1


def _ledger(config: WorkbenchConfig, nodes, requests, sites, sealed, fixed) -> Tuple[Dict[str, int], Dict[str, float]]:
    """How much work the plan is: PR 47's count of trainer calls for the refitted nodes, and the seconds it recorded for them."""
    from corrected_cascade import graph as G
    arm, work, seconds = config.arm, Counter(), Counter()
    options = options_compared(arm)
    for n in nodes:
        if nodes[n] == FIT:
            kind = n.split(".")[1]
            share = options if fixed and kind == CHOICE[arm][0] else 1   # a fixed choice fits one of the options the rule compares
            for part, counts in G.expand(kind).items():
                work.update({k if part == "fixed" else f"{k}_at_most": v // share for k, v in counts.items()})
            seconds[_stage_of(arm, n)] += sealed[n]["seconds"]
    for n in requests:
        if requests[n] == SCORE:
            work.update(G.expand("request")["fixed"])
            seconds["scoring"] += sealed[n]["seconds"]
    again = [k for k, a in sites.items() if a == FIT]
    if again:
        work["stage4_fits"] = len(again) * (4 if arm == "glass" else 3 * len(config.values("stage4")["proposals"]) + 1)
        four = stage4_seconds(arm)
        seconds["stage4"] = sum(four[k] for k in again)
    return {k: v for k, v in work.items() if v}, {k: round(v, 3) for k, v in seconds.items()}


def _file(name: str, record: str, folder: Mapping[str, Any], archive: Mapping[str, Any], sha256: str, **more) -> Dict[str, Any]:
    """A stored file beside the nodes, with the digest that a pinned PR 47 record gives it."""
    return dict(name=name, path=f"{M.PR47}{folder['run']['run_id']}/{archive['file']}", bytes=None, sha256=sha256, pinned_by=record, **more)


def stage4_models() -> Dict[str, Any]:
    """The Stage 4 models of all folds and both arms, which Step 4A keeps in one file."""
    r = P.pinned("step4a_locks")
    return _file("Stage 4 fold models", "step4a_locks", r, r["archives"]["models"], r["archives"]["models"]["sha256"])


#: The policy families whose cuts are locked with the fitting labels. Their rows are named by the sealed streams alone.
LABELLED = ("coverage_split", "joint", "recall_target")


def _archives(config: WorkbenchConfig, sites, requests, lock: str) -> Tuple[Mapping[str, Any], ...]:
    """The stored files a plan reads beside the nodes: the sealed streams, the stored outer calls, the fitting-side scores that a new cut is
    locked on, and the sealed Stage 4 models if they score rows again. Each with the digest a pinned PR 47 record gives it."""
    kept = {KEEP, DECIDE} & set(sites.values())
    labels = DECIDE in sites.values() or (lock == "lock" and kept and config.values("policy")["family"] in LABELLED)
    rescored = kept and any(requests.get(f"outer_{k}.{config.arm}.score_b{k}") == SCORE for k, a in sites.items() if a != FIT)
    out = []
    if KEEP in requests.values() or labels:
        r = seal()
        out.append(_file("sealed streams", "step3b_streams", r, r["archive"], r["archive"]["sha256"]))
    if kept:
        r = P.pinned("step5b_evaluation")
        out.append(_file("stored calls", "step5b_evaluation", r, r["archive"], r["archive"]["sha256"]))
    if DECIDE in sites.values() or (lock == "lock" and KEEP in sites.values()):
        r = P.pinned("step4a_locks")
        inner = r["archives"]["inner"]                               # the record pins the arrays of this archive one by one, not its bytes
        out.append(_file("fitting-side scores", "step4a_locks", r, inner, r["content_sha256"], arrays=inner["arrays"]))
    return tuple([*out, stage4_models()] if rescored else out)


# =========================================================================== are the files here?
def availability(plan: Plan, stores=None) -> Dict[str, Any]:
    """Every sealed result the plan would read, hashed now. ``verified``: every byte is the registered one. ``missing``: not in this store.
    ``refused``: it is here, and it is not what was registered."""
    from corrected_cascade import recovery
    from . import reference as R
    stores, run, out = stores or R.Stores.find(), seal()["run"]["run_id"], dict(verified=[], missing=[], refused={})
    contracts, authorized = _contracts(run)
    store = recovery.RecoveryStore(stores.path(M.PR47), run, authorized)
    for name in plan.nodes:
        if name not in plan.parents:
            continue
        if not store.receipt_path(name).is_file() or not store.node_dir(name).is_dir():
            out["missing"].append(name)
            continue
        try:
            found = store.verify(name, contracts[name])
            M.require(found["content_sha256"] == plan.parents[name], "its receipt is not the sealed one")
            out["verified"].append(name)
        except Exception as exc:                                    # one altered file never hides the next
            out["refused"][name] = f"{type(exc).__name__}: {exc}"
    _hash(S.plain(plan.files), stores, out)
    return _verdict(out, stores)


def _contracts(run: str) -> Tuple[Dict[str, str], Sequence[str]]:
    """The contract digest of every node of the accepted run, and the nodes its recovery completed."""
    from corrected_cascade import recovery
    from feature_research import research_records as records
    with M._sealed():
        contracts = dict(records.read_run_record(run, "plan", root=M.BANK / M.PR47)["contracts"])
        more = recovery.read_plan(M.BANK / M.PR47, run)
    return (dict(contracts, **more["contracts"]), more["authorized"]) if more else (contracts, ())


def _hash(files, stores, out) -> None:
    from corrected_stage4 import step4a
    from . import reference as R
    for a in files:
        try:
            if "arrays" in a:
                path = stores.path(a["path"])
                if not path.is_file():
                    raise R.MissingArtifact(f"{a['path']} is not in the store")
                step4a._arrays_read(path.parent, path.name, a["arrays"])
            else:
                R.check_file(a, stores)
            out["verified"].append(a["name"])
        except R.MissingArtifact:
            out["missing"].append(a["name"])
        except Exception as exc:
            out["refused"][a["name"]] = f"{type(exc).__name__}: {exc}"


def _verdict(out, stores) -> Dict[str, Any]:
    return dict(out, store=str(stores.root), status="refused" if out["refused"] else "missing" if out["missing"] else "verified")


def _gate(arm: str, stores) -> Dict[str, Any]:
    """The state of the reproduction gate, for information. A plan never depends on it."""
    from . import gate as G
    from . import reference as R
    try:
        s = G.state(arm, stores=stores or R.Stores.find())
        return dict(state=s["state"], reasons=s["reasons"][:3], accepted_evidence=G.EVIDENCE in s["permits"])
    except Exception as exc:                                        # a plan is shown whatever the gate says
        return dict(state="unreadable", reasons=[f"{type(exc).__name__}: {exc}"], accepted_evidence=False)


# =========================================================================== showing it
def plan(config: WorkbenchConfig, scope: str = "development", *, fold: Optional[int] = None, context: Optional[str] = None, check: bool = False,
         detail: bool = False, stores=None, again: Sequence[str] = ()) -> Report:
    """The preview of a configuration (``WorkbenchConfig.preview``)."""
    if config.architecture in (DESIGN, HISTORICAL):
        if again:
            raise ConfigurationError(f"{config.title}: nothing of it can be computed again here")
        return _finished(config, scope, fold, context, check, stores)
    p, this = resolve(config, scope, fold=fold, context=context, again=again), experiment(config)
    rows, notes = _rows(p), _notes(p)
    lines = [f"Plan for {config.title}, {_said(p)}", "", table(headed(p)), "", table(rows), "", table(_costs(p))]
    found = gate = None
    if check:
        found, gate = availability(p, stores), _gate(config.arm, stores)
        lines += ["", table(_checked(found, gate))]
    if notes:
        lines += ["", *bullets(notes)]
    if detail:
        lines += ["", *_details(p)]
    lines += ["", _closing(check)]
    data = dict(configuration=_configuration(config, p.changed),
                experiment={k: this[k] for k in ("name", "stage3_choice")}, stage2_contract=p.contract,
                scope=p.scope, offered=p.scope != "full_population", mode=p.mode, contexts=list(p.contexts), stages=dict(rows),
                folds={str(k): a for k, a in p.folds.items()}, nodes=dict(p.nodes), requests=dict(p.requests), policy=p.policy,
                actions={} if p.scope == "context" else P.actions(config.values("policy")),
                fit_authorization="required" if p.needs_fit else "not required", work=dict(p.work), recorded_seconds=dict(p.seconds),
                time_unknown_because=p.unknown_time, again=list(p.again), notes=notes, availability=found, gate=gate,
                specification=p.specification() if p.scope != "full_population" else None)
    return Report("\n".join(lines), data)


def headed(p: Plan) -> List[Tuple[str, str]]:
    """What a plan is about: the architecture, the kind of experiment, what was changed and what is computed again."""
    this = experiment(p.config)
    return [("Architecture", p.config.architecture), *([("Experiment", this["what"])] if this["what"] else []), ("Starts from", p.config.base),
            ("Changed", _changed(p.config)), *([("Again", ". ".join(AGAIN[a] for a in p.again))] if p.again else [])]


def _closing(check: bool) -> str:
    return "This is a plan. Nothing was run, and nothing was written." + ("" if check else " check=True looks whether the files are here.")


def _said(p: Plan) -> str:
    return dict(development="complete development evaluation: 15 contexts, 5 folds", full_population="full population",
                fold=f"fold {next(iter(p.folds), '')}: its outer context and four pair contexts",
                context=f"one diagnostic context: {listed(p.contexts)}")[p.scope]


def _changed(config: WorkbenchConfig) -> str:
    before = config.reference_values()
    said = ["Stage 2 is bypassed"] * (config.architecture == BYPASS)
    for x in changes(config):
        value, was = short(config.values(x.section)[x.name]), before[x.section]
        said.append(f"{x.path} = {value}" + (f" (reference: {short(was[x.name])})" if x.name in was and short(was[x.name]) != value else ""))
    return "nothing" if not said else ", ".join(said[:6]) + (f" and {len(said) - 6} more" if len(said) > 6 else "")


def _where(p: Plan, names: Sequence[str]) -> str:
    """Contexts, counted, and named when they are few."""
    at = [c for c in p.contexts if any(n.startswith(c + ".") for n in names)]
    if len(at) == len(p.contexts) and len(at) > 3:
        return f"in all {len(at)} contexts"
    return f"in {listed(at)}" if len(at) <= 3 else f"in {len(at)} of {len(p.contexts)} contexts"


def _rows(p: Plan) -> List[Tuple[str, str]]:
    from corrected_cascade import graph as G
    arm = p.config.arm
    lock, crossfit, _ = CHOICE[arm]
    one, router, producer = G.REQUEST_PRODUCERS[arm]
    first, both, only = p.at(FIT, (one,)), p.at(FIT, (router,)), p.at(FIT, (crossfit,))
    out = [("Features", f"build again {_where(p, p.at(FIT, ('pool',)))}, from the raw rows")] * bool(p.at(FIT, ("pool",)))
    out.append(("Stage 1", f"refit {_where(p, first)}" if first else "reuse"))
    if p.config.architecture == BYPASS:
        out.append(("Stage 2", "not used. Every eligible row is marked uncertain"))
    elif both:
        out.append(("Stage 2", f"refit {_where(p, both)}: " + ("cross-fit and router" if only else
                                                               "the router alone. With a fixed Stage 3 choice, nothing reads its cross-fit")))
    else:
        out.append(("Stage 2", f"refit {_where(p, only)}: cross-fit" if only else "reuse"))
    if both or only:
        out.append(("Router fits", "accepted by " + accepted_by(p.contract)))
    chosen, models = p.at(FIT, (lock,)), p.at(FIT, (producer,))
    what = dict(glass="interaction", opaque="weighting")[arm]
    if chosen:
        out.append(("Stage 3", f"refit {_where(p, chosen)}: " + (
            f"{p.fixed} alone, with no {what} choice" if p.fixed else f"{what} choice and model")))
    elif models:
        everywhere = len(models) == len(p.contexts)
        out.append(("Stage 3", f"refit the model {_where(p, models)}" + (f". PR 47 had chosen another {what}" if everywhere else
                                                                        f", where PR 47 had not chosen {p.fixed}. Reuse elsewhere")))
    else:
        out.append(("Stage 3", "reuse" + (f". PR 47 had chosen {p.fixed} everywhere" if p.fixed and p.scope == "development" else "")))
    if "scores" in p.again:
        out.append(("Scores", f"score {counted(sum(a == SCORE for a in p.requests.values()), 'block')} again with the models above"))
    again = [str(k) for k, a in p.folds.items() if a == FIT]
    if p.scope == "context":
        out.append(("Stage 4", "not part of one context"))
    elif p.scope == "full_population":
        out.append(("Stage 4", "one fit on the five outer streams" if p.final else "reuse: the frozen bundle"))
    elif again:
        out.append(("Stage 4", "refit in " + ("all 5 folds" if len(again) == 5 else f"fold{'s' * (len(again) > 1)} {listed(again)}") +
                    ". Reuse in the others" * (len(again) < len(p.folds))))
    else:
        out.append(("Stage 4", "the class cut is chosen again on stored fitting-side scores" if DECIDE in p.folds.values() else "reuse"))
    out.append(("Policy", _policy(p)))
    return out if p.scope == "context" else [*out, ("Final actions", _final(P.actions(p.config.values("policy"))))]


def accepted_by(contract: Mapping[str, Any]) -> str:
    """Which contract accepts the router fits, in one sentence. Where it is a development contract, the registered one is named as the one that
    does not decide."""
    known = f"{contract['registered']['contract_id']} {contract['registered']['contract_version']}"
    if contract["decides"] == "registered":
        return f"the registered Stage 2 contract, {known}"
    floors = ", ".join(f"{x['requirement']} {short(x['effective'])} instead of {short(x['registered'])}" for x in contract["changed"])
    return f"a development contract with {floors}. The registered contract, {known}, does not decide here"


def _final(actions: Mapping[str, str]) -> str:
    return "positive, negative or abstain" if "-1" in actions else "positive or negative. No row abstains"


def _policy(p: Plan) -> str:
    if p.scope == "context":
        return "not part of one context"
    if p.scope == "full_population":
        return "native full coverage only. No selective policy has a full-population cut"
    if p.policy == KEEP:
        return "native full coverage. Nothing to lock"
    policy, folds = p.config.values("policy"), counted(len(p.folds), "fold")
    cuts = f"The cuts are those PR 47 locked, as {P.policy_name(policy)}," if p.policy == "sealed cuts" else "New cuts are locked"
    return f"{P.policy_words(policy)}. {cuts} on the fitting rows of {folds}"


def _fits(p: Plan) -> str:
    fits = [counted(p.work[k], what + " fit") for k, what in FITS.items() if k in p.work]
    if "stage4_fits" in p.work:
        fits.append(counted(p.work["stage4_fits"], "Meta-XGBoost fit" if p.config.arm == "opaque" else "formula fit") +
                    ", which train no estimator" * (p.config.arm == "glass"))
    fits += ["the final Stage 4 fit"] * p.final + ["the reliability estimate of each fold"] * p.reliability
    return listed(fits)


def _costs(p: Plan) -> List[Tuple[str, str]]:
    if not p.needs_fit:
        quick = DECIDE in p.folds.values() or p.policy != KEEP
        return [("Fits", "none" + ". Cuts come from stored scores, which takes seconds" * quick),
                *([("Recorded time", f"{duration(p.seconds['scoring'])} to score")] if "scoring" in p.seconds else []),
                ("Fit authorization", "not required")]
    parts = [f"{duration(p.seconds[s])} for " + ("the features" if s == "shared" else f"Stage {s[-1]}")
             for s in ("shared", "stage1", "stage2", "stage3", "stage4") if s in p.seconds]
    if "scoring" in p.seconds:
        parts.append(f"{duration(p.seconds['scoring'])} to score {counted(sum(a == SCORE for a in p.requests.values()), 'block')} again")
    total = f"{duration(sum(p.seconds.values()))}: " * (len(parts) > 1) + (listed(parts) or "none")
    slow, only3 = p.unknown_time, p.scope in ("context", "full_population")
    missing = ["opening and checking reused files", "policy locks", "evaluation"] + ["the reliability estimates"] * p.reliability
    return [("Fits", _fits(p)), ("Recorded time", total),
            ("Expected time", f"unknown. {listed(slow)} can change how long a fit takes, and no such fit was ever timed" if slow else
             "about the recorded time, on a machine like that of PR 47"),
            ("Not included", listed(missing) + ". These are Stages 1 to 3 alone, not a complete system" * only3), ("Fit authorization", "required")]


def _notes(p: Plan) -> List[str]:
    from corrected_cascade import graph as G
    c, arm, notes = p.config, p.config.arm, []
    if p.seconds:
        notes.append("Recorded time is the sum of PR 47's own times for these steps, with the reference settings, on Windows with one thread each. "
                     "Up to two steps ran at once.")
        if p.fixed and p.at(FIT, (CHOICE[arm][0],)):
            notes.append(f"Recorded time of Stage 3 covers every option PR 47 compared. Here only {p.fixed} is fitted, so it is too high.")
    if p.scope == "context":
        notes.append("One context gives Stage 1 to 3 diagnostics. Passing its scores to the sealed Stage 4 would be a labelled diagnostic, because "
                     "that Stage 4 was fitted on other scores.")
        idle = [x.path for x in p.changed if x.section in ("stage4", "policy")]
        notes += [f"{listed(idle)}: read by no Stage 1 to 3 model. Plan a fold to see the effect."] * bool(idle)
    if p.scope == "fold":
        notes.append("One fold is a system result for that fold. A pooled result needs all five.")
    if p.scope == "full_population":
        notes.append("PR 49 fits no full-population bundle, so this plan cannot be run. New rows can use the frozen reference with its native calls.")
    if c.architecture == BYPASS:
        notes.append("Uncertain is a Stage 2 route. A row abstains only if the policy says so.")
        notes.append("Stage 4 reads the router's outputs as constants, because no row is routed." if arm == "opaque" else
                     "The formula's own fit stops when the router covers no row. Here such a router gets no weight, and LR and EBM share the vote.")
    elif p.at(FIT, S.CATALOGUE[arm]["stage2"][0].kinds):
        own = p.contract["decides"] == "development"
        notes.append(f"A router fit has to meet the {p.contract['decides']} contract and PR 38's other rules for a fit. One that does not stops its "
                     "context and is never scored.")
        if own:
            notes.append(f"The development contract is the registered one with your {listed([x['setting'] for x in p.contract['changed']])}. The "
                         "registered contract itself is unchanged, and a router accepted here may miss its requirements.")
        notes += _recovery_notes(p)
    again = [n.split(".")[0] for n, a in p.nodes.items() if a == KEEP and _stage_of(arm, n) == "stage2" and seal()["nodes"][n]["provenance"] == "recovered"]
    if again:
        notes.append(f"Stage 2 of {listed(dict.fromkeys(again))} is reused as PR 47's recovery run made it. show.recovery() has the account.")
    if p.fixed:
        reused = len(p.at(FIT, (G.REQUEST_PRODUCERS[arm][2],))) < len(p.contexts)
        notes.append(f"Stage 3 reads Stages 1 and 2 only to choose its {dict(glass='feature pairs', opaque='class weights')[arm]}. With the choice "
                     f"fixed to {p.fixed}, its models do not depend on them" + ", so not on the router either" * (c.architecture == BYPASS) + "." +
                     f" A model PR 47 fitted with {p.fixed} and the same settings is the same model, so it is reused." * reused)
    if p.folds and p.policy != KEEP:
        notes += _policy_notes(p)
    return notes


def _recovery_notes(p: Plan) -> List[str]:
    """What has to be known before a rule search is run again that had stopped in PR 47's own run: why it stopped, how PR 47 went on, and what happens here.
    A review shows it before it gives a code. ``presentation.recovery`` has the whole account."""
    if not p.recovered:
        return []
    from corrected_cascade import recovery as R
    from . import rulebook as B
    known = [B.recovered()[n] for n in p.recovered]
    stuck, timed = ([d for d in known if d["impossible"] is v] for v in (True, False))
    names = lambda some: listed([d["context"] for d in some])
    why, how, now = [], [], []
    if stuck:
        best = sorted(d["best"] for d in stuck)
        why.append(f"{names(stuck)}: in one fold of {'the' if len(stuck) == 1 else 'each'} cross-fit no allowed inner Pass 1 exists, and that is proved. "
                   f"{stuck[0]['asked']:.0%} right are required, and the best rule has {best[0]:.2%}" + f" to {best[-1]:.2%}" * (len(stuck) > 1))
        how.append("Rule R2: such a Pass 1 takes no row, and Pass 2 gets all of them")
        if any(x.section == "stage2" for x in p.changed):
            now.append(f"The proof is about the registered settings of Stage 2. Where yours leave Pass 1 as it is, {names(stuck)} will stop again")
        else:
            folds = [k for k in p.folds if any(str(k) in d["context"].split("_")[1:] for d in stuck)]
            now.append(f"With the registered settings of Stage 2 {names(stuck)} will stop again, so " + (
                f"fold {listed(folds)} would get no result" if folds else "no Stage 3 follows") +
                f". A fixed stage3.{CHOICE[p.config.arm][2]} needs no cross-fit, and is another experiment")
    if timed:
        why.append(f"{names(timed)}: {timed[0]['why']}")
        how.append("Rule R1 accepts a search that stopped near its bound. It was not needed, because the new fit repeated itself")
        now.append(f"The router of {names(timed)} can go through or stop. Its search ends by the clock, and PR 38 refuses a fit that does not repeat itself")
    said = lambda *parts: ". ".join(parts) + "."
    return [
        said(f"Recovery: {len(known)} of the rule searches in this plan had stopped in PR 47's own run", *why),
        said(f"PR 47 completed them under a registered supplement ({R.PROCEDURE})", *how,
             "The requirements, the solver, its time limit and the folds stayed as they were"),
        said("That supplement covers PR 47's run alone, and this workbench does not use it", *now)
    ]


def _policy_notes(p: Plan) -> List[str]:
    policy, notes = p.config.values("policy"), []
    if p.policy == "sealed cuts":
        kept = P.registered_lock(p.config.arm, policy)["coverage"]
        notes.append(f"PR 47 already scored this policy: it kept {kept:.1%} of the development rows. Its outer result is known.")
    elif not p.needs_fit:
        notes.append("PR 47 never locked this policy. Scoring it would be a new look at the outer rows, counted in PR 49's own total.")
    needed = S.FAMILIES[policy["family"]][1]
    if policy["family"] != "recall_target" and any(P.share(policy[k]) < P.share(.5) for k in needed):
        notes.append("PR 47 calls a share below one half diagnostic only.")
    return [*notes, "Each fold keeps its own cuts. They are never averaged, and no cut for new customers follows from them."]


def _checked(found: Mapping[str, Any], gate: Optional[Mapping[str, Any]]) -> List[Tuple[str, str]]:
    counts = [f"{len(found[k])} {k}" for k in ("verified", "missing", "refused") if found[k]] or ["nothing to read"]
    first = [*found["refused"], *found["missing"]][:3]
    hint = " They are kept on the research machine, not in Git. Point $CASCADE_WORKBENCH_STORE at a copy." * bool(found["missing"])
    rows = [("Files", ", ".join(counts) + "." + (f" First: {listed(first)}." if first else "") + hint), ("Store", found["store"])]
    if gate is not None:
        worth = "could count as evidence" if gate["accepted_evidence"] else "would be labelled diagnostics"
        rows.append(("Gate", f"{gate['state']}. Results made now {worth}"))
    return rows


def _details(p: Plan) -> List[str]:
    """What the plan computes besides fits, then every node with its action, by context, and the identities."""
    w, n = p.work, lambda name: f"{p.work.get(name, 0):,}"
    maps = n("calibration_maps")
    if "calibration_maps_at_most" in w:
        maps += f", and up to {n('calibration_maps_at_most')} where the error is above its limit"
    more = [("As-of feature states", f"{n('feature_states')} rebuilt, and {n('scoring_states')} for scoring"), ("Calibration maps", maps),
            ("Cuts on fitting rows", n("cuts"))]
    if "cbc_phases" in w:
        more.append(("Rule searches and solver runs", f"{n('candidate_generations')} and {n('cbc_phases')}. An unproven fit is repeated once"))
    rows = []
    for c in p.contexts:
        mine, first = {n.split(".", 1)[1]: a for n, a in (*p.nodes.items(), *p.requests.items()) if n.startswith(c + ".")}, c
        for action in (FIT, DECIDE, SCORE, UNUSED, KEEP):
            names = [n for n, a in mine.items() if a == action]
            if names:
                rows.append((first, action, ", ".join(names)))
                first = ""
    out = ["Also computed:", "", table(more), ""] if p.needs_fit and p.nodes else []
    out += [table(rows, ("Context", "Action", "PR 47 nodes and scoring requests")), ""] if rows else []
    out += [table([(f["name"], f["path"]) for f in p.files], ("Archive read", "Path")), ""] if p.files else []
    out += [contracts(p.contract), ""] if p.at(FIT, S.CATALOGUE[p.config.arm]["stage2"][0].kinds) else []
    names = [("Configuration", p.config.identity)]
    names += [("Plan", p.specification()["plan_sha256"])] if p.scope != "full_population" else []
    return [*out, table(names)]


def contracts(contract: Mapping[str, Any]) -> str:
    """The registered Stage 2 contract with its identity and requirements, and beside it the one that takes its place, if there is one."""
    shown = [contract["registered"]] + [contract["effective"]] * (contract["decides"] == "development")
    rows = [("Contract", *(f"{c['contract_id']} {c['contract_version']}" for c in shown)), ("Status", *(c["status"] for c in shown)),
            ("Fingerprint", *(c["fingerprint"] for c in shown)), ("Decides here", *(["no", "yes"] if len(shown) == 2 else ["yes"]))]
    rows += [(k, *(short(c["requirements"][k]) for c in shown)) for k in shown[0]["requirements"]]
    return table(rows, ("Stage 2 contract", "Registered", "Development")[:len(shown) + 1])


def _finished(config: WorkbenchConfig, scope: str, fold: Optional[int], context: Optional[str], check: bool, stores) -> Report:
    """A preserved PR 48 design or the historical cascade: what may still be done with it. Neither has contexts to fit."""
    from . import reference as R
    historical = config.architecture == HISTORICAL
    scope, _, folds = _scope(_graph(), scope, fold, context)
    if context is not None or scope == "full_population" or (historical and fold is not None):
        raise ConfigurationError(f"{config.title}: " + (
            "nothing of it runs here, so there is no scope to plan. Use preview()" if historical else
            "it can be replayed on its development folds, and nothing of it can be fitted. Use preview() or preview(fold=0)"))
    entry = M.current()["systems"][f"pr39_cascade.{config.arm}" if historical else config.base]
    if historical:
        rows = [("Runs", "nothing"), ("Why", entry["capabilities"]["development"]["reason"]),
                ("Instead", f"python -m cascade_workbench verify {entry['id']} checks its files by their bytes")]
        files = list(entry["artifacts"])
    else:
        rows = [("Stage 1", "reuse: the sealed scores its fits read"), ("Stage 2", "none. It has three stages"),
                ("Stage 3", "reuse: the sealed scores its fits read"), ("Decision", entry["capabilities"]["development"]["how"]),
                ("Lock", f"{entry['policy']['lock_status']}: {entry['policy']['rule']}"), ("Final actions", _final(P.actions(dict(family="design")))),
                ("Fits", "none. It cannot be fitted again here"),
                ("Fit authorization", "not required"),
                ("Replay it", f"python -m cascade_workbench experiment result {config.base}. In Python it is the result of an experiment with "
                              "this configuration")]
        files = R._plan(entry, "development", folds[0])[1]
    what = "" if historical else ", replay of 5 development folds" if scope == "development" else f", replay of fold {folds[0]}"
    lines, found, gate = [f"Plan for {config.title}{what}", "", table(rows)], None, None
    if check:
        stores, found = stores or R.Stores.find(), dict(verified=[], missing=[], refused={})
        _hash(files, stores, found)
        found, gate = _verdict(found, stores), None if historical else _gate(config.arm, stores)
        lines += ["", table(_checked(found, gate))]
    lines += ["", *bullets(entry["restrictions"]), "", _closing(check)]
    spec = None if historical else _specification(config, "replay", scope, contexts=[], folds=folds, work={}, parents={
        **{r["path"]: r["content_sha256"] for r in entry["records"]}, **{a["name"]: a["sha256"] for a in files}})
    return Report("\n".join(lines), dict(
        configuration=_configuration(config, ()), experiment=None, stage2_contract=None, scope=scope, offered=not historical,
        mode=None if historical else "replay", contexts=[],
        stages=dict(rows), fit_authorization="not required", work={}, recorded_seconds={}, notes=list(entry["restrictions"]), availability=found,
        gate=gate, specification=spec))


def _configuration(config: WorkbenchConfig, changed: Sequence[S.Setting]) -> Dict[str, Any]:
    return dict(arm=config.arm, name=config.name, base=config.base, architecture=config.architecture, identity=config.identity, role=config.role,
                changed={x.path: config.values(x.section)[x.name] for x in changed})
