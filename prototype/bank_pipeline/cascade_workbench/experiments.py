"""Experiments on the corrected cascades: look at the plan, confirm its fits, run it stage by stage, look at the results and compare them.

    from cascade_workbench.configuration import WorkbenchConfig
    from cascade_workbench.experiments import Experiments

    lab = Experiments("D:/cascade_experiments")        # a folder of your own, outside the repository
    trial = lab.experiment(WorkbenchConfig.reference("opaque").override(stage3={"max_depth": 4}), fold=0)
    trial.review()                                     # what would run, what is reused, and the code that confirms the fits
    trial.run(stage=3, confirm="3f9a1c2b7d10")         # Stage 3 alone, in a worker process
    trial.stage(3)                                     # its inputs, settings, results and locks
    trial.run(confirm="...")                           # the rest
    trial.result()                                     # the calls and the final actions, without a label
    trial.evaluate()                                   # with the outer labels. This is counted
    lab.list(), lab.counts()

**Nothing is fitted unasked.** Everything here only reads, except ``run`` and ``evaluate``. A run that would fit anything needs the code that
``review`` shows. The code stands for the execution specification, for the fits that were shown, each of them once, and for the very results they
read. A changed setting, other code, another environment, a lost result or another one in its place give another code, and the old one is refused.
What an interruption left of the confirmed fits is still covered by it, as long as they read what was reviewed or what runs under this code made.

**What is computed again.** Every step has a contract (``steps``). A sealed result, or one of an earlier attempt, is used where the contract is
the same and everything it was made from is used as well, and only after its bytes were hashed again. Everything else is computed, in a new
process that starts with PR 47's registered settings.

**What a result is worth** (``results.standing``) follows from its scope and from the state of the reproduction gate when it was made. One
context gives Stage 1 to 3 diagnostics and never a result of the system. Nothing here can adopt, promote or qualify a configuration."""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

from corrected_cascade import execution as EX
from corrected_cascade import graph as G

from . import environment as V
from . import history as H
from . import manifest as M
from . import planning as PL
from . import reference as R
from . import steps as T
from .configuration import DESIGN, HISTORICAL, WorkbenchConfig
from .history import ExperimentError, need
from .planning import KEEP
from .views import Report, bullets, counted, duration, listed, short, table

NAMED = dict(features="Features", stage1="Stage 1", stage2="Stage 2", stage3="Stage 3", scores="Scores", stage4="Stage 4", policy="Policy",
             evaluation="Evaluation", router="The router")
#: A part of Stage 2 that a run can be limited to: the one router that scores new rows, without the cross-fit that Stage 4 learns from.
ROUTER, ROUTERS = "router", ("glass_router", "rf_router")
STEP_FITS = dict(PL.FITS, stage4_fits="Stage 4", reliability_fits="reliability estimate")
#: What a run does. A review shows it, and every attempt records it.
MODES = dict(inspection="nothing is left to run", features="rows and features are prepared, and no model is fitted",
             replay="stored scores are used again, and no model runs. Cuts may be locked on fitting rows",
             inference="stored models score development rows again, and none is fitted", training="models are fitted",
             evaluation="the outer labels are read. This is counted")
UNWATCHED = ("psutil is not installed. Ctrl+C and a notebook's stop button still end a run. But if this program is killed or its window is closed, its "
             "worker goes on until its last step is done, and only the Task Manager ends it. python -m pip install psutil changes that.")
#: How often a running step says how far it is, in seconds.
EVERY = 30.


class Unconfirmed(ExperimentError):
    """A run would fit models, and nobody confirmed these fits."""


class MissingResults(ExperimentError):
    """Sealed results that a run reads are not in the store."""


# =========================================================================== all experiments of a folder
class Experiments:
    """The experiments in one folder, by default the one in ``$CASCADE_WORKBENCH_EXPERIMENTS``. ``store`` is where the sealed artifacts are, as
    for ``reference.Stores.find``."""

    def __init__(self, folder: Optional[os.PathLike] = None, *, store: Optional[os.PathLike] = None, basis: T.Basis = T.DEVELOPMENT):
        self.stores, self.basis = R.Stores.find(store), basis
        self.folder = H.open_folder(folder, kind=basis.kind, stores=(self.stores.root,))
        self.front_end = "notebook" if "ipykernel" in sys.modules else "python"
        self.start: Callable[[Path, Callable], int] = start_worker   # tests run the worker's code in their own process
        self._population = None

    def __repr__(self) -> str:
        return f"<Experiments in {self.folder.path}, {counted(len(self.folder.attempts()), 'attempt')}{', synthetic rows' * self.synthetic}>"

    @property
    def synthetic(self) -> bool:
        return self.folder.kind == "fixture"

    @property
    def recorded_by(self) -> str:
        """Whose times a plan knows. For synthetic rows that is the small run which was made of them, and not PR 47."""
        return "the small sealed run" if self.synthetic else "PR 47"

    def rows(self):
        """The training population through PR 47's registered reader, for its identities. A worker loads its own."""
        if self._population is None:
            self._population = T.population(self.basis)
        return self._population

    def experiment(self, config: WorkbenchConfig, scope: str = "development", *, fold: Optional[int] = None, context: Optional[str] = None,
                   again: Union[str, Sequence[str]] = ()) -> "Experiment":
        """This configuration on one fold (``fold=0``), one diagnostic context (``context="outer_0"``) or all five folds. ``again`` computes work
        again that a sealed result would save, as in ``config.preview``. Nothing runs yet."""
        return Experiment(self, config, scope, fold, context, again)

    def open(self, name: str) -> "Experiment":
        """The experiment an earlier attempt belongs to, built again from its records. It goes on from that attempt."""
        a = self.folder.attempt(name)
        asked, path = a.start["request"], a.path / "configuration.json"
        config = WorkbenchConfig.load(path)
        need(config.identity == a.start["configuration"]["identity"], f"{path} was altered")
        found = Experiment(self, config, asked["scope"], asked["fold"], asked["context"], asked["again"])
        found.execution = a.start["execution"]
        return found

    def attempt(self, name: str) -> Report:
        """One attempt from its own records: what was asked, what ran, what was reused, how it ended and what came out."""
        from . import results
        return results.attempt(self.folder.attempt(name))

    def list(self) -> Report:
        """Every attempt, oldest first."""
        from . import results
        return results.attempts(self)

    def counts(self) -> Report:
        """What was tried and scored in this folder, by arm. Nothing resets these counts."""
        from . import results
        return results.counts(self)


# =========================================================================== what is left to do
class Work(NamedTuple):
    """What a run would do now, for the whole experiment or for one stage."""
    todo: Tuple[str, ...]                                            # in order
    found: Mapping[str, H.Result]                                    # every result of an earlier attempt that counts here
    missing: Tuple[str, ...]                                         # results of other stages that these steps read and nobody made yet
    fits: Mapping[str, Mapping[str, Tuple[int, int]]]                # the fits of each step that makes any
    chain: Tuple[H.Attempt, ...]                                     # the attempts this run would continue
    notes: Tuple[str, ...]                                           # results that exist and do not count, and why
    failed: Mapping[str, Mapping[str, Any]]                          # steps that already failed for a reason of their own (``Attempt.failures``)
    made: Tuple[str, ...]                                            # the receipts of results that these fits would make once more


class Experiment:
    """One configuration on one part of the data. Get it from ``Experiments.experiment`` or ``Experiments.open``."""

    def __init__(self, lab: Experiments, config: WorkbenchConfig, scope: str, fold, context, again):
        need(isinstance(config, WorkbenchConfig), f"an experiment needs a configuration, and this is a {type(config).__name__}. Make one, for example with "
             'WorkbenchConfig.reference("opaque") or WorkbenchConfig.load("trial.json")')
        self.lab, self.config, self.plan = lab, config, None
        need(config.architecture != HISTORICAL, f"{config.title} is a historical record. Nothing of it runs here")
        need(lab.basis.sealed or config.architecture != DESIGN, "a PR 48 design has no results on synthetic rows")
        need(scope != "full_population" and context != "full", "PR 49 fits no full-population model. New rows can use "
             f'reference.load("corrected_{config.arm}", "inference")')
        self.request = dict(scope=scope, fold=fold, context=context, again=again)
        if config.architecture != DESIGN:
            self.plan = T.planned(config, lab.basis, self.request)
            self.request.update(scope=self.plan.scope, fold=fold if fold is None else int(fold), again=list(self.plan.again) * lab.basis.sealed)
        self.execution: Optional[str] = None                         # the execution to go on with, instead of the last one
        self._blueprint: Optional[T.Blueprint] = None

    def __repr__(self) -> str:
        return f"<Experiment {self.config.title}, {self.config.architecture}, {part(self.request)}>"

    @property
    def blueprint(self) -> T.Blueprint:
        """The plan bound to the rows, the code and the environment, as they were at the last review or run."""
        need(self.plan, f"{self.config.title} is a finished experiment of PR 48. result() shows it, and nothing of it can be run")
        if self._blueprint is None:
            self._blueprint = T.Blueprint(self.plan, self.lab.basis, self.lab.rows())
        return self._blueprint

    def _its(self, stage: Union[None, int, str]) -> Optional[str]:
        """The name of a stage, if this experiment has it."""
        stage = _stage(stage)
        need(stage not in ("stage4", "policy") or self.plan is None or self.plan.folds, f"{NAMED.get(stage)} needs a complete fold, and this "
             f"experiment is the one context {self.request['context']}")
        return stage

    @property
    def specification(self) -> str:
        """The identity of the execution specification. The same request from Python, a notebook or the terminal has the same one."""
        return self.blueprint.specification["sha256"]

    def attempts(self) -> List[H.Attempt]:
        """The attempts at this specification, oldest first."""
        return [a for a in self.lab.folder.attempts() if a.start["specification"]["sha256"] == self.specification]

    def _chain(self) -> List[H.Attempt]:
        """The attempts of the execution to go on with: the one this experiment was opened from or has started, else the last one there is."""
        mine = self.attempts()
        runs = [a.start["execution"] for a in mine]
        return [a for a in mine if a.start["execution"] == (self.execution if self.execution in runs else runs[-1])]

    def work(self, stage: Union[None, int, str] = None, fresh: bool = False) -> Work:
        """What is left to do. A result of an earlier attempt counts if it has this contract, still has its recorded bytes, and everything it was
        made from counts too. A repeated attempt (``fresh``) makes the results it asks for itself."""
        b, stage, chain = self.blueprint, _stage(stage), [] if fresh else self._chain()
        names = list(b.actions)
        asked = lambda of: {n for n in names if (n.split(".")[-1] in ROUTERS if of == ROUTER else T.group(n) == of if of else n != T.EVALUATION)}
        own = asked(stage) if fresh else asked(chain[0].start["request"]["stage"]) if chain and chain[0].start["request"]["fresh"] else set()
        known = H.earlier(self.lab.folder, {n: b.digests[n] for n in names}, first=[a.id for a in chain[::-1]])
        found, damaged = self._found(known, chain, own)
        notes = [f"{n} of attempt {source} does not count, because it was damaged: {why}" for n, source, why in damaged.values()]
        wanted = {n for n in asked(stage) if n not in found}
        for n in reversed(names):                                    # features come along with the stage that reads them
            if T.group(n) == "features" and n not in found and any(n in b.reads[w] for w in wanted):
                wanted.add(n)
        todo = tuple(n for n in names if n in wanted)
        missing = tuple(n for n in names if n not in found and n not in wanted and any(n in b.reads[w] for w in wanted))
        failed = {n: f for a in chain for n, f in a.failures().items() if n in wanted}
        notes += [] if fresh else self._stale(todo, {n: [made for r, made in known[n] if r.receipt not in damaged] for n in todo}, found, own)
        fits = {n: b.expected(n) for n in todo if b.expected(n)}
        return Work(todo, found, missing, fits, tuple(chain), tuple(notes), failed, tuple(sorted(r.receipt for n in fits for r, _ in known[n])))

    def _found(self, known, chain: Sequence[H.Attempt], own) -> Tuple[Dict[str, H.Result], Dict[str, Tuple[str, str, str]]]:
        """One result for each step that has one, all of them made from one another, and those that turned out to be damaged.

        What this execution has made or read comes first, parents before what follows from them: whoever repeats a shared step for another
        experiment takes nothing away from this one. Then the results of others, the last steps first, so that a complete older set is used
        before a part of a newer one."""
        b, found, damaged, sound = self.blueprint, {}, {}, set()
        ids = {a.id for a in chain}
        read = {s["receipt"] for a in chain for s in a.start["steps"].values() if s["receipt"]}

        def intact(name: str, result: H.Result) -> bool:
            if result.receipt not in sound and result.receipt not in damaged:
                try:
                    result.verify(name)
                    sound.add(result.receipt)
                except Exception as exc:                             # it is named, and never used
                    damaged[result.receipt] = (name, result.source, str(exc))
            return result.receipt in sound

        def whole(name: str, receipt: str, taken: Mapping[str, H.Result]) -> Optional[Dict[str, H.Result]]:
            """This result with everything it was made from, or None if a part is missing or damaged, or if another one is taken for it."""
            if name in taken:
                return {} if taken[name].receipt == receipt else None
            result, made_from = next(((r, made) for r, made in known[name] if r.receipt == receipt), (None, {}))
            if result is None or (name in own and result.source not in ids) or not intact(name, result):
                return None
            out = {name: result}
            for parent, its in made_from.items():
                more = whole(parent, its, {**taken, **out}) if parent in b.actions else {} if its == b.digests[parent] else None
                if more is None:
                    return None
                out.update(more)
            return out

        mine = lambda r: r.source in ids or r.receipt in read
        for name, which in [*((n, mine) for n in b.actions), *((n, lambda r: True) for n in reversed(b.actions))]:
            for result, _ in known[name] if name not in found else ():
                more = whole(name, result.receipt, found) if which(result) else None
                if more is not None:
                    found.update(more)
                    break
        return found, damaged

    def mode(self, work: Work) -> str:
        """What a run of these steps is, by the strongest thing it does (``MODES``)."""
        groups = {T.group(n) for n in work.todo}
        return ("training" if work.fits else "evaluation" if T.EVALUATION in groups else "inference" if "scores" in groups else "features" if
                groups == {"features"} else "replay" if groups else "inspection")

    def _stale(self, todo: Sequence[str], known: Mapping[str, Sequence[Mapping[str, str]]], found: Mapping[str, H.Result], own) -> List[str]:
        """Why earlier results of these steps do not count here, by stage. It names the first cause and not everything that follows from it.
        ``known``: what each intact result of the same contract was made from."""
        why: Dict[str, Counter] = {}
        for name in todo:
            if known[name]:
                gone = any(p in self.blueprint.actions and p not in found for p in known[name][0])
                why.setdefault(T.group(name), Counter())[
                    "this repeated run makes its own" if name in own else "a result they were made from is no longer there" if gone else
                    "what they were made from was computed again since"] += 1
                continue
            old = self.lab.folder.contract_of(name)
            if old:
                why.setdefault(T.group(name), Counter())[_moved(old, self.blueprint.contracts[name])] += 1
        return [f"{NAMED[g]}: earlier results do not count here, because {listed(list(c))}. Affected: {counted(sum(c.values()), 'step')}"
                for g, c in why.items()]

    # ------------------------------------------------------------------------------------------------ before anything runs
    def review(self, stage: Union[None, int, str] = None, *, fresh: bool = False, retry: bool = False) -> Report:
        """What ``run`` would do now: the settings, the work, what is reused, the time, the destination, the limits, and the code that confirms the
        fits. Nothing runs and nothing is written. ``stage``, ``fresh`` and ``retry`` are those of ``run``."""
        stage = self._its(stage)
        if self.plan is None:
            return self.config.preview(self.request["scope"], fold=self.request["fold"])
        self._blueprint = None                                       # the code and the environment as they are now
        work, p = self.work(stage, fresh), self.plan
        sealed = sorted({x for n in work.todo for x in self.blueprint.reads[n] if x not in self.blueprint.actions})
        mode, parents = self.mode(work), f"{len(sealed)}: " + listed([*sealed[:4], *["others"] * (len(sealed) > 4)])
        rows = [("Mode", f"{mode}: {MODES[mode]}"), ("Specification", self.specification), ("Destination", str(self.lab.folder.path)),
                ("Already done", _done(work)), ("To do now", _todo(work)), *[("Sealed parents", parents)] * bool(sealed)]
        said = "Recorded time is" if self.lab.basis.sealed else "Recorded time"     # the row below says that, or that nobody timed these rows
        code, notes = None, [n for n in PL._notes(p) if not n.startswith(said)] * (stage != T.EVALUATION)
        if work.fits:
            code = self._code(work, stage, fresh)
            rows += [("Fits now", owed(work.fits)), ("Time", self._time(work)), ("Environment", self._environment(work))]
            notes.insert(0, "Fits start only with the code below. It stands for this specification, these fits and the results they read.")
        notes, used = [*self._obstacles(work, stage, retry), *notes, *self._beside(work), *work.notes, *[UNWATCHED] * bool(work.todo and T.unwatched()),
                       *self._limits()], self._used(work)
        lines = [f"Review of {self.config.title}, {PL._said(p)}" + (f": {NAMED[stage]} alone" if stage else ""), "", table(PL.headed(p)), "",
                 table(PL._rows(p)), "", table(rows), "", *(["Their effective settings. A star marks a change from the reference", "", table(used), ""]
                                                            if used else []), *bullets(notes), "", self._next(work, stage, fresh, retry, code)]
        return Report("\n".join(lines), dict(
            configuration=PL._configuration(self.config, p.changed), settings=self.config.values(), plan=p.specification(), stage=stage, mode=mode,
            specification=self.blueprint.specification, stage2_contract=p.contract, destination=str(self.lab.folder.path), todo=list(work.todo),
            done={n: dict(source=r.source, receipt=r.receipt) for n, r in work.found.items()}, missing=list(work.missing),
            failed={n: f["why"] for n, f in work.failed.items()}, sealed=sealed, seconds=self._seconds(work), fits={
                n: {c: list(v) for c, v in f.items()} for n, f in work.fits.items()},
            time_unknown_because=p.unknown_time, notes=notes, confirmation=code, reads=self._read(work), fresh=fresh))

    def _used(self, work: Work) -> List[Tuple[str, str]]:
        """Every effective setting of the stages that these steps fit or lock."""
        changed, groups = {v.path for v in self.plan.changed}, {T.group(n) for n in work.todo}
        return [(NAMED[s], ", ".join(f"{k}{'*' * (f'{s}.{k}' in changed)} {short(v)}" for k, v in self.config.values(s).items()))
                for s in ("stage1", "stage2", "stage3", "stage4", "policy") if s in groups and self.config.values(s)]

    def _read(self, work: Work) -> Dict[str, Optional[str]]:
        """The finished results that these steps read, each by its receipt: sealed ones and those of earlier attempts. A receipt names the receipts it
        was made from, so nothing further up can be another one either. None for a result that nobody has made yet."""
        b = self.blueprint
        return {p: work.found[p].receipt if p in work.found else None if p in b.actions else b.digests[p] for p in sorted(
            {p for n in work.todo for p in b.reads[n]} - set(work.todo))}

    def _code(self, work: Work, stage: Optional[str], fresh: bool) -> str:
        """The confirmation: the specification, the stage that was asked for, the steps and fits that were shown, the results they read, and those they
        would make once more. So a code that was used is worth nothing for the same fits again, and none stands for fits on other results."""
        return G.digest(dict(specification=self.specification, stage=stage, fresh=fresh, todo=list(work.todo), reads=self._read(work), made=list(
            work.made), fits={n: {c: list(v) for c, v in f.items()} for n, f in work.fits.items()}))[:12]

    def _seconds(self, work: Work) -> Optional[float]:
        """PR 47's recorded seconds for the steps that are left."""
        if not self.lab.basis.sealed:
            return None
        p, left = self.plan, lambda names: {n: a for n, a in names.items() if n in work.todo}
        sites = {k: a for k, a in p.folds.items() if f"stage4.fold{k}" in work.todo}
        return round(sum(PL._ledger(self.config, left(p.nodes), left(p.requests), sites, PL.seal()["nodes"], p.fixed)[1].values()), 1)

    def _time(self, work: Work) -> str:
        seconds, slow = self._seconds(work), self.plan.unknown_time
        if seconds is None:
            return "unknown. Nobody timed these synthetic rows"
        by, estimates = self.lab.recorded_by, any(n.startswith("reliability.") for n in work.todo)
        by = by[0].upper() + by[1:]
        known = [f"{by} recorded {duration(seconds)} for these steps", f"{listed(slow)} can change that, and no such fit was ever timed" if slow else
                 "Expect about as much on a machine like that one"] * bool(seconds or not estimates)
        return ". ".join([*known, *[f"{'It' if known else by} kept no time for the reliability estimates"] * estimates, "One step runs at a time"])

    def _environment(self, work: Work) -> str:
        """Whether Python, the packages and, for a rule search, the solver are those of the accepted run. A fit elsewhere is allowed, and its result
        can differ."""
        differ = [f"{d['item']} {d['here'] or 'missing'} instead of {d['reference']}" for d in V.differences(V.reference(), V.current())]
        if any(T.group(n) == "stage2" for n in work.fits) and self.config.arm == "glass" and self.lab.basis.sealed:
            differ += ["another CBC solver"] * (self.blueprint.environment.get("cbc_sha256") != PL.solver())
        return f"not the recorded one, so the fits can differ from PR 47's: {listed(differ)}" if differ else "the recorded one"

    def _beside(self, work: Work) -> List[str]:
        """Two procedures of PR 47 read a clock: the XGBoost weighting rule, where both options are equally good, and the time limit of the rule
        search. PR 47 gave the first the machine for itself. Here a developer has to do that."""
        timed = [n for n in work.fits if n.split(".")[-1] in ("glass_crossfit", "glass_router") or (n.endswith("xgb_lock") and not self.plan.fixed)]
        running = [a.id for a in self.lab.folder.attempts() if a.state == H.RUNNING] if timed else []
        return [f"Attempt {listed(running)} runs now. {timed[0]} reads a clock, and other work can change what it finds. Better wait for it."
                ] if running else []

    def _obstacles(self, work: Work, stage: Optional[str], retry: bool) -> List[str]:
        """What keeps ``run`` from starting."""
        out = [] if retry else [
            f"{n} failed before: {f['why']}. It is not tried again on its own. If the cause is gone, such as a full disk, ask for it with "
            "retry=True. A router that a contract refused is refused again: change the configuration" for n, f in work.failed.items()]
        if work.missing:
            groups = list(dict.fromkeys(NAMED[T.group(n)] for n in work.missing))
            out.append(f"{NAMED[stage]} reads results of {listed(groups)} that nobody has made yet: {listed(work.missing[:4])}" + (
                f" and {len(work.missing) - 4} more" * (len(work.missing) > 4)) + f". Run {listed(groups)} first, or everything with run()")
        return out

    def _limits(self) -> List[str]:
        if self.lab.synthetic:
            return ["The rows are synthetic. Nothing here is a result."]
        return ["The reproduction gate is read when the run starts, and its state stays with the results. Without a passed gate they are labelled "
                "diagnostics.", "Development evidence only: earlier work has used these outer rows. A run reads no outer label. An evaluation does, and "
                "each one is counted."]

    def _next(self, work: Work, stage: Optional[str], fresh: bool, retry: bool, code: Optional[str]) -> str:
        if work.missing or (work.failed and not retry):
            return "Nothing was run, and run() would refuse."
        if not work.todo and stage not in (None, T.EVALUATION):
            return f"Nothing of {NAMED[stage]} is left to run. stage({stage[-1] if stage[-1].isdigit() else repr(stage)}) shows it."
        if not work.todo:
            scored = T.EVALUATION in work.found or T.EVALUATION not in self.blueprint.actions
            return "Nothing is left to run. result() shows the outcome" + ("." if scored else ", and evaluate() scores it.")
        words = ["fresh=True"] * fresh + ["retry=True"] * retry
        if stage == T.EVALUATION:
            return f"Nothing was scored. To score it: evaluate({', '.join(words)})"
        one = [f"stage={stage[-1] if stage[-1].isdigit() else repr(stage)}"] if stage else []
        return f"Nothing was run. To start: run({', '.join([*one, *words, *[f'confirm={code!r}'] * bool(code)])})"

    # ------------------------------------------------------------------------------------------------ running
    def run(self, stage: Union[None, int, str] = None, *, confirm: Optional[str] = None, fresh: bool = False, retry: bool = False,
            say: Callable[[str], None] = print) -> Report:
        """Do what ``review`` shows, in a worker process: everything that is left, or one stage (1 to 4, ``"features"``, ``"scores"`` or
        ``"policy"``), or of Stage 2 only the ``"router"`` that scores new rows, without the cross-fit that Stage 4 learns from. Fits need the code from
        ``review``. An interrupted run keeps what it finished, and the next ``run`` goes on from there.
        ``fresh`` computes again what an earlier attempt has already done, as a repeated attempt. If that is interrupted, ``run`` without ``fresh``
        goes on with it. ``retry`` tries a step that failed once more, and keeps everything that was finished."""
        stage = self._its(stage)
        need(stage != T.EVALUATION, "evaluate() scores an experiment, because that uses outer labels")
        return self._run(stage, confirm, fresh, retry, say)

    def evaluate(self, *, fresh: bool = False, retry: bool = False, say: Callable[[str], None] = print) -> Report:
        """Score the locked configuration with the labels of the rows each fold kept out. It fits nothing. The history gets an entry before a label
        is read. Calling this again only shows the result, unless ``fresh`` asks for another evaluation, which is another entry."""
        need(self.plan, f"{self.config.title}: PR 48 evaluated it. result() shows what it stored")
        need(T.EVALUATION in self.blueprint.actions, "PR 47 evaluated this configuration, and result() shows it" if self.plan.folds else
             "nothing of this context is computed here" if self.plan.contexts[0].startswith("outer_") else
             "a pair context scores rows that Stage 4 learns from, and no outer row. Plan a fold, or context=\"outer_0\"")
        work = self.work(T.EVALUATION, fresh)
        need(not work.missing, f"{listed(work.missing[:4])} did not run yet. evaluate() scores a complete experiment")
        policies = [r.verify(n)["record"] for n, r in work.found.items() if n.startswith("policy.")]
        need(not policies or any(r["status"] == "locked" for r in policies), "the policy found no cut on the fitting rows of any fold, so there is "
             f"no action to score: {policies and policies[0].get('reason')}")
        return self._run(T.EVALUATION, None, fresh, retry, say)

    def _so_far(self, fresh: bool) -> List[str]:
        """The attempts at this experiment. None of them may be running, except beside a repeated one."""
        mine = self.attempts()
        busy = [a.id for a in mine if a.state == H.RUNNING]
        need(fresh or not busy, f"attempt {listed(busy)} runs this experiment now. Wait for it, or start a repeated one with fresh=True")
        return [a.id for a in mine]

    def _run(self, stage: Optional[str], confirm: Optional[str], fresh: bool, retry: bool, say: Callable[[str], None]) -> Report:
        self._blueprint = None
        b, folder, before = self.blueprint, self.lab.folder, self._so_far(fresh)
        work = self.work(stage, fresh)
        stop = self._obstacles(work, stage, retry)
        need(not stop, ". ".join(stop))
        if not work.todo:
            say("nothing is left to run")
            return self.stage(stage) if stage not in (None, T.EVALUATION) else self.result()
        self._confirmed(work, stage, fresh, confirm)
        given, began, last = self._given(work), time.perf_counter(), work.chain[-1] if work.chain else None
        with ExitStack() as held:
            with folder.alone() as add:                              # from this check to the start record, no other process can start the same
                need(fresh or self._so_far(fresh) == before, "another attempt at this experiment was started in the meantime. Nothing was run. Start "
                     "this again to go on from what it has done")
                attempt = folder.new_attempt()
                held.enter_context(attempt.lock())
                common = dict(execution=last.start["execution"] if last else attempt.id, continues=last.id if last else None,
                              front_end=self.lab.front_end, machine=V.machine())
                add(H.STARTED, dict(attempt=attempt.id, arm=self.config.arm, configuration=self.config.identity, specification=self.specification,
                                    **common))
                H._files().write_new(attempt.path / "configuration.json", (json.dumps(self.config.to_dict(), indent=1) + "\n").encode("utf-8"))
                attempt.store.start(seeds=b.specification["seeds"], code_files=T.CODE, plan=dict(
                    attempt=attempt.id, began=H.now(), **common, specification=b.specification, basis=self.lab.basis._asdict(),
                    store=str(self.lab.stores.root), request=dict(self.request, stage=stage, fresh=fresh), mode=self.mode(work), todo=list(work.todo),
                    steps=given, configuration=PL._configuration(self.config, self.plan.changed), stage2_contract=self.plan.contract,
                    planned_fits=owed(work.fits), confirmation=dict(code=confirm, stage=stage, fresh=fresh, fits=sorted(work.fits)) if work.fits else
                    None))
            self.execution = common["execution"]                     # from here on this object shows and continues what it started
            say(f"attempt {attempt.id}" + (f", continues {last.id}" if last else ""))
            try:
                state, reason = self._follow(attempt, work, say)
            except BaseException as exc:
                who = "stopped by the user" if isinstance(exc, KeyboardInterrupt) else f"{type(exc).__name__}: {exc}"
                self._close(attempt, H.INTERRUPTED, who, began)
                say("stopped. What was finished is kept, and run() goes on from there")
                raise
            self._close(attempt, state, reason, began)
        say(f"attempt {attempt.id}: {state}" + f". {reason}" * bool(reason))
        return self.lab.attempt(attempt.id)

    def _confirmed(self, work: Work, stage: Optional[str], fresh: bool, given: Optional[str]) -> None:
        """Whether somebody confirmed these fits: with the code of the present review, or with one that this execution was started with, for what is
        left of the run that was reviewed then."""
        if not work.fits:
            return
        if not given:
            raise Unconfirmed(f"this would make {owed(work.fits)}. Nothing was run. review({'' if stage is None else repr(stage)}) shows the plan "
                              "and the code that confirms it")
        if given == self._code(work, stage, fresh):
            return
        covered, why = self._left_of(given, work, stage)
        if not covered:
            raise Unconfirmed(f"the code {given!r} does not confirm this run. {why}. Nothing was run. Look at review() again")

    def _left_of(self, given: str, work: Work, stage: Optional[str]) -> Tuple[bool, str]:
        """Whether this work is what is left of the run that was reviewed with this code, and if not, why.

        Every step has to be one that was shown then, and every fit one that never finished. What they read has to be the very result that was
        reviewed, or one that a run under this code has made since. The first start with the code holds what was reviewed."""
        another = ("It stands for another specification, for other fits or for fits on other results. Since that review a setting, the code, the "
                   "environment or a result to be reused has changed, or another stage was asked for")
        under = [a for a in work.chain if (a.start["confirmation"] or {}).get("code") == given and a.start["confirmation"]["stage"] == stage]
        if not under:
            return False, another
        first, done = under[0].start, {r["node"] for a in work.chain for r in a.finished().values()}
        if not (set(work.todo) <= set(first["todo"]) and set(work.fits) <= set(first["confirmation"]["fits"]) - done):
            return False, another
        made = {r["content_sha256"] for a in under for r in a.finished().values()}
        reviewed = {n: s["receipt"] for n, s in first["steps"].items()}
        other = [n for n, r in self._read(work).items() if n not in reviewed or (r != reviewed[n] if reviewed[n] else r not in made)]
        return not other, f"{listed(other[:3])} {'is not the result' if len(other) == 1 else 'are not the results'} this code was given for"

    def _given(self, work: Work) -> Dict[str, Dict[str, Any]]:
        """Every step of the attempt and every result it reads, with the place of each. The sealed ones are hashed here."""
        b, p = self.blueprint, self.plan
        read = list(dict.fromkeys(x for n in work.todo for x in b.reads[n]))
        sealed = [x for x in read if x not in b.actions]
        nodes = [*(x for x in sealed if x in p.nodes), *(n for n in work.todo if n in p.parents)]   # a fixed choice is decided on the sealed lock
        streams = any(x in p.requests for x in sealed)
        files = tuple(f for f in p.files if f["name"] in sealed or (streams and f["name"] == "sealed streams"))
        if nodes or files:
            here = PL.availability(dataclasses.replace(p, nodes={n: KEEP for n in nodes}, files=files), self.lab.stores)
            wrong = [f"{n} was refused: {why}" for n, why in here["refused"].items()] or [f"{n} is missing" for n in here["missing"]]
            if wrong:
                raise (ExperimentError if here["refused"] else MissingResults)(
                    f"the store {here['store']} does not have the sealed results this run reads. {'; '.join(wrong[:4])}. Name another store with "
                    "store=..., or compute them again with again=\"everything\"")
        out = {n: dict(contract_sha256=b.digests[n], source="sealed", receipt=b.digests[n]) for n in sealed}
        out.update({n: dict(contract_sha256=b.digests[n], source=r.source, receipt=r.receipt) for n, r in work.found.items() if n in read})
        return {**out, **{n: dict(contract_sha256=b.digests[n], source="to do", receipt=None) for n in work.todo}}

    def _follow(self, attempt: H.Attempt, work: Work, say) -> Tuple[str, str]:
        """Start the worker, show what it does, and say how it ended."""
        recorded = PL.seal()["nodes"] if self.lab.basis.sealed else {}
        told = _Progress(work.todo, {n: f"{duration(recorded[n]['seconds'])} in {self.lab.recorded_by}" for n in work.todo if n in recorded}, say)
        code = self.lab.start(attempt.path, told)
        left = [n for n in work.todo if not attempt.store.receipt_path(n).is_file()]
        if code == 0 and not left:
            return H.COMPLETED, ""
        why = told.stopped or dict(step=left[0] if left else "", cause="crash", error=f"the worker ended with code {code} and gave no reason. Its last "
                                   f"words are in {attempt.path / 'worker.log'}")
        return H.FAILED, f"{why['step'] + ': ' if why['step'] else ''}{why['cause'].replace('_', ' ')}: {why['error']}"

    def _close(self, attempt: H.Attempt, state: str, reason: str, began: float) -> None:
        tally, seconds = attempt.tally(), round(time.perf_counter() - began, 1)
        done = sorted(r["node"] for r in attempt.finished().values())
        attempt.store.write("end", dict(state=state, reason=reason, seconds=seconds, ended=H.now(), finished=done, **tally))
        self.lab.folder.record(H.ENDED, attempt=attempt.id, arm=self.config.arm, state=state, reason=reason[:300], seconds=seconds, **tally)

    # ------------------------------------------------------------------------------------------------ looking at the results
    def stage(self, stage: Union[int, str], context: Optional[str] = None) -> Report:
        """One stage as it stands: its settings, what it read, what it learned, its locks and where each result is."""
        from . import results
        stage = self._its(stage)
        return results.stage(self, "stage2" if stage == ROUTER else stage, context)

    def load(self, step: str, key: Optional[str] = None) -> Any:
        """The stored result of a step, such as ``outer_0.xgb_producer``, hashed first and read for this call alone: a fitted object, or a table
        for a step that stores one row per customer. ``stage()`` lists the steps and what each holds."""
        from . import results
        return results.load(self, step, key)

    def table(self, fold: int):
        """The rows a fold kept out, one line each, with what every stage said about them and the final action. No label is read."""
        from . import results
        return results.table_of(self, fold)

    def result(self) -> Report:
        """The outcome: calls, final actions and cuts in every fold, and the measures if it was evaluated."""
        from . import results
        return results.result(self)

    def compare(self, other: Union["Experiment", str] = "reference") -> Report:
        """What differs from another experiment of this arm, or from the sealed reference: settings, actions, and measures if both have them."""
        from . import results
        return results.compare(self, other)

    def agreement(self) -> Report:
        """For Stages 1 to 3 refitted with the reference settings: how close every stage came to its sealed model."""
        from . import agreement
        return agreement.report(self)


# =========================================================================== small helpers
def _stage(stage: Union[None, int, str]) -> Optional[str]:
    if stage is None:
        return None
    name = f"stage{stage}" if str(stage) in ("1", "2", "3", "4") else str(stage)
    need(name in (*T.GROUPS, ROUTER) and not isinstance(stage, bool), f'stage = {stage!r}: unknown. Use 1, 2, 3, 4, "features", "scores", "policy" or '
         '"router"')
    return name


def part(asked: Mapping[str, Any]) -> str:
    """The part of the data an experiment covers, and the stage a run was limited to."""
    at = f"fold {asked['fold']}" if asked["fold"] is not None else asked["context"] or "all folds"
    return at + f", {NAMED.get(asked.get('stage'))} alone" * bool(asked.get("stage")) + f", again {listed(asked['again'])}" * bool(asked["again"])


def fits(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{n:,} {STEP_FITS[k]}" for k, n in counts.items() if n) or "none"


def owed(planned: Mapping[str, Mapping[str, Tuple[int, int]]]) -> str:
    """The fits these steps make. PR 47's ledger gives a range where a fit can depend on another one's result."""
    low, high = Counter(), Counter()
    for f in planned.values():
        for kind, (a, b) in f.items():
            low[kind] += a
            high[kind] += b
    return listed([counted(high[k], f"{STEP_FITS[k]} fit") if low[k] == high[k] else f"{low[k]:,} to {high[k]:,} {STEP_FITS[k]} fits" for k in high]) \
        or "no fit"


def _done(work: Work) -> str:
    by = Counter(r.source for r in work.found.values())
    return ", ".join(f"{counted(n, 'step')} in attempt {a}" for a, n in by.items()) or "nothing"


def _todo(work: Work) -> str:
    groups = Counter(T.group(n) for n in work.todo)
    return counted(len(work.todo), "step") + (": " + ", ".join(f"{NAMED[g]} {n}" for g, n in groups.items()) if groups else "")


#: The part of a contract that differs, for a reader. The first one that differs is named, because the others usually follow from it.
MOVED = (("settings", "a setting they were made with differs"), ("policy", "they are for another policy"), ("cuts", "the cuts differ"),
         ("choice", "the Stage 3 choice differs"), ("action", "they were made in another way"), ("parents", "what they read differs"),
         ("producers", "the models that scored them differ"),
         ("context", "they were made on other rows"), ("rows", "they were made on other rows"), ("target", "they score other rows"),
         ("workbench", "the workbench code changed"), ("code", "the code changed"), ("environment", "Python or a package changed"))


def _moved(old: Mapping[str, Any], new: Mapping[str, Any]) -> str:
    flat = lambda c: {**{k: v for k, v in c.items() if k != "pr47"}, **c.get("pr47", {})}
    a, b = flat(old), flat(new)
    differ = [k for k in {**a, **b} if a.get(k) != b.get(k)]
    return next((said for key, said in MOVED if key in differ), f"their contract differs in {listed(differ[:3])}")


class _Progress:
    """Turns what the worker reports into short lines: a step starts, how far it is every now and then, and how it ended."""

    def __init__(self, steps: Sequence[str], recorded: Mapping[str, str], say: Callable[[str], None]):
        self.steps, self.recorded, self.say, self.stopped, self._at = list(steps), recorded, say, None, 0.

    def __call__(self, e: Mapping[str, Any]) -> None:
        kind, name = e["event"], e.get("step", "")
        where = f"[{self.steps.index(name) + 1}/{len(self.steps)}] {name}" if name in self.steps else name
        if kind == "started":
            self._at = time.monotonic()
            took = f", {self.recorded[name]}" if name in self.recorded else ""
            self.say(f"{where}: started" + f", {counted(e['fits'], 'fit')}" * bool(e["fits"]) + took)
        elif kind == "progress" and time.monotonic() - self._at >= EVERY:
            self._at = time.monotonic()
            self.say(f"{where}: {e['done']} of {e['of']} fits after {duration(e['seconds'])}")
        elif kind == "finished":
            self.say(f"{where}: done in {duration(e['seconds'])}" + (f". NOT AS PLANNED: {e['outside']}" if e["outside"] else ""))
        elif kind == "stopped":
            self.stopped = e
        elif kind == "note":
            self.say(e["text"])


# =========================================================================== the worker process
def start_worker(path: Path, hear: Callable[[Mapping[str, Any]], None]) -> int:
    """Run ``steps.main`` for an attempt in a new Python process with the registered settings, pass on what it says, and return its exit code.

    The process is started by its own command line and not through ``multiprocessing``. On Windows that would import the calling script or
    notebook again. It needs no console, and an interruption here ends it together with every process it has started, a solver included."""
    try:
        import psutil
        born = psutil.Process().create_time()
    except ImportError:
        born = 0.
    command = [sys.executable, "-u", "-c", "import sys; from cascade_workbench import steps; sys.exit(steps.main())", str(path), str(os.getpid()),
               repr(born)]
    hidden = dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == "nt" else {}
    log, process = path / "worker.log", None
    try:
        with open(log, "xb") as out:
            process = subprocess.Popen(command, cwd=M.BANK, env=V.worker_env(), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, **hidden)
        with open(log, "r", encoding="utf-8", errors="replace") as said:
            while True:
                over = process.poll() is not None                    # before reading, so that its last words are never lost
                for line in _lines(said):
                    hear(line)
                if over:
                    return process.returncode
                time.sleep(.2)
    except BaseException:
        _end(process)
        raise


def _end(process: Optional[subprocess.Popen]) -> None:
    """End a worker with everything it has started. A second interruption does not keep it alive. What cannot be ended from here ends by itself as
    soon as its attempt is closed (``steps._outlive``)."""
    until = time.monotonic() + 30
    while process is not None and process.poll() is None and time.monotonic() < until:
        try:
            EX.terminate(SimpleNamespace(pid=process.pid, is_alive=lambda: process.poll() is None, terminate=process.kill, join=process.wait))
        except KeyboardInterrupt:
            continue
        except Exception:                                            # taskkill was refused or was itself ended
            time.sleep(.2)


def _lines(log) -> List[Dict[str, Any]]:
    """The complete lines the worker has added, where they are its own. Anything else a library printed stays in the log."""
    out = []
    while True:
        at = log.tell()
        line = log.readline()
        if not line.endswith("\n"):
            log.seek(at)                                             # half a line: read it again when the rest is there
            return out
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and "event" in event:
            out.append(event)
