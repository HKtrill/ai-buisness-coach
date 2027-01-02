"""The corrected cascade on its development rows, one stage after another, with the models that are stored. Nothing is fitted.

    from cascade_workbench import replay
    run = replay.Replay(lab.experiment(WorkbenchConfig.reference("opaque")))      # all five folds. fold=0 takes one
    run.open()                                     # the raw rows and the stored models of every fold, each file hashed before it is opened
    run.features()                                 # the as-of features of Stages 1 to 3
    run.stage1(), run.stage2(), run.stage3()
    run.meta_features(), run.stage4()              # for GLASS: run.votes(), run.stage4()
    run.verify()                                   # PR 47's own path in one call, and the registered comparisons of the gate
    show.decisions(run.evidence())                 # the exhibits of the presentation layer, made of these fresh values

**Both cascades.** The configuration says which one it is. The steps, their order, how they fail, are compared and count as valid are the same for OPAQUE and
GLASS, and are written once. What differs is what a stage computes (``replay_steps``) and what the step before Stage 4 makes: the six inputs of OPAQUE's
arbiter (``meta_features``), or the votes of GLASS's formula (``votes``).

**One step, one call.** Each call computes one stage in every fold, from what the calls before it have made, and with the models of that fold
(``replay_steps``). The values are new: they come from the raw rows and the models, and a stored value is never taken for one. The router gives both passes,
the route and its confidence in one call, because Pass 2 looks only at what Pass 1 has left. Every other step can be looked at by itself.

**What is compared.** Each step compares its values with the stored ones at once, by the contract that the gate registered for an outer fold
(``replay_checks``). A value that breaks it stops the step with a ``Mismatch``, which names the stage, the fold and the field.

**A step that fails has no result.** As soon as a step starts again, what it gave before no longer counts. If it then ends with an error, of whatever kind, the
step and everything made from it are refused until it has been run again. Neither its earlier values nor stored ones take the place of the missing ones. What
does not hang on it stays. ``failed`` keeps what there is to look at: the error, the values computed so far, the comparison, and what the step had given
before, under the name ``earlier``.

**What belongs together.** A run belongs to one experiment, with its configuration and its folds. To use another one, make another run. Every step remembers
by digests what it has read: the values of earlier steps, and of the opened folds the receipts and cuts of the models that it uses, its rows, and the stored
values that it was compared with. It looks again before anybody reads it. So a step that was left out, one that was changed, and one that was made from
something older are refused, with the call that puts it right (``OutOfOrder``). A step that is run again and gives the same values leaves everything after it
valid.

**Which models.** For the accepted reference they come from ``reference.load``, which authenticates every record and file. For an experiment of your own
they are the ones it has fitted and the sealed ones it reuses, as ``Experiment.load`` gives them. An experiment that is not complete has none, and is
refused: the models of the reference never stand in for it.

One thread and one job, as in every registered run. A forest that adds its trees in several threads can differ in the last digit from run to run."""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from time import perf_counter
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterator, List, Mapping, NamedTuple, Optional, Set, Tuple

import numpy as np
import pandas as pd

from . import attribution as A
from . import exact as X
from . import failures
from . import manifest as M
from . import reference as R
from . import replay_checks as K
from . import replay_steps as S
from . import rulebook as B
from .configuration import WorkbenchConfig
from .presentation import evidence as E
from .presentation.exhibit import Scope
from .views import counted, listed


class Step(NamedTuple):
    """A step of a run: what it makes, the call that makes it, the section of the notebook it belongs to, and the steps it reads."""
    what: str
    call: str
    section: int
    reads: Tuple[str, ...]


STEPS = MappingProxyType(dict(
    models=Step("the opened rows and models", "open()", 4, ()),
    features=Step("the features", "features()", 4, ("models",)),
    stage1=Step("Stage 1", "stage1()", 5, ("models", "features")),
    stage2=Step("Stage 2", "stage2()", 6, ("models", "features")),
    stage3=Step("Stage 3", "stage3()", 7, ("models", "features")),
    inputs=Step("the inputs of Stage 4", "meta_features()", 8, ("stage1", "stage2", "stage3")),
    stage4=Step("Stage 4", "stage4()", 8, ("models", "inputs"))))
#: The same for each cascade. The formula of GLASS reads the outputs of the three stages itself, and has to agree with the votes that were made before it.
STEPS_OF = MappingProxyType(dict(opaque=STEPS, glass=MappingProxyType(dict(
    STEPS, inputs=Step("the votes of Stage 4", "votes()", 8, ("models", "stage1", "stage2", "stage3")),
    stage4=Step("Stage 4", "stage4()", 8, ("models", "stage1", "stage2", "stage3", "inputs"))))))
STAGES = ("stage1", "stage2", "stage3", "stage4")
REPEATED = "sealed result, repeated here from the raw rows"
DOUBTED = "NOT VERIFIED: the last check of the whole run failed on these values"
WORDS = MappingProxyType({"positive": 1, "negative": 0, "abstain": -1})


class ReplayError(RuntimeError):
    """A run cannot do what was asked. The message says why, and what to do."""


class OutOfOrder(ReplayError):
    """A step needs something that is missing, was changed, or is older than what it was made from."""


class Mismatch(ReplayError):
    """Fresh values do not repeat the stored ones."""


def need(ok: Any, message: str, kind: type = ReplayError) -> None:
    if not ok:
        raise kind(message)


class Part(NamedTuple):
    """What a step has made: arrays by fold and name, their digests, the digests of what it has read, how it compares, its fits and its time. ``views``: how
    its numbers become the tables that a stage reads, by fold and stage."""
    arrays: Dict[int, S.Arrays]
    digests: Dict[int, str]
    read: Dict[str, Dict[int, str]]
    blocks: Dict[int, Dict[str, Any]]
    fits: int
    seconds: float
    views: Mapping[Tuple[int, int], S.View] = MappingProxyType({})


class Verified(NamedTuple):
    """A verification that held: its comparisons, what every step was at that time, and how long it took."""
    blocks: Dict[str, List[Dict[str, Any]]]
    about: Dict[str, Tuple[Any, Any]]
    seconds: float


class Replay:
    """The stages of one configuration in its folds (module docstring)."""

    def __init__(self, experiment):
        from .experiments import Experiment
        x = experiment
        need(isinstance(x, Experiment), f"a replay needs an experiment and not a {type(x).__name__}. It names the configuration and the folds, as in "
             "lab.experiment(WorkbenchConfig.reference(\"opaque\"))")
        need(x.plan is not None, f"{x.config.title} is a design of PR 48. Its stored actions can be read, and its stages cannot be run here")
        need(x.plan.folds, "one context has no Stage 4. Take a fold, as in lab.experiment(configuration, fold=0), or all of them")
        need(x.config.values("stage2"), f"{x.config.title} leaves out Stage 2, so there is no router to run. result() shows such an experiment")
        self._x, self._folds, self._accepted = x, tuple(sorted(x.plan.folds)), _uses_accepted_models(x)
        self.steps = STEPS_OF[x.config.arm]                          # what it does, in this order
        self._fold: Dict[int, S.Fold] = {}                           # the opened folds. Empty while they are opened anew, and after that failed
        self._parts: Dict[str, Part] = {}                            # the result of every step whose last run succeeded, and of no other
        self._failures: Dict[str, Dict[str, Any]] = {}               # the steps whose last run failed, the latest one last
        self._verified: Optional[Verified] = None
        self._doubted: Dict[str, Tuple[Any, Any]] = {}               # what every step was when a verification failed
        self._trust, self._stands, self._seen = None, {}, 0

    def __repr__(self) -> str:
        have, lost = self._valid(), [self.steps[n].what if n in self.steps else "the verification" for n in self._failures]
        return (f"<Replay of {self.config.title}, {self.where()}: {listed([self.steps[n].what for n in have]) or 'nothing computed yet'}" +
                f". Without a valid result: {listed(lost)}" * bool(lost) + ">")

    @property
    def x(self):
        """The experiment of this run. Like its folds and its models it cannot be exchanged: another one needs a run of its own."""
        return self._x

    @property
    def folds(self) -> Tuple[int, ...]:
        return self._folds

    @property
    def accepted(self) -> bool:
        """Whether all models are those of the accepted reference."""
        return self._accepted

    # ------------------------------------------------------------------------------------------------ what this run is
    @property
    def config(self) -> WorkbenchConfig:
        return self.x.config

    @property
    def arm(self) -> str:
        """Which of the two cascades this is, ``opaque`` or ``glass``."""
        return self.x.config.arm

    def alone(self, fold: int):
        """This configuration on one fold of the run, as an experiment. Some exhibits show one fold at a time, such as ``show.router``."""
        return self.x.lab.experiment(self.config, fold=self._known(fold))

    def where(self) -> str:
        return "outer rows of all 5 folds" if len(self.folds) == E.BLOCKS else f"outer rows of fold{'s' * (len(self.folds) > 1)} {listed(self.folds)}"

    def standing(self) -> Tuple[str, str]:
        """What the values of this run may be used for, and why (``results.standing``)."""
        from . import results
        if self._in_doubt():
            return DOUBTED, "PR 47's own path or a recorded value contradicts them, or the check could not be finished. run.failed says more"
        worth, because = results.standing(self.x)
        return REPEATED if worth == results.SEALED else worth, because

    def scope(self, mode: str = E.MODES[E.REPLAY], fold: Optional[int] = None) -> Scope:
        """What an exhibit about this run says of itself."""
        worth = self.standing()[0]
        rows = sum(len(f.X) for k, f in self._fold.items() if fold in (None, k)) or None
        return Scope(self.config.title, self.where() if fold is None else f"outer rows of fold {fold}", mode, E.STANDINGS.get(worth, worth), rows)

    # ------------------------------------------------------------------------------------------------ steps and their order
    def part(self, name: str, reader: str = "This view") -> Part:
        """The result of a step, if it may be read: its last run succeeded, nobody has changed it, and everything it was made from is still the same."""
        self._same_results(reader)
        return self._sound(name, reader, set())

    def _sound(self, name: str, reader: str, seen: Set[str]) -> Part:
        """The same for one step and those before it. ``seen``: the steps that were looked at already for the same question."""
        s, part = self.steps[name], self._parts.get(name)
        if name in seen:
            return self._parts[name]
        again = f"Run {s.call} (Section {s.section})"
        if part is None and name in self._failures:
            raise OutOfOrder(f"{reader} reads {s.what}, and that has no valid result: its last run {self._ended(name)}. Nothing earlier and nothing stored "
                             f"stands in for it. run.failed says more. {again}. If it gives the values that it gave before, what follows it is valid again")
        need(part is not None, f"{reader} reads {s.what}, and this run has none yet. {again} and what follows it", OutOfOrder)
        moved = [k for k in self.folds if _digest(part.arrays[k]) != part.digests[k]]
        need(not moved, f"{reader} reads {s.what}, and somebody has changed it in fold {listed(moved)} since it was computed. {again} and what follows it",
             OutOfOrder)
        for r in s.reads:
            self._sound(r, reader, seen)
            need(self._given(r, name, part.arrays) == part.read[r], f"{reader} reads {s.what}, which was made from other values of {self.steps[r].what} than "
                 f"the present ones. {again} and what follows it", OutOfOrder)
        seen.add(name)
        return part

    def _given(self, name: str, to: str, made: Mapping[int, S.Arrays]) -> Dict[int, str]:
        """What a step is for another one that reads it. For most that is the digest of their values. Of the opened folds it is what the reader stands on: this
        configuration, the rows, the models that the reader uses with their cuts, and the stored values that it is compared with. So another model of
        Stage 3 leaves Stage 1 as it is, and the same model with other rows leaves nothing."""
        part = self._parts[name]
        if name != "models":
            return dict(part.digests)
        return {k: _text(dict(configuration=self.config.identity, rows=part.digests[k], **S.basis(self._fold[k], to, made[k]))) for k in self.folds}

    def _same_results(self, reader: str) -> None:
        """An experiment of your own can be run again while this run is open. Then its cuts, its evaluation and its labels are about other results than the
        models that are open here. Nothing can change its results without another file in its history."""
        if self.accepted or "models" not in self._parts:
            return
        files = _files_of(self.x)
        if files != self._seen:
            need(S.results_of(self.x) == self._stands, f"{reader} belongs to results of {self.config.title} that are no longer its present ones: it was run "
                 "again, or a result was lost. Run open() (Section 4) and what follows it", OutOfOrder)
            self._seen = files

    def _ended(self, name: str) -> str:
        f = self._failures[name]
        return f"ended with {'an' if f['error'][0] in 'AEIOU' else 'a'} {f['error']}" + (f" in fold {f['fold']}" if f["fold"] is not None else "")

    def _look(self, names) -> Tuple[Dict[str, Part], Dict[str, str]]:
        """Those of some steps that may be read now, and for each of the others why not."""
        out, why, seen = {}, {}, set()
        try:
            self._same_results("This view")
        except OutOfOrder as exc:
            return {}, dict.fromkeys(names, str(exc))
        for name in names:
            try:
                out[name] = self._sound(name, "This view", seen)
            except OutOfOrder as exc:
                why[name] = str(exc)
        return out, why

    def _valid(self) -> Dict[str, Part]:
        return self._look(self.steps)[0]

    @contextmanager
    def _running(self, name: str) -> Iterator[Dict[str, Any]]:
        """While a step runs, it has no result. If it ends with an error, of whatever kind, it has none afterwards either, and ``failed`` gets what there is to
        look at. The step says in the dictionary that it gets here how far it came."""
        earlier, at = self._parts.pop(name, None), dict(fold=None)
        self._failures.pop(name, None)
        try:
            yield at
        except BaseException as error:
            broken = at.pop("broken", ())
            self._failures[name] = dict(step=name, error=type(error).__name__, said=str(error), **at, earlier=earlier)
            failures.attach(error, step=name, fold=at["fold"], fields=list(broken))
            raise

    @property
    def failed(self) -> Optional[Dict[str, Any]]:
        """The last step that failed and was not run again with success since, for whoever looks for the reason: ``step`` and ``fold``, ``error`` and ``said``,
        the values that were computed (``fresh``) and their comparison (``block``, or ``blocks`` after ``verify``). ``earlier`` is what the step had given
        before. It is there to compare with, and it is no result of this run any more."""
        return dict(list(self._failures.values())[-1]) if self._failures else None

    def _make(self, name: str, compute: Callable[[int], Tuple[S.Arrays, Dict[int, S.View]]]):
        """Do a step in every fold, count its fits, and compare it with the stored values before anything can read it."""
        what, seen = self.steps[name].what, set()
        reader = what[0].upper() + what[1:]
        self._same_results(reader)
        for r in self.steps[name].reads:                             # a step that may not start yet has not failed, so what there is stays
            self._sound(r, reader, seen)
        began = perf_counter()
        with self._running(name) as at:
            arrays, views, blocks = {}, {}, {}
            with _Alone() as alone:
                for k in self.folds:
                    at["fold"] = k
                    arrays[k], shown = compute(k)
                    views.update({(k, stage): v for stage, v in shown.items()})
                at["fold"] = None
            for k, fresh in arrays.items():
                at["fold"] = k
                blocks[k] = K.step(f"{what}, fold {k}", self._fold[k], fresh)
                if blocks[k]["status"] not in (*K.HOLDS, K.NOTHING):
                    at.update(fresh=fresh, block=blocks[k], broken=K.facts({"": [blocks[k]]}))
                    raise Mismatch(
                        f"{what} of fold {k} does not repeat the stored result: {K.broken(blocks[k])}. Nothing stored was taken instead. The computed values "
                        f"and the comparison are in run.failed. python -m cascade_workbench gate status {self.arm} says whether the accepted models, the "
                        "code and the packages are still those of the accepted run")
            self._keep(name, arrays, {r: self._given(r, name, arrays) for r in self.steps[name].reads}, blocks, alone.fits, began, views)
        return _exhibits().computed(self, name)

    def _keep(self, name: str, arrays: Dict[int, S.Arrays], read, blocks, fits: int, began: float, views=MappingProxyType({})) -> None:
        """The result of a step with its digests. Nothing can write into the arrays from here on."""
        for a in (a for mine in arrays.values() for a in mine.values()):
            a.setflags(write=False)
        self._parts[name] = Part(arrays, {k: _digest(a) for k, a in arrays.items()}, read, blocks, fits, perf_counter() - began, views)

    def open(self):
        """Open the raw rows and the stored models of every fold. Records and files are authenticated first, and nothing is scored. While this runs, and if it
        fails, no step has a valid result. Steps that were made from the very same models and rows are valid again after it."""
        began = perf_counter()
        with self._running("models") as at:
            self._fold, folds, files = {}, {}, _files_of(self.x)
            if self.accepted:
                self._trust = R._trust()
            for k in self.folds:
                at["fold"] = k
                folds[k] = S.accepted_fold(self._trust, self.x.lab.stores, self.arm, k) if self.accepted else S.experiment_fold(self.x, k)
                if self.arm == "glass":                              # a router whose record contradicts itself is not used by any later step
                    B.pass2_population(folds[k].bundle["upstream"][1])
            at["fold"] = None
            stands = {} if self.accepted else S.results_of(self.x)
            arrays = {k: dict(rows=f.X.index.to_numpy(np.int64), refused=f.refused, raw=f.X.to_numpy(float)) for k, f in folds.items()}
            self._fold, self._stands, self._seen = folds, stands, files
            self._keep("models", arrays, {}, {}, 0, began)
        return _exhibits().opened(self)

    def features(self):
        """The features of Stages 1 to 3 as of the contact day of each row, with the history behind them."""
        return self._make("features", lambda k: S.features(self._fold[k].bundle, self._fold[k].X))

    def stage1(self):
        """Stage 1 in every fold: the network or the regression, its sigmoid map, and the call at the cut."""
        return self._make("stage1", lambda k: (S.stage1(self._fold[k].bundle, self.frame(1, k)), {}))

    def stage2(self):
        """Stage 2 in every fold: both forests with their cuts, or the rules in the order in which they are tried, then the route, and what Stage 4 reads of
        it."""
        return self._make("stage2", lambda k: (S.stage2(self._fold[k].bundle, self.frame(2, k)), {}))

    def stage3(self):
        """Stage 3 in every fold: the raw score, the calibrated probability, and the call at the cut."""
        return self._make("stage3", lambda k: (S.stage3(self._fold[k].bundle, self.frame(3, k)), {}))

    def _before(self, k: int) -> S.Arrays:
        """What Stages 1 to 3 gave for the rows of a fold."""
        return {n: v for s in STAGES[:3] for n, v in self._parts[s].arrays[k].items()}

    def meta_features(self):
        """The six inputs of OPAQUE's Stage 4 for every row, put together from the fresh outputs of Stages 1 to 3."""
        need(self.arm == "opaque", f"{self.config.title}: the arbiter of OPAQUE reads these six numbers. In GLASS three voters speak: run.votes()")

        def compute(k: int) -> Tuple[S.Arrays, Dict[int, S.View]]:
            frame = S.meta_features(self._before(k), self._fold[k].X.index)
            return dict(meta=frame.to_numpy(float)), {4: S.View(list(frame), dict(frame.dtypes))}
        return self._make("inputs", compute)

    def votes(self):
        """The votes of GLASS's Stage 4 for every row, from the fresh outputs of Stages 1 to 3: what each voter estimates, how it votes, how sure it is and
        what it weighs (``replay_steps.votes``)."""
        need(self.arm == "glass", f"{self.config.title}: only the formula of GLASS lets the stages vote. The arbiter of OPAQUE reads six numbers: "
             "run.meta_features()")
        return self._make("inputs", lambda k: (S.votes(self._fold[k].bundle, S.formula_inputs(self._before(k), self._fold[k].X.index)), {}))

    def stage4(self):
        """Stage 4 in every fold. OPAQUE: the arbiter's score of the six inputs, and the native call at its cut. GLASS: the terms of the formula, the margin
        that they add up to, and the native call, which is positive only above 0. Each term has to be the vote that ``votes`` has shown: its weight times
        its confidence, within the registered tolerance."""
        def compute(k: int) -> Tuple[S.Arrays, Dict[int, S.View]]:
            if self.arm == "opaque":
                return S.stage4(self._fold[k].bundle, self.frame(4, k)), {}
            made = S.stage4(self._fold[k].bundle, S.formula_inputs(self._before(k), self._fold[k].X.index))
            self._same_votes(k, made["formula_terms"])
            return made, {}
        return self._make("stage4", compute)

    def _same_votes(self, k: int, terms: np.ndarray) -> None:
        """Whether the sealed formula gives each vote the part that this run has shown for it."""
        from corrected_cascade.streams import TOLERANCE
        v = self._parts["inputs"].arrays[k]
        off = np.abs(v["weight"] * v["confidence"] * np.where(v["vote"] == 1, 1., -1.) - terms)
        far = int((~(off <= TOLERANCE)).sum())
        if far:
            raise failures.attach(Mismatch(f"Stage 4 of fold {k}: the formula gives {far:,} votes another part than votes() has shown, by up to "
                                           f"{np.nanmax(off):.3g}, where {TOLERANCE:g} is allowed"), fields=[
                dict(field="formula_terms", values=off.size, differing=far, largest=float(np.nanmax(off)), limit=TOLERANCE)])

    # ------------------------------------------------------------------------------------------------ looking at what there is
    def _known(self, fold: int) -> int:
        need(fold in self.folds and not isinstance(fold, bool), f"fold = {fold!r}: this run has fold {listed(self.folds)}")
        return int(fold)

    def _opened(self, fold: int, reader: str = "This view") -> S.Fold:
        k = self._known(fold)
        self.part("models", reader)
        return self._fold[k]

    def rows(self, fold: int) -> pd.DataFrame:
        """The raw rows of a fold that may be scored, in their registered order."""
        return self._opened(fold).X.copy()

    def refused(self, fold: int) -> np.ndarray:
        """The ids of the rows of a fold that no model scores, because there was not enough history on their contact day."""
        return self._opened(fold).refused.copy()

    def receipts(self, fold: int) -> Dict[str, str]:
        """The receipts by which the models of a fold were authenticated."""
        return dict(self._opened(fold).receipts)

    def models(self, fold: int) -> Tuple[Any, Any, Any, Any]:
        """The four stored models of a fold: the network or regression of Stage 1 with its map, the router, the Stage 3 producer, and the classifier or the
        formula of Stage 4. They are the objects that the steps use, so look and do not change them: a changed one no longer repeats the stored values, and
        the step says so."""
        bundle = self._opened(fold).bundle
        return (*bundle["upstream"], bundle["models"]["reference"]["model"])

    def forests(self, fold: int) -> Tuple[Any, Any]:
        """The two random forests of the router of a fold, for Pass 1 and Pass 2."""
        from corrected_stage4 import recovery4b as R4
        need(self.arm == "opaque", f"{self.config.title}: this router has rules and no forests. run.rules({fold}) has them")
        return tuple(R4.forests(self._opened(fold).bundle))

    def rules(self, fold: int) -> Tuple[B.Rule, ...]:
        """The rules of the router of a fold, in the order in which they are tried: those of Pass 1, then those of Pass 2 (``rulebook``)."""
        need(self.arm == "glass", f"{self.config.title}: this router has two forests and no rules. run.forests({fold}) has them")
        return B.rules(self._opened(fold).bundle["upstream"][1].router)

    def cuts(self, fold: int) -> Dict[str, float]:
        """The cuts of a fold: of Stage 1, of both passes, of Stage 3 on its raw score, and of Stage 4 (``replay_steps.cuts``)."""
        return S.cuts(self._opened(fold).bundle)

    def fitting_rows(self, fold: int) -> int:
        """How many rows the models of a fold have learned on."""
        first, _, producer, _ = self.models(fold)
        return int(first.corrected_fit_record()["fitting_rows"] if self.arm == "opaque" else producer.identity["fitting_rows"])

    def frame(self, stage: int, fold: int, rows: Any = None) -> pd.DataFrame:
        """What a stage reads in a fold: the features of Stage 1 or 3, the bins of Stage 2, or the inputs of Stage 4, which are six numbers in OPAQUE and the
        five values behind the votes in GLASS. ``rows``: some rows of this fold."""
        k, name = self._known(fold), "inputs" if _stage(stage) == 4 else "features"
        part = self.part(name, f"Stage {stage}")
        if stage == 4 and self.arm == "glass":
            return self._some(S.formula_inputs(self._before(k), self._fold[k].X.index), k, rows)
        view = part.views[k, stage]
        values = part.arrays[k]["meta" if stage == 4 else f"features{stage}"]
        return self._some(pd.DataFrame(values, columns=view.columns, index=self._fold[k].X.index).astype(view.types), k, rows)

    def known(self, stage: int, fold: int) -> np.ndarray:
        """For every row of a fold: how many rows of earlier contact days its features of a stage (1 to 3) were built from."""
        need(_stage(stage) < 4, "Stages 1 to 3 have features of their own")
        return self.part("features").arrays[self._known(fold)][f"history{stage}"].copy()

    def output(self, stage: int, fold: int, rows: Any = None) -> pd.DataFrame:
        """What a stage gave in a fold, one line for each row, with the values it made on the way. ``rows``: some rows of this fold. What has several values
        for a row, such as the terms of a model, is in ``terms``."""
        arrays = self.part(f"stage{_stage(stage)}").arrays[self._known(fold)]
        return self._some(pd.DataFrame({c: v for c, v in arrays.items() if v.ndim == 1}, index=self._fold[int(fold)].X.index), int(fold), rows)

    def terms(self, stage: int, fold: int, rows: Any = None) -> pd.DataFrame:
        """What each part of a model of GLASS adds for the rows of a fold: the terms of the regression (Stage 1) and of the EBM (Stage 3), in log-odds, or
        those of the formula (Stage 4), one column for each voter. ``explain`` has the same for some rows with the base value, the total and its checks."""
        need(self.arm == "glass", f"{self.config.title}: its models have no terms of their own that add up to a score. run.explain(stage, fold, rows) divides "
             "the margin of its boosted trees")
        need(_stage(stage) != 2, "stage = 2: a router of rules adds nothing up. show.fired(run, row) goes through its rules for one customer")
        k = self._known(fold)
        values = self.part(f"stage{stage}").arrays[k][{1: "lr_terms", 3: "ebm_terms", 4: "formula_terms"}[stage]]
        names = list(self.frame(1, k)) if stage == 1 else list(S.VOTERS) if stage == 4 else [str(n) for n in self.models(k)[2].serving.model.term_names_]
        return self._some(pd.DataFrame(values, columns=names, index=self._fold[k].X.index), k, rows)

    def ballots(self, fold: int, rows: Any = None) -> pd.DataFrame:
        """The votes of a fold as one table: for each voter of GLASS's formula its estimate, its vote, its confidence and its weight in this row."""
        need(self.arm == "glass", f"{self.config.title}: only the formula of GLASS lets the stages vote")
        k = self._known(fold)
        arrays = self.part("inputs").arrays[k]
        found = {(voter, what): arrays[what][:, i] for i, voter in enumerate(S.VOTERS) for what in S.VOTES}
        return self._some(pd.DataFrame(found, index=self._fold[k].X.index), k, rows)

    def _some(self, table: pd.DataFrame, fold: int, rows: Any) -> pd.DataFrame:
        """Some lines of a table by their row ids. Ids that were chosen in another fold, or in another run, are refused."""
        if rows is None:
            return table
        ids = pd.Index(list(rows))
        lost = int((~ids.isin(table.index)).sum())
        need(not lost, f"{lost:,} of {counted(len(ids), 'row')} are no scored rows of fold {fold}. They were chosen in another fold or another run. Choose "
             f"them again, as in run.rows({fold}).index[:5]", OutOfOrder)
        return table.loc[ids]

    def fold_of(self, row: int) -> int:
        """The fold that has kept a row out, and scores it."""
        need(isinstance(row, (int, np.integer)) and not isinstance(row, bool), f"row = {row!r}: a row id is a whole number, as in run.table().row")
        found = [k for k in self.folds if row in self._opened(k).X.index]
        need(found, f"row {row} is none of the scored rows of this run. run.choose() gives one, and run.rows(fold).index has them all")
        return found[0]

    def work(self) -> pd.DataFrame:
        """Every step of this run that has a valid result now: its rows, the fits it made, which are none, and the seconds it took."""
        rows, named = sum(len(f.X) for f in self._fold.values()), lambda text: text[0].upper() + text[1:]
        out = [dict(step=named(self.steps[n].what), rows=rows, fits=p.fits, seconds=p.seconds) for n, p in self._valid().items()]
        proof = self._proof()
        if proof:
            out.append(dict(step="Verification", rows=rows, fits=0, seconds=proof.seconds))
        return pd.DataFrame(out, columns=["step", "rows", "fits", "seconds"])

    def outdated(self) -> List[str]:
        """The steps that were run and have no valid result now, because they failed or because something they were made from is another one."""
        have = self._valid()
        return [s.what for n, s in self.steps.items() if n not in have and (n in self._parts or n in self._failures)]

    # ------------------------------------------------------------------------------------------------ the rows as evidence for the exhibits
    def table(self) -> pd.DataFrame:
        """Every row with what the stages said about it, in the columns that ``Experiment.table`` uses. A stage without a valid result has no columns here, and
        whoever asks for one of them gets the reason."""
        done, why = self._look(STAGES)
        if not done:                                                 # the first stage that was run says why it does not count, and else none was run
            raise OutOfOrder(next((why[s] for s in STAGES if s in self._parts or s in self._failures), "no stage has scored these rows yet. Run stage1() "
                                  "(Section 5) first"))
        parts = [pd.DataFrame({ours: self._parts[s].arrays[k][theirs] for s in done for ours, theirs in S.COLUMNS[s].items()}, index=pd.Index(
            self._fold[k].X.index, name="row")) for k in self.folds]
        return _Rows(pd.concat(parts, keys=self.folds, names=["fold", "row"]).reset_index()).without({
            c: said for s, said in why.items() for c in (*S.COLUMNS[s], *["action"] * (s == "stage4"))})

    def evidence(self, config: Optional[WorkbenchConfig] = None) -> E.Evidence:
        """The fresh rows in the form that every exhibit takes. ``config``: this configuration with another decision policy. That needs Stage 4.

        Stages without a valid result are not in it. An exhibit that needs one of them says so, and what to run.

        Labels come along for the accepted reference, under its native calls and under PR 47's kept selective policy, because PR 47 has evaluated both and
        these values repeat what it evaluated. Another policy is an experiment, also on the accepted models. For an experiment they come along once it was
        evaluated and their use for curves is entered in its history (``curves``)."""
        if config is not None:
            self.part("stage4", "The final action")
        config, frame, x = config or self.config, self.table(), self.x
        modes, result = dict.fromkeys(STAGES, E.REPLAY), x.result().data     # of every stage: whether one is missing is for its columns to say
        if "native_call" in frame:
            action, cuts = self.decided(config)
            frame["action"], modes["policy"] = np.concatenate([action[k] for k in self.folds]), E.REPLAY
            result.update(evaluation=None, folds={str(k): dict(result["folds"].get(str(k)) or {}, cuts=cuts[k]) for k in self.folds})
            x = x if config.identity == self.config.identity else x.lab.experiment(config, x.request["scope"], fold=x.request["fold"])
        y, why = self._labels(frame, config, x)
        worth, because = self.standing()
        return _Fresh(self.arm, config.title, self.folds, x=x, frame=frame, y=y, why=why, worth=worth, because=because, result=result, modes=modes,
                      population=self.where(), proofs={k: B.proof(f.bundle["upstream"][1]) for k, f in self._fold.items()} if self.arm == "glass" else None)

    def _labels(self, frame: pd.DataFrame, config: WorkbenchConfig, x) -> Tuple[Optional[np.ndarray], str]:
        """The labels of these rows, or None and the reason. ``x``: the experiment of this configuration, which can differ from the run in its policy."""
        if self._in_doubt():
            return None, ("The last verification of this run failed, so nobody can say that these are the values that were evaluated. run.failed says more. "
                          "verify() (Section 8) has to hold first.")
        if self.accepted and (config.values("policy")["family"] == "native" or _is_kept(config)):
            return self.x.lab.rows().y.loc[frame.row.to_numpy()].to_numpy(np.int8), ""
        from . import curves
        need(self.accepted or config.identity == self.config.identity, "an experiment is evaluated with its own policy. Make another experiment for another "
             "one")
        y, why = curves.labels(x, frame.row, whole=True)
        return y, why if y is not None or not self.accepted else (
            f"Labels come along for PR 47's native calls and its kept selective policy alone. Another policy is an experiment. {why}")

    # ------------------------------------------------------------------------------------------------ decisions
    def decided(self, config: Optional[WorkbenchConfig] = None) -> Tuple[Dict[int, np.ndarray], Dict[int, Optional[Dict[str, Any]]]]:
        """The final action of every row by fold, and the cuts that gave it: the fresh native calls and margins of a fold under the cuts that were locked on
        the fitting rows of that fold. 1, 0 or -1, and NaN for all rows of a fold in which no cut met the policy."""
        from . import procedures as P
        config, four = config or self.config, self.part("stage4", "The final action")
        other = [s for s in ("stage1", "stage2", "stage3", "stage4") if config.values(s) != self.config.values(s)]
        need(
            config.arm == self.arm and not other,
            f"{config.title} differs from this run in {listed([STEPS[s].what for s in other]) or 'its arm'}, and not only "
            "in its policy. Its calls would come from other models. Make a run of its own", OutOfOrder)
        cuts, action = self._cuts(config), {}
        for k in self.folds:
            a = four.arrays[k]
            action[k] = np.full(len(a["R.decision"]), np.nan) if cuts[k] is None else P.apply_policy(
                config.values("policy"), cuts[k], calls=a["R.decision"], confidence=a["R.confidence"], score=a["R.score"])
        return action, cuts

    def _cuts(self, config: WorkbenchConfig) -> Dict[int, Optional[Dict[str, Any]]]:
        """The locked cuts of a policy in every fold: those that PR 47 locked for the reference, or those that an experiment locked for its own policy. None
        for a fold without a cut. Nothing is chosen here."""
        from . import procedures as P
        policy = config.values("policy")
        if policy["family"] == "native":
            return {k: {} for k in self.folds}
        need(
            policy.get("ordering", "margin") == "margin",
            "a policy that orders calls by the reliability estimate needs an estimate that is no part of the four "
            "stages. An experiment makes it (Section 11), and its final actions are in table(fold)")
        if self.accepted:
            known = P.registered_lock(self.arm, policy)
            need(
                known,
                f"{P.policy_words(policy)}: PR 47 has locked no cut for this policy. Its cuts have to be chosen on the fitting rows of each fold first. An "
                "experiment with this policy does that without a fit (Section 11)")
            return {k: dict(known["cuts"][str(k)]) for k in self.folds}
        need(
            config.identity == self.config.identity,
            f"{P.policy_words(policy)}: no cut was locked for this policy on the calls of this experiment. Its own policy "
            f"is: {P.policy_words(self.config.values('policy'))}. Another policy is another experiment (Section 11)")
        self._same_results("The final action")
        found = self.x.result().data["folds"]
        need(all(found[str(k)]["state"] == "done" for k in self.folds), f"{self.config.title} has not locked its policy in every fold. review() shows what is "
             "left", OutOfOrder)
        return {k: dict(found[str(k)]["cuts"]) if found[str(k)]["status"] == "locked" else None for k in self.folds}

    def decide(self, config: Optional[WorkbenchConfig] = None):
        """The final actions under a decision policy, fold by fold, with its locked cuts."""
        return _exhibits().decided(self, config or self.config)

    def limits(self, config: WorkbenchConfig, fold: int) -> Dict[str, float]:
        """From which margin on a policy keeps a positive and a negative call in a fold. NaN where it has no such limit, or no cut at all."""
        cuts = self._cuts(config)[self._known(fold)] or {}
        found = {side: cuts.get(side, cuts.get("both")) for side in ("positive", "negative")}
        return {side: float("nan") if v is None else float(v) for side, v in found.items()}

    # ------------------------------------------------------------------------------------------------ single customers and samples
    def customers(self, *, fold: Optional[int] = None, route: Optional[str] = None, call: Optional[str] = None, action: Optional[str] = None,
                  overruled: Optional[int] = None, config: Optional[WorkbenchConfig] = None) -> np.ndarray:
        """The ids of all rows that meet some conditions, in a fixed order that does not look at what happened: that of a digest of their ids. The conditions
        are about what the cascade said: a ``route`` of Stage 2, a native ``call``, or a final ``action`` under the policy of ``config``. ``overruled`` names a
        stage, 1 to 3: the native call is another one than its own. The router's is what the route leans to, and an uncertain row has none."""
        frame = self.table()
        if action is not None:
            decided, _ = self.decided(config)
            frame["action"] = np.concatenate([decided[k] for k in self.folds])
        asked = [("fold", fold, {k: k for k in self.folds}), ("stage2_decision", route, {r: r for r in E.ROUTES}),
                 ("native_call", call, {w: v for w, v in WORDS.items() if v >= 0}), ("action", action, WORDS)]
        ok = np.ones(len(frame), bool)
        for column, value, known in asked:
            if value is not None:
                need(value in known, f"{value!r}: use {listed(known)}")
                ok &= (frame[column] == known[value]).to_numpy()     # a column of a stage that is missing says so
        if overruled is not None:
            need(overruled in (1, 2, 3) and not isinstance(overruled, bool), f"overruled = {overruled!r}: name Stage 1, 2 or 3")
            own = frame.stage2_decision.map({"pass1": 0, "pass2": 1}) if overruled == 2 else frame[f"stage{overruled}_flag"].astype(int)
            ok &= (own.notna() & (own != frame.native_call)).to_numpy()
        return _ordered(frame.row[ok])

    def choose(self, number: int = 0, **conditions) -> int:
        """The row id of one customer: the one with this number among ``customers(...)``. So the choice can be repeated, and no outcome plays a part."""
        ids = self.customers(**conditions)
        need(len(ids), "no row meets these conditions")
        need(isinstance(number, (int, np.integer)) and not isinstance(number, bool) and 0 <= number < len(ids), f"number = {number!r}: "
             f"{counted(len(ids), 'row')} meet these conditions, so use 0 to {len(ids) - 1:,}")
        return int(ids[number])

    def sample(self, rows: int) -> Dict[int, np.ndarray]:
        """Up to ``rows`` rows of every fold, the first ones in the order that ``choose`` uses. So a sample is fixed, and nothing about a row decides it."""
        need(isinstance(rows, int) and rows > 0, f"rows = {rows!r}: name a whole number above 0")
        return {k: _ordered(self._opened(k).X.index)[:rows] for k in self.folds}

    def explain(self, stage: int, fold: int, rows):
        """What each input adds to what a stage says, for some rows of a fold. The model and the inputs are those of this run, and the score that is explained
        has to be the one that the stage gave.

        In GLASS, Stages 1, 3 and 4 are sums, so their own terms are the answer, and they are exact (``exact.Exact``). In OPAQUE, Stages 3 and 4 are boosted
        trees. TreeSHAP divides their raw margin among the inputs (``attribution.Explained``)."""
        from corrected_cascade.streams import TOLERANCE
        if self.arm == "glass":
            return self._terms_of(_stage(stage), self._known(fold), rows)
        need(_stage(stage) > 2, f"stage = {stage!r}: only Stages 3 and 4 are boosted trees")
        frame, (_, _, producer, arbiter) = self.frame(stage, fold, rows), self.models(fold)
        given = self.output(stage, fold, rows)["stage3_raw" if stage == 3 else "R.score"].to_numpy(float)
        try:
            found = A.explain(producer.serving.model, frame, as_array=producer.serving.as_array) if stage == 3 else A.explain(arbiter, frame)
        except A.AttributionError as error:
            raise failures.attach(error, step=f"contributions{stage}", fold=int(fold))
        off = np.abs(found.score - given)
        far = int((~(off <= TOLERANCE)).sum())
        if far:
            raise failures.attach(ReplayError(
                f"Stage {stage} of fold {fold}: the model gives another score for these rows than the stage gave, by {off.max():.3g}. Nothing is explained"),
                step=f"contributions{stage}", fold=int(fold), fields=[
                    dict(field="score", values=len(off), differing=far, largest=float(off.max()), limit=TOLERANCE)])
        return found

    def _terms_of(self, stage: int, k: int, rows) -> X.Exact:
        """The exact terms of some rows, rebuilt from their raw lines by PR 48's registered functions, and checked against what this run gave for them. On one
        thread, like the stages: the size of a rounding difference is shown, and it must not depend on how many threads a process has."""
        need(stage != 2, "stage = 2: a router of rules adds nothing up. show.fired(run, row) goes through its rules for one customer")
        given, (first, _, producer, _) = self.output(stage, k, rows), self.models(k)
        ids = given.index
        try:
            with _Alone():
                if stage == 4:
                    return X.formula(ids, self.terms(4, k, ids), self.ballots(k, ids), given)
                raw, terms = self._some(self._fold[k].X, k, ids), self.terms(stage, k, ids)
                return X.regression(first, raw, given, terms) if stage == 1 else X.boosting(producer, raw, given, terms)
        except X.TermsError as error:
            raise failures.attach(error, step=f"contributions{stage}", fold=k)

    # ------------------------------------------------------------------------------------------------ the whole path at once
    def verify(self):
        """The same rows once more through PR 47's ``infer`` and ``trace``, each in one call. The stages have to agree with them bit by bit. For the accepted
        reference the registered comparisons of the reproduction gate follow, on the values of this run: every fold against the sealed request, Step 4B and
        Step 4A, and for all five folds the native calls, the kept selective policy, its counts and the operating points. Last, the ranking measures that
        PR 47 recorded. This is no gate result and changes none.

        An earlier verification no longer counts as soon as this starts. If it fails, the comparisons are in ``failed``, no exhibit calls these values a
        repeated result, and no label comes along, until a verification holds or the values are others."""
        self.part("stage4", "The verification")
        began, kept, stores = perf_counter(), {}, self.x.lab.stores
        about, self._verified, self._doubted = self.state(), None, {}
        checked: Dict[str, List[Dict[str, Any]]] = {K.ONE_CALL: []}
        try:
            with self._running("verify") as at, _Alone():
                staged = {k: self.staged(k) for k in self.folds}
                for k in self.folds:
                    at["fold"] = k
                    out, info, block = K.one_call(k, self._fold[k], staged[k])
                    checked[K.ONE_CALL].append(block)
                    kept[k] = {**out, **staged[k]}
                    if self.accepted:
                        checked[f"Fold {k}"] = K.outer(self._trust, stores, k, self._fold[k], staged[k], out, info)
                at["fold"] = None
                if self.accepted:
                    if len(self.folds) == E.BLOCKS:
                        checked["Policies"] = K.policies(self._trust, stores, self.arm, lambda k: kept[k])
                    rows = self.evidence()
                    checked[K.MEASURES] = K.measures(self.arm, self.folds, rows.frame, rows.y)
                lost = K.failing(checked)
                if lost:
                    at.update(blocks=checked, broken=K.facts(checked))
                    raise Mismatch(f"this run does not repeat PR 47: {'; '.join(lost[:3])}. Every comparison is in run.failed[\"blocks\"]")
        except Exception:                                            # Ctrl+C says nothing about the values. Everything else leaves them in doubt
            self._doubted = about
            raise
        self._verified = Verified(checked, about, perf_counter() - began)
        return _exhibits().compared(self)

    def state(self) -> Dict[str, Tuple[Any, Any]]:
        """What every step that may be read is now: the digests of its values, and of what they were made from. Whoever keeps something that was made of this
        run can ask later whether it is still about the present values (``outputs.Keeper``)."""
        return {n: (p.digests, p.read) for n, p in self._valid().items()}

    def _proof(self) -> Optional[Verified]:
        """The last verification, if it held and every step is still what it was then."""
        return self._verified if self._verified and self._verified.about == self.state() else None

    def _in_doubt(self) -> bool:
        """Whether the last verification failed, and every value that may be read is still one of those that it was about."""
        if not self._doubted:
            return False
        now = self.state()
        return all(self._doubted.get(n) == v for n, v in now.items())

    @property
    def checked(self) -> Dict[str, List[Dict[str, Any]]]:
        """The settled comparisons of ``verify``, by fold and unit. Empty unless a verification held and is about the values as they are now."""
        proof = self._proof()
        return dict(proof.blocks) if proof else {}

    def staged(self, fold: int) -> S.Arrays:
        """Everything that the single steps gave for a fold, by PR 47's names, without the values that PR 47 did not store."""
        k = self._known(fold)
        steps = [self.part(n) for n in ("features", "stage1", "stage2", "stage3", "inputs", "stage4")]
        return dict({c: v for p in steps for c, v in p.arrays[k].items() if c not in S.BESIDE[self.arm]}, rows=self._fold[k].X.index.to_numpy(np.int64))


#: What ``presentation.customer`` calls itself when it asks for the rows. It follows one of them through all four stages.
WHOLE = "The way of one customer"


class _Rows(pd.DataFrame):
    """The rows of a run. Some stages may have no valid result, so their columns are missing. Whoever asks for one of those is told why, and what to run."""

    @property
    def _constructor(self):
        return pd.DataFrame                                          # whatever is made of it is an ordinary table

    def without(self, why: Mapping[str, str]) -> "_Rows":
        object.__setattr__(self, "_why", dict(why))
        return self

    def _ask(self, name: Any) -> None:
        why = self.__dict__.get("_why") or {}
        for n in name if isinstance(name, list) else [name]:
            if isinstance(n, str) and n in why and n not in self.columns:
                raise OutOfOrder(why[n])

    def __getitem__(self, name):
        self._ask(name)
        return super().__getitem__(name)

    def __getattr__(self, name):
        if not name.startswith("_"):
            self._ask(name)
        return super().__getattr__(name)


class _Fresh(E.Evidence):
    """Evidence from a run in which some stages may have no valid result. Whatever is there is looked at as always."""

    def _look(self) -> None:
        if "stage2_decision" in self._frame:
            super()._look()
            return
        f = self._frame
        E.need(len(f) and set(f.fold) == set(self.folds) and f.row.is_unique, "the rows are not those of the folds, once each")
        for c in ("stage1_flag", "stage3_flag", "native_call"):
            if c in f:
                E.codes(f[c], (0, 1), f"the calls in {c}")

    @property
    def frame(self) -> pd.DataFrame:
        return _Rows(self._frame.copy()).without(self._frame.__dict__.get("_why") or {})

    def need_rows(self, what: str) -> pd.DataFrame:
        frame = super().need_rows(what)
        if what == WHOLE:                                            # it takes one line out of the table, and a line cannot say why it lacks something
            for c in ("stage1_proba", "stage2_decision", "stage3_raw", "native_call"):
                frame[c]
        return frame


class _Alone:
    """The registered way to compute: one thread, no printed text, and a meter at every trainer. A fit inside it is an error, and its values are not used."""

    def __enter__(self) -> "_Alone":
        from contextlib import ExitStack
        from corrected_cascade import execution as EX
        self.fits, self._held, self._meter = 0, ExitStack(), EX.Meter()
        for place in (EX.worker_environment(), EX._quiet(), self._meter):
            self._held.enter_context(place)
        return self

    def __exit__(self, kind, *error) -> None:
        from selective_cascade.model_evidence.__main__ import FITS
        self._held.__exit__(kind, *error)
        self.fits = sum(self._meter.calls.get(c, 0) for c in FITS)
        need(kind is not None or not self.fits, f"this step made {counted(self.fits, 'fit')}, and a replay makes none. Its values are not used")


# =========================================================================== somebody new
#: The two cascades that PR 47 froze on all training rows.
FROZEN = ("corrected_opaque", "corrected_glass")


def infer(frozen: R.Reference, rows: pd.DataFrame) -> S.Arrays:
    """New raw rows through a cascade that was frozen on all training rows (``reference.load("corrected_opaque", "inference")``, or with
    ``corrected_glass``), by PR 47's ``infer``. It refuses rows of the training population and of the held-out side: a replay scores the former with the models
    that did not see them. One thread and one job, as in the gate, so that the same row gets the same answer to the last bit."""
    from .reproduce import one_job
    need(isinstance(frozen, R.Reference) and frozen.id in FROZEN and frozen.scope == "inference", "new rows need the frozen cascade: "
         "reference.load(\"corrected_opaque\", \"inference\")" + ", or with \"corrected_glass\"")
    known = rows.index.intersection(R._population(R._trust()).X.index)
    need(
        not len(known),
        f"{counted(len(known), 'row')} of these belong to the training population, so this cascade has learned from them. A run of the stages "
        "scores them, with the models that did not")
    with _Alone():
        one_job(frozen.value._bundle)
        return frozen.value.infer(rows)


# =========================================================================== small helpers
def _exhibits():
    from .presentation import running                                # it reads this module, so it is not opened with it
    return running


def _uses_accepted_models(x) -> bool:
    """Whether all models of this experiment are those of the accepted reference. If it makes some of them itself, every one has to be there."""
    from . import steps as T
    mine = [n for n in x.blueprint.actions if T.group(n) not in ("policy", T.EVALUATION)]
    if mine:
        found = x.work().found
        left = [n for n in mine if n not in found]
        if left:
            whole = [k for k in x.plan.folds if len(x.plan.folds) > 1 and _complete(x.lab.experiment(x.config, fold=k))]
            one = f"Fold {listed(whole)} can be taken alone, because nothing of it is missing: ONLY = {whole[0]} in cell 1.2. " if whole else ""
            raise ReplayError(f"{x.config.title} has no complete set of models: {counted(len(left), 'step')} did not run, for example {left[0]}. {one}"
                              "review() shows what is left, and the code that confirms its fits (Section 11). The models of the reference are not used in "
                              "their place")
    return not mine


def _complete(x) -> bool:
    from . import steps as T
    found = x.work().found
    return all(n in found for n in x.blueprint.actions if n != T.EVALUATION)


def _stage(stage: Any) -> int:
    need(stage in (1, 2, 3, 4) and not isinstance(stage, bool), f"stage = {stage!r}: name a stage, 1 to 4")
    return int(stage)


_digest = S.digest


def _text(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def _files_of(x) -> int:
    """How many entries the history of an experiment folder has. Every attempt adds one before it does anything."""
    return sum(1 for _ in x.lab.folder.history_at.glob("*.json"))


def _ordered(rows) -> np.ndarray:
    """Row ids in a fixed order that depends on nothing but themselves."""
    return np.array(sorted(map(int, rows), key=lambda r: hashlib.sha256(f"customer {r}".encode()).hexdigest()), dtype=np.int64)


def kept_policy(arm: str = "opaque") -> Dict[str, Any]:
    """The selective policy that PR 47 kept for a cascade, as settings of a decision policy."""
    need(arm in STEPS_OF, f"{arm!r}: name a cascade, {listed(STEPS_OF)}")
    asked = M.current()["systems"][f"pr47_selective_reference.{arm}"]["policy"]["requested_retention"]
    return dict(family="class_retention", ordering="margin", positive_retention=float(asked["positive"]), negative_retention=float(asked["negative"]))


def _is_kept(config: WorkbenchConfig) -> bool:
    from . import procedures as P
    return P.policy_name(config.values("policy")) == M.current()["systems"][f"pr47_selective_reference.{config.arm}"]["policy"]["name"]
