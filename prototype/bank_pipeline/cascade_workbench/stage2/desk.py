"""The desk at which the router is developed: the studies of every fold, their candidates, and the trials. It keeps what it has made, and nothing of it on disk
but what the solver has found.

    desk = stage2.Desk(run)                        # an opened replay.Replay of GLASS
    one = desk.study(0)                            # the router of fold 0 with its rows, all of it checked
    desk.prepare()                                 # the candidates of both passes in every fold, several at a time
    desk.generated(one, "pass2")                   # how they came about
    desk.trial(one, configuration)                 # another setting (``trials``)"""
from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .. import rulebook as B
from ..configuration import WorkbenchConfig
from ..failures import attach
from . import frontier as F
from . import generation as N
from . import trials as Tr
from . import work as W
from .populations import CORRECTED, Study, corrected


class Desk:
    """Studies, candidates and trials of one opened run (module docstring)."""

    def __init__(self, run: Any, *, at_once: Optional[int] = None):
        B._hold(run.arm == "glass", "only GLASS has a router of rules. Open a replay of a GLASS configuration")
        self.run, self.lab, self.at_once = run, run.x.lab, at_once
        self.memory: Dict[str, W.Done] = {}
        self.shelf = W.Shelf(self.lab.folder.path)
        self._studies: Dict[int, Study] = {}
        self._sets: Dict[Tuple[str, str], F.Sets] = {}

    @property
    def folds(self) -> Tuple[int, ...]:
        return self.run.folds

    def study(self, fold: int) -> Study:
        """The router of the corrected cascade in a fold with its fitting rows. Opened once, and checked when it is opened (``populations.corrected``)."""
        if fold not in self._studies:
            try:
                s = corrected(self.run, fold)
            except Exception as exc:
                raise attach(exc, step="stage2", fold=fold)
            self._studies[fold] = dataclasses.replace(s, seconds=self._seconds(fold))
        return self._studies[fold]

    def _seconds(self, fold: int) -> Optional[float]:
        """What one fit of this router took. PR 47 recorded the time of a node, and a fit without a proof was made twice in it."""
        from .. import planning as PL
        if not self.run.accepted:
            return None
        node, fits = PL.seal()["nodes"][f"outer_{fold}.glass_router"], B.sealed(f"outer_{fold}")["fits"]
        return float(node["seconds"]) / fits if node.get("seconds") and fits else None

    def studies(self) -> List[Study]:
        return [self.study(k) for k in self.folds]

    # ------------------------------------------------------------------------------------------------ candidates
    def _task(self, s: Study, key: str) -> W.Task:
        X, y = Tr._rows_of(s, key)
        step = key if key in B.PASSES else "pass1"
        return W.Task(f"{s.name}: {key}", step, X, y, s.config, s.search, s.scales() if step == "pass2" else (1., 1.))

    def prepare(self, studies: Optional[Sequence[Study]] = None, inner: bool = False) -> None:
        """Makes the candidates of these studies, several lists at a time: Pass 1 and Pass 2, and with ``inner`` also those of the inner folds."""
        some = self.studies() if studies is None else studies
        W.do([self._task(s, k) for s in some for k in (*B.PASSES, *((f"inner_pass1[{j}]" for j in range(len(s.inner_rules))) if inner else ()))],
             memory=self.memory, at_once=self.at_once)

    def made(self, s: Study, key: str) -> bool:
        """Whether the candidates of this search are there already."""
        return self._task(s, key).contract() in self.memory

    def generated(self, s: Study, key: str) -> N.Generated:
        """The candidates of a pass of this study under its own settings, or those of an inner Pass 1 (``inner_pass1[0]``)."""
        t = self._task(s, key)
        return W.do([t], memory=self.memory, at_once=self.at_once)[t.name].result

    def sets(self, s: Study, key: str) -> F.Sets:
        """Every set of up to three rules of these candidates."""
        at = (s.population, f"{s.baseline}|{key}")
        if at not in self._sets:
            self._sets[at] = F.Sets(self.generated(s, key), *Tr._rows_of(s, key))
        return self._sets[at]

    # ------------------------------------------------------------------------------------------------ trials
    def router_of(self, config: WorkbenchConfig, study: Study) -> Any:
        """PR 47's configuration of the router for a trial: that of the study, with every setting in which ``config`` differs from ``baseline(study)``. Its
        other stages have to be the same, because a trial looks at the router alone."""
        B._hold(config.arm == "glass" and config.values("stage2"), "a trial needs a GLASS configuration with a router")
        moved, named = config.differences(self.baseline(study)), {f.name for f in dataclasses.fields(study.config)}
        other = sorted({c.section for c in moved} - {"stage2"})
        B._hold(not other, f"this configuration also changes {', '.join(other)}. A trial looks at the router alone")
        lost = [c.name for c in moved if c.name not in named]
        B._hold(not lost, f"{', '.join(lost)}: the forest that orders the bins is not fitted here, so a trial cannot show what it changes. A fit can")
        return dataclasses.replace(study.config, **{c.name: config.values("stage2")[c.name] for c in moved})

    def baseline(self, study: Study) -> WorkbenchConfig:
        """The settings of this study as a configuration of the workbench, to start a trial from. For the arbiter of PR 48 that is the reference with the
        settings in which the arbiter differs from it. It carries the values and none of the arbiter's results."""
        if study.system == CORRECTED:
            return self.run.config
        reference = WorkbenchConfig.reference("glass")
        have, own = reference.values("stage2"), {f.name: getattr(study.config, f.name) for f in dataclasses.fields(study.config)}
        changed = {k: own[k] for k in have if k in own and own[k] != have[k]}
        return reference.override(stage2=changed, name=f"the settings of {study.baseline}") if changed else reference

    def trial(self, study: Study, config: WorkbenchConfig) -> Tr.Trial:
        """Another configuration of the router on the rows of this study. Nothing runs yet."""
        return Tr.Trial(self, study, config)

    def explore(self, study: Study, config: WorkbenchConfig, way: str = Tr.UP_TO_THREE, say: Callable[[str], None] = lambda text: None) -> Tr.Outcome:
        """What a configuration gives on these rows (``trials.explore``)."""
        return Tr.explore(study,
                          config,
                          self.router_of(config, study),
                          way=way,
                          shelf=self.shelf,
                          memory=self.memory,
                          at_once=self.at_once,
                          sets=lambda key: self.sets(study, key),
                          say=say)
