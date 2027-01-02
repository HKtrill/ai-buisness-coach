"""What there is to show: the rows of an experiment, or what PR 47 recorded about an accepted cascade. Everything here reads.

``read`` takes one of three things and returns an ``Evidence``:

* an **experiment**. Its rows come from ``Experiment.table`` and its scores from ``Experiment.load``. That needs the accepted results or its own;
* the name of an **arm**, ``"glass"`` or ``"opaque"``. That is the accepted reference as PR 47 recorded it: counts and measures of all five folds, from
  tracked records. A fresh clone has them, and no model and no customer is opened;
* an ``Evidence``, unchanged, so that several exhibits can share one reading.

**Labels.** Curves, calibration and every count of subscribers need the labels of the outer rows. Using them for a configuration is an evaluation, and
only ``Experiment.evaluate`` does that, because it is counted. So this module attaches labels in one case alone: to the accepted reference, whose
evaluation is on record, and only if the scores are the sealed ones or repeat them. For any other experiment it shows what needs no label, and the
measures that its own ``evaluate`` has stored. ``Evidence.why`` says which case it is.

**How the numbers came about** (``MODES``). The roadmap and the engine use two of these words differently. The engine calls a run that reads stored
scores a *replay* and one that scores rows with stored models an *inference*. In the roadmap and in every exhibit, *replay* means that sealed models
score development rows again, and *inference* that a frozen cascade scores new raw rows. ``ENGINE`` translates. The records of the engine keep their
own words."""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..views import listed
from .exhibit import PresentationError, Scope, codes, need, numbers
from .style import NAME

STORED, REPLAY, INFERENCE, TRAINING, LEFT_OUT = "stored", "replay", "inference", "training", "left out"
MODES = MappingProxyType({
    STORED: "read from stored results, and no model ran",
    REPLAY: "replay: stored models scored these rows again, and none was fitted",
    INFERENCE: "inference: a frozen cascade scored new raw rows",
    TRAINING: "training: fitted in this experiment",
    LEFT_OUT: "left out of this configuration"})
#: The mode of the engine (``experiments.MODES``) in the words above. A preparation of features and an evaluation run no model either.
ENGINE = MappingProxyType(dict(inspection=STORED, features=STORED, replay=STORED, inference=REPLAY, training=TRAINING, evaluation=STORED))
STRONGEST = (STORED, REPLAY, TRAINING)
#: What a result may be used for (``results.standing``), with the one word a reader has to see first.
STANDINGS = MappingProxyType({"fixture": "synthetic fixture, made-up rows"})
ROUTES = ("pass1", "pass2", "uncertain")
ACTIONS = MappingProxyType({1: "positive", 0: "negative", -1: "abstain"})
#: A row whose fold has no cut for the policy. It has a native call and no final action, and that is no abstention.
NO_ACTION = "no final action"
BLOCKS = 5                                                           # outer folds of the development rows (``corrected_cascade.graph.BLOCKS``)


class Channel(NamedTuple):
    """One output of a stage. Only a ``probability`` may be read as one, and only that gets a calibration panel."""
    stage: int
    column: str
    name: str
    probability: bool
    what: str
    flag: str = ""                                                   # the column with the call of the stage at its own cut


#: The meaning of the scores as PR 47 registered it (``score_type`` of its evaluation, and ``corrected_cascade.streams.STAGE4``).
CHANNELS = MappingProxyType(dict(
    stage1=Channel(1, "stage1_proba", "Stage 1 probability", True, "calibrated with a sigmoid map on fitting rows", "stage1_flag"),
    stage3_raw=Channel(3, "stage3_raw", "Stage 3 raw score", False, "from a fit with class weights. It ranks rows and claims no probability", "stage3_flag"),
    stage3=Channel(3, "stage3_calibrated", "Stage 3 probability", True, "the raw score through an isotonic map, or unchanged where its calibration "
                                                                          "error was within the limit"),
    stage4=Channel(4, "stage4_score", "Stage 4 score", False, "it ranks rows and claims no probability", "native_call")))
#: The column of PR 47's evaluation that holds the same channel.
RECORDED = MappingProxyType(dict(stage1=".stage1", stage3_raw=".stage3_raw", stage3=".stage3_calibrated", stage4=""))


def channel(name: Union[int, str]) -> str:
    """The name of a channel. ``1`` and ``4`` name the one output of their stage, and ``3`` the raw score, on which its cut lies."""
    known = {1: "stage1", 3: "stage3_raw", 4: "stage4", **{k: k for k in CHANNELS}}
    need(name in known and not isinstance(name, bool), f"{name!r}: no score of the cascade. Use {listed(CHANNELS)}, or 1, 3 or 4" + (
        ". Stage 2 gives a route and no score: routes() and router() show it" if name in (2, "stage2") else ""))
    return known[name]


def named_routes(route) -> np.ndarray:
    """The routes of Stage 2, if every one is known."""
    given = list(route)                                              # before NumPy makes texts of whatever is in it
    wrong = sum(not (isinstance(v, str) and v in ROUTES) for v in given)
    need(not wrong, f"the routes: {wrong:,} of {len(given):,} are not {', '.join(ROUTES[:-1])} or {ROUTES[-1]}")
    return np.array(given, dtype=str)


def final_actions(action, rows: int) -> np.ndarray:
    """1, 0, -1, or NaN for a row without a final action. ``None`` instead of the actions: no row has one."""
    if action is None:
        return np.full(rows, np.nan)
    a = numbers(action, "the final actions")
    codes(a[~np.isnan(a)], tuple(ACTIONS), "the final actions")
    return a


def _distinct_folds(folds: Any) -> Tuple[int, ...]:
    """The requested folds in their order, if each is a whole number and named once. Nothing is left out or put right here: another choice of folds
    would be another population."""
    folds = (folds,) if isinstance(folds, (int, np.integer)) else folds
    need(isinstance(folds, (list, tuple, range)) or isinstance(folds, np.ndarray) and folds.ndim == 1, f"folds = {folds!r}: name one fold, or a list of folds")
    folds = tuple(folds)
    need(folds, "folds is empty: name at least one fold, or leave it out for all of them")
    odd = [k for k in folds if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))]
    need(not odd, f"folds = {list(folds)}: {listed([repr(k) for k in odd])} is no fold. A fold is a whole number from 0 to {BLOCKS - 1}")
    twice = sorted({int(k) for k in folds if folds.count(k) > 1})
    need(not twice, f"folds = {list(map(int, folds))}: fold {listed(twice)} is named more than once, and its rows would be counted each time. Name every fold "
                    "once")
    return tuple(int(k) for k in folds)


class Evidence:
    """The rows or the record behind the exhibits, with what they are worth. Make one with ``read``."""

    def __init__(self, arm: str, title: str, folds: Sequence[int], *, x=None, frame: Optional[pd.DataFrame] = None, y: Optional[np.ndarray] = None,
                 why: str = "", worth: str = "", because: str = "", result: Optional[Mapping[str, Any]] = None, modes: Mapping[str, str] = MappingProxyType(
                     {}), population: str = "", recorded: Optional[Mapping[str, Any]] = None, proofs: Optional[Mapping[int, Any]] = None):
        self.arm, self.title, self.folds, self.x, self.why, self.worth, self.because = arm, title, _distinct_folds(folds), x, why, worth, because
        self.population, self.modes, self.result, self.recorded, self._stagewise = population, dict(modes), result or {}, recorded, None
        self._frame, self._y = frame, y
        self.proofs = proofs                                         # what the solver has proved about each router of GLASS, where the routers are open
        if frame is not None:
            self._look()

    def _look(self) -> None:
        """The rows are those of the folds, once each, and every code in them is a known one."""
        f, folds = self._frame, self.folds
        need(len(f) and set(f.fold) == set(folds), f"the rows are not those of fold {listed(folds)}")
        need(f.row.is_unique, f"{int(f.row.duplicated().sum()):,} rows are there more than once, and would be counted each time")
        named_routes(f.stage2_decision)
        for c in ("stage1_flag", "stage3_flag", "native_call"):
            if c in f:
                codes(f[c], (0, 1), f"the calls in {c}")
        if self._y is not None:
            need(len(codes(self._y, (0, 1), "the labels")) == len(f), "one label for each row")
        if "native_call" in f:
            none = pd.Series(np.isnan(self.actions)).groupby(f.fold.to_numpy()).agg(["any", "all"])
            need((none["any"] == none["all"]).all(), "some rows of a fold have a final action and others have none. A policy finds its cut for a whole fold")

    @property
    def complete(self) -> bool:
        """Whether these are all outer folds, each once. Only then is something here about all development rows."""
        return sorted(self.folds) == list(range(BLOCKS))

    @property
    def actions(self) -> np.ndarray:
        """The final action of every row, and NaN where its fold has no cut for the policy."""
        return final_actions(self._frame["action"] if "action" in self._frame else None, len(self._frame))

    @property
    def without_action(self) -> Dict[int, str]:
        """The folds in which no cut met the policy on the fitting rows, with the reason that the lock gave. Their rows have a native call and no final
        action."""
        if self._frame is None or "native_call" not in self._frame:
            return {}
        gone = set(self._frame.fold[np.isnan(self.actions)])
        said = lambda k: str((self.result.get("folds") or {}).get(str(k), {}).get("reason") or "").removeprefix("infeasible: ")
        return {k: said(k) for k in self.folds if k in gone}

    def __repr__(self) -> str:
        return f"<Evidence of {self.title}, {self.population}{'' if self.labelled else ', without labels'}>"

    @property
    def frame(self) -> Optional[pd.DataFrame]:
        """One line for each row, with what every stage said about it. None for the record of an arm."""
        return None if self._frame is None else self._frame.copy()

    @property
    def y(self) -> Optional[np.ndarray]:
        return None if self._y is None else self._y.copy()

    @property
    def labelled(self) -> bool:
        """Whether subscribers can be counted here."""
        return self._y is not None or self.recorded is not None

    @property
    def rows(self) -> int:
        return self.recorded["population"]["rows"] if self.recorded else len(self._frame)

    @property
    def subscribers(self) -> Optional[int]:
        return self.recorded["population"]["positives"] if self.recorded else None if self._y is None else int(self._y.sum())

    def mode(self, *stages: str) -> str:
        """The strongest thing that was done for these stages, or for all of them."""
        found = [self.modes[s] for s in (stages or self.modes) if s in self.modes]
        return LEFT_OUT if found and set(found) == {LEFT_OUT} else max((m for m in found if m != LEFT_OUT), key=STRONGEST.index, default=STORED)

    def scope(self, *stages: str, labels: bool = True) -> Scope:
        return Scope(self.title, self.population, MODES[self.mode(*stages)], STANDINGS.get(self.worth, self.worth), self.rows,
                     self.subscribers if labels else None)

    def about(self) -> Dict[str, Any]:
        """Why the standing is what it is. The sentence can name an attempt, so it is metadata."""
        return dict(because=self.because)

    def need_rows(self, what: str) -> pd.DataFrame:
        need(self._frame is not None, f"{what} needs the scores of single rows, and the record of an arm holds counts and measures. Pass an experiment, such "
             f"as lab.experiment(WorkbenchConfig.reference({self.arm!r}), fold=0). It reads the accepted results")
        return self.frame

    def need_labels(self, what: str) -> Tuple[pd.DataFrame, np.ndarray]:
        frame = self.need_rows(what)
        need(self._y is not None, f"{what} needs the labels of the outer rows. {self.why}")
        return frame, self.y

    @property
    def stagewise(self) -> Optional[Mapping[str, Any]]:
        """PR 47 Step 5B's account of the stages: routes, calls and changes by class. The registered function makes it for labelled rows, and for an arm it
        is the recorded one. None without labels."""
        if self.recorded is not None:
            return self.recorded["arms"][self.arm]["stagewise"]
        if self._stagewise is None and self._y is not None and "native_call" in self._frame:
            from selective5b import analysis
            f = self._frame
            with np.errstate(invalid="ignore"):                      # recall is undefined where nobody subscribed, and is shown as that
                self._stagewise = analysis.stagewise(self._y, f.fold.to_numpy(), dict(
                    route=f.stage2_decision, s1flag=f.stage1_flag, s3flag=f.stage3_flag, d=f.native_call), None)
        return self._stagewise


# =========================================================================== reading
def read(source: Any, folds: Optional[Union[int, Sequence[int]]] = None) -> Evidence:
    """The evidence behind an experiment or an arm (module docstring). ``folds``: some folds of an experiment that has several."""
    from ..experiments import Experiment
    if isinstance(source, Evidence):
        need(folds is None, "this evidence was read already. Read the experiment again for other folds")
        return source
    if isinstance(source, str):
        need(source in NAME, f"{source!r}: name an arm, \"glass\" or \"opaque\", or pass an experiment")
        need(folds is None, "PR 47's record of an arm covers all five folds together. For one fold pass lab.experiment(..., fold=0)")
        return _recorded(source)
    need(isinstance(source, Experiment), f"show an experiment, or an arm by its name, and not a {type(source).__name__}")
    return _experiment(source, None if folds is None else _distinct_folds(folds))


def _recorded(arm: str) -> Evidence:
    from .. import procedures as P
    from ..results import SEALED
    body = P.pinned("step5b_evaluation")
    return Evidence(arm, f"{NAME[arm]} reference", range(len(body["population"]["folds"])), worth=SEALED, because="PR 47 recorded it", recorded=body,
                    modes={f"stage{n}": STORED for n in (1, 2, 3, 4)}, population="outer rows of all 5 folds")


def outline(source: Any) -> Evidence:
    """The same without the rows. So an experiment that did not run yet has one too, with its plan."""
    from ..experiments import Experiment
    return _experiment(source, None, rows=False) if isinstance(source, Experiment) else read(source)


def _experiment(x, folds: Optional[Tuple[int, ...]], rows: bool = True) -> Evidence:
    from .. import reference as R
    from ..experiments import part
    from ..history import ExperimentError
    need(x.plan, f"{x.config.title} is a design of PR 48 with rules of its own. result() shows it")
    result, single = x.result().data, x.plan.scope == "context"
    if single:
        context = x.plan.contexts[0]
        need(context.startswith("outer_"), f"{context} scores rows that Stage 4 learns from, and no outer row. Use a fold, or context=\"outer_0\"")
        need(folds is None, "one context has one outer block")
        chosen = (int(context[-1]),)
    else:
        chosen = tuple(sorted(x.plan.folds)) if folds is None else folds
        need(set(chosen) <= set(x.plan.folds), f"folds = {list(chosen)}: this experiment has {listed(sorted(x.plan.folds))}")
    where = f"outer rows of fold {chosen[0]}" if len(chosen) == 1 else f"outer rows of all {BLOCKS} folds" if sorted(chosen) == list(range(BLOCKS)) else \
        f"outer rows of folds {listed(chosen)}"
    said = dict(x=x, worth=result["standing"], because=result["because"], result=result, modes={s: _mode(x, s, chosen) for s in (
        "stage1", "stage2", "stage3", *(() if single else ("stage4", "policy")))}, population=f"{where} ({part(x.request)}, Stages 1 to 3 alone)" if single
                else where)
    if not rows:
        return Evidence(x.config.arm, x.config.title, chosen, **said)
    try:
        frames = _tables(x, chosen, single)
    except ExperimentError as exc:
        raise PresentationError(f"{exc}. settings() and cost() show the plan before a run, and the other exhibits need its rows") from exc
    except R.MissingArtifact as exc:
        raise PresentationError(f"{exc}. The accepted results are kept on the research machine. show functions also take the name of an arm, such as "
                                f"{x.config.arm!r}, and then show what PR 47 recorded about it") from exc
    frame = pd.concat(frames, keys=chosen, names=["fold", "row"]).reset_index()
    y, why = _labels(x, chosen, frame, single)
    return Evidence(x.config.arm, x.config.title, chosen, frame=frame, y=y, why=why, **said)


def _tables(x, folds: Sequence[int], single: bool) -> List[pd.DataFrame]:
    if single:
        return [x.load(x.blueprint.outer(folds[0]))]
    from .. import results
    work = x.work()
    return [results.table_of(x, k, work) for k in folds]


def _mode(x, stage: str, folds: Sequence[int]) -> str:
    """How the numbers of a stage came about in this experiment, from the actions of its plan."""
    from .. import steps as T
    from ..planning import FIT, UNUSED
    b = x.blueprint
    here = {f"outer_{k}" for k in folds} | {f"fold{k}" for k in folds}
    mine = {a for n, a in b.actions.items() if T.group(n) == stage and here & set(n.split("."))}
    if UNUSED in mine:
        return LEFT_OUT
    if FIT in mine and stage != "policy":
        return TRAINING
    return REPLAY if stage != "policy" and any(b.outer(k) in b.actions for k in folds) else STORED


# =========================================================================== labels
def _labels(x, folds: Sequence[int], frame: pd.DataFrame, single: bool) -> Tuple[Optional[np.ndarray], str]:
    """The labels of these rows if the accepted evaluation already covers them, or None and the reason (module docstring)."""
    from ..configuration import WorkbenchConfig
    from ..planning import SCORE
    own = ("The labels of these rows are not used here. For an experiment that is an evaluation, which evaluate() makes and counts. It stores measures and no "
           "curve.")
    if x.config.identity != WorkbenchConfig.reference(x.config.arm).identity or not x.lab.basis.sealed:
        return None, own
    computed = {n: a for n, a in x.blueprint.actions.items() if n != "evaluation" and not n.startswith("policy.")}
    if set(computed.values()) - {SCORE}:
        return None, "A refit of the reference is an experiment like any other. " + own
    if computed:
        differs = _repeats(x, folds, frame, single)
        if differs:
            return None, f"These scores do not repeat the accepted ones: {differs}. " + own
    y = x.lab.rows().y.loc[frame.row.to_numpy()]
    return y.to_numpy(np.int8), ""


def _repeats(x, folds: Sequence[int], frame: pd.DataFrame, single: bool) -> str:
    """What keeps scores made again by the sealed models from being the accepted ones, or nothing. The rule is PR 47's for a replay: routes and calls are
    equal, and a score may differ by ``streams.TOLERANCE``."""
    from corrected_cascade.streams import TOLERANCE
    known = x.lab.experiment(x.config, fold=folds[0]) if len(folds) == 1 else x.lab.experiment(x.config)
    sealed = pd.concat(_tables(known, folds, False), keys=folds, names=["fold", "row"]).reset_index()
    if not frame[["fold", "row"]].equals(sealed[["fold", "row"]]):
        return "the rows are others"
    for c in frame.columns.intersection(sealed.columns).drop(["producers"], errors="ignore"):
        a, b = frame[c].to_numpy(), sealed[c].to_numpy()
        same = np.array_equal(a, b) if a.dtype.kind != "f" else bool(np.all((np.abs(a - b) <= TOLERANCE) | (np.isnan(a) & np.isnan(b))))
        if not same:
            return f"{c} differs"
    return ""
