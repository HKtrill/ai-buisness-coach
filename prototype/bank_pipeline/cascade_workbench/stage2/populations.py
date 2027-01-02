"""One router in one fold, with the rows that its two passes have learned on. Everything in ``stage2`` starts from such a ``Study``.

    one = populations.corrected(run, 0)            # the router of the corrected cascade, from an opened ``replay.Replay``
    one.left                                       # which of its fitting rows Pass 2 was chosen on
    one.checks                                     # how that is known, line by line

**Two systems, never mixed.** Both have a symbolic router with two passes, and they stand on different rows:

====================  =================================================================================================================
corrected cascade     PR 47. Pass 1 learns on all fitting rows of the fold, about 25,600. Pass 2 learns on those that an inner Pass 1 has
                      left, which was fitted without the inner fold of the row. About 12 of 100 rows are subscribers
PR 48 arbiter         GLASS-A0, G-2 and R-1. An EBM decides the clear rows first. The router gets the 6,800 to 10,100 rows between its
                      two cuts, where about 7 of 100 are subscribers, and its rules may also use score predicates
====================  =================================================================================================================

A threshold, a candidate, a result of the solver or a proof belongs to the rows it was made on. ``same_rows`` refuses to put two studies side by side whose
rows differ, and ``population`` is the digest that decides it.

**The rows of Pass 2 are read and then made again.** The sealed router holds them as a mask, and ``rulebook.pass2_population`` checks that record. Here the
mask is also made anew: the features of each inner fold are built from the raw rows without the labels of that fold, the stored rules of its Pass 1 are asked,
and what they leave has to be the stored mask, row for row. No model is fitted for it, and no search runs. The rules that the router shows at the end are
*not* what made these rows. ``other_way`` counts how many rows differ if somebody takes them for it."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from functools import cached_property
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .. import rulebook as B
from ..failures import attach
from ..replay_steps import digest

CORRECTED, ARBITER = "corrected cascade", "PR 48 arbiter"
#: What Pass 1 learned on, in words.
LEARNED = MappingProxyType({CORRECTED: "all fitting rows", ARBITER: "fitting rows that the EBM filter left open"})
#: The router classes that read fewer bins than their rows have. PR 47's class reads all of them, and is not listed.
READS: Mapping[type, Tuple[str, ...]] = MappingProxyType({})


#: The names of the checks, without the fold or the rule that they are about (``plainly``). A failure may say them outside this computer (``failures``).
CHECKED = frozenset((
    "The configuration of the router", "The receipt of its fit", "The ids of the fitting rows", "No fitting row belongs to the rows that this fold keeps out",
    "The labels of the fitting rows", "The history behind the bins", "The bins, made again from the raw rows",
    "The rows of Pass 2 in the mask and in the evidence", "The subscribers among them", "The inner fold of every row",
    "The labels behind the features of the inner folds", "The features of the inner folds", "The rows that every inner Pass 1 leaves, asked again",
    "The rows that Pass 1 takes", "The subscribers that Pass 1 takes", "The rows that Pass 2 takes", "The subscribers that Pass 2 takes",
    # of the extraction of PR 48 and its arbiters (``archive``)
    "The digest of SHA256SUMS.txt", "Every file that is read is in this list, and here", "The bytes of every file", "The run behind it",
    "the rows, the bins and the predicates", "the decisions of the filter", "rows and subscribers", "the edges of the score predicates",
    "the score predicates, made again from the scores", "the rows of Pass 2 of GLASS-A0", "The rows that its fit had", "The rows of Pass 2",
    "Their ids, in their order", "its rows and subscribers", "What Pass 1 takes", "What Pass 2 takes", "The route of every row"))


def plainly(what: str) -> Tuple[Optional[int], str]:
    """The fold and the name of a check that may begin with ``Fold 3:`` or ``Rule 2:``."""
    head, colon, rest = what.partition(": ")
    word, _, number = head.partition(" ")
    if not colon or word not in ("Fold", "Rule") or not number.isdigit():
        return None, what
    return int(number) if word == "Fold" else None, rest


class OtherRows(ValueError):
    """Two results stand on different rows, so nothing of one says anything about the other."""


class Check(NamedTuple):
    """One thing that was looked at before a study is used."""
    what: str
    recorded: str
    found: str
    holds: bool


class Checks:
    """Collects checks. The first one that fails ends the study, and says what is wrong without a value of a row."""

    def __init__(self, about: str, fold: Optional[int] = None):
        self.about, self.fold, self.lines = about, fold, []

    def _ends(self, what: str, message: str) -> None:
        fold, name = plainly(what)
        raise attach(B.EvidenceError(f"{self.about}: {message}"), step="stage2", fold=self.fold if fold is None else fold, check=name)

    def same(self, what: str, recorded: Any, found: Any, shown: bool = True) -> None:
        self.lines.append(Check(what, _short(recorded) if shown else "", _short(found) if shown else "", bool(recorded == found)))
        if recorded != found:
            self._ends(what, f"{what} is another one than recorded ({_short(recorded)} and {_short(found)})")

    def holds(self, what: str, ok: Any, found: str = "") -> None:
        self.lines.append(Check(what, "", found, bool(ok)))
        if not ok:
            self._ends(what, f"{what} does not hold")

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.lines, columns=Check._fields)


def _short(value: Any) -> str:
    text = f"{value:,}" if isinstance(value, (int, np.integer)) and not isinstance(value, bool) else str(value)
    return text[:12] if len(text) in (40, 64) and all(c in "0123456789abcdef" for c in text) else text


@dataclasses.dataclass(frozen=True, eq=False)
class Study:
    """A router with the rows it was learned on (module docstring). Nothing of it is changed by whoever looks at it."""
    system: str                                                      # ``corrected cascade`` or ``PR 48 arbiter``
    baseline: str                                                    # such as ``GLASS reference`` or ``R-1``
    fold: int
    config: Any                                                      # PR 47's ``GlassRouterConfig`` that its fit had
    search: str                                                      # how Pass 2 treats two conditions: ``pr47``, ``g2`` or ``r1`` (``stage2_dev``)
    X: pd.DataFrame                                                  # the bins that its rules may use, one line for each fitting row
    y: np.ndarray
    left: np.ndarray                                                 # which of them Pass 2 was chosen on
    rules: Tuple[B.Rule, ...]
    evidence: Mapping[str, Any]
    status: Mapping[str, Any]
    checks: pd.DataFrame
    origin: str                                                      # where all this comes from
    standing: str
    inner: Optional[np.ndarray] = None                               # the inner fold of each row
    frames: Optional[Mapping[int, pd.DataFrame]] = None              # the bins of every row for each inner fold, made without its labels
    inner_rules: Tuple[Tuple[B.Rule, ...], ...] = ()
    fit: Any = None                                                  # PR 47's ``RouterFit``, for the corrected cascade alone
    seconds: Optional[float] = None                                  # what its fits took, where that is recorded

    def __post_init__(self) -> None:
        for a in (self.y, self.left, *([] if self.inner is None else [self.inner])):
            a.setflags(write=False)

    def __repr__(self) -> str:
        return f"<{self.name}: {len(self.X):,} fitting rows, {int(self.left.sum()):,} of them for Pass 2>"

    @property
    def name(self) -> str:
        return f"{self.baseline}, fold {self.fold}"

    @cached_property
    def population(self) -> str:
        """What the rows are: their ids, labels and bins, and which of them Pass 2 had."""
        return hashlib.sha256(json.dumps([self.system, self.fold, list(self.X), digest(dict(rows=self.X.index.to_numpy(np.int64), y=self.y, left=self.left,
                                                                                         bins=self.X.to_numpy(np.int8)))]).encode()).hexdigest()

    @cached_property
    def rows_of_pass1(self) -> str:
        """The same without the rows of Pass 2, which hang on Pass 1."""
        return hashlib.sha256(
            json.dumps([self.system, self.fold,
                        list(self.X),
                        digest(dict(rows=self.X.index.to_numpy(np.int64), y=self.y, bins=self.X.to_numpy(np.int8)))]).encode()).hexdigest()

    @property
    def learned(self) -> Dict[str, np.ndarray]:
        """The rows that each pass was chosen on, for the functions of ``rulebook``."""
        return dict(pass1=np.ones(len(self.X), bool), pass2=np.asarray(self.left))

    @cached_property
    def matched(self) -> np.ndarray:
        return B.matches(self.rules, self.X)

    @cached_property
    def searches(self) -> List[B.Search]:
        return B.searches(self if self.fit is None else self.fit)

    def of(self, step: str) -> Tuple[pd.DataFrame, np.ndarray]:
        """The bins and labels that a pass was chosen on."""
        at = self.learned[step]
        return self.X.loc[at], self.y[at]

    def scales(self, left: Optional[np.ndarray] = None) -> Tuple[float, float]:
        """What PR 47 multiplies the recall and the coverage of a Pass 2 rule by, so that both are shares of all fitting rows."""
        left = self.left if left is None else left
        return float(self.y[left].sum() / self.y.sum()), float(left.sum() / len(left))

    def other_way(self) -> Dict[str, int]:
        """What somebody would get who takes the rows that the final Pass 1 leaves for those that Pass 2 was chosen on."""
        final = B.seen(self.rules, self.matched)["pass2"]
        both = lambda m: dict(rows=int(m.sum()), subscribers=int(self.y[m].sum()))
        return {
            f"{n}_{k}": v
            for n, m in (("recorded", self.left), ("final", final), ("only_recorded", self.left & ~final), ("only_final", final & ~self.left))
            for k, v in both(m).items()
        }


def moved(was: np.ndarray, now: np.ndarray, y: np.ndarray) -> Dict[str, int]:
    """Two selections of the same rows against each other, row by row: how many stay, are added and are removed, each with its subscribers.

    Neither selection has to contain the other. Another Pass 1 has other rules, so it can let rows go that it took before, and take rows that it left. What
    was added cannot be read off the difference of two totals: ``net_rows``, ``net_subscribers`` and ``net_others`` are these differences, with their signs,
    and stand beside the counts."""
    was, now, y = np.asarray(was), np.asarray(now), np.asarray(y)
    B._hold(was.dtype == now.dtype == bool and was.shape == now.shape == y.shape and y.ndim == 1, "two selections of rows are compared that are not aligned")
    out = {}
    for name, at in (("stay", was & now), ("added", now & ~was), ("removed", was & ~now)):
        out.update({name: int(at.sum()), f"{name}_subscribers": int((y[at] == 1).sum())})
    out["net_rows"] = out["added"] - out["removed"]
    out["net_subscribers"] = out["added_subscribers"] - out["removed_subscribers"]
    out["net_others"] = out["net_rows"] - out["net_subscribers"]
    return out


def same_rows(one: Study, other: Study, what: str = "This comparison") -> None:
    """Whether two studies stand on the same rows with the same labels and bins, and Pass 2 on the same part of them."""
    if one.population != other.population:
        why = (f"{one.name} belongs to the {one.system} and {other.name} to the {other.system}" if one.system != other.system else
               f"{one.name} and {other.name} are different folds" if one.fold != other.fold else
               f"Pass 2 of {one.name} was chosen on other rows than Pass 2 of {other.name}" if one.rows_of_pass1 == other.rows_of_pass1 else
               f"{one.name} and {other.name} have different fitting rows")
        raise attach(OtherRows(f"{what} is about one group of rows. {why}. Counts, thresholds, candidates and proofs of one say nothing about the other"),
                     step="stage2", fold=one.fold)


def read_by(router: Any, bins: pd.DataFrame) -> List[str]:
    """The bins that the rules of this router may use."""
    return list(READS.get(type(router), tuple(bins.columns)))


# =========================================================================== the corrected cascade
def pool_of(lab: Any, fold: int):
    """The fitting rows of a fold with their history, made from the training rows as PR 47 made them (``shared.features.fitting``)."""
    from corrected_cascade import graph as G
    from shared.features.fitting import FittingPool
    pop = lab.rows()
    mask = G.contexts("excluded_block")[f"outer_{fold}"].mask(pop.fold)
    return FittingPool(pop.X.loc[mask], pop.y.loc[mask], timeline=pop.timeline), pop


def corrected(run: Any, fold: int, remake: bool = True) -> Study:
    """The router of the corrected cascade in a fold, from a run that has opened its models (``replay.Replay``). ``remake=False`` leaves out what takes
    seconds: the features of the inner folds. Then the mask is only checked against its record, and no change of Pass 1 can be tried."""
    B._hold(run.arm == "glass", "only the router of GLASS has rules")
    return studied(run.models(fold)[1], run.x, fold, run.receipts(fold)[f"outer_{fold}.glass_router"], run.standing()[0], "sealed" if run.accepted else
                   "fitted", remake)


def studied(fit: Any, x: Any, fold: int, receipt: str, standing: str, which: str, remake: bool = True) -> Study:
    """A fitted router of PR 47's kind (``RouterFit``) with the rows it was learned on. ``x``: the experiment that it belongs to. ``which``: ``sealed``, or
    ``fitted`` where the experiment has fitted it."""
    from sklearn.model_selection import StratifiedKFold
    from glass_pipeline.glass_router.pipeline.glass_router_pipeline import GlassRouterPipeline
    from shared.features.fitting import labels_sha256, rows_sha256
    from shared.stage_io import label_fingerprint
    from .. import steps as T
    router, evidence = fit.router, fit.evidence
    title = f"{x.config.title}, fold {fold}"
    found, (pool, pop) = Checks(title, fold), pool_of(x.lab, fold)
    X, y = fit.bins, pool.y_fit.to_numpy().astype(np.int8)

    asked = T.configured(x.config, x.lab.basis).stage2.glass_config
    found.same("The configuration of the router", _config(asked), _config(router.config))
    found.same("The receipt of its fit", *2 * (receipt, ))
    found.same("The ids of the fitting rows", rows_sha256(X.index), rows_sha256(pool.X_fit.index))
    found.holds("No fitting row belongs to the rows that this fold keeps out", not np.isin(X.index, pop.X.index[np.asarray(pop.fold) == fold]).any(),
                f"{len(X):,} rows of 4 other blocks")
    found.same("The labels of the fitting rows", evidence["train_label_fingerprint"], label_fingerprint(X.index, y))
    builder = pool.router_engineer()
    engineer = builder.fit(pool.X_fit, pool.y_fit)
    found.same("The history behind the bins", fit.engineer.reference_.digest(), engineer.reference_.digest())
    made = pool.router_inner_features(builder)(pool.X_fit, pool.y_fit)
    found.holds("The bins, made again from the raw rows", made.base_bins.equals(X), f"{X.shape[1]} bins")

    record = B.pass2_population(fit)                                 # every count and id that is recorded about them agrees, or it stops here
    B._hold(
        record.kind == B.REMAINDER and record.rows is not None, f"the {which} router does not say on which rows Pass 2 was chosen. The smallest way to get "
        f"them is to fit the router of outer_{fold} once more: python -m cascade_workbench experiment review glass --context outer_{fold} --again stage2 "
        "--stage router shows what that costs, and runs nothing")
    found.same("The rows of Pass 2 in the mask and in the evidence", record.size, int(evidence["remainder"]["rows"]))
    found.same("The subscribers among them", record.subscribers, int(y[record.rows].sum()))
    inner = np.asarray(router.inner_fold_id_).astype(np.int8)
    plan = np.full(len(y), -1, np.int8)
    for j, (_, held) in enumerate(StratifiedKFold(router.config.pass1_oof_folds, shuffle=True, random_state=router.config.random_state).split(
            np.zeros(len(y)), y.astype(int))):
        plan[held] = j
    found.same("The inner fold of every row", digest(dict(fold=plan)), digest(dict(fold=inner)))
    inner_rules, frames, reads = tuple(tuple(_rule(r, "pass1", i) for i, r in enumerate(rules, 1))
                                       for rules in router.inner_pass1_rules_), None, read_by(router, X)
    if remake:
        frames, said = made(X, y.astype(int), inner.astype(int)), evidence.get("inner_feature_pathway") or {}
        mine = made.provenance(inner.astype(int))
        found.same("The labels behind the features of the inner folds", said.get("fit_label_sha256"), labels_sha256(X.index, y))
        every = lambda r: hashlib.sha256("|".join(f["bins_fingerprint"] for f in r.get("inner_folds") or ()).encode()).hexdigest()
        found.same("The features of the inner folds", every(said), every(mine))
        routed = np.zeros(len(y), bool)
        for j, rules in enumerate(router.inner_pass1_rules_):
            at = inner == j
            routed[at] = GlassRouterPipeline._rules_mask(rules, frames[j].loc[at])
        found.same("The rows that every inner Pass 1 leaves, asked again", digest(dict(left=np.asarray(record.rows))), digest(dict(left=~routed)))
        frames = {j: f[reads] for j, f in frames.items()}
    rules = B.rules(router)
    matched = B.matches(rules, X)
    for step, at in (("pass1", np.ones(len(X), bool)), ("pass2", record.rows)):
        mine, count = [i for i, r in enumerate(rules) if r.step == step], evidence["counts"][step]
        taken = matched[:, mine].any(axis=1) & at
        found.same(f"The rows that {B.NAMES[step]} takes", int(count["routed_rows"]), int(taken.sum()))
        found.same(f"The subscribers that {B.NAMES[step]} takes", int(count["routed_positives"]), int(y[taken].sum()))
    origin = f"the {which} router and the training rows"
    return Study(CORRECTED, x.config.title, fold, router.config, "pr47", X[reads], y,
                 np.asarray(record.rows).copy(), rules, evidence, fit.status, found.frame(), origin, standing, inner, frames, inner_rules, fit)


def _rule(rule: Any, step: str, number: int) -> B.Rule:
    return B.Rule(number, step, B.conditions(rule.segment), float(rule.precision))


def _config(config: Any) -> str:
    """A digest of what a router was asked for. Where the settings came from is no part of it."""
    said = {k: v for k, v in dataclasses.asdict(config).items() if k != "contract_provenance"}
    return hashlib.sha256(json.dumps(said, sort_keys=True, default=str).encode()).hexdigest()


# =========================================================================== counting on the rows of a study
def table(studies: Sequence[Study]) -> pd.DataFrame:
    """The rows of both passes in each fold: how many there are, how many subscribers, and what the inner Pass 1 has taken away."""
    out = []
    for s in studies:
        gone = ~s.left
        out.append(
            dict(baseline=s.baseline,
                 fold=s.fold,
                 rows=len(s.y),
                 subscribers=int(s.y.sum()),
                 rate=float(s.y.mean()),
                 taken=int(gone.sum()),
                 taken_subscribers=int(s.y[gone].sum()),
                 taken_right=float(1 - s.y[gone].mean()) if gone.any() else np.nan,
                 left=int(s.left.sum()),
                 left_subscribers=int(s.y[s.left].sum()),
                 left_rate=float(s.y[s.left].mean())))
    return pd.DataFrame(out)


def bins(study: Study) -> pd.DataFrame:
    """For every bin that a rule may use: on how many rows it holds, and how many of them are subscribers, for the rows of each pass."""
    out = []
    for c in study.X:
        v = study.X[c].to_numpy() == 1
        out.append(dict(bin=c, **{f"{n}_{k}": q for n, at in study.learned.items() for k, q in (("rows", int((v & at).sum())), ("subscribers", int(study.y[
            v & at].sum())))}))
    return pd.DataFrame(out)
