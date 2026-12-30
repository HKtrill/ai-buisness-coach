"""Ranking and calibration curves of an experiment of your own.

    trial.evaluate()                                   # first the evaluation, which stores measures and no curve
    found = curves.evidence(trial)                     # then this: another use of the outer labels, entered in the history
    show.ranking(found), show.calibration(found), show.changes(found)

A curve needs the label of every outer row once more. That is a use of outer labels like any other, so nobody gets one along with something else. It is asked
for here by name, and only an evaluation that has finished allows it (``completed``).

**Entered is not finished.** The history gets its entry before an evaluation reads a label. So an evaluation that broke off, or failed, has an entry too. It
stays counted, and it allows nothing here. What allows curves is the finished step ``evaluation``: its receipt is authentic, it was made from the very results
that are there now, each of them hashed again, and the history knows the execution that made it. Results that were made again need an evaluation of their own.

**Only what was evaluated has labels here.** An evaluation scores the rows that its folds have stored. A fold in which no cut met the policy is no part of it,
so it has no curve either. Any other row is refused: one of another fold, one without enough history, one that is named twice, and an id that is no whole
number.

**There is no second evaluation.** The entry is made by the function that enters an evaluation (``history.Folder.score``), with ``what`` set to ``curves``, and
with the folds and the policy that were evaluated. The number of outer scorings goes up by one. K, the number of configurations that were scored on outer rows,
stays, because this one was scored already. Asked again for the same evaluation, the entry that is there counts.

No step, contract or specification knows this module. So an experiment that exists keeps its identity, and stored results stay usable."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from .history import ExperimentError, need
from .presentation import evidence as E
from .views import counted, listed

WHAT = "curves"


class Evaluated(NamedTuple):
    """A finished evaluation of the results as they are now."""
    entry: Mapping[str, Any]                                         # its use of the outer labels, as the history has it
    receipt: str                                                     # of the finished step
    rows: Mapping[int, np.ndarray]                                   # the ids of the rows it has scored, by fold and in their stored order
    without: Tuple[int, ...]                                         # folds of the experiment that it left out, because no cut met the policy there

    @property
    def ids(self) -> np.ndarray:
        return np.concatenate([self.rows[k] for k in sorted(self.rows)])


# =========================================================================== what allows a curve
def completed(x) -> Evaluated:
    """The finished evaluation of the present results. Without one this is an error that says what there is instead, and what to do."""
    from corrected_cascade import graph as G
    from . import results
    from . import steps as T
    name = x.config.title
    need(x.plan and T.EVALUATION in x.blueprint.actions, f"{name}: nothing of it is scored here. The curves of the accepted reference need no entry, and "
         "every exhibit shows them")
    work, reads = x.work(), x.blueprint.reads[T.EVALUATION]          # every result in ``found`` was hashed now, and fits those it was made from
    lost = [n for n in reads if n not in work.found]
    need(not lost, f"{name} is not complete: {lost and lost[0]} did not run yet. review() shows what is left")
    made_from = {n: work.found[n].receipt for n in reads}
    uses, digest = [e for e in _scored(x) if e["what"] != WHAT], G.digest(made_from)
    if T.EVALUATION not in work.found:
        raise ExperimentError(f"{name}: " + _why_not([e for e in uses if e["specification"] == x.specification], digest))
    done = work.found[T.EVALUATION]
    receipt = done.verify(T.EVALUATION)
    record, execution = receipt["record"], x.lab.folder.attempt(done.source).start["execution"]
    need(record["parents"] == made_from, f"{name}: its evaluation was made from other results than the present ones")
    entry = next((e for e in uses if (e["execution"], e["results"]) == (execution, digest)), None)
    need(entry, f"{name}: the history does not know the evaluation that is stored. Entries are missing, so nothing is allowed here")
    need((entry["configuration"], entry["specification"]) == (x.config.identity, x.specification), f"{name}: these results were evaluated under another "
         "specification. evaluate(fresh=True) evaluates this one, and is counted")
    return Evaluated(entry, done.receipt, *_scored_rows(x, results.reader(x, work).results, record, entry))


def _scored(x) -> List[Mapping[str, Any]]:
    from .history import SCORED
    return [e for e in x.lab.folder.entries() if e["kind"] == SCORED]


def _why_not(uses: List[Mapping[str, Any]], digest: str) -> str:
    """Why there is no finished evaluation, from the evaluations of this specification that the history knows."""
    if not uses:
        return "it was not evaluated. Curves show an evaluated experiment and are no way around it: evaluate() comes first, and is counted"
    if not any(e["results"] == digest for e in uses):
        return ("its results were made again after the evaluation, or changed since. Curves need an evaluation of the present ones: evaluate() makes and "
                "counts it")
    return ("its evaluation is entered in the history and has no valid result. It broke off, it failed, or its result is gone. The entry stays counted, and "
            "allows no curve. evaluate() finishes it, and evaluate(retry=True) does so after a failure")


def _scored_rows(x, stored, record: Mapping[str, Any], entry: Mapping[str, Any]) -> Tuple[Dict[int, np.ndarray], Tuple[int, ...]]:
    """The rows that an evaluation has scored, by fold, from the results it has read, and the folds that it left out. They have to be what its record says:
    as many rows of the same folds, each in the block of its fold and there once."""
    if x.plan.scope == "context":
        said, without = {int(x.plan.contexts[0][-1]): record["stages"]["rows"]}, ()
        rows = {k: stored.load_arrays(x.blueprint.reads["evaluation"][0])["rows"] for k in said}
    else:
        said, without = {int(k): v["native"]["rows"] for k, v in sorted(record["folds"].items())}, tuple(int(k) for k in record["infeasible"])
        rows = {k: stored.load_arrays(f"policy.fold{k}")["rows"] for k in said}
    need(rows and sorted([*rows, *without]) == sorted(entry["folds"]), f"{x.config.title}: its evaluation covers other folds than those it was entered with")
    block = _blocks(x)
    for k, ids in rows.items():
        ok = len(ids) == said[k] and pd.Index(ids).is_unique and (block.reindex(ids) == k).all()
        need(ok, f"{x.config.title}, fold {k}: its evaluation has scored other rows than those that are stored")
    return rows, without


def _blocks(x) -> pd.Series:
    """The fold of every training row. No label is read for it."""
    pop = x.lab.rows()
    return pd.Series(np.asarray(pop.fold), index=pop.X.index)


# =========================================================================== the entry in the history
def _entry(x, done: Evaluated) -> Optional[Mapping[str, Any]]:
    same = ("execution", "configuration", "specification", "results")
    return next((e for e in _scored(x) if e["what"] == WHAT and e["folds"] == sorted(done.rows) and all(e[n] == done.entry[n] for n in same)), None)


def entered(x) -> Optional[Mapping[str, Any]]:
    """The entry of the history that allows curves of the present results, or None if there is none, or no finished evaluation behind it."""
    try:
        return _entry(x, completed(x))
    except ExperimentError:
        return None


def enter(x) -> Dict[str, Any]:
    """Enter the use of outer labels for curves: of the folds that were evaluated, under the policy that was evaluated. Only a finished evaluation can have
    such an entry (``completed``). If it has one, that one counts."""
    done = completed(x)
    same = {n: done.entry[n] for n in ("attempt", "execution", "arm", "configuration", "results", "specification", "policy")}
    return x.lab.folder.score(**same, what=WHAT, folds=sorted(done.rows))[0]


# =========================================================================== the labels
def labels(x, rows, *, whole: bool = False) -> Tuple[Optional[np.ndarray], str]:
    """The labels of these outer rows in the order of ``rows``, if a finished evaluation has scored them and the history has the entry for curves. Without
    that: None, and what to do. It enters nothing.

    Some of the evaluated rows are enough. A row that was not evaluated is an error, and so is one that is named twice. ``whole`` is for an exhibit, which
    puts labels beside a table: then ``rows`` has to be every evaluated row in the stored order. A table that also has the rows of folds without a cut gets
    no label at all, and the reason."""
    try:
        done = completed(x)
        allowed = _entry(x, done)
    except ExperimentError as exc:
        return None, str(exc)
    if not allowed:
        return None, ("The labels of these rows are not used here. Their evaluation is finished, and curves are another use, which is counted too. "
                      "curves.enter(...) enters it.")
    ids = _ids(rows)
    if whole and _blocks(x).reindex(ids).isin(done.without).any():
        return None, (f"No cut met the policy in {_named(done.without)}, so the evaluation covers only {_named(done.rows)}. curves.evidence(...) has the rows "
                      "that it covers with their labels.")
    _need_evaluated(x, done, ids)
    need(not whole or np.array_equal(ids, done.ids), "these are not all of the evaluated rows in their stored order, and an exhibit puts them side by side")
    return x.lab.rows().y.loc[ids].to_numpy(np.int8), ""


def _named(folds) -> str:
    return f"fold{'s' * (len(folds) > 1)} {listed(sorted(folds))}"


def _ids(rows) -> np.ndarray:
    """Row ids, if each is a whole number and named once. Nothing is made into one: a text, a truth value or a number with a decimal point is refused."""
    need(isinstance(rows, (list, tuple, range, np.ndarray, pd.Series, pd.Index)), f"rows is a {type(rows).__name__}: name a list of row ids, as in "
         "table(fold).index")
    given = np.asarray(rows) if isinstance(rows, (np.ndarray, pd.Series, pd.Index)) else np.array([*rows], dtype=object)
    whole = given.ndim == 1 and (given.dtype.kind in "iu" or all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in given))
    need(whole, "a row id is a whole number, as in table(fold).index. A text, a truth value or a number with a decimal point is none")
    need(len(given), "no row is named")
    known = [int(v) for v in given]
    need(all(abs(v) < 2 ** 63 for v in known), "a row id is a whole number of this population, and one of these is far too large")
    ids = np.array(known, dtype=np.int64)
    twice = len(ids) - len(np.unique(ids))
    need(not twice, f"{counted(twice, 'row')} of {len(ids):,} are there more than once. Name every row once")
    return ids


def _need_evaluated(x, done: Evaluated, ids: np.ndarray) -> None:
    """Every row has to be one that the evaluation has scored. The message counts the others by what is wrong with them."""
    odd = ids[~np.isin(ids, done.ids)]
    if not len(odd):
        return
    block = _blocks(x).reindex(odd)
    said = [(block.isna(), "in none of the training rows"), (block.isin(list(done.rows)), "without enough history, so no model has scored them"),
            (block.isin(done.without), f"of {_named(done.without) if done.without else ''}, where no cut met the policy and nothing was evaluated"),
            (block.notna() & ~block.isin([*done.rows, *done.without]), "of folds that this evaluation does not cover")]
    raise ExperimentError(f"{len(odd):,} of {counted(len(ids), 'row')} were not evaluated, so they have no label here: " + "; ".join(
        f"{int(at.sum()):,} {what}" for at, what in said if at.any()))


def evidence(x) -> E.Evidence:
    """The evaluated rows of an experiment with their labels, for every exhibit that needs them. This enters the use of the labels first. If the evaluation
    left out a fold, because no cut met the policy there, this has the rows of the other folds, and says so in its population."""
    folds = enter(x)["folds"]
    e = E.read(x, None if x.plan.scope == "context" or folds == sorted(x.plan.folds) else folds)
    y, why = labels(x, e.need_rows("A curve").row, whole=True)
    need(y is not None, why)
    return E.Evidence(e.arm, e.title, e.folds, x=x, frame=e.frame, y=y, worth=e.worth, because=e.because, result=e.result, modes=e.modes,
                      population=e.population)
