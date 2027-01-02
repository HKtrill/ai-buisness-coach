"""The rules of GLASS's router as data: which they are, which rows they match, and what the solver has proved about the choice.

    found = rulebook.rules(router)                      # in the order in which they are tried
    matched = rulebook.matches(found, bins)             # one column for each rule
    rulebook.counted(found, matched, populations)       # rows of each rule, alone and together
    rulebook.searches(fit)                              # one line for each search, from the evidence that was stored with the router

**A rule is a set of conditions.** All of them have to hold, and none comes first. PR 47 stores them as a Python set, and the order in which such a set is read
depends on the hash seed of the process. So they are sorted here, by bin and value, wherever they are shown, counted or compared (``Rule.conditions``). The
rules themselves do have an order: the first one that matches takes the row, and Pass 1 comes before Pass 2.

**Four ways to count the rows of a rule** (the words of PR 37's selector are in brackets, ``ilp_rule_selector.utils``):

==================  =======================================================================================================================
``matches``         rows on which all its conditions hold (raw coverage). Rules overlap, so these do not add up
``takes``           rows that no earlier rule of its pass matches (marginal coverage). These add up to the rows of the pass
``alone``           rows that no other rule of its pass matches (unique coverage). Without the rule they would be lost
union               rows that at least one rule of the pass matches (union coverage)
==================  =======================================================================================================================

**Three groups of rows, never mixed.** On the fitting side Pass 1 was chosen on all fitting rows, and Pass 2 on the rows that it was given: each was let
through by a Pass 1 that had been learned without the inner fold the row lies in. On the outer rows Pass 1 sees every row, and Pass 2 what this very Pass 1
leaves. What a rule reached is stated for one of these groups at a time.

**On which rows Pass 2 was chosen** is read by ``pass2_population`` alone, for every exhibit. It never assumes an answer: what is not recorded is said to be
not recorded, and what contradicts itself is an ``EvidenceError``.

**What the solver has proved** (``Search``). The rules are chosen by an integer programme with **two objectives**, one after the other: take as many rows as
the requirements allow (phase 1), and among the sets that take as many, one with little overlap and good rules (phase 2). CBC gets 300 seconds for each
phase. Each ends in one of these ways:

* it proves that nothing better exists;
* the time is over. Then the set it has found is allowed, and a better one may exist. Nobody knows;
* it proves that no allowed set exists, or it finds none in time.

Three numbers say how far a phase came, and none can stand for another:

==================  =======================================================================================================================
bound of phase 1    no allowed set takes more rows than that
``open``            (bound - rows taken) / bound, the measure of PR 47's rule R1. It is about phase 1 alone, and 0 where that is proved
``gaps``            what CBC states for each phase: the distance to its bound divided by its own objective, which in phase 2 is quality and overlap
==================  =======================================================================================================================

So a router can take the most rows that are possible (``open`` is 0) and still have a gap of 90% in phase 2.

A set that was not proved is accepted by PR 38 only after the same fit has been repeated and has given the same rules. That says that the search is repeatable.
It proves no optimum, and nothing here calls it one."""
from __future__ import annotations

import hashlib
import json
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PASSES = ("pass1", "pass2")
NAN = float("nan")                                                   # one object, so that two equal records with it are equal
NAMES = MappingProxyType(dict(pass1="Pass 1", pass2="Pass 2"))
#: How a phase of a search ended (``ilp_rule_selector``).
PROVEN, STOPPED, NOTHING, REFUSED, IMPOSSIBLE = "proven_optimal", "feasible_unproven", "no_solution", "rejected_incumbent", "infeasible"
STATES = MappingProxyType({
    PROVEN: "proved optimal", STOPPED: "time limit: an allowed set, no proof", NOTHING: "time limit: no usable set", REFUSED: "refused: the set breaks a "
    "requirement", IMPOSSIBLE: "proved: no allowed set exists"})
UNKNOWN = "not recorded"
#: The two phases of a search, by the names that every text, table and figure has for them.
PHASES = ("Most rows", "Best among equal sets")
#: What the status of a fit means (``shared.stage2.evaluation_protocol``, and the two that PR 47's recovery added). Only the first one is an optimum.
OPTIMAL = "valid_optimal"
STATUSES = MappingProxyType(
    dict(
        valid_optimal="every search proved its optimum", valid_unproven_documented="not proved optimal. The same fit was repeated and gave the same rules",
        valid_unproven_undocumented="not proved optimal, and the repeated fit gave other rules or none. PR 38 refuses such a fit", valid_unproven_bounded=
        "not proved optimal, and the repeated fit gave other rules. Accepted under recovery rule R1, because both sets lie close to the bound",
        pass1_empty_no_decision="it is proved that no allowed Pass 1 exists, so this one takes no row. Accepted under recovery rule R2",
        fallback_accepted_after_review="found by the greedy search and accepted after a review. No optimum",
        fallback_unreviewed="found by the greedy search, and not reviewed. PR 38 refuses such a fit",
        proven_infeasible="it is proved that no allowed set of rules exists",
        no_feasible_solution="no allowed set of rules was found, and it is not proved that none exists",
        insufficient_population_or_support="too few rows to learn from", fit_time_invalid="its record is not complete or contradicts itself"))
#: Why a fit without a proof was accepted all the same.
ACCEPTED = MappingProxyType(
    dict(
        valid_unproven_documented="was accepted because it was repeated and gave the same rules",
        valid_unproven_bounded="was accepted under recovery rule R1, because both of its fits lie close to the bound",
        pass1_empty_no_decision="was accepted under recovery rule R2, because it is proved that no allowed Pass 1 exists",
        fallback_accepted_after_review="was found by the greedy search and accepted after a review"))


# =========================================================================== the rules
class Rule(NamedTuple):
    """One rule. ``number`` is its place in the order in which the rules are tried, from 1. ``right`` is the share that the router works with: of the rows that
    the rule matched where its pass was chosen, those that did not subscribe (Pass 1) or did (Pass 2)."""
    number: int
    step: str
    conditions: Tuple[Tuple[str, int], ...]
    right: float

    @property
    def says(self) -> str:
        return " and ".join(f"{c} = {v}" for c, v in self.conditions)

    @property
    def leans(self) -> str:
        return "negative" if self.step == "pass1" else "positive"


def rules(router: Any) -> Tuple[Rule, ...]:
    """The rules of a fitted router in the order in which they are tried, each with its conditions sorted."""
    out: List[Rule] = []
    for step, group in zip(PASSES, (router.pass1_rules, router.pass2_rules)):
        for r in group:
            out.append(Rule(len(out) + 1, step, conditions(r.segment), float(router._get_rule_precision(r))))
    return tuple(out)


def conditions(segment: Any) -> Tuple[Tuple[str, int], ...]:
    """The conditions of a rule in one order, whatever the process."""
    return tuple(sorted((str(c), int(v)) for c, v in segment))


def identity(found: Sequence[Rule]) -> str:
    """A digest of which rules these are and in which order they are tried. The order of the conditions inside a rule plays no part."""
    return hashlib.sha256(json.dumps([[r.step, r.conditions] for r in found]).encode("utf-8")).hexdigest()


def matches(found: Sequence[Rule], bins: pd.DataFrame) -> np.ndarray:
    """Which rows each rule matches, one column for each rule. A bin that the rows do not have is an error, and no missing match."""
    out = np.ones((len(bins), len(found)), bool)
    for i, r in enumerate(found):
        for c, v in r.conditions:
            out[:, i] &= (bins[c] == v).to_numpy()
    return out


def routed(found: Sequence[Rule], matched: np.ndarray) -> np.ndarray:
    """The place of the first rule that matches each row, from 0, and -1 where none does. PR 47's trace counts in the same way (``inference.rules``)."""
    return np.where(matched.any(axis=1), matched.argmax(axis=1), -1) if len(found) else np.full(len(matched), -1)


def seen(found: Sequence[Rule], matched: np.ndarray) -> Dict[str, np.ndarray]:
    """Which rows each pass sees when the router scores: Pass 1 all of them, and Pass 2 those that no rule of this Pass 1 matches."""
    one = [i for i, r in enumerate(found) if r.step == "pass1"]
    return dict(pass1=np.ones(len(matched), bool), pass2=~matched[:, one].any(axis=1))


# =========================================================================== the rows that Pass 2 was chosen on
class EvidenceError(ValueError):
    """The stored record of a fit contradicts itself, its configuration or its rows, or has a form that PR 37's pipeline never writes."""


FULL, REMAINDER, UNRECORDED = "full", "oof_remainder", "not recorded"
LEARNED = MappingProxyType({FULL: "all fitting rows", REMAINDER: "rows that an inner Pass 1 has left", UNRECORDED: UNRECORDED})
#: What a report has only where Pass 2 had rows of its own (``GlassRouterPipeline._fit_oof_remainder``).
_OWN = ("pass1_oof_folds", "inner_pass1_rule_counts", "remainder_rows", "remainder_fraction", "remainder_positives", "remainder_base_rate", "recall_scale",
        "coverage_scale", "remainder_mask")
#: The same for the evidence (``glass_fold_evidence``).
_OWN_EVIDENCE = ("remainder", "inner_fold_rows", "m6_inner_oof_pass1")


class Population(NamedTuple):
    """The fitting rows on which Pass 2 was chosen. ``rows`` has one truth value for each fitting row, in the order of ``fit.bins``, and is None where they are
    not recorded. ``note`` says what is missing or could not be checked."""
    kind: str                                                        # ``full``, ``oof_remainder``, or not recorded
    rows: Optional[np.ndarray]
    size: Optional[int]
    subscribers: Optional[int]
    of: Optional[int]                                                # all fitting rows
    of_subscribers: Optional[int]
    note: str = ""

    @property
    def learned_on(self) -> str:
        return LEARNED[self.kind]


def _hold(ok: Any, why: str) -> None:
    if not ok:
        raise EvidenceError(f"The record of the rows that Pass 2 was chosen on cannot be used: {why}")


def _known(what: str, **values: Any) -> Optional[int]:
    """One count from all places that have it. Each has to be a whole number, and all have to agree."""
    found = {n: v for n, v in values.items() if v is not None}
    for n, v in found.items():
        _hold(isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v >= 0, f"{what}, from the {n}, is no count")
    _hold(len({int(v) for v in found.values()}) < 2, f"{what} differ between the {' and the '.join(found)}")
    return next((int(v) for v in found.values()), None)


def _part(record: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    """A part of a record that has to be a mapping where it is there at all."""
    value = record.get(name)
    _hold(value is None or isinstance(value, Mapping), f"{name} is no mapping")
    return {} if value is None else value


def pass2_population(fit: Any) -> Population:
    """On which fitting rows Pass 2 was chosen, from the records of the fit, after they were held against each other.

    The contract is the one of ``GlassRouterPipeline.fit`` and ``stage2_crossfit.evidence.glass_fold_evidence``. The configuration names one of two
    populations. ``full``: both passes on all fitting rows, and the report of the fit says nothing else. ``oof_remainder``, the registered one: the rows that
    were left by a Pass 1 of another inner fold. Then the report has ``remainder_mask``, one Boolean for each fitting row in their order, with its counts, and
    the evidence has the same counts and the ids of these rows.

    A configuration says what was asked for, and only a record says what was done. Without a record the population is ``not recorded``, and never ``full``. The
    word ``full`` in the evidence alone is no record either: that is also what ``glass_fold_evidence`` writes for a report that says nothing."""
    router, evidence = fit.router, getattr(fit, "evidence", None)
    report, evidence = getattr(router, "fit_report_", None), {} if evidence is None else evidence
    report = {} if report is None else report
    _hold(isinstance(report, Mapping) and isinstance(evidence, Mapping), "a record is no mapping")
    config, bins = getattr(router, "config", None), getattr(fit, "bins", None)
    asked = {n: v for n, v in (("configuration", getattr(config, "pass2_population", None)), ("router", getattr(router, "pass2_population", None))) if
             v is not None}
    told = {n: r["pass2_population"] for n, r in (("report", report), ("evidence", evidence)) if "pass2_population" in r}
    for n, v in (*asked.items(), *told.items()):
        _hold(isinstance(v, str) and v in (FULL, REMAINDER), f"the {n} names a population that PR 37 does not know")
    _hold(len({*asked.values(), *told.values()}) < 2, f"the {', the '.join((*asked, *told))} do not name the same population")
    own = [n for n in _OWN if n in report]
    _hold("pass2_population" in report or not own, "the report has rows of its own for Pass 2 and does not name the population")
    kind = next(iter(told.values()), UNRECORDED)
    left, counts = _part(evidence, "remainder"), {n: _part(_part(evidence, "counts"), n) for n in PASSES}
    _hold(kind != FULL or not own and not any(evidence.get(n) is not None for n in _OWN_EVIDENCE),
          "Pass 2 is recorded on all fitting rows, and beside it stand rows of its own")
    of = _known("The fitting rows", bins=None if bins is None else len(bins), evidence=evidence.get("n_train"), **{"count of Pass 1": counts[
        "pass1"].get("population_rows")})
    of_subscribers = _known("The subscribers among the fitting rows", evidence=evidence.get("train_positives"), **{"count of Pass 1": counts["pass1"].get(
        "population_positives")})
    one, other = getattr(router, "train_label_fingerprint_", None), evidence.get("train_label_fingerprint")
    _hold(one is None or other is None or one == other, "the evidence is about other fitting rows or labels than the router")
    stated = getattr(router, "training_base_rate", None)
    rate = _number(stated)
    _hold(stated is None or 0 <= rate <= 1, "the router has no share of subscribers between 0 and 1")
    _hold(stated is None or of is None or of_subscribers is None or abs(rate * of - of_subscribers) < 1e-6, "the router has another share of subscribers")
    if kind == FULL and "report" in told:
        for what, n, whole in (("The rows of Pass 2", "population_rows", of), ("The subscribers of Pass 2", "population_positives", of_subscribers)):
            _known(what, **{"count of Pass 2": counts["pass2"].get(n), "fitting rows": whole})
        return Population(FULL, None if bins is None else np.ones(len(bins), bool), of, of_subscribers, of, of_subscribers)
    if kind != REMAINDER:
        wish = next(iter(asked.values()), None)
        return Population(UNRECORDED, None, None, None, of, of_subscribers, "On which fitting rows Pass 2 was chosen is not recorded" + (
            f". Its configuration asks for {LEARNED[wish]}, and that says nothing about what was done" if wish else ""))
    return _remainder(report, evidence, left, counts["pass2"], bins, config, of, of_subscribers)


def _remainder(report: Mapping[str, Any], evidence: Mapping[str, Any], left: Mapping[str, Any], count: Mapping[str, Any], bins: Any, config: Any,
               of: Optional[int], of_subscribers: Optional[int]) -> Population:
    """Rows of its own: the mask and every number that is recorded about it. The mask is checked as it is, before anything is made of it."""
    mask, ids = report.get("remainder_mask"), left.get("index")
    if mask is not None:
        _hold(isinstance(mask, np.ndarray) and not isinstance(mask, np.ma.MaskedArray) and mask.dtype == np.bool_, "the mask is no array of truth values")
        _hold(mask.ndim == 1, f"the mask has {mask.ndim} dimensions and not one")
        _hold(of is None or len(mask) == of, f"the mask has {len(mask):,} entries for {of:,} fitting rows")
        of = len(mask)
    _hold(ids is None or isinstance(ids, (list, tuple)), "the ids of the rows are no list")
    size = _known("The rows of Pass 2", mask=None if mask is None else int(mask.sum()), report=report.get("remainder_rows"), evidence=left.get("rows"), **{
        "count of Pass 2": count.get("population_rows"), "list of ids": None if ids is None else len(ids)})
    subscribers = _known("The subscribers of Pass 2", report=report.get("remainder_positives"), evidence=left.get("positives"), **{
        "count of Pass 2": count.get("population_positives")})
    for what, part, whole in (("rows", size, of), ("subscribers", subscribers, of_subscribers), ("subscribers among its rows", subscribers, size)):
        _hold(part is None or whole is None or part <= whole, f"Pass 2 has more {what} than there are")
    _hold(size != 0, "Pass 2 has no row")
    for source, name, part, whole in ((report, "remainder_fraction", size, of), (report, "coverage_scale", size, of), (
            report, "recall_scale", subscribers, of_subscribers), (report, "remainder_base_rate", subscribers, size), (left, "prevalence", subscribers, size)):
        share = source.get(name)
        if share is not None and part is not None and whole:
            _hold(_number(share) == _number(share) and abs(_number(share) - part / whole) < 1e-9, f"{name} is another share than its counts give")
    for name in ("pass1_oof_folds", "random_state", "inner_feature_ranker"):
        if name in report and hasattr(config, name):
            _hold(report[name] == getattr(config, name), f"{name} is another one in the report than in the configuration")
    _hold(report.get("pass2_precision_measured_on") in (None, "remainder"), "the precision of Pass 2 was measured on other rows than its own")
    outside = None if size is None or of is None else of - size
    _known("The rows that no Pass 2 rule was asked about", evidence=_part(evidence, "m6_inner_oof_pass1").get("routed_rows"), **{"rows of Pass 2": outside})
    folds, inner, many = report.get("pass1_oof_folds"), evidence.get("inner_fold_rows"), report.get("inner_pass1_rule_counts")
    _hold(many is None or isinstance(many, (list, tuple)) and (folds is None or len(many) == folds), "there is not one count of rules for each inner fold")
    if inner is not None:
        _hold(isinstance(inner, (list, tuple)) and all(_known("The rows of an inner fold", evidence=n) is not None for n in inner), "the inner folds are no "
              "list of counts")
        _hold((of is None or sum(inner) == of) and (folds is None or len(inner) == folds), "the inner folds do not add up to the fitting rows")
    if mask is None:
        return Population(REMAINDER, None, size, subscribers, of, of_subscribers, "Pass 2 was chosen on rows that an inner Pass 1 has left. Which rows these "
                          "are is not recorded with this router, so its rules cannot be counted on them")
    if ids is None or bins is None:
        return Population(REMAINDER, mask, size, subscribers, of, of_subscribers, "The ids of the rows of Pass 2 are not recorded beside their mask. Their "
                          "number was checked, and their order was not")
    _hold(np.array_equal(np.asarray(bins.index)[mask], np.asarray(ids)), "the mask marks other rows than the evidence names")
    return Population(REMAINDER, mask, size, subscribers, of, of_subscribers)


def populations(fit: Any) -> Dict[str, Optional[np.ndarray]]:
    """The fitting rows that each pass was chosen on, for ``counted``, ``unions`` and ``overlaps``. None where they are not recorded."""
    return dict(pass1=np.ones(len(fit.bins), bool), pass2=pass2_population(fit).rows)


# =========================================================================== counting
def _of(populations: Mapping[str, Optional[np.ndarray]], step: str, matched: np.ndarray) -> Optional[np.ndarray]:
    at = populations[step]
    if at is not None:
        _hold(isinstance(at, np.ndarray) and at.dtype == np.bool_ and at.shape == (len(matched), ), f"{NAMES[step]} has no truth value for each row")
    return at


def counted(found: Sequence[Rule], matched: np.ndarray, populations: Mapping[str, np.ndarray], y: Optional[np.ndarray] = None) -> pd.DataFrame:
    """One line for each rule: its rows among those that its pass has (module docstring), with the subscribers among them where ``y`` is given. A pass whose
    rows are not recorded has lines without numbers."""
    out = []
    for step in PASSES:
        mine, at = [i for i, r in enumerate(found) if r.step == step], _of(populations, step, matched)
        if at is None:
            out += [dict(number=found[i].number, step=step) for i in mine]
            continue
        m = matched[:, mine] & at[:, None]
        sets = dict(matches=m, takes=m & (np.cumsum(m, axis=1) == 1), alone=m & (m.sum(axis=1, keepdims=True) == 1))
        for j, i in enumerate(mine):
            line = dict(number=found[i].number, step=step, of=int(at.sum()), **{n: int(s[:, j].sum()) for n, s in sets.items()})
            if y is not None:
                line.update({f"{n}_subscribers": int(y[s[:, j]].sum()) for n, s in sets.items()})
            out.append(line)
    names = ["number", "step", "of", "matches", "takes", "alone"] + ["matches_subscribers", "takes_subscribers", "alone_subscribers"] * (y is not None)
    return pd.DataFrame(out, columns=names)


def unions(found: Sequence[Rule], matched: np.ndarray, populations: Mapping[str, np.ndarray], y: Optional[np.ndarray] = None) -> pd.DataFrame:
    """One line for each pass: the rows it has, those that at least one of its rules matches, and those that two or more match."""
    out = []
    for step in PASSES:
        mine, at = [i for i, r in enumerate(found) if r.step == step], _of(populations, step, matched)
        if at is None:
            out.append(dict(step=step, rules=len(mine)))
            continue
        many = (matched[:, mine] & at[:, None]).sum(axis=1)
        line = dict(step=step, rules=len(mine), of=int(at.sum()), rows=int((many > 0).sum()), twice=int((many > 1).sum()))
        if y is not None:
            line.update(of_subscribers=int(y[at].sum()), subscribers=int(y[many > 0].sum()))
        out.append(line)
    names = ["step", "rules", "of", "rows", "twice"] + ["of_subscribers", "subscribers"] * (y is not None)
    return pd.DataFrame(out, columns=names)


def overlaps(found: Sequence[Rule], matched: np.ndarray, populations: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """For every two rules of a pass, how many rows both of them match."""
    out = []
    for step in PASSES:
        mine, at = [i for i, r in enumerate(found) if r.step == step], _of(populations, step, matched)
        out += [] if at is None else [dict(step=step, one=found[a].number, other=found[b].number, both=int((matched[:, a] & matched[:, b] & at).sum()))
                for n, a in enumerate(mine) for b in mine[n + 1:]]
    return pd.DataFrame(out, columns=["step", "one", "other", "both"])


# =========================================================================== how the rules were chosen
class Search(NamedTuple):
    """One search for a set of rules, from the evidence that was stored with the router. A number that was not recorded is NaN, and an ending that was not is
    ``not recorded``. ``rows``, ``subscribers`` and ``of`` are on the rows that the search was given."""
    key: str
    step: str
    status: str                                                      # of this selection, by the rule of PR 38 or of the recovery
    found: str                                                       # ``ilp``, ``greedy_fallback``, ``infeasible``
    candidates: float                                                # the rules that met the requirements for a single rule, before equal ones were merged
    rules: int
    rows: float
    subscribers: float
    of: float
    of_subscribers: float
    unit: str                                                        # what phase 1 counts: rows, as registered for both passes, or else subscribers
    reached: float                                                   # how many of them the set has that was taken
    bound: float                                                     # no allowed set reaches more than that
    phase1: str
    phase2: str
    gaps: Tuple[float, float]                                        # as CBC states them for its two phases, each relative to its own objective
    repeated: str                                                    # what the repeated fit gave, where there was one
    asked: Mapping[str, Any]                                         # the requirements of the set

    @property
    def name(self) -> str:
        inner = self.key.partition("[")[2].rstrip("]")
        return f"Pass 1 without inner fold {inner}" if inner else NAMES[self.step]

    @property
    def proven(self) -> bool:
        """Whether both phases proved their optimum. Only then may anybody call this set the best one."""
        return self.phase1 == self.phase2 == PROVEN

    @property
    def empty(self) -> bool:
        """It is proved that no allowed set exists. So nothing is left to prove, and there is no gap."""
        return self.found == "infeasible" and self.phase1 == IMPOSSIBLE

    @property
    def open(self) -> float:
        """The share of the bound of phase 1 that the set does not reach: how many more rows a set could take at most. 0 where phase 1 proved its optimum, and
        NaN where nobody can say. It says nothing about phase 2."""
        if self.phase1 == PROVEN:
            return 0.
        return float((self.bound - self.reached) / self.bound) if self.bound > 0 and self.reached == self.reached else NAN

    @property
    def said(self) -> str:
        """What is known about this set, in words that follow the name of the search: first the rows it takes, then the choice among sets that take as many,
        each with the gap that the solver states for it."""
        if self.empty:
            return "takes no row, because it is proved that no allowed set exists"
        if self.found == "infeasible":
            return "takes no row, because the solver found no allowed set in time. That none exists is not proved, and there is no gap"
        if self.found == "greedy_fallback":
            return "comes from the greedy search, because the solver had no set in time. So nothing is proved, and there is no gap"
        if self.proven:
            return "is proved optimal"
        return f"{self._first()}. The choice among sets that take as many {self._second()}"

    def _first(self) -> str:
        if self.phase1 == PROVEN:
            return f"is proved to take the most {self.unit}"
        if self.phase1 != STOPPED:
            return f"has no proof that it takes the most {self.unit} ({STATES.get(self.phase1, self.phase1)}, {gap_said(self.gaps[0])})"
        if self.open != self.open:
            return f"stopped at the time limit, and no bound was recorded ({gap_said(self.gaps[0])})"
        return (f"stopped at the time limit with {self.reached:,.0f} {self.unit}, and at most {self.bound:,.0f} are possible ({self.open:.1%} open, "
                f"{gap_said(self.gaps[0])})")

    def _second(self) -> str:
        if self.phase2 == PROVEN:
            return "is proved"
        if self.phase2 == UNKNOWN:
            return "is not recorded, and neither is a gap"
        kept = "" if self.phase2 == STOPPED else "its search gave no usable set, so that of the first search was kept, "
        return f"is not proved ({kept}{gap_said(self.gaps[1])})"

    def phase(self, i: int) -> str:
        """How phase 1 or 2 ended, with its gap where it has no proof. Phase 2 is run only after a set of phase 1."""
        state = (self.phase1, self.phase2)[i - 1]
        if i == 2 and state == UNKNOWN and self.phase1 not in (PROVEN, STOPPED, UNKNOWN):
            return "not run"
        return STATES.get(state, state) if state in (PROVEN, IMPOSSIBLE) else f"{STATES.get(state, state)}, {gap_said(self.gaps[i - 1])}"


def gap_said(gap: float) -> str:
    """The solver's own gap for one phase. Where it stated none, that is said."""
    return f"solver gap {gap:.1%}" if gap == gap else "no gap recorded"


def _number(value: Any) -> float:
    return float(value) if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) else NAN


def searches(fit: Any) -> List[Search]:
    """Every search behind a fitted router (``corrected_cascade.stage2.RouterFit``): Pass 1, Pass 2, and the Pass 1 of each inner fold, which decided on the
    rows that Pass 2 was chosen on. All of it is read from the evidence that PR 47 stored with the router."""
    evidence, status = fit.evidence or {}, fit.status or {}
    reports, counts = evidence.get("selection_reports") or {}, evidence.get("counts") or {}
    again = evidence.get("m3_reproduction") or {}
    slots = [("pass1", "pass1", reports.get("pass1")), ("pass2", "pass2", reports.get("pass2"))]
    slots += [(f"inner_pass1[{j}]", "pass1", r) for j, r in enumerate(reports.get("inner_pass1") or [])]
    return [_search(key, step, r, counts.get(key) or {}, (status.get("by_key") or {}).get(key), again) for key, step, r in slots if isinstance(r, Mapping)]


def unrecorded(router: Any) -> List[Search]:
    """The two searches of a router without any evidence: its rules are there, and how they were chosen is not. A table that left them out would hide that."""
    return [_search(step, step, {}, {}, None, {})._replace(rules=len(getattr(router, f"{step}_rules"))) for step in PASSES]


def _search(key: str, step: str, r: Mapping[str, Any], count: Mapping[str, Any], status: Optional[str], again: Mapping[str, Any]) -> Search:
    one, two = (r.get(p) if isinstance(r.get(p), Mapping) else {} for p in ("phase1", "phase2"))
    log = lambda p, n: _number((p.get("solver_log") or {}).get(n))
    asked = {n: r.get(n) for n in ("min_rules", "max_rules", "union_ratio", "union_ratio_floor", "union_support_floor", "union_leakage_cap", "novelty_floor")
             if r.get(n) is not None}
    found = str(r.get("source") or UNKNOWN)
    state = one.get("state") or (IMPOSSIBLE if found == "infeasible" and r.get("stage") is not None else UNKNOWN)      # too few rules, before any solver
    return Search(
        key, step, status or UNKNOWN, found, _number(r.get("candidates_after_gates")), int(r.get("n_selected") or 0),
        *(_number(count.get(n)) for n in ("routed_rows", "routed_positives", "population_rows", "population_positives")),
        {"positives": "subscribers"}.get(r.get("union_weight"), "rows"), _number(r.get("union_coverage")), log(one, "bound"), state,
        two.get("state") or UNKNOWN, (log(one, "gap_rel"), log(two, "gap_rel")), _again(key, r, again), asked)


def _again(key: str, r: Mapping[str, Any], again: Mapping[str, Any]) -> str:
    """What the repeated fit gave for a search that was not proved."""
    if key not in (again.get("selections") or {}):
        return ""
    other = (again["selections"][key] or {}).get("rerun")
    if again.get("error") or not isinstance(other, Mapping):
        return "failed"
    same = all(other.get(n) == r.get(n) for n in ("source", "selected_rule_ids", "union_rows"))
    return "gave the same rules" if same else "gave other rules"


class Left(NamedTuple):
    """What some searches leave unproved in one of the two phases."""
    many: int                                                        # how many of them have no proof for it
    gap: float                                                       # the largest gap that the solver states for it, NaN if it states none
    silent: int                                                      # for how many it states none
    open: float = NAN                                                # phase 1 alone: the largest share of a bound that is open
    unbounded: int = 0                                               # phase 1 alone: how many have no bound

    @property
    def said(self) -> str:
        """How far they came, by both measures where they are known. Nothing if all have a proof."""
        if not self.many:
            return "proved"
        some = lambda n: "" if n == self.many else f" for {n} of {self.many}"
        out = [f"up to {self.open:.1%} open"] * (self.open == self.open) + [f"no bound recorded{some(self.unbounded)}"] * bool(self.unbounded)
        out += [f"solver gap up to {self.gap:.1%}"] * (self.gap == self.gap) + [f"no gap recorded{some(self.silent)}"] * bool(self.silent)
        return ", ".join(out)


def left(found: Iterable[Search]) -> Tuple[Left, Left]:
    """What these searches leave unproved in phase 1 and in phase 2. A search that is proved to have no allowed set leaves nothing."""
    found, out = [s for s in found if not s.empty], []
    for i, states in enumerate(([s.phase1 for s in found], [s.phase2 for s in found])):
        lost = [s for s, state in zip(found, states) if state != PROVEN]
        gaps = [s.gaps[i] for s in lost if s.gaps[i] == s.gaps[i]]
        opens = [s.open for s in lost if s.open == s.open] if i == 0 else []
        out.append(Left(len(lost), max(gaps, default=NAN), len(lost) - len(gaps), max(opens, default=NAN), (len(lost) - len(opens)) * (
            i == 0)))
    return out[0], out[1]


def together(some: Iterable[Left]) -> Left:
    """The same for several routers."""
    some = list(some)
    most = lambda values: max((v for v in values if v == v), default=NAN)
    return Left(sum(x.many for x in some), most(x.gap for x in some), sum(x.silent for x in some), most(x.open for x in some), sum(x.unbounded for x in some))


class Proof(NamedTuple):
    """What is known about the choice of a router's rules, for whoever shows the router. ``text`` always says it when an optimum was not proved.

    ``main`` is about Pass 1 and Pass 2, and ``inner`` about the searches that made the fitting rows of Pass 2, each for phase 1 and phase 2. Both are None
    where only PR 47's seal speaks: it has one largest gap for both phases and does not say whose it is."""
    text: str
    status: str
    optimal: bool                                                    # every search proved its optimum
    open: float                                                      # the largest open share of phase 1 in Pass 1 or Pass 2, NaN if one is unknown
    phases: int
    proven: int
    gap: float = NAN                                                 # the largest gap that the solver states for any phase, by its own measure
    main: Optional[Tuple[Left, Left]] = None
    inner: Optional[Tuple[Left, Left]] = None
    impossible: int = 0                                              # phases that proved that no allowed set exists. No optimum, and nothing left open


def proof(fit: Any) -> Proof:
    """The searches of one stored router together. Every presentation of a router says this."""
    return _proof(searches(fit), str((fit.status or {}).get("status") or UNKNOWN))


def _proof(found: Sequence[Search], status: str) -> Proof:
    phases = [p for s in found for p in (s.phase1, s.phase2)]
    proven = sum(p == PROVEN for p in phases)
    if not found or all(p == UNKNOWN for p in phases):
        return Proof("How its rules were chosen is not recorded, and neither is a gap", status, False, NAN, 0, 0)
    main, rest = [s for s in found if s.key in PASSES], [s for s in found if s.key not in PASSES]
    if status == OPTIMAL and proven == len(phases):
        return Proof(f"Its rules are proved optimal, in all {len(phases)} solver phases", status, True, 0., len(phases), proven, 0., left(main), left(rest))
    said, inner = [f"{s.name} {s.said}" for s in main if not s.proven], left(rest)
    lost, empty = sum(not s.proven and not s.empty for s in rest), sum(s.empty for s in rest)
    if lost:
        said.append(f"{lost} of the {len(rest)} searches for the fitting rows of Pass 2 {'is' if lost == 1 else 'are'} not proved. {phases_said(inner)}")
    if empty:
        said.append(f"{empty} of the {len(rest)} searches for the fitting rows of Pass 2 took no row, because it is proved that no allowed set exists")
    known, gaps = [s.open for s in main], [g for s in found for g in s.gaps if g == g]
    return Proof(". ".join(["Its rules are not proved optimal", *said, f"The fit {accepted(status)}"]), status, False,
                 NAN if any(o != o for o in known) else max(known, default=NAN), len(phases), proven, max(gaps, default=NAN),
                 left(main), inner, sum(p == IMPOSSIBLE for p in phases))


def accepted(status: str) -> str:
    """What the status of a fit without a proof says about it, in words that follow ``the fit``."""
    if status == OPTIMAL:
        return "has the status of a proved optimum, and its phases say otherwise"
    if status == UNKNOWN:
        return "has no status on record"
    return ACCEPTED.get(status) or f"has the status {status}: {STATUSES.get(status, 'a status that is not known here')}"


def phases_said(some: Tuple[Left, Left]) -> str:
    """Both phases by the names that the tables have for them."""
    return ". ".join(f"{name}: {x.said}" for name, x in zip(PHASES, some))


def unproved(p: Proof) -> str:
    """What has no proof in one router or cross-fit, for the cell of a table: the phases that have none, each with its gap."""
    if not p.phases:
        return "not recorded, and neither is a gap"
    if p.optimal:
        return "nothing"
    if p.main is None:
        return f"solver gap up to {p.gap:.1%}, its phase not recorded" if p.gap == p.gap else "no gap recorded"
    return ". ".join([f"{name}: {x.said}" for name, x in zip(PHASES, p.main) if x.many] + inside(p.inner)) or "a Pass 1 that takes no row"


def inside(some: Tuple[Left, Left]) -> List[str]:
    """What has no proof in the searches that made the fitting rows of Pass 2."""
    return [f"{name}, for the rows of Pass 2: {x.said}" for name, x in zip(PHASES, some) if x.many]


def recorded(evidence: Any, status: Any) -> Proof:
    """The same from the receipt of a step, without its router. A cross-fit has one record for each of its folds, and their searches count together."""
    records = [e for e in (evidence if isinstance(evidence, (list, tuple)) else [evidence]) if isinstance(e, Mapping)]
    found = [s for e in records for s in searches(_Record(e, status if isinstance(status, Mapping) else {}))]
    worst = status.get("status") if isinstance(status, Mapping) else listed_status(status) if status else None
    return _proof(found, str(worst or UNKNOWN))


class _Record(NamedTuple):
    evidence: Mapping[str, Any]
    status: Mapping[str, Any]


def recovered() -> Dict[str, Dict[str, Any]]:
    """The rule searches that had stopped in PR 47's authoritative run, by the name of the fit: why each one stopped, and which rule of the registered
    supplement was there for it. Read from the supplement itself (``step3b_recovery_v1.json``), so no file of the run is needed.

    ``impossible``: it is proved that no allowed Pass 1 exists, so the same search ends in the same way every time. The other kind ended by the clock."""
    from fractions import Fraction
    from corrected_cascade import recovery as R
    known, out = R.registration(), {}
    for name in known["scope"]["failed"]:
        context, _, kind = name.partition(".")
        if kind == "glass_router":
            q = known["diagnosis"]["router"]["quality"]
            out[name] = dict(
                context=context, kind=kind, rule="R1", impossible=False, why=
                (f"Pass 2 ended at the time limit, and the same fit once more gave other rules: {q['coverage']:,} rows and {q['repeat_coverage']:,}, both "
                 f"within {max(q['bound_gap'], q['repeat_bound_gap']):.1%} of the bound"))
        else:
            d = known["diagnosis"]["pass1_infeasibility"][name]
            asked, best = float(Fraction(d["diagnostic"]["constraints"]["union_npv_floor"])), d["diagnostic"]["best_single_npv_at_support_floor"]
            out[name] = dict(
                context=context, kind=kind, rule="R2", impossible=True, fold=int(d["fold"]), asked=asked, best=float(best), why=
                (f"in fold {d['fold']} of its cross-fit an inner Pass 1 is impossible, and that is proved: {asked:.0%} right are required, and the best rule "
                 f"has {best:.2%}"))
    return out


def sealed(context: str, kind: str = "glass_router") -> Dict[str, Any]:
    """What PR 47's seal says about the searches of a context, without its files. The seal counts the phases of every fit, and a fit that was not proved was
    made twice, so its counts are higher than those of the stored router. ``largest_gap`` is over both phases, as CBC states it. The gap of phase 2 is about
    the choice among sets that take equally many rows."""
    from . import planning as PL
    node = PL.seal()["nodes"][f"{context}.{kind}"]
    s = node.get("solver") or {}
    status = s.get("statuses") or node.get("statuses") or UNKNOWN
    return dict(context=context, kind=kind, phases=int(s.get("cbc_phases") or 0), states=dict(s.get("states") or {}), statuses=[status] if isinstance(
        status, str) else list(status), fits=int(s.get("glass_fits") or 0), largest_gap=_number(s.get("max_gap_rel")), recovered=node.get(
            "provenance") == "recovered")


def sealed_proof(context: str, kind: str = "glass_router") -> Proof:
    """The same about a router of the accepted run whose file is not opened, or about one of its cross-fits."""
    s = sealed(context, kind)
    if not s["phases"]:
        return Proof("How its rules were chosen is not recorded here, and neither is a gap", listed_status(s["statuses"]), False, NAN, 0, 0)
    proven, status = int(s["states"].get(PROVEN, 0)), listed_status(s["statuses"])
    if status == OPTIMAL and proven == s["phases"]:
        return Proof(f"Its rules are proved optimal, in all {proven} solver phases", status, True, 0., s["phases"], proven, 0.)
    twice = ", in two identical fits," * (s["fits"] == 2)
    return Proof(f"Its rules are not proved optimal. {proven} of {s['phases']} solver phases{twice} ended with a proof. {sealed_gap(s['largest_gap'])}. "
                 f"The fit {accepted(status)}", status, False, NAN, s["phases"], proven, s["largest_gap"],
                 impossible=int(s["states"].get(IMPOSSIBLE, 0)))


def sealed_gap(gap: float) -> str:
    return f"The largest solver gap is {gap:.1%}, and PR 47's seal does not say for which phase" if gap == gap else "PR 47's seal has no gap for it"


def listed_status(statuses: Sequence[str]) -> str:
    """One status for several fits: the one furthest from an optimum."""
    order = [OPTIMAL, "valid_unproven_documented", "fallback_accepted_after_review", "valid_unproven_bounded", "pass1_empty_no_decision"]
    return max(statuses, key=lambda s: order.index(s) if s in order else len(order))
