"""Another setting for the router, tried by hand on the fitting rows of a study: what it changes, what stays, what it costs, and what comes out.

    trial = desk.trial(one, WorkbenchConfig.reference("glass").override(stage2=dict(min_union_precision_pass2=.25)))
    trial.review()                                 # the change, what follows from it, what is reused, and the code that starts the solver
    trial.look()                                   # without the solver: what is settled already, and the best sets of up to three rules
    trial.run(confirm="3f9a1c2b7d10")              # with PR 47's solver, one search after the other
    trial.outcome                                  # what came out, or nothing if the last run failed

**What hangs on what** (``needs``) follows the code of PR 47's router, and a test changes every setting once to hold this table against it:

====================  =================================================================================================================
Pass 1                its candidates read the requirements for a single rule, and its set those for the whole set
rows of Pass 2        five more searches of Pass 1, each without one inner fold. So **every** change of Pass 1 can change them
Pass 2                its candidates read the rows of Pass 2 and the requirements for a single rule, its set those for the whole set
====================  =================================================================================================================

Three settings look like settings of one pass and reach both. The evaluator drops every rule below half of the *smaller* of the two supports. The longest
rule and the weight of the diversity are the same for both searches. And one switch turns the novelty on for both.

**Three ways to an answer**, from cheap to dear, and the outcome says for every search which one it was:

* *settled*: the recorded search has proved it already (``frontier.settled``). Nothing runs;
* *up to three rules*: the candidates are made again and every set of up to three of them is looked at. No solver. A larger set may be better;
* *solver*: PR 47's selector with its registered time limit, after a confirmation.

**How a search ended** is said apart from the way (``ENDINGS``), because a search without a set is no search with an empty set. PR 37's router stops its fit
when Pass 1, or Pass 1 of an inner fold, finds no allowed set. So there are no rows for Pass 2 then, and a trial gives none either: ``Outcome.left`` is None,
Pass 2 is not searched, and nothing is counted behind it. One rule of PR 47 lets every row go on instead (R2). It is registered for named steps of that run,
and only where it is proved that no set exists. A trial does not use it. Where the record of an accepted router has it, the record stays as it is and says so.

None of them fits a model. The candidates are tried in one fixed order and not in that of a forest. So none of them is the router that a fit would give, and
nothing here is a result of the cascade. ``Experiment.run(stage="router")`` fits one, forests included, and needs a confirmation of its own.

**A change of the rows is no merit of the setting.** Where another Pass 1 leaves other rows, ``Outcome.steps`` counts three things one after the other: the
old rules on the old rows, the old rules on the new rows, and the new rules on the new rows."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .. import rulebook as B
from .. import schema as S
from ..configuration import WorkbenchConfig
from ..views import Report, bullets, duration, listed, short, table
from . import frontier as F
from . import generation as N
from . import work as W
from .populations import CORRECTED, Study, moved

#: What decides beside Pass 1 which rows Pass 2 gets: the registered settings of the router that no search reads. Nobody can change them here (``schema``).
FIXED = tuple(x.name for x in S.settings("glass") if (x.section, x.use) == ("stage2", "frozen") and x.source.startswith("router.") and x.name not in {
    n for reads in (W.SINGLE, W.SET) for names in reads.values() for n in names})
#: The parts of a router in the order in which they are made, with the settings that each of them reads.
PARTS = MappingProxyType(dict(
    candidates1=("the candidates of Pass 1", W.SINGLE["pass1"]), set1=("the set of Pass 1", W.SET["pass1"]),
    rows=("the rows of Pass 2", FIXED),
    candidates2=("the candidates of Pass 2", W.SINGLE["pass2"]), set2=("the set of Pass 2", W.SET["pass2"])))
FOLLOWS = MappingProxyType(dict(candidates1=(), set1=("candidates1",), rows=("candidates1", "set1"), candidates2=("rows",), set2=("candidates2",)))
#: Settings that no code of the router reads, or that change nothing here because every rule gets the same value (``schema``).
UNREAD = ("mode", "max_jaccard_overlap", "max_high_overlap_rules", "max_feature_reuse_pass1", "max_feature_reuse_pass2", "contract_provenance")
SETTLED, UP_TO_THREE, SOLVER, SKIPPED = "settled", "up to three rules", "solver", "not searched"
#: How a search ended. The first five give a router what it needs, and the others do not.
PROVED, STOPPED, GREEDY = "proved set", "time limit with an allowed set", "time limit with the set of the greedy search"
THREE = "allowed set of up to three rules"
RECOVERED = "no rule, by recovery R2 of PR 47"
IMPOSSIBLE, NOT_FOUND, SILENT = "proved: no allowed set", "no allowed set of up to three rules", "time limit without an allowed set"
LEFT_OUT = "left out on purpose"
GIVES = (PROVED, STOPPED, GREEDY, THREE, RECOVERED)
ENDINGS = MappingProxyType({
    PROVED: "both phases of the solver are proved. Another set can be equally good",
    STOPPED: "the solver had an allowed set when its time was over. A better one may exist",
    GREEDY: "the solver had no set in time, and PR 37's greedy search found an allowed one. PR 38 accepts such a fit only after a review",
    THREE: "the best of all sets of up to three rules. A larger one was not looked for",
    RECOVERED: "it is proved that no set is allowed, and PR 47 registered for this very step that all rows go on to Pass 2",
    IMPOSSIBLE: "it is proved that these candidates give no allowed set. PR 37's fit stops here",
    NOT_FOUND: "no set of up to three rules is allowed. A larger one was not looked for, so nothing is proved",
    SILENT: "the solver had no allowed set when its time was over. Nothing is proved. PR 37's fit stops here",
    SKIPPED: "a search of Pass 1 gave no set, so there are no rows to search",
    LEFT_OUT: "a diagnostic without Pass 1. No configuration gives that"
})
#: What is known before anything runs, and leaves nothing to search.
ANSWERED = (SETTLED, SKIPPED, F.NOTHING)
#: The status of a recorded search that PR 47 has completed by its recovery rule R2.
R2 = "pass1_empty_no_decision"
#: The time limit of PR 47's selector for each of the two phases of a search, in seconds.
LIMIT = 300


class Unconfirmed(RuntimeError):
    """The solver would run, and nobody confirmed it."""


class NotPossible(ValueError):
    """These rows do not hold what a question needs."""


def needs(old: Any, new: Any) -> pd.DataFrame:
    """What another configuration of the router makes necessary, part by part: ``again`` where a part reads a changed setting or stands on a part that is made
    again, and ``kept`` otherwise."""
    changed = {f.name for f in dataclasses.fields(old) if getattr(old, f.name) != getattr(new, f.name) and f.name not in UNREAD}
    out, state = [], {}
    for part, (name, reads) in PARTS.items():
        own, before = [r for r in reads if r in changed], [p for p in FOLLOWS[part] if state[p] == "again"]
        state[part] = "again" if own or before else "kept"
        why = f"reads {listed(own)}" if own else f"stands on {PARTS[before[0]][0]}" if before else ""
        out.append(dict(part=part, name=name, state=state[part], why=why))
    lost = changed - {r for _, reads in PARTS.values() for r in reads}
    B._hold(not lost, f"it is not known what {listed(sorted(lost))} changes")
    return pd.DataFrame(out)


class Chosen(NamedTuple):
    """The set of rules of one search, and how it is known."""
    key: str
    step: str
    rules: Tuple[B.Rule, ...]
    rows: int                                                        # on the rows that the search was given
    subscribers: int
    of: int
    of_subscribers: int
    way: str                                                         # ``settled``, ``up to three rules``, ``solver`` or ``not searched``
    ended: str                                                       # one of ``ENDINGS``
    said: str                                                        # what is proved about it
    search: Optional[B.Search] = None

    @property
    def there(self) -> bool:
        """Whether a router could go on with it."""
        return self.ended in GIVES

    @property
    def name(self) -> str:
        inner = self.key.partition("[")[2].rstrip("]")
        return f"Pass 1 without inner fold {inner}" if inner else B.NAMES[self.step]


class Outcome(NamedTuple):
    """What a configuration gives on the rows of a study: the rules of both passes, and the rows that Pass 2 had."""
    study: Study
    config: WorkbenchConfig
    router: Any
    way: str
    searches: Tuple[Chosen, ...]
    left: Optional[np.ndarray]                                       # None where a search of Pass 1 gave no set
    seconds: float
    generated: Mapping[str, N.Generated]
    held: Mapping[str, Tuple[str, ...]] = MappingProxyType({})       # what holds a set back that was found without the solver (``frontier.binding``)

    def search(self, key: str) -> Chosen:
        return next(s for s in self.searches if s.key == key)

    @property
    def failed(self) -> Tuple[Chosen, ...]:
        """The searches that gave no set."""
        return tuple(c for c in self.searches if not c.there and c.ended != SKIPPED)

    @property
    def whole(self) -> bool:
        """Whether every search gave its set. Only then does this configuration give a router on these rows."""
        return all(c.there for c in self.searches)

    @property
    def why(self) -> str:
        """Why there is no router, or an empty text."""
        return "" if self.whole else "this configuration gives no router on these rows. " + ". ".join(f"{c.name}: {c.ended}" for c in self.failed)

    @property
    def rules(self) -> Tuple[B.Rule, ...]:
        """The rules of both passes in the order in which they are tried."""
        both = [r for k in B.PASSES for r in self.search(k).rules]
        return tuple(r._replace(number=i) for i, r in enumerate(both, 1))

    @property
    def same_rows(self) -> bool:
        """Whether Pass 2 has the very rows that it had in the study."""
        return self.left is not None and bool(np.array_equal(self.left, self.study.left))

    def moved(self) -> Dict[str, int]:
        """Which rows came to Pass 2 and which went, against the study (``populations.moved``)."""
        return moved(self.study.left, self._left(), self.study.y)

    def _left(self) -> np.ndarray:
        if self.left is None:
            raise NotPossible(f"there are no rows for Pass 2: {self.why}")
        return self.left

    def routes(self) -> pd.DataFrame:
        """All fitting rows of the study in one line for each route, as this router would send them. Both passes were chosen on these rows, so the numbers are
        better than on new ones."""
        if not self.whole:
            raise NotPossible(f"there is nothing to send rows through: {self.why}")
        return routes(self.rules, self.study.X, self.study.y)

    def steps(self) -> pd.DataFrame:
        """What Pass 2 takes: the old rules on the old rows, the old rules on the rows it has now, and the new rules on those (module docstring). The last
        line is missing where Pass 2 has no new set."""
        old, two, left = [r for r in self.study.rules if r.step == "pass2"], self.search("pass2"), self._left()
        out = []
        for what, rules, at in (("old rules, old rows", old, self.study.left), ("old rules, new rows", old, left),
                                *([("new rules, new rows", two.rules, left)] if two.there else [])):
            m = B.matches(rules, self.study.X.loc[at]).any(axis=1) if len(rules) else np.zeros(int(at.sum()), bool)
            y = self.study.y[at]
            out.append(dict(what=what, of=int(at.sum()), of_subscribers=int(y.sum()), rows=int(m.sum()), subscribers=int(y[m].sum())))
        return pd.DataFrame(out)


def routes(rules: Sequence[B.Rule], X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """These rows sent through both passes, one after the other: every row counts once."""
    m = B.matches(rules, X)
    first = B.routed(rules, m)
    step = np.array([r.step for r in rules] + ["uncertain"])[first]
    return pd.DataFrame([dict(route=r, rows=int((step == r).sum()), subscribers=int(y[step == r].sum())) for r in (*B.PASSES, "uncertain")])


# =========================================================================== finding it out
def explore(study: Study,
            config: WorkbenchConfig,
            router: Any,
            *,
            way: str = UP_TO_THREE,
            shelf: Optional[W.Shelf] = None,
            memory: Optional[Dict[str, Any]] = None,
            at_once: Optional[int] = None,
            sets: Optional[Callable[[str], F.Sets]] = None,
            say: Callable[[str], None] = lambda text: None) -> Outcome:
    """What ``router`` (PR 47's configuration of the router) gives on the rows of a study. ``way``: ``up to three rules`` or ``solver``, for every search that
    is not settled. ``sets``: the sets of up to three rules of the study's own candidates, for a change that leaves these candidates as they are."""
    run = dict(shelf=shelf, memory=memory, at_once=at_once, say=say)
    held: Dict[str, Tuple[str, ...]] = {}
    found, made, left, seconds = first(study, router, way=way, sets=sets, held=held, **run)
    if left is None:
        found["pass2"] = Chosen("pass2", "pass2", (), 0, 0, 0, 0, SKIPPED, SKIPPED, ENDINGS[SKIPPED])
    elif "pass2" not in found:
        t, asked = second(study, router, left, way), F.requirement(router, "pass2")
        d = W.do([t], **run)[t.name]
        own = sets is not None and np.array_equal(left, study.left) and not _reads(study, router, "pass2")
        made["pass2"], found["pass2"] = d.result, _found("pass2", d.result, t, asked, held, sets if own else None)
        seconds += 0. if d.reused else d.seconds
    order = ("pass1", "pass2", *(f"inner_pass1[{j}]" for j in range(len(study.inner_rules))))
    if left is not None:
        left = left.copy()
        left.setflags(write=False)
    return Outcome(study, config, router, way, tuple(found[k] for k in order), left, seconds, MappingProxyType(made), MappingProxyType(held))


def _reads(study: Study, router: Any, step: str) -> bool:
    """Whether a setting differs that the candidates of this pass read."""
    return any(k in W.SINGLE[step] for k in changed_of(study.config, router))


def first(study: Study,
          router: Any,
          *,
          way: str = UP_TO_THREE,
          sets: Optional[Callable[[str], F.Sets]] = None,
          held: Optional[Dict[str, Tuple[str, ...]]] = None,
          **run: Any) -> Tuple[Dict[str, Chosen], Dict[str, N.Generated], Optional[np.ndarray], float]:
    """The sets of Pass 1 and of its inner folds under this configuration, and the rows that they leave for Pass 2. The set of Pass 2 is with them where the
    recorded one settles it. The rows are None where one of these searches gave no set: an inner fold without rules would hand all its rows to Pass 2, and
    that is no choice of this configuration (module docstring)."""
    steps, held = needs(study.config, router).set_index("part").state, {} if held is None else held
    if steps["rows"] == "again" and study.frames is None:
        raise NotPossible(
            f"{study.name}: this changes Pass 1, and with it the rows of Pass 2. To find them, the features of the inner folds are needed, and " +
            ("these rows come from PR 48's extraction, which does not hold them. Only a fit of that arbiter could say it. A change of Pass 2 alone can be "
             "tried"
             if study.system != CORRECTED else "this study was opened without them. Open it with remake=True"))
    old1, new1 = (F.requirement(c, "pass1") for c in (study.config, router))
    recorded, found, made, tasks, seconds = {s.key: s for s in study.searches}, {}, {}, [], 0.
    for key in ("pass1", *(f"inner_pass1[{j}]" for j in range(len(study.inner_rules)))):
        s, rules = recorded[key], _rules_of(study, key)
        X, y = _rows_of(study, key)
        if steps["candidates1"] == "kept" and s.rules == len(rules):
            known = F.settled(s, old1, new1, F.novelty(study, "pass1", X, rules))
            if known.answer == F.SAME or steps["set1"] == "kept":
                found[key] = _kept(s, rules, known)
                continue
            if known.answer == F.NOTHING:                            # recovery R2 stands for the recorded requirement and not for another one
                found[key] = _kept(s, rules, known)._replace(ended=IMPOSSIBLE, said=known.why)
                continue
        tasks.append((key, W.Task(f"{study.name}: {s.name}", "pass1", X, y, router, study.search, solve=way == SOLVER)))
    done = W.do([t for _, t in tasks], **run)
    for key, t in tasks:
        d = done[t.name]
        made[key], found[key] = d.result, _found(key, d.result, t, new1, held, sets if not _reads(study, router, "pass1") else None)
        seconds += 0. if d.reused else d.seconds
    if not all(c.there for c in found.values()):
        return found, made, None, seconds
    left = np.asarray(study.left)
    if any(k != "pass1" and found[k].way != SETTLED for k in found):
        left = np.ones(len(study.y), bool)
        for j in range(len(study.inner_rules)):
            at, rules = study.inner == j, found[f"inner_pass1[{j}]"].rules
            if rules:
                left[at] = ~B.matches(rules, study.frames[j].loc[at]).any(axis=1)
    old2, new2 = (F.requirement(c, "pass2") for c in (study.config, router))
    if np.array_equal(left, study.left) and not _reads(study, router, "pass2"):
        s, rules = recorded["pass2"], _rules_of(study, "pass2")
        known = F.settled(s, old2, new2, F.novelty(study, "pass2", study.X.loc[left], rules))
        if known.answer == F.SAME or old2 == new2:
            found["pass2"] = _kept(s, rules, known)
    return found, made, left, seconds


def second(study: Study, router: Any, left: np.ndarray, way: str = UP_TO_THREE) -> W.Task:
    """The search of Pass 2 on the rows that are left for it."""
    return W.Task(f"{study.name}: Pass 2", "pass2", study.X.loc[left], study.y[left], router, study.search, study.scales(left), way == SOLVER)


def changed_of(old: Any, new: Any) -> List[str]:
    return [f.name for f in dataclasses.fields(old) if getattr(old, f.name) != getattr(new, f.name)]


def _rules_of(study: Study, key: str) -> Tuple[B.Rule, ...]:
    return tuple(r for r in study.rules if r.step == key) if key in B.PASSES else study.inner_rules[int(key[len("inner_pass1["):-1])]


def _rows_of(study: Study, key: str) -> Tuple[pd.DataFrame, np.ndarray]:
    """The rows and labels that a search was given."""
    if key in B.PASSES:
        return study.of(key)
    j = int(key[len("inner_pass1["):-1])
    at = study.inner != j
    return (study.frames[j] if study.frames is not None else study.X).loc[at], study.y[at]


def _kept(s: B.Search, rules: Sequence[B.Rule], known: F.Settled) -> Chosen:
    return Chosen(s.key, s.step, tuple(rules), int(s.rows), int(s.subscribers), int(s.of), int(s.of_subscribers), SETTLED, ended(s), known.why, s)


def ended(s: B.Search) -> str:
    """How a search ended, from its record or from the report of the solver."""
    if s.found == "infeasible":
        return RECOVERED if s.empty and s.status == R2 else IMPOSSIBLE if s.empty else SILENT
    return GREEDY if s.found == "greedy_fallback" else PROVED if s.proven else STOPPED


def _found(key: str,
           g: N.Generated,
           t: W.Task,
           asked: F.Requirement,
           held: Dict[str, Tuple[str, ...]],
           sets: Optional[Callable[[str], F.Sets]] = None) -> Chosen:
    """The set that a new search has given: what the solver said, or the best one of up to three rules, and for that also what holds it back (``held``)."""
    c = g.candidates.set_index("rule") if len(g.candidates) else None
    if g.chosen is not None:
        names, s = g.chosen["rules"], _said(key, g)
        end, said = (ended(s), f"{B.NAMES[g.step]} {s.said}") if names else (
            IMPOSSIBLE, "the solver proved that no allowed set exists") if g.chosen.get("proven") else (SILENT, "the solver found no allowed set in time")
        rows, subs = _union(names, t)
        return Chosen(key, g.step, _made(names, c, g.step), rows, subs, len(t.X), int(t.y.sum()), SOLVER, end, said, s)
    z = F.Sets(g, t.X, t.y) if sets is None else sets(key)
    best, held[key] = z.best(asked), tuple(z.binding(asked))
    if best is None:
        end, said = (IMPOSSIBLE, "all sets of these candidates were counted, and none is allowed") if z.whole(asked) else (
            NOT_FOUND, "no set of up to three rules is allowed, and no larger one was looked for")
        return Chosen(key, g.step, (), 0, 0, len(t.X), int(t.y.sum()), UP_TO_THREE, end, said)
    return Chosen(key, g.step, _made(best["rules"], c, g.step), best["rows"], best["subscribers"], len(t.X), int(t.y.sum()), UP_TO_THREE, THREE,
                  "a larger set can take more rows")


def _made(names: Sequence[str], c: Optional[pd.DataFrame], step: str) -> Tuple[B.Rule, ...]:
    return tuple(B.Rule(i, step, N.parsed(r), float(c.loc[r, "precision"])) for i, r in enumerate(names, 1))


def _union(names: Sequence[str], t: W.Task) -> Tuple[int, int]:
    if not names:
        return 0, 0
    m = B.matches([B.Rule(i, t.step, N.parsed(r), 0.) for i, r in enumerate(names)], t.X).any(axis=1)
    return int(m.sum()), int(np.asarray(t.y)[m].sum())


def _said(key: str, g: N.Generated) -> B.Search:
    """The solver's report in the form in which the workbench reads every search."""
    r = g.chosen["report"]
    return B._search(
        key, g.step, r,
        dict(routed_rows=r.get("union_rows"), routed_positives=r.get("union_positives"), population_rows=g.rows, population_positives=g.subscribers), None, {})


# =========================================================================== a trial
class Trial:
    """One changed configuration on the rows of one study (module docstring). Get it from ``Desk.trial``."""

    def __init__(self, desk: Any, study: Study, config: WorkbenchConfig):
        self.desk, self.study, self.config = desk, study, config
        self.router = desk.router_of(config, study)
        self.changed = [(n, getattr(study.config, n), getattr(self.router, n)) for n in changed_of(study.config, self.router) if n not in UNREAD]
        self.needs = needs(study.config, self.router)
        self._outcome: Optional[Outcome] = None
        self._failed: Optional[Dict[str, str]] = None

    def __repr__(self) -> str:
        return f"<Trial on {self.study.name}: {listed([f'{n} = {short(v)}' for n, _, v in self.changed]) or 'nothing changed'}>"

    # ------------------------------------------------------------------------------------------------ before the solver runs
    def _tasks(self) -> List[Tuple[str, str]]:
        """The searches that this change calls for, and what is known about each before anything runs."""
        s, r = self.study, self.router
        state, out = self.needs.set_index("part").state, []
        old, new = F.requirement(s.config, "pass1"), F.requirement(r, "pass1")
        rows_stay, none = True, False
        for q in [q for q in s.searches if q.key != "pass2"]:
            rules = _rules_of(s, q.key)
            X, _ = _rows_of(s, q.key)
            known = F.settled(q, old, new, F.novelty(s, "pass1", X, rules)) if state["candidates1"] == "kept" else None
            stays = state["set1"] == "kept" or known is not None and known.answer == F.SAME
            none |= not stays and known is not None and known.answer == F.NOTHING
            rows_stay &= stays or q.key == "pass1"
            out.append((q.key, SETTLED if stays else known.answer if known is not None else "other candidates"))
        if none:                                                     # one of them has a proof that nothing is allowed, so no search can follow
            return [*out, ("pass2", SKIPPED)]
        q = next(q for q in s.searches if q.key == "pass2")
        old, new = F.requirement(s.config, "pass2"), F.requirement(r, "pass2")
        single = [n for n, _, _ in self.changed if n in W.SINGLE["pass2"]]
        known = F.settled(q, old, new, F.novelty(s, "pass2", s.X.loc[s.left], _rules_of(s, "pass2"))) if rows_stay and not single else None
        out.append(("pass2", SETTLED if known is not None and (known.answer == F.SAME or old == new) else known.answer if known is not None else
                    "other rows" if not rows_stay else "other candidates"))
        return out

    @property
    def open(self) -> List[str]:
        """The searches that nothing recorded settles."""
        return [k for k, v in self._tasks() if v not in ANSWERED]

    def _code(self) -> str:
        code = W.code_of()
        return hashlib.sha256(json.dumps(dict(rows=self.study.population, settings={n: repr(getattr(self.router, n)) for n in sorted({
            r for _, reads in PARTS.values() for r in reads})}, open=self.open, code=code), sort_keys=True).encode()).hexdigest()[:12]

    def review(self) -> Report:
        """What this change does before anything runs: the settings with their old and new values, every part of the router with what becomes of it, what the
        recorded searches settle already, what the solver would have to do, and the code that starts it."""
        s, todo = self.study, self._tasks()
        left = [k for k, v in todo if v not in ANSWERED]
        names = {q.key: q.name for q in s.searches}
        one, code = s.seconds, self._code() if left else None
        rows = [
            ("Rows", f"{len(s.y):,} fitting rows of the {s.system}, {int(s.left.sum()):,} of them for Pass 2 today"), ("Baseline", s.name),
            ("Candidates", f"{len(s.X.columns)} bins and predicates, tried in one fixed order"),
            *[(f"{B.NAMES[p]} asks", F.requirement(self.router, p).says) for p in B.PASSES if any((k == "pass2") == (p == "pass2") for k in left)],
            *([("Objective", "phase 1: the most rows. Phase 2: the least overlap among as many rows, then the best rules"),
               ("Solver", f"CBC {W.code_of()['solver'][:12]}, two phases of at most {LIMIT} s for each search, until a proof or the limit")] if left else []),
            ("Settled already", listed([names[k] for k, v in todo if v == SETTLED]) or "nothing"), ("To solve", listed([names[k] for k in left]) or "nothing")
        ]
        if left:
            most = f"at most {duration(2. * LIMIT * len(left))} for the solver, and some seconds for each list of candidates"
            rows.append(("Time", f"{most}. One fit of this router with all {len(todo)} searches took {duration(one)}" if one else most))
        notes = [
            "No model is fitted, and no outer label is read." + (" The solver starts only with the code below." if left else ""),
            "What comes out is a trial on fitting rows. A fit orders the bins by a forest, and can find other rules (experiments, stage=\"router\").",
            *(["This changes Pass 1. So Pass 2 can get other rows, and its numbers before and after are not about the same rows.",
               "If Pass 1 or one of its inner searches finds no allowed set, this configuration gives no router. Then Pass 2 has no rows and is not searched."]
              if self.needs.set_index("part").state["rows"] == "again" else []),
            *(["Settled: no allowed set is better than the recorded one, so it is used again. A new search could return another one that is as good."]
              if self.changed and any(v == SETTLED for _, v in todo) else []),
            "An interrupted run keeps every search that was finished, and the next run goes on from there. PR 47's recovery rules are registered for its own "
            "run, and are not used here."
        ]
        lines = [f"Trial on {s.name}", "", table([(n, short(a), short(b)) for n, a, b in self.changed], ["Setting", "Now", "Trial"]) if self.changed else
                 "  Nothing is changed.", "", table([(r["name"][0].upper() + r["name"][1:], r["state"], r["why"]) for _, r in
                                                                                    self.needs.iterrows()], ["Part", "Is", "Because it"]), "",
                 table([(names[k], v) for k, v in todo], ["Search", "What is known"]), "", table(rows), "", *bullets(notes), "",
                 f"Nothing was run. To look without the solver: look(). To solve: run(confirm={code!r})" if left else
                 "Nothing is left to solve: a search of Pass 1 has a proof that nothing is allowed. So this configuration gives no router." if F.NOTHING in
                 [v for _, v in todo] else "Nothing is left to solve: every search that this change touches is settled. look() shows the outcome."]
        return Report(
            "\n".join(lines),
            dict(study=s.name,
                 population=s.population,
                 changed=[dict(setting=n, now=a, trial=b) for n, a, b in self.changed],
                 parts=self.needs.to_dict("records"),
                 searches=[dict(search=names[k], state=v) for k, v in todo],
                 solve=left,
                 limit=LIMIT * 2 * len(left),
                 confirmation=code))

    # ------------------------------------------------------------------------------------------------ finding out
    def look(self) -> Outcome:
        """The outcome without the solver: what is settled, and else the best sets of up to three rules."""
        return self._try(lambda: self.desk.explore(self.study, self.config, UP_TO_THREE))

    def run(self, confirm: Optional[str] = None, say: Callable[[str], None] = print) -> Outcome:
        """The outcome with PR 47's solver for every search that is not settled. It needs the code from ``review``, which stands for these rows, these
        settings, these searches and this code."""
        code = self._code()
        if self.open and confirm != code:
            raise Unconfirmed(
                f"this would solve {len(self.open)} search{'es' * (len(self.open) > 1)}, up to {duration(2. * LIMIT * len(self.open))}. Nothing was run. " +
                ("review() shows the code that starts it" if not confirm else
                 f"{confirm!r} is not the code of this trial as it is now: its rows, its settings or the code behind it are others. review() again"))
        return self._try(lambda: self.desk.explore(self.study, self.config, SOLVER, say=say))

    def _try(self, work: Callable[[], Outcome]) -> Outcome:
        """While a run goes on the trial has no outcome, and if it fails it has none either: what it had before was the answer to another run."""
        self._outcome, self._failed = None, dict(error="unfinished", said="it did not come to an end")
        try:
            self._outcome = work()
        except BaseException as exc:
            self._failed = dict(error=type(exc).__name__, said=str(exc))
            raise
        self._failed = None
        return self._outcome

    @property
    def outcome(self) -> Outcome:
        if self._outcome is None:
            raise W.WorkFailed("this trial has no outcome: " + (f"its last run ended with {self._failed['error']}. Nothing earlier stands in for it" if self.
                                                                _failed else "nothing was run yet. look() or run()"))
        return self._outcome

    @property
    def failed(self) -> Optional[Dict[str, str]]:
        return None if self._failed is None else dict(self._failed)
