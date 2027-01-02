"""What was possible: how many rows a pass could take under its requirements, and what kept it from more. No solver runs here, and no model is fitted.

Four groups of rules, each inside the one before it. A statement holds for the group it was made on, and for the rows of its study:

================  ===================================================================================================================================
language          every rule with one to three conditions that the router's grammar allows. PR 48 wrote it down (``pass2_frontier.Language``). The 29 bins
                  give 21,950 rules, and the 37 predicates of the PR 48 arbiter 51,214
allowed           those that nothing refuses on these rows: neither the checks that the search asks of a rule of this length, nor the evaluator, nor the
                  gates. No order and no beam can offer the solver anything else
made              those that the search has made: with a shorter rule in the beam, and not cut by the beam themselves
universe          those of them that the solver can choose from (``generation``)
================  ===================================================================================================================================

**Why a set is not larger** has different answers, and each needs evidence of its own (``LIMITS``). What nobody has established is ``unknown``.

**Every set of up to three rules** (``Sets``). A hundred rules have 166,750 sets of one, two or three. Their rows and subscribers follow from three tables
of common rows, so all of them can be looked at in seconds, under any requirement for the set. The best one is exact among the sets of that size. A set of
more rules can take more rows. So this gives a lower bound for the solver and never a proof about it. Where the solver has proved an optimum with three rules
or fewer, both have to give the same number of rows, and the tests and the notebook hold them against each other.

**What a finished search says about another requirement** (``settled``). A proof does not end with the setting that it was made for:

* a set that is proved to take the most rows, and that meets a stricter requirement as well, takes the most rows under that one too. Fewer sets are allowed
  then, and this one is still there. It need not be the only one: another set can take as many rows with as little overlap. So the recorded set can be used
  again, and a new search may still come back with another one;
* the bound of a search holds under every stricter requirement;
* a set stays allowed under every looser one, and a larger one may exist.

That holds for the requirements of a whole set. Another requirement for a single rule gives another list of candidates, and then nothing is settled."""
from __future__ import annotations

from fractions import Fraction
from types import MappingProxyType
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .. import rulebook as B
from . import generation as N
from .populations import Study

#: Why a set of rules takes no more rows, in the words that every table has for it, and what has to be known for it.
LIMITS = MappingProxyType(
    dict(best="proved: these candidates allow no larger set",
         none="proved: these candidates allow no set",
         solver="out of time: a set, and a bound for a larger one",
         silent="out of time: no set was found",
         unknown="unknown: nobody has looked"))
#: The requirements that can hold a set back (``Sets.binding``).
BINDS = MappingProxyType(dict(pass1=MappingProxyType(dict(right="share of non-subscribers", leakage="leaked subscribers")), pass2=MappingProxyType(dict(
    right="share of subscribers")), both=MappingProxyType(dict(rows="fewest rows", novelty="rows of its own"))))


class Requirement(NamedTuple):
    """What a pass asks of a whole set of rules. ``right``: the least share of its rows that are of the class it stands for."""
    step: str
    right: Fraction
    rows: int
    rules: Tuple[int, int]
    novelty: Optional[float]
    leakage: Optional[float] = None                                  # Pass 1: the largest share of all subscribers that it may take

    @property
    def says(self) -> str:
        """The requirement in words."""
        one = self.step == "pass1"
        said = [
            f"{float(self.right):.4g} {'non-subscribers' if one else 'subscribers'} at least", f"{self.rows:,} rows at least",
            f"{self.rules[0]} to {self.rules[1]} rules"
        ]
        if self.leakage is not None:
            said.insert(1, f"at most {self.leakage:.4g} of all subscribers")
        if self.novelty is not None:
            said.append(f"{self.novelty:.4g} of the rows of a rule are its own")
        return ", ".join(said)


def requirement(config: Any, step: str) -> Requirement:
    from glass_pipeline.glass_router.ilp_rule_selector.utils import exact_fraction
    one, novel = step == "pass1", bool(config.enable_novelty_constraints)
    of = lambda name: getattr(config, f"{name}_{step}")
    floor = config.min_union_npv_pass1 if one else config.min_union_precision_pass2
    return Requirement(step, exact_fraction(floor or 0.), max(1, int(of("min_union_support") or 0)), (int(getattr(config, f"min_{step}_rules")), int(
        getattr(config, f"max_{step}_rules"))), float(of("min_novelty_ratio")) if novel else None, config.max_union_leakage_rate_pass1 if one else None)


# =========================================================================== every set of up to three rules
class Sets:
    """Every set of one, two or three rules of a universe, with its rows, its subscribers and how its rules overlap. ``subscribers`` is the number of all
    subscribers on these rows, which the leakage is a share of."""

    def __init__(self, g: N.Generated, X: pd.DataFrame, y: np.ndarray):
        u = g.universe.reset_index(drop=True)
        self.step, self.rules, self.all_rows, self.subscribers = g.step, list(u.rule), len(X), int(np.asarray(y).sum())
        self.quality, n = u.quality.to_numpy(float), len(u)
        found = [B.Rule(i, g.step, N.parsed(r), 0.) for i, r in enumerate(self.rules)]
        m = B.matches(found, X)
        # rows that the same rules match are one line with a weight
        packed = np.packbits(m, axis=1) if n else np.zeros((len(m), 1), np.uint8)
        _, first, group = np.unique(packed, axis=0, return_index=True, return_inverse=True)
        atoms, group = m[first].astype(np.float32), group.ravel()
        weight = [np.bincount(group, weights=w, minlength=len(first)).astype(np.float32) for w in (None, np.asarray(y, float))]
        one, two, three = [], [], []
        i3 = np.array([(a, b, c) for a in range(n) for b in range(a + 1, n) for c in range(b + 1, n)], np.int16).reshape(-1, 3) if n else np.empty(
            (0, 3), np.int16)
        i2 = np.array([(a, b) for a in range(n) for b in range(a + 1, n)], np.int16).reshape(-1, 2) if n else np.empty((0, 2), np.int16)
        for w in weight:
            s2 = (atoms * w[:, None]).T @ atoms
            s3 = np.empty((n, n, n), np.float32)
            for a in range(n):
                s3[a] = (atoms * (w * atoms[:, a])[:, None]).T @ atoms
            one.append(np.diag(s2).astype(np.int64)), two.append(s2.astype(np.int64)), three.append(s3)
        a, b = i2.T
        c, d, e = i3.T
        sizes, self.members = [], []
        for s1, s2, s3 in zip(one, two, three):
            sizes.append(np.concatenate([s1, s1[a] + s1[b] - s2[a, b], s1[c] + s1[d] + s1[e] - s2[c, d] - s2[c, e] - s2[d, e] + s3[c, d, e].astype(np.int64)]))
        self.taken, self.found = sizes
        self.index = np.concatenate([np.stack([np.arange(n), np.full(n, -1), np.full(n, -1)], 1),
                                     np.stack([a, b, np.full(len(a), -1)], 1), i3]).astype(np.int16)
        self.many = np.concatenate([np.ones(n, np.int8), np.full(len(i2), 2, np.int8), np.full(len(i3), 3, np.int8)])
        s1, s2, s3 = one[0], two[0], three[0]
        own2 = np.stack([s1[a] - s2[a, b], s1[b] - s2[a, b]], 1)
        t = s3[c, d, e].astype(np.int64)
        own3 = np.stack([s1[c] - s2[c, d] - s2[c, e] + t, s1[d] - s2[c, d] - s2[d, e] + t, s1[e] - s2[c, e] - s2[d, e] + t], 1)
        self.sizes = s1
        self.own = np.concatenate([np.stack([s1, s1, s1], 1), np.concatenate([own2, own2[:, :1]], 1), own3])
        ix = np.where(self.index < 0, 0, self.index)
        self.over = (np.where(self.index < 0, 0, s1[ix] if n else 0)).sum(1) - self.taken
        self.good = (np.where(self.index < 0, 0., self.quality[ix] if n else 0.)).sum(1)

    def allowed(self, r: Requirement) -> np.ndarray:
        """Which of the sets meet a requirement, counted with whole numbers as the solver does."""
        right = self.taken - self.found if self.step == "pass1" else self.found
        ok = (right * r.right.denominator >= r.right.numerator * self.taken) & (self.taken >= r.rows) & (self.many >= r.rules[0]) & (self.many <= r.rules[1])
        if r.leakage is not None:
            ok &= self.found <= int(np.floor(r.leakage * self.subscribers + 1e-9))
        if r.novelty is not None and len(self.sizes):
            floor = np.maximum(1, np.ceil(r.novelty * self.sizes - 1e-9)).astype(np.int64)
            ix = np.where(self.index < 0, self.index[:, :1], self.index)
            ok &= (self.own >= floor[ix]).all(1)
        return ok

    def whole(self, r: Requirement) -> bool:
        """Whether these are all sets that the requirement allows to look at. Then none is a proof for this list of candidates."""
        return r.rules[1] <= 3 or len(self.rules) <= 3

    def binding(self, r: Requirement) -> List[str]:
        """The requirements that hold the best set of up to three rules back: without each of them alone, another set of up to three rules takes more rows. An
        empty list: none of them does, and what is left is the list of candidates and the limit of three rules."""
        most = lambda q: int(self.taken[self.allowed(q)].max(initial=0))
        now, free = most(r), dict(right=r._replace(right=Fraction(0)),
                                  leakage=r._replace(leakage=None),
                                  rows=r._replace(rows=1),
                                  novelty=r._replace(novelty=None))
        return [BINDS[self.step].get(n, BINDS["both"].get(n)) for n, q in free.items() if q != r and most(q) > now]

    def best(self, r: Requirement) -> Optional[Dict[str, Any]]:
        """The allowed set of up to three rules that the solver would prefer: the most rows, then the least overlap, then the best rules."""
        at = np.flatnonzero(self.allowed(r))
        if not len(at):
            return None
        at = at[self.taken[at] == self.taken[at].max()]
        at = at[self.over[at] == self.over[at].min()]
        i = at[np.lexsort((np.arange(len(at)), -self.good[at]))[0]]
        return dict(rules=[self.rules[j] for j in self.index[i] if j >= 0], rows=int(self.taken[i]), subscribers=int(self.found[i]), overlap=int(self.over[i]),
                    equal=len(at))

    def front(self, r: Requirement) -> pd.DataFrame:
        """The trade that the requirements for a set decide, under all others of them. Pass 1: the most rows for every number of subscribers that go with them,
        without the limit on the leakage. Pass 2: the most rows for every share of subscribers among them, without the least share. Only sets are listed that
        no other one beats in both."""
        one = self.step == "pass1"
        at = np.flatnonzero(self.allowed(r._replace(leakage=None) if one else r._replace(right=Fraction(0))))
        cost = self.found[at] if one else -self.found[at] / np.maximum(self.taken[at], 1)
        out, most = [], -1
        for i in at[np.lexsort((-self.found[at] if not one else self.found[at], -self.taken[at], cost))]:
            if self.taken[i] > most:                                 # each line costs more than all before it, and takes more rows
                most = self.taken[i]
                out.append(
                    dict(rows=int(most),
                         subscribers=int(self.found[i]),
                         rules=int(self.many[i]),
                         set=" | ".join(self.rules[j] for j in self.index[i] if j >= 0)))
        return pd.DataFrame(out, columns=["rows", "subscribers", "rules", "set"])


# =========================================================================== the whole language
def language(study: Study, g: N.Generated, X: Optional[pd.DataFrame] = None, y: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Every rule of the language that nothing refuses on the rows of Pass 2 (``generation.allowed``), with what the search did with it:

    ``universe``, ``same rows as another``, ``cut by the beam``, or ``never made``, because no shorter rule of it was in the beam."""
    from selective_cascade.corrections import pass2_frontier as F
    X, y = study.of("pass2") if X is None else (X, y)
    lang = F.Language(list(X))
    p = F.Population(X.to_numpy(bool), np.asarray(y, bool), int(study.y.sum()), lang)
    at = np.flatnonzero(N.allowed(g, study.search, lang.depth, p.sup, p.tp))
    out = pd.DataFrame(dict(rule=[lang.name(i) for i in at], depth=lang.depth[at].astype(int), support=p.sup[at], subscribers=p.tp[at], precision=p.tp[
        at] / np.maximum(p.sup[at], 1)))
    out["state"] = states(out.rule, g)
    out.attrs.update(language=len(lang.rules), by_depth={int(d): int((lang.depth == d).sum()) for d in np.unique(lang.depth)}, allowed=len(at))
    return out


STATES = ("universe", "same rows as another", "refused at the gates", "too few rows for the evaluator", "cut by the beam", "never made", "too short")


def states(rules: Sequence[str], g: N.Generated) -> List[str]:
    c = g.candidates.set_index("rule") if len(g.candidates) else pd.DataFrame(columns=["universe", "eligible"])
    made = {}
    for d in g.depths:
        made.update(dict(zip(d["rules"].rule, d["rules"].kept)))
    say = lambda r: ("universe" if c.loc[r, "universe"] else "same rows as another" if c.loc[r, "eligible"] else "refused at the gates") if r in c.index else (
        "too short" if "&" not in r else "never made" if r not in made else "too few rows for the evaluator" if made[r] else "cut by the beam")
    return [say(r) for r in rules]


def best_single(allowed: pd.DataFrame, supports: Sequence[int]) -> pd.DataFrame:
    """The highest precision that a single rule reaches with at least so many rows: over the whole language, and over the rules that the solver could
    choose."""
    out = []
    for s in supports:
        line = dict(support=int(s))
        for name, at in (("language", allowed), ("universe", allowed[allowed.state == "universe"])):
            some = at[at.support >= s]
            line.update({f"{name}_rules": len(some), f"{name}_precision": float(some.precision.max()) if len(some) else np.nan})
        out.append(line)
    return pd.DataFrame(out)


# =========================================================================== what a finished search says about another requirement
SAME, BOUND, FLOOR, OPEN = "the recorded set is still a best one", "at most so many rows", "at least so many rows", "open"
NOTHING = "proved: still no allowed set"


class Settled(NamedTuple):
    """What a recorded search says about another requirement for its set, without a new search."""
    answer: str
    rows: Optional[float]
    why: str


def stricter(old: Requirement, new: Requirement) -> Optional[bool]:
    """Whether every set that ``new`` allows is allowed by ``old`` too. None where neither one is the stricter."""
    none = lambda v, other: other if v is None else v
    pairs = [(old.right, new.right), (old.rows, new.rows), (old.rules[0], new.rules[0]), (-old.rules[1], -new.rules[1]), (none(old.novelty, -1.), none(
        new.novelty, -1.)), (-none(old.leakage, 1.), -none(new.leakage, 1.))]
    up, down = all(b >= a for a, b in pairs), all(b <= a for a, b in pairs)
    return True if up else False if down else None


def meets(new: Requirement, s: B.Search, novel: float) -> bool:
    """Whether the set that a search has chosen meets another requirement. ``novel``: the smallest share of its rows that one of its rules has to itself."""
    rows, subs = int(s.rows), int(s.subscribers)
    right = rows - subs if new.step == "pass1" else subs
    return bool(right * new.right.denominator >= new.right.numerator * rows and rows >= new.rows and new.rules[0] <= s.rules <= new.rules[1] and (
        new.leakage is None or subs <= int(np.floor(new.leakage * s.of_subscribers + 1e-9))) and (new.novelty is None or novel >= new.novelty - 1e-9))


def settled(s: B.Search, old: Requirement, new: Requirement, novel: float = 0.) -> Settled:
    """What this search says about ``new`` (module docstring). It was made for ``old``, and its candidates have to be the same."""
    way, held = stricter(old, new), meets(new, s, novel)
    if old == new:
        return Settled(SAME, s.rows, "the requirement is the same") if s.phase1 == B.PROVEN else Settled(
            OPEN, s.rows, "the requirement is the same, and its search "
            "had no proof")
    if s.empty:
        return Settled(NOTHING, 0., "it is proved that no set meets the looser requirement") if way else Settled(OPEN, None,
                                                                                                              "a looser requirement can allow a set")
    if held and s.proven and way:
        return Settled(SAME, s.rows, "the set meets the stricter requirement, and none was better under the looser one")
    if way:
        return Settled(BOUND, s.bound,
                       ("the set breaks the new requirement" if not held else "the set meets it, and had no proof") + ". The old bound holds for every "
                       "stricter one") if s.bound == s.bound else Settled(OPEN, None, "no bound was recorded")
    if way is False:
        return Settled(FLOOR, s.rows, "the set stays allowed, and a larger one may exist")
    return Settled(OPEN, s.rows if held else None, "one part of the requirement is stricter and another one looser")


def novelty(study: Study, step: str, X: pd.DataFrame, rules: Sequence[B.Rule]) -> float:
    """The smallest share of its rows that one of these rules has to itself. 1 for a single rule."""
    m = B.matches(rules, X)
    if m.shape[1] < 2:
        return 1.
    alone = m & (m.sum(1, keepdims=True) == 1)
    return float((alone.sum(0) / np.maximum(m.sum(0), 1)).min())
