"""What a more careful Pass 1 leaves for Pass 2, and what Pass 2 can do with it, for the router of the corrected cascade.

A subscriber that Pass 1 takes away is lost for Pass 2. So one may ask more of Pass 1: fewer subscribers lost, or a larger share of non-subscribers. Then
other rows are left for Pass 2: some subscribers, and many others. Whether that helps is a question of three numbers: how many subscribers are added, how many
others are added with them, and whether a rule can tell them apart.

**Added is not the difference of two totals.** Another requirement gives Pass 1 other rules. They leave rows that the old ones took, and they can take rows
that the old ones left. So every fold is counted row by row (``populations.moved``): rows that stay, rows that are *added* and rows that are *removed*, each
with its subscribers. *Net* is added less removed, has a sign, and stands beside them. The share of subscribers among the added rows is counted on the added
rows alone. It lies between 0 and 1, and where nothing was added there is none.

**Handed over is not found.** Subscribers among the added rows are within reach of Pass 2. How many of them its rules take is a column of its own. *Pass 2
finds, net* is about all its rows: its rules are chosen anew, so it can find others and lose some that it had.

    interplay.known(desk, desk.studies())          # what the finished searches say already. Nothing runs
    interplay.review(desk, desk.studies())         # what the rest takes, and the code that starts it
    interplay.table(desk, desk.studies(), confirm="...")      # every setting by itself. No solver, no fit

**One setting at a time.** ``SETTINGS`` are the values that PR 49's brief names as examples. They are no proposals. No two of them are combined, no value is
ranked, and none is adopted. A search over settings belongs to Commit 6.

**How a number comes about** stands beside it. *Settled*: no allowed set is better than the recorded one, so it is used again (``frontier.settled``). *Up to
three rules*: the set with the most rows among all sets of up to three rules. A larger one may take more rows, with more subscribers or with fewer. So what
Pass 2 finds here is what these sets find, and no bound for the solver. It is counted against the best such set under the reference settings, and not against
the set of the solver. The rows of Pass 2 belong to the sets of Pass 1 found here in the same way.

**Without a set there is no router** (``trials.ENDINGS``). If Pass 1 or one of its inner searches finds no allowed set, Pass 2 has no rows. If Pass 2 finds
none, it has no result. Then the numbers behind it are missing in that fold, and no 0 stands in for them. That is so even where only sets of up to three
rules were looked at and the solver might still find a larger one: nobody knows then.

**Over the folds** (``summed``). Each fitting row is in four of the five folds. So nothing is added up as if the folds had different customers. A count is the
mean of the folds, and it is given only if every fold has one. Otherwise the table of the single folds (``lines``) has what there is. The share among the
added rows is the mean number of added subscribers over the mean number of added rows: a fold counts by the rows that it adds. The smallest and the largest
share of a single fold stand beside it.

**What this cannot say.** Everything is counted on fitting rows, on which the rules are chosen as well. On other rows a router does less well. The candidates
are those of a fixed order of the bins and not of a fitted forest. And no threshold on finished rules makes a router that was optimized for it: the sets here
are chosen anew under every setting. Only a fit gives the router itself."""
from __future__ import annotations

import hashlib
import json
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .. import rulebook as B
from ..presentation import style
from ..presentation.evidence import STANDINGS
from ..presentation.exhibit import Exhibit, Scope, Table
from ..views import Report, bullets, duration, listed, short, table as lines_of
from . import frontier as F
from . import generation as N
from . import trials as Tr
from . import work as W
from .populations import CORRECTED, Study, moved

SETTINGS = MappingProxyType(
    dict(max_union_leakage_rate_pass1=(.05, .075, .10, .125, .15),
         min_union_npv_pass1=(.95, .9525, .955, .957),
         min_union_precision_pass2=(.25, .275, .30, .325, .33)))
NAMES = MappingProxyType(dict(max_union_leakage_rate_pass1="Pass 1 loses at most so many subscribers", min_union_npv_pass1="So many non-subscribers in Pass 1",
                              min_union_precision_pass2="So many subscribers in Pass 2"))
#: The end of the road: what Pass 2 could do if no Pass 1 took anything away. No configuration gives that, because Pass 1 has to have a rule.
WITHOUT = "without Pass 1"
#: What one list of candidates takes on PR 47's rows, in seconds on one core, with some room.
LIST_SECONDS = 15.


def _routers(desk: Any, s: Study, settings: Mapping[str, Sequence[float]]) -> List[Tuple[str, float, Any]]:
    """The settings one after the other: the name, the value, and PR 47's configuration of the router with it."""
    base = desk.baseline(s)
    return [(n, v, desk.router_of(base.override(stage2={n: v}), s) if base.values("stage2")[n] != v else s.config) for n, values in settings.items()
            for v in values]


# =========================================================================== without any search
def known(desk: Any, studies: Sequence[Study], settings: Mapping[str, Sequence[float]] = SETTINGS) -> pd.DataFrame:
    """What the recorded searches say about every setting: whether no allowed set is better than theirs, so that they are used again and Pass 2 keeps its
    rows. Nothing runs. It says nothing about a new fit, which could choose an equally good set (``settled``)."""
    out = []
    for s in studies:
        recorded = {q.key: q for q in s.searches}
        for name, value, router in _routers(desk, s, settings):
            said = {}
            for q in s.searches:
                old, new = (F.requirement(c, q.step) for c in (s.config, router))
                X, _ = Tr._rows_of(s, q.key)
                rules = Tr._rules_of(s, q.key)
                said[q.key] = F.SAME if old == new else F.settled(q, old, new, F.novelty(s, q.step, X, rules)).answer
            inner = [v for k, v in said.items() if k.startswith("inner")]
            one, two = recorded["pass1"], recorded["pass2"]
            rows_stay = all(v == F.SAME for v in inner)
            out.append(
                dict(fold=s.fold,
                     setting=name,
                     value=value,
                     reference=router is s.config,
                     pass1=said["pass1"],
                     leaks=float(one.subscribers / s.y.sum()),
                     right=float((one.rows - one.subscribers) / one.rows) if one.rows else np.nan,
                     inner_stay=sum(v == F.SAME for v in inner),
                     inner=len(inner),
                     rows_stay=rows_stay,
                     pass2=said["pass2"] if rows_stay else F.OPEN,
                     taken=int(two.rows)))
    return pd.DataFrame(out)


def settled(desk: Any, studies: Sequence[Study], settings: Mapping[str, Sequence[float]] = SETTINGS) -> Exhibit:
    """``known`` as a table with one line for each setting: in how many folds the recorded proofs already answer the question."""
    f = known(desk, studies, settings)
    out = []
    for (name, value), g in f.groupby(["setting", "value"], sort=False):
        whole = g.rows_stay & (g.pass2 == F.SAME) & (g.pass1 == F.SAME)
        out.append(
            dict(setting=NAMES[name],
                 value=value,
                 asked=percent(value),
                 reference="*" if g.reference.all() else "",
                 folds=len(g),
                 pass1=int((g.pass1 == F.SAME).sum()),
                 inner=int(g.inner_stay.sum()),
                 of=int(g.inner.sum()),
                 rows=int(g.rows_stay.sum()),
                 pass2=int((g.pass2 == F.SAME).sum()),
                 whole=int(whole.sum()),
                 left=listed([int(k) for k in g.fold[~whole]]) or "none"))
    t = Table(pd.DataFrame(out), [("setting", "Asked"), ("asked", "Value"), ("reference", ""), ("folds", "Folds", "count"),
                                  ("pass1", "Pass 1 used again", "count"), ("inner", "Inner Pass 1 used again", "count"), ("of", "Of", "count"),
                                  ("rows", "Pass 2 keeps its rows", "count"), ("pass2", "Pass 2 used again", "count"), ("whole", "All used again", "count"),
                                  ("left", "Open in fold")])
    s = studies[0]
    leaks, timed = f.groupby("fold").leaks.first(), sum(not q.proven for x in studies for q in x.searches if q.key == "pass2")
    return Exhibit(
        "interplay.settled",
        "What the finished searches already say about other requirements",
        _scope(studies, "read from the recorded searches. Nothing ran"),
        dict(settings=t, folds=Table(f)),
        shown=("settings", ),
        notes=[
            "Used again: the solver has proved that no allowed set was better, and the recorded one meets this requirement as well. Then none is better here "
            "either, and nothing has to run. A star marks the reference.",
            "That is no promise about a new fit. Other sets can be equally good, and nobody has counted them. The solver may return one of those, and an "
            "inner one can take other rows of the fold that it had not seen. "
            + (f"The search of Pass 2 has no proof in {timed} of the {len(studies)} folds, so even the same question can end with other rules there."
               if timed else ""),
            f"The final Pass 1 of the {s.baseline} loses {leaks.min():.1%} to {leaks.max():.1%} of the subscribers. Where its search is proved, no allowed "
            "set is better under any limit above its own loss. The inner ones stand on other rows and are counted by themselves.",
            "Open: the set would break the requirement, or a looser one may allow a larger set. Then only another search can say what comes out."
        ])


def percent(value: float) -> str:
    """A requirement as it was asked: 95.25% and not 95.2%."""
    return "-" if value != value else f"{100 * value:.4g}%"


# =========================================================================== with the candidates, and without the solver
def _todo(desk: Any, studies: Sequence[Study], settings: Mapping[str, Sequence[float]]) -> Tuple[int, int]:
    """How many lists of candidates are missing for the reference settings, and how many more the settings can need at most."""
    have = {(s.population, k) for s in studies for k in _keys(s) if desk.made(s, k)}
    lists = sum(len(_keys(s)) for s in studies) - len(have)
    f = known(desk, studies, settings)
    return lists, int((~f.rows_stay).sum()) + len(studies)


def _keys(s: Study) -> List[str]:
    return [*B.PASSES, *(f"inner_pass1[{j}]" for j in range(len(s.inner_rules)))]


def _code(studies: Sequence[Study], settings: Mapping[str, Sequence[float]]) -> str:
    said = dict(rows=[s.population for s in studies], settings={k: list(v) for k, v in settings.items()}, code=W.code_of())
    return hashlib.sha256(json.dumps(said, sort_keys=True).encode()).hexdigest()[:12]


def review(desk: Any, studies: Sequence[Study], settings: Mapping[str, Sequence[float]] = SETTINGS) -> Report:
    """What ``table`` would do now, and the code that starts it. Nothing runs."""
    lists, more = _todo(desk, studies, settings)
    code, whole = _code(studies, settings), len(studies[0].y)
    rows = [("Rows", f"{studies[0].baseline}, fold {listed([s.fold for s in studies])}, each with its own fitting rows, about {whole:,}"),
            ("Settings", "; ".join(f"{k} at {listed([short(v) for v in vs])}" for k, vs in settings.items())),
            ("Candidates", f"{lists} lists for the reference settings that nobody has made here yet, and "
             f"at most {more} more on other rows of Pass 2"),
            ("Time", f"up to {duration(LIST_SECONDS * (lists + more))} on one core for rows like PR 47's, and less with several"), ("Solver", "does not run"),
            ("Fits", "none")]
    lines = [
        "Other requirements for Pass 1 and Pass 2, one at a time", "",
        lines_of(rows), "", *bullets([
            "Every value is tried by itself, beside the reference. Nothing is combined, ranked or adopted.",
            "Everything is counted on fitting rows. No outer label is read."
        ]), "", f"Nothing was run. To start: table(desk, studies, confirm={code!r})"
    ]
    return Report("\n".join(lines),
                  dict(settings={
                      k: list(v)
                      for k, v in settings.items()
                  }, folds=[s.fold for s in studies], lists=lists, more=more, confirmation=code))


def table(desk: Any, studies: Sequence[Study], settings: Mapping[str, Sequence[float]] = SETTINGS, *, confirm: Optional[str] = None) -> pd.DataFrame:
    """Every setting by itself in every fold: what Pass 1 loses, what Pass 2 gets, what it takes, and what holds both back (module docstring)."""
    code = _code(studies, settings)
    if confirm != code:
        raise Tr.Unconfirmed("this makes up to " + str(sum(_todo(desk, studies, settings))) + " lists of candidates. Nothing was run. " +
                             ("review() shows the code that starts it"
                              if not confirm else f"{confirm!r} is not the code for these rows, settings and this code. review() again"))
    desk.prepare(studies, inner=True)
    plans, tasks = [], []
    for s in studies:                                                # all rows that Pass 2 can get, so that their candidates are made together
        for name, value, router in _routers(desk, s, settings):
            found, _, left, _ = Tr.first(s, router, sets=lambda key, s=s: desk.sets(s, key), memory=desk.memory, at_once=desk.at_once)
            plans.append((s, name, value, router))
            if left is not None and "pass2" not in found:
                tasks.append(Tr.second(s, router, left)._replace(name=f"{s.name}: Pass 2 with {name} = {value}"))
        tasks.append(_alone(s))
    W.do(tasks, memory=desk.memory, at_once=desk.at_once)
    out = []
    for s in studies:
        best = desk.sets(s, "pass2").best(F.requirement(s.config, "pass2"))
        for p, name, value, router in plans:
            if p is s:
                o = Tr.explore(s, desk.baseline(s), router, sets=lambda key, s=s: desk.sets(s, key), memory=desk.memory, at_once=desk.at_once)
                out.append(_line(desk, o, name, value, best))
        out.append(_end(desk, s, best))
    return pd.DataFrame(out)


def _alone(s: Study) -> W.Task:
    """Pass 2 on all fitting rows, as if no Pass 1 had taken any away."""
    return W.Task(f"{s.name}: Pass 2 {WITHOUT}", "pass2", s.X, s.y, s.config, s.search, (1., 1.))


#: What a line has where a fold has no rows for Pass 2, or no set for it: nothing, and not 0.
ROWS = ("stay", "stay_subscribers", "added", "added_subscribers", "removed", "removed_subscribers", "net_rows", "net_subscribers", "net_others", "lost",
        "left", "left_subscribers")
FOUND = ("rows", "found", "more", "added_found", "covered", "uncertain", "uncertain_subscribers")


def _rows(s: Study, left: Optional[np.ndarray]) -> Dict[str, Any]:
    """Which rows Pass 2 has now, against those of the study."""
    if left is None:
        return dict.fromkeys(ROWS, np.nan)
    return dict(moved(s.left, left, s.y), lost=int(s.y[~left].sum()), left=int(left.sum()), left_subscribers=int(s.y[left].sum()))


def _line(desk: Any, o: Tr.Outcome, name: str, value: float, best: Optional[Mapping[str, int]]) -> Dict[str, Any]:
    s, one, two = o.study, o.search("pass1"), o.search("pass2")
    inner = [c for c in o.searches if c.step == "pass1" and c.key != "pass1"]
    out = dict(fold=s.fold,
               setting=name,
               value=value,
               reference=o.router == s.config,
               subscribers=int(s.y.sum()),
               all_rows=len(s.y),
               router=o.whole,
               final_lost=one.subscribers if one.there else np.nan,
               **_rows(s, o.left),
               way1=_way(o),
               ended1=one.ended,
               inner=len(inner),
               inner_failed=sum(not c.there for c in inner),
               ended_inner=_many([c.ended for c in inner]),
               way2=two.way,
               ended2=two.ended,
               **dict.fromkeys(FOUND, np.nan))
    if o.whole:
        went = o.routes().set_index("route")
        # the yardstick: the recorded set where this one is recorded too, and else the best set of up to three rules under the reference
        recorded = next(q for q in s.searches if q.key == "pass2").subscribers
        basis = recorded if two.way == Tr.SETTLED else best["subscribers"] if best else np.nan
        new = o.left & ~s.left & B.matches(two.rules, s.X).any(axis=1)
        out.update(rows=two.rows,
                   found=two.subscribers,
                   more=two.subscribers - basis,
                   added_found=int(s.y[new].sum()),
                   covered=int(went.rows["pass1"] + went.rows["pass2"]),
                   uncertain=int(went.rows["uncertain"]),
                   uncertain_subscribers=int(went.subscribers["uncertain"]))
    asked = F.requirement(o.router, "pass1"), F.requirement(o.router, "pass2")
    hold = lambda c, a: o.held[c.key] if c.key in o.held else tuple(desk.sets(s, c.key).binding(a))
    first = [c for c in (one, *inner) if not c.there] or [one]       # where Pass 1 failed, what kept the failed searches from a set
    return dict(out, held1=listed(list(dict.fromkeys(b for c in first for b in hold(c, asked[0])))),
                held2="" if two.ended == Tr.SKIPPED else listed(hold(two, asked[1])))


def _many(ended: Sequence[str]) -> str:
    """How some searches ended, with how many of them ended so."""
    return ", ".join(f"{ended.count(e)} {e}" for e in Tr.ENDINGS if e in ended)


def _way(o: Tr.Outcome) -> str:
    ways = {c.way for c in o.searches if c.step == "pass1"}
    return Tr.SETTLED if ways == {Tr.SETTLED} else Tr.UP_TO_THREE


def _end(desk: Any, s: Study, best: Optional[Mapping[str, int]]) -> Dict[str, Any]:
    """The diagnostic without Pass 1. Its rows were handed over on purpose, and it is no router."""
    t, whole, everyone = _alone(s), int(s.y.sum()), np.ones(len(s.y), bool)
    z, asked = F.Sets(W.do([t], memory=desk.memory, at_once=desk.at_once)[t.name].result, s.X, s.y), F.requirement(s.config, "pass2")
    b = z.best(asked)
    out = dict(fold=s.fold,
               setting=WITHOUT,
               value=np.nan,
               reference=False,
               subscribers=whole,
               all_rows=len(s.y),
               router=False,
               final_lost=np.nan,
               **_rows(s, everyone),
               way1="",
               ended1=Tr.LEFT_OUT,
               inner=len(s.inner_rules),
               inner_failed=0,
               ended_inner=Tr.LEFT_OUT,
               way2=Tr.UP_TO_THREE,
               ended2=Tr.THREE if b else Tr.IMPOSSIBLE if z.whole(asked) else Tr.NOT_FOUND,
               **dict.fromkeys(FOUND, np.nan),
               held1="",
               held2=listed(z.binding(asked)))
    if b:
        new = ~s.left & B.matches([B.Rule(i, "pass2", N.parsed(r), 0.) for i, r in enumerate(b["rules"])], s.X).any(axis=1)
        out.update(rows=b["rows"],
                   found=b["subscribers"],
                   more=b["subscribers"] - best["subscribers"] if best else np.nan,
                   added_found=int(s.y[new].sum()),
                   covered=b["rows"],
                   uncertain=len(s.y) - b["rows"],
                   uncertain_subscribers=whole - b["subscribers"])
    return out


# =========================================================================== how it is shown
def _scope(studies: Sequence[Study], way: str) -> Scope:
    s = studies[0]
    return Scope(f"{s.baseline} ({CORRECTED})",
                 f"fitting rows of {'all 5 folds' if len(studies) == 5 else 'fold ' + listed([x.fold for x in studies])}, each fold by itself", way,
                 STANDINGS.get(s.standing, s.standing))


def summed(f: pd.DataFrame) -> pd.DataFrame:
    """One line for each setting: means over the folds, where every fold has a number, and the ranges of the folds (module docstring)."""
    out = []
    for (name, value), g in f.groupby(["setting", "value"], sort=False, dropna=False):
        each = g.added_subscribers / g.added.where(g.added > 0)
        whole = lambda v, how: float(getattr(v, how)()) if len(v) and v.notna().all() else np.nan
        mean = lambda v: whole(v, "mean")
        added = mean(g.added)
        out.append(
            dict(setting=NAMES.get(name, "Pass 2 " + WITHOUT),
                 value=value,
                 asked=percent(value),
                 reference="*" if g.reference.all() else "",
                 folds=len(g),
                 failed1=int((g.ended2 == Tr.SKIPPED).sum()),
                 failed2=int((~g.ended2.isin([*Tr.GIVES, Tr.SKIPPED])).sum()),
                 lost=mean(g.lost / g.subscribers),
                 added=added,
                 added_subscribers=mean(g.added_subscribers),
                 added_share=float(g.added_subscribers.sum() / g.added.sum()) if added > 0 else np.nan,        # the quotient of both means
                 added_least=float(each.min()) if added > 0 else np.nan,
                 added_most=float(each.max()) if added > 0 else np.nan,
                 removed=mean(g.removed),
                 removed_subscribers=mean(g.removed_subscribers),
                 net_subscribers=mean(g.net_subscribers),
                 net_others=mean(g.net_others),
                 left=mean(g.left),
                 rate=mean(g.left_subscribers / g.left),
                 added_found=mean(g.added_found),
                 more=mean(g.more),
                 least=whole(g.more, "min"),
                 most=whole(g.more, "max"),
                 found=mean(g.found / g.subscribers),
                 right=mean(g.found / g.rows.where(g.rows > 0)),
                 covered=mean(g.covered / g.all_rows),
                 uncertain=mean(g.uncertain_subscribers / g.subscribers)))
    return pd.DataFrame(out)


#: The two tables over the folds: which rows Pass 2 has, and what it makes of them. ``mean``: the mean of a count, with one digit.
ASKED = (("setting", "Asked"), ("asked", "Value"))
HEAD = (*ASKED, ("failed1", "Folds where Pass 1 has no set", "count"), ("lost", "Lost for Pass 2", "part"), ("added", "Rows added", "mean"),
        ("added_subscribers", "Subscribers added", "mean"), ("added_share", "Share among the added", "part"), ("added_range", "By fold"),
        ("removed", "Rows removed", "mean"), ("removed_subscribers", "Subscribers removed", "mean"),
        ("net_subscribers", "Subscribers, net", "mean"), ("net_others", "Others, net", "mean"), ("rate", "Share in Pass 2", "part"))
HEAD2 = (*ASKED, ("without", "Folds without a result", "count"), ("added_subscribers", "Subscribers added", "mean"),
         ("added_found", "Of these, Pass 2 finds", "mean"), ("more", "Pass 2 finds, net", "mean"), ("more_range", "By fold"),
         ("found", "Pass 2 finds of all", "part"), ("right", "Share among its rows", "part"), ("covered", "Rows with a route", "part"),
         ("uncertain", "Subscribers without one", "part"))


def sound(desk: Any, studies: Sequence[Study]) -> Tuple[int, int]:
    """In how many of the recorded searches that are proved with up to three rules the best set found here takes as many rows, and how many of them there
    are."""
    from .exhibits import compared
    f, ended = compared(desk, studies, inner=True), {(s.fold, q.name): q.phase1 for s in studies for q in s.searches}
    proved = f[(f.rules <= 3) & np.array([ended[k, n] == B.PROVEN for k, n in zip(f.fold, f.search)])]
    return int((proved.best == proved.rows).sum()), len(proved)


def exhibit(studies: Sequence[Study], f: pd.DataFrame, held: Optional[Tuple[int, int]] = None) -> Exhibit:
    """``table`` as an exhibit: which rows are added and removed when Pass 1 is more careful, and what Pass 2 makes of them."""
    k = summed(f)
    between = lambda low, high, form: ["-" if a != a else form(a) if form(a) == form(b) else f"{form(a)} to {form(b)}" for a, b in zip(k[low], k[high])]
    show = k.assign(without=k.failed1 + k.failed2,
                    asked=[f"{v} *" if r else v for v, r in zip(k.asked, k.reference)],
                    added_range=between("added_least", "added_most", "{:.1%}".format),
                    more_range=between("least", "most", "{:,.0f}".format))
    each = f.assign(setting=[NAMES.get(n, "Pass 2 " + WITHOUT) for n in f.setting],
                    asked=[percent(v) for v in f.value],
                    rate=f.left_subscribers / f.left,
                    added_share=f.added_subscribers / f.added.where(f.added > 0),
                    right=f.found / f.rows.where(f.rows > 0),
                    reference=["*" if v else "" for v in f.reference])
    lines = Table(each, [("fold", "Fold", "count"), ("setting", "Asked"), ("asked", "Value"), ("reference", ""), ("ended1", "Pass 1 ended"),
                         ("ended_inner", "Its inner searches"), ("final_lost", "Lost by the final Pass 1", "number"), ("lost", "Lost for Pass 2", "number"),
                         ("stay", "Rows that stay", "number"), ("added", "Added", "number"), ("added_subscribers", "Subscribers added", "number"),
                         ("added_share", "Share among the added", "part"), ("removed", "Removed", "number"),
                         ("removed_subscribers", "Subscribers removed", "number"), ("net_subscribers", "Subscribers, net", "number"),
                         ("net_others", "Others, net", "number"), ("left", "Rows of Pass 2", "number"), ("rate", "Share", "part"),
                         ("ended2", "Pass 2 ended"), ("rows", "Pass 2 takes", "number"), ("found", "Finds", "number"),
                         ("added_found", "Of the added", "number"), ("more", "Finds, net", "number"), ("right", "Share ", "part"),
                         ("uncertain", "Uncertain rows", "number"), ("way1", "Pass 1 by"), ("way2", "Pass 2 by"), ("held1", "Holds Pass 1 back"),
                         ("held2", "Holds Pass 2 back")], "Fold by fold")

    def draw(frames):
        d = frames["lines"]
        names = {v: n for n, v in NAMES.items()}
        fig, axes = style.canvas(3.6, 1, 3)
        one = ("max_union_leakage_rate_pass1", "min_union_npv_pass1")
        for ax, (key, title) in zip(axes, ((one[0], "Pass 1 may lose at most"), (one[1], "Non-subscribers asked in Pass 1"),
                                           ("min_union_precision_pass2", "Subscribers asked in Pass 2"))):
            q = d[d.setting.map(names) == key]
            values = sorted(q.value.unique(), reverse=key.startswith("max"))
            for i, v in enumerate(values):
                g = q[q.value == v]
                if g.reference.eq("*").all():
                    ax.axvspan(i - .5, i + .5, color=style.SHADE, zorder=0)
                if key in one and g.added.notna().all():
                    ax.bar(i, g.added_subscribers.mean(), .6, color=style.ROUTES["pass2"])
                    ax.bar(i, -g.removed_subscribers.mean(), .6, color=style.NEGATIVE)
                    ax.plot(np.full(len(g), i - .12), g.net_subscribers, "o", ms=3.5, color=style.MUTED)
                if g.more.notna().all():
                    ax.bar(i, g.more.mean(), .3, color=style.POSITIVE)
                    ax.plot(np.full(len(g), i + .12), g.more, "D", ms=3.5, color=style.INK)
                else:                                                # no mean over some of the folds, and no 0 for the others
                    n = int(g.more.isna().sum())
                    ax.text(i, 0, f"no result\nin {n} of {len(g)}\nfold{'s' * (len(g) > 1)}", ha="center", va="center", fontsize=6.2, color=style.INK,
                            bbox=dict(facecolor="white", edgecolor=style.MUTED, lw=.6, pad=1.2))
            ax.axhline(0, color=style.INK, lw=.8, zorder=1)
            ax.set_xticks(range(len(values)), [percent(v) for v in values]), ax.set_xlim(-.6, len(values) - .4)
            style.axis(ax, "", "Subscribers, against the reference" if ax is axes[0] else "", title)
        least, of = .05 * d.subscribers.mean(), d.setting.map(names)  # at least 5% of the subscribers up and down, so that a small effect looks small
        for ax, q in zip(axes, [d[of.isin(one)]] * 2 + [d[of == "min_union_precision_pass2"]]):
            low = np.nanmin([-least, *q.more, *q.net_subscribers, *-q.removed_subscribers])
            high = np.nanmax([least, *q.more, *q.net_subscribers, *q.added_subscribers])
            ax.set_ylim(low - .06 * (high - low), high + .06 * (high - low))
        box = lambda color, text: style.swatch(color, text, dashes=None)
        style.legend_below(fig, [box(style.ROUTES["pass2"], "added to Pass 2 (mean of the folds)"), box(style.NEGATIVE, "removed from Pass 2 (mean)"),
                                 box(style.POSITIVE, "found by Pass 2, net (mean)"), style.swatch(style.MUTED, "added less removed, one fold", "o", None),
                                 style.swatch(style.INK, "found, net, one fold", "D", None), box(style.SHADE, "reference")], cols=3)
        return fig

    failed = f[f.ended2 == Tr.SKIPPED]
    return Exhibit(
        "interplay",
        "A more careful Pass 1: what does Pass 2 make of it?",
        _scope(studies, "made here: the best of all sets of up to three rules where no recorded proof "
               "settles it. No fit and no solver"),
        dict(summary=Table(show, HEAD, "Which rows Pass 2 has"), pass2=Table(show, HEAD2, "What Pass 2 makes of them"), lines=lines),
        draw=draw,
        shown=("summary", "pass2"),
        notes=[
            "One requirement is changed at a time, and a star marks the reference. Lost, added and removed count what the inner "
            "Pass 1 do, because they decide which rows Pass 2 has.",
            "Added: rows that Pass 2 has now and did not have under the reference. Removed: the other way round. Both are counted row by row. Net is added "
            "less removed. The share among the added rows is counted on these rows alone, and a dash says that none was added.",
            "Subscribers added are within reach of Pass 2. How many of them its rules take is the column beside them. Pass 2 finds, net, is about all its "
            "rows, because its rules are chosen anew.",
            "Counts are means over the folds, which share most of their rows, so nothing is added up over them. A mean needs a number in every fold. The "
            "share among the added rows is the mean of the subscribers over the mean of the rows. Everything is measured on rows that the rules were chosen "
            "on.",
            "Without an allowed set for Pass 1 or for one of its inner folds there is no router, and Pass 2 has no rows. Without one for Pass 2 there is no "
            "result. Only sets of up to three rules were looked at, so a larger one may exist." + (
                f" Here that is so for Pass 1 in {len(failed)} of the {len(f)} lines." if len(failed) else ""),
            "A set with the most rows does not always find the most subscribers. So these numbers are no bound for what the solver would give.",
            "Both changes of Pass 1 are drawn on one scale. The change of Pass 2 has a scale of its own, because it moves far more rows.",
            f"Pass 2 {WITHOUT} is a diagnostic and no setting: all rows are handed over on purpose, and Pass 1 has to have a rule.", *([
                f"A test of this counting: in {held[0]} of the {held[1]} recorded searches that are proved with up to three rules, the best set found here "
                f"takes as many "
                "rows as the recorded one."
            ] if held else [])
        ])


def text(f: pd.DataFrame) -> str:
    """``summed`` for a terminal."""
    k = summed(f)
    none = lambda form: lambda v: "-" if v != v else format(v, form)
    count, signed, share = none(",.1f"), none("+,.1f"), none(".1%")
    name = lambda r: (r.setting, "" if r.value != r.value else r.asked + r.reference)
    rows = [(*name(r), str(r.failed1 or "-"), share(r.lost), count(r.added), count(r.added_subscribers), share(r.added_share), count(r.removed),
             count(r.removed_subscribers), signed(r.net_subscribers), signed(r.net_others), share(r.rate)) for r in k.itertuples()]
    made = [(*name(r), str(r.failed1 + r.failed2 or "-"), count(r.added_found), signed(r.more) + (
                 "" if r.least != r.least else f" ({r.least:+,.0f} to {r.most:+,.0f})"),
             share(r.found), share(r.right), share(r.covered)) for r in k.itertuples()]
    return "\n".join([
        "Other requirements for Pass 1 and Pass 2, one at a time. Means over the folds", "", "Which rows Pass 2 has", "",
        lines_of(rows, ("Asked", "Value", "No Pass 1 set", "Lost", "Added", "Subscribers", "Share", "Removed", "Subscribers", "Net subscribers", "Net others",
                        "In Pass 2")), "", "What Pass 2 makes of them", "",
        lines_of(made, ("Asked", "Value", "No result", "Finds of the added", "Finds, net", "Of all", "Share", "Routed")), "",
        *bullets([
            "A star marks the reference. No solver ran and no model was fitted. Where no recorded proof settles a search, all sets of up to three rules were "
            "looked at.",
            "Added and removed are counted row by row, and net is added less removed. The share is that of the subscribers among the added rows.",
            "No Pass 1 set: in so many folds none of up to three rules is allowed for Pass 1 or for one of its inner folds. No result: that, or none for "
            "Pass 2. Then there is no router there, a mean over the folds is missing, and a larger set may still exist.",
            "Counted on fitting rows, on which the rules were chosen. No outer label was read. Nothing here is a proposal and no bound for the solver."
        ])
    ])
