"""What the workshop shows: every function gives an ``Exhibit`` with its numbers, the rows they are about, and how they came about.

Each says in its heading which system, baseline, fold and rows it is about, and one of these ways to a number (``WAYS``): recorded, made again, the best of up
to three rules, or the solver. What was chosen on the rows it is measured on is better there than on new rows, and that is said where it matters."""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd

from .. import rulebook as B
from .. import schema as S
from ..presentation import running, style
from ..presentation.evidence import STANDINGS
from ..presentation.exhibit import Exhibit, Scope, Table
from ..views import listed, short
from . import archive as Z
from . import frontier as F
from . import generation as N
from . import replays as R
from . import trials as Tr
from .populations import ARBITER, CORRECTED, LEARNED, Study, bins as bins_of, same_rows, table as rows_of

WAYS = MappingProxyType(dict(
    recorded="read from the records of PR 47 or PR 48", again="made again here from rows and stored rules. No fit and no solver",
    three="made here: the best of all sets of up to three rules. No fit and no solver", solver="PR 47's solver ran here. No model was fitted"))
IN_SAMPLE = "Both passes were chosen on these rows. On new rows they do less well"
CLASS = MappingProxyType(dict(pass1="non-subscribers", pass2="subscribers"))
RIGHT = MappingProxyType(dict(pass1="Non-subscribers", pass2="Subscribers"))
COLOUR = MappingProxyType(dict(pass1=style.NEGATIVE, pass2=style.POSITIVE, uncertain=style.UNCERTAIN))
#: Names of the settings of a set and of a single rule, in the words of the tables, and what kind of requirement each is.
KINDS = MappingProxyType(
    dict(search="What the search looks at",
         single="Requirements for a single rule",
         whole="Requirements for a set of rules",
         solver="The solver",
         policy="The final decision"))


def _yes(values: Any) -> List[str]:
    return ["yes" if v else "no" for v in values]


def _standing(text: str) -> str:
    return STANDINGS.get(text, text)


def _scope(s: Study, way: str, rows: Optional[np.ndarray] = None, of: str = "") -> Scope:
    at = np.ones(len(s.y), bool) if rows is None else rows
    where = of or (f"{LEARNED[s.system]} of fold {s.fold}" if rows is None else f"rows of Pass 2 in fold {s.fold}")
    return Scope(f"{s.baseline} ({s.system})", where, WAYS[way], _standing(s.standing), int(at.sum()), int(s.y[at].sum()))


def _all(studies: Sequence[Study], way: str, what: str = "fitting rows") -> Scope:
    first = studies[0]
    folds = "all 5 folds" if len(studies) == 5 else f"fold {listed([s.fold for s in studies])}"
    apart = ", each fold by itself" if len(studies) > 1 else ""
    return Scope(f"{first.baseline} ({first.system})", f"{what} of {folds}{apart}", WAYS[way], _standing(first.standing))


def _right(step: str, rows: float, subscribers: float) -> float:
    return np.nan if not rows else (rows - subscribers if step == "pass1" else subscribers) / rows


# =========================================================================== 1 and 2: what this is about
def status(run) -> Exhibit:
    """What the replay stands on, as the notebook of the cascade shows it, with the two lines that are another matter in the workshop."""
    e = running.status(run)
    f, fits = e.frame("status"), "none, and no cell here can start one. The solver starts only in Section 11, and only with a code that you enter there"
    f["value"] = [fits if w == "Fits" else v.replace("(Section 6)", "(Section 9)") for w, v in zip(f["what"], f["value"])]
    return Exhibit(e.name, "GLASS Stage 2: what this notebook runs", e.scope, dict(e.tables, status=Table(f, e.tables["status"].columns)), shown=e.shown,
                   notes=e.notes, about=e.about)


def ways() -> Exhibit:
    """How a number on these pages can have come about, from cheap to dear."""
    rows = [("recorded", "PR 47 or PR 48 made it, and a digest protects it", "nothing", "what was found then"),
            ("made again", "the same numbers from the rows and the stored rules", "arithmetic", "that the record holds, row by row"),
            ("up to three rules", "every set of up to three candidates is looked at", "seconds", "what can be reached at least. A larger set may do better"),
            ("solver", "PR 47's selector chooses among all candidates", "up to 10 min for each search, after a confirmation",
             "the best set, where it says proved"),
            ("fit", "forests order the bins, and the whole router is learned", "about 40 min for one router, after a confirmation of its own", "a router")]
    t = Table(pd.DataFrame(rows, columns=["way", "what", "costs", "shows"]), [("way", "Way"), ("what", "What happens"), ("costs", "What it takes"), (
        "shows", "What it can show")])
    return Exhibit("ways", "Five ways to a number", Scope("The router of GLASS", "", "the times are those that PR 47 recorded", ""), dict(ways=t), notes=[
        "Run All uses the first three. It starts no solver and fits no model."])


def systems(kept: Any = None) -> Exhibit:
    """The two systems with a symbolic router, and which rows their passes learn on."""
    nodes = [("corrected", 0, "all", "Fitting rows of a fold", "about 25,600, 12% subscribers"), ("corrected", 1, "pass1", "Pass 1", "learns on all of them"),
             ("corrected", 2, "inner", "Five inner Pass 1", "each without one inner fold"),
             ("corrected", 3, "left", "Rows they leave", "most of the fitting rows"), ("corrected", 4, "pass2", "Pass 2", "learns on these alone"),
             ("arbiter", 0, "all", "Fitting rows of a fold", "the same rows"), ("arbiter", 1, "filter", "EBM filter", "decides the clear rows"),
             ("arbiter", 2, "open", "Open rows", "between its cuts: 6,800 to 10,100, 7% subscribers"),
             ("arbiter", 3, "inner", "Pass 1", "and five inner ones, on these rows alone"), ("arbiter", 4, "pass2", "Pass 2", "on what the inner ones leave")]
    t = Table(pd.DataFrame(nodes, columns=["system", "place", "key", "name", "text"]), [("system", "System"), ("name", "Station"), ("text", "Rows")])

    def draw(f):
        fig, ax = style.canvas(2.7)
        ax.set_axis_off()
        ax.set_xlim(-.1, 5.), ax.set_ylim(-.35, 2.15)
        for y, system, title in ((1.2, "corrected", "Corrected cascade, PR 47: every customer passes the router"), (
                .0, "arbiter", "PR 48 arbiter (GLASS-A0, G-2, R-1): only what an EBM leaves open")):
            ax.text(0, y + .74, title, fontsize=9, fontweight="bold", va="bottom")
            some = f["stations"][f["stations"].system == system]
            for r in some.itertuples():
                colour = {"pass1": style.NEGATIVE, "pass2": style.POSITIVE}.get(r.key, style.MUTED)
                ax.add_patch(_box(r.place, y, colour))
                ax.text(r.place + .44, y + .43, r.name, ha="center", va="center", fontsize=8, fontweight="bold")
                ax.text(r.place + .44, y + .18, _two(r.text), ha="center", va="center", fontsize=6.6, color=style.MUTED, linespacing=1.15)
                if r.place:
                    ax.annotate("", (r.place, y + .3), (r.place - .12, y + .3), arrowprops=dict(arrowstyle="-|>", color=style.INK, lw=1))
        return fig

    return Exhibit(
        "systems",
        "Two systems, two groups of rows",
        Scope("The symbolic routers of PR 47 and PR 48", "", "as their runs recorded them", ""),
        dict(stations=t),
        draw=draw,
        shown=(),
        notes=[
            "A requirement, a candidate, a result of the solver or a proof belongs to the rows it was made on. None of it moves from one line to the other."
        ])


def _box(x: float, y: float, colour: str):
    from matplotlib.patches import FancyBboxPatch
    return FancyBboxPatch((x + .02, y), .84, .6, boxstyle="round,pad=0,rounding_size=.05", facecolor=style.SHADE, edgecolor=colour, linewidth=1.3)


def _two(text: str) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(text, 24)[:2])


def definitions() -> Exhibit:
    """The words for groups of rows, and what may be said about each."""
    rows = [("fitting rows", "the four blocks that a fold learns on", "Pass 1 is chosen here"),
            ("rows of Pass 2", "those that the Pass 1 of another inner fold left", "Pass 2 is chosen here. Its precision is a share of these rows"),
            ("taken away", "fitting rows that an inner Pass 1 took", "Pass 2 never saw them. The subscribers among them are lost to it"),
            ("open rows", "PR 48: rows between the two cuts of the EBM filter", "all the arbiter ever sees"),
            ("outer rows", "the block that the fold kept out", "the router scores them. No label of theirs is read in this notebook"),
            ("uncertain", "no rule of either pass matches", "in the corrected cascade the row goes on to Stages 3 and 4 like every other. It is no abstention")
            ]
    t = Table(pd.DataFrame(rows, columns=["word", "what", "so"]), [("word", "Rows"), ("what", "Which they are"), ("so", "What follows")])
    return Exhibit("definitions", "Which rows are meant", Scope("The router of GLASS", "", "none. These are words", ""), dict(rows=t), notes=[
        "Pass 1 leans to a negative call and decides nothing for good: Stage 4 weighs its hint with the two probabilities."])


def records(kept: Z.Archive, opened: Optional[Z.Extraction] = None) -> Exhibit:
    """The runs of PR 48 that this notebook reads, and whether the rows behind them are here. ``opened``: the authenticated extraction."""
    out = []
    for name, run in kept.runs.items():
        locks = [run.lock(k)["status"] for k in Z.FOLDS]
        out.append(
            dict(name=name,
                 run=run.run,
                 folds=len(locks),
                 locked=sum(s == "locked" for s in locks),
                 lock=str(run.locks.get("content_sha256", ""))[:12],
                 outer="yes" if run.outer else "no"))
    t = Table(pd.DataFrame(out), [("name", "Configuration"), ("run", "Run"), ("folds", "Folds", "count"), ("locked", "Locked", "count"),
                                  ("lock", "Digest of its lock"), ("outer", "Scored on outer rows")])
    lines = [("Folder", kept.registered["folder"]), ("Digest of its list of files", kept.registered["sums"][:12]),
             ("Here", f"yes, and all {len(opened.checks)} checks hold" if opened is not None else "not found. What needs it is left out below")]
    u = Table(pd.DataFrame(lines, columns=["what", "value"]), [("what", ""), ("value", "")], "The extraction with the fitting rows, as PR 48 registered it")
    return Exhibit(
        "records",
        "The arbiter runs of PR 48",
        Scope("PR 48 arbiter", "", WAYS["recorded"], _standing("synthetic" if kept.synthetic else "a record of PR 48. It qualified nothing")),
        dict(runs=t, extraction=u),
        notes=[
            "The records are tracked in the repository. The extraction holds rows of customers and lies outside of it. It is only read, and never made again "
            "here."
        ])


# =========================================================================== 3: settings
def _kind(name: str) -> str:
    return ("whole" if "union" in name or name in ("min_pass1_rules", "max_pass1_rules", "min_pass2_rules", "max_pass2_rules") or "novelty" in name else
            "search" if name.startswith("ranker_") or name in ("max_complexity", "max_leakage_rate_depth2", "max_leakage_fraction_depth2",
                                                               "diversity_weight") else "single")


def settings(config: Any, kept: Optional[Z.Archive] = None) -> Exhibit:
    """Every setting of the router that can be changed, by what it is a requirement for: the active value, the reference, its range, and what a change makes
    necessary. Beside it the values of PR 48's arbiters, which are no advice."""
    from selective_cascade.corrections import stage2_dev as D
    others = {n: D.config_for(Z.PROFILE[n])[0] for n in ("GLASS-A0", "R-1")}
    now, base, out = config.values("stage2"), config.reference_values()["stage2"], []
    for x in S.settings("glass"):
        if x.section != "stage2" or x.name not in now or not x.editable:
            continue
        reads = next((name for part, (name, r) in Tr.PARTS.items() if x.name in r), "the forest that orders the bins")
        out.append(
            dict(kind=_kind(x.name),
                 setting=x.name,
                 meaning=x.what,
                 now=short(now[x.name]),
                 reference=short(base[x.name]),
                 changed="*" if now[x.name] != base[x.name] else "",
                 **{
                     n: short(getattr(c, x.name)) if hasattr(c, x.name) else ""
                     for n, c in others.items()
                 },
                 allowed=x.domain.text() if hasattr(x.domain, "text") else str(x.domain or ""),
                 again=reads))
    frame = pd.DataFrame(out)
    frame["place"] = frame.kind.map({k: i for i, k in enumerate(KINDS)})
    frame = frame.sort_values("place", kind="stable").drop(columns="place")
    tables = {
        k: Table(frame[frame.kind == k], [("setting", "Setting"), ("changed", ""), ("now", "Active"), ("reference", "Reference"), ("GLASS-A0", "GLASS-A0"),
                                          ("R-1", "R-1"), ("allowed", "Allowed"), ("meaning", "Meaning"), ("again", "First part that changes")], KINDS[k])
        for k in ("search", "single", "whole")
    }
    fixed = [("solver", "time limit of a phase", f"{Tr.LIMIT} s", "part of PR 47's selector, and no setting"),
             ("solver", "gap at which it stops", "0", "it stops at a proof or at "
              "its limit"), ("solver", "phase 1", "most rows", "registered for both passes. PR 48's contract allows no other objective"),
             ("solver", "phase 2", "least overlap, then the best rules", "among the sets that take as many rows"),
             ("search", "rules kept at each length", "100", "the width of the beam cannot be set"),
             ("policy", "final decision", "Stage 4 and its policy", "not touched here. Section 3 of the GLASS notebook has it")]
    tables["fixed"] = Table(pd.DataFrame(fixed, columns=["kind", "what", "value", "why"]), [("what", "Fixed"), ("value", "Value"), ("why", "Why")],
                            "What nobody can set here")
    return Exhibit("settings", "The settings of the router", Scope(config.title, "", "read from PR 47's registrations", ""), tables, notes=[
        "The reference stays as it is. GLASS-A0 and R-1 are shown to compare. They were made for other rows, and nothing here recommends them.",
        "What limits how the search orders its candidates (diversity) is no requirement for a rule. A rule can meet every requirement and still be cut."])


# =========================================================================== 4: rows and bins
def checks(studies: Sequence[Study], fold: int) -> Exhibit:
    """What was looked at before a study is used. The details are those of one fold."""
    s = next(x for x in studies if x.fold == fold)
    many = Table(pd.DataFrame([dict(fold=x.fold, checks=len(x.checks), hold=int(x.checks.holds.sum()), rows=x.population) for x in studies]), [(
        "fold", "Fold", "count"), ("checks", "Checks", "count"), ("hold", "Hold", "count"), ("rows", "Digest of its rows, labels and bins")], "Every fold")
    one = Table(s.checks.assign(holds=_yes(s.checks.holds)), [("what", "What was looked at"), ("recorded", "Recorded"), ("found", "Found"),
                                                              ("holds", "Holds")], f"Fold {fold}")
    return Exhibit("checks", "Is this the router, and are these its rows?", _all(studies, "again"), dict(folds=many, checks=one), notes=[
        "Digests are cut to twelve characters here.", s.origin[0].upper() + s.origin[1:] + ". A check that fails stops the fold: no later cell gets it."])


def populations(studies: Sequence[Study]) -> Exhibit:
    """How many rows both passes learned on, and what the inner Pass 1 did to the share of subscribers."""
    f = rows_of(studies)
    t = Table(f, [("fold", "Fold", "count"), ("rows", "Rows of Pass 1", "count"), ("subscribers", "Subscribers", "count"), ("rate", "Share", "share"),
                  ("taken", "Taken away", "count"), ("taken_subscribers", "Subscribers lost", "count"), ("taken_right", "Right", "share"),
                  ("left", "Rows of Pass 2", "count"), ("left_subscribers", "Subscribers", "count"), ("left_rate", "Share", "share")])

    def draw(frames):
        d = frames["rows"]
        fig, (a, b) = style.canvas(2.9, 1, 2, width_ratios=[1.5, 1])
        y = np.arange(len(d))
        a.barh(y, d.left, color=style.POSITIVE, height=.6, label="Rows of Pass 2")
        a.barh(y, d.taken, left=d.left, color=style.ROUTES["pass1"], height=.6, label="Taken away by an inner Pass 1", edgecolor="white", linewidth=1.5)
        for i, r in enumerate(d.itertuples()):
            a.text(r.left / 2, i, f"{r.left:,}", ha="center", va="center", color="white", fontsize=8)
            a.text(r.left + r.taken / 2, i, f"{r.taken:,}", ha="center", va="center", fontsize=8)
        a.set_yticks(y, [f"Fold {k}" for k in d.fold]), a.invert_yaxis()
        style.axis(a, "Fitting rows", "", "What Pass 2 learned on", "x"), style.counts(a.xaxis)
        for col, colour, marker, name in (("taken_subscribers", style.NEGATIVE, "s", "taken away"), ("rate", style.MUTED, "o", "all fitting rows"), (
                "left_rate", style.POSITIVE, "D", "rows of Pass 2")):
            v = d.taken_subscribers / d.taken if col == "taken_subscribers" else d[col]
            b.plot(v, y, marker, color=colour, ms=7, label=name)
        b.set_yticks(y, []), b.invert_yaxis(), style.percent(b.xaxis), b.set_xlim(0, None)
        style.axis(b, "Share of subscribers", "", "How rich they are", "x")
        style.legend_below(fig, [
            style.swatch(style.POSITIVE, "Rows of Pass 2", dashes=None),
            style.swatch(style.ROUTES["pass1"], "Taken away by an inner Pass 1", dashes=None),
            style.swatch(style.NEGATIVE, "share among those taken away", "s", None),
            style.swatch(style.MUTED, "share among all", "o", None),
            style.swatch(style.POSITIVE, "share among the rows of Pass 2", "D", None)
        ],
                           cols=3)
        return fig
    return Exhibit("populations", "The rows of both passes", _all(studies, "again"), dict(rows=t), draw=draw, notes=[
        "Taken away and left add up to the rows of Pass 1. Right is the share of non-subscribers among the rows that were taken away."])


def arbiter_rows(kept: Z.Archive, names: Sequence[str] = ("GLASS-A0", "R-1")) -> Exhibit:
    """The rows of PR 48's arbiter, from the authenticated extraction: what its EBM leaves open, and what each configuration's Pass 1 leaves for Pass 2."""
    f = pd.concat([rows_of([kept.study(n, k) for k in Z.FOLDS]) for n in names], ignore_index=True)
    t = Table(f, [("baseline", "Configuration"), ("fold", "Fold", "count"), ("rows", "Open rows", "count"), ("subscribers", "Subscribers", "count"),
                  ("rate", "Share", "share"), ("taken", "Taken away", "count"), ("taken_subscribers", "Subscribers lost", "count"),
                  ("left", "Rows of Pass 2", "count"), ("left_subscribers", "Subscribers", "count"), ("left_rate", "Share", "share")])
    s = kept.study(names[0], 0)
    return Exhibit("arbiter.rows",
                   "Another system, other rows",
                   Scope(f"{listed(list(names))} ({ARBITER})", "fitting rows that the EBM filter left open, each fold by itself", WAYS["again"],
                         _standing(s.standing)),
                   dict(rows=t),
                   notes=[
                       "These are not the rows of the corrected cascade. Its Pass 1 learns on all fitting rows, and this one on the open ones alone.",
                       "The configurations have the same open rows. Their Pass 1 differs, and so do the rows of their Pass 2."
                   ])


def other_way(studies: Sequence[Study]) -> Exhibit:
    """What somebody gets who takes the rows that the final Pass 1 leaves for those that Pass 2 was chosen on."""
    f = pd.DataFrame([dict(fold=s.fold, **s.other_way()) for s in studies])
    t = Table(f, [("fold", "Fold", "count"), ("recorded_rows", "Rows of Pass 2", "count"), ("final_rows", "What the final Pass 1 leaves", "count"), (
        "only_recorded_rows", "Only among the rows of Pass 2", "count"), ("only_recorded_subscribers", "of them subscribers", "count"), (
            "only_final_rows", "Only left by the final Pass 1", "count"), ("only_final_subscribers", "of them subscribers ", "count")])
    return Exhibit(
        "other_way",
        "Why the final Pass 1 does not say which rows Pass 2 had",
        _all(studies, "again"),
        dict(rows=t),
        notes=[
            "The rows of Pass 2 come from five other searches, each without the labels of one inner fold. Whoever counts the rules of Pass 2 on the wrong "
            "rows gets a wrong "
            "precision."
        ])


def bins(s: Study) -> Exhibit:
    """How many subscribers every bin has among the rows of each pass. Pass 1 looks for bins far below the average, and Pass 2 for bins far above."""
    f = bins_of(s)
    for p in B.PASSES:
        f[f"{p}_rate"] = f[f"{p}_subscribers"] / f[f"{p}_rows"].where(f[f"{p}_rows"] > 0)
    f["order"] = f.pass1_rate.fillna(-1.)
    f = f.sort_values(["order", "bin"], ascending=[False, True], kind="stable").drop(columns="order")
    t = Table(f, [("bin", "Bin"), ("pass1_rows", "Rows of Pass 1", "count"), ("pass1_rate", "Subscribers", "share"), ("pass2_rows", "Rows of Pass 2", "count"),
                  ("pass2_rate", "Subscribers ", "share")])
    mean = {p: float(s.y[at].mean()) for p, at in s.learned.items()}

    def draw(frames):
        d = frames["bins"].iloc[::-1]
        fig, ax = style.canvas(max(2.2, .17 * len(d) + .7))
        y = np.arange(len(d))
        ax.hlines(y, d[["pass1_rate", "pass2_rate"]].min(axis=1), d[["pass1_rate", "pass2_rate"]].max(axis=1), color=style.GRID, lw=3)
        for p, marker in (("pass1", "s"), ("pass2", "D")):
            ax.scatter(d[f"{p}_rate"], y, s=26, marker=marker, color=COLOUR[p], zorder=3)
            ax.axvline(mean[p], color=COLOUR[p], lw=1, dashes=(4, 2))
        ax.set_yticks(y, d.bin, fontsize=6.8), ax.set_ylim(-.7, len(d) - .3), ax.set_xlim(0, None), style.percent(ax.xaxis)
        style.axis(ax, "Subscribers among the rows on which the bin holds", "", "", "x")
        style.legend_below(fig, [
            style.swatch(COLOUR["pass1"], "rows of Pass 1", "s", None),
            style.swatch(COLOUR["pass2"], "rows of Pass 2", "D", None),
            style.swatch(style.MUTED, "average of these rows", dashes=(0, (4, 2)))
        ],
                           cols=3)
        return fig
    return Exhibit("bins",
                   "What a rule can be made of",
                   _scope(s, "again"),
                   dict(bins=t),
                   draw=draw,
                   shown=(),
                   notes=[
                       "A rule may also ask that a bin does not hold." +
                       (" The last eight are score predicates, which only the arbiter of PR 48 has." if s.system == ARBITER else "")
                   ])


# =========================================================================== 5 and 6: the passes
def rules(s: Study, step: str) -> Exhibit:
    """The rules of one pass on the rows it was chosen on: what each matches, takes in its turn, and has to itself."""
    f = B.counted(s.rules, s.matched, s.learned, s.y)
    f = f[f.step == step].reset_index(drop=True)
    u = B.unions(s.rules, s.matched, s.learned, s.y).set_index("step").loc[step]
    f.insert(1, "rule", [r.says for r in s.rules if r.step == step])
    whole = int(s.y.sum())
    f["right"] = [_right(step, a, b) for a, b in zip(f.matches, f.matches_subscribers)]
    f["share"] = f.matches_subscribers / whole
    f["taken_right"] = [_right(step, a, b) for a, b in zip(f.takes, f.takes_subscribers)]
    one = step == "pass1"
    right, share = ("Non-subscribers", "Leaks") if one else ("Subscribers", "Finds")
    t = Table(f, [("number", "Rule", "count"), ("rule", "Conditions"), ("matches", "Matches", "count"), ("right", right, "share"), ("share", share, "share"), (
        "takes", "Takes in its turn", "count"), ("taken_right", f"{right} there", "share"), ("alone", "Matches alone", "count")], "Each rule")
    asked = F.requirement(s.config, step)
    rows, subs = int(u.rows), int(u.subscribers)
    line = dict(rules=int(u.rules),
                of=int(u.of),
                rows=rows,
                twice=int(u.twice),
                subscribers=subs,
                right=_right(step, rows, subs),
                floor=float(asked.right),
                share=subs / whole,
                cap=np.nan if asked.leakage is None else asked.leakage,
                before=float(s.y[s.learned[step]].mean()))
    rest = int(u.of) - rows
    line.update(left=rest, after=(int(u.of_subscribers) - subs) / rest if rest else np.nan)
    v = Table(pd.DataFrame([line]), [("rules", "Rules", "count"), ("of", "Rows of the pass", "count"), ("rows", "Its set takes", "count"),
                                     ("twice", "Matched twice", "count"), ("right", right, "share"), ("floor", "Asked", "share"),
                                     ("share", share, "share"), *([("cap", "At most", "part")] if one else []), ("before", "Subscribers before", "share"),
                                     ("after", "Subscribers after", "share")], "All its rules together")
    o = B.overlaps(s.rules, s.matched, s.learned)
    o = o[o.step == step].reset_index(drop=True)
    p = Table(o, [("one", "Rule", "count"), ("other", "Rule ", "count"), ("both", "Rows of both", "count")], "Rows that two rules share")
    return Exhibit(f"{step}.rules",
                   f"{B.NAMES[step]} as it is",
                   _scope(s, "again", None if one else np.asarray(s.left)),
                   dict(rules=t, set=v, overlap=p),
                   shown=("rules", "set", *(["overlap"] if len(o) else [])),
                   notes=[
                       f"{share} is a share of all {whole:,} subscribers among the fitting rows, for both passes.",
                       "Matches overlap and do not add up. What the rules take in their turn does.", IN_SAMPLE + "."
                   ])


def binding(desk: Any, studies: Sequence[Study]) -> Exhibit:
    """Which requirements hold the final set of each pass back, fold by fold: without one of them alone, another set of up to three rules takes more rows."""
    out = []
    for s in studies:
        for p in B.PASSES:
            asked, q = F.requirement(s.config, p), next(x for x in s.searches if x.key == p)
            held = desk.sets(s, p).binding(asked)
            out.append(
                dict(fold=s.fold,
                     step=B.NAMES[p],
                     rows=q.rows,
                     right=_right(p, q.rows, q.subscribers),
                     floor=float(asked.right),
                     share=q.subscribers / int(s.y.sum()),
                     cap=np.nan if asked.leakage is None else asked.leakage,
                     held=listed(held) or "none of them"))
    t = Table(pd.DataFrame(out), [("fold", "Fold", "count"), ("step", "Pass"), ("rows", "Rows taken", "number"), ("right", "Right", "share"),
                                  ("floor", "Asked", "share"), ("share", "Of all subscribers", "share"), ("cap", "At most", "part"),
                                  ("held", "What holds it back")])
    return Exhibit("binding", "Which requirement holds a pass back", _all(studies, "three"), dict(passes=t), notes=[
        "Right is the share of non-subscribers in Pass 1 and of subscribers in Pass 2. Only Pass 1 has a limit on the subscribers that go with it.",
        "A requirement that does not hold a set back can be made a little looser without any effect. Made stricter it can start to."])


def _matches(ax: Any) -> None:
    """Counts of rows on a logarithmic axis, with ticks close enough to be read where all rules match about as many."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator
    ax.set_xscale("log")
    low, high = ax.get_xlim()
    ax.xaxis.set_major_locator(LogLocator(subs=(1., 2., 5.) if high < 3000 * low else (1.,), numticks=20))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}")), ax.xaxis.set_minor_formatter(NullFormatter())


def candidates(s: Study, step: str, g: N.Generated) -> Exhibit:
    """All candidates of a pass: how large they are and how good, which of them the solver could choose from, and which it chose."""
    c = g.candidates.copy()
    chosen = {" & ".join(f"{a}={v}" for a, v in r.conditions) for r in s.rules if r.step == step}
    whole = int(s.y.sum())
    c["chosen"], c["share"] = c.rule.isin(chosen), c.subscribers / whole
    c["state"] = np.where(c.chosen, "chosen", np.where(c.universe, "for the solver", np.where(c.eligible, "same rows as another", "refused")))
    t = Table(c[["rule", "depth", "support", "subscribers", "precision", "share", "state", "reason"]], [("rule", "Rule"), ("depth", "Conditions", "count"),
                                                                                                        ("support", "Rows", "count"),
                                                                                                        ("subscribers", "Subscribers", "count"),
                                                                                                        ("precision", CLASS[step].capitalize(), "share"),
                                                                                                        ("share", "Of all subscribers", "share"),
                                                                                                        ("state", "State"),
                                                                                                        ("reason", "First gate that failed")])
    n = c.state.value_counts()
    many = Table(
        pd.DataFrame([
            dict(state=k, two=int((c.depth[c.state == k] == 2).sum()), more=int((c.depth[c.state == k] > 2).sum()), rules=int(n.get(k, 0)))
            for k in ("chosen", "for the solver", "same rows as another", "refused")
        ]), [("state", "State"), ("two", "Two conditions", "count"), ("more", "Three conditions", "count"), ("rules", "Rules", "count")])
    q, floor = g.calls["gates"], float(F.requirement(s.config, step).right)
    lost = sorted(chosen - set(c.rule))

    def draw(frames):
        d = frames["candidates"]
        fig, ax = style.canvas(3.5)
        for state, colour, marker, size, z in (("refused", style.NOTHING, "o", 14, 1), ("same rows as another", style.MUTED, "x", 18, 2), (
                "for the solver", style.ARM["glass"], "o", 20, 3), ("chosen", COLOUR[step], "*", 190, 5)):
            m = d.state == state
            ax.scatter(d.support[m], d.precision[m], s=size, c=colour, marker=marker, zorder=z, linewidths=1 if marker == "x" else .5, **(
                {} if marker == "x" else dict(edgecolors="white")))
        ax.axhline(q["precision_low"], color=style.MUTED, lw=1, dashes=(2, 2)), ax.axhline(floor, color=style.INK, lw=1, dashes=(5, 2))
        _matches(ax)
        style.percent(ax.yaxis)
        style.axis(ax, "Rows that the rule matches (logarithmic)", f"{CLASS[step].capitalize()} among them")
        style.legend_below(fig, [
            style.swatch(COLOUR[step], "chosen", "*", None, markersize=11),
            style.swatch(style.ARM["glass"], "for the solver", "o", None),
            style.swatch(style.MUTED, "same rows as another", "x", None),
            style.swatch(style.NOTHING, "refused at the gates", "o", None),
            style.swatch(style.MUTED, f"asked of one rule: {q['precision_low']:.0%}", dashes=(0, (2, 2))),
            style.swatch(style.INK, f"asked of the set: {floor:.0%}", dashes=(0, (5, 2)))
        ],
                           cols=3)
        return fig
    return Exhibit(
        f"{step}.candidates",
        f"{B.NAMES[step]}: the candidates",
        _scope(s, "again", None if step == "pass1" else np.asarray(s.left)),
        dict(candidates=t, states=many),
        draw=draw,
        shown=("states", ),
        notes=[
            "The bins were tried in a fixed order here. The real fit had the order of a forest, which can break a tie at the edge of the beam in another way."
            + (" Every rule of the router is among these candidates."
               if not lost else f" {len(lost)} of the {len(chosen)} rules of the router are not among them.")
        ])


def front(s: Study, step: str, z: F.Sets) -> Exhibit:
    """The trade that the requirements for a set decide. Pass 1: how many rows a set can take for the subscribers that go with them. Pass 2: how many rows it
    can take for the share of subscribers among them."""
    asked, whole, one = F.requirement(s.config, step), int(s.y.sum()), step == "pass1"
    f = z.front(asked)
    f["share"], f["right"] = f.subscribers / whole, [_right(step, a, b) for a, b in zip(f.rows, f.subscribers)]
    best, q = z.best(asked), next(x for x in s.searches if x.key == step)
    points = [dict(what="the router's own set", rows=q.rows, subscribers=q.subscribers, rules=q.rules, proof=q.phase(1))]
    if best:
        points.append(dict(what="best of up to three rules", rows=best["rows"], subscribers=best["subscribers"], rules=len(best["rules"]), proof=""))
    p = pd.DataFrame(points)
    p["share"], p["right"] = p.subscribers / whole, [_right(step, a, b) for a, b in zip(p.rows, p.subscribers)]
    head = [("rules", "Rules", "count"), ("rows", "Rows", "count"), ("subscribers", "Subscribers", "count"), ("right", RIGHT[step], "share"), (
        "share", "Leaks" if one else "Finds", "share")]
    x, floor = "share" if one else "right", float(asked.right)

    def draw(frames):
        d, q_ = frames["front"], frames["sets"]
        fig, ax = style.canvas(3.2)
        ax.step(d[x], d.rows, where="post" if one else "pre", color=COLOUR[step], lw=1.8)
        ax.plot(d[x], d.rows, ".", color=COLOUR[step], ms=4)
        for r, marker, colour in zip(q_.itertuples(), ("*", "o"), (style.INK, style.ARM["glass"])):
            ax.plot([getattr(r, x)], [r.rows],
                    marker,
                    color=colour,
                    ms=13 if marker == "*" else 8,
                    mfc=colour if marker == "*" else "none",
                    mew=1.6,
                    zorder=5 + (marker == "o"))
        high = max(d.rows.max() if len(d) else 1, q_.rows.max()) * 1.15
        if one:
            right = max(d.share.max() if len(d) else 0, q_.share.max(), asked.leakage or 0) * 1.06
            ax.plot([0, right], [0, right * whole / (1 - floor)], color=style.MUTED, lw=1, dashes=(4, 2))
            if asked.leakage is not None:
                ax.axvline(asked.leakage, color=style.INK, lw=1, dashes=(1, 2))
            ax.set_xlim(0, right)
        else:
            ax.axvline(floor, color=style.MUTED, lw=1, dashes=(4, 2))
        ax.set_ylim(0, high), style.percent(ax.xaxis), style.counts(ax.yaxis)
        style.axis(ax, "Share of all subscribers that go with them, and are lost to Pass 2" if one else "Share of subscribers among them",
                   "Rows that the set takes")
        marks = [
            style.swatch(COLOUR[step], "most rows of a set of up to three rules"),
            style.swatch(style.INK, "the router's own set", "*", None, markersize=11),
            style.swatch(style.ARM["glass"], "best of up to three rules", "o", None, markerfacecolor="none"),
            style.swatch(style.MUTED, f"{floor:.1%} {CLASS[step]} asked" + (": allowed above" if one else ": allowed to the right"), dashes=(0, (4, 2)))
        ]
        if one and asked.leakage is not None:
            marks.append(style.swatch(style.INK, f"leaks at most {asked.leakage:.0%}", dashes=(0, (1, 2))))
        style.legend_below(fig, marks, cols=2)
        return fig
    return Exhibit(
        f"{step}.front",
        f"{B.NAMES[step]}: what a set can take",
        _scope(s, "three", None if one else np.asarray(s.left)),
        dict(sets=Table(p, [("what", "Set"), *head, ("proof", "Phase 1 of its search")]), front=Table(f, [*head, ("set", "Set")])),
        draw=draw,
        shown=("sets", ),
        notes=[
            f"All {len(z.taken):,} sets of up to three of {len(z.rules)} candidates were counted. More rules can take more rows, so the line is what can be "
            f"reached at least.",
            "Every point of the line meets the requirements for its rows, its rules and their novelty" +
            (" and for its share of non-subscribers." if one else ".")
        ])


def compared(desk: Any, studies: Sequence[Study], inner: bool = False) -> pd.DataFrame:
    """The best set of up to three rules of every search beside the recorded one, and how many of the recorded rules are among the candidates made here.
    ``inner``: also for the inner folds, whose candidates take a while."""
    out = []
    if inner:
        desk.prepare(studies, inner=True)
    for s in studies:
        for q in s.searches:
            if q.key in B.PASSES or inner:
                g, z, asked = desk.generated(s, q.key), desk.sets(s, q.key), F.requirement(s.config, q.step)
                b = z.best(asked)
                mine = {" & ".join(f"{a}={v}" for a, v in r.conditions) for r in Tr._rules_of(s, q.key)}
                rows = b["rows"] if b else np.nan                    # no allowed set is not a set of no rows
                state = ("equal" if rows == q.rows or b is None and q.empty else "no allowed set" + " of up to three rules" * (not z.whole(asked)) if b is
                         None else "the recorded set has more rules"
                         if q.rules > 3 and rows < q.rows else "more than recorded" if rows > q.rows else "less than recorded")
                out.append(
                    dict(fold=s.fold,
                         search=q.name,
                         candidates=int(g.candidates.eligible.sum()),
                         recorded=q.candidates,
                         rules=q.rules,
                         there=int(g.universe.rule.isin(mine).sum()),
                         rows=q.rows,
                         best=rows,
                         state=state,
                         proof=q.phase(1)))
    return pd.DataFrame(out)


def agreement(desk: Any, studies: Sequence[Study], inner: bool = False) -> Exhibit:
    """The best sets of up to three rules against what PR 47's solver chose (``compared``)."""
    f = compared(desk, studies, inner)
    k = f.assign(short=f.rules <= 3, searches=1).groupby(["short", "state"], sort=True)[["searches", "rules", "there"]].sum().reset_index()
    k["short"] = np.where(k.short, "up to three rules recorded", "more than three rules recorded")
    small = Table(k, [("short", "Searches with"), ("state", "Rows of the best set of up to three rules"), ("searches", "Searches", "count"),
                      ("rules", "Their rules", "count"), ("there", "Made here too", "count")])
    t = Table(f, [("fold", "Fold", "count"), ("search", "Search"), ("candidates", "Candidates", "count"), ("recorded", "Recorded", "number"),
                  ("rules", "Rules", "count"), ("there", "Made here too", "count"), ("rows", "Rows taken", "number"),
                  ("best", "Up to three rules", "number"), ("state", "So"),
                  ("proof", "Phase 1 of the recorded search")], "Every search")
    return Exhibit(
        "agreement",
        "Do these candidates lead to the recorded sets?",
        _all(studies, "three"),
        dict(summary=small, searches=t),
        notes=[
            "Candidates counts the rules that passed the gates, before equal ones are merged. Where the recorded search is proved, has at most three rules, "
            "and had these candidates, both take the same number of rows. More than recorded can happen where the solver ran out of time.",
            "The fit broke ties at the edge of the beam by the order of a forest, and here they are broken by the order of the bins. Where a recorded rule is "
            "not made here, or the numbers of candidates differ, the search was another one in that respect, and its line says less."
        ])


# =========================================================================== 7: how candidates come about
_WORDS = MappingProxyType(dict(duplicate_segment="the same rule from this parent"))


def funnel(s: Study, step: str, g: N.Generated) -> Exhibit:
    """The way from every rule that was looked at to those that the solver could choose from, length by length."""
    out = []
    for d in g.depths:
        n = d["depth"]
        c = g.candidates[g.candidates.depth == n]
        for what, v in (("looked at", d["considered"]), ("accepted", d["accepted"]), ("different", d["distinct"]), ("kept in the beam", d["kept"]),
                        ("passed the gates", int(c.eligible.sum())), ("for the solver", int(c.universe.sum()))):
            out.append(dict(depth=n, station=what, rules=int(v)))
    f = pd.DataFrame(out)
    l, h = N.ledger(g, s.search), N.gates(g)
    l["check"] = [N.CHECKS[c][0] for c in l.check]
    for c in ("asked", "refused", "passed"):                         # a question that nobody asked has no number, and 0 is one
        l[c] = l[c].where(l.applied).astype(float)
    l["applied"] = _yes(l.applied)
    search = Table(l, [("depth", "Conditions", "count"), ("check", "Check"), ("applied", "Asked at this length"), ("asked", "Asked of", "number"),
                       ("refused", "Refused", "number"), ("passed", "Passed", "number")], "In the search, one check after the other: the reasons add up")
    gates = Table(h[h.applied | (h.refused > 0)], [("depth", "Conditions", "count"), ("gate", "Gate"), ("threshold", "Asks", "value"),
                                                   ("asked", "Asked of", "count"), ("refused", "Refused", "count"), ("first", "First reason", "count"),
                                                   ("alone", "Only reason", "count")], "At the gates of the selector: one rule can fail several")
    idle = sorted(set(h.gate[~h.applied]))

    def draw(frames):
        d = frames["stations"]
        depths = sorted(d.depth.unique())
        fig, axes = style.canvas(2.5, 1, len(depths), squeeze=False)
        for ax, n in zip(axes[0], depths):
            q = d[d.depth == n]
            y, top = np.arange(len(q)), max(1, d.rules.max())
            ax.barh(y, q.rules, color=[style.NOTHING] * 3 + [style.ARM["glass"]] * 2 + [COLOUR[step]], height=.66)
            for i, v in enumerate(q.rules):
                ax.text(v + top * .015, i, f"{v:,}", va="center", fontsize=8)
            ax.set_yticks(y, q.station if n == depths[0] else []), ax.invert_yaxis(), ax.set_xlim(0, top * 1.16), style.counts(ax.xaxis)
            style.axis(ax, "Rules", "", f"{n} conditions", "x")
        return fig

    return Exhibit(
        f"{step}.funnel",
        f"{B.NAMES[step]}: how its candidates came about",
        _scope(s, "again", None if step == "pass1" else np.asarray(s.left)),
        dict(stations=Table(f, [("depth", "Conditions", "count"), ("station", "Station"), ("rules", "Rules", "count")]), search=search, gates=gates),
        draw=draw,
        shown=("search", "gates"),
        notes=[
            "Rules without a single row are looked at and counted nowhere else. A rule that is reached from two shorter ones is looked at twice, and "
            "different counts it once.",
            "Where Asked at this length is no, the search did not look at the requirement, so nothing is known from it. The gates ask it later." +
            (f" The gates {listed(idle)} have no threshold in any configuration, and are never asked." if idle else "")
        ])


def account(desk: Any, studies: Sequence[Study]) -> Exhibit:
    """Whether every rule that was looked at is somewhere, for both passes of every fold."""
    parts = [desk.generated(s, p).adds_up().assign(fold=s.fold) for s in studies for p in B.PASSES]
    f = pd.concat(parts, ignore_index=True)[["fold", "what", "whole", "parts", "holds"]]
    k = f.groupby("fold", sort=True).agg(sums=("holds", "size"), hold=("holds", "sum")).reset_index()
    return Exhibit("account",
                   "Does the account add up?",
                   _all(studies, "again"),
                   dict(folds=Table(k, [("fold", "Fold", "count"), ("sums", "Sums", "count"), ("hold", "Hold", "count")]),
                        sums=Table(f, [("fold", "Fold", "count"), ("what", "Sum"), ("whole", "Whole", "count"), ("parts", "Parts", "count"),
                                       ("holds", "Holds")])),
                   shown=("folds", ))


def follow(s: Study, step: str, g: N.Generated, rule: str) -> Exhibit:
    """The way of one rule through the search, station by station (``generation.follow``)."""
    X, y = s.of(step)
    f = N.follow(g, rule, X, y, s.config, s.search)
    t = Table(f, [("station", "Station"), ("asks", "Asks"), ("has", "The rule has"), ("ended", "")])
    return Exhibit(
        "follow",
        f"The way of a rule: {' and '.join(f'{c} = {v}' for c, v in N.parsed(rule))}",
        _scope(s, "again", None if step == "pass1" else np.asarray(s.left)),
        dict(way=t),
        notes=[
            f"{B.NAMES[step]}. A station that was not asked says nothing about the rule. Recall and coverage are shares of the rows that the search had, "
            "and at the gates shares of all fitting rows."
        ])


def recorded_generation(kept: Z.Archive, name: str) -> Exhibit:
    """What the Pass 2 searches of a run of PR 48 made, as its fits recorded it, with the fold of every record held against the lock around it."""
    f = kept.generation(name)
    refused = [c for c in f if c.startswith("refused_")]
    t = Table(f, [("fold", "Fold", "count"), ("depth", "Conditions", "count"), ("parents", "Shorter rules", "count"), ("considered", "Looked at", "count"),
                  ("no_row", "No row", "count"), *[(c, _reason(c), "number") for c in refused], ("accepted", "Accepted", "count"),
                  ("distinct", "Different", "count"), ("beam", "Kept", "count"), ("precision_max", "Best share", "share")])
    run = kept.run(name)
    return Exhibit(
        f"generation.{name}",
        f"What the searches of {name} made",
        Scope(f"{name} (PR 48 arbiter)", "rows of Pass 2 in all 5 folds, each fold by itself", WAYS["recorded"],
              "synthetic" if kept.synthetic else "a record of PR 48. It qualified nothing"),
        dict(depths=t),
        notes=[
            f"Run {run.run}. Each record names its fold, and so does the lock it stands in. Both were read and are the same in all {len(f)} records.",
            "The reasons of a search exclude one another: looked at = no row + refused + accepted.",
            "0: the search asked, and refused nobody for it. A dash: it never asks that of a rule of this length. The record counts refusals alone, and which "
            "questions a search asks is known from its code. So the columns are the same whatever was refused."
        ])


def _reason(column: str) -> str:
    return {
        "refused_duplicate_segment": "Made twice",
        "refused_duplicate_base_features": "Feature used twice",
        "refused_coverage_cap": "Too large",
        "refused_insufficient_support": "Too few rows",
        "refused_missing_rule_feature": "No rule feature",
        "refused_precision_range": "Share too low",
        "refused_recall_min": "Finds too few",
        "refused_recall_cap": "Finds too many"
    }.get(column, column)


def recorded_gates(kept: Z.Archive, names: Sequence[str] = ("G-1", "G-2", "R-1")) -> Exhibit:
    """What the gates of the selector refused in the runs of PR 48, for Pass 2."""
    parts = [kept.gates(n).assign(run=n) for n in names if n in kept.runs]
    f = pd.concat([p[p.step == "pass2"] for p in parts if len(p)], ignore_index=True)
    cols = [c for c in ("refused_precision_low", "refused_recall_low", "refused_recall_high") if c in f]
    f = f[["run", "fold", "candidates", "eligible", *cols]]
    t = Table(f, [("run", "Run"), ("fold", "Fold", "count"), ("candidates", "Candidates", "count"), ("eligible", "Passed", "count"), *[(c, {
        "refused_precision_low": "Share too low", "refused_recall_low": "Finds too few", "refused_recall_high": "Finds too many"}[c], "count") for c in cols]])
    return Exhibit(
        "gates.recorded",
        "The gates of PR 48's arbiters",
        Scope("G-1, G-2 and R-1 (PR 48 arbiter)", "rows of Pass 2 in all 5 folds, each fold by itself", WAYS["recorded"],
              "synthetic" if kept.synthetic else "a record of PR 48. It qualified nothing"),
        dict(gates=t),
        notes=["One rule can fail several gates, so the refusals add up to more than the refused rules. A fold without a line had no candidate at all."])


# =========================================================================== 8: what was possible
_STATES = MappingProxyType({
    "universe": style.ARM["glass"],
    "same rows as another": "#9dc8f7",
    "refused at the gates": style.MUTED,
    "too few rows for the evaluator": style.MUTED,
    "cut by the beam": style.UNCERTAIN,
    "never made": "#a3a3a3",                                         # most of a large language. A strong colour would say that they matter most
    "too short": style.NOTHING
})


def language(s: Study, g: N.Generated) -> Exhibit:
    """Every rule that the grammar of the router allows and that meets the requirements for a single Pass 2 rule, with what the search did with it."""
    f = F.language(s, g)
    by = f.attrs["by_depth"]
    chosen = {" & ".join(f"{a}={v}" for a, v in r.conditions) for r in s.rules if r.step == "pass2"}
    f = f.assign(chosen=f.rule.isin(chosen))
    out = []
    for n in sorted(by):
        at = f[f.depth == n]
        out.append(dict(depth=int(n), grammar=int(by[n]), allowed=len(at), **{k: int((at.state == k).sum()) for k in F.STATES}))
    many = pd.DataFrame(out)
    seen = [k for k in F.STATES if many[k].sum()]
    head = {
        "universe": "For the solver",
        "same rows as another": "Same rows as another",
        "refused at the gates": "Refused at the gates",
        "too few rows for the evaluator": "Too few rows",
        "cut by the beam": "Cut by the beam",
        "never made": "Never made",
        "too short": "Too short"
    }
    t = Table(many, [("depth", "Conditions", "count"), ("grammar", "In the language", "count"),
                     ("allowed", "Allowed one by one", "count"), *[(k, head[k], "count") for k in seen]])
    top = int(f.support.max()) if len(f) else 1
    steps = [v for v in (15, 25, 50, 75, 100, 200, 500, 1000, 2000, 5000) if v <= top]
    b = Table(F.best_single(f, steps), [("support", "Rows at least", "count"), ("language_rules", "Allowed rules", "count"),
                                        ("language_precision", "Best share", "share"), ("universe_rules", "For the solver", "count"),
                                        ("universe_precision", "Best share ", "share")], "The best single rule at each size")
    asked = F.requirement(s.config, "pass2")

    def draw(frames):
        d = frames["rules"]
        fig, ax = style.canvas(3.4)
        for state in reversed([k for k in F.STATES if (d.state == k).any()]):
            m = d.state == state
            ax.scatter(d.support[m],
                       d.precision[m],
                       s=12 if state != "universe" else 22,
                       c=_STATES[state],
                       linewidths=0,
                       alpha=.85,
                       zorder=4 if state == "universe" else 2)
        m = d.chosen
        ax.scatter(d.support[m], d.precision[m], s=170, marker="*", c=COLOUR["pass2"], edgecolors="white", linewidths=.6, zorder=6)
        ax.axhline(float(asked.right), color=style.INK, lw=1, dashes=(5, 2)), ax.axvline(asked.rows, color=style.INK, lw=1, dashes=(1, 2))
        _matches(ax)
        style.percent(ax.yaxis)
        style.axis(ax, "Rows that the rule matches (logarithmic)", "Subscribers among them")
        style.legend_below(fig, [
            style.swatch(COLOUR["pass2"], "chosen", "*", None, markersize=11),
            *[style.swatch(_STATES[k], head[k].lower(), "o", None) for k in F.STATES if (d.state == k).any()],
            style.swatch(style.INK, f"asked of the set: {float(asked.right):.0%}", dashes=(0, (5, 2))),
            style.swatch(style.INK, f"and {asked.rows} rows", dashes=(0, (1, 2)))
        ],
                           cols=4)
        return fig
    return Exhibit(
        "language",
        "Every allowed rule, and what the search did with it",
        _scope(s, "again", np.asarray(s.left)),
        dict(states=t,
             best=b,
             rules=Table(f, [("rule", "Rule"), ("depth", "Conditions", "count"), ("support", "Rows", "count"), ("subscribers", "Subscribers", "count"),
                             ("precision", "Share", "share"), ("state", "State")])),
        draw=draw,
        shown=("states", "best"),
        notes=[
            f"The language has {f.attrs['language']:,} rules with one to three conditions over {len(s.X.columns)} bins. Allowed one by one: nothing refuses "
            "such a rule on these rows, neither what the search asks of a rule of its length nor the gates. Nothing else can come to the solver.",
            "Never made: no shorter rule of it was in the beam. Whether these rules would give a better set is not known. That needs another search, and none "
            "was made."
        ])


def limits(desk: Any, studies: Sequence[Study]) -> Exhibit:
    """What keeps Pass 2 from taking more rows, fold by fold, with the evidence for it. What nobody has looked at is said to be unknown."""
    out = []
    for s in studies:
        g, q, asked = desk.generated(s, "pass2"), next(x for x in s.searches if x.key == "pass2"), F.requirement(s.config, "pass2")
        f, y = F.language(s, g), s.y[s.left] == 1
        hit = B.matches([B.Rule(i, "pass2", N.parsed(r), 0.) for i, r in enumerate(f.rule)], s.X.loc[s.left]).any(axis=1) if len(f) else np.zeros(len(y), bool)
        found, state = int((hit & y).sum()), f.state.value_counts()
        ended = "best" if q.phase1 == B.PROVEN else "none" if q.empty else "silent" if q.phase1 != B.STOPPED else "solver"
        out.append(
            dict(fold=s.fold,
                 rows=q.rows,
                 right=_right("pass2", q.rows, q.subscribers),
                 floor=float(asked.right),
                 holds=listed(desk.sets(s, "pass2").binding(asked)) or "nothing",
                 ended=F.LIMITS[ended],
                 bound=q.bound,
                 allowed=len(f),
                 solver=int(state.get("universe", 0)),
                 cut=int(state.get("cut by the beam", 0)),
                 never=int(state.get("never made", 0)),
                 found=found,
                 most=int(found / float(asked.right)) if float(asked.right) else 0))
    t = Table(pd.DataFrame(out), [("fold", "Fold", "count"), ("rows", "Rows taken", "number"), ("right", "Subscribers", "share"), ("floor", "Asked", "share"),
                                  ("holds", "What holds it back"), ("ended", "How the search ended"), ("bound", "Bound", "number"),
                                  ("allowed", "Allowed rules", "count"), ("solver", "For the solver", "count"), ("cut", "Cut by the beam", "count"),
                                  ("never", "Never made", "count"), ("found", "Subscribers in reach", "count"), ("most", "So at most", "count")])
    return Exhibit(
        "limits",
        "What keeps Pass 2 from more rows",
        _all(studies, "three", "rows of Pass 2"),
        dict(folds=t),
        notes=[
            "What holds it back: without this requirement alone, another set of up to three rules of the same candidates takes more rows.",
            "Bound: no set of the candidates that this search had takes more rows. It says nothing about rules outside of them. What the rules would change "
            "that were cut or "
            "never made is unknown, and only another search can tell.",
            "Subscribers in reach are matched by some allowed rule of the whole language. A set that keeps its share cannot take more rows than So at most, "
            "whichever rules "
            "it has. That holds without a solver, and no set has to come near it."
        ])


def arbiter_frontier(kept: Z.Archive) -> Exhibit:
    """PR 48's frontier for the arbiter: how many rows Pass 2 could take as the share that is asked falls. Another system, on other rows."""
    out, reg = [], []
    for f in kept.frontier["folds"]:
        reg.append(
            dict(fold=f["fold"],
                 rows=f["pass2_rows"],
                 allowed=len(f["rules"]),
                 registered=f["registered"],
                 r1=f["r1"]["status"],
                 r1_rows=f["r1"]["rows"],
                 r1_subscribers=f["r1"]["subscribers"]))
        out += [
            dict(fold=f["fold"],
                 asked=e["p_union"],
                 least=e["s_union"],
                 status=e["status"],
                 rows=np.nan if e["rows"] is None else float(e["rows"]),
                 subscribers=np.nan if e["subscribers"] is None else float(e["subscribers"])) for e in f["loose"]
        ]
    said = {"optimal": "proved", "feasible": "a set, not proved", "infeasible": "proved: no set", "unresolved": "no answer in time"}
    r = pd.DataFrame(reg)
    r["registered"], r["r1"] = r.registered.map(said), r.r1.map(said)
    t = Table(r, [("fold", "Fold", "count"), ("rows", "Rows of Pass 2", "count"), ("allowed", "Allowed rules", "count"),
                  ("registered", "33% and 75 rows asked"), ("r1", "20% and 50 rows asked (R-1)"), ("r1_rows", "Rows", "count"),
                  ("r1_subscribers", "Subscribers", "count")])
    curve = pd.DataFrame(out, columns=["fold", "asked", "least", "status", "rows", "subscribers"])

    def draw(frames):
        d = frames["curve"]
        fig, ax = style.canvas(2.9)
        shades = ("#0e3d7e", "#257de0", "#6aa9ee", "#1f9e8c", "#8c8c8c")
        for k, colour in zip(sorted(d.fold.unique()), shades):
            q = d[(d.fold == k) & d.rows.notna()].sort_values("asked")
            ax.plot(q.asked, q.rows, "-", color=colour, lw=1.5)
            for state, fill in (("optimal", colour), ("feasible", "white")):
                m = q.status == state
                ax.plot(q.asked[m], q.rows[m], "o", mec=colour, mfc=fill, ms=6)
        ax.invert_xaxis(), style.percent(ax.xaxis), style.counts(ax.yaxis), ax.set_ylim(0, None)
        style.axis(ax, "Share of subscribers that is asked of the set (looser to the right)", "Rows that Pass 2 takes")
        style.legend_below(fig, [
            *[style.swatch(c, f"fold {k}") for k, c in zip(sorted(d.fold.unique()), shades)],
            style.swatch(style.INK, "proved", "o", None),
            style.swatch(style.INK, "a set, not proved", "o", None, markerfacecolor="white")
        ],
                           cols=4)
        return fig
    many = len(curve) and curve.rows.notna().any()
    none = [f"fold {e.fold} at {e.asked:.0%} ({said[e.status].removeprefix('proved: ')})" for e in curve.itertuples() if e.rows != e.rows]
    asked = [f"{least:,} at {listed([f'{v:.0%}' for v in sorted(set(g.asked), reverse=True)])}" for least, g in curve.groupby("least", sort=True)]
    return Exhibit(
        "arbiter.frontier",
        "Another system: PR 48's frontier for its arbiter",
        Scope("GLASS-A0 (PR 48 arbiter)", "rows of Pass 2 in all 5 folds, each fold by itself", WAYS["recorded"],
              "synthetic" if kept.synthetic else "a record of PR 48. It qualified nothing"),
        dict(folds=t, curve=Table(curve)),
        draw=draw if many else None,
        shown=("folds", ),
        notes=[
            "These rows are what an EBM left open, with about 7 subscribers in 100. The corrected cascade has about 12 in 100 on more than twice as many "
            "rows. So this frontier says "
            "nothing about what Pass 2 of the corrected cascade can reach, and no share, no rule and no proof may be taken from here to there.",
            "A point without a proof is a lower bound." + (f" {len(none)} points have no set: {listed(none)}." if none else "") +
            (f" The rows that a set has to have at least: {listed(asked)}." if asked else "")
        ])


def complete(kept: Z.Archive) -> Exhibit:
    """Three answers that PR 48 has for R-1, which are not the same thing: the best set of all allowed rules, the best set of those that its search makes, and
    what the run chose on rows of its own and locked."""
    run, out = kept.run("R-1"), []
    said = {"optimal": "proved", "feasible": "not proved", "infeasible": "no set", "unresolved": "no answer"}
    for f in kept.frontier["folds"]:
        k = f["fold"]
        lock, e, made = run.lock(k), run.fits[k]["record"]["evidence"], kept.replayed.get(k)
        out.append(
            dict(fold=k,
                 rows=f["pass2_rows"],
                 all_rows=f["r1"]["rows"],
                 all_found=f["r1"]["subscribers"],
                 all_said=said[f["r1"]["status"]],
                 made_rows=made[3] if made else np.nan,
                 made_found=made[4] if made else np.nan,
                 own=e["remainder"]["rows"],
                 locked_rows=e["counts"]["pass2"]["routed_rows"],
                 locked_found=e["counts"]["pass2"]["routed_positives"],
                 candidate=lock["candidate"] or "none",
                 status=lock["status"]))
    t = Table(pd.DataFrame(out), [("fold", "Fold", "count"), ("rows", "Rows of GLASS-A0's Pass 2", "count"), ("all_rows", "All allowed rules: rows", "number"),
                                  ("all_found", "subscribers", "number"), ("all_said", "The best?"), ("made_rows", "Rules its search makes: rows", "number"),
                                  ("made_found", "subscribers ", "number"), ("own", "Rows of R-1's own Pass 2", "count"),
                                  ("locked_rows", "Its run chose: rows", "count"), ("locked_found", "subscribers  ", "count"), ("candidate", "Locked"),
                                  ("status", "Status")])
    return Exhibit(
        "complete",
        "What was possible for R-1, and what was locked",
        Scope("R-1 (PR 48 arbiter)", "rows of Pass 2 in all 5 folds, each fold by itself", WAYS["recorded"],
              _standing("synthetic" if kept.synthetic else "a record of PR 48. It qualified nothing")),
        dict(folds=t),
        notes=[
            "The first two answers are on the rows that GLASS-A0's Pass 1 left, and can be compared. R-1 asks less of Pass 1, so its own Pass 2 has other "
            "rows. What it took "
            "there says nothing about how good its search was.",
            "Locked is what may act on outer rows. PR 48 chose it on fitting rows by the measures of the whole system, and not by the size of a set."
        ])


def arbiter_interplay(kept: Z.Archive) -> Exhibit:
    """What PR 48's frontier says about both passes of its arbiter: how many rows Pass 1 takes at each level, and what Pass 2 could take at best with
    GLASS-A0's Pass 1 before it, and with none."""
    out, levels = [], []
    said = {"optimal": "proved", "feasible": "not proved", "infeasible": "no set", "unresolved": "no answer"}
    for f in kept.frontier["folds"]:
        n = f["no_pass1"]
        out.append(
            dict(fold=f["fold"],
                 rows=f["r1"]["rows"],
                 found=f["r1"]["subscribers"],
                 said=said[f["r1"]["status"]],
                 rows_without=n["rows"],
                 found_without=n["subscribers"],
                 said_without=said[n["status"]]))
        levels += [
            dict(fold=f["fold"], level=p["level"], rows=p["pass1_rows"], right=np.nan if p["pass1_npv"] is None else p["pass1_npv"]) for p in f["pass1"]
        ]
    both = [o["found_without"] - o["found"] for o in out if o["said"] == o["said_without"] == "proved"]
    t = Table(pd.DataFrame(out), [("fold", "Fold", "count"), ("rows", "Pass 2 after GLASS-A0's Pass 1: rows", "number"), ("found", "subscribers", "number"),
                                  ("said", "The best?"), ("rows_without", "Without any Pass 1: rows", "number"), ("found_without", "subscribers ", "number"),
                                  ("said_without", "The best? ")])
    u = Table(pd.DataFrame(levels), [("fold", "Fold", "count"), ("level", "Pass 1 asks"), ("rows", "It takes", "count"), ("right", "Non-subscribers", "part")])
    return Exhibit(
        "arbiter.interplay",
        "PR 48 on its own rows: does a smaller Pass 1 help Pass 2?",
        Scope("GLASS-A0 (PR 48 arbiter)", "open rows of all 5 folds, each fold by itself, under the requirements of R-1 for Pass 2", WAYS["recorded"],
              _standing("synthetic" if kept.synthetic else "a record of PR 48. It qualified nothing")),
        dict(folds=t, levels=u),
        shown=("folds", ),
        notes=[
            f"The end of the road for that system. In the {len(both)} folds where both answers are proved, Pass 2 would find {min(both, default=0):+} to "
            f"{max(both, default=0):+} subscribers if no Pass 1 took anything away.",
            "The Pass 1 of the corrected cascade learns on all fitting rows and takes far more of them. So this is no answer for the corrected cascade."
        ])


# =========================================================================== 10: both passes together
def together(run: Any, studies: Sequence[Study], fold: int) -> Exhibit:
    """All fitting rows of a fold on their way through both passes: as the final router sends them, and as PR 47's cross-fit did, where each row was sent by a
    router that had never seen it."""
    out = []
    for s in studies:
        f = Tr.routes(s.rules, s.X, s.y)
        out += [dict(fold=s.fold, by="the final router", **r) for r in f.to_dict("records")]
        table = run.alone(s.fold).load(f"outer_{s.fold}.glass_crossfit") if run.accepted else None
        if table is not None:
            d = table.decision if hasattr(table, "decision") else table["decision"]
            route = pd.Series(np.asarray(d).astype(str), index=getattr(table, "index", None))
            route = route.loc[s.X.index].to_numpy() if route.index.isin(s.X.index).all() and len(route) == len(s.X) else None
            if route is not None:
                out += [
                    dict(fold=s.fold, by="routers that had not seen the row", route=r, rows=int((route == r).sum()), subscribers=int(s.y[route == r].sum()))
                    for r in (*B.PASSES, "uncertain")
                ]
    f = pd.DataFrame(out)
    whole = f.groupby(["fold", "by"]).subscribers.transform("sum")
    f["rate"], f["share"] = f.subscribers / f.rows.where(f.rows > 0), f.subscribers / whole
    f["name"] = f.route.map(dict(B.NAMES, uncertain="Uncertain"))
    t = Table(f, [("fold", "Fold", "count"), ("by", "Sent by"), ("name", "Route"), ("rows", "Rows", "count"), ("subscribers", "Subscribers", "count"),
                  ("rate", "Share of them", "share"), ("share", "Of all subscribers", "share")])
    s = next(x for x in studies if x.fold == fold)

    def draw(frames):
        d = frames["routes"]
        names = list(dict.fromkeys(d.by))
        fig, (a, b) = style.canvas(3., 1, 2)
        folds = sorted(d.fold.unique())
        for j, by in enumerate(names):
            for i, k in enumerate(folds):
                q, at = d[(d.by == by) & (d.fold == k)].set_index("route"), i + (j - (len(names) - 1) / 2) * .38
                x = 0
                for r in (*B.PASSES, "uncertain"):
                    v = q.rows[r] / q.rows.sum()
                    a.barh(at, v, .34, left=x, color=style.ROUTES[r], edgecolor="white", linewidth=1.2, hatch="////" if j else None)
                    x += v
                b.plot([q.rate["pass2"]], [at], "D", color=COLOUR["pass2"], mfc=COLOUR["pass2"] if not j else "white", ms=6)
                b.plot([q.rate["pass1"]], [at], "s", color=COLOUR["pass1"], mfc=COLOUR["pass1"] if not j else "white", ms=6)
        for ax in (a, b):
            ax.set_yticks(range(len(folds)), [f"Fold {k}" for k in folds] if ax is a else []), ax.invert_yaxis(), style.percent(ax.xaxis)
        a.set_xlim(0, 1), b.set_xlim(0, None)
        style.axis(a, "Share of the fitting rows", "", "Where the rows go", ""), style.axis(b, "Share of subscribers on the route", "", "Who is there", "x")
        style.legend_below(fig, [
            *[style.swatch(style.ROUTES[r], style.ROUTE_NAMES[r], dashes=None) for r in (*B.PASSES, "uncertain")],
            style.swatch(style.INK, "full: the final router", "D", None),
            style.swatch(style.INK, "open, hatched: had not seen the row", "D", None, markerfacecolor="white")
        ],
                           cols=3)
        return fig
    return Exhibit(
        "together",
        "Both passes, one after the other",
        _all(studies, "again"),
        dict(routes=t),
        draw=draw,
        notes=[
            "Every fitting row counts once: Pass 1 first, then Pass 2 on what this Pass 1 leaves. So these numbers differ from those of the rows that Pass 2 "
            "was chosen on.",
            "The final router was chosen on these rows. The other one is PR 47's cross-fit of the same settings, and is the fairer view of what the settings "
            "give.",
            "Uncertain is no abstention. Such a row goes on to Stages 3 and 4 like every other."
        ],
        shown=("routes", ))


def outer_counts(run: Any, studies: Sequence[Study]) -> Exhibit:
    """Where the rules of the corrected cascade send the outer rows, and how often each bin that they ask for holds there. No label is read."""
    out, bins_ = [], []
    for s in studies:
        fold, fit = run._opened(s.fold), s.fit
        X = fit.engineer.transform(fold.X)[list(s.X)]
        step = np.array([r.step for r in s.rules] + ["uncertain"])[B.routed(s.rules, B.matches(s.rules, X))]
        own = np.array([r.step for r in s.rules] + ["uncertain"])[B.routed(s.rules, s.matched)]
        out += [
            dict(fold=s.fold,
                 route=dict(B.NAMES, uncertain="Uncertain")[r],
                 outer=int((step == r).sum()),
                 outer_share=float((step == r).mean()),
                 fitting_share=float((own == r).mean())) for r in (*B.PASSES, "uncertain")
        ]
        for c in sorted({c for r in s.rules for c, _ in r.conditions}):
            bins_.append(dict(fold=s.fold, bin=c, fitting=float(s.X[c].mean()), outer=float(X[c].mean())))
    q = pd.DataFrame(bins_)
    q["difference"] = q.outer - q.fitting
    far = q.reindex(q.difference.abs().sort_values(ascending=False, kind="stable").index).head(8).reset_index(drop=True)
    return Exhibit(
        "outer.counts",
        "The same rules on the rows that the fold kept out",
        Scope(f"{studies[0].baseline} ({CORRECTED})", "outer rows, each fold by itself", WAYS["again"], _standing(studies[0].standing)),
        dict(routes=Table(pd.DataFrame(out), [("fold", "Fold", "count"), ("route", "Route"), ("outer", "Outer rows", "count"),
                                              ("outer_share", "Share", "share"), ("fitting_share", "Share of the fitting rows", "share")]),
             bins=Table(far, [("fold", "Fold", "count"), ("bin", "Bin"), ("fitting", "Holds on fitting rows", "share"),
                              ("outer", "Holds on outer rows", "share"), ("difference", "Difference", "signed")], "The bins of these rules that differ most"),
             all=Table(q)),
        shown=("routes", "bins"),
        notes=[
            "No label of an outer row is read here, and nothing on this page may choose a setting. How often the rules are right there is in the GLASS "
            "notebook, Section 06."
        ])


def edges(o: R.Outer, name: str, standing: str) -> Exhibit:
    """Where the edges of the score predicates lie among the outer scores of the open rows."""
    f, r = o.edges.assign(inclusive=_yes(o.edges.inclusive)), o.rules
    lost = r[r.never != ""]
    t = Table(f, [("fold", "Fold", "count"), ("score", "Score"), ("edge", "Edge"), ("value", "Value", "score"),
                  ("next_below", "Next score at or below", "score"), ("next_above", "Next score above", "score"), ("at_or_below", "Rows at or below", "count"),
                  ("above", "Rows above", "count"), ("equal", "Exactly on it", "count"), ("steps", "Different scores", "count"),
                  ("inclusive", "The edge belongs below")])
    u = Table(r, [("fold", "Fold", "count"), ("step", "Pass"), ("rule", "Rule"), ("open_rows", "Open rows", "count"), ("matches", "Matches", "count"),
                  ("rarest", "Rarest condition"), ("rarest_rows", "Holds on", "count")], "The rules on the open outer rows")
    return Exhibit(
        f"edges.{name}",
        f"Score predicates of {name} on outer scores",
        Scope(f"{name} (PR 48 arbiter)", "outer rows that the EBM filter leaves open, each fold by itself", WAYS["again"], _standing(standing)),
        dict(edges=t, rules=u),
        notes=[
            "The edges are thirds of the cross-fitted scores of the open fitting rows. The outer scores come from another model, whose calibration has steps "
            "of its own. Between two "
            "steps there is no score at all, so a predicate can be empty.",
            (f"{len(lost)} of the {len(r)} rules can never match an open outer row: " + "; ".join(f"fold {x.fold}, {x.never} holds on none"
                                                                                                  for x in lost.itertuples()) +
             ".") if len(lost) else "Every condition of every rule holds on some open outer row.",
            "The corrected cascade has no score predicates. Its rules ask only for bins of raw features."
        ])


def replayed(lines: pd.DataFrame, name: str, standing: str, title: str = "") -> Exhibit:
    """How a run of PR 48 compares when it is made again."""
    k = R.summed(lines)
    said = lines.assign(holds=_yes(lines.holds), exact=_yes(lines.exact))
    off = said[~lines.holds].reset_index(drop=True)
    t = Table(k, [("part", "Part"), ("compared", "Compared", "count"), ("agree", "Agree", "count"), ("may_differ", "Differ by ties", "count"),
                  ("contradict", "Contradict", "count")])
    shown = Table(off, [("fold", "Fold", "number"), ("part", "Part"), ("what", "What"), ("recorded", "Recorded"), ("found", "Found"),
                        ("exact", "Has to agree")], "What differs")
    every = Table(said, [("fold", "Fold", "number"), ("part", "Part"), ("what", "What"), ("recorded", "Recorded"), ("found", "Found"), ("holds", "Holds")])
    return Exhibit(
        f"replay.{name}",
        title or f"{name} once more",
        Scope(f"{name} (PR 48 arbiter)", "fitting and outer rows of all 5 folds, each fold by itself", WAYS["again"], _standing(standing)),
        dict(summary=t, differences=shown, lines=every),
        shown=("summary", *(["differences"] if len(off) else [])),
        notes=[
            "No model was fitted, no solver ran, and no outer label was read. That the sets are the best ones is PR 48's proof. It is recorded, and not "
            "repeated.",
            "A tie: rules with the same score at the edge of the beam. PR 48's forests ordered them, and they are not kept."
        ])


def measures(kept: Z.Archive) -> Exhibit:
    """What PR 48's evaluation recorded for its arbiters on the outer rows."""
    f = R.measures(kept)
    t = Table(f, [("configuration", "Configuration"), ("issued", "Decided", "count"), ("coverage", "Coverage", "share"), ("precision", "Precision", "share"),
                  ("npv", "NPV", "share"), ("effective_recall", "Effective recall", "share"), ("pass1_rows", "Pass 1", "count"),
                  ("pass1_leaked", "Subscribers lost", "count"), ("pass2_rows", "Pass 2", "count"), ("pass2_found", "Subscribers found", "count"),
                  ("pass2_precision", "Precision ", "share")])
    return Exhibit(
        "measures.arbiter",
        "What PR 48 measured",
        Scope("GLASS-A0, G-1 and R-1 (PR 48 arbiter)", "the 32,033 common outer rows", WAYS["recorded"],
              "descriptive development evidence. Nothing qualified"),
        dict(measures=t),
        notes=[
            "Arithmetic on PR 48's recorded counts. These are selective systems that leave rows undecided, so their measures cannot be put beside those of "
            "the corrected cascade, which "
            "calls every row."
        ])


# =========================================================================== 11: trials
def outcome(o: Tr.Outcome) -> Exhibit:
    """What a trial gave: how each search was answered and how it ended, the sets, which rows came to Pass 2 and which went, and Pass 2 counted in three steps.
    Where a search has no set there is no router, and nothing is counted behind it (``trials.ENDINGS``)."""
    s = o.study
    f = pd.DataFrame([
        dict(search=c.name,
             way=c.way,
             ended=c.ended,
             rules=len(c.rules) if c.there else np.nan,
             rows=c.rows if c.there else np.nan,
             subscribers=c.subscribers if c.there else np.nan,
             right=_right(c.step, c.rows, c.subscribers),
             before=next(q.rows for q in s.searches if q.key == c.key),
             said=c.said) for c in o.searches
    ])
    tables = dict(searches=Table(f, [("search", "Search"), ("way", "Answered by"), ("ended", "Ended with"), ("rules", "Rules", "number"),
                                     ("before", "Rows before", "number"), ("rows", "Rows now", "number"), ("subscribers", "Subscribers", "number"),
                                     ("right", "Right", "part"), ("said", "What is known")], "The searches"))
    if o.left is not None:
        m = o.moved()
        q = pd.DataFrame([dict(what=n, rows=m[n], subscribers=m[f"{n}_subscribers"]) for n in ("stay", "added", "removed")])
        q["share"] = q.subscribers / q.rows.where(q.rows > 0)
        tables["moved"] = Table(q, [("what", "Rows that"), ("rows", "Rows", "count"), ("subscribers", "Subscribers", "count"),
                                    ("share", "Share", "part")], "The rows of Pass 2, against those before")
        p = o.steps()
        p["rate"], p["share"], p["finds"] = p.of_subscribers / p.of, p.subscribers / p.rows.where(p.rows > 0), p.subscribers / int(s.y.sum())
        tables["steps"] = Table(p, [("what", "Pass 2 with"), ("of", "Its rows", "count"), ("of_subscribers", "Subscribers", "count"),
                                    ("rate", "Share", "share"), ("rows", "Takes", "count"), ("subscribers", "Subscribers there", "count"),
                                    ("share", "Share ", "part"), ("finds", "Of all subscribers", "share")], "Pass 2, one change after the other")
    if o.whole:
        a, b = Tr.routes(s.rules, s.X, s.y), o.routes()
        r = pd.DataFrame(
            dict(route=[dict(B.NAMES, uncertain="Uncertain")[x] for x in a.route],
                 rows_before=a.rows,
                 rows=b.rows,
                 subscribers_before=a.subscribers,
                 subscribers=b.subscribers))
        tables["routes"] = Table(r, [("route", "Route"), ("rows_before", "Rows before", "count"), ("rows", "Rows now", "count"),
                                     ("subscribers_before", "Subscribers before", "count"),
                                     ("subscribers", "Subscribers now", "count")], "All fitting rows, through both passes")
    tables["rules"] = Table(pd.DataFrame([dict(step=B.NAMES[x.step], rule=x.says, right=x.right) for x in o.rules], columns=["step", "rule", "right"]),
                            [("step", "Pass"), ("rule", "Rule"), ("right", "Right on its rows", "share")], "The rules now")
    changed = [(n, getattr(s.config, n), getattr(o.router, n)) for n in Tr.changed_of(s.config, o.router) if n not in Tr.UNREAD]
    way = "solver" if o.way == Tr.SOLVER and any(c.way == Tr.SOLVER for c in o.searches) else "three" if any(c.way == Tr.UP_TO_THREE
                                                                                                             for c in o.searches) else "again"
    return Exhibit(
        "outcome",
        "Trial: " + (listed([f"{n} = {short(v)} instead of {short(a)}" for n, a, v in changed]) or "nothing changed"),
        _scope(s, way),
        tables,
        notes=[*_no_router(o), *([] if o.left is None else [
            "Pass 2 has other rows than before. What it takes now differs for two reasons, and the table of the three steps keeps them apart: the rows, and "
            "the new choice."
            if not o.same_rows else "Pass 2 has the same rows as before, so the difference comes from the setting alone."]),
               IN_SAMPLE + ". A trial is no fitted router and no result of the cascade."])


def _no_router(o: Tr.Outcome) -> List[str]:
    """What has to stand first where a trial gives no router, and what may still be open."""
    if o.whole:
        return []
    known = all(c.ended == Tr.IMPOSSIBLE for c in o.failed)
    out = [f"{o.why[0].upper()}{o.why[1:]}. " + ("PR 37's fit would stop there." if known else "Nothing is proved: another search may still find a set.")]
    if o.left is None:
        out.append("So Pass 2 has no rows and was not searched. PR 47's recovery rule R2 would let all rows go on. It is registered for named steps of its "
                   "own run, and a trial does not use it.")
    return out


def compare(one: Tr.Outcome, other: Tr.Outcome) -> Exhibit:
    """Two trials on the same fold side by side. Trials on other rows are refused. A trial without a router has dashes where nothing was found."""
    same_rows(one.study, other.study, "A comparison of two trials")
    out = []
    for n, o in (("first", one), ("second", other)):
        s, p1, p2 = o.study, o.search("pass1"), o.search("pass2")
        r, gone = o.routes().set_index("route") if o.whole else None, o.left is None
        changed = listed([f"{k} = {short(getattr(o.router, k))}" for k in Tr.changed_of(s.config, o.router) if k not in Tr.UNREAD]) or "the baseline"
        out.append(
            dict(trial=n,
                 changed=changed,
                 router="yes" if o.whole else "no",
                 lost=p1.subscribers if p1.there else np.nan,
                 leaves=np.nan if gone else int(o.left.sum()),
                 rate=np.nan if gone else float(s.y[o.left].mean()),
                 takes=p2.rows if o.whole else np.nan,
                 share=_right("pass2", p2.rows, p2.subscribers) if o.whole else np.nan,
                 finds=p2.subscribers / int(s.y.sum()) if o.whole else np.nan,
                 uncertain=int(r.rows["uncertain"]) if o.whole else np.nan,
                 rows="none" if gone else hashlib_of(o.left)))
    f = pd.DataFrame(out)
    t = Table(f, [("trial", "Trial"), ("changed", "Settings"), ("router", "Gives a router"), ("lost", "Lost by Pass 1", "number"),
                  ("leaves", "Rows of Pass 2", "number"), ("rate", "Share", "part"), ("takes", "Pass 2 takes", "number"), ("share", "Share ", "part"),
                  ("finds", "Of all subscribers", "part"), ("uncertain", "Uncertain rows", "number")])
    equal, whole = f.rows.nunique() == 1, one.whole and other.whole
    missing = [f"The {n} trial: {o.why}." for n, o in (("first", one), ("second", other)) if not o.whole]
    return Exhibit(
        "compare",
        "Two trials side by side",
        _scope(one.study, "again"),
        dict(trials=t),
        notes=[
            *missing, "So the two cannot be compared. What stands in one line alone is no advantage of that trial." if not whole else
            "Pass 2 has the same rows in both, so they can be compared line by line." if equal else
            "Pass 2 has different rows in the two trials. Its share and what it takes are about different groups of customers. Only the columns that count "
            "all fitting rows can be "
            "compared: what Pass 1 loses, what Pass 2 finds of all subscribers, and the uncertain rows.",
            "No winner is named. A choice between settings needs rows that neither was "
            "chosen on."
        ])


def hashlib_of(left: np.ndarray) -> str:
    import hashlib
    return hashlib.sha256(np.packbits(left).tobytes()).hexdigest()[:12]


# =========================================================================== 12: what it took
def spent(desk: Any) -> Exhibit:
    """What this session has made: lists of candidates and runs of the solver, and the fits of all attempts in its experiment folder. Only the seconds may
    differ between two runs."""
    done, attempts = list(desk.memory.values()), desk.lab.folder.attempts()
    solved = [d for d in done if d.result.chosen is not None]
    rows = [("Lists of candidates made", len(done), sum(d.seconds for d in done if d.result.chosen is None)),
            ("Searches of the solver", sum(not d.reused for d in solved), sum(d.seconds for d in solved if not d.reused)),
            ("Searches read from the folder", sum(d.reused for d in solved), 0.),
            ("Models fitted, by the attempts in the folder", sum(sum(a.tally()["fits"].values()) for a in attempts), float(
                sum((a.end or {}).get("seconds") or 0. for a in attempts)))]
    t = Table(pd.DataFrame(rows, columns=["what", "count", "seconds"]), [("what", "Work"), ("count", "Count", "count"), ("seconds", "Time", "time")], "",
              ("seconds", ))
    return Exhibit("spent", "What this session has made", Scope("This session", "", "counted now", ""), dict(work=t), notes=[
        "The time adds up over all processes, so several at once take less. Nothing here fits a model. An experiment does, and its attempts are counted."])


def unanswered() -> Exhibit:
    """What this notebook cannot say, line by line, with what it would take."""
    rows = [("Whether other candidates would give a larger set", "a new search of the solver on the enlarged list", "confirmed by you, up to 10 min each"), (
        "The router that another setting gives", "a fit, because a forest orders the bins", "about 40 min for one router"), (
            "How good another setting is on new rows", "a complete cross-fit with that setting and an evaluation", "hours, and Commit 6"), (
                "What another Pass 1 does to PR 48's arbiter", "features of its inner folds, which the extraction does not hold", "a fit of that arbiter"), (
                    "Why a cut or missing rule would matter", "a search that has it among its candidates", "unknown until then")]
    t = Table(pd.DataFrame(rows, columns=["what", "needs", "cost"]), [("what", "Open question"), ("needs", "What it needs"), ("cost", "What it takes")])
    return Exhibit("limitations", "What this notebook cannot say", Scope("The router of GLASS", "", "none. These are words", ""), dict(questions=t))
