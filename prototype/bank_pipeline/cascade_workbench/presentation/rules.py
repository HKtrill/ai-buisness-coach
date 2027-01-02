"""The exhibits about the router of GLASS: its rules where they were chosen and where they are used, what the solver has proved about them, what PR 47 had to
recover, and the rules one by one for a customer. The counting is in ``rulebook``, with the words that are used here.

Two groups of rows are kept apart in every table. ``rulebook`` is about the **fitting side**: the rows on which the rules were chosen, from the evidence that
PR 47 stored with the router. No label is read for it, because the router carries its own counts. ``rules_outer`` is about the **outer rows**, which the router
has not seen. Where their labels may be used it says how often the rules are right there."""
from __future__ import annotations

from functools import partial
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from .. import rulebook as B
from ..views import counted, listed
from . import measures as D
from . import panels, style
from .evidence import MODES, STORED, TRAINING
from .exhibit import Exhibit, Scope, Table, need
from .inputs import FEATURES, bins

RIGHT = "Right: did not subscribe in Pass 1 (NPV), subscribed in Pass 2 (precision)."
CAUGHT = "The share of all subscribers that a rule or a pass has is leakage in Pass 1, and recall in Pass 2."
ORDER = (
    "The first rule that matches takes the row, and Pass 2 is asked only about rows that Pass 1 leaves. A row that no rule matches is uncertain. The "
    "conditions of a rule have no order. They are sorted here.")
THREE = (
    "Matches: rows on which all conditions hold. Takes: rows that no earlier rule of the pass matches. Alone: rows that no other rule of the pass matches. "
    "Only what the rules take adds up.")
PHASES = B.PHASES
COLOURS = MappingProxyType(dict(pass1=style.ROUTES["pass1"], pass2=style.ROUTES["pass2"]))


# =========================================================================== what is known about the choice of the rules
def proofs(source: Any) -> Dict[int, B.Proof]:
    """What the solver has proved about the router of each fold behind some rows: a run (``replay.Replay``) or ``Evidence``. A router that is open says it
    itself. For one of the accepted run that is not, PR 47's seal says it, which a fresh clone has."""
    if hasattr(source, "models"):
        return {k: B.proof(source.models(k)[1]) for k in source.folds}
    if source.proofs is not None:
        return dict(source.proofs)
    own = lambda k: source.x is not None and f"outer_{k}.glass_router" in source.x.blueprint.actions
    return {k: B.proof(source.x.load(f"outer_{k}.glass_router", "router")) if own(k) else B.sealed_proof(f"outer_{k}") for k in source.folds}


def said(found: Mapping[int, B.Proof]) -> str:
    """The proofs of some folds in a few sentences: which folds have none, and how far each of the two phases came, by its own measure."""
    if len(found) == 1:
        (k, p), = found.items()
        return f"The router of fold {k}. {p.text}."
    lost, blank, out = [k for k, p in found.items() if p.phases and not p.optimal], [k for k, p in found.items() if not p.phases], []
    if not lost and not blank:
        return "The solver has proved the rules of every fold optimal."
    if lost:
        out.append(f"The rules are not proved optimal in {'any fold' if len(lost) == len(found) else 'fold ' + listed(lost)}.")
        out += [f"{one}." for one in _far([found[k] for k in lost])]
        for status in dict.fromkeys(found[k].status for k in lost):
            at = [k for k in lost if found[k].status == status]
            out.append(f"The fit of {'each' if len(at) == len(lost) > 1 else 'fold ' + listed(at)} {B.accepted(status)}.")
    if blank:
        out.append(f"How the rules of fold {listed(blank)} were chosen is not recorded, and neither is a gap.")
    return " ".join(out)


def _far(lost: Sequence[B.Proof]) -> List[str]:
    """How far the solver came in these routers. Phase 1 and phase 2 have objectives of their own, so neither speaks for the other, and a pass that takes the
    most rows is not thereby proved optimal. Where only PR 47's seal speaks, nobody can tell the phases apart, and that is said."""
    known, out = [p for p in lost if p.main is not None], []
    if known:
        main, inner = ([B.together(getattr(p, part)[i] for p in known) for i in (0, 1)] for part in ("main", "inner"))
        out += [f"{name}: " + (f"not proved in {x.many} {'pass' if x.many == 1 else 'passes'}, {x.said}" if x.many else "proved in both passes") for name, x in
                zip(PHASES, main)]
        if inner[0].many or inner[1].many:
            out.append("The searches for the fitting rows of Pass 2 are not all proved either. " + ". ".join(
                f"{name}: {x.said}" for name, x in zip(PHASES, inner)))
    if len(known) < len(lost):
        gaps = [p.gap for p in lost if p.main is None and p.gap == p.gap]
        out.append(B.sealed_gap(max(gaps, default=B.NAN)))
    return out


def brief(p: B.Proof) -> str:
    """The state of one router for a cell of a table."""
    return "proved optimal" if p.optimal else f"not proved optimal. {_capital(B.unproved(p))}" if p.phases else "not recorded"


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def short(source: Any) -> str:
    """The same for one line of a summary: the largest solver gap of each phase, or that there is none. The sentences of ``said`` are one step away."""
    found = proofs(source)
    lost, blank = [p for p in found.values() if p.phases and not p.optimal], sum(not p.phases for p in found.values())
    if not lost and not blank:
        return "First match wins. Proved optimal by the solver"
    at, out = lambda n: f" in {n} of {len(found)} folds" * (len(found) > 1), []
    if lost:
        out.append("Not proved optimal" + at(len(lost)))
        known, sealed = [p for p in lost if p.main is not None], [p.gap for p in lost if p.main is None]
        if known:
            main, inner = ([B.together(getattr(p, part)[i] for p in known) for i in (0, 1)] for part in ("main", "inner"))
            outer, within = (any(x.many for x in some) for some in (main, inner))
            some = main if outer else inner
            out.append(f"Gap{'' if outer else ', inner searches'}: rows {_gap(some, 0)}, equal sets {_gap(some, 1)}" + ". Inner searches too" * (
                outer and within))
        if sealed:
            gaps = [g for g in sealed if g == g]
            out.append(f"Gap up to {max(gaps):.1%}, phase unknown" if gaps else "No gap recorded")
    if blank:
        out.append(f"Their choice is not recorded{at(blank)}, and neither is a gap")
    return ". ".join(out)


def _gap(some: Sequence[B.Left], i: int) -> str:
    """The largest gap of one phase in as few words as possible."""
    x = some[i]
    known = [f"{x.gap:.1%}"] * (x.gap == x.gap) + ["none recorded"] * bool(x.silent)
    return " or ".join(known) if x.many else "proved"


def solved(source: Any) -> List[str]:
    """The same as a note. Every exhibit that shows a router or its routes has it, so that nobody takes a set of rules for the best one by mistake."""
    return [said(proofs(source))]


# =========================================================================== the fitting side
def _whole(value: float, what: str) -> int:
    need(abs(value - round(value)) < 1e-6, f"{what} is no whole number of rows, so the rule was not counted on these rows")
    return int(round(value))


def rulebook(run, fold: int) -> Exhibit:
    """The rules of a fold on the rows they were chosen on: what each one matches, takes and gets right, how the passes meet their requirements, and what the
    solver has proved. The counts are made again from the stored bins, and have to be those that PR 47 recorded."""
    fit = run.models(fold)[1]
    need(run.arm == "glass", "the router of OPAQUE has two forests and no rules. router() shows them")
    need(fit.bins is not None, "this router was stored without the rows it was chosen on")
    return _rulebook(fit, f"GLASS, Stage 2: the rules of fold {fold} where they were chosen", Scope(
        run.config.title, f"router of outer_{fold}, on its fitting rows", MODES[STORED] if run.accepted else MODES[TRAINING], run.scope().standing))


def _rulebook(fit: Any, title: str, scope: Scope) -> Exhibit:
    found, at, two = B.rules(fit.router), B.populations(fit), B.pass2_population(fit)
    matched, evidence, config = B.matches(found, fit.bins), fit.evidence, fit.router.config
    each, unions = B.counted(found, matched, at), B.unions(found, matched, at)
    searches, passes, lines = {s.key: s for s in B.searches(fit)}, [], []
    # PR 37 counts the subscribers of either pass against all of the fitting rows, and Pass 1 was chosen on all of them
    whole = searches["pass1"].of_subscribers if "pass1" in searches else D.NAN
    of_all = lambda n: D.ratio(n, whole) if whole == whole else None
    for r, c in zip(found, each.itertuples()):
        good = _whole(r.right * c.matches, f"what rule {r.number} gets right") if c.matches == c.matches else D.NAN
        subscribers = good if r.step == "pass2" else c.matches - good
        lines.append(
            dict(number=r.number, step=B.NAMES[r.step], says=r.says, leans=r.leans, matches=c.matches, share=D.ratio(
                c.matches, c.of), takes=c.takes, alone=c.alone, good=good, subscribers=subscribers, caught=of_all(subscribers), right=r.right if good != good
                 else D.ratio(good, c.matches), least=float(config.min_precision_not_subscribe if r.step == "pass1" else config.min_precision_subscribe)))
    for u in unions.itertuples():
        s, report = searches.get(u.step), (evidence.get("selection_reports") or {}).get(u.step) or {}
        need(s is None or s.rows != s.rows or u.rows != u.rows or int(s.rows) == u.rows,
             f"the rules of {B.NAMES[u.step]} match {u.rows:,} fitting rows, and PR 47 recorded another "
             "number")
        subscribers = s.subscribers if s else D.NAN
        rows, of = (u.rows, u.of) if u.of == u.of else (s.rows, s.of) if s else (D.NAN, D.NAN)     # without the rows themselves, the counts on record
        good = subscribers if u.step == "pass2" else rows - subscribers
        cap = report.get("union_leakage_cap")
        passes.append(dict(
            step=B.NAMES[u.step], chosen_on=B.LEARNED[B.FULL] if u.step == "pass1" else two.learned_on, of=of, of_subscribers=s.of_subscribers if s else None,
            rules=u.rules, rows=rows, share=D.ratio(rows, of), twice=u.twice, right=D.ratio(good, rows) if s else None, least=_share(report.get(
                "union_ratio_floor")), support=report.get("union_support_floor"), subscribers=subscribers, caught=D.ratio(
                    subscribers, s.of_subscribers) if s else None,
            caught_of_all=of_all(subscribers), cap=cap))
    passes, check = pd.DataFrame(passes), D.Check()
    for step in B.PASSES:
        if at[step] is not None:
            check(f"what the rules of {B.NAMES[step]} take", each.takes[each.step == step], int(unions.rows[unions.step == step].iloc[0]))
    asked = [_asked(p) for p in passes.itertuples()]
    passes["asked"] = asked
    pairs = B.overlaps(found, matched, at)
    pairs["step"] = [B.NAMES[s] for s in pairs.step]
    return Exhibit(
        "rulebook", title, scope,
        dict(
            rules=Table(pd.DataFrame(lines),
                        (("number", "Rule", "count"), ("step", "Pass"), ("says", "Matches where"), ("leans", "Leans"), ("matches", "Matches", "number"),
                         ("share", "Of its rows", "part"), ("takes", "Takes", "number"), ("alone", "Alone", "number"),
                         ("subscribers", "Subscribers matched", "number"), ("caught", "Of all of them", "part"), ("right", "Right", "share"),
                         ("least", "Rule needs", "share")), "The rules, in the order in which they are tried"), bins=_bins(found),
            passes=Table(passes, (("step", "Pass"), ("chosen_on", "Chosen on"), ("of", "Rows", "number"), ("of_subscribers", "Subscribers", "number"),
                                  ("rows", "Taken together", "number"), ("share", "Of its rows", "part"), ("twice", "By two rules or more", "number"),
                                  ("right", "Right", "part"), ("caught", "Of its subscribers", "part"), ("caught_of_all", "Of all subscribers", "part"),
                                  ("asked", "Asked of the pass")),
                         "The two passes"), searches=_searches_table((B.searches(fit) or B.unrecorded(fit.router))[:2], "What the solver has proved"),
            overlaps=Table(pairs, (("step", "Pass"), ("one", "Rule", "count"), ("other", "and rule", "count"), ("both", "Match the same rows", "count")),
                           "Rules that overlap"), checks=Table(check.frame(), title="Sums")), draw=_draw_rulebook,
        shown=["rules", "bins", "passes", "searches"],
        notes=[
            f"{B.proof(fit).text}.", ORDER, THREE + " " + RIGHT, CAUGHT + " The requirements count it against all fitting subscribers, in both passes.",
            *([OWN_ROWS] if two.kind == B.REMAINDER else []), *([f"{two.note}."] if two.note else []),
            "These rows chose the rules, so what is reached here is optimistic for other rows."
        ])


def _bins(found: Sequence[B.Rule]) -> Table:
    """What the conditions of some rules ask for: each bin with the values of its feature for which it is 1. The limits are the registered ones."""
    used = {c for r in found for c, _ in r.conditions}
    mine = {name: b for name, b in bins().items() if name in used}
    first = {b.feature: name for name, b in reversed(mine.items())}                      # what a feature says stands once, beside its first bin
    lines = [dict(bin=name, where=b.where, says=FEATURES[b.feature][0] if first[b.feature] == name else "") for name, b in mine.items()]
    return Table(pd.DataFrame(lines, columns=["bin", "where", "says"]), (("bin", "Bin"), ("where", "Is 1 for"), ("says", "The feature says")),
                 "The bins in these rules")


OWN_ROWS = ("Pass 2 has fitting rows of its own. Each was let through by a Pass 1 that was learned without its label, and not by the Pass 1 shown here. So "
            "these rows and the rows that Pass 1 takes need not add up to all fitting rows.")


def learned(fit: Any) -> Tuple[Table, List[str]]:
    """The rows that each pass of a router was chosen on, for a view that counts no rule on them. With what has to be said about them."""
    p = B.pass2_population(fit)
    lines = [("Pass 1", B.LEARNED[B.FULL], p.of, p.of_subscribers), ("Pass 2", p.learned_on, p.size, p.subscribers)]
    frame = pd.DataFrame(lines, columns=["step", "learned_on", "rows", "subscribers"])
    for c in ("rows", "subscribers"):
        frame[c] = [D.NAN if v is None else v for v in frame[c]]
    frame["subscriber_rate"] = [D.ratio(a, b) for a, b in zip(frame.subscribers, frame["rows"])]
    return Table(frame, (("step", "Pass"), ("learned_on", "Learned on"), ("rows", "Rows", "number"), ("subscribers", "Subscribers", "number"), (
        "subscriber_rate", "Subscribed", "part")), "What each pass learned on"), [OWN_ROWS] * (p.kind == B.REMAINDER) + [f"{p.note}."] * bool(p.note)


def _share(value: Any) -> float:
    """A requirement as PR 37 records it, such as ``19/20``."""
    from fractions import Fraction
    return D.NAN if value is None else float(Fraction(str(value)))


def _asked(p: Any) -> str:
    """The requirements of a pass as a whole, as far as they are on record. The third is for Pass 1 alone."""
    known = [(p.least, "right in {:.0%} or more"), (p.support, "{:,.0f} rows or more"), (p.cap, "{:,.0f} subscribers at most")]
    return ", ".join(said_.format(v) for v, said_ in known if v is not None and v == v) or "not recorded"


def _draw_rulebook(f: Mapping[str, pd.DataFrame]) -> Any:
    r = f["rules"]
    fig, axes = style.canvas(.75 + .36 * max(len(r), 4), 1, 2, width_ratios=[1.5, 1], sharey=True)
    left, right = axes
    y = np.arange(len(r))
    colours = [COLOURS["pass1" if s == "Pass 1" else "pass2"] for s in r.step]
    left.barh(y, r.matches.fillna(0), height=.62, color=colours, alpha=.42)
    left.barh(y, r.takes.fillna(0), height=.3, color=colours)
    most = float(max(r.matches.max(), 1))
    for i, row in enumerate(r.itertuples()):
        if row.matches != row.matches:
            left.text(most * .012, i, "its rows are not recorded", va="center", fontsize=7.6, color=style.MUTED)
            continue
        left.text(row.matches + most * .012, i, f"{row.matches:,}" + (f", takes {row.takes:,}" if row.takes != row.matches else ""), va="center", fontsize=7.6)
    style.axis(left, "Rows. Light: matches. Solid: takes", "", "How many fitting rows", grid="x")
    style.counts(left.xaxis)
    left.set_xlim(0, most * 1.3)
    panels._names(left, [f"{n}. {s}" for n, s in zip(r.number, _short(r.says))])
    left.tick_params(axis="y", labelsize=7.6)
    right.barh(y, r.right, height=.5, color=colours)
    for i, row in enumerate(r.itertuples()):
        right.text(min(row.right + .012, 1.02), i, f"{row.right:.1%}", va="center", fontsize=7.6)
    for step, style_ in (("Pass 1", (0, (5, 2))), ("Pass 2", (0, (2, 2)))):
        at = np.flatnonzero((r.step == step).to_numpy())
        p = f["passes"].set_index("step")
        if len(at) and p.least[step] == p.least[step]:
            right.plot([p.least[step]] * 2, [at[0] - .45, at[-1] + .45], color=style.INK, linewidth=1.3, linestyle=style_)
    style.axis(right, "Share right. Dashed: asked of the pass", "", "How often right", grid="x")
    style.percent(right.xaxis)
    right.set_xlim(0, 1.16)
    right.tick_params(axis="y", length=0)
    right.spines["left"].set_visible(False)
    style.legend_below(fig, [style.swatch(COLOURS["pass1"], "Pass 1, leans negative", dashes=None), style.swatch(COLOURS["pass2"], "Pass 2, leans positive",
                                                                                                                dashes=None)])
    return fig


def _short(texts: Sequence[str], width: int = 46) -> List[str]:
    """The conditions on several lines, so that a long rule stays readable beside its bar. No line ends inside a condition."""
    kept = [t.replace(" = ", "\u00a0=\u00a0") for t in texts]
    return ["\n".join(style.textwrap.wrap(t, width, break_long_words=False, max_lines=3, placeholder=" ...")) for t in kept]


# =========================================================================== the outer rows
def rules_outer(run, fold: int) -> Exhibit:
    """The same rules on the outer rows of the fold, which had no part in choosing them. Every share names its denominator, and beside it stands what the rule
    reached where it was chosen."""
    need(run.arm == "glass", "the router of OPAQUE has two forests and no rules")
    found, reads, e = run.rules(fold), run.frame(2, fold), run.evidence()
    y = None if e.y is None else e.y[(e.frame.fold == fold).to_numpy()]
    matched = B.matches(found, reads)
    at, route = B.seen(found, matched), run.output(2, fold)
    need((B.routed(found, matched) == route["rule"].to_numpy()).all(), "the rules give other routes here than the router gave")
    each, unions, check = B.counted(found, matched, at, y), B.unions(found, matched, at, y), D.Check()
    lines = []
    for r, c in zip(found, each.itertuples()):
        line = dict(number=r.number, step=B.NAMES[r.step], says=r.says, of=c.of, matches=c.matches, takes=c.takes, alone=c.alone, chosen=r.right)
        if y is not None:
            good = _good(r.step, c.matches, c.matches_subscribers)
            line.update(good=good, subscribers=c.matches_subscribers, here=D.ratio(good, c.matches))
        lines.append(line)
    passes = []
    for u in unions.itertuples():
        check(f"what the rules of {B.NAMES[u.step]} take", each.takes[each.step == u.step], u.rows)
        check(f"the rows on this route, {B.NAMES[u.step]}", [u.rows], int((route.stage2_decision == u.step).sum()))
        line = dict(step=B.NAMES[u.step], of=u.of, rows=u.rows, share=D.ratio(u.rows, u.of), twice=u.twice)
        if y is not None:
            good = _good(u.step, u.rows, u.subscribers)
            line.update(good=good, right=D.ratio(good, u.rows), subscribers=u.subscribers, every=int(y.sum()), caught=D.ratio(u.subscribers, int(y.sum())))
        passes.append(line)
    left = int((route.stage2_decision == "uncertain").sum())
    check("the routes", [*(p["rows"] for p in passes), left], len(route))
    rest = dict(step="Uncertain", of=passes[1]["of"] - passes[1]["rows"], rows=left, share=D.NAN, twice=0)
    if y is not None:
        rest.update(good=None, right=D.NAN, subscribers=int(y.sum()) - sum(p["subscribers"] for p in passes), every=int(y.sum()))
        rest["caught"] = D.ratio(rest["subscribers"], rest["every"])
    known = y is not None
    head = [("number", "Rule", "count"), ("step", "Pass"), ("says", "Matches where"), ("matches", "Matches", "count"), ("of", "Of", "count"),
            ("takes", "Takes", "count"), ("alone", "Alone", "count"),
            *[("subscribers", "Subscribers matched", "count"), ("here", "Right here", "share")] * known, ("chosen", "Right where chosen", "share")]
    two = [("step", "Route"), ("of", "Sees", "count"), ("rows", "Takes", "count"), ("share", "Of those it sees", "part"),
           ("twice", "Matched by two or more", "count"), *[("right", "Right", "part"), ("subscribers", "Subscribers", "count"), (
               "caught", "Of all subscribers", "share")] * known]
    frame = pd.DataFrame([*passes, rest])
    notes = [RIGHT + " Both shares are over the rows that a rule matches among those that its pass sees. " + CAUGHT,
             "The rows here belong to the block that this fold kept out. The router was chosen without them.", *solved_fold(run, fold)]
    return Exhibit(
        "rules_outer", f"GLASS, Stage 2: the rules of fold {fold} on the rows they have not seen", run.scope(fold=fold),
        dict(rules=Table(pd.DataFrame(lines), head, "The rules, in the order in which they are tried"), passes=Table(frame, two, "The routes"),
             checks=Table(check.frame(), title="Sums")), draw=_draw_outer if known and len(lines) else None, shown=["rules", "passes"], notes=notes)


def solved_fold(run, fold: int) -> List[str]:
    return [said({fold: B.proof(run.models(fold)[1])})]


def _good(step: str, rows: int, subscribers: int) -> int:
    return rows - subscribers if step == "pass1" else subscribers


def _draw_outer(f: Mapping[str, pd.DataFrame]) -> Any:
    """What each rule promised and what came out, on one line."""
    r = f["rules"]
    fig, ax = style.canvas(.7 + .36 * max(len(r), 4))
    for i, row in enumerate(r.itertuples()):
        colour = COLOURS["pass1" if row.step == "Pass 1" else "pass2"]
        if row.here == row.here:
            ax.plot([row.chosen, row.here], [i, i], color=style.REFERENCE, linewidth=1.6, zorder=1)
            ax.plot(row.here, i, "o", ms=8.5, color=colour, mec=style.PAPER, mew=1, zorder=3)
        else:
            ax.text(row.chosen + .02, i, "matches no row here", va="center", fontsize=7.6, color=style.MUTED)
        ax.plot(row.chosen, i, "o", ms=8, color=style.PAPER, mec=colour, mew=2, zorder=2)
    style.axis(ax, "Share right, of the rows that the rule matches", "", "", grid="x")
    ax.set_xlim(-.015, 1.03)
    style.percent(ax.xaxis)
    panels._names(ax, [f"{n}. {s}" for n, s in zip(r.number, _short(r.says))])
    ax.tick_params(axis="y", labelsize=7.6)
    looks = dict(marker="o", dashes=None, markersize=7.5)
    style.legend_below(fig, [style.swatch(style.PAPER, "where the rule was chosen", markeredgecolor=style.MUTED, markeredgewidth=2, **looks),
                             style.swatch(COLOURS["pass1"], "here, Pass 1", **looks), style.swatch(COLOURS["pass2"], "here, Pass 2", **looks)])
    return fig


def rule_sets(run) -> Exhibit:
    """The rules of all folds beside each other. Two rules are the same if they have the same conditions in the same pass, in whatever order those are
    stored."""
    need(run.arm == "glass", "the router of OPAQUE has two forests and no rules")
    where: Dict[Tuple[str, str], Dict[int, B.Rule]] = {}
    for k in run.folds:
        for r in run.rules(k):
            where.setdefault((r.step, r.says), {})[k] = r
    lines = []
    for (step, says), at in where.items():
        right = [r.right for r in at.values()]
        lines.append(dict(step=B.NAMES[step], says=says, folds=listed(sorted(at)), many=len(at), places=", ".join(str(at[k].number) for k in sorted(at)),
                          lowest=min(right), highest=max(right)))
    frame = pd.DataFrame(lines).sort_values(["step", "many", "says"], ascending=[True, False, True], kind="stable").reset_index(drop=True)
    sets = pd.DataFrame([dict(fold=k, **{s: sum(r.step == s for r in run.rules(k)) for s in B.PASSES}, base=float(run.models(k)[1].router.training_base_rate),
                              identity=B.identity(run.rules(k))[:16]) for k in run.folds])
    return Exhibit(
        "rule_sets", "GLASS, Stage 2: the rules of all folds", run.scope("read from the stored models, and no row was scored for it"),
        dict(rules=Table(frame, (("step", "Pass"), ("says", "Matches where"), ("folds", "In fold"), ("places", "Tried as number"), (
            "lowest", "Right where chosen, from", "share"), ("highest", "to", "share")), "Each rule once"),
             folds=Table(sets, (("fold", "Fold", "count"), ("pass1", "Rules of Pass 1", "count"), ("pass2", "Rules of Pass 2", "count"), (
                 "base", "Base rate of its fitting rows", "share"), ("identity", "Digest of the rules")), "By fold")), shown=["rules", "folds"],
        notes=["Every fold learned on four fifths of the rows, so its rules may differ. The digest names a set of rules with their order. The order of the "
               "conditions inside a rule plays no part in it.", *solved(run)])


# =========================================================================== what the solver has proved
def _searches_table(found: Sequence[B.Search], title: str, folds: Sequence[int] = ()) -> Table:
    lines = [dict(search=s.name, candidates=s.candidates, rules=s.rules, unit=s.unit, reached=s.reached, bound=s.reached if s.phase1 == B.PROVEN else s.bound,
                  open=s.open, phase1=s.phase1, phase2=s.phase2, gap1=s.gaps[0], gap2=s.gaps[1], first=s.phase(1), second=s.phase(2), repeated=s.repeated,
                  status=s.status, said=s.said) for s in found]
    frame = pd.DataFrame(lines, columns=["search", "candidates", "rules", "unit", "reached", "bound", "open", "phase1", "phase2", "gap1", "gap2", "first",
                                         "second", "repeated", "status", "said"])
    if len(folds):
        frame.insert(0, "fold", list(folds))
    rows, again = all(s.unit == "rows" for s in found), any(s.repeated for s in found)
    return Table(frame, [
        *[("fold", "Fold", "count")] * bool(len(folds)), ("search", "Search"), ("candidates", "Candidates", "number"), ("rules", "Rules", "count"),
        *[("unit", "Counts")] * (not rows), ("reached", "Rows taken" if rows else "Taken", "number"), ("bound", "At most possible", "number"),
        ("open", "Open", "part"), ("first", PHASES[0]), ("second", PHASES[1]), *[("repeated", "The same fit once more")] * again
    ], title)


def searches(run) -> Exhibit:
    """How the search for the rules of every fold ended: what the solver has proved, how far it is from its bound where it has not, and what the repeated fit
    gave. The numbers are those that PR 47 stored with each router."""
    need(run.arm == "glass", "the forests of OPAQUE need no solver")
    main, inner, totals, at, inner_at = [], [], [], [], []
    for k in run.folds:
        fit = run.models(k)[1]
        found, p = B.searches(fit) or B.unrecorded(fit.router), B.proof(fit)
        main, at = main + found[:2], at + [k] * len(found[:2])
        inner, inner_at = inner + found[2:], inner_at + [k] * len(found[2:])
        means = B.accepted(p.status) if p.status == B.OPTIMAL and not p.optimal else B.STATUSES.get(p.status, p.status)
        totals.append(dict(fold=k, status=p.status, means=means, phases=p.phases, proven=p.proven, recovered=_recovered(run, k)))
    totals = pd.DataFrame(totals)
    seal = _sealed_contexts(run.accepted)
    more = f", and only(\"contexts\") the {len(seal.frame())} fits of the accepted run, from PR 47's seal" if run.accepted else ""
    tables = dict(
        searches=_searches_table(main, "The two searches of every router", at),
        status=Table(totals, (("fold", "Fold", "count"), ("proven", "Phases proved", "count"), ("phases", "Of", "count"),
                              ("means", "Status of the fit"), ("recovered", "")), "Each router as a whole"), inner=_searches_table(
                                  inner, "The searches that made the fitting rows of Pass 2", inner_at), contexts=seal)
    return Exhibit(
        "searches", "GLASS, Stage 2: what the solver has proved", run.scope("read from the stored models, and nothing was solved again"), tables,
        draw=_draw_searches, shown=["searches", "status"], notes=[
            "A search has two objectives, one after the other. Most rows: whether the solver has proved that no allowed set of rules takes more. Open: the "
            "part of its bound that the rules do not reach. A better set may lie there, or none. Best among equal sets: whether it has proved that no set "
            "that takes as many has less overlap and better rules. Open is 0 where the first is proved, and says nothing about the second.",
            "Solver gap: the distance to its bound divided by its objective, as the solver states it for each of the two. In the second it is no share of "
            "rows.",
            "Optimal: the best choice from the candidate rules, under the requirements and on the fitting rows. It says nothing "
            "about other rows. That the same fit gives the same rules once more shows that it can be repeated, and proves no optimum.",
            "Candidates: the rules that met the requirements for a single rule. Only their number was stored, so nobody can say here which rules a better set "
            "would have.",
            f"The time limit is {_limit()} seconds for each phase. only(\"inner\") has the searches of the inner folds{more}."
        ])


def _limit() -> int:
    from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import ILPRuleSelector
    return int(ILPRuleSelector.TIME_LIMIT_PER_SOLVE)


def _recovered(run, k: int) -> str:
    return "made in PR 47's recovery run (recovery())" if run.accepted and B.sealed(f"outer_{k}")["recovered"] else ""


def _sealed_contexts(accepted: bool) -> Table:
    """Every GLASS fit of Stage 2 in the accepted run, as its seal counts them. For an experiment of one's own the table is there and empty, because the seal
    says nothing about it."""
    from .. import planning as PL
    lines, columns = [], ["context", "kind", "phases", B.PROVEN, B.STOPPED, B.NOTHING, B.IMPOSSIBLE, "gap", "statuses", "recovered"]
    for name, node in PL.seal()["nodes"].items() if accepted else ():
        context, _, kind = name.partition(".")
        if kind in ("glass_router", "glass_crossfit") and node.get("solver"):
            s = B.sealed(context, kind)
            lines.append(dict(context=context, kind="router" if kind == "glass_router" else "cross-fit", phases=s["phases"], **{
                n: int(s["states"].get(n, 0)) for n in (B.PROVEN, B.STOPPED, B.NOTHING, B.IMPOSSIBLE)}, gap=s["largest_gap"], statuses=listed(
                    sorted(set(s["statuses"]))), recovered="recovery run" if s["recovered"] else ""))
    head = (("context", "Context"), ("kind", "Fit"), ("phases", "Solver phases", "count"), (B.PROVEN, "Proved", "count"), (
        B.STOPPED, "Time limit, a set", "count"), (B.NOTHING, "Time limit, none", "count"), (B.IMPOSSIBLE, "Proved impossible", "count"), (
            "gap", "Largest gap, in either phase", "part"), ("statuses", "Status"), ("recovered", ""))
    return Table(pd.DataFrame(lines, columns=columns), head, "Every context. A fit that was not proved was made twice, and both are counted")


def _draw_searches(f: Mapping[str, pd.DataFrame]) -> Any:
    """Left: how much of its bound the first objective reaches. Right: the second objective, which has no share of rows and so no bar."""
    s = f["searches"]
    fig, (ax, side) = style.canvas(.6 + .3 * max(len(s), 3), 1, 2, width_ratios=[2.35, 1], sharey=True)
    names = []
    for i, r in enumerate(s.itertuples()):
        names.append(f"Fold {r.fold}, {r.search}")
        done = r.phase2 == B.PROVEN
        side.text(0, i, "proved" if done else f"not proved, {B.gap_said(r.gap2)}" if r.phase2 == B.STOPPED else r.second, va="center", fontsize=7.8,
                  color=style.MUTED if done else style.INK)
        if r.open != r.open:
            ax.text(.01, i, f"{r.reached:,.0f} {r.unit}, no bound recorded, {B.gap_said(r.gap1)}" if r.phase1 == B.STOPPED else r.first, va="center",
                    fontsize=7.8, color=style.INK)
            continue
        ax.barh(i, 1 - r.open, height=.56, color=COLOURS["pass1" if r.search == "Pass 1" else "pass2"])
        if r.open:
            ax.barh(i, r.open, left=1 - r.open, height=.56, color=style.PAPER, edgecolor=style.MUTED, hatch="////", linewidth=.8)
        text = f"{r.reached:,.0f} {r.unit}" + (f". At most {r.bound:,.0f}: {r.open:.1%} open, {B.gap_said(r.gap1)}" if r.phase1 != B.PROVEN else
                                               ", proved to be the most")
        ax.text(.01, i, text, va="center", fontsize=7.8, color=style.INK)
    style.axis(ax, "Share of the solver's bound", "", PHASES[0], grid="x")
    ax.set_xlim(0, 1.005)
    style.percent(ax.xaxis)
    panels._names(ax, names)
    side.axis("off")
    side.set_xlim(0, 1)
    side.set_title(PHASES[1], fontsize=ax.title.get_fontsize(), loc="left", color=ax.title.get_color())
    from matplotlib.patches import Patch
    style.legend_below(fig, [
        Patch(facecolor=COLOURS["pass1"], label="taken by Pass 1"),
        Patch(facecolor=COLOURS["pass2"], label="taken by Pass 2"),
        Patch(facecolor=style.PAPER, edgecolor=style.MUTED, hatch="////", label="open: nobody knows whether an allowed set reaches it")
    ], cols=3)
    return fig


# =========================================================================== what PR 47 had to recover
def recovery() -> Exhibit:
    """What stopped in PR 47's authoritative run, by which registered rule it was completed, what that changed and what it left alone. From the registered
    supplement (``step3b_recovery_v1.json``) and the seal. It is about the accepted run, whatever runs here."""
    from corrected_cascade import recovery as R
    from .. import planning as PL
    known, seal = R.registration(), PL.seal()["nodes"]
    failed, blocked = known["scope"]["failed"], known["scope"]["blocked"]
    lines = [dict(fit=name, why=d["why"][0].upper() + d["why"][1:], rule=d["rule"], ended=_ended(name, seal.get(name) or {}), open=_open(
        name, seal.get(name) or {})) for name, d in B.recovered().items()]
    folds = pd.DataFrame([dict(
        fold=k, router="made again" if f"outer_{k}.glass_router" in failed else "as first fitted", learned=listed(sorted(
            f"block {b}" for b in range(5) if b != k and f"pair_{min(b, k)}_{max(b, k)}.glass_crossfit" in failed)) or "none") for k in range(5)])
    rules = pd.DataFrame([
        ("R1", "A search ended at the time limit, and the same fit once more gives other rules", f"The first set is taken, if both lie within "
         f"{float(R.GAP_MAX):.0%} of the bound and their rows differ by at most {float(R.STABILITY_MAX):.0%} of it"),
        ("R2", "It is proved that no allowed Pass 1 exists", "This Pass 1 takes no row. All rows go on to Pass 2, with every requirement as before")],
        columns=["rule", "when", "what"])
    kept = pd.DataFrame([
        ("Made again",
         f"{len(failed) + len(blocked)} of {len(failed) + len(blocked) + known['scope']['completed']} steps: the {len(failed)} that had stopped and "
         f"{len(blocked)} that were waiting for them"),
        ("Left as they were", f"the other {known['scope']['completed']} steps, with their files and receipts"),
        ("Not touched", "every requirement for the rules, the solver, its time limit, the repeated fit, the folds, and the records of the first failures"),
        ("Outer rows", "played no part. The rules look at the solver's own numbers and at fitting rows")
    ], columns=["what", "value"])
    return Exhibit(
        "recovery", "GLASS, Stage 2: what PR 47 had to recover",
        Scope("GLASS reference", "Stage 2 of PR 47's authoritative run", MODES[STORED], "a registered exception of that run, and no result"),
        dict(
            stopped=Table(pd.DataFrame(lines), (("fit", "Fit"), ("why", "Why it stopped"), ("rule", "Rule for it"), ("ended", "How it ended"), (
                "open", "Without a proof")),
                          "What had stopped"),
            rules=Table(rules, (("rule", "Rule"), ("when", "When"), ("what", "What then")),
                        "The two registered rules"), kept=Table(kept, (("what", ""), ("value", "")), "What was protected"), folds=Table(
                            folds, (("fold", "Fold", "count"), ("router", "Its own router"), ("learned", "Stage 4 learned from recovered scores of")),
                            "Which folds it reaches")),
        notes=[
            "Reading it: a recovered fit is a new fit under the same requirements. Its rules are used like any others, and their status says that no optimum "
            "was proved. Where a Pass 1 takes no row, more rows go to Pass 2. That happened in cross-fits only, whose routes help to choose the design of "
            "Stage 3.",
            "Repeating it: these rules belong to that run. The workbench does not use them. With the registered settings a new fit of the three cross-fits "
            "stops again, because it is proved that no allowed Pass 1 exists there. The router of outer_1 can stop or not: its search reads a clock.",
            f"Registered as {R.PROCEDURE}, {R.SHA256[:16]}."
        ])


def _open(name: str, node: Mapping[str, Any]) -> str:
    """What the solver has left unproved in a recovered fit, with its gap."""
    if node.get("provenance") != "recovered" or not node.get("solver"):
        return "not said here"
    p = B.sealed_proof(*name.split("."))
    return f"{p.phases - p.proven - p.impossible} of {p.phases} solver phases, {B.unproved(p)}"


def _ended(name: str, node: Mapping[str, Any]) -> str:
    """How a recovered fit ended, from the seal. A seal of another run, such as one of made-up rows, says nothing about it."""
    if node.get("provenance") != "recovered":
        return "not said here: this store holds another run"
    solver = node.get("solver") or {}
    status = solver.get("statuses") or node.get("statuses")
    if isinstance(status, str):
        said_ = "The new fit repeated itself, so it was accepted by the ordinary rule" if status == "valid_unproven_documented" else status
        return f"{said_}. R1 was " + ("used" if status == "valid_unproven_bounded" else "not needed")
    empty = [i for i, s in enumerate(status) if s == "pass1_empty_no_decision"]
    return f"R2 used in fold {listed(empty)}. The other {counted(len(status) - len(empty), 'fold')} accepted by the ordinary rule" if empty else listed(
        sorted(set(status)))


# =========================================================================== one customer
def fired(run, row: int) -> Exhibit:
    """Every rule of the router for one customer, in the order in which they are tried: each condition, whether it holds, and what follows."""
    k = run.fold_of(row)
    need(run.arm == "glass", "the router of OPAQUE has two forests and no rules. customer() shows their scores")
    found, reads = run.rules(k), run.frame(2, k, [row])
    matched, taken = B.matches(found, reads)[0], int(run.output(2, k).loc[row, "rule"])
    lines, parts = [], []
    for i, r in enumerate(found):
        lost = [f"{c} is {int(reads[c].iloc[0])}" for c, v in r.conditions if int(reads[c].iloc[0]) != v]
        parts += [
            dict(number=r.number, place=j, condition=f"{c} = {v}", value=int(reads[c].iloc[0]), holds=int(reads[c].iloc[0]) == v)
            for j, (c, v) in enumerate(r.conditions)
        ]
        asked = r.step == "pass1" or not matched[[n for n, q in enumerate(found) if q.step == "pass1"]].any()
        said_ = "takes the row" if i == taken else "matches, and an earlier rule has the row" if matched[i] and asked else "not asked: Pass 1 has the row" if (
            not asked) else f"does not match: {listed(lost)}"
        lines.append(dict(number=r.number, step=B.NAMES[r.step], says=r.says, matches="yes" if matched[i] else "no", outcome=said_, right=r.right))
    route, base = run.output(2, k).loc[row], float(run.models(k)[1].router.training_base_rate)
    took = f"Rule {found[taken].number} takes the row" if taken >= 0 else "No rule matches"
    chain = [("Route", style.ROUTE_NAMES[route.stage2_decision], took), ("Confidence", f"{route.stage2_confidence:.4f}" if taken >= 0 else "none",
                                                                       "how often this rule is right where it was chosen" if taken >= 0 else ""),
             ("Base rate", f"{base:.4f}", "share of subscribers among the fitting rows of this router"),
             ("Vote in Stage 4", "none" if taken < 0 else "negative" if route.stage2_decision == "pass1" else "positive",
              "no rule, no vote. The other two voters decide" if taken < 0 else "its strength is in the votes of Stage 4")]
    return Exhibit(
        "fired", f"GLASS, Stage 2: the rules for customer {row}. {took}", run.scope(fold=k),
        dict(rules=Table(pd.DataFrame(lines), (("number", "Rule", "count"), ("step", "Pass"), ("says", "Matches where"), ("outcome", "This customer"), (
            "right", "Right where chosen", "share")), "The rules, in the order in which they are tried"), route=Table(
                pd.DataFrame(chain, columns=["what", "value", "how"]), (("what", ""), ("value", "Value"), ("how", "")), "What follows"),
             bins=_bins(found), conditions=Table(pd.DataFrame(parts))), draw=partial(_draw_fired, taken=taken), shown=["rules", "route"],
        notes=[ORDER, "only(\"bins\") says for which values the bins in these rules are 1.", *solved_fold(run, k)])


def _draw_fired(f: Mapping[str, pd.DataFrame], taken: int) -> Any:
    """A box for each condition: filled where it holds. The rule that takes the row is framed."""
    r, parts = f["rules"], f["conditions"]
    wide = int(parts.place.max()) + 1 if len(parts) else 1
    fig, ax = style.canvas(.35 + .42 * max(len(r), 3))
    ax.axis("off")
    ax.set_xlim(-.75, wide * 1.72 + 1.65)
    ax.set_ylim(len(r) - .4, -.62)
    for i, row in enumerate(r.itertuples()):
        colour = COLOURS["pass1" if row.step == "Pass 1" else "pass2"]
        ax.text(-.75, i, f"{row.step}, rule {row.number}", va="center", fontsize=8.2, fontweight="bold" if i == taken else "normal")
        for c in parts[parts.number == row.number].itertuples():
            ax.text(
                .35 + c.place * 1.72, i, f"{c.condition}" if c.holds else f"{c.condition}\n(is {c.value})", va="center",
                ha="left", fontsize=7.4 if c.holds else 6.8, color=style.INK if c.holds else style.MUTED, bbox=dict(
                    boxstyle="round,pad=.32", facecolor=colour if c.holds else style.PAPER, edgecolor=colour if c.holds else style.GRID, linewidth=1.1))
        ax.text(wide * 1.72 + .4, i, row.outcome.partition(":")[0], va="center", fontsize=8, fontweight="bold" if i == taken else "normal",
                color=style.INK if row.matches == "yes" else style.MUTED)
    return fig
