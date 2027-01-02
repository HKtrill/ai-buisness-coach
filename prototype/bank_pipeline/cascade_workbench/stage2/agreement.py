"""A router that was fitted again beside the sealed one: which rules came back, whether they take the same rows, and what a clock may have to do with the rest.

    trial = lab.experiment(WorkbenchConfig.reference("glass"), context="outer_0", again=["stage2"])
    trial.review(stage="router")                   # what it costs, and the code that starts it. Nothing runs
    trial.run(stage="router", confirm="...")       # two fits, as PR 47's repeat rule asks. About 40 minutes on the recorded machine
    agreement.report(trial)

**What can differ, and why.** Rows, labels, bins, settings and packages have to be the same, or the report says that these are two different computations. Two
things may still move. The forest that orders the bins is seeded, but another processor can move its last digits, and that order breaks ties between
candidates. And the solver stops after 300 seconds with the best set it has by then. So on another machine, or on a busy one, it can end with other rules
that meet every requirement as well. PR 47 has registered no tolerance for this, and none is applied here: whatever differs is shown and counted.

``why`` names for every search the first cause that its records allow: the rows it was given, a phase that the clock ended, or neither. It never says more
than that. A cause that the records cannot show is called unknown.

No outer label is read. One router of one context says nothing about the cascade as a whole."""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Mapping, NamedTuple, Tuple

import numpy as np
import pandas as pd

from .. import planning as PL
from .. import replay_steps as S
from .. import rulebook as B
from .. import steps as T
from ..history import need
from ..views import Report, bullets, duration, listed, table
from . import populations as P

SEALED, HERE = "sealed", "here"
ROUTES = (*B.PASSES, "uncertain")
NAMES = dict(B.NAMES, uncertain="Uncertain")
#: How a search came out beside the sealed one, from equal to different.
SAME, ORDER, AS_MANY, OTHER = "the same rules in the same order", "the same rules in another order", "other rules that take the very same rows", "other rows"
#: Why a search can have come out in another way.
NONE, GIVEN, CLOCK, UNKNOWN = "", "it had other rows to choose from, because an inner Pass 1 came out in another way", \
    "a phase ended at its time limit, so the speed of the machine can decide which set it had by then", \
    "both have proved their sets. So the candidates differ, or several sets are equally good. The records do not say which"
#: How a phase of the solver ended, in a word or two.
ENDED = {B.PROVEN: "proved", B.STOPPED: "time limit", B.NOTHING: "time limit, no set", B.REFUSED: "set refused", B.IMPOSSIBLE: "proved: no set"}


class Pair(NamedTuple):
    """Both routers of one context with the rows they were learned on, and what their receipts say."""
    step: str
    sealed: P.Study
    here: P.Study
    records: Tuple[Mapping[str, Any], Mapping[str, Any]]


def pairs(x: Any) -> List[Pair]:
    """Every router of the outer contexts that this experiment has fitted with the reference settings, each with its sealed counterpart."""
    need(x.plan and x.config.arm == "glass" and x.lab.basis.sealed, "only a router of GLASS that was fitted on the registered rows has a sealed counterpart")
    changed = [v.path for v in x.plan.changed if v.section == "stage2"]
    need(not changed, f"this is about a refit with the reference settings, and the experiment changes {listed(changed)}")
    b, work = x.blueprint, x.work()
    done = [n for n in b.actions if n.startswith("outer_") and n.endswith(".glass_router") and n in work.found and b.actions[n] == PL.FIT]
    need(done, "no router was fitted here yet. review(stage=\"router\") shows what that would cost, and runs nothing")
    seal, out = PL.seal(), []
    sealed = T.sealed_results(done, {n: seal["nodes"][n]["receipt_sha256"] for n in done}, x.lab.stores)
    for n in done:
        k, one, two = int(n[len("outer_")]), sealed[n].verify(n), work.found[n].verify(n)
        key = next(q for q in one["outputs"] if q != "streams")
        a = P.studied(sealed[n].store.load_object(n, key, sealed[n].contract), x, k, one["content_sha256"], "PR 47's sealed router", "sealed")
        c = P.studied(x.load(n), x, k, two["content_sha256"], "a diagnostic refit of one router", "fitted")
        need(a.rows_of_pass1 == c.rows_of_pass1, f"{n}: the two routers have different fitting rows, labels or bins. These are two different computations")
        out.append(Pair(n, a, c, (one["record"], two["record"])))
    return out


# =========================================================================== rule by rule and set by set
def _of(s: P.Study, key: str) -> Tuple[Tuple[B.Rule, ...], np.ndarray, np.ndarray]:
    """The rules of a search, the rows it was given, and those of them that each rule matches."""
    if key in B.PASSES:
        rules, at, X = tuple(r for r in s.rules if r.step == key), s.learned[key], s.X
    else:
        j = int(key.partition("[")[2].rstrip("]"))
        rules, at, X = s.inner_rules[j], s.inner != j, s.frames[j]
    return rules, at, B.matches(rules, X) & at[:, None]


def digest(rule: B.Rule) -> str:
    """A rule as a short name: its conditions without their order."""
    return hashlib.sha256(rule.says.encode()).hexdigest()[:12]


def rules(p: Pair) -> pd.DataFrame:
    """Every rule that one of the two has, search by search: its place in each, how many rows it matches where it was chosen, and what it takes in its turn."""
    out = []
    for q in p.sealed.searches:
        sides = {}
        for which, s in ((SEALED, p.sealed), (HERE, p.here)):
            mine, _, m = _of(s, q.key)
            first = np.argmax(m, axis=1) if len(mine) else np.zeros(len(s.y), int)
            for i, r in enumerate(mine):
                sides.setdefault(r.conditions, {})[which] = dict(place=i + 1, says=r.says, name=digest(r), rows=int(m[:, i].sum()), subscribers=int(s.y[
                    m[:, i]].sum()), takes=int((m[:, i] & (first == i)).sum()))
        for conditions, by in sides.items():
            any_ = by.get(SEALED) or by[HERE]
            out.append(dict(search=q.name, key=q.key, rule=any_["says"], name=any_["name"], **{f"{f}_{w}": by[w][f] if w in by else np.nan for f in (
                "place", "rows", "subscribers", "takes") for w in (SEALED, HERE)}, state="in both" if len(by) == 2 else f"only {next(iter(by))}"))
    return pd.DataFrame(out)


def sets(p: Pair) -> pd.DataFrame:
    """Every search beside its sealed one: the rules they share, the rows that both sets take, how each phase ended, and the first cause of a difference that
    the records allow."""
    out = []
    for a, b in zip(p.sealed.searches, p.here.searches):
        need(a.key == b.key, f"{p.step}: the two routers have different searches")
        (one, given, m), (two, had, n) = _of(p.sealed, a.key), _of(p.here, a.key)
        m, n, y = m.any(axis=1), n.any(axis=1), p.sealed.y
        ours, theirs = [r.conditions for r in one], [r.conditions for r in two]
        state = SAME if ours == theirs else ORDER if sorted(ours) == sorted(theirs) else AS_MANY if np.array_equal(m, n) else OTHER
        timed = [w for w, q in ((SEALED, a), (HERE, b)) if B.STOPPED in (q.phase1, q.phase2)]
        why = NONE if state == SAME else GIVEN if not np.array_equal(given, had) else CLOCK if timed else UNKNOWN
        right = lambda taken: float((y[taken] == (a.step == "pass2")).mean()) if taken.any() else np.nan
        out.append(
            dict(search=a.name,
                 key=a.key,
                 state=state,
                 same_rows_given=bool(np.array_equal(given, had)),
                 why=why,
                 stopped=listed(timed),
                 shared=len(set(ours) & set(theirs)),
                 **{
                     f"{f}_{w}": v
                     for w, q, mine, taken in ((SEALED, a, ours, m), (HERE, b, theirs, n))
                     for f, v in dict(rules=len(mine),
                                      rows=int(taken.sum()),
                                      subscribers=int(y[taken].sum()),
                                      right=right(taken),
                                      of=int(q.of),
                                      bound=q.bound,
                                      phase1=q.phase1,
                                      phase2=q.phase2,
                                      gap1=q.gaps[0],
                                      gap2=q.gaps[1]).items()
                 },
                 both=int((m & n).sum()),
                 only_sealed=int((m & ~n).sum()),
                 only_here=int((n & ~m).sum())))
    return pd.DataFrame(out)


# =========================================================================== what follows for the rows
def _crossed(one: np.ndarray, two: np.ndarray, y: Any = None) -> pd.DataFrame:
    return pd.DataFrame([dict(sealed=a, here=b, rows=int(((one == a) & (two == b)).sum()), **({} if y is None else dict(subscribers=int(y[(one == a) & (
        two == b)].sum())))) for a in ROUTES for b in ROUTES])


def routes(p: Pair, run: Any = None) -> Dict[str, Any]:
    """How many rows go another way: the fitting rows with their subscribers, and with ``run`` (an opened replay of the accepted GLASS) also the outer rows,
    without a label. There it also asks what PR 47's sealed Stages 1, 3 and 4 make of either router."""
    names = lambda s: np.array([r.step for r in s.rules] + ["uncertain"])
    a, b = (names(s)[B.routed(s.rules, s.matched)] for s in (p.sealed, p.here))
    out: Dict[str, Any] = dict(fitting=_crossed(a, b, p.sealed.y))
    if run is None:
        return out
    fold = run._opened(p.sealed.fold)
    said = []
    for s in (p.sealed, p.here):
        up = fold.bundle["upstream"]
        bundle = dict(fold.bundle, upstream=(up[0], s.fit, *up[2:]))
        two = S.stage2(bundle, s.fit.engineer.transform(fold.X))
        four = S.stage4(bundle, S.formula_inputs({**fold.stored, **two}, fold.X.index))
        route = np.asarray(two["stage2_decision"])
        need(route.shape == (len(fold.X),) and np.isin(route, ROUTES).all(),
             "The outer router must give one known route per row")
        said.append((route, four["R.score"], four["R.decision"]))
    need(np.array_equal(said[0][0], fold.stored["stage2_decision"]),
         "The sealed router did not repeat the recorded outer routes")
    out.update(outer=_crossed(said[0][0], said[1][0]),
               rows=len(fold.X),
               calls_differ=int((said[0][2] != said[1][2]).sum()),
               margins_differ=int((said[0][1] != said[1][1]).sum()),
               largest=float(np.abs(said[0][1] - said[1][1]).max()))
    return out


def runtime(p: Pair) -> pd.DataFrame:
    """What both fits took, and how many phases of the solver the clock ended."""
    out = []
    for which, r in zip((SEALED, HERE), p.records):
        solves = (r.get("meter") or {}).get("details", {}).get("cbc", ())
        out.append(
            dict(which=which,
                 seconds=r["seconds"],
                 phases=len(solves),
                 stopped=sum(s["state"] in ("feasible_unproven", "no_solution") for s in solves),
                 memory=(r.get("peak_memory_bytes") or np.nan) / 1e6))
    return pd.DataFrame(out)


# =========================================================================== the report
def verdict(s: pd.DataFrame, moved: int) -> str:
    """The outcome in a sentence, from the table of ``sets``."""
    final = s[s.key.isin(B.PASSES)]
    if (s.state == SAME).all():
        return "The same router: every search came back with the same rules in the same order"
    if (final.state == SAME).all():
        n = int((s.state != SAME).sum())
        return f"The same final rules. {n} inner search{'es' * (n != 1)} came out in another way, and Pass 2 still chose the same"
    if final.state.isin([SAME, ORDER, AS_MANY]).all():
        return "Other final rules or another order, and both passes take the very same rows"
    parts = [f"{r.search}: {r.both:,} of the {r.rows_sealed:,} sealed rows are taken again" for r in final[final.state == OTHER].itertuples()]
    return f"Another router. {listed(parts)}, and {moved:,} fitting rows go another way in all"


def report(x: Any, run: Any = None) -> Report:
    """Both routers side by side, for every context this experiment has fitted (module docstring). ``run``: an opened replay of the accepted GLASS, for the
    outer rows."""
    lines, data = [], []
    for p in pairs(x):
        r, s, t = rules(p), sets(p), runtime(p)
        w = routes(p, run)
        f = w["fitting"]
        moved = int(f.rows[f.sealed != f.here].sum())
        said = verdict(s, moved)
        phases = lambda q, w: " / ".join(ENDED.get(getattr(q, f"phase{i}_{w}"), str(getattr(q, f"phase{i}_{w}"))) for i in (1, 2))
        gap = share = lambda v: "-" if v != v else f"{v:.1%}"
        bound = lambda v: "-" if v != v else f"{v:,.0f}"
        lines += [
            f"{p.step}, fitted again, beside PR 47's sealed one", "",
            table([("Verdict", said), ("Rows", f"the same {len(p.sealed.y):,} fitting rows with the same labels, bins and inner folds"),
                   ("Rows of Pass 2", f"{int(p.sealed.left.sum()):,} sealed, {int(p.here.left.sum()):,} here, "
                    f"{int((p.sealed.left & p.here.left).sum()):,} in both"),
                   ("Time", " and ".join(f"{duration(q.seconds)} {q.which} ({q.phases} phases of the solver, {q.stopped} ended by the clock)"
                                         for q in t.itertuples()))]), "",
            table([(q.search, q.state, f"{q.rules_sealed} / {q.rules_here} / {q.shared}", f"{q.rows_sealed:,} / {q.rows_here:,} / {q.both:,}")
                   for q in s.itertuples()], ("Search", "It has", "Rules sealed / here / shared", "Rows sealed / here / both")), "",
            table([(q.search, f"{q.subscribers_sealed:,} / {q.subscribers_here:,}", *(share(getattr(q, f"right_{w}")) for w in (SEALED, HERE)),
                    *(bound(getattr(q, f"bound_{w}")) for w in (SEALED, HERE))) for q in s.itertuples()],
                  ("Search", "Subscribers sealed / here", "Right sealed", "Right here", "Bound sealed", "Bound here")), "",
            table([(q.search, phases(q, SEALED), phases(q, HERE), f"{gap(q.gap1_sealed)} / {gap(q.gap2_sealed)}", f"{gap(q.gap1_here)} / {gap(q.gap2_here)}")
                   for q in s.itertuples()], ("Search", "Both phases, sealed", "Both phases, here", "Gaps sealed", "Gaps here")), "",
            table([(q.search, f"{q.place_sealed:.0f}" if q.place_sealed == q.place_sealed else "-",
                    f"{q.place_here:.0f}" if q.place_here == q.place_here else "-", q.rule,
                    f"{q.rows_sealed if q.rows_sealed == q.rows_sealed else q.rows_here:,.0f}")
                   for q in r.itertuples()], ("Search", "Place sealed", "Place here", "Rule", "Rows")), ""
        ]
        why = s[s.why != ""]
        notes = [f"{q.search}: {q.why}." for q in why.itertuples()]
        if "outer" in w:
            o = w["outer"]
            notes.append(
                f"{int(o.rows[o.sealed != o.here].sum()):,} of the {w['rows']:,} outer rows go another way. With the sealed Stages 1, 3 and 4 behind either "
                f"router {w['calls_differ']:,} native calls differ. That is a diagnostic: Stage 4 has learned with the sealed router. No label was read.")
        notes += ["PR 47 has registered no tolerance for a refit, so none is applied. A set of the solver that meets every requirement is a legitimate one.",
                  "This is not the reproduction gate and does not change its state. One router is no result of the cascade."]
        lines += [
            table([(NAMES[a], *[f"{int(f.rows[(f.sealed == a) & (f.here == b)].iloc[0]):,}" for b in ROUTES]) for a in ROUTES],
                  ("Fitting rows, sealed below, here to the right", *[NAMES[b] for b in ROUTES])), "", *bullets(notes), ""
        ]
        data.append(
            dict(step=p.step,
                 verdict=said,
                 rows=len(p.sealed.y),
                 subscribers=int(p.sealed.y.sum()),
                 config=P._config(p.sealed.config),
                 same_config=P._config(p.sealed.config) == P._config(p.here.config),
                 population=dict(sealed=int(p.sealed.left.sum()), here=int(p.here.left.sum()), both=int((p.sealed.left & p.here.left).sum())),
                 rules=r.to_dict("records"),
                 sets=s.to_dict("records"),
                 runtime=t.to_dict("records"),
                 fitting=f.to_dict("records"),
                 **({} if "outer" not in w else dict(outer=w["outer"].to_dict("records"),
                                                     outer_rows=w["rows"],
                                                     calls_differ=w["calls_differ"],
                                                     margins_differ=w["margins_differ"],
                                                     largest_margin_difference=w["largest"]))))
    return Report("\n".join(lines).rstrip(), dict(routers=data))
