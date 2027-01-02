"""A recorded arbiter of PR 48 once more: every number is made again from rows, rules and scores, and held against its record. No model is fitted and no solver
runs. What only the solver can say, that a set of rules is the best one, stays recorded and is not repeated.

    replays.fitting(kept, "R-1")                   # the fitting side, from the extraction
    replays.outer(kept, "R-1", run)                # the outer rows, from PR 47's sealed scores
    replays.searches(kept, "R-1", memory)          # the candidates, by PR 48's own generator
    replays.frontier(kept)                         # the list of allowed rules behind PR 48's frontier, and its best set recounted

Every function gives lines with what is recorded, what came out now, and whether both agree. ``summed`` puts them together. A line that does not agree is shown
as it is. No line is left out, and nothing is rounded before it is compared.

**The candidates** can differ in one thing. The fits of PR 48 ordered the predicates by a forest that is not kept, and here none is fitted. What a search looks
at, accepts and refuses with two conditions does not hang on that order. Which of several rules with the same score are cut at the edge of the beam does. So
``searches`` compares every count, and says for a count behind the beam that ties may move it.

**The outer rows** are scored without a label. PR 48 has evaluated these decisions, and its measures follow from the recorded counts by arithmetic
(``measures``). Their streams are held against the receipt of the node that wrote them (``corrected_cascade.store.NodeStore.complete``), so they need three
things of that writer: its digest (``store.array_digest``, which is another one than that of the fits, ``a0.array_digest``), the types and shapes, and the
order of its rows, which is fold after fold and not that of the population. Each is a line of its own, because a digest alone does not say which is wrong."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .. import rulebook as B
from . import frontier as F
from . import generation as N
from . import work as W
from .archive import FOLDS, NAMES, Archive, need

COLUMNS = ["fold", "part", "what", "recorded", "found", "holds", "exact"]


class Lines:
    def __init__(self):
        self.out: List[Dict[str, Any]] = []

    def say(self, fold: Optional[int], part: str, what: str, recorded: Any, found: Any, exact: bool = True) -> None:
        """``exact``: whether this has to agree in every run. Without it a difference is possible for a stated reason."""
        self.out.append(dict(fold=fold, part=part, what=what, recorded=_said(recorded), found=_said(found), holds=bool(recorded == found), exact=exact))

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.out, columns=COLUMNS)


def _said(v: Any) -> str:
    if isinstance(v, (tuple, list)):
        return " / ".join(_said(x) for x in v)
    if isinstance(v, str) and len(v) == 64:
        return v[:12]
    return f"{v:,}" if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else f"{v:.6g}" if isinstance(v, float) else str(v)


# =========================================================================== the fitting side
def fitting(kept: Archive, name: str, folds: Sequence[int] = tuple(FOLDS)) -> pd.DataFrame:
    """The rows, the rules, the routes, the points and the lock of every fold, made again from the extraction."""
    from selective_cascade import glass_a0 as A
    lines = Lines()
    for k in folds:
        s, lock = kept.study(name, k), kept.run(name).lock(k)       # opening it has already compared its ids, rules, unions and routes, or stopped
        evidence = s.evidence
        first = B.matches(s.rules, s.X)
        step = np.array([r.step for r in s.rules] + ["abstain"])[B.routed(s.rules, first)]
        count = lambda m: (int(m.sum()), int(s.y[m].sum()))
        lines.say(k, "rows", "rows of the arbiter / subscribers", (lock["remainder"]["rows"], lock["remainder"]["positives"]), count(np.ones(len(s.y), bool)))
        lines.say(k, "rows", "rows of Pass 2 / subscribers", (evidence["remainder"]["rows"], evidence["remainder"]["positives"]), count(s.left))
        for r, said in zip(s.rules, [*lock["rules"]["pass1"], *lock["rules"]["pass2"]]):
            lines.say(k, "rules", f"{B.NAMES[r.step]}: {r.says}", (said["support_rows"], said["support_positives"]), count(first[:, r.number - 1]))
        for p in B.PASSES:
            mine = [i for i, r in enumerate(s.rules) if r.step == p]
            c = evidence["counts"][p]
            lines.say(k, "sets", f"{B.NAMES[p]}: rows / subscribers of its set where it was chosen", (c["routed_rows"], c["routed_positives"]), count(first[
                :, mine].any(axis=1) & s.learned[p]))
            asked = F.requirement(s.config, p)
            rows, subs = count(first[:, mine].any(axis=1) & s.learned[p])
            chosen = [r for r in s.rules if r.step == p]
            ok = not chosen or F.meets(asked, next(q for q in s.searches if q.key == p), F.novelty(s, p, s.of(p)[0], chosen))
            lines.say(k, "sets", f"{B.NAMES[p]}: its set meets every requirement for a set", True, ok)
        paths = lock["fitting_paths"]
        for c in A.CANDIDATES:
            on = {"filter": (), "filter+pass1": ("pass1",)}.get(c, B.PASSES)
            got = {p: count(step == p) if p in on else (0, 0) for p in B.PASSES}
            got["abstain"] = count(~np.isin(step, on))
            lines.say(k, "routes", f"{c}: rows / subscribers of Pass 1, Pass 2 and neither", [(paths[c][p]["rows"], paths[c][p]["positives"]) for p in got],
                      list(got.values()))
        of = kept.run(name).fits[k]["record"]["prepare"]
        points = _points({c: paths[c] for c in A.CANDIDATES}, int(of["fitting_rows"]), int(of["fitting_positives"]), kept.floors)
        for c, p in points.items():
            same = all(lock["points"][c][n] == p[n] for n in ("tp", "fp", "fn", "tn", "coverage", "precision", "npv", "effective_recall", "feasible"))
            lines.say(k, "points", f"{c}: coverage / precision / NPV / effective recall", [lock["points"][c][n] for n in _POINT], [p[n] for n in _POINT])
            lines.say(k, "points", f"{c}: all counts and measures of its point", True, same)
        choice = A.choose(points, kept.floors)
        lines.say(k, "lock", "status / candidate", (lock["status"], lock["candidate"]), (choice["status"], choice["candidate"]))
    return lines.frame()


_POINT = ("coverage", "precision", "npv", "effective_recall")


def _points(paths: Mapping[str, Mapping[str, Mapping[str, int]]], rows: int, subscribers: int, floors: Mapping[str, float]) -> Dict[str, Dict[str, Any]]:
    """The point of every candidate from its counts by route, by the functions of PR 47 and PR 48."""
    from selective5b import selective as sel
    from selective_cascade import glass_a0 as A
    out = {}
    for c, p in paths.items():
        n, s = (lambda *r: sum(p[x]["rows"] for x in r)), (lambda *r: sum(p[x]["positives"] for x in r))
        yes, no = ("filter_positive", "pass2"), ("filter_negative", "pass1")
        counts = dict(tp=s(*yes), fp=n(*yes) - s(*yes), fn=s(*no), tn=n(*no) - s(*no), abstained_positive=s("abstain"), abstained_negative=n("abstain") - s(
            "abstain"))
        point = sel.from_counts([counts.get(f, 0) for f in sel.COUNT_FIELDS], rows, subscribers)
        out[c] = dict(point, feasible=A.feasible(point, floors))
    return out


# =========================================================================== the outer rows
class Outer(NamedTuple):
    """The decisions of an arbiter on the outer rows. ``lines``: held against the record. ``edges``: where the score predicates lie among the outer scores.
    ``rules``: on how many open rows each rule and each of its conditions holds."""
    lines: pd.DataFrame
    edges: pd.DataFrame
    rules: pd.DataFrame


def outer(kept: Archive, name: str, run: Any) -> Outer:
    """The decisions of a configuration on the outer rows of every fold, from PR 47's sealed scores of these rows and the bins of its router. PR 48 gave its
    arbiter the same scores. So its actions and its traces have to come out byte for byte, and the digests of its record say whether they do."""
    from corrected_cascade.store import array_digest
    from selective_cascade import a0 as R, glass_a0 as A
    from shared.stage2.binning import RF_FEATURES_BINARY
    it = kept.run(name)
    need(it.outer is not None, f"{name} was never scored on outer rows")
    need(tuple(run.folds) == tuple(FOLDS), "PR 48 scored all five folds together. Open a run with all of them")
    lines, edges, rules, parts, status = Lines(), [], [], [], it.outer["record"]["status"]
    for k in FOLDS:
        lock, fold, fit = it.lock(k), run._opened(k), run.models(k)[1]
        lines.say(k, "outer", "the history behind the bins", it.fits[k]["record"]["prepare"]["engineer_reference_sha256"], fit.engineer.reference_.digest())
        bins = fit.engineer.transform(fold.X)[list(RF_FEATURES_BINARY)]
        given = [np.asarray(fold.stored[n]) for n in ("stage1_proba", "stage3_calibrated", "stage1_flag", "stage3_flag")]
        said = {c: A.decide(lock, c, *given, bins) for c in A.CANDIDATES}
        for c, d in said.items():
            need(np.array_equal(A.reconstruct(d, lock, c), d["action"]), f"{name}, fold {k}: its actions do not follow from their traces")
            lines.say(k, "outer", f"{c}: rows by route ({', '.join(A.PATH)})", [it.outer["record"]["folds"][str(k)]["paths"][c][p] for p in A.PATH], [int((
                d["path"] == v).sum()) for v in A.PATH.values()])
        traced = said[lock["candidate"] or A.CANDIDATES[2]]
        parts.append(dict({f"action.{c}": d["action"] for c, d in said.items()}, rows=fold.X.index.to_numpy(np.int64), fold=np.full(len(fold.X), k, np.int8),
                          **{f"trace.{f}": traced[f] for f in R.TRACE_FIELDS}))
        edges += _edges(k, lock, given, traced["remainder"])
        rules += _rules(k, lock, given, bins, traced["remainder"])
    whole = {n: np.concatenate([p[n] for p in parts]) for n in parts[0]}
    if status == "locked":
        whole["action.locked"] = whole["trace.action"].astype(np.int8)
    _rows(lines, whole, it.outer["record"]["folds"])
    form, streams = {n: (a.dtype.str, a.shape) for n, a in whole.items()}, it.outer["streams"]
    same = [n for n, said in streams.items() if form.get(n) == (said["dtype"], tuple(said["shape"]))]
    lines.say(None, "outer", "streams with the type and the shape of the record / others", (len(streams), 0), (len(same), len(set(whole) - set(streams))))
    for n, said in streams.items():
        lines.say(None, "outer, row by row", n, said["sha256"], array_digest(whole[n]) if n in whole else "not made")
    return Outer(lines.frame(), pd.DataFrame(edges), pd.DataFrame(rules))


def _rows(lines: Lines, whole: Mapping[str, np.ndarray], folds: Mapping[str, Any]) -> None:
    """Which rows these are and in which order, before any stream is compared. The ids are held against PR 47's registration of the outer rows, from which
    PR 48 took them. That record has a digest of its own kind (``stage4_nested``). The folds follow from the counts of PR 48's record."""
    from feature_research.stage4_nested import _array_digest
    from .. import manifest as M
    ids, common = whole["rows"], M.current()["populations"]["common_development"]
    lines.say(None, "outer", "rows, each once", (int(common["rows"]), True), (len(ids), len(np.unique(ids)) == len(ids)))
    lines.say(None, "outer", "the ids in the order of PR 47's registration", common["digests"]["rows"], _array_digest(ids))
    lines.say(None, "outer", "the rows stand fold after fold", True, np.array_equal(whole["fold"], np.repeat(np.arange(len(FOLDS)), [folds[str(k)][
        "rows"] for k in FOLDS])))


def _edges(k: int, lock: Mapping[str, Any], given: Sequence[np.ndarray], band: np.ndarray) -> List[Dict[str, Any]]:
    """Where the edges of the score predicates lie among the calibrated outer scores of the rows that the filter leaves open. The edges were learned on
    cross-fitted scores of the fitting rows, and the outer scores come from another model with steps of its own."""
    from selective_cascade import glass_a0 as A
    out = []
    for name, scores in (("lrprob", given[0]), ("ebmprob", given[1])):
        v = np.asarray(scores, float)[band]
        for edge, e in zip(("low to mid", "mid to high"), lock["edges"][name]):
            under, over = v[v <= e], v[v > e]
            near = np.array([np.nextafter(e, -np.inf), e, np.nextafter(e, np.inf)])
            p = A.score_predicates(near if name == "lrprob" else np.zeros(3), near if name == "ebmprob" else np.zeros(3), np.zeros(3), np.zeros(3),
                                   lock["edges"], pd.RangeIndex(3))
            below = f"{name}_low" if edge == "low to mid" else f"{name}_mid"
            out.append(
                dict(fold=k,
                     score=name,
                     edge=edge,
                     value=float(e),
                     open_rows=int(band.sum()),
                     at_or_below=len(under),
                     above=len(over),
                     equal=int((v == e).sum()),
                     next_below=float(under.max()) if len(under) else np.nan,
                     next_above=float(over.min()) if len(over) else np.nan,
                     steps=len(np.unique(v)),
                     inclusive=p[below].tolist() == [1, 1, 0] or lock["edges"][name][0] == lock["edges"][name][1]))
    return out


def _rules(k: int, lock: Mapping[str, Any], given: Sequence[np.ndarray], bins: pd.DataFrame, band: np.ndarray) -> List[Dict[str, Any]]:
    from selective_cascade import glass_a0 as A
    X = pd.concat([bins, A.score_predicates(given[0], given[1], given[2], given[3], lock["edges"], bins.index)], axis=1).loc[band]
    out = []
    for step in B.PASSES:
        for i, r in enumerate(lock["rules"][step], 1):
            met = {f"{c} = {v}": int((X[c] == int(v)).sum()) for c, v in sorted(map(tuple, r["conditions"]))}
            rule = B.Rule(i, step, tuple(sorted((c, int(v)) for c, v in r["conditions"])), float(r["precision"]))
            never = [c for c, n in met.items() if not n]
            out.append(
                dict(fold=k,
                     step=step,
                     number=i,
                     rule=rule.says,
                     scores=any(c in A.SCORE_PREDICATES for c, _ in rule.conditions),
                     open_rows=len(X),
                     matches=int(B.matches([rule], X)[:, 0].sum()),
                     rarest=min(met, key=met.get),
                     rarest_rows=min(met.values()),
                     never=", ".join(never)))
    return out


# =========================================================================== the candidates
def tasks(kept: Archive, name: str, folds: Sequence[int] = tuple(FOLDS), own: Optional[Sequence[int]] = None) -> Dict[Tuple[str, int], W.Task]:
    """The searches of Pass 2 that ``searches`` makes again: on the rows that the configuration itself had (in the folds ``own``, by default the same), and for
    R-1 also on those of GLASS-A0, on which PR 48's replay was made."""
    out = {}
    for k in folds:
        s = kept.study(name, k)
        for which, rows in (*([("its own rows", s)] if own is None or k in own else []),
                            *([("the rows of GLASS-A0", kept.study("GLASS-A0", k))] if name == "R-1" else [])):
            out[which, k] = W.Task(f"{name}, fold {k}, {which}", "pass2", rows.X.loc[rows.left], rows.y[rows.left], s.config, s.search, rows.scales())
    return out


def searches(kept: Archive,
             name: str,
             memory: Dict[str, Any],
             folds: Sequence[int] = tuple(FOLDS),
             at_once: Optional[int] = None,
             own: Optional[Sequence[int]] = None) -> pd.DataFrame:
    """What PR 48's generator makes of these rows now, against what its fits recorded, count by count. On the registered rows a search of R-1 takes about a
    minute, because it cuts nothing after two conditions."""
    lines, wanted = Lines(), tasks(kept, name, folds, own)
    done = W.do(list(wanted.values()), memory=memory, at_once=at_once)
    for (which, k), t in wanted.items():
        g = done[t.name].result
        c, by = g.candidates, {d["depth"]: d for d in g.depths}
        if which == "its own rows":
            lock = kept.run(name).lock(k)
            recorded = {d["depth"]: d for d in ((lock.get("generation") or {}).get("depths") or [])}
            for depth, r in sorted(recorded.items()):
                d, first = by.get(depth), depth == 2
                if d is None:
                    d = dict(parents=0, considered=0, accepted=0, distinct=0, kept=0, refused={}, rules=pd.DataFrame(columns=["precision", "support"]))
                lines.say(k, "searches", f"{depth} conditions: parents / looked at / accepted / different / kept",
                          [r[n] for n in ("parents", "considered", "accepted", "distinct", "beam")],
                          [d[n] for n in ("parents", "considered", "accepted", "distinct", "kept")], first or name in ("R-1", "G-2"))
                lines.say(k, "searches", f"{depth} conditions: refused, by reason", sorted(r["rejected"].items()), sorted(d["refused"].items()), first or
                          name in ("R-1", "G-2"))
                for n in ("precision", "support"):
                    lines.say(k, "searches", f"{depth} conditions: smallest, middle and largest {n}",
                              [r[n][q] for q in ("min", "median", "max")] if r[n] else [],
                              [float(q) for q in np.quantile(d["rules"][n], [0, .5, 1])] if len(d["rules"]) else [], first or name in ("R-1", "G-2"))
            said = ((lock.get("gate_rejections") or {}).get("pass2") or {}).get("totals")
            if said:
                lines.say(k, "gates", "candidates / passed", (said["candidates"], said["eligible"]), (len(c), int(c.eligible.sum())), False)
        elif k in kept.replayed:
            two, three, passed, _, _ = kept.replayed[k]
            lines.say(k, "PR 48's replay", "rules with 2 and 3 conditions / passed the gates, on the rows of GLASS-A0", (two, three, passed), (int(
                (c.depth == 2).sum()), int((c.depth == 3).sum()), int(c.eligible.sum())))
        chosen = [N.parsed(" & ".join(f"{a}={v}" for a, v in r["conditions"]))
                  for r in kept.run(name).lock(k)["rules"]["pass2"]] if which == "its own rows" else []
        have = {N.parsed(r) for r in g.universe.rule} | {N.parsed(r) for r in c[c.eligible].rule}
        if chosen:
            lines.say(k, "gates", "rules of its set among the candidates", len(chosen), sum(r in have for r in chosen), False)
    return lines.frame()


# =========================================================================== PR 48's frontier
def frontier(kept: Archive, folds: Sequence[int] = tuple(FOLDS)) -> pd.DataFrame:
    """The rules that PR 48's frontier found allowed on the rows of GLASS-A0, enumerated once more by its own functions, and its best set for R-1 recounted.
    That no larger set exists was proved by its solver, or not: that is recorded and not repeated."""
    from selective_cascade.corrections import pass2_frontier as PF
    lines, asked = Lines(), {**PF.R1, **(kept.frontier.get("asked") or {})}
    for k in folds:
        s, said = kept.study("GLASS-A0", k), kept.frontier["folds"][k]
        X, y = s.of("pass2")
        lang = PF.Language(list(X))
        p = PF.Population(X.to_numpy(bool), y.astype(bool), int(s.y.sum()), lang)
        lines.say(k, "frontier", "rows of Pass 2 / subscribers", (said["pass2_rows"], said["pass2_subscribers"]), (p.n, p.P))
        got = sorted((lang.name(i), int(lang.depth[i]), int(p.sup[i]), int(p.tp[i])) for i in p.admissible(**asked))
        old = sorted((r["definition"], r["depth"], r["support"], r["subscribers"]) for r in said["rules"])
        lines.say(k, "frontier", "allowed rules", len(old), len(got))
        lines.say(k, "frontier", "every allowed rule with its rows and subscribers", True, old == got)
        best = [N.parsed(r) for r in said["r1"]["rules"]]
        m = B.matches([B.Rule(i, "pass2", r, 0.) for i, r in enumerate(best)], X).any(axis=1) if best else np.zeros(len(X), bool)
        lines.say(k, "frontier", f"its best set for R-1 ({said['r1']['status']}): rows / subscribers", (said["r1"]["rows"], said["r1"]["subscribers"]),
                  (int(m.sum()), int(y[m].sum())))
    return lines.frame()


# =========================================================================== together
def summed(lines: pd.DataFrame) -> pd.DataFrame:
    """How many lines of each part agree. A line that may move and did is counted for itself."""
    out = []
    for part, g in lines.groupby("part", sort=False):
        out.append(
            dict(part=part, compared=len(g), agree=int(g.holds.sum()), may_differ=int((~g.holds & ~g.exact).sum()), contradict=int(
                (~g.holds & g.exact).sum())))
    return pd.DataFrame(out)


MEASURED = ("issued", "rows", "coverage", "precision", "npv", "effective_recall")


def measures(kept: Archive, names: Sequence[str] = NAMES) -> pd.DataFrame:
    """The evaluation that PR 48 recorded for each configuration on the outer rows, by its own report (``r1_report.outer_summary``). No label is read: the
    counts are recorded, and the measures are arithmetic on them."""
    from selective_cascade.corrections.r1_report import outer_summary
    out = []
    for n in (n for n in names if n in kept.runs):
        e = kept.run(n).evaluation
        d = (e or {}).get("descriptive") or e
        if d and "paths" in d:
            o = outer_summary(d["paths"])
            one, two = o["pass1"], o["pass2"]
            out.append(
                dict({m: o[m]
                      for m in MEASURED},
                     configuration=n,
                     pass1_rows=one["rows"],
                     pass1_leaked=one["subscribers"],
                     pass2_rows=two["rows"],
                     pass2_found=two["recovered_subscribers"],
                     pass2_precision=two["precision"]))
    return pd.DataFrame(out, columns=["configuration", *MEASURED, "pass1_rows", "pass1_leaked", "pass2_rows", "pass2_found", "pass2_precision"])
