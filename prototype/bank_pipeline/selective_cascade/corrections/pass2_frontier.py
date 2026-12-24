"""PR 48 Commit 4, Step 4A: the exhaustive Pass 2 frontier of the corrected symbolic router (zero estimator fits).

Every Pass 2 (SUBSCRIBE) conjunction the router's rule language allows is enumerated on a population: depth 1 to 3,
one bin per base family, at least one rule-eligible feature, each predicate at either level (PR 47's
``FeatureValidator``, read from a generator built with the configuration). Each rule's support and subscribers are
counted exactly (packed bitsets) and checked against the generator's own per-rule Pass 2 constraints float for float
(support, coverage cap, precision range, recall range rescaled to the arbiter population as ``_fit_oof_remainder``
rescales it). The admissible rules are a superset of what any beam can offer the selector, so:

* ``union_ilp`` (CBC, exact, on atoms) proves whether ANY selection meets a set of collective Pass 2 obligations
  (cardinality, novelty, union precision, union support); an infeasible answer over the exhaustive set is a ceiling
  of the depth-3 language on that population, whatever the generator, ranking or beam;
* ``frontier`` maps which obligations bind, one at a time and together;
* ``permutation_null`` repeats the enumeration with the labels permuted within the population, the chance level of
  the same statistics;
* ``composition`` describes the population each pass leaves (rows, subscribers, the EBM band, predicate lifts).

Nothing here fits an estimator or reads an outer label: it reads a zero-fit extraction (``glass_g2 extract``) or
arrays given by the caller. Used by R-1's S0, the development notebook and the Step 4A documentation.

    python -m selective_cascade.corrections.pass2_frontier --extract DIR --out FILE [--null N] [--replay] [--pass1]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .. import contract as K

#: the registered GLASS-A0 Pass 2 obligations (arbiter configuration) and the per-rule constraints
REGISTERED = dict(f_min=.20, s_min=25, cov_max=.99, r_min=.01, r_max=.35, p_union=.33, s_union=75, k_min=2, k_max=8,
                  novelty=.25)
#: R-1's diagnostic Pass 2 obligations (amendment 1.2.0): per-rule precision 0.15 and support 15, union precision 0.20
#: and support 50, one rule allowed; the recall bounds, coverage cap, novelty and at most 8 rules are the registered ones
R1 = dict(REGISTERED, f_min=.15, s_min=15, p_union=.20, s_union=50, k_min=1)
#: the loosened frontier: per-rule levels (precision, support, recall minimum) by collective levels (union precision,
#: union support), one rule allowed, novelty 0.25
LOOSE_RULES = ((.20, 25, .01), (.18, 20, .01), (.15, 15, .01), (.12, 10, .01))
LOOSE_UNION = ((.33, 25), (.25, 50), (.20, 50), (.15, 50))
#: the Pass 1 levels replayed (real generator and selector; GLASS-A0's arbiter otherwise)
PASS1_LEVELS = {"GLASS-A0": {}, "union NPV 0.95 (R-1)": dict(min_union_npv_pass1=.95),
                "union NPV 0.94": dict(min_union_npv_pass1=.94),
                "union NPV 0.94, rule precision 0.90, rule leakage 0.08":
                    dict(min_union_npv_pass1=.94, min_precision_not_subscribe=.90, max_subscriber_leakage_rate=.08),
                "union NPV 0.93, rule precision 0.90, rule leakage 0.10, union leakage 0.25, support 60":
                    dict(min_union_npv_pass1=.93, min_precision_not_subscribe=.90, max_subscriber_leakage_rate=.10,
                         max_union_leakage_rate_pass1=.25, min_support_pass1=60)}
POP = 256
#: the largest candidate set solved exactly (CBC's memory grows with the rules' coverage atoms)
MAX_CANDIDATES = 300
_POPCOUNT = np.unpackbits(np.arange(POP, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.int64)


def require(ok, message: str) -> None:
    K.require(ok, f"Pass 2 frontier: {message}")


# =========================================================================== the rule language
def validator():
    """PR 47's FeatureValidator as GLASS-A0's arbiter builds it (rule prefixes, base families)."""
    from glass_pipeline.glass_router.rule_generator.rule_logger import RuleLogger
    from .. import glass_a0 as A
    from . import stage2_dev as D
    from .glass_g2 import _EqualOrder
    cfg, _ = D.config_for("glass_a0")
    with contextlib.redirect_stdout(io.StringIO()):
        pipe = A.ArbiterPipeline(cfg, rf_model=_EqualOrder(37), rule_logger=RuleLogger(enabled=False),
                                 segment_builder=A.A0SegmentBuilder())
        gen = pipe._new_generator(recall_scale=1.0)
    return gen.validator


class Language:
    """Every structurally valid Pass 2 conjunction over ``columns`` (depth 1..max_depth): distinct base families and
    at least one rule-eligible feature, as ``check_depth3_constraints`` requires; each literal at level 1 or 0."""

    def __init__(self, columns: Sequence[str], val=None, max_depth: int = 3):
        val = val or validator()
        self.columns = [str(c) for c in columns]
        base = [val.extract_base_feature(c) for c in self.columns]
        elig = [any(c.startswith(p) for p in val.rule_prefixes) for c in self.columns]
        self.rules: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
        for d in range(1, max_depth + 1):
            for combo in itertools.combinations(range(len(self.columns)), d):
                if len({base[i] for i in combo}) < d or not any(elig[i] for i in combo):
                    continue
                for levels in itertools.product((1, 0), repeat=d):
                    self.rules.append((combo, levels))
        self.depth = np.array([len(c) for c, _ in self.rules], np.int8)

    def name(self, i: int) -> str:
        combo, levels = self.rules[i]
        return " & ".join(f"{self.columns[j]}={l}" for j, l in sorted(zip(combo, levels),
                                                                        key=lambda t: self.columns[t[0]]))

    def counts(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(support, subscribers) of every rule on (X boolean rows x columns, y boolean)."""
        X, y = np.asarray(X, bool), np.asarray(y, bool)
        require(X.shape[1] == len(self.columns) and len(y) == len(X), "the population does not match the columns")
        lit = {}
        for j in range(X.shape[1]):
            lit[(j, 1)], lit[(j, 0)] = np.packbits(X[:, j]), np.packbits(~X[:, j])
        pos, pair = np.packbits(y), {}
        sup, tp = np.empty(len(self.rules), np.int64), np.empty(len(self.rules), np.int64)
        for i, (combo, levels) in enumerate(self.rules):
            if len(combo) == 1:
                m = lit[(combo[0], levels[0])]
            else:
                key = ((combo[0], levels[0]), (combo[1], levels[1]))
                m = pair.get(key)
                if m is None:
                    m = pair[key] = lit[key[0]] & lit[key[1]]
                if len(combo) == 3:
                    m = m & lit[(combo[2], levels[2])]
            sup[i], tp[i] = _POPCOUNT[m].sum(), _POPCOUNT[m & pos].sum()
        return sup, tp

    def masks(self, X: np.ndarray, idx: Iterable[int]) -> np.ndarray:
        X = np.asarray(X, bool)
        out = []
        for i in idx:
            combo, levels = self.rules[int(i)]
            m = np.ones(len(X), bool)
            for j, l in zip(combo, levels):
                m &= X[:, j] if l else ~X[:, j]
            out.append(m)
        return np.array(out, bool).reshape(len(out), len(X))


def admissible(sup, tp, n: int, P: int, P_arbiter: int, *, f_min=.20, s_min=25, cov_max=.99, r_min=.01,
               r_max=.35, **_) -> np.ndarray:
    """The generator's per-rule Pass 2 constraints, float for float: support >= s_min, coverage <= cov_max, precision
    >= f_min and recall within [r_min, r_max] / recall_scale, recall_scale = P / P_arbiter (PR 47
    ``_new_generator``)."""
    sup, tp = np.asarray(sup), np.asarray(tp)
    scale = P / P_arbiter
    lo, hi = min(1.0, r_min / scale), min(1.0, r_max / scale)
    prec = np.where(sup > 0, tp / np.maximum(sup, 1), 0.0)
    rp = tp / P
    return (sup >= s_min) & (sup / n <= cov_max) & (prec >= f_min) & (rp >= lo) & (rp <= hi)


# =========================================================================== collective feasibility (exact)
def union_ilp(M: np.ndarray, y: np.ndarray, *, p_union=.33, s_union=75, k_min=2, k_max=8, novelty=.25,
              objective: str = "rows", time_limit: int = 300, **_) -> Dict[str, Any]:
    """The largest union (rows, or subscribers) of candidate rules (rows of boolean ``M``) meeting the selector's
    collective Pass 2 obligations: k_min..k_max rules; each keeps >= novelty of its rows, and >= 1 row, covered by no
    other selected rule (the selector's own exact atom formulation); union precision >= p_union (integer
    coefficients); union >= s_union rows. Exact on atoms (rows with identical rule membership). CBC with gapRel 0:
    'infeasible' is a proof; 'optimal' is the optimum."""
    import pulp
    M, y = np.asarray(M, bool), np.asarray(y, bool)
    R = int(M.shape[0])
    if R < k_min:
        return dict(status="infeasible", proof=f"{R} candidate(s) < the {k_min}-rule minimum", rules=[], rows=0,
                    subscribers=0, candidates=R)
    cov = M.any(0)
    keys, inv = np.unique(M[:, cov].T, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    na = np.bincount(inv, minlength=len(keys))
    ta = np.bincount(inv, weights=y[cov].astype(float), minlength=len(keys)).round().astype(int)
    A, deg = keys.T, keys.T.sum(0)
    prob = pulp.LpProblem("pass2_union", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{r}", cat="Binary") for r in range(R)]
    z = [pulp.LpVariable(f"z{a}", cat="Binary") for a in range(A.shape[1])]
    for a in range(A.shape[1]):
        members = np.flatnonzero(A[:, a])
        prob += z[a] <= pulp.lpSum(x[r] for r in members)
        for r in members:
            prob += z[a] >= x[r]
    size = (A * na).sum(1)
    # the selector's exact set-level novelty floor (NoveltyAnalyzer.add_floor_constraints): m_a = 1 when atom a is
    # covered by >= 2 selected rules; rule r's unique rows are size_r - sum of n_a m_a over its shared atoms
    m = {}
    for a in np.flatnonzero(deg >= 2):
        m[a] = pulp.LpVariable(f"m{a}", cat="Binary")
        prob += pulp.lpSum(x[r] for r in np.flatnonzero(A[:, a])) - 1 <= (min(int(deg[a]), int(k_max)) - 1) * m[a]
    for r in range(R):
        need = max(1, int(np.ceil(float(novelty) * int(size[r]) - 1e-9)))
        shared = [int(na[a]) * m[a] for a in np.flatnonzero(A[r]) if a in m]
        prob += int(size[r]) - pulp.lpSum(shared) >= need * x[r]
    rows = pulp.lpSum(int(na[a]) * z[a] for a in range(len(z)))
    subs = pulp.lpSum(int(ta[a]) * z[a] for a in range(len(z)))
    prob += 1000 * subs - int(round(1000 * float(p_union))) * rows >= 0
    prob += rows >= int(s_union)
    prob += pulp.lpSum(x) >= int(k_min)
    prob += pulp.lpSum(x) <= int(k_max)
    prob += rows if objective == "rows" else subs
    prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=int(time_limit), gapRel=0))
    status, sol = pulp.LpStatus[prob.status], prob.sol_status
    if status == "Optimal" and sol == 1:
        sel = [r for r in range(R) if x[r].value() > .5]
        u = M[sel].any(0)
        return dict(status="optimal", rules=sel, rows=int(u.sum()), subscribers=int(y[u].sum()), candidates=R)
    if status == "Infeasible":
        return dict(status="infeasible", proof="CBC: no selection meets the obligations", rules=[], rows=0,
                    subscribers=0, candidates=R)
    if sol == 2 and all(v.value() is not None for v in x):   # the time limit with an incumbent: a lower bound only
        sel = [r for r in range(R) if x[r].value() > .5]
        u = M[sel].any(0)
        if sel and u.sum() >= s_union and 1000 * y[u].sum() >= round(1000 * float(p_union)) * u.sum():
            return dict(status="feasible", detail="time limit: an incumbent, not a proven optimum", rules=sel,
                        rows=int(u.sum()), subscribers=int(y[u].sum()), candidates=R)
    return dict(status="unresolved", detail=f"CBC status {status}, solution status {sol}", rules=[], rows=0,
                subscribers=0, candidates=R)


# =========================================================================== one population
class Population:
    """One fold population for Pass 2: boolean predicates, labels, the arbiter population's subscribers (the recall
    denominator) and the exhaustive rule counts."""

    def __init__(self, X, y, P_arbiter: int, lang: Language, label: str = ""):
        self.X, self.y = np.asarray(X, bool), np.asarray(y, bool)
        self.n, self.P, self.P_arbiter, self.lang, self.label = len(self.y), int(self.y.sum()), int(P_arbiter), lang, label
        self.sup, self.tp = lang.counts(self.X, self.y)

    def admissible(self, **c) -> np.ndarray:
        return np.flatnonzero(admissible(self.sup, self.tp, self.n, self.P, self.P_arbiter, **dict(REGISTERED, **c)))

    def solve(self, idx=None, max_candidates: int = MAX_CANDIDATES, **c) -> Dict[str, Any]:
        """The exact optimum over the admissible rules (or ``idx``). Above ``max_candidates`` rules the model keeps the
        strongest (most subscribers, then precision, then support) and a found selection is reported ``feasible`` (a
        lower bound), an infeasible answer ``unresolved``: never a proof."""
        c = dict(REGISTERED, **c)
        idx = self.admissible(**c) if idx is None else np.asarray(idx, int)
        restricted = len(idx) > max_candidates
        if restricted:
            prec = self.tp[idx] / np.maximum(self.sup[idx], 1)
            order = np.lexsort((-self.sup[idx], -prec, -self.tp[idx]))
            idx = np.sort(idx[order[:max_candidates]])
        try:
            r = union_ilp(self.lang.masks(self.X, idx), self.y, **c)
        except Exception as exc:                            # e.g. the solver killed: never a proof
            r = dict(status="unresolved", detail=f"{type(exc).__name__}: {str(exc)[:160]}", rules=[], rows=0,
                     subscribers=0, candidates=int(len(idx)))
        if restricted:
            r["restricted_to"] = int(max_candidates)
            r["status"] = {"optimal": "feasible", "infeasible": "unresolved"}.get(r["status"], r["status"])
        r["rules"] = [dict(definition=self.lang.name(idx[j]), depth=int(self.lang.depth[idx[j]]),
                           support=int(self.sup[idx[j]]), subscribers=int(self.tp[idx[j]]),
                           precision=float(self.tp[idx[j]] / self.sup[idx[j]])) for j in r["rules"]]
        if r["rows"]:
            r["precision"] = r["subscribers"] / r["rows"]
        return r

    def summary(self, **c) -> Dict[str, Any]:
        """Admissible rules by depth, and the best single-rule precision at the support levels that matter."""
        idx = self.admissible(**c)
        d = self.lang.depth[idx]
        prec = np.where(self.sup > 0, self.tp / np.maximum(self.sup, 1), 0.0)
        valid = self.lang.depth >= 1
        best = {str(s): (float(prec[valid & (self.sup >= s)].max()) if (valid & (self.sup >= s)).any() else None)
                for s in (25, 50, 75, 100)}
        return dict(rows=self.n, subscribers=self.P, rate=self.P / self.n, arbiter_subscribers=self.P_arbiter,
                    language=len(self.lang.rules), admissible=int(len(idx)),
                    admissible_by_depth={str(k): int((d == k).sum()) for k in (1, 2, 3)},
                    rules_at_union_precision={str(s): int(((self.sup >= s) & (prec >= REGISTERED["p_union"])).sum())
                                              for s in (25, 50, 75)},
                    best_precision_at_support=best)


# =========================================================================== the frontier
#: one-at-a-time and combined departures from the registered obligations (keys of ``union_ilp`` / ``admissible``)
GRID = (
    ("registered", {}),
    ("union support 50", dict(s_union=50)),
    ("union support 25", dict(s_union=25)),
    ("one rule", dict(k_min=1)),
    ("novelty 0", dict(novelty=0.0)),
    ("per-rule precision 0.15", dict(f_min=.15)),
    ("union support 25, one rule", dict(s_union=25, k_min=1)),
    ("union support 50, one rule", dict(s_union=50, k_min=1)),
    ("union support 25, one rule, novelty 0", dict(s_union=25, k_min=1, novelty=0.0)),
    ("R-1 (diagnostic obligations)", {k: v for k, v in R1.items() if v != REGISTERED[k]}),
)
R1_KEY = "R-1 (diagnostic obligations)"
PRECISION_STEPS = (.32, .30, .28, .26, .24, .22, .20)


def frontier(pop: Population, time_limit: int = 120) -> Dict[str, Any]:
    """Which collective obligations bind: the exact optimum under each departure in ``GRID`` over the exhaustive
    admissible set, and the highest union precision (on a 0.02 grid) that a union of >= 75 rows of >= 2 rules can
    reach."""
    out = {name: pop.solve(time_limit=time_limit, **c) for name, c in GRID}
    best = None
    for p in PRECISION_STEPS:
        r = pop.solve(p_union=p, time_limit=time_limit)
        if r["status"] == "optimal":
            best = dict(p_union=p, rows=r["rows"], subscribers=r["subscribers"], precision=r["precision"],
                        rules=len(r["rules"]))
            break
    return dict(grid=out, max_union_precision_at_registered_support=best)


def permutation_null(pop: Population, n: int = 40, seed: int = 20261223, obligations=None,
                     time_limit: int = 60) -> Dict[str, Any]:
    """The same statistics with the labels permuted within the population (chance level): admissible rules, rules at
    the union precision, and R-1's optimum."""
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(int(n)):
        q = Population(pop.X, rng.permutation(pop.y), pop.P_arbiter, pop.lang)
        s = q.summary()
        r = q.solve(time_limit=time_limit, **(obligations or R1))
        stats.append(dict(admissible=s["admissible"], at_union_precision_25=s["rules_at_union_precision"]["25"],
                          best_precision_25=s["best_precision_at_support"]["25"],
                          r1_feasible=r["status"] in ("optimal", "feasible"), r1_rows=r["rows"],
                          r1_subscribers=r["subscribers"], status=r["status"]))
    def q(k):
        v = np.array([s[k] for s in stats], float)
        return dict(mean=float(v.mean()), q95=float(np.quantile(v, .95)), max=float(v.max()))
    return dict(permutations=int(n), seed=int(seed), admissible=q("admissible"),
                at_union_precision_25=q("at_union_precision_25"), best_precision_25=q("best_precision_25"),
                r1_feasible_share=float(np.mean([s["r1_feasible"] for s in stats])),
                r1_unresolved=int(sum(s["status"] == "unresolved" for s in stats)),
                r1_subscribers=q("r1_subscribers"))


def null_levels(pop: Population, n: int = 20, seed: int = 20261224, time_limit: int = 60) -> Dict[str, Any]:
    """Chance level of the loosened frontier at R-1's per-rule floors: for every collective level of ``LOOSE_UNION``,
    the real optimum against the optimum on ``n`` label permutations within the population (rows, subscribers and
    how many permutations admit a selection)."""
    fm, sm, rm = R1["f_min"], R1["s_min"], R1["r_min"]
    levels = [dict(R1, p_union=pu, s_union=su) for pu, su in LOOSE_UNION]
    real = [pop.solve(time_limit=time_limit, **c) for c in levels]
    rng = np.random.default_rng(seed)
    perm = [[] for _ in levels]
    for _ in range(int(n)):
        q = Population(pop.X, rng.permutation(pop.y), pop.P_arbiter, pop.lang)
        for j, c in enumerate(levels):
            r = q.solve(time_limit=time_limit, **c)
            perm[j].append((r["status"], r["rows"], r["subscribers"]))
    out = {}
    for (pu, su), r, ps in zip(LOOSE_UNION, real, perm):
        subs = np.array([x[2] for x in ps], float)
        out[f"union {pu}/{su}"] = dict(real=dict(status=r["status"], rows=r["rows"], subscribers=r["subscribers"]),
                                       permutations=int(n), admitting=int(sum(x[0] in ("optimal", "feasible") for x in ps)),
                                       unresolved=int(sum(x[0] == "unresolved" for x in ps)),
                                       subscribers=dict(mean=float(subs.mean()), q95=float(np.quantile(subs, .95)),
                                                        max=float(subs.max())),
                                       real_above_every_permutation=bool(r["subscribers"] > subs.max()))
    return dict(rule_floors=dict(f_min=fm, s_min=sm, r_min=rm), seed=int(seed), levels=out)


def composition(X, y, ebm_p, columns: Sequence[str]) -> Dict[str, Any]:
    """The population a pass leaves: rows, subscribers, the calibrated EBM band and the best predicate lifts."""
    X, y, e = np.asarray(X, bool), np.asarray(y, bool), np.asarray(ebm_p, float)
    rate = y.mean()
    lifts = []
    for j, c in enumerate(columns):
        for lv in (1, 0):
            m = X[:, j] if lv else ~X[:, j]
            if m.sum() >= 25:
                lifts.append(dict(predicate=f"{c}={lv}", rows=int(m.sum()), rate=float(y[m].mean()),
                                  lift=float(y[m].mean() / rate)))
    lifts.sort(key=lambda d: -d["lift"])
    return dict(rows=int(len(y)), subscribers=int(y.sum()), rate=float(rate),
                ebm_p=dict(min=float(e.min()), median=float(np.median(e)), max=float(e.max())),
                best_lift=lifts[0]["lift"] if lifts else None, levels_with_lift_ge_2=int(sum(d["lift"] >= 2 for d in lifts)),
                top_levels=lifts[:5])


# =========================================================================== integrated (fitting-side) effects
def _mask(columns: Sequence[str], X: np.ndarray, conditions) -> np.ndarray:
    m = np.ones(len(X), bool)
    for c, v in conditions:
        m &= X[:, list(columns).index(str(c))] == bool(int(v))
    return m


def integrated(point: Mapping[str, Any], y: np.ndarray, pass1: np.ndarray, pass2: Optional[np.ndarray]
               ) -> Dict[str, Any]:
    """The fold's in-sample integrated point when the arbiter issues ``pass1`` (NOT SUBSCRIBE) and then ``pass2``
    (SUBSCRIBE, first issued after Pass 1) on its population, added to the fold lock's filter-only counts
    (``point``: the lock record's ``points['filter']``). Exact for the fitting lock's arithmetic."""
    y = np.asarray(y, bool)
    p2 = np.zeros(len(y), bool) if pass2 is None else (np.asarray(pass2, bool) & ~pass1)
    R1, L1, R2, S2 = int(pass1.sum()), int(y[pass1].sum()), int(p2.sum()), int(y[p2].sum())
    tp, fp = point["tp"] + S2, point["fp"] + R2 - S2
    tn, fn = point["tn"] + R1 - L1, point["fn"] + L1
    pos, rows = point["positives"], point["rows"]
    return dict(pass1_rows=R1, pass1_subscribers=L1, pass1_npv=(1 - L1 / R1) if R1 else None, pass2_rows=R2,
                pass2_subscribers=S2, pass2_precision=(S2 / R2) if R2 else None,
                precision=tp / (tp + fp), npv=tn / (tn + fn), effective_recall=tp / pos,
                coverage=(point["kept"] + R1 + R2) / rows,
                meets=dict(precision=tp >= .33 * (tp + fp), npv=tn >= .957 * (tn + fn), effective_recall=tp >= .63 * pos))


def loose_frontier(pop: Population, X: np.ndarray, y: np.ndarray, pass1: np.ndarray, point=None,
                   time_limit: int = 60) -> Dict[str, Any]:
    """The loosened Pass 2 frontier: the exact optimum (or a time-limited incumbent) for every per-rule level by
    collective level, and, with the lock's filter-only ``point``, the integrated effect of deploying it after
    ``pass1``."""
    out = {}
    for fm, sm, rm in LOOSE_RULES:
        idx = pop.admissible(f_min=fm, s_min=sm, r_min=rm)
        for pu, su in LOOSE_UNION:
            c = dict(f_min=fm, s_min=sm, r_min=rm, p_union=pu, s_union=su, k_min=1)
            r = pop.solve(idx=idx, time_limit=time_limit, **c)
            e = dict(c, admissible=int(len(idx)), status=r["status"], rows=r["rows"], subscribers=r["subscribers"],
                     rules=[x["definition"] for x in r["rules"]])
            if point is not None and r["status"] in ("optimal", "feasible"):
                want = set(e["rules"])
                e["integrated"] = integrated(point, y, pass1, pop.lang.masks(X, [i for i in idx
                                                                                 if pop.lang.name(i) in want]).any(0))
            out[f"rule {fm}/{sm} | union {pu}/{su}"] = e
    return out


# =========================================================================== the extraction, per fold
def fold_report(f: Mapping[str, Any], lang: Language, *, null: int = 0, lock: Optional[Mapping[str, Any]] = None,
                loose: bool = True, null_levels_n: int = 0) -> Dict[str, Any]:
    """Every frontier statistic of one extraction fold (``stage2_dev.load_extract`` folds): the Pass 2 population
    (the Commit 2 OOF Pass 1 remainder) and, as the bound on any Pass 1 change, the whole arbiter population; with
    the fold's Commit 2 ``lock``, the loosened frontier's integrated effects after the deployed Pass 1."""
    X, y, p2 = np.asarray(f["X"].to_numpy(), bool), np.asarray(f["y"], bool), np.asarray(f["pass2"], bool)
    P_arb = int(y.sum())
    out = {}
    for label, m in (("pass2_population", p2), ("arbiter_population", np.ones(len(y), bool))):
        pop = Population(X[m], y[m], P_arb, lang, label)
        out[label] = dict(summary=pop.summary(), frontier=frontier(pop),
                          composition=composition(X[m], y[m], np.asarray(f["ebm_p"])[m], lang.columns))
        if null and label == "pass2_population":
            out[label]["null"] = permutation_null(pop, n=null)
        if null_levels_n and label == "pass2_population":
            out[label]["null_levels"] = null_levels(pop, n=null_levels_n)
        if loose and label == "pass2_population":
            pass1 = np.zeros(len(y), bool)
            point = None
            if lock is not None:
                for r in lock["rules"]["pass1"]:
                    pass1 |= _mask(lang.columns, X, r["conditions"])
                point = lock["points"]["filter"]
                out["commit2"] = dict(status=lock["status"], candidate=lock["candidate"],
                                      filter_pass1=integrated(point, y, pass1, None))
            out[label]["loose"] = loose_frontier(pop, X, y, pass1, point)
    routed = ~p2
    out["oof_pass1_routed"] = dict(rows=int(routed.sum()), subscribers=int(y[routed].sum()),
                                   npv=float(1 - y[routed].mean()) if routed.any() else None,
                                   arbiter_base_npv=float(1 - y.mean()))
    return out


def pass1_levels(extract: Path, levels: Optional[Mapping[str, Mapping[str, Any]]] = None,
                 folds: Sequence[int] = range(5), lock_points: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Pass 1 at each level, replayed in-sample on the whole arbiter population with the real generator, evaluator
    and selector (GLASS-A0's arbiter otherwise; equal feature order; zero estimator fits), with the integrated
    filter+pass1 point and, on the rows it leaves (an in-sample stand-in for the OOF remainder), the exact Pass 2
    optimum under R-1's obligations and the integrated filter+pass1+pass2 point."""
    import dataclasses
    import pandas as pd
    from glass_pipeline.glass_router.rule_generator.rule_logger import RuleLogger
    from .. import glass_a0 as A
    from . import stage2_dev as D
    from .glass_g2 import _EqualOrder
    ex = D.load_extract(extract)
    base, _ = D.config_for("glass_a0")
    levels = dict(levels or PASS1_LEVELS)
    if lock_points is None:
        from .glass_g1 import commit2_locks
        lock_points = {k: f["points"]["filter"] for k, f in commit2_locks()["folds"].items()}
    out, lang = {}, None
    for k in folds:
        f = ex["folds"][k]
        Xdf = f["X"]
        X, y = Xdf.to_numpy().astype(bool), np.asarray(f["y"]).astype(int)
        lang = lang or Language(list(Xdf.columns))
        out[str(k)] = {}
        for name, over in levels.items():
            cfg = dataclasses.replace(base, **dict(over))
            with contextlib.redirect_stdout(io.StringIO()):
                pipe = A.ArbiterPipeline(cfg, rf_model=_EqualOrder(X.shape[1]), rule_logger=RuleLogger(enabled=False),
                                         segment_builder=A.A0SegmentBuilder())
                try:
                    rules = pipe._fit_pass1_only(Xdf, pd.Series(y, index=Xdf.index), pipe.rule_generator,
                                                 pipe.rule_evaluator, pipe.ilp_selector)
                    error = None
                except Exception as exc:                    # a proven-infeasible Pass 1 selects nothing
                    rules, error = [], f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
            p1 = pipe._rules_mask(rules, Xdf) if rules else np.zeros(len(y), bool)
            point = lock_points[str(k)]
            pop = Population(X[~p1], y[~p1].astype(bool), int(y.sum()), lang)
            idx = pop.admissible(**R1)
            r = pop.solve(idx=idx, time_limit=90, **R1)
            e = dict(overrides=dict(over), rules=[" & ".join(f"{a}={b}" for a, b in sorted(x.segment)) for x in rules],
                     error=error, filter_pass1=integrated(point, y, p1, None),
                     remainder=dict(rows=int((~p1).sum()), subscribers=int(y[~p1].sum())),
                     pass2_r1=dict(status=r["status"], rows=r["rows"], subscribers=r["subscribers"],
                                   rules=[x["definition"] for x in r["rules"]]))
            if r["status"] in ("optimal", "feasible"):
                want = {x["definition"] for x in r["rules"]}
                e["filter_pass1_pass2"] = integrated(point, y, p1, lang.masks(X, [i for i in idx
                                                                                  if lang.name(i) in want]).any(0))
            out[str(k)][name] = e
    return dict(kind="pr48_pass1_levels", estimator_fits=0, population="in-sample arbiter population",
                levels={k: dict(v) for k, v in levels.items()}, folds=out)


def report(extract: Path, *, null: int = 0, folds: Sequence[int] = range(5), locks: Optional[Mapping[str, Any]] = None,
           loose: bool = True, null_levels_n: int = 0) -> Dict[str, Any]:
    """The frontier of every fold; ``locks``: the Commit 2 lock record (default: authenticated through the accepted
    Commit 2 evaluation when ``loose``), for the integrated effects."""
    from . import stage2_dev as D
    ex = D.load_extract(extract)
    if loose and locks is None:
        from .glass_g1 import commit2_locks
        locks = commit2_locks()
    lang = None
    out = {}
    for k in folds:
        f = ex["folds"][k]
        lang = lang or Language(list(f["X"].columns))
        out[str(k)] = fold_report(f, lang, null=null, lock=(locks or {}).get("folds", {}).get(str(k)), loose=loose,
                                  null_levels_n=null_levels_n)
    return dict(kind="pr48_pass2_frontier", estimator_fits=0, outer_rows_read=0, extract=str(extract),
                registered=REGISTERED, r1=R1, language=dict(rules=len(lang.rules), max_depth=3), folds=out)


def replay(extract: Path, profiles: Sequence[str] = ("glass_a0", "g2", "r1"), folds: Sequence[int] = range(5)
           ) -> Dict[str, Any]:
    """Pass 2 regenerated and re-solved under each profile with the real generator, evaluator, gates and selector
    (``stage2_dev.replay_pass2``, zero estimator fits): candidates and eligible rules by depth, gate failures and the
    selection, per fold. The stand-in ranker orders features equally; the fit's fold forest changes only ties."""
    from . import stage2_dev as D
    ex = D.load_extract(extract)
    out: Dict[str, Any] = {}
    for prof in profiles:
        out[prof] = {}
        for k in folds:
            r = D.replay_pass2(ex["folds"][k], prof, solve=True)
            c, sel = r["candidates"], r["selection"] or {}
            depth = (lambda m: {str(d): int((c["depth"][m] == d).sum()) for d in (1, 2, 3)}) if len(c) else None
            out[prof][str(k)] = dict(
                pass2_rows=r["pass2_rows"], pass2_subscribers=r["pass2_subscribers"], candidates=int(len(c)),
                by_depth=depth(slice(None)) if depth else {"1": 0, "2": 0, "3": 0},
                eligible=int(c["eligible"].sum()) if len(c) else 0,
                eligible_by_depth=depth(c["eligible"].to_numpy()) if depth else {"1": 0, "2": 0, "3": 0},
                fails_precision=int(c["fails_precision"].sum()) if len(c) else 0,
                fails_recall=int(c["fails_recall"].sum()) if len(c) else 0,
                selection=dict(status=sel.get("status"), rules=sel.get("rules"), union_rows=sel.get("union_rows"),
                               union_subscribers=sel.get("union_subscribers"),
                               message=(sel.get("message") or "")[:200] or None))
    return dict(kind="pr48_pass2_replay", estimator_fits=0, profiles=list(profiles), folds=out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m selective_cascade.corrections.pass2_frontier",
                                 description="The exhaustive Pass 2 frontier on a zero-fit extraction (no estimator fit)")
    ap.add_argument("--extract", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--null", type=int, default=40, help="label permutations per fold (0: none)")
    ap.add_argument("--replay", action="store_true",
                    help="also replay Pass 2 under GLASS-A0, G-2 and R-1 (real generator and selector; zero fits)")
    ap.add_argument("--folds", default="0,1,2,3,4", help="comma-separated folds (default all five)")
    ap.add_argument("--null-levels", type=int, default=0,
                    help="label permutations at every loosened union level (R-1's rule floors; 0: none)")
    ap.add_argument("--pass1", action="store_true",
                    help="also replay Pass 1 at loosened levels with the Pass 2 optimum on its remainder (zero fits)")
    a = ap.parse_args(argv)
    try:
        folds = [int(x) for x in a.folds.split(",")]
        rep = report(a.extract, null=a.null, folds=folds, null_levels_n=a.null_levels)
        if a.replay:
            rep["replay"] = replay(a.extract, folds=folds)
        if a.pass1:
            rep["pass1_levels"] = pass1_levels(a.extract, folds=folds)
    except K.ContractError as exc:
        print(f"FAILED: {exc}")
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps(dict(out=str(a.out), folds={k: dict(
        admissible=v["pass2_population"]["summary"]["admissible"],
        registered=v["pass2_population"]["frontier"]["grid"]["registered"]["status"],
        r1=v["pass2_population"]["frontier"]["grid"][R1_KEY]["status"])
        for k, v in rep["folds"].items()}, estimator_fits=0), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
