"""Which rules a pass could choose from, and why the others fell out. PR 37's own generator, evaluator, gates and selector do the work, on the rows of a
``Study``. This module calls them in their order and writes down what each of them did.

**No model is fitted.** A real fit orders the bins by a random forest before it searches. Here every bin counts the same (PR 48's ``_EqualOrder``), so they
are tried in the order of the columns. Each parent is extended by every bin in both ways, whatever the order. So the order decides nothing about which rules
are looked at, accepted or refused at depth 2. It only breaks ties at the edge of the beam.

**The way of a rule**, with the words that the tables use:

=================  ==================================================================================================================================
one condition      every bin at 1 and at 0. Nothing is asked but the structure, and none of them becomes a candidate
two conditions     Pass 1: refused above a share of leaked subscribers. Pass 2: only the structure is asked, and at least one bin that rules are made of.
                   Support, precision and recall are **not** asked yet
beam               of the accepted rules the 100 with the highest score stay. For Pass 2 that score is TP^4 / (P^3 N): it counts subscribers and nothing else
three conditions   all requirements for a single rule, one after the other. The first one that fails is the reason, and what follows it is not asked
structure          the selector leaves out a rule that uses one feature twice, before it asks anything else. The search makes none, so none is expected
gates              the selector asks all its requirements of every candidate that is left, also of those with two conditions. So one rule can fail several
universe           equal rules and rules that match the same rows become one. The solver chooses from what is left
=================  ==================================================================================================================================

**Two ways of counting.** During the search the reasons exclude one another, so they add up to the rules that were refused. At the gates they overlap, and
only the number of refused rules counts each of them once. ``ledger`` and ``gates`` say which one a number is, and ``Generated.adds_up`` holds the
whole account against itself."""
from __future__ import annotations

import contextlib
import io
import threading
from types import MappingProxyType
from typing import Any, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .. import rulebook as B

PASS = MappingProxyType(dict(pass1=0, pass2=1))
MODE = MappingProxyType(dict(pass1="precision_first", pass2="recall_first"))
#: The checks of the generator in the order in which it asks them, by pass and by what kind of depth it is. The names are those of its rejection counts.
FULL = MappingProxyType(dict(
    pass1=("duplicate_base_features", "insufficient_support", "coverage_cap", "precision_range", "leakage_rate", "leakage_absolute"),
    pass2=("duplicate_base_features", "missing_rule_feature", "insufficient_support", "coverage_cap", "precision_range", "recall_min", "recall_cap")))
LIGHT = MappingProxyType(dict(pass1=("duplicate_base_features", "extreme_leakage_depth2"), pass2=("duplicate_base_features", "missing_rule_feature")))
#: The same for the Pass 2 searches of PR 48 at two conditions: G-2 asks everything there, and R-1 the support.
SEARCHES = MappingProxyType(dict(pr47=LIGHT["pass2"], g2=FULL["pass2"], r1=(*LIGHT["pass2"], "insufficient_support")))
#: What the search counts as a refusal before it asks any check: the same conditions a second time under one parent (``BeamSearch.expand_rule``).
AGAIN = "duplicate_segment"
#: PR 48's recorders replace methods of the sealed classes for as long as they are open, and the output is redirected, all of it for the whole process. So two
#: searches in one process wait for each other. ``work`` gives each a process of its own.
_ONE = threading.Lock()
#: What a check asks, and the settings behind it.
CHECKS = MappingProxyType(dict(
    duplicate_base_features=("Each feature is used once", ()), missing_rule_feature=("At least one bin that rules are made of", ()),
    extreme_leakage_depth2=("Leaked subscribers, light check", ("max_leakage_rate_depth2", "max_leakage_fraction_depth2")),
    insufficient_support=("Fewest rows", ("min_support",)), coverage_cap=("Largest share of the rows", ("max_coverage",)),
    precision_range=("Share of the right class", ("min_precision", "max_precision")), leakage_rate=("Share of leaked subscribers", (
        "max_subscriber_leakage_rate", )), leakage_absolute=("Number of leaked subscribers", ("max_subscriber_leakage_absolute", )),
    recall_min=("Smallest share of the subscribers", ("min_recall_subscribe", )), recall_cap=("Largest share of the subscribers", ("max_recall_subscribe", ))))


class Generated(NamedTuple):
    """What the search of one pass gave on some rows. ``depths`` has one entry for each length of a rule with its account and its accepted rules,
    ``candidates`` one line for each rule that came to the selector."""
    step: str
    rows: int
    subscribers: int
    scales: Tuple[float, float]
    depths: Tuple[Mapping[str, Any], ...]
    made: int                                                        # rules that the search handed on
    evaluated: int                                                   # those that the evaluator kept
    candidates: pd.DataFrame
    calls: Mapping[str, Any]                                         # the thresholds that were asked, by name, as they applied on these rows
    chosen: Optional[Mapping[str, Any]] = None                       # what the solver said, if it was asked
    broken: Tuple[str, ...] = ()                                     # rules that the selector left out for their structure, before any gate

    @property
    def universe(self) -> pd.DataFrame:
        """The rules that the solver can choose from."""
        return self.candidates[self.candidates.universe]

    def adds_up(self) -> pd.DataFrame:
        """The account held against itself: every rule that was looked at is somewhere."""
        out = []
        say = lambda what, whole, parts: out.append(dict(what=what, whole=int(whole), parts=int(sum(parts)), holds=int(whole) == int(sum(parts))))
        for d in self.depths:
            n = f"{B.NAMES[self.step]}, {d['depth']} conditions"
            say(f"{n}: looked at = no row + refused + accepted", d["considered"], [d["empty"], *d["refused"].values(), d["accepted"]])
            say(f"{n}: accepted = different + found again", d["accepted"], [d["distinct"], d["again"]])
            say(f"{n}: different = kept + cut by the beam", d["distinct"], [d["kept"], d["cut"]])
        c = self.candidates
        say(f"{B.NAMES[self.step]}: handed on = kept at every length", self.made, [d["kept"] for d in self.depths])
        say(f"{B.NAMES[self.step]}: handed on = evaluated + too few rows", self.made, [self.evaluated, self.made - self.evaluated])
        say(f"{B.NAMES[self.step]}: evaluated = came to the gates + left out for its structure", self.evaluated, [len(c), len(self.broken)])
        say(f"{B.NAMES[self.step]}: came to the gates = passed them + refused there", len(c), [int(c.eligible.sum()), int((~c.eligible).sum())])
        say(f"{B.NAMES[self.step]}: passed = for the solver + the same as another one", int(c.eligible.sum()), [int(c.universe.sum()), int((
            c.eligible & ~c.universe).sum())])
        return pd.DataFrame(out)


def definition(rule: Any) -> str:
    """A rule as its conditions in one order, whatever the process."""
    return " & ".join(f"{c}={v}" for c, v in B.conditions(rule.segment))


def verdicts(rules: Sequence[Any], calls: Sequence[Mapping[str, Any]], said: Sequence[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    """What the gates said of each of these rules, by the rule and not by its place. ``rules``: those that had to come to the gates, in the order of the
    selector. ``calls`` and ``said``: what PR 48's recorder has noted. Every rule needs exactly one verdict, about its own numbers, and there may be no
    other one."""
    def hold(ok: Any, why: str) -> None:
        if not ok:
            raise B.EvidenceError(f"The account of this search cannot be used: {why}")
    names, seen = [definition(r) for r in rules], [str(c["definition"]) for c in said]
    twice = lambda given: sorted({n for n in given if given.count(n) > 1}) if len(set(given)) < len(given) else []
    hold(not twice(names), f"{len(twice(names))} rules stand twice among the candidates")
    hold(len(calls) == bool(rules), f"the gates were asked {len(calls)} times, and {int(bool(rules))} times were expected")
    hold(not twice(seen), f"the gates have two verdicts about {len(twice(seen))} rules")
    lost, more = set(names) - set(seen), set(seen) - set(names)
    hold(not lost, f"{len(lost)} of {len(names)} candidates did not come to the gates")
    hold(not more, f"the gates have a verdict about {len(more)} rules that are no candidates")
    hold(seen == names, "the gates were asked in another order than the selector has")
    for r, c in zip(rules, said):
        own = dict(support=int(r.support), precision=float(r.precision), recall=float(r.recall), coverage=float(r.coverage))
        hold(own == dict(support=c["support"], **{n: c["metrics"][n] for n in ("precision", "recall", "coverage")}),
             "a verdict is about other numbers than its rule has")
        hold((c["reason"] is None) == all(c["gates"].values()), "a verdict contradicts its own gates")
    return dict(zip(seen, said))


def parsed(text: str) -> Tuple[Tuple[str, int], ...]:
    """``behav_hot=1 & campaign_fresh=0`` as conditions."""
    out = []
    for part in str(text).replace(" and ", " & ").split("&"):
        name, eq, value = part.strip().partition("=")
        if not eq or value.strip() not in ("0", "1"):
            raise ValueError(f"{text!r}: write a rule as behav_hot=1 & campaign_fresh=0")
        out.append((name.strip(), int(value)))
    return tuple(sorted(out))


# =========================================================================== the sealed parts
def _router(config: Any, search: str, width: int):
    """An unfitted router of the class that a fit would use, with a ranking that prefers no bin. ``search`` is ``pr47`` for the corrected cascade, and
    ``a0``, ``g2`` or ``r1`` for the arbiter of PR 48, which may use score predicates as well."""
    from glass_pipeline.glass_router.pipeline.glass_router_pipeline import GlassRouterPipeline
    from glass_pipeline.glass_router.rule_generator.rule_logger import RuleLogger
    from selective_cascade.corrections.glass_g2 import _EqualOrder
    more: Dict[str, Any] = dict(rf_model=_EqualOrder(width), rule_logger=RuleLogger(enabled=False))
    if search == "pr47":
        return GlassRouterPipeline(config, **more)
    from selective_cascade import glass_a0 as A
    from selective_cascade.corrections import glass_g2 as G2, glass_r1 as R1
    return dict(a0=A.ArbiterPipeline, g2=G2.G2ArbiterPipeline, r1=R1.R1ArbiterPipeline)[search](config, segment_builder=A.A0SegmentBuilder(), **more)


def _recorder():
    """PR 48's generation recorder for both passes and every search. It wraps the beam search for as long as it is open, and changes nothing."""
    from selective_cascade.corrections import glass_g2 as G2

    class Recorder(G2.GenerationRecorder):
        def _record(self, bs, args, kwargs, out) -> None:
            call = dict(zip(self.NAMES, args), **kwargs)
            rules, said = out
            distinct = bs.deduplicate_rules(list(rules))
            kept = {id(r) for r in bs.prune_beam(list(distinct))}
            order = sorted(distinct, key=lambda r: r._beam_score, reverse=True)
            refused = {k[len("rejected_"):]: int(v) for k, v in said.items() if k.startswith("rejected_")}
            looked, accepted = int(said.get("total_considered", 0)), int(said.get("accepted", 0))
            self.depths.append(
                dict(step="pass2" if call["predicted_class"] else "pass1",
                     depth=int(call["depth"]),
                     parents=len(call["current_rules"]),
                     considered=looked,
                     empty=looked - accepted - sum(refused.values()),
                     refused=refused,
                     accepted=accepted,
                     distinct=len(distinct),
                     again=accepted - len(distinct),
                     kept=len(kept),
                     cut=len(distinct) - len(kept),
                     beam=int(bs.beam_width),
                     rules=pd.DataFrame([
                         dict(rule=definition(r),
                              support=int(r.support),
                              precision=float(r.precision),
                              recall=float(r.recall),
                              coverage=float(r.coverage),
                              score=float(r._beam_score),
                              rank=i,
                              kept=id(r) in kept) for i, r in enumerate(order, 1)
                     ],
                                        columns=["rule", "support", "precision", "recall", "coverage", "score", "rank", "kept"])))
    return Recorder(0, 0., 0)


def run(step: str,
        X: pd.DataFrame,
        y: np.ndarray,
        config: Any,
        search: str = "pr47",
        scales: Tuple[float, float] = (1., 1.),
        solve: bool = False) -> Generated:
    """The search of one pass on these rows, up to the rules that the solver may choose from. With ``solve`` the solver chooses, which can take ten minutes.

    ``scales``: the share of the subscribers and of the rows of the study that are here (``Study.scales``). PR 47 measures the recall and the coverage of a
    Pass 2 rule on all rows, and its precision on those that Pass 2 has."""
    from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import SelectorInfeasibleError
    from glass_pipeline.glass_router.ilp_rule_selector.utils import get_covered_array
    from selective_cascade.corrections.glass_g1 import GateRecorder
    from stage2_crossfit.evidence import to_json_safe
    y = pd.Series(np.asarray(y).astype(int), index=X.index)
    with _ONE, contextlib.redirect_stdout(io.StringIO()):
        router = _router(config, search, X.shape[1])
        generator = router._new_generator(recall_scale=scales[0]) if step == "pass2" else router._new_generator()
        with _recorder() as seen:
            made = [r for r in generator.generate_candidates(X, y) if r.predicted_class == PASS[step]]
        found = router._new_evaluator().evaluate_candidates(made, X, y)
        if step == "pass2":
            for r in found:
                r.recall, r.coverage = r.recall * scales[0], r.coverage * scales[1]
        selector, chosen = router._new_selector(), None
        whole, broken = selector._filter_invalid_rules(found)        # what the selector itself does first, on both ways below
        with GateRecorder(0) as asked:
            if solve:
                try:
                    selector.select_rules(evaluated_rules=found, y_val=y, X_val=X, segment_builder=router.segment_builder, passes=(step, ))
                except SelectorInfeasibleError as exc:
                    chosen = dict(proven=bool(exc.proven))
                report = dict((selector.selection_report_ or {}).get("Pass 1 (NOT_SUBSCRIBE)" if step == "pass1" else "Pass 2 (SUBSCRIBE)") or {})
                by_id = {r.rule_id: definition(r) for r in found}
                chosen = dict(chosen or {}, report=to_json_safe(report), rules=[by_id[i] for i in report.get("selected_rule_ids") or []])
            elif found:
                selector._precompute_covered_indices(found, X, router.segment_builder)
                q = selector.quality_filter
                if whole:
                    q.apply_quality_gates_pass1(whole, y) if step == "pass1" else q.apply_quality_gates_pass2(whole)
        B._hold(asked.consistent, "the gates that were restated give other verdicts than the selector's own")
        told = verdicts(whole, asked.calls, [c for p in B.PASSES for c in asked.candidates[p]])
        lines = {id(r): told[definition(r)] for r in whole}
        passed = [r for r in whole if lines[id(r)]["reason"] is None]
        valid = selector.deduplicator.deduplicate_by_segment(passed, MODE[step])
        arrays = {r.rule_id: get_covered_array(r, len(X)) for r in valid}
        merged = selector._merge_equivalent_rules(valid, arrays, MODE[step]) if config.enable_novelty_constraints else valid
    kept, base = {id(r) for r in merged}, selector.diversity_analyzer.validator.extract_base_feature
    key = lambda r: (arrays[r.rule_id].tobytes(), tuple(sorted(base(f) for f, _ in r.segment)))
    stands = {key(r): definition(r) for r in merged}
    same = {id(r): stands.get(key(r), "") for r in valid}
    label = y.to_numpy()
    table = pd.DataFrame(
        [
            dict(rule=definition(r),
                 depth=int(r.complexity),
                 support=int(r.support),
                 subscribers=int(label[list(r._cached_covered_idx)].sum()),
                 precision=float(r.precision),
                 recall=float(r.recall),
                 coverage=float(r.coverage),
                 eligible=c["reason"] is None,
                 universe=id(r) in kept,
                 stands_for=same.get(id(r), ""),
                 reason=c["reason"] or "",
                 quality=float(selector.ilp_builder.adjusted_quality(r, MODE[step])),
                 **{
                     f"fails_{g}": not ok
                     for g, ok in c["gates"].items()
                 }) for r in whole for c in (lines[id(r)],)
        ],
        columns=None if whole else
        ["rule", "depth", "support", "subscribers", "precision", "recall", "coverage", "eligible", "universe", "stands_for", "reason", "quality"])
    if not whole:
        table = table.astype(dict(eligible=bool, universe=bool))
    mine = tuple(d for d in seen.depths if d["step"] == step)
    return Generated(step, len(X), int(y.sum()), tuple(map(float, scales)), mine, len(made), len(found), table,
                     _asked(generator, router._new_evaluator(), selector, step), chosen, tuple(definition(r) for r in broken))


def _asked(generator: Any, evaluator: Any, selector: Any, step: str) -> Dict[str, Any]:
    """Every threshold for a single rule as it applied on these rows: what the search asked, the fewest rows of the evaluator, and what the gates asked."""
    c, q, one = generator.constraints, selector.quality_filter, step == "pass1"
    search = dict(insufficient_support=c.min_support_pass1 if one else c.min_support_pass2, coverage_cap=c.max_coverage_not_subscribe if one else
                  c.max_coverage_subscribe, precision_range=(c.min_precision_not_subscribe, c.max_precision_not_subscribe) if one else (
                      c.min_precision_subscribe, c.max_precision_subscribe))
    search.update(dict(leakage_rate=c.max_subscriber_leakage_rate, leakage_absolute=c.max_subscriber_leakage_absolute, extreme_leakage_depth2=(
        c.max_leakage_rate_depth2, c.max_leakage_absolute_depth2)) if one else dict(recall_min=c.min_recall_subscribe, recall_cap=c.max_recall_subscribe,
                                                                               precision_floor_depth2=c.min_precision_subscribe_depth2,
                                                                               coverage_cap_depth2=c.max_coverage_subscribe_depth2))
    gates = dict(precision_low=q.min_precision_pass1 if one else q.min_precision_pass2, precision_high=q.max_precision_pass1 if one else q.max_precision_pass2,
                 coverage_low=q.min_coverage_pass1 if one else q.min_coverage_pass2, coverage_high=q.max_coverage_pass1 if one else q.max_coverage_pass2)
    gates.update(dict(leakage_rate=q.max_subscriber_leakage_rate_pass1, leakage_abs=q.max_subscriber_leakage_absolute_pass1) if one else dict(
        recall_low=q.min_recall_pass2, recall_high=q.max_recall_pass2))
    return dict(search=search, gates=gates, evaluator=dict(rows=evaluator.min_support // 2))


# =========================================================================== the account
def order(step: str, depth: int, search: str) -> Tuple[str, ...]:
    """The checks that the search asks of a rule with this many conditions, in their order."""
    return FULL[step] if depth > 2 else LIGHT["pass1"] if step == "pass1" else SEARCHES.get(search, LIGHT["pass2"])


def refusals(step: str, depth: int, search: str) -> Tuple[str, ...]:
    """Every reason for which this search can refuse a rule of this length, in the order in which it looks for them. No record is needed to know them."""
    return (AGAIN, *order(step, depth, search))


#: Checks that the code of the generator has at two conditions and that no setting reaches: their thresholds are None in every configuration.
NEVER = MappingProxyType(dict(pass1=(), pass2=("precision_floor_depth2", "coverage_cap_depth2")))


def allowed(g: Generated, search: str, depth: np.ndarray, support: np.ndarray, subscribers: np.ndarray) -> np.ndarray:
    """Which rules with these measures nothing refuses: the checks that the search asks of a rule of this length, the evaluator, and the gates of the selector.
    The search asks a rule with two conditions for less than one with three, so the length counts. How a rule is put together is not asked here."""
    n, y = np.asarray(support, float), np.asarray(subscribers, float)
    right = (n - y if g.step == "pass1" else y) / np.maximum(n, 1.)
    found, share = y / max(g.subscribers, 1), n / max(g.rows, 1)
    asked, gates = g.calls["search"], g.calls["gates"]
    within = lambda v, low, high: (low is None or v >= low) & (high is None or v <= high)
    ok = n >= g.calls["evaluator"]["rows"]
    ok &= within(right, gates["precision_low"], gates["precision_high"]) & within(share * g.scales[1], gates["coverage_low"], gates["coverage_high"])
    if g.step == "pass1":
        ok &= within(found, None, gates["leakage_rate"]) & within(y, None, gates["leakage_abs"])
    else:
        ok &= within(found * g.scales[0], gates["recall_low"], gates["recall_high"])
    checks = dict(insufficient_support=lambda: n >= asked["insufficient_support"],
                  coverage_cap=lambda: within(share, None, asked["coverage_cap"]),
                  precision_range=lambda: within(right, *asked["precision_range"]),
                  leakage_rate=lambda: within(found, None, asked["leakage_rate"]),
                  leakage_absolute=lambda: within(y, None, asked["leakage_absolute"]),
                  recall_min=lambda: within(found, asked["recall_min"], None),
                  recall_cap=lambda: within(found, None, asked["recall_cap"]))
    for d in np.unique(depth):
        at = np.asarray(depth) == d
        for name in order(g.step, int(d), search) if d > 1 else ():
            if name in checks:
                ok[at] &= checks[name]()[at]
    return ok


def ledger(g: Generated, search: str = "pr47") -> pd.DataFrame:
    """The account of the search, one line for each check at each length of a rule: how many rules it was asked of, how many of them it refused, and how many
    it let through. A check that comes after a refusal is not asked, so ``asked`` falls from line to line. ``applied`` is False where a requirement for a
    single rule is not asked at this length at all."""
    out = []
    for d in g.depths:
        left, names = d["considered"] - d["empty"], order(g.step, d["depth"], search)
        B._hold(set(d["refused"]) <= set(names), "the search refused a rule for a reason that is not known here")
        for name in names:
            n = d["refused"].get(name, 0)
            out.append(dict(step=g.step, depth=d["depth"], check=name, applied=True, asked=left, refused=n, passed=left - n))
            left -= n
        B._hold(left == d["accepted"], "the checks of the search do not account for every rule")
        for name in FULL[g.step]:
            if name not in names:
                out.append(dict(step=g.step, depth=d["depth"], check=name, applied=False, asked=0, refused=0, passed=0))
    return pd.DataFrame(out, columns=["step", "depth", "check", "applied", "asked", "refused", "passed"])


def gates(g: Generated) -> pd.DataFrame:
    """What the gates of the selector asked of the candidates. All of them are asked of every rule, so their refusals overlap: ``refused`` counts every rule
    that fails this gate, ``first`` those for which it is the first that fails, and ``alone`` those that fail no other one. ``applied`` is False for a gate
    without a threshold."""
    c, out = g.candidates, []
    names = [n for n in c if n.startswith("fails_")]
    many = c[names].sum(axis=1) if names else pd.Series(dtype=int)
    for depth in sorted(c.depth.unique()) if len(c) else ():
        at = c.depth == depth
        for n in names:
            name = n[len("fails_"):]
            bad = c[n] & at
            out.append(
                dict(step=g.step,
                     depth=int(depth),
                     gate=name,
                     threshold=g.calls["gates"].get(name),
                     applied=g.calls["gates"].get(name) is not None,
                     asked=int(at.sum()) if g.calls["gates"].get(name) is not None else 0,
                     refused=int(bad.sum()),
                     first=int((c.reason[at] == name).sum()),
                     alone=int((bad & (many == 1)).sum())))
    return pd.DataFrame(out, columns=["step", "depth", "gate", "threshold", "applied", "asked", "refused", "first", "alone"])


def follow(g: Generated, rule: str, X: pd.DataFrame, y: np.ndarray, config: Any, search: str = "pr47") -> pd.DataFrame:
    """The way of a single rule through the search: every station with what it asked, what the rule has, and what became of it. Any rule may be asked for, also
    one that the search never made."""
    from glass_pipeline.glass_router.rule_generator.rule_metrics import RuleMetrics
    wanted, out = parsed(rule), []
    text, y = " & ".join(f"{c}={v}" for c, v in wanted), pd.Series(np.asarray(y).astype(int), index=X.index)
    say = lambda station, asks, has, ended: out.append(dict(station=station, asks=asks, has=has, ended=ended))
    lost = [c for c, _ in wanted if c not in X]
    B._hold(not lost, f"the rows have no bin {', '.join(lost)}")
    with contextlib.redirect_stdout(io.StringIO()):
        router = _router(config, search, X.shape[1])
        maker = router._new_generator(recall_scale=g.scales[0]) if g.step == "pass2" else router._new_generator()
    maker.constraints.set_total_subscribers(int(y.sum()))
    m = RuleMetrics(X, y).compute_all_metrics(frozenset(wanted), PASS[g.step])
    has = dict(insufficient_support=m["support"],
               coverage_cap=m["coverage"],
               precision_range=m["precision"],
               leakage_rate=m["leakage_rate"],
               leakage_absolute=m["subscribers_caught"],
               recall_min=m["recall"],
               recall_cap=m["recall"],
               extreme_leakage_depth2=m["leakage_rate"])
    for depth in range(2, len(wanted) + 1):
        d = next((d for d in g.depths if d["depth"] == depth), None)
        parts = [text] if depth == len(wanted) else [r for r in (d["rules"].rule if d else ()) if set(parsed(r)) < set(wanted)]
        if depth < len(wanted):
            kept = [r for r in parts if d["rules"].set_index("rule").kept.get(r)] if d else []
            say(f"shorter rules with {depth} conditions", "one of them in the beam", f"{len(kept)} of {len(parts)} accepted ones kept" if parts else
                "none accepted", "reached" if kept else "never reached")
            if not kept:
                return pd.DataFrame(out)
            continue
        ask = maker.constraints.check_depth2_constraints if depth == 2 else maker.constraints.check_depth3_constraints
        ok, why = ask(frozenset(wanted), depth, PASS[g.step], m, maker.validator)
        for name in order(g.step, depth, search):
            bad = name == why
            say(f"search: {CHECKS[name][0].lower()}", _threshold(g.calls["search"].get(name)), _value(has.get(name)), "refused" if bad else "passed")
            if bad:
                return pd.DataFrame(out)
        for name in FULL[g.step]:
            if name not in order(g.step, depth, search):
                say(f"search: {CHECKS[name][0].lower()}", _threshold(g.calls["search"].get(name)), _value(has.get(name)), "not asked at this length")
        at = d["rules"].set_index("rule") if d else pd.DataFrame()
        B._hold(ok and text in at.index, "the search accepts this rule and did not make it")
        say("beam", f"the {d['beam']} highest scores" if d["cut"] else "every accepted rule stays", f"place {at.loc[text, 'rank']:,} of {len(at):,}", "kept" if
            at.loc[text, "kept"] else "cut")
        if not at.loc[text, "kept"]:
            return pd.DataFrame(out)
    if text in g.broken:
        say("structure", "each feature is used once", "", "left out before the gates")
        return pd.DataFrame(out)
    c = g.candidates.set_index("rule")
    if text not in c.index:
        say("evaluation", "half of the smaller support", f"{m['support']:,} rows", "left out")
        return pd.DataFrame(out)
    line = c.loc[text]
    for name in (n for n in c if n.startswith("fails_")):
        gate = name[len("fails_"):]
        t = g.calls["gates"].get(gate)
        say(
            f"gate: {gate}", _threshold(t),
            _value(
                dict(precision=line.precision,
                     recall=line.recall,
                     coverage=line.coverage,
                     leakage=m["subscribers_caught"] if gate.endswith("abs") else m["leakage_rate"]).get(gate.split("_")[0])),
            "no threshold" if t is None else "refused" if line[name] else "passed")
    if line.eligible:
        say("universe of the solver", "no equal rule before it", "" if line.universe else f"same rows as {line.stands_for}",
            "in" if line.universe else "another one "
            "stands for it")
    if g.chosen is not None and line.universe:
        say("solver", "the best allowed set", "", "chosen" if text in g.chosen["rules"] else "not chosen")
    return pd.DataFrame(out)


def _threshold(t: Any) -> str:
    return "" if t is None else " to ".join(_value(v) for v in t) if isinstance(t, tuple) else _value(t)


def _value(v: Any) -> str:
    return "" if v is None else f"{v:,}" if isinstance(v, (int, np.integer)) else f"{float(v):.4g}"
