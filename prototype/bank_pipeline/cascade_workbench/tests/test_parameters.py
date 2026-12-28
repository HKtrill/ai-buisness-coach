"""Every setting a developer can change, followed to the thing that uses it, by real fits.

For each setting one value is changed, and the stage runs through the engine as any experiment does: the worker's code reads the exported
configuration, builds the sealed settings, and PR 47's procedures fit on synthetic rows (``bench``). Then the test looks at what came out: the
trained trees, layers, rules, maps, cuts, weights and actions. The property the value asks for has to hold there, and it must not hold in the
same run without the change. So a setting that is dropped on the way, replaced by a default or read by nobody fails here.

The GLASS router has 31 settings and gets a fit of its own for each, with the genuine rule search and CBC on 9 of the 29 bins (``bench.narrow``).

Every check leaves one line of the matrix from settings to consumers (``bench.evidence``)."""
from __future__ import annotations

import functools
import json
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from itertools import combinations
from math import ceil
from types import SimpleNamespace
from typing import Any, Callable, Dict, Mapping, NamedTuple
from unittest import mock

import numpy as np
import pytest

from cascade_workbench import history as H
from cascade_workbench import procedures as P
from cascade_workbench import results as RS
from cascade_workbench import schema as S
from cascade_workbench.configuration import WorkbenchConfig
from cascade_workbench.experiments import Experiments
from cascade_workbench.views import short

from . import bench, sealed
from .test_experiments import go

AT = "pair_0_1"
#: With the Stage 3 choice fixed, a run of one stage needs one router fit and no other stage.
FIXED = dict(glass=dict(interactions="fixed_two"), opaque=dict(weighting="balanced"))


class Check(NamedTuple):
    value: Any
    what: str                                                        # where the evidence is read, for the matrix
    look: Callable[[SimpleNamespace], Any]                           # what a run shows there
    holds: Callable[[Any, Any, Any], bool]                           # whether that is what ``value`` asks for, beside what the run without it shows
    given: Mapping[str, Any] = {}                                    # other changes, in both runs, that let it matter


# =========================================================================== running one stage
@contextmanager
def watched():
    """Keeps the rules the real search returns, the forests that were really trained, and the activation of every epoch a network was trained with,
    while a stage runs. It changes nothing."""
    from glass_pipeline.glass_router.rule_generator.rule_generator import RuleGenerator
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    seen, search, train, epoch = SimpleNamespace(rules=[], forests=[], activations=set()), RuleGenerator.generate_candidates, (
        RandomForestClassifier.fit), MLPClassifier.partial_fit

    def searched(self, X, y):
        found = search(self, X, y)
        seen.rules.append([(r.complexity, r.predicted_class, r.support, 1 - r.precision, r._beam_score / _whole(r) if _whole(r) else 1.) for r in found])
        return found

    def trained(self, X, y, sample_weight=None):
        out = train(self, X, y, sample_weight)
        weight, yes = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight), np.asarray(y) == 1
        seen.forests.append(SimpleNamespace(trees=[t.tree_ for t in self.estimators_], tried=self.estimators_[0].max_features_, share=float(
            weight[yes].sum() / weight.sum()), minority=float(weight[yes].mean() / weight[~yes].mean())))
        return out

    def updated(self, *args, **more):
        seen.activations.add(self.activation)
        return epoch(self, *args, **more)
    with mock.patch.object(RuleGenerator, "generate_candidates", searched), mock.patch.object(RandomForestClassifier, "fit", trained), \
            mock.patch.object(MLPClassifier, "partial_fit", updated):
        yield seen


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """``run(arm, stage, changes)``: the finished stage, from the attempt that made it. The same request is run once."""
    root, kept = tmp_path_factory.mktemp("parameters"), {}

    def run(arm, stage, changes: Dict[str, Any], given: Dict[str, Any]) -> SimpleNamespace:
        basis = bench.NARROW if (arm, stage) == ("glass", "stage2") else bench.GENUINE
        config = bench.small(arm, stage3=FIXED[arm])
        for more in (given, {stage: changes}):
            config = config.change(more) if any(more.values()) else config
        key = (config.identity, stage)
        if key not in kept:
            x = bench.lab(root / f"{arm} {basis.settings.rpartition(':')[2]}", basis).experiment(config, context=AT)
            with watched() as seen:
                report = go(x, int(stage[-1]))
            kept[key] = SimpleNamespace(x=x, config=config, report=report, seen=seen, state=report.data["state"], why=report.data["end"]["reason"])
        return kept[key]
    return run


STEPS = dict(glass=dict(stage1="lr", stage2="glass_router", stage3="ebm_producer"), opaque=dict(stage1="mlp", stage2="rf_router", stage3="xgb_producer"))
once = functools.lru_cache(maxsize=None)
made = lambda r, step: r.x.load(f"{AT}.{step}")


# =========================================================================== looking at the results
def f_beta_cut(y, score, cuts, beta) -> float:
    """The cut with the best F-beta, the lowest among equals. Written here, so that it does not share a mistake with the code it checks."""
    y, best = np.asarray(y).astype(bool), (-1., None)
    for c in cuts:
        call = np.asarray(score) >= c
        hit = (call & y).sum()
        f = (1 + beta ** 2) * hit / ((1 + beta ** 2) * hit + beta ** 2 * (y & ~call).sum() + (call & ~y).sum()) if hit else 0.
        best = (f, float(c)) if f > best[0] + 1e-15 else best
    return best[1]


def stage1_cut(r):
    """The stored cut, and what F-beta gives on the stored out-of-fold probabilities under the settings of the configuration."""
    stage, v = made(r, STEPS[r.config.arm]["stage1"]), r.config.values("stage1")
    y = r.x.load(f"{AT}.pool").y_fit
    return dict(cut=round(float(stage.optimal_threshold), 9), expected=round(f_beta_cut(y, stage.proba_train_oof, np.arange(*v["threshold_grid"]), v[
        "threshold_beta"]), 9), beta=v["threshold_beta"], grid=list(v["threshold_grid"]))


def calibrator(r):
    return type(made(r, STEPS[r.config.arm]["stage1"]).calibrated_model.calibrator).__name__


def network(r):
    m = made(r, "mlp").model
    updates = m.net_._optimizer.t / len(m.history_)
    return SimpleNamespace(layers=len(m.net_.coefs_) - 1, width=m.net_.coefs_[0].shape[1], activation=m.net_.activation, alpha=m.net_.alpha, rate=float(
        m.net_._optimizer.learning_rate_init), rows_per_step=m.rows_per_epoch_ / updates, epochs=len(m.history_), waited=len(m.history_) - m.best_epoch_, held=len(
        m.stopping_rows_) / (len(m.stopping_rows_) + len(m.gradient_rows_)), repeated=m.rows_per_epoch_ / len(m.gradient_rows_), norm=float(sum(
            np.abs(c).sum() for c in m.net_.coefs_)))


def logistic(r):
    m = made(r, "lr").model
    return SimpleNamespace(C=float(m.C), l1=float(m.l1_ratio), coef=np.round(m.coef_.ravel(), 6).tolist(), norm=float(np.abs(m.coef_).sum()))


def rules(r, n):
    """The selected rules of a pass, recounted on the rows that pass learns on: precision for the class it names, share of all subscribers, rows, and
    the share of its rows that no other selected rule covers."""
    fit, y = made(r, "glass_router"), r.x.load(f"{AT}.pool").y_fit
    chosen, bins = getattr(fit.router, f"pass{n}_rules"), fit.bins
    if n == 2:                                                       # what Pass 1 leaves, decided out of fold. PR 38's evidence lists these rows
        left = fit.evidence["remainder"]["index"]
        bins, y = bins.loc[left], y.loc[left]
    y = y.to_numpy()
    masks = [np.all([bins[f].to_numpy() == v for f, v in q.segment], axis=0) for q in chosen]
    seen = np.sum(masks, axis=0)
    return [SimpleNamespace(size=len(q.segment), precision=float(q.precision), recall=float(q.recall), rows=int(m.sum()), subscribers=int(y[m].sum()), of_all=float(
        y[m].sum() / y.sum()), own=float((m & (seen == 1)).sum() / m.sum())) for q, m in zip(chosen, masks)]


def union(r, n):
    """The counts PR 38 took for the union of a pass, and the solver's own report."""
    e = r.report.data and json.loads(r.x.attempts()[-1].store.receipt_path(f"{AT}.glass_router").read_text())["record"]["evidence"]
    c, report = e["counts"][f"pass{n}"], e["selection_reports"][f"pass{n}"]
    return SimpleNamespace(rows=c["routed_rows"], subscribers=c["routed_positives"], share=c["routed_positives"] / c["routed_rows"], leaked=c[
        "routed_positives"] / c["population_positives"], report=report)


def bands(r):
    router = made(r, "rf_router").router
    return router.thresholds_.pass1, router.thresholds_.pass2, router


def forest(r, n):
    """The deployed forest of a pass, from its grown trees, and the weights it was trained with."""
    model = getattr(made(r, "rf_router").router, f"pass{n}_model_").steps[-1][1]
    first = model.estimators_[0].tree_.threshold
    twin = next(f for f in reversed(r.seen.forests) if len(f.trees) == len(model.estimators_) and np.array_equal(f.trees[0].threshold, first))
    return SimpleNamespace(trees=len(model.estimators_), depth=max(t.tree_.max_depth for t in model.estimators_), leaf=min(int(t.tree_.n_node_samples[
        t.tree_.children_left == -1].min()) for t in model.estimators_), tried=twin.tried, minority=round(twin.minority, 6), share=twin.share, roots=[
            t.tree_.value[0, 0, 1] / t.tree_.value[0, 0].sum() for t in model.estimators_])


def roots(r, n):
    """The share of subscribers in the first node of the trees, as the training weighed them. ``given``: the share by the sample weights alone. Weights
    for all rows bring it to one half on average, weights for each tree's own rows to exactly one half in every tree."""
    f = forest(r, n)
    return dict(share=round(float(np.mean(f.roots)), 3), spread=round(float(np.std(f.roots)), 6), given=round(f.share, 3))


def refused_bands(r):
    """The bands of Pass 1 that the scan refused for their coverage: the largest of them, and the smallest that it did not refuse for that."""
    sweep = bands(r)[0].sweep
    low = sweep.binding.astype(str).str.contains("coverage")
    return dict(largest_refused=round(float(sweep.coverage[low].max()), 4) if low.any() else None, smallest_other=round(float(sweep.coverage[~low].min()), 4))


def ranker(r):
    """The forest that orders the features of the search. Every one that was trained, in the inner folds too, has to follow the setting."""
    f = r.seen.forests
    return SimpleNamespace(trees={len(x.trees) for x in f}, depth=max(t.max_depth for x in f for t in x.trees), leaf=min(int(t.n_node_samples[
        t.children_left == -1].min()) for x in f for t in x.trees), tried={x.tried for x in f}, minority={round(x.minority, 6) for x in f})


def _whole(q) -> float:
    """The score of a rule before the search lowers it, because earlier rules use its features. For the class "will not subscribe" it is made of
    precision and rows, for the other one of recall, precision and rows."""
    return q.precision ** 3 * q.coverage ** .5 if q.predicted_class == 0 else q.recall ** 3 * q.precision * q.coverage


def searched(r, cls, depth):
    """The rules of one length that the search on all fitting rows returned for a class."""
    return [q for q in r.seen.rules[0] if q[1] == cls and q[0] == depth]


def booster(r):
    """What the trained booster says about itself: its training parameters and its trees."""
    model = made(r, "xgb_producer").serving.model
    b = model.get_booster()
    p = json.loads(b.save_config())["learner"]["gradient_booster"]["tree_train_param"]
    return SimpleNamespace(rounds=b.num_boosted_rounds(), depth=max(t.count("\t") and max(line.count("\t") for line in t.splitlines()) for t in b.get_dump()), **{
        k: float(p[n]) for k, n in dict(rate="learning_rate", weight="min_child_weight", rows="subsample", columns="colsample_bytree", l2="reg_lambda").items()})


def boosting(r):
    model = made(r, "ebm_producer").serving.model
    singles, pairs = [b[0] for b in model.bins_], sum(len(t) == 2 for t in model.term_features_)
    steps = np.asarray(model.best_iteration_).max(axis=1)            # one step for each term and round: first the features, then the pairs
    rounds = max(steps[0] / (len(model.term_features_) - pairs), steps[-1] / pairs if pairs else 0)
    return SimpleNamespace(rate=model.learning_rate, rounds=float(rounds), bins=max(len(s) + 1 for s in singles if hasattr(s, "__len__")), pair_bins=max(
        (len(b[1]) + 1 for b in model.bins_ if len(b) > 1), default=0), pairs=pairs, size=float(max(
            np.abs(s).max() for s in model.term_scores_)))


def calibrated(r):
    """The gate and the map of the Stage 3 model, and the error the gate looks at, computed here from the stored out-of-fold scores."""
    arm, v = r.config.arm, r.config.values("stage3")
    prod, lock, y = made(r, STEPS[arm]["stage3"]), made(r, dict(glass="ebm_lock", opaque="xgb_lock")[arm]), r.x.load(f"{AT}.pool").y_fit.to_numpy()
    raw = lock["streams"][lock["lock"]]["raw"]
    def error(bins):
        at = np.minimum((raw * bins).astype(int), bins - 1)
        return float(sum(abs(y[at == b].mean() - raw[at == b].mean()) * (at == b).mean() for b in range(bins) if (at == b).any()))
    return SimpleNamespace(gate=bool(prod.calibration_gate), map=type(prod.serving.calibrator).__name__, cut=round(float(prod.cut), 9), error=error,
                           raw=raw, y=y, v=v)


def stage3_cut(r):
    c = calibrated(r)
    grid = np.linspace(c.v["threshold_low"], c.v["threshold_high"], c.v["threshold_steps"])
    return dict(cut=c.cut, expected=round(f_beta_cut(c.y, c.raw, grid, c.v["threshold_beta"]), 9), beta=c.v["threshold_beta"], grid=[c.v[
        "threshold_low"], c.v["threshold_high"], c.v["threshold_steps"]])


# =========================================================================== the checks
equal, most, least = lambda seen, v, was: seen == v, lambda seen, v, was: seen <= v, lambda seen, v, was: seen >= v
near = lambda seen, v, was: abs(seen - v) <= 1e-6 * max(1, abs(v))
smaller = lambda seen, v, was: seen < .8 * was
every = lambda key, test: lambda seen, v, was: all(test(getattr(q, key), v, None) for q in seen)
cut_of = lambda name: lambda seen, v, was: seen["cut"] == seen["expected"] != was["cut"] and seen[name] == v
says = lambda *words: lambda why, v, was: all(w in why for w in words)


def refusal(value, what, *words, given={}):
    """A limit that no router can meet here: the run has to end, and its reason has to name the limit. The matrix shows the lines that do."""
    return Check(value, "outcome of the " + what, lambda r: " ... ".join(" ".join(line.split()) for line in r.why.splitlines() if any(
        w in line for w in words)) or "not refused", says(*words), given)


GRID = [.1, .4, .02]
_cuts = dict(
    threshold_beta=Check(.25, "stored cut, against the best F-beta cut on the stored out-of-fold scores", None, cut_of("beta")),
    threshold_grid=Check(GRID, "stored cut, against the best F-beta cut on the stored out-of-fold scores", None, cut_of("grid")))
_first = {k: c._replace(look=stage1_cut) for k, c in _cuts.items()}
_third = dict(
    calibration_method=Check("sigmoid", "fitted calibration map inside the Stage 3 model", lambda r: calibrated(r).map, says("LogisticRegression")),
    ece_threshold=Check(.9, "calibration gate of the Stage 3 model, against the error computed here", lambda r: calibrated(r).gate, lambda gate, v, was: gate is False),
    threshold_beta=Check(.5, "stored cut, against the best F-beta cut on the stored raw scores", stage3_cut, cut_of("beta")),
    threshold_low=Check(.6, "stored cut", lambda r: stage3_cut(r)["cut"], least),
    threshold_high=Check(.2, "stored cut", lambda r: stage3_cut(r)["cut"], most),
    threshold_steps=Check(5, "stored cut, against the best F-beta cut on the stored raw scores", stage3_cut, lambda seen, v, was: seen["cut"] == seen[
        "expected"] and seen["grid"][2] == v and any(abs(seen["cut"] - c) < 1e-9 for c in np.linspace(.1, .9, v))))
CHECKS = dict(
    glass=dict(
        stage1=dict(
            C=Check(1., "coefficients of the trained regression", lambda r: logistic(r).norm, lambda norm, v, was: norm > 1.5 * was),
            penalty=Check("l1", "coefficients the trained regression set to zero", lambda r: logistic(r).coef.count(0.), lambda n, v, was: n > was),
            l1_ratio=Check(.9, "coefficients the trained regression set to zero", lambda r: logistic(r).coef.count(0.), lambda n, v, was: n > was),
            calibration_method=Check("isotonic", "calibrator behind the Stage 1 probabilities", calibrator, lambda kind, v, was: kind == "IsotonicRegression"),
            **_first),
        stage2=dict(
            min_union_npv_pass1=Check(.98, "counts of the rows Pass 1 routes", lambda r: 1 - union(r, 1).share, least),
            max_union_leakage_rate_pass1=Check(.05, "counts of the rows Pass 1 routes", lambda r: union(r, 1).leaked, most),
            min_union_support_pass1=refusal(700, "solver: no set of rules covers so many rows", "Pass 1 (NOT_SUBSCRIBE)", "union rows >= 700"),
            min_pass1_rules=Check(7, "selected rules", lambda r: len(rules(r, 1)), least),
            max_pass1_rules=Check(1, "selected rules", lambda r: len(rules(r, 1)), most),
            min_union_precision_pass2=Check(.55, "counts of the rows Pass 2 flags", lambda r: union(r, 2).share, least),
            min_union_support_pass2=refusal(700, "solver: no set of rules covers so many rows", "Pass 2 (SUBSCRIBE)", "union rows >= 700"),
            min_pass2_rules=Check(5, "selected rules", lambda r: len(rules(r, 2)), least),
            max_pass2_rules=Check(1, "selected rules", lambda r: len(rules(r, 2)), most),
            min_precision_not_subscribe=Check(.97, "each selected Pass 1 rule", lambda r: rules(r, 1), every("precision", least)),
            max_precision_not_subscribe=Check(.975, "each selected Pass 1 rule", lambda r: rules(r, 1), every("precision", most)),
            max_subscriber_leakage_rate=Check(.06, "each selected Pass 1 rule, recounted", lambda r: rules(r, 1), every("of_all", most)),
            max_subscriber_leakage_absolute=Check(8, "each selected Pass 1 rule, recounted", lambda r: rules(r, 1), every("subscribers", most)),
            min_support_pass1=Check(200, "every three-condition Pass 1 rule the search returned", lambda r: min(q[2] for q in searched(r, 0, 3)), least,
                                    dict(stage2=dict(max_complexity=3))),
            min_precision_subscribe=Check(.45, "each selected Pass 2 rule", lambda r: rules(r, 2), every("precision", least)),
            max_precision_subscribe=Check(.45, "each selected Pass 2 rule", lambda r: rules(r, 2), every("precision", most)),
            min_recall_subscribe=Check(.4, "each selected Pass 2 rule", lambda r: rules(r, 2), every("recall", least)),
            max_recall_subscribe=Check(.5, "each selected Pass 2 rule", lambda r: rules(r, 2), every("recall", most)),
            min_support_pass2=Check(100, "every three-condition Pass 2 rule the search returned", lambda r: min(q[2] for q in searched(r, 1, 3)), least,
                                    dict(stage2=dict(max_complexity=3))),
            max_complexity=Check(3, "rules the search returned", lambda r: max(q[0] for q in r.seen.rules[0]), equal),
            **{f"max_leakage_{k}_depth2": Check(.05, "every two-condition Pass 1 rule the search kept", lambda r: max(q[3] * q[2] for q in searched(
                r, 0, 2)) / r.x.load(f"{AT}.pool").y_fit.sum(), most) for k in ("rate", "fraction")},
            diversity_weight=Check(0., "lowest share of its score that a rule of the search kept, when earlier rules used its features", lambda r: min(
                q[4] for q in r.seen.rules[0]), lambda kept, v, was: kept > 1 - 1e-9, dict(stage2=dict(max_complexity=3))),
            enable_novelty_constraints=Check(False, "rows of its own that a selected Pass 1 rule has", lambda r: min(q.own for q in rules(r, 1)), lambda own,
                                             v, was: own < .05, dict(stage2=dict(min_pass1_rules=7))),
            min_novelty_ratio_pass1=Check(.4, "rows of its own that each selected Pass 1 rule has", lambda r: rules(r, 1), every("own", least)),
            min_novelty_ratio_pass2=Check(.2, "rows of its own that each selected Pass 2 rule has", lambda r: rules(r, 2), every("own", least),
                                          dict(stage2=dict(min_pass2_rules=6))),
            ranker_n_estimators=Check(33, "trees of the trained ranking forests", lambda r: ranker(r).trees, lambda trees, v, was: trees == {v}),
            ranker_max_depth=Check(2, "trees of the trained ranking forests", lambda r: ranker(r).depth, most),
            ranker_min_samples_leaf=Check(60, "leaves of the trained ranking forests", lambda r: ranker(r).leaf, least),
            ranker_max_features=Check(.9, "features each split of the ranking forests tried", lambda r: ranker(r).tried, lambda tried, v, was: tried == {
                int(v * bins) for bins in (9, 29)}),                 # the search has 9 bins here, and the forest trained before it all 29
            ranker_minority_weight=Check(3., "sample weights of the ranking forests", lambda r: ranker(r).minority, lambda seen, v, was: seen == {v})),
        stage3=dict(
            interactions=Check("zero", "terms of the trained EBM", lambda r: boosting(r).pairs, lambda pairs, v, was: pairs == 0),
            learning_rate=Check(.01, "largest effect in the trained EBM", lambda r: boosting(r).size, smaller),
            max_rounds=Check(20, "rounds of the trained EBM", lambda r: boosting(r).rounds, most),
            max_bins=Check(8, "bins of the trained EBM", lambda r: boosting(r).bins, most),
            max_interaction_bins=Check(4, "bins of the pairs of the trained EBM", lambda r: boosting(r).pair_bins, most),
            **_third)),
    opaque=dict(
        stage1=dict(
            n_layers=Check(1, "weight matrices of the trained network", lambda r: network(r).layers, equal),
            width=Check(20, "weight matrices of the trained network", lambda r: network(r).width, equal),
            activation=Check("tanh", "activation in every epoch a network was trained", lambda r: sorted(r.seen.activations), lambda seen, v, was: seen == [v]),
            alpha=Check(20., "weights of the trained network", lambda r: network(r).norm, smaller),
            learning_rate_init=Check(.02, "optimizer of the trained network", lambda r: network(r).rate, equal),
            batch_size=Check(32, "rows per update of the optimizer", lambda r: network(r).rows_per_step, lambda seen, v, was: v - 2 < seen <= v),
            pos_ratio=Check(.4, "rows of an epoch over rows that were given", lambda r: network(r).repeated, lambda seen, v, was: 1 < seen < 1.35),
            max_epochs=Check(3, "epochs the training ran", lambda r: network(r).epochs, most),
            patience=Check(1, "epochs without a better validation AUC before the training stopped", lambda r: (network(r).waited, network(r).epochs), lambda seen,
                           v, was: seen[0] == v and seen[1] < 40, dict(stage1=dict(max_epochs=40))),
            val_fraction=Check(.3, "rows kept to decide when to stop", lambda r: network(r).held, lambda seen, v, was: abs(seen - v) < .01),
            calibration_method=Check("isotonic", "calibrator behind the Stage 1 probabilities", calibrator, lambda kind, v, was: kind == "IsotonicRegression"),
            **_first),
        stage2=dict(
            min_precision_not_subscribe=Check(.97, "the band Pass 1 routes", lambda r: bands(r)[0].band_precision, least),
            max_subscriber_leakage_rate=Check(.08, "the band Pass 1 routes", lambda r: bands(r)[0].leakage_rate, most),
            max_subscriber_leakage_absolute=Check(9, "the band Pass 1 routes", lambda r: bands(r)[0].positives_in_band, most),
            min_pass1_coverage=Check(.5, "the bands the scan refused for the share of rows they route", refused_bands, lambda seen, v, was: v - .02 < (seen[
                "largest_refused"] or 0) < v <= seen["smallest_other"]),
            min_band_support_pass1=refusal(700, "scan: no band routes so many rows", "Pass 1 threshold", "support>=700"),
            min_precision_subscribe=Check(.55, "the band Pass 2 flags", lambda r: bands(r)[1].band_precision, least),
            min_recall_subscribe=refusal(.97, "scan: no band finds so many", "Pass 2 threshold", "recall>=0.970"),
            recall_denominator=Check("remainder", "outcome of the scan: enough of those that Pass 1 leaves", lambda r: r.state, lambda state, v, was:
                                     state == H.COMPLETED, dict(stage2=dict(min_recall_subscribe=.95))),
            min_band_support_pass2=refusal(700, "scan: no band flags so many rows", "Pass 2 threshold", "support>=700"),
            **{f"{p}{name}": c for n, p in ((1, ""), (2, "pass2_")) for name, c in dict(
                n_estimators=Check(33, f"trees of the trained Pass {n} forest", lambda r, n=n: forest(r, n).trees, equal),
                max_depth=Check(2, f"trees of the trained Pass {n} forest", lambda r, n=n: forest(r, n).depth, most),
                min_samples_leaf=Check(40, f"leaves of the trained Pass {n} forest", lambda r, n=n: forest(r, n).leaf, least),
                max_features=Check(.9, f"features each split of the Pass {n} forest tried", lambda r, n=n: forest(r, n).tried, lambda tried, v, was: tried == 26),
                minority_weight=Check(3., f"sample weights of the Pass {n} forest", lambda r, n=n: forest(r, n).minority, equal),
                class_weight=Check(*((None, f"share of subscribers in the first node of the Pass {n} trees", lambda r, n=n: roots(r, n), lambda s, v, was: abs(s[
                    "share"] - s["given"]) < .02 and s["given"] < .4) if n == 1 else (
                        "balanced_subsample", f"share of subscribers in the first node of the Pass {n} trees", lambda r, n=n: roots(r, n), lambda s, v, was: (
                            s["share"], s["spread"]) == (.5, 0.)))),
            ).items()}),
        stage3=dict(
            weighting=Check("unweighted", "mean score of the trained model: without class weights it is near the share of subscribers", lambda r: float(calibrated(
                r).raw.mean()), lambda mean, v, was: mean < .25),
            n_estimators=Check(17, "rounds of the trained booster", lambda r: booster(r).rounds, equal),
            learning_rate=Check(.03, "training parameters inside the booster", lambda r: booster(r).rate, near),
            max_depth=Check(1, "trees of the trained booster", lambda r: booster(r).depth, most),
            min_child_weight=Check(20., "training parameters inside the booster", lambda r: booster(r).weight, near),
            subsample=Check(.5, "training parameters inside the booster", lambda r: booster(r).rows, near),
            colsample_bytree=Check(.5, "training parameters inside the booster", lambda r: booster(r).columns, near),
            reg_lambda=Check(5., "training parameters inside the booster", lambda r: booster(r).l2, near),
            **_third)))


def shown(value) -> str:
    """An observation for the matrix: short, and never a wall of numbers."""
    value = value.item() if isinstance(value, np.generic) else value
    if isinstance(value, list) and value and isinstance(value[0], SimpleNamespace):
        sure = [q.precision for q in value]
        return f"{len(value)} rules, precision {min(sure):.3f} to {max(sure):.3f}, at most {max(q.subscribers for q in value)} subscribers, own rows " \
               f"from {min(q.own for q in value):.2f}"
    if isinstance(value, dict):
        return ", ".join(f"{k} {short(v)}" for k, v in value.items())
    return short(value) if isinstance(value, (int, float, bool, str, list, type(None))) else str(value)


def _note(arm, path, tried, what, was, now, *, before=None, step=None, fits=None):
    """The line of a setting that was followed to its consumer: what the run without the change shows there, and what the run with it shows."""
    x = next(x for x in S.CATALOGUE[arm][path.partition(".")[0]] if x.path == path)
    value = before.values(x.section).get(x.name) if before else S.reference_values(arm)[x.section].get(x.name)
    value = f"{len(value)} parameter sets" if x.name == "proposals" else value
    bench.evidence("parameters", arm=arm, setting=path, consumer=x.reads, step=step or ("stage4.fold0" if x.section == "stage4" else "policy.fold0"),
                   before=value, after=tried, evidence=what, without=shown(was), with_it=shown(now), fits=fits or {})


NAMES = [(a, s, n) for a in CHECKS for s in CHECKS[a] for n in CHECKS[a][s]]


@pytest.mark.parametrize("arm, stage, name", NAMES, ids=[f"{a} {s}.{n}" for a, s, n in NAMES])
def test_a_setting_reaches_what_uses_it(runs, arm, stage, name):
    c, x = CHECKS[arm][stage][name], next(x for x in S.CATALOGUE[arm][stage] if x.name == name)
    before, after = runs(arm, stage, {}, dict(c.given)), runs(arm, stage, {name: c.value}, dict(c.given))
    states = {before.state, after.state}
    assert states == ({H.COMPLETED, H.FAILED} if c.what.startswith("outcome") else {H.COMPLETED}), (before.why, after.why)
    was, now = c.look(before), c.look(after)
    assert c.holds(now, c.value, was), f"{x.path} = {c.value}: {c.what} shows {shown(now)}"
    assert not c.holds(was, c.value, was), f"without {x.path} the same run shows {shown(was)}, so this proves nothing"
    # the step that reads it has another contract, and the features before it do not
    step = f"{AT}.{STEPS[arm][stage]}"
    one, two = before.x.blueprint, after.x.blueprint
    assert one.digests[step] != two.digests[step] and one.digests[f"{AT}.pool"] == two.digests[f"{AT}.pool"] and before.config.identity != after.config.identity
    _note(arm, x.path, c.value, c.what, was, now, before=before.config, step=STEPS[arm][stage], fits=after.report.data["tally"]["fits"])


@pytest.mark.parametrize("arm", S.ARMS)
def test_the_number_of_bins_decides_whether_scores_are_calibrated(runs, arm):
    """The bins only enter the error that is held against the limit. A limit between the two errors therefore opens the gate for the larger one."""
    c = calibrated(runs(arm, "stage3", {}, {}))
    coarse, fine = c.error(10), c.error(100)
    limit = dict(stage3=dict(ece_threshold=round((coarse + fine) / 2, 6)))
    was, now = (calibrated(runs(arm, "stage3", changes, limit)) for changes in ({}, dict(ece_bins=100)))
    assert fine > coarse + .005 and (was.gate, now.gate) == (False, True)
    _note(arm, "stage3.ece_bins", 100, "calibration gate of the Stage 3 model, against the error computed here", was.gate, now.gate, step=STEPS[arm]["stage3"])


@pytest.mark.parametrize("arm", S.ARMS)
def test_a_forced_calibration_asks_for_no_error(arm, tmp_path):
    """Where every second row subscribes, a weak model with balanced classes stays under the error limit. So only force can calibrate its scores."""
    weak = dict(glass=dict(max_rounds=1, learning_rate=.001), opaque=dict(n_estimators=1, learning_rate=.001))[arm]

    def run(name, **changes):
        config = bench.small(arm, stage3={**FIXED[arm], **weak, **changes})
        x = bench.lab(tmp_path / name).experiment(config, context=AT)
        assert go(x, 3).data["state"] == H.COMPLETED
        return calibrated(SimpleNamespace(x=x, config=config))
    with bench.changed(even=True):
        was, now = run("without"), run("forced", force_calibration=True)
    assert was.v["ece_threshold"] == .05 > max(was.error(10), now.error(10))
    assert (was.gate, was.map, now.gate, now.map) == (False, "NoneType", True, "IsotonicRegression")
    _note(arm, "stage3.force_calibration", True, "calibration map inside the Stage 3 model, with an error under the limit", was.map, now.map, step=STEPS[
        arm]["stage3"])


# =========================================================================== Stage 4 and the policy, on the small sealed run
@pytest.fixture(scope="module")
def folds(opaque_run, glass_run, tmp_path_factory):
    """``fold(arm, changes)``: fold 0 under these changes, on sealed Stage 1 to 3 results, with what its cuts were locked on."""
    root, kept = tmp_path_factory.mktemp("folds"), {}

    def fold(arm, changes) -> SimpleNamespace:
        key = json.dumps([arm, changes], sort_keys=True)
        world = dict(opaque=opaque_run, glass=glass_run)[arm]
        if key not in kept:
            with sealed.in_place(world):
                lab = Experiments(root / arm, store=world.root, basis=world.basis)
                lab.start = bench.inline
                x = lab.experiment(WorkbenchConfig.reference(arm).change(changes), fold=0)
                with reached() as calls:
                    report = go(x)
                assert report.data["state"] == H.COMPLETED, report.data["end"]
                s = RS.reader(x)
                F, y, _ = s._fitting(0)
                kept[key] = SimpleNamespace(x=x, F=F, y=y, learned=s._learned(0), rows=x.table(0), record=x.result().data["folds"]["0"], report=report,
                                            reached=calls, four=x.load("stage4.fold0"), cut=x.load("class_cut.fold0") if "class_cut.fold0" in x.blueprint.actions else None)
        return kept[key]
    return fold


def test_the_recall_target_places_both_votes_of_the_formula(folds):
    """The tightest cut that reaches the target: the next higher score would miss it."""
    recall = lambda f, vote, column, strict=False: float(((f.F[column] > f.four["model"][vote]) if strict else (f.F[column] >= f.four["model"][vote]))[f.y == 1].mean())
    was, now = folds("glass", dict(stage4=dict(alpha=.4))), folds("glass", dict(stage4=dict(alpha=.4, target_recall=.9)))
    for vote, column in (("lr", "stage1_proba"), ("ebm", "stage3_proba")):
        assert recall(now, vote, column) >= .9 > recall(now, vote, column, True) and .7 <= recall(was, vote, column) < .9
    _note("glass", "stage4.target_recall", .9, "recall of the EBM vote on the fitting rows", recall(was, "ebm", "stage3_proba"), recall(now, "ebm", "stage3_proba"))


def test_alpha_sets_the_weights_of_the_formula(folds):
    """Half of a vote's weight comes from its Brier score and half from its share of correct calls, unless alpha says otherwise. Computed here from
    the stored rows, for the registered alpha and for one that looks at the Brier scores alone."""
    was, now = folds("glass", dict(stage4=dict(target_recall=.8))), folds("glass", dict(stage4=dict(target_recall=.8, alpha=1.)))

    def expected(f, alpha):
        routed, cuts = f.F.route.to_numpy() != "uncertain", f.four["model"]
        votes = ((f.F.stage1_proba.to_numpy(), f.F.stage1_proba >= cuts["lr"], f.y), (f.F.stage3_proba.to_numpy(), f.F.stage3_proba >= cuts["ebm"], f.y),
                 (f.F.router_score.to_numpy()[routed], f.F.route[routed] == "pass2", f.y[routed]))
        brier = np.array([1 / (np.mean((p - y) ** 2) + 1e-6) for p, _, y in votes])
        right = np.array([np.mean(np.asarray(call) == (y == 1)) for _, call, y in votes])
        return alpha * brier / brier.sum() + (1 - alpha) * right / right.sum()
    weights = lambda f: [f.four["model"]["weights"][k] for k in ("lr", "ebm", "glass")]
    assert np.allclose(weights(was), expected(was, .5), atol=1e-9) and np.allclose(weights(now), expected(now, 1.), atol=1e-9)
    assert not np.allclose(weights(was), expected(was, 1.), atol=1e-3)
    _note("glass", "stage4.alpha", 1., "weights of the three votes, against the ones computed here", *([round(w, 4) for w in weights(f)] for f in (was, now)))


def test_the_proposals_are_the_ones_that_compete(folds):
    sets = bench.SMALL["opaque"]["stage4"]["proposals"]
    now, was = folds("opaque", dict(stage4=dict(proposals=sets))), folds("opaque", dict(stage4=dict(class_cuts=[.3, .4])))
    won = now.four["params"]
    inside = json.loads(now.four["model"].get_booster().save_config())["learner"]["gradient_booster"]["tree_train_param"] if hasattr(
        now.four["model"], "get_booster") else None
    assert won in sets and now.report.data["tally"]["fits"] == dict(stage4_fits=7) and was.four["params"] not in sets
    assert inside is None or (float(inside["learning_rate"]) == pytest.approx(won["learning_rate"]) and int(inside["max_depth"]) == won["max_depth"])
    _note("opaque", "stage4.proposals", "2 parameter sets", "parameters inside the trained booster", *({k: p[k] for k in (
        "max_depth", "learning_rate", "n_estimators")} for p in (was.four["params"], won)))


def test_the_class_cut_is_the_cheapest_of_the_options(folds):
    f, cuts = folds("opaque", dict(stage4=dict(class_cuts=[.3, .4]))), (.3, .4)
    cost = {c: int(((f.learned["score"] >= c) & (f.y == 0)).sum() + 2 * ((f.learned["score"] < c) & (f.y == 1)).sum()) for c in cuts}
    assert f.cut == min(cost, key=cost.get) and np.array_equal(f.rows.native_call, (f.rows.stage4_score >= f.cut).astype(int))
    _note("opaque", "stage4.class_cuts", [.3, .4], "class cut, against the cost of each option computed here", .5, f.cut, step="class_cut.fold0")


KEEP = dict(family="class_retention", ordering="margin", positive_retention=.83, negative_retention=.83)    # no share PR 47 locked, so its cuts are found here


def _sure(f, name):
    """The confidence of the fitting-side calls, and of the outer ones."""
    from selective5b import selective as F
    l = f.learned
    return (np.abs(l["u"] - l["cut"]) if name == "margin" else F.reliability_confidence(l["eta"])), f.rows[name].to_numpy()


def _kept(sure, cut, share):
    """Whether this cut keeps the asked share and no larger one would."""
    return (sure >= cut).mean() >= share > (sure > cut).mean()


@pytest.mark.parametrize("arm", S.ARMS)
@pytest.mark.parametrize("side", ("positive", "negative"))
def test_a_retention_keeps_that_share_of_the_calls_of_its_class(folds, arm, side):
    call, other = (1, 0) if side == "positive" else (0, 1)
    was, now = folds(arm, dict(policy=KEEP)), folds(arm, dict(policy=dict(KEEP, **{f"{side}_retention": .5})))
    sure, outer = _sure(now, "margin")
    cut, mine = now.record["cuts"][side], now.learned["decision"] == call
    assert _kept(sure[mine], cut, .5) and not _kept(sure[mine], was.record["cuts"][side], .5)
    assert {k: v for k, v in now.record["cuts"].items() if k != side} == {k: v for k, v in was.record["cuts"].items() if k != side}
    native = now.rows.native_call.to_numpy()
    assert np.array_equal(now.rows.action.to_numpy()[native == call], np.where(outer[native == call] >= cut, call, -1))
    _note(arm, f"policy.{side}_retention", .5, f"share of the {side} calls kept on the fitting rows", *(float((_sure(f, "margin")[0][f.learned[
        "decision"] == call] >= f.record["cuts"][side]).mean()) for f in (was, now)))


@pytest.mark.parametrize("arm", S.ARMS)
def test_coverage_and_the_ordering_decide_which_calls_are_kept(folds, arm):
    of = lambda **p: folds(arm, dict(policy=dict(dict(family="coverage", ordering="margin", coverage=.8), **p)))
    was, less, other = of(), of(coverage=.6), of(ordering="reliability")
    for f, name, share in ((was, "margin", .8), (less, "margin", .6), (other, "reliability", .8)):
        sure, outer = _sure(f, name)
        assert _kept(sure, f.record["cuts"]["both"], share) and np.array_equal(f.rows.action, np.where(outer >= f.record["cuts"]["both"], f.rows.native_call, -1))
    assert not was.rows.action.equals(other.rows.action)
    _note(arm, "policy.coverage", .6, "share of the calls kept on the fitting rows", *(float((_sure(f, "margin")[0] >= f.record["cuts"]["both"]).mean()) for f in (
        was, less)))
    _note(arm, "policy.ordering", "reliability", "rows the final policy abstains on", *(int((f.rows.action == -1).sum()) for f in (was, other)))


@pytest.mark.parametrize("arm", S.ARMS)
def test_the_joint_policy_keeps_the_native_recall_only_if_asked(folds, arm):
    was, now = (folds(arm, dict(policy=dict(family="joint", coverage=.5, keep_native_recall=keep))) for keep in (False, True))
    def found(f):
        up, down = f.record["cuts"]["positive_from"], f.record["cuts"]["negative_to"]
        call = np.where(f.learned["score"] >= (np.inf if up is None else up), 1, np.where(f.learned["score"] <= (-np.inf if down is None else down), 0, -1))
        return int(((call == 1) & (f.y == 1)).sum()), float((call != -1).mean())
    native = int(((now.learned["decision"] == 1) & (now.y == 1)).sum())
    assert found(now)[0] >= native > found(was)[0] and min(found(now)[1], found(was)[1]) >= .5
    _note(arm, "policy.keep_native_recall", True, f"subscribers found on the fitting rows, {native} by the native calls", found(was)[0], found(now)[0])


@pytest.mark.parametrize("arm", S.ARMS)
def test_the_recall_policy_moves_the_class_cut_to_the_target(folds, arm):
    was, now = (folds(arm, dict(policy=dict(family="recall_target", effective_recall=share))) for share in (.7, .9))
    recall = lambda f, strict=False: float(((f.learned["score"] > f.record["cuts"]["positive_from"]) if strict else (
        f.learned["score"] >= f.record["cuts"]["positive_from"]))[f.y == 1].mean())
    assert recall(now) >= .9 > recall(now, True) and recall(was) < .9 and set(now.rows.action) == {0, 1}
    _note(arm, "policy.effective_recall", .9, "share of the subscribers found on the fitting rows", recall(was), recall(now))


#: The six families on the small sealed runs, and what each has to call: PR 47's lock function, and its rule for the outer rows.
FAMILIES = dict(native={}, class_retention={k: v for k, v in KEEP.items() if k != "family"}, coverage=dict(ordering="margin", coverage=.8), coverage_split=dict(
    ordering="margin", coverage=.6), joint=dict(coverage=.5, keep_native_recall=False), recall_target=dict(effective_recall=.9))
LOCKS = dict(native=(None, None), class_retention=("class_lock", "apply_class"), coverage=("shared_lock", "apply_threshold"), coverage_split=(
    "split_lock", "apply_class"), joint=("joint_lock", "apply_joint"), recall_target=("recut_er", "apply_recut"))


@contextmanager
def reached():
    """Keeps which of PR 47's lock functions and rules a policy calls itself, each with the number of rows it was given. It changes nothing."""
    from selective5b import selective as F
    seen, inside = SimpleNamespace(locks=[], rules=[]), []

    def kept(name, into):
        real = getattr(F, name)

        def called(*args, **more):
            if not inside:                                           # one lock may use another. The first is the one the policy asked for
                into.append((name, {len(a) for a in args if isinstance(a, np.ndarray)}))
            inside.append(name)
            try:
                return real(*args, **more)
            finally:
                inside.pop()
        return mock.patch.object(F, name, called)
    with ExitStack() as all_of:
        for lock, rule in set(LOCKS.values()) - {(None, None)}:
            all_of.enter_context(kept(lock, seen.locks))
        for rule in {r for _, r in LOCKS.values() if r}:
            all_of.enter_context(kept(rule, seen.rules))
        yield seen


def by_definition(policy, fit, outer):
    """The cuts and the final actions of a policy, from what its family means: every cut that the fitting rows allow is tried, and the best one is
    taken. It uses nothing of PR 47's lock functions, so it can disagree with them. ``sure`` is the confidence of a call."""
    ask = {k: Fraction(repr(v)) if isinstance(v, float) else v for k, v in policy.items()}
    sure, calls, score, y = (np.asarray(fit[n]) for n in ("sure", "calls", "score", "y"))
    native, held, new = (np.asarray(outer[n]) for n in ("calls", "sure", "score"))
    over, under = lambda values, cut: values >= (np.inf if cut is None else cut), lambda values, cut: values <= (-np.inf if cut is None else cut)
    surest = lambda c, share: max(v for v in set(c.tolist()) if (c >= v).sum() >= ceil(share * len(c)))
    if ask["family"] == "native":
        return {}, native
    if ask["family"] == "coverage":
        cut = surest(sure, ask["coverage"])
        return dict(both=cut), np.where(held >= cut, native, -1)
    if ask["family"] == "class_retention":
        up, down = (surest(sure[calls == call], ask[f"{side}_retention"]) for call, side in ((1, "positive"), (0, "negative")))
        return dict(positive=up, negative=down), np.where(held >= np.where(native == 1, up, down), native, -1)
    if ask["family"] == "recall_target":
        cut = max(v for v in set(score.tolist()) if Fraction(int(y[score >= v].sum()), int(y.sum())) >= ask["effective_recall"])
        return dict(positive_from=cut), (new >= cut).astype(int)

    def groups(values, y):                                           # the 0, 1, 2, ... highest values, ties whole: the cut, the rows, the subscribers
        cuts = [None, *sorted(set(values.tolist()), reverse=True)]
        return cuts, *(np.array([int(w[over(values, v)].sum()) for v in cuts]) for w in (np.ones(len(y), int), y))
    if ask["family"] == "coverage_split":                            # any part of the positive calls with any part of the negative ones
        (ups, n1, t1), (downs, n0, t0) = (groups(sure[calls == call], y[calls == call]) for call in (1, 0))
        allowed, last = np.ones((len(ups), len(downs)), bool), n1
    else:                                                            # decided anew: any part of the top with any part of the rest, from the bottom
        (ups, n1, t1), (downs, n0, t0) = groups(score, y), groups(-score, y)
        downs, last = [None if v is None else -v for v in downs], np.arange(len(ups))
        allowed = np.add.outer(last, last) < len(ups)
        if ask["keep_native_recall"]:
            allowed &= (t1 >= y[calls == 1].sum())[:, None]
    kept, errors = np.add.outer(n1, n0), np.add.outer(n1 - t1, t0)
    a, b = np.nonzero(allowed & (kept >= ceil(ask["coverage"] * len(y))))
    *_, a, b = min(zip(*(v.tolist() for v in (errors[a, b], -kept[a, b], -t1[a], last[a], a, b))))     # fewest errors, more rows, more subscribers
    up, down = ups[a], downs[b]
    if ask["family"] == "coverage_split":
        return dict(positive=up, negative=down), np.where(np.where(native == 1, over(held, up), over(held, down)), native, -1)
    every = a + b == len(ups) - 1
    return dict(positive_from=up, negative_to=down, every_row=every), np.where(over(new, up), 1, np.where(every | under(new, down), 0, -1))


def _apart(arm, seen):
    """How far apart the families are: one line for each pair, with its cuts and the number of outer and of fitting rows that get another action. The
    fewest fitting rows of any pair. ``seen`` has the cuts of each family, its actions on the outer rows and its actions on the fitting rows."""
    fewest = []
    for one, two in combinations(seen, 2):
        outer, fitting = (int((seen[one][at] != seen[two][at]).sum()) for at in (1, 2))
        bench.evidence("families", arm=arm, one=one, two=two, rows=len(seen[one][1]), differ=outer, fitting_rows=len(seen[one][2]), differ_there=fitting,
                       cuts={f: seen[f][0] for f in (one, two)})
        fewest.append((fitting, one, two))
    return min(fewest)


@pytest.mark.parametrize("arm", S.ARMS)
def test_every_policy_family_has_its_own_rule(folds, arm):
    """The families in the engine, on rows that real Stage 4 models scored. Each has to reach its own lock with the fitting rows and its own rule with
    the outer ones, and to give every row what its definition says. On the 1,050 fitting rows, which made the cuts, no two decide alike. On the 278
    outer rows two can: with XGBoost for Windows, which draws other rows and features for its trees than XGBoost for Linux, no margin lies between the
    cuts of ``class_retention`` and ``coverage``. That is no fault of either, so nothing is asked of it here, and ``TELLING`` tells the six apart."""
    assert set(FAMILIES) == set(S.FAMILIES) == set(LOCKS)
    four, seen = dict(stage4=dict(alpha=.4)) if arm == "glass" else dict(stage4=dict(class_cuts=[.3, .4])), {}
    for family, values in FAMILIES.items():                          # on a Stage 4 of their own, so that the native calls are in the overlay too
        policy = dict(family=family, **values)
        f = folds(arm, dict(four, **(dict(policy=policy) if values else {})))
        abstains = family not in ("native", "recall_target")
        assert set(f.rows.action.unique()) <= ({-1, 0, 1} if abstains else {0, 1}) and (f.record["actions"]["abstain"] > 0) == abstains, family
        assert set(P.actions(f.x.config.values("policy"))) == ({"1", "0", "-1"} if abstains else {"1", "0"})
        if family in ("native", "class_retention", "coverage", "coverage_split"):
            issued = f.rows.action != -1
            assert (f.rows.action[issued] == f.rows.native_call[issued]).all(), "these only withhold calls, and never turn one round"
        (lock, rule), n = LOCKS[family], len(f.F)
        assert {name for name, _ in f.reached.locks} == {lock} - {None} and {name for name, _ in f.reached.rules} == {rule} - {None}, family
        assert all(rows == {n} for _, rows in f.reached.locks) and all(rows == {len(f.rows)} for _, rows in f.reached.rules) and n != len(f.rows)
        assert not set(f.F) & set(f.rows.index) and (family == "native" or f.record["locked_on"] == "the fitting rows of this fold")
        fit = dict(sure=_sure(f, "margin")[0], calls=f.learned["decision"], score=f.learned["score"], y=f.y)
        cuts, action = by_definition(policy, fit, dict(calls=f.rows.native_call, sure=f.rows.margin, score=f.rows.stage4_score))
        assert f.record["cuts"] == cuts, f"{family}: other cuts than its definition gives"
        assert np.array_equal(f.rows.action, action), f"{family}: another action than its definition gives"
        seen[family] = cuts, action, by_definition(policy, fit, fit)[1]
    rows, *pair = _apart(arm, seen)
    assert rows > 0, f"{' and '.join(pair)} decide alike on every fitting row"
    _note(arm, "policy.family", "each of the six", "final actions of the outer rows", "native calls", "the actions that each family's definition gives")


#: 24 fitting rows whose scores are whole 32nds, so that every score, margin and cut is an exact number on every platform. No model and no draw is in it.
#: The outer rows are the 33 scores there can be, and the native cut is 16. The cuts below are 32nds too, and were worked out by the definitions.
TELLING = dict(score=[1, 2, 3, 3, 4, 4, 4, 4, 4, 10, 13, 17, 17, 22, 22, 22, 25, 25, 26, 26, 26, 30, 30, 31], y=[
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1])
TOLD = dict(
    native=({}, {}),
    class_retention=(dict(ordering='margin', positive_retention=0.75, negative_retention=0.75), dict(positive=6, negative=12)),
    coverage=(dict(ordering='margin', coverage=0.75), dict(both=6)),
    coverage_split=(dict(ordering='margin', coverage=0.75), dict(positive=9, negative=3)),
    joint=(dict(coverage=0.5, keep_native_recall=False), dict(positive_from=31, negative_to=13, every_row=False)),
    recall_target=(dict(effective_recall=0.75), dict(positive_from=22)))


@pytest.mark.parametrize("arm", S.ARMS)
def test_rows_that_tell_the_six_policies_apart_get_six_different_decisions(arm):
    """The policy step of the engine on ``TELLING``. Every pair of families differs on at least six of the 33 rows, and a lock on the outer rows would
    have given every family other cuts."""
    from cascade_workbench import planning as PL
    from cascade_workbench import steps as T
    score, y, every = np.array(TELLING["score"]) / 32, np.array(TELLING["y"], np.int8), np.arange(33) / 32
    side = lambda s: dict(score=s, calls=(s >= .5).astype(np.int8), sure=np.abs(s - .5))
    fit, outer = dict(side(score), y=y), side(every)
    seen = {}
    for family, (values, cuts) in TOLD.items():
        config = WorkbenchConfig.reference(arm).change(dict(policy=dict(family=family, **values)) if values else {})
        learned = dict(score=fit["score"], u=fit["score"], decision=fit["calls"], cut=.5, eta=None, y=y if family in PL.LABELLED else None)
        called = dict(rows=np.arange(33), route=np.full(33, "uncertain"), score=outer["score"], native=outer["calls"], margin=outer["sure"],
                      reliability=np.full(33, np.nan))
        step = SimpleNamespace(arm=arm, config=config, plan=SimpleNamespace(policy="lock" if values else PL.KEEP), _learned=lambda k: learned,
                               _called=lambda k: called)
        with reached() as calls:
            _, rows, record = T.Steps._policy(step, 0)
        lock, rule = LOCKS[family]
        assert {n for n, _ in calls.locks} == {lock} - {None} and {n for n, _ in calls.rules} == {rule} - {None}
        assert all(n == {24} for _, n in calls.locks) and all(n == {33} for _, n in calls.rules)
        expected, action = by_definition(config.values("policy"), fit, outer)
        in32 = {k: v * 32 if isinstance(v, float) else v for k, v in record["cuts"].items()}
        assert record["cuts"] == expected and in32 == cuts and np.array_equal(rows["action"], action), family
        if values:                                                   # the outer rows have no labels here. Any will do to see that the lock is not on them
            assert by_definition(config.values("policy"), dict(outer, y=(every > .6).astype(int)), outer)[0] != expected, family
        seen[family] = cuts, rows["action"], by_definition(config.values("policy"), fit, fit)[1]
    assert set(seen) == set(S.FAMILIES) and len({tuple(a) for _, a, _ in seen.values()}) == 6, "six families, six different sets of final actions"
    assert min(int((a != b).sum()) for (_, a, _), (_, b, _) in combinations(seen.values(), 2)) >= 6
    _apart(f"{arm}, rows that tell them apart", seen)


# =========================================================================== nothing is left out
SPECIAL = dict(glass={"stage3.ece_bins", "stage3.force_calibration", "stage4.target_recall", "stage4.alpha"}, opaque={
    "stage3.ece_bins", "stage3.force_calibration", "stage4.proposals", "stage4.class_cuts"})
POLICY = {f"policy.{n}" for n in ("family", "ordering", "positive_retention", "negative_retention", "coverage", "keep_native_recall", "effective_recall")}


def test_every_editable_setting_is_checked():
    for arm in S.ARMS:
        checked = {f"{s}.{n}" for s in CHECKS[arm] for n in CHECKS[arm][s]}
        assert checked | SPECIAL[arm] | POLICY == {x.path for x in S.settings(arm) if x.editable} and not checked & (SPECIAL[arm] | POLICY)
