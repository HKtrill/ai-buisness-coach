"""Follows a setting to the code that reads it, without fitting anything.

The sealed procedures of PR 47 run as they are, on a small synthetic population. Only the learners are replaced: ``fit`` notes what it was
given and leaves a fixed scoring rule behind, and the rule solver notes the program it was given and never starts. ``stage1``, ``router``,
``stage3``, ``stage4`` and ``policy`` each follow a configuration through one section and return two things:

* ``seen``: the value that arrived at each reader, under the names ``Setting.reads`` uses;
* ``digest``: what the procedure computed from it, and what each learner and the solver were given. A setting that changes the digest was
  used, not only passed around."""
from __future__ import annotations

import contextlib
import functools
import io
import warnings
import zlib
from collections import defaultdict
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from cascade_workbench import procedures as P
from tests.support import corrected_world as W


#: The arguments of the two boosted models that a configuration can reach.
BOOSTED = dict(
    XGBClassifier=("n_estimators", "learning_rate", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "reg_lambda"),
    ExplainableBoostingClassifier=("learning_rate", "max_rounds", "max_bins", "max_interaction_bins"))


def _weights(n: int, *key) -> np.ndarray:
    """A fixed direction that depends on the settings, so different settings score rows differently."""
    return np.random.default_rng(zlib.crc32(repr(key).encode())).normal(size=n)


def _rule(model, X) -> np.ndarray:
    z = np.nan_to_num(np.asarray(X, dtype=float)) @ model.direction_    # a row no router covers has no router probability
    p = 1 / (1 + np.exp(-(z - z.mean()) / (z.std() or 1)))
    return np.column_stack([1 - p, p])


class Notes:
    def __init__(self):
        self.seen, self.log, self.params, self.epochs = defaultdict(list), [], defaultdict(list), 0

    def note(self, name: str, value) -> None:
        """A value that arrived somewhere."""
        value = list(value) if isinstance(value, (tuple, np.ndarray)) else value
        if value not in self.seen[name]:
            self.seen[name].append(value)

    def given(self, name: str, value) -> None:
        """A value a learner was given. Nothing comes after it, so it counts as used."""
        self.note(name, value)
        self.log.append((name, value))


def _fitted(n, model, X) -> int:
    """Checks the arguments as scikit-learn would, keeps them, marks the model as fitted and returns its number of features."""
    if hasattr(model, "_validate_params") and type(model).__module__.startswith("sklearn"):
        model._validate_params()
    n.params[type(model).__name__].append(model.get_params(deep=False))
    for name, value in (("n_features_in_", np.shape(X)[1]), ("classes_", np.array([0, 1]))):
        with contextlib.suppress(AttributeError):                       # XGBoost computes both from its trees
            setattr(model, name, value)
    return np.shape(X)[1]


@contextlib.contextmanager
def recording():
    """Every learner and the rule solver replaced by a recorder."""
    import joblib
    from interpret.glassbox import ExplainableBoostingClassifier as EBM
    from sklearn.ensemble import RandomForestClassifier as RF
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.neural_network import MLPClassifier as MLP
    from xgboost import XGBClassifier as XGB
    from blackbox_pipeline.models.mlp import estimator as mlp
    from corrected_cascade import stage3
    from glass_pipeline.glass_router.ilp_rule_selector.ilp_builder import ILPBuilder
    n = Notes()

    def lr_fit(self, X, y, sample_weight=None):
        for k in ("C", "l1_ratio"):
            n.given(f"LogisticRegression.{k}", getattr(self, k))
        self.coef_ = _weights(_fitted(n, self, X), self.C, self.l1_ratio)[None]
        self.intercept_, self.n_iter_ = np.zeros(1), np.array([1])
        return self

    def mlp_fit(self, X, y, classes=None):
        first = not hasattr(self, "direction_")
        n.epochs = 1 if first else n.epochs + 1
        if first:
            sizes = list(self.hidden_layer_sizes)
            for k, v in dict(layers=len(sizes), width=sizes[0], activation=self.activation, alpha=self.alpha, batch_size=self.batch_size,
                             learning_rate_init=self.learning_rate_init).items():
                n.given(f"MLPClassifier.{k}", v)
            self.direction_ = _weights(_fitted(n, self, X), sizes, self.activation, self.alpha, self.batch_size, self.learning_rate_init)
            self.coefs_, self.intercepts_, self.loss_ = [], [], 0.
        n.log.append(("rows of an epoch", len(y), int(np.sum(y))))
        return self

    def forest_fit(self, X, y, sample_weight=None):
        w, width = np.asarray(sample_weight, float), _fitted(n, self, X)
        got = dict({k: getattr(self, k) for k in ("n_estimators", "max_depth", "min_samples_leaf", "max_features", "class_weight")},
                   minority_weight=float(w[np.asarray(y) == 1].max() / w[np.asarray(y) == 0].max()))
        for k, v in got.items():
            n.given(f"RandomForestClassifier.{k}", v)
        warm = [dict(cold=-1, low=-1, hot=1, hot2=1).get(str(c).rpartition("_")[2], 0) for c in getattr(X, "columns", [0] * width)]
        self.direction_ = np.array(warm) + .1 * _weights(width, sorted(got.items(), key=str))
        self.importances_ = np.abs(self.direction_) / np.abs(self.direction_).sum()
        return self

    def boosted_fit(self, X, y, sample_weight=None, **_):
        name = "XGBClassifier" if isinstance(self, XGB) else "ExplainableBoostingClassifier"
        got = {k: getattr(self, k) for k in BOOSTED[name]}
        for k, v in got.items():
            n.given(f"{name}.{k}", v)
        weighted = sample_weight is not None and len(np.unique(np.asarray(sample_weight))) > 1
        n.given("XGBClassifier.sample_weight" if name == "XGBClassifier" else "EBM weights", "balanced" if weighted else "unweighted")
        pairs = [list(p) for p in getattr(self, "interactions", ()) or ()] if name != "XGBClassifier" else []
        if name != "XGBClassifier":
            n.given("EBMFactory.interactions", len(pairs))
        self.direction_ = _weights(_fitted(n, self, X), sorted(got.items()), weighted, pairs)
        if name != "XGBClassifier":
            self.term_names_ = [*X.columns, *(" & ".join(p) for p in pairs)]
            self.best_iteration_, self.intercept_ = np.array([1]), np.zeros(1)
        return self

    def terms(self, X):
        return np.hstack([np.asarray(X, float) * self.direction_, np.zeros((len(X), len(self.term_names_) - np.shape(X)[1]))])

    def solve(self, prob, time_limit=300, warm_start=False, gap_rel=None, gap_abs=None):
        n.log.append(("rule program", _program(prob), time_limit, gap_rel))
        self.last_sol_status, self.last_solver_log = 0, None
        return "Not Solved"

    def auc(y, p):
        return .5 + min(n.epochs, 4) / 100                              # better for four epochs, then flat: patience decides when to stop

    with contextlib.ExitStack() as s, contextlib.redirect_stdout(io.StringIO()), joblib.parallel_config(backend="sequential"):
        for owner, name, value in (
                (LR, "fit", lr_fit), (MLP, "partial_fit", mlp_fit), (MLP, "predict_proba", _rule), (RF, "fit", forest_fit),
                (RF, "predict_proba", _rule), (RF, "feature_importances_", property(lambda self: self.importances_)),
                (XGB, "fit", boosted_fit), (XGB, "predict_proba", _rule),
                (XGB, "get_booster", lambda self: SimpleNamespace(num_boosted_rounds=lambda: self.n_estimators)), (EBM, "fit", boosted_fit),
                (EBM, "predict_proba", _rule), (EBM, "eval_terms", terms), (EBM, "decision_function", lambda self, X: terms(self, X).sum(axis=1)),
                (ILPBuilder, "solve", solve), (mlp, "roc_auc_score", auc),
                (stage3, "additive_trace_error", lambda model, X: 0.)):
            s.enter_context(mock.patch.object(owner, name, value))
        yield n


def _program(prob) -> str:
    """The rule program as the solver would read it: names, coefficients and bounds."""
    with warnings.catch_warnings():                                     # PuLP 4 will list the constraints in another way
        warnings.simplefilter("ignore", DeprecationWarning)
        rows = sorted((k, sorted((v.name, c) for v, c in e.items()), e.constant, e.sense) for k, e in prob.constraints.items())
    return repr((prob.name, rows, sorted((v.name, c) for v, c in prob.objective.items())))


# =========================================================================== the sealed procedures
def pool():
    return W.pool(rows_per_day=20)


def stage1(config):
    from corrected_cascade import stage1 as S
    s, arm = P.settings(config), config.arm
    with recording() as n, _spied(n, arm):
        stage = S.fit_lr(pool(), dict(s.lr, cv_folds=2)) if arm == "glass" else S.fit_mlp(pool(), dict(s.mlp, cv_folds=2), n_jobs=1)
    return _trace(n, stage.optimal_threshold, stage.proba_train_oof, stage.calibration_method)


@contextlib.contextmanager
def _spied(n, arm):
    """The Stage 1 readers that are functions or the workbench's own estimator: their arguments, then the original call."""
    from blackbox_pipeline.models.mlp import estimator as mlp, stage as mlp_stage
    from glass_pipeline.lr import lr_stage_calibrated as lr
    from shared.stage1 import oof_calibration as cal
    owner = lr if arm == "glass" else mlp_stage
    cut, over, split, fit = owner.optimize_threshold_cv, mlp.oversample_positives, mlp.early_stopping_split, mlp.Stage1MLPClassifier.fit
    maps = dict(sigmoid=cal.PlattCalibrator.fit, isotonic=cal.IsotonicRegression.fit)

    def optimize(y, p, beta, grid_spec):
        n.note("optimize_threshold_cv.beta", beta)
        n.note("optimize_threshold_cv.grid_spec", grid_spec)
        return cut(y, p, beta=beta, grid_spec=grid_spec)

    def repeated(X, y, pos_ratio, rng):
        n.note("oversample_positives.pos_ratio", pos_ratio)
        return over(X, y, pos_ratio, rng)

    def stopping(y, val_fraction, seed):
        n.note("early_stopping_split.val_fraction", val_fraction)
        return split(y, val_fraction, seed)

    def network(self, X, y):
        n.note("Stage1MLPClassifier.max_epochs", self.max_epochs)
        n.note("Stage1MLPClassifier.patience", self.patience)
        return fit(self, X, y)

    def mapped(name):
        def inner(self, *a, **k):
            n.note("calibration map.method", name)
            return maps[name](self, *a, **k)
        return inner
    with mock.patch.object(owner, "optimize_threshold_cv", optimize), mock.patch.object(mlp, "oversample_positives", repeated), \
            mock.patch.object(mlp, "early_stopping_split", stopping), mock.patch.object(mlp.Stage1MLPClassifier, "fit", network), \
            mock.patch.object(cal.PlattCalibrator, "fit", mapped("sigmoid")), mock.patch.object(cal.IsotonicRegression, "fit", mapped("isotonic")):
        yield


def _trace(n: Notes, *results) -> SimpleNamespace:
    text = repr([n.log, [np.asarray(r).tolist() if isinstance(r, (np.ndarray, pd.Series, list)) else r for r in results]])
    return SimpleNamespace(seen=dict(n.seen), digest=zlib.crc32(text.encode()), params=dict(n.params), result=results)


class _Caught(Exception):
    pass


#: The sealed beam of 100 rules, cut down to keep the tests short. It is not a setting.
BEAM = 8


def router(config):
    """The router fit up to and including the rule program (GLASS), or the whole fit (OPAQUE)."""
    from corrected_cascade import stage2 as S
    s = P.settings(config).stage2
    with recording() as n:
        if config.arm == "opaque":
            return _forest_router(n, S, s)
        from glass_pipeline.glass_router.pipeline.glass_router_pipeline import GlassRouterPipeline as Pipeline
        got = {}

        def caught(self, X, y, *, inner_features=None):
            got.update(pipeline=self, X=X, y=y)
            raise _Caught
        with mock.patch.object(Pipeline, "fit", caught), contextlib.suppress(_Caught):
            S.fit_glass(pool(), s)
        return _rules(n, **got)


def _board(columns, rows: int = 1000):
    """Rows whose bins separate the classes, so that rules pass every gate in both passes. Only some bins of four features are in use."""
    rng = np.random.default_rng(11)
    used = dict(nsd=("cold", "warm", "hot"), jed=("cold", "warm", "hot"), cci=("low", "valley", "hot2"), eci=("cold", "mid", "hot"))
    X, tilt = pd.DataFrame(0, index=np.arange(rows), columns=list(columns)), np.zeros(rows)
    for strength, (feature, bins) in zip((2.2, 1.6, 1.1, .8), used.items()):
        at = rng.choice(3, rows, p=(.4, .35, .25))
        tilt += strength * (at - 1)
        for i, b in enumerate(bins):
            X[f"{feature}_{b}"] = (at == i).astype(int)
    return X, pd.Series((rng.random(rows) < 1 / (1 + np.exp(1.6 - tilt))).astype(int), index=X.index)


def _rules(n, pipeline, X, y):
    """Both passes of the sealed pipeline's own parts: candidates, evaluation, gates, and the program for the solver."""
    from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import SelectorInfeasibleError
    X, y = _board(X.columns)
    X = X[[c for c in X if X[c].any()]]
    for k, v in pipeline.config.to_dict().items():
        n.note(f"GlassRouterConfig.{k}", v)
    results = []
    for cls, name in ((0, "pass1"), (1, "pass2")):
        generator = pipeline._new_generator()
        generator.beam_search.beam_width = BEAM
        found = [r for r in generator.generate_candidates(X, y) if r.predicted_class == cls]
        kept = pipeline._new_evaluator().evaluate_candidates(found, X, y)
        n.params["rules"] += kept
        results += [name, sorted(repr((sorted(r.segment), r._beam_score)) for r in found), sorted(repr((sorted(r.segment), r.support)) for r in kept)]
        try:
            chosen = pipeline._new_selector().select_rules(evaluated_rules=kept, y_val=y, X_val=X, segment_builder=pipeline.segment_builder,
                                                           passes=(name,))
            results.append([repr(r.segment) for r in chosen[f"{name}_rules"]])
        except SelectorInfeasibleError as exc:
            results.append(str(exc))
    return _trace(n, *results)


def _forest_router(n, S, s):
    """The sealed router with every forest replaced, fitted on the board: both cuts come from the real threshold solver."""
    from blackbox_pipeline.models.rf_router.router import two_pass
    solver, Router, got, results = two_pass.ThresholdSolver, two_pass.RFRouter, {}, []
    init, fit = solver.__init__, Router.fit

    def started(self, constraints, *a, **k):
        for name, value in constraints.to_dict().items():
            n.note(f"OperatingConstraints.{name}", value)
        init(self, constraints, *a, **k)

    def caught(self, X, y, *a, **k):
        got.update(router=self, X=X)
        raise _Caught
    with mock.patch.object(solver, "__init__", started):
        with mock.patch.object(Router, "fit", caught), contextlib.suppress(_Caught):
            S.fit_rf(pool(), s)
        X, y = _board(got["X"].columns, 1500)
        try:
            done = fit(got["router"], X, y, "board")
            results += [vars(done.thresholds_), done.predict(X)]
        except ValueError as exc:                                   # no cut meets the constraints: a result like any other
            results.append(f"{type(exc).__name__}: {exc}")
    return _trace(n, *results)


@functools.lru_cache(maxsize=1)
def block():
    """The sealed Stage 3 block of the synthetic pool: features, folds and weights, without a model."""
    from corrected_cascade import stage3 as S
    return S.make_block(pool())


@contextlib.contextmanager
def _calibration(n):
    from feature_research import stage3_r5 as r5
    from shared.stage3.calibration import Stage3Calibrator as Calibrator
    from shared.stage3.thresholding import F2ThresholdSelector as Selector
    calibrator, selector, error = Calibrator.__init__, Selector.__init__, r5.calculate_ece

    def made(self, *a, **k):
        calibrator(self, *a, **k)
        for name in ("method", "force", "ece_threshold", "ece_bins"):
            n.note(f"Stage3Calibrator.{name}", getattr(self, name))

    def chosen(self, *a, **k):
        selector(self, *a, **k)
        for name in ("beta", "low", "high", "steps"):
            n.note(f"F2ThresholdSelector.{name}", getattr(self, name))

    def measured(*a):
        n.log.append(("calibration error", error(*a)))
        return n.log[-1][1]
    with mock.patch.object(Calibrator, "__init__", made), mock.patch.object(Selector, "__init__", chosen):
        with mock.patch.object(r5, "calculate_ece", measured):
            yield


def stage3(config, option=None):
    """The out-of-fold scores of one option and the model fitted on every row, with the calibration and the cut they lead to."""
    from corrected_cascade import stage3 as S
    s, arm = P.settings(config), dict(glass="EBM", opaque="XGB")[config.arm]
    given = s.ebm if arm == "EBM" else s.xgb
    fixed = config.values("stage3")[dict(EBM="interactions", XGB="weighting")[arm]]
    option = option or (fixed if fixed != "selected" else dict(EBM="fixed_two", XGB="balanced")[arm])
    rows = block()
    with recording() as n, _calibration(n):
        lock = P.fixed_lock(rows, arm, option, given)
        done = S.fit_producer(rows, lock, given)
    scores = lock["streams"][option]
    return _trace(n, option, scores["raw"], scores["calibrated"], scores["cut"], lock["metadata"][option]["gate"], done.cut,
                  done.identity["calibration_gate"], done.identity["calibration"])


def rows4(routed: bool = True, rows: int = 600):
    """Stage 4 fitting rows with three voters, or with a router that covers no row."""
    rng = np.random.default_rng(3)
    y = pd.Series((rng.random(rows) < .3).astype(int))
    vote = lambda pull: 1 / (1 + np.exp(-(rng.normal(size=rows) + pull * (y - .5))))
    route = np.full(rows, "uncertain")
    if routed:
        route = np.where(rng.random(rows) < .5, "uncertain", np.where(y + rng.normal(size=rows) > .8, "pass2", "pass1"))
    score = np.where(route == "pass1", .05, np.where(route == "pass2", .4, .3))
    return pd.DataFrame(dict(y=y, stage1_proba=vote(1.2), stage3_proba=vote(1.6), route=route, router_score=score, router_base_rate=.3))


def stage4(config):
    """The fourth stage on scripted fitting rows: the formula, or the search over parameter sets with its class cut."""
    from blackbox_pipeline.models.meta_xgb.estimator import MetaXGBEstimator as Meta
    from corrected_stage4 import step4a
    from feature_research import stage4_nested as N
    given, F = P.stage4(config), rows4()
    with recording() as n:
        if config.arm == "glass":
            cut, weigh = N.find_recall_threshold, N.compute_hybrid_weights

            def placed(y, p, target_recall):
                n.note("find_recall_threshold.target_recall", target_recall)
                return cut(y, p, target_recall)

            def weighed(*a, alpha, **k):
                n.note("compute_hybrid_weights.alpha", alpha)
                return weigh(*a, alpha=alpha, **k)
            with mock.patch.object(N, "find_recall_threshold", placed), mock.patch.object(N, "compute_hybrid_weights", weighed):
                return _trace(n, P.formula(given["candidate"], F))
        fit, sets = Meta.fit, []

        def tried(self, params, *a, **k):
            sets.extend([] if params in sets else [dict(params)])
            return fit(self, params, *a, **k)
        y = F.y.to_numpy()
        ledger = SimpleNamespace(call=lambda arm, k, kind, key, run: run(), reason=lambda: "")
        with mock.patch.object(Meta, "fit", tried):
            entry, found = step4a.fit_meta("opaque", 0, F.drop(columns="y"), y, step4a.inner_folds(y, 0), ledger, given["candidates"])
        n.seen["MetaXGBEstimator.params"] = [sets]
        n.note("full_cut.CLASS_THRESHOLDS", given["class_cuts"])
        return _trace(n, entry["winner"], entry["params"], P.class_cut(y, found["score"], given["class_cuts"]))


def policy(config):
    """The cuts of a policy on scripted fitting rows, through PR 47's own lock functions."""
    from selective5b import selective as F
    rng, v, n = np.random.default_rng(5), config.values("policy"), Notes()
    y = (rng.random(4000) < .25).astype(int)
    score = 1 / (1 + np.exp(-(rng.normal(size=4000) + 1.5 * (y - .5))))
    calls = (score >= .55).astype(int)
    sure = dict(margin=F.margin_confidence(score, .55), reliability=F.reliability_confidence(np.clip(.5 + .4 * rng.random(4000), 0, 1)))
    if v["family"] == "native":
        return _trace(n, calls)
    found = P.lock_policy(v, calls=calls, confidence=sure[v.get("ordering", "margin")], score=score, y=y)
    return _trace(n, {k: x for k, x in found.items() if k != "fitting"})


#: Which of these follows a section.
FOLLOW = dict(stage1=stage1, stage2=router, stage3=stage3, stage4=stage4, policy=policy)
