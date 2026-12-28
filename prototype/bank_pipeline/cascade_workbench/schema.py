"""The configuration schema of the corrected cascades: every setting, whether it can be changed, and who reads it.

One catalogue serves both arms, the notebooks, the terminal and the bounded search. It holds no accepted value. ``source`` names where
PR 47 keeps the value, and ``reference_values`` reads it from there.

Each setting belongs to one class (``USES``):

* ``policy``: acts on scores that exist. No model is fitted.
* ``refit``: changes a stage, which is then fitted again together with everything that depends on it.
* ``frozen``: a registered scientific choice, or a value every fit derives for itself.
* ``unsupported``: the corrected procedures offer no way to change it, or nothing would come of changing it.

``why`` gives the reason for the last two in one of the words of ``REASONS``. The class follows from the code that reads the setting, not
from its name or its stage: a Stage 1 cut needs a refit, because Stage 3 is chosen with it, while the Stage 4 class cut does not.
``reads`` names the reader. The tests change every editable setting and check that this reader receives the new value.

Everything here is read-only, all the way down. The catalogue and the profiles serve every configuration of a process, so nobody who looks at
one of them can change what the next configuration is built from (``frozen``, ``plain``)."""
from __future__ import annotations

import ast
import importlib
import inspect
import json
import math
import numbers
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

VERSION = "1.0.0"
ARMS = ("glass", "opaque")
SECTIONS = ("stage1", "stage2", "stage3", "stage4", "policy")

USES = MappingProxyType(dict(
    policy="editable, no fit", refit="editable, needs a refit", frozen="frozen", unsupported="unsupported"))
REASONS = MappingProxyType(dict(
    registered="a registered scientific choice. Changing it needs its own registration",
    derived="every fit derives it from its own fitting rows, so it is never set",
    fixed="written into sealed code, which offers no argument for it",
    inherited="an estimator default that the corrected procedures never pass, so no setting reaches it",
    unread="it is stored, and no code reads it",
    misleading="it is read, but it cannot do what its name promises",
    runtime="it changes how a fit runs, not what it computes"))


class ConfigurationError(ValueError):
    """A configuration was refused. ``problems`` lists every reason, each naming the setting, the value and the restriction."""

    def __init__(self, problems: Sequence[str]):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__(self.problems[0] if len(self.problems) == 1 else
                         f"{len(self.problems)} problems:\n" + "\n".join(f"  - {p}" for p in self.problems))


# =========================================================================== values nobody can change
def frozen(value: Any) -> Any:
    """A read-only copy, all the way down: mappings become read-only mappings, and lists become tuples."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: frozen(v) for k, v in value.items()})
    return tuple(frozen(v) for v in value) if isinstance(value, (list, tuple)) else value


def plain(value: Any) -> Any:
    """A copy in ordinary dicts and lists, all the way down. Whoever gets one can change it, and changes nothing else."""
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    return [plain(v) for v in value] if isinstance(value, (list, tuple)) else value


class ReadOnly:
    """The base of what holds such values. Nothing in it can change, so ``copy`` and ``deepcopy`` give the object itself."""

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


# =========================================================================== what a value may be
def _shown(v: float) -> str:
    return str(int(v)) if math.isfinite(v) and float(v).is_integer() else repr(float(v))


@dataclass(frozen=True)
class Domain:
    """The values a setting may take. ``accept`` returns the one canonical form, so equal requests give equal configurations."""
    kind: str                                            # integer, number, switch, choice, grid, cuts or proposals
    low: float = -math.inf
    high: float = math.inf
    outside: str = ""                                    # "low", "high" or "low high": the ends that are not allowed themselves
    choices: Tuple[str, ...] = ()
    none: str = ""                                       # what None means, where None is allowed

    def __str__(self) -> str:
        said = []
        if self.kind in ("integer", "number"):
            low, high = _shown(self.low), _shown(self.high)
            ends = [f"above {low}" if "low" in self.outside else f"{low} or more"] * (self.low > -math.inf)
            ends += [f"below {high}" if "high" in self.outside else f"at most {high}"] * (self.high < math.inf)
            both = len(ends) == 2 and not self.outside
            said.append(dict(integer="whole number", number="number")[self.kind] + ", " + (f"{low} to {high}" if both else " and ".join(ends)))
        said += [", ".join(self.choices)] * bool(self.choices)
        said += dict(switch=["true, false"], grid=["[start, stop, step] between 0 and 1"], cuts=["list of cuts between 0 and 1"],
                     proposals=["list of parameter sets, each with all seven names"]).get(self.kind, [])
        said += [f"none ({self.none})"] * bool(self.none)
        return ", or ".join(said)

    def accept(self, value: Any) -> Any:
        if value is None:
            if self.none:
                return None
            raise ValueError("needs a value")
        if self.kind == "switch":
            if isinstance(value, bool):
                return value
            raise ValueError("must be true or false")
        if isinstance(value, str) and value in self.choices:
            return value
        if self.kind == "choice":
            raise ValueError(f"must be one of: {self}")
        if self.kind in ("grid", "cuts"):
            return self._list(value)
        if self.kind == "proposals":
            return _proposals(value)
        return self._number(value)

    def _number(self, value: Any):
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
            raise ValueError(f"must be a {self}")
        if self.kind == "integer":
            if not isinstance(value, numbers.Integral):
                raise ValueError(f"must be a {self}, written without a decimal point")
            value = int(value)
        else:
            value = float(value)
        if (value < self.low or value > self.high or ("low" in self.outside and value == self.low) or
                ("high" in self.outside and value == self.high)):
            raise ValueError(f"must be a {self}")
        return value

    def _list(self, value: Any) -> List[float]:
        inside = Domain("number", 0, 1, "low high")
        if isinstance(value, (str, Mapping)) or not isinstance(value, Sequence):
            raise ValueError(f"must be a {self}")
        try:
            found = [inside._number(v) for v in value]
        except ValueError:
            raise ValueError(f"must be a {self}") from None
        if self.kind == "grid":
            if len(found) != 3 or found[0] + found[2] >= found[1]:
                raise ValueError("must be [start, stop, step] with at least two points between start and stop. Stop itself is not tried")
        elif not found or len(set(found)) != len(found):
            raise ValueError("must list at least one cut, and none twice")
        return found


def _proposals(value: Any) -> List[Dict[str, Any]]:
    """Meta-XGBoost parameter sets in the estimator's own canonical form. Their order is kept: a tie goes to the first."""
    from blackbox_pipeline.models.meta_xgb.estimator import MetaXGBEstimator
    if isinstance(value, (str, Mapping)) or not isinstance(value, Sequence) or not value:
        raise ValueError("must be a list of at least one parameter set")
    est, out = MetaXGBEstimator(), []
    for i, p in enumerate(value):
        try:
            if not isinstance(p, Mapping):
                raise ValueError("not a set of named parameters")
            out.append(est.normalize_params(dict(p)))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"parameter set {i + 1}: {exc.args[0]}") from None
        if out[-1] in out[:-1]:
            raise ValueError(f"parameter set {i + 1} repeats an earlier one")
    return out


COUNT = Domain("integer", 1)
SHARE = Domain("number", 0, 1)                           # both ends allowed
FLOOR = Domain("number", 0, 1, "low")                    # a floor of 0 imposes nothing
CEILING = Domain("number", 0, 1, "high")                 # a ceiling of 1 imposes nothing
POSITIVE = Domain("number", 0, outside="low")
NOT_NEGATIVE = Domain("number", 0)
INSIDE = Domain("number", 0, 1, "low high")
SWITCH = Domain("switch")
MAPS = Domain("choice", choices=("sigmoid", "isotonic"))


# =========================================================================== one setting
@dataclass(frozen=True)
class Setting(ReadOnly):
    """One setting of one arm. ``when`` names the settings and values under which it is read at all: otherwise an override is refused.
    ``effort`` marks a setting that can change how long a fit takes, so a recorded time no longer describes it."""
    arm: str
    section: str
    name: str
    use: str
    what: str
    source: str = ""
    domain: Optional[Domain] = None
    reads: str = ""
    why: str = ""
    note: str = ""
    group: str = ""                                      # the heading it is listed under
    when: Mapping[str, Tuple[Any, ...]] = field(default_factory=dict)
    kinds: Tuple[str, ...] = ()                          # the nodes of PR 47's graph whose procedure reads it
    effort: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "when", MappingProxyType(dict(self.when)))      # the catalogue is shared by every configuration

    @property
    def editable(self) -> bool:
        return self.use in ("policy", "refit")

    @property
    def path(self) -> str:
        return f"{self.section}.{self.name}"

    def active(self, values: Mapping[str, Any]) -> bool:
        """Whether the implementation reads this setting under these values of its section."""
        return all((values.get(k) is not None) if want is SET else values.get(k) in want for k, want in self.when.items())

    def condition(self) -> str:
        return " and ".join(f"{k} is set" if want is SET else f"{k} is {' or '.join(_word(w) for w in want)}"
                            for k, want in self.when.items())


#: ``when`` value: the other setting is not None.
SET = ("any value",)
#: The value of a Pass 2 forest setting that follows the Pass 1 forest.
SAME = "same"


def _word(v: Any) -> str:
    return str(v).lower() if isinstance(v, bool) else str(v)


class _Section:
    """The catalogue of one stage while it is written down."""

    def __init__(self, arm: str, section: str, kinds: Tuple[str, ...] = ()):
        self.arm, self.section, self.kinds, self.items, self.group = arm, section, kinds, [], ""

    def add(self, name: str, use: str, what: str, source: str = "", domain: Optional[Domain] = None, reads: str = "", **more) -> None:
        self.items.append(Setting(self.arm, self.section, name, use, what, source, domain, reads, kinds=self.kinds,
                                  group=self.group if use in ("policy", "refit") else "", **more))

    def refit(self, name, what, source, domain, reads, **more):
        self.add(name, "refit", what, source, domain, reads, **more)

    def policy(self, name, what, source, domain, reads, **more):
        self.add(name, "policy", what, source, domain, reads, **more)

    def frozen(self, name, what, source="", why="registered", **more):
        self.add(name, "frozen", what, source, why=why, **more)

    def unsupported(self, name, what, source="", why="fixed", **more):
        self.add(name, "unsupported", what, source, why=why, **more)


# =========================================================================== Stage 1
def _cut_and_map(s: _Section, root: str, reader: str) -> None:
    s.group = "Probability and cut"
    s.refit("calibration_method", "How scores become probabilities", f"{root}.calibration_method", MAPS, "calibration map.method",
            note="PR 39 also had 'auto', for diagnostics only")
    s.refit("threshold_beta", "Weight of recall in the F-score that places the Stage 1 cut", f"{root}.threshold_beta", POSITIVE,
            "optimize_threshold_cv.beta", note="Stage 3 is chosen with the resulting flags, so this cut is not a policy setting")
    s.refit("threshold_grid", "Cuts that are tried", f"{root}.threshold_grid", Domain("grid"), "optimize_threshold_cv.grid_spec")
    s.frozen("features", "The three as-of features (stage1-features 3.0.0)", "features.stage1")
    s.frozen("cv_folds", "Folds of the nested out-of-fold scores", f"{root}.cv_folds")
    s.frozen("random_state", "Seed of folds and learner", f"{root}.{reader}random_state")
    s.frozen("cut", "The learned cut", why="derived")


_TUNING = "Search for parameters inside the stage. PR 47 passes the registered ones and never searches"
_CAPPED = "PR 47's workers cap it at one"


def _glass_1() -> _Section:
    s = _Section("glass", "stage1", ("lr",))
    s.group = "Model"
    s.refit("C", "Inverse strength of the regularisation. Smaller is stronger", "lr.params.C", POSITIVE, "LogisticRegression.C",
            effort=True)
    s.refit("penalty", "Form of the regularisation", "lr.params.penalty", Domain("choice", choices=("elasticnet", "l1", "l2")),
            "LogisticRegression.l1_ratio", effort=True, note="l1 and l2 are the two ends of l1_ratio")
    s.refit("l1_ratio", "Share of the L1 part", "lr.params.l1_ratio", SHARE, "LogisticRegression.l1_ratio", effort=True,
            when=dict(penalty=("elasticnet",)))
    _cut_and_map(s, "lr", "")
    s.frozen("saga_guard", "Refit rule for a solver that reaches its iteration limit", "lr.saga_guard.enabled")
    s.unsupported("solver", "Optimiser", "lr_estimator.solver")
    s.unsupported("max_iter", "Iteration limit", "lr_estimator.max_iter")
    s.unsupported("class_weight", "Weight of the two classes", "lr_estimator.class_weight")
    s.unsupported("optimize_threshold", "Learn the cut instead of using 0.5",
                  "default:glass_pipeline.lr.lr_stage_calibrated:CalibratedLRStage.optimize_threshold")
    s.unsupported("tuning", _TUNING)
    s.unsupported("tol", "Convergence tolerance", "default:sklearn.linear_model:LogisticRegression.tol", "inherited")
    return s


def _opaque_1() -> _Section:
    s = _Section("opaque", "stage1", ("mlp",))
    s.group = "Network"
    s.refit("n_layers", "Hidden layers. A second layer has half the width", "mlp.params.n_layers", Domain("integer", 1, 2),
            "MLPClassifier.layers", effort=True)
    s.refit("width", "Units of the first hidden layer", "mlp.params.width", COUNT, "MLPClassifier.width", effort=True)
    s.refit("activation", "Activation function", "mlp.params.activation", Domain("choice", choices=("relu", "tanh", "logistic", "identity")),
            "MLPClassifier.activation", effort=True)
    s.group = "Training"
    s.refit("alpha", "L2 regularisation", "mlp.params.alpha", NOT_NEGATIVE, "MLPClassifier.alpha", effort=True)
    s.refit("learning_rate_init", "Step size of Adam", "mlp.params.learning_rate_init", POSITIVE, "MLPClassifier.learning_rate_init",
            effort=True)
    s.refit("batch_size", "Rows per gradient step", "mlp.params.batch_size", COUNT, "MLPClassifier.batch_size", effort=True,
            note="The estimator clips it to the rows of a fit, so a value above the smallest fit is refused")
    s.refit("pos_ratio", "Subscribers are repeated until they reach this share of the non-subscribers", "mlp.params.pos_ratio",
            NOT_NEGATIVE, "oversample_positives.pos_ratio", effort=True,
            note="0 switches it off. A ratio the rows already have would change nothing and is refused")
    s.refit("max_epochs", "Most passes over the rows", "mlp.fixed.max_epochs", COUNT, "Stage1MLPClassifier.max_epochs", effort=True)
    s.refit("patience", "Passes without a better validation AUC before a fit stops", "mlp.fixed.patience", COUNT,
            "Stage1MLPClassifier.patience", effort=True)
    s.refit("val_fraction", "Share of a fit's rows kept to decide when to stop", "mlp.fixed.val_fraction",
            Domain("number", 0, .5, "low high"), "early_stopping_split.val_fraction", effort=True)
    _cut_and_map(s, "mlp", "fixed.")
    s.frozen("stopping_isolation", "The stopping rows never reach the encoder or the scaler of their own fit", "mlp.stopping")
    s.unsupported("split_seed", "Own seed for the stopping rows", "mlp.split_seed", "misleading",
                  note="It moves the encoder's stopping rows and not the network's, so the isolation check then fails every fit")
    s.unsupported("imbalance", "Handling of the rare class: oversampling",
                  "default:blackbox_pipeline.models.mlp.estimator:Stage1MLPClassifier.imbalance", "inherited")
    s.unsupported("solver", "Optimiser: Adam, with scikit-learn's own moments")
    s.unsupported("tuning", _TUNING)
    s.unsupported("n_jobs", "Parallel folds", "mlp.n_jobs", "runtime")
    return s


# =========================================================================== Stage 2
_ROUTER = "GlassRouterConfig."
_FOREST = (("n_estimators", "Trees", COUNT, True), ("max_depth", "Deepest split", Domain("integer", 1, none="no limit"), True),
           ("min_samples_leaf", "Fewest rows in a leaf", COUNT, True),
           ("max_features", "Features tried per split: a share, or a rule", Domain("number", 0, 1, "low", ("sqrt", "log2"), "all"), True),
           ("minority_weight", "Extra weight of a subscriber", POSITIVE, False),
           ("class_weight", "Weight of the two classes", Domain("choice", choices=("balanced", "balanced_subsample"), none="equal"), False))


def _glass_2() -> _Section:
    s = _Section("glass", "stage2", ("glass_crossfit", "glass_router"))
    r = lambda name, what, domain, **more: s.refit(name, what, f"router.{name}", domain, _ROUTER + name, effort=True, **more)  # all move the solver
    s.group = "Pass 1, all its rules together"
    r("min_union_npv_pass1", "Lowest share of non-subscribers among the rows it routes", FLOOR)
    r("max_union_leakage_rate_pass1", "Largest share of all subscribers it may route away", CEILING)
    r("min_union_support_pass1", "Fewest rows it routes", COUNT)
    r("min_pass1_rules", "Fewest rules", COUNT)
    r("max_pass1_rules", "Most rules", COUNT)
    s.group = "Pass 2, all its rules together"
    r("min_union_precision_pass2", "Lowest share of subscribers among the rows it flags", FLOOR)
    r("min_union_support_pass2", "Fewest rows it flags", COUNT)
    r("min_pass2_rules", "Fewest rules", COUNT)
    r("max_pass2_rules", "Most rules", COUNT)
    depth3 = "Full strength at depth 3. A shorter rule needs half of the smaller of the two supports"
    s.group = "One Pass 1 rule"
    r("min_precision_not_subscribe", "Lowest share of non-subscribers among its rows", SHARE)
    r("max_precision_not_subscribe", "Highest share of non-subscribers among its rows", SHARE)
    r("max_subscriber_leakage_rate", "Largest share of all subscribers it may route away", SHARE)
    r("max_subscriber_leakage_absolute", "Most subscribers it may route away", Domain("integer", 0))
    r("min_support_pass1", "Fewest rows it covers", COUNT, note=depth3)
    s.group = "One Pass 2 rule"
    r("min_precision_subscribe", "Lowest share of subscribers among its rows", SHARE)
    r("max_precision_subscribe", "Highest share of subscribers among its rows", SHARE)
    r("min_recall_subscribe", "Smallest share of all subscribers it finds", SHARE)
    r("max_recall_subscribe", "Largest share of all subscribers it finds", SHARE)
    r("min_support_pass2", "Fewest rows it covers", COUNT, note=depth3)
    s.group = "Search for rules"
    r("max_complexity", "Longest rule, in conditions", Domain("integer", 2, 8),
      note="The predicates come from eight features, and a rule uses each once. Precision, recall and leakage hold at every length. The search "
           "makes no candidate from a single condition, so a limit of 1 would find no rule at all")
    both = "The rate and the fraction limit the same share, so the smaller of the two decides"
    r("max_leakage_rate_depth2", "Two-condition Pass 1 rules holding a larger share of all subscribers are dropped", SHARE, note=both)
    r("max_leakage_fraction_depth2", "Two-condition Pass 1 rules holding a larger share of all subscribers are dropped", SHARE, note=both)
    r("diversity_weight", "How strongly the search spreads over different features", SHARE,
      note="The penalty grows with every rule that shares a feature and is capped at 90%, so larger weights soon act alike")
    r("enable_novelty_constraints", "Whether each selected rule must cover rows of its own", SWITCH)
    for p in (1, 2):
        r(f"min_novelty_ratio_pass{p}", f"Pass {p}: smallest share of a rule's rows that no other selected rule covers", SHARE,
          when=dict(enable_novelty_constraints=(True,)))
    s.group = "Forest that orders the features for the search"
    for name, what, domain, effort in _FOREST[:-1]:
        s.refit(f"ranker_{name}", what, f"ranker.{name}", domain, f"RandomForestClassifier.{name}", effort=effort,
                note="The forest only orders the features the search tries. It takes no decision")
    s.group = ""
    s.frozen("predicates", "The 29 ordered bins rules are made of (stage2-router-bins 2.0.0)", "code:shared.stage2.binning:RF_FEATURES_BINARY")
    s.frozen("pass2_population", "Pass 2 learns on the rows Pass 1 leaves, decided out of fold", "router.pass2_population")
    s.frozen("pass1_oof_folds", "Folds of those out-of-fold decisions. PR 38's fit status expects five", "router.pass1_oof_folds")
    s.frozen("inner_feature_ranker", "Each fold ranks features with its own forest", "router.inner_feature_ranker")
    s.frozen("remainder_min_size", "Fewest rows Pass 2 may learn on", "router.remainder_min_size")
    s.frozen("pass2_union_objective", "Pass 2 flags as many rows as its floors allow. The Stage 2 contract admits no other objective",
             "router.pass2_union_objective")
    s.frozen("random_state", "Seed of folds and forests", "router.random_state")
    s.frozen("recovery", "PR 47's proof rule for solver runs that stop unproven. Registered for 17 named nodes of its own run", "recovery")
    generator = "default:glass_pipeline.glass_router.rule_generator.rule_generator:RuleGenerator."
    selector = "glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector:ILPRuleSelector."
    s.unsupported("beam_width", "Rules kept per depth of the search", generator + "beam_width")
    s.unsupported("rule_ranking", "How the beam orders rules of equal depth")
    s.unsupported("min_complexity", "Shortest rule, in conditions", generator + "min_complexity")
    s.unsupported("max_coverage_not_subscribe", "Largest share of all rows one Pass 1 rule may cover", generator + "max_coverage_not_subscribe")
    s.unsupported("max_coverage_subscribe", "Largest share of all rows one Pass 2 rule may cover", generator + "max_coverage_subscribe")
    s.unsupported("feature_importance_threshold", "Least forest importance of a feature the search uses. 0 uses all of them",
                  generator + "feature_importance_threshold")
    s.unsupported("max_feature_usage", "Most selected rules that share a feature", f"default:{selector}max_feature_usage")
    s.unsupported("solver_seconds", "Time limit of one solve", f"code:{selector}TIME_LIMIT_PER_SOLVE")
    s.unsupported("solver_gap", "The solver stops only at a proven optimum or at its time limit")
    s.unsupported("greedy_novelty_weight", "Weight of new rows in the greedy choice that stands in for a solver without a result",
                  f"default:{selector}greedy_novelty_weight", note="The selector's other greedy arguments are superseded. No code reads them")
    s.unsupported("mode", "Router mode", "router.mode", "unread")
    s.unsupported("max_jaccard_overlap", "Overlap of two rules", "router.max_jaccard_overlap", "unread")
    s.unsupported("max_high_overlap_rules", "Rules with a high overlap", "router.max_high_overlap_rules", "unread")
    s.unsupported("max_feature_reuse_pass1", "Pass 1 rules that share a feature", "router.max_feature_reuse_pass1", "unread")
    s.unsupported("max_feature_reuse_pass2", "Pass 2 rules that share a feature", "router.max_feature_reuse_pass2", "unread")
    s.unsupported("ranker_class_weight", "Ranking forest: weight of the two classes", "ranker.class_weight", "unread",
                  note="The forest's builder writes 'balanced' itself")
    constant = "The corrected router gives its rules no forest confidence, so this adds the same constant to every rule"
    s.unsupported("lambda_rf_uncertainty", "Penalty for rules the forest is unsure of", "router.lambda_rf_uncertainty", "misleading", note=constant)
    s.unsupported("lambda_rf_misalignment", "Penalty for rules the forest disagrees with", "router.lambda_rf_misalignment", "misleading",
                  note=constant)
    s.unsupported("ranker_n_jobs", "Threads of the forest",
                  "default:glass_pipeline.glass_router.rf.feature_ranker:make_rf_feature_ranker_factory.n_jobs", "runtime", note=_CAPPED)
    return s


def _opaque_2() -> _Section:
    s = _Section("opaque", "stage2", ("rf_crossfit", "rf_router"))
    c = lambda name, what, domain, **more: s.refit(name, what, f"rf.constraints.{name}", domain, f"OperatingConstraints.{name}", **more)
    s.group = "Pass 1, the rows it routes"
    c("min_precision_not_subscribe", "Lowest share of non-subscribers among them", FLOOR)
    c("max_subscriber_leakage_rate", "Largest share of all subscribers among them", CEILING)
    c("max_subscriber_leakage_absolute", "Most subscribers among them", Domain("integer", 0, none="no limit"))
    c("min_pass1_coverage", "Smallest share of all rows it must route", Domain("number", 0, 1, "low", none="no floor"))
    c("min_band_support_pass1", "Fewest rows", COUNT)
    s.group = "Pass 2, the rows it flags"
    c("min_precision_subscribe", "Lowest share of subscribers among them", FLOOR)
    c("min_recall_subscribe", "Smallest share of the subscribers it must find", Domain("number", 0, 1, "low", none="no floor"))
    c("recall_denominator", "Which subscribers that share counts: all, or those Pass 1 leaves", Domain("choice", choices=("global", "remainder")),
      when=dict(min_recall_subscribe=SET))
    c("min_band_support_pass2", "Fewest rows", COUNT)
    s.group = "Pass 1 forest"
    for name, what, domain, effort in _FOREST:
        s.refit(name, what, f"rf.rf_params.{name}", domain, "RandomForestClassifier.pass1." + name, effort=effort)
    s.group = "Pass 2 forest"
    for name, what, domain, effort in _FOREST:
        s.refit(f"pass2_{name}", what, f"rf.pass2.{name}", replace(domain, choices=(SAME, *domain.choices)), "RandomForestClassifier.pass2." + name,
                effort=effort, note=f"'{SAME}' follows the Pass 1 forest")
    s.group = ""
    s.frozen("predicates", "The 29 ordered bins the forests read (stage2-router-bins 2.0.0)", "code:shared.stage2.binning:RF_FEATURES_BINARY")
    s.frozen("mode", "Two passes", "rf.mode")
    s.frozen("n_oof_folds", "Folds of the out-of-fold scores both cuts are solved on. PR 38's fit status expects five", "rf.n_oof_folds")
    s.frozen("eligibility", "Pass 2 learns on the rows Pass 1 leaves, each row judged without its own label", "rf.eligibility")
    s.frozen("eligibility_folds", "Folds of that judgement", "rf.eligibility_folds")
    s.frozen("stratify_oof", "Folds keep the subscriber rate", "rf.stratify_oof")
    s.frozen("remainder_min_size", "Fewest rows Pass 2 may learn on", "rf.remainder_min_size")
    s.frozen("random_state", "Seed of folds and forests", "rf.random_state")
    s.frozen("cuts", "The two learned cuts, one per forest", why="derived")
    s.unsupported("validate_nested", "Extra nested check", "rf.validate_nested", "misleading",
                  note="The router refuses it together with the corrected inner-fold features")
    s.unsupported("n_inner_folds", "Folds of that extra check", "rf.n_inner_folds", "unread")
    s.unsupported("require_band_ordering", "Order of the two cuts", "rf.constraints.require_band_ordering", "unread",
                  note="It belongs to the single-forest router. The two cuts here belong to different scores")
    for name, what in (("criterion", "Split criterion"), ("min_samples_split", "Fewest rows to split"), ("bootstrap", "Sampling of rows"),
                       ("max_samples", "Rows per tree"), ("max_leaf_nodes", "Most leaves")):
        s.unsupported(name, what, f"default:sklearn.ensemble:RandomForestClassifier.{name}", "inherited")
    s.unsupported("n_jobs", "Threads of a forest", "default:blackbox_pipeline.models.rf_router.forest:ForestTrainer.n_jobs", "runtime", note=_CAPPED)
    s.unsupported("verbose", "Printed progress", "rf.verbose", "runtime")
    return s


# =========================================================================== Stage 3
def _stage3_config(s: _Section, root: str) -> None:
    s.group = "Probability and cut"
    c = f"stage3.{root}.config."
    s.refit("calibration_method", "How scores become probabilities, where calibration is applied", c + "calibration_method",
            Domain("choice", choices=("isotonic", "sigmoid")), "Stage3Calibrator.method")
    s.refit("force_calibration", "Calibrate always, not only above the error limit", c + "force_calibration", SWITCH, "Stage3Calibrator.force")
    s.refit("ece_threshold", "Calibration error above which scores are calibrated", c + "ece_threshold", SHARE, "Stage3Calibrator.ece_threshold",
            when=dict(force_calibration=(False,)))
    s.refit("ece_bins", "Bins of that error", c + "ece_bins", Domain("integer", 2), "Stage3Calibrator.ece_bins",
            when=dict(force_calibration=(False,)))
    s.refit("threshold_beta", "Weight of recall in the F-score that places the Stage 3 cut", c + "beta", POSITIVE, "F2ThresholdSelector.beta")
    s.refit("threshold_low", "Lowest cut that is tried", c + "threshold_low", INSIDE, "F2ThresholdSelector.low")
    s.refit("threshold_high", "Highest cut that is tried", c + "threshold_high", INSIDE, "F2ThresholdSelector.high")
    s.refit("threshold_steps", "Number of cuts tried", c + "threshold_steps", Domain("integer", 2), "F2ThresholdSelector.steps")
    s.frozen("features", "The 13 as-of features (stage3-features 2.0.0)", "features.stage3")
    s.frozen("folds", "Three tuning folds with three inner folds each", "stage3.block.n_tune_folds")
    s.frozen("random_state", "Seed of folds and learner", c + "random_state")
    s.frozen("margin", "Loss difference that counts as a tie in the fitting-side choice", "stage3.margin")
    s.frozen("cut", "The learned cut on raw scores", why="derived")
    s.unsupported("n_jobs", "Threads of one fit", c + "n_jobs", "runtime")


def _glass_3() -> _Section:
    s = _Section("glass", "stage3", ("ebm_lock", "ebm_producer"))
    s.group = "Model"
    p = "stage3.EBM.params."
    s.refit("interactions", "Feature pairs: chosen on fitting rows by PR 47's rule, or one design for every context", "choice.EBM",
            Domain("choice", choices=("selected", "zero", "campaign", "fixed_two")), "EBMFactory.interactions",
            note="A fixed design needs no choice, so Stage 3 then stops depending on Stages 1 and 2")
    s.refit("learning_rate", "Step size of the boosting", p + "learning_rate", POSITIVE, "ExplainableBoostingClassifier.learning_rate", effort=True)
    s.refit("max_rounds", "Most boosting rounds", p + "max_rounds", COUNT, "ExplainableBoostingClassifier.max_rounds", effort=True)
    s.refit("max_bins", "Bins per feature", p + "max_bins", Domain("integer", 2), "ExplainableBoostingClassifier.max_bins", effort=True)
    s.refit("max_interaction_bins", "Bins per feature inside a pair", p + "max_interaction_bins", Domain("integer", 2),
            "ExplainableBoostingClassifier.max_interaction_bins", when=dict(interactions=("selected", "campaign", "fixed_two")), effort=True)
    _stage3_config(s, "EBM")
    s.unsupported("weighting", "Weight of the two classes: balanced")
    for name, what in (("outer_bags", "Models averaged into one"), ("inner_bags", "Bags inside a model"), ("validation_size", "Share kept to stop"),
                       ("early_stopping_rounds", "Rounds without progress"), ("early_stopping_tolerance", "Least progress"),
                       ("smoothing_rounds", "Smoothing rounds"), ("interaction_smoothing_rounds", "Smoothing rounds of pairs"),
                       ("max_leaves", "Leaves per tree"), ("min_samples_leaf", "Fewest rows in a leaf"), ("greedy_ratio", "Greedy rounds"),
                       ("reg_lambda", "L2 regularisation")):
        s.unsupported(name, what, f"default:interpret.glassbox:ExplainableBoostingClassifier.{name}", "inherited")
    return s


def _opaque_3() -> _Section:
    s = _Section("opaque", "stage3", ("xgb_lock", "xgb_producer"))
    s.group = "Model"
    r = lambda name, what, domain, **more: s.refit(name, what, f"stage3.XGB.params.{name}", domain, f"XGBClassifier.{name}", **more)
    s.refit("weighting", "Class weights: chosen on fitting rows by PR 47's rule, or one choice for every context", "choice.XGB",
            Domain("choice", choices=("selected", "balanced", "unweighted")), "XGBClassifier.sample_weight",
            note="A fixed weighting needs no choice, so Stage 3 then stops depending on Stages 1 and 2")
    r("n_estimators", "Trees", COUNT, effort=True)
    r("learning_rate", "Step size of the boosting", POSITIVE)
    r("max_depth", "Deepest split. 0 is no limit", Domain("integer", 0), effort=True)
    r("min_child_weight", "Least weight in a leaf", NOT_NEGATIVE, effort=True)
    r("subsample", "Share of rows per tree", FLOOR, effort=True)
    r("colsample_bytree", "Share of features per tree", FLOOR, effort=True)
    r("reg_lambda", "L2 regularisation", NOT_NEGATIVE)
    _stage3_config(s, "XGB")
    s.unsupported("objective", "Loss", "stage3.XGB.objective")
    s.unsupported("tree_method", "Tree construction: histograms")
    for name, what in (("gamma", "Least gain of a split"), ("reg_alpha", "L1 regularisation"), ("max_bin", "Histogram bins"),
                       ("max_delta_step", "Largest step of a leaf"), ("colsample_bylevel", "Share of features per level"),
                       ("colsample_bynode", "Share of features per split"), ("scale_pos_weight", "Weight of a subscriber"),
                       ("early_stopping_rounds", "Rounds without progress")):
        s.unsupported(name, what, f"default:xgboost:XGBClassifier.{name}", "inherited")
    return s


# =========================================================================== Stage 4
def _glass_4() -> _Section:
    s = _Section("glass", "stage4", ("stage4",))
    learned = "No estimator is trained: cuts and weights are computed again on fitting rows. PR 47 counts that as a fit"
    s.refit("target_recall", "Recall the LR vote and the EBM vote are each cut at", "formula.target_recall", FLOOR,
            "find_recall_threshold.target_recall", note=learned)
    s.refit("alpha", "Voter weights: 1 follows the Brier score only, 0 follows accuracy only", "formula.alpha", SHARE,
            "compute_hybrid_weights.alpha", note=learned)
    s.frozen("inner_folds", "Three inner folds for the fitting-side calls, seed 42", "code:feature_research.stage4_nested:INNER_FOLDS")
    s.frozen("voters", "LR, router and EBM. A row the router leaves uncertain has two voters")
    s.frozen("weights", "The learned voter weights and cuts", why="derived")
    s.unsupported("class_cut", "A row is called positive when its positive votes outweigh the others",
                  note="Use policy.family = recall_target to move the class cut")
    s.unsupported("min_weighted_confidence", "The formula's own abstention. PR 47 switches it off", note="Use the policy section to abstain")
    return s


def _opaque_4() -> _Section:
    s = _Section("opaque", "stage4", ("stage4",))
    s.refit("proposals", "Parameter sets that compete on the inner folds. The best mean F2 at 0.5 wins", "meta.proposals", Domain("proposals"),
            "MetaXGBEstimator.params", effort=True, note="One set means no search. PR 47 uses the twelve sets PR 43 drew")
    s.policy("class_cuts", "Cuts the class decision is chosen from: fewest FP + 2 FN on fitting rows", "meta.class_cuts", Domain("cuts"),
             "full_cut.CLASS_THRESHOLDS", note="The fitting-side scores of the winning set are stored, so no model is fitted")
    s.frozen("inner_folds", "Three inner folds, seed 42", "code:feature_research.stage4_nested:INNER_FOLDS")
    s.frozen("features", "The six Stage 4 channels", "code:blackbox_pipeline.models.meta_xgb.config:STAGE4_FEATURES")
    s.frozen("random_state", "Seed of the learner", "code:corrected_stage4.step4a:SEEDS.meta")
    s.frozen("winner", "The winning set and its cut", why="derived")
    s.unsupported("weighting", "Weight of the two classes: balanced")
    s.unsupported("colsample_bytree", "Share of features per tree",
                  "default:blackbox_pipeline.models.meta_xgb.config:MetaXGBSearchSpace.colsample_bytree")
    s.unsupported("selection_score", "What the sets compete on: mean F2 at 0.5")
    s.unsupported("n_jobs", "Threads of one fit", "default:blackbox_pipeline.models.meta_xgb.estimator:MetaXGBEstimator.n_jobs", "runtime")
    return s


# =========================================================================== the decision policy
#: PR 47 Step 5B's policy families: the name of its lock, and the settings each needs.
FAMILIES = MappingProxyType(dict(
    native=(None, (), "Every eligible row gets the Stage 4 call. Nothing abstains"),
    class_retention=("F.grid.{ordering}", ("positive_retention", "negative_retention"),
                     "Keep a share of the positive calls and a share of the negative calls, the surest first"),
    coverage=("F.shared.{ordering}", ("coverage",), "Keep a share of all calls, the surest first"),
    coverage_split=("F.split.{ordering}.errors", ("coverage",), "Keep a share of all calls, split between the classes for the fewest fitting errors"),
    joint=("J.{objective}", ("coverage",), "Decide both calls anew: positive above one cut, negative below another, for the fewest fitting errors"),
    recall_target=("C.er", ("effective_recall",), "Move the class cut to a recall on fitting rows. Nothing abstains")))


def _policy(arm: str) -> _Section:
    s = _Section(arm, "policy", ("policy",))
    ordered = ("class_retention", "coverage", "coverage_split")
    s.policy("family", "Which kind of policy", "policy.family", Domain("choice", choices=tuple(FAMILIES)), "lock")
    s.policy("ordering", "What makes a call sure: its distance from the class cut, or PR 47's reliability estimate", "policy.ordering",
             Domain("choice", choices=("margin", "reliability")), "confidence", when=dict(family=ordered))
    kept = Domain("number", 0, 1, "low")
    s.policy("positive_retention", "Share of the positive calls to keep", "", kept, "class_lock.positive", when=dict(family=("class_retention",)))
    s.policy("negative_retention", "Share of the negative calls to keep", "", kept, "class_lock.negative", when=dict(family=("class_retention",)))
    s.policy("coverage", "Share of all calls to keep", "", kept, "lock.coverage", when=dict(family=("coverage", "coverage_split", "joint")))
    s.policy("keep_native_recall", "Find at least as many subscribers on fitting rows as the native calls do", "policy.keep_native_recall", SWITCH,
             "joint_lock.min_tp", when=dict(family=("joint",)))
    s.policy("effective_recall", "Share of all subscribers to find on fitting rows", "", kept, "recut_er.target",
             when=dict(family=("recall_target",)))
    s.frozen("lock_rows", "Every cut is locked on the fitting rows of its own fold, then applied to that fold's other rows")
    s.frozen("reliability_estimate", "The PR 47 Step 4A model that estimates how likely a call is wrong. Only the reliability ordering reads it")
    s.frozen("population", "The 32,033 common development rows", "population.rows")
    s.frozen("cuts", "The locked cuts of each fold. They are never averaged", why="derived")
    s.unsupported("full_population_cut", "One cut for new customers", why="registered",
                  note="No selective policy was ever locked on the full population. New rows can use the native calls of the reference only")
    return s


CATALOGUE: Mapping[str, Mapping[str, Tuple[Setting, ...]]] = MappingProxyType({
    "glass": MappingProxyType({s.section: tuple(s.items) for s in (_glass_1(), _glass_2(), _glass_3(), _glass_4(), _policy("glass"))}),
    "opaque": MappingProxyType({s.section: tuple(s.items) for s in (_opaque_1(), _opaque_2(), _opaque_3(), _opaque_4(), _policy("opaque"))})})

#: What each stage is, for a reader who opens it for the first time.
STAGES: Mapping[str, Mapping[str, Tuple[str, str]]] = MappingProxyType(dict(
    glass=MappingProxyType(dict(
        stage1=("Logistic regression", "A calibrated probability from three as-of features."),
        stage2=("Symbolic router", "Two passes of readable rules. Pass 1 routes likely non-subscribers, Pass 2 likely subscribers. The rest stay "
                                   "uncertain: that is a Stage 2 route, not a final abstention."),
        stage3=("Explainable boosting machine", "Scores every row again, from 13 as-of features."),
        stage4=("Weighted formula", "LR, router and EBM vote. The formula weighs them and makes the call."),
        policy=("Decision policy", "Which Stage 4 calls are issued, and which rows abstain."))),
    opaque=MappingProxyType(dict(
        stage1=("Neural network", "A calibrated probability from three as-of features."),
        stage2=("Random forest router", "Two forests. Pass 1 routes likely non-subscribers, Pass 2 likely subscribers. The rest stay uncertain: "
                                        "that is a Stage 2 route, not a final abstention."),
        stage3=("XGBoost", "Scores every row again, from 13 as-of features."),
        stage4=("Meta-XGBoost", "Learns the call from the outputs of the three stages."),
        policy=("Decision policy", "Which Stage 4 calls are issued, and which rows abstain.")))))


#: Names of scikit-learn's own that a stage has other settings for.
INSTEAD = MappingProxyType(dict(hidden_layer_sizes=("n_layers", "width"), max_iter=("max_epochs",), validation_fraction=("val_fraction",),
                                n_iter_no_change=("patience",)))
#: The library estimator of each stage. The catalogue lists the arguments that matter most, and no configuration reaches any of the others.
LEARNERS: Mapping[str, Mapping[str, str]] = frozen(dict(
    glass=dict(stage1="sklearn.linear_model:LogisticRegression", stage2="sklearn.ensemble:RandomForestClassifier",
               stage3="interpret.glassbox:ExplainableBoostingClassifier"),
    opaque=dict(stage1="sklearn.neural_network:MLPClassifier", stage2="sklearn.ensemble:RandomForestClassifier", stage3="xgboost:XGBClassifier",
                stage4="xgboost:XGBClassifier")))


def learner_with(arm: str, section: str, name: str) -> str:
    """The estimator of a stage, if this is the name of one of its arguments."""
    module, _, learner = LEARNERS[arm].get(section, "").partition(":")
    return learner if learner and name in getattr(importlib.import_module(module), learner)().get_params() else ""


def settings(arm: str, section: Optional[str] = None) -> Tuple[Setting, ...]:
    return CATALOGUE[arm][section] if section else tuple(x for s in SECTIONS for x in CATALOGUE[arm][s])


def editable(arm: str, section: Optional[str] = None) -> Dict[str, Setting]:
    """The editable settings, by ``section.name``."""
    return {x.path: x for x in settings(arm, section) if x.editable}


def counts(arm: str) -> Dict[str, Dict[str, int]]:
    """Settings per section and class."""
    return {s: {u: sum(x.use == u for x in CATALOGUE[arm][s]) for u in USES} for s in SECTIONS}


# =========================================================================== the values PR 47 registered
def registered_sources() -> Dict[str, Any]:
    """Where ``Setting.source`` points. Every record is read now, through PR 47's own loader and against its pinned digest."""
    import contextlib
    import io
    from corrected_cascade import registration as R, stage2
    from corrected_stage4 import step4a as S
    from feature_research import stage4_nested as N
    from shared.features.schemas import STAGE1_FEATURES
    p = R.procedures(R.load())
    with contextlib.redirect_stdout(io.StringIO()):
        router = stage2.settings()
    rf = router.rf_config_factory().to_dict()
    rf["pass2"] = dict.fromkeys(rf["rf_params"], SAME) if rf["pass2_rf_params"] is None else rf["pass2_rf_params"]
    if rf["constraints"]["max_subscriber_leakage_absolute"] == _no_count_cap():
        rf["constraints"]["max_subscriber_leakage_absolute"] = None
    call = ast.parse(p["stage1"]["lr"]["estimator"].split("),")[0] + ")", mode="eval").body
    return dict(lr=p["stage1"]["lr"], mlp=p["stage1"]["mlp"], stage3=p["stage3"], router=router.glass_config.to_dict(),
                ranker=dict(router.ranker["rf_params"]), rf=rf, formula=dict(N.FORMULA),
                population=dict(rows=S.registration()["populations"]["outer_rows"]),
                meta=dict(proposals=S.proposals(), class_cuts=[float(c) for c in N.CLASS_THRESHOLDS]),
                lr_estimator={k.arg: ast.literal_eval(k.value) for k in call.keywords}, recovery=_recovery(),
                features=dict(stage1=list(STAGE1_FEATURES), stage3=list(p["stage3"]["features"])),
                choice=dict(EBM="selected", XGB="selected"), policy=dict(family="native", ordering="margin", keep_native_recall=False))


def _no_count_cap() -> int:
    from blackbox_pipeline.models.rf_router.contract import NO_COUNT_CAP
    return NO_COUNT_CAP


def _recovery() -> str:
    from corrected_cascade import recovery
    pin = recovery.registration_pin()
    return f"{pin['id']} {pin['version']}"


def registrations() -> Dict[str, str]:
    """The pinned digest of every registration the reference values come from. They are part of a configuration's identity."""
    from corrected_cascade import amendment, registration as R
    from corrected_stage4 import step4a as S
    from shared.stage2.contract import FROZEN_PROFILE_FINGERPRINT
    return dict(step2b_procedures=R.SHA256, step2b_glass_amendment=amendment.SHA256, step4a_decision_stages=S.SHA256,
                stage2_contract=FROZEN_PROFILE_FINGERPRINT)


def _lookup(source: str, roots: Mapping[str, Any]) -> Any:
    how, _, rest = source.partition(":")
    if how in ("code", "default"):
        module, _, name = rest.partition(":")
        at = importlib.import_module(module)
        *path, last = name.split(".")
        for part in path:
            at = getattr(at, part)
        if how == "code":                                                # a copy: the original is a table of a sealed module
            return plain(at[last] if isinstance(at, Mapping) else getattr(at, last))
        given = inspect.signature(at).parameters.get(last)
        return plain(given.default if given is not None else at().get_params()[last])
    value = roots
    for part in source.split("."):
        value = value[part]
    return plain(value)


def reference_values(arm: str) -> Dict[str, Dict[str, Any]]:
    """The registered value of every setting of an arm that has one, by section. Library defaults are left out: ``library_default`` reads
    them when someone asks."""
    from . import manifest as M
    with M._sealed():
        roots = registered_sources()
    return {s: {x.name: _lookup(x.source, roots) for x in CATALOGUE[arm][s] if x.source and not library(x)} for s in SECTIONS}


def historical_values(arm: str) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """What the records state about the PR 39 cascade of an arm, in the same places, and the digest of each record. A setting they do not
    state is left out. Nothing of today's code stands in for it."""
    import contextlib
    import hashlib
    import io
    from . import manifest as M
    from corrected_cascade import registration as R
    from feature_research import research_records as records, stage4_nested as N, temporal_validity as T
    from stage2_crossfit import runner
    with M._sealed():
        src, up = R.load()["sources"], M.sources().pr45["upstream"]
        one = T.accepted_settings()
        M.require(one["sha256"] == src["stage1_settings"]["sha256"], "the PR 39 Stage 1 record is not the registered one")
        fits = json.loads((M.BANK / one["source"]).read_text(encoding="utf-8"))["fits"]
        accepted = "research_logs/pr39/c4_20261115_204125/run_record.json"
        data = (M.BANK / accepted).read_bytes()
        M.require(hashlib.sha256(data).hexdigest() == up["source_records"][accepted], "the PR 39 acceptance record is not the pinned one")
        seen = json.loads(data.decode("utf-8"))["evidence"]
        three = records.read_run_record(src["stage3_r5"]["run"], "stage3_r5", root=M.BANK / "research_logs" / "pr44")
        M.require(three["content_sha256"] == src["stage3_r5"]["content_sha256"], "the PR 44 record of the PR 39 Stage 3 settings is not the "
                                                                                 "registered one")
        four = records.read_run_record("c2_20261125_142638", "nested_references", root=N.LOGS)
        with contextlib.redirect_stdout(io.StringIO()):
            router = runner.primary_settings()
    rf = router.rf_config_factory().to_dict()
    rf["pass2"] = dict.fromkeys(rf["rf_params"], SAME)
    rf["constraints"]["max_subscriber_leakage_absolute"] = None
    common = lambda fit, stage: dict({k: fit["config"][k] for k in ("threshold_beta", "threshold_grid", "cv_folds", "random_state")},
                                     calibration_method=seen["stage1"][stage]["calibration_method"])
    stage3 = {k: dict(params=v["params"], config=v["config"]) for k, v in three["binding"]["settings"].items()}
    roots = dict(
        lr=dict(common(fits["glass_lr"], "stage1.lr"), params=one["lr_params"]), lr_estimator=one["lr_kwargs"],
        mlp=dict(common(fits["blackbox_mlp"], "stage1.mlp"), params=one["mlp_params"], fixed=one["mlp_fixed"]),
        router=router.glass_config.to_dict(), ranker=dict(router.ranker["rf_params"]), rf=rf, stage3=stage3, formula=dict(N.FORMULA),
        meta=dict(proposals=four["procedures"]["blackbox"]["meta_xgb_accepted_params"]["candidates"]),
        features=dict(stage1=seen["stage1"]["stage1.lr"]["feature_contract"]["features"], stage3=seen["stage3"]["stage3.ebm"]["features"]),
        choice=dict(EBM=f"{len(up['ebm_pairs'])} fixed pairs", XGB="balanced"))
    out: Dict[str, Dict[str, Any]] = {s: {} for s in SECTIONS}
    for x in settings(arm):
        try:
            if x.source and not x.source.startswith(("code:", "default:")):
                out[x.section][x.name] = _lookup(x.source, roots)
        except (KeyError, TypeError):
            continue
    return out, dict(pr39_stage1=one["sha256"], pr39_acceptance=up["source_records"][accepted], pr44_stage3_r5=three["content_sha256"],
                     pr43_nested_references=four["content_sha256"], stage2_contract=registrations()["stage2_contract"])


#: Where each group of values is written down, in words. ``registered_sources`` reads the values themselves.
ORIGINS = MappingProxyType(dict(
    lr="PR 47 Step 2B registration", lr_estimator="PR 47 Step 2B registration", mlp="PR 47 Step 2B registration",
    stage3="PR 47 Step 2B registration", features="PR 47 feature contracts", ranker="PR 37 router profile", router="PR 37 profile and contract",
    rf="PR 37 profile and contract", choice="PR 47 Step 2B rule", formula="PR 45 formula, in PR 47 Step 4A", meta="PR 47 Step 4A registration",
    population="PR 47 Step 4A registration", policy="PR 47 Step 4B lock", recovery="PR 47 Step 3B registration"))


def origin(x: Setting) -> str:
    """Where the reference value of a setting comes from."""
    if x.name == "min_pass1_rules":
        return "PR 47 GLASS amendment"
    how, _, rest = x.source.partition(":")
    if how in ("code", "default"):
        return f"{'constant' if how == 'code' else 'default of'} {rest.partition(':')[2]}"
    return ORIGINS[x.source.partition(".")[0]] if x.source else ""


def library(x: Setting) -> bool:
    return x.source.startswith(("default:sklearn", "default:interpret", "default:xgboost"))


def library_default(x: Setting) -> Any:
    value = _lookup(x.source, {})
    return "library default" if value is None else value
