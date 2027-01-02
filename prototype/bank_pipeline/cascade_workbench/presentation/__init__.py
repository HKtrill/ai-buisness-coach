"""Figures and tables about the corrected cascades, in one style for both arms, for notebooks, programs and tests.

    from cascade_workbench import presentation as show

    show.architecture("opaque")          # how the cascade is put together
    show.routes("opaque")                # the accepted reference, from PR 47's record. A fresh clone is enough
    show.stage(x, 3)                     # one stage of an experiment
    show.ranking(x)                      # curves, where the labels may be used
    show.customer(x, 4633)               # one customer from the raw row to the final action

Some look into a run of the stages (``replay.Replay``), which has the models, the rows and the features at hand:

    show.population(run), show.history(run, 0), show.representations(run, 0)       # what goes in
    show.network(run, 0), show.meta_features(run), show.contributions(run, 3, 4633)       # what happens inside OPAQUE
    show.regression(run, 0), show.rulebook(run, 0), show.shapes(run, 0), show.formula(run, 0)       # and inside GLASS

Each function returns an ``Exhibit``: numbers at full precision, what they are, and a figure drawn from them. Looking is all they do. None fits a
model, reads a held-out row, scores an experiment with outer labels or writes into the folder of an experiment.

=================  =====================================================================================================
``exhibit``        What is returned, and how the outputs of two runs are compared
``evidence``       What there is to show, how it came about, and where labels may be used
``measures``       The frames behind the figures, from the registered definitions
``panels``         The figures
``style``          Colours, type and axes
``diagrams``       How a cascade is put together
``exhibits``       Results: ranking, calibration, routes, decisions, changes, risk and coverage
``stages``         Making: a stage, its router, a configuration, fits and time
``customers``      One row through the cascade
``running``        A run: what it stands on, its steps and how they compare, its final actions, what it took
``inputs``         A run: the population, the history of a contact day, the forms in which the stages read a row
``inside``         A run: the network, who is on which route, the inputs of Stage 4, the counts behind the decisions
``rules``          A run of GLASS: the rules of Stage 2, what the solver has proved about them, and what PR 47 had to recover
``terms``          A run of GLASS: the regression of Stage 1 and the curves of Stage 3
``formula``        A run of GLASS: the formula of Stage 4, its votes, and whom the native call overrules
``explained``      A run: what each input adds to what a stage says
``walkthrough``    A run: one customer in words, further examples, and a new customer
=================  =====================================================================================================

The reproduction gate loads none of these modules, so a change to them makes no gate result stale and no stored experiment unusable."""
from .customers import customer
from .diagrams import architecture
from .evidence import CHANNELS, MODES, Evidence, read
from .exhibit import Exhibit, PresentationError, collect, differences
from .exhibits import calibration, changes, decisions, ranking, risk_coverage, routes, scores
from .explained import contributions, mean_contributions
from .formula import ballots, boundary, formula, overruled
from .inputs import distributions, history, population, representations
from .inside import choices, meta_features, network, route_profiles, states, tally
from .rules import fired, recovery, rule_sets, rulebook, rules_outer, searches
from .running import refit, spent, status
from .stages import cost, router, settings, stage
from .terms import importance, regression, shapes
from .walkthrough import customer_inputs, examples, in_words, inference, new_row, outcome

__all__ = [
    "CHANNELS", "Evidence", "Exhibit", "MODES", "PresentationError", "architecture", "ballots", "boundary", "calibration", "changes", "choices",
    "collect", "contributions", "cost", "customer", "customer_inputs", "decisions", "differences", "distributions", "examples", "fired", "formula",
    "history", "importance", "in_words", "inference", "mean_contributions", "meta_features", "network", "new_row", "outcome", "overruled", "population",
    "ranking", "read", "recovery", "refit", "regression", "representations", "risk_coverage", "route_profiles", "router", "routes", "rule_sets",
    "rulebook", "rules_outer", "scores", "searches", "settings", "shapes", "spent", "stage", "states", "status", "tally"
]
