"""Synthetic rows small enough to train both cascades on, from raw rows to final actions.

``population``: 2,160 dated rows whose classes follow the router's binned features, so that real rules and real forests can meet a Stage 2
contract. ``settings``: PR 47's registered settings with the frozen parts that need the full population bounded (``BOUNDED``). Everything a
developer can change is changed the ordinary way, as an override (``SMALL``), so these experiments go through the same code as real ones.

=================  =====================================================================================================
genuine            Feature construction, Stage 1, the random forest router, the GLASS rule search with its CBC solver, Stage 3 with its
                   locks and calibration, Stage 4, the reliability estimate, the policy locks and PR 47's evidence checks
scripted           Only with ``SCRIPTED``: the GLASS rule search returns one given rule per pass (PR 38's fixture class, as PR 47's own
                   graph fixture uses it). Its cross-fit, evidence, routing and everything after it stay genuine
=================  =====================================================================================================

``GENUINE`` and ``SCRIPTED`` are both of the kind ``fixture``, whose folders never hold real experiments."""
from __future__ import annotations

import dataclasses
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Sequence
from unittest import mock

import numpy as np
import pandas as pd

from corrected_cascade import execution as EX

from .. import environment as V
from .. import procedures as P
from .. import steps as T
from ..configuration import WorkbenchConfig
from ..experiments import Experiments

HERE = "cascade_workbench.tests.bench"
GENUINE = T.Basis("fixture", f"{HERE}:population", f"{HERE}:settings", False)
SCRIPTED = T.Basis("fixture", f"{HERE}:population", f"{HERE}:scripted", False)
NARROW = T.Basis("fixture", f"{HERE}:population", f"{HERE}:narrow", False)
#: ``JSON {"blocks": [..]}`` turns round every label of these outer blocks. ``{"even": true}`` gives half of all rows a positive label, whatever their
#: features say. ``{"row": r}`` moves one raw predictor of that row.
CHANGE_ENV = "CASCADE_WORKBENCH_BENCH_CHANGE"
ROWS_PER_DAY = 60
EVIDENCE_ENV = "CASCADE_WORKBENCH_TEST_EVIDENCE"


def evidence(table: str, **row) -> None:
    """One line for ``<table>.jsonl`` in the folder that ``$CASCADE_WORKBENCH_TEST_EVIDENCE`` names. The Windows runner collects these: the matrix
    of the parameters, the fits after each change, the solver runs. A test writes its line after its checks, and none depends on it."""
    if os.environ.get(EVIDENCE_ENV):
        with open(Path(os.environ[EVIDENCE_ENV]) / f"{table}.jsonl", "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")


# =========================================================================== rows
def _frame(per_day: int, seed: int) -> pd.DataFrame:
    from shared.stage2 import feature_engineering as FE
    from tests.support.asof_timeline import CALENDAR
    from tests.support.synthetic_bank import BANK_SCHEMA, TARGET, make_bank_frame
    rows, day = [], 0
    for p, (_, month, days) in enumerate(CALENDAR):
        for d in range(days):
            rows += [{"month": month, "day_of_week": d % 5, "euribor3m": round(4.2 + .7 * np.sin(1.7 * day) - .04 * day, 3), "emp.var.rate": round(
                1.4 - .6 * p, 1), "nr.employed": 5228.1 - 25. * p, "cons.price.idx": round(93. + .13 * p, 3), "cons.conf.idx": -36. - 1.5 * p}] * per_day
            day += 1
    dated = pd.DataFrame(rows)
    f, rng = make_bank_frame(n=len(dated), seed=seed).reset_index(drop=True), np.random.default_rng(seed)
    for c in dated:
        f[c] = dated[c].astype(BANK_SCHEMA[c])
    f["previous"] = (rng.random(len(f)) < .45).astype("int64")
    f["default"] = np.where(rng.random(len(f)) < .5, 0, -1).astype("int8")
    f["campaign"] = rng.choice([1, 2, 3, 4, 6, 8], len(f)).astype("int64")
    w = FE._BF_WEIGHTS
    score = (w["cellular"] * (f["contact"] == 0) + w["good_month"] * f["month"].isin(FE._HIGH_CONVERSION_MONTHS) + w["prior_contact"] * (
        f["previous"] >= 1) + w["default_clean"] * (f["default"] == 0) + w["age_senior"] * (f["age"] >= FE._AGE_SENIOR_THRESH)) / FE._BF_TOTAL_WEIGHT
    share = np.select([score <= .3, score <= .4, score <= .5], [.01, .07, .19], .43) * np.select(
        [f["campaign"] == n for n in (1, 2, 3, 4, 6)], [1.7, 1.4, 1.1, .8, .5], .25) * np.where(f["euribor3m"] < 3.6, 1.4, .6)
    f[TARGET] = (rng.random(len(f)) < share).astype("int8")
    f.index = pd.Index(3 * np.arange(len(f)) + 1, dtype="int64")
    return f.sample(frac=1., random_state=seed)


def population() -> EX.Population:
    from shared.features.asof import contact_day_index
    from tests.support.asof_timeline import split
    X, y = split(_frame(ROWS_PER_DAY, 5))
    pop, change = EX.make_population(X, y, contact_day_index(X.drop(columns=["contact_day"]))), json.loads(os.environ.get(CHANGE_ENV) or "{}")
    if change.get("blocks") or change.get("even"):                   # the rows, days and blocks stay as they are
        was = pop.y.to_numpy()
        new = np.random.default_rng(5).permutation(len(was)) % 2 if change.get("even") else np.where(np.isin(pop.fold, change["blocks"]), 1 - was, was)
        y = pd.Series(new, index=pop.y.index).astype(int)
        return EX.Population(pop.X, y, pop.fold, pop.timeline, EX.population_identity(pop.X, y, pop.fold))
    if "row" in change:
        X = pop.X.copy()
        X.loc[change["row"], "age"] += 1
        return EX.Population(X, pop.y, pop.fold, pop.timeline, EX.population_identity(X, pop.y, pop.fold))
    return pop


# =========================================================================== settings
def settings() -> EX.Settings:
    """The registered settings with their frozen, size-bound parts made small. A sealed module is not changed: these are its arguments."""
    base, provider = P.registered(), f"{HERE}:settings"
    describe = {k: dict(v, fixture=BOUNDED, provider=provider) if isinstance(v, dict) else provider for k, v in base.describe.items()}
    forest = base.stage2.rf_config_factory

    def bounded():
        out = forest()
        out.remainder_min_size = BOUNDED["remainder_min_size"]
        return out
    stage2 = dataclasses.replace(base.stage2, rf_config_factory=bounded, glass_config=dataclasses.replace(
        base.stage2.glass_config, remainder_min_size=BOUNDED["remainder_min_size"]))
    return dataclasses.replace(base, provider=provider, describe=describe, stage2=stage2, lr=dict(base.lr, cv_folds=BOUNDED["cv_folds"]), mlp=dict(
        base.mlp, cv_folds=BOUNDED["cv_folds"]))


def scripted() -> EX.Settings:
    """``settings`` with PR 38's scripted rule search in this process (module docstring)."""
    import glass_pipeline.glass_router.pipeline.crossfit as crossfit
    import stage2_crossfit.runner as runner
    from tests.support import stage2_crossfit_world as W
    if "ScriptedGlass" not in globals():                             # one class per process, so that its fits can be stored and read
        found = W.wired_glass_class()
        found.__module__, found.__name__, found.__qualname__ = HERE, "ScriptedGlass", "ScriptedGlass"
        globals()["ScriptedGlass"] = found
    W.PASS1_SEGMENT, W.PASS2_SEGMENT = [(SEGMENTS[0], 1)], [(SEGMENTS[1], 1)]
    crossfit.GlassRouterPipeline = runner.GlassRouterPipeline = globals()["ScriptedGlass"]
    out, provider = settings(), f"{HERE}:scripted"
    return dataclasses.replace(out, provider=provider, describe={
        k: dict(v, rule_search=list(SEGMENTS), provider=provider) if isinstance(v, dict) else provider for k, v in out.describe.items()})


def narrow(columns: Optional[Sequence[str]] = None) -> EX.Settings:
    """``settings``, with the genuine rule search and CBC on a few of the 29 bins (``COLUMNS`` are 9). A router fit then takes seconds and not half a
    minute, so every setting of the router can have a fit of its own."""
    import glass_pipeline.glass_router.pipeline.crossfit as crossfit
    out, provider, columns = settings(), f"{HERE}:narrow", tuple(columns or COLUMNS)
    crossfit.GlassRouterPipeline = narrow_class(columns)
    return dataclasses.replace(out, provider=provider, describe={
        k: dict(v, bins=list(columns), provider=provider) if isinstance(v, dict) else provider for k, v in out.describe.items()})


def narrow_class(columns: Sequence[str]) -> type:
    """The router pipeline of PR 47 that reads these bins alone. One class per process for each choice, so that its fits can be stored and read."""
    from glass_pipeline.glass_router.pipeline import GlassRouterPipeline
    name = "NarrowGlass" if tuple(columns) == COLUMNS else "NarrowGlass_" + "_".join(sorted(columns))
    if name not in globals():
        class NarrowGlass(GlassRouterPipeline):
            def fit(self, X_train, y_train, X_val=None, y_val=None, *, inner_features=None):
                keep, given = list(columns), inner_features

                class Kept:
                    provenance = given.provenance

                    def __call__(self, X, y, plan):
                        return {k: frame[keep] for k, frame in given(X_train, y, plan).items()}
                self.rf_model = self.feature_ranker_factory(X_train[keep], y_train)
                self.rule_generator = self._new_generator()
                return super().fit(X_train[keep], y_train, inner_features=Kept())
        NarrowGlass.__module__, NarrowGlass.__name__, NarrowGlass.__qualname__ = HERE, name, name
        globals()[name] = NarrowGlass
    return globals()[name]


COLUMNS = ("behav_cold", "behav_baseline", "behav_warm", "behav_hot", "campaign_fresh", "campaign_moderate", "campaign_heavy", "nsd_warm", "dow_mid")
#: Frozen settings that fit 26,000 rows and not 1,150.
BOUNDED = dict(cv_folds=3, remainder_min_size=60)
#: What the scripted search finds: rows with very few subscribers for Pass 1, and rows with many for Pass 2.
SEGMENTS = ("behav_cold", "behav_hot")
#: Editable values that suit so few rows. The Stage 2 floors stay the registered ones unless a test changes them.
SMALL = dict(
    glass=dict(stage2=dict(max_complexity=2, ranker_n_estimators=20, min_support_pass1=60, max_subscriber_leakage_rate=.15,
                           min_precision_not_subscribe=.95, max_recall_subscribe=1., min_support_pass2=20, min_pass2_rules=1,
                           min_novelty_ratio_pass1=.05, min_novelty_ratio_pass2=.05),
               stage3=dict(max_rounds=60, max_bins=32, max_interaction_bins=8)),
    opaque=dict(stage1=dict(width=8, max_epochs=6, patience=3, batch_size=64),
                stage2=dict(n_estimators=20, pass2_n_estimators=20, min_samples_leaf=5, pass2_min_samples_leaf=5),
                stage3=dict(n_estimators=30, learning_rate=.1, max_depth=3, min_child_weight=2.),
                stage4=dict(proposals=[
                    dict(learning_rate=.1, max_depth=2, min_child_weight=1., n_estimators=30, reg_alpha=.1, reg_lambda=1., subsample=.8),
                    dict(learning_rate=.05, max_depth=3, min_child_weight=5., n_estimators=40, reg_alpha=.2, reg_lambda=2., subsample=.9)])))


# =========================================================================== experiments on them
def small(arm: str, **changes) -> WorkbenchConfig:
    """The reference with the values that suit so few rows, then with ``changes`` by stage."""
    base = WorkbenchConfig.reference(arm).change(SMALL[arm], name="small")
    return base.change(changes, name="small, changed") if changes else base


def inline(path, hear) -> int:
    """The worker's code in this process, which is quicker. The one thing it cannot have here is a hash seed set before Python started."""
    with EX.worker_environment(), mock.patch.object(V, "setting_problems", lambda now: []):
        try:
            return T.work(path, hear)
        except Exception as exc:                                     # what ``steps.main`` says in a real worker
            hear(dict(event="stopped", step="", cause="lineage", error=f"{type(exc).__name__}: {exc}"))
            return 4


def lab(folder, basis: T.Basis = GENUINE, worker: bool = False) -> Experiments:
    out = Experiments(folder, basis=basis)
    if not worker:
        out.start = inline
    return out


@contextmanager
def changed(**what):
    """These rows with a change (``CHANGE_ENV``), here and in every worker started meanwhile."""
    with mock.patch.dict(os.environ, {CHANGE_ENV: json.dumps(what)}):
        yield
