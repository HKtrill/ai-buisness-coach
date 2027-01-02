"""The exact terms of GLASS. Stages 1, 3 and 4 of this cascade are sums, so what an input adds is a number of the model itself. No method of attribution is
needed, and none is used.

    found = run.explain(1, fold, rows)       # the regression: coefficient x scaled feature, in log-odds
    found = run.explain(3, fold, rows)       # the EBM: one term for each feature, and one for each pair if it has any, in log-odds
    found = run.explain(4, fold, rows)       # the formula: one term for each vote, in units of the margin
    found.values, found.base, found.total    # the terms, the intercept, and what they add up to

**Where they come from.** PR 48 registered how the first two are rebuilt from a raw row (``selective_cascade.model_evidence.contributions``, ``lr_trace`` and
``ebm_trace``), and these functions are called here. The terms of the formula come from the sealed formula itself, with the call.

**What is checked** for every row before a term is returned, by the rules that PR 48 registered for its traces (``request_trace``) and PR 47 for the formula:

=============================  ====================================================================================================================
the sum of the terms           within 1e-9 of the model's own score, in log-odds (``stage3.TRACE_TOLERANCE``)
what the model makes of it     the probability of Stage 1, the raw score of Stage 3 and the margin of Stage 4, rebuilt from the sum: within 1e-9 of what the
                               stage gave (``streams.TOLERANCE``)
the call                       the same call at the cut, unless the score lies within 1e-9 of it. For the formula always the same: positive only above 0
the probability of Stage 3     reported and never decisive. Its map has steps, and a difference in the last bit can end on another step
=============================  ====================================================================================================================

The 1e-9 is there because a sum that is added in another order rounds in another way. It is no licence for other scores. One row beyond it, and nothing is
returned (``TermsError``).

**What a term adds to.** The terms of Stage 1 add up to its linear predictor and those of Stage 3 to the log-odds of its raw score. Neither adds up to a
probability. The map of Stage 1 is a straight line in log-odds (``Exact.about``: the log-odds of its probability are -(a x linear predictor + b)), so there the
terms keep their proportions. The map of Stage 3 is an isotonic one with steps, and no term can be carried through it. A term says how the model came to its
score. It is no cause, and no proof that an input is useful."""
from __future__ import annotations

from typing import Any, Dict, Mapping, NamedTuple, Tuple

import numpy as np
import pandas as pd

from . import failures
from .replay_steps import VOTERS

BASE = "Base value"
#: What each check compares, in words. Those of PR 48's traces have the names that it and the reproduction gate use (``reproduce.RESIDUALS``).
CHECKS = {
    "lr_additive": "The terms and the intercept against the model's own linear predictor", "lr_probability": "The probability made of them against that of "
    "this run", "lr_flag": "Its call at the cut against that of this run", "lr_terms": "The terms against those that Stage 1 of this run gave",
    "ebm_additive": "The terms and the intercept against the model's own log-odds", "ebm_raw": "The raw score made of them against that of this run",
    "ebm_flag": "Its call at the cut against that of this run", "ebm_terms": "The terms against those that Stage 3 of this run gave",
    "formula_terms": "Weight x confidence against the terms of the sealed formula", "R.score": "Their sum against the margin of this run",
    "R.decision": "The call that follows, positive only above 0, against that of this run"}


class TermsError(RuntimeError):
    """The terms do not add up to what the stage gave, so they would explain another score."""


class Exact(NamedTuple):
    """The terms of some rows. ``values`` has one line for each row and one column for each term."""
    stage: int
    rows: np.ndarray
    terms: Tuple[str, ...]
    values: np.ndarray
    inputs: pd.DataFrame                                             # what the terms read, by feature. For the formula: the estimates of the voters
    base: float                                                      # the intercept. The formula has none
    total: np.ndarray                                                # base and terms together: linear predictor, log-odds or margin
    score: np.ndarray                                                # what the stage makes of it: probability, raw score or margin
    cut: float
    checks: Dict[str, Dict[str, Any]]
    about: Dict[str, float]

    def frame(self) -> pd.DataFrame:
        """One line for each row: every term, the base value, and the total they add up to."""
        return pd.DataFrame(self.values, columns=list(self.terms), index=pd.Index(self.rows, name="row")).assign(**{BASE: self.base, "total": self.total})

    def diagnosis(self) -> pd.DataFrame:
        """How each check came out: rows, the largest difference where one was measured, and the limit. No value of a row is in it."""
        return pd.DataFrame([dict(check=n, what=CHECKS[n], rows=c["rows"], largest=np.nan if c.get("max") is None else float(c["max"]), allowed=float(
            c["tolerance"]), differ=int(c["mismatched"])) for n, c in self.checks.items()])


def _passed(stage: int, checks: Mapping[str, Mapping[str, Any]]) -> None:
    lost = {n: c for n, c in checks.items() if not c["passed"]}
    if lost:
        name, c = next(iter(lost.items()))
        size = f", by up to {c['max']:.3g} where {c['tolerance']:g} is allowed" if c.get("max") is not None else ""
        error = TermsError(f"Stage {stage}: in {c['mismatched']:,} of {c['rows']:,} rows the terms do not lead to what the stage gave ({CHECKS[name]}{size}). "
                           "Nothing is explained")
        raise failures.attach(error, fields=[dict(field=n, values=c["rows"], differing=c["mismatched"], largest=c.get("max"), limit=c["tolerance"])
                                             for n, c in lost.items()])


def _flags(expected, score, cut: float, rows) -> Dict[str, Any]:
    from corrected_cascade.streams import TOLERANCE
    from selective_cascade.model_evidence import contributions as T
    return dict(T.flags(expected, score, cut, rows, TOLERANCE), tolerance=TOLERANCE)


def _same(mine: np.ndarray, theirs: pd.DataFrame, rows) -> Dict[str, Any]:
    """The terms of the trace against those that the step of this run gave: the largest difference of each row."""
    from corrected_cascade import stage3
    from selective_cascade.model_evidence import contributions as T
    return T.discrepancy(np.zeros(len(rows)), np.abs(mine - theirs.to_numpy(float)).max(axis=1), rows, stage3.TRACE_TOLERANCE)


def regression(stage: Any, raw: pd.DataFrame, given: pd.DataFrame, terms: pd.DataFrame) -> Exact:
    """The terms of the regression of Stage 1. ``raw``: raw rows of the training population. ``given``: what the stage gave for them (``Replay.output``), and
    ``terms`` with it (``Replay.terms``)."""
    from corrected_cascade import stage3, streams
    from selective_cascade.model_evidence import contributions as T
    lr, rows = T.lr_trace(stage, raw), raw.index.to_numpy(np.int64)
    checks = dict(lr_additive=T.discrepancy(lr["native"], lr["score"], rows, stage3.TRACE_TOLERANCE),
                  lr_probability=T.discrepancy(given["stage1_proba"], lr["probability"], rows, streams.TOLERANCE),
                  lr_flag=_flags(given["stage1_flag"], lr["probability"], lr["cut"], rows), lr_terms=_same(lr["terms"], terms, rows))
    _passed(1, checks)
    return Exact(1, rows, tuple(lr["names"]), lr["terms"], pd.DataFrame(lr["features"], columns=lr["names"], index=raw.index), lr["intercept"], lr["score"],
                 lr["probability"], lr["cut"], checks, dict(lr["calibration"]))


def boosting(producer: Any, raw: pd.DataFrame, given: pd.DataFrame, terms: pd.DataFrame) -> Exact:
    """The terms of the EBM of Stage 3, main effects first and then the pairs of its design. ``terms``: those that the stage gave (``Replay.terms``)."""
    from corrected_cascade import stage3, streams
    from selective_cascade.model_evidence import contributions as T
    ebm, rows = T.ebm_trace(producer, raw), raw.index.to_numpy(np.int64)
    checks = dict(ebm_additive=T.discrepancy(ebm["native"], ebm["score"], rows, stage3.TRACE_TOLERANCE),
                  ebm_raw=T.discrepancy(given["stage3_raw"], ebm["raw"], rows, streams.TOLERANCE),
                  ebm_flag=_flags(given["stage3_flag"], ebm["raw"], ebm["cut"], rows),
                  ebm_terms=_same(ebm["terms"], terms, rows))
    _passed(3, checks)
    calibrated = np.abs(given["stage3_calibrated"].to_numpy(float) - ebm["calibrated"])
    return Exact(3, rows, tuple(ebm["terms_names"]), ebm["terms"], pd.DataFrame(ebm["features"], columns=ebm["names"], index=raw.index), ebm["intercept"],
                 ebm["score"], ebm["raw"], ebm["cut"], checks, dict(calibrated_gap=float(calibrated.max(initial=0.))))


def formula(rows: pd.Index, terms: pd.DataFrame, ballots: pd.DataFrame, given: pd.DataFrame) -> Exact:
    """The terms of the formula of Stage 4, one for each vote. ``ballots``: the votes behind them (``Replay.ballots``)."""
    from corrected_cascade.streams import TOLERANCE
    from corrected_stage4 import step4a as S
    from selective_cascade.model_evidence import contributions as T
    rows, call = rows.to_numpy(np.int64), given["R.decision"].to_numpy(int)
    margin, _, _, _ = S.formula_margin(dict(terms=terms.to_numpy(float), decision=call))
    of = lambda what: np.column_stack([ballots[v, what].to_numpy(float) for v in VOTERS])
    off = np.abs(of("weight") * of("confidence") * np.where(of("vote") == 1, 1., -1.) - terms.to_numpy(float))
    differs = (margin > 0) != (call == 1)
    checks = {"formula_terms": T.discrepancy(np.zeros(len(rows)), off.max(axis=1), rows, TOLERANCE),
              "R.score": T.discrepancy(given["R.score"], margin, rows, TOLERANCE),
              "R.decision": dict(rows=len(rows), tolerance=0., mismatched=int(differs.sum()), passed=not differs.any())}
    _passed(4, checks)
    return Exact(4, rows, VOTERS, terms.to_numpy(float), pd.DataFrame(of("estimate"), columns=list(VOTERS), index=pd.Index(rows)), 0., margin, margin, 0.,
                 checks, {})


def sizes(found: Exact) -> pd.DataFrame:
    """How large each term is on average over these rows, whatever its sign, and in how many of them it raises the total. The largest first."""
    size, up = np.abs(found.values).mean(axis=0), (found.values > 0).mean(axis=0)
    whole = float(size.sum())
    return pd.DataFrame(dict(term=list(found.terms), mean_size=size, share=size / whole if whole else np.nan, raises=up)).sort_values(
        ["mean_size", "term"], ascending=[False, True], kind="stable").reset_index(drop=True)
