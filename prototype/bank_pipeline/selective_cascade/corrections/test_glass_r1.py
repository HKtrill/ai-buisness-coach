"""PR 48 Commit 4, Step 4A: R-1 (``selective_cascade.corrections.glass_r1``, amendment 1.2.0). Synthetic frames and
tracked files only: no fit of the bank data, no outer row."""
import contextlib
import dataclasses
import io
import json

import numpy as np
import pandas as pd
import pytest

from glass_pipeline.glass_router.rule_generator.beam_search import BeamSearch
from glass_pipeline.glass_router.rule_generator.feature_validator import FeatureValidator
from glass_pipeline.glass_router.rule_generator.rule_constraints import RuleConstraints
from glass_pipeline.glass_router.rule_generator.rule_logger import RuleLogger
from selective_cascade import a0 as R
from selective_cascade import contract as K
from selective_cascade import glass_a0 as A
from selective_cascade.corrections import glass_g2 as G2
from selective_cascade.corrections import glass_r1 as R1
from selective_cascade.corrections import pass2_frontier as F
from selective_cascade.corrections import refinement as RF

PREFIXES = ('nsd', 'jed', 'cci', 'eci', 'dow', 'behav', 'campaign', 'cpi')
#: a small predicate set for the generator tests (distinct base families: nsd, dow, behav, cci, jed, eci, campaign)
COLS = ["nsd_hot", "nsd_cold", "dow_cold", "dow_hot", "behav_cold", "behav_warm", "cci_low", "cci_hot1", "jed_hot",
        "eci_cold", "campaign_fresh", "lr_vote"]


@pytest.fixture(scope="module")
def cfg():
    from corrected_cascade import stage2
    with contextlib.redirect_stdout(io.StringIO()):
        base = stage2.settings().glass_config
    return A.arbiter_config(base, dict(precision="0.33", npv="0.957", effective_recall="0.63"))


def _pipe(cls, cfg, n):
    with contextlib.redirect_stdout(io.StringIO()):
        return cls(cfg, rf_model=G2._EqualOrder(n), rule_logger=RuleLogger(enabled=False),
                   segment_builder=A.A0SegmentBuilder())


def _hidden(n=4000, seed=11):
    """A population whose planted depth-3 segment (nsd_hot, dow_cold, behav_cold: about 40 rows at 55%) has every
    depth-2 parent below the 0.20 precision floor: G-2's gate removes the parents, PR 47's beam ranks them out."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame((rng.random((n, len(COLS))) < rng.uniform(.1, .5, len(COLS))).astype(np.int8), columns=COLS,
                     index=pd.RangeIndex(50_000, 50_000 + n))
    for c in ("nsd_hot", "dow_cold", "behav_cold"):
        X[c] = (rng.random(n) < .22).astype(np.int8)
    seg = (X["nsd_hot"] == 1) & (X["dow_cold"] == 1) & (X["behav_cold"] == 1)
    y = np.where(seg, rng.random(n) < .55, rng.random(n) < .05).astype(int)
    return X, y, seg.to_numpy()


def _candidates(cls, cfg, X, y, scale):
    gen = _pipe(cls, cfg, X.shape[1])._new_generator(recall_scale=scale)
    with contextlib.redirect_stdout(io.StringIO()):
        return [r for r in gen.generate_candidates(X, pd.Series(y, index=X.index)) if r.predicted_class == 1]


# --------------------------------------------------------------------------- the search-breadth change
def test_r1_depth2_checks_add_only_the_support_floor(cfg):
    gen = R1.calibrate(_pipe(A.ArbiterPipeline, cfg, 37)._new_generator(recall_scale=.9))
    c, ref = gen.constraints, _pipe(A.ArbiterPipeline, cfg, 37)._new_generator(recall_scale=.9).constraints
    assert type(c) is R1.R1Constraints and vars(c) == vars(ref)
    v = FeatureValidator(rule_prefixes=PREFIXES)
    seg = frozenset({("nsd_hot", 0), ("lr_vote", 0)})
    broad = dict(support=7000, coverage=.9, precision=.06, recall=.85, leakage_rate=0., subscribers_caught=0)
    assert c.check_depth2_constraints(seg, 2, 1, broad, v) == (True, None)        # no precision or recall gate
    assert c.check_depth2_constraints(seg, 2, 1, dict(broad, support=24), v) == (False, "insufficient_support")
    assert c.check_depth2_constraints(seg, 2, 1, dict(broad, support=25), v) == (True, None)
    no_rule_feature = frozenset({("lr_vote", 1), ("disagree", 1)})
    assert c.check_depth2_constraints(no_rule_feature, 2, 1, broad, v) == \
        ref.check_depth2_constraints(no_rule_feature, 2, 1, broad, v)
    pass1 = dict(broad, precision=.97, leakage_rate=.95, subscribers_caught=10, support=10)
    assert c.check_depth2_constraints(seg, 2, 0, pass1, v) == ref.check_depth2_constraints(seg, 2, 0, pass1, v)
    ok = dict(broad, support=60, coverage=.008, precision=.4, recall=.05)
    for m in (ok, broad, dict(ok, support=24)):
        assert c.check_depth3_constraints(seg, 3, 1, m, v) == ref.check_depth3_constraints(seg, 3, 1, m, v)


def test_r1_beam_keeps_every_depth2_subscribe_rule_and_prunes_the_rest(cfg):
    gen = R1.calibrate(_pipe(A.ArbiterPipeline, cfg, 37)._new_generator(recall_scale=.9))
    b = gen.beam_search
    assert type(b) is R1.R1BeamSearch and b.beam_width == 100

    class Rule:
        def __init__(self, k, depth, cls):
            self.segment, self.predicted_class, self._beam_score = tuple(range(depth)), cls, float(k)
    d2 = [Rule(k, 2, 1) for k in range(250)]
    kept = b.prune_beam(list(d2))
    assert len(kept) == 250 and [r._beam_score for r in kept] == sorted((r._beam_score for r in d2), reverse=True)
    for rules in ([Rule(k, 3, 1) for k in range(250)], [Rule(k, 2, 0) for k in range(250)]):
        assert len(b.prune_beam(list(rules))) == len(BeamSearch.prune_beam(b, list(rules))) <= 100


def test_only_the_pass2_generator_is_changed_and_twice_is_refused(cfg):
    r1, a0 = _pipe(R1.R1ArbiterPipeline, cfg, 37), _pipe(A.ArbiterPipeline, cfg, 37)
    assert type(r1.rule_generator.constraints) is RuleConstraints and type(r1.rule_generator.beam_search) is BeamSearch
    inner = r1._new_generator(rf_model=G2._EqualOrder(37))
    assert type(inner.constraints) is RuleConstraints and type(inner.beam_search) is BeamSearch
    p2, ref = r1._new_generator(recall_scale=.8), a0._new_generator(recall_scale=.8)
    assert type(p2.constraints) is R1.R1Constraints and type(p2.beam_search) is R1.R1BeamSearch
    assert vars(p2.constraints) == vars(ref.constraints) and vars(p2.beam_search) == vars(ref.beam_search)
    with pytest.raises(K.ContractError, match="not PR 47's"):
        R1.calibrate(p2)


def test_r1_reaches_a_depth3_segment_whose_parents_g2_and_pr47_lose(cfg):
    """The planted rule is admissible; its depth-2 parents are all below 0.20 precision. PR 47's and G-2's generators
    never offer it; R-1's does, and its generation recorder sees an unpruned depth-2 beam."""
    X, y, seg = _hidden()
    want = {("nsd_hot", 1), ("dow_cold", 1), ("behav_cold", 1)}
    for pair in (("nsd_hot", "dow_cold"), ("nsd_hot", "behav_cold"), ("dow_cold", "behav_cold")):
        m = (X[pair[0]] == 1) & (X[pair[1]] == 1)
        assert y[m.to_numpy()].mean() < .2                                     # every parent is below the floor
    assert seg.sum() >= 25 and y[seg].mean() >= .4
    scale = .95
    found = lambda rules: any(set(r.segment) == want for r in rules)          # noqa: E731
    assert not found(_candidates(A.ArbiterPipeline, cfg, X, y, scale))
    assert not found(_candidates(G2.G2ArbiterPipeline, cfg, X, y, scale))
    with R1.GenerationRecorder(0, cfg.min_union_precision_pass2, 25) as rec:
        r1 = _candidates(R1.R1ArbiterPipeline, cfg, X, y, scale)
    assert found(r1)
    rep = rec.report()
    assert rep["consistent"] and [d["depth"] for d in rep["depths"]] == [2, 3]
    d2, d3 = rep["depths"]
    assert d2["beam"] == d2["distinct"] > 100 and d3["beam"] <= 100           # depth 2 unpruned, depth 3 pruned
    lang = F.Language(COLS)
    pop = F.Population(X.to_numpy().astype(bool), y.astype(bool), int(round(y.sum() / scale)), lang)
    adm = {lang.name(i) for i in pop.admissible(**F.R1)}
    assert "behav_cold=1 & dow_cold=1 & nsd_hot=1" in adm


# --------------------------------------------------------------------------- configuration and records
def test_r1_config_changes_exactly_the_six_thresholds(cfg):
    r = R1.r1_config(cfg)
    a, b = dataclasses.asdict(cfg), dataclasses.asdict(r)
    assert {k for k in a if a[k] != b[k]} == set(R1.THRESHOLDS)
    assert (r.min_union_support_pass2, r.min_pass2_rules, r.min_union_precision_pass2) == (50, 1, .2)
    assert (r.min_precision_subscribe, r.min_support_pass2, r.min_union_npv_pass1) == (.15, 15, .95)
    assert r.min_recall_subscribe == .01 and r.min_novelty_ratio_pass2 == .25 and r.min_precision_not_subscribe == .93
    with pytest.raises(K.ContractError, match="not GLASS-A0's"):
        R1.r1_config(r)


def test_the_registered_settings_digest_is_glass_a0s_with_r1s_thresholds():
    from corrected_cascade import stage2
    with contextlib.redirect_stdout(io.StringIO()):
        s = stage2.settings()
    cfg = A.arbiter_config(s.glass_config, K.registration()["constraints"]["floors"]["glass"])
    base = dict(cfg=cfg, rf=dict(s.rf_params), ranker=s.ranker["glass_rf_model"])
    assert R1.settings_digest(base) == R.registration()["arbiter"]["settings_sha256"]       # GLASS-A0's, reproduced
    assert R1.settings_digest(dict(base, cfg=R1.r1_config(cfg))) == R1.registration()["arbiter"]["settings_sha256"]


def test_the_registration_and_amendment_are_pinned_and_agree(tmp_path, monkeypatch):
    reg = R1.registration()
    a = RF.amendment()
    assert reg["base_registration"] == R.registration_pin() and reg["refinement"]["iteration"] is None
    assert reg["budget"]["two_pass_fits"] == a["budget"]["two_pass_fits"] == 10
    assert reg["budget"]["seconds"] == a["budget"]["seconds"] == 16200
    changed = a["changes"]["thresholds"]
    assert {k: (changed[k]["registered"], changed[k]["r1"]) for k in R1.THRESHOLDS} == R1.THRESHOLDS
    assert a["authorization"]["evaluations"] == 1 and a["multiplicity"] == dict(
        K_before=2, K_if_outer_scored=3, m=4, rule=a["multiplicity"]["rule"])
    assert a["anchor"]["registry_record"] == 21 and a["anchor"]["kind"] == "iteration_outcome"
    assert "not_a_ranking_change" in a["changes"]["search"] and a["role"].startswith("diagnostic")
    assert reg["role"].startswith("diagnostic") and set(reg["thresholds"]["changed"]) == set(R1.THRESHOLDS)
    for f in (R1.REGISTRATION_FILE, R1.AMENDMENT_FILE):
        dst = tmp_path / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text((K.BANK / f).read_text(encoding="utf-8"), encoding="utf-8")
    body = json.loads((tmp_path / R1.REGISTRATION_FILE).read_text(encoding="utf-8"))
    body["thresholds"]["changed"]["min_pass2_rules"]["r1"] = 2
    (tmp_path / R1.REGISTRATION_FILE).write_text(json.dumps(body), encoding="utf-8")
    monkeypatch.setattr(K, "BANK", tmp_path)
    with pytest.raises(K.ContractError, match="is not the pinned"):
        R1.registration()
    (tmp_path / R1.AMENDMENT_FILE).write_text("{}", encoding="utf-8")
    with pytest.raises(K.ContractError, match="not the pinned"):
        RF.amendment()


def test_outcomes_never_qualify_nor_consume_an_iteration():
    b = R1.outcome_body("no_op_S3", fits=5, seconds=12.34, detail=dict(locks_equal_existing=True), disposition="no-op")
    assert b["qualified"] is False and b["consumes_iteration"] is False and b["refinement"] == "R-1"
    assert b["charged"] == dict(fits=5, seconds=12.3) and b["registration"] == R1.registration_pin()
    with pytest.raises(K.ContractError, match="needs"):
        R1.outcome_body("infeasible_S2", fits=1, seconds=1., detail={}, disposition="x")
    with pytest.raises(K.ContractError, match="unknown outcome"):
        R1.outcome_body("qualified", fits=1, seconds=1., detail={}, disposition="x")
    with pytest.raises(K.ContractError, match="disposition"):
        R1.outcome_body("no_op_S0", fits=0, seconds=0., detail=dict(s0={}), disposition=" ")


def test_implementation_files_exist_and_the_runner_is_in_the_subpackage():
    for f in R1.IMPLEMENTATION_FILES + R1.RUN_CODE:
        assert (K.BANK / f).is_file(), f
    assert set(G2.RUN_CODE) <= set(R1.RUN_CODE) and "selective_cascade/corrections/refinement.py" in R1.RUN_CODE
    assert R1.main(["--files"]) == 0
