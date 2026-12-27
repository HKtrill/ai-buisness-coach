"""PR 48 Commit 4, Step 4A, GLASS iteration 2: G-2 (``selective_cascade.corrections.glass_g2``). Synthetic frames and
the tracked Commit 2 records only: no fit of the bank data, no outer row."""
import contextlib
import io
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from glass_pipeline.glass_router.ilp_rule_selector.quality_gate_filter import QualityGateFilter
from glass_pipeline.glass_router.rule_evaluator.rule_evaluator import RuleEvaluator
from glass_pipeline.glass_router.rule_generator.beam_search import BeamSearch
from glass_pipeline.glass_router.rule_generator.feature_validator import FeatureValidator
from glass_pipeline.glass_router.rule_generator.rule_constraints import RuleConstraints
from glass_pipeline.glass_router.rule_generator.rule_logger import RuleLogger
from glass_pipeline.glass_router.rule_generator.rule_scorer import RuleScorer
from selective_cascade import a0 as R
from selective_cascade import contract as K
from selective_cascade import glass_a0 as A
from selective_cascade.corrections import glass_g1 as G1
from selective_cascade.corrections import glass_g2 as G2
from selective_cascade.corrections import iteration2 as I
from selective_cascade.corrections import runs

PREFIXES = ('nsd', 'jed', 'cci', 'eci', 'dow', 'behav', 'campaign', 'cpi')


@pytest.fixture(scope="module")
def cfg():
    from corrected_cascade import stage2
    with contextlib.redirect_stdout(io.StringIO()):
        base = stage2.settings().glass_config
    return A.arbiter_config(base, dict(precision="0.33", npv="0.957", effective_recall="0.63"))


def _pipe(cls, cfg, n=len(A.PREDICATES)):
    with contextlib.redirect_stdout(io.StringIO()):
        return cls(cfg, rf_model=G2._EqualOrder(n), rule_logger=RuleLogger(enabled=False),
                   segment_builder=A.A0SegmentBuilder())


def _frame(n=2000, seed=7, planted=0.5, base=.055):
    """A remainder-like population: 37 binary predicates of uneven prevalence, a 5.5% subscriber rate and one small
    planted segment (nsd_hot = 1 and dow_hot = 1, about 2% of rows) at a high rate."""
    rng = np.random.default_rng(seed)
    cols = list(A.PREDICATES)
    prev = rng.uniform(.05, .5, len(cols))
    X = pd.DataFrame((rng.random((n, len(cols))) < prev).astype(np.int8), columns=cols,
                     index=pd.RangeIndex(10_000, 10_000 + n))
    X["nsd_hot"] = (rng.random(n) < .15).astype(np.int8)
    X["dow_hot"] = (rng.random(n) < .15).astype(np.int8)
    seg = (X["nsd_hot"] == 1) & (X["dow_hot"] == 1)
    y = np.where(seg, rng.random(n) < planted, rng.random(n) < base).astype(int)
    return X, y


def _pass2_candidates(cls, cfg, X, y, recall_scale):
    gen = _pipe(cls, cfg)._new_generator(recall_scale=recall_scale)
    with contextlib.redirect_stdout(io.StringIO()):
        cands = [r for r in gen.generate_candidates(X, pd.Series(y, index=X.index)) if r.predicted_class == 1]
        ev = RuleEvaluator(segment_builder=A.A0SegmentBuilder(),
                           min_support=min(cfg.min_support_pass1, cfg.min_support_pass2)).evaluate_candidates(
            cands, X, pd.Series(y, index=X.index))
    for r in ev:                                        # the pipeline's rescaling to global denominators
        r.recall = r.recall * recall_scale
    qf = QualityGateFilter(min_precision_pass2=cfg.min_precision_subscribe, max_precision_pass2=cfg.max_precision_subscribe,
                           min_recall_pass2=cfg.min_recall_subscribe, max_recall_pass2=cfg.max_recall_subscribe)
    with contextlib.redirect_stdout(io.StringIO()):
        valid, rejected = qf.apply_quality_gates_pass2(ev)
    return ev, valid, rejected


# --------------------------------------------------------------------------- the diagnosed defect
def test_the_pass2_beam_score_ranks_by_captured_subscribers_alone():
    """recall^3 x precision x coverage = TP^4 / (P^3 N): precision cancels against coverage."""
    s = RuleScorer(diversity_penalty=.35)
    P, N = 500, 8000
    for tp, rows in ((200, 4000), (200, 400), (50, 60), (120, 7000)):
        got = s.compute_base_score(tp / rows, tp / P, rows / N, 1)
        assert got == pytest.approx(tp ** 4 / (P ** 3 * N))
    assert s.compute_base_score(200 / 400, 200 / P, 400 / N, 1) == pytest.approx(
        s.compute_base_score(200 / 4000, 200 / P, 4000 / N, 1))          # 50% and 5% precision rank equally


def test_pr47_depth2_pass2_checks_are_structural_only(cfg):
    """RuleGenerator never sets the depth-2 Pass 2 precision floor or coverage cap, so a broad, imprecise depth-2 Pass 2
    rule passes; G-2's constraints refuse it, and accept an admissible rule."""
    gen = _pipe(A.ArbiterPipeline, cfg)._new_generator(recall_scale=.9)
    c = gen.constraints
    assert type(c) is RuleConstraints and c.min_precision_subscribe_depth2 is None and c.max_coverage_subscribe_depth2 is None
    v = FeatureValidator(rule_prefixes=PREFIXES)
    seg = frozenset({("nsd_hot", 0), ("lr_vote", 0)})
    broad = dict(support=7000, coverage=.9, precision=.06, recall=.85, leakage_rate=0., subscribers_caught=0)
    assert c.check_depth2_constraints(seg, 2, 1, broad, v) == (True, None)
    g = G2.calibrate(_pipe(A.ArbiterPipeline, cfg)._new_generator(recall_scale=.9)).constraints
    assert g.check_depth2_constraints(seg, 2, 1, broad, v)[0] is False
    ok = dict(broad, support=60, coverage=.008, precision=.4, recall=.05)
    assert g.check_depth2_constraints(seg, 2, 1, ok, v) == (True, None)
    for change, reason in ((dict(support=24), "insufficient_support"), (dict(precision=.19), "precision_range"),
                           (dict(recall=.35 / .9 + 1e-9), "recall_cap"), (dict(recall=.001), "recall_min")):
        assert g.check_depth2_constraints(seg, 2, 1, dict(ok, **change), v) == (False, reason)
    no_rule_feature = frozenset({("lr_vote", 1), ("disagree", 1)})
    assert g.check_depth2_constraints(no_rule_feature, 2, 1, ok, v) == (False, "missing_rule_feature")
    pass1 = dict(broad, precision=.97, leakage_rate=.95, subscribers_caught=10)
    assert g.check_depth2_constraints(seg, 2, 0, pass1, v) == c.check_depth2_constraints(seg, 2, 0, pass1, v)
    assert g.check_depth3_constraints(seg, 3, 1, ok, v) == c.check_depth3_constraints(seg, 3, 1, ok, v)


def test_only_the_pass2_generator_is_calibrated_and_its_thresholds_are_unchanged(cfg):
    g2, a0 = _pipe(G2.G2ArbiterPipeline, cfg), _pipe(A.ArbiterPipeline, cfg)
    assert type(g2.rule_generator.constraints) is RuleConstraints                       # the full-population Pass 1
    assert type(g2._new_generator(rf_model=G2._EqualOrder(37)).constraints) is RuleConstraints   # inner Pass 1
    p2, ref = g2._new_generator(recall_scale=.8), a0._new_generator(recall_scale=.8)
    assert type(p2.constraints) is G2.G2Constraints and type(ref.constraints) is RuleConstraints
    assert vars(p2.constraints) == vars(ref.constraints)
    assert p2.constraints.max_recall_subscribe == pytest.approx(min(1., .35 / .8))
    assert p2.constraints.min_precision_subscribe == cfg.min_precision_subscribe == .2
    with pytest.raises(K.ContractError, match="not PR 47's"):
        G2.calibrate(p2)


def test_fit_arbiter_builds_glass_a0s_arbiter_with_g2s_pipeline(monkeypatch):
    """Same ranker factory, nested ranker factory, logger, segment builder, config and fit call as glass_a0."""
    from glass_pipeline.glass_router.pipeline.glass_router_pipeline import GlassRouterPipeline
    from glass_pipeline.glass_router.rf import feature_ranker as FR
    seen = []

    class Ranker:
        feature_importances_ = np.ones(3) / 3

    monkeypatch.setattr(FR, "make_rf_feature_ranker_factory", lambda params, rs: (lambda X, y: ("ranker", rs)))

    def fake_fit(self, X, y, *a, **kw):
        seen.append(dict(cls=type(self).__name__, config=self.config, rf=self.rf_model,
                         nested=self.feature_ranker_factory is not None, builder=type(self.segment_builder).__name__,
                         logger=self.rule_logger.enabled, X=X, y=list(y), kw=kw))
        return self
    monkeypatch.setattr(GlassRouterPipeline, "fit", fake_fit)
    from dataclasses import replace
    from corrected_cascade import stage2
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = stage2.settings().glass_config
    X = pd.DataFrame(np.zeros((4, 3), np.int8), columns=["nsd_hot", "dow_hot", "lr_vote"])
    with contextlib.redirect_stdout(io.StringIO()):
        A.fit_arbiter(X, [0, 1, 0, 1], "provider", replace(cfg, min_union_npv_pass1=.957), {})
        G2.fit_arbiter(X, [0, 1, 0, 1], "provider", replace(cfg, min_union_npv_pass1=.957), {})
    a, g = seen
    assert (a["cls"], g["cls"]) == ("ArbiterPipeline", "G2ArbiterPipeline")
    assert {k: v for k, v in a.items() if k not in ("cls", "X")} == {k: v for k, v in g.items() if k not in ("cls", "X")}
    assert a["X"] is g["X"] is X and a["kw"] == dict(inner_features="provider")


# --------------------------------------------------------------------------- the mechanism on a synthetic population
def test_broad_rules_displace_an_admissible_segment_and_g2_restores_it(cfg):
    """With PR 47's generator every Pass 2 candidate is a broad rule the gates reject; G-2's generator offers only
    admissible candidates, and the planted segment is among them."""
    X, y = _frame()
    scale = .95
    ev0, ok0, rej0 = _pass2_candidates(A.ArbiterPipeline, cfg, X, y, scale)
    assert len(ev0) >= 90 and not ok0
    assert all(r.precision < cfg.min_precision_subscribe and r.recall > cfg.max_recall_subscribe for r in rej0)
    assert all(r.complexity == 2 for r in ev0)                                # no depth-3 rule survives
    ev2, ok2, rej2 = _pass2_candidates(G2.G2ArbiterPipeline, cfg, X, y, scale)
    assert ev2 and not rej2 and len(ok2) == len(ev2)
    assert any(dict(r.segment) == {"nsd_hot": 1, "dow_hot": 1} for r in ok2)
    assert all(r.precision >= cfg.min_precision_subscribe and r.support >= 12 for r in ok2)


def test_without_admissible_rules_g2s_pass2_has_no_candidate(cfg):
    X, y = _frame(planted=.055)
    ev2, ok2, rej2 = _pass2_candidates(G2.G2ArbiterPipeline, cfg, X, y, .95)
    found = G2.admissible_depth2(X, y, cfg, .95)
    assert (found["admissible"] == 0) == (not ev2)


def _brute(X, y, cfg, scale):
    v = FeatureValidator(rule_prefixes=PREFIXES)
    P, N = int(y.sum()), len(y)
    lits = [(c, lv) for c in X.columns for lv in (1, 0)]
    out = set()
    for (f1, l1), (f2, l2) in itertools.combinations(lits, 2):
        if v.extract_base_feature(f1) == v.extract_base_feature(f2):
            continue
        seg = frozenset({(f1, l1), (f2, l2)})
        if not v.has_rule_feature(seg):
            continue
        m = (X[f1].to_numpy() == l1) & (X[f2].to_numpy() == l2)
        n = int(m.sum())
        if n < cfg.min_support_pass2 or n / N > .99:
            continue
        tp = int(y[m].sum())
        rec = tp / P
        if .2 <= tp / n <= 1 and min(1, .01 / scale) <= rec <= min(1, .35 / scale):
            out.add(" & ".join(f"{f}={lv}" for f, lv in sorted(((f1, str(l1)), (f2, str(l2))))))
    return out


def test_zero_fit_enumeration_is_the_generators_depth2_set(cfg):
    X, y = _frame(n=1200, seed=3)
    found = G2.admissible_depth2(X, y, cfg, .9)
    assert {r["definition"] for r in found["rules"]} == _brute(X, y, cfg, .9)
    assert found["admissible"] == len(found["rules"]) and found["estimator_fits"] == 0
    assert found["constraints"]["precision"] == [.2, 1.] and found["constraints"]["min_support"] == 25
    assert all(r["support"] >= 25 and r["precision"] >= .2 for r in found["rules"])
    shuffled = X[list(np.random.default_rng(1).permutation(X.columns))]
    assert {r["definition"] for r in G2.admissible_depth2(shuffled, y, cfg, .9)["rules"]} == \
        {r["definition"] for r in found["rules"]}                             # independent of the feature order


def test_the_generation_recorder_records_only_g2s_pass2_depths(cfg):
    X, y = _frame(n=1200, seed=3)
    orig = BeamSearch.__dict__["expand_depth"]
    with G2.GenerationRecorder(0, cfg.min_union_precision_pass2, cfg.min_union_support_pass2) as rec:
        with contextlib.redirect_stdout(io.StringIO()):
            _pipe(A.ArbiterPipeline, cfg)._new_generator(recall_scale=.9).generate_candidates(X, pd.Series(y, index=X.index))
            assert rec.depths == []                                            # PR 47's generator: not recorded
            _pipe(G2.G2ArbiterPipeline, cfg)._new_generator(recall_scale=.9).generate_candidates(
                X, pd.Series(y, index=X.index))
    assert BeamSearch.__dict__["expand_depth"] is orig
    rep = rec.report()
    assert rep["consistent"] and [d["depth"] for d in rep["depths"]] == [2, 3]
    d2 = rep["depths"][0]
    assert d2["distinct"] == G2.admissible_depth2(X, y, cfg, .9)["admissible"]
    assert d2["accepted"] + sum(d2["rejected"].values()) <= d2["considered"] and d2["beam"] <= 100


# --------------------------------------------------------------------------- locks, records, registration
def test_s3_compares_the_decision_function_whatever_the_status():
    base = dict(status="infeasible", candidate=None, filter=dict(cut_positive=.09, cut_negative=.05),
                edges=dict(ebmprob=[.06, .07]), rules=dict(pass1=[dict(r=1)], pass2=[]))
    assert G2.same_lock(dict(base), dict(base))
    assert not G2.same_lock(dict(base, rules=dict(pass1=[dict(r=1)], pass2=[dict(r=2)])), base)
    assert not G2.same_lock(dict(base, status="locked", candidate="filter+pass1"), base)
    assert not G2.same_lock(dict(base, status="unresolved"), dict(base, status="unresolved"))
    locked = dict(base, status="locked", candidate="filter+pass1")
    assert G2.same_lock(dict(locked), dict(locked)) and G1.same_lock(dict(locked), dict(locked))


def test_commit2_pass2_populations_are_read_from_the_receipts_their_locks_bind():
    c2 = G1.commit2_locks()
    want = {0: (7870, 517), 1: (6574, 487), 2: (9174, 591), 3: (8522, 604), 4: (8970, 597)}
    for k in G2.FOLDS:
        pop = G2.commit2_population(c2, k)
        assert (pop["rows"], pop["positives"]) == want[k] == (len(pop["index"]), pop["positives"])
        assert pop["selection"]["stage"] == "quality gates" and pop["selection"]["source"] == "infeasible"


def test_the_registration_is_pinned_and_bound_to_the_draft_and_glass_a0(tmp_path, monkeypatch):
    reg = G2.registration()
    assert reg["hypothesis"]["draft"]["sha256_lf"] == I.draft_digest()
    assert reg["base_registration"] == R.registration_pin() and reg["iteration"] == 2
    assert reg["arbiter"]["settings_sha256"] == runs.registration("glass")["arbiter"]["settings_sha256"]
    assert reg["budget"]["two_pass_fits"] == 10 and reg["budget"]["seconds"] == 16200
    assert reg["pass2"]["thresholds"]["changed"] == "none"
    assert G2.registration_pin() == I.registration_pin("glass")
    dst = tmp_path / G2.REGISTRATION_FILE
    dst.parent.mkdir(parents=True)
    body = json.loads((K.BANK / G2.REGISTRATION_FILE).read_text(encoding="utf-8"))
    body["budget"]["seconds"] += 1
    dst.write_text(json.dumps(body), encoding="utf-8")
    monkeypatch.setattr(K, "BANK", tmp_path)
    with pytest.raises(K.ContractError, match="is not the pinned"):
        G2.registration()


def test_the_draft_states_every_iteration_record_and_a_permitted_mechanism():
    from selective_cascade import amendment as AM
    spec = AM.specification()
    d = I.load_draft(spec, "glass")
    h = d["arms"]["glass"]
    assert h["id"] == G2.HYPOTHESIS_ID and h["mechanism"] == G2.MECHANISM and d["iteration"] == 2
    assert "opaque" not in d["arms"]
    folds = h["evidence"]["g1_pass2_gates"]
    assert all(f["pass2_candidates"] == 100 and f["eligible"] == 0 and f["rejected_by"]["precision_low"] == 100
               and f["rejected_by"]["recall_high"] == 100 for f in folds.values())
    c2 = h["evidence"]["glass_a0_pass2"]
    assert [c2[f"fold_{k}"]["pass2_population"]["rows"] for k in G2.FOLDS] == [7870, 6574, 9174, 8522, 8970]


def test_the_draft_matches_the_g1_receipts_when_present():
    folder = runs.root() / G2.G1_RUN
    if not (folder / "node_fit_f0.json").is_file():
        pytest.skip("the G-1 run folder is local (Windows run evidence)")
    h = json.loads((K.BANK / G2.DRAFT).read_text(encoding="utf-8"))["arms"]["glass"]
    for k in G2.FOLDS:
        rec = json.loads((folder / f"node_fit_f{k}.json").read_text(encoding="utf-8"))
        assert rec["content_sha256"] == h["evidence"]["g1_pass2_gates"][f"fold_{k}"]["base_fit_receipt"]


def test_implementation_files_exist_and_the_runner_is_in_the_subpackage():
    for f in G2.IMPLEMENTATION_FILES + G2.RUN_CODE:
        assert (K.BANK / f).is_file(), f
    top = {p.name for p in Path(G2.__file__).resolve().parents[1].glob("*.py")}
    assert not any(n.startswith(("glass_g2", "iteration2", "g2_pin")) for n in top)
    assert G2.main(["--files"]) == 0


def test_g1_candidate_summary_and_homogeneity():
    a = {"gates.pass2.definition": np.array(["a=1 & b=0", "c=0 & d=0"]), "gates.pass2.eligible": np.array([0, 0], np.int8),
         "gates.pass2.gate.precision_low": np.array([0, 0], np.int8), "gates.pass2.gate.recall_high": np.array([0, 1], np.int8),
         "gates.pass2.metric.precision": np.array([.07, .08]), "gates.pass2.metric.recall": np.array([.6, .5]),
         "gates.pass2.metric.coverage": np.array([.7, .6]), "gates.pass2.support": np.array([5000, 4000])}
    s = G2.g1_candidate_summary(a)
    assert s["candidates"] == 2 and s["rejected_both_precision_and_recall"] == 1 and s["literals"] == {"2": 2}
    assert G2.g1_candidate_summary({})["candidates"] == 0
    X, y = _frame(n=1500)
    h = G2.homogeneity(X, y, np.linspace(.05, .09, 1500), np.linspace(.04, .1, 1500))
    assert h["rows"] == 1500 and h["top_levels"][0]["lift"] >= h["top_levels"][-1]["lift"]
    assert h["ebm_p"]["min"] == pytest.approx(.05) and h["ebm_p"]["max"] == pytest.approx(.09)
