"""PR 48 Commit 2, Step 2A: targeted checks of GLASS-A0 on small deterministic fixtures (filter, predicates, issue
order, traces, lock, solver outcomes, ledger, curve seal and the scoring guards). Two bounded-depth arbiter fits on the
PR 47 synthetic world are the only CBC calls. Kept beside the package, outside the hashed tests/ root."""
import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from shared.stage2.binning import RF_FEATURES_BINARY
from selective_cascade import a0 as R
from selective_cascade import contract as K
from selective_cascade import curves as CV
from selective_cascade import glass_a0 as A

FLOORS = dict(precision=0.33, npv=0.957, effective_recall=0.63)


# --------------------------------------------------------------------------- the filter
def test_cuts_keep_whole_ties_and_meet_floors_exactly():
    p = np.array([.9, .9, .9, .8, .8, .5, .5, .5, .2, .2])
    y = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0])
    # positive prefixes: {.9} 1/3, {>=.8} 2/5 (exactly .400), {>=.5} 3/8, all 3/10
    assert A._cuts_for_levels(p, y, np.array([330, 400, 401]), "positive").tolist() == [.5, .8, np.inf]
    # negative suffixes: {.2} 2/2, {<=.5} 4/5 (exactly .800), {<=.8} 5/7, all 7/10
    assert A._cuts_for_levels(p, y, np.array([800, 801, 1000]), "negative").tolist() == [.5, .2, .2]
    codes = A.filter_codes(p, .8, .5)
    assert (codes[p >= .8] == A.F_POS).all() and (codes[p <= .5] == A.F_NEG).all()   # every tied row on its side
    assert A.filter_codes(p, .5, .8)[3:8].tolist() == [A.F_CONFLICT] * 5               # both sides claim: unresolved


def _scores(n=1600, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < .12).astype(int)
    p = np.round(np.clip(.08 + .32 * y + rng.normal(0, .15, n), 0, 1), 2)       # ties, like isotonic steps
    return p, y, np.repeat([1, 2, 3, 4], n // 4)


def _block_view(f, j, block):
    """What decides fitting block j: its nested levels and cuts, its decisions and its remainder membership."""
    m = block == j
    return (f["positive"]["blocks"][j], f["negative"]["blocks"][j], f["honest"][m].tolist(),
            (f["honest"][m] < 0).tolist())


def test_reviewer_reproduction_block_labels_never_move_its_own_decisions():
    rng = np.random.default_rng(12)
    block = np.repeat(np.arange(4), 100)
    p = np.round(rng.beta(1, 7, 400), 2)
    y = rng.binomial(1, p)
    y2 = y.copy()
    y2[0] = 1 - y2[0]
    a, b = A.fit_filter(p, y, block, FLOORS), A.fit_filter(p, y2, block, FLOORS)
    assert _block_view(a, 0, block) == _block_view(b, 0, block)       # 1.0.0 moved 27 block-0 rows here
    assert (a["negative"]["level"], b["negative"]["level"]) == (972, 974)   # the pool may still move the deployment


def test_nested_filter_is_invariant_to_any_labels_of_the_decided_block():
    p, y, block = _scores()
    base = A.fit_filter(p, y, block, FLOORS)
    rng = np.random.default_rng(7)
    for j in (1, 2, 3, 4):
        for flip in ("all", "random"):
            y2 = y.copy()
            m = block == j
            y2[m] = 1 - y2[m] if flip == "all" else rng.integers(0, 2, m.sum())
            assert _block_view(A.fit_filter(p, y2, block, FLOORS), j, block) == _block_view(base, j, block)
    for side, kind in (("positive", "positive"), ("negative", "negative")):
        for j in (1, 2, 3, 4):                                            # block j's cut: the procedure without j
            out = block != j
            s = A.select_level(p[out], y[out], block[out], A._q(FLOORS["precision" if kind == "positive" else "npv"]),
                               kind)
            assert base[side]["blocks"][j] == dict(level=s["level"], cut=s["cut"])
        dep = A.select_level(p, y, block, A._q(FLOORS["precision" if kind == "positive" else "npv"]), kind)
        assert (base[side]["level"], base[side]["cut"]) == (dep["level"], dep["cut"])   # outer: the whole pool
    insample = A.filter_codes(p, base["cut_positive"], base["cut_negative"])
    assert (insample != base["honest"]).any()                         # pool cuts applied back are not the remainder
    h = base["honest_metrics"]
    assert h["issued_positive"] == int((base["honest"] == A.F_POS).sum()) and h["unresolved"] == \
        int((base["honest"] < 0).sum())


def test_a_side_no_level_reaches_issues_nothing():
    p = np.full(400, .3)
    y = np.r_[np.ones(40), np.zeros(360)].astype(int)
    f = A.fit_filter(p, y, np.repeat([0, 1, 2, 3], 100), FLOORS)
    assert f["positive"]["level"] is None and f["cut_positive"] == np.inf
    rec = A.filter_record(f)
    assert rec["cut_positive"] is None and A.cuts_of(dict(filter=rec))[0] == np.inf
    assert not (f["honest"] == A.F_POS).any()


# --------------------------------------------------------------------------- predicates, issue order, traces
def test_score_predicates_and_families():
    from glass_pipeline.glass_router.rule_generator.feature_validator import FeatureValidator
    v = np.array([.1, .1, .1, .2, .3, .3, .4, .5, .6])
    e1, e2 = A.tercile_edges(v)
    assert (e1, e2) == (.1, .3)
    preds = A.score_predicates(v, v[::-1], v > .25, v[::-1] > .25, dict(lrprob=(e1, e2), ebmprob=(e1, e2)),
                               pd.RangeIndex(len(v)))
    for s in ("lrprob", "ebmprob"):
        assert (preds[[f"{s}_low", f"{s}_mid", f"{s}_high"]].sum(axis=1) == 1).all()
    assert preds["disagree"].tolist() == [int(a != b) for a, b in zip(v > .25, v[::-1] > .25)]
    fam = {c: FeatureValidator(rule_prefixes=()).extract_base_feature(c) for c in A.SCORE_PREDICATES}
    assert fam == dict(lrprob_low="lrprob", lrprob_mid="lrprob", lrprob_high="lrprob", ebmprob_low="ebmprob",
                       ebmprob_mid="ebmprob", ebmprob_high="ebmprob", lr_vote="lr_vote", disagree="disagree")


def _rule(i, conds, cls, prec=.9):
    return dict(rule_id=i, conditions=[list(c) for c in conds], predicted_class=cls, precision=prec,
                support_rows=0, support_positives=0)


@pytest.fixture(scope="module")
def handmade():
    rng = np.random.default_rng(3)
    n = 3000
    bins = pd.DataFrame(rng.integers(0, 2, (n, len(RF_FEATURES_BINARY))).astype(np.int8),
                        columns=list(RF_FEATURES_BINARY), index=pd.RangeIndex(10_000, 10_000 + n))
    lr_p, ebm_p = rng.random(n), np.round(rng.random(n), 2)
    lr_f, ebm_f = lr_p > .5, ebm_p > .5
    b0 = RF_FEATURES_BINARY[0]
    lock = dict(filter=dict(cut_positive=.8, cut_negative=.1), edges=dict(lrprob=[.3, .6], ebmprob=[.3, .5]),
                candidate="filter+pass1+pass2",
                rules=dict(pass1=[_rule(1, [("ebmprob_low", 1)], 0), _rule(2, [("lr_vote", 0), (b0, 1)], 0)],
                           pass2=[_rule(3, [("disagree", 1), (b0, 1)], 1), _rule(4, [("ebmprob_high", 1)], 1)]))
    return lock, (lr_p, ebm_p, lr_f, ebm_f, bins)


def test_issue_order_traces_and_reconstruction(handmade):
    lock, args = handmade
    tr = A.decide(lock, "filter+pass1+pass2", *args)
    lr_p, ebm_p, lr_f, ebm_f, bins = args
    assert (tr["action"][ebm_p >= .8] == 1).all() and (tr["action"][ebm_p <= .1] == 0).all()
    rem = tr["remainder"]
    assert np.array_equal(rem, (ebm_p > .1) & (ebm_p < .8))
    both = rem & (tr["pass1_hits"] > 0) & (tr["pass2_hits"] > 0)
    assert both.any() and (tr["action"][both] == 0).all() and (tr["path"][both] == A.PATH["pass1"]).all()
    only2 = rem & (tr["pass1_hits"] == 0) & (tr["pass2_hits"] > 0)
    assert only2.any() and (tr["action"][only2] == 1).all()
    ab = tr["action"] == A.ABSTAIN
    assert ab.any() and (tr["reason"][ab] == A.REASONS["filter_uncertain_no_rule"]).all()
    assert (tr["reason"][~ab] == 0).all()                                     # feature_region never set
    for c in A.CANDIDATES:
        t = A.decide(lock, c, *args)
        assert np.array_equal(A.reconstruct(t, lock, c), t["action"])
    assert (A.decide(lock, "filter", *args)["action"][rem] == A.ABSTAIN).all()
    bad = dict(tr, predicate_bits=tr["predicate_bits"] ^ np.uint8(1))         # a predicate not from the scores
    with pytest.raises(A.A0Error, match="score predicates"):
        A.reconstruct(bad, lock, "filter+pass1+pass2")
    flipped = dict(tr, router_bits=tr["router_bits"] ^ np.uint64(1))           # a router bin changed
    assert not np.array_equal(A.reconstruct(flipped, lock, "filter+pass1+pass2"), tr["action"])


def test_rule_replay_matches_the_pr47_router_predict(handmade):
    from glass_pipeline.glass_router.pipeline.glass_router_pipeline import GlassRouterPipeline
    lock, (lr_p, ebm_p, lr_f, ebm_f, bins) = handmade
    X = pd.concat([bins, A.score_predicates(lr_p, ebm_p, lr_f, ebm_f, lock["edges"], bins.index)], axis=1)
    g = GlassRouterPipeline.__new__(GlassRouterPipeline)
    seg = lambda r: frozenset((f, v) for f, v in r["conditions"])
    g.is_fitted = True
    g.pass1_rules = [SimpleNamespace(segment=seg(r), precision=r["precision"]) for r in lock["rules"]["pass1"]]
    g.pass2_rules = [SimpleNamespace(segment=seg(r), precision=r["precision"]) for r in lock["rules"]["pass2"]]
    preds, _, dec = g.predict(X)
    assert np.array_equal(A.replay(lock["rules"], X), dec.astype(str))
    tr = A.decide(lock, "filter+pass1+pass2", lr_p, ebm_p, lr_f, ebm_f, bins)
    assert np.array_equal(tr["action"][tr["remainder"]], preds[tr["remainder"]])


# --------------------------------------------------------------------------- the lock
def _pt(kept, tp, fp, fn, rows=1000, positives=100):
    tn = kept - tp - fp - fn
    return dict(rows=rows, positives=positives, kept=kept, tp=tp, fp=fp, fn=fn, tn=tn, coverage=kept / rows,
                precision=tp / (tp + fp) if tp + fp else None, npv=tn / (tn + fn) if tn + fn else None,
                effective_recall=tp / positives if positives else None)


def test_lock_rule_exact_floors_support_and_ties():
    ok = _pt(700, 63, 127, 20)                      # precision .3316, NPV .9606, recall .63, coverage .70
    assert A.feasible(ok, FLOORS)
    assert not A.feasible(_pt(490, 63, 127, 10), FLOORS)            # coverage below 0.50
    assert not A.feasible(_pt(700, 62, 120, 20), FLOORS)            # recall .62 < .63
    assert not A.feasible(_pt(1000, 0, 0, 30, positives=0), FLOORS)  # undefined ratios fail
    assert A.choose({"filter": _pt(600, 63, 127, 15), "filter+pass1": ok}, FLOORS)["candidate"] == "filter+pass1"
    tie = {"filter": _pt(700, 63, 127, 20), "filter+pass1": _pt(700, 63, 127, 20),
           "filter+pass1+pass2": _pt(700, 64, 126, 20)}
    assert A.choose(tie, FLOORS)["candidate"] == "filter+pass1+pass2"        # same coverage and loss: more TP
    tie["filter+pass1+pass2"] = _pt(700, 63, 127, 20)
    assert A.choose(tie, FLOORS)["candidate"] == "filter"                     # all equal: the simplest
    assert A.choose({"filter": _pt(700, 62, 120, 20)}, FLOORS)["status"] == "infeasible"


# --------------------------------------------------------------------------- selection outcomes
def _rep(source="ilp", guarantee="proven", gap=0.0, ids=(1, 2)):
    return dict(source=source, lexicographic_guarantee=guarantee, selected_rule_ids=list(ids), union_rows=10,
                union_good=9, union_coverage=10, phase1=dict(solver_log=dict(gap_rel=gap)))


def _ev(**slots):
    rep = dict(pass1=_rep(), pass2=_rep(), inner_pass1=[_rep() for _ in range(5)])
    rep.update({k: v for k, v in slots.items() if k in ("pass1", "pass2")})
    if "inner" in slots:
        rep["inner_pass1"] = slots["inner"]
    return dict(arm="glass", selection_reports=rep, remainder=slots.get("remainder", dict(rows=900, positives=90)))


def test_selection_outcomes_need_their_evidence():
    from stage2_crossfit.evidence import M3_KEY
    none = dict.fromkeys(["pass1", "pass2"] + [f"inner_pass1[{j}]" for j in range(5)])
    cls = lambda ev, empty=none: A.classify_selections(ev, empty, 5, 500)
    assert cls(_ev())["status"] == "complete"
    ev = _ev(pass1=_rep(guarantee="UNPROVEN", gap=.01))
    assert cls(ev)["selections"]["pass1"] == "unproven_undocumented"
    rerun = {f: _rep(guarantee="UNPROVEN", gap=.01)[f] for f in ("source", "selected_rule_ids", "union_rows",
                                                                   "union_good", "union_coverage")}
    ev[M3_KEY] = dict(selections=dict(pass1=dict(rerun=rerun)))
    assert cls(ev)["status"] == "complete"                                      # documented by M3
    ev[M3_KEY] = dict(selections=dict(pass1=dict(rerun=dict(rerun, selected_rule_ids=[1]))))
    assert cls(ev)["status"] == "incomplete"                                    # the repeat differs
    nogap = _ev(pass1=_rep(guarantee="UNPROVEN", gap=None))
    nogap[M3_KEY] = dict(selections=dict(pass1=dict(rerun=rerun)))
    assert cls(nogap)["status"] == "incomplete"                                 # no recorded gap
    caught = dict(none, pass2=dict(kind="proven_infeasible", message="x"))
    for report in (dict(source="infeasible", min_rules=2, candidates=1, stage="quality gates"),     # require_min_rules
                   dict(source="infeasible", min_rules=2, stage="quality gates", union_support_floor=75),
                   dict(source="infeasible", phase1=dict(state="infeasible"))):                    # CBC's proof
        assert cls(_ev(pass2=report), caught)["status"] == "complete"
    bare = _ev(pass2=dict(source="infeasible"))
    assert cls(bare, caught)["selections"]["pass2"] == "infeasible_unsupported"  # no selector evidence
    assert cls(_ev(pass2=dict(source="infeasible", phase1=dict(state="infeasible"))))["selections"]["pass2"] == \
        "stopped"                                                                # not caught as proven
    refusal = dict(kind="population_refused", reason="below_remainder_min_size", rows=300, positives=30,
                   remainder_min_size=500)
    assert cls(_ev(pass2=None, remainder=dict(rows=300, positives=30)), dict(none, pass2=refusal))["status"] == \
        "complete"
    for rem, why, ms in ((dict(rows=301, positives=30), {}, 500),                 # differs from the evidence
                         (dict(rows=600, positives=30), dict(rows=600), 500),     # not a refusal condition
                         (dict(rows=300, positives=30), {}, 200)):                # another profile minimum
        got = A.classify_selections(_ev(pass2=None, remainder=rem), dict(none, pass2=dict(refusal, **why)), 5, ms)
        assert got["selections"]["pass2"] == "refusal_unsupported"
    assert cls(_ev(pass2=None))["selections"]["pass2"] == "missing"
    empty = _ev(inner=[_rep()] * 4 + [dict(source="empty (min_rules = 0)", min_rules=0, n_selected=0)])
    assert cls(empty)["selections"]["inner_pass1[4]"] == "unexpected" and cls(empty)["status"] == "incomplete"
    assert cls(_ev(pass1=_rep(source="greedy_fallback")))["status"] == "incomplete"
    assert cls(_ev(inner=[_rep()] * 4))["status"] == "incomplete"
    assert cls(dict(stop=dict(reason="x")))["status"] == "incomplete"


# --------------------------------------------------------------------------- the ledger
BUDGET = dict(configurations=1, two_pass_fits=10, seconds=16200, unit_seconds=1510)


def _store(tmp_path, run_id="c2_20990101_000010"):
    st = R.Store(tmp_path, run_id)
    st.start(seeds={}, plan=dict(budget=BUDGET), code_files=())
    return st


def _charge(st, name, seconds, outcome="completed"):
    """One attempt of a fit node as the runner leaves it (progress, attempt file, receipt or failure)."""
    contract = dict(kind="fixture", node=name)
    n = (st.attempts(name)[-1] + 1) if st.attempts(name) else 1
    st.progress(name, n, 0.0)
    assert st.begin(name, contract, R.node_digest(contract), worker="test") == n
    if outcome == "completed":
        st.complete(name, n, R.node_digest(contract), objects={}, arrays={}, record=dict(seconds=seconds))
    elif outcome == "interrupted":
        st.progress(name, n, seconds)
    else:
        st.fail(name, n, cause=outcome, error="x", record=dict(seconds=seconds))
    if outcome != "interrupted":
        st.progress(name, n, seconds)


def test_unexpectedly_expensive_final_admitted_fit_is_an_overrun(tmp_path):
    st = _store(tmp_path)
    led = R.Ledger(st, BUDGET)
    for name in R.FIT_NODES[:9]:
        assert led.admit() is None
        _charge(st, name, 1600.0)
    assert led.totals()["seconds"] == 14400 and led.admit() is None           # projected 14,400 + 1,600 = 16,000
    assert led.exceeded() is None
    _charge(st, R.FIT_NODES[9], 1900.0)                                       # the admitted fit consumes 1,900 s
    t = led.totals()
    assert t["two_pass_fits"] == 10 and t["seconds"] == 16300
    assert "seconds ceiling" in led.exceeded() and led.admit() is not None
    with pytest.raises(R.CeilingStop):
        R._after(led)                                                         # stops the configuration


def test_a_completed_receipt_needs_its_recorded_attempt_and_progress(tmp_path):
    import shutil
    st = _store(tmp_path)
    led = R.Ledger(st, BUDGET)
    assert led.totals()["two_pass_fits"] == 0                                 # unused nodes are valid
    for name in R.FIT_NODES[:9]:
        _charge(st, name, 1600.0)
    _charge(st, R.FIT_NODES[9], 1900.0)
    assert led.totals()["seconds"] == 16300
    last = st.node_dir(R.FIT_NODES[9])
    (last / "attempt_1.json").unlink()
    (last / "progress_1.json").unlink()
    with pytest.raises(R.StateError, match="receipt names attempt 1"):        # 1.1.0 charged 14,400 s here
        led.totals()
    alone = _store(tmp_path, "c2_20990101_000011")                            # progress cannot stand in for it
    _charge(alone, "fit_f0", 900.0)
    (alone.node_dir("fit_f0") / "attempt_1.json").unlink()
    assert alone.receipt("fit_f0") is not None and alone.progressed("fit_f0") == {1: 900.0}
    with pytest.raises(R.StateError, match="receipt names attempt 1"):
        R.Ledger(alone, BUDGET).totals()
    bare = _store(tmp_path, "c2_20990101_000012")                             # tracked receipt, no local store
    _charge(bare, "fit_f0", 900.0)
    shutil.rmtree(bare.folder / "nodes")
    with pytest.raises(R.StateError, match="cannot be established"):
        R.Ledger(bare, BUDGET).totals()


def test_a_failure_record_needs_its_recorded_attempt(tmp_path):
    st = _store(tmp_path)
    _charge(st, "fit_f0", 50.0, outcome="exception")
    _charge(st, "fit_f1", 30.0, outcome="interrupted")
    st.progress("fit_f2", 1, 4.0)                                             # a session died before its attempt file
    t = R.Ledger(st, BUDGET).totals()                                         # legitimate evidence still charges
    assert [(c["node"], c["outcome"]) for c in t["charges"]] == [("fit_f0", "exception"), ("fit_f1", "interrupted"),
                                                                ("fit_f2", "interrupted")]
    (st.node_dir("fit_f0") / "attempt_1.json").unlink()
    (st.node_dir("fit_f0") / "progress_1.json").unlink()
    with pytest.raises(R.StateError, match="failure record of attempt 1"):
        R.Ledger(st, BUDGET).totals()


def test_ledger_charges_interruptions_and_fails_closed(tmp_path):
    st = _store(tmp_path)
    led = R.Ledger(st, BUDGET)
    _charge(st, "fit_f0", 3000.0)
    _charge(st, "fit_f1", 600.0, outcome="interrupted")
    _charge(st, "fit_f2", 50.0, outcome="exception")
    t = led.totals()
    assert t["two_pass_fits"] == 3 and t["seconds"] == 3000 + 600 + R.HEARTBEAT + 50 and t["longest"] == 3000
    assert [c["outcome"] for c in t["charges"]] == ["completed", "interrupted", "exception"]
    again = R.Ledger(R.Store(tmp_path, st.run_id), BUDGET)                    # a new session reads the same evidence
    assert again.totals() == t
    (st.node_dir("fit_f1") / "progress_1.json").unlink()                     # an attempt whose progress is lost
    with pytest.raises(R.StateError, match="cannot be established"):
        led.totals()


def test_ledger_refuses_gaps_and_unreadable_progress(tmp_path):
    st = _store(tmp_path)
    _charge(st, "fit_f0", 10.0, outcome="interrupted")
    st.progress("fit_f0", 3, 5.0)                                             # attempt 2 left no evidence
    with pytest.raises(R.StateError, match="cannot be established"):
        R.Ledger(st, BUDGET).totals()
    (st.node_dir("fit_f0") / "progress_3.json").write_text("{", encoding="utf-8")
    with pytest.raises(R.StateError, match="unreadable"):
        R.Ledger(st, BUDGET).totals()


# --------------------------------------------------------------------------- scoring guards and registration
def test_outer_scoring_and_labels_are_gated():
    from corrected_stage4 import step4a as S
    with pytest.raises(K.ContractError, match="never scored"):
        R.outer_actions(None, {}, "unresolved", FLOORS, np.arange(3))
    assert R.pooled_status({k: dict(status="locked") for k in range(5)}) == "locked"
    assert R.pooled_status({**{k: dict(status="locked") for k in range(4)}, 4: dict(status="unresolved")}) == \
        "unresolved"
    assert R.pooled_status({**{k: dict(status="infeasible") for k in range(4)}, 4: dict(status="locked")}) == \
        "infeasible"
    labels = S.Labels(lambda arm, k: np.zeros(1), pd.Series([1, 0, 1], index=[7, 8, 9]))
    with pytest.raises(S.LabelIsolation):
        labels.outer([7, 9])
    with pytest.raises(K.ContractError, match="released only"):
        R.release(labels, {R.LOCKS: "a", R.OUTER: "b"})                         # curves not bound
    R.release(labels, {R.LOCKS: "a", R.OUTER: "b", CV.RECORD: "c"})
    assert labels.outer([9, 7]).tolist() == [1, 1]


def test_registration_is_pinned_bound_and_code_registered(tmp_path, monkeypatch):
    from feature_research import research_records as records
    reg = R.registration()
    assert R.code_check(reg) and reg["arbiter"]["overrides"] == dict(min_union_npv_pass1=.957,
                                                                     min_union_precision_pass2=.33,
                                                                     contract_provenance=None)
    edited = dict(reg, budget=dict(reg["budget"], seconds=99999))
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(edited), encoding="utf-8")
    monkeypatch.setattr(R, "REGISTRATION_FILE", str(path))
    with pytest.raises(K.ContractError, match="pinned"):
        R.registration()
    assert records.content_digest({"registration": edited}) != records.content_digest({"registration": reg})


# --------------------------------------------------------------------------- the comparator-curve seal
def _curve_world(n=1200, seed=5):
    rng = np.random.default_rng(seed)
    rows = rng.permutation(np.arange(50_000, 50_000 + n))
    y = (rng.random(n) < .12).astype(np.int8)
    fold = np.tile(np.arange(5), n // 5).astype(np.int8)
    native = np.where(rng.random(n) < .8, y, 1 - y).astype(np.int8)
    conf = np.round(rng.random(n), 2)
    return rows, y, fold, native, conf


def test_curves_rebuild_per_fold_and_align_by_row_id():
    from feature_research.arbiter_landscape import tie_curve
    rows, y, fold, native, conf = _curve_world()
    cuts, counts = CV.curves_from_rows(y, fold, native, conf)
    pc, pcounts = tie_curve(y, native, conf)
    assert np.array_equal(cuts, pc) and np.array_equal(counts.sum(axis=1), pcounts) and counts.shape[1:] == (5, 4)
    cells = {k: dict(rows=rows[fold == k][::-1], full=native[fold == k][::-1], confidence=conf[fold == k][::-1])
             for k in range(5)}                                                # reversed: aligned by id only
    full, c = CV.standalone_curve_arrays(cells, rows)
    assert np.array_equal(full, native) and np.array_equal(c, conf)
    broken = {**cells, 0: dict(cells[0], rows=cells[0]["rows"][1:])}
    with pytest.raises(K.ContractError, match="exactly the common rows"):
        CV.standalone_curve_arrays(broken, rows)
    pop = dict(rows=np.r_[rows, [1, 2]], eligible=np.r_[np.ones(len(rows), bool), [False, False]],
               y=np.r_[y, [0, 0]], fold=np.r_[fold, [0, 1]])
    common = dict(rows=len(rows), positives=int(y.sum()), folds=[int((fold == k).sum()) for k in range(5)])
    assert all(c["passed"] for c in CV.check_alignment(rows, y, fold, pop, {"cell": cells}, common))
    bad = dict(pop, y=np.r_[1 - y, [0, 0]])
    assert not all(c["passed"] for c in CV.check_alignment(rows, y, fold, bad, {"cell": cells}, common))


def _bound(rows, y, fold, native, conf):
    arr = dict(rows=rows, y=y, fold=fold)
    arr["glass.native"] = native
    for o, c in (("reliability", conf), ("margin", np.round(1 - np.abs(conf - .5), 2))):
        arr[f"glass.conf.{o}"] = c
        arr[f"glass.{o}.cuts"], arr[f"glass.{o}.counts"] = CV.curves_from_rows(y, fold, native, c)
    sc = np.round(np.abs(conf - .4), 2)
    arr["glass.standalone.full"], arr["glass.standalone.confidence"] = native, sc
    arr["glass.standalone.cuts"], arr["glass.standalone.counts"] = CV.curves_from_rows(y, fold, native, sc)
    return arr


IMPL = dict(step2a=dict(id="fixture"), files_sha256_lf={"selective_cascade/curves.py": "0" * 64})


def _seal(root, run_id, arr, impl=IMPL, registration=None):
    st = R.Store(root, run_id)
    st.start(seeds={}, plan=dict(kind="comparator_curve_seal"), code_files=())
    body = dict(stage_format=CV.FORMAT, registration=registration or K.SHA256, curves={}, inputs=dict(fixture=1))
    if registration is not None:
        import json as _j
        from feature_research.research_records import content_digest
        contract = dict(CV.contract_of(body, impl), registration=registration)
        contract = _j.loads(_j.dumps(contract))
        d = content_digest({"contract": contract})
        n = st.begin(CV.NODE, contract, d, worker="test")
        st.complete(CV.NODE, n, d, objects={}, arrays=arr, record=body)
        return st
    CV.write(st, body, arr, impl)
    return st


def test_seal_write_bind_and_refusals(tmp_path):
    from corrected_cascade.store import StateError
    rows, y, fold, native, conf = _curve_world()
    arr = _bound(rows, y, fold, native, conf)
    st = _seal(tmp_path, "c2_20990101_000001", arr)
    got = CV.bind(st.run_id, root=tmp_path, implementation=IMPL)
    assert all(np.array_equal(got["arrays"][k], arr[k]) for k in arr) and got["implementation"] == IMPL
    assert CV.bind(st.run_id, root=tmp_path, only=("rows",))["arrays"].keys() == {"rows"}
    with pytest.raises(K.ContractError, match="bound digest"):
        CV.bind(st.run_id, root=tmp_path, content_sha256="0" * 64)
    with pytest.raises(K.ContractError, match="another implementation"):
        CV.bind(st.run_id, root=tmp_path, implementation=dict(IMPL, step2a=dict(id="other")))
    other = _seal(tmp_path, "c2_20990101_000002", arr, registration="f" * 64)
    with pytest.raises(K.ContractError, match="current decision contract"):
        CV.bind(other.run_id, root=tmp_path)
    out = st.node_dir(CV.NODE) / "outputs" / "streams.npz"
    out.write_bytes(out.read_bytes()[:-8] + b"\0" * 8)                     # a tampered archive
    with pytest.raises(StateError, match="does not match"):
        CV.bind(st.run_id, root=tmp_path)
    interrupted = R.Store(tmp_path, "c2_20990101_000003")                     # outputs never got a receipt
    interrupted.start(seeds={}, plan=dict(kind="comparator_curve_seal"), code_files=())
    c = CV.contract_of(dict(inputs=dict(fixture=1)), IMPL)
    interrupted.begin(CV.NODE, c, R.node_digest(c), worker="test")
    with pytest.raises(K.ContractError, match="interrupted, not completed"):
        CV.bind(interrupted.run_id, root=tmp_path)


def test_seal_curves_authenticates_the_step2a_implementation_first(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "ROOT", tmp_path)
    called = []
    monkeypatch.setattr(CV, "seal", lambda *a: called.append(a))
    monkeypatch.setattr(K, "authenticate", lambda *a: called.append(a))

    def refuse(reg):
        raise K.ContractError("Step 2A code differs from the registration: ['selective_cascade/a0.py']")
    monkeypatch.setattr(R, "code_check", refuse)
    with pytest.raises(K.ContractError, match="code differs"):
        R.seal_curves()
    assert called == [] and not any(tmp_path.iterdir())                       # nothing read, nothing written
    files = {f: "0" * 64 for f in R.CODE}
    monkeypatch.setattr(R, "code_check", lambda reg: files)
    impl = R.implementation(R.registration(), files)
    assert impl["step2a"] == R.registration_pin() and impl["files_sha256_lf"] == files


def test_matched_comparators_and_paired_endpoints():
    rows, y, fold, native, conf = _curve_world(n=1500)
    arr = _bound(rows, y, fold, native, conf)
    cand = np.where(conf >= .15, native, -1).astype(np.int8)
    cov = float((cand != -1).mean())
    comps = {e: R.comparator(arr, "glass", e, cov, len(rows)) for e in ("R1", "R2")}
    for e, (m, a) in comps.items():
        assert m["status"] == "matched" and abs(m["comparator"]["coverage"] - cov) <= K.MATCH_WINDOW + 1e-12
        loss, kept = R.loss_columns(y, a)
        assert abs(loss.sum() / kept.sum() - m["comparator"]["risk"]) < 1e-12
    out = R.endpoints(y, fold, cand, comps, K.registration())
    r1 = out["endpoints"]["R1"]
    assert out["m"] == 4 and out["replicates"] == 12000 and r1["intervals"]["bonferroni"]["level"] == 1 - .05 / 4
    assert r1["met"] == (r1["relative_reduction"] >= .10 and r1["intervals"]["bonferroni"]["absolute"][0] > 0
                         and r1["positive_folds"] >= 4)
    coarse = _bound(rows, y, fold, native, (conf > .5).astype(float))       # one tie group spans the window
    m, a = R.comparator(coarse, "glass", "R1", .75, len(rows))
    assert a is None and m["status"] == "infeasible_match"


# --------------------------------------------------------------------------- bounded arbiter fits (real CBC)
def _world(rows_per_day, noise, seed):
    from sklearn.model_selection import StratifiedKFold
    from shared.features.fitting import FittingPool
    from tests.support import corrected_world as W
    X, y, T = W.population(rows_per_day=rows_per_day)
    blocks = np.full(len(y), -1)
    for b, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        blocks[va] = b
    pool = FittingPool(X.loc[blocks != 0], y.loc[blocks != 0], timeline=T)
    rng = np.random.default_rng(seed)
    yy = y.to_numpy()
    lr_p = np.clip(.11 + .25 * yy + rng.normal(0, .12, len(yy)), .001, .999)
    ebm_p = np.round(np.clip(.08 + .30 * yy + rng.normal(0, noise, len(yy)), 0, 1), 3)
    tab = pd.DataFrame({A.LR_P: lr_p, A.LR_FLAG: lr_p >= .2, A.EBM_P: ebm_p, A.EBM_FLAG: ebm_p >= .3,
                        A.BLOCK: blocks}, index=X.index)
    return X, y, T, blocks, tab, pool


def _fit(rows_per_day, noise, seed):
    from corrected_cascade import stage2
    from stage2_crossfit import evidence as E
    X, y, T, blocks, tab, pool = _world(rows_per_day, noise, seed)
    F = pool.X_fit.index[3:]                                       # a strict subset of the pool, as Stage 4 rows are
    prep = A.prepare(0, pool, tab.loc[F], y.loc[F].to_numpy(), FLOORS)
    s = stage2.settings()
    cfg = dataclasses.replace(A.arbiter_config(s.glass_config, FLOORS), max_complexity=2)   # fixture depth
    glass = A.fit_arbiter(prep["X_rem"], prep["y_rem"], prep["provider"], cfg, dict(s.rf_params, n_estimators=10))
    ev = E.glass_fold_evidence(glass, prep["X_rem"], pd.Series(prep["y_rem"], index=prep["X_rem"].index), fold=0,
                               heldout_index=X.index[blocks == 0], inner_features=prep["provider"])
    return dict(X=X, T=T, blocks=blocks, tab=tab, pool=pool, prep=prep, glass=glass, ev=ev, cfg=cfg)


@pytest.fixture(scope="module")
def fitted():
    return _fit(60, .45, 3)


def _empty_outcomes_are_supported(ev, glass):
    """Every slot that selected no rules carries the selector's or the recount's evidence."""
    for key, why in glass.empty_passes().items():
        if not why:
            continue
        if why["kind"] == "population_refused":
            assert key == "pass2" and A.refusal_supported(why, ev, 500)
        else:
            rep = ev["selection_reports"][key] if not key.startswith("inner") else \
                ev["selection_reports"]["inner_pass1"][int(key[12:-1])]
            assert why["kind"] == "proven_infeasible" and A.infeasibility_supported(rep)


def test_partition_integrity_is_enforced():
    X, y, T, blocks, tab, pool = _world(60, .45, 2)
    F = pool.X_fit.index
    with pytest.raises(A.A0Error, match="other four blocks"):
        A.prepare(1, pool, tab.loc[F], y.loc[F].to_numpy(), FLOORS)            # the outer block in the fitting rows
    held = X.index[blocks == 0][:5]
    with pytest.raises(A.A0Error, match="outside the pool"):
        A.prepare(0, pool, tab.loc[F.append(held)].assign(block=lambda d: np.where(d[A.BLOCK] == 0, 1, d[A.BLOCK])),
                  y.loc[F.append(held)].to_numpy(), FLOORS)
    with pytest.raises(A.A0Error, match="labels differ"):
        A.prepare(0, pool, tab.loc[F], 1 - y.loc[F].to_numpy(), FLOORS)


def test_arbiter_fit_on_the_honest_remainder(fitted):
    prep, glass, ev = fitted["prep"], fitted["glass"], fitted["ev"]
    rem = prep["remainder"]
    assert prep["X_rem"].index.equals(prep["rows"][rem]) and list(prep["X_rem"].columns) == list(A.PREDICATES)
    assert ev["isolation"]["held_out_rows_in_fit"] == 0 and ev["isolation"]["inner_features_match_the_fit"]
    assert all(ev["isolation"]["inner_rankers_fitted_on_their_inner_train_rows"])
    sel = A.classify_selections(ev, glass.empty_passes(), fitted["cfg"].pass1_oof_folds,
                                fitted["cfg"].remainder_min_size)
    assert sel["status"] == "complete" and sel["selections"]["pass1"] == "proven" and len(glass.pass1_rules) >= 1
    _empty_outcomes_are_supported(ev, glass)
    lock = A.lock_fold(prep, A.arbiter_outputs(glass, prep), sel)
    assert lock["status"] in ("locked", "infeasible") and set(lock["points"]) == set(A.CANDIDATES)
    assert lock["points"]["filter+pass1"]["kept"] >= lock["points"]["filter"]["kept"]
    O = fitted["X"].index[fitted["blocks"] == 0]
    O = O[(fitted["X"].loc[O, "contact_day"] >= fitted["pool"].first_eligible_day).to_numpy()]
    t = fitted["tab"].loc[O]
    bins = A.outer_frame(prep, fitted["X"].loc[O], fitted["T"])
    stored = json.loads(json.dumps(R.jsonable(lock)))                         # the lock as its record holds it
    tr = A.decide(stored, "filter+pass1+pass2", t[A.LR_P], t[A.EBM_P], t[A.LR_FLAG], t[A.EBM_FLAG], bins)
    assert np.array_equal(A.reconstruct(tr, stored, "filter+pass1+pass2"), tr["action"])
    Xo = pd.concat([bins, A.score_predicates(t[A.LR_P], t[A.EBM_P], t[A.LR_FLAG], t[A.EBM_FLAG], lock["edges"],
                                             O)], axis=1)
    preds, _, _ = glass.predict(Xo)
    assert np.array_equal(tr["action"][tr["remainder"]], preds[tr["remainder"]])   # deployed = PR 47 predict
    assert (tr["path"] == A.PATH["pass1"]).any()


def test_pass2_population_refusal_is_determinate():
    f = _fit(30, .16, 1)
    glass = f["glass"]
    assert glass.pass2_refusal_["reason"] == "below_remainder_min_size" and glass.pass2_rules == []
    assert glass.fit_report_["remainder_mask"].sum() == glass.pass2_refusal_["rows"] < 500
    sel = A.classify_selections(f["ev"], glass.empty_passes(), 5, 500)
    assert sel["status"] == "complete" and sel["selections"]["pass2"] == "population_refused"
    assert "proven_infeasible" in sel["selections"].values()                   # a proven-empty pass is determinate
    _empty_outcomes_are_supported(f["ev"], glass)
    assert f["ev"]["remainder"]["rows"] == glass.pass2_refusal_["rows"]       # the refusal matches the evidence
    assert A.classify_selections(f["ev"], glass.empty_passes(), 5, 100)["selections"]["pass2"] == \
        "refusal_unsupported"                                                 # not a refusal under another minimum
    lock = A.lock_fold(f["prep"], A.arbiter_outputs(glass, f["prep"]), sel)
    assert lock["rules"]["pass2"] == [] and lock["status"] in ("locked", "infeasible")


# --------------------------------------------------------------------------- the runner, end to end (one CBC fit)
def _runner_world(tmp_path, monkeypatch, budget=None):
    """Five folds of the synthetic world: fold 0 with noisy scores (one bounded arbiter fit), folds 1-4 separable
    (the filter issues every fitting row: no fit), plus a comparator-curve seal over the outer rows."""
    from corrected_cascade import stage2
    from corrected_stage4 import step4a as S
    from shared.features import asof
    from shared.features.fitting import FittingPool
    from sklearn.model_selection import StratifiedKFold
    from tests.support import corrected_world as W
    X, y, T = W.population(rows_per_day=60)
    blocks = np.full(len(y), -1)
    for b, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        blocks[va] = b
    yy, rng = y.to_numpy(), np.random.default_rng(2)
    pools, tables, fit_y = {}, {}, {}
    for k in range(5):
        pool = FittingPool(X.loc[blocks != k], y.loc[blocks != k], timeline=T)
        pools[k] = pool
        noise = rng.normal(0, .16, len(yy)) if k == 0 else np.zeros(len(yy))
        ebm = np.round(np.clip(.08 + .30 * yy + noise, 0, 1), 3) if k == 0 else yy.astype(float)
        lr = np.clip(.11 + .25 * yy + rng.normal(0, .12, len(yy)), .001, .999)
        tab = pd.DataFrame({A.LR_P: lr, A.LR_FLAG: lr >= .2, A.EBM_P: ebm, A.EBM_FLAG: ebm >= .3, A.BLOCK: blocks},
                           index=X.index)
        O = X.index[blocks == k]
        O = O[np.asarray(asof.encode(pool.reference, X.loc[O]).eligible)]
        tables[k] = dict(fit=tab.loc[pool.X_fit.index], outer=tab.loc[O])
        fit_y[k] = y.loc[pool.X_fit.index].to_numpy().astype(np.int8)
    rows = np.concatenate([tables[k]["outer"].index.to_numpy() for k in range(5)])
    fold = np.concatenate([np.full(len(tables[k]["outer"]), k) for k in range(5)]).astype(np.int8)
    yr = y.loc[rows].to_numpy().astype(np.int8)
    native = np.where(rng.random(len(rows)) < .8, yr, 1 - yr).astype(np.int8)
    arr = _bound(rows, yr, fold, native, np.round(rng.random(len(rows)), 2))
    root = tmp_path / "pr48"
    monkeypatch.setattr(K, "ROOT", root)
    seal = _seal(root, "c2_20990101_000003", arr)
    s = stage2.settings()
    cfg = dataclasses.replace(A.arbiter_config(s.glass_config, FLOORS), max_complexity=2)
    monkeypatch.setattr(R, "settings", lambda reg, contract: dict(
        cfg=cfg, rf=dict(s.rf_params, n_estimators=10), ranker="fold_rf",
        floors=contract["constraints"]["floors"]["glass"], sha="fixture"))
    labels = S.Labels(lambda arm, k: fit_y[k], pd.Series(yy, index=X.index))
    data = dict(contract=K.registration(), tables=tables, y=fit_y, labels=labels, pools=pools, checks=[],
                pop=SimpleNamespace(X=X, timeline=T, identity=dict(fixture="corrected_world 60/5")),
                seal=dict(run_id="fixture"), references={k: pools[k].reference.digest() for k in range(5)})
    reg = dict(budget=dict(budget or BUDGET), fit_graph=dict(zero_fit=["fixture"], per_fit=dict(unit="fixture")),
               arbiter=dict(settings_sha256="fixture"))
    return data, reg, seal.run_id, root


def _new_run(root, data, reg, curves_run, run_id):
    st = R.Store(root, run_id)
    st.start(seeds={}, plan=R.plan(reg, data, curves_run, IMPL), code_files=())
    return st


def test_runner_recovers_interruptions_reuses_work_and_reproduces(tmp_path, monkeypatch, capsys):
    from corrected_cascade.store import StateError
    from feature_research import research_records as records
    data, reg, curves_run, root = _runner_world(tmp_path, monkeypatch)
    st = _new_run(root, data, reg, curves_run, "c2_20990101_000004")
    with pytest.raises(Exception):
        data["labels"].outer(data["tables"][0]["outer"].index)               # sealed before the evaluation
    s = R.settings(reg, data["contract"])
    prep = R.prepare(data, FLOORS, 0)
    c0 = R.base_contract(st.plan()["content_sha256"], 0, prep, s["sha"])
    st.progress("fit_f0", 1, 0.0)                                             # a session died during attempt 1
    st.begin("fit_f0", R.jsonable(c0), R.node_digest(c0), worker="test")
    st.progress("fit_f0", 1, 40.0)
    real = records.write_run_record

    def die_at_outer(run, name, body):                                        # interrupted before the outer receipt
        if name == "node_outer":
            raise KeyboardInterrupt
        return real(run, name, body)
    monkeypatch.setattr(records, "write_run_record", die_at_outer)
    with pytest.raises(KeyboardInterrupt):
        R.execute(st, data, reg)
    monkeypatch.setattr(records, "write_run_record", real)
    assert st.attempts("fit_f0") == [1, 2] and st.receipt("fit_f0")["attempt"] == 2   # one retry
    locks = st.read(R.LOCKS)
    assert locks["ledger"]["two_pass_fits"] == 2 and locks["ledger"]["charges"][0]["outcome"] == "interrupted"
    assert locks["ledger"]["charges"][0]["seconds"] == 40.0 + R.HEARTBEAT
    assert st.status(R.OUTER, st.stored_contract(R.OUTER)["digest"])[0] == "interrupted"
    out = R.execute(st, data, reg)                                            # resumed: outer recomputed, no fit
    assert out["phase"] == "evaluation" and st.attempts("fit_f0") == [1, 2] and st.attempts(R.OUTER) == [1, 2]
    assert locks["status"] in ("locked", "infeasible") and st.read(R.LOCKS)["content_sha256"] == \
        locks["content_sha256"]
    for k in range(1, 5):
        assert locks["folds"][str(k)]["candidate"] in (None, "filter")
    ev = st.read(R.EVALUATION)
    assert ev["binding"][R.LOCKS] == locks["content_sha256"] and ev["binding"][CV.RECORD]
    if locks["status"] == "locked":
        assert {"R1", "R2"} <= set(ev["comparisons"]["endpoints"]) and "constraints" in ev["criteria"]
    R.execute(st, data, reg)                                                  # nothing refitted, nothing rewritten
    assert st.attempts("fit_f0") == [1, 2] and st.attempts(R.OUTER) == [1, 2]
    for k in range(5):                                                         # locks rebuilt from receipts alone
        p = R.prepare(data, FLOORS, k)
        got = dict(R.fold_lock(p, st, st.plan()["content_sha256"], s, k), prepare=R.prep_summary(p))
        assert R.digest(got) == R.digest(locks["folds"][str(k)])
    monkeypatch.setattr(R, "_authenticated", lambda fits=True: (reg, {}))
    monkeypatch.setattr(R, "load", lambda reg_: data)
    monkeypatch.setattr(R, "implementation", lambda reg_, files: IMPL)
    capsys.readouterr()
    R.verify(st.run_id)                                                       # zero fits, from the receipts
    assert json.loads(capsys.readouterr().out)["verified"] == dict(locks=locks["status"], outer="reproduced",
                                                                   evaluation="reproduced")
    R.status(st.run_id)
    assert json.loads(capsys.readouterr().out)["nodes"]["fit_f0"]["status"] == "completed"
    model = st.node_dir("fit_f0") / "outputs" / "serving.joblib"
    model.write_bytes(model.read_bytes() + b"\0")                            # a tampered serving copy
    with pytest.raises(StateError, match="does not match"):
        R.fold_lock(prep, st, st.plan()["content_sha256"], s, 0)
    with pytest.raises(StateError, match="does not match"):
        R.verify(st.run_id)


def test_runner_runs_the_m3_repeat_node_and_reads_it_back(tmp_path, monkeypatch):
    from stage2_crossfit import evidence as E
    data, reg, curves_run, root = _runner_world(tmp_path, monkeypatch)
    st = _new_run(root, data, reg, curves_run, "c2_20990101_000007")
    monkeypatch.setattr(E, "unproven_selections", lambda ev: ["pass1"] if ev.get("selection_reports") else [])
    real, memo = R._fit, []

    def once(*a):                                   # the repeat's plumbing is under test; the fit itself is not
        if not memo:
            memo.append(real(*a))
        return memo[0]
    monkeypatch.setattr(R, "_fit", once)
    out = R.execute(st, data, reg)                                            # base fit, then its M3 repeat
    rep = st.receipt("repeat_f0")
    assert rep is not None and rep["record"]["keys"] == ["pass1"] and rep["record"]["m3"]["error"] is None
    rerun = rep["record"]["m3"]["selections"]["pass1"]["rerun"]
    base = st.receipt("fit_f0")["record"]["evidence"]["selection_reports"]["pass1"]
    assert {f: rerun[f] for f in ("selected_rule_ids", "union_rows")} == \
        {f: base[f] for f in ("selected_rule_ids", "union_rows")}               # the identical fit, repeated
    locks = st.read(R.LOCKS)
    assert locks["ledger"]["two_pass_fits"] == 2 and locks["folds"]["0"]["nodes"]["repeat_f0"]["status"] == \
        "completed"
    assert out["phase"] in ("evaluation", "locks")


def test_runner_stops_an_admitted_fit_at_the_actual_ceiling(tmp_path, monkeypatch):
    budget = dict(BUDGET, seconds=12, unit_seconds=1)                         # admitted (0 + 1 <= 12), then overruns
    data, reg, curves_run, root = _runner_world(tmp_path, monkeypatch, budget)
    st = _new_run(root, data, reg, curves_run, "c2_20990101_000005")
    out = R.execute(st, data, reg)
    assert out["phase"] == "locks" and out["status"] == "unresolved"
    fail = st.failure("fit_f0", 1)
    assert fail["cause"] == "ceiling" and fail["record"]["seconds"] > 12
    locks = st.read(R.LOCKS)
    assert locks["status"] == "unresolved" and "seconds ceiling" in locks["ceiling"]["exceeded"]
    assert locks["ledger"]["charges"][0]["outcome"] == "ceiling"              # the charge is kept
    assert st.receipt(R.OUTER) is None and st.read(R.EVALUATION) is None        # never scored
    assert R.execute(st, data, reg)["status"] == "unresolved" and st.attempts("fit_f0") == [1]


def test_runner_stops_unscored_when_admission_refuses(tmp_path, monkeypatch):
    data, reg, curves_run, root = _runner_world(tmp_path, monkeypatch, dict(BUDGET, seconds=1000))
    st = _new_run(root, data, reg, curves_run, "c2_20990101_000006")
    out = R.execute(st, data, reg)
    assert out["phase"] == "locks" and out["status"] == "unresolved"
    assert st.attempts("fit_f0") == [] and "seconds ceiling" in st.read(R.LOCKS)["ceiling"]["stop"]
    assert st.receipt(R.OUTER) is None and st.read(R.EVALUATION) is None


def test_the_run_id_is_announced_before_any_expensive_step(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(K, "ROOT", tmp_path)
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setattr(R, "code_check", lambda reg: {f: "0" * 64 for f in R.CODE})
    monkeypatch.setattr(R, "load", lambda reg: {})
    monkeypatch.setattr(R, "plan", lambda *a: dict(fixture=True))

    def interrupted(*a):
        raise KeyboardInterrupt
    monkeypatch.setattr(R, "execute", interrupted)
    with pytest.raises(KeyboardInterrupt):
        R.start("c2_20990101_000003")
    line = json.loads(capsys.readouterr().out.splitlines()[0])
    assert line["resume"].endswith(line["run_id"]) and (tmp_path / line["run_id"] / "plan.json").is_file()
