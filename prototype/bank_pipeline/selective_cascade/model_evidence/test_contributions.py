"""The additive traces and full replays on small fitted models of the corrected contracts: reconstruction, every refusal,
row-level mismatch reporting, coverage and the resumable per-context records. No research data; no number is a result."""
import copy
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.special import logit

from corrected_cascade import stage1, stage3
from selective_cascade import contract as K
from selective_cascade.model_evidence import __main__ as M
from selective_cascade.model_evidence import contributions as C
from selective_cascade.model_evidence import dependencies as D
from selective_cascade.model_evidence import replay as R
from tests.support import corrected_world as W


class Router:
    """A scripted Stage 2: a fixed route by row id, so a replay can be compared without fitting a router."""

    def route_rows(self, X):
        k = np.asarray(X.index) % 3
        route = np.array(["pass1", "pass2", "uncertain"])[k]
        return dict(pred=np.array([0, 1, -1])[k], confidence=np.array([.9, .4, 0.])[k], decisions=route)


@pytest.fixture(scope="module")
def world():
    pool, held, _ = W.split_pool(0)
    stage, block = stage1.fit_lr(pool, W.LR), stage3.make_block(pool)
    y = block.y_train.to_numpy()

    def producer(design):
        contract = stage3.designs()[design]
        raw = np.clip(.15 + .4 * y + np.random.default_rng(3).normal(0, .15, len(y)), .01, .99)
        lock = dict(arm="EBM", lock=design, choice=None if design == "fixed_two" else design,
                    streams={design: dict(raw=raw)},
                    identities={design: stage3.stream_identity(block, "EBM", contract, "balanced", raw)})
        return stage3.fit_producer(block, lock, W.EBM)
    return NS(stage=stage, zero=producer("zero"), pairs=producer("fixed_two"), X=held)


def _stored(world, producer):
    from corrected_cascade import streams
    return streams._rescore(world.stage, Router(), producer, "glass", world.X)


def _seal(world, producer, name="pair_0_1.glass.score_b0"):
    return dict(streams={name: dict(arm="glass", context=name.split(".")[0], block=0, purpose="stage4_fit", usable=True,
                                    cuts=dict(stage1=float(world.stage.optimal_threshold), stage3=float(producer.cut)))})


def _trace(world, producer, stored=None, seal=None):
    name = "pair_0_1.glass.score_b0"
    return C.request_trace(name, seal or _seal(world, producer), world.stage, producer, world.X,
                           stored or _stored(world, producer))


# --------------------------------------------------------------------------- reconstruction
def test_lr_contributions_rebuild_the_score_and_the_calibrated_log_odds(world):
    t = C.lr_trace(world.stage, world.X)
    assert t["terms"].shape == (len(world.X), 3) and np.abs(t["score"] - t["native"]).max() <= 1e-12
    p = world.stage.predict_proba_rows(world.X)
    assert np.abs(t["probability"] - p).max() <= 1e-12
    a, b = t["calibration"]["a"], t["calibration"]["b"]              # the sigmoid map keeps the decomposition additive
    assert np.abs(logit(p) - (-(a * t["intercept"] + b) + (-a * t["terms"]).sum(axis=1))).max() <= 1e-9


@pytest.mark.parametrize("design, interactions", [("zero", 0), ("pairs", 2)])
def test_ebm_terms_rebuild_the_raw_score_with_and_without_interactions(world, design, interactions):
    producer = getattr(world, design)
    t = C.ebm_trace(producer, world.X)
    assert t["interactions"] == interactions and t["terms"].shape[1] == 13 + interactions
    assert t["terms_names"][:13] == t["names"] and "decay_x_density" not in t["names"]
    s = producer.scores_rows(world.X)
    assert np.abs(t["score"] - t["native"]).max() <= 1e-12 and np.abs(t["raw"] - s["raw"]).max() <= 1e-12
    arrays, record = _trace(world, producer)
    assert record["passed"] and record["ebm"]["interactions"] == interactions and record["rows"] == len(world.X)
    assert np.array_equal(arrays["rows"], world.X.index) and arrays["ebm_terms"].shape == t["terms"].shape
    d = record["ebm"]["distinct"]
    assert d["calibrated"] < d["raw"]                                # the isotonic map ties many raw scores


def test_the_calibrated_value_is_reported_and_decides_nothing(world):
    stored = _stored(world, world.zero)
    stored["stage3_calibrated"] = stored["stage3_calibrated"].copy()
    stored["stage3_calibrated"][5] += 1e-6
    _, record = _trace(world, world.zero, stored)
    assert record["passed"] and record["calibrated"]["mismatched_rows"] == [int(world.X.index[5])]


# --------------------------------------------------------------------------- mismatches are found and named
@pytest.mark.parametrize("column, check", [("stage1_proba", "lr_probability"), ("stage3_raw", "ebm_raw")])
def test_one_changed_row_fails_the_request_and_is_named(world, column, check):
    stored = _stored(world, world.zero)
    stored[column] = stored[column].copy()
    stored[column][7] += 1e-6
    _, record = _trace(world, world.zero, stored)
    c = record["checks"][check]
    assert not record["passed"] and c["mismatched"] == 1 and c["mismatched_rows"] == [int(world.X.index[7])]
    assert c["max"] == pytest.approx(1e-6, rel=1e-3) and c["above_rounding"] == 1


def test_another_producers_scores_shifted_rows_and_a_flipped_flag_are_mismatches(world):
    _, other = _trace(world, world.zero, _stored(world, world.pairs))
    assert not other["passed"] and other["checks"]["ebm_raw"]["mismatched"] > len(world.X) // 2
    assert other["checks"]["ebm_additive"]["passed"]                 # the model still equals its own terms
    rolled = {k: np.roll(v, 1) for k, v in _stored(world, world.zero).items()}
    assert not _trace(world, world.zero, rolled)[1]["passed"]
    flag = _stored(world, world.zero)
    far = int(np.argmax(np.abs(flag["stage3_raw"] - world.zero.cut)))
    flag["stage3_flag"] = flag["stage3_flag"].copy()
    flag["stage3_flag"][far] ^= True
    c = _trace(world, world.zero, flag)[1]["checks"]["ebm_flag"]
    assert c["mismatched_rows"] == [int(world.X.index[far])] and not c["passed"]


def test_a_flag_on_the_cut_is_counted_apart():
    s = np.array([.5, .5, .9])
    c = C.flags([False, True, False], s, .5, [1, 2, 3], 1e-9)
    assert (c["at_the_cut"], c["mismatched"], c["mismatched_rows"]) == (1, 1, [3])


def test_a_non_finite_score_is_beyond_any_tolerance():
    c = C.discrepancy([.1, np.nan, .3], [.1, .2, .3], [10, 11, 12], 1e-9)
    assert c["mismatched_rows"] == [11] and not c["passed"] and c["max"] == 0.0
    with pytest.raises(K.ContractError, match="shapes"):
        C.discrepancy([.1], [.1, .2], [1, 2], 1e-9)


# --------------------------------------------------------------------------- incompatible artifacts are refused
def test_other_features_orders_designs_and_cuts_are_refused(world):
    swapped = copy.copy(world.zero)
    swapped.serving = copy.copy(world.zero.serving)
    swapped.serving.features = list(reversed(world.zero.serving.features))
    with pytest.raises(K.ContractError, match="not the 13 ordered jed_alone columns"):
        C.ebm_trace(swapped, world.X)
    claimed = copy.copy(world.zero)
    claimed.contract = dict(world.zero.contract, pairs=world.pairs.contract["pairs"])
    with pytest.raises(K.ContractError, match="fitted terms are not the locked design's"):
        C.ebm_trace(claimed, world.X)                                # an interaction design that was never fitted
    renamed = copy.copy(world.stage)
    renamed.feature_names = list(reversed(world.stage.feature_names))
    with pytest.raises(K.ContractError, match="not the corrected contract's"):
        C.lr_trace(renamed, world.X)
    seal = _seal(world, world.zero)
    seal["streams"]["pair_0_1.glass.score_b0"]["cuts"]["stage3"] += .01
    with pytest.raises(K.ContractError, match="cuts are not the seal's"):
        _trace(world, world.zero, seal=seal)
    moved = world.X.assign(contact_day=world.X["contact_day"] + 1)
    with pytest.raises(Exception):                                   # rows off their canonical contact day
        C.lr_trace(world.stage, moved)


# --------------------------------------------------------------------------- coverage
def _sites():
    pair = lambda a, b: f"pair_{min(a, b)}_{max(a, b)}"              # noqa: E731
    return {f"glass.fold{k}": dict(fit=[f"{pair(k, j)}.glass.score_b{j}" for j in D.FOLDS if j != k],
                                   outer=f"outer_{k}.glass.score_b{k}") for k in D.FOLDS}


def _records(interactions=("pair_2_3",), names=("a", "b")):
    out = []
    for s in _sites().values():
        for n in (*s["fit"], s["outer"]):
            two = n.split(".")[0] in interactions
            out.append(dict(request=n, rows=10, passed=True, ebm=dict(
                terms=[*names, *(["a & b"] if two else [])], interactions=int(two), intercept=0.)))
    return out


def test_coverage_needs_all_25_requests_and_interactions_exist_in_one_producer_only():
    c = C.coverage(dict(sites=_sites()), _records())
    assert (c["needed"], c["traced"], c["producers"]) == (25, 25, 15) and c["main_effects"] and not c["interactions"]
    assert c["folds"]["2"]["interactions"] == {"pair_2_3.glass.score_b3": 1} and not c["folds"]["0"]["interactions"]
    assert C.coverage(dict(sites=_sites()), _records(interactions=(*D.PAIRS, *D.OUTERS)))["interactions"]
    short = C.coverage(dict(sites=_sites()), _records()[1:])
    assert short["traced"] == 24 and not short["main_effects"] and not short["folds"]["0"]["passed"]
    failed = _records()
    failed[3]["passed"] = False
    assert not C.coverage(dict(sites=_sites()), failed)["main_effects"]


def test_stored_outer_traces_are_compared_row_by_row():
    rows, t = np.arange(4), np.arange(8.).reshape(4, 2)
    mine = dict(rows=rows, ebm_terms=t, lr_features=t, ebm_features=t)
    saved = {"glass.fold0.rows": rows, "glass.fold0.ebm_terms": t + np.array([[0, 0], [1e-15, 0], [0, 0], [0, 0]]),
             "glass.fold0.features1": t, "glass.fold0.features3": t}
    got = C.against_stored(0, mine, saved)
    assert got["ebm_terms"]["differing_rows"] <= 1 and got["ebm_terms"]["passed"]
    assert got["lr_features"] == dict(max=0.0, differing_rows=0, passed=True)
    other = {**saved, "glass.fold0.features3": t + 1e-6}
    assert not C.against_stored(0, mine, other)["ebm_features"]["passed"]
    with pytest.raises(K.ContractError, match="rows differ"):
        C.against_stored(0, dict(mine, rows=rows[::-1]), saved)


# --------------------------------------------------------------------------- replays and the resumable records
class Fake:
    """One context of a preserved run in memory (GLASS only), with the reader's interface."""

    def __init__(self, world):
        name = "pair_0_1.glass.score_b0"
        self.seal = dict(_seal(world, world.zero), content_sha256="0" * 64, sites=_sites())
        self.root, self.world, self.loads = None, world, 0
        self.stored, self.name = _stored(world, world.zero), name

    def requests(self, context=None, arm=None):
        return [self.name] if context in (None, "pair_0_1") and arm in (None, "glass") else []

    def producers(self, context, arm):
        self.loads += 1
        return self.world.stage, Router(), self.world.zero

    def request(self, name):
        return self.stored, self.world.X


def test_a_replay_covers_every_row_and_reports_what_differs(world):
    p = Fake(world)
    r = R.replay_request(p, p.name, p.producers("pair_0_1", "glass"), *p.request(p.name))
    assert r["passed"] and r["rows"] == len(world.X) and max(r["max_abs_diff"].values()) == 0.0
    route = p.stored["stage2_decision"].copy()
    route[0] = "pass1" if route[0] != "pass1" else "pass2"
    p.stored["stage2_decision"] = route
    bad = R.replay_request(p, p.name, p.producers("pair_0_1", "glass"), *p.request(p.name))
    assert not bad["passed"] and bad["mismatches"]["stage2_decision"] == 1


def test_finished_contexts_are_reused_and_stale_or_damaged_ones_are_done_again(world, tmp_path, capsys, monkeypatch):
    p = Fake(world)
    first = M.replay_all(p, tmp_path, contexts=("pair_0_1",), stored_outer=False)
    assert p.loads == 1 and first["reused"] == [] and first["fits"] == {} and first["replay"]["glass"]["passed"] == 1
    assert not first["passed"] and first["coverage"]["traced"] == 1                 # one of 25 requests is not coverage
    again = M.replay_all(p, tmp_path, contexts=("pair_0_1",), stored_outer=False)
    assert p.loads == 1 and again["reused"] == ["pair_0_1"] and again["contributions"] == first["contributions"]
    (tmp_path / "pair_0_1.npz").write_bytes(b"damaged")
    M.replay_all(p, tmp_path, contexts=("pair_0_1",), stored_outer=False)
    assert p.loads == 2
    monkeypatch.setattr(M, "_identity", lambda seal: dict(code="changed"))
    M.replay_all(p, tmp_path, contexts=("pair_0_1",), stored_outer=False)
    assert p.loads == 3 and not list(tmp_path.glob("*.tmp"))
    last = M.replay_all(p, tmp_path, contexts=("pair_0_1",), stored_outer=False)
    assert last["archives"] == {"pair_0_1": dict(file="pair_0_1.npz", sha256=M._sha(tmp_path / "pair_0_1.npz"))}
    with np.load(tmp_path / "pair_0_1.npz") as z:
        assert z[f"{p.name}/ebm_terms"].shape == (len(world.X), 13)


def test_a_fit_during_a_replay_is_metered_and_fails_the_run(world, tmp_path):
    class Fits(Fake):
        def producers(self, context, arm):
            from sklearn.linear_model import LogisticRegression
            LogisticRegression().fit([[0.], [1.]], [0, 1])
            return super().producers(context, arm)
    got = M.replay_all(Fits(world), tmp_path, contexts=("pair_0_1",), stored_outer=False)
    assert got["fits"] == dict(lr_fits=1) and not got["passed"]
    again = M.replay_all(Fits(world), tmp_path, contexts=("pair_0_1",), stored_outer=False)
    assert again["reused"] == ["pair_0_1"] and again["fits"] == dict(lr_fits=1)       # a reused context keeps its count


def test_the_node_store_check_names_every_failing_node(tmp_path):
    def receipt(node):
        if node == "b":
            raise RuntimeError("output does not match its recorded SHA-256")
        return dict(outputs=dict(x=dict(bytes=10, file="x.joblib", sha256="1"), y=dict(bytes=5, file="y.npz", sha256="2")))
    nodes = dict(a=dict(state="completed", kind="lr"), b=dict(state="completed", kind="lr"),
                 c=dict(state="failed", kind="pool"))
    s = R.node_store(NS(run_id="r", root=tmp_path, seal=dict(content_sha256="0" * 64, nodes=nodes), receipt=receipt,
                        store=NS(node_dir=lambda n: tmp_path / "r/nodes" / n)))
    assert s["files"] == {"r/nodes/a/outputs/x.joblib": ["1", 10], "r/nodes/a/outputs/y.npz": ["2", 5]}
    assert s["verified"] == dict(nodes=1, files=2, bytes=15) and s["sealed_nodes"] == 3 and set(s["failing"]) == {"b", "c"}


def test_differences_compares_structure_counts_and_floats():
    a = dict(n=3, x=.1, t=[1, dict(s="u")])
    assert M.differences(a, json.loads(json.dumps(a))) == [] and M.differences(a, dict(a, x=.1 + 1e-12)) == []
    assert len(M.differences(a, dict(a, x=.1001))) == 1 and len(M.differences(a, dict(a, n=4))) == 1
    assert M.differences(a, dict(n=3, x=.1)) == [".t: only in one"] and M.differences([1], [1, 2])
    assert M.differences(dict(z=None), dict(z=.5)) and not M.differences(dict(z=None), dict(z=None))
