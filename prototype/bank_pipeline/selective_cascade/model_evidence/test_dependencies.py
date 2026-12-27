"""The dependency map: complete against the tracked records, equal to the implementations' inputs, and true (an array
declared free of a model does not move when that model's scores do). Fit-free and read-only."""
import json

import numpy as np
import pandas as pd
import pytest

from selective_cascade import contract as K
from selective_cascade import glass_a0 as A
from selective_cascade import opaque as O
from selective_cascade import traces as T
from selective_cascade.model_evidence import dependencies as D
from shared.stage2.binning import RF_FEATURES_BINARY


@pytest.fixture(scope="module")
def arrays():
    import shutil
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    return D.check_arrays()


# --------------------------------------------------------------------------- completeness
def test_every_array_the_tracked_records_bind_has_exactly_one_declaration(arrays):
    assert (arrays["records"], arrays["arrays"]) == (147, sum(f["arrays"] for f in arrays["families"]))
    assert arrays["arrays"] == 3543 and arrays["scanned"] > 200
    named = " ".join(f["name"] for f in arrays["families"])
    for policy, p in D.POLICIES.items():                        # every executed policy: fits, outer rows, sealed outcome
        assert all(f"{policy} {n}" in named for n in p.fits) and (p.outer is None or f"{policy} {p.outer}" in named)
    seal = D.tracked_arrays(f"pr47/{D.PR47_RUN}/step3b_streams")
    assert len(seal) == 1038 and len({n.split("/")[1] for n in seal if n.startswith("request/")}) == 50


def test_an_undeclared_or_twice_declared_array_is_refused(monkeypatch):
    with pytest.raises(K.ContractError, match="matches 0 declarations"):
        D.declare(["trace.lr_margin"], D._selective("glass", "glass_arbiter")[1], "GLASS-A0")
    with pytest.raises(K.ContractError, match="matches 2 declarations"):
        D.declare(["p1"], {r"p\d": "lr", r"p1": "ebm"}, "x")
    real = D.tracked_arrays
    monkeypatch.setattr(D, "tracked_arrays", lambda r: {**real(r), **({"trace.new": [1]} if r.endswith("node_outer")
                                                                      else {})})
    with pytest.raises(K.ContractError, match="matches 0 declarations"):
        D.check_arrays()


def test_a_record_that_binds_arrays_and_is_not_declared_is_refused(monkeypatch):
    new, real = "pr48/c5_20270101_000000/node_outer", D.tracked_arrays
    listed = D.visible_records()
    monkeypatch.setattr(D, "visible_records", lambda: [*listed, new])
    monkeypatch.setattr(D, "tracked_arrays", lambda r: {"trace.ebm_p": [1]} if r == new else real(r))
    with pytest.raises(K.ContractError, match="not declared.*c5_20270101_000000"):
        D.check_arrays()


def test_a_declaration_without_an_array_is_refused(monkeypatch):
    real = D._selective
    monkeypatch.setattr(D, "_selective", lambda arm, a: tuple({**c, "never_written": "lr" if arm == "glass" else "mlp"}
                                                              for c in real(arm, a)))
    with pytest.raises(K.ContractError, match="arrays that do not exist"):
        D.check_arrays()


def test_the_inputs_are_the_implementations_columns():
    assert D.check_inputs() == dict(glass_arbiter=38, opaque_heads=2, opaque_forest=50, opaque_meta=6)
    assert list(D.inputs("glass_arbiter"))[1:] == list(A.PREDICATES)
    assert all(D.inputs(a)[b] == () for a in ("glass_arbiter", "opaque_forest") for b in RF_FEATURES_BINARY)


def test_git_never_converts_a_record_that_has_a_sidecar():
    """Sidecars hold raw-byte digests. A record that Git may convert would fail its own check after a Windows checkout,
    so research_logs/.gitattributes must mark every one of them -text (the refinement ledger was missing)."""
    import shutil
    import subprocess
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    names = [f"research_logs/{r}{s}" for r in D.visible_records(".json.sha256") for s in (".json", ".json.sha256")]
    assert any("step4a_refinement/" in n for n in names) and any("step4a_registry/" in n for n in names)
    out = subprocess.run(["git", "check-attr", "-z", "--stdin", "text"], cwd=str(K.BANK), capture_output=True,
                         input="\0".join(names).encode("utf-8"))
    assert out.returncode == 0, out.stderr
    fields = out.stdout.decode("utf-8").split("\0")
    found = dict(zip(fields[0::3], fields[2::3]))
    assert len(found) == len(names) and {n: v for n, v in found.items() if v != "unset"} == {}


# --------------------------------------------------------------------------- the declarations are true
def _rows(n=400, seed=0):
    rng = np.random.default_rng(seed)
    bins = pd.DataFrame({c: rng.integers(0, 2, n).astype(np.int8) for c in RF_FEATURES_BINARY})
    return rng, bins


def _rule(i, cls, *conditions):
    return dict(rule_id=i, conditions=[list(c) for c in conditions], predicted_class=cls, precision=.9, support_rows=1,
                support_positives=0)


LOCK = dict(filter=dict(cut_positive=.75, cut_negative=.25), edges=dict(lrprob=[.33, .66], ebmprob=[.4, .6]),
            rules=dict(pass1=[_rule(1, 0, ("nsd_hot", 0), ("lr_vote", 0)), _rule(2, 0, ("disagree", 1), ("dow_low", 1))],
                       pass2=[_rule(3, 1, ("ebmprob_high", 1), ("dow_hot", 1)), _rule(4, 1, ("lrprob_high", 1))]))


def test_a_glass_trace_array_free_of_a_model_does_not_move_with_its_scores():
    rng, bins = _rows()
    n = len(bins)
    base = dict(lr=(rng.random(n), rng.random(n) > .5), ebm=(rng.random(n), rng.random(n) > .5))

    def trace(s):
        return A.decide(LOCK, A.CANDIDATES[2], s["lr"][0], s["ebm"][0], s["lr"][1], s["ebm"][1], bins)
    before = trace(base)
    deps = D.declare([f"trace.{c}" for c in before if c != "rows"], D._selective("glass", "glass_arbiter")[1], "trace")
    for model in ("lr", "ebm"):
        after = trace({**base, model: (rng.random(n), rng.random(n) > .5)})
        moved = {c for c in before if not np.array_equal(before[c], after[c])}
        free = {c.split(".", 1)[1] for c, d in deps.items() if model not in d}
        assert not moved & free, f"{model} moves {sorted(moved & free)}"
        carried = {c.split(".", 1)[1] for c, d in deps.items() if model in d}
        assert {"path", "action", "predicate_bits"} <= moved <= carried     # not vacuous: carried arrays do move


@pytest.mark.parametrize("arm", ["glass", "opaque"])
def test_a_score_predicate_free_of_a_model_does_not_move_with_its_scores(arm):
    rng, _ = _rows()
    n, one, three = 400, D.STAGE1[arm], D.STAGE3[arm]
    table = pd.DataFrame({O.S1: rng.random(n), O.S3: rng.random(n), O.F1: rng.random(n) > .5, O.F3: rng.random(n) > .5})

    def frame(t):
        if arm == "glass":
            return A.score_predicates(t[O.S1], t[O.S3], t[O.F1], t[O.F3], LOCK["edges"], t.index)
        return O.score_predicates(t, dict(mlp=O.band_edges(t[O.S1]), xgb=O.band_edges(t[O.S3])))
    before = frame(table)
    deps = D.inputs("glass_arbiter" if arm == "glass" else "opaque_forest")
    for model, (p, f) in ((one, (O.S1, O.F1)), (three, (O.S3, O.F3))):
        t = table.copy()
        t[p], t[f] = rng.random(n), rng.random(n) > .5
        moved = {c for c in before if not before[c].equals(frame(t)[c])}
        assert moved == {c for c in before if model in deps[c]}              # exactly the declared columns


def test_the_glass_reference_reads_exactly_its_five_declared_columns():
    from corrected_cascade.streams import route_transform
    from feature_research import arbiter_predictors as pred
    rng, n = np.random.default_rng(1), 200
    route, conf = rng.choice(["pass1", "pass2", "uncertain"], n), rng.uniform(.3, .6, n)
    rows = pd.DataFrame(dict(stage1_proba=rng.random(n), stage3_proba=rng.random(n), route=route, router_base_rate=.11,
                             router_score=route_transform(route, conf, .11)))
    assert set(rows) == set(D.inputs("glass_formula"))
    model = dict(lr=.4, ebm=.5, weights=dict(lr=.3, ebm=.4, glass=.3))
    before = pred.formula(model, rows, False)
    for column, other in dict(stage1_proba=1 - rows.stage1_proba, stage3_proba=1 - rows.stage3_proba, route="uncertain",
                              router_score=route_transform(route, conf + .3, .11), router_base_rate=.12).items():
        after = pred.formula(model, rows.assign(**{column: other}), False)
        assert not np.array_equal(before["terms"], after["terms"]), column          # every declared column is read
        with pytest.raises((KeyError, AttributeError)):
            pred.formula(model, rows.drop(columns=column), False)


# --------------------------------------------------------------------------- removing a model
def test_no_proxy_of_a_removed_model_stays_among_the_inputs():
    for name, p in D.POLICIES.items():
        for m in T.UPSTREAM[p.arm]:
            x = D.plan(name, m)
            kept = set(D.inputs(p.architecture)) - set(x["inputs_dropped"])
            assert not any(m in D.inputs(p.architecture)[c] for c in kept) and len(kept) == x["inputs_kept"]
    assert D.plan("GLASS-A0", "lr")["inputs_dropped"] == ["disagree", "lr_vote", "lrprob_high", "lrprob_low", "lrprob_mid"]


def test_removing_lr_leaves_the_filter_and_its_remainder_and_removing_the_ebm_does_not():
    lr, ebm = D.propagate("glass_arbiter", "lr"), D.propagate("glass_arbiter", "ebm")
    assert {"certainty_filter", "remainder", "inner_plan", "ebm_tercile_edges"} <= set(lr["reused"])
    assert {"rule_search_ordering", "pass1_rules", "pass2_population", "pass2_rules", "fold_lock"} <= set(lr["recomputed"])
    assert "certainty_filter" in ebm["dropped"]                                # nothing is left to cut on
    assert {"remainder", "inner_plan", "lr_tercile_edges"} <= set(ebm["recomputed"]) and ebm["reused"] == ["lr_scores",
                                                                                                        "router_bins"]


def test_the_opaque_partitions_and_the_other_models_edges_are_reused():
    f = D.propagate("opaque_forest", "mlp")
    assert {"forest_partitions", "label_excluded_bins", "xgb_band_edges"} <= set(f["reused"])
    assert "mlp_band_edges" in f["dropped"] and "pass2_population" in f["recomputed"]
    assert {"inner_plan", "head_parameters"} <= set(D.propagate("opaque_heads", "xgb")["reused"])


def test_only_the_references_read_the_router_and_removing_it_reuses_both_models():
    assert not any("router" in d for a in D.UNITS for d in D.inputs(a).values())
    g, o = D.reference_plan("glass", "router"), D.reference_plan("opaque", "router")
    assert g["inputs_dropped"] == ["route", "router_base_rate", "router_score"] and g["inputs_kept"] == 2
    assert o["inputs_dropped"] == ["stage2_abstain", "stage2_pass1", "stage2_pass2", "stage2_proba"]
    assert g["dropped"] == o["dropped"] == ["router_state"] and {"lr_scores", "ebm_scores", "inner_plan"} == set(g["reused"])
    assert {"proposal_search", "meta_classifier", "confidence_cuts", "outer_actions"} <= set(o["recomputed"])
    assert not g["endpoint"]["defined"] and set(D.REFERENCE_UNITS) == set(D.REFERENCE.values())


def test_a_model_an_architecture_never_reads_and_a_bad_step_order_are_refused(monkeypatch):
    with pytest.raises(K.ContractError, match="is not read by glass_arbiter"):
        D.propagate("glass_arbiter", "router")                                 # GLASS-A0 reads no PR 47 router state
    monkeypatch.setitem(D.STEPS, "opaque_heads", tuple(reversed(D.STEPS["opaque_heads"])))
    with pytest.raises(K.ContractError, match="listed before"):
        D.propagate("opaque_heads", "mlp")


def test_the_registered_endpoint_is_defined_only_where_every_fold_locked():
    defined = {n for n, p in D.POLICIES.items() if D.plan(n, T.UPSTREAM[p.arm][0])["endpoint"]["defined"]}
    assert defined == {"R-1", "OPAQUE-B0", "OPAQUE-A0"}
    assert D.plan("GLASS-A0", "lr")["endpoint"]["folds_without_lock"] == ["3"]


# --------------------------------------------------------------------------- influence that stays
def test_the_design_locks_and_their_reach_come_from_the_seal():
    locks = D.design_locks()
    assert locks["glass"]["common"] == "zero" and locks["glass"]["exceptions"] == {"pair_2_3": "fixed_two"}
    assert locks["glass"]["affected_rows"] == {"pair_2_3.glass.score_b2": 6399, "pair_2_3.glass.score_b3": 6410}
    assert locks["opaque"] == dict(common="balanced", contexts=15, exceptions={}, affected_rows={}, reads=["mlp", "router"])
    assert D.head_proposals() == [6, 4, 4, 4, 1]


def test_the_summary_is_read_only_plain_json_and_claims_no_fit():
    s = json.loads(json.dumps(D.summary()))
    assert s["fits"] == 0 and (len(s["plans"]), len(s["references"])) == (14, 6)
    assert s["reserve"]["glass"]["two_pass_fits"] == 20
    assert [x["object"].split(" (")[0] for x in s["lineage"]["glass"]] == [
        "Stage 3 interaction lock of every EBM producer", "Configurations of the corrections"]
    assert s["rules"]["GLASS-A0"]["pass2"]["rules"] == 0 and s["rules"]["R-1"]["pass2"]["rules"] == 15
    shared = s["shared_features"]
    assert shared["stage1_and_stage3"]["stage3"] in shared["stage2_and_stage3"] and len(shared["stage2_and_stage3"]) == 7
    assert shared["stage2_only"] == ["neighborhood_subscription_density_past"]
