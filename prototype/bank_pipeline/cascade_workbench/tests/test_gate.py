"""The reproduction gate end to end on a synthetic run that can really be scored (``scoring``), and its obligations on the real records.

Each negative test changes one thing and states which comparison, or which state, has to report it. Passing here says nothing about the
accepted artifacts: only a run on the machine that holds them can."""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from cascade_workbench import contracts as C, gate as G, manifest as M, reference as R, reproduce as P
from cascade_workbench.tests import scoring as W

PASSES = (G.PASSED, G.WITHIN)


# =========================================================================== the synthetic run, and one passed gate per arm
@pytest.fixture(scope="module")
def master(tmp_path_factory):
    from corrected_cascade import execution as EX
    from selective_cascade.model_evidence.__main__ import FITS
    with EX.Meter() as meter:
        w = W.build(tmp_path_factory.mktemp("run"))
    assert not [c for c in FITS if meter.calls.get(c)], "the synthetic run must not fit anything"
    return w


@pytest.fixture(scope="module")
def passed(master, tmp_path_factory):
    """A store with a gate folder beside it, after one complete run of both arms, and everything that was scored on the way."""
    from corrected_cascade import streams
    from corrected_stage4 import inference, recovery4b as R4
    root, seen, mp = tmp_path_factory.mktemp("state"), [], pytest.MonkeyPatch()
    before = _files(master.root)
    try:
        W.install(master, mp)
        real, rescore = inference.infer, streams._rescore
        watch = lambda b, X: seen.append(np.asarray(X.index)) or real(b, X)
        mp.setattr(inference, "infer", watch)
        mp.setattr(R4, "infer", watch)
        mp.setattr(streams, "_rescore", lambda s, r, p, arm, X: seen.append(np.asarray(X.index)) or rescore(s, r, p, arm, X))
        results = {arm: G.reproduce(arm, stores=R.Stores(master.root), root=root, say=lambda *a, **k: None) for arm in M.ARMS}
    finally:
        mp.undo()
    after = _files(master.root)
    after.pop("comparison_manifest.json", None)
    before.pop("comparison_manifest.json", None)
    assert before == after, "the gate changed the store"
    return dict(root=root, results=results, scored=np.unique(np.concatenate(seen)))


def _private(w, passed, tmp_path, monkeypatch):
    W.install(w, monkeypatch)
    w.state, w.stores = tmp_path / "state", R.Stores(w.root)
    shutil.copytree(passed["root"], w.state)
    return w


@pytest.fixture
def run(master, passed, tmp_path, monkeypatch):
    """A private copy of the run and of its passed gate, installed as the registered one. For tests that change files of the store."""
    return _private(W.copy_of(master, tmp_path / "store"), passed, tmp_path, monkeypatch)


@pytest.fixture
def still(master, passed, tmp_path, monkeypatch):
    """The same without copying the store, for tests that change only records in memory, the environment or the gate's own files."""
    return _private(W.copy_of(master), passed, tmp_path, monkeypatch)


def _files(root) -> dict:
    from cascade_workbench.tests.world import sha
    return {p.relative_to(root).as_posix(): sha(p) for p in Path(root).rglob("*") if p.is_file()}


def state(w, arm="glass", **more):
    return G.state(arm, stores=w.stores, root=w.state, **more)


def unit(w, arm, name, kept=None):
    """The settled blocks of one unit, by name, on the store as it is now."""
    t = R._trust()
    blocks, why = G._one(t, w.stores, arm, name, P.obligations(t, arm)[name], kept or G._Saved(w.state / "scratch"))
    return {b["block"]: b for b in blocks}, why


def bad(blocks) -> list:
    return [n for n, b in blocks.items() if b["decides"] and b["status"] in (C.FAILED, C.MISSING)]


# =========================================================================== a complete pass
@pytest.mark.parametrize("arm", M.ARMS)
def test_an_unchanged_run_is_reproduced_exactly_without_a_fit(passed, arm):
    r = passed["results"][arm]
    assert (r["verdict"], r["fits"], r["stopped"], r["summary"]["problems"]) == (G.PASSED, {}, [], [])
    assert [d for d in r["summary"]["not_exact"] if d["decides"]] == []
    requests = [b for u in r["units"].values() for b in u["blocks"] if b["comparison"] == "request"]
    assert len(requests) == 25 and all(b["sealed_reader"]["passed"] and b["evidence"] == "recomputed" for b in requests)
    assert set(r["summary"]["scopes"]) == set(P.SCOPES) and all(s["state"] in PASSES for s in r["summary"]["scopes"].values())
    assert all(s["fields"] and s[C.EXACT] == s["fields"] == s["digests_equal"] for s in r["summary"]["stages"].values())
    assert "PASSED EXACTLY" in G.lines(r)[0] and set(r["outside"]) >= {"PR 48 policies", "refits", "held-out rows"}


def test_the_glass_residuals_are_measured_and_do_not_hide(passed):
    s = passed["results"]["glass"]["summary"]["scopes"]["traces"]
    assert 0 < s["largest_difference"] < 1e-9 and s["residuals"] > 0
    assert passed["results"]["opaque"]["summary"]["scopes"]["traces"]["residuals"] == 0


def test_only_training_rows_and_new_ids_are_scored(master, passed):
    source = master.manifest["populations"]["training"]["source_rows"]
    scored, training = passed["scored"], master.pop.X.index.to_numpy()
    new = scored[scored >= source]
    assert len(new) == 8 and np.isin(scored[scored < source], training).all()


def test_a_result_holds_no_label_and_no_column_of_rows(master, passed):
    """Digests, counts and at most five row ids per field. The labels appear only as one registered digest."""
    for r in passed["results"].values():
        def walk(o, path=""):
            if isinstance(o, dict):
                for k, v in o.items():
                    walk(v, f"{path}.{k}")
            elif isinstance(o, list):
                assert len(o) <= 60 or path.endswith((".blocks", ".fields", ".not_exact", ".rows")), path
                for v in o:
                    walk(v, path)
        walk(r)
        assert len(json.dumps(r)) < 3e6


# =========================================================================== the obligations, on the real records
@pytest.fixture(scope="module")
def real():
    return R._trust()


def test_the_real_obligations_cover_every_sealed_request_and_channel(real):
    seal = real.sources.seal
    owed = {arm: P.obligations(real, arm) for arm in M.ARMS}
    found = {name for arm in M.ARMS for u in owed[arm].values() for name, w in u.items() if w["comparison"] == "request"}
    assert found == set(seal["streams"]) and len(found) == 50
    for arm in M.ARMS:
        blocks = [w for u in owed[arm].values() for w in u.values()]
        assert sum(w["rows"] for w in blocks if w["comparison"] == "request") == 158956
        assert {w["scope"] for w in blocks} == set(P.SCOPES)
        assert owed[arm]["fixture"]["serial"]["rows"] == 160 and len(owed[arm]["fixture"]["serial"]["fields"]) == 42
        outer = [owed[arm][f"outer_{k}"]["outer rows against Step 4B"] for k in M.FOLDS]
        assert sum(w["rows"] for w in outer) == 32033 and all(len(w["fields"]) == 43 for w in outer)
        assert sum(w["comparison"] == "residual" for w in blocks) == (26 if arm == "glass" else 0)
        registered = [d for w in blocks for d in w["fields"].values() if d]
        assert len(registered) > 600, "most fields have a digest in a sealed record"
    assert owed["glass"]["policies"].keys() - owed["opaque"]["policies"].keys() == {
        "F.grid.margin@0.60x0.70: operating point"}


def test_the_real_binding_names_every_artifact_and_no_document(real):
    b = G.binding(real, "opaque", W.here(), G.code())
    assert len([a for a in b["artifacts"] if a.startswith("node pair_")]) == 40 and len(b["records"]) == 11
    assert "research_logs/pr47/c4_20261213_152316/step4a_outer.npz" in b["artifacts"]
    assert all(f.endswith((".py", ".sql")) and not f.startswith(("documentation/", "research_logs/")) for f in b["code"])
    assert {"cascade_workbench/gate.py", "cascade_workbench/contracts.py", "corrected_stage4/inference.py",
            "corrected_cascade/streams.py"} <= set(b["code"])
    text = json.dumps(b)
    assert "HEAD" not in text and "finished" not in text


# =========================================================================== one broken thing at a time, behind digests that match
def bump(by, at=0):
    def change(v):
        flat = v.reshape(-1)
        i = np.flatnonzero(np.isfinite(flat))[at]
        flat[i] = np.nextafter(flat[i], 9) if by is None else flat[i] + by
        return v
    return change


def flip(v):
    v[0] = {"pass1": "pass2", "pass2": "uncertain", "uncertain": "pass1"}[str(v[0])] if v.dtype.kind == "U" else 1 - v[0]
    return v


OUTER, SEALED, SAME = "outer rows against Step 4B", "outer rows against the sealed request", "outer rows against Step 4A, same batch"
CASES = [
    # archive, array, change, unit, the comparison that has to fail
    ("step4b", "opaque.fold1.R.score", bump(2e-9), "outer_1", OUTER), ("step4b", "glass.fold1.features1", bump(None), "outer_1", OUTER),
    ("step4b", "glass.fold1.features3", bump(None), "outer_1", OUTER), ("step4b", "opaque.fold1.history2", bump(1), "outer_1", OUTER),
    ("step4b", "glass.fold1.R.cut", bump(None), "outer_1", OUTER), ("step4b", "glass.fold1.ebm_terms", bump(2e-9), "outer_1", OUTER),
    ("step4b", "opaque.fold1.stage2_decision", flip, "outer_1", OUTER), ("step4b", "opaque.fold1.action", flip, "outer_1", OUTER),
    ("step4b", "glass.fold1.rule", bump(1), "outer_1", OUTER), ("step4a", "opaque.R.score", bump(None), "outer_0", SAME),
    ("step4a", "glass.R.u", bump(None), "outer_0", SAME), ("step4a", "glass.policy.primary.q", bump(None), "outer_0", SAME),
    ("step4a", "opaque.p1", bump(2e-9), "outer_0", SAME), ("step4a", "opaque.route", flip, "outer_0", SAME),
    ("streams", "request/pair_0_1.glass.score_b0/stage1_proba", bump(2e-9), "pair_0_1", "pair_0_1.glass.score_b0"),
    ("streams", "request/pair_0_1.opaque.score_b1/stage3_margin", bump(2e-9), "pair_0_1", "pair_0_1.opaque.score_b1"),
    ("streams", "request/pair_0_1.opaque.score_b1/router_score", bump(2e-9), "pair_0_1", "pair_0_1.opaque.score_b1"),
    ("streams", "request/pair_0_1.opaque.score_b1/stage2_pred", bump(3), "pair_0_1", "pair_0_1.opaque.score_b1"),
    ("streams", "request/outer_2.glass.score_b2/stage3_raw", bump(2e-9), "outer_2", SEALED),
    ("fixture", "opaque.rf_p1", bump(None), "fixture", "serial"), ("fixture", "glass.ebm_terms", bump(None), "fixture", "serial"),
    ("fixture", "glass.stage3_calibrated", bump(None), "fixture", "serial"), ("fixture", "opaque.meta", bump(None), "fixture", "serial"),
    ("step5b", "glass.counts.F.grid.margin", lambda v: v + 1, "policies", "selective counts"),
    ("step5b", "opaque.native", flip, "policies", "native calls and margins"),
    ("step5b", "opaque.conf.margin", bump(2e-9), "policies", "native calls and margins"),
    ("step5b", "y", flip, "population", "common development rows"),
    ("step5b", "fold", lambda v: v[::-1].copy(), "population", "common development rows")]


@pytest.mark.parametrize("archive, name, change, where, block", CASES, ids=[f"{c[0]}-{c[1].rsplit('/', 1)[-1]}-{c[3]}" for c in CASES])
def test_a_stored_value_that_differs_is_reported_by_its_own_comparison(run, monkeypatch, archive, name, change, where, block):
    arm = next((a for a in M.ARMS if a in name), "glass")
    W.rewrite(run, archive, name, change)
    W.install(run, monkeypatch)
    blocks, why = unit(run, arm, where, _kept(run, arm))
    assert block in bad(blocks), (why, bad(blocks))
    f = [f for f in blocks[block]["fields"] if f["status"] == C.FAILED]
    assert f and all(x["reason"] for x in f), "the report names the field and says why"


def _kept(w, arm):
    kept = G._Saved(w.state / "gate" / arm / "outer")
    kept.digests = {k: d for u in (json.loads((w.state / "gate" / arm / "units" / f"outer_{k}.json").read_text()) for k in M.FOLDS)
                    for k, d in u["saved"].items()}
    return kept


@pytest.mark.parametrize("archive, name, where, block", [
    ("step4b", "opaque.fold1.rf_p1", "outer_1", OUTER), ("step4a", "opaque.p1", "outer_0", SAME),
    ("streams", "request/pair_0_1.glass.score_b0/stage3_calibrated", "pair_0_1", "pair_0_1.glass.score_b0")])
def test_a_rounding_difference_in_an_eligible_score_is_measured_and_qualified(run, monkeypatch, archive, name, where, block):
    arm = "opaque" if "opaque" in name else "glass"
    W.rewrite(run, archive, name, bump(None))
    W.install(run, monkeypatch)
    blocks, _ = unit(run, arm, where)
    b = blocks[block]
    f = next(f for f in b["fields"] if f["status"] != C.EXACT)
    assert b["status"] == C.QUALIFIED and not bad(blocks) and (f["differing"], f["digest_equal"]) == (1, False)
    assert 0 < f["largest"] < 1e-15 and len(f["row_ids"]) == 1 and G._verdict(list(blocks.values())) == G.WITHIN


@pytest.mark.parametrize("below, want", [(4e-10, C.QUALIFIED), (3e-9, C.FAILED)])
def test_a_request_flag_may_differ_at_its_cut_and_the_row_is_listed(run, monkeypatch, below, want):
    """The stored score sits on the Stage 1 cut and the recomputed one just below it, so the two flags differ."""
    from corrected_cascade import streams
    name, real = "pair_0_1.glass.score_b0", streams._rescore
    first = int(run.source.seal["streams"][name]["block"])
    for column, value in (("stage1_proba", .3), ("stage1_flag", True)):
        W.rewrite(run, "streams", f"request/{name}/{column}", lambda v, value=value: np.r_[np.array([value], v.dtype), v[1:]])
    W.install(run, monkeypatch)

    def rescored(s, r, p, arm, X):
        out = real(s, r, p, arm, X)
        if np.asarray(run.pop.fold)[run.pop.X.index.get_loc(X.index[0])] == first:
            out["stage1_proba"][0], out["stage1_flag"][0] = .3 - below, False
        return out
    monkeypatch.setattr(streams, "_rescore", rescored)
    f = next(f for f in unit(run, "glass", "pair_0_1")[0][name]["fields"] if f["field"] == "stage1_flag")
    assert f["status"] == want and f["differing"] == 1 and f["at_the_cut"]["cut"] == .3
    assert [r["row"] for r in f["at_the_cut"]["rows"]] == (f["row_ids"] if want == C.QUALIFIED else [])


@pytest.mark.parametrize("change", ["missing", "duplicated", "substituted", "reordered"])
def test_other_rows_never_pass(run, monkeypatch, change):
    def rows(v):
        if change == "reordered":
            v[[0, 1]] = v[[1, 0]]
        elif change == "duplicated":
            v[1] = v[0]
        elif change == "substituted":
            v[0] = run.pop.X.index[np.asarray(run.pop.fold) == 4][-1]
        return v[1:] if change == "missing" else v
    W.rewrite(run, "streams", "request/pair_0_1.opaque.score_b0/rows", rows)
    W.install(run, monkeypatch)
    blocks, why = unit(run, "opaque", "pair_0_1")
    assert "pair_0_1.opaque.score_b0: rows" in bad(blocks) or why, change


def test_refused_rows_are_compared_too(run, monkeypatch):
    W.rewrite(run, "streams", "request/pair_0_1.opaque.score_b0/refused_rows", lambda v: v[:-1])
    W.install(run, monkeypatch)
    blocks, _ = unit(run, "opaque", "pair_0_1")
    assert bad(blocks) == ["pair_0_1.opaque.score_b0: rows"]


@pytest.mark.parametrize("change", ["pool", "receipt", "cut", "base rate", "schema"])
def test_other_identities_fail_where_they_belong(still, monkeypatch, change):
    seal, name = still.source.seal, "pair_0_1.glass.score_b0"
    if change == "pool":
        seal["bundles"]["pair_0_1"]["pool"]["fitting_label_sha256"] = "0" * 64
    elif change == "receipt":
        seal["streams"][name]["producers"]["pair_0_1.lr"] = "0" * 64
    elif change == "cut":
        seal["streams"][name]["cuts"]["stage3"] = .41
    elif change == "base rate":
        seal["streams"][name]["router_base_rate"] = .19
    else:
        columns = still.manifest["systems"]["corrected_glass"]["input"]["schema"]
        columns[:2] = columns[1::-1]
        M.FILE.write_text(M.text(still.manifest), encoding="utf-8")
    monkeypatch.setattr(R, "_preserved", _with(R._preserved, seal))
    blocks, why = unit(still, "glass", "population" if change == "schema" else "pair_0_1")
    want = dict(pool="context", receipt="producers", cut="producers", schema="raw schema").get(change, "producers")
    assert want in bad(blocks), (why, bad(blocks))


def _with(real, seal):
    def preserved(t, stores):
        p = real(t, stores)
        p.seal = seal
        return p
    return preserved


def test_a_producer_fitted_on_other_rows_is_found(still, monkeypatch):
    """The producers of outer_0 in place of pair_0_1's. They were fitted on block 1 as well, which pair_0_1 leaves out and scores."""
    from selective_cascade.model_evidence.replay import Preserved
    real = Preserved.producers
    monkeypatch.setattr(Preserved, "producers", lambda self, context, arm: real(self, "outer_0" if context == "pair_0_1" else context, arm))
    blocks, why = unit(still, "opaque", "pair_0_1")
    assert not why and "fitting references" in bad(blocks) and "pair_0_1.opaque.score_b0" in bad(blocks), why
    f = {f["field"]: f for f in blocks["fitting references"]["fields"]}
    assert all(f[s]["status"] == C.FAILED for s in ("stage1", "router", "stage3")) and int(f["rows outside the context"]["observed"]) > 0


def test_a_trace_differs_only_where_it_may(still):
    sealed = still.source.replay["report"]["glass"]["trace"]
    live = copy.deepcopy(sealed)
    assert [b["status"] for b in P.trace_blocks("glass", sealed, live)][0] == C.EXACT
    live["rules"][1]["segment"] = live["rules"][1]["segment"][::-1]
    b = P.trace_blocks("glass", sealed, live)[0]
    assert b["status"] == C.QUALIFIED and "another order" in b["fields"][0]["reason"]
    assert P.trace_blocks("opaque", dict(sealed), dict(live))[0]["status"] == C.FAILED, "the order is free for GLASS rules only"
    for change in (lambda x: x["rules"].reverse(), lambda x: x["rules"][0].update(confidence=.81), lambda x: x["columns"][0].reverse(),
                   lambda x: x.update(tied_rows=0), lambda x: x.pop("intercept"), lambda x: x["cuts"].__setitem__(0, x["cuts"][0] + 1e-12)):
        broken = copy.deepcopy(sealed)
        change(broken)
        b = P.trace_blocks("glass", sealed, broken)[0]
        assert b["status"] == C.FAILED and b["fields"][0]["reason"].startswith("differs at") and not b["sealed_reader"]["passed"]
    for error, want in ((9e-10, C.QUALIFIED), (0., C.EXACT), (2e-9, C.FAILED)):
        assert P.trace_blocks("glass", sealed, dict(copy.deepcopy(sealed), additive_error=error))[1]["status"] == want


def test_an_additive_reconstruction_beyond_the_tolerance_fails(still, monkeypatch):
    real = W.Additive.decision_function
    monkeypatch.setattr(W.Additive, "decision_function", lambda self, X: real(self, X) + 2e-9)
    blocks, why = unit(still, "glass", "pair_0_1")
    name = "pair_0_1.glass.score_b0: trace"
    assert name in bad(blocks), why
    assert {f["field"] for f in blocks[name]["fields"] if f["status"] == C.FAILED} >= {"ebm_additive"}


@pytest.mark.parametrize("by, want", [(4e-13, C.QUALIFIED), (4e-12, C.FAILED)])
def test_an_operating_point_has_its_own_tolerance(still, by, want):
    still.source.parents["step5b_evaluation"]["arms"]["glass"]["policies"]["native"]["pooled"]["precision"] += by
    blocks, _ = unit(still, "glass", "policies", _kept(still, "glass"))
    assert blocks["native: operating point"]["status"] == want and blocks["native: counts"]["status"] == C.EXACT


def test_the_serial_fixture_runs_one_job_in_memory_and_leaves_the_file(still, monkeypatch):
    from corrected_stage4 import recovery4b as R4
    jobs, real = [], R4.score
    monkeypatch.setattr(R4, "score", lambda model, X, training=False: jobs.append([f.n_jobs for f in R4.forests(model)]) or real(model, X, training))
    before = _files(still.local)
    blocks, why = unit(still, "opaque", "fixture")
    assert not bad(blocks) and not why and len(jobs) == 6 and all(j == [1, 1] for j in jobs)
    assert _files(still.local) == before
    ref = R.load("corrected_opaque", "inference", stores=still.stores)
    assert [f.n_jobs for f in R4.forests(ref.value.bundle)] == [-1, -1], "the stored bundle still asks for every core"


def test_a_batch_that_changes_an_exact_channel_fails(still, monkeypatch):
    """rf_p1 may not depend on the batch, although other scores may move by 1e-9."""
    real = W.Forests.predict_with_proba

    def drifting(self, bins):
        pred, conf, route, rest = real(self, bins)
        if len(bins) == 1:
            self.last_scores_["p1"] = np.nextafter(self.last_scores_["p1"], 1)
        return pred, conf, route, rest
    monkeypatch.setattr(W.Forests, "predict_with_proba", drifting)
    blocks, why = unit(still, "opaque", "fixture")
    assert "batch: singleton" in bad(blocks) and blocks["batch: full"]["status"] == C.EXACT, why


def test_the_sealed_function_has_the_last_word(monkeypatch):
    """If it refuses what the field-level rules accept, or the reverse, the comparison fails and says so."""
    x = {"rows": np.arange(3), "stage1_proba": np.array([.1, .2, .3])}
    assert P.block("b", "outer replay", "outer", x, x)["status"] == C.EXACT
    monkeypatch.setattr(C, "registered", lambda *a, **k: dict(reader="sealed", passed=False, said="it says no"))
    b = P.block("b", "outer replay", "outer", x, x)
    assert b["status"] == C.FAILED and "disagree" in b["note"] and "it says no" in b["note"]
    monkeypatch.setattr(C, "registered", lambda *a, **k: dict(reader="sealed", passed=True, said=""))
    assert P.block("b", "outer replay", "outer", x, dict(x, rows=np.arange(3) + 1))["status"] == C.FAILED


@pytest.mark.parametrize("what", ["registration", "record"])
def test_step_4a_scores_are_reached_only_through_the_pinned_registration(run, what):
    path = run.logs / ("step4b_execution_v1.json" if what == "registration" else f"{W.STAGE4_RUN}/step4a_scores.json")
    path.write_text(path.read_text().replace("fixture", "Fixture", 1) if what == "registration" else path.read_text() + " ", encoding="utf-8")
    with pytest.raises(M.ManifestError):
        P.step4a(R._trust())
    assert state(run)["state"] == G.STALE


# =========================================================================== nothing that is owed can vanish
def test_what_is_owed_and_absent_is_missing(still):
    t = R._trust()
    owed = P.obligations(t, "glass")["population"]
    blocks = P.run(t, still.stores, "glass", "population", None)
    assert all(b["status"] == C.EXACT for b in P.settle(owed, blocks))
    short = P.settle(owed, blocks[1:])
    assert [b["status"] for b in short if b["block"] == "training population"] == [C.MISSING] and G._verdict(short) == G.INCOMPLETE
    more = P.settle(owed, [*blocks, dict(blocks[0], block="something else")])
    assert more[-1]["status"] == C.FAILED and "not a registered comparison" in more[-1]["note"]


@pytest.mark.parametrize("change, says", [
    (lambda b: b["fields"].pop(), "not the registered ones"), (lambda b: b.update(rows=5), "registered"),
    (lambda b: b["fields"][0].update(expected_digest="0" * 64), "another array"), (lambda b: b.update(comparison="outer"), "comparison differs"),
    (lambda b: b.update(decides=False), "decides differs")])
def test_a_comparison_that_covers_less_than_it_owes_fails(still, change, says):
    t = R._trust()
    owed, blocks = P.obligations(t, "glass")["population"], P.run(t, still.stores, "glass", "population", None)
    b = next(b for b in blocks if b["block"] == "common development rows")
    change(b)
    found = next(b for b in P.settle(owed, blocks) if b["block"] == "common development rows")
    assert found["status"] == C.FAILED and says in found["note"]


# =========================================================================== the state, and every trigger that makes it stale
def test_a_passed_gate_permits_everything_and_says_so(still):
    for arm in M.ARMS:
        s = state(still, arm)
        assert (s["state"], s["reasons"], s["permits"]) == (G.PASSED, [], list(G.PURPOSES))
    assert G.require("glass", G.COMPARISON, stores=still.stores, root=still.state)["result"] == state(still)["result"]


def _set(path, value):
    def change(w):
        at = w.now
        for k in path[:-1]:
            at = at[k]
        at[path[-1]] = value
    return change


def _patch(obj, name, value):
    return lambda w: w.patch.setattr(obj, name, value)


def _code(file, digest):
    real = G.code
    return lambda w: w.patch.setattr(G, "code", lambda files=None: {**real(files), file: digest})


def _worker(name, value):
    from corrected_cascade import execution as EX
    return lambda w: w.patch.setattr(EX, "WORKER_ENV", {**EX.WORKER_ENV, name: value})


def _record(where, key="content_sha256"):
    def change(w):
        at = w.source
        for k in where:
            at = at[k] if isinstance(at, dict) else getattr(at, k)
        at[key] = "0" * 64 if key == "content_sha256" else 99
    return change


def _artifact(name):
    def change(w):
        a = next(a for a in w.manifest["systems"]["corrected_glass"]["artifacts"] if a["name"] == name)
        (w.root / a["path"]).write_bytes((w.root / a["path"]).read_bytes() + b" ")
    return change


def _reregistered(w):
    """Another bundle, stated by the manifest: the bytes match, but it is not the bundle that was reproduced."""
    _artifact("bundle")(w)
    from cascade_workbench.tests import world
    world.register(w, "corrected_glass", "bundle", w.local / "glass.joblib")


def _node(w):
    path = w.logs / w.checkpoints["pair_1_2.lr"]["directory"] / "outputs" / "stage.joblib"
    path.write_bytes(path.read_bytes() + b" ")


def _receipt(w):
    path = w.store.receipt_path("pair_1_2.pool")
    path.write_bytes(path.read_bytes() + b" ")


def _population(key):
    def change(w):
        w.manifest["populations"]["training"]["identity"][key] = "0" * 64
        w.pop.identity[key] = "0" * 64
    return change


def _csv(w):
    w.csv.write_bytes(w.csv.read_bytes().replace(b"row", b"Row", 1))


TRIGGERS = {
    "contract version": (_patch(C, "VERSION", "9.0.0"), "contract.version"),
    "contract rule": (_patch(C, "AGGREGATE", 1e-9), "contract.sha256"),
    "obligations": (lambda w: w.source.seal["streams"].pop("pair_0_1.glass.score_b0"), "obligations"),
    "manifest": (lambda w: w.manifest.update(content_sha256="0" * 64), "manifest"),
    "artifact bytes": (_artifact("bundle"), "changed artifact"), "sealed streams": (_artifact("sealed streams"), "changed artifact"),
    "another registered artifact": (_reregistered, "artifacts."), "pair producer bytes": (_node, "changed artifact"),
    "node receipt": (_receipt, "changed artifact"),
    "stream seal record": (_record(("seal",)), "records.step3b_streams"),
    "Step 4A locks": (_record(("parents", "step4a_locks")), "records.step4a_locks"),
    "Step 4B record": (_record(("step4b", "outer")), "records.step4b_outer"), "fixture record": (_record(("replay",)), "records.step4br_replay"),
    "handoff record": (_record(("handoff",)), "records.step4br_handoff"),
    "Step 5B locks": (_record(("parents", "step5b_locks")), "records.step5b_locks"),
    "Step 5B evaluation": (_record(("parents", "step5b_evaluation")), "records.step5b_evaluation"),
    "decision contract": (_record(("contract",), "fixture"), "registrations.decision_contract"),
    "comparison amendment": (_record(("amendment",), "fixture"), "registrations.comparison_amendment"),
    "recovery registration": (_record(("recovery",), "fixture"), "registrations.step4b_recovery"),
    "parent receipt": (lambda w: w.source.seal["nodes"]["pair_0_1.lr"].update(receipt_sha256="0" * 64), "artifacts.node pair_0_1.lr"),
    "population rows": (_population("rows_sha256"), "population.rows_sha256"),
    "partition": (_population("blocks_fingerprint"), "population.blocks_fingerprint"), "raw table": (_csv, "population.raw_table"),
    "row order": (lambda w: w.manifest["populations"]["common_development"]["digests"].update(rows="0" * 64), "population.development.rows"),
    "scoring code": (_code("corrected_stage4/inference.py", "0" * 64), "code.corrected_stage4/inference.py"),
    "authentication code": (_code("cascade_workbench/reference.py", "0" * 64), "code.cascade_workbench/reference.py"),
    "gate code": (_code("cascade_workbench/gate.py", "0" * 64), "code.cascade_workbench/gate.py"),
    "code file gone": (_code("corrected_cascade/streams.py", None), "code.corrected_cascade/streams.py"),
    "Python": (_set(("python",), "3.99.0"), "environment.python"), "operating system": (_set(("os",), "Other"), "environment.os"),
    "platform": (_set(("platform",), "Other-1"), "environment.platform"),
    "architecture": (_set(("architecture",), "other"), "environment.architecture"),
    "processor": (_set(("processor",), "other"), "environment.processor"), "machine": (_set(("machine",), "0" * 64), "another machine"),
    **{f"package {p}": (_set(("packages", p), "0.0.1"), f"environment.packages.{p}") for p in (
        "numpy", "scikit-learn", "xgboost", "interpret", "threadpoolctl")},
    "package missing": (_set(("packages", "scipy"), None), "environment.packages.scipy"),
    "thread caps": (_worker("OMP_NUM_THREADS", "2"), "execution.registered.OMP_NUM_THREADS"),
    "hash seed": (_worker("PYTHONHASHSEED", "1"), "execution.registered.PYTHONHASHSEED"),
    "another execution setting": (_worker("NEW_SETTING", "1"), "execution.registered.NEW_SETTING")}


ON_DISK = ("artifact bytes", "sealed streams", "another registered artifact", "pair producer bytes", "node receipt", "raw table")


@pytest.mark.parametrize("trigger", TRIGGERS)
def test_each_trigger_makes_a_passed_gate_stale(request, monkeypatch, trigger):
    change, says = TRIGGERS[trigger]
    run = request.getfixturevalue("run" if trigger in ON_DISK else "still")
    run.patch = monkeypatch
    assert state(run)["state"] == G.PASSED
    run.pop = copy.copy(run.pop)
    object.__setattr__(run.pop, "identity", dict(run.pop.identity))
    monkeypatch.setattr("corrected_cascade.execution.training_population", lambda: run.pop)
    change(run)
    monkeypatch.setattr(M, "_derive", lambda sources: run.manifest)
    M.FILE.write_text(M.text(run.manifest), encoding="utf-8")
    s = state(run)
    assert s["state"] == G.STALE and any(says in x for x in s["reasons"]), s["reasons"][:4]
    assert s["permits"] == [G.INSPECT, G.DIAGNOSE]
    for purpose in (G.EVIDENCE, G.CLAIM, G.COMPARISON):
        with pytest.raises(G.GateError, match="stale"):
            G.require("glass", purpose, stores=run.stores, root=run.state)


def test_documents_figures_new_experiments_and_time_do_not_matter(run, monkeypatch):
    for name in ("documentation/research_roadmap.md", "research_logs/figures/new.png", "research_logs/pr49_later/experiment.json", "README.md",
                 "cascade_workbench/experiments/new_experiment.py"):
        path = run.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("anything", encoding="utf-8")
    monkeypatch.setattr(G, "_now", lambda: "2031-01-01T00:00:00+00:00")
    assert state(run)["state"] == G.PASSED


def test_a_record_that_no_longer_authenticates_is_never_a_pass(still, monkeypatch):
    def broken():
        raise M.ManifestError("a sealed record or registration does not authenticate")
    monkeypatch.setattr(M, "sources", broken)
    s = state(still)
    assert s["state"] == G.STALE and "no longer authenticate" in s["reasons"][0]


def test_after_a_pass_every_load_still_checks_the_bytes(run):
    assert state(run)["state"] == G.PASSED
    path = run.local / "glass.joblib"
    path.write_bytes(path.read_bytes()[:-1] + b"x")
    with pytest.raises(R.AuthenticationError, match="SHA-256"):
        R.load("corrected_glass", "inference", stores=run.stores)
    assert state(run)["state"] == G.STALE and state(run, "opaque")["state"] == G.PASSED


def test_an_artifact_that_is_gone_leaves_the_gate_incomplete(run):
    run.policies.unlink()
    s = state(run)
    assert s["state"] == G.INCOMPLETE and "step5b_arrays.npz" in s["reasons"][0] and G.CLAIM not in s["permits"]


# =========================================================================== records that cannot be used
def _current(w, arm="glass"):
    here = w.state / "gate" / arm
    pointer = json.loads((here / "current.json").read_text())
    return here, here / "results" / f"{pointer['result']}.json"


def _edit(w, change, again):
    """Edit the result; ``again``: with its digest, name and pointer made to match, as a careful hand would."""
    here, path = _current(w)
    body = json.loads(path.read_text())
    change(body)
    if again:
        path.unlink()
        body["content_sha256"] = G._digest(body)
        path = here / "results" / f"{body['content_sha256']}.json"
        G._write(here / "current.json", dict(format=G.RESULT + "#current", arm="glass", result=body["content_sha256"]))
    path.write_text(json.dumps(body), encoding="utf-8")


def _block(body, unit, name):
    return next(b for b in body["units"][unit]["blocks"] if b["block"] == name)


EDITS = {
    "a failed run called passed": lambda b: (_block(b, "outer_1", OUTER).update(status=C.FAILED), None),
    "fields made exact": lambda b: _block(b, "pair_0_1", "pair_0_1.glass.score_b0")["fields"][0].update(differing=4),
    "a wide tolerance": lambda b: _block(b, "pair_0_1", "pair_0_1.glass.score_b0")["fields"][6].update(
        tolerance=1., largest=.5, differing=1, status=C.QUALIFIED),
    "a digest exchanged": lambda b: _block(b, "outer_1", OUTER)["fields"][3].update(expected_digest="0" * 64, observed_digest="0" * 64),
    "a comparison removed": lambda b: b["units"]["outer_1"]["blocks"].pop(), "a unit removed": lambda b: b["units"].pop("fixture"),
    "a field removed": lambda b: _block(b, "fixture", "serial")["fields"].pop(),
    "a comparison repeated": lambda b: b["units"]["outer_1"]["blocks"].append(b["units"]["outer_1"]["blocks"][0]),
    "a fit forgotten": lambda b: b.update(fits=dict(lr_fits=1)), "a stop forgotten": lambda b: b.update(stopped=["the store changed"]),
    "malformed": lambda b: b["units"]["outer_1"].pop("blocks"), "another arm": lambda b: b.update(arm="opaque")}


@pytest.mark.parametrize("again", [False, True], ids=["as is", "digest made to match"])
@pytest.mark.parametrize("edit", EDITS)
def test_an_edited_result_is_not_used(still, edit, again):
    _edit(still, EDITS[edit], again)
    s = state(still)
    assert s["state"] == G.INCOMPLETE and s["reasons"][0].startswith("no usable result") and G.EVIDENCE not in s["permits"], s["reasons"]
    assert ("altered" in s["reasons"][0]) == (not again)


@pytest.mark.parametrize("damage", ["no pointer", "no result", "not json", "half a file", "another format", "a pointer elsewhere", "a renamed result"])
def test_a_missing_or_malformed_record_is_no_result(still, damage):
    here, path = _current(still)
    if damage == "no pointer":
        (here / "current.json").unlink()
    elif damage == "no result":
        path.unlink()
    elif damage == "not json":
        path.write_text("passed", encoding="utf-8")
    elif damage == "half a file":
        path.write_text(path.read_text()[:4000], encoding="utf-8")
    elif damage == "a renamed result":
        path.rename(path.with_name("0" * 64 + ".json"))
        G._write(here / "current.json", dict(format=G.RESULT + "#current", arm="glass", result="0" * 64))
    elif damage == "another format":
        _edit(still, lambda b: b.update(format="pr49.reproduction_gate/0"), True)
    else:
        G._write(here / "current.json", dict(format=G.RESULT + "#current", arm="glass", result="../../" + path.stem))
    s = state(still)
    assert s["state"] == G.INCOMPLETE and s["permits"] == [G.INSPECT, G.DIAGNOSE]


def test_the_result_of_one_arm_says_nothing_about_the_other(still):
    shutil.rmtree(still.state / "gate" / "opaque")
    shutil.copytree(still.state / "gate" / "glass", still.state / "gate" / "opaque")
    assert state(still, "opaque")["state"] == G.INCOMPLETE and state(still)["state"] == G.PASSED
    with pytest.raises(G.GateError, match="not 'pr46_glass_b'"):
        G.state("pr46_glass_b", root=still.state)


# =========================================================================== what each state permits, and receipts
@pytest.mark.parametrize("value", G.STATES)
def test_what_each_state_permits(still, monkeypatch, value):
    monkeypatch.setattr(G, "state", lambda arm, **k: dict(state=value, reasons=["why"], process_settings=[]))
    for purpose in G.PURPOSES:
        if purpose in (G.INSPECT, G.DIAGNOSE) or value in PASSES:
            assert G.require("glass", purpose)["state"] == value
        else:
            with pytest.raises(G.GateError, match=f"{purpose} is blocked, the reproduction gate is {value}"):
                G.require("glass", purpose)
    with pytest.raises(G.GateError):
        G.permits(value, "publish")
    with pytest.raises(G.GateError):
        G.permits("nearly passed", G.CLAIM)


def receipt(w):
    return G.receipt("glass", stores=w.stores, root=w.state)


def test_evidence_made_under_a_pass_stays_accepted_and_new_evidence_needs_a_new_pass(still):
    r = receipt(still)
    assert r["state"] == G.PASSED and G.accepted(r, root=still.state)[0]
    still.now["packages"]["numpy"] = "0.0.1"
    assert G.accepted(r, root=still.state)[0], "it ran under a gate that had passed"
    later = receipt(still)
    assert later["state"] == G.STALE and not G.accepted(later, root=still.state)[0]


def test_a_later_pass_does_not_upgrade_earlier_evidence(still):
    here, _ = _current(still)
    pointer = (here / "current.json").read_text()
    (here / "current.json").unlink()
    early = receipt(still)
    (here / "current.json").write_text(pointer)
    assert receipt(still)["state"] == G.PASSED
    ok, why = G.accepted(early, root=still.state)
    assert not ok and "A later pass does not change that" in why
    for change in (dict(state=G.PASSED), dict(state=G.PASSED, result=json.loads(pointer)["result"])):
        assert not G.accepted(dict(early, **change), root=still.state)[0], "an edited receipt"


def test_a_receipt_needs_its_result_its_machine_and_the_registered_settings(still, monkeypatch):
    r = receipt(still)
    again = lambda **change: (lambda b: dict(b, content_sha256=G._digest(b)))({**{k: v for k, v in r.items() if k != "content_sha256"}, **change})
    assert G.accepted(again(), root=still.state)[0]
    assert "another machine" in G.accepted(again(machine="0" * 64), root=still.state)[1]
    loose = again(settings_not_in_effect=["OMP_NUM_THREADS is not set"])
    assert "execution settings" in G.accepted(loose, root=still.state)[1]
    assert G.accepted(dict(loose, settings_not_in_effect=[]), root=still.state) == (False, "the receipt is not authentic")
    assert not G.accepted(again(state=G.WITHIN), root=still.state)[0] and not G.accepted(again(result="0" * 64), root=still.state)[0]
    _, path = _current(still)
    path.unlink()
    assert not G.accepted(r, root=still.state)[0]
    assert G.accepted({}, root=still.state) == (False, "the receipt is not authentic")


def test_new_evidence_needs_the_registered_settings_in_its_own_process(still):
    still.now["settings"].update(native_threads=8, hash_seed_zero=False)
    assert G.require("glass", G.CLAIM, stores=still.stores, root=still.state)["state"] == G.PASSED, "reading a result does not need them"
    with pytest.raises(G.GateError, match="from the start of the process"):
        G.require("glass", G.EVIDENCE, stores=still.stores, root=still.state)
    assert not G.accepted(receipt(still), root=still.state)[0]


# =========================================================================== running
def go(w, arm="glass", **more):
    out = []
    body = G.reproduce(arm, stores=w.stores, root=w.state, say=lambda *a, **k: out.append(" ".join(map(str, a))), **more)
    return body, out


def test_an_interrupted_run_leaves_no_result_and_goes_on_where_it_stopped(still, monkeypatch):
    real, done = P.run, []

    def stops(t, stores, arm, unit, kept):
        if unit == "pair_1_3":
            raise KeyboardInterrupt
        return real(t, stores, arm, unit, kept)
    monkeypatch.setattr(P, "run", stops)
    with pytest.raises(KeyboardInterrupt):
        go(still, fresh=True)
    s = state(still)
    assert s["state"] == G.INCOMPLETE and "units of an unfinished run are kept" in s["reasons"][0]
    assert "KeyboardInterrupt" in (still.state / "gate" / "glass" / "progress.jsonl").read_text().splitlines()[-1]
    monkeypatch.setattr(P, "run", lambda t, stores, arm, unit, kept: done.append(unit) or real(t, stores, arm, unit, kept))
    body, out = go(still)
    assert body["verdict"] == G.PASSED and state(still)["state"] == G.PASSED
    assert "pair_1_3" not in done or sum("kept from an earlier run" in line for line in out) >= 6


def test_a_kept_unit_is_used_only_if_everything_behind_it_is_the_same(still):
    t = R._trust()
    owed, here = P.obligations(t, "glass"), still.state / "gate" / "glass"
    bound, kept = G.binding(t, "glass", still.now, {}), G._Saved(here / "outer")
    use = lambda unit, bound=bound: G._reusable(here / "units" / f"{unit}.json", bound, owed[unit], kept, unit) is not None
    assert use("population") and use("outer_0")
    assert not use("population", dict(bound, manifest="other")) and not use("policies"), "the policies need the scores of all five folds"
    (here / "outer" / "outer_1.npz").write_bytes(b"other scores")
    assert not use("outer_1")
    path = here / "units" / "pair_0_1.json"
    u = json.loads(path.read_text())
    G._write(path, dict(u, blocks=[dict(b, status=C.FAILED) for b in u["blocks"]]))
    assert not use("pair_0_1"), "a unit that failed runs again"
    G._write(path, dict(u, binding=dict(u["binding"], code={**u["binding"]["code"], "cascade_workbench/gate.py": "0" * 64})))
    assert not use("pair_0_1")
    path.write_text(path.read_text().replace("pair_0_1", "pair_0_2"))
    assert not use("pair_0_1")


def test_a_missing_file_leaves_the_rest_reproduced_and_the_result_incomplete(run):
    gone = run.logs / run.checkpoints["pair_2_4.rf_router"]["directory"] / "outputs"
    shutil.rmtree(gone.parent)
    body, _ = go(run, "opaque")
    assert body["verdict"] == G.INCOMPLETE and not body["summary"]["problems"], "every unit was kept, and a file it needs is gone"
    body, out = go(run, "opaque", fresh=True)
    assert body["verdict"] == G.INCOMPLETE and {p["unit"] for p in body["summary"]["problems"]} == {"pair_2_4"}
    assert state(run, "opaque")["state"] == G.INCOMPLETE and any("pair_2_4.rf_router" in line for line in out)


def test_an_altered_file_fails_the_run_and_no_kept_unit_is_used(run):
    _node(run)
    body, out = go(run)
    assert body["verdict"] == G.FAILED and not any("kept from" in line for line in out)
    assert any(line.startswith("  CHANGED: pair_1_2.lr") for line in out)
    assert {p["unit"] for p in body["summary"]["problems"]} == {"pair_1_2"}


@pytest.mark.parametrize("what", ["file", "record", "fit"])
def test_what_changes_during_a_run_stops_its_result(run, monkeypatch, what):
    from corrected_cascade import execution as EX
    real = P.run

    def changes(t, stores, arm, unit, kept):
        out = real(t, stores, arm, unit, kept)
        if unit == "fixture":
            if what == "file":
                _node(run)
            elif what == "record":
                run.source.contract["fixture"] = 7
        return out
    if what == "fit":
        class Meter(EX.Meter):
            def __exit__(self, *a):
                self.calls["lr_fits"] = 1
                return super().__exit__(*a)
        monkeypatch.setattr(EX, "Meter", Meter)
    (run.state / "gate" / "glass" / "units" / "fixture.json").unlink()
    monkeypatch.setattr(P, "run", changes)
    body, _ = go(run)
    assert body["verdict"] == G.FAILED and bool(body["fits"]) == (what == "fit") and bool(body["stopped"]) == (what != "fit")
    assert not G.permits(state(run)["state"], G.EVIDENCE)


def test_two_runs_cannot_share_a_folder(still):
    with G._exclusive(still.state / "gate" / "glass" / "run.lock"):
        with pytest.raises(G.GateError, match="another gate run"):
            go(still)
    assert state(still)["state"] == G.PASSED, "the refused still touched nothing"


def test_a_process_without_the_registered_settings_cannot_run_the_gate(still):
    still.now["settings"]["native_threads"] = 4
    with pytest.raises(M.ManifestError, match="does not have the registered execution settings"):
        go(still)
    assert state(still)["state"] == G.PASSED


def test_the_command_starts_a_worker_with_the_registered_settings_and_reports_a_missing_store(tmp_path, capfd):
    """The real command on the real records. The accepted artifacts are not needed for this: without them the result is incomplete."""
    from cascade_workbench.__main__ import main
    (tmp_path / "an empty store").mkdir()
    assert main(["gate", "run", "opaque", "--store", str(tmp_path / "an empty store"), "--state", str(tmp_path / "state")]) == 2
    out = capfd.readouterr().out
    assert "in effect: 1 native thread(s), 1 joblib job(s), hash seed 0" in out and "not in effect" not in out
    assert "opaque: MISSING OR INCOMPLETE" in out
    assert main(["gate", "status", "opaque", "--store", str(tmp_path / "an empty store"), "--state", str(tmp_path / "state"),
                 "--out", str(tmp_path / "status.json")]) == 2
    assert json.loads((tmp_path / "status.json").read_text())[0]["state"] == G.INCOMPLETE
    assert main(["gate", "status", "both"]) == 1


def test_exit_codes():
    states = [G.PASSED, G.WITHIN], [G.PASSED, G.FAILED], [G.STALE], [G.PASSED, G.INCOMPLETE], [G.INCOMPLETE, G.FAILED]
    assert [G.exit_code(s) for s in states] == [0, 1, 1, 2, 1]
