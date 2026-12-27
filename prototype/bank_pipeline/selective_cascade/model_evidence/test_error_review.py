"""The GLASS error review and the verification record on synthetic rows: exact tallies, no finding on calibrated scores,
a planted leftover error found, one that lives in a single fold not found, and a record that never hides a failure."""
import json

import numpy as np
import pytest

from selective_cascade import contract as K
from selective_cascade.model_evidence import __main__ as M
from selective_cascade.model_evidence import dependencies as D
from selective_cascade.model_evidence import error_review as E
from selective_cascade.model_evidence import report as P

CODES = dict(abstain=0, filter_positive=1, filter_negative=2)


def _world(n=20000, seed=0, lift=0.0, folds=D.FOLDS, issued=0):
    """Calibrated rows; ``lift`` raises the subscription rate of the rows whose first LR feature is 1, in ``folds``."""
    rng = np.random.default_rng(seed)
    fold = np.repeat(D.FOLDS, n // 5)
    f1 = np.column_stack([rng.integers(0, 2, n), rng.random((n, 2))]).astype(float)
    f3 = np.column_stack([rng.integers(0, 3, n) if i in (6, 9, 10) else rng.random(n) for i in range(13)]).astype(float)
    p = np.where(rng.random(n) < .3, rng.uniform(.3, .6, n), rng.uniform(.02, .08, n))
    action = np.where(p > .2, 1, np.where(p < .06, 0, -1))
    rate = p + lift * (f1[:, 0] == 1) * np.isin(fold, list(folds)) * (action == issued)
    y = (rng.random(n) < rate).astype(int)
    path = np.where(action == 1, 1, np.where(action == 0, 2, 0))
    return dict(y=y, p=p, lr_p=rng.random(n), lr_flag=rng.random(n) > .5, action=action, path=path, fold=fold,
                codes=CODES, lr_features=f1, ebm_features=f3)


def test_the_tally_counts_errors_against_their_expectation():
    y, p = np.array([1, 0, 0, 1, 0]), np.array([.8, .6, .1, .2, .3])
    t = E.tally(y, p, np.array([True, True, False, False, False]), 1)
    assert (t["rows"], t["observed"]) == (2, 1) and t["expected"] == pytest.approx(.6)
    assert t["z"] == pytest.approx((1 - .6) / (.8 * .2 + .6 * .4) ** .5)
    t = E.tally(y, p, np.array([False, False, True, True, True]), 0)
    assert t["observed"] == 1 and t["expected"] == pytest.approx(.6)
    assert E.tally(y, p, np.zeros(5, bool), 1) == dict(rows=0, observed=0, expected=0.0, ratio=None, z=None)


def test_calibrated_scores_support_no_change_and_every_axis_is_tested():
    r = E.review(**_world())
    assert not r["supports_contribution_change"] and r["axes"]["tests"] == 2 * (3 + 13 + 2)
    assert r["axes"]["level"] == pytest.approx(.05 / 36)
    assert abs(r["classes"]["issued positive"]["pooled"]["z"]) < 3 and set(r["paths"]) == set(CODES)
    q = r["paths"]["filter_negative"]
    assert q["pooled"]["rows"] == q["lr_positive"]["pooled"]["rows"] + q["lr_negative"]["pooled"]["rows"]


def test_the_score_bands_split_each_class_without_losing_a_row():
    w = _world(5000)
    r = E.review(**w)
    for name, score in (("EBM probability", w["p"]), ("LR probability", w["lr_p"])):
        for label, c in (("issued positive", 1), ("issued negative", 0)):
            groups, whole, mine = r["scores"][name][label], r["classes"][label]["pooled"], score[w["action"] == c]
            assert len(groups) == E.GROUPS and [sum(g[k] for g in groups) for k in ("rows", "observed")] == [
                whole["rows"], whole["observed"]]
            assert sum(g["expected"] for g in groups) == pytest.approx(whole["expected"])
            assert (groups[0]["low"], groups[-1]["high"]) == (mine.min(), mine.max())


def test_a_leftover_error_along_one_axis_is_found_on_that_axis_only():
    r = E.review(**_world(lift=.03))
    assert r["supports_contribution_change"]
    assert r["axes"]["passing"] == [dict(axis="LR cellular_downturn", issued=0)]
    hit = r["axes"]["smallest"]
    assert hit["same_sign"] >= 4 and hit["deviant"]["rows"] > 0


def test_a_strong_error_in_a_single_fold_does_not_pass_the_fold_rule():
    r = E.review(**_world(lift=.12, folds=(2,)))
    t = next(t for t in r["axes"]["all"] if t["axis"] == "LR cellular_downturn" and t["issued"] == 0)
    assert t["p_value"] <= r["axes"]["level"] and t["same_sign"] < 4 and not r["supports_contribution_change"]


def test_an_overall_excess_is_not_mistaken_for_an_axis():
    w = _world(seed=4)
    w["y"] = np.where((w["action"] == 0) & (np.random.default_rng(1).random(len(w["y"])) < .03), 1, w["y"])
    r = E.review(**w)
    assert r["classes"]["issued negative"]["pooled"]["z"] > 4 and not r["axes"]["passing"]


def test_a_constant_axis_and_wrong_feature_counts():
    w = _world(2000)
    one = E.axis_test(w["y"], w["p"], w["action"] == 0, 0, w["fold"], (np.ones(2000),))
    assert one == dict(groups=1, statistic=0.0, p_value=1.0, deviant=None, same_sign=0)
    with pytest.raises(K.ContractError, match="feature counts"):
        E.axes(w["lr_features"][:, :2], w["ebm_features"])


def test_the_producers_features_are_aligned_by_row(tmp_path):
    rng, n = np.random.default_rng(0), 50
    rows, fold = rng.permutation(1000)[:n], np.repeat(D.FOLDS, n // 5)
    f1, f3 = rng.random((n, 3)), rng.random((n, 13))
    for k in D.FOLDS:
        at = rng.permutation(np.flatnonzero(fold == k))                      # the replay keeps its own row order
        pre = f"outer_{k}.glass.score_b{k}/"
        np.savez(tmp_path / f"outer_{k}.npz", **{pre + "rows": rows[at], pre + "lr_features": f1[at],
                                                 pre + "ebm_features": f3[at]})
    a, b = E.producer_features(tmp_path, rows, fold)
    assert np.array_equal(a, f1) and np.array_equal(b, f3)
    with pytest.raises(K.ContractError, match="replayed rows differ"):
        E.producer_features(tmp_path, rows + 1, fold)


# --------------------------------------------------------------------------- the verification record
def _check(**extra):
    return dict(dict(rows=10, max=1e-16, nonzero=4, above_rounding=0, mismatched=0, requests=25, failed=[]), **extra)


def _evidence(folder, **change):
    """The smallest evidence folder the record needs, every check passing."""
    q = {"0.5": 0.0, "0.9": 1e-16, "0.99": 1e-16, "0.999": 1e-16}
    names = [k for k, _ in P.CHECKS]
    flag = dict(rows=10, mismatched=0, requests=25, failed=[])
    one = dict(request="outer_0.glass.score_b0", rows=10, ebm=dict(interactions=0, distinct=dict(raw=9, calibrated=3)),
               calibrated=dict(mismatched=0, mismatched_rows=[]),
               checks={k: dict(max=1e-16, quantiles=q, mismatched=0, mismatched_rows=[]) for k in names[:-1]})
    fold = dict(requests=5, traced=5, rows=50, passed=True, main_effects_shared=True, interactions={},
                intercepts=dict(fitting=[.1, .1, .1, .1], outer=.1))
    zero = dict(stage1_proba=0.0, stage2_confidence=0.0, stage3_raw=0.0, stage3_calibrated=0.0, stage3_margin=0.0)
    same = dict(stage1_flag=0, stage3_flag=0, stage2_decision=0, stage2_pred=0)
    arm = dict(requests=25, rows=100, passed=25, max_abs_diff=zero, mismatches=same)
    env = dict(os="Windows", python="3.14.3", packages={"numpy": "2", "interpret": "0", "scikit-learn": "1", "xgboost": "3"})
    review = E.review(**_world(3000))
    ev = {
        "dependencies.json": dict(fits=0, arrays=dict(arrays=3543, records=147)),
        "node_store.json": dict(run_id="r", seal_content_sha256="0" * 64, sealed_nodes=242, passed=True, failing={},
                                verified=dict(nodes=242, files=300, bytes=10 ** 9),
                                kinds=dict(lr=dict(nodes=16, files=32, bytes=10 ** 6))),
        "replay/replay.json": dict(identity=dict(environment=env), replay=dict(glass=arm, opaque=arm), failed_requests=[],
                                   contributions={k: flag if k.endswith("flag") else _check() for k in names},
                                   coverage=dict(needed=25, traced=25, producers=15, main_effects=True, interactions=False,
                                                 folds={str(k): fold for k in D.FOLDS}), fits={}, requests=[one],
                                   contexts=15, stored_outer_traces={
                                       str(k): dict(ebm_terms=dict(max=0.0, differing_rows=0, passed=True)) for k in D.FOLDS},
                                   seconds=300.0),
        "errors.json": dict(rows=3000, reference="GLASS-A0", policies={"GLASS-A0": review}),
        "glass_a0_verify.json": dict(verified=dict(locks="infeasible", outer="reproduced", evaluation="reproduced"),
                                     environment_matches=True),
        "opaque_verify.json": dict(verified={"OPAQUE-B0": dict(locks="locked", outer="reproduced"),
                                             "OPAQUE-A0": dict(locks="locked", outer="reproduced"),
                                             "evaluation": "reproduced"}, environment_matches=True)}
    for path, edit in change.items():
        edit(ev[path])
    for name, body in ev.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        M._write(folder / name, body)
    return folder


def test_a_passing_run_renders_a_complete_record(tmp_path):
    out = tmp_path / "record.md"
    s = P.write(_evidence(tmp_path / "run"), out)
    data = out.read_bytes()
    text = data.decode("utf-8")
    assert s["passed"] and s["failed"] == [] and b"\r" not in data and text.endswith("|\n")
    assert "Outcome: every check passed" in text and "242 of 242 nodes" in text and "Affected rows: none." in text
    assert P.write(tmp_path / "run", out)["sha256"] == s["sha256"]                       # the same files, the same record


@pytest.mark.parametrize("name, edit, says", [
    ("node_store.json", lambda b: b.update(passed=False, failing={"pair_0_1.lr": "altered"}), "pair_0_1.lr: altered"),
    ("replay/replay.json", lambda b: b.update(failed_requests=["pair_0_1.opaque.score_b0"]), "NOT every check passed"),
    ("replay/replay.json", lambda b: b["contributions"].update(ebm_raw=_check(mismatched=1, failed=["x"])),
     "1 mismatched rows"),
    ("replay/replay.json", lambda b: b.update(fits=dict(ebm_fits=1)), "Fits: 1."),
    ("replay/replay.json", lambda b: b["coverage"].update(traced=24), "24 of 25 requests"),
    ("replay/replay.json", lambda b: b["stored_outer_traces"]["3"]["ebm_terms"].update(max=1e-3, passed=False),
     "largest difference 1.0e-03"),
    ("replay/replay.json", lambda b: b["stored_outer_traces"].pop("3"), "4 folds"),
    ("errors.json", lambda b: b["policies"]["GLASS-A0"].update(supports_contribution_change=True), "**no**"),
    ("opaque_verify.json", lambda b: b["verified"]["OPAQUE-A0"].update(outer="absent"), "NOT reproduced"),
    ("glass_a0_verify.json", lambda b: b["verified"].pop("evaluation"), "NOT reproduced")])
def test_a_failed_check_is_stated_and_fails_the_record(tmp_path, name, edit, says):
    out = tmp_path / "record.md"
    s = P.write(_evidence(tmp_path / "run", **{name: edit}), out)
    text = out.read_text(encoding="utf-8")
    assert not s["passed"] and len(s["failed"]) == 1 and "NOT every check passed" in text and says in text


def test_a_missing_evidence_file_writes_no_record(tmp_path):
    _evidence(tmp_path / "run")
    (tmp_path / "run" / "errors.json").unlink()
    with pytest.raises(K.ContractError, match="lacks"):
        P.write(tmp_path / "run", tmp_path / "record.md")
    assert not (tmp_path / "record.md").exists()


def test_the_dependency_command_reads_only(capsys):
    before = {p: p.stat().st_mtime_ns for p in K.ROOT.rglob("*.json")}
    assert M.main(["dependencies"]) == 0
    assert json.loads(capsys.readouterr().out)["endpoint_defined"] == ["OPAQUE-A0", "OPAQUE-B0", "R-1"]
    assert before == {p: p.stat().st_mtime_ns for p in K.ROOT.rglob("*.json")}
