"""The Commit 5 calculations against brute force, and the whole record and report on a synthetic population that has the
committed fold counts of every policy and comparator (the row-level arrays exist only on the research machine)."""
import copy
import json
import re

import numpy as np
import pytest

from selective_cascade import a0 as A0
from selective_cascade import comparators as C
from selective_cascade import contract as K
from selective_cascade import curves as CV
from selective_cascade.closeout import measures as M
from selective_cascade.closeout import record as R
from selective_cascade.closeout import report as P
from selective_cascade.model_evidence import dependencies as D

SPEC = R.specification()


def actions_with(rng, y, fold, folds):
    """Random actions with exactly the given cells in every fold."""
    a = np.full(len(y), -1)
    for k, c in folds.items():
        for cls, (one, zero) in ((1, ("tp", "fn")), (0, ("fp", "tn"))):
            i = rng.permutation(np.flatnonzero((fold == int(k)) & (y == cls)))
            a[i[:c[one]]] = 1
            a[i[c[one]:c[one] + c[zero]]] = 0
    return a


@pytest.fixture(scope="module")
def world():
    """(inputs, tracked): the committed records, with only the parts that need the real joint distribution (native-call
    overlap, matched curve sets, R-1's paired interval) recomputed on the synthetic rows by the original functions."""
    rng = np.random.default_rng(5)
    common = SPEC["populations"]["common_rows"]
    release = json.loads((K.ROOT / "step4a_registry/0008_comparator_release.json").read_text(encoding="utf-8"))["body"]["arms"]
    fold = np.repeat(np.arange(5), common["folds"])
    y = np.zeros(len(fold), int)
    for k in range(5):
        y[np.flatnonzero(fold == k)[:release["opaque"]["C_ref"]["folds"][str(k)]["positives"]]] = 1
    tr = copy.deepcopy(R.tracked())
    seal, comps = dict(rows=np.arange(len(y)), y=y, fold=fold), {}
    for arm in ("glass", "opaque"):
        n = tr[dict(glass="R-1", opaque="OPAQUE-B0")[arm]]["evaluation"]["native"]
        score = rng.normal(size=len(y)) + 1.2 * y
        for name, tp, fp in (("native", n["tp"], n["fp"]), ("standalone.full", 2250, 3300)):
            d = np.zeros(len(y), int)
            for cls, take in ((1, tp), (0, fp)):
                i = np.flatnonzero(y == cls)
                d[i[np.argsort(-score[i])[:take]]] = 1
            seal[f"{arm}.{name}"] = d
        for key, full, o in (("conf.reliability", "native", "reliability"), ("conf.margin", "native", "margin"),
                             ("standalone.confidence", "standalone.full", "standalone")):
            c = np.round(np.abs(score - .8) + .3 * rng.random(len(y)) * (o != "margin"), 2)
            seal[f"{arm}.{key}"] = c
            seal[f"{arm}.{o}.cuts"], seal[f"{arm}.{o}.counts"] = CV.curves_from_rows(y, fold, seal[f"{arm}.{full}"], c)
        comps[arm] = {n: dict(status=x["status"], actions=None if x["folds"] is None else
                              actions_with(rng, y, fold, x["folds"])) for n, x in release[arm].items()}
    actions = {}
    for p, (_, key) in R.EVALUATIONS.items():
        ev, arm = tr[p]["evaluation"], D.POLICIES[p].arm
        nested = ev.get("candidates") or ev.get("components")
        a = actions[p] = actions_with(rng, y, fold, ev.get("folds") or nested[key]["folds"])
        (ev.get("pooled") or nested[key]["pooled"])["enrichment"] = \
            A0.point(y, a, seal[f"{arm}.native"])["enrichment"]["ratio"]
        if tr[p]["locks"]["status"] == "locked":
            pt = C.action_point(y, a)
            ends = (ev.get("comparisons") or ev.get("R1_R2"))["endpoints"]
            for e in ends:
                m, _ = A0.comparator(seal, arm, e, pt["coverage"], len(y))
                ref = m["comparator"]["risk"]
                ends[e] = dict(match=m, candidate_risk=pt["selective_risk"], reference_risk=ref,
                               relative_reduction=1 - pt["selective_risk"] / ref)
    old = tr["R-1"]["record"]["assessment"]["comparators"]["C_ref"]["contrast"]
    old.update(C.coverage_contrast(y, fold, actions["R-1"], comps["glass"]["C_ref"]["actions"], old["m"], old["margin"]))
    return dict(y=y, fold=fold, rows=seal["rows"], comparators=comps, seal=seal, actions=actions, release="r" * 64,
                curves="c" * 64), tr


@pytest.fixture(scope="module")
def body(world):
    return R.content(*world, SPEC)


# =========================================================================== measures
def test_exact_interval_brackets_the_share_and_closes_at_the_ends():
    from scipy.stats import binom
    lo, hi = M.exact_interval(8, 80)
    assert lo < .1 < hi and binom.sf(7, 80, lo) == pytest.approx(.025) and binom.cdf(8, 80, hi) == pytest.approx(.025)
    assert M.exact_interval(0, 10)[0] == 0 and M.exact_interval(10, 10)[1] == 1 and M.exact_interval(0, 0) is None


def test_axis_contrasts_share_the_registered_draws_and_orient_every_benefit(world):
    inp, _ = world
    y, fold, a, comp = inp["y"], inp["fold"], inp["actions"]["OPAQUE-B0"], inp["comparators"]["opaque"]
    got = M.axis_contrasts(y, fold, a, comp, tests=10)
    assert got["level"] == pytest.approx(.995) and got["replicates"] == 12000 and set(got["comparators"]) == {"C_ref", "C_std"}
    # the coverage interval is the sealed function's own, at the same level (0.05 / 10 = 0.05 / m with m = 10)
    ref = C.coverage_contrast(y, fold, a, comp["C_ref"]["actions"], 10, .01)
    cov = got["comparators"]["C_ref"]["axes"]["coverage"]
    assert np.allclose([cov["benefit"], *cov["interval"]], [ref["benefit"], *ref["interval"]], rtol=0, atol=1e-12)
    p, q = C.action_point(y, a), C.action_point(y, comp["C_ref"]["actions"])
    risk = got["comparators"]["C_ref"]["axes"]["selective_risk_fp1_fn2"]
    assert risk["benefit"] == pytest.approx(q["selective_risk"] - p["selective_risk"])        # lower risk is a benefit
    for axis in M.AXES:
        z = got["comparators"]["C_ref"]["axes"][axis]
        assert z["interval"][0] < z["benefit"] < z["interval"][1] and z["demonstrated"] == (z["interval"][0] > 0)
    same = M.axis_contrasts(y, fold, a, dict(self=dict(status="exact", actions=a)), tests=10)["comparators"]["self"]["axes"]
    assert all(z["benefit"] == 0 and z["interval"] == [0, 0] and not z["demonstrated"] for z in same.values())
    none = M.axis_contrasts(y, fold, a, dict(C_std=dict(status="unavailable", actions=None)), tests=10)
    assert none["comparators"]["C_std"]["axes"] is None


def test_retention_labels_follow_the_contract():
    def con(benefit, lower):
        z = dict(benefit=benefit, demonstrated=lower > 0)
        return dict(comparators=dict(C_ref=dict(axes=dict(coverage=z)), C_std=dict(axes=None)))
    ok = dict(precision="near-feasible", npv="met", effective_recall="met")
    assert M.retention_label(False, None, None) == "unproductive"
    assert M.retention_label(True, ok, con(.02, .01)) == "demonstrated_axis_advantage"
    assert M.retention_label(True, ok, con(.02, -.01)) == "unresolved_trade_off"
    assert M.retention_label(True, ok, con(-.02, -.05)) == "no_observed_advantage"
    assert M.retention_label(True, dict(ok, npv="not met"), con(.02, .01)) is None            # no registered label
    assert set(SPEC["retention"]["labels"]) >= {"unproductive", "demonstrated_axis_advantage", "unresolved_trade_off",
                                                "no_observed_advantage", "demonstrated_improvement"}


def brute_matched(y, policy, calls, conf):
    """The three rules by enumeration of every whole-tie set."""
    P = int(y.sum())
    sets = {c: [(calls == c) & (conf >= t) for t in np.unique(conf[calls == c])] for c in (0, 1)}
    pos = [(int(y[m].sum()), int(m.sum())) for m in sets[1]]
    neg = [(int((1 - y[m]).sum()), int(m.sum())) for m in sets[0]]
    tp, issued, n = policy["tp"], policy["tp"] + policy["fp"], policy["tn"] + policy["fn"]
    a = min(((k, t) for t, k in pos if t >= tp), default=None)
    b = max(((t, k) for t, k in pos if t * issued >= tp * k), default=None)
    c = min(((k, t) for t, k in neg if k >= n), default=None)
    return (None if a is None else a[1] / a[0], None if b is None else b[0] / P, None if c is None else c[1] / c[0])


@pytest.mark.parametrize("seed", range(12))
def test_matched_points_equal_enumeration_with_ties(seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(220) < .3).astype(int)
    calls = (rng.random(220) < .25 + .4 * y).astype(int)
    conf = rng.integers(0, 12, 220) / 10                                       # heavy ties: sets are never split
    a = np.where(rng.random(220) < .35, -1, (rng.random(220) < .2 + .5 * y).astype(int))
    p = C.action_point(y, a)
    got = M.matched_points(y, p, calls, conf)
    for (name, z), want in zip(got.items(), brute_matched(y, p, calls, conf)):
        assert (z["status"] == "unavailable") == (want is None), name
        if want is not None:
            assert z["comparator"] == pytest.approx(want) and z["difference"] == pytest.approx(z["policy"] - want)


def test_unreachable_targets_are_unavailable_and_never_relaxed():
    y, calls, conf = np.array([1, 1, 1, 0, 0, 0]), np.array([1, 0, 0, 1, 0, 0]), np.arange(6) / 10
    policy = dict(tp=3, fp=0, fn=0, tn=5, precision=1., npv=1., effective_recall=1.)
    got = M.matched_points(y, policy, calls, conf)
    assert [z["status"] for z in got.values()] == ["unavailable"] * 3 and all(z["reason"] for z in got.values())


def test_the_envelope_takes_the_better_ordering_and_the_first_on_a_tie():
    z = lambda v: dict(m=dict(status="matched", comparator=v))                              # noqa: E731
    assert M.envelope(dict(reliability=z(.4), margin=z(.5)))["m"]["ordering"] == "margin"
    assert M.envelope(dict(reliability=z(.5), margin=z(.5)))["m"]["ordering"] == "reliability"
    assert M.envelope(dict(reliability=dict(m=dict(status="unavailable"))))["m"] == dict(status="unavailable")


def test_curve_frontier_equals_a_direct_scan(world):
    inp, _ = world
    y, floors = inp["y"], SPEC["constraints"]["floors"]["opaque"]
    counts = inp["seal"]["opaque.standalone.counts"]
    got = M.curve_frontier(counts, len(y), int(y.sum()), floors)
    d, c = inp["seal"]["opaque.standalone.full"], inp["seal"]["opaque.standalone.confidence"]
    pts = [C.action_point(y, np.where(c >= t, d, -1)) for t in np.unique(c)]
    ok = [p for p in pts if K.meets(p, floors)]
    assert got["any_coverage"]["sets"] == len(ok) and got["eligible_coverage"]["sets"] == sum(p["coverage"] >= .5 for p in ok)
    assert set(got["grid"]) == {f"{.5 + .05 * i:.2f}" for i in range(11)}
    for g, x in got["grid"].items():
        assert x["coverage"] == min(p["coverage"] for p in pts if p["coverage"] >= float(g) - 1e-12)


def test_enrichment_matches_the_registered_ratio_and_the_mantel_haenszel_definition(world):
    inp, _ = world
    y, a, d = inp["y"], inp["actions"]["A0-L"], inp["seal"]["opaque.native"]
    got, ref = M.enrichment(y, a, d), A0.point(y, a, d)["enrichment"]
    assert got["pooled"]["ratio"] == pytest.approx(ref["ratio"], abs=1e-15)
    pos = got["within_class"]["native_positive"]
    assert pos["ratio"] == pytest.approx(ref["issued_positive"]["deferred_fp_rate"] / ref["issued_positive"]["retained_fp_rate"])
    lo, hi = sorted(s["ratio"] for s in got["within_class"].values())
    assert lo <= got["mantel_haenszel"] <= hi
    # published B0 counts (research log, Commit 3): a direct evaluation of the estimator
    s = [(779, 1045, 2454, 4457), (363, 4749, 1065, 21782)]
    want = (sum(e1 * n0 / (n1 + n0) for e1, n1, e0, n0 in s) / sum(e0 * n1 / (n1 + n0) for e1, n1, e0, n0 in s))
    yy, aa, dd = [], [], []
    for (e1, n1, e0, n0), call in zip(s, (1, 0)):
        for off, errors, rows in ((-1, e1, n1), (call, e0, n0)):
            yy += [1 - call] * errors + [call] * (rows - errors)
            aa, dd = aa + [off] * rows, dd + [call] * rows
    b0 = M.enrichment(yy, aa, dd)
    assert b0["mantel_haenszel"] == pytest.approx(want) and round(b0["pooled"]["ratio"], 3) == 1.470
    assert M.enrichment([0, 1], [0, 1], [0, 1])["pooled"]["ratio"] is None                   # nothing deferred


# =========================================================================== the record
def test_the_record_holds_every_policy_with_its_committed_counts_and_five_levels(body):
    assert list(body["policies"]) == list(D.POLICIES) and all(c["passed"] for c in body["checks"])
    levels = set(SPEC["dispositions"]["levels"])
    for p, v in body["policies"].items():
        assert set(v["dispositions"]) - {"retention_label"} == levels and v["dispositions"]["statistical_qualification"
                                                                                           ].startswith("not qualified")
        assert v["qualification"]["qualified"] is False and len(v["qualification"]["evidence"]) >= 3
    assert body["selection"]["glass"]["policies_checked"] == ["G-1", "G-2", "GLASS-A0", "R-1"]
    pooled = {p: v["pooled"] for p, v in body["policies"].items() if v["scored"]}
    assert (pooled["R-1"]["tp"], pooled["R-1"]["fp"]) == (2432, 4801) and pooled["OPAQUE-B0"]["kept"] == 26239
    assert body["policies"]["G-2"]["scored"] is False and body["candidates_scored"] == dict(glass=3, opaque=3)
    assert {p: v["label"] for p, v in body["policies"].items() if not v["locked"]} == {
        p: "unproductive" for p in ("GLASS-A0", "G-1", "G-2", "A0-L")}
    assert {p for p, v in body["policies"].items() if v["matched"]["status"] == "descriptive"} == {
        "R-1", "OPAQUE-B0", "OPAQUE-A0"}


def test_designation_is_the_decision_within_the_contract(body):
    arms = body["designation"]["arms"]
    assert set(arms["opaque"]["designated"]) == {"OPAQUE-B0", "OPAQUE-A0"} and not arms["glass"]["designated"]
    assert "1.2.0" in arms["glass"]["not_designated"]["R-1"] and "PR 37" in arms["opaque"]["designated"]["OPAQUE-A0"]["inherited"]
    assert [arms[a]["reference"] for a in ("glass", "opaque")] == ["F.grid.margin@0.60x0.70", "F.grid.margin@0.80x0.70"]
    assert {p for a in arms.values() for p in (*a["designated"], *a["not_designated"])} == set(D.POLICIES)
    bad = copy.deepcopy(body["policies"])
    bad["OPAQUE-B0"]["label"] = "no_observed_advantage"
    with pytest.raises(K.ContractError, match="not eligible"):
        R.designation(bad, SPEC)


def test_the_ledger_reads_the_committed_charges(body):
    led = body["ledger"]
    assert {a: (x["configurations"], x["fold_fits"], x["seconds"]) for a, x in led["arms"].items()} == dict(
        glass=(4, 20, 6500.5), opaque=(3, 15, 2268.4))
    assert led["optuna"]["used"] is False and led["commit5"] == dict(estimator_fits=0, cut_selections=0)
    for c in led["policies"].values():
        assert c["seconds"] <= c["seconds_ceiling"] and c.get("estimators", 0) <= c.get("estimator_ceiling", 0)


@pytest.mark.parametrize("policy", ["GLASS-A0", "OPAQUE-A0"])
def test_a_row_that_differs_from_the_committed_evaluation_stops_the_record(world, policy):
    inp, tr = world
    a = inp["actions"][policy].copy()
    i = int(np.flatnonzero(a == 1)[0])
    a[i] = -1
    with pytest.raises(K.ContractError, match=f"{policy}: pooled and fold counts"):
        R.build(dict(inp, actions=dict(inp["actions"], **{policy: a})), tr, SPEC)


def _shift(contrast):                                        # two folds move, the pooled values do not
    contrast["folds"]["0"] += .004
    contrast["folds"]["3"] -= .004


@pytest.mark.parametrize("change, where", [
    (_shift, ["folds.0", "folds.3"]),
    (lambda c: c["folds"].pop("2"), ["folds.2"]),
    (lambda c: c.update(fold_sd=c["fold_sd"] + 1e-9), ["fold_sd"]),
    (lambda c: c.update(positive_folds=c["positive_folds"] - 1), ["positive_folds"]),
    (lambda c: c.update(replicates=11999), ["replicates"]),
    (lambda c: c.update(benefit=c["benefit"] + 1e-9), ["benefit"]),
    (lambda c: c.update(extra=1), ["extra"])])
def test_every_field_of_r1s_committed_contrast_must_be_reproduced(world, change, where):
    inp, tr = world
    assert R.r1_differences(inp, tr) == []
    altered = copy.deepcopy(dict(tr["R-1"], locks=None))
    change(altered["record"]["assessment"]["comparators"]["C_ref"]["contrast"])
    found = R.r1_differences(inp, {"R-1": altered})
    assert [d.split(":")[0] for d in found] == where


def test_a_changed_fold_alone_stops_the_record(world):
    inp, tr = world
    altered = dict(tr, **{"R-1": copy.deepcopy(tr["R-1"])})
    contrast = altered["R-1"]["record"]["assessment"]["comparators"]["C_ref"]["contrast"]
    before = {k: contrast[k] for k in ("benefit", "interval", "verdict")}
    _shift(contrast)
    assert before == {k: contrast[k] for k in before}
    with pytest.raises(K.ContractError, match=r"five fold benefits.*folds\.0"):
        R.build(inp, altered, SPEC)


def _roll(k):
    def act(outer, seal):
        seal[k] = np.roll(seal[k], 1) if k != "rows" else seal[k][::-1].copy()
    return act


def _flip(outer, seal):
    i, j = np.flatnonzero(outer["y"] == 1)[0], np.flatnonzero(outer["y"] == 0)[0]
    for x in (outer, seal):
        x["y"] = x["y"].copy()
        x["y"][[i, j]] = [0, 0]


def _swap_labels(outer, seal):
    """The same totals, but two rows of different folds trade labels: only the per-fold curve counts can tell."""
    i = np.flatnonzero((outer["y"] == 1) & (outer["fold"] == 0))[0]
    j = np.flatnonzero((outer["y"] == 0) & (outer["fold"] == 1))[0]
    for x in (outer, seal):
        x["y"] = x["y"].copy()
        x["y"][[i, j]] = [0, 1]


def _short(outer, seal):
    seal["opaque.conf.margin"] = seal["opaque.conf.margin"][:-1]


def _comparator(outer, seal):
    c = outer["comparators"]["glass"]["C_ref"] = dict(outer["comparators"]["glass"]["C_ref"])
    c["actions"] = c["actions"][:-1]


@pytest.mark.parametrize("change, reason", [
    (_roll("rows"), "different rows"), (_roll("y"), "different rows"), (_roll("fold"), "different rows"),
    (_flip, "common rows"), (_swap_labels, "does not cover"), (_short, "another length"), (_comparator, "another length"),
    (lambda o, s: o.update(rows=np.zeros(len(o["rows"]), int)), "common rows")])
def test_arrays_that_do_not_describe_the_same_rows_folds_and_labels_stop_the_record(world, change, reason):
    inp = dict(world[0], seal=dict(world[0]["seal"]), comparators={a: dict(v) for a, v in world[0]["comparators"].items()})
    change(inp, inp["seal"])
    with pytest.raises(K.ContractError, match=reason):
        R.build(inp, world[1], SPEC)


def test_the_full_coverage_calls_the_kept_reference_and_the_recall_given_up_are_reported(world, body):
    for arm, x in body["references"].items():
        assert x["native"]["pooled"]["coverage"] == x["standalone"]["pooled"]["coverage"] == 1
        assert x["kept"]["policy"] == SPEC["references"]["corrected_selective"]["operating_point"][arm]
        assert K.meets(x["kept"], SPEC["constraints"]["floors"][arm])                  # the kept reference meets every floor
    for p, v in body["policies"].items():
        if not v["scored"]:
            continue
        native = body["references"][v["arm"]]["native"]["pooled"]["tp"]
        assert v["recall_concession"]["subscribers"] == native - v["pooled"]["tp"]
        assert v["recall_concession"]["points"] == pytest.approx(100 * (native - v["pooled"]["tp"]) / 3697)
        assert v["recall_concession"]["points"] < 10                                   # the limit behind the recall floors


def test_k_counts_every_scored_candidate_and_matches_the_last_committed_evaluation(world, body):
    assert body["candidates_scored"] == dict(glass=3, opaque=3)
    assert body["candidates_counted"] == dict(glass=["GLASS-A0", "G-1", "R-1"], opaque=["OPAQUE-B0", "OPAQUE-A0", "A0-L"])
    at = SPEC["comparisons"]["multiplicity"]["k_count"]
    assert at["at_registration"] == dict(glass=1, opaque=2) and body["candidates_counted"]["glass"][0] in \
        at["counted_at_registration"]["glass"]
    from selective_cascade.corrections import refinement as F
    assert F.amendment()["multiplicity"]["K_if_outer_scored"] == 3
    tr = copy.deepcopy(world[1])
    tr["R-1"]["evaluation"]["R1_R2"]["selection_adjusted"]["K"] = 2
    with pytest.raises(K.ContractError, match="K is 3"):
        R.build(world[0], tr, SPEC)


@pytest.mark.parametrize("change, reason", [
    (lambda tr: tr["G-1"]["evaluation"]["context"]["pr47_reference"].update(coverage=.7), "disagree on the corrected reference"),
    (lambda tr: tr["OPAQUE-B0"]["evaluation"]["concession"].update(subscribers=265), "recall concession"),
    (lambda tr: tr["A0-L"]["evaluation"]["native"].update(tp=2000), "native calls")])
def test_a_reference_or_concession_that_contradicts_the_committed_records_stops(world, change, reason):
    tr = copy.deepcopy(world[1])
    change(tr)
    with pytest.raises(K.ContractError, match=reason):
        R.build(world[0], tr, SPEC)


def test_a_zero_reference_risk_and_an_infeasible_match_are_reported_and_never_filled_in():
    y = np.array([1, 0, 0, 0])
    counts = np.array([[[0, 0, 0, 2]], [[1, 1, 0, 2]]])                                  # two sets, one fold, tp fp fn tn
    match = dict(status="matched", comparator=dict(ordering="reliability", coverage=.5))
    got = R._risk({"R1": dict(match=match, candidate_risk=.25, reference_risk=0., relative_reduction=None),
                   "R2": dict(match=dict(status="infeasible match"))}, {"glass.reliability.counts": counts}, "glass", y)
    assert got["R2"] == dict(status="infeasible match")
    assert got["R1"]["reference"] == 0 and got["R1"]["policy"] == .25 and got["R1"]["relative_reduction"] is None
    assert got["R1"]["same_risk"] and got["R1"]["reference_precision"] is None


@pytest.mark.parametrize("how", ["no sidecar", "truncated"])
def test_a_record_cut_off_while_it_was_written_says_what_to_do(tmp_path, body, how):
    run = R.execute(tmp_path, body)["run_id"]
    path = tmp_path / run / f"{R.RECORD}.json"
    if how == "truncated":
        path.write_bytes(path.read_bytes()[:-50])
    else:
        path.with_name(path.name + ".sha256").unlink()
    with pytest.raises(K.ContractError, match="incomplete or altered.*move the folder"):
        R.execute(tmp_path, body)
    assert path.exists()                                                                 # nothing is deleted or replaced


def test_the_record_is_written_once_binds_no_array_and_is_reproduced(tmp_path, body):
    one = R.execute(tmp_path, body)
    assert one["status"] == "written" and R.execute(tmp_path, body) == dict(one, status="reproduced")
    assert R.existing(tmp_path) == [one["run_id"]]
    changed = copy.deepcopy(body)
    changed["scope"] += "."
    with pytest.raises(K.ContractError, match="not reproduced"):
        R.execute(tmp_path, changed)
    raw = json.loads((tmp_path / one["run_id"] / f"{R.RECORD}.json").read_text(encoding="utf-8"))

    def keys(o):
        return set() if not isinstance(o, (dict, list)) else set().union(
            *(keys(v) for v in (o.values() if isinstance(o, dict) else o)), o if isinstance(o, dict) else ())
    raw.pop("code")
    assert not keys(raw) & {"arrays", "file", "streams", "outputs", "path", "sha256"}      # nothing the audits would bind


def test_the_report_renders_every_section_without_a_hole(tmp_path, body):
    run = R.execute(tmp_path, body)
    text = (tmp_path / "out.md")
    assert P.write(text, tmp_path)["run_id"] == run["run_id"]
    t = text.read_text(encoding="utf-8")
    assert [int(n) for n in re.findall(r"^## (\d+)\. ", t, re.M)] == list(range(1, 14))
    assert not re.search(r"\bNone\b(?! (is|of) )|\bnan\b|\{|\}", t) and b"\r" not in text.read_bytes()
    for block in re.findall(r"(?:^\|.*\n)+", t, re.M):
        assert len({row.count(" | ") for row in block.splitlines() if not row.startswith("|---")}) == 1, block[:200]
    assert t.count("### R-1") == 3 and "designated** (" in t and "6,500 s" in t and "npv against" not in t
    assert re.search(r"^\| 2 \| locked \| [^|]+ \| filter \|", t[t.rindex("### R-1"):], re.M)     # R-1 falls back to the filter


def test_no_earlier_module_imports_the_package_and_it_selects_nothing():
    here = K.BANK / "selective_cascade"
    for f in (*here.glob("*.py"), *here.glob("corrections/*.py"), *here.glob("model_evidence/*.py")):
        assert "closeout" not in f.read_text(encoding="utf-8"), f.name
    for name in ("accounting", "measures", "qualification", "record", "report"):
        code = (here / "closeout" / f"{name}.py").read_text(encoding="utf-8")
        assert not re.search(r"\.fit\(|lock_two_cut|lock_comparator|fitting_lock\(|optuna\.", code), name
