"""PR 48 Commit 4, Step 4A: coverage of the two local implementation revisions recorded in Run A.

r1 (registry record 4) changed ``comparators.check_lock_arrays``: a comparator that could not lock in some fold keeps
its fitting inputs (rows, native calls, confidences) for every fold and an action array only for its locked folds.
r2 (registry record 9) changed ``screens.opaque_decisions``: the E3 screens read the fitting routes from the
authenticated PR 47 OPAQUE stream (``screens._opaque_screen_routes``) because Commit 3's tables exclude the RF router.

The sealed Step 4A test files are unchanged; these tests are new. The real records are checked where the registry is
present (Run A's records 3 and 5 and their sealed arrays)."""
import copy

import numpy as np
import pandas as pd
import pytest

from selective_cascade import amendment as A
from selective_cascade import comparators as C
from selective_cascade import contract as K
from selective_cascade import screens as SC
from selective_cascade import test_comparators as TC


@pytest.fixture(scope="module")
def spec():
    return A.specification()


def _arm(spec, poor):
    """One arm's lock body and arrays; C_std's scores carry no signal in the folds of ``poor``."""
    ys, good, bad = {}, {}, {}
    for k in C.FOLDS:
        rng = np.random.default_rng(k)
        y = (rng.random(1500) < .2).astype(int)
        s = np.clip(np.where(y == 1, rng.normal(.72, .13, 1500), rng.normal(.28, .13, 1500)), 0, 1)
        ys[k] = y.astype(np.int8)
        good[k] = dict(d=(s >= .5).astype(np.int8), conf=dict(
            reliability=np.round(np.abs(s - .5), 3), margin=np.round(np.abs(s - .5), 2), own=np.abs(s - .5)))
        r = rng.random(1500)
        bad[k] = dict(d=(r >= .5).astype(np.int8), conf=dict(own=np.abs(r - .5))) if k in poor else good[k]
    inp = dict(rows={k: np.arange(1500, dtype=np.int64) + 10000 * k for k in C.FOLDS}, y=ys)

    def stream(st):
        return lambda i, arm: dict(streams=st, checks=[], aligned=True, reason=None, binding={}, cell="x",
                                   cut_scale="raw")
    import unittest.mock as m
    with m.patch.object(C, "c_ref_streams", stream(good)), m.patch.object(C, "c_std_streams", stream(bad)):
        return C.lock_arm(inp, spec, "glass")


@pytest.mark.parametrize("poor", [(3,), tuple(C.FOLDS)])
def test_r1_a_comparator_that_cannot_lock_keeps_its_fitting_inputs(spec, poor):
    body, arrays = _arm(spec, poor)
    std = body["comparators"]["C_std"]
    assert body["comparators"]["C_ref"]["status"] == "locked" and std["status"] == "unavailable"
    assert sorted(int(k) for k, f in std["folds"].items() if f["status"] == "infeasible") == list(poor)
    for k in C.FOLDS:
        assert {f"C_std.f{k}.rows", f"C_std.f{k}.native", f"C_std.f{k}.conf.own"} <= set(arrays)
        assert (f"C_std.f{k}.action" in arrays) == (k not in poor)
    C.check_lock_arrays(body, arrays)                   # the Run A case (GLASS C_std): accepted after r1
    C.check_lock_arrays(*TC._locked_arm(spec))          # and every locked comparator as before


def _break(body, arrays, comp, fn):
    b, a = copy.deepcopy(body), dict(arrays)
    fn(b["comparators"][comp], a)
    return b, a


@pytest.mark.parametrize("what,match", [
    ("action_on_infeasible", "inconsistent infeasible fold"),
    ("point_on_infeasible", "inconsistent infeasible fold"),
    ("feasible_ordering_on_infeasible", "inconsistent infeasible fold"),
    ("status_says_locked", "statuses disagree"),
    ("unknown_fold_status", "unknown fold status"),
    ("missing_fold", "incomplete fold records"),
    ("extra_array", "unexpected arrays"),
    ("misaligned_confidence", "not finite or misaligned"),
    ("invalid_native", "invalid native calls"),
    ("missing_native", "missing"),
    ("unavailable_before_evaluation_with_arrays", "unavailable comparator has sealed arrays"),
])
def test_r1_refuses_every_inconsistent_unavailable_comparator(spec, what, match):
    body, arrays = _arm(spec, (3,))

    def edit(e, a):
        f3 = e["folds"]["3"]
        if what == "action_on_infeasible":
            a["C_std.f3.action"] = np.full(1500, -1, np.int8)
        elif what == "point_on_infeasible":
            f3["point"] = dict(kept=0, tp=0, fp=0, fn=0, tn=0)
        elif what == "feasible_ordering_on_infeasible":
            f3["orderings"]["own"] = dict(f3["orderings"]["own"], status="locked")
        elif what == "status_says_locked":
            e["status"] = "locked"
        elif what == "unknown_fold_status":
            e["folds"]["0"]["status"] = "skipped"                       # fold 3 still infeasible
        elif what == "missing_fold":
            del e["folds"]["3"]
        elif what == "extra_array":
            a["C_std.f3.spare"] = np.zeros(1500)
        elif what == "misaligned_confidence":
            a["C_std.f3.conf.own"] = a["C_std.f3.conf.own"][:-1]
        elif what == "invalid_native":
            n = a["C_std.f3.native"].copy()
            n[0] = 2
            a["C_std.f3.native"] = n
        elif what == "missing_native":
            del a["C_std.f3.native"]
        elif what == "unavailable_before_evaluation_with_arrays":
            for x in ("folds", "orderings"):
                e.pop(x, None)
    with pytest.raises(K.ContractError, match=match):
        C.check_lock_arrays(*_break(body, arrays, "C_std", edit))


def test_r1_an_unavailable_comparator_without_fold_records_has_no_arrays(spec):
    body, arrays = _arm(spec, (3,))
    b = copy.deepcopy(body)
    b["comparators"]["C_std"] = dict(status="unavailable", reason="inputs: missing archive", checks=None)
    C.check_lock_arrays(b, {k: v for k, v in arrays.items() if not k.startswith("C_std.")})
    b["comparators"]["C_std"]["status"] = "locked"                      # no folds but called locked
    with pytest.raises(K.ContractError, match="missing fold record"):
        C.check_lock_arrays(b, {k: v for k, v in arrays.items() if not k.startswith("C_std.")})


def _registry():
    from selective_cascade import registry as G
    reg = G.Registry()
    if not (reg.root / "arrays").is_dir():
        pytest.skip("the Step 4A registry's arrays are not present")
    return reg, reg.verify(inputs=False)


@pytest.mark.parametrize("arm", ["glass", "opaque"])
def test_r1_the_run_a_lock_records_pass_with_their_sealed_arrays(arm):
    """Run A's comparator_locks records (3: GLASS, 5: OPAQUE) and their sealed arrays satisfy the r1 check; GLASS
    C_std is the comparator that could not lock in any fold."""
    reg, chain = _registry()
    rec = chain.find("comparator_locks", arm)
    if rec is None:
        pytest.skip(f"comparator_locks:{arm} is not registered here")
    arrays = C.sealed_lock_arrays(reg, rec)
    comps = rec["body"]["comparators"]
    if arm == "glass":
        std = comps["C_std"]
        assert std["status"] == "unavailable" and {f["status"] for f in std["folds"].values()} == {"infeasible"}
        assert not [n for n in arrays if n.startswith("C_std.") and n.endswith(".action")]
        assert all(f"C_std.f{k}.conf.own" in arrays for k in C.FOLDS)
    else:
        assert {comps[c]["status"] for c in C.COMPARATORS} == {"locked"}


# =========================================================================== r2: E3 screen routes
class _OR:
    ARM = "opaque"


def _world(n=40, seed=0):
    rng = np.random.default_rng(seed)
    seal = dict(run_id="c3_fixture", content_sha256="c" * 64, npz_sha256="a" * 64)
    tables, sites = {}, {}
    for k in C.FOLDS:
        idx = pd.Index(np.arange(n, dtype=np.int64) + 1000 * k, name="row")
        evidence = pd.DataFrame(dict(score=rng.random(n), block=np.full(n, (k + 1) % 5)), index=idx)
        route = pd.Series(rng.choice(["pass1", "pass2", "uncertain"], n), index=idx)
        tables[k] = dict(fit=evidence.copy())                          # Commit 3's table: no route column
        sites[k] = evidence.assign(stage2_decision=route)
    return dict(seal=seal, tables=tables), sites


@pytest.fixture
def routes(monkeypatch):
    from corrected_cascade import streams as STREAMS
    from corrected_stage4 import step4a as S4
    data, sites = _world()
    state = dict(record=dict(content_sha256=data["seal"]["content_sha256"],
                             archive=dict(sha256=data["seal"]["npz_sha256"])), sites=sites)

    class Streams:
        def __init__(self, root, run_id):
            assert run_id == data["seal"]["run_id"]
            self.record = state["record"]

        def site(self, arm, site):
            assert arm == "opaque"
            return dict(fit=state["sites"][int(site[-1])].copy())
    monkeypatch.setattr(STREAMS, "Streams", Streams)
    monkeypatch.setattr(S4, "SEAL", dict(data["seal"]))
    monkeypatch.setattr(S4, "_table", lambda st, raw: raw.drop(columns=["stage2_decision"]))
    return data, sites, state


def test_r2_routes_are_read_from_the_authenticated_pr47_stream(routes):
    data, sites, _ = routes
    assert all("route" not in data["tables"][k]["fit"] for k in C.FOLDS)        # the Run A KeyError
    flags = SC._opaque_screen_routes(data, _OR)
    for k in C.FOLDS:
        want = sites[k]["stage2_decision"].isin(["pass1", "pass2"]).to_numpy()
        assert flags[k].dtype == bool and np.array_equal(flags[k], want)


@pytest.mark.parametrize("what,match", [
    ("arm", "unexpected arm"), ("run", "unexpected OPAQUE route stream run"),
    ("content", "differ from the authenticated stream seal"), ("archive", "differ from the authenticated stream seal"),
    ("rows", "route rows differ"), ("duplicate", "route rows differ"), ("evidence", "fitting evidence differs"),
    ("route", "invalid PR 47 route")])
def test_r2_refuses_routes_that_are_not_the_sealed_ones(routes, monkeypatch, what, match):
    from corrected_stage4 import step4a as S4
    data, sites, state = routes
    arm = _OR
    if what == "arm":
        arm = type("X", (), {"ARM": "glass"})
    elif what == "run":
        monkeypatch.setattr(S4, "SEAL", dict(S4.SEAL, run_id="c3_other"))
    elif what == "content":
        state["record"] = dict(state["record"], content_sha256="d" * 64)
    elif what == "archive":
        state["record"] = dict(state["record"], archive=dict(sha256="e" * 64))
    elif what == "rows":
        state["sites"][2] = sites[2].iloc[::-1]
    elif what == "duplicate":
        state["sites"][2] = pd.concat([sites[2].iloc[:-1], sites[2].iloc[:1]])
    elif what == "evidence":
        s = sites[1].copy()
        s.iloc[0, 0] += 1e-9
        state["sites"][1] = s
    elif what == "route":
        s = sites[4].copy()
        s.iloc[0, s.columns.get_loc("stage2_decision")] = "pass3"
        state["sites"][4] = s
    with pytest.raises(K.ContractError, match=match):
        SC._opaque_screen_routes(data, arm)
