"""``replay.decisions`` as the replay calls it: all seven executed policies, each run once by its own module in a small world,
opened from its own store and records, its five locks derived again and its outer actions made from the replayed tables.
The worlds are the ones the policies' own tests use; no number here is a result.

The GLASS rule search is slow, so one remainder is fitted once: G-2 and R-1 have GLASS-A0's fold inputs and store its fitted
arbiter under their own contracts. What is tested, their stores, contracts, settings, locks and outer actions, stays theirs."""
import copy
import dataclasses
from types import SimpleNamespace as NS

import numpy as np
import pytest

from selective_cascade import a0 as R
from selective_cascade import comparators as C
from selective_cascade import contract as K
from selective_cascade import curves as CV
from selective_cascade import glass_a0 as A
from selective_cascade import opaque_run as P
from selective_cascade import test_glass_a0 as TG
from selective_cascade import test_opaque as TO
from selective_cascade.closeout import record as CR
from selective_cascade.completion import replay as E
from selective_cascade.corrections import glass_g1 as G1
from selective_cascade.corrections import glass_g2 as G2
from selective_cascade.corrections import glass_r1 as R1
from selective_cascade.corrections import opaque_a0l as A0L
from selective_cascade.model_evidence import dependencies as D
from selective_cascade.model_evidence.error_review import _outer_node

base_world = TO.base_world
SEAL = "c2_20990101_000003"
RUNS = {"GLASS-A0": "g/pr48/c2_20990101_000004", "G-1": "g/pr48/c4_20990101_000005", "G-2": "g/pr48/c4_20990101_000006",
        "R-1": "g/pr48/c4_20990101_000007", "OPAQUE-B0": "o/pr48/c3_20990101_000020", "OPAQUE-A0": "o/pr48/c3_20990101_000020",
        "A0-L": "o/pr48/c4_20990101_000021"}


@pytest.fixture(scope="module")
def ran(tmp_path_factory, base_world):  # noqa: F811
    """Every policy executed once; then the repository's PR 48 root, the policy table and the settings point at these runs."""
    root, mp = tmp_path_factory.mktemp("policies"), pytest.MonkeyPatch()
    base = {n: p.run for n, p in D.POLICIES.items()}
    try:
        def seal():
            mp.setattr(C, "SEAL_RUN", SEAL)
            mp.setattr(C, "SEAL_CONTENT", CV.bind(SEAL, arrays=False)["content_sha256"])

        def correct(mod, name, data, s, *more):
            """One correction run through the module's own ``execute``; only its evaluation, which reads the registry, is stubbed."""
            folder, run = (root / RUNS[name]).parent, RUNS[name].split("/")[-1]
            store = mod.Store(folder, run)
            store.start(seeds={}, plan=dict(budget=dict(more[-1]["budget"]), fixture=name))
            other = dict(folds={str(k): dict(status="infeasible") for k in E.FOLDS}, fitting_streams={}, content_sha256="fixture")
            res = mod.execute(store, data, s, None, None, None, other, *more[:-1])
            assert res["outcome"] in ("scored", "infeasible_S2")
        stub = lambda registry, spec, chain, data, *a: dict(status="fixture", folds_infeasible=[], descriptive={})
        mp.setattr(G1, "evaluate_candidate", stub)
        mp.setattr(A0L, "evaluate_candidate", stub)
        glass, reg, curves, folder = TG._runner_world(root / "g", mp)
        seal()
        small, fits = R.settings(reg, glass["contract"]), {}
        small["cfg"] = dataclasses.replace(small["cfg"], pass1_oof_folds=2)
        mp.setattr(R, "settings", lambda registration, contract: dict(small))

        def once(X, y, *args, real=A.fit_arbiter, **kwargs):
            key = tuple(X.index)
            if key not in fits:
                fits[key] = real(X, y, *args, **kwargs)
            return fits[key]
        for mod in (A, G2, R1):
            mp.setattr(mod, "fit_arbiter", once)
        assert R.execute(TG._new_run(folder, glass, reg, curves, RUNS["GLASS-A0"].split("/")[-1]), glass, reg)["phase"] == "evaluation"
        s = R.settings(reg, glass["contract"])
        r1 = dict(s, cfg=R1.r1_config(s["cfg"]))
        r1["sha"] = R1.settings_digest(r1)
        for mod, name, settings in ((G1, "G-1", s), (G2, "G-2", s), (R1, "R-1", r1)):
            correct(mod, name, glass, settings, reg)
        glass_rows = CV.bind(SEAL)["arrays"]
        opaque, oreg, folder = TO._world(base_world, root / "o", mp)
        seal()
        P.execute(TO._start(opaque, oreg, folder, RUNS["OPAQUE-B0"].split("/")[-1]), opaque, oreg)
        settings = A0L.settings(P.settings(oreg, opaque["contract"]))
        correct(A0L, "A0-L", opaque, settings, oreg, oreg)
        mp.setattr(K, "ROOT", root)
        for name, p in list(D.POLICIES.items()):
            mp.setitem(D.POLICIES, name, dataclasses.replace(p, run=RUNS[name]))
        arm = lambda a: NS(rows=np.asarray(a["rows"]), y=np.asarray(a["y"]).astype(int), fold=np.asarray(a["fold"]).astype(int))
        for name, (record, action) in list(CR.EVALUATIONS.items()):       # a small world may lack a feasible lock in some fold
            if action == "locked" and "action.locked" not in _outer_node(name):
                whole = "filter+pass1+pass2" if D.POLICIES[name].arm == "glass" else "joint"
                mp.setitem(CR.EVALUATIONS, name, (record, whole))
        yield NS(glass=glass, opaque=opaque, truth=dict(glass=arm(glass_rows), opaque=arm(base_world["arr"])))
    finally:
        mp.undo()
        assert {n: p.run for n, p in D.POLICIES.items()} == base


def _replaced(data, change=None):
    """The outer tables as the replay hands them over, optionally with one fold's scores changed."""
    fresh = {k: data["tables"][k]["outer"].copy() for k in E.FOLDS}
    if change:
        change(fresh)
    return E.substitute(data, fresh)[0]


def _committed(name, w):
    """Pooled and per-fold counts of the stored actions, as an evaluation record holds them."""
    t = w.truth[D.POLICIES[name].arm]
    a = np.asarray(_outer_node(name)[f"action.{CR.EVALUATIONS[name][1]}"]).astype(int)
    return C.action_point(t.y, a), {str(k): C.action_point(t.y[t.fold == k], a[t.fold == k]) for k in E.FOLDS}


def _all(w, change=None, arm=None):
    data = {a: _replaced(getattr(w, a), change if a == arm else None) for a in E.ARMS}
    out = {}
    for dec in E.decisions(data["glass"], data["opaque"], _outer_node):
        t = w.truth[D.POLICIES[dec.name].arm]
        out[dec.name] = E.decide(dec, t.rows, t.y, t.fold, None if dec.outer is None else _committed(dec.name, w),
                                 E._reasons(D.POLICIES[dec.name].arm))
    return out


def test_all_seven_policies_are_opened_locked_and_decided_again(ran):
    from corrected_cascade import execution as EX
    from selective_cascade.model_evidence.__main__ import FITS
    with EX.Meter() as meter:
        r = _all(ran)
    assert list(r) == ["GLASS-A0", "G-1", "G-2", "R-1", "OPAQUE-B0", "OPAQUE-A0", "A0-L"] and set(r) == set(D.POLICIES)
    assert all(v["passed"] and v["locks_reproduced"] == {str(k): True for k in E.FOLDS} for v in r.values()), {
        n: E.failed(v, n) for n, v in r.items() if not v["passed"]}
    assert "actions" not in r["G-2"] and sum("actions" in v for v in r.values()) == 6
    for name, v in r.items():
        if name != "G-2":
            assert v["outer"]["max_abs_diff"] <= 1e-9 and v["aggregates_equal"] and v["outer"]["storage"] == {}
            assert sum(v["actions"].values()) == len(ran.truth[D.POLICIES[name].arm].rows)
    assert not any(meter.calls.get(c) for c in FITS)                          # nothing was fitted


def test_r1_is_replayed_under_its_own_settings(ran, monkeypatch):
    """R-1's node contracts hold the digest of its own configuration, so GLASS-A0's settings do not open its fits."""
    from corrected_cascade.store import StateError
    s = R.settings(None, ran.glass["contract"])
    assert R1.settings_digest(dict(s, cfg=R1.r1_config(s["cfg"]))) != R1.settings_digest(s) != s["sha"]
    monkeypatch.setattr(R1, "r1_config", lambda cfg: cfg)
    dec = {d.name: d for d in E.decisions(ran.glass, ran.opaque, _outer_node)}["R-1"]
    with pytest.raises(StateError, match="stored contract differs"):          # fold 0 is the one with a fit in this world
        dec.lock(0)


@pytest.mark.parametrize("arm, scored", [("glass", {"GLASS-A0", "G-1", "R-1"}), ("opaque", {"OPAQUE-B0", "OPAQUE-A0", "A0-L"})])
def test_a_changed_replayed_score_reaches_every_scored_policy_of_its_arm_and_no_other(ran, arm, scored):
    def change(fresh):
        from selective_cascade import opaque as O
        c = A.EBM_P if arm == "glass" else O.S1
        fresh[1][c] = np.clip(1 - fresh[1][c], 0, 1)
    r = _all(ran, change, arm)
    assert {n for n, v in r.items() if not v["passed"]} == scored
    for n in scored:
        found = {d["column"] for d in E.failed(r[n], n) if "column" in d}
        assert any(c.startswith("trace.") for c in found) and all(r[n]["locks_reproduced"].values())


def test_an_altered_lock_of_any_policy_is_found(ran, monkeypatch):
    from feature_research import research_records as records
    real = records.read_run_record

    def altered(run, name, root=None):
        rec = copy.deepcopy(real(run, name, root=root))
        if name in {p.locks for p in D.POLICIES.values()}:
            rec["folds"]["2"]["status"] = "altered"
        return rec
    monkeypatch.setattr(records, "read_run_record", altered)
    for dec in E.decisions(ran.glass, ran.opaque, lambda name: None):
        same = {k: dec.digest(dec.lock(k)) == dec.digest(dec.locks["folds"][str(k)]) for k in E.FOLDS}
        assert same == {0: True, 1: True, 2: False, 3: True, 4: True}, dec.name
