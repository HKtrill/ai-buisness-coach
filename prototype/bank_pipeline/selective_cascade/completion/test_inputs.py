"""The real, tracked inputs of the end-to-end replay. A module of its own: the synthetic worlds of ``test_replay`` point the
registry at a small folder for as long as that module runs."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

from corrected_stage4 import step4a as S4A
from selective_cascade import contract as K
from selective_cascade.completion import replay as E
from selective_cascade.model_evidence import dependencies as D


class _Stream(dict):
    """Arrays by any name: stands in for the Git-ignored archives, whose readers are PR 47's and are tested there."""

    def __missing__(self, key):
        return np.zeros(3)


def test_every_tracked_input_of_the_run_resolves_and_reaches_its_link(monkeypatch):
    """``_inputs`` and ``run`` against the real tracked records and registrations; only what Git ignores is stood in for:
    the archives, models and node stores, and the links that need them (each is tested in ``test_replay``)."""
    from selective_cascade import a0, curves, evaluation, opaque_run
    from selective_cascade import registry as REG
    from selective_cascade.model_evidence import replay as MR
    contract = K.registration()
    auth, seen = K.authenticate(contract), {}
    pools = {k: NS(reference=NS(digest=lambda: "ref")) for k in E.FOLDS}
    tracked = json.loads((K.BANK / "research_logs/pr47/c3_20261211_013655/step3b_streams.json").read_text(encoding="utf-8"))
    pop = NS(X=pd.DataFrame(index=[10, 11, 12]), fold=np.array([2, 2, 2]))
    base = dict(auth=auth, contract=contract, pools=pools, references={k: "ref" for k in E.FOLDS}, tables={})
    monkeypatch.setattr(a0, "load", lambda reg: dict(base))
    monkeypatch.setattr(opaque_run, "load", lambda reg: dict(base))
    monkeypatch.setattr(MR, "Preserved", lambda: NS(pop=pop, producers=lambda c, a: (c, a), seal=dict(
        plan=dict(population="registered"), content_sha256="s", streams=tracked["streams"])))
    read = lambda what: lambda folder, name, manifest: seen.setdefault(f"{what}:{name}", (folder.as_posix(), len(manifest))) and _Stream()
    monkeypatch.setattr(S4A, "_arrays_read", read("npz"))
    monkeypatch.setattr(S4A, "_models_read", lambda folder, sha: seen.setdefault("models", (folder.as_posix(), sha)) and {
        a: {k: f"{a}{k}" for k in E.FOLDS} for a in E.ARMS})
    monkeypatch.setattr(evaluation, "outer_inputs", lambda reg: dict(release="r", comparators={
        a: {c: dict(status="near_feasible", actions=np.zeros(3)) for c in ("C_ref", "C_std")} for a in E.ARMS}))
    monkeypatch.setattr(curves, "bind", lambda *a, **k: dict(arrays=_Stream(y=np.zeros(3), rows=np.arange(3), fold=np.arange(3))))
    monkeypatch.setattr(curves, "_read", lambda folder, arc: _Stream(rows=np.arange(3)))
    monkeypatch.setattr(E, "_registry", lambda reg: dict(passed=isinstance(reg, REG.Registry)))
    calls = []

    def stub(name, value):
        def f(*a, **k):
            calls.append((name, a, k))
            return value(*a, **k) if callable(value) else value
        monkeypatch.setattr(E, name, f)
    ok = dict(passed=True)
    stub("rows_of", lambda pop_, pools_, seal, per_fold, registered: (
        dict(ok, rows=3, per=per_fold["0"]["eligible"], registered=registered), {k: pop.X.iloc[:1] for k in E.FOLDS}))
    stub("fitting_segment", ok)
    stub("authenticate", lambda objects, arm, k, pool, pop_, recorded: dict(recorded=recorded))
    stub("bundle", lambda objects, arm, k, models, site, cuts, X: (objects, models, site["site"], cuts))
    stub("upstream", lambda p, arm, k, b, X, refused, stored: ({}, dict(ok, refused=list(refused))))
    stub("site_table", None)
    stub("substitute", lambda d, fresh: (d, ok))
    stub("aligned", np.zeros(3))
    stub("references", ok)
    stub("standalone", lambda arm, spec, sites, *a: dict(ok, cut=[sites[k][0]["cut"] for k in E.FOLDS]))
    stub("decisions", lambda g, o, stored: [NS(name=n) for n in D.POLICIES])
    stub("decide", lambda dec, rows, y, fold, committed, reasons: dict(ok, committed=committed and committed[0]["tp"]))
    stub("bundles", ok)
    body = E.run("fitting.json", say=lambda *_: None)
    assert body["passed"] and body["fits"] == {} and body["population"]["per"] == 6406 and body["population"]["registered"] == "registered"
    b = [c[1] for c in calls if c[0] == "bundle"]
    assert len(b) == 10 and b[7][:4] == (("outer_2", "opaque"), "opaque", 2, "opaque2") and b[7][4]["site"] == "opaque.fold2"
    assert b[7][5] == tracked["streams"]["outer_2.opaque.score_b2"]["cuts"] and set(b[7][5]) == {"stage1", "stage3"}
    folds = body["upstream"]["opaque"]["folds"]
    recorded = folds["2"]["references"]["recorded"]                           # PR 47's digests: the MLP's is not the pool's
    assert len(recorded) == 3 and recorded[0] != recorded[1] == recorded[2] == tracked["bundles"]["outer_2"]["pool"]["reference_sha256"]
    assert len(set(body["upstream"]["glass"]["folds"]["2"]["references"]["recorded"])) == 1
    assert folds["2"]["refused"] == [11, 12] and folds["1"]["refused"] == []
    r = {c[1][0]: c[2] for c in calls if c[0] == "references"}
    assert r["glass"]["kept"] == "F.grid.margin@0.60x0.70" and r["opaque"]["kept"] == "F.grid.margin@0.80x0.70"
    assert r["glass"]["kept"] in r["glass"]["evaluation"]["policies"] and set(r["glass"]["locks"]["arms"]) == set(E.ARMS)
    assert set(r["opaque"]["comparator_lock"]["folds"]) == set("01234")
    assert {n: v["committed"] is None for n, v in body["policies"].items()} == {n: n == "G-2" for n in D.POLICIES}
    assert all(len(v["cut"]) == 5 for v in body["standalone"].values())
    assert seen["npz:outer.npz"][0].endswith("c4_20261213_173854/step4b_local") and seen["npz:outer.npz"][1] > 300
    assert "c4_20261213_152316" in seen["models"][0] and "c5_20261214_164848" in seen["npz:step5b_arrays.npz"][0]
