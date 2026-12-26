"""``replay.run`` from its first line to its last, on the real records.

Everything Git holds is the real thing: the population from the tracked CSV (32,033 common rows), the stream seal, Step 4A's site
locks, Step 4B's record, the Step 5B locks, the standalone cells' frozen locks, the comparator locks, the committed evaluations and
the policies' plans and locks. The arrays Git does not hold are made here, with the names, types and shapes their records state.
They are made consistent with each other, so the replay must pass, and one altered value must not. What needs a stored model is
replaced and has its own tests: the producers (``test_producers``) and the seven policies' stores (``test_decisions``)."""
import copy
import json
import subprocess
from types import SimpleNamespace as NS

import numpy as np
import pytest

from selective_cascade import contract as K
from selective_cascade import curves as CV
from selective_cascade.completion import record, replay as E
from selective_cascade.model_evidence import dependencies as D

LOGS = K.BANK / "research_logs"
ARCHIVES = dict(seal="pr47/c3_20261211_013655/step3b_streams", step4b="pr47/c4_20261213_173854/step4b_outer",
                step5b="pr47/c5_20261214_164848/step5b_evaluation", fixtures="pr47/c4_20261213_181405/step4br_replay",
                curves="pr48/c2_20261220_004101/node_comparator_curves", release="pr48/step4a_registry/0008_comparator_release")


def _record(name):
    return json.loads((LOGS / f"{ARCHIVES.get(name, name)}.json").read_text(encoding="utf-8"))


def _spec(name):
    """Every array a tracked record states: name -> (dtype, shape)."""
    body = _record(name)
    found = body.get("streams") if "outputs" in body else (body.get("archive") or body["arrays"])["arrays"]
    return {n: (v["dtype"], tuple(v["shape"])) for n, v in found.items()}


def _made(rng, spec, name):
    """One array of the recorded type and shape."""
    dtype, shape = spec[name]
    kind = np.dtype(dtype).kind
    if kind == "U":
        return rng.choice(["pass1", "pass2", "uncertain"], shape).astype(dtype)
    return (rng.random(shape) if kind == "f" else rng.integers(0, 2, shape)).astype(dtype)


@pytest.fixture(scope="module")
def population():
    from corrected_cascade import execution as EX
    from corrected_cascade import graph as G
    from shared.features.fitting import FittingPool
    pop, pools = EX.training_population(), {}
    for k in E.FOLDS:
        m = G.contexts("excluded_block")[f"outer_{k}"].mask(pop.fold)
        pools[k] = FittingPool(pop.X.loc[m], pop.y.loc[m], timeline=pop.timeline)
    return NS(pop=pop, pools=pools)


@pytest.mark.parametrize("arm", E.ARMS)
@pytest.mark.parametrize("k", E.FOLDS)
def test_the_rebuilt_references_are_the_ones_pr47_recorded(population, arm, k):
    """PR 47 Step 4B wrote down the fitting reference of each producer it loaded. Rebuilt here from the CSV and the registered
    early-stopping split, all 30 have the recorded digest; the five MLP ones are not the pool's."""
    sites = _record("step4b")["sites"][f"{arm}.fold{k}"]["trace"]["references"]
    recorded = [x["identity"]["reference"] for x in sites]
    want = E.expected_references(arm, population.pools[k])
    assert [want[n]["reference"].digest() for n in E.PRODUCERS] == [r["sha256"] for r in recorded]
    assert [len(want[n]["reference"].row_ids) for n in E.PRODUCERS] == [r["rows"] for r in recorded]
    pool = population.pools[k].reference.digest()
    assert [r["sha256"] == pool for r in recorded] == [arm == "glass", True, True]


def test_the_sealed_cuts_are_the_ones_step4b_traced():
    seal, outer = _record("seal"), _record("step4b")
    for arm in E.ARMS:
        for k in E.FOLDS:
            cuts = seal["streams"][f"outer_{k}.{arm}.score_b{k}"]["cuts"]
            assert outer["sites"][f"{arm}.fold{k}"]["trace"]["cuts"][:2] == [cuts["stage1"], cuts["stage3"]]


# --------------------------------------------------------------------------- the rehearsal
def _columns(rng, arm, k, X, refused, cut):
    """One fold's inference output: the columns, types and shapes Step 4B recorded for this arm and fold."""
    spec = {n[len(f"{arm}.fold{k}."):]: v for n, v in _spec("step4b").items() if n.startswith(f"{arm}.fold{k}.")}
    out = {n: _made(rng, spec, n) for n in spec if n != "refused"}
    assert spec["rows"][1] == (len(X),) and spec["refused"][1] == (len(refused),)
    u = np.round(cut + rng.normal(0, .2, len(X)), 6)
    d = (u >= cut).astype(np.int8)
    out.update({"rows": X.index.to_numpy(), "R.u": u, "R.cut": np.full(len(X), cut), "R.decision": d, "action": d.copy(),
                "R.confidence": np.abs(u - cut)})
    return out


@pytest.fixture(scope="module")
def world(population, tmp_path_factory):
    from corrected_cascade import streams
    from corrected_stage4 import recovery4b as B
    from corrected_stage4 import step4a as S
    from selective5b import analysis
    from selective5b import selective as sel
    from selective_cascade import comparators as C
    from selective_cascade import registry as REG
    from selective_cascade.closeout import record as CR
    from selective_cascade.model_evidence.__main__ import _identity
    from shared.features import asof
    from standalone5a import cells
    rng, pop, pools = np.random.default_rng(7), population.pop, population.pools
    fold, seal, contract = np.asarray(pop.fold).astype(int), _record("seal"), K.registration()
    auth, outer4b = K.authenticate(contract), _record("step4b")
    X, refused, out, arrays = {}, {}, {a: {} for a in E.ARMS}, {}
    sites = auth["parents"]["step4a_locks"]["sites"]
    for k in E.FOLDS:
        block = pop.X.loc[fold == k]
        ok = asof.encode(pools[k].reference, block).eligible
        X[k], refused[k] = block.loc[ok], block.index[~np.asarray(ok)].to_numpy()
        for arm in E.ARMS:
            o = out[arm][k] = _columns(rng, arm, k, X[k], refused[k], sites[arm][str(k)]["native"]["cut"])
            name = f"outer_{k}.{arm}.score_b{k}"
            arrays.update({f"request/{name}/{c}": o[c] for c in (*streams.REQUEST_COLUMNS, *streams.DERIVED) if c != "refused_rows"})
            arrays[f"request/{name}/refused_rows"] = refused[k]
    sealed = _spec("seal")
    assert all((v.dtype.str, v.shape) == sealed[n] for n, v in arrays.items())      # the sealed types, not convenient ones
    st = NS(request=lambda n: streams.request_table(arrays, seal["streams"][n], n), refused=lambda n: arrays[f"request/{n}/refused_rows"],
            historical_view=lambda t: streams.Streams.historical_view(None, t))
    tables = {a: {k: dict(fit=None, outer=S._table(st, st.request(f"outer_{k}.{a}.score_b{k}"))) for k in E.FOLDS} for a in E.ARMS}
    rows = np.concatenate([X[k].index.to_numpy() for k in E.FOLDS])
    folds, y = np.concatenate([np.full(len(X[k]), k) for k in E.FOLDS]), pop.y.loc[rows].to_numpy().astype(int)
    locks5b = B.b.read("c5_20261214_164848", "step5b_locks")["locks"]
    e5, spec = copy.deepcopy(auth["parents"]["step5b_evaluation"]), CR.specification()
    chain, curves, archive, comparators, folder = REG.Registry().verify(inputs=False), dict(rows=rows, y=y, fold=folds), {}, {}, {}
    cell_locks = {}
    for arm in E.ARMS:
        cols = {c: E.aligned(out[arm], c, rows, folds) for c in out[arm][0] if out[arm][0][c].ndim == 1}
        d, eta = cols["R.decision"], cols["policy.primary.eta"]
        conf = dict(reliability=sel.reliability_confidence(eta), margin=sel.margin_confidence(cols["R.u"], cols["R.cut"]))
        curves.update({f"{arm}.native": d, **{f"{arm}.conf.{o}": v for o, v in conf.items()}})
        given = dict(d=d, score=cols["R.score"], u=cols["R.u"], cut=cols["R.cut"], confidence=cols["R.confidence"],
                     eta=dict(primary=eta, control=cols["policy.control.eta"]))
        ran = [p for p in analysis.policies(dict(arms={arm: given}, fold=folds), locks5b, arm) if p.available]
        families = {n.split(".names.")[1]: shape[0] for n, (_, shape) in _spec("step5b").items() if n.startswith(f"{arm}.names.")}
        kept = spec["references"]["corrected_selective"]["operating_point"][arm]
        for f, count in families.items():
            mine = [p for p in ran if p.name == f or p.name.startswith((f + "@", f + ".") if f != "C" else "C.")]
            assert len(mine) == count, (f, len(mine), count)              # the real locks give exactly the stored policies
            archive[f"{arm}.names.{f}"] = np.array([p.name for p in mine]).astype("<U64")
            archive[f"{arm}.counts.{f}"] = np.array([analysis.fold_counts(y, folds, p.a, d) for p in mine])
            assert archive[f"{arm}.counts.{f}"].shape == _spec("step5b")[f"{arm}.counts.{f}"][1]
        by_name = {p.name: p.a for p in ran}
        for n in _spec("step5b"):
            if n.startswith(f"{arm}.actions."):
                archive[n] = np.asarray(by_name[n[len(f"{arm}.actions."):]]).astype(np.int8)
        e5["arms"][arm]["policies"][kept]["pooled"] = C.action_point(y, by_name[kept])
        cl = chain.find("comparator_locks", arm)["body"]["comparators"]
        cell = CV.STANDALONE[arm]
        issued = {}
        for k in E.FOLDS:
            lock = _record(f"pr47/c5_20261214_130252/step5a_f{k}_{cell}_lock")["frozen"]
            unit = {n: v for n, v in _spec(f"pr47/c5_20261214_130252/step5a_f{k}_{cell}").items()}
            issued[k] = dict(rows=X[k].index.to_numpy(), **cells.issue(cells.specifications()[cell], lock, rng.random(len(X[k]))))
            assert {n: (np.asarray(v).dtype.str, np.asarray(v).shape) for n, v in issued[k].items()} == unit
        cell_locks[cell] = issued
        full, own = CV.standalone_curve_arrays(issued, rows)
        curves.update({f"{arm}.standalone.full": full, f"{arm}.standalone.confidence": own})
        status = _record("release")["body"]["arms"][arm]
        comparators[arm] = {
            "C_ref": dict(status=status["C_ref"]["status"], actions=C.outer_actions(cl["C_ref"], d, conf, folds)),
            "C_std": dict(status=status["C_std"]["status"], actions=None if f"{arm}.C_std.action" not in _spec("release") else
                          C.outer_actions(cl["C_std"], full, dict(own=own), folds))}
        folder[arm] = cl
    p = NS(pop=pop, seal=seal, streams=st, producers=lambda context, arm: (context, arm), request=lambda name: None,
           requests=lambda: [n for n, s in seal["streams"].items() if s.get("usable")])
    assert len(p.requests()) == 50
    fitting = tmp_path_factory.mktemp("fitting") / "replay.json"
    total = dict(requests=25, rows=158956, passed=25, max_abs_diff=dict(stage3_raw=0.0), mismatches=dict(stage2_decision=0))
    fitting.write_text(json.dumps(dict(kind="pr48_step4b_replay", identity=_identity(seal), passed=True, fits={}, failed_requests=[],
                                       replay=dict(glass=total, opaque=total))), encoding="utf-8")
    data = {a: dict(contract=contract, auth=auth, pools=pools, references={k: pools[k].reference.digest() for k in E.FOLDS},
                    tables=tables[a]) for a in E.ARMS}
    data["opaque"]["tables"] = {k: dict(fit=None, outer=t["outer"][[c for c in t["outer"] if c not in ("route", "router_confidence")]])
                                for k, t in tables["opaque"].items()}
    inp = dict(preserved=p, glass=data["glass"], opaque=data["opaque"], contract=contract, auth=auth, spec=spec,
               models={a: {k: dict(reference=dict(cut=sites[a][str(k)]["native"]["cut"])) for k in E.FOLDS} for a in E.ARMS},
               sites=sites, step4b={f"{a}.fold{k}.{c}": v for a in E.ARMS for k in E.FOLDS
                                    for c, v in dict(out[a][k], refused=refused[k]).items()},
               step4b_content=outer4b["content_sha256"], step4b_references={a: {k: ["0"] * 3 for k in E.FOLDS} for a in E.ARMS},
               outer=dict(comparators=comparators, release="release"), comparator_locks={a: dict(comparators=folder[a]) for a in E.ARMS},
               seal=curves, locks5b=locks5b, evaluation5b=e5, archive5b=archive, tracked=CR.tracked(), stored=lambda name: name,
               registry_replay=lambda: dict(results=dict(all=True), passed=True))
    assert {f"{a}.fold{k}.{c}" for a in E.ARMS for k in E.FOLDS for c in out[a][k]} | {
        f"{a}.fold{k}.refused" for a in E.ARMS for k in E.FOLDS} == set(_spec("step4b"))
    return NS(inp=inp, out=out, fitting=fitting, rows=rows, issued=cell_locks)


@pytest.fixture
def staged(world, monkeypatch):
    """The replay with what needs a stored model replaced: the producers hand back their recorded output, the policies pass."""
    monkeypatch.setattr(E, "authenticate", lambda objects, arm, k, *a: {n: dict(checks=dict(ok=True)) for n in E.PRODUCERS})
    monkeypatch.setattr(E, "bundle", lambda objects, arm, k, *a: (arm, k))
    monkeypatch.setattr(E, "score", lambda b, X: {c: v.copy() for c, v in world.out[b[0]][b[1]].items()})
    monkeypatch.setattr(CV, "_read", lambda folder, arc: next(
        world.issued[c][k] for c in world.issued for k in E.FOLDS if arc["file"].startswith(f"step5a_f{k}_{c}") or f"f{k}_{c}" in arc["file"]))

    def decide(dec, rows, y, fold, committed, reasons):
        t = dict(passed=True, lock_status=dec.locks["status"], locks_reproduced={str(k): True for k in E.FOLDS})
        assert (committed is None) == (dec.name == "G-2") and set(dec.locks["folds"]) == set("01234") and reasons
        if committed is None:
            return dict(t, outer="not scored (see unavailable)")
        assert set(committed[1]) == set("01234") and dec.stored == dec.name and committed[0]["tp"] > 0
        return dict(t, outer=dict(max_abs_diff=0.0), actions={})
    monkeypatch.setattr(E, "decide", decide)
    monkeypatch.setattr(E, "bundles", lambda pop: dict(passed=True, arms={}))
    return world


def _run(w, tmp_path, inp=None, name="progress.jsonl"):
    said = []
    try:
        return E.run(w.fitting, inp or w.inp, said.append, tmp_path / name), said
    except BaseException as exc:
        return exc, said


def _lines(tmp_path, name="progress.jsonl"):
    return [json.loads(x) for x in (tmp_path / name).read_text(encoding="utf-8").splitlines()]


def test_the_whole_replay_runs_on_the_real_records_and_is_recorded(staged, tmp_path, monkeypatch):
    body, said = _run(staged, tmp_path)
    assert not isinstance(body, BaseException), body
    assert body["passed"] and E.failed(body) == [] and body["fits"] == {} and set(body["policies"]) == set(D.POLICIES)
    assert {n for f in body["upstream"].values() for v in f["folds"].values() for n in E.noted(v, "storage")} == {"sealed_stream.stage2_decision"}
    assert body["references"]["glass"]["step5b"]["replayed"] == sum(
        s[0] for n, (_, s) in _spec("step5b").items() if n.startswith("glass.names."))
    assert body["standalone"]["glass"]["C_std"]["note"] and body["standalone"]["opaque"]["C_std"]["mismatched"] == 0
    kept = _lines(tmp_path)
    done = [x for x in kept if x["event"] == "unit finished"]
    assert len([x for x in done if "fold" in x]) == 10 and all(x["passed"] and x["differences"] == [] for x in done)
    assert (kept[0]["event"], kept[-1]["event"], kept[-1]["units_finished"]) == ("replay started", "replay finished", len(done))
    assert sum("reproduced" in x and "NOT" not in x for x in said) == len(done) == 27 and not any("NOT" in x for x in said)
    # and it is recorded; the last digit of a parallel forest's scores does not make a second run another result
    real = record.write
    monkeypatch.setattr(record, "write", lambda name, b, root=None, **kw: real(name, b, tmp_path / "pr48", **kw))
    results = iter([body, *(copy.deepcopy(body) for _ in range(2))])
    monkeypatch.setattr(E, "run", lambda fitting, progress=None: next(results))
    first = record.execute_replay(staged.fitting, tmp_path / "one.json")
    assert first["status"] == "written" and first["progress"] == str(tmp_path / "replay_progress.jsonl")
    saved = record.read(record.REPLAY, tmp_path / "pr48")
    assert "seconds" not in saved and "within_tolerance" not in json.dumps(saved)
    peak = body["upstream"]["opaque"]["folds"]["3"]["stored_step4b"]
    again = copy.deepcopy(body)
    again["upstream"]["opaque"]["folds"]["3"]["stored_step4b"].update(max_abs_diff=2.2e-16, within_tolerance=dict(rf_p1=2.2e-16))
    more = copy.deepcopy(again)
    more["policies"]["R-1"]["actions"] = dict(positive=1)
    assert peak["max_abs_diff"] == 0.0
    results = iter([again, more])
    monkeypatch.setattr(E, "run", lambda fitting, progress=None: next(results))
    second = record.execute_replay(staged.fitting, tmp_path / "two.json")
    assert (second["status"], second["content_sha256"]) == ("reproduced", first["content_sha256"])
    with pytest.raises(K.ContractError, match="end_to_end_replay is not reproduced"):
        record.execute_replay(staged.fitting, tmp_path / "three.json")
    listed = subprocess.run(["git", "status", "--porcelain", "--", "research_logs"], cwd=K.BANK, capture_output=True, text=True).stdout
    assert "c6_" not in listed                                                # the rehearsal left nothing in the repository


def test_every_changed_link_is_found_and_the_others_still_run(staged, tmp_path, monkeypatch):
    """One altered value in each place the later links read: the replay names each of them in one run."""
    inp = dict(staged.inp)
    inp["step4b"] = dict(inp["step4b"], **{"glass.fold2.R.u": inp["step4b"]["glass.fold2.R.u"] + np.r_[1e-3, np.zeros(6398)]})
    seal = dict(inp["seal"], **{"opaque.native": 1 - inp["seal"]["opaque.native"]})
    seal["glass.standalone.full"] = np.r_[1 - seal["glass.standalone.full"][:4], seal["glass.standalone.full"][4:]]
    archive = dict(inp["archive5b"], **{"glass.actions.native": np.r_[-1, inp["archive5b"]["glass.actions.native"][1:]].astype(np.int8)})
    comps = copy.copy(inp["outer"]["comparators"])
    comps["opaque"] = dict(comps["opaque"], C_std=dict(comps["opaque"]["C_std"], actions=np.zeros(32033, np.int8)))
    table = inp["glass"]["tables"][4]["outer"].copy()
    table.iloc[0, list(table).index("route")] = "elsewhere"
    glass = dict(inp["glass"], tables={**inp["glass"]["tables"], 4: dict(fit=None, outer=table)})
    inp.update(seal=seal, archive5b=archive, outer=dict(inp["outer"], comparators=comps), glass=glass)
    body, _ = _run(staged, tmp_path, inp)
    assert not isinstance(body, BaseException) and body["passed"] is False
    found = {(d["boundary"], d.get("column")) for d in E.failed(body)}
    assert {("upstream.glass.folds.2.stored_step4b", "R.u"), ("boundary.glass.folds.4", "route"), ("references.opaque.native", "native"),
            ("references.glass.step5b", "native.actions"), ("standalone.glass.sealed_curves", "full"),
            ("standalone.opaque.C_std", None)} <= found
    assert not any("policies" in b for b, _ in found)
    monkeypatch.setattr(E, "run", lambda fitting, progress=None: body)
    monkeypatch.setattr(record, "write", lambda *a, **kw: pytest.fail("a failed replay must not be recorded"))
    with pytest.raises(K.ContractError, match=r"the replay found \d+ differences: .*stored_step4b.R.u: 1 of 6,399 rows differ"):
        record.execute_replay(staged.fitting, tmp_path / "failed.json")
    assert json.loads((tmp_path / "failed.json").read_text(encoding="utf-8"))["passed"] is False
    route, = [x for x in _lines(tmp_path) if x.get("step") == "Stage 4 input tables" and x.get("passed") is False]
    assert route["differences"][0]["sample"][0]["expected"] == "elsewhere" and route["arm"] == "glass"


def test_a_broken_identity_in_a_later_fold_stops_and_costs_no_earlier_fold(staged, tmp_path, monkeypatch):
    """The course of the revision 2 run on Windows: five GLASS folds with a difference, then a refused OPAQUE reference."""
    step4b = {n: v + 1e-3 if n.startswith("glass.") and n.endswith(".R.score") else v for n, v in staged.inp["step4b"].items()}

    def refuse(objects, arm, k, *a):
        K.require(arm == "glass", f"outer_{k}.{arm}: a producer's fitting reference is not the registered one")
        return {}
    monkeypatch.setattr(E, "authenticate", refuse)
    exc, said = _run(staged, tmp_path, dict(staged.inp, step4b=step4b))
    assert isinstance(exc, K.ContractError) and "outer_0.opaque" in str(exc)
    kept = _lines(tmp_path)
    folds = [x for x in kept if x["event"] == "unit finished" and "fold" in x]
    assert [(x["arm"], x["fold"], x["passed"]) for x in folds] == [("glass", k, False) for k in E.FOLDS]
    for x in folds:
        d, = x["differences"]
        assert (d["boundary"], d["column"], d["difference"]) == ("stored_step4b", "R.score", "substantive") and len(d["sample"]) == 5
        assert d["mismatched"] == d["expected_shape"][0] and d["max_abs_diff"] == pytest.approx(1e-3) and d["tolerance"] == 1e-9
    assert kept[-1]["event"] == "replay stopped" and kept[-1]["during"] == dict(
        step="corrected producers and PR 47 Stage 4", arm="opaque", fold=0)
    assert sum("NOT REPRODUCED" in x for x in said) == 5 and any("R.score: 6,406 of 6,406 rows differ" in x for x in said)


def test_a_fold_pr47_refuses_does_not_hide_the_other_folds(staged, tmp_path, monkeypatch):
    good = E.score

    def score(b, X):
        if b == ("glass", 1):
            raise ValueError("EBM additive: 3 differences, first (0,): 1.0 vs 2.0, max 1.0")
        return good(b, X)
    monkeypatch.setattr(E, "score", score)
    exc, _ = _run(staged, tmp_path)
    assert isinstance(exc, K.ContractError) and "refused glass fold 1" in str(exc)
    folds = [x for x in _lines(tmp_path) if x["event"] == "unit finished" and "fold" in x]
    assert len(folds) == 10 and [(x["arm"], x["fold"]) for x in folds if not x["passed"]] == [("glass", 1)]
    assert "EBM additive: 3 differences" in next(x for x in folds if not x["passed"])["differences"][0]["reason"]


def test_an_interruption_and_a_second_attempt_keep_the_first_lines(staged, tmp_path, monkeypatch):
    def score(b, X):
        raise KeyboardInterrupt
    monkeypatch.setattr(E, "score", score)
    for n in (1, 2):
        exc, _ = _run(staged, tmp_path)
        kept = _lines(tmp_path)
        assert isinstance(exc, KeyboardInterrupt) and sum(x["event"] == "replay stopped" for x in kept) == n
        assert kept[-1]["during"]["arm"] == "glass" and kept[-1]["error"].startswith("KeyboardInterrupt")
