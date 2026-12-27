"""The authenticated loaders on a synthetic store that PR 45 to PR 48's own writers made and their own readers open.

No estimator is fitted or scored (``world``). Each negative test changes one thing and states what has to stop it. Two instruments
make the refusals checkable: ``opened`` counts every deserialization, and ``closed`` turns every reader into a failure."""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

import joblib
import numpy as np
import pytest

from cascade_workbench import manifest as M, reference as R
from cascade_workbench.__main__ import main
from cascade_workbench.tests import world as W

LOADS = [("corrected_glass", "development", 0), ("corrected_opaque", "development", 1), ("corrected_glass", "inference", None),
         ("corrected_opaque", "inference", None), ("corrected_opaque", "fixture", None), ("pr47_selective_reference.glass", "development", 0),
         ("pr48.OPAQUE-B0", "development", 1), ("standalone.ebm_engineered", "development", 0),
         ("pr45_baseline.glass", "stage4", None), ("pr45_baseline.opaque", "stage4", None),
         ("normalized_formula", "stage4", None), ("pr46_glass_b", "stage4", None), ("pr46_opaque_meta", "stage4", None)]
name_of = lambda v: "-".join(str(x) for x in v if x is not None) if isinstance(v, tuple) else None


@pytest.fixture(scope="module")
def master(tmp_path_factory):
    from corrected_cascade import execution as EX
    from selective_cascade.model_evidence.__main__ import FITS
    with EX.Meter() as meter:
        w = W.build(tmp_path_factory.mktemp("store"))
    assert not [c for c in FITS if meter.calls.get(c)], "the synthetic store must not fit anything"
    w.accepted = M.build()                                                              # the real manifest, before a test replaces it
    return w


@pytest.fixture
def world(master, tmp_path, monkeypatch):
    return W.install(W.clone(master, tmp_path / "store"), monkeypatch)


@pytest.fixture
def opened(monkeypatch):
    """Every file or buffer handed to a deserializer, in order. The readers all call these two functions."""
    seen, real = [], dict(joblib=joblib.load, numpy=np.load)
    monkeypatch.setattr(joblib, "load", lambda f, *a, **k: seen.append(f) or real["joblib"](f, *a, **k))
    monkeypatch.setattr(np, "load", lambda f, *a, **k: seen.append(f) or real["numpy"](f, *a, **k))
    return seen


@pytest.fixture
def closed(monkeypatch):
    """Any reader that is reached fails the test: file hashing, both deserializers, the population and scoring."""
    from corrected_cascade import execution as EX
    from corrected_stage4 import inference
    from selective_cascade.model_evidence import replay
    from shared import pinned_artifacts

    def reached(name):
        def stop(*a, **k):
            pytest.fail(f"a refused request reached {name}")
        return stop
    for obj, name in ((joblib, "load"), (np, "load"), (EX, "training_population"), (inference, "infer"), (replay, "Preserved"),
                      (pinned_artifacts, "sha256_file"), (R, "check_file"), (R, "_population")):
        monkeypatch.setattr(obj, name, reached(f"{getattr(obj, '__name__', obj)}.{name}"))


def get(w, request, **more):
    system, scope, fold = request
    return R.load(system, scope, fold=fold, stores=R.Stores(w.root), **more)


def needed(w, request):
    system, scope, fold = request
    return {a["name"]: a for a in R._plan(w.manifest["systems"][system], scope, fold)[1]}


# --------------------------------------------------------------------------- valid loads
@pytest.mark.parametrize("request_", LOADS, ids=name_of)
def test_a_registered_reference_loads_with_its_provenance(world, opened, request_):
    from corrected_cascade import execution as EX
    from selective_cascade.model_evidence.__main__ import FITS
    with EX.Meter() as meter:
        ref = get(world, request_)
    assert not [c for c in FITS if meter.calls.get(c)]
    assert (ref.id, ref.scope, ref.fold) == request_ and ref.restrictions and ref.role == ref.entry["role"]
    assert ref.provenance["manifest"] == world.manifest["content_sha256"]
    for name, a in ref.provenance["artifacts"].items():
        assert a["sha256"] == W.sha(world.root / a["path"]), name
    assert bool(opened) == (request_[0] != "pr46_glass_b"), "the instrument sees every reader; GLASS B's EBM file stays closed"


def test_a_development_fold_returns_its_own_models_rows_and_stored_values(world):
    for arm, k in (("glass", 0), ("opaque", 1)):
        ref = get(world, (f"corrected_{arm}", "development", k))
        v, raw = ref.value, world.raw[k]
        assert v["X"].equals(raw.X) and np.array_equal(v["refused"], raw.refused) and np.array_equal(v["stored"]["rows"], raw.X.index)
        assert v["bundle"]["arm"] == arm and v["bundle"]["models"]["reference"]["model"] == f"{arm}{k}"
        request = f"request/outer_{k}.{arm}.score_b{k}/stage3_raw"
        assert np.array_equal(v["sealed"]["stage3_raw"], world.arrays[request])
        assert ref.provenance["context"] == f"outer_{k}" and ref.provenance["population"] == world.pop.identity
        assert not np.isin(v["X"].index, world.pools[f"outer_{k}"].X_fit.index).any(), "a scored row was a fitting row"


def test_stored_policies_return_their_fold_and_no_label(world):
    ref = get(world, ("pr47_selective_reference.opaque", "development", 1))
    assert set(ref.value) == {"rows", "cuts", "native", "margin"} and np.array_equal(ref.value["rows"], world.raw[1].X.index)
    assert ref.value["cuts"] == M.build()["systems"]["pr47_selective_reference.opaque"]["policy"]["cuts"]["1"]
    b0 = get(world, ("pr48.OPAQUE-B0", "development", 0)).value
    assert np.array_equal(b0["outer"]["rows"], world.raw[0].X.index) and b0["lock"]["fold"] == 0 and "y" not in b0["outer"]


def test_every_request_the_real_manifest_offers_has_a_loader():
    offered = [(e, q) for e in M.build()["systems"].values() for q in R.requests(e)]
    for e, q in offered:
        R.authorize(e, q["scope"], q["fold"])
        loader, files = R._plan(e, q["scope"], q["fold"])
        assert callable(loader) and (files or e["id"] == "pr48.G-2"), (e["id"], q)
    assert len(offered) == 74 and {e["id"] for e, _ in offered}.isdisjoint({"pr39_cascade.glass", "linear_arbiter", "historical_crossover"})


# --------------------------------------------------------------------------- what a load returns belongs to its caller
def spoil(value):
    """Change everything that can be changed in place, at every depth."""
    import pandas as pd
    if isinstance(value, dict):
        for k in list(value):
            spoil(value[k])
            if isinstance(value[k], (int, float, str, bool, type(None))):
                value[k] = "changed by the caller"
        value["added"] = "by the caller"
    elif isinstance(value, (list, tuple)):
        for v in value:
            spoil(v)
        if isinstance(value, list):
            value.append("added by the caller")
    elif isinstance(value, np.ndarray) and value.size:
        value.flags.writeable = True
        value[...] = value.flat[0]
    elif isinstance(value, pd.DataFrame):
        value.iloc[:, 0] = value.iloc[0, 0]
    elif isinstance(value, NS):
        spoil(vars(value))


def everything(ref):
    """A digest of all a reference states: values, models, entry, provenance and restrictions."""
    value = ref.value.bundle if isinstance(ref.value, R.FrozenCascade) else ref.value
    return joblib.hash((ref.id, ref.scope, ref.fold, value, ref.entry, ref.provenance, ref.restrictions))


def test_changing_one_reference_changes_no_other_and_no_later_one(world):
    """Every kind of load, against one shared set of source records (``world.install``): only the loaders' own copies protect it."""
    asked = [*LOADS, ("corrected_glass", "development", 1), ("pr48.G-2", "development", 0), ("pr48.G-2", "development", 1)]
    held = {q: get(world, q) for q in asked}
    before = {q: everything(ref) for q, ref in held.items()}
    trusted = joblib.hash((world.source, world.manifest))
    for q in asked:
        ref = get(world, q)
        spoil(ref.value.bundle if isinstance(ref.value, R.FrozenCascade) else ref.value)
        spoil(ref.entry)
        spoil(ref.provenance)
        assert joblib.hash((world.source, world.manifest)) == trusted, f"{q}: the caller reached the trusted records"
    assert {q: everything(get(world, q)) for q in asked} == before, "a later load changed"
    assert {q: everything(ref) for q, ref in held.items()} == before, "a reference loaded earlier changed"


def test_an_edited_policy_lock_stays_with_its_caller(world):
    """The case the independent review reproduced: a cut of 0.31 set to 0.99 came back from the next load under the same lock."""
    first, other = (get(world, ("pr48.G-2", "development", k)) for k in (0, 1))
    first.value["lock"]["points"][0]["cuts"]["positive"] = .99
    again = get(world, ("pr48.G-2", "development", 0))
    assert again.value["lock"]["points"][0]["cuts"] == dict(positive=.31, negative=.22) == other.value["lock"]["points"][0]["cuts"]
    assert again.provenance["lock"] == first.provenance["lock"] == "g2-locks"


def test_an_edited_bundle_never_answers_for_the_frozen_cascade(world, monkeypatch):
    from corrected_stage4 import inference
    used = []
    monkeypatch.setattr(inference, "infer", lambda bundle, X: used.append((bundle["models"]["reference"]["cut"],
                                                                         bundle["upstream"][0].optimal_threshold)))
    cascade = get(world, LOADS[2]).value
    mine = cascade.bundle
    mine["models"]["reference"]["cut"], mine["upstream"][0].optimal_threshold = .99, .99
    cascade.schema.reverse()
    cascade.infer(world.pop.X.iloc[:2])
    assert used == [(W.NATIVE["glass"], W.CUTS["stage1"])] and cascade.bundle["models"]["reference"]["cut"] == W.NATIVE["glass"]
    with pytest.raises(AttributeError):
        cascade.bundle = mine


# --------------------------------------------------------------------------- bytes come first
CHANGED = [(q, n) for q, names in ((LOADS[0], ("sealed streams", "stage4 fold models", "stored outer scores", "outer_0.lr.stage",
                                               "outer_0.glass_router.router", "outer_0.ebm_producer.producer")),
                                   (LOADS[2], ("bundle",)), (LOADS[4], ("replay fixture",)), (LOADS[5], ("stored policies",)),
                                   (LOADS[6], ("b0_outer.streams",)), (LOADS[7], ("fold 0 scores",)), (LOADS[8], ("stage4",)),
                                   (LOADS[11], ("model",)), (LOADS[12], ("model",)))
           for n in names]


@pytest.mark.parametrize("request_, name", CHANGED, ids=lambda v: name_of(v) or str(v))
def test_changed_bytes_stop_before_any_deserializer(world, opened, request_, name):
    a = needed(world, request_)[name]
    path = world.root / a["path"]
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1                                                          # one bit: the size stays the registered one
    path.write_bytes(bytes(data))
    with pytest.raises(R.AuthenticationError, match="It was not opened"):
        get(world, request_)
    assert opened == [], "a deserializer ran on bytes that failed their digest"
    path.write_bytes(b"")
    with pytest.raises(R.AuthenticationError, match="0 bytes|SHA-256"):
        get(world, request_)
    assert opened == []


def _seal_receipt(path, **changes):
    """Change a receipt or record and give it a valid digest and sidecar again, as a careful forger would."""
    import hashlib
    from feature_research import research_records as records
    from upstream_regeneration.records import _text
    rec = json.loads(path.read_text(encoding="utf-8"))
    for k, v in changes.items():
        rec.setdefault(k, {}).update(v)
    rec["content_sha256"] = records.content_digest({k: v for k, v in rec.items() if k not in records.VOLATILE_KEYS})
    path.write_bytes(_text(rec))
    path.with_name(path.name + ".sha256").write_text(hashlib.sha256(_text(rec)).hexdigest() + "\n", encoding="ascii")
    return records.read_run_record(path.parent.name, path.stem, root=path.parents[1])


@pytest.mark.parametrize("request_, name", [(LOADS[0], "outer_0.lr.stage"), (LOADS[6], "b0_outer.streams")], ids=name_of)
def test_an_artifact_and_its_receipt_changed_together_are_refused(world, opened, monkeypatch, request_, name):
    """The local receipt authenticates on its own and vouches for the new bytes. The registered digest still does not."""
    a = needed(world, request_)[name]
    path, receipt = world.root / a["path"], world.root / a["receipt"]
    path.write_bytes(path.read_bytes() + b"x")
    key = name.rpartition(".")[2]
    changed = _seal_receipt(receipt, outputs={key: dict(file=path.name, sha256=W.sha(path), bytes=path.stat().st_size)})
    store = world.store if request_[0].startswith("corrected") else world.selective
    assert store.verify(name.rpartition(".")[0], changed["contract_sha256"])["outputs"][key]["sha256"] == W.sha(path), "not a fair forgery"
    with pytest.raises(R.AuthenticationError, match="It was not opened"):
        get(world, request_)
    # the published manifest changed with them: it is compared with the sealed records before anything is hashed
    body = json.loads(M.FILE.read_text(encoding="utf-8"))
    for x in body["systems"][request_[0]]["artifacts"]:
        if x["name"] == name:
            x.update(sha256=W.sha(path), bytes=path.stat().st_size, receipt_sha256=changed["content_sha256"])
    M.FILE.write_text(M.text(W.publish(world, body)), encoding="utf-8")
    with pytest.raises(M.ManifestError, match="stale or altered"):
        get(world, request_)
    assert opened == []


@pytest.mark.parametrize("request_, name", [(LOADS[0], "outer_0.lr.stage"), (LOADS[6], "b0_outer.streams")], ids=name_of)
def test_a_receipt_changed_alone_is_refused(world, opened, request_, name):
    a = needed(world, request_)[name]
    receipt = world.root / a["receipt"]
    _seal_receipt(receipt, outputs={name.rpartition(".")[2]: dict(bytes=1)})
    with pytest.raises(R.AuthenticationError, match="is not the registered one"):
        get(world, request_)
    receipt.write_text(receipt.read_text(encoding="utf-8").replace("contract_sha256", "contract_sha257"), encoding="utf-8")
    with pytest.raises(R.AuthenticationError, match="sidecar"):
        get(world, request_)
    assert opened == []


def test_a_file_that_changes_after_a_successful_load_is_refused(world):
    request_ = LOADS[5]
    path, first = world.root / needed(world, request_)["stored policies"]["path"], get(world, request_)
    good = path.read_bytes()
    path.write_bytes(good[:-1])
    with pytest.raises(R.AuthenticationError):
        get(world, request_)
    path.write_bytes(good)
    assert get(world, request_).provenance == first.provenance


# --------------------------------------------------------------------------- right bytes, wrong object
def rebundle(w, monkeypatch, arm="glass", **changes):
    """A frozen bundle with ``changes``, registered under its own digest: only the checks on the opened object can refuse it."""
    from corrected_stage4 import step4b as SB
    path = w.local / f"{arm}.joblib"
    b = {k: v for k, v in joblib.load(path).items() if k != "locks"}
    path.unlink()
    w.source.step4b["frozen"]["artifacts"][arm] = SB.freeze(w.local, {**b, **changes}, "fixture-locks")
    W.register(w, f"corrected_{arm}", "bundle", path)
    W.install(w, monkeypatch)


def _parents(w):
    good = {n: w.source.seal["nodes"][n]["receipt_sha256"] for n in ("full.lr", "full.glass_router", "full.ebm_producer")}
    return dict(good, **{"full.lr": w.source.seal["nodes"]["outer_0.lr"]["receipt_sha256"]})


def _stages(w, context="full", arm="glass", **cut):
    from corrected_cascade import graph as G
    import copy
    s, r, p = (copy.copy(w.objects[f"{context}.{kind}"][1]) for kind in G.REQUEST_PRODUCERS[arm])
    for k, v in cut.items():
        setattr(s if k == "optimal_threshold" else p, k, v)
    return s, r, p


@pytest.mark.parametrize("changes, said", [
    (lambda w: dict(parents=_parents(w)), "parents are not the sealed full-population producers"),
    (lambda w: dict(schema=list(w.pop.X)[::-1]), "raw columns are not the registered schema: the same columns in another order"),
    (lambda w: dict(context="outer_0"), "refused it"),
    (lambda w: dict(policy="selective"), "refused it"),
    (lambda w: dict(contracts={}), "refused it"),
    (lambda w: dict(upstream=_stages(w, context="outer_0")), "fitting reference is not the sealed full-population one"),
    (lambda w: dict(upstream=_stages(w, arm="opaque")), "holds the other arm's stages"),
    (lambda w: dict(upstream=_stages(w, cut=.44)), "Stage 1 and 3 cuts are not the sealed ones"),
    (lambda w: dict(models=dict(reference=dict(cut=.6))), "Stage 4 cut is not the lock")],
    ids=["parents", "column-order", "context", "policy", "feature-contract", "fitting-reference", "arm", "cuts", "stage4-lock"])
def test_a_registered_file_with_the_wrong_content_is_refused(world, monkeypatch, changes, said):
    rebundle(world, monkeypatch, **changes(world))
    with pytest.raises(R.AuthenticationError, match=said):
        get(world, LOADS[2])


@pytest.mark.parametrize("wrong", ["fold", "arm"])
def test_producers_of_another_fold_or_arm_are_refused(world, monkeypatch, wrong):
    """The stand-ins are real nodes of the same store. What refuses them is the fitting history they carry."""
    from selective_cascade.model_evidence.replay import Preserved
    real = Preserved.producers
    swap = dict(fold=lambda self, context, arm: real(self, "outer_1", arm),
                arm=lambda self, context, arm: real(self, context, dict(glass="opaque", opaque="glass")[arm]))[wrong]
    monkeypatch.setattr(Preserved, "producers", swap)
    with pytest.raises(R.AuthenticationError):
        get(world, LOADS[0])


def test_a_stage4_artifact_of_another_arm_or_population_is_refused(world, monkeypatch):
    path = world.frozen45["glass"]
    good = joblib.load(path)
    for change, said in ((dict(arm="blackbox"), "another arm"), (dict(inputs=good["inputs"][::-1]), "other columns than registered"),
                         (dict(locks={}), "other policy locks"), (dict(training=dict(good["training"], rows=8238)), "another population"),
                         (dict(training=dict(good["training"], upstream_table_sha256="table-blackbox")), "upstream table")):
        path.unlink()
        joblib.dump(dict(good, **change), path)
        W.register(world, "pr45_baseline.glass", "stage4", path)
        W.install(world, monkeypatch)
        with pytest.raises(R.AuthenticationError, match=said):
            get(world, LOADS[8])


def test_a_standalone_unit_its_handoff_does_not_bind_is_refused(world):
    _seal_receipt(world.standalone.with_suffix(".json"), archive=dict(sha256=W.sha(world.standalone)), lock_note={})
    with pytest.raises(R.AuthenticationError, match="is not its handoff's unit"):
        get(world, LOADS[7])


# --------------------------------------------------------------------------- populations and rows
def test_another_training_population_is_refused(world, monkeypatch):
    from corrected_cascade import execution as EX
    from tests.support import corrected_world as CW
    X, y, T = CW.population()
    for other in (X.iloc[::-1], X.iloc[:-60]):                                         # reordered, shortened
        monkeypatch.setattr(EX, "training_population", lambda other=other: EX.make_population(other, y.loc[other.index], T))
        for request_ in (LOADS[0], LOADS[2], LOADS[4]):
            with pytest.raises(R.AuthenticationError, match="training population is not the registered one"):
                get(world, request_)


ROWS = [("missing", lambda r: r[:-1]), ("not registered", lambda r: np.r_[r[:-1], 10 ** 6]), ("duplicated", lambda r: np.r_[r[:-1], r[0]]),
        ("another order", lambda r: np.r_[r[1], r[0], r[2:]])]


@pytest.mark.parametrize("said, change", ROWS, ids=[r[0].replace(" ", "-") for r in ROWS])
def test_the_message_names_what_is_wrong_with_the_rows(said, change):
    want = np.arange(100, 120)
    R.check_rows("rows", want, want.copy())
    with pytest.raises(R.AuthenticationError, match=said):
        R.check_rows("rows", want, change(want))


@pytest.mark.parametrize("said, change", ROWS, ids=[r[0].replace(" ", "-") for r in ROWS])
def test_stored_rows_must_be_the_sealed_rows(world, monkeypatch, said, change):
    """A re-registered Step 4B archive whose rows for one fold are wrong, and a policy table with the same fault."""
    from corrected_stage4 import step4a as S
    outer = world.source.step4b["outer"]["archive"]
    arrays = S._arrays_read(world.local, "outer.npz", outer["arrays"])
    arrays["glass.fold0.rows"] = change(arrays["glass.fold0.rows"]).astype(np.int64)
    (world.local / "outer.npz").unlink()
    outer.update(arrays=S._arrays_write(world.local, "outer.npz", arrays))
    outer["sha256"] = W.sha(world.local / "outer.npz")
    for arm in M.ARMS:
        W.register(world, f"corrected_{arm}", "stored outer scores", world.local / "outer.npz")
    table = world.source.parents["step5b_evaluation"]["archive"]
    stored = S._arrays_read(world.folder5b, table["file"], table["arrays"])
    n = len(change(stored["rows"]))
    stored = {k: v[:n] for k, v in stored.items()} | dict(rows=change(stored["rows"]).astype(np.int64))
    (world.folder5b / table["file"]).unlink()
    table.update(arrays=S._arrays_write(world.folder5b, table["file"], stored))
    table["sha256"] = W.sha(world.folder5b / table["file"])
    W.register(world, "pr47_selective_reference.glass", "stored policies", world.folder5b / table["file"])
    W.install(world, monkeypatch)
    with pytest.raises(R.AuthenticationError, match=f"rows Step 4B stored.*{said}"):
        get(world, LOADS[0])
    with pytest.raises(R.AuthenticationError, match="are registered|another order"):
        get(world, LOADS[5])


def test_rows_assigned_to_other_folds_are_refused(world, monkeypatch):
    world.manifest["populations"]["common_development"]["digests"]["fold"] = "0" * 64
    world.manifest = W.publish(world, world.manifest)
    W.install(world, monkeypatch)
    for request_ in (LOADS[5], LOADS[6]):
        with pytest.raises(R.AuthenticationError, match="assigned to other folds"):
            get(world, request_)


def test_a_reordered_fixture_is_refused(world, monkeypatch):
    world.source.replay["report"]["opaque"]["rows_sha256"] = "0" * 64
    with pytest.raises(R.AuthenticationError, match="other fixture rows, or another order"):
        get(world, LOADS[4])


# --------------------------------------------------------------------------- new rows through a frozen bundle
def test_only_rows_that_may_be_scored_reach_the_inference_reader(world, monkeypatch):
    from corrected_stage4 import inference
    calls = []
    monkeypatch.setattr(inference, "infer", lambda bundle, X: calls.append(list(X.index)) or {"rows": X.index.to_numpy()})
    cascade = get(world, LOADS[2]).value
    rows = world.pop.X.iloc[:3]
    held_out = int(R.held_out_ids(world.pop, world.manifest["populations"]["training"]["source_rows"])[0])
    with pytest.raises(R.Unauthorized, match="belong to held-out rows"):
        cascade.infer(rows.rename(index={rows.index[1]: held_out}))
    for wrong, said in ((rows[list(rows)[::-1]], "another order"), (rows.drop(columns="age"), "missing \\['age'\\]"),
                        (rows.assign(y=0), "unexpected \\['y'\\]")):
        with pytest.raises(R.AuthenticationError, match=said):
            cascade.infer(wrong)
    assert calls == []
    new = rows.set_axis(range(10 ** 6, 10 ** 6 + 3))
    cascade.infer(new)
    assert calls == [list(new.index)]


def test_the_real_reader_refuses_a_selective_or_foreign_bundle(world):
    from corrected_stage4 import inference
    bundle = get(world, LOADS[2]).value.bundle
    for change in (dict(policy="F.grid.margin@0.60x0.70"), dict(format="other")):
        with pytest.raises(Exception, match="unknown cascade or operating policy"):
            inference.infer({**bundle, **change}, world.pop.X.iloc[:2])


# --------------------------------------------------------------------------- permission comes before every file
@pytest.mark.parametrize("scope", ["test", "TEST", "held_out", "holdout", "test_split", "heldout-labels"])
def test_no_system_opens_the_held_out_split(world, closed, scope):
    for name, e in world.manifest["systems"].items():
        with pytest.raises(R.Unauthorized, match="scores, evaluates and returns no held-out row"):
            get(world, (name, scope, None))
        with pytest.raises(R.Unauthorized):
            get(world, (name, scope, 0))
    registered = world.manifest["systems"]["corrected_glass"]["test_side"]["registered"]
    with pytest.raises(R.Unauthorized, match=f"status: {registered}.*gives no access here"):
        get(world, ("corrected_glass", scope, None))


def test_a_selective_policy_is_never_offered_for_new_rows(world, closed):
    for name, e in world.manifest["systems"].items():
        if e["policy"]["kind"] == "selective":
            with pytest.raises(R.Unauthorized, match="no full-population lock exists"):
                get(world, (name, "inference", None))
    for policy in ("F.grid.margin@0.60x0.70", "R-1", "selective"):
        with pytest.raises(R.Unauthorized, match="no full-population lock exists"):
            get(world, ("corrected_glass", "inference", None), policy=policy)
    with pytest.raises(R.Unauthorized, match="its policy is"):
        get(world, ("pr48.R-1", "development", 0), policy="G-1")


@pytest.mark.parametrize("fold", [None, 5, -1, True, "0", 0.0, [0, 1], "mean"])
def test_development_needs_one_registered_fold(world, closed, fold):
    for name in ("corrected_glass", "pr47_selective_reference.glass", "pr48.R-1", "standalone.ebm_engineered"):
        with pytest.raises(R.Unauthorized, match="one registered outer fold"):
            get(world, (name, "development", fold))


@pytest.mark.parametrize("request_, said", [
    (("corrected_glass", "inference", 0), "takes no fold"), (("corrected_glass", "stage4", None), "never alone"),
    (("corrected_glass", "training", None), "unknown scope"), (("corrected", "inference", None), "not in the comparison manifest"),
    (("pr39_cascade.glass", "inference", None), "held-out labels"), (("pr39_cascade.opaque", "development", 0), "held-out labels"),
    (("historical_crossover", "stage4", None), "one does not exist"), (("linear_arbiter", "stage4", None), "no model was stored"),
    (("pr45_baseline.glass", "inference", None), "hold held-out labels"), (("pr46_glass_b", "development", 0), "no fold-specific version"),
    (("standalone.xgb_engineered", "inference", None), "never the fitted model")], ids=name_of)
def test_what_a_system_does_not_offer_is_refused_with_the_reason(world, closed, request_, said):
    with pytest.raises(R.Unauthorized, match=said):
        get(world, request_)


# --------------------------------------------------------------------------- absent is not wrong
@pytest.mark.parametrize("request_", LOADS, ids=name_of)
def test_a_missing_artifact_is_reported_as_missing(world, opened, request_):
    for a in needed(world, request_).values():
        path = world.root / a["path"]
        kept = path.read_bytes()
        path.unlink()
        with pytest.raises(R.MissingArtifact, match="is not in the store"):
            get(world, request_)
        path.write_bytes(kept)
    assert opened == []


def test_a_missing_receipt_is_reported_as_missing(world):
    (world.root / needed(world, LOADS[0])["outer_0.lr.stage"]["receipt"]).unlink()
    with pytest.raises(R.MissingArtifact, match="node_outer_0__lr.json"):
        get(world, LOADS[0])


def test_a_fold_that_is_not_in_the_store_is_not_replaced_by_another(world, monkeypatch, opened):
    world.manifest["systems"]["corrected_glass"]["artifacts"] += [
        a for a in world.accepted["systems"]["corrected_glass"]["artifacts"] if a.get("context") == "outer_2"]
    world.manifest = W.publish(world, world.manifest)
    W.install(world, monkeypatch)
    with pytest.raises(R.MissingArtifact, match="outer_2"):
        get(world, ("corrected_glass", "development", 2))
    assert opened == [] and get(world, LOADS[0]).fold == 0


# --------------------------------------------------------------------------- the store
def test_the_store_is_the_argument_then_the_variable_then_the_repository(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    monkeypatch.delenv(R.STORE_ENV, raising=False)
    assert R.Stores.find().root == M.BANK == R.Stores().root
    monkeypatch.setenv(R.STORE_ENV, str(tmp_path / "a"))
    assert R.Stores.find().root == (tmp_path / "a").resolve() and R.Stores.find(tmp_path / "b").root == (tmp_path / "b").resolve()
    with pytest.raises(R.MissingArtifact, match="does not exist"):
        R.Stores.find(tmp_path / "c")
    for path in ("/etc/passwd", "../x", "C:/x", "a\\b"):
        with pytest.raises(R.AuthenticationError, match="not a plain path"):
            R.Stores(tmp_path).path(path)


# --------------------------------------------------------------------------- the command line
def test_the_command_separates_passed_failed_and_missing(world, tmp_path, capsys):
    out, ids = tmp_path / "result.json", ["pr47_selective_reference.glass", "pr45_baseline.glass", "pr46_glass_b"]
    ask = ["verify", *ids, "--store", str(world.root)]
    assert main([*ask, "--out", str(out)]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["status"] == "passed" and result["manifest"] == world.manifest["content_sha256"]
    assert result["authentication"] == dict(status="passed", files=3, verified=3, missing=0, failed=0)
    assert result["loading"] == dict(status="not requested"), "nothing was opened, so nothing may say it was"
    assert main([*ask, "--out", str(out)]) == 1 and "never overwritten" in capsys.readouterr().err
    path = world.frozen45["glass"]
    kept = path.read_bytes()
    path.unlink()
    assert main(ask) == 2
    path.write_bytes(kept + b"x")
    assert main(ask) == 1 and "It was not opened" in capsys.readouterr().out
    assert main(["verify", "nope", "--store", str(world.root)]) == 1 and main(["show", "nope"]) == 1
    path.write_bytes(kept)
    assert main(["verify", "pr45_baseline.glass", "pr46_opaque_meta", "--load", "--store", str(world.root)]) == 0
