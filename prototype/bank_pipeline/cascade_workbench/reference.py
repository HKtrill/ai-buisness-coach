"""Authenticated access to the systems of the comparison manifest.

    from cascade_workbench import reference
    ref = reference.load("corrected_opaque", "development", fold=0)
    ref.value["bundle"], ref.value["X"], ref.value["sealed"], ref.provenance, ref.restrictions

``load`` works in this order, and stops at the first step that fails:

1. **Expected identity.** The sealed records are read and authenticated again and the manifest is derived from them
   (``manifest.authenticated``), never taken from the caller, a sidecar or the published copy. A changed record or an altered copy
   stops here.
2. **Permission.** The manifest entry must offer the scope, for this policy and fold. Any request for held-out rows is refused.
   No artifact has been touched yet.
3. **Bytes.** Every file the request needs is hashed as it is now, before anything is deserialized.
4. **The existing reader** of the pull request that wrote the file opens it, with its own checks.
5. **What only the opened object can show:** parents, schema, fitting references, cuts, rows and their order.

Nothing is remembered between calls: every ``load`` authenticates the records and hashes the files again. No system is ever replaced
by another one. What a call returns belongs to its caller: changing it reaches no trusted state, no other reference and no later call.
An edited reference is no longer evidence; load it again.

* ``Unauthorized``: the request is not permitted, whatever the files are.
* ``MissingArtifact``: a file is not in the store. Nothing is known to be wrong with it.
* ``AuthenticationError``: a file or object is here and is not the registered one.
* ``manifest.ManifestError``: the published manifest or a sealed record is stale or altered.

This layer opens and authenticates. It scores nothing and compares no score with a stored one: that is the reproduction gate."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from . import manifest as M

STORE_ENV = "CASCADE_WORKBENCH_STORE"
FOLDS, SCOPES = M.FOLDS, tuple(M.SCOPES)
TEST_WORDS = ("test", "held_out", "heldout", "holdout")


class AccessError(RuntimeError):
    """A reference could not be opened."""


class Unauthorized(AccessError):
    """The request is not permitted in PR 49."""


class MissingArtifact(AccessError):
    """An external artifact is not in the store."""


class AuthenticationError(AccessError):
    """A file or object is present and is not the registered one."""


def _need(ok: Any, message: str) -> None:
    if not ok:
        raise AuthenticationError(message)


@dataclass(frozen=True)
class _Trust:
    """What one operation relies on: the sealed sources and the manifest, authenticated together for this operation only.
    ``shared`` holds what an operation builds once and uses for several references. It ends with the operation."""
    sources: SimpleNamespace
    manifest: Mapping[str, Any]
    shared: Dict[Any, Any] = field(default_factory=dict)

    def once(self, key: Any, build: Callable[[], Any]) -> Any:
        if key not in self.shared:
            self.shared[key] = build()
        return self.shared[key]


def _trust() -> _Trust:
    return _Trust(*M.authenticated())


# =========================================================================== where the Git-ignored artifacts are
@dataclass(frozen=True)
class Stores:
    """A folder laid out like ``prototype/bank_pipeline`` (``research_logs/``, ``models/``, ...). By default it is that folder.
    A copy elsewhere must hold the run records beside their artifacts, because PR 47's readers look for both together."""
    root: Path = M.BANK

    @classmethod
    def find(cls, root: Optional[os.PathLike] = None) -> "Stores":
        """``root``, else ``$CASCADE_WORKBENCH_STORE``, else the repository."""
        chosen = root or os.environ.get(STORE_ENV) or M.BANK
        path = Path(chosen).expanduser().resolve()
        if not path.is_dir():
            raise MissingArtifact(f"the artifact store {path} does not exist (argument, ${STORE_ENV} or the repository)")
        return cls(path)

    def path(self, relative: str) -> Path:
        p = PurePosixPath(relative)
        if p.is_absolute() or ".." in p.parts or "\\" in relative or ":" in relative:
            raise AuthenticationError(f"{relative!r} is not a plain path below the store")
        return self.root / p


def check_file(artifact: Mapping[str, Any], stores: Stores) -> Path:
    """The artifact's path, after hashing the bytes it has now. A node output also needs its receipt, with the registered content.
    Never deserializes."""
    from feature_research import research_records as records
    from shared.pinned_artifacts import sha256_file
    path, receipt = stores.path(artifact["path"]), stores.path(artifact.get("receipt") or artifact["path"])
    for needed in (path, receipt):
        if not needed.is_file():
            raise MissingArtifact(f"{artifact['name']}: {needed.relative_to(stores.root).as_posix()} is not in the store {stores.root}. It is "
                                  f"kept on the research machine and not in Git. Point ${STORE_ENV} or Stores.find(...) at a store that has it")
    size, found = path.stat().st_size, sha256_file(path)
    _need(artifact["bytes"] in (None, size), f"{artifact['name']}: {artifact['path']} has {size} bytes and {artifact['bytes']} are registered "
                                             f"({artifact['pinned_by']}). It was not opened")
    _need(found == artifact["sha256"], f"{artifact['name']}: {artifact['path']} has SHA-256 {found[:16]}..., and {artifact['sha256'][:16]}... is "
                                       f"registered ({artifact['pinned_by']}). It was not opened")
    if receipt != path:
        try:
            content = records.read_run_record(receipt.parent.name, receipt.stem, root=receipt.parents[1])["content_sha256"]
        except (records.RecordError, ValueError, OSError) as exc:
            raise AuthenticationError(f"{artifact['name']}: its receipt does not authenticate: {exc}") from exc
        _need(content == artifact["receipt_sha256"], f"{artifact['name']}: its receipt {receipt.name} is not the registered one")
    return path


# =========================================================================== rows
def check_rows(what: str, expected, found) -> None:
    """``found`` must be exactly the registered rows in the registered order. The message says what is wrong with them."""
    want, got = np.asarray(expected), np.asarray(found)
    if want.shape == got.shape and np.array_equal(want, got):
        return
    missing, extra = np.setdiff1d(want, got), np.setdiff1d(got, want)
    twice = len(got) - len(np.unique(got))
    said = [f"{len(v):,} {label} (first {v[0]})" for v, label in ((missing, "missing"), (extra, "not registered")) if len(v)]
    said += [f"{twice:,} duplicated"] * bool(twice) + ["the same rows in another order"] * (not (len(missing) or len(extra) or twice))
    raise AuthenticationError(f"{what}: {', '.join(said)}")


def held_out_ids(population, source_rows: int) -> np.ndarray:
    """The row ids of the source table that are not training rows: numbers to refuse, without any value of those rows."""
    return np.setdiff1d(np.arange(source_rows), population.X.index.to_numpy())


def _population(t: _Trust):
    return t.once("population", lambda: _read_population(t))


def _read_population(t: _Trust):
    """The training rows through PR 47's registered reader, checked against the registered identity. The reader loads the whole table
    and redraws the stratified partition from its complete target column, held-out rows included, as it always has. Only training rows
    come back. No held-out row is scored or evaluated."""
    from corrected_cascade import execution as EX
    pop, want = EX.training_population(), t.manifest["populations"]["training"]["identity"]
    wrong = sorted(k for k in want if pop.identity.get(k) != want[k])
    _need(not wrong and set(pop.identity) == set(want), f"the training population is not the registered one: {', '.join(wrong)} differ")
    return pop


def _preserved(t: _Trust, stores: Stores):
    """PR 47's run through PR 48's reader: the sealed streams, authenticated array by array, and the node store. ``producers`` checks
    each node's receipt and bytes again whenever it opens one."""
    from selective_cascade.model_evidence.replay import Preserved
    return t.once(("preserved", stores.root), lambda: Preserved(
        stores.path(M.PR47), t.sources.seal["run"]["run_id"], population=_population(t)))


def _pool(t: _Trust, context: str):
    """The fitting pool of a context, rebuilt from the training rows."""
    from corrected_cascade import graph as G
    from shared.features.fitting import FittingPool

    def build():
        pop = _population(t)
        inside = G.contexts("excluded_block")[context].mask(pop.fold)
        return FittingPool(pop.X.loc[inside], pop.y.loc[inside], timeline=pop.timeline)
    return t.once(("pool", context), build)


# =========================================================================== what a load returns
@dataclass(frozen=True)
class Reference:
    """An authenticated reference. ``provenance`` names every file that was hashed for this call, the records behind it and the
    manifest it was derived with; the reproduction gate binds its result to these digests. ``entry``, ``provenance`` and the locks and
    cuts in ``value`` are copies made for this reference; its arrays and models were read for it alone."""
    id: str
    scope: str
    fold: Optional[int]
    value: Any
    entry: Mapping[str, Any]
    provenance: Mapping[str, Any]
    restrictions: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def role(self) -> str:
        return self.entry["role"]


class FrozenCascade:
    """A corrected full-population bundle. It scores new raw rows at native full coverage and nothing else.

    ``infer`` always uses the bundle that was authenticated. ``bundle`` gives an independent copy of it, made only when asked for, so
    an edited copy never answers in the name of the reference."""

    def __init__(self, bundle: Mapping[str, Any], population, source_rows: int):
        self._bundle, self._source_rows, self._held_out = bundle, source_rows, held_out_ids(population, source_rows)

    @property
    def bundle(self) -> Dict[str, Any]:
        return copy.deepcopy(self._bundle)

    @property
    def schema(self) -> List[str]:
        return list(self._bundle["schema"])

    def infer(self, X) -> Dict[str, np.ndarray]:
        """``corrected_stage4.inference.infer`` on rows that may be scored. A row id is the only trace of where a row comes from:
        held-out rows under new ids cannot be recognised."""
        from corrected_stage4 import inference
        if list(X) != self.schema:
            raise AuthenticationError(f"the raw columns are not the registered schema: {_columns(self.schema, list(X))}")
        closed = X.index.intersection(self._held_out)
        if len(closed):
            raise Unauthorized(f"{len(closed):,} row ids belong to held-out rows (first {closed[0]}), and PR 49 scores none. "
                               f"Give genuinely new rows ids outside the source range 0 to {self._source_rows - 1:,}")
        return inference.infer(self._bundle, X)


def _columns(want: List[str], got: List[str]) -> str:
    missing, extra = [c for c in want if c not in got], [c for c in got if c not in want]
    return "; ".join([f"missing {missing}"] * bool(missing) + [f"unexpected {extra}"] * bool(extra)) or "the same columns in another order"


# =========================================================================== permission
def _entry(t: _Trust, reference: str) -> Mapping[str, Any]:
    systems = t.manifest["systems"]
    if reference not in systems:
        raise Unauthorized(f"{reference!r} is not in the comparison manifest. Known: {', '.join(sorted(systems))}")
    return systems[reference]


def authorize(entry: Mapping[str, Any], scope: str, fold: Optional[int] = None, policy: Optional[str] = None) -> None:
    """Refuse a request the manifest does not offer. It reads no file."""
    name = entry["id"]
    if any(w in str(scope).lower() for w in TEST_WORDS):
        side = entry["test_side"]
        raise Unauthorized(f"{name}: PR 49 scores, evaluates and returns no held-out row. Registered test-side status: {side['registered']}. "
                           f"Owner: {side['owner']}. A registered future use gives no access here")
    if scope not in SCOPES:
        raise Unauthorized(f"{name}: unknown scope {scope!r}. Known: {', '.join(SCOPES)}")
    if policy is not None and policy != entry["policy"]["name"]:
        selective = scope == "inference" and entry["policy"]["kind"] == "full coverage"
        raise Unauthorized(f"{name}: its policy is {entry['policy']['name']!r}, not {policy!r}" + (
            f". New rows can use native full coverage only. A selective policy has no place here: {M.NO_LOCK}" if selective else ""))
    offer = entry["capabilities"][scope]
    if not offer["available"]:
        others = [s for s, c in entry["capabilities"].items() if c["available"]]
        raise Unauthorized(f"{name}: {scope} is not offered: {offer['reason']}. " + (
            f"Offered: {', '.join(others)}" if others else "Its files can be verified and its records read"))
    if scope == "development":
        if isinstance(fold, bool) or not isinstance(fold, (int, np.integer)) or int(fold) not in FOLDS:
            raise Unauthorized(f"{name}: development needs one registered outer fold, 0 to 4, not {fold!r}. Fold results are never pooled or "
                               "averaged into one policy")
    elif fold is not None:
        raise Unauthorized(f"{name}: {scope} uses a full-population artifact and takes no fold")


# =========================================================================== PR 47: corrected cascades
def _files(entry: Mapping[str, Any], *names: str, context: Optional[str] = None) -> List[Mapping[str, Any]]:
    found = [a for a in entry["artifacts"] if a["name"] in names or (context is not None and a.get("context") == context)]
    _need(found and set(names) <= {a["name"] for a in found}, f"{entry['id']}: the manifest lists no such artifact")
    return found


def _builders(objects) -> Tuple[Any, Any, Any]:
    s, r, p = objects
    return s.feature_state_.serving_builder, r.engineer, p.serving.pipeline


def _inference(t: _Trust, entry, stores: Stores, files: Mapping[str, Path], fold) -> Tuple[FrozenCascade, Dict[str, Any]]:
    """The frozen bundle through PR 47's reader, then its parents, cuts and fitting references against the sealed records."""
    from corrected_stage4 import step4b as S
    from corrected_cascade import graph as G
    src, arm = t.sources, entry["arm"]
    registered = src.step4b["frozen"]["artifacts"][arm]
    b = S.reload_bundle(files["bundle"].parent, registered)
    _need(b["schema"] == entry["input"]["schema"], f"{entry['id']}: the bundle's raw columns are not the registered schema: "
                                                   f"{_columns(entry['input']['schema'], b['schema'])}")
    producers = [f"full.{kind}" for kind in G.REQUEST_PRODUCERS[arm]]
    _need(b["parents"] == {n: src.seal["nodes"][n]["receipt_sha256"] for n in producers}, f"{entry['id']}: the bundle's parents are not the "
                                                                                          "sealed full-population producers")
    s, r, p = b["upstream"]
    _need((r.arm, p.arm) == dict(glass=("glass", "EBM"), opaque=("rf", "XGB"))[arm], f"{entry['id']}: the bundle holds the other arm's stages")
    cuts = dict(stage1=float(s.optimal_threshold), stage3=float(p.cut))
    _need(cuts == src.seal["full"][arm]["cuts"], f"{entry['id']}: the bundle's Stage 1 and 3 cuts are not the sealed ones")
    _need(b["models"]["reference"]["cut"] == src.step4b["locks"]["sites"][arm]["native"]["cut"], f"{entry['id']}: its Stage 4 cut is not the lock")
    pop, pool = _population(t), src.seal["bundles"]["full"]["pool"]["reference_sha256"]
    digests = {}
    for stage, builder in zip(("stage1", "router", "stage3"), _builders(b["upstream"])):
        ref = builder.reference_
        digests[stage] = ref.digest()
        _need(np.isin(np.asarray(ref.row_ids), pop.X.index.to_numpy()).all(), f"{entry['id']}: {stage} was fitted on rows outside the training "
                                                                              "population")
    _need(digests["router"] == digests["stage3"] == pool and (arm == "opaque" or digests["stage1"] == pool),
          f"{entry['id']}: a fitting reference is not the sealed full-population one")
    return FrozenCascade(b, pop, t.manifest["populations"]["training"]["source_rows"]), dict(
        population=pop.identity, parents=b["parents"], fitting_references=digests, locks=b["locks"])


def _development(t: _Trust, entry, stores: Stores, files: Mapping[str, Path], fold: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """One outer fold of a corrected cascade, from the readers PR 48's replay uses: its own three producers and Stage 4 lock, the raw
    rows, the sealed scores and everything PR 47 Step 4B stored for these rows. Nothing is scored."""
    from corrected_cascade import graph as G
    from corrected_stage4 import step4a as S
    from selective_cascade.completion import replay as E
    src, arm, context = t.sources, entry["arm"], f"outer_{fold}"
    name, site = f"{context}.{arm}.score_b{fold}", copy.deepcopy(src.parents["step4a_locks"]["sites"][arm][str(fold)])
    pop, p, pool = _population(t), _preserved(t, stores), _pool(t, context)
    p.request(name)                                        # its rows are this block's, and no producer was fitted on them
    objects = p.producers(context, arm)
    step4b = src.step4b["outer"]
    recorded = [x["identity"]["reference"]["sha256"] for x in step4b["sites"][f"{arm}.fold{fold}"]["trace"]["references"]]
    owned = E.authenticate(objects, arm, fold, pool, pop, recorded)
    block = pop.X.loc[np.asarray(pop.fold) == fold]
    eligible = objects[1].engineer.encode(block).eligible
    X, table = block.loc[eligible], p.streams.request(name)
    check_rows(f"{name}: the sealed rows", X.index, table.index)
    refused = p.streams.refused(name).copy()
    check_rows(f"{name}: the refused rows", block.index[~eligible], refused)
    models = S._models_read(files["stage4 fold models"].parent, src.parents["step4a_locks"]["archives"]["models"]["sha256"])
    bundle = E.bundle(objects, arm, fold, models[arm][fold], site, p.seal["streams"][name]["cuts"], X)
    _need(bundle["schema"] == entry["input"]["schema"], f"{name}: the raw columns are not the registered schema")
    mark = f"{arm}.fold{fold}."
    stored = {n[len(mark):]: v for n, v in S._arrays_read(files["stored outer scores"].parent, step4b["archive"]["file"],
                                                          step4b["archive"]["arrays"]).items() if n.startswith(mark)}
    check_rows(f"{name}: the rows Step 4B stored", X.index, stored["rows"])
    value = dict(bundle=bundle, X=X, refused=refused, stored=stored, sealed=dict(rows=table.index.to_numpy(), refused=refused, **{
        c: table[c].to_numpy(copy=True) for c in table if c not in ("block", "producers")}))
    return value, dict(population=pop.identity, context=context, request=name, seal=p.seal["content_sha256"], fitting_references={
        k: v["digest"] for k, v in owned.items()}, parents={f"{context}.{kind}": p.seal["nodes"][f"{context}.{kind}"]["receipt_sha256"]
                                                            for kind in G.REQUEST_PRODUCERS[arm]}, site=site["site"])


def _fixture(t: _Trust, entry, stores: Stores, files: Mapping[str, Path], fold) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The rows PR 47 replayed through the frozen bundle, in its order, with every output channel it recorded for them."""
    from corrected_cascade.streams import array_digest
    from corrected_stage4 import step4a as S
    replay, mark = t.sources.replay, f"{entry['arm']}."
    arrays = S._arrays_read(files["replay fixture"].parent, replay["archive"]["file"], replay["archive"]["arrays"])
    stored = {n[len(mark):]: v for n, v in arrays.items() if n.startswith(mark)}
    pop, rows = _population(t), stored["rows"]
    _need(array_digest(rows) == replay["report"][entry["arm"]]["rows_sha256"], f"{entry['id']}: other fixture rows, or another order")
    _need(np.isin(rows, pop.X.index).all(), f"{entry['id']}: a fixture row is not a training row")
    return dict(X=pop.X.loc[rows], stored=stored), dict(population=pop.identity, replay=replay["content_sha256"])


# =========================================================================== development rows shared by the stored policies
def _common(t: _Trust, arrays: Mapping[str, np.ndarray], what: str) -> Tuple[np.ndarray, np.ndarray]:
    """The rows and folds of a stored table, which must be the 32,033 registered development rows in their registered order."""
    from feature_research.stage4_nested import _array_digest
    want = t.manifest["populations"]["common_development"]
    rows, fold = np.asarray(arrays["rows"]), np.asarray(arrays["fold"])
    _need(len(rows) == want["rows"] and len(np.unique(rows)) == len(rows), f"{what}: {len(rows):,} rows, {len(np.unique(rows)):,} of them "
                                                                          f"distinct; {want['rows']:,} are registered")
    _need(_array_digest(rows) == want["digests"]["rows"], f"{what}: other rows, or the registered rows in another order")
    _need(_array_digest(fold) == want["digests"]["fold"], f"{what}: the rows are assigned to other folds")
    return rows, fold.astype(int)


def _selective(t: _Trust, entry, stores: Stores, files: Mapping[str, Path], fold: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The kept selective policy of a fold: its two locked cuts, and the native calls and margins they apply to."""
    from corrected_stage4 import step4a as S
    arm, arc = entry["arm"], t.sources.parents["step5b_evaluation"]["archive"]
    a = S._arrays_read(files["stored policies"].parent, arc["file"], arc["arrays"])
    rows, folds = _common(t, a, f"{entry['id']}: {arc['file']}")
    at = folds == fold
    return dict(rows=rows[at], cuts=copy.deepcopy(entry["policy"]["cuts"][str(fold)]), native=a[f"{arm}.native"][at],
                margin=a[f"{arm}.conf.margin"][at]), dict(lock=entry["policy"]["lock"], archive=arc["sha256"])


def _pr48(t: _Trust, entry, stores: Stores, files: Mapping[str, Path], fold: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """An executed PR 48 policy in one fold: its lock, and its stored outer actions and traces if it was scored."""
    from corrected_cascade.store import NodeStore
    from selective_cascade.model_evidence import dependencies as D
    name = entry["policy"]["name"]
    pol, p = D.POLICIES[name], t.sources.policies48[name]
    value = dict(lock=copy.deepcopy(p["locks"]["folds"][str(fold)]), status=p["locks"]["status"], outer=None)
    proof = dict(lock=p["locks"]["content_sha256"])
    if p["outer"] is not None:
        run, node = PurePosixPath(pol.run), pol.outer[len("node_"):]
        store = NodeStore(stores.path("research_logs/pr48") / run.parent, run.name)
        receipt = store.verify(node, p["outer"]["contract_sha256"])
        _need(receipt["content_sha256"] == p["outer"]["content_sha256"], f"{entry['id']}: the store's receipt is not the one the registered "
                                                                         "evaluation binds")
        a = store.load_arrays(node, p["outer"]["contract_sha256"])
        rows, folds = _common(t, a, f"{entry['id']}: its outer actions")
        value["outer"] = {k: v[folds == fold] for k, v in a.items()}
        proof["receipt"] = receipt["content_sha256"]
    return value, proof


def _standalone(t: _Trust, entry, stores: Stores, files: Mapping[str, Path], fold: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """A standalone comparator in one fold: its frozen lock, archived scores and calls."""
    from feature_research import research_records as records
    from feature_research.stage4_nested import _array_digest
    from selective_cascade import curves as CV
    path = files[f"fold {fold} scores"]
    run, unit, cell = path.parent.name, path.stem, entry["id"].split(".", 1)[1]
    root = M.BANK / "research_logs" / "pr47"
    rec = records.read_run_record(run, unit, root=root)
    _need(rec["content_sha256"] == t.sources.parents["step5a_handoff"]["body"]["units"][f"f{fold}_{cell}"], f"{unit} is not its handoff's unit")
    lock = records.read_run_record(run, unit + "_lock", root=root)
    _need(lock["content_sha256"] == rec["lock"], f"{unit}: another lock")
    a = CV._read(path.parent, rec["archive"])
    want = t.sources.step4b["outer"]["archive"]["arrays"][f"{entry['arm']}.fold{fold}.rows"]["sha256"]
    _need(_array_digest(a["rows"]) == want, f"{unit}: its rows are not the fold's registered rows in their registered order")
    return dict(lock=lock["frozen"], scores=a), dict(lock=lock["content_sha256"], unit=rec["content_sha256"])


# =========================================================================== PR 45 and PR 46: the fourth stage alone
def _stage4_pr45(t: _Trust, entry, stores: Stores, files: Mapping[str, Path], fold) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from feature_research import arbiter_freeze as F
    from upstream_regeneration.records import canonical
    src, (path,) = t.sources, files.values()
    old = M.HISTORICAL[entry["arm"]]
    art = F.load(path, entry["artifacts"][0]["sha256"])
    upstream = src.pr45["upstream"]
    _need((art["arm"], art["run"]) == (old, src.freeze45["run"]["run_id"]), f"{entry['id']}: the artifact is another arm's or run's")
    _need(art["training"]["rows"] == upstream["population"]["train_rows"] and art["training"]["positives"] ==
          upstream["population"]["train_positives"] and art["training"]["upstream_table_sha256"] == upstream["tables_sha256"][old],
          f"{entry['id']}: the artifact was fitted on another population or upstream table")
    _need(art["inputs"] == entry["input"]["schema"], f"{entry['id']}: the artifact reads other columns than registered, or in another order")
    _need(canonical(art["locks"]) == src.fit45["arms"][old]["locks"], f"{entry['id']}: other policy locks than registered")
    return art, dict(lock=src.fit45["content_sha256"], upstream_table=art["training"]["upstream_table_sha256"])


def _stage4_pr46(t: _Trust, entry, stores: Stores, files: Mapping[str, Path], fold) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The frozen policy. OPAQUE's model is opened with it; GLASS's EBM file also holds held-out labels and stays closed, and the policy
    needs only the ``stage3_raw`` column its caller supplies."""
    import hashlib
    import json
    from shared.stage4 import full_coverage as FC
    record = entry["records"][0]
    path = M.BANK / PurePosixPath(record["path"])
    if entry["artifacts"][0]["opened_by"]:
        policy, model = FC.load(path, record["file_sha256"], stores.root)
    else:
        raw, model = path.read_bytes(), None
        _need(hashlib.sha256(raw).hexdigest() == record["file_sha256"], f"{entry['id']}: the frozen policy file was altered")
        policy = json.loads(raw)
    _need(policy["inputs"] == entry["input"]["schema"], f"{entry['id']}: the policy reads other columns than registered, or in another order")
    _need(policy["cut"] == entry["policy"]["cuts"]["cut"] and policy["model"]["sha256"] == entry["artifacts"][0]["sha256"],
          f"{entry['id']}: another cut or model")
    return dict(policy=policy, model=model), dict(policy=record["file_sha256"])


# =========================================================================== the one entry point
def _plan(entry: Mapping[str, Any], scope: str, fold: Optional[int]) -> Tuple[Callable, List[Mapping[str, Any]]]:
    """The loader of a permitted request and every file it needs, so all of them are hashed before any is opened."""
    name = entry["id"]
    if name.startswith("corrected_"):
        if scope == "inference":
            return _inference, _files(entry, "bundle")
        if scope == "fixture":
            return _fixture, _files(entry, "replay fixture")
        return _development, _files(entry, "sealed streams", "stage4 fold models", "stored outer scores", context=f"outer_{fold}")
    if name.startswith("pr47_selective_reference"):
        return _selective, _files(entry, "stored policies")
    if name.startswith("pr48."):
        return _pr48, [a for a in entry["artifacts"] if a["opened_by"]]
    if name.startswith("standalone."):
        return _standalone, _files(entry, f"fold {fold} scores")
    return (_stage4_pr46 if name.startswith("pr46_") else _stage4_pr45), list(entry["artifacts"])


def load(reference: str, scope: str, *, fold: Optional[int] = None, policy: Optional[str] = None, stores: Optional[Stores] = None
         ) -> Reference:
    """The authenticated reference (module docstring). ``policy``: state it to be refused when the entry has another one."""
    return _load(_trust(), reference, scope, fold, policy, stores)


def _load(t: _Trust, reference: str, scope: str, fold: Optional[int], policy: Optional[str], stores: Optional[Stores]) -> Reference:
    from corrected_cascade.recovery import RecoveryError
    from corrected_cascade.store import StateError
    from corrected_cascade.streams import StreamError
    from corrected_stage4.step4a import Step4AError
    from feature_research.research_records import RecordError
    from selective_cascade.contract import ContractError
    from shared.stage4.contract import Stage4InputError
    entry = _entry(t, reference)
    authorize(entry, scope, fold, policy)
    fold = None if fold is None else int(fold)
    loader, needed = _plan(entry, scope, fold)
    stores = stores or Stores.find()
    files = {a["name"]: check_file(a, stores) for a in needed}
    try:
        value, proof = loader(t, entry, stores, files, fold)
    except AccessError:
        raise
    except FileNotFoundError as exc:
        raise MissingArtifact(f"{reference}: {exc}. The store must hold the run records beside the artifacts") from exc
    except (StateError, RecoveryError, StreamError, Step4AError, RecordError, ContractError, Stage4InputError, ValueError, KeyError) as exc:
        raise AuthenticationError(f"{reference}, {scope}{'' if fold is None else f' fold {fold}'}: the existing reader refused it: "
                                  f"{type(exc).__name__}: {exc}") from exc
    provenance = dict(manifest=t.manifest["content_sha256"], records=entry["records"], artifacts={
        a["name"]: dict(path=a["path"], sha256=a["sha256"]) for a in needed}, **proof)
    return Reference(reference, scope, fold, value, copy.deepcopy(dict(entry)), copy.deepcopy(provenance), tuple(entry["restrictions"]))


# =========================================================================== bytes only
def verify(reference: str, stores: Optional[Stores] = None) -> List[Dict[str, Any]]:
    """Every file of an entry by its bytes: ``verified``, or ``missing`` or ``failed`` with the reason. It opens nothing, so it also covers
    the historical files that ``load`` refuses."""
    return _verify(_trust(), reference, stores)


def _verify(t: _Trust, reference: str, stores: Optional[Stores]) -> List[Dict[str, Any]]:
    stores, out = stores or Stores.find(), []
    for a in _entry(t, reference)["artifacts"]:
        state = dict(reference=reference, name=a["name"], path=a["path"], sha256=a["sha256"])
        try:
            check_file(a, stores)
            out.append(dict(state, status="verified"))
        except MissingArtifact as exc:
            out.append(dict(state, status="missing", reason=str(exc)))
        except AccessError as exc:
            out.append(dict(state, status="failed", reason=str(exc)))
    return out


def requests(entry: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every request an entry offers, one per fold for development."""
    return [dict(scope=s, fold=k) for s, c in entry["capabilities"].items() if c["available"]
            for k in (FOLDS if s == "development" else (None,))]
