"""What the reproduction gate computes again, unit by unit, and what every unit owes.

This module contains no scoring code. PR 47's producers, inference and traces and PR 48's replay do the work, on references that
``cascade_workbench.reference`` has authenticated. A unit returns blocks. A block is one registered comparison, field by field
(``contracts``), and says whether its values were ``recomputed`` or only ``authenticated``.

``obligations`` derives from the sealed records which blocks, fields and rows an arm must have. A block that is not there is reported
as missing; it cannot vanish.

=============  =====================================================================================================
unit           content
=============  =====================================================================================================
population     the training rows, their schema, the partition graph and the 32,033 common development rows
pair_i_j       a context that leaves out two blocks: its pool, its producers and both sealed requests
outer_k        the same for an outer fold, then its raw rows through Stages 1 to 4 against every stored output
policies       the native calls, the kept selective policy and their operating points, from the outer scores made here
fixture        the frozen full-population bundle on PR 47's 160 rows: serial, in other batches, under new row ids
=============  =====================================================================================================

``OUTSIDE`` names what the gate does not reproduce, and why. No unit fits a model, writes a model or scores a held-out row."""
from __future__ import annotations

import copy
import json
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import contracts as C
from . import manifest as M
from . import reference as R

SCOPES = {
    "population": "authenticated training population, raw schema and ordered rows",
    "partition": "partition graph, contexts and sealed request inventory",
    "stored identities": "stored models, archives, receipts, parents, cuts and fitting references",
    "scoring requests": "the arm's 25 sealed scoring requests: Stages 1 to 3 on their training rows",
    "outer replay": "the five outer folds from raw rows through Stages 1 to 4",
    "policies": "native full coverage and the kept selective policy",
    "traces": "mathematical traces",
    "serial fixture": "the 160 rows of the frozen full-population bundle, serial, every channel",
    "batches": "the same rows in other batches and under new row ids",
    "operating points": "registered aggregate operating points"}
#: not part of the gate of a corrected reference. Nothing here blocks it, and it proves nothing about these systems
OUTSIDE = {
    "PR 39, PR 45 and PR 46 references": "historical and experimental roles on other features. PR 39 is verified by identity (phase1)",
    "PR 48 policies": "their stored actions are authenticated by the loader. PR 48's end-to-end replay reproduced them in run "
                      "c6_20261226_134034; that is no obligation of the corrected references",
    "standalone comparators": "PR 47 never stored their fitted models, so no raw row can be scored",
    "other Step 5B policies": "PR 47 kept one selective policy per arm. The rest are evidence only",
    "refits": "Step 2B fits nothing. contracts.retraining reports refits apart, and they never decide a gate",
    "held-out rows": "PR 49 scores none"}
#: the columns of a fresh outer replay that the policies need
KEPT = ("rows", "R.decision", "R.score", "R.u", "R.cut", "R.confidence", "policy.primary.eta", "policy.control.eta")
POINT = ("coverage", "precision", "npv", "effective_recall", "selective_risk")
CELLS = ("tp", "fp", "fn", "tn", "kept", "rows", "positives")
RESIDUALS = ("lr_additive", "lr_probability", "lr_flag", "ebm_additive", "ebm_raw", "ebm_flag")
BATCHES = ("full", "subset", "singleton", "reverse")
STEP4A = "research_logs/pr47/"


# =========================================================================== blocks
def block(name: str, scope: str, comparison: str, expected: Mapping[str, Any], observed: Mapping[str, Any],
          rows: Optional[Sequence[int]] = None, *, cuts: Optional[Mapping[str, float]] = None, scheme: str = "archive", recomputed: bool = True,
          decides: bool = True, note: str = "") -> Dict[str, Any]:
    """One registered comparison. The sealed function that defines it runs on the same arrays; if it disagrees with the field-level
    result, the block fails."""
    fields = C.compare(comparison, expected, observed, rows, cuts=cuts, scheme=scheme)
    status, sealed = C.verdict(fields), C.registered(comparison, expected, observed, cuts=cuts)
    if sealed is not None and sealed["passed"] != (status in (C.EXACT, C.QUALIFIED)):
        status, note = C.FAILED, f"{sealed['reader']} and the field-level contract disagree. {sealed['said']}"
    return _finish(name, scope, comparison, fields, status, sealed, recomputed, decides, note, 0 if rows is None else len(rows))


def _finish(name, scope, comparison, fields, status, sealed=None, recomputed=True, decides=True, note="", rows=0) -> Dict[str, Any]:
    assert scope in SCOPES, scope
    return dict(block=name, scope=scope, comparison=comparison, evidence="recomputed" if recomputed else "authenticated", decides=decides,
                rows=rows, status=status, sealed_reader=sealed, note=note, fields=fields)


def _flat(values: Mapping[str, Any]) -> Dict[str, Any]:
    """Identities as single comparable values: a nested one becomes its canonical JSON text."""
    from corrected_cascade.execution import jsonable
    return {str(k): json.dumps(jsonable(v), sort_keys=True) if isinstance(v, (dict, list, tuple)) else v for k, v in values.items()}


def identity(name: str, scope: str, expected: Mapping[str, Any], observed: Mapping[str, Any], *, recomputed: bool = False, note: str = "",
             rows=None, scheme: str = "archive") -> Dict[str, Any]:
    return block(name, scope, "identity", _flat(expected), _flat(observed), rows, recomputed=recomputed, note=note, scheme=scheme)


def _residual(name: str, c: Mapping[str, Any]) -> Dict[str, Any]:
    """A check of ``contributions.request_trace`` as a field. The two flag checks are exact away from their cut."""
    flag = "at_the_cut" in c
    differing = c["at_the_cut"] + c["mismatched"] if flag else c["nonzero"]
    return dict(field=name, rule="flag" if flag else "tolerance", tolerance=c.get("tolerance", 1e-9), rows=c["rows"], values=c["rows"],
                expected_digest=None, observed_digest=None, digest_equal=None, differing=differing, beyond=c["mismatched"], largest=c.get("max"),
                row_ids=c["mismatched_rows"][:C.LISTED], rows_are="row ids", status=C.FAILED if not c["passed"] else C.QUALIFIED if differing
                else C.EXACT, reason="" if not differing else "the rebuilt value is not bit-equal: a sum of terms rounds differently")


def trace_blocks(arm: str, sealed: Mapping[str, Any], live: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The fixture trace through ``verify4b.check_trace``: equal, except the order of the conditions inside a GLASS rule, and the
    additive error, which must stay within 1e-9."""
    from corrected_stage4 import verify4b as V
    audit: List[Dict[str, Any]] = []
    try:
        V.check_trace(arm, sealed, live, audit)
        said, passed = "", True
    except (ValueError, RuntimeError) as exc:
        said, passed = str(exc)[:300], False
    bad = [a for a in audit if a["kind"] == "structural"]
    order = [a for a in audit if a["kind"] == "conjunction order"]
    reader = dict(reader="corrected_stage4.verify4b.check_trace", passed=passed, said=said)
    left = {k: v for k, v in V.canonical(sealed).items() if k not in ("feature_seconds", "additive_error")}
    right = {k: v for k, v in V.canonical(live).items() if k not in ("feature_seconds", "additive_error")}
    f = C.field("identity", "trace", json.dumps(left, sort_keys=True), json.dumps(right, sort_keys=True))
    f = {k: v for k, v in f.items() if k not in ("expected", "observed")}
    if order and not bad:
        f.update(rule="condition order", beyond=0, status=C.QUALIFIED, reason=f"{len(order)} rules list the same conditions in another order")
    elif bad:
        f.update(reason="differs at " + ", ".join(a["path"] for a in bad[:C.LISTED]), beyond=len(bad))
    ok = passed or not (bad or C.verdict([f]) not in (C.EXACT, C.QUALIFIED))
    out = [_finish("fixture trace", "traces", "identity", [f], C.verdict([f]) if ok else C.FAILED, reader)]
    if arm == "glass":
        r = next(a for a in audit if a["kind"] == "residual")
        v = r["live"]
        out.append(_finish("fixture trace: additive error", "traces", "residual", [dict(
            field="additive_error", rule="tolerance", tolerance=r["limit"], rows=0, values=1, expected_digest=None, observed_digest=None,
            digest_equal=None, differing=int(bool(v)), beyond=int(not r["accepted"]), largest=v, row_ids=[], status=C.FAILED if not r["accepted"]
            else C.QUALIFIED if v else C.EXACT, reason="largest residual of the additive form" if v else "")], C.FAILED if not r["accepted"] else
            C.QUALIFIED if v else C.EXACT, reader))
    return out


# =========================================================================== what an arm owes
def units(arm: str) -> List[str]:
    from corrected_cascade import graph as G
    pairs = sorted(c for c in G.contexts("excluded_block") if c.startswith("pair_"))
    return ["population", *pairs, *(f"outer_{k}" for k in M.FOLDS), "policies", "fixture"]


def step4a(t: R._Trust) -> Dict[str, Any]:
    """PR 47 Step 4A's stored outer scores: the archive that Step 4B's registration pins and its record describes."""
    from corrected_stage4 import step4b as S
    from corrected_stage4.pin4b import SHA256
    from feature_research import research_records as records

    def read():
        with M._sealed():
            reg = json.loads((M.BANK / M.PR47 / S.REG).read_text(encoding="utf-8"))
            M.require(records.content_digest({"registration": reg}) == SHA256, "the Step 4B registration is not the pinned one")
            rec = records.read_run_record(S.C4, "step4a_scores", root=M.BANK / M.PR47)
            M.require(rec["content_sha256"] == reg["records"][S.C4]["step4a_scores"], "step4a_scores is not the record Step 4B pins")
        file = rec["archive"]["file"]
        return dict(record=rec["content_sha256"], arrays=rec["archive"]["arrays"], artifact=dict(
            name="Step 4A outer scores", path=f"{M.PR47}{S.C4}/{file}", sha256=reg["archives"][f"{S.C4}/{file}"], bytes=None,
            opened_by="corrected_stage4.step4a._arrays_read", pinned_by="corrected_stage4.pin4b.SHA256 -> step4b_execution_v1.json"))
    return t.once("step4a", read)


def _same_batch(names) -> Dict[str, str]:
    """Step 4B's column -> Step 4A's column, exactly as ``step4b.outer`` pairs them."""
    return {**{n: n for n in names if n.startswith(("R.", "B.", "policy."))}, "rows": "rows", "action": "R.decision",
            "stage2_decision": "route", "stage1_proba": "p1"}


def _requests(t: R._Trust, arm: str, context: str) -> List[str]:
    return [n for n, s in t.sources.seal["streams"].items() if s["context"] == context and s["arm"] == arm]


def obligations(t: R._Trust, arm: str) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """unit -> block -> its scope, comparison, rows and fields. A field's value is its registered digest, or None if no record has one."""
    from corrected_cascade import graph as G
    seal, arrays, man = t.sources.seal, t.sources.seal["archive"]["arrays"], t.manifest
    kept = man["systems"][f"pr47_selective_reference.{arm}"]
    outer, replay, five = (t.sources.step4b["outer"]["archive"]["arrays"], t.sources.replay["archive"]["arrays"],
                           t.sources.parents["step5b_evaluation"]["archive"]["arrays"])
    none = lambda names: {str(n): None for n in names}
    digests = lambda src, mark: {n[len(mark):]: v["sha256"] for n, v in src.items() if n.startswith(mark)}
    want = lambda scope, comparison, fields, rows=0, decides=True: dict(scope=scope, comparison=comparison, fields=fields, rows=int(rows),
                                                                        decides=decides)
    kinds, out = G.REQUEST_PRODUCERS[arm], {}
    common = man["populations"]["common_development"]
    out["population"] = {
        "training population": want("population", "identity", none([*man["populations"]["training"]["identity"], "source_rows", "raw table"])),
        "raw schema": want("population", "identity", none(["columns"])),
        "partition graph": want("partition", "identity", none(["contexts", "requests", "checks"])),
        "common development rows": want("population", "identity", {n: five[n]["sha256"] for n in ("rows", "fold", "y")}, common["rows"]),
        "outer block counts": want("population", "identity", none(f"fold {k}: {c}" for k in M.FOLDS for c in COUNTS))}
    for context in units(arm)[1:-2]:
        blocks = {
            "context": want("partition", "identity", none(seal["bundles"][context]["pool"])),
            "producers": want("stored identities", "identity", none([*(f"{context}.{x}" for x in ("pool", *kinds)), "stage1 cut", "stage3 cut",
                                                                     "router base rate"])),
            "fitting references": want("stored identities", "identity", none(["stage1", "router", "stage3", "rows outside the context"]))}
        for name in _requests(t, arm, context):
            have, n = digests(arrays, f"request/{name}/"), seal["streams"][name]["rows"]
            rows = {c: have.pop(c) for c in ("rows", "refused_rows")}
            blocks[f"{name}: rows"] = want("scoring requests", "identity", rows)
            blocks[name] = want("scoring requests", "request", have, n)
            if arm == "glass":
                blocks[f"{name}: trace"] = want("traces", "residual", none(RESIDUALS), n)
        if context.startswith("outer_"):
            k = int(context[-1])
            name, n = f"{context}.{arm}.score_b{k}", common["folds"][str(k)] if isinstance(common["folds"], Mapping) else common["folds"][k]
            n = n["rows"] if isinstance(n, Mapping) else n
            stored = digests(outer, f"{arm}.fold{k}.")
            blocks["outer rows against the sealed request"] = want("outer replay", "outer", digests(arrays, f"request/{name}/"), n)
            blocks["outer rows against Step 4B"] = want("outer replay", "outer", stored, n)
            blocks["outer rows against Step 4A, same batch"] = want("outer replay", "same_batch", none(_same_batch(stored)), n)
            blocks["outer trace against Step 4B"] = want("traces", "identity", none(["trace"]), decides=False)
        out[context] = blocks
    out["policies"] = {
        "replayed rows": want("policies", "identity", {n: five[n]["sha256"] for n in ("rows", "fold")}, common["rows"]),
        "native calls and margins": want("policies", "outer", {n: five[f"{arm}.{n}"]["sha256"] for n in ("native", "conf.margin")},
                                         common["rows"]),
        "selective actions": want("policies", "identity", none(["actions"]), common["rows"]),
        "selective counts": want("policies", "identity", none(["counts"]), 0),
        "native: counts": want("operating points", "identity", none(CELLS)),
        **{f"{p}: operating point": want("operating points", "aggregate", none(POINT)) for p in ("native", kept["policy"]["name"])}}
    fixture, mark = digests(replay, f"{arm}."), f"{arm}."
    size = seal["full"][arm]["rows"]
    batch = {"full": size, "subset": -(-size // 5), "singleton": 1, "reverse": size}
    out["fixture"] = {
        "bundle": want("stored identities", "identity", none([*(f"full.{x}" for x in kinds), "stage1 cut", "stage3 cut", "stage4 cut",
                                                               "stage1 reference", "router reference", "stage3 reference", "schema"])),
        "serial": want("serial fixture", "serial", fixture, size),
        "full-population seal": want("serial fixture", "fixture_upstream", digests(arrays, f"full/{arm}/"), size),
        "fixture trace": want("traces", "identity", none(["trace"])),
        **({"fixture trace: additive error": want("traces", "residual", none(["additive_error"]))} if arm == "glass" else {}),
        **{f"batch: {b}": want("batches", "serial" if b == "full" else "other_batch", fixture if b == "full" else none(fixture), n)
           for b, n in batch.items()},
        "new row ids": want("batches", "other_batch", none(fixture), 8),
        "refusals": want("batches", "identity", none(["row before the first eligible day", "rows on a shared contact day"]))}
    return json.loads(json.dumps(out))


COUNTS = ("eligible", "eligible_positives", "refused", "refused_positives", "rows", "folds", "labels", "no_outer_row_in_the_fitting_pool")


# =========================================================================== the units
def _graph() -> Any:
    from corrected_cascade import graph as G
    return G.build("excluded_block")


def _outer_pools(t: R._Trust) -> Dict[int, Any]:
    return {k: R._pool(t, f"outer_{k}") for k in M.FOLDS}


def _policies_archive(t: R._Trust, stores: R.Stores, arm: str) -> Dict[str, np.ndarray]:
    """PR 47 Step 5B's stored policies, after the byte check the loader makes."""
    from corrected_stage4 import step4a as S
    entry, arc = t.manifest["systems"][f"pr47_selective_reference.{arm}"], t.sources.parents["step5b_evaluation"]["archive"]

    def read():
        path = R.check_file(R._files(entry, "stored policies")[0], stores)
        return S._arrays_read(path.parent, arc["file"], arc["arrays"])
    return t.once("step5b arrays", read)


def population(t: R._Trust, stores: R.Stores, arm: str, kept) -> List[Dict[str, Any]]:
    from corrected_cascade import graph as G
    from data.bank_database import DEFAULT_CSV_PATH
    from selective_cascade.completion import replay as E
    from upstream_regeneration.records import file_sha256_lf
    pop, want, g, seal = R._population(t), t.manifest["populations"]["training"], _graph(), t.sources.seal
    source = int(want["source_rows"])
    out = [identity("training population", "population", {**want["identity"], "source_rows": source, "raw table": E.CSV_LF},
                    {**pop.identity, "source_rows": _table_rows(DEFAULT_CSV_PATH), "raw table": file_sha256_lf(DEFAULT_CSV_PATH)},
                    recomputed=True, note="the raw table's digest is taken with LF line endings"),
           identity("raw schema", "population", dict(columns=t.manifest["systems"][f"corrected_{arm}"]["input"]["schema"]),
                    dict(columns=list(pop.X)))]
    mine = lambda reqs, get: sorted([n, get(r, "context"), get(r, "block")] for n, r in reqs.items() if get(r, "arm") == arm)
    sealed = lambda r, f: r[f]
    built = lambda r, f: getattr(r, dict(block="target").get(f, f))
    out.append(identity("partition graph", "partition", dict(
        contexts=sorted(seal["bundles"]), requests=mine(seal["streams"], sealed), checks=True), dict(
            contexts=sorted(g.contexts), requests=mine(g.requests, built), checks=all(c["passed"] for c in G.verify(g))), recomputed=True))
    per_fold = t.once("per fold", lambda: _per_fold(t))
    a = _policies_archive(t, stores, arm)
    found, raw = t.once("outer rows", lambda: E.rows_of(pop, _outer_pools(t), a, per_fold, want["identity"]))
    ids = np.concatenate([raw[k].index.to_numpy(np.int64) for k in M.FOLDS])
    fresh = dict(rows=ids, fold=np.concatenate([np.full(len(raw[k]), k, a["fold"].dtype) for k in M.FOLDS]),
                 y=pop.y.loc[ids].to_numpy().astype(a["y"].dtype))
    out.append(identity("common development rows", "population", {n: a[n] for n in fresh}, fresh, rows=ids, recomputed=True,
                        note="each outer block encoded as of its contact day against its own fold's fitting pool"))
    expected, observed = {}, {}
    for k in M.FOLDS:
        r = found["folds"][str(k)]
        for c in COUNTS:
            count = c in per_fold[str(k)] and c in r
            expected[f"fold {k}: {c}"] = per_fold[str(k)][c] if count else True
            observed[f"fold {k}: {c}"] = r[c] if count else r["checks"][c]
    out.append(identity("outer block counts", "population", expected, observed, recomputed=True))
    return out


def _table_rows(path) -> int:
    with open(path, "rb") as fh:
        return sum(1 for line in fh if line.strip()) - 1


def _per_fold(t: R._Trust) -> Mapping[str, Mapping[str, int]]:
    from selective_cascade import contract as K
    with M._sealed():
        return K.authenticate(t.sources.contract)["registrations"]["pr47_development_comparisons"]["populations"]["corrected_outer"]["per_fold"]


def node_receipt(p, node: str) -> str:
    """The content digest of a node's receipt, after PR 47's store checked the receipt and hashed the node's outputs. The manifest does
    not list the nodes of the pair contexts, so a missing one and an altered one are told apart here."""
    from corrected_cascade.recovery import RecoveryError
    from corrected_cascade.store import StateError
    from feature_research.research_records import RecordError
    try:
        return p.receipt(node)["content_sha256"]
    except (StateError, RecoveryError, RecordError, OSError, ValueError, KeyError, RuntimeError) as exc:
        place = p.store.node_dir(node)
        kind = R.MissingArtifact if isinstance(exc, FileNotFoundError) or not any(place.rglob("*")) else R.AuthenticationError
        raise kind(f"{node}: {type(exc).__name__}: {exc}"[:400]) from exc


def _references(arm: str, pool, objects) -> Dict[str, Any]:
    """The fitting references a context's producers hold, against the ones built again from the raw rows."""
    from selective_cascade.completion import replay as E
    s, r, p = objects
    want, inside = E.expected_references(arm, pool), np.concatenate([np.asarray(pool.X_history.index), np.asarray(pool.X_fit.index)])
    held = dict(zip(E.PRODUCERS, (s.feature_state_.serving_builder.reference_, r.engineer.reference_, p.serving.pipeline.reference_)))
    outside = sum(int((~np.isin(np.asarray(ref.row_ids), inside)).sum()) for ref in held.values())
    return identity("fitting references", "stored identities", {**{n: w["reference"].digest() for n, w in want.items()},
                                                                "rows outside the context": 0},
                    {**{n: ref.digest() for n, ref in held.items()}, "rows outside the context": outside}, recomputed=True,
                    note="the MLP's reference leaves out its early-stopping rows by design" if arm == "opaque" else "")


def context(t: R._Trust, stores: R.Stores, arm: str, name: str, kept) -> List[Dict[str, Any]]:
    """One context: its pool and producers, then every sealed request it scored, and the outer replay for an outer fold."""
    from corrected_cascade import graph as G, streams
    from selective_cascade.model_evidence import contributions as T
    p, pool, pop = R._preserved(t, stores), R._pool(t, name), R._population(t)
    seal, requests = p.seal, _requests(t, arm, name)
    nodes = [f"{name}.{x}" for x in ("pool", *G.REQUEST_PRODUCERS[arm])]
    receipts = {n: node_receipt(p, n) for n in nodes}
    fold = R._load(t, f"corrected_{arm}", "development", int(name[-1]), None, stores).value if name.startswith("outer_") else None
    objects = stage, router, producer = fold["bundle"]["upstream"] if fold else p.producers(name, arm)
    first = seal["streams"][requests[0]]
    base = float(router.router.training_base_rate)
    cuts = dict(stage1=float(stage.optimal_threshold), stage3=float(producer.cut))
    out = [identity("context", "partition", seal["bundles"][name]["pool"], pool.identity(), recomputed=True),
           identity("producers", "stored identities", {**{n: first["producers"][n] for n in nodes}, "stage1 cut": first["cuts"]["stage1"],
                                                       "stage3 cut": first["cuts"]["stage3"], "router base rate": first["router_base_rate"]},
                    {**receipts, "stage1 cut": cuts["stage1"], "stage3 cut": cuts["stage3"],
                     "router base rate": base}, note="receipts and output bytes were read again; the cuts are the loaded models'"),
           _references(arm, pool, objects)]
    for request in requests:
        s, mark = seal["streams"][request], f"request/{request}/"
        sealed = {n[len(mark):]: v for n, v in p.streams.arrays.items() if n.startswith(mark)}
        _, X = p.request(request)                                  # refuses a block that was in the producers' fitting context
        rows = pop.X.loc[np.asarray(pop.fold) == s["block"]]
        eligible = router.engineer.encode(rows).eligible
        out.append(identity(f"{request}: rows", "scoring requests", {c: sealed.pop(c) for c in ("rows", "refused_rows")}, dict(
            rows=rows.index[eligible].to_numpy(np.int64), refused_rows=rows.index[~eligible].to_numpy(np.int64)), recomputed=True,
            scheme="stream"))
        again = streams._rescore(*objects, arm, X)
        again.update(router_base_rate=np.full(len(X), base), router_score=streams.route_transform(
            again["stage2_decision"], again["stage2_confidence"], base))
        ids = X.index.to_numpy(np.int64)
        out.append(block(request, "scoring requests", "request", sealed, again, ids, cuts=s["cuts"], scheme="stream"))
        if arm == "glass":
            _, record = T.request_trace(request, seal, stage, producer, X, sealed)
            fields = [_residual(n, record["checks"][n]) for n in RESIDUALS]
            out.append(_finish(f"{request}: trace", "traces", "residual", fields, C.verdict(fields), dict(
                reader="selective_cascade.model_evidence.contributions.request_trace", passed=record["passed"], said=""), rows=len(ids)))
    return out + (_outer(t, stores, arm, int(name[-1]), fold, kept) if fold else [])


def _outer(t: R._Trust, stores: R.Stores, arm: str, k: int, ref: Mapping[str, Any], kept) -> List[Dict[str, Any]]:
    """Raw outer rows through the new-row path and Stage 4, against the seal, Step 4B's stored columns and Step 4A's scores. ``ref``: the
    fold's authenticated development reference."""
    from corrected_stage4 import inference, step4a as S
    b, X = ref["bundle"], ref["X"]
    out = inference.infer(b, X)
    info = inference.trace(b, X, out, training=True)               # raises when a rebuilt score, route or call differs
    ids, fresh = out["rows"], dict(out, refused=np.asarray(ref["refused"]), refused_rows=np.asarray(ref["refused"]))
    mark, a4 = f"request/outer_{k}.{arm}.score_b{k}/", step4a(t)
    sealed = {n[len(mark):]: v for n, v in R._preserved(t, stores).streams.arrays.items() if n.startswith(mark)}

    def read():
        path = R.check_file(a4["artifact"], stores)
        return S._arrays_read(path.parent, path.name, a4["arrays"])
    four = t.once("step4a arrays", read)
    at = four[f"{arm}.fold"] == k
    pairs = _same_batch(out)
    stored = t.sources.step4b["outer"]["sites"][f"{arm}.fold{k}"]["trace"]
    kept(k, {c: out[c] for c in KEPT if c in out})
    return [
        block("outer rows against the sealed request", "outer replay", "outer", sealed, {c: fresh[c] for c in sealed if c in fresh}, ids,
              scheme="stream"),
        block("outer rows against Step 4B", "outer replay", "outer", ref["stored"], {c: v for c, v in fresh.items() if c != "refused_rows"}, ids),
        block("outer rows against Step 4A, same batch", "outer replay", "same_batch", {c: four[f"{arm}.{old}"][at] for c, old in pairs.items()},
              {c: out[c] for c in pairs}, ids),
        dict(trace_blocks(arm, stored, info)[0], block="outer trace against Step 4B", decides=False,
             note="reported only: no registered comparison repeats the outer traces")]


def policies(t: R._Trust, stores: R.Stores, arm: str, kept) -> List[Dict[str, Any]]:
    """The policies on the scores this run made. The registered analysis applies PR 47's Step 5B locks; the cuts in the manifest must
    give the same actions, and the counts and operating points must be the recorded ones."""
    from selective5b import analysis, selective as sel
    from selective_cascade import comparators as K
    a, entry = _policies_archive(t, stores, arm), t.manifest["systems"][f"pr47_selective_reference.{arm}"]
    name, cuts = entry["policy"]["name"], entry["policy"]["cuts"]
    rows, fold, y = np.asarray(a["rows"]), np.asarray(a["fold"]).astype(int), np.asarray(a["y"]).astype(int)
    fresh = {k: kept(k) for k in M.FOLDS}
    col = {c: np.concatenate([fresh[k][c] for k in M.FOLDS]) for c in KEPT}
    folds = np.concatenate([np.full(len(fresh[k]["rows"]), k, a["fold"].dtype) for k in M.FOLDS])
    out = [identity("replayed rows", "policies", dict(rows=a["rows"], fold=a["fold"]), dict(rows=col["rows"], fold=folds), rows=rows,
                    recomputed=True)]
    if out[0]["status"] != C.EXACT:
        return out                                                  # no action can be compared on other rows
    native, margin = np.asarray(col["R.decision"]).astype(np.int8), sel.margin_confidence(col["R.u"], col["R.cut"])
    out.append(block("native calls and margins", "policies", "outer", {"native": a[f"{arm}.native"], "conf.margin": a[f"{arm}.conf.margin"]},
                     {"native": native, "conf.margin": margin}, rows))
    applied = {p.name: p for p in analysis.policies(dict(fold=fold, arms={arm: dict(
        d=native, score=col["R.score"], u=col["R.u"], cut=col["R.cut"], confidence=col["R.confidence"],
        eta=dict(primary=col["policy.primary.eta"], control=col["policy.control.eta"]))}), t.sources.parents["step5b_locks"]["locks"], arm)}
    action = np.full(len(rows), -1, np.int8)
    for k in M.FOLDS:
        at, cut = fold == k, cuts[str(k)]
        action[at] = sel.apply_class(native[at], margin[at], cut["positive"], cut["negative"])
    out.append(identity("selective actions", "policies", dict(actions=np.asarray(applied[name].a, np.int8)), dict(actions=action), rows=rows,
                        recomputed=True, note="selective5b.analysis.policies under the Step 5B locks, and apply_class under the manifest's cuts"))
    family = name.split("@")[0]
    at = [str(n) for n in a[f"{arm}.names.{family}"]].index(name)
    out.append(identity("selective counts", "policies", dict(counts=a[f"{arm}.counts.{family}"][at]), dict(
        counts=analysis.fold_counts(y, fold, action, native)), recomputed=True, note="PR 47 stored counts, not actions, for this policy"))
    recorded = t.sources.parents["step5b_evaluation"]["arms"][arm]["policies"]
    for policy, chosen in (("native", native), (name, action)):
        point, saved = K.action_point(y, chosen), recorded[policy]["pooled"]
        if policy == "native":                                      # the record has no cells for a selective policy: its counts are above
            out.append(identity("native: counts", "operating points", {c: saved[c] for c in CELLS}, {c: point[c] for c in CELLS}, recomputed=True))
        out.append(block(f"{policy}: operating point", "operating points", "aggregate", {c: saved[c] for c in POINT}, {c: point[c] for c in POINT}))
    return out


def one_job(bundle: Mapping[str, Any]) -> Mapping[str, Any]:
    """A loaded OPAQUE bundle with both forests set to one job, as PR 47's recovery does. It changes this object only, never a file."""
    from corrected_stage4 import recovery4b as R4
    if bundle["arm"] == "opaque":
        for forest in R4.forests(bundle):
            forest.n_jobs = 1
    return bundle


def fixture(t: R._Trust, stores: R.Stores, arm: str, kept) -> List[Dict[str, Any]]:
    """PR 47 Step 4B's recovery fixture (``recovery4b.fixture``), once per batch and without its timing repeats."""
    from corrected_cascade import graph as G
    from corrected_stage4 import recovery4b as R4
    from corrected_stage4.inference import infer
    from shared.features.asof import IneligibleRowsError
    name = f"corrected_{arm}"
    load = lambda: R._load(t, name, "inference", None, None, stores)       # from the file each time: one_job changes what it is given
    frozen, rows = load(), R._load(t, name, "fixture", None, None, stores).value
    seal, X, stored = t.sources.seal, rows["X"], rows["stored"]
    recorded = R._preserved(t, stores).streams.full_replay(arm)
    model = one_job(frozen.value._bundle)
    s, _, p = model["upstream"]
    pool, refs = R._pool(t, "full"), frozen.provenance["fitting_references"]
    from selective_cascade.completion import replay as E
    want = {f"{n} reference": w["reference"].digest() for n, w in E.expected_references(arm, pool).items()}
    nodes = [f"full.{x}" for x in G.REQUEST_PRODUCERS[arm]]
    out = [identity("bundle", "stored identities", {
        **{n: seal["nodes"][n]["receipt_sha256"] for n in nodes}, "stage1 cut": seal["full"][arm]["cuts"]["stage1"],
        "stage3 cut": seal["full"][arm]["cuts"]["stage3"], "stage4 cut": t.sources.step4b["locks"]["sites"][arm]["native"]["cut"],
        "schema": t.manifest["systems"][name]["input"]["schema"], **want}, {
        **{n: model["parents"][n] for n in nodes}, "stage1 cut": float(s.optimal_threshold), "stage3 cut": float(p.cut),
        "stage4 cut": model["models"]["reference"]["cut"], "schema": list(model["schema"]), **{f"{n} reference": d for n, d in refs.items()}},
        note="the bundle's bytes were checked before it was opened")]
    ref, info, _ = R4.score(model, X, training=True)
    ids = X.index.to_numpy(np.int64)
    out.append(block("serial", "serial fixture", "serial", stored, ref, ids, note="OPAQUE forests run with one job, in memory only" if
                     arm == "opaque" else ""))
    out.append(block("full-population seal", "serial fixture", "fixture_upstream", recorded, {c: ref[c] for c in recorded if c in ref}, ids,
                     scheme="stream"))
    out += trace_blocks(arm, t.sources.replay["report"][arm]["trace"], info)
    second, every = one_job(load().value._bundle), np.arange(len(X))
    for label, idx in zip(BATCHES, (every, every[::5], every[:1], every[::-1])):
        again, meta, _ = R4.score(second, X.iloc[idx])
        M.require(meta["columns"] == info["columns"], f"{name}: the {label} batch has other feature columns")
        out.append(block(f"batch: {label}", "batches", "serial" if label == "full" else "other_batch", {c: v[idx] for c, v in ref.items()}, again,
                         ids[idx], note="against the serial scores of this run"))
    few, pop = X.iloc[:8].copy(), R._population(t)
    few.index = np.arange(8) + max(int(pop.X.index.max()), int(t.manifest["populations"]["training"]["source_rows"]) - 1) + 1
    again, _, _ = R4.score(second, few)
    expected = dict({c: v[:len(few)] for c, v in ref.items()}, rows=few.index.to_numpy(np.int64))
    out.append(block("new row ids", "batches", "other_batch", expected, again, few.index.to_numpy()))
    cold = pop.X.loc[pop.X.contact_day == pop.X.contact_day.min()].iloc[:1]
    try:
        infer(second, cold)
        refused = "scored"
    except IneligibleRowsError:
        refused = "refused"
    shared = "row before the first eligible day", "rows on a shared contact day"
    out.append(identity("refusals", "batches", dict(zip(shared, ("refused", True))), dict(zip(shared, (refused, info["tied_rows"] > 0))),
                        recomputed=True))
    return out


def run(t: R._Trust, stores: R.Stores, arm: str, unit: str, kept: Callable) -> List[Dict[str, Any]]:
    """The blocks of one unit. ``kept(k, columns)`` stores an outer fold's fresh columns; ``kept(k)`` gives them back."""
    if unit in ("population", "policies", "fixture"):
        return dict(population=population, policies=policies, fixture=fixture)[unit](t, stores, arm, kept)
    return context(t, stores, arm, unit, kept)


# =========================================================================== against the obligations
def settle(owed: Mapping[str, Mapping[str, Any]], found: Sequence[Mapping[str, Any]], why: str = "", lost: str = C.MISSING) -> List[Dict[str, Any]]:
    """A unit's blocks in the order it owes them. A block that is absent, or that lacks a field, compares another array than the
    registered one, or covers other rows, is not accepted. ``why`` and ``lost`` say how a unit that stopped ended."""
    by, out = {b["block"]: copy.deepcopy(dict(b)) for b in found}, []
    for name, w in owed.items():
        b = by.pop(name, None)
        if b is None:
            out.append(dict(_finish(name, w["scope"], w["comparison"], [], lost, note=why or "this comparison was not made",
                                    decides=w["decides"], rows=w["rows"]), evidence="none"))
            continue
        bad = problems(b, w)
        if bad:
            b.update(status=C.FAILED, note="; ".join(bad))
        out.append(b)
    out += [dict(b, status=C.FAILED, note="not a registered comparison of this unit") for b in by.values()]
    return out


def problems(b: Mapping[str, Any], w: Mapping[str, Any]) -> List[str]:
    """Why a block does not meet its obligation."""
    fields = {f["field"]: f for f in b["fields"]}
    out = [f"{x} differs from its obligation" for x in ("scope", "comparison", "decides") if b[x] != w[x]]
    if w["rows"] and b["rows"] != w["rows"]:
        out.append(f"{b['rows']} rows, {w['rows']} registered")
    if set(fields) != set(w["fields"]):
        out.append(f"fields {sorted(set(fields) ^ set(w['fields']))[:5]} are not the registered ones")
    wrong = sorted(n for n, d in w["fields"].items() if d and n in fields and fields[n]["expected_digest"] != d)
    return out + [f"{', '.join(wrong[:5])}: compared with another array than the registered one"] * bool(wrong)
