"""The comparison manifest: every system PR 49 compares or explains, derived from the sealed records.

``records/comparison_manifest.json`` is a published copy. It is never the source of trust: ``build`` derives every entry
from the registrations and records whose digests are pinned in sealed code, and ``current`` refuses a copy that
differs. A changed copy, artifact or local receipt therefore cannot vouch for itself.

Nothing is remembered between calls. Every ``sources``, ``build``, ``current`` and ``authenticated`` call reads and
authenticates the records again, so a record that changes while a process runs is refused by the next call, and what a
caller does to a returned object reaches no later call. One derivation takes a second or two.

The chain of trust, outermost first:

* constants in sealed modules pin the registrations: the comparison amendments 1.1.0 and 1.2.0, the PR 48 decision
  contract, the PR 47 Step 4B recovery registration, the PR 45 freeze and baseline records;
* the registrations and pinned records name the content digests of the run records;
* the run records name the SHA-256 of every artifact and node receipt.

``sources`` opens each of these through the reader of the pull request that wrote it. It is fit-free, reads tracked
files only and evaluates nothing. The PR 39 crossover record also holds the published Phase 1 results on held-out rows.
It is parsed whole; only its artifact identities and training-side configuration are used here.

An entry states what a system is, where its identity comes from, what its scores mean and what may be done with it.
``capabilities`` is the access rule: ``reference.load`` refuses every scope an entry does not offer."""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from types import MappingProxyType, SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Tuple

BANK = Path(__file__).resolve().parents[1]
FILE = BANK / "cascade_workbench" / "records" / "comparison_manifest.json"
FORMAT, VERSION = "pr49.comparison_manifest/1", "1.0.0"
FOLDS = tuple(range(5))
ARMS = ("glass", "opaque")
HISTORICAL = MappingProxyType(dict(glass="glass", opaque="blackbox"))         # each arm's name in the PR 39 to PR 46 records

ROLES = MappingProxyType({
    "historical_control": "an accepted earlier cascade or arbiter on the historical features. Its results are never combined "
                          "with corrected ones",
    "experimental_reference": "a PR 46 research selection on the historical features, not an adopted architecture",
    "corrected_reference": "a PR 47 cascade on the corrected as-of features: the reference of PR 49",
    "experimental_design": "an executed PR 48 selective policy. None qualified",
    "descriptive_benchmark": "a standalone comparator, described beside the cascades and never a cascade itself"})
SCOPES = MappingProxyType({
    "inference": "new raw rows through a frozen full-population cascade",
    "fixture": "the 160 training rows PR 47 scored with a frozen full-population cascade, with every output it recorded",
    "development": "one outer fold of the 32,033 common training rows, under that fold's own models and locks",
    "stage4": "the fourth stage alone, on upstream outputs the caller aligns"})

NO_LOCK = ("no full-population lock exists. Its cuts were locked per outer fold; fold cuts are never averaged, and no deployment "
           "cut is derived from them")
HELD_OUT = ("the stored files also hold held-out labels, predictions or metrics, and PR 49 deserializes no such file. Their bytes "
            "can be verified")
NEEDS_UPSTREAM = ("the first three stages of this system exist only in PR 39 files that also hold held-out labels, so no raw row "
                  "can be scored through it here")
NOT_NAMED = "not named as a test-side system by comparison amendment 1.2.0"


class ManifestError(RuntimeError):
    """The published manifest is missing, altered or out of date, or a sealed record no longer authenticates."""


def require(ok: Any, message: str) -> None:
    if not ok:
        raise ManifestError(message)


@contextmanager
def _sealed():
    """Whatever the existing readers raise while the records are authenticated is one refusal: nothing can be trusted."""
    try:
        yield
    except ManifestError:
        raise
    except Exception as exc:
        raise ManifestError(f"a sealed record or registration does not authenticate: {type(exc).__name__}: {exc}") from exc


# =========================================================================== the sealed sources
def sources() -> SimpleNamespace:
    """Every pinned registration and record the manifest is derived from, each read now by its own reader."""
    with _sealed():
        return _sources()


def _sources() -> SimpleNamespace:
    from corrected_stage4 import recovery4b as R4
    from corrected_stage4 import step4a as S4
    from feature_research import arbiter_baseline as B45
    from feature_research import arbiter_freeze as F45
    from feature_research import exact_policy_freeze as X46
    from feature_research import pr46_amendment as A46
    from feature_research import research_records as records
    from selective_cascade import contract as K
    from selective_cascade.completion import comparison as C, record as R48
    from selective_cascade.model_evidence import dependencies as D

    def pinned(run: str, name: str, content: str, root: Path = S4.default_root()) -> Dict[str, Any]:
        rec = records.read_run_record(run, name, root=root)
        require(rec["content_sha256"] == content, f"{run}/{name} is not the record its registration pins")
        return rec

    amendment, commit5 = C.read(), R48.commit5()
    C.identities(amendment, commit5)
    contract = K.registration()
    parents = K.authenticate(contract)["parents"]
    recovery = R4.registration()
    step4b = {n: pinned(R4.SOURCE, f"step4b_{n}", recovery["content"][n]) for n in ("plan", "outer", "locks", "frozen")}
    require(step4b["frozen"]["content_sha256"] == parents["step4b_frozen"]["content_sha256"], "two pins of the frozen record differ")
    hand = amendment["evidence"]["corrected_handoff"]
    handoff = pinned(hand["run"], hand["record"], hand["content"])
    replay = pinned(hand["run"], "step4br_replay", handoff["body"]["replay"])
    seal = parents["step3b_streams"]
    require((seal["run"]["run_id"], seal["content_sha256"], seal["archive"]["sha256"]) ==
            (S4.SEAL["run_id"], S4.SEAL["content_sha256"], S4.SEAL["npz_sha256"]), "the PR 47 stream seal is not the accepted one")
    p45 = B45.parents()
    freeze = B45.read(X46.FULL, F45.FREEZE, X46.FREEZE_PIN)
    policies = {name: _policy(name, pol, amendment["systems"]["pr48"][name], records, K.ROOT) for name, pol in D.POLICIES.items()}
    return SimpleNamespace(
        amendment=amendment, commit5=commit5, contract=contract, parents=parents, recovery=recovery, step4b=step4b, handoff=handoff,
        replay=replay, seal=seal, pr45=p45, freeze45=freeze,
        fit45=B45.read(X46.FULL, F45.FIT, freeze["full_population_fit"]["content_sha256"]),
        baseline45=B45.read(F45.STEP5C["run"], B45.BASELINE, F45.STEP5C["baseline"]), crossover=F45.crossover(p45),
        amendment46=A46.read()[0], references46=A46.authenticate()["references"], policies48=policies)


def _policy(name: str, pol, registered: Mapping[str, Any], records, root: Path) -> Dict[str, Any]:
    """An executed PR 48 policy's registered lock record, and the node receipts it and its registered evaluation bind."""
    run = PurePosixPath(pol.run)
    read = lambda n: records.read_run_record(run.name, n, root=root / run.parent)
    locks, nodes = read(pol.locks), {}
    require(locks["content_sha256"] == registered["locks"], f"{name}: its lock record is not the registered one")
    for k in FOLDS:
        for node, stated in locks["folds"][str(k)]["nodes"].items():
            nodes[node] = read(f"node_{node}")
            require(nodes[node]["content_sha256"] == stated["content_sha256"], f"{name}: {node} is not the node its locks bind")
    outer = None
    if pol.outer:
        from selective_cascade.closeout.record import EVALUATIONS
        evaluation, outer = read(EVALUATIONS[name][0]), read(pol.outer)
        bound = [v for k, v in evaluation["binding"].items() if k == "outer" or k == pol.outer[len("node_"):]]
        require(evaluation["content_sha256"] == registered["evaluation"] and outer["content_sha256"] in bound,
                f"{name}: {pol.outer} is not the receipt its registered evaluation binds")
    return dict(locks=locks, nodes=nodes, outer=outer)


# =========================================================================== small parts of an entry
def _artifact(name: str, path: str, sha256: str, size: Optional[int] = None, *, opened_by: Optional[str] = None,
              pinned_by: str, **more) -> Dict[str, Any]:
    """``opened_by`` None: the file is verified by its bytes and never deserialized here. ``receipt``: the node receipt beside it."""
    return dict(name=name, path=path, sha256=sha256, bytes=size, opened_by=opened_by, pinned_by=pinned_by, **more)


def _record(path: str, content: str, pinned_by: str) -> Dict[str, str]:
    return dict(path=path, content_sha256=content, pinned_by=pinned_by)


def _score(name: str, meaning: str, probability: bool) -> Dict[str, Any]:
    return dict(name=name, meaning=meaning, probability=probability)


def _capabilities(**offered) -> Dict[str, Dict[str, Any]]:
    """One line per scope: how it is offered (a string) or why it is not (``("refused", reason)``)."""
    out = {}
    for scope in SCOPES:
        said = offered.get(scope, ("refused", f"this system has nothing to offer for {scope}"))
        out[scope] = dict(available=False, reason=said[1]) if isinstance(said, tuple) else dict(available=True, how=said)
    return out


def _test_side(registered: str) -> Dict[str, Any]:
    return dict(registered=registered, owner="PR 51, under comparison amendment 1.2.0", permitted_in_pr49=False)


def _refused(reason: str):
    return "refused", reason


CORRECTED_SCORES = (
    ("stage1_proba", True), ("stage2_confidence", False), ("stage3_raw", False), ("stage3_calibrated", True))
PR47 = "research_logs/pr47/"
STEP4B_PIN = "corrected_stage4.recovery4b_pin.SHA256 -> step4b_recovery_v1.json"
CONTRACT_PIN = "selective_cascade.pin -> decision_contract_v1.json"
AMENDMENT_PIN = "selective_cascade.completion.comparison.SHA256 -> comparison_amendment_v1_2.json"
AMENDMENT46_PIN = "feature_research.pr46_amendment.AMENDMENT_SHA256 -> comparison_amendment_v1_1.json"
FREEZE45_PIN = "feature_research.exact_policy_freeze.FREEZE_PIN -> artifact_freeze.json"
PR39_PIN = "feature_research.arbiter_baseline.UPSTREAM -> final_upstream_inputs.json"


# =========================================================================== populations
def _populations(s) -> Dict[str, Any]:
    rows, arch = s.contract["populations"]["common_rows"], s.contract["parents"]["row_archives"]["step5b_arrays"]
    upstream = s.pr45["upstream"]["population"]
    return dict(
        training=dict(
            what="the 32,950 Bank Marketing training rows with their contact day, in the order PR 47 drew them",
            reader="feature_research.training_side.draw_training_side(indices_only=True), as registered: it reads the whole table, redraws "
                   "the stratified partition with the target of all 41,188 rows, and keeps the training rows only",
            identity=s.step4b["plan"]["population"], source_rows=41188, pinned_by=STEP4B_PIN,
            partition=dict(design="excluded_block", blocks="five stratified outer blocks (make_folds(y, 5, 42))",
                           fingerprint=s.step4b["plan"]["population"]["blocks_fingerprint"],
                           contexts="outer_k fits on the other four blocks; full fits on all five")),
        common_development=dict(
            what="the training rows both arms score as outer rows: eligible under their own fold's as-of history",
            rows=rows["rows"], positives=rows["positives"], folds=rows["folds"], order="outer blocks 0 to 4, source order inside a block",
            digests=dict(function="feature_research.stage4_nested._array_digest", rows=arch["rows"], fold=arch["fold"]),
            pinned_by=CONTRACT_PIN),
        historical_training=dict(
            what="the same 32,950 rows with the historical encodings and out-of-fold tables of PR 39 to PR 46",
            rows=upstream["train_rows"], positives=upstream["train_positives"], fold_fingerprint=upstream["shared_fold_fingerprint"],
            label_fingerprint=upstream["train_label_fingerprint"], tables_sha256=s.pr45["upstream"]["tables_sha256"], pinned_by=PR39_PIN),
        held_out=dict(what=s.amendment["populations"]["test"]["definition"], rows=8238, access=(
            "never scored, evaluated or returned in PR 49. Its target values take part in redrawing the partition, and its row ids are used "
            "to refuse it. PR 51 opens it once"), pinned_by=AMENDMENT_PIN))


# =========================================================================== PR 39: historical cascades
def _pr39(s, arm: str) -> Dict[str, Any]:
    old, up, cross = HISTORICAL[arm], s.pr45["upstream"], s.crossover["arbiters"]
    names = dict(glass=("stage1.lr", "stage2.glass_router", "stage3.ebm"), opaque=("stage1.mlp", "stage2.rf_router", "stage3.xgb"))[arm]
    arbiter = dict(glass="glass_arbiter", opaque="meta_xgb")[arm]
    cell = s.crossover["results"]["cells"][arbiter]["configuration"]
    files = [_artifact(n, up["roles"][n]["path"], up["roles"][n]["sha256"], up["roles"][n]["bytes"], pinned_by=PR39_PIN,
                       holds="held-out row ids and predictions; no held-out label" if n.startswith("stage2") else
                             "held-out labels and predictions") for n in names]
    a = cross[arbiter]
    files.append(_artifact(f"stage4.{arbiter}", a["path"], a["sha256"], a["bytes"], pinned_by=PR39_PIN,
                           holds="held-out predictions and metrics"))
    return dict(
        id=f"pr39_cascade.{arm}", arm=arm, role="historical_control",
        title=f"PR 39 four-stage {'GLASS' if arm == 'glass' else 'OPAQUE'} cascade (Phase 1), with the pinned PR 38 router",
        source=dict(pull_request=39, runs=[up["upstream_run"], s.crossover["run_id"]], reproduction=(
            "documentation/pr49_planning.md, section 4: verified by identity at 3aeb36f, never executed in PR 49")),
        records=[_record("research_logs/pr45/c2_20261201_151552/final_upstream_inputs.json", up["content_sha256"], PR39_PIN),
                 dict(path="research_logs/pr39/c5_20261116_153459/crossover_baseline.json", pinned_by=PR39_PIN,
                      file_sha256=s.pr45["identities"]["pr39"]["research_logs/pr39/c5_20261116_153459/crossover_baseline.json"])],
        artifacts=files,
        input=dict(schema="raw Bank Marketing rows without a contact day", features=dict(
            contract="stage1-features 2.0.0 and the matching Stage 2 and 3 contracts: historical encodings that look ahead",
            fingerprints=up["feature_contracts"])),
        scores=[_score("stage4", cell.get("score", "Meta-XGBoost score in the raw operating space (ranking-only)"), False)],
        policy=dict(name="full coverage, and a minimum-confidence abstention cut learned on training rows", kind="historical",
                    lock="results.cells of the crossover record (training-side configuration)", cuts=cell.get("thresholds") or cell["operating"]),
        operating_range="the exposed held-out split of Phase 1", population="historical_training",
        status=dict(qualification="accepted Phase 1 baseline", adoption="superseded by the corrected cascades", deployment_validated=False),
        transfer="not evaluated",
        test_side=_test_side("its published Phase 1 results on the exposed split stay historical; " + NOT_NAMED),
        capabilities=_capabilities(**{x: _refused(HELD_OUT) for x in SCOPES}),
        restrictions=["Verify by bytes only; never deserialized in PR 49.", "Never combine its results with corrected ones."])


# =========================================================================== PR 45: frozen comparison references
def _pr45(s, arm: str) -> Dict[str, Any]:
    old = HISTORICAL[arm]
    a, spec, base = s.freeze45["artifacts"][old], s.fit45["arms"][old]["specification"], s.baseline45["stage4"][old]
    return dict(
        id=f"pr45_baseline.{arm}", arm=arm, role="historical_control",
        title=f"PR 45 baseline: {spec['procedure']} on the historical {'GLASS' if arm == 'glass' else 'OPAQUE'} stages",
        source=dict(pull_request=45, runs=[s.freeze45["run"]["run_id"], s.baseline45["run"]["run_id"]]),
        records=[_record("research_logs/pr45/c6_20261202_230202/artifact_freeze.json", s.freeze45["content_sha256"], FREEZE45_PIN),
                 _record("research_logs/pr45/c6_20261202_230202/full_population_fit.json", s.fit45["content_sha256"], FREEZE45_PIN),
                 _record("research_logs/pr45/c5_20261202_193237/baseline_specification.json", s.baseline45["content_sha256"],
                         "feature_research.arbiter_freeze.STEP5C")],
        artifacts=[_artifact("stage4", a["path"], a["sha256"], a["bytes"], opened_by="feature_research.arbiter_freeze.load",
                             pinned_by=FREEZE45_PIN)],
        input=dict(schema=_upstream_columns(), features="aligned outputs of the PR 39 stages at the full-population router rate"),
        scores=[_score("ranking", spec["score"], False)],
        policy=dict(name=base["adopted_policy"]["name"], kind="full coverage", rule=base["adopted_policy"]["rule"],
                    lock=s.fit45["content_sha256"], cuts=s.fit45["arms"][old]["locks"]["native"]),
        operating_range="full coverage", population="historical_training",
        status=dict(qualification=s.baseline45["role"], adoption="adopted PR 45 baseline",
                    deployment_validated=bool(base["deployment_validated"])),
        transfer=base["adopted_policy"]["transfer"],
        test_side=_test_side(s.amendment["systems"]["pr45_baseline"]["test_side"]),
        capabilities=_capabilities(stage4="the frozen artifact, scored with feature_research.arbiter_freeze.score",
                                   inference=_refused(NEEDS_UPSTREAM), development=_refused(
                                       "its development evidence is the PR 45 nested seal on historical folds, not the common "
                                       "development rows of the corrected cascades")),
        restrictions=["Upstream outputs must be aligned by the caller; new rows need the full-population router rate.",
                      "Historical features: never combine its results with corrected ones."])


def _upstream_columns() -> List[str]:
    from shared.stage4.full_coverage import INPUTS
    return list(INPUTS)


def _normalized(s) -> Dict[str, Any]:
    e, c = _pr45(s, "glass"), s.baseline45["research_comparators"]["normalized"]
    return dict(e, id="normalized_formula", title="PR 45 normalized GLASS formula: the baseline's cuts and weights, normalized vote",
                policy=dict(e["policy"], name="full coverage of the normalized vote", rule="arbiter_predictors.formula(normalized=True)"),
                status=dict(qualification=f"{c['role']}: {c['disposition']}", adoption="not adopted", deployment_validated=False),
                transfer="not cleared separately", test_side=_test_side(
                    "secondary family: " + s.amendment["families"]["secondary"]["normalized"]),
                restrictions=[*e["restrictions"], "It shares the artifact of pr45_baseline.glass and has none of its own."])


def _linear(s) -> Dict[str, Any]:
    x, c = s.amendment["systems"]["linear_arbiter"], s.baseline45["research_comparators"]["linear"]
    runs = x["records"]
    return dict(
        id="linear_arbiter", arm="both", role="historical_control", title=f"PR 45 {x['variant']}",
        source=dict(pull_request=45, runs=sorted({r["run"] for r in runs.values()})),
        records=[_record(f"research_logs/pr45/{r['run']}/{n}.json", r["content"], AMENDMENT_PIN) for n, r in sorted(runs.items())],
        artifacts=[], input=dict(schema=_upstream_columns(), features="aligned outputs of the PR 39 stages"),
        scores=[_score("eta", "linear log-odds of the PR 45 arbiter (ranking-only here)", False)],
        policy=dict(name=x["policy"], kind="full coverage", lock=runs["refinement_locks"]["content"], cuts="per training partition"),
        operating_range="full coverage", population="historical_training",
        status=dict(qualification=x["designation"], adoption="rejected as a replacement on both upstreams" if
                    set(c["dispositions"].values()) == {"rejected"} else c["dispositions"], deployment_validated=False),
        transfer="not evaluated: no full-population fit", test_side=_test_side(x["test_side"]),
        capabilities=_capabilities(**{q: _refused("only per-partition fits existed and no model was stored: records only") for q in SCOPES}),
        restrictions=["Evidence only. It is never refitted under comparison amendment 1.2.0."])


def _crossover(s) -> Dict[str, Any]:
    x, inv = s.amendment["systems"]["historical_crossover"], s.freeze45["inventory"]["complete_training_population"]
    b = inv["crossover_formula_on_blackbox"]
    return dict(
        id="historical_crossover", arm="both", role="historical_control",
        title="PR 45 controlled 2 x 2: historical GLASS or OPAQUE stages x original formula or searched Meta-XGBoost",
        source=dict(pull_request=45, runs=[s.freeze45["run"]["run_id"], s.crossover["run_id"]]),
        records=[_record("research_logs/pr45/c5_20261202_193237/baseline_specification.json", x["baseline_record"], AMENDMENT_PIN)],
        artifacts=[_artifact("formula on OPAQUE stages", b["path"], b["sha256"], b["bytes"], pinned_by=FREEZE45_PIN,
                             holds="held-out predictions and metrics")],
        cells=dict(glass_formula="pr45_baseline.glass", opaque_meta="pr45_baseline.opaque",
                   opaque_formula="a PR 39 artifact, verified by bytes only (" + b["role"] + ")",
                   glass_meta="missing: the searched Meta-XGBoost was never fitted on the full training population with GLASS "
                              "stages. PR 51 has to register and fit it first"),
        input=dict(schema=_upstream_columns(), features="aligned outputs of the PR 39 stages"),
        scores=[_score("ranking", "each cell keeps the score meaning of its arbiter", False)],
        policy=dict(name=x["policy"], kind="full coverage", lock=x["baseline_record"], cuts="each arbiter's own"),
        operating_range="full coverage", population="historical_training",
        status=dict(qualification="controlled comparison, not a selected architecture", adoption="not adopted", deployment_validated=False),
        transfer="as each cell's own system", test_side=_test_side(x["test_side"]),
        capabilities=_capabilities(**{q: _refused("it is a comparison of four cells, not one system: two are the pr45_baseline entries, "
                                                  "one is verified by bytes only and one does not exist") for q in SCOPES}),
        restrictions=["Three of the four cells exist. The missing one is not fitted, substituted or approximated in PR 49."])


# =========================================================================== PR 46: experimental references
def _pr46(s, arm: str) -> Dict[str, Any]:
    old, name = HISTORICAL[arm], dict(glass="pr46_glass_b", opaque="pr46_opaque_meta")[arm]
    v, x = s.amendment46["pr46_references"][old], s.amendment["systems"][name]
    require(x["policy_digest"] == v["policy_sha256"], f"{name}: the two amendments name different policies")
    folder = "research_logs/pr46/c5_20261208_114845/"
    glass = arm == "glass"
    model = _artifact("model", v["model"]["path"], v["model"]["sha256"], v["model"]["bytes"], pinned_by=AMENDMENT46_PIN,
                      **(dict(holds="held-out labels and predictions") if glass else
                         dict(opened_by="shared.stage4.full_coverage.load")))
    return dict(
        id=name, arm=arm, role="experimental_reference",
        title="PR 46 raw EBM (B): one Stage 3 score at a frozen cut" if glass else "PR 46 native Meta-XGBoost at a frozen cut",
        source=dict(pull_request=46, runs=[s.amendment46["evidence"]["checkpoint"]["run"], "c5_20261208_114845"]),
        records=[dict(path=folder + v["policy_file"], file_sha256=v["policy_sha256"], pinned_by=AMENDMENT46_PIN)],
        artifacts=[model],
        input=dict(schema=[*_upstream_columns(), *(["stage3_raw"] if glass else [])],
                   features="aligned outputs of the PR 39 stages at the full-population router rate"),
        scores=[_score("score", "raw Stage 3 EBM score (ranking-only)" if glass else
                       "raw class-balanced Meta-XGBoost score (ranking-only, no probability claim)", False)],
        policy=dict(name=v["policy"], kind="full coverage", lock=v["policy_sha256"], cuts=dict(cut=v["cut"])),
        operating_range=v["scoring_scope"], population="historical_training",
        status=dict(qualification=v["role"], adoption="not adopted as the cascade architecture",
                    deployment_validated=bool(v["transfer"]["deployment_validated"])),
        transfer=dict(sensitivity=v["transfer"]["sensitivity"], exact_frozen_policy=v["transfer"]["exact_frozen_policy"]),
        test_side=_test_side(x["test_side"]),
        capabilities=_capabilities(
            stage4="the frozen policy alone: the caller supplies stage3_raw, and the EBM is verified but not opened" if glass else
                   "the frozen policy and its Meta-XGBoost model", inference=_refused(NEEDS_UPSTREAM), development=_refused(
                       "it was frozen on the full training population and has no fold-specific version")),
        restrictions=["Score with shared.stage4.full_coverage.score on rows in the policy's column order.",
                      "Historical features: never combine its results with corrected ones."])


# =========================================================================== PR 47: corrected references
def _checkpoints(s, arm: str) -> List[Dict[str, Any]]:
    """The Stage 1 to 3 producers of the full and outer contexts, from the plan PR 47 Step 4B sealed."""
    from corrected_cascade import graph as G, recovery
    from corrected_cascade.store import slug
    out = []
    for context in ("full", *(f"outer_{k}" for k in FOLDS)):
        for kind in G.REQUEST_PRODUCERS[arm]:
            node = f"{context}.{kind}"
            c = s.step4b["plan"]["inputs"]["checkpoints"][node]
            require(c["receipt_sha256"] == s.seal["nodes"][node]["receipt_sha256"], f"{node}: the plan and the seal bind different receipts")
            run, place, _ = PurePosixPath(c["directory"]).parts
            kept = recovery.RECEIPT_PREFIX if place == recovery.RECOVERY_DIR else "node"
            for key, f in sorted(c["outputs"].items()):
                out.append(_artifact(f"{node}.{key}", f"{PR47}{c['directory']}/outputs/{f['file']}", f["sha256"], f["bytes"],
                                     opened_by=None if context == "full" or key == "streams" else
                                     "selective_cascade.model_evidence.replay.Preserved", pinned_by=STEP4B_PIN, context=context,
                                     receipt=f"{PR47}{run}/{kept}_{slug(node)}.json", receipt_sha256=c["receipt_sha256"]))
    return out


def _corrected(s, arm: str) -> Dict[str, Any]:
    from corrected_cascade import streams
    from shared.features.schemas import schema_record
    x, f = s.amendment["systems"][f"corrected_{arm}"], s.step4b["frozen"]["artifacts"][arm]
    require(x["artifact"]["digest"] == f["sha256"] == s.recovery["artifacts"][f["file"]], f"{arm}: the pins of the bundle differ")
    site, folder = s.step4b["locks"]["sites"][arm], f"{PR47}{s.step4b['frozen']['run']['run_id']}/step4b_local/"
    four, seal, contracts = s.parents["step4a_locks"], s.seal, schema_record()
    outer = s.step4b["outer"]["archive"]
    files = [
        _artifact("bundle", folder + f["file"], f["sha256"], opened_by="corrected_stage4.step4b.reload_bundle", pinned_by=STEP4B_PIN),
        _artifact("stage4 fold models", f"{PR47}{four['run']['run_id']}/{four['archives']['models']['file']}",
                  four["archives"]["models"]["sha256"], opened_by="corrected_stage4.step4a._models_read", pinned_by=CONTRACT_PIN),
        _artifact("sealed streams", f"{PR47}{seal['run']['run_id']}/{seal['archive']['file']}", seal["archive"]["sha256"],
                  opened_by="corrected_cascade.streams.Streams", pinned_by="corrected_stage4.step4a.SEAL"),
        _artifact("stored outer scores", folder + outer["file"], outer["sha256"], opened_by="corrected_stage4.step4a._arrays_read",
                  pinned_by=STEP4B_PIN),
        _artifact("replay fixture", f"{PR47}{s.replay['run']['run_id']}/step4br_local/{s.replay['archive']['file']}",
                  s.replay["archive"]["sha256"], opened_by="corrected_stage4.step4a._arrays_read",
                  pinned_by=AMENDMENT_PIN), *_checkpoints(s, arm)]
    return dict(
        id=f"corrected_{arm}", arm=arm, role="corrected_reference",
        title=f"PR 47 corrected {'GLASS' if arm == 'glass' else 'OPAQUE'} cascade: {x['stages']}",
        source=dict(pull_request=47, runs=[seal["run"]["run_id"], four["run"]["run_id"], s.step4b["frozen"]["run"]["run_id"],
                                           s.handoff["run"]["run_id"]]),
        records=[_record(f"{PR47}{seal['run']['run_id']}/step3b_streams.json", seal["content_sha256"], "corrected_stage4.step4a.SEAL"),
                 _record(f"{PR47}{four['run']['run_id']}/step4a_locks.json", four["content_sha256"], CONTRACT_PIN),
                 *(_record(f"{PR47}{r['run']['run_id']}/step4b_{n}.json", r["content_sha256"], STEP4B_PIN)
                   for n, r in sorted(s.step4b.items())),
                 _record(f"{PR47}{s.handoff['run']['run_id']}/step4br_handoff.json", s.handoff["content_sha256"], AMENDMENT_PIN)],
        artifacts=files,
        input=dict(schema=list(f["schema"]), features={k: {f: v[f] for f in (
            "id", "version", "fingerprint", "ordered_names_sha256", "sha256") if f in v} for k, v in contracts.items() if "id" in v}),
        scores=[*(_score(n, streams.REQUEST_COLUMNS[n][1], p) for n, p in CORRECTED_SCORES),
                _score("router_score", streams.DERIVED["router_score"], False),
                _score("stage4", site["reference"]["score_semantics"], False)],
        policy=dict(name="native full coverage", kind="full coverage", rule=site["native"]["rule"], lock=f["locks"],
                    cuts=dict(full=site["native"]["cut"], **{f"outer_{k}": four["sites"][arm][str(k)]["native"]["cut"] for k in FOLDS})),
        operating_range="full coverage", population="common_development",
        status=dict(qualification="the corrected reference; no PR 48 architecture qualified to replace it",
                    adoption="reference of PR 49", deployment_validated=False),
        transfer=f"deployment {s.handoff['body']['deployment']}", test_side=_test_side(x["test_side"]),
        capabilities=_capabilities(inference="the frozen full-population bundle", fixture="its raw rows and recorded outputs, to reproduce "
                                   "the bundle with. The bundle was fitted on these rows: they evaluate nothing", stage4=_refused(
            "the corrected fourth stage is opened with its own upstream stages (development or inference), never alone"),
            development="an outer fold's own Stage 1 to 4 models with its raw rows and sealed scores"),
        restrictions=["Development replay and new-row inference are different capabilities with different models.",
                      "Rows before the first eligible contact day are refused, never scored or imputed."])


def _selective(s, arm: str) -> Dict[str, Any]:
    x, locks, ev = s.amendment["systems"]["pr47_selective_reference"], s.parents["step5b_locks"], s.parents["step5b_evaluation"]
    name = x["policy"][arm]
    family, asked = name.split("@")
    share = dict(zip(("positive", "negative"), asked.split("x")))
    cuts = {str(k): {side: next(r for r in locks["locks"]["arms"][arm][str(k)][family][side] if r["requested"] == v)["threshold"]
                     for side, v in share.items()} for k in FOLDS}
    point = ev["arms"][arm]["policies"][name]
    require(point["status"] == "locked" and all(c is not None for v in cuts.values() for c in v.values()), f"{name} is not locked in every fold")
    a, folder = ev["archive"], f"{PR47}{ev['run']['run_id']}/"
    return dict(
        id=f"pr47_selective_reference.{arm}", arm=arm, role="corrected_reference",
        title=f"Kept selective reference of the corrected {'GLASS' if arm == 'glass' else 'OPAQUE'} cascade: {name}",
        source=dict(pull_request=47, runs=[ev["run"]["run_id"]], base=f"corrected_{arm}"),
        records=[_record(folder + "step5b_locks.json", locks["content_sha256"], AMENDMENT_PIN),
                 _record(folder + "step5b_evaluation.json", ev["content_sha256"], CONTRACT_PIN)],
        artifacts=[_artifact("stored policies", folder + a["file"], a["sha256"], opened_by="corrected_stage4.step4a._arrays_read",
                             pinned_by=CONTRACT_PIN)],
        input=dict(schema=f"the calls and margins of corrected_{arm}", features=f"as corrected_{arm}"),
        scores=[_score("margin", "distance of the Stage 4 ranking from its native cut (an ordering, no probability claim)", False)],
        policy=dict(name=name, kind="selective", rule="keep the native call when its margin reaches the fold's cut for its class; "
                                                      "otherwise abstain", lock=x["locks_record"], cuts=cuts,
                    requested_retention={side: float(v) for side, v in share.items()}),
        operating_range=dict(coverage=round(point["achieved_coverage"], 4), on="the common development rows it was chosen on"),
        population="common_development",
        status=dict(qualification="kept by the PR 48 decision contract as the arm's selective reference; chosen on the outer rows it "
                                  "describes", adoption="development reference only", deployment_validated=False),
        transfer="not evaluated: no full-population lock", test_side=_test_side(x["test_side"]),
        capabilities=_capabilities(development="the fold's locked cuts with the stored native calls and margins",
                                   inference=_refused(NO_LOCK), stage4=_refused(NO_LOCK)),
        restrictions=["Registered development rows only, each fold under its own cuts."])


# =========================================================================== PR 48: executed selective policies
def _pr48(s, name: str) -> Dict[str, Any]:
    from selective_cascade.model_evidence import dependencies as D
    pol, x, p = D.POLICIES[name], s.amendment["systems"]["pr48"][name], s.policies48[name]
    done, folder, run = s.commit5["policies"][name], f"research_logs/pr48/{D.POLICIES[name].run}/", PurePosixPath(D.POLICIES[name].run).name
    files = []
    for node, r in [*sorted(p["nodes"].items()), *([(pol.outer[len("node_"):], p["outer"])] if p["outer"] else [])]:
        outer = pol.outer is not None and f"node_{node}" == pol.outer
        for key, f in sorted(r["outputs"].items()):
            files.append(_artifact(f"{node}.{key}", f"{folder}nodes/{node}/outputs/{f['file']}", f["sha256"], f["bytes"],
                                   opened_by="corrected_cascade.store.NodeStore" if outer else None, pinned_by=AMENDMENT_PIN,
                                   receipt=f"{folder}node_{node}.json", receipt_sha256=r["content_sha256"]))
    records = [_record(folder + pol.locks + ".json", x["locks"], AMENDMENT_PIN)]
    if x["evaluation"]:
        from selective_cascade.closeout.record import EVALUATIONS
        records.append(_record(f"{folder}{EVALUATIONS[name][0]}.json", x["evaluation"], AMENDMENT_PIN))
    scored = p["outer"] is not None
    return dict(
        id=f"pr48.{name}", arm=x["arm"], role="experimental_design", title=f"PR 48 {name}: three-stage selective policy ({pol.architecture})",
        source=dict(pull_request=48, runs=[run], base=f"corrected_{x['arm']}, stages 1 and 3"),
        records=records, artifacts=files,
        input=dict(schema=f"Stage 1 and 3 outputs of corrected_{x['arm']}", features=f"as corrected_{x['arm']}"),
        scores=[_score("actions", "1 positive, 0 negative, -1 abstained; the reason and trace of each row are stored", False)],
        policy=dict(name=name, kind="selective", rule=pol.disposition, lock=x["locks"], cuts="the fold locks of its lock record",
                    lock_status=p["locks"]["status"]),
        operating_range=dict(coverage=round(done["pooled"]["coverage"], 4), on="the common development rows") if done.get("pooled") else
        "none: it never reached outer scoring",
        population="common_development",
        status=dict(qualification=f"not qualified: {done['qualification']['statement']}" if not x["qualified"] else "qualified",
                    adoption="not adopted", phase3=x["phase3_designation"], deployment_validated=False),
        transfer="not evaluated: no full-population fit", test_side=_test_side(x["test_side"]),
        capabilities=_capabilities(development="the fold's lock with its stored outer actions and traces" if scored else
                                   "the fold's lock only: it was never scored on outer rows", inference=_refused(NO_LOCK),
                                   stage4=_refused(NO_LOCK)),
        restrictions=["Development evidence only. Being selectable is not being qualified or adopted.", *(
            [] if p["locks"]["status"] == "locked" else [
                f"Its lock record is {p['locks']['status']}: at least one fold has no lock that meets the constraints" + (
                    ", so its stored outer actions are descriptive." if scored else ". No outer action was stored.")])])


# =========================================================================== standalone benchmarks
def _standalone(s, arm: str) -> Dict[str, Any]:
    from feature_research import research_records as records
    cell = s.contract["references"]["standalone"][arm].split()[0]
    folder, units = s.contract["parents"]["standalone_cells"]["folder"] + "/", s.parents["step5a_handoff"]["body"]["units"]
    run = PurePosixPath(folder).name
    files, recs, cuts = [], [], {}
    for k in FOLDS:
        unit = f"step5a_f{k}_{cell}"
        r = records.read_run_record(run, unit, root=BANK / "research_logs" / "pr47")
        lock = records.read_run_record(run, unit + "_lock", root=BANK / "research_logs" / "pr47")
        require(r["content_sha256"] == units[f"f{k}_{cell}"] and lock["content_sha256"] == r["lock"], f"{unit} is not the unit its handoff binds")
        recs += [_record(f"{folder}{unit}.json", r["content_sha256"], CONTRACT_PIN),
                 _record(f"{folder}{unit}_lock.json", lock["content_sha256"], CONTRACT_PIN)]
        files.append(_artifact(f"fold {k} scores", folder + r["archive"]["file"], r["archive"]["sha256"],
                               opened_by="selective_cascade.curves._read", pinned_by=CONTRACT_PIN, fold=k))
        cuts[str(k)] = lock["frozen"]["cut"]
    return dict(
        id=f"standalone.{cell}", arm=arm, role="descriptive_benchmark",
        title=f"PR 47 standalone {cell}: the strongest standalone comparator designated for the {'GLASS' if arm == 'glass' else 'OPAQUE'} arm",
        source=dict(pull_request=47, runs=[run]), records=recs, artifacts=files,
        input=dict(schema="the corrected Stage 3 features", features="stage3 contract of the corrected cascades"),
        scores=[_score("raw", "raw positive-class score of the standalone learner (ranking)", False),
                _score("probability", "the same score after the fold's calibration map", True)],
        policy=dict(name="native full coverage", kind="full coverage", lock="per-fold lock records", cuts=cuts),
        operating_range="full coverage", population="common_development",
        status=dict(qualification=s.contract["references"]["standalone"]["rule"], adoption="comparator only", deployment_validated=False),
        transfer="not evaluated", test_side=dict(_test_side(NOT_NAMED), owner="PR 52 owns the standalone baselines"),
        capabilities=_capabilities(development="the fold's frozen lock with its archived scores and calls", inference=_refused(
            "PR 47 stored its scores and locks but never the fitted model"), stage4=_refused("it has no fourth stage")),
        restrictions=["Evidence only: raw rows cannot be scored again without a refit."])


# =========================================================================== the manifest
def entries(s) -> List[Dict[str, Any]]:
    from selective_cascade.model_evidence import dependencies as D
    return [*(_pr39(s, a) for a in ARMS), *(_pr45(s, a) for a in ARMS), _normalized(s), _linear(s), _crossover(s),
            *(_pr46(s, a) for a in ARMS), *(_corrected(s, a) for a in ARMS), *(_selective(s, a) for a in ARMS),
            *(_pr48(s, p) for p in D.POLICIES), *(_standalone(s, a) for a in ARMS)]


def build() -> Dict[str, Any]:
    """The manifest derived now from the sealed records. The same records always give the same content and digest."""
    return _derive(sources())


def _derive(s) -> Dict[str, Any]:
    from feature_research.research_records import content_digest
    with _sealed():
        listed = entries(s)
    systems = {e["id"]: e for e in listed}
    require(len(systems) == len(listed) and all(e["role"] in ROLES for e in listed), "a duplicate entry or an unknown role")
    body = json.loads(json.dumps(dict(
        format=FORMAT, version=VERSION, roles=dict(ROLES), scopes=dict(SCOPES), populations=_populations(s), systems=systems,
        note="Derived by cascade_workbench.manifest from sealed records. A published copy, not a source of trust. The comparison freeze "
             "belongs to PR 49 Commit 7."), sort_keys=True))
    return dict(body, content_sha256=content_digest(body))


def text(body: Mapping[str, Any]) -> str:
    return json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def differences(copy: Mapping[str, Any], fresh: Mapping[str, Any], at: str = "") -> List[str]:
    """The paths at which a published copy differs from the derived manifest."""
    if isinstance(copy, Mapping) and isinstance(fresh, Mapping):
        out = []
        for key in sorted(set(copy) | set(fresh)):
            here = f"{at}.{key}" if at else str(key)
            if key not in copy or key not in fresh:
                out.append(f"{here}: {'not published' if key not in copy else 'no longer derived'}")
            else:
                out += differences(copy[key], fresh[key], here)
        return out
    return [] if json.dumps(copy, sort_keys=True) == json.dumps(fresh, sort_keys=True) else [f"{at}: differs"]


def current() -> Dict[str, Any]:
    """The manifest derived now, after checking that the published copy states it."""
    return authenticated()[1]


def authenticated() -> Tuple[SimpleNamespace, Dict[str, Any]]:
    """The sealed sources and the manifest derived from them, both read now, after checking that the published copy states it. One
    logical operation uses one result throughout, so everything it relies on was authenticated together."""
    s, path = sources(), Path(FILE)
    fresh = _derive(s)
    require(path.is_file(), f"{path.name} is missing: run python -m cascade_workbench manifest --write")
    try:
        copy = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ManifestError(f"{path.name} is not readable JSON: {exc}") from None
    found = [d for d in differences(copy, fresh) if not d.startswith("content_sha256")] or differences(copy, fresh)
    require(not found, f"{path.name} is stale or altered: {len(found)} differences from the sealed records, first "
                       f"{'; '.join(found[:3])}. Nothing is loaded through it. If a sealed record changed on purpose, review the change, "
                       "then run python -m cascade_workbench manifest --write")
    return s, fresh


def write() -> Dict[str, Any]:
    """Publish the derived manifest. Nothing else writes it."""
    body = build()
    Path(FILE).write_text(text(body), encoding="utf-8", newline="\n")
    return body
