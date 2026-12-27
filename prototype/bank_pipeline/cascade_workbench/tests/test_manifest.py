"""The comparison manifest against the sealed records of this repository. Fit-free; tracked files only."""
from __future__ import annotations

import json

import numpy as np
import pytest

from cascade_workbench import manifest as M, reference as R
from feature_research import research_records as records

LOGS = M.BANK / "research_logs"
HISTORICAL = {"pr39_cascade.glass", "pr39_cascade.opaque", "pr45_baseline.glass", "pr45_baseline.opaque", "normalized_formula",
              "linear_arbiter", "historical_crossover", "pr46_glass_b", "pr46_opaque_meta"}
CORRECTED = {"corrected_glass", "corrected_opaque", "pr47_selective_reference.glass", "pr47_selective_reference.opaque"}
PR48 = {"pr48." + n for n in ("GLASS-A0", "G-1", "G-2", "R-1", "OPAQUE-B0", "OPAQUE-A0", "A0-L")}
STANDALONE = {"standalone.ebm_engineered", "standalone.xgb_engineered"}


def raw(path):
    """A tracked record as plain JSON: these tests state the expected identity without the module they test."""
    return json.loads((LOGS / path).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def systems():
    return M.current()["systems"]


@pytest.fixture(scope="module")
def amendment():
    return raw("pr48/comparison_amendment_v1_2.json")


def files(entry):
    return {a["name"]: a for a in entry["artifacts"]}


# --------------------------------------------------------------------------- completeness and determinism
def test_every_registered_system_has_one_entry(systems, amendment):
    assert set(systems) == HISTORICAL | CORRECTED | PR48 | STANDALONE
    single = {"corrected_glass", "corrected_opaque", "linear_arbiter", "historical_crossover", "pr46_glass_b", "pr46_opaque_meta"}
    paired = {"pr45_baseline", "pr47_selective_reference"}
    assert set(amendment["systems"]) == single | paired | {"pr48"}, "a registered system is not covered by the manifest"
    assert {f"pr48.{n}" for n in amendment["systems"]["pr48"]} == PR48


def test_entries_state_everything_a_reader_needs(systems):
    needed = {"id", "arm", "role", "title", "source", "records", "artifacts", "input", "scores", "policy", "operating_range", "population",
              "status", "transfer", "test_side", "capabilities", "restrictions"}
    populations = M.current()["populations"]
    for name, e in systems.items():
        assert needed <= set(e) and e["id"] == name and e["restrictions"] and e["scores"], name
        assert set(e["capabilities"]) == set(M.SCOPES) and all(c["how"] if c["available"] else c["reason"] for c in e["capabilities"].values())
        assert e["population"] in populations and e["policy"]["lock"], name
        for a in e["artifacts"]:
            assert len(a["sha256"]) == 64 and a["pinned_by"] and not a["path"].startswith("/") and ":" not in a["path"], a["name"]
        assert all(len(r.get("content_sha256") or r["file_sha256"]) == 64 for r in e["records"]) and e["records"], name


def test_the_manifest_is_the_same_every_time():
    first, again = M.build(), M.build()
    assert first is not again and M.text(first) == M.text(again)
    assert M.FILE.read_bytes() == M.text(again).encode("utf-8"), "publish it again: python -m cascade_workbench manifest --write"
    assert records.content_digest({k: v for k, v in again.items() if k != "content_sha256"}) == again["content_sha256"]


# --------------------------------------------------------------------------- agreement with the authoritative registrations
def test_corrected_identities_are_the_registered_ones(systems, amendment):
    four, frozen = raw("pr47/c4_20261213_152316/step4a_locks.json"), raw("pr47/c4_20261213_173854/step4b_frozen.json")
    recovery, plan = raw("pr47/step4b_recovery_v1.json"), raw("pr47/c4_20261213_173854/step4b_plan.json")
    seal = raw("pr47/c3_20261211_013655/step3b_streams.json")
    for arm in M.ARMS:
        e, bundle = systems[f"corrected_{arm}"], files(systems[f"corrected_{arm}"])["bundle"]["sha256"]
        assert bundle == amendment["systems"][f"corrected_{arm}"]["artifact"]["digest"] == frozen["artifacts"][arm]["sha256"] == \
            recovery["artifacts"][f"{arm}.joblib"]
        assert e["policy"]["cuts"] == dict(full=raw("pr47/c4_20261213_173854/step4b_locks.json")["sites"][arm]["native"]["cut"], **{
            f"outer_{k}": four["sites"][arm][str(k)]["native"]["cut"] for k in M.FOLDS})
        assert files(e)["sealed streams"]["sha256"] == seal["archive"]["sha256"] and e["input"]["schema"] == frozen["artifacts"][arm]["schema"]
        nodes = [a for a in e["artifacts"] if "context" in a]
        assert {a["context"] for a in nodes} == {"full", *(f"outer_{k}" for k in M.FOLDS)}
        for a in nodes:
            node, _, key = a["name"].rpartition(".")
            assert a["sha256"] == plan["inputs"]["checkpoints"][node]["outputs"][key]["sha256"]
            assert a["receipt_sha256"] == seal["nodes"][node]["receipt_sha256"]


def test_historical_identities_are_the_registered_ones(systems, amendment):
    freeze, first = raw("pr45/c6_20261202_230202/artifact_freeze.json"), raw("pr46/comparison_amendment_v1_1.json")
    upstream = raw("pr45/c2_20261201_151552/final_upstream_inputs.json")["roles"]
    for arm, old in M.HISTORICAL.items():
        assert files(systems[f"pr45_baseline.{arm}"])["stage4"]["sha256"] == freeze["artifacts"][old]["sha256"]
        e = systems[dict(glass="pr46_glass_b", opaque="pr46_opaque_meta")[arm]]
        stated = first["pr46_references"][old]
        assert files(e)["model"]["sha256"] == stated["model"]["sha256"] and e["policy"]["cuts"] == dict(cut=stated["cut"])
        assert e["records"][0]["file_sha256"] == stated["policy_sha256"] == amendment["systems"][e["id"]]["policy_digest"]
        for a in systems[f"pr39_cascade.{arm}"]["artifacts"]:
            assert a["name"].startswith("stage4") or a["sha256"] == upstream[a["name"]]["sha256"]


def test_policy_locks_and_evaluations_are_the_registered_ones(systems, amendment):
    for name, x in amendment["systems"]["pr48"].items():
        e = systems[f"pr48.{name}"]
        assert e["policy"]["lock"] == x["locks"] and {r["content_sha256"] for r in e["records"]} == {v for v in (x["locks"], x["evaluation"]) if v}
        for a in e["artifacts"]:
            receipt = json.loads((M.BANK / a["receipt"]).read_text(encoding="utf-8"))
            assert receipt["content_sha256"] == a["receipt_sha256"] and a["sha256"] in {v["sha256"] for v in receipt["outputs"].values()}
    for arm in M.ARMS:
        assert systems[f"pr47_selective_reference.{arm}"]["policy"]["name"] == amendment["systems"]["pr47_selective_reference"]["policy"][arm]


def test_the_common_rows_and_their_order_come_back_from_the_tracked_data():
    """The registered row and fold digests, rebuilt from the CSV: outer blocks 0 to 4, source order inside a block. Each fold's
    fitting reference and stored rows are the sealed ones too, which is what a development load compares the artifacts with."""
    from corrected_cascade.graph import contexts
    from feature_research.stage4_nested import _array_digest
    from shared.features import asof
    trust = R._trust()
    pop, want, rows, fold = R._population(trust), trust.manifest["populations"]["common_development"], [], []
    for k in M.FOLDS:
        inside = contexts("excluded_block")[f"outer_{k}"].mask(pop.fold)
        reference = asof.AsOfReference(pop.X.loc[inside], pop.y.loc[inside])
        block = pop.X.loc[np.asarray(pop.fold) == k]
        ids = block.index[asof.encode(reference, block).eligible].to_numpy(np.int64)
        rows.append(ids)
        assert reference.digest() == raw("pr47/c3_20261211_013655/step3b_streams.json")["bundles"][f"outer_{k}"]["pool"]["reference_sha256"]
        stored = raw("pr47/c4_20261213_173854/step4b_outer.json")["archive"]["arrays"]
        assert {stored[f"{arm}.fold{k}.rows"]["sha256"] for arm in M.ARMS} == {_array_digest(ids)}
        fold.append(np.full(len(ids), k, np.int8))
    rows, fold = np.concatenate(rows), np.concatenate(fold)
    assert (len(rows), _array_digest(rows), _array_digest(fold)) == (want["rows"], want["digests"]["rows"], want["digests"]["fold"])


# --------------------------------------------------------------------------- roles, separation and restrictions
def test_historical_and_corrected_systems_stay_apart(systems):
    populations = {n: e["population"] for n, e in systems.items()}
    assert {n for n, p in populations.items() if p == "historical_training"} == HISTORICAL
    owned = lambda names: {a["sha256"] for n in names for a in systems[n]["artifacts"]}
    assert not owned(HISTORICAL) & owned(set(systems) - HISTORICAL)
    for n in HISTORICAL:
        offered = {s for s, c in systems[n]["capabilities"].items() if c["available"]}
        assert offered <= {"stage4"} and systems[n]["role"] in ("historical_control", "experimental_reference"), n


def test_files_with_held_out_content_are_never_opened(systems):
    kept_closed = {a["path"]: a for e in systems.values() for a in e["artifacts"] if a.get("holds")}
    assert len(kept_closed) == 9 and all(a["opened_by"] is None for a in kept_closed.values())
    assert all(a.get("holds") for n in ("pr39_cascade.glass", "pr39_cascade.opaque") for a in systems[n]["artifacts"])
    for e in systems.values():
        for q in R.requests(e):
            _, needed = R._plan(e, q["scope"], q["fold"])
            closed = [a["name"] for a in needed if a.get("holds")]
            assert closed == (["model"] if e["id"] == "pr46_glass_b" else []), (e["id"], q)


def test_nothing_claims_more_than_the_evidence(systems):
    for name, e in systems.items():
        assert e["status"]["deployment_validated"] is False and e["test_side"]["permitted_in_pr49"] is False, name
        if name in PR48:
            assert e["status"]["qualification"].startswith("not qualified") and e["status"]["adoption"] == "not adopted"
        if e["policy"]["kind"] == "selective":
            assert not e["capabilities"]["inference"]["available"] and "never averaged" in e["capabilities"]["inference"]["reason"], name
    assert {n for n, e in systems.items() if e["capabilities"]["inference"]["available"]} == {"corrected_glass", "corrected_opaque"}
    for arm in M.ARMS:
        assert set(systems[f"pr47_selective_reference.{arm}"]["policy"]["cuts"]) == set("01234"), "one cut pair per fold and no other"
    crossover = systems["historical_crossover"]
    assert crossover["cells"]["glass_meta"].startswith("missing") and len(crossover["artifacts"]) == 1
    assert not systems["linear_arbiter"]["artifacts"], "no linear arbiter was ever stored"


# --------------------------------------------------------------------------- stale or altered
def _published(tmp_path, monkeypatch, change):
    body = json.loads(M.FILE.read_text(encoding="utf-8"))
    change(body)
    body["content_sha256"] = records.content_digest({k: v for k, v in body.items() if k != "content_sha256"})
    monkeypatch.setattr(M, "FILE", tmp_path / "comparison_manifest.json")
    M.FILE.write_text(M.text(body), encoding="utf-8")


@pytest.mark.parametrize("change, said", [
    (lambda b: b["systems"]["corrected_glass"]["artifacts"][0].update(sha256="0" * 64), "systems.corrected_glass.artifacts"),
    (lambda b: b["systems"]["pr48.R-1"]["capabilities"]["inference"].update(available=True), "capabilities.inference.available"),
    (lambda b: b["systems"].pop("linear_arbiter"), "systems.linear_arbiter: not published"),
    (lambda b: b.update(version="0.9.0"), "version")])
def test_an_altered_copy_is_refused_even_with_a_matching_digest(tmp_path, monkeypatch, change, said):
    _published(tmp_path, monkeypatch, change)
    with pytest.raises(M.ManifestError, match="stale or altered.*" + said.replace(".", r"\.")):
        M.current()
    with pytest.raises(M.ManifestError):
        R.load("corrected_glass", "inference")


def test_a_missing_or_unreadable_copy_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "FILE", tmp_path / "comparison_manifest.json")
    with pytest.raises(M.ManifestError, match="missing"):
        M.current()
    M.FILE.write_text("{", encoding="utf-8")
    with pytest.raises(M.ManifestError, match="not readable"):
        M.current()
