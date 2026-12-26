"""The downstream comparison amendment 1.2.0: its pins, bindings and identities hold, and an altered, misbound or
over-reaching copy is refused."""
import copy
import json

import pytest

from feature_research import pr46_amendment as A
from selective_cascade import contract as K
from selective_cascade.completion import comparison as C
from selective_cascade.completion import record


@pytest.fixture(scope="module")
def parts():
    previous, _ = A.read()
    return C.read(), A.specification(), previous


@pytest.fixture(scope="module")
def c5():
    return record.commit5()


def _set(tree, path, value):
    *parents, leaf = path.split(".")
    for p in parents:
        tree = tree[int(p)] if isinstance(tree, list) else tree[p]
    tree[int(leaf) if isinstance(tree, list) else leaf] = value


def test_the_amendment_is_pinned_and_names_everything_1_1_0_requires(parts):
    value, effective, previous = parts
    C.validate(value, effective, previous)
    assert set(previous["prospective_amendment"]["must_name"]) == set(C.MUST_NAME)
    assert value["amendment"]["amends"]["version"] == "1.1.0" and value["families"]["primary"]["m"] == 6
    assert "PR 51 executes it" in value["changes"][0]["v1_2_0"]
    # what is known about test-side outcomes: none from PR 48, none recorded for PR 46 to 48, and the exposed Phase 1 results named
    said = value["provenance"]
    assert "PR 48 computed no test-side outcome" in said and "records no test-side outcome of a PR 46, PR 47 or PR 48 system" in said
    assert "Phase 1 results on the exposed split" in said and "pr45_baseline and historical_crossover reuse PR 39 artifacts" in said


def test_the_earlier_versions_and_the_decision_contract_amendment_are_untouched(parts):
    from feature_research import arbiter_refinement as R
    value = parts[0]
    assert R.canonical(A.AMENDMENT) == A.AMENDMENT_SHA256 == value["amendment"]["amends"]["canonical_sha256"]
    other = json.loads((K.BANK / value["distinct_from"]["path"]).read_text(encoding="utf-8"))
    assert (other["id"], other["version"]) == (C.CONTRACT_ID, "1.2.0") and other["id"] != value["id"]
    assert C.FILE.name != (K.BANK / value["distinct_from"]["path"]).name


def test_the_effective_specification_keeps_everything_it_does_not_name(parts):
    _, before, _ = parts
    after = C.specification()
    assert after["version"] == "1.2.0" and "pr49" in after["contrasts"]                  # the sealed identifier stays
    assert "corrected PR 47 four-stage cascades" in after["contrasts"]["pr49"]
    changed = {"version", "contrasts", "roles"}
    assert all(after[k] == v for k, v in before.items() if k not in changed)
    assert {k: v for k, v in after["roles"].items() if k in before["roles"] and k != "pr46"} == {
        k: v for k, v in before["roles"].items() if k != "pr46"}
    assert set(after["roles"]) - set(before["roles"]) == {"corrected_cascades", "corrected_selective", "pr48_policies"}


@pytest.mark.parametrize("path, value, message", [
    ("id", "pr48-decision-contract", "not version 1.2.0 of the PR 45"),
    ("version", "1.1.0", "not version 1.2.0"),
    ("distinct_from.id", "pr45.stage4.comparison", "distinct from"),
    ("amendment.amends.canonical_sha256", "0" * 64, "not bound to 1.1.0"),
    ("amendment.base.canonical_sha256", "0" * 64, "not bound to 1.1.0"),
    ("parent_protocol.canonical_sha256", "0" * 64, "not bound to 1.1.0"),
    ("amendment.retroactive", "PR 46 verdicts are revised.", "retroactive"),
    ("changes.0.v1_1_0", "another wording", "does not amend 1.1.0 as written"),
    ("changes.0.path", "contrasts.pr51", "changed or added definitions differ"),
    ("additions.0.path", "roles.pr46", "changed or added definitions differ"),
    ("families.primary.m", 5, "size, slots and level disagree"),
    ("families.primary.slots.0.candidate", "linear_arbiter", "not eligible for the test side"),
    ("families.primary.slots.1.endpoint", "profit", "unknown endpoint"),
    ("margins.loss", 0.01, "margins are not protocol"),
    ("uncertainty.seed", 4506, "bootstrap is not 1.0.0's"),
    ("ownership.contrasts_pr49", "PR 48", "does not belong to PR 51"),
    ("ownership.pr48", "registers and executes this version", "does not belong to PR 51")])
def test_an_altered_amendment_is_refused(parts, path, value, message):
    doc = copy.deepcopy(parts[0])
    _set(doc, path, value)
    with pytest.raises(K.ContractError, match=message):
        C.validate(doc, *parts[1:])


def test_a_missing_or_extra_section_is_refused(parts):
    for doc in ({k: v for k, v in parts[0].items() if k != "restrictions"}, dict(parts[0], economic_threshold=1)):
        with pytest.raises(K.ContractError, match="sections differ"):
            C.validate(doc, *parts[1:])


def test_an_edited_file_fails_its_pin(tmp_path, monkeypatch, parts):
    doc = copy.deepcopy(parts[0])
    doc["restrictions"].append("one more")
    path = tmp_path / "comparison_amendment_v1_2.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(C, "FILE", path)
    with pytest.raises(K.ContractError, match="register a new version"):
        C.read()


def test_every_named_identity_is_the_recorded_one(parts, c5):
    out = C.identities(parts[0], c5)
    assert out["systems"] == 15 and "PR 48 policies" in out["checked"]
    reg = C.registration(c5)
    assert reg["owner"] == "PR 51" and reg["executed_in_pr48"] is False and reg["contrasts_pr49_kept"]


@pytest.mark.parametrize("path, value, check", [
    ("systems.corrected_glass.artifact.digest", "0" * 64, "corrected glass"),
    ("systems.linear_arbiter.records.refinement_locks.content", "0" * 64, "linear arbiter refinement_locks"),
    ("systems.pr46_glass_b.policy_digest", "0" * 64, "pr46_glass_b"),
    ("systems.pr47_selective_reference.locks_record", "0" * 64, "kept selective reference"),
    ("systems.pr48.OPAQUE-A0.locks", "0" * 64, "PR 48 policies"),
    ("systems.pr48.R-1.phase3_designation", "designated", "PR 48 policies"),
    ("systems.pr48.OPAQUE-B0.test_side", "eligible", "eligibility follows qualification"),
    ("evidence.qualification.qualified", dict(glass=["R-1"], opaque=[]), "empty qualifying set"),
    ("evidence.corrected_handoff.content", "0" * 64, "PR 47 handoff")])
def test_another_identity_or_a_promoted_policy_is_refused(parts, c5, path, value, check):
    doc = copy.deepcopy(parts[0])
    _set(doc, path, value)
    with pytest.raises(K.ContractError, match=check):
        C.identities(doc, c5)


def test_a_later_pull_requests_records_are_seen(tmp_path):
    for n in ("pr47", "pr48", "notes"):
        (tmp_path / n).mkdir()
    assert C.executed(tmp_path) == []
    (tmp_path / "pr51").mkdir()
    assert C.executed(tmp_path) == ["pr51"] and C.executed() == []
