"""The downstream comparison amendment 1.2.0 (``research_logs/pr48/comparison_amendment_v1_2.json``), checked fit-free.

It amends the PR 45 Step 5C comparison specification (``pr45.stage4.comparison``: 1.0.0, then 1.1.0 from PR 46) and is
registered before any test-side evaluation. PR 51 executes it. It is **not** the PR 48 decision-contract amendment 1.2.0
(``pr48-decision-contract``, R-1 only): same number, another document, and ``read`` refuses one that forgets the difference.

``read`` checks the pinned digest, the binding to 1.1.0, 1.0.0 and protocol 1.0.1, and every changed definition against an
exact read of the effective 1.1.0. ``identities`` checks every named system against the tracked records, and that a system is
eligible for the test side only where its records allow it. ``specification`` returns the effective 1.2.0 definitions.
Nothing is fitted or scored, and no test row or label is read."""
from __future__ import annotations

import copy
import json
from pathlib import PurePosixPath
from typing import Any, Dict, Mapping, Optional

from .. import contract as K
from . import require

FILE = K.BANK / "research_logs" / "pr48" / "comparison_amendment_v1_2.json"
SHA256 = "868abc748be19fc6c2122da906f3da182f557bd0fbe7be7ee24cb4096d02681b"
ID, VERSION, CONTRACT_ID = "pr45.stage4.comparison", "1.2.0", "pr48-decision-contract"
CHANGED = ("contrasts.pr49", "roles.pr46")
ADDED = ("roles.corrected_cascades", "roles.corrected_selective", "roles.pr48_policies")
SECTIONS = {"id", "version", "title", "distinct_from", "amendment", "parent_protocol", "provenance", "changes", "additions",
            "systems", "evidence", "eligibility", "populations", "definitions", "selective_procedure", "unavailable",
            "families", "margins", "uncertainty", "reviewer_scenarios", "feature_conditioned", "restrictions", "ownership"}
#: 1.1.0's prospective_amendment.must_name, and the sections that answer it
MUST_NAME = {"the architectures and their roles, each by an authenticated frozen identity": ("systems", "additions"),
             "the comparators in their own roles: both four-stage cascades and the PR 46 research references": ("systems",),
             "the primary families, endpoints, margins and multiplicity": ("families", "margins", "uncertainty"),
             "the populations, denominators and coverage conditions, including three-action outputs":
                 ("populations", "definitions", "selective_procedure")}


def _at(tree: Mapping[str, Any], path: str) -> Any:
    for part in path.split("."):
        require(isinstance(tree, Mapping) and part in tree, f"comparison 1.1.0 has no {path}")
        tree = tree[part]
    return tree


def validate(value: Mapping[str, Any], effective: Mapping[str, Any], previous: Mapping[str, Any]) -> None:
    """Structure and bindings of the amendment against the effective 1.1.0 definitions and the 1.1.0 file."""
    from feature_research import arbiter_baseline as B
    from feature_research import arbiter_registration as reg
    from feature_research import pr46_amendment as A
    require(set(value) == SECTIONS, f"the comparison amendment's sections differ: {sorted(set(value) ^ SECTIONS)}")
    require((value["id"], value["version"]) == (ID, VERSION) and previous["id"] == ID and previous["version"] == "1.1.0",
            "the comparison amendment is not version 1.2.0 of the PR 45 comparison specification")
    other = value["distinct_from"]
    require((other["id"], other["version"]) == (CONTRACT_ID, VERSION) and other["id"] != value["id"],
            "the comparison amendment does not name the decision-contract amendment it is distinct from")
    a = value["amendment"]
    require(a["amends"]["canonical_sha256"] == A.AMENDMENT_SHA256 and a["base"]["canonical_sha256"] == B.COMPARISON_SHA256
            and value["parent_protocol"]["canonical_sha256"] == reg.DIGEST,
            "the comparison amendment is not bound to 1.1.0, 1.0.0 and protocol 1.0.1")
    require(a["retroactive"].startswith("None."), "the comparison amendment claims a retroactive effect")
    require(tuple(c["path"] for c in value["changes"]) == CHANGED and tuple(x["path"] for x in value["additions"]) == ADDED,
            "the changed or added definitions differ from those registered")
    for c in value["changes"]:
        require(_at(effective, c["path"]) == c["v1_1_0"] != c["v1_2_0"] and c["reason"],
                f"{c['path']}: the amendment does not amend 1.1.0 as written")
    for x in value["additions"]:
        parent, _, leaf = x["path"].rpartition(".")
        require(leaf not in _at(effective, parent) and x["value"], f"{x['path']}: already defined in 1.1.0")
    needs = previous["prospective_amendment"]
    require(needs["version"] == VERSION and set(needs["must_name"]) == set(MUST_NAME) and
            all(value[s] for names in MUST_NAME.values() for s in names), "a definition 1.1.0 requires is not named")
    _families(value, effective)


def _families(value: Mapping[str, Any], effective: Mapping[str, Any]) -> None:
    primary, systems = value["families"]["primary"], value["systems"]
    slots, m = primary["slots"], primary["m"]
    require(m == len(slots) == len({s["id"] for s in slots}) and primary["level"].startswith(f"1 - 0.05/{m}"),
            "the primary family's size, slots and level disagree")
    for s in slots:
        require(s["endpoint"] in primary["endpoints"] and s["candidate"] != s["reference"] and
                all(systems[s[side]]["test_side"].startswith("eligible") for side in ("candidate", "reference")),
                f"{s['id']}: an unknown endpoint, or a system that is not eligible for the test side")
    require((value["margins"]["loss"], value["margins"]["average_precision"], value["margins"]["partial_aurc"]) == (.005,) * 3
            and "loss 0.005, average precision 0.005, partial AURC 0.005" in effective["margins"]["values"],
            "the margins are not protocol 1.0.1's")
    require(f"seed {value['uncertainty']['seed']}" in effective["uncertainty"]["test_side"] and
            value["uncertainty"]["replicates"] == 12000 and "12,000 replicates" in effective["uncertainty"]["test_side"],
            "the test-side bootstrap is not 1.0.0's")
    require(value["ownership"]["contrasts_pr49"] == "PR 51" and "none of it" in value["ownership"]["pr48"],
            "the execution of contrasts.pr49 does not belong to PR 51 alone")


def read() -> Dict[str, Any]:
    """The amendment after its pin, structure and bindings hold."""
    from feature_research import arbiter_refinement as R
    from feature_research import pr46_amendment as A
    require(R.canonical(FILE) == SHA256, "changed comparison amendment 1.2.0: register a new version")
    value = json.loads(FILE.read_text(encoding="utf-8"))
    previous, _ = A.read()
    validate(value, A.specification(), previous)
    other = value["distinct_from"]
    require(R.canonical(K.BANK / other["path"]) == other["canonical_sha256"], "the decision-contract amendment 1.2.0 differs")
    return value


def specification() -> Dict[str, Any]:
    """The effective 1.2.0 definitions: the effective 1.1.0 ones with every named change and addition applied."""
    from feature_research import pr46_amendment as A
    value, spec = read(), copy.deepcopy(A.specification())
    for path, new in [(c["path"], c["v1_2_0"]) for c in value["changes"]] + [(x["path"], x["value"]) for x in value["additions"]]:
        parent, _, leaf = path.rpartition(".")
        _at(spec, parent)[leaf] = new
    return dict(spec, version=VERSION)


def identities(value: Mapping[str, Any], commit5: Mapping[str, Any]) -> Dict[str, Any]:
    """Every system the amendment names against its tracked record. ``commit5``: the authenticated Commit 5 record, whose
    dispositions decide which PR 48 policies could be eligible (none)."""
    from corrected_stage4 import step4b as S
    from feature_research import pr46_amendment as A
    from feature_research import research_records as records
    from ..model_evidence import dependencies as D
    systems, ev, checks = value["systems"], value["evidence"], {}
    q = ev["qualification"]
    checks["Commit 5 record"] = (q["run"], q["content"]) == (commit5["run"]["run_id"], commit5["content_sha256"])
    qualified = {a: commit5["selection"][a]["qualified"] for a in ("glass", "opaque")}
    checks["empty qualifying set"] = q["qualified"] == qualified == dict(glass=[], opaque=[])
    frozen = S.read("c4_20261213_173854", "step4b_frozen")
    for arm in ("glass", "opaque"):
        a = systems[f"corrected_{arm}"]["artifact"]
        checks[f"corrected {arm}"] = (a["digest"], a["frozen_record"]) == (frozen["artifacts"][arm]["sha256"],
                                                                           frozen["content_sha256"])
    h = ev["corrected_handoff"]
    checks["PR 47 handoff"] = S.read(h["run"], h["record"])["content_sha256"] == h["content"]
    pr45 = K.BANK / "research_logs" / "pr45"
    for name in ("pr45_baseline", "historical_crossover"):
        checks[name] = records.read_run_record("c5_20261202_193237", "baseline_specification", root=pr45)[
            "content_sha256"] == systems[name]["baseline_record"]
    for name, r in systems["linear_arbiter"]["records"].items():
        checks[f"linear arbiter {name}"] = records.read_run_record(r["run"], name, root=pr45)["content_sha256"] == r["content"]
    refs = json.loads(A.AMENDMENT.read_text(encoding="utf-8"))["pr46_references"]
    for name, arm in (("pr46_glass_b", "glass"), ("pr46_opaque_meta", "blackbox")):
        checks[name] = systems[name]["policy_digest"] == refs[arm]["policy_sha256"]
    kept = systems["pr47_selective_reference"]
    checks["kept selective reference"] = (
        S.read("c5_20261214_164848", "step5b_locks")["content_sha256"] == kept["locks_record"]
        and kept["policy"] == {a: commit5["selection"][a]["kept"] for a in ("glass", "opaque")})
    named = systems["pr48"]
    checks["PR 48 policies"] = set(named) == set(D.POLICIES) and all(
        (v["run"], v["arm"]) == (D.POLICIES[p].run, D.POLICIES[p].arm) and
        {n: v[n] for n in ("locks", "evaluation", "outcome")} == commit5["policies"][p]["source"] and
        v["phase3_designation"] == commit5["policies"][p]["dispositions"]["phase3_designation"] and
        v["qualified"] == commit5["policies"][p]["qualification"]["qualified"] for p, v in named.items())
    checks["test-side eligibility follows qualification"] = all(
        v["qualified"] or v["test_side"].startswith("not eligible") for v in named.values())
    failing = [n for n, ok in checks.items() if not ok]
    require(not failing, f"the comparison amendment names identities the records do not hold: {failing}")
    return dict(checked=sorted(checks), systems=len(systems) - 1 + len(named))


def executed(logs: Optional[Any] = None) -> list:
    """Research folders of a pull request that could hold a test-side comparison (PR 49 or later). There must be none. This is a
    scan of the repository: it shows that no such record exists here, not what was computed elsewhere."""
    base = logs or K.BANK / "research_logs"
    return sorted(p.name for p in base.iterdir() if p.is_dir() and p.name.startswith("pr") and
                  p.name[2:].isdigit() and int(p.name[2:]) >= 49)


def registration(commit5: Mapping[str, Any]) -> Dict[str, Any]:
    """What the Commit 6 record keeps of the registered amendment."""
    value = read()
    ids, later = identities(value, commit5), executed()
    require(not later, f"a later pull request already holds records: {later}")
    effective = specification()
    return dict(id=value["id"], version=value["version"], registered_as=PurePosixPath("research_logs/pr48") .joinpath(
        FILE.name).as_posix(), canonical_digest=SHA256, amends=value["amendment"]["amends"]["version"],
        distinct_from=f"{value['distinct_from']['id']} {value['distinct_from']['version']}",
        changed=list(CHANGED), added=list(ADDED), primary_family=dict(
            id=value["families"]["primary"]["id"], m=value["families"]["primary"]["m"],
            slots=[s["id"] for s in value["families"]["primary"]["slots"]]),
        identities=ids, unavailable=value["unavailable"]["known"], owner=value["ownership"]["contrasts_pr49"],
        contrasts_pr49_kept="pr49" in effective["contrasts"], executed_in_pr48=False)
