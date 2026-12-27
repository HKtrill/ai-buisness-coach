"""Who qualifies for full training (roadmap, Commit 6, first item), derived from the Commit 5 dispositions.

The rule is the contract's (``full_training``): once per *qualifying* architecture, inside its reserve. A Phase 3
designation is not a qualification. When nobody qualifies, the empty set is the result: no fit runs, the reserves stay
unspent, no manifest or bundle is made up, and the corrected PR 47 reference keeps its own frozen artifacts. If a record
does say that a policy qualified, ``dispose`` stops and says so; it never starts a training run."""
from __future__ import annotations

from typing import Any, Dict, Mapping

from ..model_evidence import dependencies as D
from . import require

ARMS = ("glass", "opaque")
#: what the roadmap item asks of a qualifying architecture, and why there is nothing to do it to
INAPPLICABLE = {
    "one full-training fit of the decision stage": "only a qualifying architecture is fitted on the full-training population",
    "an operating point re-locked on the full-training population": "the re-lock belongs to that fit",
    "an artifact manifest binding decision stage, upstream parents, score contracts, locks and traces":
        "there is no full-training artifact to bind; the development stores keep each fold's models, locks and traces",
    "reload and raw-input replay of a PR 48 artifact": "no PR 48 artifact exists; the development scoring path is replayed "
                                                       "from the raw rows instead, and the PR 47 artifacts are reloaded",
    "feature contracts and predicates of a feature-conditioned policy": "feature-conditioned abstention was never opened"}
STAGES = {
    "development scoring": "each outer block scored by models fitted on the other four; the source of every PR 48 number",
    "artifact freeze": "a full-population fit bound in a manifest; it has no outer evaluation (none was made in PR 48)",
    "ordinary inference": "a reloaded artifact scoring new rows; checked here for the two PR 47 bundles on their fixture rows",
    "deployment validation": "evidence on unexposed or forward-in-time rows for the exact policy; none exists for any system"}


def dispose(commit5: Mapping[str, Any], spec: Mapping[str, Any]) -> Dict[str, Any]:
    """The eligibility of every executed policy, and the empty qualifying set. ``commit5``: the authenticated record."""
    policies, reserve = commit5["policies"], spec["budgets"]["reserved"]["full_training"]
    require(set(policies) == set(D.POLICIES), "the Commit 5 record does not hold the seven executed policies")
    out: Dict[str, Any] = {}
    for p, v in policies.items():
        q, d = v["qualification"], v["dispositions"]
        require(isinstance(q.get("qualified"), bool), f"{p}: the record holds no conclusion on qualification")
        require(d["statistical_qualification"].startswith("qualified") == q["qualified"] ==
                d["full_training"].startswith("eligible"), f"{p}: its qualification and full-training dispositions contradict")
        out[p] = dict(arm=v["arm"], qualified=q["qualified"], eligible=q["qualified"], reason=q["statement"],
                      phase3_designation=d["phase3_designation"])
    qualified = {a: sorted(p for p, v in out.items() if v["arm"] == a and v["qualified"]) for a in ARMS}
    require(all(commit5["selection"][a]["qualified"] == qualified[a] for a in ARMS),
            "the selection and the policies' dispositions name different qualifying sets")
    named = {a: v for a, v in qualified.items() if v}
    require(not named, f"{named} qualified: this contradicts the accepted Commit 5 outcome. Nothing was trained; review the "
                       "records before full_training.rule is applied")
    spent = commit5["ledger"]["unspent"]["full_training"]
    require(spent["charged"] == 0 and spent["reserve"] == {a: reserve[a]["seconds"] for a in ARMS},
            "the full-training reserve was charged, or is not the registered one")
    return dict(rule=spec["full_training"]["rule"], derived_from=commit5["content_sha256"], policies=out,
                qualifying=qualified, gate="closed: the qualifying set is empty in both arms", fits=0,
                reserves={a: dict(registered=dict(reserve[a]), charged_fits=0, charged_seconds=0) for a in ARMS},
                kept={a: commit5["selection"][a]["kept"] for a in ARMS}, inapplicable=INAPPLICABLE, stages=STAGES,
                designated_not_trained=sorted(p for p, v in out.items() if v["phase3_designation"] == "designated"),
                later="Phase 3 may fully train a designated policy only under its own registration (contract 1.1.0, "
                      "retention.full_training)")


def artifacts() -> Dict[str, Any]:
    """The PR 47 full-population bundles that stay each arm's executable reference: identities from the tracked records.
    The bytes, the reload and the fixture replay are checked by ``replay.bundles`` on the machine that holds them."""
    from corrected_stage4 import step4b as S
    frozen, hand = S.read("c4_20261213_173854", "step4b_frozen"), S.read("c4_20261213_181405", "step4br_handoff")
    require(hand["body"]["frozen"] == frozen["content_sha256"] and hand["body"]["deployment"] == "not cleared",
            "the PR 47 handoff does not bind the frozen artifacts")
    return dict(run="c4_20261213_173854", frozen_record=frozen["content_sha256"], handoff=hand["content_sha256"],
                arms={a: dict(bundle=frozen["artifacts"][a]["sha256"], locks=frozen["artifacts"][a]["locks"],
                              upstream=frozen["artifacts"][a]["parents"], policy="native full coverage") for a in ARMS},
                deployment="not cleared", selective_reference="locked per outer fold only: no full-population lock of either "
                                                              "arm's kept selective reference exists")
