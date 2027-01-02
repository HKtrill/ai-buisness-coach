"""The planner against PR 47's own graph and contracts: which nodes a configuration refits, what it reuses, and what is said about it."""
from __future__ import annotations

import dataclasses
import functools
import json
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from cascade_workbench import manifest as M
from cascade_workbench import planning as PL
from cascade_workbench import procedures as P
from cascade_workbench import schema as S
from cascade_workbench import steps as T
from cascade_workbench.configuration import WorkbenchConfig
from cascade_workbench.schema import ConfigurationError
from corrected_cascade import graph as G

from .test_consumption import GIVEN, OTHER, SETS, reference

KEEP, FIT, DECIDE, SCORE, UNUSED = PL.KEEP, PL.FIT, PL.DECIDE, PL.SCORE, PL.UNUSED
DEVELOPMENT = [c for c in G.contexts("excluded_block") if c != "full"]
KINDS = dict(glass=dict(stage1=["lr"], stage2=["glass_crossfit", "glass_router"], stage3=["ebm_lock", "ebm_producer"]),
             opaque=dict(stage1=["mlp"], stage2=["rf_crossfit", "rf_router"], stage3=["xgb_lock", "xgb_producer"]))
CHANGE = dict(glass=dict(stage1=dict(C=1.), stage2=dict(max_pass2_rules=12), stage3=dict(learning_rate=.02), stage4=dict(target_recall=.8)),
              opaque=dict(stage1=dict(width=32), stage2=dict(max_depth=4), stage3=dict(max_depth=4), stage4=dict(proposals=SETS)))
graph = functools.lru_cache(maxsize=None)(lambda: G.build("excluded_block"))


def kinds(names):
    return {n.split(".")[1] for n in names}


def contexts(names):
    return {n.split(".")[0] for n in names}


def refits(p):
    return {n for n, a in p.nodes.items() if a == FIT}


# =========================================================================== against PR 47's own identities
def test_every_setting_moves_exactly_the_node_kinds_it_names():
    """``describe`` enters PR 47's contracts. A changed setting changes the text of the nodes that read it, and of no other."""
    for arm in S.ARMS:
        base = P.registered().describe
        for x in S.settings(arm):
            if not x.editable or x.section in ("stage4", "policy") or x.name in ("interactions", "weighting"):
                continue
            config = reference(arm).change({x.section: {**GIVEN.get((arm, x.path), {}), x.name: OTHER[arm][x.section][x.name]}})
            said = P.settings(config, provider=base["provider"]).describe
            assert {k for k in base if said[k] != base[k]} == set(x.kinds), x.path


@functools.lru_cache(maxsize=None)
def _contracts(arm, *sections):
    """PR 47's contract digest of every node and request of the arm, on the small synthetic population."""
    from tests.support import graph_world as GW
    config = reference(arm)
    if sections:
        config = config.change({s: CHANGE[arm][s] for s in sections})
    pop, base = GW.population(), P.registered()
    made = G.contracts(graph(), pop.X, pop.y, pop.fold, P.settings(config, provider=base.provider).describe, code="0" * 64, env=dict(python="x"))
    return {n: G.digest(c) for n, c in made.items()}


@pytest.mark.parametrize("arm", S.ARMS)
@pytest.mark.parametrize("sections", [("stage1",), ("stage2",), ("stage3",), ("stage1", "stage2"), ("stage1", "stage3"), ("stage2", "stage3"),
                                      ("stage1", "stage2", "stage3")], ids="+".join)
def test_the_planner_refits_exactly_the_nodes_whose_pr_47_contract_changes(arm, sections):
    """PR 47 never reuses a node under another contract. Its Merkle digests are an independent answer to the planner's question."""
    old, new = _contracts(arm), _contracts(arm, *sections)
    moved = {n for n in old if old[n] != new[n] and not n.startswith("full.") and (graph().nodes.get(n) or graph().requests[n]).arm == arm}
    p = PL.resolve(reference(arm).change({s: CHANGE[arm][s] for s in sections}))
    planned = refits(p) | {r for r, a in p.requests.items() if a == SCORE}
    assert planned == moved
    assert not {n for n in p.parents} & moved and {**p.nodes, **p.requests}.keys() == planned | set(p.parents)


# =========================================================================== the ten cases
@pytest.mark.parametrize("arm", S.ARMS)
def test_1_the_unchanged_reference_needs_nothing(arm):
    p = PL.resolve(reference(arm))
    assert not p.nodes and not p.requests and set(p.folds.values()) == {KEEP} and p.policy == KEEP
    assert not p.needs_fit and p.mode == "inspection" and not p.work and not p.seconds
    text = reference(arm).preview().text
    assert "not required" in text and "refit" not in text


@pytest.mark.parametrize("arm", S.ARMS)
def test_2_a_policy_change_fits_nothing(arm):
    known, new = WorkbenchConfig.profile(arm, "balanced"), reference(arm).override(policy=dict(family="coverage", coverage=.777))
    for config, lock, files in ((known, "sealed cuts", ["stored calls"]), (new, "lock", ["stored calls", "fitting-side scores"])):
        p = PL.resolve(config)
        assert not p.nodes and not p.requests and set(p.folds.values()) == {KEEP} and p.policy == lock
        assert not p.needs_fit and p.mode == "replay" and [f["name"] for f in p.files] == files and not p.seconds
    assert "already scored this policy" in known.preview().text and "new look at the outer rows" in new.preview().text


@pytest.mark.parametrize("policy", [dict(family="coverage_split", coverage=.777), dict(family="joint", coverage=.777), dict(
    family="recall_target", effective_recall=.777)], ids=lambda p: p["family"])
def test_2_a_cut_that_needs_labels_reads_the_sealed_streams(policy):
    """The stored fitting-side scores hold no row ids and no labels. The streams say which rows they belong to. A plan without them could be
    started where they are missing, and would stop in the middle."""
    p = PL.resolve(reference("opaque").override(policy=policy))
    assert p.policy == "lock" and [f["name"] for f in p.files] == ["sealed streams", "stored calls", "fitting-side scores"]


def test_2_a_class_cut_is_chosen_again_without_a_fit():
    p = PL.resolve(reference("opaque").override(stage4=dict(class_cuts=[.3, .5])))
    assert set(p.folds.values()) == {DECIDE} and not p.needs_fit and p.mode == "replay" and not p.nodes
    assert [f["name"] for f in p.files] == ["sealed streams", "stored calls", "fitting-side scores"], "the cut is chosen with the fitting labels"
    preset = PL.resolve(WorkbenchConfig.profile("opaque", "balanced").override(stage4=dict(class_cuts=[.3, .5])))
    assert preset.policy == "lock", "other calls, so the cuts PR 47 locked for the old ones do not apply"
    sure = PL.resolve(reference("opaque").override(
        stage4=dict(class_cuts=[.3, .5]), policy=dict(family="coverage", coverage=.8, ordering="reliability")))
    assert sure.needs_fit and sure.reliability, "a reliability estimate learns from the calls"


def test_2_a_comparison_says_when_a_policy_needs_an_estimate_of_its_own():
    """The table of differences said that no policy needs a fit. PR 47's reliability estimate belongs to PR 47's calls alone, and the plan knew it."""
    sure = dict(policy=dict(family="coverage", coverage=.7, ordering="reliability"))
    same, other = reference("opaque").override(stage3=dict(weighting="balanced")), reference("opaque").bypass_stage2()
    for before, own in ((reference("opaque"), False), (same, False), (other, True)):
        after = before.override(**sure)
        said = after.compare(before).text
        assert PL.resolve(after).reliability is own
        assert ("a reliability estimate for its own calls" in said, "Together: no fit" in said) == (own, not own), said


@pytest.mark.parametrize("arm", S.ARMS)
@pytest.mark.parametrize("section, also", [("stage1", ["stage3"]), ("stage2", ["stage3"]), ("stage3", [])],
                         ids=["3 stage 1", "4 stage 2", "5 stage 3"])
def test_3_to_5_one_stage_refits_itself_and_what_follows(arm, section, also):
    p = PL.resolve(reference(arm).change({section: CHANGE[arm][section]}))
    want = {k for s in (section, *also) for k in KINDS[arm][s]}
    assert kinds(refits(p)) == want and contexts(refits(p)) == set(DEVELOPMENT) and len(refits(p)) == 15 * len(want)
    assert set(p.requests.values()) == {SCORE} and len(p.requests) == 25 and set(p.folds.values()) == {FIT} and p.policy == KEEP
    others = {k for s in KINDS[arm] for k in KINDS[arm][s]} - want
    assert others <= kinds(p.parents) <= others | {"pool", "stage3_block"}, "what is not refitted is reused, with its sealed receipt"
    assert all(p.parents[n] == PL.seal()["nodes"][n]["receipt_sha256"] for n in p.parents)


def test_5_an_xgboost_change_reuses_the_network_and_the_router():
    p = PL.resolve(reference("opaque").override(stage3=dict(learning_rate=.05)))
    assert kinds(p.parents) == {"pool", "stage3_block", "mlp", "rf_crossfit", "rf_router"} and kinds(refits(p)) == {"xgb_lock", "xgb_producer"}
    assert p.work["xgb_fits"] == 15 * 25 and p.work["stage4_fits"] == 5 * 37 and not {"mlp_fits", "rf_forests"} & set(p.work)
    stages = reference("opaque").override(stage3=dict(learning_rate=.05)).preview().data["stages"]
    assert stages["Stage 1"] == stages["Stage 2"] == "reuse" and stages["Stage 3"].startswith("refit in all 15 contexts")


@pytest.mark.parametrize("arm", S.ARMS)
def test_6_a_stage_4_change_reuses_the_sealed_streams(arm):
    p = PL.resolve(reference(arm).change(dict(stage4=CHANGE[arm]["stage4"])))
    assert not p.nodes and set(p.requests.values()) == {KEEP} and len(p.requests) == 25 and set(p.folds.values()) == {FIT}
    assert [f["name"] for f in p.files] == ["sealed streams"] and p.work == dict(stage4_fits=20 if arm == "glass" else 5 * 7)


@pytest.mark.parametrize("arm", S.ARMS)
def test_7_several_changes_are_the_union_of_their_plans(arm):
    alone = {s: PL.resolve(reference(arm).change({s: CHANGE[arm][s]})) for s in CHANGE[arm]}
    for some in (("stage1", "stage3"), ("stage1", "stage2", "stage3", "stage4"), ("stage3", "stage4")):
        p = PL.resolve(reference(arm).change({s: CHANGE[arm][s] for s in some}))
        assert refits(p) == set().union(*(refits(alone[s]) for s in some))
        assert set(p.folds.values()) == {FIT}


@pytest.mark.parametrize("arm", S.ARMS)
def test_8_the_bypass_fits_no_router_and_reuses_stage_1(arm):
    lock, crossfit, _ = PL.CHOICE[arm]
    config = reference(arm).bypass_stage2()
    p = PL.resolve(config)
    assert set(p.at(UNUSED)) == {f"{c}.{k}" for c in DEVELOPMENT for k in KINDS[arm]["stage2"]} and not set(p.at(UNUSED)) & set(p.parents)
    assert kinds(refits(p)) == set(KINDS[arm]["stage3"]) and len(refits(p)) == 30 and KINDS[arm]["stage1"][0] in kinds(p.parents)
    assert set(p.requests.values()) == {SCORE} and set(p.folds.values()) == {FIT}
    assert not {"glass_fits", "rf_forests", "ranker_forests"} & set(p.work)
    assert "not used. Every eligible row is marked uncertain" in config.preview().text


def test_9_a_preserved_design_is_replayed_and_never_fitted():
    c = WorkbenchConfig.preserved("R-1")
    d = c.preview(fold=2).data
    assert (d["mode"], d["fit_authorization"], d["work"], d["scope"], d["offered"]) == ("replay", "not required", {}, "fold", True)
    entry = M.current()["systems"]["pr48.R-1"]
    assert entry["policy"]["lock"] in d["specification"]["parents"].values() and d["specification"]["folds"] == [2]
    for wrong in (dict(context="outer_0"), dict(scope="full_population")):
        with pytest.raises(ConfigurationError, match="nothing of it can be fitted"):
            c.preview(**wrong)


def test_the_final_actions_are_those_of_the_decision_contract():
    """Positive, negative and abstain carry the codes of PR 48's contract. A Stage 2 bypass alone makes no row abstain."""
    from selective_cascade import contract as K
    codes = K.registration()["decision"]["actions"]
    assert set(codes) == {"1", "0", "-1"} and "never converted" in codes["-1"]
    for arm in S.ARMS:
        for config, abstains in ((reference(arm), False), (WorkbenchConfig.profile(arm, "balanced"), True), (reference(arm).bypass_stage2(), False),
                                 (reference(arm).override(policy=dict(family="recall_target", effective_recall=.6)), False),
                                 (reference(arm).bypass_stage2().override(policy=dict(family="joint", coverage=.8)), True)):
            r = config.preview()
            assert r.data["actions"] == {k: v.partition(":")[0] for k, v in codes.items() if abstains or k != "-1"}
            assert ("No row abstains" in r.text) is not abstains


def test_10_wrong_requests_are_refused():
    c = reference("glass")
    for wrong in (dict(fold=5), dict(fold=-1), dict(fold=True), dict(fold="0"), dict(context="outer_9"), dict(scope="everything"), dict(scope="fold"),
                  dict(scope="context"), dict(fold=0, context="outer_0"), dict(scope="full_population", fold=0)):
        with pytest.raises(ConfigurationError):
            c.preview(**wrong)
    with pytest.raises(ConfigurationError, match="nothing of it runs here"):
        WorkbenchConfig.profile("glass", "legacy").preview(fold=0)
    for other in (WorkbenchConfig.preserved("G-1"), WorkbenchConfig.profile("glass", "legacy")):
        with pytest.raises(ConfigurationError, match="no nodes in the PR 47 graph"):
            PL.resolve(other)


@pytest.mark.parametrize("arm", S.ARMS)
def test_a_stage_that_is_computed_again_costs_what_a_change_of_it_costs(arm):
    """``again`` does the work of another setting with the settings as they are. ``"everything"`` keeps nothing, and ``"scores"`` fits nothing."""
    c = reference(arm)
    for stage, change in CHANGE[arm].items():
        asked, changed = PL.resolve(c, again=stage), PL.resolve(c.change({stage: change}))
        assert (asked.nodes, asked.requests, asked.folds, asked.parents) == (changed.nodes, changed.requests, changed.folds, changed.parents), stage
        assert stage == "stage4" or asked.work == changed.work
        assert (asked.changed, asked.again) == ((), (stage,)) and asked.specification()["plan_sha256"] != PL.resolve(c).specification()["plan_sha256"]
    assert PL.resolve(c, again={"stage3", "stage1"}).again == ("stage1", "stage3")
    whole, scores = PL.resolve(c, again="everything"), PL.resolve(c, again="scores")
    assert set(whole.nodes.values()) == {FIT} and set(whole.folds.values()) == {FIT} and not whole.parents
    assert not scores.needs_fit and set(scores.requests.values()) == {SCORE} and set(scores.nodes.values()) == {KEEP} and set(scores.folds.values()) == {KEEP}


@functools.lru_cache(maxsize=None)
def _rows():
    return T.population()


@pytest.mark.parametrize("arm", S.ARMS)
def test_the_contracts_of_pr_47s_run_are_repeated_from_the_raw_rows(arm):
    """The run recorded a digest for the contract of each of its steps: rows, labels, history, feature contracts, settings, packages and code. Made
    again here, for the code and the machine it ran with, all of them are the same. So a refit with the reference settings starts from what the
    accepted run started from. It differs from it in the code that was added since, and in the machine if it is another one."""
    from feature_research import research_records as records
    run = records.read_run_record(PL.seal()["run"]["run_id"], "plan", root=M.BANK / M.PR47)
    then = dict({k: run["environment"][k] for k in ("python", "os")}, machine="AMD64", threads=dict(G.THREAD_CAPS), cbc_sha256=PL.solver(), packages={
        p: run["environment"]["packages"].get(p) for p in G.PACKAGES})
    b = T.Blueprint(PL.resolve(reference(arm), again="everything"), T.DEVELOPMENT, _rows())
    said, digests = b.settings.describe, {}
    for n in b.actions:
        if n not in run["contracts"]:                                # Stage 4 and what follows
            continue
        if n in b.graph.nodes:
            node = b.graph.nodes[n]
            made = G.node_contract(node, b.rows[node.context], dict(said, provider=said[node.kind]["provider"]), {p: digests[p] for p in node.parents},
                                   code=run["code_sha256"], env=then)
        else:
            request = b.graph.requests[n]
            made = G.request_contract(request, b.blocks[request.target], {p: digests[p] for p in request.parents}, code=run["code_sha256"], env=then)
        made, digests[n], ours = json.loads(json.dumps(made)), G.digest(made), b.contracts[n]["pr47"]
        assert {k for k in {**made, **ours} if made.get(k) != ours.get(k)} <= {"code_sha256", "environment", "parents", "producers"}, n
    assert digests == {n: c for n, c in run["contracts"].items() if n in digests} and len(digests) == 130


def test_what_cannot_be_computed_again_is_refused():
    c, context = reference("opaque"), dict(context="outer_0")
    for config, again, at, why in (
            (c, 3, {}, "again = 3: unknown. Known: scores, stage1"), (c, ["stage1", "stage9"], {}, "'stage9': unknown"), (c, "stage1 stage2", {}, "unknown"),
            (c.bypass_stage2(), "stage2", {}, "there is no router to fit"), (c, "stage4", context, "one context has no Stage 4"),
            (c, "stage1", dict(scope="full_population"), "no full-population bundle"), (c, ["everything", "stage1"], {}, "already covers the others")):
        with pytest.raises(ConfigurationError, match=why):
            PL.resolve(config, again=again, **at)


# =========================================================================== a fixed Stage 3 choice
def test_a_fixed_choice_refits_only_where_pr_47_chose_otherwise():
    chosen = {n.split(".")[0]: v["lock"]["lock"] for n, v in PL.seal()["nodes"].items() if n.endswith(".ebm_lock") and not n.startswith("full.")}
    assert set(chosen) == set(DEVELOPMENT)
    for option in ("zero", "campaign", "fixed_two"):
        p = PL.resolve(reference("glass").override(stage3=dict(interactions=option)))
        other = {c for c, was in chosen.items() if was != option}
        assert contexts(refits(p)) == other and kinds(refits(p)) == {"ebm_producer"} and {n.split(".")[0] for n in p.at(DECIDE)} == other
        assert p.work["ebm_fits"] == len(other)
        feeds = {k: contexts((*f["fit"]["glass"], f["outer"]["glass"])) for k, f in graph().stage4["folds"].items()}
        assert {k for k, a in p.folds.items() if a == FIT} == {k for k in feeds if feeds[k] & other}
    same = PL.resolve(reference("opaque").override(stage3=dict(weighting="balanced")))
    assert not same.needs_fit and not same.nodes and set(same.folds.values()) == {KEEP}


@pytest.mark.parametrize("arm, option", [("glass", "zero"), ("opaque", "unweighted")])
def test_a_fixed_choice_cuts_stage_3_loose_from_stages_1_and_2(arm, option):
    _, crossfit, choice = PL.CHOICE[arm]
    fixed = reference(arm).override(stage3={choice: option})
    before = refits(PL.resolve(fixed))
    for section in ("stage1", "stage2"):
        p = PL.resolve(fixed.change({section: CHANGE[arm][section]}))
        assert {n for n in refits(p) if n.split(".")[1] in KINDS[arm]["stage3"]} == {n for n in before if n.split(".")[1] in KINDS[arm]["stage3"]}
        assert f"outer_0.{crossfit}" not in p.nodes, "nothing reads the cross-fit any more"
        assert set(p.folds.values()) == {FIT}, "Stage 4 still reads the changed stage"
    assert PL.follows(fixed, "stage1") == ["stage1", "stage4"] and PL.follows(reference(arm), "stage1") == ["stage1", "stage3", "stage4"]
    also = fixed.change(dict(stage3=dict(CHANGE[arm]["stage3"])))
    more, fits = PL.resolve(also), "ebm_fits" if arm == "glass" else "xgb_fits"
    assert more.work[fits] == 15 * 13, "twelve fits for one option and the model, not every option"
    assert "it is too high" in also.preview().text and crossfit not in kinds(more.nodes)


# =========================================================================== the bypass, alone and with a fixed Stage 3 choice
BOTH = [("glass", o) for o in ("zero", "campaign", "fixed_two")] + [("opaque", o) for o in ("balanced", "unweighted")]


def _chosen(arm):
    """The Stage 3 choice PR 47 made in each development context."""
    lock = PL.CHOICE[arm][0]
    return {n.split(".")[0]: v["lock"]["lock"] for n, v in PL.seal()["nodes"].items() if n.endswith(f".{lock}") and not n.startswith("full.")}


@pytest.mark.parametrize("arm", S.ARMS)
def test_in_the_graph_only_the_stage_3_choice_reads_stages_1_and_2(arm):
    """The dependency behind every reuse below, from PR 47's own graph: neither the block nor the model of Stage 3 has such a parent."""
    (lock, crossfit, _), (one, _, producer) = PL.CHOICE[arm], G.REQUEST_PRODUCERS[arm]
    for c in G.contexts("excluded_block"):
        parents = {k: {p.split(".")[1] for p in graph().nodes[f"{c}.{k}"].parents} for k in ("stage3_block", lock, producer)}
        assert parents == {"stage3_block": {"pool"}, lock: {"stage3_block", one, crossfit}, producer: {"stage3_block", lock}}
    without = PL._reads(reference(arm).bypass_stage2(), graph())
    assert without == PL._reads(reference(arm), graph()), "the bypass alone takes no edge out: PR 47's rule reads the uncertain rows"


@pytest.mark.parametrize("arm", S.ARMS)
def test_the_stage_2_bypass_chooses_stage_3_again_everywhere(arm):
    """The original experiment. Nothing of Stage 3 is reused, whatever PR 47 had chosen."""
    lock, _, choice = PL.CHOICE[arm]
    producer = G.REQUEST_PRODUCERS[arm][2]
    c = reference(arm).bypass_stage2()
    p, r = PL.resolve(c), c.preview()
    assert refits(p) == {f"{k}.{kind}" for k in DEVELOPMENT for kind in (lock, producer)} and not set(p.parents) & refits(p)
    assert r.data["experiment"] == dict(name="stage2_bypass", stage3_choice="registered procedure of PR 47")
    assert r.data["stages"]["Stage 3"].startswith("refit in all 15 contexts: ") and r.data["stages"]["Stage 3"].endswith(" choice and model")
    text = " ".join(r.text.split())
    assert "Stage 2 bypass. PR 47's registered procedure chooses Stage 3 again, with every row uncertain" in text and "combined" not in text
    assert c.compare(reference(arm)).data["refitted"] == ["stage3", "stage4"]
    assert "refit of Stages 3 and 4" in c.describe().text and c.values("stage3")[choice] == "selected"


@pytest.mark.parametrize("arm, option", BOTH)
def test_a_bypass_with_a_fixed_stage_3_choice_is_another_experiment(arm, option):
    """It reuses the Stage 3 models PR 47 fitted with that choice, because no router ever reached them, and it says so everywhere."""
    (lock, _, choice), (one, router, producer) = PL.CHOICE[arm], G.REQUEST_PRODUCERS[arm]
    alone, fixed = reference(arm).bypass_stage2(), reference(arm).override(stage3={choice: option})
    both = alone.override(stage3={choice: option}, name="both")
    p, had = PL.resolve(both), {c for c, was in _chosen(arm).items() if was == option}
    assert refits(p) == {f"{c}.{producer}" for c in set(DEVELOPMENT) - had} == refits(PL.resolve(fixed)), "what the fixed choice costs with a router"
    assert contexts(p.at(KEEP, (producer,))) == had and contexts(p.at(KEEP, (one,))) == set(DEVELOPMENT)
    assert contexts(p.at(DECIDE, (lock,))) == set(DEVELOPMENT) - had and not p.at(FIT, (lock, one))
    assert contexts(p.at(UNUSED, (router,))) == set(DEVELOPMENT) and set(p.requests.values()) == {SCORE} and set(p.folds.values()) == {FIT}
    assert all(p.parents[f"{c}.{producer}"] == PL.seal()["nodes"][f"{c}.{producer}"]["receipt_sha256"] for c in had)
    # never called the other one, in no view and no specification
    r, said = both.preview(), dict(name="stage2_bypass_with_fixed_stage3", stage3_choice=f"fixed by the configuration: {option}")
    text = " ".join(r.text.split())
    assert r.data["experiment"] == both.describe().data["experiment"] == said and alone.preview().data["experiment"]["name"] == "stage2_bypass"
    for shown in (text, " ".join(both.describe().text.split())):
        assert f"Stage 2 bypass combined with a fixed Stage 3 choice, {option}. Not the Stage 2 bypass on its own" in shown
    assert "its models do not depend on them, so not on the router either" in text
    assert (f"A model PR 47 fitted with {option} and the same settings is the same model, so it is reused" in text) is bool(had)
    spec, other = p.specification(), PL.resolve(alone).specification()
    assert (spec["experiment"], spec["stage3_choice"]) == tuple(said.values()) and other["experiment"] == "stage2_bypass"
    assert spec["configuration"] == both.identity != alone.identity != fixed.identity and spec["plan_sha256"] != other["plan_sha256"]
    # what the comparison and the description say agrees with the plan
    assert both.compare(fixed).data["refitted"] == ["stage4"] and "Two different experiments" in both.compare(alone).text
    needs = {x[0]: x for x in (line.split() for line in both.describe().text.splitlines()) if x}["stage2"]
    assert " ".join(needs).endswith("bypassed refit of Stage 4"), "leaving out the router reaches Stage 4 only"


@pytest.mark.parametrize("arm, option", [("glass", "zero"), ("opaque", "balanced")])
def test_only_a_compatible_stage_3_model_is_reused_without_a_router(arm, option):
    """Compatible means: the same block, the same Stage 3 settings and the same choice."""
    (lock, _, choice), (one, _, producer) = PL.CHOICE[arm], G.REQUEST_PRODUCERS[arm]
    both = reference(arm).bypass_stage2().override(stage3={choice: option})
    other = both.change(dict(stage3=CHANGE[arm]["stage3"]))
    p = PL.resolve(other)
    assert refits(p) == {f"{c}.{k}" for c in DEVELOPMENT for k in (lock, producer)}
    assert "so it is reused" not in " ".join(other.preview().text.split())
    first = PL.resolve(both.change(dict(stage1=CHANGE[arm]["stage1"])))
    assert kinds(first.at(FIT, (one,))) == {one} and set(first.at(FIT, (lock, producer))) == set(PL.resolve(both).at(FIT, (lock, producer)))
    for k in range(5):
        fold = PL.resolve(both, fold=k)
        assert set(fold.contexts) == {c for c in DEVELOPMENT if c == f"outer_{k}" or (c.startswith("pair_") and str(k) in c.split("_")[1:])}
        assert refits(fold) == {n for n in refits(PL.resolve(both)) if n.split(".")[0] in fold.contexts} and fold.folds == {k: FIT}


def test_a_fixed_choice_with_a_router_is_told_apart_from_the_registered_procedure():
    for arm, option in BOTH:
        c = reference(arm).override(stage3={PL.CHOICE[arm][2]: option})
        for r in (c.preview(), c.describe()):
            assert r.data["experiment"] == dict(name="fixed_stage3", stage3_choice=f"fixed by the configuration: {option}")
            text = " ".join(r.text.split())
            assert f"fixed Stage 3 choice, {option} in every context. PR 47's registered procedure chooses for each context" in text
    for arm in S.ARMS:
        assert reference(arm).preview().data["experiment"] == dict(name="four_stage", stage3_choice="registered procedure of PR 47")
        assert "Experiment" not in reference(arm).preview().text


# =========================================================================== which contract accepts a router fit
FLOOR = dict(glass="min_union_precision_pass2", opaque="min_precision_subscribe")


@pytest.mark.parametrize("arm", S.ARMS)
def test_the_registered_and_the_effective_contract_are_never_confused(arm):
    from shared.stage2.contract import FROZEN_PROFILE_FINGERPRINT, load_frozen_contract
    frozen, floor = load_frozen_contract(), f"stage2.{FLOOR[arm]}"
    known = dict(min_pass1_npv=.95, max_pass1_leakage_rate=.15, max_pass1_leakage_count=None, min_pass1_support=125, min_pass2_precision=.3,
                 min_pass2_support=75)
    c = reference(arm).change(dict(stage2={FLOOR[arm]: .25}))
    views = c.describe(), c.describe(stage=2), c.preview(), c.preview(fold=0), c.preview(context="outer_0")
    for r in views:
        k = r.data["stage2_contract"]
        change = dict(requirement="min_pass2_precision", setting=floor, registered=.3, effective=.25)
        assert k["decides"] == "development" and k["changed"] == [change]
        assert k["registered"] == dict(contract_id="pr37-stage2-primary", contract_version="1.0.0", status="frozen", requirements=known,
                                       fingerprint=FROZEN_PROFILE_FINGERPRINT, content_sha256=frozen.content_sha256())
        assert k["effective"]["requirements"] == dict(known, min_pass2_precision=.25) and k["effective"]["status"] == "working"
        text = " ".join(r.text.split())
        assert "accepted by a development contract with min_pass2_precision 0.25 instead of 0.3" in text
        assert "The registered contract, pr37-stage2-primary 1.0.0, does not decide here" in text
        assert "accepted by the registered" not in text and "has to meet the registered contract" not in text
    handed = P.settings(c).stage2.contract
    assert (handed.contract_id, handed.fingerprint(), handed.content_sha256()) == tuple(
        views[0].data["stage2_contract"]["effective"][k] for k in ("contract_id", "fingerprint", "content_sha256")), "what is shown is what is used"
    assert "has to meet the development contract and PR 38's other rules" in " ".join(views[2].text.split())
    assert "Meeting it is not meeting the registered Stage 2 contract" in " ".join(c.status().text.split())
    assert "Their" not in c.compare(reference(arm)).text.partition("Together")[0] and c.compare(reference(arm)).text.count("Router fits of") == 2
    for table in (c.preview(detail=True).text, c.describe(stage=2).text):
        assert table.count(FROZEN_PROFILE_FINGERPRINT) == 1 and table.count(handed.fingerprint()) == 1
        assert ["Decides", "here", "no", "yes"] in [line.split() for line in table.splitlines()]
    table = reference(arm).describe(stage=2, detail=True).text
    assert table.count(FROZEN_PROFILE_FINGERPRINT) == 1 and ["Decides", "here", "yes"] in [line.split() for line in table.splitlines()]
    assert load_frozen_contract().fingerprint() == FROZEN_PROFILE_FINGERPRINT == S.registrations()["stage2_contract"]


@pytest.mark.parametrize("arm", S.ARMS)
def test_without_a_changed_floor_the_registered_contract_decides(arm):
    """Another router setting, a fixed Stage 3 choice or a policy leaves the acceptance rules alone."""
    other = reference(arm).change(dict(stage2=CHANGE[arm]["stage2"]))
    for c in (reference(arm), other, WorkbenchConfig.profile(arm, "balanced")):
        k = c.preview().data["stage2_contract"]
        assert k["decides"] == "registered" and k["effective"] == k["registered"] and k["changed"] == []
        assert "development contract" not in c.preview().text + c.describe().text + c.status().text
    text = " ".join(other.preview().text.split())
    assert "Router fits accepted by the registered Stage 2 contract, pr37-stage2-primary 1.0.0" in text
    assert "has to meet the registered contract and PR 38's other rules" in text
    assert "Router fits" not in reference(arm).preview().text, "no router is fitted, so there is nothing to accept"
    b = reference(arm).bypass_stage2()
    for r in (b.preview(), b.describe(), b.describe(stage=2)):
        assert r.data["stage2_contract"]["effective"] is None and r.data["stage2_contract"]["decides"] is None
        assert r.data["stage2_contract"]["registered"]["fingerprint"] == S.registrations()["stage2_contract"]


@pytest.mark.parametrize("arm", S.ARMS)
def test_every_floor_of_the_contract_is_told_apart(arm):
    """Each changed floor alone, in the words of the contract and of the setting."""
    for name, requirement in P.FLOORS[arm].items():
        value = OTHER[arm]["stage2"][name]
        k = P.acceptance(reference(arm).override(stage2={name: value}))
        assert [(x["requirement"], x["setting"], x["effective"]) for x in k["changed"]] == [(requirement, f"stage2.{name}", value)]
        assert k["registered"]["requirements"][requirement] != value and k["effective"]["fingerprint"] != k["registered"]["fingerprint"]


def test_a_specification_keeps_both_contracts():
    """So the record of an attempt can state both without working them out again."""
    c = reference("glass").override(stage2=dict(min_union_precision_pass2=.25))
    kept = PL.resolve(c).specification()["stage2_contract"]
    assert set(kept) == {"registered", "effective"} and all({"contract_id", "contract_version", "status", "fingerprint", "content_sha256",
                                                             "requirements"} == set(k) for k in kept.values())
    assert kept["registered"]["requirements"]["min_pass2_precision"] == .3 and kept["effective"]["requirements"]["min_pass2_precision"] == .25
    assert PL.resolve(reference("glass").bypass_stage2()).specification()["stage2_contract"]["effective"] is None
    json.dumps(kept)


# =========================================================================== scopes
@pytest.mark.parametrize("arm", S.ARMS)
def test_a_fold_needs_its_outer_context_and_four_pairs(arm):
    config = reference(arm).change(dict(stage3=CHANGE[arm]["stage3"]))
    for k in range(5):
        p = PL.resolve(config, fold=k)
        assert set(p.contexts) == {f"outer_{k}"} | {f"pair_{min(j, k)}_{max(j, k)}" for j in range(5) if j != k}
        assert contexts(refits(p)) == set(p.contexts) and set(p.folds) == {k} and len(p.requests) == 5
        purposes = {graph().requests[r].purpose for r in p.requests}
        assert purposes == {"stage4_fit", "outer"} and {graph().requests[r].target for r in p.requests} == set(range(5))
    assert "A pooled result needs all five" in config.preview(fold=0).text


@pytest.mark.parametrize("arm", S.ARMS)
def test_one_context_is_never_called_a_system_result(arm):
    config = reference(arm).change(dict(stage3=CHANGE[arm]["stage3"], stage4=CHANGE[arm]["stage4"]))
    p = PL.resolve(config, context="outer_0")
    assert contexts({**p.nodes, **p.requests}) == {"outer_0"} and p.folds == {} and "stage4" not in p.seconds
    text = " ".join(config.preview(context="outer_0").text.split())
    for words in ("one diagnostic context", "Stage 4 not part of one context", "not a complete system", "labelled diagnostic",
                  "read by no Stage 1 to 3 model"):
        assert words in text


def test_the_full_population_is_shown_and_not_offered():
    config = reference("opaque").override(stage3=dict(max_depth=4))
    d = config.preview("full_population").data
    assert d["offered"] is False and d["specification"] is None and "cannot be run" in " ".join(d["notes"])
    assert "full.xgb_lock" in d["nodes"] and "one fit on the five outer streams" in d["stages"]["Stage 4"]
    assert PL.resolve(reference("opaque"), "full_population").needs_fit is False
    assert "No selective policy has a full-population cut" in WorkbenchConfig.profile("opaque", "balanced").preview("full_population").text


# =========================================================================== time
def test_the_recorded_times_are_the_accepted_planning_estimates():
    """The table of pr49_planning.md, section 14, from the same records."""
    def hours(arm, section):
        seconds = PL.resolve(reference(arm).change({section: CHANGE[arm][section]})).seconds
        return sum(seconds.get(s, 0) for s in ("stage1", "stage2", "stage3")) / 3600
    assert [round(hours("glass", s), 1) for s in ("stage1", "stage2")] == [2.9, 54.7]
    assert [round(hours("opaque", s), 1) for s in ("stage1", "stage2")] == [3.0, 3.6]
    assert [round(hours(a, "stage3") * 60) for a in S.ARMS] == [65, 22]


@pytest.mark.parametrize("arm", S.ARMS)
def test_the_ledger_is_pr_47s_own_count(arm):
    p = PL.resolve(reference(arm).change(dict(stage1=CHANGE[arm]["stage1"], stage2=CHANGE[arm]["stage2"])))
    want = {}
    for n in refits(p):
        for k, v in G.expand(n.split(".")[1])["fixed"].items():
            want[k] = want.get(k, 0) + v
    want["scoring_states"] = 25 * 3
    assert {k: v for k, v in p.work.items() if k in want} == {k: v for k, v in want.items() if v}
    sealed = PL.seal()["nodes"]
    assert p.seconds["stage1"] == pytest.approx(sum(sealed[n]["seconds"] for n in p.at(FIT, KINDS[arm]["stage1"])), abs=.01)


def test_no_time_is_promised_where_a_fit_would_be_another_one():
    for arm, section, name in (("glass", "stage2", "max_pass2_rules"), ("opaque", "stage3", "max_depth"), ("glass", "stage1", "C")):
        p = PL.resolve(reference(arm).change({section: {name: OTHER[arm][section][name]}}))
        assert p.unknown_time == [f"{section}.{name}"]
        assert "unknown" in reference(arm).change({section: {name: OTHER[arm][section][name]}}).preview().text
    calm = reference("opaque").override(stage3=dict(reg_lambda=1.))
    assert PL.resolve(calm).unknown_time == [] and "about the recorded time" in calm.preview().text
    only = reference("opaque").override(stage4=dict(proposals=OTHER["opaque"]["stage4"]["proposals"]), stage3=dict(reg_lambda=1.))
    assert PL.resolve(only, context="outer_0").unknown_time == [], "Stage 4 is not part of one context"
    assert "Not included" in calm.preview().text and "Up to two steps ran at once" in calm.preview().text


def test_the_recovered_nodes_are_named_when_their_router_changes():
    p = PL.resolve(reference("glass").override(stage2=dict(max_pass2_rules=12)))
    assert set(p.recovered) == {"outer_1.glass_router", "pair_1_2.glass_crossfit", "pair_1_3.glass_crossfit", "pair_1_4.glass_crossfit"}
    text = " ".join(reference("glass").override(stage2=dict(max_pass2_rules=12, min_union_precision_pass2=.25)).preview().text.split())
    assert "under a registered supplement (pr47-step3b-recovery 1.0.3)" in text and "this workbench does not use it" in text
    assert "The development contract is the registered one with your stage2.min_union_precision_pass2" in text
    assert not PL.resolve(reference("glass").override(stage2=dict(max_pass2_rules=12)), fold=0).recovered


# =========================================================================== the plan as a specification
def test_a_specification_is_stable_and_names_what_the_plan_reads():
    config = reference("opaque").override(stage3=dict(max_depth=4), name="a")
    again = reference("opaque").override(stage3=dict(max_depth=4), name="b", note="another note")
    one, two = (PL.resolve(c, fold=1).specification() for c in (config, again))
    assert one == two, "a name is no part of a specification"
    assert one["configuration"] == config.identity and one["mode"] == "training" and one["completed_by_an_attempt"] == ["code", "environment"]
    assert one["plan_sha256"] != PL.resolve(config, fold=2).specification()["plan_sha256"] != PL.resolve(config).specification()["plan_sha256"]
    assert set(one["work"].values()) == {FIT, SCORE} and "outer_1.mlp" in one["parents"] and one["population"]["rows"] == 32950
    equal = PL.resolve(reference("opaque").override(stage3=dict(max_depth=5)))
    assert equal.specification() == PL.resolve(reference("opaque")).specification(), "equal settings, equal work"
    json.dumps(one)


# =========================================================================== are the files here?
@pytest.fixture
def store(tmp_path, monkeypatch):
    """Two nodes in the format of PR 47's node store, and a plan that reuses them and one that is not there."""
    from corrected_cascade.store import NodeStore
    root = tmp_path / "research_logs" / "pr47"
    root.mkdir(parents=True)
    run = "c3_20990101_000001"
    nodes = NodeStore(root, run)
    nodes.start(seeds={}, plan={})
    contracts = {n: G.digest(dict(node=n)) for n in ("outer_0.pool", "outer_0.mlp", "outer_0.rf_router")}
    for n in list(contracts)[:2]:
        nodes.begin(n, dict(node=n), contracts[n], worker="test")
        nodes.complete(n, 1, contracts[n], objects={}, arrays=dict(rows=np.arange(3)), record={})
    receipts = {n: nodes.verify(n, contracts[n])["content_sha256"] for n in list(contracts)[:2]}
    monkeypatch.setattr(PL, "seal", lambda: dict(run=dict(run_id=run)))
    monkeypatch.setattr(PL, "_contracts", lambda r: (contracts, ()))
    p = PL.Plan(reference("opaque"), "context", ("outer_0",), {}, KEEP, nodes=dict.fromkeys(contracts, KEEP),
                parents={**receipts, "outer_0.rf_router": "0" * 64})
    return SimpleNamespace(plan=p, nodes=nodes, stores=SimpleNamespace(root=tmp_path, path=lambda rel: tmp_path / rel))


def test_planned_reuse_and_available_files_are_two_statements(store):
    got = PL.availability(store.plan, store.stores)
    assert got["verified"] == ["outer_0.pool", "outer_0.mlp"] and got["missing"] == ["outer_0.rf_router"] and got["status"] == "missing"
    whole = dataclasses.replace(store.plan, nodes={k: v for k, v in store.plan.nodes.items() if k != "outer_0.rf_router"})
    assert PL.availability(whole, store.stores)["status"] == "verified"


def test_an_altered_or_foreign_file_is_refused_and_not_called_missing(store):
    out = store.nodes.node_dir("outer_0.mlp") / "outputs" / "streams.npz"
    data = out.read_bytes()
    out.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    got = PL.availability(store.plan, store.stores)
    assert got["status"] == "refused" and "corrupted" in got["refused"]["outer_0.mlp"] and got["verified"] == ["outer_0.pool"]
    out.write_bytes(data)
    other = dataclasses.replace(store.plan, parents=dict(store.plan.parents, **{"outer_0.pool": "1" * 64}))
    assert "not the sealed one" in PL.availability(other, store.stores)["refused"]["outer_0.pool"]


def test_a_preview_without_the_store_still_works_and_says_so(tmp_path):
    from cascade_workbench import reference as R
    config = reference("opaque").override(stage3=dict(max_depth=4))
    empty = R.Stores(tmp_path)
    r = config.preview(fold=0, check=True, stores=empty)
    assert r.data["availability"]["status"] == "missing" and len(r.data["availability"]["missing"]) == 25 and not r.data["availability"]["verified"]
    assert "missing" in r.text and "CASCADE_WORKBENCH_STORE" in r.text and "labelled diagnostics" in r.text
    assert r.data["stages"] == config.preview(fold=0).data["stages"], "the plan does not depend on the files"
    policy = WorkbenchConfig.profile("glass", "balanced").preview(check=True, stores=empty).data["availability"]
    assert policy["missing"] == ["stored calls"]


@pytest.mark.parametrize("state", ["passed", "stale", "failed", "missing or incomplete", None])
def test_a_plan_is_shown_whatever_the_gate_says(tmp_path, state):
    from cascade_workbench import gate, reference as R

    def answer(*a, **k):
        if state is None:
            raise RuntimeError("the gate cannot be read")
        return dict(state=state, reasons=["why"], permits=[gate.EVIDENCE] if state == "passed" else [])
    config = reference("glass").override(stage4=dict(alpha=.2))
    with mock.patch.object(gate, "state", answer):
        got = config.preview(check=True, stores=R.Stores(tmp_path))
    assert got.data["gate"]["state"] == (state or "unreadable") and got.data["gate"]["accepted_evidence"] is (state == "passed")
    with mock.patch.object(gate, "state", side_effect=AssertionError("a plain preview does not read the gate")):
        assert config.preview().data["gate"] is None
