"""Every exit requirement of PR 48, each decided from evidence and none assumed.

The six registered ones are ``phase2_exit`` of contract 1.1.0, quoted word for word; the others are what the roadmap's two
Commit 6 items and the owner's instructions add. A requirement is ``met`` only when each fact listed for it holds, ``met with ...`` when a
stated limitation or a recorded exception belongs to it, and ``not met`` otherwise; a missing piece of evidence is ``not met``,
never a guess. Because the Commit 5 audit was clean, an exception now is a new loss: exit 5 records it, and a row of its own keeps
PR 48 open until the owner has dealt with it. PR 48 may close when none is ``not met``. Phase 2 is another gate and belongs to PR 50."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Tuple

from ..model_evidence import dependencies as D
from . import handoff, replay, require

LEVELS = ("statistical_qualification", "experimental_preservation", "phase3_designation", "full_training",
          "deployment_eligibility")


# =========================================================================== the matrix
def _facts(*pairs: Tuple[str, bool]) -> List[Dict[str, Any]]:
    return [dict(fact=text, holds=bool(ok)) for text, ok in pairs]


def _both(part: Mapping[str, Mapping[str, Any]]) -> bool:
    """Both arms are there and both passed: an empty or one-armed result supports nothing."""
    return set(part) == {"glass", "opaque"} and all(v["passed"] is True for v in part.values())


def _mechanisms(ev: Mapping[str, Any]) -> bool:
    permitted = ev["spec"]["correction_mechanisms"]["permitted_families"]
    return all(ev["hypotheses"][p]["mechanism"] in permitted[D.POLICIES[p].arm] for p in ("G-1", "G-2", "A0-L"))


def registered(ev: Mapping[str, Any]) -> List[Callable[[], List[Dict[str, Any]]]]:
    """How each requirement of ``phase2_exit`` is decided, in its registered order. ``ev``: ``record.exit_evidence``."""
    c5, policies = ev["commit5"], ev["commit5"]["policies"]
    comps, closed = c5["comparators"], c5["ledger"]["closed"]
    audit, backup = ev["run"]["audit"], ev["run"]["backup"]
    return [
        lambda: _facts(
            ("G-1 is resolved: evaluated descriptively and infeasible (S2)", policies["G-1"]["outcome"] == "infeasible_S2"),
            ("A0-L is resolved: evaluated descriptively and infeasible (S2)", policies["A0-L"]["outcome"] == "infeasible_S2"),
            ("G-2, the one second iteration, is resolved: a no-op (S3)", policies["G-2"]["outcome"] == "no_op_S3"),
            ("OPAQUE's second iteration was considered and not opened",
             closed["opaque"]["second_iteration"].startswith("not opened")),
            ("each arm's stopping decision matches the iterations that ran",
             closed["glass"]["iterations_used"] == 2 and closed["opaque"]["iterations_used"] == 1)),
        lambda: _facts(
            ("the comparator locks and their release are sealed in the verified registry", ev["registry"]["comparators_sealed"]),
            ("each arm has a registered status for C_ref and C_std", all(comps[a][c]["status"] in (
                "exact", "near_feasible", "materially_infeasible", "unavailable") for a in comps for c in ("C_ref", "C_std"))),
            ("every locked candidate was compared with both, or its comparator is recorded as unavailable", all(
                v["contrasts"]["comparators"][c]["status"] == comps[v["arm"]][c]["status"]
                for v in policies.values() if v["locked"] for c in ("C_ref", "C_std"))),
            ("every candidate has a verdict", all(v["qualification"]["statement"] for v in policies.values()))),
        lambda: _facts(
            ("no model-removal ablation ran in PR 48", c5["ledger"]["unspent"]["ablations"]["charged"] == 0),
            ("the contract assigns them to Phase 3", "Phase 3" in ev["spec"]["phase2_exit"][2]),
            ("every stored array names the upstream models it carries", ev["run"]["dependencies"].get("passed") is True),
            ("the PR 47 producers they need are intact, node by node", ev["run"]["node_store"].get("passed") is True)),
        lambda: _facts(*((f"{p}: all five levels are recorded and no level is inferred from another",
                          all(v["dispositions"].get(n) for n in LEVELS) and
                          v["dispositions"]["statistical_qualification"].startswith("not qualified") and
                          v["dispositions"]["full_training"].startswith("not eligible")) for p, v in policies.items())),
        lambda: _facts(
            ("the preservation audit completed and covers every record", audit.get("status") in ("clean", "exceptions")
             and audit.get("records", 0) >= ev["records_expected"]),
            ("its exceptions are recorded, or there are none", audit.get("status") == "clean" or bool(audit.get("exceptions"))),
            ("every Git-ignored store file has a verified second copy", backup.get("complete") is True),
            ("nothing the Commit 5 manifest held was lost or altered", backup.get("reconciled") is True)),
        lambda: _facts(
            ("G-1, G-2 and A0-L used permitted mechanism families", _mechanisms(ev)),
            ("R-1 had its own amendment, 1.2.0, registered before it ran", ev["refinement"]["authorized"] == "R-1"
             and ev["refinement"]["records"] == ["amendment", "refinement_implementation", "refinement_outcome"]),
            ("GLASS-B, OPAQUE-C and feature-conditioned abstention stayed unopened",
             all(v["status"] == "unopened" for v in c5["unopened"].values())))]


def added(ev: Mapping[str, Any]) -> List[Tuple[str, str, List[Dict[str, Any]]]]:
    """The roadmap's two Commit 6 items and the remaining instructions: (id, requirement, facts)."""
    final, rp, run = ev["final"], ev["replay"], ev["run"]
    g, nb, am = run["regression"], run["notebook"], final["comparison_amendment"]
    limits = final["handoff"]["limitations"]
    return [
        ("full training", "the registered full-training procedure is applied once per qualifying architecture", _facts(
            ("the qualifying set is empty in both arms", final["eligibility"]["qualifying"] == dict(glass=[], opaque=[])),
            ("no full-training fit ran and the reserves are unspent", final["eligibility"]["fits"] == 0 and set(
                final["eligibility"]["reserves"]) == {"glass", "opaque"} and all(
                v["charged_seconds"] == 0 for v in final["eligibility"]["reserves"].values())),
            ("both PR 47 bundles reload and reproduce their fixture rows", rp["artifacts"]["passed"]))),
        ("raw-input replay of the corrected cascade", "the development scoring path is replayed from the raw rows through the "
         "corrected producers and PR 47 Stage 4", _facts(
             ("rows, folds, labels and as-of eligibility come from the CSV", rp["population"]["passed"] and rp["csv"]["passed"]),
             ("the corrected producers and PR 47 Stage 4 reproduce every outer row", _both(rp["upstream"])),
             ("every fitting-side request is replayed", rp["fitting_side"]["passed"]),
             ("the full-coverage calls, every selective policy of PR 47, the kept references and C_ref are reproduced from those "
              "scores", _both(rp["references"])),
             ("no estimator was fitted", rp["fits"] == {}))),
        ("raw-input replay of the PR 48 decisions", "the replayed scores reach the recorded actions of every scored policy", _facts(
            ("all seven policies' locks are derived again", set(rp["policies"]) == set(D.POLICIES) and all(
                v["passed"] for v in rp["policies"].values())),
            ("six policies' actions, reasons and traces are reproduced row by row", {
                p for p, v in rp["policies"].items() if "actions" in v} == set(D.POLICIES) - {"G-2"}),
            ("G-2 has no outer actions to replay, and the record says so", "G-2" in rp["unavailable"]),
            ("each path states where it starts, and none claims more", rp["scope"] == replay.scope(rp)))),
        ("archived-score replay of the standalone comparators", "R2 and C_std are reproduced from the archived raw scores of their "
         "cells", _facts(
             ("the archived scores give the recorded calls, curves and C_std actions", _both(rp["standalone"])),
             ("the limitation is recorded: the step from raw rows to those scores is not verified", "standalone" in rp["unavailable"]
              and all(v["raw_input_replayed"] is False for v in rp["standalone"].values())))),
        ("system metrics", "complete prediction and abstention metrics are reported for every executed architecture", _facts(
            ("every scored policy has the full panel", set(final["panel"]["policies"]) == set(D.POLICIES) - {"G-2"}),
            ("G-2 is reported as unscored, not as zero", "G-2" in final["panel"]["not_scored"]),
            ("the outstanding Commit 5 items are computed and marked post-registration", all(
                final["panel"]["policies"][p]["completed_here"] for p in ("GLASS-A0", "OPAQUE-B0", "OPAQUE-A0"))))),
        ("selection tables", "a per-arm selection table with reference, tried and skipped architectures and fallback", _facts(
            *((f"{a}: the corrected reference is kept and every executed policy is listed",
               final["selection"][a]["kept"] == ev["commit5"]["selection"][a]["kept"] and
               {p for p in D.POLICIES if D.POLICIES[p].arm == a} <= set(final["selection"][a]["rows"]))
              for a in ("glass", "opaque")))),
        ("comparison amendment", "comparison amendment 1.2.0 is registered before any downstream test-side use", _facts(
            ("its digest, bindings and identities hold", am["version"] == "1.2.0" and bool(am["identities"]["checked"])),
            ("it is distinct from the decision-contract amendment 1.2.0", am["distinct_from"] == "pr48-decision-contract 1.2.0"),
            ("contrasts.pr49 keeps its name and belongs to PR 51", am["contrasts_pr49_kept"] and am["owner"] == "PR 51"))),
        ("no test-side comparison is recorded", "PR 48 ran no downstream test-side comparison, as far as the repository can show", _facts(
            ("the amendment is registered as not executed", am["executed_in_pr48"] is False),
            ("no pull request after PR 48 has a record in this repository", ev["later_records"] == []),
            ("every row the replay scored is a member of the registered training population, by row id", rp["population"].get(
                "membership", {}).get("passed") is True))),
        ("notebook", "fit-free notebook evidence executes in a clean kernel", _facts(
            ("it ran from start to end without an error", nb.get("passed") is True),
            ("two executions gave the same outputs", nb.get("deterministic") is True),
            ("it fitted nothing", nb.get("fits") == 0))),
        ("regression", "comprehensive Windows regression with distinct counts", _regression(g)),
        # exit 5 is met when an exception is recorded, also when it is a new loss; this row is not
        ("bindings since Commit 5", "nothing that the accepted Commit 5 audit found intact is missing or altered now", _facts(
            ("this audit is clean, as the Commit 5 audit of 2026-12-25 was", run["audit"].get("status") == "clean"))),
        ("disclosure", "the statistical loss, floors, reviewer scenarios and inherited GLASS router configuration are disclosed",
         _facts(("loss FP 1 and FN 2, both floors and the nine scenarios are in the record", final["disclosed"]["loss"] ==
                 dict(false_positive=1, false_negative=2) and set(final["disclosed"]["floors"]) == {"glass", "opaque"}
                 and len(final["disclosed"]["reviewer_scenarios"]) == 9),
                ("the inherited PR 38 router configuration is stated", "PR 38" in final["disclosed"]["glass_configuration"]))),
        ("limitations", "every unresolved limitation has a reading and an owner", _facts(
            ("each one has both", bool(limits) and all(x["reading"] and x["owner"] for x in limits)),
            ("the temporal handoff and past_density stay with PR 53", any(
                "past_density" in x["what"] and x["owner"] == "PR 53" for x in limits))))]


def _regression(g: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """``regression.judge`` of the run, with the definitions it used, so that a recorded matrix does not change when a later pull
    request changes the suites. An empty or partial result fails each fact it cannot support."""
    suites, d = g.get("suites") or {}, g.get("diagnostics") or {}
    required = g.get("required") or []
    known, counts = g.get("known_failures") or {}, g.get("counts") or {}
    ran = counts.get("distinct", 0) > 0
    return _facts(
        ("every required suite ran to its end, with an outcome for each test it collects: " + ", ".join(required),
         bool(required) and set(suites) == set(required) and all(v["tests"] > 0 and v["problems"] == [] for v in suites.values())),
        ("the checks that need the local stores ran and passed", bool(g.get("store_tests")) and all(
            v == "passed" for v in g["store_tests"].values())),
        ("nothing failed but a registered historical failure, which the unmodified Commit 5 tree has too", ran and g.get(
            "other_failures") == [] and all(v["fails_at_commit5"] for v in known.values())),
        ("no skip stands for a missing research check", ran and counts.get("missing_checks") == []),
        ("the diagnostics ran, and no historical failure got worse", d.get("complete") is True and d.get("worse") == []))


#: what a requirement that holds is qualified by
def _qualifiers(ev: Mapping[str, Any]) -> Dict[str, str]:
    out = {"archived-score replay of the standalone comparators": "a documented limitation"}
    if ev["run"]["audit"].get("status") == "exceptions":
        out["phase2_exit 5"] = "exceptions"
    if (ev["run"]["regression"] or {}).get("known_failures"):
        out["regression"] = "a documented historical exception"
    return out


#: how far a row's facts reach
NOTES = {
    "archived-score replay of the standalone comparators": "raw-input fidelity is not shown for the standalone scores. "
    + replay.UNAVAILABLE["standalone"]["reason"],
    "no test-side comparison is recorded": "a scan of the repository's records; it says nothing about work outside the repository",
    "full training": "artifact reload is not development scoring and not deployment validation"}


def matrix(ev: Mapping[str, Any]) -> Dict[str, Any]:
    """The exit matrix. ``pr48_closes`` is a reading of the evidence, not an authorization: the owner decides."""
    texts, deciders = ev["spec"]["phase2_exit"], registered(ev)
    require(len(texts) == len(deciders) == 6, "phase2_exit no longer holds six requirements")
    rows = [dict(id=f"phase2_exit {i}", requirement=text, source="decision contract 1.1.0", facts=f())
            for i, (text, f) in enumerate(zip(texts, deciders), start=1)]
    rows += [dict(id=name, requirement=text, source="roadmap Commit 6 and owner's instructions", facts=facts)
             for name, text, facts in added(ev)]
    qualifiers = _qualifiers(ev)
    for r in rows:
        by = qualifiers.get(r["id"])
        if r["id"] in NOTES:
            r["note"] = NOTES[r["id"]]
        r["status"] = "not met" if not all(f["holds"] for f in r["facts"]) else f"met with {by}" if by else "met"
    failing = [r["id"] for r in rows if r["status"] == "not met"]
    return dict(rows=rows, not_met=failing, pr48_closes=not failing, exceptions=list(ev["run"]["audit"].get("exceptions") or []),
                replay_scope=ev["replay"]["scope"], phase2_complete=False, phase2_note=handoff.body()["phase2"])


def markdown(m: Mapping[str, Any]) -> str:
    lines = ["| Requirement | Status | Facts checked |", "|---|---|---|"]
    for r in m["rows"]:
        facts = "<br>".join(("" if f["holds"] else "**does not hold:** ") + f["fact"] for f in r["facts"])
        note = f"<br>*Reach:* {r['note']}." if r.get("note") else ""
        lines.append(f"| **{r['id']}.** {r['requirement']} | {r['status']} | {facts}{note} |")
    return "\n".join(lines)
