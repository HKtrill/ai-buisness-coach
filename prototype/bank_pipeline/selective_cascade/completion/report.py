"""The Commit 6 records rendered as ``research_logs/pr48/step6_final_validation.md``. Every number comes from a record; what
was not recorded is not written. The Commit 5 report keeps the details it already holds and is linked, not repeated."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from .. import contract as K
from ..closeout.report import ARM, advantage, f, label, span, table
from ..model_evidence import dependencies as D
from . import exits, handoff, record, require
from .replay import PATHS

DOCUMENT = K.ROOT / "step6_final_validation.md"
POINT = record.POINT
SCENARIO = dict(perfect="perfect", equal_90="0.90 / 0.90", specific_95="0.80 / 0.95")


def _yes(v: Any) -> str:
    return "yes" if v else "no"


def _pt(p: Optional[Mapping[str, Any]]) -> List[str]:
    return ["—"] * 5 if p is None else [f(p[k]) for k in POINT]


def _mine(arm: str) -> List[str]:
    return [p for p in D.POLICIES if D.POLICIES[p].arm == arm]


def identity(final, arm: str) -> List[str]:
    s, out = final["selection"][arm], []
    for n, r in s["rows"].items():
        st = r.get("status")
        if n in D.POLICIES:
            state = ("scored" if st["scored"] else "executed, not scored") + ("" if st["locked_in_every_fold"] else
                                                                             ", a fold without a lock" if st["scored"] else "")
            comp = "; ".join(f"{c} {v.replace('_', '-')}" for c, v in r["comparators"].items())
            verdict = r["verdict"]
        elif r["role"] == "skipped":
            screens = ", ".join(f"record {x['record']}" for x in r["screens"].values())
            state, comp, verdict = "skipped", "—", f"never opened: negative screen ({screens})"
        else:
            state = str(st).replace("_", "-") if isinstance(st, str) else "reference"
            comp, verdict = "—", "**kept**" if n == s["kept"] else "—"
        out.append([f"**{n}**" if n in D.POLICIES else f"`{n}`" if n == s["kept"] else n, r["family"], r["role"], state, comp, verdict])
    return table(["System", "Architecture", "Role", "Status", "Comparators", "Registered verdict"], out, left=6)


def metrics(final, arm: str) -> List[str]:
    out = []
    for n, r in final["selection"][arm]["rows"].items():
        if r["role"] == "skipped":
            continue
        ok = r["metrics"] is not None and "effective_f2" in r["metrics"]
        out.append([f"**{n}**" if n in D.POLICIES else f"`{n}`" if n == final["selection"][arm]["kept"] else n, *(_pt(r["metrics"]) if n != "G-2" else ["not scored"] + ["—"] * 4),
                    f(r["metrics"]["effective_f2"]) if ok else "—", span(r["operating_range"]["folds"], 3) if ok else "—",
                    f(r["stability"]["fold_coverage_sd"], 3) if ok else "—", f"{r['stability']['folds_locked']} of 5" if ok else "—"])
    return table(["System", "Coverage", "Precision", "NPV", "Eff. recall", "Selective risk", "Eff. F2", "Coverage over folds",
                  "Fold SD", "Folds locked"], out)


def value(final, arm: str) -> List[str]:
    """Complementary value, compute and what was shown, for the executed policies."""
    rows = []
    for p in _mine(arm):
        r = final["selection"][arm]["rows"][p]
        c, x = r["compute"], r["complementary"]
        work = f"{c['fits']} fits" + (f", {c['estimators']} estimators" if c["estimators"] else "") + f", {c['seconds']:,.0f} s"
        rows.append([f"**{p}**", f(x["mantel_haenszel_enrichment"], 3) if x else "—",
                     f"{x['changed_rows']:,}" if x else "—",
                     f"{f(x['on_changed_rows']['policy']['npv'])} / {f(x['on_changed_rows']['C_ref']['npv'])}" if x else "—",
                     f"{f(x['on_changed_rows']['policy']['precision'])} / {f(x['on_changed_rows']['C_ref']['precision'])}" if x else "—",
                     work])
    return table(["Policy", "Enrichment (Mantel-Haenszel)", "Rows decided unlike C_ref", "NPV there: policy / C_ref",
                  "Precision there: policy / C_ref", "Compute"], rows, tail=1)


def dispositions(final, arm: str) -> List[str]:
    rows = [[f"**{p}**", label(d["retention_label"]), d["statistical_qualification"].split(":")[0], "preserved", d["phase3_designation"],
             d["full_training"].split(" (")[0], "not conferred"] for p in _mine(arm)
            for d in [final["selection"][arm]["rows"][p]["dispositions"]]]
    return table(["Policy", "Retention label", "Statistical qualification", "Experimental preservation", "Phase 3 designation",
                  "Full training", "Deployment eligibility"], rows, left=7)


def why(final, arm: str) -> List[str]:
    out = []
    for p in _mine(arm):
        r = final["selection"][arm]["rows"][p]
        good = ", ".join(advantage(a) for a in r["strengths"]) or "none demonstrated"
        out.append(f"* **{p}.** Demonstrated single-axis advantages: {good}. Limits: {'; '.join(r['limitations'])}.")
    return out + [""]


def _arm(final, c5, arm: str) -> List[str]:
    s = final["selection"][arm]
    return [f"### {ARM[arm]}", "", *identity(final, arm), *metrics(final, arm), *value(final, arm), *dispositions(final, arm),
            f"**Why `{s['kept']}` stays.** {s['reason'][0].upper()}{s['reason'][1:]}. {s['candidates_scored']} "
            f"candidates reached outer scoring, from {s['compute']['configurations']} configurations and "
            f"{s['compute']['fold_fits']} fold fits.", "", *why(final, arm)]


# =========================================================================== metrics
def system(final) -> List[str]:
    p = final["panel"]
    names = [(f"**{n}**", p["policies"][n]) for n in D.POLICIES if n in p["policies"]]
    refs = [(f"{ARM[a]} {n}", v) for a in ("glass", "opaque") for n, v in p["references"][a].items()]
    a = [[n, f"{v['counts']['issued_positive']:,}", f"{v['counts']['issued_negative']:,}", f"{v['counts']['abstained']:,}",
          *(f"{v['counts'][k]:,}" for k in ("tp", "fp", "fn", "tn")), f"{v['counts']['abstained_positive']:,}"] for n, v in refs + names]
    b = [[n, *(f(v["of_all_rows"][k]) for k in ("coverage", "effective_recall", "effective_f1", "effective_f2", "positive_retention",
                                                 "negative_retention", "automatic_loss"))] for n, v in refs + names]
    c = [[n, *(f(v["of_issued_rows"][k]) for k in ("precision", "npv", "retained_recall", "f1", "f2", "selective_accuracy",
                                                    "balanced_accuracy", "selective_risk"))] for n, v in refs + names]
    n = final["population"]
    return [f"Population: {n['rows']:,} rows, {n['subscribers']:,} subscribers ({n['subscribers'] / n['rows']:.2%}).", "",
            "**Counts.** An abstained subscriber is neither a true positive nor a false negative.", "",
            *table(["System", "Positive calls", "Negative calls", "Abstained", "TP", "FP", "FN", "TN", "Subscribers abstained on"], a),
            "**Of all rows.** Denominators: every common row, or every row of a class. These compare across systems. Automatic loss is "
            "(FP + 2 FN) over all rows: it charges nothing for an abstention.", "",
            *table(["System", "Coverage", "Eff. recall", "Eff. F1", "Eff. F2", "Subscribers answered", "Others answered",
                    "Automatic loss"], b),
            "**Of answered rows only.** Denominators: the rows with an automatic call, which differ by system. Read them with coverage; "
            "they are not population performance.", "",
            *table(["System", "Precision", "NPV", "Recall among answered", "F1", "F2", "Accuracy", "Balanced accuracy", "Selective risk"], c)]


def deferral(final) -> List[str]:
    p = final["panel"]["policies"]
    rows = [[f"**{n}**", f(v["of_all_rows"]["coverage"]), f(v["of_issued_rows"]["selective_risk"]), f(v["random"]["selective_risk"]),
             f(v["oracle"]["selective_risk"]), f(v["of_all_rows"]["effective_recall"]), f(v["random"]["effective_recall"]),
             f(v["oracle"]["effective_recall"])] for n, v in ((n, p[n]) for n in D.POLICIES if n in p)]
    keys = list(next(iter(p.values()))["reviewer"])
    costs = sorted({k.split(".")[0] + "." + k.split(".")[1] if k.count(".") > 1 else k.split(".")[0] for k in keys}, key=lambda c: float(c[1:]))
    head = [f"cost {float(c[1:]):.2f}, {SCENARIO[r]}" for c in costs for r in SCENARIO]
    order = [f"{c}.{r}" for c in costs for r in SCENARIO]
    require(set(order) == set(keys), "the reviewer scenarios are not the nine registered ones")
    return ["At each policy's own coverage: random deferral of the corrected cascade's calls, and the oracle that defers its errors "
            "first. The oracle keeps correct calls in row order, so its recall is one possible value.", "",
            *table(["Policy", "Coverage", "Risk", "Risk, random", "Risk, oracle", "Eff. recall", "Eff. recall, random",
                    "Eff. recall, oracle"], rows),
            "Whole-system loss per row in the nine registered reviewer scenarios (review cost; reviewer sensitivity / specificity). "
            "They are statistical scenarios, not business costs.", "",
            *table(["Policy", *head], [[f"**{n}**", *(f(p[n]["reviewer"][k]) for k in order)] for n in D.POLICIES if n in p])]


def shift(final) -> List[str]:
    p, rows, nb = final["panel"]["policies"], [], []
    for n in (n for n in D.POLICIES if n in p):
        v = p[n]
        for m, title in (("coverage", "coverage"), ("precision", "precision"), ("npv", "NPV"), ("effective_recall", "effective recall")):
            rows.append([f"**{n}**" if m == "coverage" else "", title, *(
                f(x[m], 4, True) if x else "no lock" for x in (v["fitting_to_outer"][str(k)] for k in range(5)))])
        for c, x in v["nadeau_bengio"].items():
            nb.append([f"**{n}**", c, f(x["mean"], 4, True), span(x["interval"], 4, True)])
    changed = [[f"**{n}**", f"{c['rows']:,}", f"{c['positives']:,}", *(f"{c['pairs'][k]['rows']:,} ({c['pairs'][k]['positives']:,})"
               for k in ("0->-1", "1->-1", "-1->0", "-1->1", "0->1", "1->0"))] for n in D.POLICIES if n in p
               for c in [p[n]["changed_vs_C_ref"]] if c]
    m = final["panel"]["nadeau_bengio"]
    return ["**Fitting to outer rows.** The locked candidate's outer value minus its value on the fold's fitting rows.", "",
            *table(["Policy", "Metric", *(f"Fold {k}" for k in range(5))], rows, left=2),
            "**Rows decided unlike C_ref**, by C_ref's action → the policy's, as rows (subscribers).", "",
            *table(["Policy", "Rows", "Subscribers", "negative → abstain", "positive → abstain", "abstain → negative",
                    "abstain → positive", "negative → positive", "positive → negative"], changed),
            f"**Nadeau-Bengio sensitivity interval** for the mean fold difference in coverage (level {m['level']:.4f}, m = {m['m']}). "
            "It is wider than the paired bootstrap because it charges the folds' shared fitting rows. It decides nothing.", "",
            *table(["Policy", "Against", "Mean difference", "Interval"], nb, left=2)]


# =========================================================================== replay, eligibility, amendment, exit
def replay(r) -> List[str]:
    def ok(v):
        return "reproduced" if v["passed"] else "**not reproduced**"
    rows = [["Raw rows", f"{r['population']['rows']:,} eligible rows, {r['population']['positives']:,} subscribers; each one a member of the "
             f"registered training population of {r['population']['membership']['training_rows']:,}", "exact", ok(r["population"])]]
    for a in ("glass", "opaque"):
        x = r["fitting_side"]["arms"][a]
        rows.append([f"{ARM[a]} fitting and outer requests", f"{x['requests']} requests, {x['rows']:,} rows",
                     f"{max(x['max_abs_diff'].values()):.1e}", ok(r["fitting_side"])])
        folds = r["upstream"][a]["folds"].values()
        worst = max(max(v["sealed_stream"]["max_abs_diff"], v["stored_step4b"]["max_abs_diff"]) for v in folds)
        rows.append([f"{ARM[a]} producers and PR 47 Stage 4", f"{sum(v['rows'] for v in folds):,} outer rows, features to calls",
                     f"{worst:.1e}", ok(r["upstream"][a])])
        rows.append([f"{ARM[a]} selective policies of PR 47", f"{r['references'][a]['step5b']['replayed']} locked policies, the kept "
                     "reference and C_ref", "exact", ok(r["references"][a])])
        rows.append([f"{ARM[a]} standalone `{r['standalone'][a]['cell']}` and C_std", "archived raw scores to calls; **not from raw rows**", "exact",
                     ok(r["standalone"][a])])
        rows.append([f"{ARM[a]} full-population bundle", f"{r['artifacts']['arms'][a]['fixture_rows']} fixture rows after reload",
                     f"{r['artifacts']['arms'][a]['max_abs_diff']:.1e}", ok(r["artifacts"]["arms"][a])])
    for p in D.POLICIES:
        v = r["policies"][p]
        if "actions" in v:
            a = v["actions"]
            rows.append([f"**{p}**", f"5 locks; {a['positive']:,} positive, {a['negative']:,} negative, {a['abstained']:,} abstained; "
                         "reasons and traces", f"{v['outer']['max_abs_diff']:.1e}", ok(v)])
        else:
            rows.append([f"**{p}**", "5 locks; no outer actions exist", "exact", ok(v)])
    gone = [f"* **{n}: {v['part']}.** {v['reason'][0].upper()}{v['reason'][1:]}. Population: {v['population']}. Evidence instead: "
            f"{v['evidence']}. Consequence: {v['implication']}." for n, v in r["unavailable"].items()]
    fidelity = {True: "**shown**", False: "**not shown**", None: "does not apply"}
    paths = [[n, v["starts_from"] or "—", v["ends_at"] or "—", fidelity[v["raw_input_fidelity"]],
              {True: "yes", False: "**no**", None: "—"}[v["reproduced"]]] for n, v in ((n, r["scope"][n]) for n in PATHS)]
    return ["\"Reproduced\" means from the path's own starting point. Only the first two paths start at the raw rows.", "",
            *table(["Path", "Starts from", "Ends at", "Raw-input fidelity", "Reproduced"], paths, left=5),
            *table(["Link", "What was scored again", "Largest score difference", "Result"], rows, left=2, tail=1),
            f"Discrete values had to be equal and scores to agree within {r['tolerance']:.0e}. Estimator fits: "
            f"{sum(r['fits'].values()) if r['fits'] else 0}.", "", "**What cannot be replayed**", "", *gone, ""]


def eligibility(final) -> List[str]:
    e = final["eligibility"]
    rows = [[ARM[a], ", ".join(e["qualifying"][a]) or "none", "0", f"{e['reserves'][a]['registered']['seconds']:,} s, unspent",
             f"`{e['artifacts']['arms'][a]['bundle'][:12]}…`"] for a in ("glass", "opaque")]
    return [f"The rule applies once per qualifying architecture, and the qualifying set is empty. So the procedure is closed: no fit "
            f"ran, and nothing stands in for the missing artifact. {' and '.join(e['designated_not_trained'])} are designated for "
            "Phase 3, which is not a qualification, and were not trained.", "",
            *table(["Arm", "Qualifies", "Full-training fits", "Reserve", "PR 47 bundle kept"], rows, left=5),
            "Requirements that do not apply:", "", *(f"* {k}: {v}." for k, v in e["inapplicable"].items()), "",
            "Four things that are easy to confuse:", "", *(f"* **{k}:** {v}." for k, v in e["stages"].items()), ""]


def amendment(final) -> List[str]:
    a = final["comparison_amendment"]
    return [f"[`{Path(a['registered_as']).name}`]({Path(a['registered_as']).name}) is version {a['version']} of `{a['id']}`, the PR 45 "
            f"comparison specification (digest `{a['canonical_digest'][:12]}…`). It is a different document from `{a['distinct_from']}`, "
            "which concerns R-1 only.", "",
            "* The final cascades of `contrasts.pr49` are the corrected PR 47 cascades, because no PR 48 architecture qualified.",
            f"* The primary family has {a['primary_family']['m']} slots: {', '.join(a['primary_family']['slots'])}.",
            f"* Not available on test rows: {'; '.join(a['unavailable'])}.",
            f"* {a['owner']} runs it. PR 48 ran none of it and opened no label.", ""]


def tests(g) -> List[str]:
    """The regression of the run, with historical diagnostics, platform skips and missing checks kept apart."""
    t, d = g["counts"], g["diagnostics"]
    rows = [[f"`{n}`: {v['about']}", f"{v['tests']:,}", str(v["deselected"]), "complete" if not v["problems"] else "; ".join(v["problems"])]
            for n, v in g["suites"].items()]
    kinds: Dict[str, List[str]] = {}
    for v in t["skips"].values():
        kinds.setdefault(f"{v['kind']} (*{v['reason']}*): {v['implication']}", []).append(v["kind"])
    out = [f"**Required regression.** {t['distinct']:,} distinct tests in {t['invocations']:,} invocations: {t['passed']:,} passed, "
           f"{t['failed']} failed, {t['error']} errors, {t['skipped']} skipped. A test that ran twice counts once: a failure or an error "
           "anywhere is one, and otherwise a pass anywhere is a pass.", "",
           *table(["Suite, each in its own process", "Tests", "Left out by a marker", "Evidence"], rows, left=1, tail=1),
           f"* **Checks that need the local stores:** {sum(v == 'passed' for v in g['store_tests'].values())} of {len(g['store_tests'])} ran and passed."]
    out += [f"* **Skipped:** {len(n)}, {k}." for k, n in kinds.items()] or ["* **Skipped:** none."]
    for n, k in g["known_failures"].items():
        out.append(f"* **Failed, as {'expected at Commit 5 too' if k['fails_at_commit5'] else 'NOT AT COMMIT 5'}:** `{n}`. {k['cause'][0].upper()}"
                   f"{k['cause'][1:]}. Owner: {k['owner']}.")
    out += ["", "**Historical diagnostics,** not part of the regression above:", "",
            *table(["Test", "Tree", "In the same process before it", "Outcome"], [[
                f"`{v['test'].partition('::')[2]}`", v["tree"], f"`{v['after'].partition('::')[2]}`" if "::" in (v["after"] or "") else
                (v["after"] or "nothing"), v["outcome"]] for v in d["scenarios"].values()], left=4), f"{d.get('cause', '')}. Owner: PR 50.", ""]
    return out


def exit_status(m: Optional[Mapping[str, Any]]) -> List[str]:
    if m is None:
        return ["The exit matrix is not recorded yet: it is written after the audit, the backup and the regression of the same run. "
                f"{handoff.body()['phase2']}.", ""]
    head = ("**The research exit matrix closes: every requirement holds.** Two things come after this record and are not in it: the tests "
            "and the audit of the record itself, and the check of the evidence package. The run's `final_validation_summary.json` decides "
            "the first, its package check the second, and the repository owner decides on closing." if m["pr48_closes"] else
            f"**PR 48 cannot close yet.** Not met: {', '.join(m['not_met'])}.")
    e = m["evidence_of_the_run"]
    a, b = e["audit"], e["backup"]
    return [head, "", exits.markdown(m), "", f"{m['phase2_note']}.", "", *tests(e["regression"]),
            f"* **Audit:** {a['status']}, {a['records']:,} records" + (f"; exceptions: {'; '.join(a['exceptions'])}" if a["exceptions"]
                                                                        else "") + ".",
            f"* **Backup:** {b['files']:,} store files, {b['added']} new since Commit 5, {b['changed']} changed, {b['missing']} missing.", ""]


def render(c5: Mapping[str, Any], replayed: Mapping[str, Any], final: Mapping[str, Any], matrix: Optional[Mapping[str, Any]]) -> str:
    h = final["handoff"]
    run = final["run"]["run_id"]
    names = [record.REPLAY, record.FINAL] + ([record.EXIT] if matrix else [])
    lines = [
        "# PR 48 Commit 6 — Final validation, selection and handoff", "",
        "Rendered by `python -m selective_cascade.completion report` from " + ", ".join(
            f"[`{n}`]({run}/{n}.json)" for n in names) + f". Zero estimator fits, no new policy, no released label. Every value is "
        f"development evidence on {final['population']['rows']:,} exposed outer rows. [Back to the PR 48 log](README.md#commit-6--final-"
        "validation-and-handoff). The Commit 5 details are in [operating policies](step5_operating_policies.md).", "",
        "## 1. Outcome", "",
        "* **No selective architecture improves on the corrected four-stage cascade under the registered criteria, in either arm.** The "
        f"corrected references stay: `{final['selection']['glass']['kept']}` (GLASS) and `{final['selection']['opaque']['kept']}` (OPAQUE).",
        "* **Nothing qualifies for full training,** so none ran.",
        f"* **Phase 3 designation:** {' and '.join(final['eligibility']['designated_not_trained'])}. R-1 is preserved, not designated.",
        "* **Replay:** the corrected cascade and the six scored PR 48 policies are replayed from the raw rows to every recorded action. The "
        "standalone comparators are replayed from archived scores only, because PR 47 did not keep their models (section 3).", "",
        "A designation or an advantage on one axis keeps a trade-off open for the economic evaluation. Neither replaces a reference, and "
        "failing these criteria does not show that a policy is worth less.", "",
        "## 2. Full-training eligibility", "", *eligibility(final),
        "## 3. What is replayed, and from where", "", *replay(replayed),
        "## 4. Selection tables", "",
        "Coverage, effective recall and F2 divide by all rows; precision, NPV and selective risk by answered rows. For risk, lower is "
        "better. Each policy keeps the point its own fitting rows locked.", "", *_arm(final, c5, "glass"), *_arm(final, c5, "opaque"),
        "Contrasts, matched points, frontiers, exact intervals and every fold's locks are in the Commit 5 report, sections 5 to 10.", "",
        "## 5. System-level metrics", "", *system(final),
        "### Deferral references and reviewer scenarios", "", *deferral(final),
        "### Shifts, changed decisions and sensitivity", "",
        "For GLASS-A0, OPAQUE-B0 and OPAQUE-A0 these values, and GLASS-A0's F1, F2, deferral and reviewer values, were still outstanding "
        "after Commit 5. They were registered after those policies were evaluated: descriptive only. For the other policies the committed "
        "values were computed again and are equal.", "", *shift(final),
        "## 6. Downstream comparison amendment 1.2.0", "", *amendment(final),
        "## 7. Exit criteria", "", *exit_status(matrix),
        "## 8. Limitations and who owns them", "",
        *table(["Limitation", "How to read it", "Owner"], [[f"{x['what']}", x["reading"], x["owner"]] for x in h["limitations"]], left=3),
        "**Promising but not stable enough to claim** (to be disclosed at the PR 50 gate):", "",
        *(f"* **{x['policy']}:** {x['finding']}. Gap: {x['gap']}." for x in h["promising_but_unstable"]), "",
        "## 9. Handoff", "",
        *table(["Next", "Owns", "Receives"], [[n, x["owns"], x["receives"]] for n, x in h["owners"].items()], left=3),
        f"**{h['principle']}** What that does and does not mean here:", "", *(f"* **{k}:** {v}." for k, v in h["framing"].items()), "",
        f"Every verdict holds under the registered loss (FP 1, FN 2), floors and reviewer scenarios. {final['disclosed']['glass_configuration']}. "
        "None is an economic finding.", ""]
    return "\n".join(lines)


def write(path: Path = DOCUMENT) -> Dict[str, Any]:
    from ..closeout.backup import write_over
    replayed, final, matrix = (record.read(n) for n in (record.REPLAY, record.FINAL, record.EXIT))
    require(replayed is not None and final is not None, "the replay and the final validation must be recorded first")
    require(final["sources"]["replay"] == replayed["content_sha256"], "the final validation binds another replay")
    require(matrix is None or matrix["sources"]["final_validation"] == final["content_sha256"], "the exit matrix binds another record")
    write_over(path, render(record.commit5(), replayed, final, matrix).encode("utf-8"))
    return dict(run_id=final["run"]["run_id"], document=path.name, exit_matrix=matrix is not None)
