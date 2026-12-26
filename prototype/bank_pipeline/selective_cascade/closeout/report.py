"""The Commit 5 record rendered as ``research_logs/pr48/step5_operating_policies.md``. Every number comes from the
record; the text states only what the record supports whatever its values."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from .. import contract as K
from ..model_evidence import dependencies as D
from .accounting import KINDS
from .backup import write_over
from .record import CURVES, EVALUATIONS, RECORD, existing

DOCUMENT = K.ROOT / "step5_operating_policies.md"
AXIS = {"coverage": "Coverage", "precision": "Precision", "npv": "NPV", "effective_recall": "Effective recall",
        "selective_risk_fp1_fn2": "Selective risk (benefit = lower)"}
METRIC = {"precision_at_matched_effective_recall": "Precision at matched effective recall",
          "effective_recall_at_matched_precision": "Effective recall at matched precision",
          "npv_at_matched_negative_issuance": "NPV at matched negative issuance"}
ARM = dict(glass="GLASS", opaque="OPAQUE")


def f(v, d: int = 4, sign: bool = False) -> str:
    return "—" if v is None else f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def span(v, d: int = 4, sign: bool = False) -> str:
    return "—" if v is None else f"[{f(v[0], d, sign)}, {f(v[1], d, sign)}]"


def table(head: List[str], rows: List[List[Any]], left: int = 1, tail: int = 0) -> List[str]:
    """A Markdown table: the first ``left`` and the last ``tail`` columns hold text, the others numbers."""
    align = ["---"] * left + ["---:"] * (len(head) - left - tail) + ["---"] * tail
    return ["| " + " | ".join(head) + " |", "|" + "|".join(align) + "|",
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def policies(b):
    """The executed policies in the order they were run within each arm (a record's keys are sorted)."""
    return [(n, b["policies"][n]) for n in D.POLICIES]


def advantage(a: str) -> str:
    axis, comparator = a.split(" against ")
    name = AXIS[axis].split(" (")[0]
    return f"{name if name == 'NPV' else name.lower()} against {comparator}"


def label(v: Optional[str]) -> str:
    return "none registered" if v is None else v.replace("_", " ")


def _selection(b) -> List[str]:
    rows, keys = [], ("coverage", "precision", "npv", "effective_recall", "selective_risk")
    for arm in ("glass", "opaque"):
        x = b["references"][arm]
        rows += [[f"{ARM[arm]} {name}", *(f(p[k]) for k in keys), "—", role, "—"] for name, p, role in (
            ("corrected cascade, every row answered", x["native"]["pooled"], "full-coverage reference"),
            (f"standalone `{x['standalone']['cell']}`, every row answered", x["standalone"]["pooled"],
             "full-coverage reference"),
            (f"corrected reference `{x['kept']['policy']}`", x["kept"], "**kept**"))]
        for c, x in b["comparators"][arm].items():
            p = x["pooled"]
            rows.append([f"{ARM[arm]} {c} (comparator)", *([f(p[k]) for k in (
                "coverage", "precision", "npv", "effective_recall", "selective_risk")] if p else ["—"] * 5), "—",
                x["status"].replace("_", "-"), "—"])
        for n, v in policies(b):
            if v["arm"] != arm:
                continue
            p = v.get("pooled")
            rows.append([f"**{n}**" + ("" if v["locked"] or not p else " (traced)"),
                         *([f(p[k]) for k in ("coverage", "precision", "npv", "effective_recall", "selective_risk")]
                           if p else ["not scored"] + ["—"] * 4),
                         f(v["stability"]["fold_coverage_sd"], 3) if p else "—",
                         v["dispositions"]["statistical_qualification"], label(v["label"])])
    return table(["Policy", "Coverage", "Precision", "NPV", "Eff. recall", "Selective risk", "Fold cov. SD",
                  "Disposition", "Retention label"], rows, tail=2)


def _criteria(b) -> List[str]:
    rows = []
    for n, v in policies(b):
        if n not in EVALUATIONS:
            rows.append([n, "no lock beyond Commit 2's", *["not scored"] * 6])
            continue
        folds = sum(x["status"] == "locked" for x in v["fold_choices"].values())
        fl = v["floors"]
        rows.append([n, f"{folds} of 5", fl["precision"], fl["npv"], fl["effective_recall"],
                     "met" if v["stability"]["met"] else "not met",
                     "met" if v["support"]["supported"] and all(x["support"]["supported"] for x in v["folds"].values())
                     else "not met",
                     f"{v['recall_concession']['points']:.2f} points, {v['recall_concession']['subscribers']:,} subscribers"])
    return table(["Policy", "Folds locked", "Precision floor", "NPV floor", "Recall floor", "Fold coverage SD ≤ .05",
                  "Class support, pooled and every fold", "Recall given up against the native calls"], rows, left=8)


def _designation(b) -> List[str]:
    out, k = [], b["candidates_scored"]
    for arm in ("glass", "opaque"):
        d = b["designation"]["arms"][arm]
        out += [f"**{ARM[arm]}.** Reference `{d['reference']}` ({d['reference_note']})."]
        for p, x in d["designated"].items():
            out += [f"* **{p}: designated** ({label(x['label'])}, after K = {k[arm]} candidates). "
                    f"{x['rationale'][0].upper()}{x['rationale'][1:]}. "
                    f"Advantages: {', '.join(advantage(a) for a in x['axes'])}."
                    + (f" Inherited exposure: {x['inherited']}." if x["inherited"] else "")]
        out += [f"* {p}: {why}." for p, why in d["not_designated"].items()] + [""]
    return out


def _contrasts(b) -> List[str]:
    out = []
    for n, v in policies(b):
        if not v["contrasts"]:
            continue
        c = v["contrasts"]
        rows = []
        for comp, x in c["comparators"].items():
            if x["axes"] is None:
                rows.append([f"{comp} ({x['status'].replace('_', '-')})", "every axis", "—", "—", "—", "—", "—", "no"])
                continue
            for a, z in x["axes"].items():
                rows.append([f"{comp} ({x['status'].replace('_', '-')})", AXIS[a], f(z["policy"]), f(z["comparator"]),
                             f(z["benefit"], sign=True), span(z["interval"], sign=True), f"{z['positive_folds']} of 5",
                             "**yes**" if z["demonstrated"] else "no"])
        out += [f"### {n}", "", *table(["Comparator", "Axis", "Policy", "Comparator value", "Benefit",
                                        f"{100 * c['level']:.1f}% interval", "Positive folds", "Lower bound above 0"],
                                       rows, left=2)]
    return out


def _matched(b) -> List[str]:
    out = []
    for n, v in policies(b):
        m = v["matched"]
        if m["status"] != "descriptive":
            continue
        rows = []
        sources = [(f"corrected cascade, {o}", m["corrected_cascade"][o]) for o in ("reliability", "margin")] + [
            ("standalone", m["standalone"])]
        for metric, name in METRIC.items():
            for src, x in sources:
                z = x[metric]
                best = " (C_env)" if m["envelope"][metric].get("ordering") == src.split(", ")[-1] else ""
                rows.append([name, src + best, f(z["policy"]),
                             f(z["comparator"]) if z["status"] == "matched" else f"unavailable: {z['reason']}",
                             f(z["difference"], sign=True) if z["status"] == "matched" else "—"])
        for e, z in m["risk_at_matched_coverage"].items():
            rows.append([f"Selective risk at matched coverage ({e}, registered)", z.get("comparator", "—")
                         + (f", effective recall {f(z['reference_effective_recall'])}" if z["status"] == "matched" else ""),
                         f(z.get("policy")), f(z.get("reference")) if z["status"] == "matched" else z["status"],
                         f(z["policy"] - z["reference"], sign=True) if z["status"] == "matched" else "—"])
        out += [f"### {n}", "", *table(["Metric", "Comparator curve", "Policy", "Comparator", "Policy − comparator"], rows,
                                       left=2)]
    undefined = [f"{n} ({v['matched']['reason']})" for n, v in policies(b)
                 if v["matched"]["status"] == "undefined"]
    return out + ["Undefined: " + "; ".join(undefined) + ".", ""]


def _frontiers(b) -> List[str]:
    rows = []
    for arm in ("glass", "opaque"):
        for c in CURVES:
            x = b["frontiers"][arm][c]
            e, t = x["eligible_coverage"], x["any_coverage"]
            top = e.get("largest_coverage")
            rows.append([f"{ARM[arm]} {'corrected cascade, ' if c != 'standalone' else ''}{c}", f"{x['sets']:,}",
                         f"{t['sets']:,}", f"{e['sets']:,}", span(e.get("coverage")),
                         " / ".join(f(top[k]) for k in ("coverage", "precision", "npv", "effective_recall")) if top else "—"])
    out = table(["Curve (one shared threshold)", "Sets", "Meet all three floors", "… at coverage ≥ .50", "Coverage range",
                 "Largest: coverage / precision / NPV / recall"], rows, tail=1)
    rows = []
    for n, v in policies(b):
        for c, x in (v.get("frontier") or {}).items():
            rows.append([n, c, *(f(x[k]) for k in ("coverage", "precision", "npv", "effective_recall", "selective_risk")),
                         "yes" if x["eligible_coverage"] and set(x["floors"].values()) == {"met"} else "no"])
    return out + ["The executed policies' own nested candidates, at their locked cuts:", "",
                  *table(["Policy", "Candidate", "Coverage", "Precision", "NPV", "Eff. recall", "Selective risk",
                          "Meets every floor at ≥ .50"], rows, left=2, tail=1)]


def _enrichment(b) -> List[str]:
    def cell(x):
        return (f"{x['deferred_errors']:,}/{x['deferred_rows']:,} ÷ {x['issued_errors']:,}/{x['issued_rows']:,} = "
                f"{f(x['ratio'], 3)}")
    return table(["Policy", "Pooled", "Native positive calls", "Native negative calls", "Mantel-Haenszel"],
                 [[n, cell(v["enrichment"]["pooled"]), cell(v["enrichment"]["within_class"]["native_positive"]),
                   cell(v["enrichment"]["within_class"]["native_negative"]), f(v["enrichment"]["mantel_haenszel"], 3)]
                  for n, v in policies(b) if v.get("enrichment")])


def _exact(b) -> List[str]:
    rows = []
    for arm in ("glass", "opaque"):
        items = [(f"{ARM[arm]} {c}", x) for c, x in b["comparators"][arm].items() if x["pooled"]] + [
            (n, v) for n, v in policies(b) if v["arm"] == arm and v.get("pooled")]
        for n, x in items:
            p, i = x["pooled"], x["intervals"]
            rows.append([n, *(f"{f(p[k])} {span(i[k])}" for k in ("coverage", "precision", "npv", "effective_recall"))])
    return table(["Policy", "Coverage", "Precision", "NPV", "Eff. recall"], rows)


def _folds(b) -> List[str]:
    out = []
    for n, v in policies(b):
        glass = D.POLICIES[n].architecture == "glass_arbiter"
        rows = []
        for k, c in v["fold_choices"].items():
            x = (v.get("folds") or {}).get(k)
            cuts = ", ".join(f"{s} {t:.4f}" for s, t in c["cuts"].items())
            row = [k, c["status"], cuts]
            if glass:
                row.append(c["issues_through"] or "—")
                row += ["; ".join(c["rules"]["pass1"]) or "none", "; ".join(c["rules"]["pass2"]) or "none"]
            row += [" / ".join(f(x[m], 3) for m in ("coverage", "precision", "npv", "effective_recall")),
                    f"{x['support']['subscribers']:,} / {x['support']['non_subscribers']:,}"] if x else ["not scored", "—"]
            rows.append(row)
        head = ["Fold", "Lock", "Cuts"] + (["Issues through", "Pass 1 rules (rows/subscribers)", "Pass 2 rules (rows/subscribers)"]
                                           if glass else []) + ["Outer coverage / precision / NPV / recall",
                                                                "Retained subscribers / others"]
        out += [f"### {n}", "", *table(head, rows, left=len(head) - 2)]
    return out


def _ledger(b) -> List[str]:
    led, rows = b["ledger"], []
    for n in D.POLICIES:
        c = led["policies"][n]
        if "fit_ceiling" in c:
            work = f"{c['fits']} of {c['fit_ceiling']} two-pass fits"
            parts = f"{c['cbc']['phases']} CBC phases, {c['cbc']['seconds']:,.1f} s of the seconds"
        else:
            work, parts = f"{c['estimators']} of {c['estimator_ceiling']} {c['unit']}s in {c['fits']} fold fits", \
                f"per fold: {c['per_fold']}"
        rows.append([n, b["policies"][n]["commit"], c["allocation"], work, parts, f"{c['seconds']:,.1f}",
                     f"{c['seconds_ceiling']:,}"])
    arms = [[ARM[a], kind, f"{x['configurations']} of {x['configuration_ceiling']}", ", ".join(x["policies"]),
             f"{x['seconds']:,.1f}", f"{x['seconds_ceiling']:,}"] for a in ("glass", "opaque") for kind in KINDS
            for x in [led["arms"][a]["allocations"].get(kind)] if x]
    u, t, z = led["unspent"], led["attempts"], led["closed"]
    return ["Read from the lock records, added up again from every fit attempt, and held against the registered ceiling of the "
            "allocation that ran it.", "",
            *table(["Policy", "Run in", "Allocation", "Work against its ceiling", "Made of", "Seconds", "Seconds ceiling"],
                   rows, left=5),
            *table(["Arm", "Allocation", "Configurations", "Policies", "Seconds", "Seconds ceiling"], arms, left=4),
            "* **Totals.** " + "; ".join(f"{ARM[a]} {x['configurations']} configurations, {x['fold_fits']} fold fits, "
                                          f"{x['seconds']:,.1f} s" for a, x in led["arms"].items()) + ".",
            f"* **Attempts.** {t['total']} fit attempts, {t['failed']} failed or interrupted, {t['repeated']} repeated. A "
            "failed one would have counted.",
            "* **Where the ceilings come from.** Contract 1.0.0 set them in Commit 1, from PR 47's Windows timings and before "
            "any PR 48 outcome. A GLASS two-pass fit had taken 844–1,508 s there, so the roadmap's starting two hours could "
            "not be relied on for five folds. The contract allows 10 fits per configuration, instead of 30, and 16,200 s per "
            "allocation. An OPAQUE forest configuration needs 185 forests, so it allows 200. Neither amendment raised a ceiling; "
            "1.2.0 gave R-1 one configuration under the same limits.",
            "* **What counts.** Every fold fit with its preparation, both Meta heads, every forest, every inner fit and every "
            "CBC phase. No probability calibration was fitted in PR 48: calibrated inputs are PR 47's. Choosing "
            "a cut is not a fit: each fold's lock record keeps its "
            "own cut selections, and none is charged.",
            "* **Parents.** Every upstream score came from PR 47's stores by digest, with no upstream refit.",
            f"* **Why nothing was left to refine.** GLASS used {z['glass']['iterations_used']} of its "
            f"{z['glass']['iterations_allowed']} iterations. OPAQUE used {z['opaque']['iterations_used']}, and its second was "
            f"{z['opaque']['second_iteration']}. Amendment 1.2.0 allowed R-1 as one evaluation outside the cycle and nothing "
            "after it.",
            f"* **Unspent reserves.** Ablations {u['ablations']['reserve']['glass']:,} s (GLASS) and "
            f"{u['ablations']['reserve']['opaque']:,} s (OPAQUE), which belong to Phase 3; full training "
            f"{u['full_training']['reserve']['glass']:,} s and {u['full_training']['reserve']['opaque']:,} s, with no "
            f"qualifying policy to spend them on; 0 of {u['glass_contribution_refits']['ceiling']} GLASS contribution refits.",
            f"* **Optuna** was not used: {led['optuna']['trials']} trials in either arm. A trial would be a configuration of its own, and "
            "every attempt above is a fold fit of a registered policy's only configuration.",
            "* **Commit 5** fitted nothing and selected no cut.", ""]


def _unopened(b) -> str:
    u = b["unopened"]
    records = ", ".join(str(r) for r in sorted(x["record"] for x in u["feature-conditioned abstention"]["screens"].values()))
    gaps = "; ".join(f"{p}'s fold {', '.join(f)}" for p, f in u["feature-conditioned abstention"]["not_assessable"].items())
    return (f"* **Never opened:** GLASS-B, OPAQUE-C and feature-conditioned abstention. Their registered screens were negative "
            f"(registry records {records})" + (f"; {gaps} could not be assessed" if gaps else "") + ". So the comparison of "
            "feature-conditioned with score-based abstention was not run, and nothing is promoted.")


def render(rec: Mapping[str, Any]) -> str:
    b, kept = rec, rec["selection"]
    k = b["candidates_scored"]
    high = [n for n, v in policies(b) if v["scored"] and v["starting_npv"]["attained"]]
    lines = [
        "# PR 48 Commit 5 — Operating policies: criteria, stability and dispositions", "",
        f"Rendered by `python -m selective_cascade.closeout report` from "
        f"[`{rec['run']['run_id']}/{RECORD}.json`]({rec['run']['run_id']}/{RECORD}.json) (content "
        f"`{rec['content_sha256'][:12]}…`). Zero estimator fits, no new cut, rule or policy, and no newly released label. "
        f"Every value is development evidence on {b['population']['rows']:,} exposed outer rows with "
        f"{b['population']['subscribers']:,} subscribers. [Back to the PR 48 log](README.md#commit-5--operating-policies)", "",
        "## 1. Outcome", "",
        "* **" + ("No executed policy qualifies in either arm" if not any(x["qualified"] for x in kept.values()) else
                  "Qualified: " + ", ".join(p for x in kept.values() for p in x["qualified"])) + ".** Both correction "
        "cycles are closed, so no refinement was left to run.",
        f"* **The corrected PR 47 reference stays in both arms:** `{kept['glass']['kept']}` (GLASS) and "
        f"`{kept['opaque']['kept']}` (OPAQUE).",
        "* **Phase 3 designation:** " + "; ".join(
            f"{ARM[a]}: the reference" + "".join(f", {p}" for p in d["designated"])
            for a, d in b["designation"]["arms"].items()) + ".",
        _unopened(b), "",
        "## 2. Every executed policy", "", *_selection(b),
        "\"Traced\" marks a policy with a fold that has no lock: its outer values are descriptive. The corrected reference was "
        "chosen in PR 47 on these outer rows, which flatters it. Its fold spread belongs to PR 47's record.", "",
        "**K** counts every candidate that reached outer scoring, infeasible ones included: " + "; ".join(
            f"{k[a]} for {ARM[a]} ({', '.join(b['candidates_counted'][a])})" for a in ("glass", "opaque")) +
        ". G-2 was never scored, and comparators are not candidates. No interval below is adjusted for K, so K says how many "
        "chances an arm had to look good by luck.", "",
        "The floors for precision, NPV and effective recall are " + " and ".join(
            f"{' / '.join(str(b['floors'][a][m]) for m in ('precision', 'npv', 'effective_recall'))} ({ARM[a]})"
            for a in ("glass", "opaque")) + ".", "",
        "## 3. The sealed criteria", "",
        "Contract 1.1.0 governs the policies registered after it (G-1, A0-L, G-2, R-1). GLASS-A0, OPAQUE-B0 and OPAQUE-A0 "
        "keep the dispositions decided under 1.0.0. Error enrichment, R1 and R2 are descriptive under 1.1.0, and "
        "model-removal ablations gate nothing.", "", *_criteria(b),
        f"Starting NPV values (0.967 GLASS, 0.963 OPAQUE; descriptive): attained by {', '.join(high) or 'no policy'}.", "",
        "**Where each conclusion comes from.** Every source must exist and agree, or the record is not written:", "",
        *(f"* {n}: `{v['qualification']['code']}`, from the {'; '.join(v['qualification']['evidence'])}."
          for n, v in policies(b)), "",
        "The primary claim, improved constrained coverage against an exact comparator, cannot be assessed for any policy: "
        "no comparator met every floor exactly on the outer rows, and GLASS C_std never locked.", "",
        "## 4. Phase 3 designation", "",
        f"{b['designation']['meaning'][0].upper()}{b['designation']['meaning'][1:]}. The cap is the reference plus "
        f"{b['designation']['cap']} policies per arm. Decided by {b['designation']['decided']}, "
        f"{b['designation']['frozen']}. Every executed policy stays preserved, designated or not.", "", *_designation(b),
        "## 5. Paired contrasts at the locked points", "",
        "Each policy and each comparator keeps its own fitting-locked operating point. The intervals share one set of "
        "12,000 paired draws, stratified by fold and class, and are adjusted for the ten registered axis tests per policy. "
        "They are not adjusted for K. A lower bound above 0 supports a retention label only; it is not a qualification.",
        "", *_contrasts(b),
        "## 6. Matched points (descriptive)", "",
        "The policy stays at its own locked point; only the comparator is read along its curve, at the policy's own achieved "
        "recall, precision or number of negative calls. The two classes are matched separately, ties stay whole, nothing is "
        "interpolated, and an unreachable target is unavailable. The comparator's sets are chosen on the outer rows they "
        "describe, which flatters the comparator. None of them is a policy, a lock or a verdict. For selective risk, lower is better.",
        "", *_matched(b),
        "## 7. Feasible frontier on coverage .50–1.00 (descriptive)", "",
        "No cut of an executed policy was moved. The first table reads the sealed comparator curves; the record also holds "
        "their values at every .05 of coverage.", "", *_frontiers(b),
        "## 8. Error enrichment (descriptive)", "",
        "The native calls' error rate on abstained rows over that on issued rows. The registered 2.0 is reported, not applied. "
        "The Mantel-Haenszel ratio compares like with like inside each native call class.", "", *_enrichment(b),
        "## 9. Exact 95% intervals of the pooled shares", "",
        "Clopper-Pearson, for row sampling only: they take the locks and the upstream models as given.", "", *_exact(b),
        "## 10. Folds: locks, cuts, rules and support", "",
        "Cuts and rules were chosen on fitting rows. Outer values are descriptive. For GLASS, \"issues through\" names the "
        "last stage the fold's lock lets issue calls: rules can be selected and still not be used.", "", *_folds(b),
        "## 11. Compute against the ceilings", "", *_ledger(b),
        "## 12. Reading GLASS beside OPAQUE", "",
        "**Equal opportunity to perform matters more than identical configuration.** Each policy was locked by the same rule "
        "on its own fitting rows, under its arm's own floors, so the two arms' cuts and settings are not meant to match. "
        "Performance objectives are matched, not numerical thresholds, and only within an arm. A direct GLASS–OPAQUE contrast "
        "belongs to PR 51.", "",
        "**Predictive qualification and business utility are different questions.** A policy can fail these criteria and still be "
        "worth more, or less, once costs and customer values enter. Phase 3 answers that.", "",
        "This is an interpretation, not a criterion, and it has three limits:",
        "* **The effort was not equal.** Both arms worked under comparable registered rules. " + " and ".join(
            f"{ARM[a]} evaluated {x['configurations']} configurations in {x['seconds']:,.0f} s"
            for a, x in b["ledger"]["arms"].items()) + ". A gap here can reflect that difference.",
        "* **Not every inherited setting came from fitting rows.** PR 48's own cuts, rules and locks did. OPAQUE-A0's and "
        "A0-L's forest profile was tuned in PR 37 on all training rows, the outer rows included, so part of OPAQUE-A0's result "
        "may come from that exposure. GLASS's inherited rule "
        "gates were set by hand in PRs 33–36 with historical out-of-fold results visible.",
        "* **No ceiling is established** for either architecture.", "",
        "## 13. Limits", "",
        "* The outer rows were exposed before these results, and PR 48 has no unexposed population. Nothing here is evidence "
        "of generalization.",
        "* The intervals take the locks, the upstream models and the fixed splits as given.",
        "* Every verdict holds under the registered loss (FP 1, FN 2), floors and reviewer scenarios. None is an economic "
        "finding.",
        f"* The run recomputed {len(b['checks'])} quantities of the committed records, and all agree.", ""]
    return "\n".join(lines)


def write(path: Path = DOCUMENT, root: Optional[Path] = None) -> Dict[str, Any]:
    from feature_research import research_records as records
    runs = existing(root)
    K.require(len(runs) == 1, f"closeout: expected one Commit 5 record, found {runs}")
    rec = records.read_run_record(runs[0], RECORD, root=Path(root or K.ROOT))
    write_over(path, render(rec).encode("utf-8"))           # a new file takes the name; nothing is written through a link
    return dict(run_id=runs[0], document=path.name)
