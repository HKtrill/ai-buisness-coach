"""The Step 4B verification record: a Markdown file rendered from the JSON files of an evidence folder.

Every number comes from the run's own files; nothing is computed again and nothing is typed in. The record states
``passed`` only when every check of the run passed, and names what failed otherwise."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from .dependencies import FOLDS, require

#: evidence file -> what it holds; the last two are the JSON reports of the existing zero-fit verify commands
FILES = {"dependencies.json": "the dependency map", "node_store.json": "the PR 47 node store",
         "replay/replay.json": "the full replays and the additive traces", "errors.json": "the GLASS error review",
         "glass_a0_verify.json": "selective_cascade.a0 --verify", "opaque_verify.json": "selective_cascade.opaque_run --verify"}
CHECKS = (("lr_additive", "LR: additive score = decision function"), ("lr_probability", "LR: rebuilt = sealed probability"),
          ("lr_flag", "LR: flag"), ("ebm_additive", "EBM: additive score = decision function"),
          ("ebm_raw", "EBM: rebuilt = sealed raw score"), ("ebm_flag", "EBM: flag"),
          ("ebm_calibrated (reported)", "EBM: calibrated value rebuilt from the additive score (reported only)"))


def _n(v: Optional[float]) -> str:
    return "—" if v is None else f"{int(v):,}"


def _e(v: Optional[float]) -> str:
    return "—" if v is None else ("0" if v == 0 else f"{v:.1e}")


def _verified(name: str, body: Mapping[str, Any]) -> Dict[str, Any]:
    """An existing verify command's JSON: the outer actions (of each prototype) and the evaluation are reproduced. The
    command stops on any difference; whether the environment is the recorded one is reported."""
    v = body["verified"]
    systems = [x for x in v.values() if isinstance(x, Mapping)] or [v]
    ok = v.get("evaluation") == "reproduced" and all(x.get("outer") == "reproduced" for x in systems)
    where = "in the recorded environment" if body.get("environment_matches") else "in another environment"
    return dict(check=f"{name}: locks, outer actions and evaluation re-derived from the preserved stores",
                result=f"reproduced {where}" if ok else "NOT reproduced", passed=ok)


def outcome(ev: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The checks of the run, in order, each with its result."""
    d, s, r, e = (ev[f] for f in ("dependencies.json", "node_store.json", "replay/replay.json", "errors.json"))
    c, cover = r["contributions"], r["coverage"]
    beyond = {k: v for k, v in c.items() if not k.endswith("(reported)")}
    review = e["policies"][e["reference"]]
    stored = r["stored_outer_traces"]
    arrays = [v for f in stored.values() for v in f.values()]
    return [
        dict(check="Dependency map: every array the PR 47 and PR 48 records bind has exactly one declaration",
             result=f"{_n(d['arrays']['arrays'])} arrays in {d['arrays']['records']} records", passed=d["fits"] == 0),
        dict(check="PR 47 node store: every receipt is the one the stream seal binds and every output file matches it",
             result=f"{s['verified']['nodes']} of {s['sealed_nodes']} nodes, {_n(s['verified']['files'])} files, "
                    f"{s['verified']['bytes'] / 1e6:,.0f} MB", passed=bool(s["passed"])),
        dict(check="Full replay: every scored row of every request, from the preserved producers",
             result="; ".join(f"{a.upper()} {v['passed']} of {v['requests']} requests, {_n(v['rows'])} rows"
                              for a, v in r["replay"].items()), passed=not r["failed_requests"]),
        dict(check="GLASS additive traces: same-input reconstruction and sealed-score reproduction within 1e-9",
             result=f"{cover['traced']} of {cover['needed']} requests, {cover['producers']} producers, "
                    f"{sum(v['mismatched'] for v in beyond.values())} mismatched rows",
             passed=cover["traced"] == cover["needed"] and all(not v["failed"] for v in beyond.values())),
        dict(check="GLASS main-effect terms: the same terms in every fitting and outer stream of every fold",
             result="covered" if cover["main_effects"] else "not covered", passed=bool(cover["main_effects"])),
        dict(check="Outer terms and features: equal to those PR 47 Step 4B stored, within 1e-9",
             result=f"{len(stored)} folds, largest difference {_e(max((v['max'] for v in arrays), default=None))}",
             passed=len(stored) == len(FOLDS) and all(v["passed"] for v in arrays)),
        dict(check="Estimator, solver and calibration fits during the replays (metered)", result=str(sum(r["fits"].values())),
             passed=not r["fits"]),
        dict(check="GLASS error review: no single feature axis or registered pair meets the reading for leftover error",
             result=f"{review['axes']['tests']} tests, smallest p {review['axes']['smallest']['p_value']:.4f} against "
                    f"{review['axes']['level']:.4f}", passed=not review["supports_contribution_change"]),
        _verified("GLASS-A0", ev["glass_a0_verify.json"]),
        _verified("OPAQUE-B0 and OPAQUE-A0", ev["opaque_verify.json"]),
    ]


def markdown(ev: Mapping[str, Mapping[str, Any]], digests: Mapping[str, str], run: str) -> str:
    s, r, e = ev["node_store.json"], ev["replay/replay.json"], ev["errors.json"]
    env = r["identity"]["environment"]
    rows = outcome(ev)
    ok = all(x["passed"] for x in rows)
    L = ["# PR 48 Commit 4, Step 4B — verification record", "",
         f"Rendered by `python -m selective_cascade.model_evidence report` from the evidence folder `{run}`. Method, "
         "findings and dispositions are in [Step 4B](step4b_model_evidence.md); this file holds the run's numbers. "
         f"Zero estimator fits. {env['os']}, Python {env['python']}, numpy {env['packages']['numpy']}, "
         f"interpret {env['packages']['interpret']}, scikit-learn {env['packages']['scikit-learn']}, "
         f"xgboost {env['packages']['xgboost']}.", "",
         f"**Outcome: {'every check passed' if ok else 'NOT every check passed'}.**", "",
         "| Check | Result | Passed |", "|---|---|---|"]
    L += [f"| {x['check']} | {x['result']} | {'yes' if x['passed'] else '**no**'} |" for x in rows]
    L += ["", "## PR 47 node store", "", f"Run `{s['run_id']}`, stream seal `{s['seal_content_sha256'][:16]}…`.", "",
          "| Node kind | Nodes | Output files | MB |", "|---|---:|---:|---:|"]
    L += [f"| {k} | {v['nodes']} | {v['files']} | {v['bytes'] / 1e6:,.1f} |" for k, v in s["kinds"].items()]
    if s["failing"]:
        L += ["", "Failing: " + "; ".join(f"{k}: {v}" for k, v in s["failing"].items())]
    L += ["", "## Full replay of the scoring requests", "",
          "Largest absolute difference from the sealed column over every scored row, and rows whose route, prediction or "
          "flag differs.", "",
          "| Arm | Requests | Rows | Stage 1 probability | Router confidence | Stage 3 raw | Stage 3 calibrated | Routes | "
          "Flags |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, v in r["replay"].items():
        m, x = v["max_abs_diff"], v["mismatches"]
        L.append(f"| {arm.upper()} | {v['requests']} | {_n(v['rows'])} | {_e(m['stage1_proba'])} | "
                 f"{_e(m['stage2_confidence'])} | {_e(m['stage3_raw'])} | {_e(m['stage3_calibrated'])} | "
                 f"{x['stage2_decision'] + x['stage2_pred']} | {x['stage1_flag'] + x['stage3_flag']} |")
    L += ["", "## GLASS additive traces", "", "Every row of the 25 requests the GLASS decision stages use.", "",
          "| Check | Rows | Largest error | Rows with any difference | Rows above 1e-12 | Mismatched rows |",
          "|---|---:|---:|---:|---:|---:|"]
    for key, label in CHECKS:
        c = r["contributions"][key]
        L.append(f"| {label} | {_n(c['rows'])} | {_e(c['max']) if 'max' in c else 'exact'} | {_n(c.get('nonzero'))} | "
                 f"{_n(c.get('above_rounding'))} | {_n(c['mismatched'])} |")
    worst = max(r["requests"], key=lambda q: q["checks"]["ebm_raw"]["max"] or 0)
    q = worst["checks"]["ebm_raw"]["quantiles"]
    L += ["", f"Distribution of the raw-score error in the request with the largest one (`{worst['request']}`): median "
          f"{_e(q['0.5'])}, 90% {_e(q['0.9'])}, 99% {_e(q['0.99'])}, 99.9% {_e(q['0.999'])}, maximum "
          f"{_e(worst['checks']['ebm_raw']['max'])}.", ""]
    hit = [(x["request"], k, c["mismatched_rows"]) for x in r["requests"]
           for k, c in (*x["checks"].items(), ("ebm_calibrated", x["calibrated"])) if c["mismatched"]]
    L += ["Affected rows: none." if not hit else "Affected rows: " + "; ".join(f"`{a}` {b}: {c}" for a, b, c in hit) + "."]
    L += ["", "| Request | Rows | LR error | EBM additive error | EBM raw error | Interaction terms | Distinct raw / "
          "calibrated scores |", "|---|---:|---:|---:|---:|---:|---:|"]
    for x in r["requests"]:
        c = x["checks"]
        L.append(f"| `{x['request']}` | {_n(x['rows'])} | {_e(c['lr_probability']['max'])} | {_e(c['ebm_additive']['max'])} | "
                 f"{_e(c['ebm_raw']['max'])} | {x['ebm']['interactions']} | {_n(x['ebm']['distinct']['raw'])} / "
                 f"{_n(x['ebm']['distinct']['calibrated'])} |")
    L += ["", "| Outer fold | Requests traced | Rows | Main effects shared | Interaction terms | EBM intercepts, fitting "
          "producers | Outer producer |", "|---|---:|---:|---|---|---|---:|"]
    for k in map(str, FOLDS):
        f = r["coverage"]["folds"][k]
        inter = "; ".join(f"{v} in `{n}`" for n, v in f["interactions"].items()) or "none"
        L.append(f"| {k} | {f['traced']} of {f['requests']} | {_n(f['rows'])} | {'yes' if f['main_effects_shared'] else 'no'} | "
                 f"{inter} | {', '.join(f'{v:.4f}' for v in f['intercepts']['fitting'])} | {f['intercepts']['outer']:.4f} |")
    if r["stored_outer_traces"]:
        diff = {k: max(v["max"] for v in f.values()) for k, f in r["stored_outer_traces"].items()}
        n = sum(v["differing_rows"] for f in r["stored_outer_traces"].values() for v in f.values())
        L += ["", "Against the outer-row terms and features PR 47 Step 4B stored: largest difference "
              f"{_e(max(diff.values()))}, {n} differing rows in the five outer requests."]
    g = e["policies"][e["reference"]]
    L += ["", "## GLASS error review", "",
          f"{e['reference']} on the {_n(e['rows'])} common outer rows; expected errors are those the calibrated EBM "
          "probability implies.", "", "| Issued class | Rows | Observed errors | Expected | Ratio | z | Folds above expectation |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for name, v in g["classes"].items():
        t = v["pooled"]
        L.append(f"| {name} | {_n(t['rows'])} | {_n(t['observed'])} | {t['expected']:,.1f} | {t['ratio']:.3f} | {t['z']:+.2f} | "
                 f"{v['folds_above']} of 5 |")
    for score, classes in g["scores"].items():
        L += ["", f"Errors along the {score}, five equal-count groups inside each fold (observed / expected):", "",
              "| Issued class | " + " | ".join(f"Group {i}" for i in range(1, 6)) + " |", "|---|---:|---:|---:|---:|---:|"]
        L += [f"| {name} | " + " | ".join(f"{_n(t['observed'])} / {t['expected']:,.1f}" for t in v) +
              " | —" * (5 - len(v)) + " |" for name, v in classes.items()]
    L += ["", "## Cost and evidence", "",
          f"Replays and traces: {r['seconds']:,.0f} s over {r['contexts']} producing contexts. Fits: {sum(r['fits'].values())}.", "",
          "| Evidence file | SHA-256 |", "|---|---|"]
    L += [f"| `{f}` | `{h}` |" for f, h in digests.items()]
    return "\n".join(L) + "\n"


def write(evidence: Path, out: Path) -> Dict[str, Any]:
    """Render ``out`` (LF line endings) from the evidence folder's JSON files; every file must be there."""
    evidence = Path(evidence)
    missing = [f for f in FILES if not (evidence / f).is_file()]
    require(not missing, f"the evidence folder lacks {missing}")
    raw = {f: (evidence / f).read_bytes() for f in FILES}
    ev = {f: json.loads(b.decode("utf-8-sig")) for f, b in raw.items()}
    digests = {f: hashlib.sha256(b).hexdigest() for f, b in raw.items()}
    text = markdown(ev, digests, evidence.resolve().name)
    Path(out).write_bytes(text.encode("utf-8"))
    checks = outcome(ev)
    return dict(passed=all(c["passed"] for c in checks), failed=[c["check"] for c in checks if not c["passed"]],
                out=str(out), sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())
