"""PR 48 Commit 4, Step 4A: the GLASS-A0 / G-1 / G-2 / R-1 comparison, from sealed records only (zero fits).

Every number is read from an authenticated record: GLASS-A0's Commit 2 lock and evaluation records (pinned), G-1's
and G-2's run records named by their registry outcomes (records 15 and 21), and R-1's run records named by its
refinement outcome (refinement-ledger record 3). Each lock and evaluation record must match its sidecar, its own
content digest and the digest its outcome names. A run folder that is not present is reported as such: nothing is
estimated in its place.

Fitting-side values are the fold's in-sample fitting rows (``fitting_paths`` and ``points`` of the lock record); outer
values are the descriptive outer evaluation (32,033 common outer rows) where a configuration was outer-scored. Pass 1
issues NOT SUBSCRIBE, so its fitting subscribers are its leakage; Pass 2 issues SUBSCRIBE, so its subscribers are its
true positives. A fold that is infeasible is shown with its complete candidate (filter+pass1+pass2), as the S2 trace
uses it.

``collect_runs`` copies a run folder's authenticated records into an evidence folder (zero fits): every top-level record
and sidecar, and per node its contract, attempt records, receipts and array outputs (never its pickled objects).

    python -m selective_cascade.corrections.refinement report --out DIR [--frontier pass2_frontier.json]
    python -m selective_cascade.corrections.refinement collect --out DIR [--only G-2|R-1]   their run records"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from feature_research import research_records as records
from .. import contract as K

FOLDS = tuple(str(k) for k in range(5))
CONFIGS = ("GLASS-A0", "G-1", "G-2", "R-1")
COMPLETE = "filter+pass1+pass2"
#: the effective Pass 2 configuration of each configuration (their registrations; R-1's is checked against its own)
EFFECTIVE = {
    "GLASS-A0": dict(filter="GLASS-A0 (Commit 2 locks)", pass2_depth2="PR 47 depth-2 checks; beam 100",
                     min_precision_subscribe=0.2, min_support_pass2=25, min_union_precision_pass2=0.33,
                     min_union_support_pass2=75, min_pass2_rules=2, min_union_npv_pass1=0.957,
                     registration="research_logs/pr48/step2a_glass_a0_v1.json"),
    "G-1": dict(filter="G-1: extended positive certainty cuts", pass2_depth2="PR 47 depth-2 checks; beam 100",
                min_precision_subscribe=0.2, min_support_pass2=25, min_union_precision_pass2=0.33,
                min_union_support_pass2=75, min_pass2_rules=2, min_union_npv_pass1=0.957,
                registration="research_logs/pr48/step4a_glass_g1_v1.json"),
    "G-2": dict(filter="GLASS-A0 (Commit 2 locks)",
                pass2_depth2="depth-3 constraints (support, coverage, precision 0.20-1, rescaled recall) applied to "
                             "depth-2 rules before pruning; beam 100",
                min_precision_subscribe=0.2, min_support_pass2=25, min_union_precision_pass2=0.33,
                min_union_support_pass2=75, min_pass2_rules=2, min_union_npv_pass1=0.957,
                registration="research_logs/pr48/step4a_glass_g2_v1.json"),
    "R-1": dict(filter="GLASS-A0 (Commit 2 locks)",
                pass2_depth2="every structurally valid depth-2 rule with support >= 15 kept (no depth-2 pruning); "
                             "depth-3 beam 100",
                min_precision_subscribe=0.15, min_support_pass2=15, min_union_precision_pass2=0.2,
                min_union_support_pass2=50, min_pass2_rules=1, min_union_npv_pass1=0.95,
                registration="research_logs/pr48/step4a_glass_r1_v1.json"),
}


def require(ok, message: str) -> None:
    K.require(ok, f"R-1 report: {message}")


def _read(root: Path, run_id: str, name: str, expected: Optional[str]) -> Optional[Dict[str, Any]]:
    """An authenticated run record, or None when its folder is not present; a present record that does not
    authenticate, or is not the one its outcome names, is an error."""
    if not (Path(root) / run_id).is_dir():
        return None
    try:
        rec = records.read_run_record(run_id, name, root=root)
    except Exception as exc:
        raise K.ContractError(f"R-1 report: {run_id}/{name}.json does not authenticate ({exc})") from None
    require(expected is None or rec["content_sha256"] == expected,
            f"{run_id}/{name}.json is not the record its outcome names")
    return rec


def _ratio(a, b) -> Optional[float]:
    return None if not b else float(a) / float(b)


def _gates(f: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    g = (f.get("gate_rejections") or {}).get("pass2")
    if not g:
        return None
    by: Dict[str, int] = {}
    for a in (g.get("aggregate") or {}).values():
        for k, v in (a.get("rejected_by") or {}).items():
            by[k] = by.get(k, 0) + int(v)
    return dict(totals=g.get("totals"), rejected_by=by)


def _generation(f: Mapping[str, Any]) -> Optional[List[Dict[str, Any]]]:
    g = f.get("generation")
    if not g:
        return None
    return [dict(depth=d["depth"], parents=d["parents"], considered=d["considered"], accepted=d["accepted"],
                 rejected=d["rejected"], distinct=d["distinct"], beam=d["beam"],
                 meets_union_precision=d.get("meets_union_precision")) for d in g.get("depths", [])]


def fold_summary(f: Mapping[str, Any]) -> Dict[str, Any]:
    """One fold of a lock record: status, the shown candidate's fitting paths and integrated point, rules, gates."""
    cand = f.get("candidate")
    shown = cand or COMPLETE
    paths = (f.get("fitting_paths") or {}).get(shown) or {}
    pt = (f.get("points") or {}).get(shown) or {}
    p1, p2 = paths.get("pass1") or {}, paths.get("pass2") or {}
    rules = f.get("rules") or {}
    r1, r2 = int(p1.get("rows", 0)), int(p2.get("rows", 0))
    s1, s2 = int(p1.get("positives", 0)), int(p2.get("positives", 0))
    return dict(
        status=f.get("status"), candidate=cand, shown=shown if pt else None, reason=f.get("reason"),
        rules=dict(pass1=len(rules.get("pass1") or []), pass2=len(rules.get("pass2") or [])),
        pass2_rules=[" & ".join(f"{c[0]}={c[1]}" for c in r["conditions"]) + f" ({r['support_rows']}/"
                     f"{r['support_positives']})" for r in rules.get("pass2") or []],
        pass1=dict(rows=r1, subscribers=s1, npv=None if not r1 else 1 - s1 / r1),
        pass2=dict(rows=r2, subscribers=s2, precision=_ratio(s2, r2)),
        integrated={k: pt.get(k) for k in ("precision", "npv", "effective_recall", "coverage", "tp", "fp", "fn",
                                           "kept", "feasible")} if pt else None,
        pass2_population=f.get("pass2_population"), gates=_gates(f), generation=_generation(f))


def outer_summary(paths: Mapping[str, Mapping[str, Any]], folds: Optional[Mapping[str, Any]] = None
                  ) -> Dict[str, Any]:
    """Pooled descriptive outer metrics, recomputed from the evaluation's issue paths; per-path counts."""
    t = {k: sum(int(p.get(k, 0)) for p in paths.values()) for k in ("tp", "fp", "tn", "fn", "rows", "positives")}
    issued = t["tp"] + t["fp"] + t["tn"] + t["fn"]
    out = dict(rows=t["rows"], positives=t["positives"], issued=issued, coverage=_ratio(issued, t["rows"]),
               precision=_ratio(t["tp"], t["tp"] + t["fp"]), npv=_ratio(t["tn"], t["tn"] + t["fn"]),
               effective_recall=_ratio(t["tp"], t["positives"]), tp=t["tp"], fp=t["fp"], tn=t["tn"], fn=t["fn"],
               paths={k: {c: p.get(c) for c in ("rows", "positives", "tp", "fp", "tn", "fn", "recovered")}
                      for k, p in paths.items()})
    out["pass1"] = dict(rows=paths.get("pass1", {}).get("rows", 0), subscribers=paths.get("pass1", {}).get("fn", 0),
                        npv=_ratio(paths.get("pass1", {}).get("tn", 0), paths.get("pass1", {}).get("rows", 0)))
    p2 = paths.get("pass2", {})
    out["pass2"] = dict(rows=p2.get("rows", 0), recovered_subscribers=p2.get("tp", 0),
                        precision=_ratio(p2.get("tp", 0), p2.get("tp", 0) + p2.get("fp", 0)))
    if folds:
        out["folds"] = {k: {c: v.get(c) for c in ("coverage", "precision", "npv", "effective_recall")}
                        for k, v in folds.items()}
        cov = [v["coverage"] for v in out["folds"].values() if v.get("coverage") is not None]
        if len(cov) > 1:
            m = sum(cov) / len(cov)
            out["fold_coverage_sd"] = (sum((c - m) ** 2 for c in cov) / (len(cov) - 1)) ** 0.5
    return out


def _fitting_sd(folds: Mapping[str, Mapping[str, Any]], key: str) -> Optional[float]:
    v = [f["integrated"][key] for f in folds.values() if f.get("integrated") and f["integrated"].get(key) is not None]
    if len(v) < 2:
        return None
    m = sum(v) / len(v)
    return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5


def configuration(name: str, *, outcome: Optional[Mapping[str, Any]], locks: Optional[Mapping[str, Any]],
                  evaluation: Optional[Mapping[str, Any]], source: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(name=name, effective=EFFECTIVE[name], source=dict(source), outcome=outcome)
    if locks is None:
        out["fitting"] = None
        out["note"] = "the run folder is not present here: its fitting records are not reported"
        return out
    folds = {k: fold_summary(locks["folds"][k]) for k in FOLDS}
    out["fitting"] = dict(status=locks["status"], folds=folds,
                          totals=dict(pass1_rules=sum(f["rules"]["pass1"] for f in folds.values()),
                                      pass2_rules=sum(f["rules"]["pass2"] for f in folds.values()),
                                      pass2_rows=sum(f["pass2"]["rows"] for f in folds.values()),
                                      pass2_subscribers=sum(f["pass2"]["subscribers"] for f in folds.values()),
                                      folds_with_pass2=sum(f["rules"]["pass2"] > 0 for f in folds.values()),
                                      folds_locked=sum(f["status"] == "locked" for f in folds.values())),
                          stability=dict(coverage_sd=_fitting_sd(folds, "coverage"),
                                         precision_sd=_fitting_sd(folds, "precision")))
    if evaluation is not None:
        if "descriptive" in evaluation and evaluation["descriptive"]:
            d = evaluation["descriptive"]
            out["outer"] = outer_summary(d["paths"], d.get("folds"))
            cands = d.get("candidates") or {}
        else:
            out["outer"] = outer_summary(evaluation["paths"])
            cands = evaluation.get("candidates") or {}
        out["outer"]["status"] = evaluation.get("status")
        out["outer"]["candidates"] = {c: {m: (v.get("pooled") or {}).get(m) for m in
                                          ("coverage", "precision", "npv", "effective_recall", "tp", "fp", "kept")}
                                      for c, v in cands.items()}
    else:
        out["outer"] = None
    return out


def collect(bank: Optional[Path] = None) -> Dict[str, Any]:
    from .. import registry as G
    from . import glass_g1 as G1
    from . import refinement as RF
    bank = Path(bank or K.BANK)
    root = bank / "research_logs/pr48"
    reg = G.Registry(bank=bank)
    chain = reg.verify(inputs=False)
    cfg: Dict[str, Any] = {}
    # GLASS-A0: the pinned Commit 2 records
    ev = records.read_run_record(G1.COMMIT2_RUN, "a0_evaluation", root=root)
    require(ev["content_sha256"] == G1.COMMIT2_EVALUATION, "the Commit 2 GLASS-A0 evaluation is not the accepted one")
    lr = _read(root, G1.COMMIT2_RUN, "a0_locks", ev["binding"]["a0_locks"])
    cfg["GLASS-A0"] = configuration("GLASS-A0", outcome=dict(outcome="Commit 2 evaluation", status=ev["status"]),
                                    locks=lr, evaluation=ev,
                                    source=dict(run_id=G1.COMMIT2_RUN, locks=lr["content_sha256"],
                                                evaluation=ev["content_sha256"]))
    for name, scope, sub, prefix in (("G-1", "glass.iteration1", "step4a_corrections", "g1"),
                                     ("G-2", "glass.iteration2", "step4a_corrections/iteration2", "g2")):
        o = chain.find("iteration_outcome", scope)
        if o is None:
            cfg[name] = dict(name=name, effective=EFFECTIVE[name], outcome=None, note="no outcome recorded")
            continue
        run = o["body"]["detail"].get("run") or {}
        base = root / sub
        locks = _read(base, run["run_id"], f"{prefix}_locks", run["locks"]) if run.get("locks") else None
        evaluation = _read(base, run["run_id"], f"{prefix}_evaluation", run["evaluation"]) if run.get("evaluation") \
            else None
        cfg[name] = configuration(name, outcome=dict(seq=o["seq"], outcome=o["body"]["outcome"],
                                                     disposition=o["body"]["disposition"],
                                                     charged=o["body"]["charged"], s0=o["body"]["detail"].get("s0")),
                                  locks=locks, evaluation=evaluation,
                                  source=dict(registry_record=o["seq"], folder=f"{sub}/{run['run_id']}", **run))
    led = RF.Ledger(registry=reg).verify(inputs=False)
    o = next((r for r in led if r["kind"] == "refinement_outcome"), None)
    if o is None:
        cfg["R-1"] = dict(name="R-1", effective=EFFECTIVE["R-1"], outcome=None,
                          note=f"no R-1 outcome recorded (refinement ledger records: {[r['kind'] for r in led]})")
    else:
        run = o["body"]["detail"].get("run") or {}
        base = root / "step4a_corrections" / RF.ROOT_NAME
        locks = _read(base, run["run_id"], "r1_locks", run["locks"]) if run.get("locks") else None
        evaluation = _read(base, run["run_id"], "r1_evaluation", run["evaluation"]) if run.get("evaluation") else None
        cfg["R-1"] = configuration("R-1", outcome=dict(seq=o["seq"], outcome=o["body"]["outcome"],
                                                       disposition=o["body"]["disposition"],
                                                       charged=o["body"]["charged"], s0=o["body"]["detail"].get("s0")),
                                   locks=locks, evaluation=evaluation,
                                   source=dict(ledger_record=o["seq"],
                                               folder=f"step4a_corrections/{RF.ROOT_NAME}/{run.get('run_id')}", **run))
    r1reg = json.loads((bank / EFFECTIVE["R-1"]["registration"]).read_text(encoding="utf-8"))
    for k, v in r1reg["thresholds"]["changed"].items():
        require(EFFECTIVE["R-1"][k] == v["r1"], f"the report's R-1 {k} is not the registered value")
    return dict(configurations=cfg, registry_records=len(chain.records), refinement_records=len(led),
                estimator_fits=0)


# =========================================================================== rendering
def _f(v, d=3) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{d}f}"
    return str(v)


def markdown(rep: Mapping[str, Any], frontier: Optional[Mapping[str, Any]] = None) -> str:
    c = rep["configurations"]
    L = ["# PR 48 Step 4A: GLASS-A0, G-1, G-2 and R-1 (from sealed records, zero fits)", "",
         "Fitting-side values are in-sample fitting rows; outer values are the descriptive outer evaluation. "
         "A dash marks a value the records do not hold (never estimated).", "",
         "## Effective Pass 2 configuration", "",
         "| | filter | depth-2 Pass 2 search | Pass 2 rule precision / support | Pass 2 union precision / support | "
         "min Pass 2 rules | Pass 1 union NPV |", "|---|---|---|---|---|---|---|"]
    for n in CONFIGS:
        e = EFFECTIVE[n]
        L.append(f"| {n} | {e['filter']} | {e['pass2_depth2']} | {e['min_precision_subscribe']} / "
                 f"{e['min_support_pass2']} | {e['min_union_precision_pass2']} / {e['min_union_support_pass2']} | "
                 f"{e['min_pass2_rules']} | {e['min_union_npv_pass1']} |")
    L += ["", "## Outcomes", "", "| | outcome | disposition | fits | seconds |", "|---|---|---|---|---|"]
    for n in CONFIGS:
        o = (c.get(n) or {}).get("outcome") or {}
        ch = o.get("charged") or {}
        L.append(f"| {n} | {_f(o.get('outcome'))} | {_f(o.get('disposition'))} | {_f(ch.get('fits'))} | "
                 f"{_f(ch.get('seconds'), 1)} |")
    L += ["", "## Fitting side by fold", "",
          "Pass 1 rows/subscribers (leakage) and NPV; Pass 2 rows/subscribers and precision; the shown candidate's "
          "integrated precision, NPV, effective recall and coverage.", "",
          "| config | fold | status | rules P1/P2 | Pass 1 rows/subs | Pass 1 NPV | Pass 2 rows/subs | Pass 2 prec | "
          "precision | NPV | eff. recall | coverage |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in CONFIGS:
        fit = (c.get(n) or {}).get("fitting")
        if not fit:
            L.append(f"| {n} | - | {(c.get(n) or {}).get('note', '-')} | | | | | | | | | |")
            continue
        for k, f in fit["folds"].items():
            i = f["integrated"] or {}
            L.append(f"| {n} | {k} | {f['status']}{' (' + f['candidate'] + ')' if f['candidate'] else ''} | "
                     f"{f['rules']['pass1']}/{f['rules']['pass2']} | {f['pass1']['rows']}/{f['pass1']['subscribers']} | "
                     f"{_f(f['pass1']['npv'])} | {f['pass2']['rows']}/{f['pass2']['subscribers']} | "
                     f"{_f(f['pass2']['precision'])} | {_f(i.get('precision'))} | {_f(i.get('npv'))} | "
                     f"{_f(i.get('effective_recall'))} | {_f(i.get('coverage'))} |")
    L += ["", "## Pass 2 generation and selector gates (where recorded)", "",
          "| config | fold | depth 2 distinct/kept | depth 3 distinct/kept | selector candidates/eligible | selected |",
          "|---|---|---|---|---|---|"]
    for n in CONFIGS:
        fit = (c.get(n) or {}).get("fitting")
        if not fit:
            continue
        for k, f in fit["folds"].items():
            gen = {d["depth"]: d for d in (f.get("generation") or [])}
            g = ((f.get("gates") or {}).get("totals")) or {}
            d2, d3 = gen.get(2), gen.get(3)
            L.append(f"| {n} | {k} | {_f(d2 and d2['distinct'])}/{_f(d2 and d2['beam'])} | "
                     f"{_f(d3 and d3['distinct'])}/{_f(d3 and d3['beam'])} | {_f(g.get('candidates'))}/"
                     f"{_f(g.get('eligible'))} | {'; '.join(f['pass2_rules']) or '-'} |")
    L += ["", "## Outer side (descriptive)", "",
          "| config | status | coverage | precision | NPV | eff. recall | Pass 1 rows/subs | Pass 1 NPV | "
          "Pass 2 rows | Pass 2 recovered | Pass 2 prec | fold coverage SD |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in CONFIGS:
        o = (c.get(n) or {}).get("outer")
        if not o:
            L.append(f"| {n} | not outer-scored | | | | | | | | | | |")
            continue
        L.append(f"| {n} | {o.get('status')} | {_f(o['coverage'])} | {_f(o['precision'])} | {_f(o['npv'])} | "
                 f"{_f(o['effective_recall'])} | {o['pass1']['rows']}/{o['pass1']['subscribers']} | "
                 f"{_f(o['pass1']['npv'])} | {o['pass2']['rows']} | {o['pass2']['recovered_subscribers']} | "
                 f"{_f(o['pass2']['precision'])} | {_f(o.get('fold_coverage_sd'))} |")
    L += ["", "## Outer side by nested candidate (descriptive; every fold, whatever its lock)", "",
          "| config | candidate | coverage | precision | NPV | eff. recall |", "|---|---|---|---|---|---|"]
    for n in CONFIGS:
        o = (c.get(n) or {}).get("outer") or {}
        for cand, v in (o.get("candidates") or {}).items():
            L.append(f"| {n} | {cand} | {_f(v.get('coverage'))} | {_f(v.get('precision'))} | {_f(v.get('npv'))} | "
                     f"{_f(v.get('effective_recall'))} |")
    if frontier:
        L += ["", "## Fitting-side feasibility bounds (exhaustive frontier, zero fits)", "",
              "Over every admissible rule of the depth-3 language on the Commit 2 Pass 2 populations (CBC optima): "
              "the most rows/subscribers a Pass 2 selection can reach under the registered and R-1 obligations.", "",
              "| fold | admissible (d2/d3, registered rule floors) | registered (0.33, 75 rows, 2 rules) | R-1 (0.20, 50 "
              "rows, 1 rule; rule floors 0.15/15) | best union precision at >= 75 rows |", "|---|---|---|---|---|"]
        for k, f in frontier["folds"].items():
            p = f["pass2_population"]
            s, g = p["summary"], p["frontier"]["grid"]
            reg, r1 = g["registered"], g["R-1 (diagnostic obligations)"]
            best = p["frontier"]["max_union_precision_at_registered_support"]
            ad = s["admissible_by_depth"]
            L.append(f"| {k} | {ad.get('2', 0)}/{ad.get('3', 0)} | {reg['status']} | "
                     f"{r1['status']}{'' if r1['status'] != 'optimal' else ' ' + str(r1['rows']) + '/' + str(r1['subscribers'])} | "
                     f"{'-' if not best else _f(best['precision']) + ' (' + str(best['rows']) + ' rows)'} |")
    return "\n".join(L) + "\n"


def write(out: Path, *, frontier: Optional[Path] = None, bank: Optional[Path] = None) -> Dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rep = collect(bank)
    fr = json.loads(Path(frontier).read_text(encoding="utf-8")) if frontier else None
    (out / "pr48_step4a_r1_comparison.json").write_text(json.dumps(rep, indent=1, default=str) + "\n",
                                                        encoding="utf-8", newline="\n")
    (out / "pr48_step4a_r1_comparison.md").write_text(markdown(rep, fr), encoding="utf-8", newline="\n")
    return dict(out=str(out), files=["pr48_step4a_r1_comparison.json", "pr48_step4a_r1_comparison.md"],
                configurations={n: ((rep["configurations"].get(n) or {}).get("outcome") or {}).get("outcome")
                                for n in CONFIGS}, estimator_fits=0)


# =========================================================================== evidence collection (zero fits)
def _run_folders(bank: Path) -> List[Dict[str, Any]]:
    """G-2's run (registry record 21) and R-1's run (refinement record 3, once recorded), with the digests their
    outcomes name."""
    from .. import registry as G
    from . import refinement as RF
    root = bank / "research_logs/pr48/step4a_corrections"
    reg = G.Registry(bank=bank)
    chain = reg.verify(inputs=False)
    out = []
    o = chain.find("iteration_outcome", "glass.iteration2")
    if o is not None and (o["body"]["detail"].get("run") or {}).get("locks"):
        run = o["body"]["detail"]["run"]
        out.append(dict(name="G-2", folder=root / "iteration2" / run["run_id"], locks=("g2_locks", run["locks"]),
                        plan=run["plan"], evaluation=("g2_evaluation", run.get("evaluation"))))
    led = RF.Ledger(registry=reg).verify(inputs=False)
    o = next((r for r in led if r["kind"] == "refinement_outcome"), None)
    if o is not None and (o["body"]["detail"].get("run") or {}).get("locks"):
        run = o["body"]["detail"]["run"]
        out.append(dict(name="R-1", folder=root / RF.ROOT_NAME / run["run_id"], locks=("r1_locks", run["locks"]),
                        plan=run["plan"], evaluation=("r1_evaluation", run.get("evaluation"))))
    return out


def collect_runs(out: Path, *, bank: Optional[Path] = None, only: Optional[str] = None) -> Dict[str, Any]:
    """Copy G-2's (and, once recorded, R-1's) run records into ``out`` after authenticating the plan, the lock record
    and any evaluation against the digests their outcomes name: top-level records and sidecars, and per node the
    contract, attempt records and array outputs (``.npz``); pickled objects (``.joblib``) are left in place. Writes
    a SHA256SUMS per copied run. Zero fits; nothing in the repository is changed."""
    bank = Path(bank or K.BANK)
    out = Path(out)
    require(not str(out.resolve()).startswith(str(bank.resolve())), "evidence is written outside the repository")
    done = {}
    for r in _run_folders(bank):
        if only and r["name"] != only:
            continue
        src = r["folder"]
        if not src.is_dir():
            done[r["name"]] = dict(folder=str(src), present=False)
            continue
        run_id = src.name
        plan = _read(src.parent, run_id, "plan", r["plan"])
        locks = _read(src.parent, run_id, r["locks"][0], r["locks"][1])
        if r["evaluation"][1]:
            _read(src.parent, run_id, r["evaluation"][0], r["evaluation"][1])
        dest = out / f"pr48_{r['name'].lower().replace('-', '')}_run_{run_id}"
        require(not dest.exists(), f"{dest} already exists")
        files = []
        for f in sorted(src.rglob("*")):
            if not f.is_file() or f.suffix == ".joblib":
                continue
            rel = f.relative_to(src)
            if rel.parts[0] == "nodes" and not (f.suffix in (".json", ".npz", ".sha256")):
                continue
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest / rel)
            files.append(rel.as_posix())
        sums = [f"{hashlib.sha256((dest / f).read_bytes()).hexdigest()}  {f}" for f in files]
        (dest / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="ascii")
        folds = {k: dict(status=f.get("status"), candidate=f.get("candidate"), generation=_generation(f),
                         gates=_gates(f), pass2=fold_summary(f)["pass2_rules"]) for k, f in locks["folds"].items()}
        (dest / "fitting_summary.json").write_text(json.dumps(dict(run_id=run_id, plan=plan["content_sha256"],
                                                                   locks=locks["content_sha256"], folds=folds),
                                                              indent=1, default=str) + "\n", encoding="utf-8")
        done[r["name"]] = dict(folder=str(dest), present=True, files=len(files), plan=plan["content_sha256"],
                               locks=locks["content_sha256"])
    return dict(collected=done, estimator_fits=0)
