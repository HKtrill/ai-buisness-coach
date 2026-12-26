"""Commit 6 commands (run from prototype/bank_pipeline). Zero estimator fits; no command opens a label or a test row.

    python -m selective_cascade.completion comparison                  the registered comparison amendment 1.2.0, checked
    python -m selective_cascade.completion reuse --from DIR --digest SHA --out DIR     take over a finished fitting-side replay
    python -m selective_cascade.completion replay --fitting FILE --out FILE     the replay (``replay.scope``: what starts at raw rows)
    python -m selective_cascade.completion run                         the final record; with one present, recompute and compare
    python -m selective_cascade.completion notebook --out DIR          the evidence notebook in two clean kernels
    python -m selective_cascade.completion suite NAME --out DIR        one regression suite, with its inventory (``regression``)
    python -m selective_cascade.completion diagnose --out DIR          the historical test failures, at Commit 5 and now
    python -m selective_cascade.completion exit --evidence DIR ...     the exit matrix, from what this run found
    python -m selective_cascade.completion report                      the records as step6_final_validation.md
    python -m selective_cascade.completion summary --evidence DIR ...  the final acceptance, after the last records and audit

Two verdicts, kept apart. The exit matrix is a research record: it reads what was found before it was written, so it cannot hold
the tests and the audit of itself. The summary is operational and stays in the run's evidence: it accepts only when the recorded
matrix closes, the tests of the written records ran and passed, and the audit that covers the matrix is clean.

Exit status: 0 when the command succeeds and every requirement it decides holds; 1 when it fails, with the reason; 3 when
``suite``, ``diagnose``, ``exit`` or ``summary`` completes but a requirement is not met, or ``reuse`` finds nothing to take over."""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .. import contract as K
from . import require


def _json(path: Path) -> Dict[str, Any]:
    require(Path(path).is_file(), f"{Path(path).name} is missing: an earlier stage did not finish")
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _audit(a) -> Dict[str, Any]:
    from ..closeout import audit_check
    d = audit_check.check(a.audit, a.audit_log, a.audit_folder)
    return dict(status=d["status"], exceptions=d["exceptions"], records=d["records"], tool=f"revision 3, {audit_check.VERSION}",
                output=d["output"], digest=d["sha256"])


def _evidence(a) -> Dict[str, Any]:
    """What this run found, in the shape ``record.exit_evidence`` reads. The dependency map is only written when every stored
    array has exactly one declaration (``dependencies.summary`` raises otherwise)."""
    from ..closeout.audit_check import visible
    from . import comparison, reconcile, regression
    dep, store = _json(a.evidence / "dependencies.json"), _json(a.evidence / "node_store.json")
    return dict(
        audit=_audit(a), backup=reconcile.reconcile(a.dest, a.manifest, also=a.commit5_backup),
        dependencies=dict(passed=dep["fits"] == 0 and dep["arrays"]["arrays"] > 0, records=dep["arrays"]["records"], bindings=dep["arrays"]["arrays"]),
        node_store=dict(passed=store["passed"], nodes=store["verified"]["nodes"], stored_files=store["verified"]["files"]),
        regression=regression.judge(a.evidence), notebook=_json(a.evidence / "notebook.json"), later_records=comparison.executed(),
        records_expected=len(visible()["all"]))


def _summary(a) -> Dict[str, Any]:
    """The final acceptance and what a reviewer needs to read first. Every check is decided from this run's evidence; the
    recorded exit matrix is one of them and is not changed by the others."""
    from ..closeout.audit_check import visible
    from . import exits, record, regression
    replayed, final, matrix = (record.read(n) for n in (record.REPLAY, record.FINAL, record.EXIT))
    require(matrix is not None, "the exit matrix is not recorded yet")
    e, audit, tests = matrix["evidence_of_the_run"], _audit(a), regression.suite("records", a.evidence)
    required = regression.judge(a.evidence)
    checks = {
        "the recorded exit matrix closes": matrix["pr48_closes"] is True,
        "every required regression suite of this run holds": all(f["holds"] for f in exits._regression(required)),
        "every test of the written records ran and passed": tests["problems"] == [],
        "the audit after the last record is clean and covers it": audit["status"] == "clean" and audit["records"] >= len(visible()["all"])}
    ran = [a.evidence / r for v in (*required["suites"].values(), tests) for r in v["reports"]]
    c = regression.count(ran) if ran else {}
    return dict(
        kind="pr48.final_validation_summary/2", run_id=final["run"]["run_id"], head=final["code"]["head"],
        acceptance=dict(checks=checks, accepted=all(checks.values()), not_met=[n for n, ok in checks.items() if not ok],
                        packaging="decided after this file is written: see the package check beside the evidence zip",
                        decision="the repository owner reviews this and decides"),
        records={n: r["content_sha256"] for n, r in ((record.REPLAY, replayed), (record.FINAL, final), (record.EXIT, matrix))},
        commit5=record.COMMIT5[1], qualifying=final["eligibility"]["qualifying"], kept={
            k: v["kept"] for k, v in final["selection"].items()}, designated=final["eligibility"]["designated_not_trained"],
        full_training_fits=0, estimator_fits=0, replay=dict(
            scope=replayed["scope"], rows=replayed["population"]["rows"], policies={
                p: v["passed"] for p, v in replayed["policies"].items()}, not_replayable=sorted(replayed["unavailable"])),
        comparison_amendment={k: final["comparison_amendment"][k] for k in ("id", "version", "canonical_digest", "owner")},
        tests=dict(
            required_and_final={k: c.get(k) for k in ("distinct", "passed", "failed", "error", "skipped", "invocations", "runs", "skips",
                                                      "failures", "repeated", "missing_checks")},
            required_suites={n: dict(tests=v["tests"], deselected=v.get("deselected"), problems=v["problems"])
                             for n, v in required["suites"].items()},
            final_suite=dict(tests=tests["tests"], problems=tests["problems"]), store_tests=required["store_tests"],
            known_failures=required["known_failures"], diagnostics=required["diagnostics"]),
        notebook=e["notebook"], backup={k: e["backup"][k] for k in ("complete", "reconciled", "files", "commit5_files", "added",
                                                                    "changed", "missing", "manifest_digest")},
        audit_before_the_exit_matrix=e["audit"], final_audit=audit,
        exit_matrix=dict(rows={r["id"]: r["status"] for r in matrix["rows"]}, not_met=matrix["not_met"], pr48_closes=matrix["pr48_closes"]),
        phase2_complete=False)


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .regression import KNOWN, SUITES, diagnose, run
    ap = argparse.ArgumentParser(prog="python -m selective_cascade.completion")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("comparison", help="comparison amendment 1.2.0 against 1.1.0 and the records")
    q = sub.add_parser("replay", help="the replay: raw rows to actions, and archived scores for the standalone comparators")
    q.add_argument("--fitting", type=Path, required=True, help="replay.json of `model_evidence replay`")
    q.add_argument("--out", type=Path, required=True, help="the full result, a new file")
    q.add_argument("--progress", type=Path, help="the diagnostics, one line per unit (default: replay_progress.jsonl beside --out)")
    q = sub.add_parser("reuse", help="take over the finished fitting-side replay of an earlier run, if it is still valid")
    q.add_argument("--from", dest="source", type=Path, required=True, help="the folder `model_evidence replay` wrote")
    q.add_argument("--digest", required=True, help="the SHA-256 the earlier run recorded for its replay.json")
    q.add_argument("--out", type=Path, required=True, help="a new folder")
    sub.add_parser("run", help="the final record")
    q = sub.add_parser("notebook", help="the evidence notebook, executed twice")
    q.add_argument("--out", type=Path, required=True)
    for name in ("exit", "summary"):
        q = sub.add_parser(name, help="the exit matrix" if name == "exit" else "the final validation summary")
        q.add_argument("--evidence", type=Path, required=True, help="this run's evidence folder")
        q.add_argument("--audit", type=Path, required=True)
        q.add_argument("--audit-log", type=Path, required=True)
        q.add_argument("--audit-folder", type=Path, action="append", default=[], help="an evidence folder the audit was given")
        if name == "exit":
            q.add_argument("--dest", type=Path, required=True, help="the backup folder")
            q.add_argument("--manifest", required=True, help="the digest the backup reported")
            q.add_argument("--commit5-backup", type=Path, action="append", default=[], help="the folder Commit 5's backup used, "
                           "if it is another one")
        q.add_argument("--out", type=Path, required=True, help="the full result, a new file")
    q = sub.add_parser("suite", help="one regression suite")
    q.add_argument("name", choices=list(SUITES))
    q.add_argument("--out", type=Path, required=True, help="the evidence folder; both files are new")
    q = sub.add_parser("diagnose", help="the historical test failures, at Commit 5 and now")
    q.add_argument("--out", type=Path, required=True)
    sub.add_parser("report", help="the records as Markdown")
    a = ap.parse_args(argv)
    from . import record
    try:
        if a.command == "comparison":
            from . import comparison
            out = comparison.registration(record.commit5())
        elif a.command == "replay":
            out = record.execute_replay(a.fitting, a.out, a.progress)
        elif a.command == "reuse":
            from . import reuse
            out = reuse.adopt(a.source, a.digest, a.out)
        elif a.command == "run":
            out = record.execute()
        elif a.command == "notebook":
            from . import notebook
            out = notebook.execute(a.out)
            require(out["passed"] and out["deterministic"], "two executions of the notebook gave different outputs")
        elif a.command in ("exit", "summary"):
            from ..closeout.backup import write_new
            out = record.execute_exit(_evidence(a)) if a.command == "exit" else _summary(a)
            write_new(a.out, (json.dumps(out, indent=1, sort_keys=True) + "\n").encode("utf-8"))
            for row in (out.pop("matrix", None) or {}).get("rows", []):
                print(f"  {row['status']:<20} {row['id']}")
                for fact in (f["fact"] for f in row["facts"] if not f["holds"]):
                    print(f"      does not hold: {fact}")
        elif a.command == "suite":
            out = run(a.name, a.out)
        elif a.command == "diagnose":
            out = diagnose(a.out)
        else:
            from . import report
            out = report.write()
    except K.ContractError as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:                                 # PR 47's readers raise their own types; keep the trace for the log
        traceback.print_exc()
        print(f"stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=1, sort_keys=True))
    met = dict(reuse=lambda: out["status"] == "reused", suite=lambda: not out["problems"], exit=lambda: out["pr48_closes"],
               summary=lambda: out["acceptance"]["accepted"], diagnose=lambda: out["complete"] and not out["worse"] and out["base_failures"] == list(KNOWN))
    return 0 if met.get(a.command, lambda: True)() else 3


if __name__ == "__main__":
    sys.exit(main())
