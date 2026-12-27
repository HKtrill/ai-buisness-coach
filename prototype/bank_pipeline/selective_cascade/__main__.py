"""PR 48 Commit 1: the decision contract's fit-free PR 47 reference comparisons.

    python -m selective_cascade --check            authenticate and recompute; write nothing
    python -m selective_cascade --run              write c1_<id>/reference_comparisons.json (+ .sha256), once
    python -m selective_cascade --verify <run_id>  recompute a written record and require identical content and code

Reads only tracked PR 47 records through their sidecars and content digests. Zero estimator fits; no row-level
archive is read. Run from prototype/bank_pipeline."""
import argparse
import json

from feature_research import research_records as records
from . import contract as K
from . import references as ref

NAME = "reference_comparisons"
FILES = ("selective_cascade/__init__.py", "selective_cascade/__main__.py", "selective_cascade/contract.py",
         "selective_cascade/pin.py", "selective_cascade/references.py",
         "research_logs/pr48/decision_contract_v1.json")


def summary(body) -> dict:
    out = {}
    for arm, a in body["arms"].items():
        m = a["reference"]["metrics"]
        out[arm] = dict(floors=a["constraints"]["final"], reference=a["reference"]["policy"],
                        coverage=round(m["coverage"], 4), precision=round(m["precision"], 4),
                        npv=round(m["npv"], 4), effective_recall=round(m["effective_recall"], 4),
                        selective_risk=round(m["selective_risk"], 4), standalone=a["standalone"]["designated"])
    return out


def run() -> str:
    reg = K.registration()
    body = ref.build(reg)
    rec = records.start_run(commit=1, seeds={}, notebook="selective_cascade/__main__.py", root=K.ROOT,
                            code_files=FILES)
    path = records.write_run_record(rec, NAME, body)
    print(json.dumps(dict(run_id=rec.run_id, path=str(path), summary=summary(body)), indent=1))
    return rec.run_id


def verify(run_id: str) -> None:
    reg = K.registration()
    rec = records.read_run_record(run_id, NAME, root=K.ROOT)
    body = ref.build(reg)
    K.require(records.content_digest(body) == rec["content_sha256"], "recomputed content differs from the record")
    code = records.code_identity(code_files=FILES)["files_sha256_lf"]
    K.require(code == rec["code"]["files_sha256_lf"], "code or registration differs from the recorded identity")
    print(json.dumps(dict(run_id=run_id, verified=True, content_sha256=rec["content_sha256"]), indent=1))


def main():
    p = argparse.ArgumentParser(prog="python -m selective_cascade")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--verify", metavar="RUN_ID")
    args = p.parse_args()
    if args.check:
        body = ref.build(K.registration())
        print(json.dumps(dict(claims=body["claims"], summary=summary(body)), indent=1))
    elif args.run:
        run()
    else:
        verify(args.verify)


if __name__ == "__main__":
    main()
