"""Step 4B commands (run from prototype/bank_pipeline). Zero estimator fits; the repository is only read, except that
``report`` writes the one file it is given.

    python -m selective_cascade.model_evidence dependencies [--out FILE]       the dependency map, checked against the
                                                                                tracked records and implementations
    python -m selective_cascade.model_evidence store --out FILE                every PR 47 node against the stream seal
    python -m selective_cascade.model_evidence replay --out DIR                every request replayed in full and the
                                                                                GLASS additive traces, one context at a
                                                                                time (finished contexts are reused)
    python -m selective_cascade.model_evidence errors --out FILE [--traces DIR] [--expect FILE]
                                                                                the GLASS error review
    python -m selective_cascade.model_evidence report --evidence DIR --out FILE.md

Exit status: 0 when the command's checks pass, 1 otherwise."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import dependencies as D

#: The modules whose code decides a replayed context's result (a change makes stored contexts stale).
CODE = ("contributions.py", "dependencies.py", "replay.py", "__main__.py")
#: Meter categories that are estimator, solver or calibration fits: a zero-fit command must record none of them.
FITS = ("lr_fits", "mlp_fits", "glass_fits", "ebm_fits", "xgb_fits", "forests", "cbc_phases", "cbc_solves",
        "calibration_maps", "scalers", "rule_selections")


def _write(path: Path, body: Mapping[str, Any]) -> Dict[str, Any]:
    from corrected_cascade.execution import jsonable
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    data = (json.dumps(jsonable(body), indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return json.loads(data)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _identity(seal: Mapping[str, Any]) -> Dict[str, Any]:
    from upstream_regeneration.records import environment, file_sha256_lf
    here = Path(__file__).resolve().parent
    return dict(seal_content_sha256=seal["content_sha256"], code={f: file_sha256_lf(here / f) for f in CODE},
                environment=environment())


# =========================================================================== replay: one context at a time
def _stored(folder: Path, context: str, identity: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """A finished context's record when it was made by this code, seal and environment and its arrays are intact."""
    path = folder / f"{context}.json"
    if not path.is_file():
        return None
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
        arrays = body["arrays"]
        if body["identity"] == json.loads(json.dumps(identity)) and _sha(folder / arrays["file"]) == arrays["sha256"]:
            return body
    except (OSError, ValueError, KeyError):
        pass
    return None


def replay_context(p, context: str, folder: Path, identity: Mapping[str, Any]) -> Dict[str, Any]:
    """Every request a context scored, replayed in full; for GLASS also its additive traces. Any fit on the way is
    counted into the record (PR 47 ``execution.Meter``). Written atomically: an interrupted context is done again."""
    from corrected_cascade import execution as EX
    from . import contributions as C
    from . import replay as R
    t0, requests, traces, arrays = perf_counter(), {}, {}, {}
    with EX.Meter() as meter:
        for arm in R.ARMS:
            names = p.requests(context, arm)
            if not names:
                continue
            objects = p.producers(context, arm)
            for name in names:
                stored, X = p.request(name)
                requests[name] = R.replay_request(p, name, objects, stored, X)
                if arm == "glass":
                    a, traces[name] = C.request_trace(name, p.seal, objects[0], objects[2], X, stored)
                    arrays.update({f"{name}/{k}": v for k, v in a.items()})
    file = folder / f"{context}.npz"
    tmp = file.with_name(file.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, file)
    return _write(folder / f"{context}.json", dict(context=context, identity=identity, replay=requests, traces=traces,
                                                   fits={c: meter.calls[c] for c in FITS if meter.calls.get(c)},
                                                   arrays=dict(file=file.name, sha256=_sha(file), names=sorted(arrays)),
                                                   seconds=round(perf_counter() - t0, 2)))


def replay_all(p, folder: Path, *, contexts: Sequence[str] = (*D.PAIRS, *D.OUTERS), stored_outer: bool = True
               ) -> Dict[str, Any]:
    """Every context (finished ones reused), then the totals, the coverage and PR 47's stored outer traces."""
    from . import contributions as C
    folder.mkdir(parents=True, exist_ok=True)
    identity, bodies, reused, t0 = _identity(p.seal), {}, [], perf_counter()
    for i, context in enumerate(contexts, start=1):
        body = _stored(folder, context, identity)
        if body is not None:
            reused.append(context)
        else:
            body = replay_context(p, context, folder, identity)
        bodies[context] = body
        ok = all(r["passed"] for r in (*body["replay"].values(), *body["traces"].values()))
        print(f"[{i:2d}/{len(contexts)}] {context}: {len(body['replay'])} requests, "
              f"{'ok' if ok else 'NOT REPRODUCED'}{' (reused)' if context in reused else ''}", flush=True)
    requests = {n: r for b in bodies.values() for n, r in b["replay"].items()}
    records = [r for b in bodies.values() for r in b["traces"].values()]
    against = {}
    if stored_outer:
        saved = C.stored_outer_traces(p.root)
        for k in D.FOLDS:
            name = f"outer_{k}.glass.score_b{k}"
            with np.load(folder / f"outer_{k}.npz", allow_pickle=False) as z:
                mine = {c: z[f"{name}/{c}"] for c in ("rows", "ebm_terms", "lr_features", "ebm_features")}
            against[str(k)] = C.against_stored(k, mine, saved)
    fits = {c: n for c in FITS if (n := sum(b["fits"].get(c, 0) for b in bodies.values()))}
    totals = {}
    for arm in ("glass", "opaque"):
        mine = [r for r in requests.values() if r["arm"] == arm]
        if mine:
            totals[arm] = dict(requests=len(mine), rows=sum(r["rows"] for r in mine), passed=sum(r["passed"] for r in mine),
                               max_abs_diff={c: max(r["max_abs_diff"][c] for r in mine) for c in mine[0]["max_abs_diff"]},
                               mismatches={c: sum(r["mismatches"][c] for r in mine) for c in mine[0]["mismatches"]})
    cover = C.coverage(p.seal, records)
    passed = (not fits and all(r["passed"] for r in requests.values()) and all(r["passed"] for r in records)
              and len(requests) == len(p.requests()) and cover["main_effects"]
              and all(v["passed"] for f in against.values() for v in f.values()))
    return dict(kind="pr48_step4b_replay", identity=identity, contexts=len(bodies), reused=reused, fits=fits,
                replay=totals, failed_requests=sorted(n for n, r in requests.items() if not r["passed"]),
                contributions=C.pooled(records), requests=sorted(records, key=lambda r: r["request"]), coverage=cover,
                stored_outer_traces=against, passed=passed, seconds=round(sum(b["seconds"] for b in bodies.values()), 1),
                archives={c: {k: b["arrays"][k] for k in ("file", "sha256")} for c, b in bodies.items()},
                wall_seconds=round(perf_counter() - t0, 1))


# =========================================================================== comparisons and the CLI
def differences(expected, actual, where: str = "", tolerance: float = 1e-9) -> List[str]:
    """Where two JSON values differ: integers, text and structure exactly, floats within a relative 1e-9."""
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        keys = sorted(set(expected) | set(actual))
        return [d for k in keys for d in ([f"{where}.{k}: only in one"] if (k in expected) != (k in actual)
                                          else differences(expected[k], actual[k], f"{where}.{k}", tolerance))]
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{where}: {len(expected)} items against {len(actual)}"]
        return [d for i, (x, y) in enumerate(zip(expected, actual)) for d in differences(x, y, f"{where}[{i}]", tolerance)]
    if isinstance(expected, float) or isinstance(actual, float):
        same = expected is not None and actual is not None and math.isclose(expected, actual, rel_tol=tolerance,
                                                                             abs_tol=1e-12)
        return [] if same else [f"{where}: {expected} against {actual}"]
    return [] if expected == actual and type(expected) is type(actual) else [f"{where}: {expected} against {actual}"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m selective_cascade.model_evidence")
    sub = ap.add_subparsers(dest="command", required=True)
    q = sub.add_parser("dependencies", help="the dependency map, checked against the tracked records")
    q.add_argument("--out", type=Path)
    q = sub.add_parser("store", help="every PR 47 node receipt and output file against the stream seal")
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("replay", help="full replays of the scoring requests and the GLASS additive traces (resumable)")
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("errors", help="the GLASS error review on the released outer rows")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--traces", type=Path, help="a replay folder: its features must equal those rebuilt from the CSV")
    q.add_argument("--expect", type=Path, help="a review whose numbers must be reproduced")
    q = sub.add_parser("report", help="the verification record, from the JSON files of an evidence folder")
    q.add_argument("--evidence", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    def say(body: Mapping[str, Any]) -> None:
        print(json.dumps(body, indent=1, sort_keys=True), flush=True)
    if a.command == "dependencies":
        s = D.summary()
        if a.out:
            _write(a.out, s)
        say(dict(passed=True, records=s["arrays"]["records"], arrays=s["arrays"]["arrays"], inputs=s["inputs"], fits=0,
                 endpoint_defined=sorted({x["policy"] for x in s["plans"] if x["endpoint"]["defined"]})))
        return 0
    if a.command == "store":
        from . import replay as R
        s = R.node_store(R.Preserved())
        ok = not s["failing"] and s["verified"]["nodes"] == s["sealed_nodes"]
        _write(a.out, dict(s, kind="pr48_step4b_node_store", passed=ok))
        say(dict(passed=ok, sealed_nodes=s["sealed_nodes"], **s["verified"], failing=s["failing"]))
        return 0 if ok else 1
    if a.command == "replay":
        from . import replay as R
        s = replay_all(R.Preserved(), a.out)
        _write(a.out / "replay.json", s)
        say({k: s[k] for k in ("passed", "contexts", "reused", "fits", "replay", "failed_requests", "contributions",
                               "stored_outer_traces", "seconds")})
        return 0 if s["passed"] else 1
    if a.command == "errors":
        from . import error_review as E
        s = _write(a.out, E.run(traces=a.traces))
        diff = differences(json.loads(a.expect.read_text(encoding="utf-8")), s) if a.expect else []
        g = s["policies"][s["reference"]]
        say(dict(passed=not diff, compared=bool(a.expect), differences=diff[:20], fits=s["fits"], rows=s["rows"],
                 classes={c: v["pooled"] for c, v in g["classes"].items()}, axis_tests=g["axes"]["tests"],
                 smallest=g["axes"]["smallest"], supports_contribution_change=g["supports_contribution_change"]))
        return 0 if not diff else 1
    from . import report
    s = report.write(a.evidence, a.out)
    say(s)
    return 0 if s["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
