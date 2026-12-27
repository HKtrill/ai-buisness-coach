"""Command line of the comparison workbench (run from ``prototype/bank_pipeline``).

    python -m cascade_workbench manifest [--write]       check the published manifest against the sealed records, or publish it
    python -m cascade_workbench list                     every system: role, arm and what it offers
    python -m cascade_workbench show ID                  one entry as JSON
    python -m cascade_workbench verify [ID ...] [--load] [--store DIR] [--out FILE]
                                                         hash every file; with --load, also open every offered reference
    python -m cascade_workbench gate run [glass] [opaque] [--fresh] [--store DIR] [--state DIR]
                                                         reproduce the corrected references with zero fits, in a new process
    python -m cascade_workbench gate status [ARM ...] [--store DIR] [--state DIR] [--out FILE]
                                                         the current state of the gate, and what it permits
    python -m cascade_workbench environment [--write]    this environment against the recorded one; --write publishes the recorded one
    python -m cascade_workbench phase1 [--store DIR] [--notebooks DIR] [--out FILE]
                                                         identity of the accepted Phase 1 reproduction; nothing is executed

Exit codes: 0 everything holds; 1 a check failed or a gate result is stale; 2 nothing failed, but something is missing."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional, Sequence

from . import manifest as M
from . import reference as R


def verify(ids: Sequence[str], stores: R.Stores, opened: bool, say=print) -> Dict[str, Any]:
    """The bytes of every file of these systems, and with ``opened`` every request they offer. A file shared by two entries is reported
    for both. The sealed records are authenticated when the command starts, and again when it ends: a record that changed in between
    fails the whole result."""
    trust = R._trust()
    systems = trust.manifest["systems"]
    unknown = sorted(set(ids) - set(systems))
    M.require(not unknown, f"not in the manifest: {unknown}")
    files, loads = [], []
    for name in ids or systems:
        found = R._verify(trust, name, stores)
        files += found
        states = {s: sum(f["status"] == s for f in found) for s in ("verified", "missing", "failed")}
        say(f"{name:34s} files: " + ", ".join(f"{n} {s}" for s, n in states.items() if n or s == "verified"), flush=True)
        for f in found:
            if f["status"] == "failed":
                say(f"    {f['reason']}")
        for q in R.requests(systems[name]) if opened else ():
            start, line = perf_counter(), dict(reference=name, **q)
            try:
                ref = R._load(trust, name, q["scope"], q["fold"], None, stores)
                line.update(status="loaded", artifacts=len(ref.provenance["artifacts"]),
                            provenance={k: v for k, v in ref.provenance.items() if k != "records"})
            except R.MissingArtifact as exc:
                line.update(status="missing", reason=str(exc))
            except Exception as exc:                                    # one failure never hides the next reference
                line.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
            loads.append(dict(line, seconds=round(perf_counter() - start, 2)))
            where = q["scope"] + ("" if q["fold"] is None else f" fold {q['fold']}")
            say(f"    {where:20s} {line['status']}" + (f": {line['reason']}" if line["status"] == "failed" else ""), flush=True)
    try:
        lost = "" if M.current()["content_sha256"] == trust.manifest["content_sha256"] else "the sealed records changed while this command ran"
    except M.ManifestError as exc:
        lost = str(exc)
    if lost:
        say(f"the records no longer authenticate: {lost}")
    return _result(trust.manifest["content_sha256"], stores, opened, files, loads, lost)


def _state(statuses: Sequence[str]) -> str:
    return "failed" if "failed" in statuses else "incomplete" if "missing" in statuses else "passed"


def _result(manifest: str, stores: R.Stores, opened: bool, files, loads, lost: str) -> Dict[str, Any]:
    """Authentication (bytes) and loading (opened by the existing readers) are stated apart. Files are counted once each."""
    once = {f["path"]: f["status"] for f in files}
    count = lambda states, s: sum(x == s for x in states)
    done = [x["status"] for x in loads]
    authentication = dict(status=_state(list(once.values())), files=len(once), **{
        s: count(once.values(), s) for s in ("verified", "missing", "failed")})
    loading = dict(status=_state(done), offered=len(done), missing=count(done, "missing"), failed=count(done, "failed"),
                   opened_from_artifacts=sum(x["status"] == "loaded" and x["artifacts"] > 0 for x in loads),
                   read_from_records_only=sum(x["status"] == "loaded" and x["artifacts"] == 0 for x in loads)) if opened else dict(
                       status="not requested")
    parts = {authentication["status"], loading["status"]} | ({"failed"} if lost else set())
    return dict(kind="pr49.reference_verification/1", manifest=manifest, store=str(stores.root), records_unchanged=not lost, records=lost or
                "authenticated at the start and at the end", authentication=authentication, loading=loading, files=files, loads=loads,
                status="failed" if "failed" in parts else "missing artifacts" if "incomplete" in parts else "passed",
                note="Identity only: nothing was scored. This is not the reproduction gate.")


def _keep(path: Optional[Path], body: Any) -> None:
    if path:
        with open(path, "x", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(body, indent=1, sort_keys=True) + "\n")


def _gate(a) -> int:
    from . import gate as G
    try:
        arms = a.arms or list(M.ARMS)
        for arm in arms:
            G.folder(arm)
        if a.action == "run":
            return G.run(arms, store=a.store, root=a.state, fresh=a.fresh)
        states = [G.state(arm, stores=R.Stores.find(a.store), root=a.state) for arm in arms]
    except G.GateError as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        return 1
    for s in states:
        print(f"{s['arm']}: {s['state'].upper()}")
        for reason in s["reasons"][:8]:
            print(f"    {reason}")
        print(f"    permits: {', '.join(s['permits'])}")
    if states[0]["process_settings"]:
        print("this process can read the gate. Producing accepted evidence needs a process started with the registered settings")
    _keep(a.out, states)
    return G.exit_code([s["state"] for s in states])


def _environment(a) -> int:
    from . import environment as V
    if a.write:
        ref = V.write(M.sources())
        print(f"published {V.REFERENCE.name} and {V.CONSTRAINTS.name}, content {ref['content_sha256']}")
        return 0
    M.require(V.derive(M.sources())["content_sha256"] == V.reference()["content_sha256"], f"{V.REFERENCE.name} is not what the records state")
    out = V.report()
    print("\n".join(V.lines(out)))
    _keep(a.out, out)
    return 0


def _phase1(a) -> int:
    from . import phase1 as H
    out = H.verify(R.Stores.find(a.store), a.notebooks)
    print(f"Phase 1 identity: {out['status']}. " + ", ".join(f"{n} {s}" for s, n in out["counts"].items()))
    if out["next_step"]:
        print(out["next_step"])
    _keep(a.out, out)
    return dict(verified=0, failed=1).get(out["status"], 2)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cascade_workbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    q = sub.add_parser("manifest", help="check or publish the manifest")
    q.add_argument("--write", action="store_true", help="publish the derived manifest over the tracked copy")
    sub.add_parser("list", help="every system and what it offers")
    q = sub.add_parser("show", help="one entry")
    q.add_argument("id")
    q = sub.add_parser("verify", help="hash the files of the systems, and open them with --load")
    q.add_argument("ids", nargs="*")
    q.add_argument("--load", action="store_true", help="also open every offered reference")
    q.add_argument("--store", type=Path, help=f"the artifact store (default: ${R.STORE_ENV}, else the repository)")
    q.add_argument("--out", type=Path, help="the full result as JSON, a new file")
    q = sub.add_parser("gate", help="the reproduction gate")
    q.add_argument("action", choices=("run", "status"))
    q.add_argument("arms", nargs="*", help="glass, opaque or both (default)")
    q.add_argument("--fresh", action="store_true", help="run every unit again, also those an earlier run finished")
    q.add_argument("--store", type=Path, help=f"the artifact store (default: ${R.STORE_ENV}, else the repository)")
    q.add_argument("--state", type=Path, help="where results are kept (default: $CASCADE_WORKBENCH_STATE, else cascade_workbench/local)")
    q.add_argument("--out", type=Path, help="status: the full states as JSON, a new file")
    q = sub.add_parser("environment", help="this environment against the recorded one")
    q.add_argument("--write", action="store_true", help="publish the reference environment and its constraints file from the sealed records")
    q.add_argument("--out", type=Path, help="the full report as JSON, a new file")
    q = sub.add_parser("phase1", help="identity of the accepted Phase 1 reproduction")
    q.add_argument("--store", type=Path, help=f"the artifact store (default: ${R.STORE_ENV}, else the repository)")
    q.add_argument("--notebooks", type=Path, help="the folder of the four recorded notebook copies")
    q.add_argument("--out", type=Path, help="the full result as JSON, a new file")
    a = ap.parse_args(argv)
    try:
        if getattr(a, "out", None) and a.out.exists():
            raise M.ManifestError(f"{a.out} exists already: a result is never overwritten")
        if a.command in ("gate", "environment", "phase1"):
            return dict(gate=_gate, environment=_environment, phase1=_phase1)[a.command](a)
        if a.command == "manifest":
            body = M.write() if a.write else M.current()
            print(f"{'published' if a.write else 'up to date'}: {len(body['systems'])} systems, content {body['content_sha256']}")
        elif a.command == "list":
            for name, e in M.current()["systems"].items():
                offers = [s for s, c in e["capabilities"].items() if c["available"]]
                print(f"{name:34s} {e['role']:24s} {e['arm']:7s} {', '.join(offers) or 'verification and records only'}")
        elif a.command == "show":
            print(json.dumps(R._entry(R._trust(), a.id), indent=1, ensure_ascii=False))
        else:
            out = verify(a.ids, R.Stores.find(a.store), a.load)
            for part in ("authentication", "loading"):
                print(f"{part}: " + ", ".join(f"{v}" if k == "status" else f"{v} {k.replace('_', ' ')}" for k, v in out[part].items()))
            print(f"result: {out['status']}")
            _keep(a.out, out)
            return dict(passed=0, failed=1).get(out["status"], 2)
    except (M.ManifestError, R.AccessError) as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, R.MissingArtifact) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
