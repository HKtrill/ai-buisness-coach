"""Commit 5 commands (run from prototype/bank_pipeline). Zero estimator fits.

    python -m selective_cascade.closeout run                 write the record once; with one present, recompute and compare
    python -m selective_cascade.closeout report              render the record as step5_operating_policies.md
    python -m selective_cascade.closeout backup-plan --dest DIR [--search DIR ...]     sizes and free space; copies nothing
    python -m selective_cascade.closeout backup --dest DIR [--search DIR ...]          the second copy of the stores
    python -m selective_cascade.closeout backup-check --dest DIR --manifest SHA256     whether a finished backup stands
    python -m selective_cascade.closeout inventory [--evidence DIR ...]                fingerprints of what the stages read
    python -m selective_cascade.closeout audit-check --output FILE --log FILE --evidence DIR ...
                                                             whether one audit run can be relied on, and what it found

Exit status: 0 when the command succeeds; 1 when it fails, with the reason; 4 when ``backup-plan`` or ``backup`` finds too
little free space; 5 when ``backup-check`` finds that the backup no longer stands."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence


def _backup(a) -> int:
    from . import backup
    backup.require(not (a.out and os.path.lexists(a.out)), f"{a.out} exists; nothing is overwritten")
    out = (backup.plan if a.command == "backup-plan" else backup.copy)(a.dest, a.search)
    if a.out:
        backup.write_new(a.out, (json.dumps(out, indent=1) + "\n").encode("utf-8"))
    print(backup.describe(out))
    return 0 if out["enough_space"] else 4


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m selective_cascade.closeout")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("run", help="the Commit 5 record, written once")
    sub.add_parser("report", help="the record as Markdown")
    q = sub.add_parser("inventory", help="fingerprints of what the stages read")
    q.add_argument("--evidence", type=Path, nargs="*", default=[])
    for name in ("backup-plan", "backup"):
        q = sub.add_parser(name, help="sizes and free space" if name == "backup-plan" else "copy and verify the stores")
        q.add_argument("--dest", type=Path, required=True)
        q.add_argument("--search", type=Path, action="append", default=[], help="a folder that may hold an earlier backup")
        q.add_argument("--out", type=Path, help="write the summary to this new JSON file too")
    q = sub.add_parser("backup-check", help="whether a finished backup still stands")
    q.add_argument("--dest", type=Path, required=True)
    q.add_argument("--manifest", required=True, help="SHA-256 of the manifest the backup wrote")
    q = sub.add_parser("audit-check", help="whether an audit run can be relied on, and what it found")
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--log", type=Path, required=True, help="what the audit printed in the same run")
    q.add_argument("--evidence", type=Path, nargs="*", default=[])
    a = ap.parse_args(argv)
    from .. import contract as K
    try:
        if a.command in ("backup-plan", "backup"):
            return _backup(a)
        if a.command == "run":
            from . import record
            out = record.execute()
        elif a.command == "report":
            from . import report
            out = report.write()
        elif a.command == "inventory":
            from . import inventory
            out = inventory.take(a.evidence)
        elif a.command == "backup-check":
            from . import backup
            out = backup.check(a.dest, a.manifest)
        else:
            from . import audit_check
            out = audit_check.check(a.output, a.log, a.evidence)
    except (K.ContractError, OSError) as exc:                # OSError: a full disk, a drive that went away, a locked file
        print(f"stopped: {exc if isinstance(exc, K.ContractError) else f'{type(exc).__name__}: {exc}'}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=1))
    return 5 if a.command == "backup-check" and not out["valid"] else 0


if __name__ == "__main__":
    sys.exit(main())
