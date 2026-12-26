"""The final backup against the Commit 5 one: what was added, and that nothing the earlier manifest held was lost or changed.

Commit 5's backup command does the copying and keeps every earlier manifest (``MANIFEST_<digest>.json``); it already covers
whatever Git ignores in the PR 47 and PR 48 stores. This module only compares. ``complete`` needs the backup to stand now
(``closeout.backup.check``), ``reconciled`` needs every file of the accepted Commit 5 manifest to be there with the same
digest. What the backup leaves out on purpose is counted and named: files Git tracks, session locks and caches."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from .. import contract as K
from ..closeout import backup as B
from . import require

#: the manifest of the accepted Commit 5 run (2026-12-25)
COMMIT5_MANIFEST = "fcb6ffe8c63aa1f84ed9d1c5b874747786a472c6d188c929908755a21393850d"


def _manifest(path: Path) -> Dict[str, Any]:
    body = json.loads(path.read_text(encoding="utf-8"))
    require(body.get("kind") == B.MANIFEST_KIND, f"{path.name} is not a store manifest")
    return {e["path"]: e for e in body["files"]}


def earlier(dest: Path, digest: str, also: Iterable[Path] = ()) -> Path:
    """The earlier manifest, by content: still in place, or kept under its digest when a later one took its name. ``also``:
    the folder Commit 5 used, when the final backup went to another one."""
    for folder in (dest, *map(Path, also)):
        for path in (folder / B.MANIFEST, folder / f"MANIFEST_{digest[:12]}.json"):
            if path.is_file() and B._sha(path) == digest:
                return path
    raise K.ContractError(f"completion: the Commit 5 manifest {digest[:12]} is not in {dest}: the backup's history is incomplete")


def excluded(logs: Path) -> Dict[str, int]:
    """Git-ignored files of the two stores that hold no evidence and are not copied."""
    out = subprocess.run(["git", "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--", *B.STORES], cwd=str(logs),
                         capture_output=True)
    require(out.returncode == 0, "git cannot list the stores")
    names = [n for n in out.stdout.decode("utf-8").split("\0") if n and not B._evidence(n)]
    locks = sum(n.endswith("_session.lock") for n in names)
    return dict(session_locks=locks, caches=len(names) - locks)


def reconcile(dest: Path, manifest: str, *, before: str = COMMIT5_MANIFEST, logs: Optional[Path] = None, also: Iterable[Path] = ()
              ) -> Dict[str, Any]:
    """``manifest``: the digest the final backup reported."""
    dest, logs = Path(dest), Path(logs or K.BANK / "research_logs")
    old, state = _manifest(earlier(dest, before, also)), B.check(dest, manifest, logs)
    path = dest / B.MANIFEST
    now = _manifest(path) if path.is_file() else {}
    present = {n for n, e in now.items() if "note" not in e}
    was = {n for n, e in old.items() if "note" not in e}
    added, missing = sorted(present - was), sorted(was - present)
    changed = sorted(n for n in was & present if old[n]["sha256"] != now[n]["sha256"])
    return dict(complete=bool(state["valid"]), reason=state["reason"], reconciled=not missing and not changed, files=len(present),
                bytes=sum(now[n]["bytes"] for n in present), commit5_files=len(was), added=len(added), changed=len(changed),
                missing=len(missing), names=dict(added=added[:50], changed=changed[:50], missing=missing[:50]),
                commit5_manifest=before, manifest_digest=manifest, left_out=excluded(logs),
                tracked_records="not in the backup: Git keeps them, and the review package holds the new ones")
