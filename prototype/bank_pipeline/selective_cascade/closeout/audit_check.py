"""Whether one run of the preservation audit can be relied on, and what it found.

The audit is an external tool (``pr48_preservation_audit_r3.py``, version 1.2.0), pinned here by digest. Its contract, read
from its source:

* It exits 0 whenever it completes, **clean or not**. It exits 1 when it stops (wrong folder, a missing evidence folder,
  an output that already exists) or fails.
* It writes its one output at the very end, never over an existing file, and prints that file's SHA-256.

So the exit code says whether it ran, and ``clean`` says what it found. An output file proves neither: one left by an
earlier attempt makes the next attempt exit 1 and stay on disk. ``check`` accepts an output only when it is whole, belongs
to this tool, commit, repository and set of evidence folders, is the file the run printed, and covers every record Git
sees now, the Commit 5 record included.

Findings are never a failure. ``preservation.audit.rule`` (contract 1.1.0) asks for every binding to be present and intact
*or each exception recorded*, so an audit that is not clean returns its exceptions."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .. import contract as K
from .backup import _real

KIND, VERSION = "pr48_step4a_preservation_audit", "1.2.0"
SHA256 = "fdef88d22c192bf1c52dad97d8eb135b0f83313718b9920c887602f78e3ff63e"
PRS = ("pr43", "pr44", "pr45", "pr46", "pr47", "pr48")
KEYS = ("kind", "version", "head", "repository", "script_sha256", "clean", "data", "summary", "detail", "untracked_records",
        "evidence_folders")


def require(ok, message: str) -> None:
    K.require(ok, f"audit check: {message}")


def _git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=str(K.BANK), capture_output=True)
    require(out.returncode == 0, "git failed: " + out.stderr.decode("utf-8", "replace").strip()[:200])
    return out.stdout.decode("utf-8")


def visible() -> Dict[str, List[str]]:
    """The JSON records the audit must have read: every tracked one, and PR 48's new, non-ignored ones."""
    new = {n for n in _git("ls-files", "--others", "--exclude-standard", "--", "research_logs/pr48").splitlines()
           if n.endswith(".json")}
    old = {n for n in _git("ls-files", "--", *(f"research_logs/{p}" for p in PRS)).splitlines() if n.endswith(".json")}
    return dict(untracked=sorted(new), all=sorted(old | new))


def _tallies(detail: Mapping[str, Any]) -> Dict[str, Any]:
    b, a = detail["bindings"], detail["archives"]
    return dict(file_bindings=dict(total=len(b), **{s: sum(x["status"] == s for x in b) for s in ("ok", "mismatch", "missing")}),
                archive_arrays={k: sum(x[k] for x in a) for k in ("arrays", "ok", "mismatch", "missing")},
                unreadable=len(detail["unreadable"]), records=detail["records"])


def check(output: Path, log: Path, evidence: Sequence[Path], *, records: Optional[Mapping[str, Any]] = None
          ) -> Dict[str, Any]:
    """``status`` clean or exceptions, with the exceptions; raises when the output cannot be relied on. ``log`` holds what
    the audit printed in this run."""
    output = Path(output)
    require(output.is_file(), f"the audit wrote no output ({output.name})")
    raw = output.read_bytes()
    try:
        d = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise K.ContractError(f"audit check: {output.name} is not complete JSON ({exc})") from None
    missing = [k for k in KEYS if not isinstance(d, dict) or k not in d]
    require(not missing, f"{output.name} lacks {missing}")
    require((d["kind"], d["version"], d["script_sha256"]) == (KIND, VERSION, SHA256), f"{output.name} was written by another "
            f"tool or version ({d['kind']} {d['version']}, {str(d['script_sha256'])[:12]})")
    require(d["head"] == _git("rev-parse", "HEAD").strip(), f"{output.name} describes another commit ({d['head'][:7]})")
    require(_real(d["repository"]) == _real(K.BANK.parents[1]), f"{output.name} describes another "
            f"repository ({d['repository']})")
    require({_real(e) for e in d["evidence_folders"]} == {_real(e) for e in evidence},
            f"{output.name} used other evidence folders")
    digest = hashlib.sha256(raw).hexdigest()
    printed = re.findall(r'"sha256":\s*"([0-9a-f]{64})"', Path(log).read_text(encoding="utf-8", errors="replace"))
    require(printed == [digest], f"{output.name} is not the file this run printed (stale or altered)")
    seen = records or visible()
    require(set(d["summary"]) == set(d["detail"]) == set(PRS), f"{output.name} does not cover PRs 43-48")
    exceptions, read = [], 0
    for pr in PRS:
        s, t = d["summary"][pr], _tallies(d["detail"][pr])
        same = all(s[g][k] == v for g in ("file_bindings", "archive_arrays") for k, v in t[g].items())
        require(same and s["records"] == t["records"] and s["unreadable"] == t["unreadable"],
                f"{output.name}: {pr}'s summary does not follow from its detail")
        read += s["records"] + s["unreadable"]
        for what, g in (("files", "file_bindings"), ("archive arrays", "archive_arrays")):
            for state in ("missing", "mismatch"):
                if s[g][state]:
                    exceptions.append(f"{pr}: {s[g][state]:,} {what} {state if state == 'missing' else 'altered'}")
        if s["unreadable"]:
            exceptions.append(f"{pr}: {s['unreadable']} records unreadable")
    require(read == len(seen["all"]) and sorted(d["untracked_records"]) == seen["untracked"],
            f"{output.name} read {read} records, but Git shows {len(seen['all'])}: it is older than the current records")
    require(any(re.search(r"/c5_[^/]+/operating_policies\.json$", n) for n in seen["all"]), "no Commit 5 record exists yet")
    if not str(d["data"].get("status", "")).startswith("ok"):
        exceptions.append(f"the CSV is {d['data'].get('status')}")
    require(isinstance(d["clean"], bool) and d["clean"] == (not exceptions), f"{output.name}: 'clean' contradicts its findings")
    return dict(kind="pr48.preservation_audit_check/1", status="clean" if d["clean"] else "exceptions", exceptions=exceptions,
                records=read, output=output.name, sha256=digest)
