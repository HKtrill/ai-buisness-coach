"""What the resumable script compares before it trusts a finished stage: three fingerprints of what the stages read.

* ``stores``: every file of the PR 47 and PR 48 stores that Git does not track, by name, size and modification time.
  The outputs of Commits 5 and 6 are left out: their scripts check those by digest.
* ``audited``: the same for everything the preservation audit reads: the PR 43-48 folders, the model folders and the JSON
  files of the evidence folders.
* ``code``: Python and the package versions, and the contents (line endings aside) of every untracked ``.py`` file of the
  project. Tracked files need no fingerprint: a script requires its base commit plus exactly its own patch.

A fingerprint shows whether anything was touched since a stage verified it. It verifies no contents: the stages do that,
and they run again when it changes."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from .. import contract as K
from . import backup

#: what the closing commits write beside their records
OWN_DOCUMENTS = ("step5_operating_policies.md", "step6_final_validation.md")
AUDITED = ("research_logs", "models", "blackbox_pipeline/models", "glass_pipeline/models")


def _own(name: str) -> bool:
    parts = name.split("/")
    return parts[:2] == ["research_logs", "pr48"] and (parts[2].startswith(("c5_", "c6_")) or parts[2] in OWN_DOCUMENTS)


def _digest(files: Mapping[str, Tuple]) -> str:
    return hashlib.sha256("".join("\0".join(map(str, (n, *v))) + "\n" for n, v in sorted(files.items())).encode("utf-8")
                          ).hexdigest()


def _untracked(bank: Path, *args: str) -> list:
    out = subprocess.run(["git", "ls-files", "-z", "--others", "--exclude-standard", "--", *args], cwd=str(bank),
                         capture_output=True)
    backup.require(out.returncode == 0, "git cannot list the untracked files")
    return [n for n in out.stdout.decode("utf-8").split("\0") if n]


def _records(bank: Path, *folders: str) -> Dict[str, Tuple[int, int]]:
    """Files that are neither tracked nor ignored: besides the scripts' own outputs there are none, so any is a change."""
    stats = {n: os.stat(backup._os(bank / n)) for n in _untracked(bank, *folders) if not _own(n) and backup._evidence(n)}
    return {n: (int(s.st_size), int(s.st_mtime_ns)) for n, s in stats.items()}


def _external(folders: Iterable[Path]) -> Dict[str, Tuple[int, int]]:
    """The JSON files of the evidence folders, which the audit may read."""
    found = {}
    for folder in folders:
        backup.require(Path(folder).is_dir(), f"the evidence folder {folder} does not exist")
        for here, _, names in os.walk(folder):
            for n in names:
                if n.lower().endswith(".json"):
                    st = os.stat(backup._os(Path(here) / n))
                    found[str(Path(here) / n)] = (int(st.st_size), int(st.st_mtime_ns))
    return found


def _code(bank: Path) -> str:
    from upstream_regeneration.records import environment
    env = environment()
    files = {n: hashlib.sha256((bank / n).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for n in _untracked(bank, "*.py")}
    body = json.dumps(dict(python=env["python"], packages=env["packages"], files=files), sort_keys=True)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def take(evidence: Iterable[Path] = (), bank: Optional[Path] = None) -> Dict[str, Any]:
    bank = Path(bank or K.BANK)
    stores = backup.sources(bank / "research_logs")
    return dict(kind="pr48.inventory/1", store_files=len(stores), store_bytes=sum(s for s, _ in stores.values()),
                stores=_digest({**stores, **_records(bank, *(f"research_logs/{p}" for p in backup.STORES))}),
                audited=_digest({**backup.ignored(bank, AUDITED), **_records(bank, "research_logs"), **_external(evidence)}),
                code=_code(bank))
