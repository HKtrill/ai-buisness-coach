"""The second copy of the PR 47 and PR 48 stores (``preservation.manifest``, contract 1.1.0).

**What is copied.** The files under ``research_logs/pr47`` and ``research_logs/pr48`` that Git ignores: node stores,
arrays, models, journals. Tracked records are already on GitHub and are not duplicated. Session locks and Python caches
hold no evidence and are left out.

**What is not copied again.** A run folder that an earlier backup already holds in full. ``--search`` names the folders to
look in; a folder counts only when it holds every ignored file of the run, byte for byte. The manifest then points to it.
Files already in the destination are kept, so an interrupted copy resumes.

**What counts as a copy.** Another file. ``Stores.holds_copy`` compares resolved paths and the file identity the system
reports (volume and file number) with every original, so an original reached through a symbolic link, a Windows junction
or a hard link is never a backup, of itself or of another file. A search folder inside the repository is refused, links
are resolved and never walked into, and a destination that leads back to the originals is refused. ``plan``, ``copy`` and
``check`` share these rules (``_setting``).

**Writing.** The originals are opened for reading only, and their sizes and times are compared before and after. No name
that already exists is ever opened for writing. Every file starts as a new file under a random name, created exclusively
(``_temporary``), is read back and compared by SHA-256, and only then gets its name, in one step that fails when the name
is taken (``_publish``). Only that temporary file is removed after a failure; one that a killed process left behind is
reported, never opened or deleted. A file in the destination that differs from its original stops the copy. An earlier
manifest or checksum list of this command is kept under a name with its digest before the new one takes its place; a file
of either name that this command did not write is refused. Nothing is copied unless the disk keeps at least ``RESERVE``
bytes free afterwards.

**Later checks.** ``check`` tells whether a finished backup still stands: the manifest is the recorded one, it covers the
stores as they are now, and every copy is still there. A copy is hashed again only when its size or time has changed.

A copy on the same drive protects against deletion and corruption, not against losing the drive; the summary says which."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

from .. import contract as K

STORES = ("pr47", "pr48")
RESERVE = 5 * 1024 ** 3
MANIFEST, SUMS = "MANIFEST.json", "SHA256SUMS.txt"
MANIFEST_KIND = "pr48.store_backup_manifest/1"
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "$RECYCLE.BIN", "System Volume Information"}


def require(ok, message: str) -> None:
    K.require(ok, f"backup: {message}")


def _os(path: Path) -> str:
    """An absolute path the operating system accepts at any length (Windows limits plain paths to 260 characters)."""
    p = os.path.abspath(path)
    if os.name != "nt" or p.startswith("\\\\?\\"):
        return p
    return "\\\\?\\UNC" + p[1:] if p.startswith("\\\\") else "\\\\?\\" + p


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(_os(path), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =========================================================================== what counts as another file
def _plain(path: str) -> str:
    """A path without the Windows long-path prefix."""
    if path.startswith("\\\\?\\UNC\\"):
        return "\\\\" + path[8:]
    return path[4:] if path.startswith("\\\\?\\") else path


def _resolved(path) -> str:
    """The path with every link and junction followed."""
    return _plain(os.path.realpath(_os(path)))


def _real(path) -> str:
    """The resolved path, comparable on case-insensitive systems."""
    return os.path.normcase(_resolved(path))


def _inside(path: str, folder: str) -> bool:
    """Whether a resolved path is a resolved folder or lies below it."""
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def _is_link(path) -> bool:
    p = _os(path)
    return os.path.islink(p) or getattr(os.path, "isjunction", lambda _: False)(p)


def _identity(path) -> Tuple[int, int]:
    s = os.stat(_os(path))
    return int(s.st_dev), int(s.st_ino)


def independent(copy, original) -> bool:
    """Whether ``copy`` is a file of its own: neither the original's resolved path nor its file identity."""
    a, b = _identity(copy), _identity(original)
    return not (a[1] and a == b) and _real(copy) != _real(original)


@dataclass(frozen=True)
class Stores:
    """The originals: their files (bytes, modification time) and the file identities no copy may have."""

    logs: Path
    repo: Path
    files: Mapping[str, Tuple[int, int]]
    identities: FrozenSet[Tuple[int, int]]

    def holds_copy(self, path, name: str) -> bool:
        """Whether ``path`` is a file of its own, outside the repository, that can stand for the original ``name``."""
        return (independent(path, self.logs / name) and _identity(path) not in self.identities
                and not _inside(_real(path), _real(self.repo)))


# =========================================================================== writing without ever opening an existing name
@contextmanager
def _temporary(folder: Path):
    """A new, open file under a random name in ``folder`` and its path. It is removed again unless it was published."""
    fd, name = tempfile.mkstemp(prefix=".pr48_", suffix=".partial", dir=_os(folder))
    try:
        with os.fdopen(fd, "wb") as fh:
            yield fh, name
    finally:
        if os.path.lexists(name):
            os.unlink(name)


def _publish(tmp: str, path: Path) -> None:
    """Give a finished temporary file its name in one step that fails when the name is taken, whatever holds it."""
    try:
        if os.name == "nt":
            os.rename(tmp, _os(path))                       # Windows refuses an existing name; needs no hard links
        else:
            os.link(tmp, _os(path))                         # POSIX rename would replace; ``_temporary`` drops the old name
    except FileExistsError:
        raise K.ContractError(f"backup: {path} appeared while it was being written; nothing is overwritten") from None
    except OSError:
        if os.name == "nt":
            raise
        require(not os.path.lexists(_os(path)), f"{path} appeared while it was being written; nothing is overwritten")
        os.rename(tmp, _os(path))                           # a POSIX volume without hard links has no single step for it


def _fill(fh, data: bytes) -> None:
    fh.write(data)
    fh.flush()
    os.fsync(fh.fileno())
    fh.close()


def write_new(path: Path, data: bytes) -> None:
    """Write a file whose name must be free."""
    path = Path(path)
    require(not os.path.lexists(_os(path)), f"{path} exists; nothing is overwritten")
    os.makedirs(_os(path.parent), exist_ok=True)
    with _temporary(path.parent) as (fh, tmp):
        _fill(fh, data)
        _publish(tmp, path)


def write_over(path: Path, data: bytes) -> None:
    """Replace a file the caller has recognized as its own. The name moves to a new file: the old file, and anything
    linked to it, keeps its contents."""
    path = Path(path)
    with _temporary(path.parent) as (fh, tmp):
        _fill(fh, data)
        os.replace(tmp, _os(path))


def _evidence(name: str) -> bool:
    parts = name.split("/")
    return not (parts[-1].endswith("_session.lock") or {"__pycache__", ".ipynb_checkpoints"} & set(parts))


def ignored(folder: Path, below: Iterable[str]) -> Dict[str, Tuple[int, int]]:
    """Every Git-ignored evidence file below ``folder``'s given subfolders: relative path -> (bytes, modification time)."""
    out = subprocess.run(["git", "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--", *below],
                         cwd=str(folder), capture_output=True)
    require(out.returncode == 0, "git cannot list the stores: " + out.stderr.decode("utf-8", "replace").strip()[:200])
    names = sorted(n for n in out.stdout.decode("utf-8").split("\0") if n and _evidence(n))
    stats = {n: os.stat(_os(folder / n)) for n in names}
    return {n: (int(s.st_size), int(s.st_mtime_ns)) for n, s in stats.items()}


def sources(logs: Path) -> Dict[str, Tuple[int, int]]:
    """Every ignored evidence file of the two stores, by its path below ``research_logs``."""
    return ignored(logs, STORES)


def _unit(name: str) -> str:
    """The folder a file is backed up with: ``pr47/<run>`` or ``pr48/<run or record folder>``."""
    return "/".join(name.split("/")[:2])


def _units(files: Mapping[str, Tuple[int, int]]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for n in files:
        out.setdefault(_unit(n), []).append(n)
    return out


def _holds(folder: Path, unit: str, names: Iterable[str], stores: Stores) -> bool:
    """Whether ``folder`` has every file of the unit at the same size, each one a file of its own outside the
    repository."""
    for n in names:
        p = folder / n[len(unit) + 1:]
        try:
            if os.stat(_os(p)).st_size != stores.files[n][0] or not stores.holds_copy(p, n):
                return False
        except OSError:
            return False
    return True


def earlier_copies(stores: Stores, search: Iterable[Path], dest: Path) -> Dict[str, List[Path]]:
    """Folders under ``search`` that have a unit's name and hold every one of its files (``_holds``), by resolved path.
    The repository and the destination are never entered, whatever path leads to them, and no link is walked into.
    Contents are compared later, by digest."""
    units, by_name = _units(stores.files), {}
    for u in units:
        by_name.setdefault(u.split("/")[1], []).append(u)
    real_repo, real_dest = _real(stores.repo), _real(dest)
    found: Dict[str, List[Path]] = {}
    for top in search:
        require(not _inside(_real(top), real_repo),
                f"the search folder {top} is inside the repository: the originals cannot be their own backup")
        if _inside(_real(top), real_dest):
            continue                                        # the destination's own files are checked by _destination
        for here, dirs, _ in os.walk(_resolved(top)):
            keep = []
            for d in dirs:
                p = Path(here) / d
                link = _is_link(p)
                real = _real(p) if link else os.path.normcase(str(p))
                if d in SKIP_DIRS or _inside(real, real_repo) or _inside(real, real_dest):
                    continue
                target = Path(_resolved(p)) if link else p
                for u in by_name.get(d, []):
                    if target not in found.get(u, []) and _holds(target, u, units[u], stores):
                        found.setdefault(u, []).append(target)
                if not link:
                    keep.append(d)
            dirs[:] = keep
    return found


def _listed(dest: Path) -> List[Dict[str, Any]]:
    """The files an earlier manifest of this command lists; empty without one. Another program's manifest or checksum
    list is refused, so neither name is ever taken from it."""
    entries: List[Dict[str, Any]] = []
    path, sums = dest / MANIFEST, dest / SUMS
    if os.path.lexists(_os(path)):
        try:
            require(os.path.isfile(_os(path)) and not _is_link(path), "a link or a folder")
            body = json.loads(path.read_text(encoding="utf-8"))
            require(body["kind"] == MANIFEST_KIND, "another kind")
            entries = body["files"]
        except (K.ContractError, KeyError, TypeError, ValueError):
            raise K.ContractError(f"backup: {path} was not written by this command or is damaged; move it away or choose "
                                  "another destination") from None
    if os.path.lexists(_os(sums)):
        ours = os.path.isfile(_os(sums)) and not _is_link(sums) and all(
            re.fullmatch(rf"[0-9a-f]{{64}}  (?:{'|'.join(STORES)})/.+", x)
            for x in sums.read_text(encoding="utf-8", errors="replace").splitlines())
        require(ours, f"{sums} was not written by this command or is damaged; move it away or choose "
                                  "another destination")
    return entries


def _destination(stores: Stores, dest: Path) -> None:
    """Refuse a destination that leads out of itself through a link, or whose files are the originals."""
    real, seen = _real(dest), set()
    for n in stores.files:
        p = dest / n
        if p.parent not in seen:
            seen.add(p.parent)
            require(_inside(_real(p.parent), real), f"{p.parent} leads out of the destination through a link")
        if os.path.lexists(_os(p)):
            require(os.path.isfile(_os(p)) and _inside(_real(p), real) and stores.holds_copy(p, n),
                    f"{p} is not a copy: it is a link to, or the same file as, something else")


def _leftovers(dest: Path) -> List[str]:
    """Temporary files a killed copy left in the destination. They are reported, never opened, reused or deleted."""
    return sorted(os.path.relpath(os.path.join(here, f), dest).replace(os.sep, "/")
                  for here, _, names in os.walk(dest) for f in names if f.endswith(".partial"))


def _existing_parent(path: Path) -> Path:
    p = Path(os.path.abspath(path))
    while not p.exists():
        require(p != p.parent, f"no drive or folder exists above {path}")
        p = p.parent
    return p


def _space(files, units: Iterable[str], logs: Path, dest: Path) -> Dict[str, Any]:
    """Bytes still to copy into ``dest`` for these units, and whether the disk can take them."""
    wanted, todo, held = set(units), 0, 0
    for n, (size, _) in files.items():
        if _unit(n) in wanted:
            p = _os(dest / n)
            if os.path.isfile(p) and os.stat(p).st_size == size:
                held += size
            else:
                todo += size
    parent = _existing_parent(dest)
    free = int(shutil.disk_usage(parent).free)
    return dict(bytes_to_copy=todo, bytes_already_in_destination=held, free_bytes=free, reserve_bytes=RESERVE,
                enough_space=todo == 0 or free - todo >= RESERVE,
                same_drive=os.stat(parent).st_dev == os.stat(logs).st_dev)


def _setting(dest: Path, search: Iterable[Path], logs: Optional[Path]) -> Tuple[Stores, Path, Dict[str, List[Path]]]:
    """The originals, the destination and the earlier copies, under the rules every command shares."""
    bank_logs = K.BANK / "research_logs"
    logs = Path(logs or bank_logs)
    dest, repo = Path(os.path.abspath(dest)), K.BANK.parents[1] if logs == bank_logs else logs
    require(not _inside(_real(dest), _real(repo)), "the destination must be outside the repository")
    files = sources(logs)
    require(files, "no Git-ignored store file was found: the stores are not on this machine")
    stores = Stores(logs, repo, files, frozenset(i for i in (_identity(logs / n) for n in files) if i[1]))
    for s in search:
        require(Path(s).is_dir(), f"the search folder {s} does not exist")
    _destination(stores, dest)
    return stores, dest, earlier_copies(stores, search, dest)


def _summary(files, held: Mapping[str, Path], logs: Path, dest: Path) -> Dict[str, Any]:
    units = _units(files)
    size = {u: sum(files[n][0] for n in ns) for u, ns in units.items()}
    return dict(destination=str(dest), files=len(files), bytes=sum(size.values()),
                stores={s: sum(v for u, v in size.items() if u.startswith(s + "/")) for s in STORES},
                leftover_temporary_files=_leftovers(dest),
                already_backed_up={u: dict(folder=str(f), files=len(units[u]), bytes=size[u]) for u, f in held.items()},
                **_space(files, [u for u in units if u not in held], logs, dest))


def plan(dest: Path, search: Iterable[Path] = (), logs: Optional[Path] = None) -> Dict[str, Any]:
    """What a backup would copy, and whether it fits. Nothing is written; earlier copies are matched by size only."""
    stores, dest, held = _setting(dest, search, logs)
    _listed(dest)
    return dict(kind="pr48.store_backup_plan/1", status="planned",
                **_summary(stores.files, {u: f[0] for u, f in held.items()}, stores.logs, dest))


def _copy_one(src: Path, dst: Path, dest: Path) -> str:
    """Copy through a temporary file; the digest of the bytes read must equal the digest of the copy read back."""
    inside = f"{dst.parent} leads out of the destination through a link"
    require(_inside(_real(dst.parent), _real(dest)), inside)
    os.makedirs(_os(dst.parent), exist_ok=True)
    require(_inside(_real(dst.parent), _real(dest)), inside)
    h = hashlib.sha256()
    with _temporary(dst.parent) as (b, tmp):
        with open(_os(src), "rb") as a:
            times = os.fstat(a.fileno())
            for chunk in iter(lambda: a.read(1 << 20), b""):
                h.update(chunk)
                b.write(chunk)
        b.flush()
        os.fsync(b.fileno())
        b.close()
        digest = h.hexdigest()
        require(_sha(Path(tmp)) == digest, f"{dst.name}: the copy does not read back as its original")
        os.utime(tmp, ns=(times.st_atime_ns, times.st_mtime_ns))
        _publish(tmp, dst)
    return digest


def _record(dest: Path, name: str, data: bytes) -> None:
    """Write the manifest or the checksum list. An earlier one is first kept as ``<name>_<digest>``."""
    path = dest / name
    if not os.path.lexists(_os(path)):
        return write_new(path, data)
    old = path.read_bytes()                                 # recognized as this command's by _listed
    if old != data:
        kept = path.with_name(f"{path.stem}_{hashlib.sha256(old).hexdigest()[:12]}{path.suffix}")
        if not os.path.lexists(_os(kept)):
            write_new(kept, old)
        write_over(path, data)


def copy(dest: Path, search: Iterable[Path] = (), logs: Optional[Path] = None, say=print) -> Dict[str, Any]:
    """The backup: confirm earlier copies by digest, check the space again, copy the rest, write the manifest."""
    stores, dest, held = _setting(dest, search, logs)
    earlier = _listed(dest)
    logs, files = stores.logs, stores.files
    units, digests, kept, rejected = _units(files), {}, {}, []
    for u, folders in held.items():
        mine = {n: _sha(logs / n) for n in units[u]}
        digests.update(mine)
        for folder in folders:
            if all(stores.holds_copy(folder / n[len(u) + 1:], n) and _sha(folder / n[len(u) + 1:]) == d
                   for n, d in mine.items()):
                kept[u] = folder
                say(f"already backed up  {u}  ({len(mine)} files) in {folder}")
                break
            rejected.append(str(folder))
    todo = [u for u in units if u not in kept]
    out = dict(kind="pr48.store_backup/1", rejected_earlier_copies=rejected, **_summary(files, kept, logs, dest))
    if not out["enough_space"]:
        return dict(out, status="not copied: not enough free space")
    copied = reused = 0
    for u in todo:
        for n in units[u]:
            dst = dest / n
            if os.path.isfile(_os(dst)):
                digests[n] = digests.get(n) or _sha(logs / n)
                require(_sha(dst) == digests[n], f"{n}: the destination holds a different file; nothing is overwritten")
                reused += 1
            else:
                digests[n] = _copy_one(logs / n, dst, dest)
                copied += 1
        say(f"copied and verified  {u}  ({len(units[u])} files, {sum(files[n][0] for n in units[u]) / 1e6:,.1f} MB)")
    unchanged = sources(logs) == files
    require(unchanged, "an original changed while it was being copied: run the backup again")
    entries = {}
    for n, (size, mtime) in files.items():
        at = kept[_unit(n)] / n[len(_unit(n)) + 1:] if _unit(n) in kept else dest / n
        require(stores.holds_copy(at, n), f"{at} is an original, not a copy")
        entries[n] = dict(path=n, bytes=size, sha256=digests[n], mtime_ns=mtime, copy=str(at),
                          copy_mtime_ns=int(os.stat(_os(at)).st_mtime_ns))
    for e in earlier:                                      # files an earlier manifest lists and the stores no longer hold
        entries.setdefault(e["path"], dict(e, note="no longer in the store"))
    listed = [entries[n] for n in sorted(entries)]
    dest.mkdir(parents=True, exist_ok=True)
    if listed != earlier:                                  # an unchanged backup keeps its manifest, date included
        body = dict(kind=MANIFEST_KIND, created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    stores=str(logs), destination=str(dest), files=listed)
        _record(dest, MANIFEST, (json.dumps(body, indent=1) + "\n").encode("utf-8"))
    _record(dest, SUMS, "".join(f"{e['sha256']}  {e['path']}\n" for e in listed
                                if e["copy"] == str(dest / e["path"])).encode("utf-8"))
    return dict(out, status="complete", copied_files=copied, reused_files=reused, originals_unchanged=unchanged,
                manifest=str(dest / MANIFEST), manifest_sha256=_sha(dest / MANIFEST),
                free_bytes=int(shutil.disk_usage(dest).free))


def check(dest: Path, manifest_sha256: str, logs: Optional[Path] = None) -> Dict[str, Any]:
    """Whether a finished backup still stands (module docstring). ``valid`` False comes with the reason."""
    dest, path, hashed = Path(os.path.abspath(dest)), Path(os.path.abspath(dest)) / MANIFEST, 0

    def no(reason):
        return dict(kind="pr48.store_backup_check/1", valid=False, reason=reason, hashed_again=hashed)
    try:
        stores, dest, _ = _setting(dest, (), logs)
    except K.ContractError as exc:
        return no(str(exc))
    if not path.is_file():
        return no(f"the manifest {path} is missing")
    if _sha(path) != manifest_sha256:
        return no("the manifest is not the one this backup recorded")
    listed = {e["path"]: e for e in json.loads(path.read_text(encoding="utf-8"))["files"] if "note" not in e}
    files = stores.files
    if set(listed) != set(files):
        return no(f"the stores changed: {len(set(files) - set(listed))} new and {len(set(listed) - set(files))} missing files")
    for n, (size, mtime) in files.items():
        e = listed[n]
        if (e["bytes"], e["mtime_ns"]) != (size, mtime):
            return no(f"{n} changed after it was backed up")
        try:
            at = os.stat(_os(e["copy"]))
        except OSError:
            return no(f"the copy {e['copy']} is missing or its drive is not connected")
        if at.st_size != size or not stores.holds_copy(e["copy"], n):
            return no(f"the copy {e['copy']} is no longer a copy of its original")
        if int(at.st_mtime_ns) != e["copy_mtime_ns"]:
            hashed += 1
            if _sha(Path(e["copy"])) != e["sha256"]:
                return no(f"the copy {e['copy']} was altered")
    return dict(kind="pr48.store_backup_check/1", valid=True, reason=None, files=len(files), hashed_again=hashed)


def _gb(n: int) -> str:
    return f"{n / 1024 ** 3:,.2f} GB" if n >= 1024 ** 3 / 10 else f"{n / 1024 ** 2:,.1f} MB"


def describe(s: Mapping[str, Any]) -> str:
    """The summary as text, sizes first."""
    old = s["already_backed_up"]
    lines = [f"Stores: {s['files']:,} Git-ignored files, {_gb(s['bytes'])} (" + ", ".join(
        f"{k} {_gb(v)}" for k, v in s["stores"].items()) + ")"]
    if old:
        lines += [f"Already backed up: {len(old)} of the run folders, {sum(v['files'] for v in old.values()):,} files"]
        lines += [f"  {u} in {v['folder']}" for u, v in old.items()]
    else:
        lines += ["No earlier backup was found in the search folders"]
    if s["status"] == "complete":
        lines += [f"Backup complete: {s['copied_files']:,} files copied and verified, {s['reused_files']:,} already there",
                  f"Manifest: {s['manifest']}", f"Free space now: {_gb(s['free_bytes'])}"]
    else:
        lines += [f"To copy: {_gb(s['bytes_to_copy'])} into {s['destination']}",
                  f"Free space there: {_gb(s['free_bytes'])} ({_gb(s['reserve_bytes'])} must stay free)",
                  "Space: enough" if s["enough_space"] else "Space: NOT ENOUGH - nothing is copied"]
    if s["leftover_temporary_files"]:
        lines += [f"Left by an interrupted copy, not used and safe to delete: {len(s['leftover_temporary_files'])} "
                  "*.partial files in the destination"]
    if s["same_drive"]:
        lines += ["Note: the destination is on the same drive as the originals. It protects against deletion and "
                  "corruption, not against losing the drive."]
    return "\n".join(lines)
