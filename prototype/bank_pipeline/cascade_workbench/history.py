"""Where experiments are kept: outside the repository, every file written once, and a history that only grows.

    <folder>/EXPERIMENTS.json                 what this folder is, and whether its rows are real (``development``) or synthetic (``fixture``)
    <folder>/attempts/<attempt>/              one folder per attempt, created for it alone
        configuration.json                    the configuration, as ``WorkbenchConfig.export`` writes it
        worker.log                            what the worker printed
        <run>/plan.json                       the start record: specification, steps, confirmation, code and environment
        <run>/worker.json                     what the worker found in effect, and the state of the reproduction gate
        <run>/node_<step>.json                the receipt of a finished step, written last
        <run>/nodes/<step>/                   its outputs, in PR 47's node store
        <run>/end.json                        how the attempt ended. Without it, it is running or was interrupted
    <folder>/history/000001.json, ...         what happened, one file per entry, each with the digest of the entry before it

**Isolation.** Every path is resolved through all links and junctions before it is compared with the protected places (``protected``) and
before anything is written (``Folder``). A name that exists is never opened for writing: files are published by PR 48's ``write_new``, records
by PR 47's stores, and folders are created exclusively. The one file that is opened again is the empty lock file, and only if it is a file of
its own. There is no option to overwrite, delete or reset anything.

**Counting** (``Folder.counts``) follows section 6 of ``documentation/pr49_planning.md``. An attempt without an end is interrupted, unless its
lock says that it still runs. A chain of attempts that continue one another is one execution. Outer labels are entered in the history before
they are read, once per execution, so a crash cannot hide a scoring and a resumed one is not counted twice."""
from __future__ import annotations

import json
import os
import re
import secrets
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from corrected_cascade.store import NodeStore, StateError
from feature_research import research_records as records

from . import manifest as M

ROOT_ENV, PROTECTED_ENV = "CASCADE_WORKBENCH_EXPERIMENTS", "CASCADE_WORKBENCH_PROTECTED"
MARKER, FOLDER, ENTRY = "EXPERIMENTS.json", "pr49.experiments/1", "pr49.history_entry/1"
NOTEBOOKS = "pr39_c6_notebooks"                                      # where ``phase1`` looks for the accepted copies
KINDS = ("development", "fixture")
STARTED, ENDED, SCORED = "attempt started", "attempt ended", "outer scoring"
EVALUATION = "evaluation"                                            # the one step that reads outer labels
COMPLETED, FAILED, INTERRUPTED, RUNNING = "completed", "failed", "interrupted", "running"
#: How long a short entry in the shared history waits for another process to finish its own.
PATIENCE = 60.
#: How long a reader waits for a file that Windows does not let it open, because another process is still giving it its name.
SETTLING = 5.
#: A line of a checksum list: a SHA-256 digest and the file it belongs to.
LISTED = re.compile(r"[0-9a-fA-F]{64}[ \t]+\*?(\S.*)")
#: Windows refuses a path of 260 characters unless long paths are switched on. The files of an experiment need up to this many below its folder.
WINDOWS, BELOW = os.name == "nt", 125


class ExperimentError(RuntimeError):
    """An experiment was refused, or something it relies on is not what it should be. Nothing was overwritten."""


def need(ok: Any, message: str) -> None:
    if not ok:
        raise ExperimentError(message)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _files():
    """PR 48's path and write-once functions."""
    from selective_cascade.closeout import backup
    return backup


def _read(path: Path) -> bytes:
    """A file that another process may have published a moment ago.

    ``write_new`` renames a finished file on Windows. The system opens the file for that and lets go of it only after the new name is visible. In
    between the name is there and the content is complete, but ``open`` fails with ``PermissionError``. So this error alone is waited for, on Windows
    alone, and for ``SETTLING`` seconds at most. Nobody reads a second time because of what the file holds: damage is damage at the first look."""
    end = time.monotonic() + SETTLING
    while True:
        try:
            with open(path, "rb") as fh:
                return fh.read()
        except PermissionError:
            if not (WINDOWS and path.is_file() and time.monotonic() < end):
                raise
            time.sleep(.01)


# =========================================================================== where nothing may be written
def protected(stores: Sequence[Path] = ()) -> Dict[str, str]:
    """Every place an experiment must stay out of, by its resolved path: the repository, the configured artifact stores, the folder of the gate
    results, the accepted copies of the executed notebooks where Commit 2 looks for them, and whatever ``$CASCADE_WORKBENCH_PROTECTED`` names,
    such as backups."""
    from . import gate, phase1, reference as R
    places = [("the repository", M.BANK.parents[1]), *(("an artifact store", s) for s in (*stores, os.environ.get(R.STORE_ENV))),
              ("the results of the reproduction gate", os.environ.get(gate.STATE_ENV) or gate.LOCAL),
              *(("the accepted notebooks", p) for p in (os.environ.get(phase1.NOTEBOOK_ENV), *(
                  p / NOTEBOOKS for p in (M.BANK.parents[2], Path.home() / "projects"))))]
    places += [(f"named in ${PROTECTED_ENV}", p) for p in (os.environ.get(PROTECTED_ENV) or "").split(os.pathsep) if p.strip()]
    return {_files()._real(Path(p).expanduser()): what for what, p in places if p}


def _checkout(folder: Path) -> bool:
    return (folder / "prototype" / "bank_pipeline" / "corrected_cascade").is_dir()


def _holds(folder: Path, below: Path) -> str:
    """What kind of protected folder this is for ``below``, which lies in it, by what it holds. It finds a second checkout, a store or a backup that
    nobody configured."""
    if _checkout(folder):
        return "a checkout of this project"
    if (folder / "research_logs").is_dir() or (folder / "step3b_streams.json").is_file():
        return "an artifact store"
    return _package(folder, below) or ("another experiment folder" if (folder / MARKER).is_file() else "")


def _package(folder: Path, below: Path) -> str:
    """Whether ``below`` would lie in a backup or an evidence package in this folder.

    PR 48's backup writes into its manifest which folder it is. If that is this folder, all of it is the backup, whatever else lies here, and also if
    the files it names are kept in an earlier copy elsewhere.

    Any other file named ``MANIFEST.json`` or ``SHA256SUMS.txt`` proves nothing: every project may have one, and a list can be copied without its
    files. What counts then is a list in the form that a package has (``_lists``), and that files it names are here. The package is, for certain, the
    named files and the folders they lie in. The whole folder belongs to it if at least half of what else is here is named too, so nothing new is
    put between its files. A folder that also holds a checkout of the project is one that somebody works in, and there the named files and their
    folders are all."""
    inside = tuple(map(os.path.normcase, below.relative_to(folder).parts))
    for name, files, at_home in _lists(folder):
        found, first, touched = f"a backup or an evidence package, by its {name}", {}, False
        if at_home:
            return found
        for f in files:
            parts = tuple(map(os.path.normcase, f.split("/")))
            depth = min(len(parts) - 1, len(inside))                 # as deep as both the folder of the file and ``below`` go
            near = depth > 0 and parts[:depth] == inside[:depth]
            if near or not first.get(parts[0]):                      # one file that is really here is enough for each name at the top
                here = (folder / f).is_file()
                first[parts[0]], touched = first.get(parts[0]) or here, touched or near and here
        named = {top for top, here in first.items() if here}
        others = [p for p in folder.iterdir() if os.path.normcase(p.name) not in {
            inside[0], *map(os.path.normcase, (_files().MANIFEST, _files().SUMS))}] if named else []
        whole = named and 2 * sum(os.path.normcase(p.name) in named for p in others) >= len(others) and not any(map(_checkout, others))
        if touched or whole:
            return found
    return ""


def _lists(folder: Path) -> Iterator[Tuple[str, List[str], bool]]:
    """The lists in this folder that have the form of a package's own: the manifest that PR 48's backup writes, and a checksum list, which holds a
    digest and a relative path in every line. Each with the files it names, and whether it says that this folder is the backup. Only the manifest can
    say that, by its destination. A checksum list knows no folder."""
    B = _files()
    for name in (B.MANIFEST, B.SUMS):
        if not (folder / name).is_file():
            continue
        try:
            raw = _read(folder / name)
        except OSError as exc:
            raise ExperimentError(f"{folder / name} cannot be read, so nobody can say whether {folder} is a backup. Name a folder elsewhere: {exc}") from exc
        at_home, text = False, raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", errors="replace")
        if name == B.MANIFEST:
            try:
                body = json.loads(text)
                at_home = body["kind"] == B.MANIFEST_KIND and _is_at(folder, body.get("destination"))
                files = [e["path"] for e in body["files"]] if body["kind"] == B.MANIFEST_KIND else []
            except (ValueError, KeyError, TypeError):                # a damaged list of files does not free the folder of a backup
                files = []
        else:
            lines = [LISTED.fullmatch(line.strip()) for line in text.splitlines() if line.strip()]
            files = [m[1] for m in lines] if all(lines) else []
        files = [f.replace("\\", "/") for f in files if isinstance(f, str)]
        files = [f[2:] if f.startswith("./") else f for f in files]
        if at_home or files and not any(f.startswith("/") or ":" in f or ".." in f.split("/") for f in files):
            yield name, files, at_home


def _is_at(folder: Path, recorded: Any) -> bool:
    """Whether a recorded path is this folder, under whatever name: through a link, another drive letter or another spelling."""
    if not isinstance(recorded, str) or not os.path.isabs(recorded):
        return False
    try:
        return _files()._real(recorded) == _files()._real(folder) or _known_by(Path(recorded)) == (_known_by(folder) or "nothing")
    except (OSError, ValueError):                                    # a name that cannot be one on this system
        return False


def allowed(path: os.PathLike, stores: Sequence[Path] = ()) -> Path:
    """The real location of an experiment folder, or ``ExperimentError``. Both directions are refused: a folder inside a protected place, and
    one that holds a protected place."""
    B, asked = _files(), Path(path).expanduser()
    real = Path(B._resolved(asked))
    said = f"{asked}" + (f", which leads to {real}," if os.path.normcase(str(real)) != os.path.normcase(os.path.abspath(asked)) else "")
    key, there = os.path.normcase(str(real)), {}
    for place, what in protected(stores).items():
        need(not B._inside(key, place), f"{said} is inside {what}. Experiments are kept elsewhere: name a folder of your own")
        need(not B._inside(place, key), f"{said} contains {what}. Name a folder that holds nothing else")
        there[_known_by(Path(place))] = what
    for above in (real, *real.parents):                              # a mounted or shared folder has other names, and the same identity
        what = there.get(_known_by(above) or "nothing")
        need(not what, f"{said} is inside {what} under another name. Experiments are kept elsewhere: name a folder of your own")
    for above in real.parents:
        what = _holds(above, real)
        need(not what, f"{said} is inside {what} ({above}). Experiments are kept elsewhere: name a folder of your own")
    return real


def _known_by(folder: Path) -> Optional[Tuple[int, int]]:
    """The identity the file system gives this folder, whatever path leads to it. None if it is not there or has none."""
    try:
        found = _files()._identity(folder)
    except OSError:
        return None
    return found if found[1] else None


# =========================================================================== one folder of experiments
class Folder:
    """An experiment folder. ``open_folder`` checks and creates it."""

    def __init__(self, path: Path, kind: str, stores: Sequence[Path]):
        self.path, self.kind, self.stores = path, kind, tuple(stores)
        self.attempts_at, self.history_at = path / "attempts", path / "history"

    # ------------------------------------------------------------------------------------------------ writing
    def _own(self, folder: Path) -> Path:
        """``folder``, created if needed, after checking that it really lies in this experiment folder and not behind a link."""
        B = _files()
        need(allowed(self.path, self.stores) == self.path, f"{self.path} leads somewhere else now")
        os.makedirs(folder, exist_ok=True)
        need(not B._is_link(folder) and B._inside(B._real(folder), B._real(self.path)), f"{folder} leads out of the experiment folder through a link")
        return folder

    def new_attempt(self) -> "Attempt":
        """An empty folder that belongs to one attempt. Its name has a random part, because two attempts can start in the same second."""
        above = self._own(self.attempts_at)
        while True:
            at = datetime.now().strftime("%Y%m%d-%H%M%S")
            folder = above / f"{at}-{secrets.token_hex(3)}"
            try:
                folder.mkdir(exist_ok=False)
                return Attempt(self, folder)
            except FileExistsError:
                continue

    @contextmanager
    def alone(self) -> Iterator[Callable[..., Dict[str, Any]]]:
        """While this is held, no other process adds to the history or starts an attempt here. It gives the function that adds an entry. The lock is
        PR 48's, and the system releases it when a process ends, however it ends."""
        folder, end = self._own(self.history_at), time.monotonic() + PATIENCE
        while True:
            try:
                lock = _lock(folder)
                lock.__enter__()
                break
            except StateError:
                need(time.monotonic() < end, f"another process has been writing to {folder} for more than {PATIENCE:.0f} s")
                time.sleep(.05)
        try:
            yield self._add
        finally:
            lock.__exit__(None, None, None)

    def _add(self, kind: str, body: Mapping[str, Any]) -> Dict[str, Any]:
        seen = self.entries()
        entry = dict(format=ENTRY, seq=len(seen) + 1, kind=kind, written=now(), previous=seen[-1]["content_sha256"] if seen else None, **body)
        entry = json.loads(json.dumps(entry, sort_keys=True))
        entry["content_sha256"] = _digest(entry)
        _files().write_new(self.history_at / f"{entry['seq']:06d}.json", _text(entry))
        return entry

    def record(self, kind: str, **body) -> Dict[str, Any]:
        """Add an entry to the history."""
        with self.alone() as add:
            return add(kind, body)

    def score(self, **body) -> Tuple[Dict[str, Any], bool]:
        """Enter a use of outer labels, before they are read. An execution enters each scoring of the same results once: when it is resumed, its own
        entry counts. Results that were made again are scored again, and that is another entry."""
        with self.alone() as add:
            same = ("execution", "configuration", "what", "folds", "results")
            for e in self.entries():
                if e["kind"] == SCORED and all(e[k] == body[k] for k in same):
                    return e, False
            return add(SCORED, body), True

    # ------------------------------------------------------------------------------------------------ reading
    def entries(self) -> List[Dict[str, Any]]:
        """The whole history, after checking that no entry is missing, added or altered."""
        out: List[Dict[str, Any]] = []
        for n, path in enumerate(sorted(self.history_at.glob("*.json")), start=1):
            need(path.name == f"{n:06d}.json", f"the history of {self.path} has a gap or a foreign file at {path.name}. Nothing more is counted")
            try:
                e = json.loads(_read(path))
                ok = (e["format"], e["seq"], e["previous"], e["content_sha256"]) == (
                    ENTRY, n, out[-1]["content_sha256"] if out else None, _digest(e))
            except OSError as exc:
                raise ExperimentError(f"{path.name} in the history of {self.path} cannot be read: {exc}") from exc
            except (ValueError, KeyError, TypeError):
                ok = False
            need(ok, f"{path.name} in the history of {self.path} was altered. Nothing more is counted")
            out.append(e)
        return out

    def attempts(self) -> List["Attempt"]:
        """Every attempt with an authentic start record, oldest first. ``unreadable`` names the folders that have none."""
        found = [Attempt(self, p) for p in sorted(self.attempts_at.glob("*")) if p.is_dir()] if self.attempts_at.is_dir() else []
        return sorted((a for a in found if a.start), key=lambda a: (a.start["began"], a.id))

    def unreadable(self) -> List[str]:
        """Attempts that were stopped before their start record was complete, or whose record was altered. Nothing of them is used."""
        known = {a.id for a in self.attempts()}
        return [e["attempt"] for e in self.entries() if e["kind"] == STARTED and e["attempt"] not in known]

    def attempt(self, name: str) -> "Attempt":
        """The attempt with this ID, or with an ID that starts or ends like this."""
        hits = [a for a in self.attempts() if a.id == name] or [a for a in self.attempts() if name and (a.id.startswith(name) or a.id.endswith(name))]
        need(hits, f"{name!r}: no such attempt in {self.path}")
        need(len(hits) == 1, f"{name!r} fits {len(hits)} attempts: {', '.join(a.id for a in hits[:5])}")
        return hits[0]

    def contract_of(self, step: str) -> Optional[Dict[str, Any]]:
        """The contract of the newest finished result of a step, whatever that contract is. It tells why a result no longer counts."""
        for a in reversed(self.attempts()):
            if a.store.receipt_path(step).is_file():
                try:
                    return a.store.stored_contract(step)["contract"]
                except StateError:                                   # damaged: an older one may still say it
                    continue
        return None

    def counts(self) -> Dict[str, Dict[str, Any]]:
        """The counts of section 6, by arm. They come from the history, so an attempt whose folder is gone stays counted. Nothing is counted if the
        history does not know an attempt or an evaluation that lies here."""
        entries, attempts = self.entries(), self.attempts()
        begun, scored = ({e[of] for e in entries if e["kind"] == kind} for kind, of in ((STARTED, "attempt"), (SCORED, "execution")))
        lost = [a.id for a in attempts if a.id not in begun or (a.evaluated() and a.start["execution"] not in scored)]
        need(not lost, f"the history of {self.path} says nothing of {', '.join(lost[:5])}. Entries are missing. Nothing more is counted")
        ended = {e["attempt"]: e for e in entries if e["kind"] == ENDED}
        open_ = {a.id: dict(state=a.state, **a.tally()) for a in attempts if a.id not in ended}
        return {arm: _count([e for e in entries if e["arm"] == arm], {**open_, **ended}) for arm in M.ARMS}


def _count(entries: Sequence[Mapping[str, Any]], ends: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """An attempt is repeated if it is not the first at its specification and continues none. An execution is resumed if one of its attempts
    continues a failed or interrupted one. Running stage by stage gives one execution with several attempts, and nothing is resumed."""
    started, scored = ([e for e in entries if e["kind"] == kind] for kind in (STARTED, SCORED))
    gone = dict(state=INTERRUPTED, fits={}, unfinished={}, reused={})
    last = {e["attempt"]: ends.get(e["attempt"], gone) for e in started}
    state, seen, repeated, fits, unfinished, reused = {a: e["state"] for a, e in last.items()}, set(), 0, Counter(), Counter(), Counter()
    for e in started:
        repeated += e["continues"] is None and e["specification"] in seen
        seen.add(e["specification"])
        fits.update(last[e["attempt"]]["fits"])
        unfinished.update(last[e["attempt"]]["unfinished"])
        reused.update(last[e["attempt"]]["reused"])
    resumed = {e["execution"] for e in started if state.get(e["continues"]) in (FAILED, INTERRUPTED)}
    return dict(
        configurations=len({e["configuration"] for e in started}), specifications=len(seen), attempts=len(started), repeated=repeated,
        **{s: sum(x == s for x in state.values()) for s in (COMPLETED, FAILED, INTERRUPTED, RUNNING)},
        executions=len({e["execution"] for e in started}), resumed_executions=len(resumed), fits=dict(sorted(fits.items())),
        unfinished_fits=dict(sorted(unfinished.items())), reused_results=dict(sorted(reused.items())), outer_scorings=len(scored),
        K=len({e["configuration"] for e in scored}))


def open_folder(path: Optional[os.PathLike] = None, *, kind: str = "development", stores: Sequence[Path] = (), create: bool = True) -> Folder:
    """The experiment folder at ``path``, else at ``$CASCADE_WORKBENCH_EXPERIMENTS``. A new one must be empty, so nothing is ever written among
    other files. A folder keeps one kind: histories of synthetic rows and of real ones never mix."""
    need(kind in KINDS, f"kind = {kind!r}: unknown. Known: {', '.join(KINDS)}")
    asked = path or os.environ.get(ROOT_ENV)
    need(asked, f"no folder for experiments is set. Name one outside the repository, or set ${ROOT_ENV}")
    real = allowed(asked, stores)
    need(not WINDOWS or len(str(real)) + BELOW < 260, f"{real} is too long a name for a folder of experiments. Windows allows 259 characters for a "
         f"whole path, and results need up to {BELOW} of them. Name a folder nearer to the top of the drive")
    marker, B = real / MARKER, _files()
    others = [] if not real.exists() else [p for p in real.iterdir() if p.suffix != ".partial"] if real.is_dir() else [real]
    if not os.path.lexists(marker):                                  # a .partial file is a marker that is being written, or was cut off
        need(not others, f"{asked} holds other files and is no experiment folder. Name an empty or a new folder")
        need(create, f"{asked} is no experiment folder yet")
        body = dict(format=FOLDER, kind=kind, made=now(), what="Experiments of the cascade workbench. Written once and never edited.")
        try:
            B.write_new(marker, _text(dict(body, content_sha256=_digest(body))))
        except Exception as exc:
            if not marker.is_file():                                 # another process made it at the same moment
                need(not isinstance(exc, OSError), f"{asked} cannot be made or written to: {exc}")
                raise
    try:
        body = json.loads(_read(marker))
        ok = body["format"] == FOLDER and body["content_sha256"] == _digest(body) and not B._is_link(marker)
    except OSError as exc:
        raise ExperimentError(f"{marker} cannot be read: {exc}") from exc
    except (ValueError, KeyError, TypeError):
        ok = False
    need(ok, f"{marker} is damaged, or it was not written by the workbench")
    need(body["kind"] == kind, f"{asked} holds {body['kind']} experiments, and these are {kind} ones. Name another folder")
    return Folder(real, kind, stores)


def _digest(body: Mapping[str, Any]) -> str:
    return records.content_digest(dict(entry={k: v for k, v in body.items() if k != "content_sha256"}))


def _text(body: Mapping[str, Any]) -> bytes:
    return (json.dumps(body, indent=1, sort_keys=True) + "\n").encode("utf-8")


# =========================================================================== PR 48's lock
def _lock(folder: Path):
    """PR 48's session lock on ``folder``. Its file is opened again and again, so it has to be a small file of its own."""
    from selective_cascade.corrections import runs
    path = folder / runs.SESSION_LOCK
    if os.path.lexists(path):
        s = os.lstat(path)
        # it holds one byte for each process that met it empty at the same moment
        need(not _files()._is_link(path) and s.st_nlink == 1 and s.st_size <= 64, f"{path} is another file than the lock it stands for")
    return runs.session(folder)


# =========================================================================== one attempt
class Store(NodeStore):
    """PR 47's node store for the steps of one attempt."""

    def start(self, *, seeds: Mapping[str, int], plan: Mapping[str, Any], code_files=()) -> Path:
        self._run = records.start_run(commit=3, seeds=dict(seeds), root=self.root, run_id=self.run_id, code_files=tuple(code_files),
                                      notebook="cascade_workbench.experiments (PR 49 Commit 3)")
        return records.write_run_record(self._run, "plan", dict(plan))

    def write(self, name: str, body: Mapping[str, Any]) -> Path:
        """One more record of this attempt, once."""
        return records.write_run_record(self._run, name, dict(body))

    def read(self, name: str) -> Optional[Dict[str, Any]]:
        return records.read_run_record(self.run_id, name, root=self.root) if (self.folder / f"{name}.json").is_file() else None


class Attempt:
    """One start of a specification. Everything it says is read from its records, which authenticate themselves."""

    def __init__(self, folder: Folder, path: Path):
        self.home, self.path, self.id = folder, path, path.name
        day, _, rest = path.name.partition("-")
        try:
            self.store: Optional[Store] = Store(path, f"c3_{day}_{rest.partition('-')[0]}")
        except records.RecordError:                                  # a folder of another name is no attempt
            self.store = None
        self._start = None

    @property
    def start(self) -> Optional[Dict[str, Any]]:
        """The start record, or None without an authentic one."""
        if self._start is None and self.store is not None:
            self._start = self.record("plan")
        return self._start

    def record(self, name: str) -> Optional[Dict[str, Any]]:
        """One of its records, or None if it was never written, was cut off or was altered."""
        try:
            return self.store.read(name)
        except (records.RecordError, OSError, ValueError):
            return None

    @property
    def end(self) -> Optional[Dict[str, Any]]:
        """How it ended. A disk that was full, or a crash in the wrong moment, leaves an attempt without that: it counts as interrupted."""
        return self.record("end")

    @property
    def closed(self) -> Path:
        """The file that is there as soon as the attempt has ended."""
        return self.store.folder / "end.json"

    @property
    def state(self) -> str:
        end = self.end
        return end["state"] if end else RUNNING if self.running() else INTERRUPTED

    def lock(self):
        """Held for as long as the attempt runs."""
        return _lock(self.path)

    def running(self) -> bool:
        try:
            with self.lock():
                return False
        except StateError:
            return True

    def finished(self) -> Dict[str, Dict[str, Any]]:
        """The authentic receipts of the steps this attempt finished itself, by contract. A step without one has no result, whatever lies in
        its folder. Whether the outputs still match is checked when they are read."""
        out = {}
        for path in sorted(self.store.folder.glob("node_*.json")):
            receipt = self.record(path.stem)                         # None if it was cut off between the record and its digest
            if receipt:
                out[receipt["contract_sha256"]] = receipt
        return out

    def evaluated(self) -> bool:
        return self.store.receipt_path(EVALUATION).is_file()

    def failures(self) -> Dict[str, Dict[str, Any]]:
        """The steps that ended for a reason of their own: ``why`` in words, and the ``record`` with the evidence. PR 47 never repeats such a step
        by itself. One that was interrupted, or whose worker died, left no such record."""
        out = {}
        for path in sorted(self.store.folder.glob("nodes/*/attempt_*.failed.json")):
            try:
                found = json.loads(path.read_text(encoding="utf-8"))
                out[found["node"]] = dict(why=f"{found['cause'].replace('_', ' ')}: {found['error']}", record=found["record"])
            except (OSError, ValueError, KeyError):                 # cut off while it was written
                continue
        return out

    def unfinished(self) -> Dict[str, Dict[str, int]]:
        """The fits of the steps that have no result, by step. A step that failed has recorded them. For one that was stopped, they are those its
        worker had reported by then."""
        done, failed = {r["node"] for r in self.finished().values()}, self.failures()
        out = {n: f["record"].get("fits", {}) for n, f in failed.items() if n not in done}
        try:
            log = (self.path / "worker.log").read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            log = []
        for line in log:
            try:
                said = json.loads(line)
                if said["event"] == "progress" and said["step"] not in {*done, *failed}:
                    out[said["step"]] = said["fits"]
            except (ValueError, KeyError, TypeError):                # something else that a library printed
                continue
        return {n: dict(f) for n, f in out.items() if f}

    def tally(self) -> Dict[str, Dict[str, int]]:
        """The model fits this attempt made, those among them that led to no result because their step did not finish, and the results it was made
        from, by where they came from."""
        fits, unfinished, given = Counter(), Counter(), (self.start or {}).get("steps", {})
        for made in self.unfinished().values():
            unfinished.update(made)
        fits.update(unfinished)
        read = set()
        for receipt in self.finished().values():
            fits.update(receipt["record"]["fits"])
            read |= {p for p in receipt["record"]["parents"] if given.get(p, {}).get("source", "to do") != "to do"}
        return dict(fits=dict(fits), unfinished=dict(unfinished), reused=dict(Counter(
            "sealed" if given[p]["source"] == "sealed" else "experiments" for p in read)))


class Result(NamedTuple):
    """Where the result of a step is: its store, the contract it was made under, and its receipt."""
    store: NodeStore
    contract: str
    receipt: str
    source: str                                                      # "sealed", or the attempt that made it

    def verify(self, name: str) -> Dict[str, Any]:
        """Its receipt, after hashing every output as it is now."""
        found = self.store.verify(name, self.contract)
        need(found["content_sha256"] == self.receipt, f"{name}: its receipt is not the one this experiment was planned with")
        return found


def earlier(folder: Folder, wanted: Mapping[str, str], first: Sequence[str] = ()) -> Dict[str, List[Tuple[Result, Dict[str, str]]]]:
    """The finished results of earlier attempts for these contracts (step -> contract), with the receipts of the parents each was made from.
    Attempts named in ``first`` come first, then the newest."""
    names, found = {c: n for n, c in wanted.items()}, {n: [] for n in wanted}
    attempts = folder.attempts()
    rank = {a: i for i, a in enumerate(first)}
    for a in sorted(attempts, key=lambda a: (rank.get(a.id, len(rank)), -attempts.index(a))):
        for contract, receipt in a.finished().items():
            if names.get(contract) == receipt["node"]:
                found[receipt["node"]].append((Result(a.store, contract, receipt["content_sha256"], a.id), receipt["record"]["parents"]))
    return found
