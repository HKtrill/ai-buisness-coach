"""PR 48 Commit 4 local registration (decision contract amendment 1.1.0, ``registration``).

Commit 4 is one Git commit holding Step 4A and Step 4B, made after Step 4B. The registrations that the amendment
requires before dependent execution (the methodology, the comparator implementation, the comparator locks, each
correction hypothesis, the comparator release, the screens, each correction implementation and outcome) are
therefore not commits: they are authenticated write-once records in ``research_logs/pr48/step4a_registry/``,
tracked and committed with Commit 4.

A record (format ``pr48.registration/1``) holds its kind and scope, a random unique identity and a sequence number,
the registering machine's UTC timestamp, the content digest of the previous record (a chain), the base HEAD, branch
and digests of the staged and unstaged differences and of the status listing, the sealed inputs (repository paths
with LF SHA-256), the governing identities, the records it depends on (by content digest), the exposure ledger at
registration, the kind's body and any local arrays by SHA-256. Its ``content_sha256`` is
``research_records.content_digest`` of every other field; its ``.sha256`` sidecar is the digest of its bytes.

Guarantees and limits:

* write-once: each file is created exclusively (hard link from a fully written temporary file), so nothing is
  overwritten or replaced; a second record of a once-only kind and scope is refused;
* verification before execution: ``Registry.verify`` checks every sidecar, content digest, predecessor link,
  sequence number, identity, timestamp order, kind, scope and dependency, and every sealed input against the
  working tree; ``register`` and every dependent workflow stage call it first and stop on any mismatch;
* sealed inputs may change later only through a ``correction_implementation`` record that names them in
  ``modifies``; any other change is reported as unauthorised. New files, new records and documentation edits do
  not invalidate earlier records, because only sealed inputs are compared;
* interruption: a record whose sidecar is missing is completed only if its own content digest verifies; any other
  partial state (an unreadable record, a stray temporary file) fails closed;
* a local timestamp and a local chain prove order and integrity inside the repository, not chronology to a third
  party. Nobody outside this machine witnessed the time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from feature_research import research_records as records

from . import contract as K

FORMAT = "pr48.registration/1"
FOLDER = "step4a_registry"
ARRAY_FOLDER = "arrays"
ARMS = ("glass", "opaque")
PROTOTYPES = ("GLASS-A0", "OPAQUE-B0", "OPAQUE-A0")
_ITER = r"(glass|opaque)\.iteration[12]"
#: kind -> (scope pattern or None, once-only, dependency templates: kind or kind:scope, '{scope}' / '{arm}' filled in)
KINDS: Dict[str, Tuple[Optional[str], bool, Tuple[str, ...]]] = {
    "methodology": (None, True, ()),
    "comparator_implementation": (None, True, ("methodology",)),
    "comparator_locks": (r"glass|opaque", True, ("comparator_implementation",)),
    "hypothesis": (_ITER, True, ("comparator_locks:glass", "comparator_locks:opaque")),
    "exposure": (r"[a-z0-9_.\-]+", False, ("methodology",)),
    "comparator_release": (None, True, ("comparator_locks:glass", "comparator_locks:opaque",
                                        "hypothesis:glass.iteration1", "hypothesis:opaque.iteration1")),
    "screens": (r"GLASS-A0|OPAQUE-B0|OPAQUE-A0", True, ("comparator_implementation",)),
    "implementation_revision": (r"r[1-9][0-9]*", True, ("comparator_implementation",)),
    "correction_implementation": (_ITER, True, ("hypothesis:{scope}",)),
    "iteration_outcome": (_ITER, True, ("correction_implementation:{scope}",)),
    "second_iteration": (r"glass|opaque", True, ("iteration_outcome:{arm}.iteration1",)),
}
#: kinds whose records list outer results they released or read (the exposure ledger, amendment exposure_ledger)
EXPOSING = ("exposure", "comparator_release", "iteration_outcome")
#: the kinds that may re-seal an input sealed earlier, and only the paths their body lists in ``modifies``; an
#: implementation revision only files first sealed by the comparator implementation (never a methodology file)
MAY_SUPERSEDE = ("correction_implementation", "implementation_revision")
REVISABLE_BY = dict(implementation_revision=("comparator_implementation", "implementation_revision"),
                    correction_implementation=tuple(KINDS))
_NAME = re.compile(r"^(\d{4})_([a-z_]+?)(?:__([a-z0-9_]+))?\.json$")
_ID = re.compile(r"^[0-9a-f]{32}$")
PACKAGES = ("numpy", "pandas", "scikit-learn", "xgboost", "PuLP", "scipy", "interpret")


class RegistryError(K.ContractError):
    """Any registration, verification or tamper failure: dependent steps stop."""


def require(ok, message: str) -> None:
    if not ok:
        raise RegistryError(f"registry: {message}")


def default_root() -> Path:
    return K.ROOT / FOLDER


def _slug(scope: Optional[str]) -> str:
    return "" if scope is None else "__" + re.sub(r"[^a-z0-9]+", "_", scope.lower()).strip("_")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _strict(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _refuse_constant(name):
    raise RegistryError(f"registry: non-finite JSON value {name}")


def parse(data: bytes) -> Dict[str, Any]:
    return json.loads(data.decode("utf-8"), object_pairs_hook=_strict, parse_constant=_refuse_constant)


def digest_of(record: Mapping[str, Any]) -> str:
    """The content digest: every field but ``format`` and ``content_sha256`` (``research_records`` convention)."""
    return records.content_digest({k: v for k, v in record.items() if k not in ("format", "content_sha256")})


def text_of(record: Mapping[str, Any]) -> bytes:
    return records._text(record)


def file_sha256_lf(path: Path) -> str:
    from upstream_regeneration.records import file_sha256_lf as lf
    return lf(path)


def array_digest(a) -> str:
    from feature_research.stage4_nested import _array_digest
    return _array_digest(np.asarray(a))


def array_meta(arrays: Mapping[str, np.ndarray]) -> Dict[str, Dict[str, Any]]:
    """Per array: its digest (dtype, shape, row order and values: ``stage4_nested._array_digest``), dtype and shape."""
    return {k: dict(sha256=array_digest(v), dtype=np.asarray(v).dtype.str, shape=list(np.asarray(v).shape))
            for k, v in sorted(arrays.items())}


def same_arrays(record: Mapping[str, Any], local: Mapping[str, np.ndarray], rebuilt: Mapping[str, np.ndarray]
                ) -> Dict[str, Any]:
    """Rebuilt arrays against a record's sealed identities and its verified local arrays: the same names, and per
    array the same digest, dtype, shape and values (element by element, in row order)."""
    sealed = (record.get("arrays") or {}).get("arrays") or {}
    meta = array_meta(rebuilt)
    names = sorted(meta) == sorted(sealed) == sorted(local)
    bad = sorted(k for k in set(meta) | set(sealed)
                 if meta.get(k) != sealed.get(k) or k not in local or
                 not (np.asarray(local[k]).dtype == np.asarray(rebuilt.get(k)).dtype and
                      np.array_equal(np.asarray(local[k]), np.asarray(rebuilt.get(k)))))
    return dict(names=names, differing=bad, ok=bool(names and not bad))


def _git(args: Sequence[str], cwd: Path) -> bytes:
    try:
        out = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RegistryError(f"registry: git {' '.join(args)} failed: {exc}") from None
    require(out.returncode == 0, f"git {' '.join(args)} failed: {out.stderr.decode('utf-8', 'replace').strip()}")
    return out.stdout


def git_state(bank: Path) -> Dict[str, Any]:
    """Read-only Git facts at registration: HEAD, branch and digests of the staged and unstaged differences and of
    the status listing (untracked files included, ignored files excluded)."""
    sha = lambda b: hashlib.sha256(b).hexdigest()                                    # noqa: E731
    return dict(head=_git(["rev-parse", "HEAD"], bank).decode().strip(),
                branch=_git(["rev-parse", "--abbrev-ref", "HEAD"], bank).decode().strip(),
                staged_diff_sha256=sha(_git(["diff", "--cached", "--binary", "--full-index", "--no-color"], bank)),
                unstaged_diff_sha256=sha(_git(["diff", "--binary", "--full-index", "--no-color"], bank)),
                status_sha256=sha(_git(["status", "--porcelain=v1", "-z", "--untracked-files=all"], bank)))


def software() -> Dict[str, Any]:
    from importlib import metadata
    pk = {}
    for name in PACKAGES:
        try:
            pk[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pk[name] = None
    return dict(python=sys.version.split()[0], platform=platform.platform(), packages=pk)


def _create_exclusive(path: Path, data: bytes) -> None:
    """Create ``path`` with ``data`` exactly once: write a temporary file completely, then hard-link it into place
    (atomic and refused if ``path`` exists); where hard links are unsupported, an exclusive create."""
    tmp = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    with open(tmp, "xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise RegistryError(f"registry: {path.name} exists: records are written once and never replaced") \
                from None
        except OSError:
            try:
                with open(path, "xb") as fh:
                    fh.write(data)
                    fh.flush()
                    os.fsync(fh.fileno())
            except FileExistsError:
                raise RegistryError(f"registry: {path.name} exists: records are written once and never "
                                    "replaced") from None
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


# =========================================================================== the chain
class Chain:
    """A verified chain: records in sequence, indexed by (kind, scope)."""

    def __init__(self, items: List[Tuple[Path, Dict[str, Any]]], report: Dict[str, Any]):
        self.items, self.report = items, report
        self.records = [r for _, r in items]

    def find(self, kind: str, scope: Optional[str] = None) -> Optional[Dict[str, Any]]:
        got = [r for r in self.records if r["kind"] == kind and r["scope"] == scope]
        return got[-1] if got else None

    def all(self, kind: str) -> List[Dict[str, Any]]:
        return [r for r in self.records if r["kind"] == kind]

    def path_of(self, record: Mapping[str, Any]) -> Path:
        return next(p for p, r in self.items if r["content_sha256"] == record["content_sha256"])

    def head(self) -> Optional[Dict[str, Any]]:
        return self.records[-1] if self.records else None

    def exposures(self) -> List[Dict[str, Any]]:
        return [dict(seq=r["seq"], kind=r["kind"], scope=r["scope"], content_sha256=r["content_sha256"],
                     what=(r["body"].get("exposure") or {}).get("what"))
                for r in self.records if r["kind"] in EXPOSING and (r["body"].get("exposure") or {}).get("what")]

    def sealed(self) -> Dict[str, Tuple[str, int]]:
        """The current expected LF digest of every sealed input and the sequence number that set it."""
        out: Dict[str, Tuple[str, int]] = {}
        for r in self.records:
            for p, d in r["inputs"].items():
                out[p] = (d, r["seq"])
        return out


def _dependencies(kind: str, scope: Optional[str]) -> List[Tuple[str, Optional[str]]]:
    arm = scope.split(".")[0] if scope else None
    out = []
    for t in KINDS[kind][2]:
        t = t.replace("{scope}", scope or "").replace("{arm}", arm or "")
        k, _, s = t.partition(":")
        out.append((k, s or None))
    return out


def _may_reseal(kind: str, body: Mapping[str, Any], path: str, sealed_by: str) -> bool:
    return (kind in MAY_SUPERSEDE and path in (body.get("modifies") or []) and sealed_by in REVISABLE_BY[kind])


def _check_kind_scope(kind: str, scope: Optional[str]) -> None:
    require(kind in KINDS, f"unknown record kind {kind!r}")
    pattern = KINDS[kind][0]
    if pattern is None:
        require(scope is None, f"{kind}: takes no scope")
    else:
        require(isinstance(scope, str) and re.fullmatch(pattern, scope) is not None,
                f"{kind}: scope {scope!r} does not match {pattern}")


class Registry:
    """The registry folder. ``clock`` and ``ids`` can be replaced in tests; ``git`` returns the Git facts (tests
    pass a fixed function when the folder is outside a repository)."""

    def __init__(self, root: Optional[Path] = None, *, bank: Optional[Path] = None,
                 clock: Callable[[], str] = utc_now, ids: Callable[[], str] = lambda: uuid.uuid4().hex,
                 git: Optional[Callable[[Path], Dict[str, Any]]] = None):
        self.root = Path(root or default_root())
        self.bank = Path(bank or K.BANK)
        self.clock, self.ids, self.git = clock, ids, git or git_state

    # ------------------------------------------------------------------ reading and verification
    def _files(self) -> Tuple[List[Tuple[int, Path]], List[str]]:
        problems, found = [], []
        if not self.root.is_dir():
            return found, problems
        for p in sorted(self.root.iterdir()):
            if p.is_dir():
                require(p.name == ARRAY_FOLDER, f"unexpected folder {p.name} in the registry")
                continue
            if p.name.startswith(".") and ".tmp-" in p.name:
                problems.append(f"{p.name}: an interrupted write left a temporary file (inspect, then delete it)")
                continue
            if p.name.endswith(".json.sha256"):
                if not p.with_name(p.name[:-len(".sha256")]).is_file():
                    problems.append(f"{p.name}: a sidecar without its record")
                continue
            m = _NAME.match(p.name)
            if not m:
                problems.append(f"{p.name}: not a registry file name")
                continue
            found.append((int(m.group(1)), p))
        return found, problems

    def verify(self, *, inputs: bool = True, arrays: bool = False, repair: bool = False) -> Chain:
        """The verified chain (see the module docstring). ``repair`` completes a missing sidecar of a record whose
        own content digest verifies (an interrupted write); nothing else is ever written."""
        found, problems = self._files()
        require(not problems, "; ".join(problems))
        seqs = [s for s, _ in found]
        require(seqs == list(range(1, len(seqs) + 1)), f"record sequence numbers are not 1..{len(seqs)}: {seqs}")
        items: List[Tuple[Path, Dict[str, Any]]] = []
        seen_ids, completed = set(), []
        for seq, path in found:
            data = path.read_bytes()
            side = path.with_name(path.name + ".sha256")
            try:
                rec = parse(data)
            except (ValueError, UnicodeDecodeError) as exc:
                raise RegistryError(f"registry: {path.name} is not a readable record ({exc}); an interrupted or "
                                    "damaged write fails closed") from None
            require(isinstance(rec, dict) and rec.get("format") == FORMAT, f"{path.name}: not a {FORMAT} record")
            require(digest_of(rec) == rec.get("content_sha256"), f"{path.name}: content digest does not match")
            if not side.is_file():
                require(repair, f"{path.name}: the sidecar is missing (rerun with repair to complete it: the "
                                "record's own content digest verifies)")
                _create_exclusive(side, (hashlib.sha256(data).hexdigest() + "\n").encode("ascii"))
                completed.append(path.name)
            require(side.read_text(encoding="ascii").strip() == hashlib.sha256(data).hexdigest(),
                    f"{path.name}: bytes differ from the .sha256 sidecar")
            require(text_of(rec) == data, f"{path.name}: not in canonical form")
            require(rec["seq"] == seq, f"{path.name}: sequence {rec['seq']} differs from its file name")
            _check_kind_scope(rec["kind"], rec["scope"])
            m = _NAME.match(path.name)
            require(m.group(2) == rec["kind"] and (m.group(3) or "") == _slug(rec["scope"])[2:],
                    f"{path.name}: the file name does not match kind {rec['kind']} and scope {rec['scope']}")
            require(isinstance(rec.get("id"), str) and _ID.match(rec["id"]) and rec["id"] not in seen_ids,
                    f"{path.name}: identity missing or repeated")
            seen_ids.add(rec["id"])
            prev = items[-1][1] if items else None
            require(rec["previous"] == (prev["content_sha256"] if prev else None),
                    f"{path.name}: the previous-record link is broken")
            if prev is not None:
                require(rec["created_utc"] >= prev["created_utc"], f"{path.name}: timestamp before its predecessor")
            if KINDS[rec["kind"]][1]:
                require(not any(r["kind"] == rec["kind"] and r["scope"] == rec["scope"] for _, r in items),
                        f"{path.name}: a second {rec['kind']} record for scope {rec['scope']}")
            if rec["kind"] != "methodology":
                require(items and items[0][1]["kind"] == "methodology", f"{path.name}: the chain must start with "
                                                                      "the methodology record")
            else:
                require(seq == 1, "the methodology record must be the first record")
            want = _dependencies(rec["kind"], rec["scope"])
            got = {(d["kind"], d["scope"]): d["content_sha256"] for d in rec["requires"]}
            for k, s in want:
                dep = next((r for _, r in items if r["kind"] == k and r["scope"] == s), None)
                require(dep is not None, f"{path.name}: requires {k}{':' + s if s else ''}, absent before it")
                require(got.get((k, s)) == dep["content_sha256"], f"{path.name}: dependency {k} digest differs")
            prior = {}
            for _, r in items:
                for p, d in r["inputs"].items():
                    prior[p] = (d, r["kind"])
            for p, d in rec["inputs"].items():
                if p in prior and prior[p][0] != d:
                    require(_may_reseal(rec["kind"], rec["body"], p, prior[p][1]),
                            f"{path.name}: re-seals {p} with a different digest without authority")
            items.append((path, rec))
        chain = Chain(items, dict(records=len(items), completed_sidecars=completed))
        if inputs:
            chain.report["inputs"] = self.check_inputs(chain)
        if arrays:
            chain.report["arrays"] = {r["seq"]: self.check_arrays(r) for r in chain.records if r.get("arrays")}
        return chain

    def check_inputs(self, chain: Chain, allow: Iterable[str] = ()) -> Dict[str, Any]:
        """Every sealed input against the working tree; ``allow``: the paths a correction_implementation being
        registered re-seals (they may differ only until that record exists)."""
        bad = []
        sealed = chain.sealed()
        for p, (d, seq) in sorted(sealed.items()):
            if p in allow:
                continue
            f = self.bank / p
            if not f.is_file():
                bad.append(f"{p} (sealed by record {seq}) is missing")
            elif file_sha256_lf(f) != d:
                bad.append(f"{p} differs from its seal in record {seq} (an unauthorised change)")
        require(not bad, "sealed inputs changed: " + "; ".join(bad))
        return dict(files=len(sealed), changed=0)

    def array_path(self, record: Mapping[str, Any]) -> Path:
        return self.root / ARRAY_FOLDER / record["arrays"]["file"]

    def check_arrays(self, record: Mapping[str, Any]) -> str:
        path = self.array_path(record)
        if not path.is_file():
            return "absent (local, Git-ignored)"
        self.load_arrays(record)
        return "verified"

    def load_arrays(self, record: Mapping[str, Any]) -> Dict[str, np.ndarray]:
        """A record's local arrays after their file digest and every array digest verify."""
        spec = record.get("arrays")
        require(spec, f"record {record['seq']} has no arrays")
        path = self.array_path(record)
        require(path.is_file(), f"{path.name}: local arrays missing (Git-ignored; restore them from the evidence)")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"], f"{path.name}: file digest")
        with np.load(path, allow_pickle=False) as z:
            got = {k: z[k] for k in z.files}
        require(sorted(got) == sorted(spec["arrays"]), f"{path.name}: array names differ from the record")
        for k, v in got.items():
            require(array_digest(v) == spec["arrays"][k]["sha256"], f"{path.name}: array {k} digest")
        return got

    # ------------------------------------------------------------------ writing
    def _write_arrays(self, kind: str, scope: Optional[str], arrays: Mapping[str, np.ndarray]) -> Dict[str, Any]:
        meta = array_meta(arrays)
        tag = records.content_digest(dict(arrays=meta))[:16]
        folder = self.root / ARRAY_FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{kind}{_slug(scope)}_{tag}.npz"
        if path.is_file():                                     # an interrupted earlier attempt: identical or refused
            try:
                with np.load(path, allow_pickle=False) as z:
                    same = sorted(z.files) == sorted(meta) and all(array_digest(z[k]) == meta[k]["sha256"]
                                                                   for k in meta)
            except Exception:                                  # unreadable: never taken for the sealed content
                same = False
            require(same, f"{path.name} exists with other content (inspect it; it is never overwritten)")
        else:
            import io
            buf = io.BytesIO()
            np.savez(buf, **{k: np.asarray(v) for k, v in arrays.items()})
            _create_exclusive(path, buf.getvalue())
        return dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), arrays=meta)

    def register(self, kind: str, scope: Optional[str], body: Mapping[str, Any], *, inputs: Iterable[str] = (),
                 arrays: Optional[Mapping[str, np.ndarray]] = None) -> Dict[str, Any]:
        """Verify the chain and every sealed input, then write one record (write-once). Returns the record."""
        _check_kind_scope(kind, scope)
        chain = self.verify(inputs=False)
        owner = {}
        for r in chain.records:
            for p in r["inputs"]:
                owner[p] = r["kind"]
        allowed = {p for p in set(body.get("modifies") or []) & set(inputs)
                   if p in owner and _may_reseal(kind, body, p, owner[p])}
        self.check_inputs(chain, allow=allowed)
        if KINDS[kind][1]:
            require(chain.find(kind, scope) is None, f"{kind}{':' + scope if scope else ''} is already registered "
                                                     "(write-once: it is never replaced)")
        if kind == "methodology":
            require(not chain.records, "the methodology record must be the first record")
        else:
            require(chain.records, "no methodology record: register the amendment first")
        requires = []
        for k, s in _dependencies(kind, scope):
            dep = chain.find(k, s)
            require(dep is not None, f"{kind}: requires {k}{':' + s if s else ''} first")
            requires.append(dict(kind=k, scope=s, seq=dep["seq"], content_sha256=dep["content_sha256"]))
        sealed = chain.sealed()
        paths = {}
        for p in sorted(set(inputs)):
            require(not Path(p).is_absolute() and "\\" not in p and ".." not in Path(p).parts,
                    f"sealed input {p!r} must be a repository-relative POSIX path")
            f = self.bank / p
            require(f.is_file(), f"sealed input {p} does not exist")
            d = file_sha256_lf(f)
            if p in sealed and sealed[p][0] != d:
                require(p in allowed, f"{p} differs from its seal in record {sealed[p][1]}: not registered")
            paths[p] = d
        new_id = self.ids()
        require(isinstance(new_id, str) and _ID.match(new_id) and new_id not in {r["id"] for r in chain.records},
                "the new record's identity is not a fresh 32-hex-digit identity")
        prev = chain.head()
        created = self.clock()
        if prev is not None:
            require(created >= prev["created_utc"], "the clock is earlier than the previous record's timestamp")
        from .amendment_pin import SHA256 as AMENDMENT_PIN
        from .pin import SHA256 as BASE_PIN
        record = dict(format=FORMAT, id=new_id, seq=len(chain.records) + 1, kind=kind, scope=scope,
                      created_utc=created, previous=prev["content_sha256"] if prev else None,
                      base=self.git(self.bank), governing=dict(contract_1_0_0=BASE_PIN, amendment_1_1_0=AMENDMENT_PIN),
                      inputs=paths, requires=requires,
                      exposure=dict(ledger="amendment exposure_ledger.entries_at_registration plus the chain's "
                                           "exposing records", appended=chain.exposures()),
                      software=software(), arrays=None, body=dict(body))
        if arrays:
            record["arrays"] = self._write_arrays(kind, scope, arrays)
        record = records._canonical(record)
        record["content_sha256"] = digest_of(record)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{record['seq']:04d}_{kind}{_slug(scope)}.json"
        data = text_of(record)
        _create_exclusive(path, data)
        _create_exclusive(path.with_name(path.name + ".sha256"),
                          (hashlib.sha256(data).hexdigest() + "\n").encode("ascii"))
        self.verify(inputs=True)
        return record


# =========================================================================== CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m selective_cascade.registry",
                                 description="Verify or list the PR 48 Step 4A local registration chain (read-only).")
    ap.add_argument("--root", type=Path, default=None)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify", action="store_true", help="verify the chain and every sealed input")
    g.add_argument("--list", action="store_true", help="one line per record")
    g.add_argument("--show", type=int, metavar="SEQ", help="print one record")
    ap.add_argument("--arrays", action="store_true", help="also verify the local arrays that are present")
    ap.add_argument("--repair", action="store_true", help="complete a missing sidecar of a self-verifying record")
    a = ap.parse_args(argv)
    try:
        chain = Registry(a.root).verify(inputs=True, arrays=a.arrays, repair=a.repair)
    except RegistryError as exc:
        print(f"FAILED: {exc}")
        return 1
    if a.verify:
        print(json.dumps(dict(status="verified", **chain.report), indent=1, default=str))
    elif a.list:
        for r in chain.records:
            print(f"{r['seq']:4d}  {r['created_utc']}  {r['kind']:<26} {r['scope'] or '-':<20} "
                  f"{r['content_sha256']}")
    else:
        rec = next((r for r in chain.records if r["seq"] == a.show), None)
        if rec is None:
            print(f"no record {a.show}")
            return 1
        print(json.dumps(rec, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
