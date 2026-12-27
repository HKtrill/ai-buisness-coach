"""The reproduction gate: whether the accepted references can be reproduced here, now, and what that permits.

    python -m cascade_workbench gate run [glass] [opaque]     reproduce, in a new process with the registered settings
    python -m cascade_workbench gate status                   the current state of both arms

    from cascade_workbench import gate
    receipt = gate.receipt("opaque")                 # at the start of an experiment; keep it in the experiment's record
    gate.require("opaque", gate.CLAIM)               # raises GateError unless the current state permits it
    gate.accepted(receipt)                           # was that experiment run under a passed gate?

A result is a record of one arm on one machine. It is bound to the contract, the obligations, the manifest and its records, every
artifact, the population, the code that was loaded, the Python, package and operating system versions, the execution settings and the
machine (``binding``). ``state`` derives all of these again and hashes the artifacts again each time. Anything that moved makes the
result stale. The time and the repository's HEAD are not part of it, nor are documents, figures and new experiments.

=====================================  ======================  =====================================================
state                                  inspect and diagnose    accepted evidence, claims, comparison-ready status
=====================================  ======================  =====================================================
passed exactly                         yes                     yes
passed within registered tolerances    yes                     yes
failed                                 yes                     no
stale                                  yes                     no
missing or incomplete                  yes                     no
=====================================  ======================  =====================================================

**Files.** Results are local (``cascade_workbench/local/``, ignored by Git, or ``$CASCADE_WORKBENCH_STATE``). Every finished unit is
kept, so an interrupted run goes on where it stopped, as long as nothing it is bound to has moved. ``current.json`` is removed when a
run starts and written last, so a partial run is never a result.

**What a record can prove.** A record is refused if it was edited, if it lacks an obligation, or if its own numbers do not support its
dispositions. Someone who rewrites every number and digest consistently on this machine is not stopped by this file. A passed gate
does not replace authentication either: every ``reference.load`` hashes the bytes again."""
from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, sleep
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import contracts as C
from . import environment as V
from . import manifest as M
from . import reference as R
from . import reproduce as P

STATE_ENV = "CASCADE_WORKBENCH_STATE"
CODE = Path(__file__).resolve().parents[1]
LOCAL = CODE / "cascade_workbench" / "local"
RESULT, UNIT, RECEIPT = "pr49.reproduction_gate/1", "pr49.reproduction_unit/1", "pr49.gate_receipt/1"
PASSED, WITHIN, FAILED, STALE, INCOMPLETE = ("passed exactly", "passed within registered tolerances", "failed", "stale",
                                             "missing or incomplete")
STATES = (PASSED, WITHIN, FAILED, STALE, INCOMPLETE)
INSPECT, DIAGNOSE, EVIDENCE, CLAIM, COMPARISON = ("inspect", "labelled diagnostics", "accepted experimental evidence",
                                                  "reference-relative claim", "comparison-ready status")
PURPOSES = (INSPECT, DIAGNOSE, EVIDENCE, CLAIM, COMPARISON)
STAGES = {"stage1": ("stage1_", "features1", "history1", "fallback1"),
          "stage2": ("stage2_", "router_", "rf_", "rule", "features2", "history2", "fallback2"),
          "stage3": ("stage3_", "ebm_terms", "features3", "history3", "fallback3"),
          "stage4": ("R.", "B.", "policy.", "action", "meta", "formula_terms")}


class GateError(RuntimeError):
    """The gate does not permit what was asked for, or one of its files cannot be used."""


def permits(state: str, purpose: str) -> bool:
    if state not in STATES or purpose not in PURPOSES:
        raise GateError(f"unknown state or purpose: {state!r}, {purpose!r}")
    return purpose in (INSPECT, DIAGNOSE) or state in (PASSED, WITHIN)


# =========================================================================== files
def folder(arm: str, state: Optional[os.PathLike] = None) -> Path:
    """Where an arm's results are: ``state``, else ``$CASCADE_WORKBENCH_STATE``, else ``cascade_workbench/local``."""
    if arm not in M.ARMS:
        raise GateError(f"the gate covers the corrected references {', '.join(M.ARMS)}, not {arm!r}")
    return Path(state or os.environ.get(STATE_ENV) or LOCAL).expanduser().resolve() / "gate" / arm


def _digest(body: Mapping[str, Any]) -> str:
    from feature_research.research_records import content_digest
    return content_digest({k: v for k, v in body.items() if k != "content_sha256"})


def _place(part: Path, path: Path) -> None:
    """Give a finished file its name in one step. On Windows a virus scanner can hold the target for a moment, so it is tried again."""
    for wait in (.2, .5, 1, 2, None):
        try:
            return os.replace(part, path)
        except PermissionError:
            if wait is None:
                raise
            sleep(wait)


def _write(path: Path, body: Mapping[str, Any]) -> Dict[str, Any]:
    """Write a record with its content digest, on the disk before it gets its name."""
    from corrected_cascade.execution import jsonable
    body = json.loads(json.dumps(jsonable(dict(body)), sort_keys=True, allow_nan=False))
    body = dict(body, content_sha256=_digest(body))
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".partial")
    with open(part, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(body, indent=1, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    _place(part, path)
    return body


def _read(path: Path, kind: str) -> Dict[str, Any]:
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GateError(f"{Path(path).name} is missing or unreadable: {type(exc).__name__}") from exc
    if not isinstance(body, dict) or body.get("format") != kind:
        raise GateError(f"{Path(path).name} is not a {kind} record")
    if body.get("content_sha256") != _digest(body):
        raise GateError(f"{Path(path).name} was altered: its content does not have the digest it states")
    return body


@contextmanager
def _exclusive(path: Path) -> Iterator[None]:
    """One run per state folder. The operating system releases the lock when the process ends, however it ends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as fh:
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise GateError(f"another gate run is using {path.parent}") from exc
        yield


# =========================================================================== the binding
def code(files: Optional[Sequence[str]] = None) -> Dict[str, Optional[str]]:
    """The LF digests of the repository code this process has loaded, or of ``files`` as they are now (None: gone)."""
    from upstream_regeneration.records import file_sha256_lf
    if files is None:
        loaded = (getattr(m, "__file__", None) for m in list(sys.modules.values()))
        paths = {Path(f).resolve() for f in loaded if f and str(f).endswith(".py")} | set((CODE / "data").rglob("*.sql"))
        files = sorted(p.relative_to(CODE).as_posix() for p in paths if p.is_relative_to(CODE))
    return {f: file_sha256_lf(CODE / f) if (CODE / f).is_file() else None for f in files}


def _pairs(t: R._Trust, arm: str) -> List[str]:
    """The nodes the manifest does not list: the producers of the ten pair contexts, and every context's pool."""
    from corrected_cascade import graph as G
    return [f"{c}.{kind}" for c in P.units(arm)[1:-2] for kind in (("pool", *G.REQUEST_PRODUCERS[arm]) if c.startswith("pair_") else ("pool",))]


def _files(t: R._Trust, arm: str) -> List[Mapping[str, Any]]:
    systems = t.manifest["systems"]
    return [*systems[f"corrected_{arm}"]["artifacts"], *systems[f"pr47_selective_reference.{arm}"]["artifacts"], P.step4a(t)["artifact"]]


def _contract() -> Dict[str, str]:
    return dict(version=C.VERSION, sha256=_digest(C.described()))


def binding(t: R._Trust, arm: str, now: Mapping[str, Any], files: Mapping[str, Optional[str]], ran: bool = True) -> Dict[str, Any]:
    """Every identity a result depends on. Artifacts are stated by their registered digests; ``damaged`` compares the bytes with them.
    ``ran``: this process did the scoring, so its own execution settings are stated; otherwise the ones that are required."""
    from data.bank_database import DEFAULT_CSV_PATH
    from upstream_regeneration.records import file_sha256_lf
    s, man = t.sources, t.manifest
    records = dict(step3b_streams=s.seal, step4a_locks=s.parents["step4a_locks"], step4br_replay=s.replay, step4br_handoff=s.handoff,
                   step5b_locks=s.parents["step5b_locks"], step5b_evaluation=s.parents["step5b_evaluation"],
                   **{f"step4b_{n}": r for n, r in s.step4b.items()})
    registrations = dict(decision_contract=s.contract, comparison_amendment=s.amendment, step4b_recovery=s.recovery)
    body = dict(
        contract=_contract(), arm=arm, scopes=sorted(P.SCOPES),
        obligations=_digest(P.obligations(t, arm)), manifest=man["content_sha256"],
        artifacts={**{a["path"]: a["sha256"] for a in _files(t, arm)}, **{
            f"node {n}": s.seal["nodes"][n]["receipt_sha256"] for n in _pairs(t, arm)}},
        records={**{n: r["content_sha256"] for n, r in records.items()}, "step4a_scores": P.step4a(t)["record"]},
        registrations={n: _digest(r) for n, r in registrations.items()},
        population=dict(man["populations"]["training"]["identity"], raw_table=file_sha256_lf(DEFAULT_CSV_PATH),
                        development=man["populations"]["common_development"]["digests"]),
        environment=V.bound(now), execution=V.execution(now if ran else None), machine=now["machine"], code=dict(files))
    from corrected_cascade.execution import jsonable
    return json.loads(json.dumps(jsonable(body), sort_keys=True))


def damaged(t: R._Trust, arm: str, stores: R.Stores) -> Tuple[List[str], List[str]]:
    """(missing, changed) among everything the gate opens, by hashing it now. Nothing is deserialized."""
    missing, changed, bad = [], [], set()
    for a in _files(t, arm):
        try:
            R.check_file(a, stores)
        except R.MissingArtifact as exc:
            missing.append(str(exc).split(". It is kept")[0])
            bad.add(a["name"])
        except R.AccessError as exc:
            changed.append(str(exc))
            bad.add(a["name"])
    if "sealed streams" in bad:
        return missing, changed                                       # the node store is read through the stream seal
    try:
        p = R._preserved(t, stores)
    except (OSError, ValueError, RuntimeError) as exc:
        return [*missing, f"the PR 47 run cannot be read: {exc}"], changed
    for node in _pairs(t, arm):
        try:
            P.node_receipt(p, node)
        except R.AccessError as exc:
            (missing if isinstance(exc, R.MissingArtifact) else changed).append(str(exc))
    return missing, changed


# =========================================================================== reading results
def _verdict(blocks: Sequence[Mapping[str, Any]]) -> str:
    """The state that a set of blocks supports. A residual within its tolerance does not make a reproduction inexact: it compares a
    model with its own decomposition, not a stored value with a recomputed one. It can still fail."""
    found = {b["status"] for b in blocks if b["decides"] and (b["comparison"] != "residual" or b["status"] != C.QUALIFIED)}
    return FAILED if C.FAILED in found else INCOMPLETE if C.MISSING in found or not blocks else WITHIN if C.QUALIFIED in found else PASSED


def _concluded(body: Mapping[str, Any]) -> str:
    """The verdict a result's content supports. A run that was stopped or that fitted anything failed, whatever its units say, and a run
    that lacked a file is incomplete, also if an earlier run had finished the units that need it."""
    said = _verdict([b for u in body["units"].values() for b in u["blocks"]])
    return FAILED if body["stopped"] or body["fits"] else INCOMPLETE if body["missing"] and said != FAILED else said


def _unsupported(body: Mapping[str, Any], owed: Mapping[str, Mapping[str, Any]]) -> List[str]:
    """Why a record's units do not support what it states. Every disposition is derived again from the numbers beside it."""
    out = [f"units {sorted(set(body['units']) ^ set(owed))[:5]} are not the obligations"] if set(body["units"]) != set(owed) else []
    for unit in sorted(set(body["units"]) & set(owed)):
        blocks = body["units"][unit]["blocks"]
        names = [b["block"] for b in blocks]
        if sorted(names) != sorted(owed[unit]):
            out.append(f"{unit}: blocks {sorted(set(names) ^ set(owed[unit]))[:3]} are missing, added or repeated")
            continue
        for b in blocks:
            if b["status"] in (C.EXACT, C.QUALIFIED):
                wrong = [*P.problems(b, owed[unit][b["block"]]), *(x for f in b["fields"] for x in C.recheck(f, b["comparison"]))]
                if C.verdict(b["fields"]) != b["status"]:
                    wrong.append(f"stated {b['status']}, its fields say {C.verdict(b['fields'])}")
                out += [f"{unit}: {b['block']}: {w}" for w in wrong]
            elif b["status"] not in (C.FAILED, C.MISSING):
                out.append(f"{unit}: {b['block']}: unknown status {b['status']!r}")
    return out


def _result(path: Path, t: R._Trust, arm: str) -> Dict[str, Any]:
    """A result that can be used: authentic, complete, and stating the verdict its own fields support."""
    body = _read(path, RESULT)
    try:
        if body["arm"] != arm:
            raise GateError(f"{path.name} is a result of {body['arm']}")
        owed = P.obligations(t, arm)
        if (body["binding"]["obligations"], body["binding"]["contract"]) == (_digest(owed), _contract()):       # else the caller finds it stale
            wrong = _unsupported(body, owed)
            if wrong:
                raise GateError(f"{path.name} does not support its verdict: {'; '.join(wrong[:3])}")
        if body["verdict"] != _concluded(body):
            raise GateError(f"{path.name} states {body['verdict']!r}, and its content says {_concluded(body)!r}")
    except (KeyError, TypeError, AttributeError) as exc:
        raise GateError(f"{path.name} is malformed: {type(exc).__name__}: {exc}") from exc
    return body


def state(arm: str, *, stores: Optional[R.Stores] = None, root: Optional[os.PathLike] = None, now: Optional[Mapping[str, Any]] = None,
          trust: Optional[R._Trust] = None) -> Dict[str, Any]:
    """The current state of an arm, derived now: the records are authenticated and the artifacts hashed for this call. It never raises
    for a bad result; the reasons say what is wrong and what to do."""
    here, now = folder(arm, root), now or V.current()
    out = dict(arm=arm, result=None, binding=None, machine=now["machine"], process_settings=V.setting_problems(now))
    say = lambda value, reasons, **more: dict(out, state=value, reasons=list(reasons), permits=[p for p in PURPOSES if permits(value, p)], **more)
    again = "run: python -m cascade_workbench gate run " + arm
    try:
        t = trust or R._trust()
        if not (here / "current.json").is_file():
            done = len(list((here / "units").glob("*.json")))
            return say(INCOMPLETE, [f"no completed result in {here}" + (f"; {done} units of an unfinished run are kept" if done else ""), again])
        pointer = _read(here / "current.json", RESULT + "#current")
        body = _result(here / "results" / f"{Path(str(pointer['result'])).name}.json", t, arm)
        if body["content_sha256"] != pointer["result"]:
            raise GateError("current.json names another result than the file holds")
        moved = M.differences(body["binding"], binding(t, arm, now, code(sorted(body["binding"]["code"])), ran=False))
        missing, changed = damaged(t, arm, stores or R.Stores.find())
    except (M.ManifestError, R.AuthenticationError) as exc:
        return say(STALE, [f"the records or the population no longer authenticate: {exc}"])
    except (GateError, KeyError, TypeError, ValueError, OSError, R.MissingArtifact) as exc:
        return say(INCOMPLETE, [f"no usable result: {exc}", again])
    out.update(result=body["content_sha256"], binding=_digest(body["binding"]))
    if "machine: differs" in moved:
        return say(STALE, ["the result was made on another machine", again], changed=moved)
    if moved or changed:
        return say(STALE, [*moved, *(f"changed artifact: {c}" for c in changed)], changed=moved)
    if missing:
        return say(INCOMPLETE, [f"missing artifact: {m}" for m in missing])
    return say(body["verdict"], [] if permits(body["verdict"], CLAIM) else [f"{u}: {b['block']}: {b['status']}" for u, v in body["units"].items(
        ) for b in v["blocks"] if b["decides"] and b["status"] in (C.FAILED, C.MISSING)][:10] + body["stopped"], summary=body["summary"])


# =========================================================================== what an experiment keeps
def receipt(arm: str, **where) -> Dict[str, Any]:
    """The gate state an experiment runs under, as a record of its own. Take it before the experiment starts, in the same process, and
    store it with the results. Its content never changes: a later pass does not reach it."""
    s = state(arm, **where)
    body = dict(format=RECEIPT, arm=arm, state=s["state"], reasons=s["reasons"], result=s["result"], binding=s["binding"], contract=C.VERSION,
                machine=s["machine"], settings_not_in_effect=s["process_settings"], issued=_now())
    body = json.loads(json.dumps(body, sort_keys=True))
    return dict(body, content_sha256=_digest(body))


def accepted(r: Mapping[str, Any], *, root: Optional[os.PathLike] = None) -> Tuple[bool, str]:
    """Whether evidence made under this receipt is accepted, with the reason. Only the state at issue counts. The result it names must
    still be in this machine's history, unaltered. Evidence that is not accepted stays a labelled diagnostic."""
    try:
        if r.get("format") != RECEIPT or r.get("content_sha256") != _digest(r):
            return False, "the receipt is not authentic"
        if not permits(r["state"], EVIDENCE):
            return False, f"it ran under a gate that was {r['state']}. A later pass does not change that"
        if r["settings_not_in_effect"]:
            return False, "the process did not have the registered execution settings: " + "; ".join(r["settings_not_in_effect"][:3])
        if r["machine"] != V.machine():
            return False, "the receipt was issued on another machine"
        body = _read(folder(r["arm"], root) / "results" / f"{Path(str(r['result'])).name}.json", RESULT)
        if (body["content_sha256"], body["arm"], body["verdict"], _digest(body["binding"])) != (r["result"], r["arm"], r["state"], r["binding"]):
            return False, "the receipt and the result it names differ"
    except (GateError, KeyError, TypeError, AttributeError) as exc:
        return False, f"the receipt cannot be checked: {exc}"
    return True, f"it ran under a gate that had {r['state']}"


def require(arm: str, purpose: str, **where) -> Dict[str, Any]:
    """The current state, or ``GateError`` if it does not permit ``purpose``. New evidence also needs the registered execution settings
    in this process."""
    s = state(arm, **where)
    if not permits(s["state"], purpose):
        raise GateError(f"{arm}: {purpose} is blocked, the reproduction gate is {s['state']}: {'; '.join(map(str, s['reasons'][:3]))}")
    if purpose == EVIDENCE and s["process_settings"]:
        raise GateError(f"{arm}: {purpose} needs the registered execution settings from the start of the process: {s['process_settings'][0]}")
    return s


# =========================================================================== running
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _summary(units: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Counts by scope and stage, the largest difference of each, and digest equality stated apart from the dispositions."""
    pairs = [(u, b) for u, v in units.items() for b in v["blocks"]]

    def count(blocks, keep: Callable[[str], bool] = lambda name: True) -> Dict[str, Any]:
        fields = [(b, f) for b in blocks for f in b["fields"] if keep(f["field"])]
        sizes = [f["largest"] for _, f in fields if f.get("largest") is not None]
        digests = [f["digest_equal"] for _, f in fields if f.get("digest_equal") is not None]
        return dict(comparisons=len(blocks), fields=len(fields), values=sum(f["values"] for _, f in fields), digests_equal=sum(digests),
                    digests=len(digests), largest_difference=max(sizes, default=None), **{
                        s: sum(f["status"] == s for _, f in fields) for s in (C.EXACT, C.QUALIFIED, C.FAILED, C.MISSING)})
    scopes = {}
    for scope, what in P.SCOPES.items():
        mine = [b for _, b in pairs if b["scope"] == scope and b["decides"]]
        if mine:
            scopes[scope] = dict(count(mine), what=what, state=_verdict(mine), evidence=sorted({b["evidence"] for b in mine}), residuals=sum(
                f["status"] == C.QUALIFIED for b in mine if b["comparison"] == "residual" for f in b["fields"]))
    recomputed = [b for _, b in pairs if b["comparison"] != "identity" and b["scope"] in (
        "scoring requests", "outer replay", "serial fixture", "batches")]
    stages = {s: count(recomputed, lambda n, marks=marks: n.startswith(marks)) for s, marks in STAGES.items()}
    problems = [dict(unit=u, block=b["block"], status=b["status"], note=b["note"]) for u, b in pairs if b["decides"] and b["status"] in (
        C.FAILED, C.MISSING)]
    return dict(scopes=scopes, stages=stages, problems=problems, not_exact=[dict(
        unit=u, block=b["block"], comparison=b["comparison"], decides=b["decides"], **{k: f.get(k) for k in (
            "field", "status", "differing", "values", "largest", "tolerance", "row_ids", "at_the_cut", "reason")})
        for u, b in pairs for f in b["fields"] if f["status"] != C.EXACT and b["comparison"] != "residual"])


class _Saved:
    """The fresh outer columns the policies need, one local file per fold. Row ids, scores and calls only; no label."""

    def __init__(self, here: Path):
        self.here, self.digests = here, {}

    def __call__(self, k: int, columns: Optional[Mapping[str, np.ndarray]] = None):
        from shared.pinned_artifacts import sha256_file
        path = self.here / f"outer_{k}.npz"
        if columns is not None:
            self.here.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + ".partial")
            with open(part, "wb") as fh:
                np.savez_compressed(fh, **columns)
            _place(part, path)
            self.digests[str(k)] = sha256_file(path)
            return None
        if str(k) not in self.digests or not path.is_file() or sha256_file(path) != self.digests[str(k)]:
            raise R.MissingArtifact(f"the outer scores of fold {k} were not made in this run")
        with np.load(path, allow_pickle=False) as z:
            return {c: z[c] for c in z.files}


def _reusable(path: Path, bound: Mapping[str, Any], owed: Mapping[str, Any], kept: _Saved, unit: str) -> Optional[Dict[str, Any]]:
    """A finished unit of an earlier run, if it passed and everything it is bound to is still the same."""
    from shared.pinned_artifacts import sha256_file
    try:
        u = _read(path, UNIT)
        was = u["binding"]
        now = dict(bound, code=code(sorted(was["code"])))
        if u["unit"] != unit or M.differences(was, now) or _unsupported(dict(units={unit: u}), {unit: owed}) or u["fits"]:
            return None
        if _verdict(u["blocks"]) not in (PASSED, WITHIN):
            return None
        if unit.startswith("outer_"):
            k = unit[-1]
            if not (kept.here / f"outer_{k}.npz").is_file() or sha256_file(kept.here / f"outer_{k}.npz") != u["saved"][k]:
                return None
            kept.digests[k] = u["saved"][k]
        if unit == "policies" and u["saved"] != kept.digests:
            return None
        return u
    except (GateError, KeyError, TypeError, AttributeError):
        return None


def _one(t: R._Trust, stores: R.Stores, arm: str, unit: str, owed: Mapping[str, Any], kept: _Saved) -> Tuple[List[Dict[str, Any]], str]:
    """The settled blocks of a unit. An error ends the unit, never the run: what it owed is then failed or missing, with the reason."""
    try:
        return P.settle(owed, P.run(t, stores, arm, unit, kept)), ""
    except (R.MissingArtifact, FileNotFoundError) as exc:
        why = f"{type(exc).__name__}: {exc}"
        return P.settle(owed, [], why), why
    except Exception as exc:                                            # noqa: BLE001  (one unit never hides the next)
        why = f"{type(exc).__name__}: {exc}"[:2000]
        return P.settle(owed, [], why, C.FAILED), why


def reproduce(arm: str, *, stores: Optional[R.Stores] = None, root: Optional[os.PathLike] = None, fresh: bool = False,
              trust: Optional[R._Trust] = None, say: Callable[..., None] = print) -> Dict[str, Any]:
    """Every obligation of one arm, in this process, which must have the registered execution settings (``run`` starts one that has).
    ``fresh``: use no unit of an earlier run."""
    from corrected_cascade import execution as EX
    from selective_cascade.completion.replay import Progress
    from selective_cascade.model_evidence.__main__ import FITS
    now = V.current()
    V.require_worker(now)
    here, stores, begin = folder(arm, root), stores or R.Stores.find(), perf_counter()
    with _exclusive(here / "run.lock"):
        (here / "current.json").unlink(missing_ok=True)
        t = trust or R._trust()
        owed, bound = P.obligations(t, arm), binding(t, arm, now, {})
        log, kept, done, files, last = Progress(here / "progress.jsonl", say), _Saved(here / "outer"), {}, code(), ""
        missing, changed = damaged(t, arm, stores)
        for line in (*(f"missing: {m}" for m in missing[:5]), *[f"and {len(missing) - 5} more"] * (len(missing) > 5),
                     *(f"CHANGED: {c}" for c in changed)):
            say(f"  {line}", flush=True)
        log.write(event="gate run started", arm=arm, binding=_digest(bound), missing=missing, changed=changed, fresh=fresh)
        try:
            for i, unit in enumerate(owed, start=1):
                path, start = here / "units" / f"{unit}.json", perf_counter()
                u = None if fresh or changed else _reusable(path, bound, owed[unit], kept, unit)
                again = u is not None
                if u is None:
                    log.start(f"{arm} {unit}")
                    with EX.Meter() as meter, EX.worker_environment():
                        blocks, why = _one(t, stores, arm, unit, owed[unit], kept)
                    fits = {c: meter.calls[c] for c in FITS if meter.calls.get(c)}
                    files = {**code(), **files}                         # a file counts with the digest it had when it was first seen
                    saved = {k: d for k, d in kept.digests.items() if unit == "policies" or unit == f"outer_{k}"}
                    u = _write(path, dict(format=UNIT, arm=arm, unit=unit, binding=dict(bound, code=files), blocks=blocks, error=why, fits=fits,
                                          metered=dict(meter.calls), saved=saved, seconds=round(perf_counter() - start, 1), finished=_now()))
                    bad = [f"{b['block']}: {b['status']}" for b in u["blocks"] if b["decides"] and b["status"] in (C.FAILED, C.MISSING)]
                    log.write(event="gate unit finished", arm=arm, unit=unit, state=_verdict(u["blocks"]), problems=bad[:20], error=why,
                              seconds=u["seconds"])
                files = {**u["binding"]["code"], **files}
                done[unit] = {k: u[k] for k in ("blocks", "error", "fits", "metered", "saved", "seconds", "finished")}
                total, took = int(perf_counter() - begin), "kept from an earlier run" if again else f"{u['seconds']:.0f} s"
                say(f"  [{i:2d}/{len(owed)}] {arm} {unit}: {_verdict(u['blocks'])}, {took} ({total // 60}:{total % 60:02d})", flush=True)
                if u["error"] and u["error"] != last:
                    say(f"        {u['error'][:400]}", flush=True)
                last = u["error"]
        except BaseException as exc:                                    # Ctrl+C included: the finished units stay, no result is written
            log.stopped(exc)
            raise
        # the end of the run is authenticated like its beginning
        stopped: List[str] = []
        try:
            end = R._trust()
            with EX.worker_environment():                               # as every unit ran: a library loaded since is capped here too
                at_end = V.current()
            stopped += M.differences(bound, binding(end, arm, at_end, {}))
            lost, bad = damaged(end, arm, stores)
            stopped += [f"changed artifact: {b}" for b in bad] + [f"lost during the run: {m}" for m in lost if m not in missing]
        except (M.ManifestError, R.AccessError) as exc:
            stopped.append(f"the records no longer authenticate: {exc}")
        stopped += [f"code changed during the run: {f}" for f, d in code(sorted(files)).items() if files[f] != d]
        fits = {c: sum(u["fits"].get(c, 0) for u in done.values()) for c in sorted({c for u in done.values() for c in u["fits"]})}
        body = dict(units=done, stopped=stopped, fits=fits, missing=missing)
        body = _write(here / "result.partial.json", dict(
            body, format=RESULT, arm=arm, verdict=_concluded(body), binding=dict(bound, code=files), summary=_summary(done),
            environment=V.differences(V.reference(), now), outside=P.OUTSIDE, seconds=round(perf_counter() - begin, 1), finished=_now(),
            retraining="not measured in this gate, and never part of it (contracts.retraining)"))
        final = here / "results" / f"{body['content_sha256']}.json"
        final.parent.mkdir(parents=True, exist_ok=True)
        _place(here / "result.partial.json", final)
        _write(here / "current.json", dict(format=RESULT + "#current", arm=arm, result=body["content_sha256"]))
        log.write(event="gate run finished", arm=arm, verdict=body["verdict"], result=body["content_sha256"], stopped=stopped)
        return body


def lines(body: Mapping[str, Any], most: int = 12) -> List[str]:
    """A result as a few lines of text: the scopes, what did not reproduce, and every field that is not exact."""
    summary = body["summary"]
    out = [f"{body['arm']}: {body['verdict'].upper()}  ({body['seconds']:.0f} s, result {body['content_sha256'][:16]})"]
    for scope in P.SCOPES:
        s = summary["scopes"][scope]
        big = "" if not s["largest_difference"] else f", largest difference {s['largest_difference']:.2g}"
        parts = [f"{s[x]} {x}" for x in (C.EXACT, C.FAILED, C.MISSING) if s[x]]
        parts += [f"{s[C.QUALIFIED] - s['residuals']} {C.QUALIFIED}"] * (s[C.QUALIFIED] > s["residuals"])
        parts += [f"{s['residuals']} additive residuals within 1e-09"] * bool(s["residuals"])
        out.append(f"  {scope:18s} {s['state']:36s} {s['comparisons']:3d} comparisons, fields: {', '.join(parts) or 'none'}{big}")
    out += [f"  STOPPED: {x}" for x in body["stopped"][:5]] + [f"  FITS: {body['fits']}"] * bool(body["fits"])
    said = [f"    {p['status']}: {p['unit']} / {p['block']}. {p['note'][:200]}" for p in summary["problems"]]
    for d in summary["not_exact"]:
        if d["decides"]:
            size = "" if not d["largest"] else f", largest {d['largest']:.2g}, allowed {d['tolerance']:g}"
            said.append(f"    {d['status']}: {d['unit']} / {d['block']} / {d['field']}: {d['differing']} of {d['values']} values{size}. "
                        f"{d['reason']}")
    out += [f"  MISSING: {m}" for m in body["missing"][:3]] + [f"  and {len(body['missing']) - 3} more missing files"] * (len(body["missing"]) > 3)
    return out + said[:most] + [f"    and {len(said) - most} more in the result file"] * (len(said) > most)


def exit_code(states: Sequence[str]) -> int:
    """0: every arm passed; 1: something failed or is stale; 2: nothing failed, and something is missing."""
    return 1 if {FAILED, STALE} & set(states) else 2 if INCOMPLETE in states else 0


def run(arms: Sequence[str] = M.ARMS, *, store: Optional[os.PathLike] = None, root: Optional[os.PathLike] = None, fresh: bool = False) -> int:
    """``reproduce`` for each arm in a new Python process that starts with the registered settings. Returns its exit code."""
    args = [*arms, *(["--store", str(store)] if store else []), *(["--state", str(root)] if root else []), *(["--fresh"] if fresh else [])]
    return V.run_worker("cascade_workbench.gate", args)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The worker process. Start it with ``run``: it refuses to work without the registered settings."""
    ap = argparse.ArgumentParser(prog="cascade_workbench.gate")
    ap.add_argument("arms", nargs="*", default=list(M.ARMS))
    ap.add_argument("--store")
    ap.add_argument("--state")
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args(argv)
    states = []
    try:
        for arm in a.arms or M.ARMS:
            folder(arm, a.state)
        stores = R.Stores.find(a.store)
        print("\n".join(V.lines(V.report())), flush=True)
        trust = R._trust()                                            # one population and one set of pools for both arms
        for arm in a.arms or M.ARMS:
            body = reproduce(arm, stores=stores, root=a.state, fresh=a.fresh, trust=trust)
            print("\n".join(lines(body)), flush=True)
            states.append(body["verdict"])
    except (GateError, M.ManifestError, R.AccessError) as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, R.MissingArtifact) else 1
    return exit_code(states)
