"""PR 48 Commit 4, Step 4A: amendment 1.2.0's refinement ledger and R-1's run guard.

The registry (``selective_cascade.registry``, sealed with the methodology in record 1) fixes its record kinds; the
correction cycle it encodes (two iterations per arm) is complete after record 21. Amendment 1.2.0
(``decision_contract_amendment_v1_2.json``) authorizes exactly one further registered configuration evaluation of
GLASS, R-1, outside that cycle. Its records are written here, in a separate write-once chain of exactly three records
in this order, each with a SHA-256 sidecar and the registry's own digest, timestamp and exclusive-create helpers:

1. ``amendment``: the prospective registration of amendment 1.2.0 and R-1's registration, anchored to the registry's
   head (record 21, the completed cycle), before any R-1 computation;
2. ``refinement_implementation``: R-1's runner and every file its results depend on (LF digests);
3. ``refinement_outcome``: R-1's single outcome, written by the runner.

A file sealed by an earlier record may be listed again only unchanged; no record is ever replaced. R-1's runs live
under ``step4a_corrections/refinement/`` with their own reservation and publication records, classified fail closed
as the iteration-1 and iteration-2 guards classify theirs; neither of those guards sees this folder.

CLI (from ``prototype/bank_pipeline``):
    python -m selective_cascade.corrections.refinement status                 read-only
    python -m selective_cascade.corrections.refinement digest                 amendment 1.2.0's LF SHA-256
    python -m selective_cascade.corrections.refinement verify                 read-only: records, sealed files, arrays
    python -m selective_cascade.corrections.refinement register --sha256 X    record 1
    python -m selective_cascade.corrections.refinement implement --runner M:F --files ... --reason R    record 2
    python -m selective_cascade.corrections.refinement run [--evidence DIR ...]                         record 3
    python -m selective_cascade.corrections.refinement report --out DIR [--frontier F]   zero fits: A0/G-1/G-2/R-1
    python -m selective_cascade.corrections.refinement collect --out DIR [--only G-2|R-1]   zero fits: run records"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

import numpy as np

from corrected_cascade.store import StateError
from feature_research import research_records as records
from .. import contract as K
from . import runs

FORMAT = "pr48.refinement/1"
KINDS = ("amendment", "refinement_implementation", "refinement_outcome")
LEDGER_DIR = "research_logs/pr48/step4a_refinement"
AMENDMENT_FILE = "research_logs/pr48/decision_contract_amendment_v1_2.json"
REGISTRATION_FILE = "research_logs/pr48/step4a_glass_r1_v1.json"
SELF = "selective_cascade/corrections/refinement.py"
PIN_FILE = "selective_cascade/corrections/r1_pin.py"
ROOT_NAME = "refinement"
ARM = "glass"
COMMIT, PLAN = runs.COMMIT, runs.PLAN
REGISTRATION = dict(id="pr48-step4a-glass-r1", version="1.0.0", short="r1", refinement="R-1")
RESERVATION_KIND, PUBLICATION_KIND = runs.RESERVATION_KIND, runs.PUBLICATION_KIND
STAGING = runs.STAGING
_NAME = re.compile(r"^(\d{4})_([a-z_]+)\.json$")


def require(ok, message: str) -> None:
    K.require(ok, f"refinement: {message}")


def amendment_digest() -> str:
    from .. import registry as G
    return G.file_sha256_lf(K.BANK / AMENDMENT_FILE)


def amendment() -> Dict[str, Any]:
    """Amendment 1.2.0 at its pinned LF digest, bound to amendment 1.1.0 and the decision contract."""
    from ..amendment_pin import SHA256 as AMENDMENT_1_1
    from .r1_pin import AMENDMENT_LF
    got = amendment_digest()
    require(got == AMENDMENT_LF, f"amendment 1.2.0's LF digest {got} is not the pinned {AMENDMENT_LF}")
    a = json.loads((K.BANK / AMENDMENT_FILE).read_text(encoding="utf-8"))
    require((a.get("id"), a.get("version")) == ("pr48-decision-contract", "1.2.0"), "not amendment 1.2.0")
    require(a["amends"]["canonical_sha256"] == AMENDMENT_1_1 and a["decision_contract"] == K.SHA256,
            "amendment 1.2.0 amends another amendment or decision contract")
    require(a["authorization"]["evaluations"] == 1 and a["authorization"]["registration"]["path"] == REGISTRATION_FILE,
            "amendment 1.2.0 must authorize exactly the one R-1 evaluation")
    return a


# =========================================================================== the ledger
class Ledger:
    """The write-once refinement chain (``FORMAT``): at most the three records of ``KINDS``, in order."""

    def __init__(self, root: Optional[Path] = None, *, registry=None):
        from .. import registry as G
        self.registry = registry or G.Registry()
        self.bank = Path(self.registry.bank)
        self.root = Path(root or self.bank / LEDGER_DIR)

    def _files(self) -> List[Path]:
        if not self.root.is_dir():
            return []
        out, names = [], sorted(p.name for p in self.root.iterdir() if p.is_file() and p.suffix == ".json")
        for n in names:
            m = _NAME.match(n)
            require(m is not None, f"{n}: not a refinement record name")
            out.append(self.root / n)
        return out

    def verify(self, *, inputs: bool = True, arrays: bool = False) -> List[Dict[str, Any]]:
        """Every record authenticated (content digest, sidecar, sequence, kind order, previous digest), record 1's
        anchor present unchanged in the verified registry, and (``inputs``) every sealed file unchanged."""
        from .. import registry as G
        recs, sealed = [], {}
        for i, path in enumerate(self._files(), start=1):
            data = path.read_bytes()
            side = path.with_name(path.name + ".sha256")
            require(side.is_file() and side.read_text(encoding="ascii").strip() == hashlib.sha256(data).hexdigest(),
                    f"{path.name}: its sidecar is missing or differs")
            r = G.parse(data)
            require(r.get("format") == FORMAT and r.get("seq") == i and r.get("kind") == KINDS[i - 1]
                    and path.name == f"{i:04d}_{KINDS[i - 1]}.json", f"{path.name}: out of sequence or kind")
            require(G.digest_of({k: v for k, v in r.items() if k != "content_sha256"}) == r.get("content_sha256"),
                    f"{path.name}: its content digest does not verify")
            prev = recs[-1]["content_sha256"] if recs else r["anchor"]["content_sha256"]
            require(r.get("previous") == prev, f"{path.name}: does not follow the previous record")
            for p, d in r["inputs"].items():
                require(p not in sealed or sealed[p] == d, f"{path.name}: {p} was sealed earlier with another digest")
                sealed[p] = d
            if arrays and r.get("arrays"):
                self.load_arrays(r)
            recs.append(r)
        if recs:
            chain = self.registry.verify(inputs=inputs)
            a = recs[0]["anchor"]
            anchored = next((x for x in chain.records if x["seq"] == a["seq"]), None)
            require(anchored is not None and anchored["content_sha256"] == a["content_sha256"]
                    and (anchored["kind"], anchored["scope"]) == (a["kind"], a["scope"]),
                    "the amendment record's registry anchor is missing or changed")
        if inputs:
            for p, d in sealed.items():
                f = self.bank / p
                require(f.is_file() and G.file_sha256_lf(f) == d, f"{p} differs from its seal in the refinement ledger")
        return recs

    def register(self, kind: str, body: Mapping[str, Any], *, inputs: Sequence[str] = (),
                 arrays: Optional[Mapping[str, np.ndarray]] = None, anchor: Optional[Mapping[str, Any]] = None
                 ) -> Dict[str, Any]:
        from .. import registry as G
        from ..amendment_pin import SHA256 as AMENDMENT_1_1
        recs = self.verify(inputs=True)
        require(len(recs) < len(KINDS) and kind == KINDS[len(recs)],
                f"the next refinement record is {KINDS[len(recs)] if len(recs) < len(KINDS) else 'none'}, not {kind}")
        require((anchor is not None) == (not recs), "only the first record carries the registry anchor")
        paths = {}
        for p in sorted(set(inputs)):
            require(not Path(p).is_absolute() and "\\" not in p and ".." not in Path(p).parts, f"{p}: not a bank path")
            f = self.bank / p
            require(f.is_file(), f"sealed input {p} does not exist")
            paths[p] = G.file_sha256_lf(f)
        created = G.utc_now()
        if recs:
            require(created >= recs[-1]["created_utc"], "the clock is earlier than the previous record's timestamp")
        record = dict(format=FORMAT, id=uuid.uuid4().hex, seq=len(recs) + 1, kind=kind, created_utc=created,
                      previous=recs[-1]["content_sha256"] if recs else anchor["content_sha256"],
                      anchor=dict(anchor) if anchor else recs[0]["anchor"], base=self.registry.git(self.bank),
                      governing=dict(decision_contract=K.SHA256, amendment_1_1_0=AMENDMENT_1_1,
                                     amendment_1_2_0=dict(path=AMENDMENT_FILE, sha256_lf=amendment_digest())),
                      inputs=paths, software=G.software(), arrays=None, body=runs.jsonable(dict(body)))
        if arrays:                                   # the registry's own format and write-once rule
            meta = G.array_meta(arrays)
            d = self.root / "arrays"
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"{kind}_{records.content_digest(dict(arrays=meta))[:16]}.npz"
            if path.is_file():                       # an interrupted earlier attempt: identical or refused
                try:
                    with np.load(path, allow_pickle=False) as z:
                        same = sorted(z.files) == sorted(meta) and all(G.array_digest(z[k]) == meta[k]["sha256"]
                                                                       for k in meta)
                except Exception:
                    same = False
                require(same, f"{path.name} exists with other content (inspect it; it is never overwritten)")
            else:
                import io as _io
                buf = _io.BytesIO()
                np.savez(buf, **{k: np.asarray(v) for k, v in arrays.items()})
                G._create_exclusive(path, buf.getvalue())
            record["arrays"] = dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), arrays=meta)
        record = records._canonical(record)
        record["content_sha256"] = G.digest_of(record)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{record['seq']:04d}_{kind}.json"
        data = G.text_of(record)
        G._create_exclusive(path, data)
        G._create_exclusive(path.with_name(path.name + ".sha256"),
                            (hashlib.sha256(data).hexdigest() + "\n").encode("ascii"))
        self.verify(inputs=True)
        return record

    def load_arrays(self, record: Mapping[str, Any]) -> Dict[str, np.ndarray]:
        """A record's local arrays after their file digest and every array digest verify."""
        from .. import registry as G
        spec = record.get("arrays")
        require(spec, f"refinement record {record.get('seq')} has no arrays")
        path = self.root / "arrays" / spec["file"]
        require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"],
                f"{spec['file']}: the local arrays are missing or differ from refinement record {record['seq']}")
        with np.load(path, allow_pickle=False) as z:
            got = {k: z[k] for k in z.files}
        require(sorted(got) == sorted(spec["arrays"]), f"{path.name}: array names differ from the record")
        for k, v in got.items():
            require(G.array_digest(v) == spec["arrays"][k]["sha256"], f"{path.name}: array {k} digest")
        return got

    def find(self, kind: str) -> Optional[Dict[str, Any]]:
        return next((r for r in self.verify(inputs=False) if r["kind"] == kind), None)


# =========================================================================== the three records
def cycle(chain) -> Dict[str, Any]:
    """The completed correction cycle amendment 1.2.0 requires: both arms' iteration-1 outcomes, OPAQUE closed by
    S4, GLASS opened by S4 and its iteration-2 outcome recorded; the registry's head is that outcome."""
    need = [("iteration_outcome", "glass.iteration1"), ("iteration_outcome", "opaque.iteration1"),
            ("second_iteration", "glass"), ("second_iteration", "opaque"), ("iteration_outcome", "glass.iteration2")]
    found = {f"{k}:{s}": chain.find(k, s) for k, s in need}
    missing = [k for k, v in found.items() if v is None]
    require(not missing, f"the correction cycle is not complete: {missing} missing")
    require(str(found["second_iteration:opaque"]["body"]["decision"]).startswith("not opened"),
            "OPAQUE's second iteration is not closed")
    require(chain.find("iteration_outcome", "opaque.iteration2") is None, "OPAQUE has an iteration-2 outcome")
    head = chain.head()
    require(head["content_sha256"] == found["iteration_outcome:glass.iteration2"]["content_sha256"],
            "the registry's head is not GLASS's iteration-2 outcome: a record was written after the cycle")
    return {k: dict(seq=v["seq"], content_sha256=v["content_sha256"]) for k, v in found.items()}


def register_amendment(registry, sha256: str, *, ledger: Optional[Ledger] = None) -> Dict[str, Any]:
    """Record 1: amendment 1.2.0 and R-1's registration, prospectively, before any R-1 computation. Idempotent."""
    from . import glass_r1 as R1
    ledger = ledger or Ledger(registry=registry)
    require(sha256 == amendment_digest(), f"--sha256 {sha256} is not amendment 1.2.0's LF digest")
    a = amendment()
    existing = ledger.find("amendment")
    if existing is not None:
        require(existing["body"]["amendment"]["sha256_lf"] == sha256, "a different amendment is already registered")
        return dict(status="verified", seq=existing["seq"], content_sha256=existing["content_sha256"])
    chain = registry.verify(inputs=True)
    done = cycle(chain)
    reg = R1.registration()
    head = chain.head()
    body = dict(statement=a["status"], amendment=dict(id=a["id"], version=a["version"], path=AMENDMENT_FILE,
                                                      sha256_lf=sha256),
                registration=R1.registration_pin(), authorization=a["authorization"], cycle=done,
                exposure=a["exposure"], selection_basis=a["selection_basis"], changes=a["changes"],
                completion=a["completion"], refinement=reg["refinement"])
    rec = ledger.register("amendment", body, inputs=[AMENDMENT_FILE, REGISTRATION_FILE, SELF, PIN_FILE],
                          anchor=dict(seq=head["seq"], kind=head["kind"], scope=head["scope"],
                                      content_sha256=head["content_sha256"]))
    return dict(status="registered", seq=rec["seq"], content_sha256=rec["content_sha256"])


def implement(registry, *, runner: str, files: Sequence[str], reason: str,
              ledger: Optional[Ledger] = None) -> Dict[str, Any]:
    """Record 2: the runner and the files its results depend on, sealed after record 1. Idempotent."""
    ledger = ledger or Ledger(registry=registry)
    recs = ledger.verify(inputs=True)
    require(recs and recs[0]["kind"] == "amendment", "register amendment 1.2.0 first (record 1)")
    mod, _, fn = runner.partition(":")
    require(mod.startswith("selective_cascade.corrections.") and fn, f"{runner}: a corrections runner module:function")
    own = mod.replace(".", "/") + ".py"
    require(own in files and reason.strip(), "the runner's own file and a reason are required")
    if len(recs) >= 2:
        r = recs[1]
        require(r["body"]["runner"] == runner and sorted(r["inputs"]) == sorted(set(files)),
                "a different refinement implementation is already registered")
        return dict(status="verified", seq=r["seq"], content_sha256=r["content_sha256"])
    getattr(importlib.import_module(mod), fn)
    rec = ledger.register("refinement_implementation", dict(runner=runner, reason=reason, files=sorted(set(files)),
                                                           amendment=dict(seq=recs[0]["seq"],
                                                                          content_sha256=recs[0]["content_sha256"])),
                          inputs=files)
    return dict(status="registered", seq=rec["seq"], content_sha256=rec["content_sha256"])


def run(registry, spec, *, ledger: Optional[Ledger] = None) -> Dict[str, Any]:
    """Run the sealed R-1 implementation once (resumable); record 3 is written by the runner."""
    ledger = ledger or Ledger(registry=registry)
    recs = ledger.verify(inputs=True)
    if len(recs) == 3:
        o = recs[2]
        return dict(seq=o["seq"], outcome=o["body"]["outcome"], disposition=o["body"]["disposition"],
                    qualified=False, status="already recorded")
    require(len(recs) == 2, "register the amendment (record 1) and the implementation (record 2) first")
    mod, _, fn = recs[1]["body"]["runner"].partition(":")
    getattr(importlib.import_module(mod), fn)(ledger=ledger, registry=registry, spec=spec)
    recs = ledger.verify(inputs=True)
    require(len(recs) == 3, "the runner returned without recording R-1's outcome")
    o = recs[2]
    return dict(seq=o["seq"], outcome=o["body"]["outcome"], disposition=o["body"]["disposition"], qualified=False,
                status="recorded")


def state(registry=None) -> Dict[str, Any]:
    from .. import registry as G
    registry = registry or G.Registry()
    chain = registry.verify(inputs=False)
    led = Ledger(registry=registry)
    recs = led.verify(inputs=False)
    try:
        done = cycle(chain) if not recs else recs[0]["body"]["cycle"]
        complete = True
    except K.ContractError as exc:
        done, complete = str(exc), False
    from .r1_pin import AMENDMENT_LF
    return dict(registry_records=len(chain.records), cycle_complete=complete, cycle=done,
                amendment=dict(sha256_lf=amendment_digest(), pinned=AMENDMENT_LF),
                ledger=[dict(seq=r["seq"], kind=r["kind"], content_sha256=r["content_sha256"]) for r in recs],
                runs=existing_runs(), next=KINDS[len(recs)] if len(recs) < len(KINDS) else None)


# =========================================================================== R-1's run guard
def root() -> Path:
    return runs.root() / ROOT_NAME


def _is_r1(r) -> bool:
    return runs._pin_like(r) and r["id"] == REGISTRATION["id"]


def existing_runs(base: Optional[Path] = None) -> List[str]:
    """Every R-1 run, after classifying every run-named folder of the refinement root, fail closed."""
    base = Path(base or root())
    out = []
    for d in sorted(base.iterdir()) if base.is_dir() else []:
        if not d.is_dir() or not records.RUN_ID.match(d.name):
            continue
        if not (d / f"{PLAN}.json").is_file():
            raise StateError(f"{d.name}: a refinement run folder without a plan; its allocation cannot be established")
        try:
            body = records.read_run_record(d.name, PLAN, root=base)
        except Exception as exc:
            raise StateError(f"{d.name}: its plan does not authenticate ({type(exc).__name__}: {exc})") from None
        r = body.get("run") if isinstance(body.get("run"), Mapping) else {}
        if r.get("run_id") != d.name or r.get("commit") != COMMIT or not d.name.startswith(f"c{COMMIT}_"):
            raise StateError(f"{d.name}: its plan is not this Commit 4 folder's")
        if not _is_r1(body.get("registration")):
            raise StateError(f"{d.name}: its plan names no R-1 registration ({body.get('registration')!r})")
        out.append(d.name)
    return out


def _record_name(what: str) -> str:
    return f"{REGISTRATION['short']}_{what}.json"


def _root_record(what: str, kind: str, extra) -> Optional[Dict[str, Any]]:
    f = root() / _record_name(what)
    if not f.exists():
        return None
    try:
        body = json.loads(f.read_text(encoding="utf-8"))
        sections = {k: v for k, v in body.items() if k != "content_sha256"}
        ok = (records.content_digest(sections) == body.get("content_sha256") and body.get("kind") == kind
              and _is_r1(body.get("registration"))
              and records.check_run_id(body.get("run_id")).startswith(f"c{COMMIT}_") and extra(body))
    except Exception as exc:
        raise StateError(f"{f.name} does not authenticate ({type(exc).__name__}: {exc}): inspect it") from None
    if not ok:
        raise StateError(f"{f.name} does not authenticate: the allocation may be spent; inspect it")
    return body


def reservation() -> Optional[Dict[str, Any]]:
    return _root_record("reservation", RESERVATION_KIND, lambda b: True)


def publication() -> Optional[Dict[str, Any]]:
    return _root_record("publication", PUBLICATION_KIND,
                        lambda b: runs._hex64(b.get("reservation_sha256")) and runs._hex64(b.get("plan_sha256")))


def _pin() -> Dict[str, str]:
    from .glass_r1 import registration_pin
    return registration_pin()


def _write_once(name: str, sections: Mapping[str, Any], refused: str) -> None:
    from .. import opaque_run as P
    P._write_once(root(), name, sections, refused)


def _reserve(run_id: str) -> Dict[str, Any]:
    from feature_research.research_records import _now
    _write_once(_record_name("reservation"),
                dict(kind=RESERVATION_KIND, registration=_pin(), run_id=records.check_run_id(run_id),
                     reserved_utc=_now(), pid=os.getpid()),
                "the R-1 run is already reserved: it is resumed, never started again")
    return reservation()


def _mark_published(run_id: str, plan_sha256: str) -> Dict[str, Any]:
    from feature_research.research_records import _now
    held = reservation()
    require(held is not None and held["run_id"] == run_id, f"{run_id} is not the reserved R-1 run")
    _write_once(_record_name("publication"),
                dict(kind=PUBLICATION_KIND, registration=_pin(), run_id=run_id,
                     reservation_sha256=held["content_sha256"], plan_sha256=plan_sha256, published_utc=_now()),
                "the R-1 run is already published")
    return publication()


def _publish(run_id: str, body: Mapping[str, Any], store_cls, seeds, code_files):
    base = root()
    require(not (base / run_id).exists(), f"{run_id} already exists: it is resumed, never published again")
    stage = base / STAGING
    stage.mkdir(parents=True, exist_ok=True)
    if (stage / run_id).exists():
        if (stage / run_id / "nodes").exists() or any((stage / run_id).glob("node_*")):
            raise StateError(f"the staging copy of {run_id} holds node evidence: inspect it")
        n = len(list(stage.glob(f"{run_id}.abandoned_*"))) + 1
        (stage / run_id).rename(stage / f"{run_id}.abandoned_{n}")
    store_cls(stage, run_id).start(seeds=dict(seeds), plan=dict(body), code_files=tuple(code_files))
    os.rename(stage / run_id, base / run_id)
    store = store_cls(base, run_id)
    saved = store.reopen()
    _mark_published(run_id, saved["content_sha256"])
    return store


@contextmanager
def opened(body: Mapping[str, Any], store_cls, *, seeds: Mapping[str, int], code_files: Sequence[str]) -> Iterator[Any]:
    """``iteration2.opened`` for the refinement root: under its session lock, a new reserved and published run, or the
    reserved run resumed with an unchanged plan."""
    base = root()
    base.mkdir(parents=True, exist_ok=True)
    with runs.session(base):
        held, pub = reservation(), publication()
        if pub is not None and (held is None or pub["run_id"] != held["run_id"]
                                or pub["reservation_sha256"] != held["content_sha256"]):
            raise StateError(f"{_record_name('publication')} does not name the reserved run: inspect both")
        prior = existing_runs()
        if held is None:
            require(pub is None and not prior, f"R-1 runs {prior} exist without a reservation")
            run_id = records.new_run_id(COMMIT)
            _reserve(run_id)
            print(json.dumps(dict(refinement=REGISTRATION["refinement"], run_id=run_id, reserved=True)), flush=True)
            store = _publish(run_id, body, store_cls, seeds, code_files)
        else:
            run_id = held["run_id"]
            require(prior in ([], [run_id]), f"R-1 runs {prior} besides the reserved {run_id}")
            folder = base / run_id
            if pub is None and not folder.exists():
                store = _publish(run_id, body, store_cls, seeds, code_files)
            elif pub is None:
                if (folder / "nodes").exists() or any(folder.glob("node_*")):
                    raise StateError(f"{run_id}: reserved and unpublished, but its folder holds node evidence")
                store = store_cls(base, run_id)
                saved = store.reopen()
                _mark_published(run_id, saved["content_sha256"])
            else:
                require(folder.is_dir(), f"{run_id} was published but its folder is missing: inspect it")
                store = store_cls(base, run_id)
                saved = store.reopen()
                require(pub["plan_sha256"] == saved["content_sha256"], f"{run_id}: its plan is not the published one")
            print(json.dumps(dict(refinement=REGISTRATION["refinement"], run_id=run_id, resumed=True)), flush=True)
        require(records.content_digest(dict(body)) == store.plan()["content_sha256"],
                f"{run_id}: the inputs differ from the run's plan")
        yield store


# =========================================================================== CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    from .. import registry as G
    from .iteration2 import _spec
    ap = argparse.ArgumentParser(prog="python -m selective_cascade.corrections.refinement",
                                 description="PR 48 Step 4A: amendment 1.2.0's single refinement (R-1)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="the cycle, the refinement ledger and R-1's runs (read-only)")
    sub.add_parser("digest", help="amendment 1.2.0's LF SHA-256 (read-only)")
    sub.add_parser("verify", help="the refinement ledger: records, sealed files and local arrays (read-only)")
    s = sub.add_parser("register", help="record 1: register amendment 1.2.0 (prospective)")
    s.add_argument("--sha256", required=True, help="the reviewed amendment's LF SHA-256")
    m = sub.add_parser("implement", help="record 2: seal R-1's runner and files")
    m.add_argument("--runner", required=True)
    m.add_argument("--files", nargs="+", required=True)
    m.add_argument("--reason", required=True)
    r = sub.add_parser("run", help="record 3: run R-1 (resumable)")
    r.add_argument("--evidence", type=Path, nargs="*", default=[])
    p = sub.add_parser("report", help="zero fits: GLASS-A0, G-1, G-2 and R-1 from their sealed records")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frontier", type=Path, default=None, help="pass2_frontier's JSON, for the feasibility bounds")
    c = sub.add_parser("collect", help="zero fits: copy G-2's and R-1's authenticated run records to --out")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--only", choices=("G-2", "R-1"), default=None)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "status":
            out = state()
        elif a.cmd == "digest":
            print(amendment_digest())
            return 0
        elif a.cmd == "verify":
            recs = Ledger().verify(inputs=True, arrays=True)
            out = dict(status="verified", records=len(recs), kinds=[r["kind"] for r in recs],
                       arrays=[r["seq"] for r in recs if r.get("arrays")])
        elif a.cmd == "register":
            out = register_amendment(G.Registry(), a.sha256)
        elif a.cmd == "implement":
            out = implement(G.Registry(), runner=a.runner, files=a.files, reason=a.reason)
        elif a.cmd == "run":
            out = run(G.Registry(), _spec(a.evidence))
        elif a.cmd == "collect":
            from . import r1_report
            out = r1_report.collect_runs(a.out, only=a.only)
        else:
            from . import r1_report
            out = r1_report.write(a.out, frontier=a.frontier)
    except (K.ContractError, StateError) as exc:
        print(f"FAILED: {exc}")
        return 1
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
