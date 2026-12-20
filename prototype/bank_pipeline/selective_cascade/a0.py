"""PR 48 Commit 2: the GLASS-A0 first evaluation (implemented in Step 2A, executed in Step 2B on Windows).

    python -m selective_cascade.a0 --check                authenticate and build every fold's zero-fit inputs; no write
    python -m selective_cascade.a0 --seal-curves          seal the comparator curves (zero fits): a new c2_<id> run
    python -m selective_cascade.a0 --run --curves RUN     plan and execute the first evaluation: a new c2_<id> run
    python -m selective_cascade.a0 --resume RUN           continue an interrupted run (verified work is reused)
    python -m selective_cascade.a0 --status RUN           the run's nodes, charges and records (read-only)
    python -m selective_cascade.a0 --verify RUN           re-derive locks, outer actions and evaluation from the
                                                          receipts and archives (zero fits); require identical content

Run from prototype/bank_pipeline with ``$env:PYTHONHASHSEED = "0"`` (the PR 47 worker environment).

A run is PR 47's node store (``corrected_cascade.store.NodeStore``): the tracked ``plan`` record first; one node per
arbiter fit (``fit_f<k>``), per M3 repeat (``repeat_f<k>``) and for the outer actions (``outer``), each with
write-once contract and attempt files, outputs renamed into place before the node's receipt, and every receipt and
output verified whenever it is read; then the tracked ``a0_locks`` and ``a0_evaluation`` records. Nothing outer is
read before ``a0_locks``; outer labels are released only against the locks, the outer receipt and the comparator-curve
seal. The computational ledger is derived only from write-once evidence (attempt files, receipts, failure records)
and one atomically replaced progress file per fit attempt; any gap fails closed. Outer scoring requires every fold
resolved within the registered ceilings; an unresolved configuration is never scored."""
from __future__ import annotations

import argparse
import json
import os
import threading
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from corrected_cascade.store import NodeStore, StateError, slug
from feature_research import research_records as records
from . import contract as K
from . import curves as CV
from . import glass_a0 as A

REGISTRATION_FILE = "research_logs/pr48/step2a_glass_a0_v1.json"
ID, VERSION = "pr48-step2a-glass-a0", "1.1.1"
FOLDS = tuple(range(5))
PLAN, LOCKS, EVALUATION, OUTER = "plan", "a0_locks", "a0_evaluation", "outer"
CODE = ("selective_cascade/__init__.py", "selective_cascade/contract.py", "selective_cascade/pin.py",
        "selective_cascade/glass_a0.py", "selective_cascade/curves.py", "selective_cascade/a0.py",
        "research_logs/pr48/decision_contract_v1.json")
#: Reused PR 47 procedure files whose LF digests every run records beside the registered ones.
REUSED = ("corrected_cascade/stage2.py", "corrected_cascade/streams.py", "corrected_cascade/execution.py",
          "corrected_cascade/graph.py", "corrected_cascade/store.py", "corrected_stage4/step4a.py",
          "selective5b/selective.py", "glass_pipeline/glass_router/pipeline/glass_router_pipeline.py",
          "glass_pipeline/glass_router/ilp_rule_selector/ilp_rule_selector.py", "stage2_crossfit/evidence.py",
          "stage2_crossfit/runner.py", "shared/features/fitting.py", "feature_research/stage_value.py",
          "feature_research/arbiter_landscape.py")
ARM = "glass"
HEARTBEAT = 30.0
RETRIES = 1                                  # one retry of an interrupted fit (infrastructure), inside the ceilings


def base_node(k: int) -> str:
    return f"fit_f{k}"


def repeat_node(k: int) -> str:
    return f"repeat_f{k}"


FIT_NODES = tuple(base_node(k) for k in FOLDS) + tuple(repeat_node(k) for k in FOLDS)


def require(ok, message: str) -> None:
    K.require(ok, f"GLASS-A0: {message}")


def jsonable(obj):
    from corrected_cascade.execution import jsonable as J
    return J(obj)


def digest(obj) -> str:
    return records.content_digest({"value": jsonable(obj)})


def node_digest(contract: Mapping[str, Any]) -> str:
    """A node contract's digest, as ``NodeStore.begin`` recomputes it."""
    return records.content_digest({"contract": json.loads(json.dumps(jsonable(contract), default=str))})


def array_digest(a) -> str:
    from feature_research.stage4_nested import _array_digest
    return _array_digest(np.asarray(a))


# =========================================================================== registration and inputs
def registration() -> Dict[str, Any]:
    """The Step 2A registration at its pinned canonical digest, bound to the Commit 1 contract."""
    from .a0_pin import SHA256
    reg = json.loads((K.BANK / REGISTRATION_FILE).read_text(encoding="utf-8"))
    got = records.content_digest({"registration": reg})
    require(got == SHA256, f"Step 2A registration digest {got} is not the pinned {SHA256}")
    require((reg.get("id"), reg.get("version")) == (ID, VERSION), "unexpected Step 2A registration identity")
    require(reg["decision_contract"]["canonical_sha256"] == K.SHA256, "registration bound to another contract")
    want = K.registration()["budgets"]["reserved"]["first_evaluation"]["glass_a0"]
    require(all(reg["budget"][k] == want[k] for k in ("configurations", "two_pass_fits", "seconds")),
            "the registered budget differs from the decision contract's reservation")
    return reg


def registration_pin() -> Dict[str, str]:
    from .a0_pin import SHA256
    return dict(id=ID, version=VERSION, canonical_sha256=SHA256)


def code_check(reg: Mapping[str, Any]) -> Dict[str, str]:
    """Every registered Step 2A file has its registered LF SHA-256."""
    from upstream_regeneration.records import file_sha256_lf
    want = reg["code"]["files_sha256_lf"]
    require(tuple(sorted(want)) == tuple(sorted(CODE)), "registered code list differs from the runner's")
    got = {f: file_sha256_lf(K.BANK / f) for f in CODE}
    bad = sorted(f for f in CODE if got[f] != want[f])
    require(not bad, f"Step 2A code differs from the registration: {bad}")
    return got


def settings(reg: Mapping[str, Any], contract: Mapping[str, Any]) -> Dict[str, Any]:
    """The arbiter configuration (amended primary profile, A0 union obligations), its ranker and the GLASS floors,
    checked against the registration (``sha``: the registered settings digest)."""
    from corrected_cascade import stage2
    from dataclasses import asdict
    s = stage2.settings()
    floors = contract["constraints"]["floors"][ARM]
    cfg = A.arbiter_config(s.glass_config, floors)
    rec = dict(config=asdict(cfg), rf_params=s.rf_params, ranker=s.ranker["glass_rf_model"])
    require(digest(rec) == reg["arbiter"]["settings_sha256"], "arbiter settings differ from the registration")
    return dict(cfg=cfg, rf=dict(s.rf_params), ranker=s.ranker["glass_rf_model"], floors=floors,
                sha=reg["arbiter"]["settings_sha256"])


def load(reg: Mapping[str, Any]) -> Dict[str, Any]:
    """The authenticated inputs (zero fits): the Commit 1 boundaries, the accepted PR 47 stream seal, the Step 4A site
    tables (fitting labels through the seal's accessor; outer labels behind the guard), the five outer pools with
    their Step 2A references."""
    from corrected_cascade import execution as EX
    from corrected_cascade import graph as G
    from corrected_cascade.preflight import STEP2A_CONTENT, STEP2A_RUN
    from corrected_cascade.streams import Streams
    from corrected_stage4 import step4a as S
    from shared.features.fitting import FittingPool
    contract = K.registration()
    auth = K.authenticate(contract)
    st = Streams(S.default_root(), S.SEAL["run_id"])
    rec = st.record
    require(rec["content_sha256"] == S.SEAL["content_sha256"]
            == contract["parents"]["records"]["step3b_streams"]["content_sha256"],
            "the stream seal is not the accepted one")
    require(rec["archive"]["sha256"] == S.SEAL["npz_sha256"], "the stream archive is not the accepted one")
    pop = EX.training_population()
    data = S.assemble(st, pop, S.registration())
    asof = records.read_run_record(STEP2A_RUN, "asof_features", root=S.default_root())
    require(asof["content_sha256"] == STEP2A_CONTENT, "the PR 47 Step 2A feature record is not the accepted one")
    pools = {}
    for k in FOLDS:
        m = G.contexts("excluded_block")[f"outer_{k}"].mask(pop.fold)
        pool = FittingPool(pop.X.loc[m], pop.y.loc[m], timeline=pop.timeline)
        want = asof["availability"]["contexts"][f"outer_{k}"]["reference"]["sha256"]
        require(pool.reference.digest() == want, f"outer_{k}: the pool reference differs from PR 47 Step 2A")
        pools[k] = pool
    tables = {k: data["tables"][ARM][k] for k in FOLDS}
    for k in FOLDS:
        require({A.LR_P, A.LR_FLAG, A.EBM_P, A.EBM_FLAG, A.BLOCK} <= set(tables[k]["fit"].columns),
                f"fold {k}: the site table lacks an A0 column")
    return dict(contract=contract, auth=auth, seal=dict(run_id=S.SEAL["run_id"], content_sha256=rec["content_sha256"],
                                                        npz_sha256=rec["archive"]["sha256"]),
                pop=pop, tables=tables, y=data["y"], labels=data["labels"], checks=data["checks"], pools=pools,
                references={k: pools[k].reference.digest() for k in FOLDS})


def release(labels, binding: Mapping[str, str]) -> None:
    """Outer labels, released only against the sealed A0 locks, outer actions and comparator curves (Step 4A's guard:
    its locks and scores slots hold the A0 locks and outer records)."""
    from corrected_stage4 import step4a as S
    require(all(binding.get(n) for n in (LOCKS, OUTER, CV.RECORD)),
            "outer labels are released only against sealed A0 locks, outer actions and comparator curves")
    labels.release({S.RECORDS[1]: binding[LOCKS], S.RECORDS[2]: binding[OUTER], **binding})


def prep_summary(prep: Mapping[str, Any]) -> Dict[str, Any]:
    """The zero-fit part of a fold, as recorded and re-checked whenever it is rebuilt."""
    from stage2_crossfit.inner_features import frame_fingerprint
    rem = prep["remainder"]
    return dict(filter=A.filter_record(prep["filter"]), edges=prep["edges"],
                fitting_rows=int(len(prep["y"])), fitting_positives=int(prep["y"].sum()),
                honest_sha256=array_digest(prep["filter"]["honest"]),
                rows_sha256=array_digest(np.asarray(prep["rows"])),
                remainder=dict(rows=int(rem.sum()), positives=int(prep["y"][rem].sum()),
                               conflicts=int((prep["filter"]["honest"] == A.F_CONFLICT).sum())),
                engineer_reference_sha256=prep["engineer"].reference_.digest(),
                arbiter_frame=None if prep["X_rem"] is None else frame_fingerprint(prep["X_rem"]))


def prepare(data: Mapping[str, Any], floors, k: int) -> Dict[str, Any]:
    t = data["tables"][k]
    return A.prepare(k, data["pools"][k], t["fit"], data["y"][k], floors)




# =========================================================================== the store, the ledger and one attempt
class Store(NodeStore):
    """PR 47's node store for a PR 48 Commit 2 run, plus one durable progress file per fit attempt
    (``nodes/<node>/progress_<n>.json``: temporary file, fsync, atomic replace) written before the attempt file and
    every heartbeat after it: the charge of an attempt that never ended."""

    def start(self, *, seeds: Mapping[str, int], plan: Mapping[str, Any], code_files=()) -> Path:
        self._run = records.start_run(commit=2, seeds=dict(seeds), root=self.root, run_id=self.run_id,
                                      notebook="selective_cascade.a0 (PR 48 Commit 2)", code_files=tuple(code_files))
        return records.write_run_record(self._run, PLAN, dict(plan))

    def attempts(self, name: str) -> List[int]:
        return self._attempts(name)

    def progress(self, name: str, n: int, seconds: float) -> None:
        p = self.node_dir(name) / f"progress_{n}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(dict(node=name, attempt=int(n), seconds=float(seconds)), fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)

    def progressed(self, name: str) -> Dict[int, float]:
        """Every progress file of a node, authenticated by its own node and attempt fields."""
        out, d = {}, self.node_dir(name)
        for p in sorted(d.glob("progress_*.json")) if d.is_dir() else []:
            try:
                v = json.loads(p.read_text(encoding="utf-8"))
                n = int(p.name[len("progress_"):-len(".json")])
            except ValueError:
                raise StateError(f"{name}: unreadable progress file {p.name}") from None
            if v.get("node") != name or v.get("attempt") != n:
                raise StateError(f"{name}: progress file {p.name} is not this attempt's")
            out[n] = float(v["seconds"])
        return out

    def receipt(self, name: str) -> Optional[Dict[str, Any]]:
        """A node's receipt, authenticated (sidecar and content digest), or None."""
        return self.read(f"node_{slug(name)}")

    def failure(self, name: str, n: int) -> Optional[Dict[str, Any]]:
        p = self.node_dir(name) / f"attempt_{n}.failed.json"
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            raise StateError(f"{name}: unreadable failure record of attempt {n}") from None

    def failed_attempts(self, name: str) -> List[int]:
        d = self.node_dir(name)
        return sorted(int(p.name[len("attempt_"):-len(".failed.json")]) for p in d.glob("attempt_*.failed.json")
                      ) if d.is_dir() else []

    def write(self, name: str, body: Mapping[str, Any]) -> Path:
        """A plain write-once record of the run (``a0_locks``, ``a0_evaluation``)."""
        return records.write_run_record(self._run, name, body)

    def read(self, name: str) -> Optional[Dict[str, Any]]:
        if not (self.folder / f"{name}.json").is_file():
            return None
        try:
            return records.read_run_record(self.run_id, name, root=self.root)
        except Exception as exc:
            raise StateError(f"{name}: record does not authenticate: {exc}") from None


class Ledger:
    """The run's charged fits and trainer seconds, derived only from write-once evidence: every fit node's attempt and
    progress files, its receipt and failure records. A completed attempt is charged the larger of its receipt's and its
    progress file's seconds; a failed one the larger of its failure record's and its progress file's; one that never
    ended its last progress plus one heartbeat interval. Attempt numbers must run 1..n without a gap, every attempt
    must have progress, and every receipt and failure record must name a recorded attempt; otherwise the consumption
    cannot be established and the ledger fails closed (``StateError``). The tracked receipts alone are research
    evidence, not a ledger: accounting, recovery and replay need the run's local node store (``nodes/``)."""

    def __init__(self, store: Store, budget: Mapping[str, Any]):
        self.store, self.budget = store, dict(budget)

    def charges(self) -> List[Dict[str, Any]]:
        return [row for name in FIT_NODES for row in self._node_charges(name)]

    def _node_charges(self, name: str) -> List[Dict[str, Any]]:
        """One fit node's charges. Its receipt and failure records are reconciled first, so a node that left any of
        them is never taken for an unused one: each must name an attempt that left its attempt file and progress (a
        progress file alone never authenticates one), and the receipt must match the node's stored contract
        (``NodeStore.stored_contract``) and close its last attempt. A node with no receipt, failure, attempt or
        progress is unused."""
        def broken(why):
            raise StateError(f"{name}: {why}: its consumption cannot be established")
        started, prog = self.store.attempts(name), self.store.progressed(name)
        failed, rec = self.store.failed_attempts(name), self.store.receipt(name)
        nums = sorted(set(started) | set(prog))
        if rec is not None:
            n = rec.get("attempt")
            if rec.get("node") != name or n not in started or n not in prog:
                broken(f"the receipt names attempt {n}, which left no attempt file and progress")
            if n != nums[-1]:
                broken(f"attempt evidence after the completed attempt {n}")
            stored = self.store.stored_contract(name)
            if stored is None or stored["digest"] != rec.get("contract_sha256"):
                broken("the receipt does not match the node's stored contract")
        fails = {}
        for n in failed:
            f = self.store.failure(name, n)
            if f.get("node") != name or f.get("attempt") != n or n not in started or n not in prog \
                    or (rec is not None and rec.get("attempt") == n):
                broken(f"the failure record of attempt {n} names no attempt that left its attempt file and progress")
            fails[n] = f
        if not nums:
            return []
        if nums != list(range(1, nums[-1] + 1)) or not set(started) <= set(prog):
            broken(f"attempts {started} and progress {sorted(prog)} do not account for every attempt")
        rows = []
        for n in nums:
            if rec is not None and rec.get("attempt") == n:
                rows.append(dict(node=name, attempt=n, outcome="completed",
                                 seconds=max(float(rec["record"]["seconds"]), prog[n])))
            elif n in fails:
                rows.append(dict(node=name, attempt=n, outcome=fails[n]["cause"],
                                 seconds=max(float((fails[n].get("record") or {}).get("seconds", 0.)), prog[n])))
            else:
                rows.append(dict(node=name, attempt=n, outcome="interrupted", seconds=prog[n] + HEARTBEAT))
        return rows

    def totals(self) -> Dict[str, Any]:
        c = self.charges()
        ended = [r["seconds"] for r in c if r["outcome"] != "interrupted"]
        return dict(two_pass_fits=len(c), seconds=float(sum(r["seconds"] for r in c)),
                    longest=max(ended) if ended else None, charges=c)

    def exceeded(self, totals: Optional[Mapping[str, Any]] = None) -> Optional[str]:
        """Why the run is beyond a registered ceiling, or None."""
        t = totals or self.totals()
        if t["two_pass_fits"] > self.budget["two_pass_fits"]:
            return f"two-pass fit ceiling: {t['two_pass_fits']} > {self.budget['two_pass_fits']}"
        if t["seconds"] > self.budget["seconds"]:
            return f"seconds ceiling: {t['seconds']:.1f} s > {self.budget['seconds']} s"
        return None

    def admit(self) -> Optional[str]:
        """None when one more fit may start, otherwise why not (registered admission rule)."""
        t = self.totals()
        if t["two_pass_fits"] >= self.budget["two_pass_fits"]:
            return f"two-pass fit ceiling {self.budget['two_pass_fits']} reached"
        need = max(float(self.budget["unit_seconds"]), t["longest"] or 0.0)
        if t["seconds"] + need > self.budget["seconds"]:
            return f"seconds ceiling: {t['seconds']:.0f} charged + {need:.0f} expected > {self.budget['seconds']}"
        return None

    def remaining(self) -> float:
        return float(self.budget["seconds"]) - self.totals()["seconds"]


class CeilingStop(BaseException):
    """A registered ceiling stopped the configuration (admission refused, the seconds ceiling reached during a fit, or
    the single retry spent). A BaseException, so no estimator-level handler can absorb it; the configuration is then
    unresolved and never scored."""


def attempt(store: Store, ledger: Ledger, name: str, contract: Mapping[str, Any], already: float,
            work: Callable[[Any], Tuple]) -> Tuple[str, Dict[str, Any]]:
    """One fit attempt of a node, charged and bounded. Progress is durable before the attempt file and every
    ``HEARTBEAT`` seconds; the attempt may use the seconds the ledger leaves (``remaining``), checked after every
    metered estimator call and solver phase (CBC's per-phase limit is not shortened); reaching them stops the fit
    (``CeilingStop``, failure cause ``ceiling``). ``work(meter)`` returns ("complete", objects, arrays, record) or
    ("fail", cause, error, record); the charged seconds (``already``, the fold preparation, included) go into the
    receipt or the failure record. An interruption leaves the attempt with its last progress."""
    from corrected_cascade import execution as EX
    digest_ = node_digest(contract)
    deadline = ledger.remaining()
    n_next = (store.attempts(name)[-1] + 1) if store.attempts(name) else 1
    store.progress(name, n_next, already)
    n = store.begin(name, jsonable(contract), digest_, worker=f"pid{os.getpid()}")
    require(n == n_next, f"{name}: attempt {n} is not the expected {n_next}")
    t0, stop = perf_counter() - already, threading.Event()

    def mark(seconds):                      # after the first one, a progress write never stops the attempt
        try:
            store.progress(name, n, seconds)
        except OSError:                     # e.g. a reader holding the file open on Windows: the next beat retries
            pass

    def beat():
        while not stop.wait(HEARTBEAT):
            mark(perf_counter() - t0)

    def bound(meter, category):
        if perf_counter() - t0 > deadline:
            raise CeilingStop(f"{name}: the registered seconds ceiling was reached during the fit "
                              f"({deadline:.0f} s were left) after a {category} call")
    th = threading.Thread(target=beat, daemon=True)
    th.start()
    try:
        with EX.Meter(listener=bound) as meter:
            out = work(meter)
    except CeilingStop as exc:
        stop.set()
        th.join()
        seconds = perf_counter() - t0
        mark(seconds)
        store.fail(name, n, cause="ceiling", error=str(exc), record=dict(seconds=seconds))
        raise
    except BaseException:
        stop.set()
        th.join()
        mark(perf_counter() - t0)
        raise
    stop.set()
    th.join()
    seconds = perf_counter() - t0
    if out[0] == "fail":
        _, cause, error, rec = out
        store.fail(name, n, cause=cause, error=error, record=dict(jsonable(rec), seconds=seconds))
        mark(perf_counter() - t0)
        return "failed", store.failure(name, n)
    _, objects, arrays, rec = out
    body = store.complete(name, n, digest_, objects=objects, arrays=arrays, record=dict(jsonable(rec),
                                                                                         seconds=seconds))
    mark(perf_counter() - t0)
    return "completed", body


# =========================================================================== the fit graph and the fit nodes
def fit_graph(reg: Mapping[str, Any]) -> Dict[str, Any]:
    """The fits this configuration can need, before any runs (the budget's basis)."""
    b = reg["budget"]
    return dict(configurations=1, folds=list(FOLDS), zero_fit=reg["fit_graph"]["zero_fit"],
                base=[dict(node=base_node(k), fold=k, unit="glass_two_pass_fit",
                           when="the fold's remainder is not empty") for k in FOLDS],
                conditional=[dict(node=repeat_node(k), fold=k, unit="glass_two_pass_fit",
                                  when=f"a selection of {base_node(k)} ended as an unproven ILP incumbent (M3)")
                             for k in FOLDS],
                maximum=dict(two_pass_fits=b["two_pass_fits"], seconds=b["seconds"]),
                per_fit=reg["fit_graph"]["per_fit"])


def base_contract(plan_sha: str, k: int, prep, settings_sha: str) -> Dict[str, Any]:
    """Fold k's arbiter-fit node: its inputs identity (rebuilt inputs must equal it, or the store refuses as stale)."""
    return dict(kind="a0_base_fit", registration=registration_pin(), plan=plan_sha, fold=k,
                prepare=digest(prep_summary(prep)), settings=settings_sha)


def repeat_contract(k: int, base: Mapping[str, Any], keys: List[str]) -> Dict[str, Any]:
    return dict(kind="a0_m3_repeat", registration=registration_pin(), fold=k, base=base["content_sha256"],
                keys=list(keys))


def _fit(prep, cfg, rf, ranker, outer_index):
    """One arbiter fit and its PR 47 evidence; a raised fit leaves stop evidence (never a fallback)."""
    from stage2_crossfit import evidence as E
    from corrected_cascade import execution as EX
    y = pd.Series(prep["y_rem"], index=prep["X_rem"].index)
    try:
        with EX.worker_environment():
            glass = A.fit_arbiter(prep["X_rem"], prep["y_rem"], prep["provider"], cfg, rf, ranker)
        ev = E.glass_fold_evidence(glass, prep["X_rem"], y, fold=prep["fold"], heldout_index=outer_index,
                                   inner_features=prep["provider"])
        return glass, jsonable(ev), None
    except Exception as exc:                                    # recorded; the fold is then incomplete
        return None, jsonable(E.stop_evidence(E.ARM_GLASS, prep["fold"], exc)), f"{type(exc).__name__}: {exc}"


PATH_CODE = {"uncertain": 0, "pass1": 1, "pass2": 2}


def meter_record(meter) -> Dict[str, Any]:
    return dict(calls=dict(meter.calls), seconds=dict(meter.seconds), cbc=list(meter.details["cbc"]))


def fit_folds(store: Store, data, reg, ledger: Ledger, s) -> None:
    """Every fold's base fit, then every needed M3 repeat; a completed or failed node is never run again, an
    interrupted one gets one retry. Raises ``CeilingStop`` when a ceiling stops the configuration."""
    from corrected_cascade import execution as EX
    from stage2_crossfit import evidence as E
    plan_sha = store.plan()["content_sha256"]
    for k in FOLDS:
        t0 = perf_counter()
        prep = prepare(data, s["floors"], k)
        already = perf_counter() - t0
        if prep["X_rem"] is None:
            continue
        name, contract = base_node(k), base_contract(plan_sha, k, prep, s["sha"])
        status, _ = store.status(name, node_digest(contract))
        if status in ("completed", "failed"):
            continue
        _admit(store, ledger, name, status)

        def work(meter, prep=prep, k=k):
            glass, ev, error = _fit(prep, s["cfg"], s["rf"], s["ranker"], data["tables"][k]["outer"].index)
            rec = dict(fold=k, prepare=prep_summary(prep), evidence=ev, meter=meter_record(meter))
            if glass is None:
                return "fail", "exception", error, rec
            outs = A.arbiter_outputs(glass, prep)
            arrays = dict(rows=np.asarray(prep["X_rem"].index, np.int64),
                          path=np.array([PATH_CODE[d] for d in outs["decisions"]], np.int8))
            rec["arbiter"] = dict(rules=outs["rules"], empty_passes=glass.empty_passes(),
                                  pass2_refusal=getattr(glass, "pass2_refusal_", None),
                                  decisions_sha256=array_digest(arrays["path"]))
            return "complete", {"serving": EX.glass_serving_copy(glass, prep["X_rem"])}, arrays, rec
        attempt(store, ledger, name, contract, already, work)
        _after(ledger)
    for k in FOLDS:
        base = store.receipt(base_node(k))
        if base is None:
            continue
        keys = E.unproven_selections(base["record"]["evidence"])
        if not keys:
            continue
        name, contract = repeat_node(k), repeat_contract(k, base, keys)
        status, _ = store.status(name, node_digest(contract))
        if status in ("completed", "failed"):
            continue
        t0 = perf_counter()
        prep = prepare(data, s["floors"], k)                   # fresh inputs: the identical fit once more
        already = perf_counter() - t0
        require(digest(prep_summary(prep)) == digest(base["record"]["prepare"]),
                f"fold {k}: the rebuilt inputs differ from the base fit's")
        _admit(store, ledger, name, status)

        def work(meter, prep=prep, k=k, keys=keys):
            glass, ev, error = _fit(prep, s["cfg"], s["rf"], s["ranker"], data["tables"][k]["outer"].index)
            m3 = E.m3_record(keys, ev.get("selection_reports") if glass is not None else None, error=error)
            return "complete", {}, {}, dict(fold=k, keys=keys, m3=jsonable(m3), meter=meter_record(meter))
        attempt(store, ledger, name, contract, already, work)
        _after(ledger)


def _admit(store: Store, ledger: Ledger, name: str, status: str) -> None:
    if status == "interrupted" and len(store.attempts(name)) > RETRIES:
        raise CeilingStop(f"{name}: interrupted again after its single retry")
    why = ledger.admit()
    if why is not None:
        raise CeilingStop(f"{name}: {why}")


def _after(ledger: Ledger) -> None:
    """The actual totals after a fit: an overrun of either ceiling stops the configuration (charges kept)."""
    why = ledger.exceeded()
    if why is not None:
        raise CeilingStop(why)


# =========================================================================== locks
def fold_lock(prep, store: Store, plan_sha: str, s, k: int) -> Dict[str, Any]:
    """Fold k's lock from its verified receipts and outputs (no fit): every output digest, the serving copy's rules
    and the fitting decisions are checked before the selections are classified and the candidates locked."""
    from stage2_crossfit.evidence import M3_KEY
    if prep["X_rem"] is None:
        return dict(A.lock_fold(prep), nodes={})
    name, contract = base_node(k), base_contract(plan_sha, k, prep, s["sha"])
    d = node_digest(contract)
    status, detail = store.status(name, d)
    unresolved = lambda why, nodes: dict(fold=k, status="unresolved", candidate=None, reason=why, nodes=nodes)
    if status != "completed":
        why = f"base fit {status}" + (f": {detail.get('cause')}: {detail.get('error')}" if status == "failed" else "")
        return unresolved(why, {name: dict(status=status)})
    base = detail["record"]
    require(digest(prep_summary(prep)) == digest(base["prepare"]), f"fold {k}: rebuilt inputs differ from the fit")
    arrays = store.load_arrays(name, d)
    served = store.load_object(name, "serving", d)
    arb = base["arbiter"]
    served_rules = {p: [r.record() for r in A.rules_of(getattr(served, f"{p}_rules"), prep["X_rem"], prep["y_rem"])]
                    for p in ("pass1", "pass2")}
    require(digest(served_rules) == digest(arb["rules"]),
            f"fold {k}: the serving copy's rules differ from the receipt's")
    require(array_digest(arrays["path"]) == arb["decisions_sha256"]
            and np.array_equal(arrays["rows"], np.asarray(prep["X_rem"].index, np.int64)),
            f"fold {k}: fitting arrays differ from the receipt")
    nodes = {name: dict(status="completed", content_sha256=detail["content_sha256"], attempt=detail["attempt"])}
    ev = dict(base["evidence"])
    from stage2_crossfit.evidence import unproven_selections
    keys = unproven_selections(ev)
    if keys:
        rname = repeat_node(k)
        rstatus, rdetail = store.status(rname, node_digest(repeat_contract(k, detail, keys)))
        nodes[rname] = dict(status=rstatus)
        if rstatus == "completed":
            ev[M3_KEY] = rdetail["record"]["m3"]
            nodes[rname].update(content_sha256=rdetail["content_sha256"], attempt=rdetail["attempt"])
    sel = A.classify_selections(ev, arb["empty_passes"], s["cfg"].pass1_oof_folds, s["cfg"].remainder_min_size)
    decisions = np.array(["uncertain", "pass1", "pass2"])[arrays["path"]]
    out = A.lock_fold(prep, dict(rules=arb["rules"], decisions=decisions), sel)
    cbc = dict(selections=sel.get("selections"), phases=(base.get("meter") or {}).get("cbc"),
               seconds=base.get("seconds"))
    return dict(out, nodes=nodes, cbc=cbc)


def pooled_status(locks: Mapping[int, Mapping[str, Any]]) -> str:
    """locked (every fold), unresolved (any fold incomplete) or infeasible (some fold has no feasible candidate)."""
    st = [locks[k]["status"] for k in FOLDS]
    return "unresolved" if "unresolved" in st else ("infeasible" if "infeasible" in st else "locked")


def lock_record(store: Store, data, s, ledger: Ledger, stop: Optional[str]) -> Dict[str, Any]:
    """The ``a0_locks`` body: every fold's lock, the ledger and its ceilings. Any ceiling overrun or stop makes the
    configuration unresolved, whatever the folds achieved."""
    plan_sha = store.plan()["content_sha256"]
    t = ledger.totals()
    over = ledger.exceeded(t)
    folds = {}
    for k in FOLDS:
        prep = prepare(data, s["floors"], k)
        folds[k] = dict(fold_lock(prep, store, plan_sha, s, k), prepare=prep_summary(prep))
    status = pooled_status(folds)
    if over or stop:
        status = "unresolved"
    return dict(registration=registration_pin(), plan=plan_sha, status=status,
                ceiling=dict(stop=stop, exceeded=over, budget=dict(store.plan()["budget"])),
                ledger=t, folds={str(k): jsonable(folds[k]) for k in FOLDS})


# =========================================================================== outer actions and traces
TRACE_FIELDS = ("lr_p", "ebm_p", "lr_flag", "ebm_flag", "filter_code", "remainder", "router_bits", "predicate_bits",
                "pass1_hits", "pass2_hits", "pass1_first", "pass2_first", "path", "action", "reason")


def outer_actions(data, locks, status: str, floors, rows: np.ndarray, prepared: Mapping[int, Any] = None
                  ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Every fold's outer rows under its lock, aligned to ``rows`` (the sealed common rows): the actions of all three
    candidates, and the traced system (the locked candidate; for a fold without a feasible lock, descriptively, the
    complete candidate). ``action.locked`` exists only when every fold locked. Label-free; every traced action is
    rebuilt from its trace and the lock, whatever its issue path. ``prepared``: each fold's recorded zero-fit inputs
    (``a0_fit_f<k>.prepare``), which the rebuilt ones (engineer included) must equal."""
    require(status in ("locked", "infeasible"), "an unresolved configuration is never scored")
    pos = {int(r): i for i, r in enumerate(rows)}
    n = len(rows)
    out = {c: np.full(n, -9, np.int8) for c in A.CANDIDATES}
    trace = {f: None for f in TRACE_FIELDS}
    fold = np.full(n, -1, np.int8)
    summary = {}
    for k in FOLDS:
        lock = locks[k]
        traced = lock["candidate"] or A.CANDIDATES[2]
        prep = prepare(data, floors, k)
        require(prepared is not None and digest(prep_summary(prep)) == digest(prepared[k]),
                f"fold {k}: rebuilt inputs differ from the fit record")
        t = data["tables"][k]["outer"]
        bins = A.outer_frame(prep, data["pop"].X.loc[t.index], data["pop"].timeline)
        idx = np.array([pos.get(int(r), -1) for r in t.index])
        require((idx >= 0).all(), f"fold {k}: outer rows outside the sealed common rows")
        fold[idx] = k
        args = (t[A.LR_P], t[A.EBM_P], t[A.LR_FLAG], t[A.EBM_FLAG], bins)
        paths = {}
        for c in A.CANDIDATES:
            tr = A.decide(lock, c, *args)
            require(np.array_equal(A.reconstruct(tr, lock, c), tr["action"]),
                    f"fold {k}: {c} actions are not reconstructed from their traces")
            paths[c] = {p: int((tr["path"] == v).sum()) for p, v in A.PATH.items()}
            out[c][idx] = tr["action"]
            if c == traced:
                for f in TRACE_FIELDS:
                    if trace[f] is None:
                        trace[f] = np.zeros(n, np.asarray(tr[f]).dtype)
                    trace[f][idx] = tr[f]
                reasons = sorted(int(v) for v in np.unique(tr["reason"][tr["action"] == A.ABSTAIN]))
        summary[str(k)] = dict(rows=int(len(t)), candidate=lock["candidate"], traced=traced, paths=paths,
                               reconstructed=True, abstention_reasons=reasons,
                               engineer_reference_sha256=prep["engineer"].reference_.digest())
    require((fold >= 0).all() and all((v != -9).all() for v in out.values()), "outer rows not all scored")
    arrays = dict(rows=np.asarray(rows, np.int64), fold=fold, **{f"action.{c}": out[c] for c in A.CANDIDATES},
                  **{f"trace.{f}": trace[f] for f in TRACE_FIELDS})
    if status == "locked":
        arrays["action.locked"] = trace["action"].astype(np.int8)
    return arrays, summary


# =========================================================================== evaluation (after the label release)
def point(y, a, native) -> Dict[str, Any]:
    from selective5b import selective as sel
    nat = sel.count_vector(y, native.astype(np.int8))[:4]
    return sel.from_counts(sel.count_vector(y, a, native), len(y), int(y.sum()), native=nat)


def summarize(p: Mapping[str, Any]) -> Dict[str, Any]:
    keys = ("rows", "positives", "kept", "coverage", "precision", "npv", "effective_recall", "selective_risk",
            "selective_accuracy", "tp", "fp", "fn", "tn", "abstained_positive", "abstained_negative",
            "positive_retention", "negative_retention", "supported", "changed_up_positive", "changed_up_negative",
            "changed_down_positive", "changed_down_negative", "removed_incorrect", "removed_correct")
    out = {k: p.get(k) for k in keys}
    out["enrichment"] = (p.get("enrichment") or {}).get("ratio")
    return out


def by_fold(y, fold, a, native) -> Dict[str, Any]:
    return {str(k): summarize(point(y[fold == k], a[fold == k], native[fold == k])) for k in FOLDS}


def loss_columns(y, a) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row registered loss (FP 1, FN 2) and retention of an action vector."""
    kept = a != -1
    loss = np.where(kept & (a == 1) & (y == 0), 1.0, 0.0) + np.where(kept & (a == 0) & (y == 1), 2.0, 0.0)
    return loss, kept.astype(float)


def comparator(bound_arrays, arm: str, endpoint: str, coverage: float, rows: int):
    """The registered matched comparator of an endpoint and its fixed actions on the common rows."""
    names = [f"{o}" for o in CV.ORDERINGS] if endpoint == "R1" else ["standalone"]
    pts, idx = {}, {}
    for o in names:
        cuts, counts = bound_arrays[f"{arm}.{o}.cuts"], bound_arrays[f"{arm}.{o}.counts"]
        kept = counts.sum(axis=1).sum(axis=1)
        keep = np.flatnonzero(kept > 0)
        pts[o] = CV.risk_points(cuts, counts, rows)
        idx[o] = keep
    m = K.match(pts, coverage)
    if m["status"] != "matched":
        return m, None
    o, cov = m["comparator"]["ordering"], m["comparator"]["coverage"]
    j = [i for i, p in zip(idx[o], pts[o]) if p[0] == cov]
    require(len(j) == 1, "the matched set is not unique on its curve")
    cut = float(bound_arrays[f"{arm}.{o}.cuts"][j[0]])
    if endpoint == "R1":
        d, c = bound_arrays[f"{arm}.native"], bound_arrays[f"{arm}.conf.{o}"]
    else:
        d, c = bound_arrays[f"{arm}.standalone.full"], bound_arrays[f"{arm}.standalone.confidence"]
    a = np.where(np.asarray(c, float) >= cut, d, -1).astype(np.int8)
    return dict(m, cut=cut), a


def interval(values, level: float) -> List[Optional[float]]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return [None, None]
    a = (1 - level) / 2
    return [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))]


def endpoints(y, fold, cand, comps: Mapping[str, Any], contract: Mapping[str, Any]) -> Dict[str, Any]:
    """R1 and R2: relative and absolute selective-risk reductions with paired stratified bootstrap intervals
    (Bonferroni at the candidate's m, and 95%) and fold consistency."""
    from feature_research.stage_value import Replicates
    m = 4                                    # {R1, R2} + A_model(LR) + A_model(EBM) for GLASS-A0
    margin = contract["comparisons"]["margins"]
    rep = Replicates(y, fold)
    lc, kc = loss_columns(y, cand)
    rep.column("cand.loss", lc)
    rep.column("cand.kept", kc)
    for e, (mt, a) in comps.items():
        if a is not None:
            l, kk = loss_columns(y, a)
            rep.column(f"{e}.loss", l)
            rep.column(f"{e}.kept", kk)
    draws = rep.run()
    rc = draws["cand.loss"] / draws["cand.kept"]
    out = {}
    for e, (mt, a) in comps.items():
        if a is None:
            out[e] = dict(match=mt, status="inconclusive: infeasible match", met=False)
            continue
        l, kk = loss_columns(y, a)
        r_ref, r_c = l.sum() / kk.sum(), lc.sum() / kc.sum()
        require(abs(r_ref - mt["comparator"]["risk"]) < 1e-12, f"{e}: comparator actions differ from the curve")
        folds = {}
        for k in FOLDS:
            f = fold == k
            folds[str(k)] = float(l[f].sum() / kk[f].sum() - lc[f].sum() / kc[f].sum())
        rr_draw = draws[f"{e}.loss"] / draws[f"{e}.kept"]
        benefit = rr_draw - rc
        rel = None if r_ref == 0 else (r_ref - r_c) / r_ref
        bonf = interval(benefit, 1 - 0.05 / m)
        positive = sum(v > 0 for v in folds.values())
        met = bool(rel is not None and rel >= margin[e] and bonf[0] is not None and bonf[0] > 0 and positive >= 4)
        out[e] = dict(match=mt, reference_risk=float(r_ref), candidate_risk=float(r_c),
                      relative_reduction=rel, absolute_benefit=float(r_ref - r_c),
                      intervals=dict(bonferroni=dict(level=1 - 0.05 / m, absolute=bonf,
                                                     relative=interval((rr_draw - rc) / rr_draw, 1 - 0.05 / m)),
                                     ninety_five=dict(absolute=interval(benefit, .95))),
                      folds=folds, positive_folds=positive, margin=margin[e],
                      status="met" if met else ("not met: zero reference risk" if rel is None else "not met"),
                      met=met)
    return dict(m=m, K=1, replicates=int(len(rc)), endpoints=out)


def paths_table(y, a, path, native) -> Dict[str, Any]:
    """Outer rows by issue path: support, issued-class quality, and calls changed against the native calls."""
    out = {}
    for p, v in A.PATH.items():
        m = path == v
        yy, aa, nn = y[m], a[m], native[m]
        issued = aa != -1
        out[p] = dict(rows=int(m.sum()), positives=int(yy.sum()),
                      issued_positive=int((aa == 1).sum()), issued_negative=int((aa == 0).sum()),
                      tp=int(((aa == 1) & (yy == 1)).sum()), fp=int(((aa == 1) & (yy == 0)).sum()),
                      fn=int(((aa == 0) & (yy == 1)).sum()), tn=int(((aa == 0) & (yy == 0)).sum()),
                      recovered=int((issued & (aa == yy) & (nn != yy)).sum()),
                      new_errors=int((issued & (aa != yy) & (nn == yy)).sum()),
                      native_errors_abstained=int((~issued & (nn != yy)).sum()))
    return out


def evaluate(data, run_folder: Path, locks_rec, outer_rec, outer_arrays, bound, reg) -> Dict[str, Any]:
    """The Step 2B evaluation record body (labels released against the sealed records)."""
    contract = data["contract"]
    floors = contract["constraints"]["floors"][ARM]
    tol = contract["constraints"]["outer_achievement"]["tolerance"][ARM]
    arr = bound["arrays"]
    rows, fold = np.asarray(arr["rows"]), np.asarray(arr["fold"]).astype(int)
    require(np.array_equal(outer_arrays["rows"], rows) and np.array_equal(outer_arrays["fold"], fold),
            "outer actions are not aligned to the sealed common rows")
    y = np.concatenate([data["labels"].outer(data["tables"][k]["outer"].index) for k in FOLDS])
    order = np.concatenate([data["tables"][k]["outer"].index.to_numpy() for k in FOLDS])
    y = pd.Series(y, index=order).loc[rows].to_numpy().astype(np.int8)
    require(np.array_equal(y, arr["y"]), "released outer labels differ from the sealed curves' labels")
    native = np.asarray(arr[f"{ARM}.native"]).astype(np.int8)
    nat = point(y, native, native)
    binding = {LOCKS: locks_rec["content_sha256"], OUTER: outer_rec["content_sha256"],
               CV.RECORD: bound["content_sha256"]}
    candidates = {c: dict(pooled=summarize(point(y, outer_arrays[f"action.{c}"], native)),
                          folds=by_fold(y, fold, outer_arrays[f"action.{c}"], native)) for c in A.CANDIDATES}
    traced = outer_arrays["trace.action"]
    if locks_rec["status"] != "locked":
        return dict(registration=registration_pin(), decision_contract=K.SHA256, binding=binding,
                    status=locks_rec["status"], native=summarize(nat), candidates=candidates,
                    paths=paths_table(y, traced, outer_arrays["trace.path"], native),
                    disposition=disposition(locks_rec["status"], {}, {}),
                    cbc={k: v.get("cbc") for k, v in locks_rec["folds"].items()},
                    note="no feasible lock in some fold: every value is descriptive; no matched comparison exists")
    a = outer_arrays["action.locked"]
    pooled = point(y, a, native)
    levels = K.achievement(pooled, floors, tol)
    cov = pooled["coverage"]
    comps = {e: comparator(arr, ARM, e, cov, len(rows)) for e in ("R1", "R2")}
    folds = by_fold(y, fold, a, native)
    fold_cov = [folds[str(k)]["coverage"] for k in FOLDS]
    stability = float(np.std(fold_cov, ddof=1))
    enrichment = (pooled.get("enrichment") or {}).get("ratio")
    ends = endpoints(y, fold, a, comps, contract)
    criteria = dict(
        constraints=dict(fitting_locks=locks_rec["status"], levels=levels,
                         disposition=K.constraint_disposition(levels)),
        enrichment=dict(value=enrichment, met=(cov == 1.0) or bool(enrichment is not None and enrichment >= 2.0),
                        not_applicable=bool(cov == 1.0)),
        R1=ends["endpoints"]["R1"]["status"], R2=ends["endpoints"]["R2"]["status"],
        stability=dict(fold_coverage_sd=stability, met=stability <= .05),
        support=dict(pooled=bool(pooled["supported"]), folds={k: bool(v["supported"]) for k, v in folds.items()},
                     met=bool(pooled["supported"]) and all(v["supported"] for v in folds.values())),
        A_model="pending: required ablations (GLASS-A0 without LR, without EBM) run only once every other "
                "criterion is met (budgets.required_ablations; Commit 4B)")
    body = dict(
        registration=registration_pin(), decision_contract=K.SHA256, binding=binding, status="locked",
        pooled=summarize(pooled), native=summarize(nat), folds=folds,
        concession=K.concession(nat["tp"], pooled["tp"], pooled["positives"]),
        floor_concession=K.floor_concession(nat["tp"], floors["effective_recall"], pooled["positives"]),
        starting_npv=dict(target=.967, met=bool(pooled["npv"] is not None and pooled["npv"] >= .967)),
        paths=paths_table(y, a, outer_arrays["trace.path"], native),
        filter_alone=dict(candidates[A.CANDIDATES[0]],
                          rule="the same rows under the filter alone (the arbiter's contribution is the difference)",
                          arbiter_issued=int(((a != -1) & (outer_arrays[f"action.{A.CANDIDATES[0]}"] == -1)).sum())),
        candidates=candidates,
        comparisons=ends, criteria=criteria,
        disposition=disposition(locks_rec["status"], criteria, ends),
        cbc={k: v.get("cbc") for k, v in locks_rec["folds"].items()})
    return body


def disposition(lock_status: str, criteria: Mapping[str, Any], ends: Mapping[str, Any]) -> Dict[str, Any]:
    """The preliminary disposition of the first evaluation (A_model pending)."""
    if lock_status == "unresolved":
        return dict(code="unresolved: first evaluation incomplete")
    if lock_status == "infeasible":
        return dict(code="infeasible", note="no feasible fitting lock in some fold: descriptive only")
    failed, inconclusive = [], []
    d = criteria["constraints"]["disposition"]
    if d.startswith("inconclusive"):
        inconclusive.append("constraints: near-feasible")
    elif d != "met":
        failed.append("constraints")
    for e in ("R1", "R2"):
        s = ends["endpoints"][e]["status"]
        if s.startswith("inconclusive"):
            inconclusive.append(f"{e}: infeasible match")
        elif s != "met":
            failed.append(e)
    for c in ("enrichment", "stability", "support"):
        if not criteria[c]["met"]:
            failed.append(c)
    if failed:
        return dict(code="failed", criteria=failed, inconclusive=inconclusive)
    if inconclusive:
        return dict(code="inconclusive", criteria=inconclusive)
    return dict(code="pending required ablations", note="every non-ablation criterion met; A_model decides")


# =========================================================================== sessions
def implementation(reg: Mapping[str, Any], files: Mapping[str, str]) -> Dict[str, Any]:
    """The implementation identity a seal or run binds: the Step 2A registration and its registered file digests."""
    return dict(step2a=registration_pin(), files_sha256_lf=dict(sorted(files.items())))


def plan(reg, data, curves_run: str, impl: Mapping[str, Any]) -> Dict[str, Any]:
    """Everything fixed before any fit (no outer label, no outcome); the seal must be this implementation's."""
    bound = CV.bind(curves_run, arrays=False, implementation=impl)
    t = data["tables"]
    return dict(registration=registration_pin(), decision_contract=K.SHA256, prototype="GLASS-A0",
                implementation=dict(impl),
                curves=dict(run_id=curves_run, content_sha256=bound["content_sha256"],
                            contract_sha256=bound["contract_sha256"]),
                inputs=dict(seal=data["seal"], population=jsonable(data["pop"].identity),
                            step4a_checks=[c["check"] for c in data["checks"]], references=data["references"],
                            folds={str(k): dict(fit_rows=int(len(t[k]["fit"])), fit_positives=int(data["y"][k].sum()),
                                                outer_rows=int(len(t[k]["outer"]))) for k in FOLDS}),
                arbiter=dict(settings_sha256=reg["arbiter"]["settings_sha256"]),
                fit_graph=fit_graph(reg), budget=dict(reg["budget"]),
                worker=dict(PYTHONHASHSEED=os.environ.get("PYTHONHASHSEED")))


def outer_node(store: Store, data, s, locks_rec, curves: Mapping[str, Any]):
    """The ``outer`` node (zero fits): every fold's outer actions and traces, renamed into place before the receipt.
    A completed node is verified and reused; an interrupted one is recomputed from the sealed locks."""
    locks = {k: locks_rec["folds"][str(k)] for k in FOLDS}
    contract = dict(kind="a0_outer", registration=registration_pin(), locks=locks_rec["content_sha256"],
                    curves=dict(run_id=curves["run_id"], content_sha256=curves["content_sha256"]))
    d = node_digest(contract)
    status, detail = store.status(OUTER, d)
    if status != "completed":
        common = CV.bind(curves["run_id"], content_sha256=curves["content_sha256"], only=("rows",))
        arrays, summary = outer_actions(data, locks, locks_rec["status"], s["floors"],
                                        np.asarray(common["arrays"]["rows"]),
                                        {k: locks[k]["prepare"] for k in FOLDS})
        n = store.begin(OUTER, jsonable(contract), d, worker=f"pid{os.getpid()}")
        store.complete(OUTER, n, d, objects={}, arrays=arrays,
                       record=dict(registration=registration_pin(), status=locks_rec["status"], folds=summary))
        status, detail = store.status(OUTER, d)
    return detail, store.load_arrays(OUTER, d)


def execute(store: Store, data, reg) -> Dict[str, Any]:
    """Every remaining phase of a run, reusing verified work: fits, locks, outer actions, evaluation. The ledger is
    read (fail closed) before anything runs; nothing outer is scored unless the locks resolve every fold within the
    registered ceilings."""
    s = settings(reg, data["contract"])
    saved = store.plan()
    ledger = Ledger(store, saved["budget"])
    ledger.totals()
    lr = store.read(LOCKS)
    if lr is None:
        stop = None
        try:
            fit_folds(store, data, reg, ledger, s)
        except CeilingStop as exc:
            stop = str(exc)
        store.write(LOCKS, lock_record(store, data, s, ledger, stop))
        lr = store.read(LOCKS)
    t = ledger.totals()
    require(digest(t) == digest(lr["ledger"]), "charged work changed after the locks were sealed")
    short = dict(two_pass_fits=t["two_pass_fits"], seconds=round(t["seconds"], 1))
    if lr["status"] == "unresolved" or ledger.exceeded(t):
        return dict(phase="locks", status="unresolved", ledger=short, ceiling=lr["ceiling"],
                    disposition="unresolved: first evaluation incomplete (never scored)")
    outer_rec, outer_arrays = outer_node(store, data, s, lr, saved["curves"])
    ev = store.read(EVALUATION)
    if ev is None:
        full = CV.bind(saved["curves"]["run_id"], content_sha256=saved["curves"]["content_sha256"])
        release(data["labels"], {LOCKS: lr["content_sha256"], OUTER: outer_rec["content_sha256"],
                                 CV.RECORD: full["content_sha256"]})
        store.write(EVALUATION, jsonable(evaluate(data, store.folder, lr, outer_rec, outer_arrays, full, reg)))
        ev = store.read(EVALUATION)
    return dict(phase="evaluation", status=lr["status"], ledger=short, disposition=ev["disposition"])


def announce(run_id: str) -> None:
    """The run id, printed and flushed before any expensive step, with the command that resumes it."""
    print(json.dumps(dict(run_id=run_id, resume=f"python -m selective_cascade.a0 --resume {run_id}")), flush=True)


def _authenticated(fits: bool = True) -> Tuple[Dict[str, Any], Dict[str, str]]:
    reg = registration()
    files = code_check(reg)
    if fits:
        require(os.environ.get("PYTHONHASHSEED") == "0", "set PYTHONHASHSEED=0 before launching (PR 47 environment)")
    return reg, files


def start(curves_run: str) -> str:
    reg, files = _authenticated()
    data = load(reg)
    body = plan(reg, data, curves_run, implementation(reg, files))
    store = Store(K.ROOT, records.new_run_id(2))
    store.start(seeds=dict(random_state=42, bootstrap=4506), plan=body, code_files=CODE + REUSED)
    announce(store.run_id)
    print(json.dumps(dict(run_id=store.run_id, **execute(store, data, reg)), indent=1, default=str), flush=True)
    return store.run_id


def resume(run_id: str) -> None:
    reg, files = _authenticated()
    store = Store(K.ROOT, run_id)
    saved = store.reopen()
    announce(run_id)
    data = load(reg)
    fresh = plan(reg, data, saved["curves"]["run_id"], implementation(reg, files))
    require(records.content_digest(fresh) == saved["content_sha256"], "the inputs differ from the run's plan")
    print(json.dumps(dict(run_id=run_id, **execute(store, data, reg)), indent=1, default=str), flush=True)


def status(run_id: str) -> None:
    """Read-only: every node's stored status, the charges (or why they cannot be established) and the records."""
    store = Store(K.ROOT, run_id)
    saved = store.plan()
    nodes = {}
    for name in FIT_NODES + (OUTER,):
        try:
            stored = store.stored_contract(name)
            if stored is not None:
                st, detail = store.status(name, stored["digest"])
                nodes[name] = dict(status=st, attempts=store.attempts(name), progress=store.progressed(name),
                                   failure=detail if st == "failed" else None)
        except StateError as exc:
            nodes[name] = dict(status="rejected", error=str(exc))
    try:
        t = Ledger(store, saved["budget"]).totals()
        ledger = dict(two_pass_fits=t["two_pass_fits"], seconds=round(t["seconds"], 1), budget=saved["budget"])
    except StateError as exc:
        ledger = dict(error=str(exc))
    recs = {n: (store.read(n) or {}).get("status") for n in (LOCKS, EVALUATION)}
    print(json.dumps(dict(run_id=run_id, nodes=nodes, ledger=ledger, records=recs), indent=1, default=str))


def verify(run_id: str) -> None:
    """Locks, outer actions and evaluation re-derived from the run's verified receipts and archives (zero fits). The
    recorded code files must be unchanged (HEAD may differ: the run's records are committed after it); whether the
    environment is the recorded one is reported."""
    from upstream_regeneration.records import environment
    reg, files = _authenticated(fits=False)
    store = Store(K.ROOT, run_id)
    saved = store.plan()
    code = records.code_identity(code_files=tuple(saved["code"]["files_sha256_lf"]))["files_sha256_lf"]
    require(code == saved["code"]["files_sha256_lf"], "code differs from the files the run recorded")
    data = load(reg)
    fresh = plan(reg, data, saved["curves"]["run_id"], implementation(reg, files))
    require(records.content_digest(fresh) == saved["content_sha256"], "the inputs differ from the run's plan")
    s = settings(reg, data["contract"])
    ledger = Ledger(store, saved["budget"])
    lr = store.read(LOCKS)
    require(lr is not None, "the run has no a0_locks record")
    require(digest(ledger.totals()) == digest(lr["ledger"]), "the charges are not the sealed ones")
    for k in FOLDS:
        prep = prepare(data, s["floors"], k)
        got = dict(fold_lock(prep, store, saved["content_sha256"], s, k), prepare=prep_summary(prep))
        require(digest(got) == digest(lr["folds"][str(k)]), f"fold {k}: the lock is not reproduced from its receipts")
    out = {"locks": lr["status"]}
    orc = store.receipt(OUTER)
    if orc is not None:
        locks = {k: lr["folds"][str(k)] for k in FOLDS}
        common = CV.bind(saved["curves"]["run_id"], content_sha256=saved["curves"]["content_sha256"], only=("rows",))
        arrays, summary = outer_actions(data, locks, lr["status"], s["floors"], np.asarray(common["arrays"]["rows"]),
                                        {k: locks[k]["prepare"] for k in FOLDS})
        stored = store.load_arrays(OUTER, orc["contract_sha256"])
        require(set(arrays) == set(stored) and all(np.array_equal(arrays[n], stored[n]) for n in arrays)
                and digest(summary) == digest(orc["record"]["folds"]), "outer actions are not reproduced")
        out["outer"] = "reproduced"
        ev = store.read(EVALUATION)
        if ev is not None:
            full = CV.bind(saved["curves"]["run_id"], content_sha256=saved["curves"]["content_sha256"])
            release(data["labels"], {LOCKS: lr["content_sha256"], OUTER: orc["content_sha256"],
                                     CV.RECORD: full["content_sha256"]})
            body = jsonable(evaluate(data, store.folder, lr, orc, stored, full, reg))
            require(records.content_digest(body) == ev["content_sha256"], "the evaluation is not reproduced")
            out["evaluation"] = "reproduced"
    print(json.dumps(dict(run_id=run_id, verified=out, environment_matches=environment() == saved["environment"]),
                     indent=1))


def check() -> None:
    """Everything before the first fit, written nowhere: registration, code, settings, inputs, every fold's filter
    and remainder, and the fit graph."""
    reg, _ = _authenticated(fits=False)
    data = load(reg)
    s = settings(reg, data["contract"])
    folds = {}
    for k in FOLDS:
        f = prep_summary(prepare(data, s["floors"], k))
        folds[str(k)] = dict(remainder=f["remainder"], fitting_rows=f["fitting_rows"],
                             deployment=dict(levels=[f["filter"]["negative"]["level"],
                                                     f["filter"]["positive"]["level"]],
                                             cuts=[f["filter"]["cut_negative"], f["filter"]["cut_positive"]]),
                             honest=f["filter"]["honest"])
    print(json.dumps(dict(registration=registration_pin(), folds=folds, fit_graph=fit_graph(reg)), indent=1,
                     default=str))


def seal_curves() -> str:
    """The comparator-curve seal (zero fits), after the Step 2A registration and every registered file authenticate;
    the seal binds that implementation identity."""
    reg, files = _authenticated(fits=False)
    contract = K.registration()
    auth = K.authenticate(contract)
    body, arrays = CV.seal(contract, auth)
    impl = implementation(reg, files)
    store = Store(K.ROOT, records.new_run_id(2))
    store.start(seeds={}, plan=dict(kind="comparator_curve_seal", registration=K.SHA256, implementation=impl,
                                    inputs=body["inputs"]), code_files=CODE + REUSED)
    announce(store.run_id)
    bound = CV.write(store, body, arrays, impl)
    print(json.dumps(dict(run_id=store.run_id, content_sha256=bound["content_sha256"],
                          curves={a: {o: v["sets"] for o, v in c.items()} for a, c in body["curves"].items()}),
                     indent=1), flush=True)
    return store.run_id


def main():
    p = argparse.ArgumentParser(prog="python -m selective_cascade.a0")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--seal-curves", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--resume", metavar="RUN_ID")
    g.add_argument("--status", metavar="RUN_ID")
    g.add_argument("--verify", metavar="RUN_ID")
    p.add_argument("--curves", metavar="RUN_ID", help="the comparator-curve seal the run binds (with --run)")
    args = p.parse_args()
    if args.check:
        check()
    elif args.seal_curves:
        seal_curves()
    elif args.run:
        require(args.curves, "--run needs --curves RUN_ID (seal the comparator curves first)")
        start(args.curves)
    elif args.resume:
        resume(args.resume)
    elif args.status:
        status(args.status)
    else:
        verify(args.verify)


if __name__ == "__main__":
    main()
