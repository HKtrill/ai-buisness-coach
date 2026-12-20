"""PR 48 Commit 3: the OPAQUE-B0 and OPAQUE-A0 first-evaluation runner (Step 3A implementation, Step 3B execution).

One run holds both prototypes and their SHARED first-evaluation allocation (decision contract
``budgets.reserved.first_evaluation.opaque``: B0 <= 60 boosters, A0 <= 200 forests, 3,600 charged seconds together).
Registered order: every OPAQUE-B0 fold fit, then every OPAQUE-A0 fold fit; each prototype's locks are sealed after
its fits; outer actions are computed only after BOTH lock records exist (no outer outcome of one prototype can exist
before the other's configuration and locks are fixed), and outer labels are released only after the outer receipts.

Reused from Commit 2 (``selective_cascade.a0``, unchanged): the node store (``Store``: write-once contracts,
attempts, durable progress, receipts), ``attempt`` (charged, heartbeat, deadline listener, ``CeilingStop``), the
ledger's per-node reconciliation (``Ledger._node_charges``: receipts and failure records must name an attempt that
left its attempt file and progress), the evaluation helpers (points, matched comparators, paired endpoints,
dispositions). Added here: the shared OPAQUE ledger (per-prototype estimator counts from durable per-attempt
estimator reservations written before each estimator starts, reconciled fail closed; per-prototype admission), the
duplicate-run guard (every run folder's plan authenticated, an OS session lock, an exclusive tracked reservation,
atomic run publication and a tracked publication record written before any fit, so a published run whose folder is
lost is never recreated), the seal binding under this registration, and the B0 / A0 fit, lock, outer and evaluation
nodes.

Commands (from ``prototype/bank_pipeline``; PYTHONHASHSEED=0 for anything that fits):
``--check`` (zero fits), ``--run`` (spends the registered allocation once), ``--resume RUN``, ``--status RUN``
(read-only), ``--verify RUN`` (zero fits)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from corrected_cascade.store import StateError
from feature_research import research_records as records

from . import a0 as R
from . import contract as K
from . import curves as CV
from . import glass_a0 as G
from . import opaque as O

REGISTRATION_FILE = "research_logs/pr48/step3a_opaque_v1.json"
ID, VERSION = "pr48-step3a-opaque", "1.2.0"
ARM = "opaque"
FOLDS = tuple(range(5))
PROTOTYPES = O.PROTOTYPES                                   # ("OPAQUE-B0", "OPAQUE-A0"): registered order
SHORT = {"OPAQUE-B0": "b0", "OPAQUE-A0": "a0"}
PLAN, EVALUATION = "plan", "opaque_evaluation"
LOCKS = {p: f"opaque_{SHORT[p]}_locks" for p in PROTOTYPES}
OUTER = {p: f"{SHORT[p]}_outer" for p in PROTOTYPES}
CATEGORY = {"OPAQUE-B0": "xgb_fits", "OPAQUE-A0": "forests"}   # the Meter's estimator category of each prototype
NOTEBOOK = "selective_cascade.opaque_run (PR 48 Commit 3)"
CODE = ("selective_cascade/__init__.py", "selective_cascade/contract.py", "selective_cascade/pin.py",
        "selective_cascade/curves.py", "selective_cascade/a0.py", "selective_cascade/glass_a0.py",
        "selective_cascade/opaque.py", "selective_cascade/opaque_run.py",
        "research_logs/pr48/decision_contract_v1.json")
#: Reused PR 38-47 procedure files whose LF digests every run records beside the registered ones.
REUSED = ("corrected_cascade/stage2.py", "corrected_cascade/streams.py", "corrected_cascade/execution.py",
          "corrected_cascade/graph.py", "corrected_cascade/store.py", "corrected_stage4/step4a.py",
          "selective5b/selective.py", "blackbox_pipeline/models/rf_router/router/two_pass.py",
          "blackbox_pipeline/models/rf_router/router/base.py", "blackbox_pipeline/models/rf_router/forest.py",
          "blackbox_pipeline/models/rf_router/thresholds/solver.py",
          "blackbox_pipeline/models/rf_router/thresholds/bandscan.py",
          "blackbox_pipeline/models/rf_router/oof/eligibility.py", "blackbox_pipeline/models/rf_router/oof/scorer.py",
          "blackbox_pipeline/models/rf_router/config.py", "blackbox_pipeline/models/rf_router/constraints.py",
          "blackbox_pipeline/models/meta_xgb/estimator.py", "stage2_crossfit/evidence.py",
          "stage2_crossfit/runner.py", "stage2_crossfit/inner_features.py", "shared/features/fitting.py",
          "feature_research/stage_value.py", "feature_research/arbiter_landscape.py")


def require(ok, message: str) -> None:
    K.require(ok, f"OPAQUE: {message}")


digest, node_digest, array_digest, jsonable = R.digest, R.node_digest, R.array_digest, R.jsonable


def fit_node(p: str, k: int) -> str:
    return f"{SHORT[p]}_fit_f{k}"


def fit_nodes(upto: Optional[str] = None) -> Tuple[str, ...]:
    """Fit nodes in registered order, through prototype ``upto`` (all when None)."""
    out = []
    for p in PROTOTYPES:
        out += [fit_node(p, k) for k in FOLDS]
        if p == upto:
            break
    return tuple(out)


def prototype_of(name: str) -> str:
    return next(p for p in PROTOTYPES if name.startswith(SHORT[p] + "_"))


# =========================================================================== registration, code, settings
def registration() -> Dict[str, Any]:
    """The Step 3A registration at its pinned canonical digest, bound to the Commit 1 contract and its reservation."""
    from .opaque_pin import SHA256
    reg = json.loads((K.BANK / REGISTRATION_FILE).read_text(encoding="utf-8"))
    got = records.content_digest({"registration": reg})
    require(got == SHA256, f"Step 3A registration digest {got} is not the pinned {SHA256}")
    require((reg.get("id"), reg.get("version")) == (ID, VERSION), "unexpected Step 3A registration identity")
    require(reg["decision_contract"]["canonical_sha256"] == K.SHA256, "registration bound to another contract")
    want = K.registration()["budgets"]["reserved"]["first_evaluation"]["opaque"]
    b = reg["budget"]
    require(b["seconds"] == want["seconds"]
            and b["estimators"]["OPAQUE-A0"]["ceiling"] == want["a0"]["forests"]
            and b["estimators"]["OPAQUE-B0"]["ceiling"] == want["b0"]["boosters"]
            and b["configurations"] == {"OPAQUE-A0": want["a0"]["configurations"],
                                        "OPAQUE-B0": want["b0"]["configurations"]},
            "the registered budget differs from the decision contract's reservation")
    return reg


def registration_pin() -> Dict[str, str]:
    from .opaque_pin import SHA256
    return dict(id=ID, version=VERSION, canonical_sha256=SHA256)


def code_check(reg: Mapping[str, Any]) -> Dict[str, str]:
    """Every registered Step 3A file (the reused Commit 1-2 files included) has its registered LF SHA-256."""
    from upstream_regeneration.records import file_sha256_lf
    want = reg["code"]["files_sha256_lf"]
    require(tuple(sorted(want)) == tuple(sorted(CODE)), "registered code list differs from the runner's")
    got = {f: file_sha256_lf(K.BANK / f) for f in CODE}
    bad = sorted(f for f in CODE if got[f] != want[f])
    require(not bad, f"Step 3A code differs from the registration: {bad}")
    return got


def settings_record(contract: Mapping[str, Any]) -> Dict[str, Any]:
    """Both prototypes' fixed configuration: B0's per-fold Meta-XGBoost parameters (the PR 47 Step 4A OPAQUE Meta
    winner of that fold, read from the authenticated parent record) and A0's RF configuration (the PR 37 frozen profile
    with the OPAQUE floors). ``record`` is what the registration's ``settings_sha256`` digests."""
    from corrected_cascade import stage2
    floors = contract["constraints"]["floors"][ARM]
    locks = K.read_parent(contract, "step4a_locks")
    sites = locks["sites"][ARM]
    params = {k: dict(sites[str(k)]["reference"]["params"]) for k in FOLDS}
    winners = {k: int(sites[str(k)]["reference"]["winner"]) for k in FOLDS}
    cfg = O.a0_config(stage2.settings().rf_config_factory(), floors)
    rec = dict(b0=dict(params={str(k): params[k] for k in FOLDS}, winners={str(k): winners[k] for k in FOLDS},
                       inputs=list(O.SCORES), heads=list(O.HEADS), inner="corrected_stage4.step4a.inner_folds"),
               a0=dict(config=cfg.to_dict(), inputs="RF_FEATURES_BINARY + score predicates",
                       score_predicates=O.score_predicate_names()))
    return dict(floors=dict(floors), params=params, winners=winners, cfg=cfg, record=rec, sha=digest(rec))


def settings(reg: Mapping[str, Any], contract: Mapping[str, Any]) -> Dict[str, Any]:
    """The fixed configuration, refused unless its digest is the registered one."""
    s = settings_record(contract)
    require(s["sha"] == reg["settings_sha256"], "prototype settings differ from the registration")
    return s


# =========================================================================== authenticated inputs (zero fits)
def load(reg: Mapping[str, Any]) -> Dict[str, Any]:
    """The Commit 1 boundaries, the accepted PR 47 stream seal, the Step 4A OPAQUE site tables (fitting labels through
    the seal's accessor; outer labels behind the guard), the PR 47 inner plans, and the five outer pools with their
    PR 47 Step 2A references. Router columns are never read."""
    from corrected_cascade import execution as EX
    from corrected_cascade import graph as GR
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
        m = GR.contexts("excluded_block")[f"outer_{k}"].mask(pop.fold)
        pool = FittingPool(pop.X.loc[m], pop.y.loc[m], timeline=pop.timeline)
        want = asof["availability"]["contexts"][f"outer_{k}"]["reference"]["sha256"]
        require(pool.reference.digest() == want, f"outer_{k}: the pool reference differs from PR 47 Step 2A")
        pools[k] = pool
    tables = {k: {s: data["tables"][ARM][k][s][[O.S1, O.S3, O.F1, O.F3, O.BLOCK]] for s in ("fit", "outer")}
              for k in FOLDS}
    return dict(contract=contract, auth=auth, seal=dict(run_id=S.SEAL["run_id"], content_sha256=rec["content_sha256"],
                                                        npz_sha256=rec["archive"]["sha256"]),
                pop=pop, tables=tables, y=data["y"], inner=data["inner"], labels=data["labels"],
                checks=data["checks"], pools=pools, references={k: pools[k].reference.digest() for k in FOLDS})


def bind_seal(reg: Mapping[str, Any], *, arrays: bool = False, only=None) -> Dict[str, Any]:
    """The accepted comparator-curve seal through ``curves.bind`` at its registered content digest; the seal must be
    the Step 2A implementation's (it is not regenerated for Step 3A) and hold the OPAQUE curves."""
    s = reg["curves"]
    bound = CV.bind(s["run_id"], content_sha256=s["content_sha256"], arrays=arrays, only=only)
    require(bound["contract_sha256"] == s["contract_sha256"], "the seal's node contract is not the registered one")
    require(digest(bound["implementation"]) == digest(s["implementation"]),
            "the seal was made by another implementation than the registered Step 2A one")
    require(ARM in (bound["record"].get("curves") or {}), "the seal lacks the OPAQUE curves")
    return bound


# =========================================================================== per-fold inputs (zero fits)
def prepare_b0(data, k: int) -> Dict[str, Any]:
    t = data["tables"][k]["fit"]
    y = np.asarray(data["y"][k]).astype(int)
    inner = np.asarray(data["inner"][k]).astype(int)
    require(len(t) == len(y) == len(inner) and t.index.is_unique, f"fold {k}: fitting rows, labels and inner plan")
    require(k not in set(t[O.BLOCK]) and len(set(t[O.BLOCK])) == 4, f"fold {k}: fitting rows are not the other blocks")
    return dict(fold=k, rows=t.index, y=y, inner=inner, Z=O.head_inputs(t))


def prepare_a0(data, k: int) -> Dict[str, Any]:
    """The arbiter's frame on the fold's Stage 4 fitting rows F: the pool engineer's 29 ordered bins (context H u E,
    as the PR 47 router of this fold) and the two upstream probabilities; the label-excluded inner-fold provider
    (each inner fold's bins without its labels, probabilities appended unchanged: ``glass_a0.RemainderInnerBins``)."""
    from shared.features.fitting import rows_sha256
    t = data["tables"][k]["fit"]
    pool = data["pools"][k]
    y = np.asarray(data["y"][k]).astype(int)
    require(len(t) == len(y) and t.index.is_unique, f"fold {k}: fitting rows and labels")
    where = pd.Index(pool.X_fit.index).get_indexer(t.index)
    require((where >= 0).all(), f"fold {k}: Stage 4 fitting rows outside the pool's fitting rows")
    require(np.array_equal(pool.y_fit.to_numpy().astype(int)[where], y), f"fold {k}: labels differ from the pool's")
    router = pool.router_engineer()
    engineer = router.fit(pool.X_fit, pool.y_fit)
    base = pool.router_inner_features(router)(pool.X_fit, pool.y_fit)
    require(base.engineer is engineer, f"fold {k}: the provider does not reuse the router's engineer")
    bins = base.base_bins.iloc[where]
    bins.index = t.index
    edges = {f: O.band_edges(t[c]) for f, c in O.SCORE_FAMILIES}
    X = O.arbiter_frame(bins, t, edges)
    provider = G.RemainderInnerBins(base, pool.X_fit.index, pool.y_fit.to_numpy(), X, y,
                                    X[O.score_predicate_names()])
    return dict(fold=k, rows=t.index, y=y, X=X, edges=edges, engineer=engineer, provider=provider,
                split_fp=rows_sha256(np.sort(np.asarray(t.index)))[:16])


def prep_summary(p: str, prep: Mapping[str, Any]) -> Dict[str, Any]:
    """The zero-fit part of a fold, recorded in its fit receipt and re-checked whenever it is rebuilt."""
    from stage2_crossfit.inner_features import frame_fingerprint
    out = dict(fitting_rows=int(len(prep["y"])), fitting_positives=int(np.sum(prep["y"])),
               rows_sha256=array_digest(np.asarray(prep["rows"], np.int64)))
    if p == "OPAQUE-B0":
        out.update(inner_sha256=array_digest(prep["inner"].astype(np.int8)), inputs=frame_fingerprint(prep["Z"]))
    else:
        out.update(arbiter_frame=frame_fingerprint(prep["X"]), columns=list(prep["X"].columns), edges=prep["edges"],
                   engineer_reference_sha256=prep["engineer"].reference_.digest(), split_fingerprint=prep["split_fp"])
    return out


def prepare(p: str, data, k: int) -> Dict[str, Any]:
    return prepare_b0(data, k) if p == "OPAQUE-B0" else prepare_a0(data, k)


# =========================================================================== store and the shared ledger
#: The fields of a durable estimator-count file, exactly.
COUNT_FIELDS = ("node", "attempt", "category", "allowed", "count")


def _count_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


class AccountingStop(BaseException):
    """An estimator could not be reserved durably, or one started without its reservation: the attempt stops before
    any unrecorded estimator can start. A BaseException, so no estimator-level handler (and not the Meter, which
    swallows listener ``Exception``s) can absorb it; the attempt is left interrupted, charged its reservations, and
    gets its single retry inside the ceilings."""


class Store(R.Store):
    """The Commit 2 store (write-once nodes, durable progress), for a Commit 3 run, plus one durable estimator-count
    file per fit attempt (``nodes/<node>/estimators_<n>.json``: temporary file, fsync, atomic replace). It is written
    with count 0 and the attempt's allowance BEFORE the attempt's progress and attempt files, and it is raised to j
    before estimator j starts (a reservation): its count is never below the estimators the attempt started."""

    def start(self, *, seeds: Mapping[str, int], plan: Mapping[str, Any], code_files=()) -> Path:
        self._run = records.start_run(commit=3, seeds=dict(seeds), root=self.root, run_id=self.run_id,
                                      notebook=NOTEBOOK, code_files=tuple(code_files))
        return records.write_run_record(self._run, PLAN, dict(plan))

    def count(self, name: str, n: int, category: str, allowed: int, value: int) -> None:
        if not (_count_int(n) and n >= 1 and _count_int(allowed) and _count_int(value)):
            raise StateError(f"{name}: refusing an impossible estimator count {value!r} / {allowed!r} (attempt {n!r})")
        p = self.node_dir(name) / f"estimators_{n}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(dict(node=name, attempt=int(n), category=category, allowed=int(allowed), count=int(value)), fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)

    def counted(self, name: str) -> Dict[int, Dict[str, Any]]:
        """Every estimator-count file of a node, authenticated by its own fields: exactly the registered fields, its
        node, its attempt (the file's number), a category, and non-negative integer allowance and count."""
        out, d = {}, self.node_dir(name)
        for p in sorted(d.glob("estimators_*.json")) if d.is_dir() else []:
            stem = p.name[len("estimators_"):-len(".json")]
            if not stem.isdigit() or int(stem) < 1:
                raise StateError(f"{name}: unexpected estimator file {p.name}")
            n = int(stem)
            try:
                v = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                raise StateError(f"{name}: unreadable estimator file {p.name}") from None
            if not isinstance(v, dict) or set(v) != set(COUNT_FIELDS):
                raise StateError(f"{name}: estimator file {p.name} does not have exactly the fields {COUNT_FIELDS}")
            if v["node"] != name or v["attempt"] != n or isinstance(v["attempt"], bool):
                raise StateError(f"{name}: estimator file {p.name} is not this attempt's")
            if not isinstance(v["category"], str) or not _count_int(v["allowed"]) or not _count_int(v["count"]):
                raise StateError(f"{name}: estimator file {p.name} holds an impossible count "
                                 f"({v['count']!r} of {v['allowed']!r} {v['category']!r})")
            out[n] = dict(category=v["category"], allowed=v["allowed"], count=v["count"])
        return out


class Ledger(R.Ledger):
    """The run's shared charges, derived only from write-once evidence: the Commit 2 reconciliation of every fit
    node's attempt and progress files, receipt and failure records, plus every attempt's durable estimator count.

    Each attempt is charged its durable count, which is never below the estimators it started (they are reserved
    before they start). A receipt or failure record that states a count must equal it. Every attempt with attempt or
    progress evidence must have a count file of the node's category, allowing at most the node's registered count.
    A count file without attempt or progress evidence is only the next attempt's reservation (count 0); any other
    one, an unknown node's file, a missing count, a conflicting record or an impossible value cannot establish the
    consumption, and the ledger fails closed (``StateError``). A count above its attempt's allowance is a recorded
    overrun: charged as recorded, never clamped, and reported by ``exceeded``. Every prototype's totals are taken
    through it in registered order (B0, then B0 and A0), so a ceiling a later prototype exceeds never moves an
    earlier prototype's accounting."""

    def per_node(self, p: str) -> int:
        return int(self.budget["estimators"][p]["per_fold"])

    def _broken(self, name: str, why: str):
        raise StateError(f"{name}: {why}: its estimator consumption cannot be established")

    def _orphans(self) -> None:
        from corrected_cascade.store import slug
        d = self.store.folder / "nodes"
        known = {slug(n) for n in fit_nodes()}
        for f in sorted(d.glob("*/estimators_*")) if d.is_dir() else []:
            if f.parent.name not in known:
                self._broken(f.parent.name, f"estimator evidence {f.name} outside every registered fit node")

    def _estimator_rows(self, name: str, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        p = prototype_of(name)
        cat, per = CATEGORY[p], self.per_node(p)
        counts = self.store.counted(name)
        for n, v in counts.items():
            if v["category"] != cat:
                self._broken(name, f"the estimator file of attempt {n} counts {v['category']}, not {cat}")
            if v["allowed"] > per:
                self._broken(name, f"attempt {n} was allowed {v['allowed']} {cat}, above the registered {per}")
        started = self.store.attempts(name)
        if started != list(range(1, len(started) + 1)):
            self._broken(name, f"its attempt files {started} are not 1..{len(started)}")
        evidenced = {r["attempt"] for r in rows}
        nxt = len(started) + 1
        early = sorted(evidenced - set(started))         # progress without an attempt file
        if early and early != [nxt]:
            self._broken(name, f"progress of attempts {early} without their attempt files")
        rec = self.store.receipt(name)
        open_ = rec is None and not (started and started[-1] in self.store.failed_attempts(name))
        for n, v in counts.items():
            if n in started:
                continue
            # No attempt file: estimators start only inside an attempt, after its attempt file exists, so this can
            # only be the next attempt's zero reservation, before or after its progress (an interruption before the
            # attempt began), on a node that can still start one.
            if n not in evidenced and not (n == nxt and v["count"] == 0 and open_):
                self._broken(name, f"the estimator count of attempt {n} ({v['count']}) has no attempt or progress "
                                   "evidence")
            if v["count"] != 0 or n != nxt or not open_:
                self._broken(name, f"attempt {n} records {v['count']} {cat} but left no attempt file")
        out = []
        for r in rows:
            n = r["attempt"]
            if n not in counts:
                self._broken(name, f"attempt {n} left no estimator count")
            c, recorded = counts[n]["count"], None
            if r["outcome"] == "completed":
                recorded = ((self.store.receipt(name) or {}).get("record") or {}).get("estimators")
                if recorded is None:
                    self._broken(name, "the receipt records no estimator count")
            elif r["outcome"] != "interrupted":
                recorded = ((self.store.failure(name, n) or {}).get("record") or {}).get("estimators")
            if recorded is not None and (not _count_int(recorded) or recorded != c):
                self._broken(name, f"attempt {n}: its record states {recorded!r} {cat}, its durable count {c}")
            out.append(dict(r, estimators=c, allowed=counts[n]["allowed"], overrun=c > counts[n]["allowed"]))
        return out

    def charges(self, upto: Optional[str] = None) -> List[Dict[str, Any]]:
        self._orphans()
        out = []
        for name in fit_nodes(upto):
            for row in self._estimator_rows(name, self._node_charges(name)):
                out.append(dict(row, prototype=prototype_of(name)))
        return out

    def totals(self, upto: Optional[str] = None) -> Dict[str, Any]:
        c = self.charges(upto)
        per = {}
        for p in PROTOTYPES:
            rows = [r for r in c if r["prototype"] == p]
            ended = [r["seconds"] for r in rows if r["outcome"] != "interrupted"]
            per[p] = dict(fits=len(rows), estimators=int(sum(r["estimators"] for r in rows)),
                          seconds=float(sum(r["seconds"] for r in rows)), longest=max(ended) if ended else None)
            if p == upto:
                break
        return dict(seconds=float(sum(r["seconds"] for r in c)), prototypes=per, charges=c)

    def exceeded(self, totals: Optional[Mapping[str, Any]] = None, upto: Optional[str] = None) -> Optional[str]:
        """Why the work through ``upto`` is beyond a registered ceiling (a recorded per-attempt overrun included),
        or None."""
        t = totals or self.totals(upto)
        for r in t["charges"]:
            if r["overrun"]:
                return (f"{r['node']} attempt {r['attempt']}: {r['estimators']} {CATEGORY[r['prototype']]} exceed the "
                        f"{r['allowed']} it was allowed")
        for p, v in t["prototypes"].items():
            cap = self.budget["estimators"][p]["ceiling"]
            if v["estimators"] > cap:
                return f"{p} estimator ceiling: {v['estimators']} > {cap} {CATEGORY[p]}"
        if t["seconds"] > self.budget["seconds"]:
            return f"shared seconds ceiling: {t['seconds']:.1f} s > {self.budget['seconds']} s"
        return None

    def admit(self, p: str = PROTOTYPES[0]) -> Optional[str]:
        """None when one more fit of prototype ``p`` may start, otherwise why not: no recorded overrun, its estimator
        ceiling must hold the node's registered count, and the shared seconds must hold max(unit, the prototype's
        longest ended fit)."""
        t = self.totals()
        over = self.exceeded(t)
        if over is not None:
            return over
        v = t["prototypes"][p]
        cap = self.budget["estimators"][p]["ceiling"]
        if v["estimators"] + self.per_node(p) > cap:
            return f"{p} estimator ceiling: {v['estimators']} charged + {self.per_node(p)} > {cap}"
        need = max(float(self.budget["unit_seconds"][p]), v["longest"] or 0.0)
        if t["seconds"] + need > self.budget["seconds"]:
            return (f"shared seconds ceiling: {t['seconds']:.0f} charged + {need:.0f} expected > "
                    f"{self.budget['seconds']}")
        return None

    def remaining(self) -> float:
        return float(self.budget["seconds"]) - self.totals()["seconds"]


def _metered_entry(category: str) -> Tuple[Any, str]:
    """The class and attribute the Meter wraps for an estimator category (``execution.METERED``)."""
    import importlib
    from corrected_cascade import execution as EX
    hits = [(module, qual) for c, module, qual, _ in EX.METERED if c == category]
    require(len(hits) == 1 and "." in hits[0][1], f"no single metered estimator entry for {category}")
    module, qual = hits[0]
    cls, attr = qual.split(".", 1)
    return getattr(importlib.import_module(module), cls), attr


def _guarded(store: Store, name: str, p: str, cap: int, inner):
    """The node's work under estimator reservations. Before estimator j of the prototype's category starts, its
    attempt's durable count is raised to j; if that write fails, or j would exceed ``cap`` (the estimators this
    attempt may use), estimator j is not started (``AccountingStop`` or ``CeilingStop``). After every call the Meter's
    count must not exceed the reservations (an estimator that bypassed the reservation stops the attempt)."""
    cat = CATEGORY[p]
    owner, attr = _metered_entry(cat)

    def work(meter):
        n = store.attempts(name)[-1]
        if store.counted(name).get(n) != dict(category=cat, allowed=int(cap), count=0):
            raise AccountingStop(f"{name}: attempt {n} has no durable estimator reservation; nothing was started")
        reserved = [0]
        own = attr in owner.__dict__                       # the Meter's wrapper of the estimator's fit, when active
        metered = getattr(owner, attr)

        def reserve_then_fit(*args, **kwargs):
            started = int(meter.calls.get(cat, 0))
            if started != reserved[0]:
                raise AccountingStop(f"{name}: {started} {cat} started but {reserved[0]} were reserved")
            if started + 1 > cap:
                raise R.CeilingStop(f"{name}: {cat} {started + 1} would exceed the {cap} this attempt may use; "
                                    "it was not started")
            try:
                store.count(name, n, cat, cap, started + 1)
            except OSError as exc:
                raise AccountingStop(f"{name}: {cat} {started + 1} was not started: its reservation could not be made "
                                     f"durable ({type(exc).__name__}: {exc})") from None
            reserved[0] = started + 1
            return metered(*args, **kwargs)

        prev = meter.listener

        def listener(m, c):
            if c == cat and int(m.calls.get(cat, 0)) > reserved[0]:
                v = int(m.calls[cat])
                try:                                       # best effort: record what ran before stopping
                    store.count(name, n, cat, cap, v)
                except OSError:
                    pass
                raise AccountingStop(f"{name}: {v} {cat} ran but only {reserved[0]} were reserved")
            if prev is not None:
                prev(m, c)
        meter.listener = listener
        setattr(owner, attr, reserve_then_fit)
        try:
            return inner(meter)
        finally:
            if own:
                setattr(owner, attr, metered)
            else:
                delattr(owner, attr)
    return work


def _admit(store: Store, ledger: Ledger, p: str, name: str, status: str) -> int:
    """Admission of one fit attempt: one retry of an interrupted node, then the prototype's estimator ceiling and
    the shared seconds. Returns the estimators this attempt may use."""
    if status == "interrupted" and len(store.attempts(name)) > R.RETRIES:
        raise R.CeilingStop(f"{name}: interrupted again after its single retry")
    why = ledger.admit(p)
    if why is not None:
        raise R.CeilingStop(f"{name}: {why}")
    t = ledger.totals()["prototypes"][p]
    return min(ledger.per_node(p), int(ledger.budget["estimators"][p]["ceiling"]) - t["estimators"])


def _after(ledger: Ledger, p: str) -> None:
    why = ledger.exceeded(upto=p)
    if why is not None:
        raise R.CeilingStop(why)


def run_fit_node(store: Store, ledger: Ledger, p: str, name: str, contract: Mapping[str, Any], already: float,
                 inner) -> str:
    """One fit node: a completed or failed node is never run again; otherwise admission, the attempt's durable
    estimator reservation (count 0, its allowance) BEFORE its progress and attempt files, then the charged attempt
    (``R.attempt``) under reservations. Raises ``CeilingStop`` when a ceiling stops the prototype."""
    status, _ = store.status(name, node_digest(contract))
    if status in ("completed", "failed"):
        return status
    cap = _admit(store, ledger, p, name, status)      # reconciles every node's evidence first: nothing is overwritten
    n = len(store.attempts(name)) + 1                 # the number R.attempt will use (attempt files are 1..n-1)
    carried = 0.0
    early = store.progressed(name).get(n)
    if early is not None:
        # An earlier session stopped after this number's progress, before its attempt file (its reservation is
        # zero: reconciled above). R.attempt rewrites that progress, so its charge carries into this attempt's.
        carried = early + R.HEARTBEAT
    store.count(name, n, CATEGORY[p], cap, 0)
    out, _ = R.attempt(store, ledger, name, contract, already + carried, _guarded(store, name, p, cap, inner))
    _after(ledger, p)
    return out


# =========================================================================== fit nodes
def node_contract(p: str, plan_sha: str, k: int, summary, settings_sha: str) -> Dict[str, Any]:
    return dict(kind=f"opaque_{SHORT[p]}_fit", registration=registration_pin(), plan=plan_sha, fold=k,
                prepare=digest(summary), settings=settings_sha)


def _b0_work(prep, s, k):
    from corrected_cascade import execution as EX

    def work(meter):
        rec = dict(fold=k, prepare=prep_summary("OPAQUE-B0", prep), params=s["params"][k], winner=s["winners"][k])
        try:
            with EX.worker_environment():
                fit = O.fit_heads(prep["Z"], prep["y"], prep["inner"], s["params"][k], s["floors"])
        except Exception as exc:
            rec.update(estimators=int(meter.calls.get(CATEGORY["OPAQUE-B0"], 0)), meter=R.meter_record(meter))
            return "fail", "exception", f"{type(exc).__name__}: {exc}", rec
        rec.update(heads=fit["records"], estimators=int(meter.calls.get(CATEGORY["OPAQUE-B0"], 0)),
                   meter=R.meter_record(meter))
        arrays = {"rows": np.asarray(prep["rows"], np.int64), "oof.positive": fit["oof"]["positive"],
                  "oof.negative": fit["oof"]["negative"]}
        return "complete", dict(fit["models"]), arrays, rec
    return work


def _a0_work(prep, s, k, outer_index):
    from corrected_cascade import execution as EX
    from stage2_crossfit import evidence as E

    def work(meter):
        rec = dict(fold=k, prepare=prep_summary("OPAQUE-A0", prep))
        with EX.worker_environment():
            res = O.fit_a0(prep["X"], prep["y"], prep["provider"], s["cfg"], prep["split_fp"])
        rec.update(outcome=res["outcome"], solver=jsonable(res["solver"]), remainder=res["remainder"],
                   error=res["error"], estimators=int(meter.calls.get(CATEGORY["OPAQUE-A0"], 0)),
                   meter=R.meter_record(meter))
        if res["outcome"] == "failed":
            return "fail", "exception", res["error"], rec
        arrays = {"rows": np.asarray(prep["rows"], np.int64)}
        objects = {}
        if res["outcome"] == "fitted":
            router = res["router"]
            try:                                   # the PR 38 evidence recount and the serving copy (never a rescue)
                ev = E.rf_fold_evidence(router, prep["X"], pd.Series(prep["y"], index=prep["X"].index), fold=k,
                                        heldout_index=outer_index, inner_features=prep["provider"])
                dec = O.a0_fitting_decisions(router)
                serving = O.serving_copy(router)
                imp = O.importances(serving)
            except Exception as exc:
                return "fail", "evidence", f"{type(exc).__name__}: {exc}", rec
            arrays.update(p1=np.asarray(router.oof_pass1_proba_, float), p2=np.asarray(router.oof_pass2_proba_, float),
                          remainder=np.asarray(router.remainder_mask_).astype(np.int8), path=dec["path"])
            rec.update(thresholds=dict(t1=serving["t1"], t2=serving["t2"]), evidence=jsonable(ev),
                       importances=imp, features=serving["features"], path_sha256=array_digest(dec["path"]),
                       inner_feature_pathway=jsonable(router.inner_feature_pathway_))
            objects = {"serving": serving}
        else:
            rec["infeasible"] = res.get("infeasible")
        return "complete", objects, arrays, rec
    return work


def fit_prototype(p: str, store: Store, data, ledger: Ledger, s) -> None:
    """Every fold fit of prototype ``p`` in fold order; a completed or failed node is never run again, an interrupted
    one gets one retry. Raises ``CeilingStop`` when a ceiling stops the prototype."""
    plan_sha = store.plan()["content_sha256"]
    for k in FOLDS:
        t0 = perf_counter()
        prep = prepare(p, data, k)
        already = perf_counter() - t0
        name = fit_node(p, k)
        contract = node_contract(p, plan_sha, k, prep_summary(p, prep), s["sha"])
        inner = _b0_work(prep, s, k) if p == "OPAQUE-B0" else \
            _a0_work(prep, s, k, data["tables"][k]["outer"].index)
        run_fit_node(store, ledger, p, name, contract, already, inner)


# =========================================================================== locks
def fold_lock(p: str, prep, store: Store, plan_sha: str, s, k: int) -> Dict[str, Any]:
    """Fold k's lock of prototype p from its verified receipt and outputs (no fit)."""
    summary = prep_summary(p, prep)
    name = fit_node(p, k)
    d = node_digest(node_contract(p, plan_sha, k, summary, s["sha"]))
    status, detail = store.status(name, d)
    if status != "completed":
        why = f"fit {status}" + (f": {detail.get('cause')}: {detail.get('error')}" if status == "failed" else "")
        return dict(fold=k, status="unresolved", reason=why, nodes={name: dict(status=status)})
    rec = detail["record"]
    require(digest(rec["prepare"]) == digest(summary), f"{name}: rebuilt inputs differ from the fit")
    arrays = store.load_arrays(name, d)
    require(np.array_equal(arrays["rows"], np.asarray(prep["rows"], np.int64)), f"{name}: fitting rows differ")
    nodes = {name: dict(status="completed", content_sha256=detail["content_sha256"], attempt=detail["attempt"],
                        estimators=rec["estimators"], seconds=rec["seconds"])}
    y = prep["y"]
    if p == "OPAQUE-B0":
        sp, sn = arrays["oof.positive"], arrays["oof.negative"]
        lock = O.lock_b0(sp, sn, y, s["floors"])
        fit = O.b0_fitting(sp, sn, y, lock)
        t = lock["traced"]
        dd = O.decide_b0(sp, sn, t["cut_positive"], t["cut_negative"])
        return dict(fold=k, status=lock["status"], lock=jsonable(lock), fitting=jsonable(fit),
                    differentiation=O.differentiation(sp, sn, dd["eligible_positive"], dd["eligible_negative"]),
                    params=rec["params"], winner=rec["winner"], nodes=nodes,
                    evidence="inner-OOF head scores; cuts selected on all fitting labels (fitting diagnostics)")
    if rec["outcome"] != "fitted":
        lock = O.lock_a0(rec["outcome"], y, None, s["floors"])
        return dict(fold=k, status=lock["status"], lock=jsonable(lock), outcome=rec["outcome"],
                    solver=rec["solver"], remainder=rec["remainder"], nodes=nodes, thresholds=None)
    th = rec["thresholds"]
    dec = O.decide_a0(arrays["p1"], arrays["p2"], th["t1"], th["t2"])
    require(np.array_equal(dec["path"], arrays["path"]) and array_digest(arrays["path"]) == rec["path_sha256"],
            f"{name}: fitting decisions are not rebuilt from the stored scores and cuts")
    lock = O.lock_a0("fitted", y, dec, s["floors"])
    return dict(fold=k, status=lock["status"], lock=jsonable(lock), outcome="fitted", thresholds=th,
                solver=rec["solver"], remainder=rec["remainder"], importances=rec["importances"],
                nested_remainder=dict(rows=int(arrays["remainder"].sum()),
                                      positives=int(np.asarray(y)[arrays["remainder"].astype(bool)].sum())),
                nodes=nodes, evidence="inner-OOF forest scores and nested (honest) remainder; cuts selected on all "
                                      "fitting labels (fitting diagnostics)")


def pooled_status(folds: Mapping[int, Mapping[str, Any]]) -> str:
    st = [folds[k]["status"] for k in FOLDS]
    return "unresolved" if ("unresolved" in st or "incomplete" in st) else (
        "infeasible" if "infeasible" in st else "locked")


def lock_record(p: str, store: Store, data, s, ledger: Ledger, stop: Optional[str]) -> Dict[str, Any]:
    """A prototype's locks body: every fold's lock, the ledger through this prototype and its ceilings. Any ceiling
    overrun or stop makes the prototype unresolved, whatever its folds achieved."""
    plan_sha = store.plan()["content_sha256"]
    t = ledger.totals(upto=p)
    over = ledger.exceeded(t, upto=p)
    folds = {k: fold_lock(p, prepare(p, data, k), store, plan_sha, s, k) for k in FOLDS}
    status = pooled_status(folds)
    if over or stop:
        status = "unresolved"
    return dict(registration=registration_pin(), plan=plan_sha, prototype=p, status=status,
                ceiling=dict(stop=stop, exceeded=over, budget=dict(store.plan()["budget"])),
                ledger=t, folds={str(k): jsonable(folds[k]) for k in FOLDS})


# =========================================================================== outer actions and traces
B0_TRACE = ("s1", "s3", "hp", "hn", "eligible_positive", "eligible_negative", "state", "action", "reason")
A0_TRACE = ("s1", "s3", "p1", "p2", "path", "action", "reason")


#: The outer-scoring phases timed per fold. Serving-relevant: transforming the outer rows, estimator prediction,
#: decisions and traces. Research replay: rebuilding the fold's fitting-side state (inputs, A0's pool engineer,
#: edges and provider) and the node identity, and re-deriving every action from its trace. Loading: deserializing
#: the deployed models.
SERVING, REPLAY, LOADING = ("outer_features", "prediction", "decision_trace"), \
    ("replay_preparation", "reconstruction_check"), ("model_loading",)


def outer_actions(p: str, data, locks: Mapping[str, Any], store: Store, s, rows: np.ndarray
                  ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Prototype p's outer rows under its locks, aligned to ``rows`` (the sealed common rows), label-free: the
    component policies and the traced system (the locked candidate; descriptively for a fold without a feasible
    lock: B0 both heads at their floor levels, A0 its fitted bands). ``action.locked`` exists only when every fold
    locked. Every traced action is rebuilt from its trace fields and the fold's cuts. The returned ``folds`` summary
    is deterministic (verified on replay); ``timing`` holds wall-clock seconds per phase and is never compared."""
    require(locks["status"] in ("locked", "infeasible"), "an unresolved prototype is never scored")
    t_total = perf_counter()
    plan_sha = store.plan()["content_sha256"]
    pos = {int(r): i for i, r in enumerate(rows)}
    n = len(rows)
    comps = O.B0_CANDIDATES if p == "OPAQUE-B0" else O.A0_CANDIDATES
    fields = B0_TRACE if p == "OPAQUE-B0" else A0_TRACE
    out = {c: np.full(n, -9, np.int8) for c in comps}
    trace: Dict[str, Optional[np.ndarray]] = {f: None for f in fields}
    fold = np.full(n, -1, np.int8)
    summary, timing = {}, {}
    for k in FOLDS:
        tk = {}
        clock = [perf_counter()]

        def lap(phase):
            now = perf_counter()
            tk[phase] = tk.get(phase, 0.0) + now - clock[0]
            clock[0] = now
        lk = locks["folds"][str(k)]
        prep = prepare(p, data, k)
        name = fit_node(p, k)
        d = node_digest(node_contract(p, plan_sha, k, prep_summary(p, prep), s["sha"]))
        t = data["tables"][k]["outer"]
        idx = np.array([pos.get(int(r), -1) for r in t.index])
        require((idx >= 0).all(), f"fold {k}: outer rows outside the sealed common rows")
        fold[idx] = k
        lap("replay_preparation")
        if p == "OPAQUE-B0":
            models = {h: store.load_object(name, h, d) for h in O.HEADS}
            lap("model_loading")
            Z = O.head_inputs(t)
            lap("outer_features")
            sc = O.head_scores(models, Z)
            lap("prediction")
            cuts = lk["lock"]["traced"]
            dec = O.decide_b0(sc["positive"], sc["negative"], cuts["cut_positive"], cuts["cut_negative"])
            tr = dict(s1=Z[O.S1].to_numpy(float), s3=Z[O.S3].to_numpy(float), hp=sc["positive"], hn=sc["negative"],
                      **dec)
            comp = O.component_actions(dec["state"])
            paths = {st: int((dec["state"] == v).sum()) for st, v in O.STATE.items()}
            lap("decision_trace")
            rebuilt = O.decide_b0(tr["hp"], tr["hn"], cuts["cut_positive"], cuts["cut_negative"])
        else:
            fitted = lk.get("outcome") == "fitted"
            serving = store.load_object(name, "serving", d) if fitted else None
            lap("model_loading")
            Z = O.head_inputs(t)
            if fitted:
                bins = G.outer_frame(dict(engineer=prep["engineer"]), data["pop"].X.loc[t.index],
                                     data["pop"].timeline)
                bins.index = t.index
                X = O.arbiter_frame(bins, t, prep["edges"])
            lap("outer_features")
            sc = O.score_a0(serving, X) if fitted else \
                dict(p1=np.full(len(t), np.nan), p2=np.full(len(t), np.nan), t1=None, t2=None)
            lap("prediction")
            dec = O.decide_a0(sc["p1"], sc["p2"], sc["t1"], sc["t2"])
            tr = dict(s1=Z[O.S1].to_numpy(float), s3=Z[O.S3].to_numpy(float), p1=sc["p1"], p2=sc["p2"], **dec)
            comp = O.a0_components(dec["path"])
            paths = {st: int((dec["path"] == v).sum()) for st, v in O.A0_PATH.items()}
            lap("decision_trace")
            th = lk.get("thresholds") or {}
            rebuilt = O.decide_a0(tr["p1"], tr["p2"], th.get("t1"), th.get("t2"))
        require(np.array_equal(rebuilt["action"], dec["action"]) and np.array_equal(comp["joint"], dec["action"]),
                f"fold {k}: actions are not rebuilt from their traces")
        lap("reconstruction_check")
        for c in comps:
            out[c][idx] = comp[c]
        for f in fields:
            v = np.asarray(tr[f])
            if trace[f] is None:
                trace[f] = np.full(n, np.nan) if v.dtype.kind == "f" else np.zeros(n, v.dtype)
            trace[f][idx] = v
        reasons = sorted(int(v) for v in np.unique(dec["reason"][dec["action"] == O.ABSTAIN]))
        summary[str(k)] = dict(rows=int(len(t)), status=lk["status"], traced="joint", paths=paths,
                               reconstructed=True, abstention_reasons=reasons)
        lap("decision_trace")
        timing[str(k)] = dict(rows=int(len(t)), **{ph: round(tk.get(ph, 0.0), 6) for ph in SERVING + REPLAY + LOADING})
    require((fold >= 0).all() and all((v != -9).all() for v in out.values()), "outer rows not all scored")
    arrays = dict(rows=np.asarray(rows, np.int64), fold=fold, **{f"action.{c}": out[c] for c in comps},
                  **{f"trace.{f}": trace[f] for f in fields})
    if locks["status"] == "locked":
        arrays["action.locked"] = arrays["action.joint"].copy()
    phases = {ph: round(sum(v[ph] for v in timing.values()), 6) for ph in SERVING + REPLAY + LOADING}
    serving_s = sum(phases[ph] for ph in SERVING)
    total = perf_counter() - t_total
    return arrays, dict(folds=summary, timing=dict(
        rows=int(n), folds=timing, phases=phases, serving_seconds=round(serving_s, 6),
        replay_seconds=round(sum(phases[ph] for ph in REPLAY), 6), loading_seconds=round(phases["model_loading"], 6),
        total_seconds=round(total, 6), serving_microseconds_per_row=round(1e6 * serving_s / max(n, 1), 3),
        rule="wall-clock seconds on this machine, one thread; serving = outer_features + prediction + decision_trace; "
             "replay = replay_preparation + reconstruction_check (research overhead: rebuilding fitting-side state "
             "and re-deriving every action); loading = deserializing the deployed models; total includes alignment "
             "and array assembly. Recorded once in the outer receipt; never recomputed or compared on --verify"))


def outer_node(p: str, store: Store, data, s, locks_rec, saved_curves):
    """Prototype p's outer node (zero fits): renamed into place before its receipt; a completed node is verified
    and reused, an interrupted one recomputed from the sealed locks."""
    contract = dict(kind=f"opaque_{SHORT[p]}_outer", registration=registration_pin(),
                    locks=locks_rec["content_sha256"], curves=dict(saved_curves))
    d = node_digest(contract)
    status, detail = store.status(OUTER[p], d)
    if status != "completed":
        rows = np.asarray(CV.bind(saved_curves["run_id"], content_sha256=saved_curves["content_sha256"],
                                  only=("rows",))["arrays"]["rows"])
        arrays, summary = outer_actions(p, data, locks_rec, store, s, rows)
        n = store.begin(OUTER[p], jsonable(contract), d, worker=f"pid{os.getpid()}")
        store.complete(OUTER[p], n, d, objects={}, arrays=arrays,
                       record=dict(registration=registration_pin(), prototype=p, status=locks_rec["status"],
                                   folds=summary["folds"], timing=summary["timing"], scored_rows=int(len(rows))))
        status, detail = store.status(OUTER[p], d)
    return detail, store.load_arrays(OUTER[p], d)


# =========================================================================== evaluation (after the label release)
def _labels(data, arr) -> np.ndarray:
    rows = np.asarray(arr["rows"])
    y = np.concatenate([data["labels"].outer(data["tables"][k]["outer"].index) for k in FOLDS])
    order = np.concatenate([data["tables"][k]["outer"].index.to_numpy() for k in FOLDS])
    y = pd.Series(y, index=order).loc[rows].to_numpy().astype(np.int8)
    require(np.array_equal(y, arr["y"]), "released outer labels differ from the sealed curves' labels")
    return y


def context(y, native, a, reference: Mapping[str, Any]) -> Dict[str, Any]:
    """Descriptive references at the candidate's pooled coverage: analytic random deferral and the D5 oracle (defer
    native FN, then FP), the PR 47 selective reference point and the reviewer scenarios (whole-system, apart from the
    autonomous values)."""
    from selective5b import selective as sel
    n = len(y)
    kept = int((a != O.ABSTAIN).sum())
    cov = kept / n
    rnd = sel.from_counts(sel.random_counts(y, native, [cov])[0], n, int(y.sum()))
    conf = sel.oracle_confidence(y, native)
    keep = np.zeros(n, bool)
    keep[np.argsort(-conf, kind="mergesort")[:kept]] = True
    orc = sel.from_counts(sel.count_vector(y, np.where(keep, native, O.ABSTAIN).astype(np.int8)), n, int(y.sum()))
    c = O.counts(y, a)
    ab_pos, ab_neg = int(((a == O.ABSTAIN) & (y == 1)).sum()), int(((a == O.ABSTAIN) & (y == 0)).sum())
    def pick(q):
        return {k: q.get(k) for k in ("coverage", "precision", "npv", "effective_recall", "selective_risk")}
    return dict(random=pick(rnd), oracle=dict(pick(orc), rule="D5: native FN deferred first, then FP, then "
                                                                "correct calls (row order); exactly the candidate's "
                                                                "kept count"),
                pr47_reference=reference, reviewer=K.scenarios(c, ab_pos, ab_neg, n))


def selection_adjusted(y, fold, a, comps, m: int, K_: int) -> Dict[str, Any]:
    """R1 / R2 absolute-benefit intervals at 1 - 0.05 / (m K): descriptive selection-adjusted intervals."""
    from feature_research.stage_value import Replicates
    rep = Replicates(y, fold)
    lc, kc = R.loss_columns(y, a)
    rep.column("cand.loss", lc)
    rep.column("cand.kept", kc)
    for e, (mt, ca) in comps.items():
        if ca is not None:
            l, kk = R.loss_columns(y, ca)
            rep.column(f"{e}.loss", l)
            rep.column(f"{e}.kept", kk)
    draws = rep.run()
    rc = draws["cand.loss"] / draws["cand.kept"]
    level = 1 - 0.05 / (m * K_)
    return {e: (None if ca is None else R.interval(draws[f"{e}.loss"] / draws[f"{e}.kept"] - rc, level))
            for e, (mt, ca) in comps.items()} | dict(level=level, K=K_)


def summarize(p: Mapping[str, Any]) -> Dict[str, Any]:
    """The Commit 2 summary plus F1 / F2 on issued calls and effective F1 / F2 (every subscriber in the recall)."""
    return dict(R.summarize(p), **{k: p.get(k) for k in ("f1", "f2", "effective_f1", "effective_f2")})


def by_fold(y, fold, a, native) -> Dict[str, Any]:
    return {str(k): summarize(R.point(y[fold == k], a[fold == k], native[fold == k])) for k in FOLDS}


#: The ranking scores each prototype traces, with the class each one ranks.
RANKING = {"OPAQUE-B0": (("positive_head", "trace.hp", "subscriber"), ("negative_head", "trace.hn", "non_subscriber")),
           "OPAQUE-A0": (("pass1", "trace.p1", "subscriber"), ("pass2", "trace.p2", "subscriber"))}


def ranking(p: str, y, fold, outer_arrays) -> Dict[str, Any]:
    """AP and ROC-AUC of every traced ranking score against the class it ranks, pooled over the rows it scores and
    per fold (descriptive; pooled values mix five fold models' score scales). No score is a calibrated probability,
    so calibration is not reported."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    def one(s, t):
        ok = np.isfinite(s)
        s, t = s[ok], t[ok]
        out = dict(rows=int(len(t)), positives=int(t.sum()), roc_auc=None, average_precision=None)
        if len(np.unique(t)) == 2:
            out.update(roc_auc=float(roc_auc_score(t, s)), average_precision=float(average_precision_score(t, s)))
        return out
    out: Dict[str, Any] = {}
    for name, key, cls in RANKING[p]:
        s = np.asarray(outer_arrays[key], float)
        t = ((y == 1) if cls == "subscriber" else (y == 0)).astype(np.int8)
        out[name] = dict(target=cls, pooled=one(s, t), folds={str(k): one(s[fold == k], t[fold == k]) for k in FOLDS})
    out["calibration"] = "not reported: the head scores are weighted posteriors and the forest scores uncalibrated"
    return out


def evaluate_prototype(p: str, y, arr, locks_rec, outer_rec, outer_arrays, contract, reference, K_: int,
                       ledger_p: Mapping[str, Any]) -> Dict[str, Any]:
    floors = contract["constraints"]["floors"][ARM]
    tol = contract["constraints"]["outer_achievement"]["tolerance"][ARM]
    fold = np.asarray(arr["fold"]).astype(int)
    rows = np.asarray(arr["rows"])
    native = np.asarray(arr[f"{ARM}.native"]).astype(np.int8)
    require(np.array_equal(outer_arrays["rows"], rows) and np.array_equal(outer_arrays["fold"], fold),
            f"{p}: outer actions are not aligned to the sealed common rows")
    nat = R.point(y, native, native)
    comps_names = O.B0_CANDIDATES if p == "OPAQUE-B0" else O.A0_CANDIDATES
    components = {c: dict(pooled=summarize(R.point(y, outer_arrays[f"action.{c}"], native)),
                          folds=by_fold(y, fold, outer_arrays[f"action.{c}"], native)) for c in comps_names}
    traced = outer_arrays["action.joint"]
    if p == "OPAQUE-B0":
        st = outer_arrays["trace.state"]
        paths = {s_: dict(rows=int((st == v).sum()), positives=int(y[st == v].sum())) for s_, v in O.STATE.items()}
    else:
        pa = outer_arrays["trace.path"]
        paths = {s_: dict(rows=int((pa == v).sum()), positives=int(y[pa == v].sum())) for s_, v in O.A0_PATH.items()}
    tm = outer_rec["record"]["timing"]
    cost = dict(fits=ledger_p["fits"], estimators=ledger_p["estimators"], category=CATEGORY[p],
                fit_seconds=round(ledger_p["seconds"], 3), scored_rows=outer_rec["record"]["scored_rows"],
                serving_seconds=tm["serving_seconds"], serving_microseconds_per_row=tm["serving_microseconds_per_row"],
                replay_seconds=tm["replay_seconds"], loading_seconds=tm["loading_seconds"],
                outer_total_seconds=tm["total_seconds"], phases=tm["phases"], rule=tm["rule"])
    base = dict(prototype=p, status=locks_rec["status"], native=summarize(nat), components=components,
                paths=paths, ranking=ranking(p, y, fold, outer_arrays),
                context=context(y, native, traced, reference), cost=cost,
                starting_npv=dict(target=.963, met=bool(components["joint"]["pooled"]["npv"] is not None
                                                        and components["joint"]["pooled"]["npv"] >= .963)))
    if locks_rec["status"] != "locked":
        return dict(base, disposition=R.disposition(locks_rec["status"], {}, {}),
                    note="no feasible lock in some fold: every value is descriptive; no matched comparison exists")
    a = outer_arrays["action.locked"]
    pooled = R.point(y, a, native)
    levels = K.achievement(pooled, floors, tol)
    cov = pooled["coverage"]
    comps = {e: R.comparator(arr, ARM, e, cov, len(rows)) for e in ("R1", "R2")}
    folds = by_fold(y, fold, a, native)
    fold_cov = [folds[str(k)]["coverage"] for k in FOLDS]
    stability = float(np.std(fold_cov, ddof=1))
    enrichment = (pooled.get("enrichment") or {}).get("ratio")
    ends = R.endpoints(y, fold, a, comps, contract)
    ends["K"] = K_
    ends["selection_adjusted"] = selection_adjusted(y, fold, a, comps, ends["m"], K_)
    if K_ < len(PROTOTYPES):
        ends["selection_adjusted_sensitivity"] = dict(
            selection_adjusted(y, fold, a, comps, ends["m"], len(PROTOTYPES)),
            role="sensitivity only: K = every authorized prototype; the registered K counts the prototypes that "
                 "reached outer scoring")
    criteria = dict(
        constraints=dict(fitting_locks=locks_rec["status"], levels=levels,
                         disposition=K.constraint_disposition(levels)),
        enrichment=dict(value=enrichment, met=(cov == 1.0) or bool(enrichment is not None and enrichment >= 2.0),
                        not_applicable=bool(cov == 1.0), counts=(pooled.get("enrichment") or {})),
        R1=ends["endpoints"]["R1"]["status"], R2=ends["endpoints"]["R2"]["status"],
        stability=dict(fold_coverage_sd=stability, met=stability <= .05),
        support=dict(pooled=bool(pooled["supported"]), folds={k: bool(v["supported"]) for k, v in folds.items()},
                     met=bool(pooled["supported"]) and all(v["supported"] for v in folds.values())),
        A_model=f"pending: required ablations ({p} without MLP, without XGBoost) run only once every other criterion "
                "is met (budgets.required_ablations; Commit 4B)")
    return dict(base, pooled=summarize(pooled), folds=folds,
                concession=K.concession(nat["tp"], pooled["tp"], pooled["positives"]),
                floor_concession=K.floor_concession(nat["tp"], floors["effective_recall"], pooled["positives"]),
                comparisons=ends, criteria=criteria, disposition=R.disposition("locked", criteria, ends))


def compare(y, fold, outs: Mapping[str, Any], statuses: Mapping[str, str], window: float) -> Dict[str, Any]:
    """OPAQUE-A0 against OPAQUE-B0 (descriptive, 95%): both locked policies side by side; a paired contrast only when
    their pooled outer coverages differ by at most the registered matching window (never widened or interpolated)."""
    if any(statuses[p] != "locked" for p in PROTOTYPES):
        return dict(status="unavailable", reason={p: statuses[p] for p in PROTOTYPES})
    a = {p: outs[p]["action.locked"] for p in PROTOTYPES}
    cov = {p: float((a[p] != O.ABSTAIN).mean()) for p in PROTOTYPES}
    gap = abs(cov["OPAQUE-A0"] - cov["OPAQUE-B0"])
    out = dict(coverage=cov, gap=gap, window=window)
    if gap > window:
        return dict(out, status="unmatched", note="coverages differ beyond the registered window: no contrast")
    from feature_research.stage_value import Replicates
    rep = Replicates(y, fold)
    for p in PROTOTYPES:
        l, kk = R.loss_columns(y, a[p])
        rep.column(f"{p}.loss", l)
        rep.column(f"{p}.kept", kk)
    d = rep.run()
    r = {p: d[f"{p}.loss"] / d[f"{p}.kept"] for p in PROTOTYPES}
    risk = {p: float(R.loss_columns(y, a[p])[0].sum() / R.loss_columns(y, a[p])[1].sum()) for p in PROTOTYPES}
    return dict(out, status="matched", risk=risk, difference=risk["OPAQUE-A0"] - risk["OPAQUE-B0"],
                interval_95=R.interval(r["OPAQUE-A0"] - r["OPAQUE-B0"], .95),
                note="descriptive (decision contract comparisons.multiplicity.descriptive)")


def evaluate(data, reg, locks_recs, outer_recs, outer_arrays, bound, ledgers) -> Dict[str, Any]:
    """The Step 3B evaluation body (labels released against the sealed records; none are read when no prototype was
    scored)."""
    contract = data["contract"]
    arr = bound["arrays"]
    scored = [p for p in PROTOTYPES if p in outer_arrays]
    K_ = len(scored)        # contract comparisons.multiplicity.arm: the candidates that reached outer scoring
    candidates = dict(authorized=list(PROTOTYPES),
                      attempted=[p for p in PROTOTYPES if ledgers[p]["fits"] > 0],
                      completed=[p for p in PROTOTYPES if locks_recs[p]["status"] in ("locked", "infeasible")],
                      scored=scored)
    candidates["counts"] = {k: len(v) for k, v in candidates.items()}
    candidates["rule"] = ("authorized: registered; attempted: at least one fit attempt; completed: every fold "
                          "resolved (locked or infeasible); scored: outer actions computed (= K)")
    y = _labels(data, arr) if scored else None
    fold = np.asarray(arr["fold"]).astype(int)
    reference = _reference(reg) if scored else None
    protos = {}
    for p in PROTOTYPES:
        if p not in scored:
            protos[p] = dict(prototype=p, status=locks_recs[p]["status"],
                             disposition=R.disposition("unresolved", {}, {}),
                             ceiling=locks_recs[p]["ceiling"], note="never scored")
            continue
        protos[p] = evaluate_prototype(p, y, arr, locks_recs[p], outer_recs[p], outer_arrays[p], contract, reference,
                                       K_, ledgers[p])
    statuses = {p: locks_recs[p]["status"] for p in PROTOTYPES}
    comparison = compare(y, fold, outer_arrays, statuses, contract["comparisons"]["matching"]["window"]) if scored \
        else dict(status="unavailable", reason=statuses)
    return dict(registration=registration_pin(), decision_contract=K.SHA256,
                binding={**{LOCKS[p]: locks_recs[p]["content_sha256"] for p in PROTOTYPES},
                         **{OUTER[p]: outer_recs[p]["content_sha256"] for p in scored},
                         CV.RECORD: bound["content_sha256"]},
                prototypes=protos, K=K_, scored=scored, candidates=candidates,
                costs={p: protos[p]["cost"] for p in scored}, comparison=comparison)


def _reference(reg) -> Dict[str, Any]:
    """The PR 47 OPAQUE selective reference point (Commit 1 reference record, authenticated at its digest)."""
    r = reg["reference_record"]
    rec = records.read_run_record(r["run_id"], "reference_comparisons", root=K.ROOT)
    require(rec["content_sha256"] == r["content_sha256"], "the Commit 1 reference record is not the registered one")
    ref = rec["arms"][ARM]["reference"]
    m = ref["metrics"]
    return dict(policy=ref.get("policy"), coverage=m["coverage"], precision=m["precision"], npv=m["npv"],
                effective_recall=m["effective_recall"], selective_risk=m["selective_risk"])


# =========================================================================== sessions
def implementation(reg: Mapping[str, Any], files: Mapping[str, str]) -> Dict[str, Any]:
    return dict(step3a=registration_pin(), files_sha256_lf=dict(sorted(files.items())))


def fit_graph(reg: Mapping[str, Any]) -> Dict[str, Any]:
    b = reg["budget"]
    return dict(order=list(PROTOTYPES), folds=list(FOLDS), zero_fit=reg["fit_graph"]["zero_fit"],
                nodes=[dict(node=fit_node(p, k), prototype=p, fold=k, estimators=b["estimators"][p]["per_fold"],
                            category=CATEGORY[p]) for p in PROTOTYPES for k in FOLDS],
                per_fold=reg["fit_graph"]["per_fold"], maximum=dict(
                    estimators={p: b["estimators"][p]["ceiling"] for p in PROTOTYPES}, seconds=b["seconds"]))


def plan(reg, data, impl: Mapping[str, Any]) -> Dict[str, Any]:
    """Everything fixed before any fit (no outer label, no outcome)."""
    bound = bind_seal(reg, arrays=False)
    t = data["tables"]
    return dict(registration=registration_pin(), decision_contract=K.SHA256, prototypes=list(PROTOTYPES),
                implementation=dict(impl),
                curves=dict(run_id=bound["run_id"], content_sha256=bound["content_sha256"],
                            contract_sha256=bound["contract_sha256"]),
                inputs=dict(seal=data["seal"], population=jsonable(data["pop"].identity),
                            step4a_checks=[c["check"] for c in data["checks"]], references=data["references"],
                            folds={str(k): dict(fit_rows=int(len(t[k]["fit"])), fit_positives=int(data["y"][k].sum()),
                                                outer_rows=int(len(t[k]["outer"])),
                                                inner_sha256=array_digest(np.asarray(data["inner"][k], np.int8)))
                                   for k in FOLDS}),
                settings_sha256=reg["settings_sha256"], fit_graph=fit_graph(reg), budget=dict(reg["budget"]),
                worker=dict(PYTHONHASHSEED=os.environ.get("PYTHONHASHSEED")))


def execute(store: Store, data, reg) -> Dict[str, Any]:
    """Every remaining phase, reusing verified work: B0 fits and locks, A0 fits and locks, then (both locks sealed)
    the outer actions of each resolved prototype, then the evaluation. The ledger is read (fail closed) first."""
    s = settings(reg, data["contract"])
    saved = store.plan()
    ledger = Ledger(store, saved["budget"])
    ledger.totals()
    lrs = {}
    for p in PROTOTYPES:
        lr = store.read(LOCKS[p])
        if lr is None:
            stop = None
            try:
                fit_prototype(p, store, data, ledger, s)
            except R.CeilingStop as exc:
                stop = str(exc)
            store.write(LOCKS[p], lock_record(p, store, data, s, ledger, stop))
            lr = store.read(LOCKS[p])
        t = ledger.totals(upto=p)
        require(digest(t) == digest(lr["ledger"]), f"{p}: charged work changed after its locks were sealed")
        lrs[p] = lr
    ors, oas = {}, {}
    for p in PROTOTYPES:
        if lrs[p]["status"] in ("locked", "infeasible") and not ledger.exceeded(upto=p):
            ors[p], oas[p] = outer_node(p, store, data, s, lrs[p], saved["curves"])
    ev = store.read(EVALUATION)
    if ev is None:
        bound = bind_seal(reg, arrays=True)
        if ors:
            data["labels"].release(_release_binding(lrs, ors, bound))
        store.write(EVALUATION, jsonable(evaluate(data, reg, lrs, ors, oas, bound,
                                                  {p: ledger.totals(upto=p)["prototypes"][p] for p in PROTOTYPES})))
        ev = store.read(EVALUATION)
    return dict(phase="evaluation", status={p: lrs[p]["status"] for p in PROTOTYPES},
                ledger=_short(ledger.totals()),
                disposition={p: ev["prototypes"][p]["disposition"] for p in PROTOTYPES},
                comparison=ev["comparison"]["status"])


def _release_binding(lrs, ors, bound) -> Dict[str, str]:
    from corrected_stage4 import step4a as S
    locks = digest({p: lrs[p]["content_sha256"] for p in PROTOTYPES})
    outs = digest({p: ors[p]["content_sha256"] for p in ors})
    return {S.RECORDS[1]: locks, S.RECORDS[2]: outs, CV.RECORD: bound["content_sha256"]}


def _short(t: Mapping[str, Any]) -> Dict[str, Any]:
    return dict(seconds=round(t["seconds"], 1), **{p: dict(fits=v["fits"], estimators=v["estimators"])
                                                     for p, v in t["prototypes"].items()})


def announce(run_id: str) -> None:
    print(json.dumps(dict(run_id=run_id, resume=f"python -m selective_cascade.opaque_run --resume {run_id}")),
          flush=True)


def _authenticated(fits: bool = True) -> Tuple[Dict[str, Any], Dict[str, str]]:
    reg = registration()
    files = code_check(reg)
    if fits:
        require(os.environ.get("PYTHONHASHSEED") == "0", "set PYTHONHASHSEED=0 before launching (PR 47 environment)")
    return reg, files


#: In the PR 48 root: the OPAQUE first-evaluation reservation and the publication record (both tracked, write-once,
#: one per registration id whatever the version), the session lock and the unpublished staging folder (both local
#: and Git-ignored).
RESERVATION, PUBLICATION = "opaque_reservation.json", "opaque_publication.json"
SESSION_LOCK, STAGING = ".opaque_session.lock", ".opaque_staging"
RESERVATION_KIND, PUBLICATION_KIND = "pr48_opaque_first_evaluation_reservation", "pr48_opaque_run_publication"
SEAL_KIND = "comparator_curve_seal"
SEEDS = dict(random_state=42, inner_seed=42, bootstrap=4506)


def _pin_like(r) -> bool:
    return (isinstance(r, Mapping) and set(r) == {"id", "version", "canonical_sha256"}
            and all(isinstance(r[k], str) and r[k] for k in r)
            and len(r["canonical_sha256"]) == 64 and all(c in "0123456789abcdef" for c in r["canonical_sha256"]))


def existing_runs(root: Optional[Path] = None) -> List[str]:
    """Every OPAQUE run (any version of this registration id) under the PR 48 root, after classifying EVERY folder
    named as a run (``c<commit>_<YYYYMMDD_HHMMSS>``). A folder without a plan is passed over only if it is not a
    Commit 3 folder and holds no node store, node receipt, OPAQUE record or plan file (a Commit 1 record folder).
    Otherwise its plan must authenticate (sidecar and content digest: ``read_run_record``), name the run it is in
    (run id and commit), and belong to a known registration: this one (a Commit 3 run, with a complete registration
    identity), the Step 2A GLASS-A0 registration or the comparator seal (both Commit 2, the seal naming the decision
    contract digest). Anything else fails closed (``StateError``): a damaged, incomplete or foreign plan is never
    taken for an unused allocation."""
    root = Path(root or K.ROOT)
    out = []
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        if not d.is_dir() or not records.RUN_ID.match(d.name):
            continue
        commit = int(d.name[1:d.name.index("_")])
        if not (d / f"{PLAN}.json").is_file():
            if commit == 3 or (d / "nodes").exists() or any(d.glob("node_*")) or any(d.glob("opaque_*")) \
                    or any(d.glob(f"{PLAN}*")):
                raise StateError(f"{d.name}: a run folder without an authenticated plan; its allocation cannot be "
                                 "established")
            continue
        try:
            body = records.read_run_record(d.name, PLAN, root=root)
        except Exception as exc:
            raise StateError(f"{d.name}: its plan does not authenticate ({type(exc).__name__}: {exc}); its allocation "
                             "cannot be established") from None
        run = body.get("run") if isinstance(body.get("run"), Mapping) else {}
        if run.get("run_id") != d.name or run.get("commit") != commit:
            raise StateError(f"{d.name}: its plan names run {run.get('run_id')!r} of commit {run.get('commit')!r}, "
                             "not this folder's")
        r = body.get("registration")
        if isinstance(r, Mapping) and r.get("id") == ID:
            if commit != 3 or not _pin_like(r):
                raise StateError(f"{d.name}: an OPAQUE plan outside Commit 3 or with an incomplete registration "
                                 f"identity ({r!r})")
            out.append(d.name)
        elif commit == 2 and _pin_like(r) and r["id"] == R.ID:
            continue                                            # a Step 2A GLASS-A0 run
        elif commit == 2 and r == K.SHA256 and body.get("kind") == SEAL_KIND:
            continue                                            # the comparator-curve seal
        else:
            raise StateError(f"{d.name}: its plan names no known registration ({r!r}); its allocation cannot be "
                             "established")
    return out


def _hex64(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _root_record(name: str, kind: str, root: Optional[Path], extra) -> Optional[Dict[str, Any]]:
    """A write-once record of the PR 48 root, authenticated (its content digest, kind, this registration id, a
    Commit 3 run id, and ``extra``), or None when absent. One that does not authenticate fails closed."""
    f = Path(root or K.ROOT) / name
    if not f.exists():
        return None
    try:
        body = json.loads(f.read_text(encoding="utf-8"))
        sections = {k: v for k, v in body.items() if k != "content_sha256"}
        ok = (records.content_digest(sections) == body.get("content_sha256") and body.get("kind") == kind
              and _pin_like(body.get("registration")) and body["registration"]["id"] == ID
              and records.check_run_id(body.get("run_id")).startswith("c3_") and extra(body))
    except Exception as exc:
        raise StateError(f"{name} does not authenticate ({type(exc).__name__}: {exc}): the allocation may be "
                         "spent; inspect it before anything else") from None
    if not ok:
        raise StateError(f"{name} does not authenticate: the allocation may be spent; inspect it before anything "
                         "else")
    return body


def reservation(root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """The OPAQUE first-evaluation reservation, authenticated, or None."""
    return _root_record(RESERVATION, RESERVATION_KIND, root, lambda b: True)


def publication(root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """The publication record, authenticated, or None. It exists from the moment the reserved run was in place with
    its authenticated plan, before any fit: once it exists, fitting may have begun."""
    return _root_record(PUBLICATION, PUBLICATION_KIND, root,
                        lambda b: _hex64(b.get("reservation_sha256")) and _hex64(b.get("plan_sha256")))


def _write_once(root: Path, name: str, sections: Mapping[str, Any], refused: str) -> None:
    """Write a root record exclusively and durably: the complete record is written and fsynced to a temporary file,
    then hard-linked into place (fails if the record exists), so it appears whole or not at all; without hard links
    it is created exclusively in place."""
    root.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(sections, content_sha256=records.content_digest(dict(sections))), indent=1,
                      sort_keys=True) + "\n"
    final, tmp = root / name, root / f".{name}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        try:
            os.link(tmp, final)
        except FileExistsError:
            raise StateError(refused) from None
        except (OSError, NotImplementedError, AttributeError):          # no hard links here: exclusive create
            try:
                with open(final, "x", encoding="utf-8", newline="\n") as fh:
                    fh.write(text)
                    fh.flush()
                    os.fsync(fh.fileno())
            except FileExistsError:
                raise StateError(refused) from None
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _reserve(run_id: str, root: Optional[Path] = None) -> Dict[str, Any]:
    """Reserve the allocation for ``run_id``, exclusively and durably, before the run exists. A second reservation
    is refused."""
    from feature_research.research_records import _now
    root = Path(root or K.ROOT)
    _write_once(root, RESERVATION, dict(kind=RESERVATION_KIND, registration=registration_pin(),
                                        run_id=records.check_run_id(run_id), reserved_utc=_now(), pid=os.getpid()),
                f"the OPAQUE first evaluation is already reserved ({RESERVATION}): resume its run instead")
    return reservation(root)


def _mark_published(run_id: str, plan_sha256: str, root: Optional[Path] = None) -> Dict[str, Any]:
    """Record, outside the run folder, that the reserved run is in place with its authenticated plan. Written after
    the run folder appears and before any fit, so a missing run folder with this record may hold consumed work."""
    from feature_research.research_records import _now
    root = Path(root or K.ROOT)
    held = reservation(root)
    require(held is not None and held["run_id"] == run_id, f"{run_id} is not the reserved OPAQUE run")
    _write_once(root, PUBLICATION, dict(kind=PUBLICATION_KIND, registration=registration_pin(), run_id=run_id,
                                        reservation_sha256=held["content_sha256"], plan_sha256=plan_sha256,
                                        published_utc=_now()),
                f"an OPAQUE run is already published ({PUBLICATION})")
    return publication(root)


class session:
    """The OPAQUE session lock (``--run``, ``--resume``): an OS lock on a local file, held for the whole session and
    released by the operating system when the process ends, so an interrupted session never leaves a stale lock. A
    concurrent session is refused, which closes the race between checking for earlier runs and reserving."""

    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root or K.ROOT)

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.root / SESSION_LOCK, "a+b")
        try:
            if self.fh.seek(0, 2) == 0:
                self.fh.write(b"\0")
                self.fh.flush()
            self.fh.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.fh.close()
            raise StateError("another OPAQUE session (--run or --resume) is running here: wait for it to end") from None
        return self

    def __exit__(self, *exc):
        try:
            if os.name == "nt":
                import msvcrt
                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            self.fh.close()


def session_free(root: Optional[Path] = None) -> bool:
    try:
        with session(root):
            return True
    except StateError:
        return False


def _publish(run_id: str, body: Mapping[str, Any], root: Optional[Path] = None) -> Store:
    """Create the reserved run: its plan written in the staging folder, the folder renamed into the PR 48 root (so
    the run appears with its authenticated plan or not at all), then the publication record, all before any fit. An
    earlier unpublished staging copy of the run is set aside, never reused or deleted; one holding node evidence
    fails closed (no fit ever runs in staging)."""
    root = Path(root or K.ROOT)
    require(not (root / run_id).exists(), f"{run_id} already exists: it is resumed, never published again")
    stage = root / STAGING
    stage.mkdir(parents=True, exist_ok=True)
    if (stage / run_id).exists():
        if (stage / run_id / "nodes").exists() or any((stage / run_id).glob("node_*")):
            raise StateError(f"the staging copy of {run_id} holds node evidence: inspect it")
        n = len(list(stage.glob(f"{run_id}.abandoned_*"))) + 1
        (stage / run_id).rename(stage / f"{run_id}.abandoned_{n}")
    Store(stage, run_id).start(seeds=SEEDS, plan=dict(body), code_files=CODE + REUSED)
    os.rename(stage / run_id, root / run_id)
    store = Store(root, run_id)
    saved = store.reopen()
    _mark_published(run_id, saved["content_sha256"], root)
    return store


def _held(run_id: Optional[str] = None) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """The reservation and publication records, checked against each other (and against ``run_id``): a publication
    always names the reservation's run and digest."""
    held, pub = reservation(), publication()
    if pub is not None and (held is None or pub["run_id"] != held["run_id"]
                            or pub["reservation_sha256"] != held["content_sha256"]):
        raise StateError(f"{PUBLICATION} names run {pub['run_id']}, which is not the reserved run "
                         f"({held and held['run_id']}): inspect both records")
    if run_id is not None:
        require(held is not None and held["run_id"] == run_id,
                f"{run_id} is not the reserved OPAQUE run ({held and held['run_id']})")
    return held, pub


def start() -> str:
    """The registered first evaluation, once: under the session lock, every run folder is classified (fail closed),
    no reservation or publication may exist, the allocation is reserved for a new run id (announced), the run is
    published with its plan and publication record, and executed."""
    reg, files = _authenticated()
    with session():
        held, pub = _held()
        prior = existing_runs()
        require(held is None and pub is None and not prior,
                f"the registered OPAQUE first evaluation is already reserved or run ({held and held['run_id']}, "
                f"{prior}): resume it (python -m selective_cascade.opaque_run --resume RUN_ID); a new run would reset "
                "the shared allocation")
        data = load(reg)
        body = plan(reg, data, implementation(reg, files))
        run_id = records.new_run_id(3)
        require(not (K.ROOT / run_id).exists(), f"{run_id} exists")
        _reserve(run_id)
        announce(run_id)
        store = _publish(run_id, body)
        print(json.dumps(dict(run_id=run_id, **execute(store, data, reg)), indent=1, default=str), flush=True)
    return run_id


def resume(run_id: str) -> None:
    """The reserved run, under the session lock. Its state is read from the records outside the run folder:
    reserved and unpublished, with no run folder, means the reserving session stopped before publication and no fit
    can have run, so the run is published now; a run folder without the publication record and without node
    evidence means a stop between the folder's rename and the record, so the record is written now; published, the
    run folder must be there and match the record. A published run whose folder is missing fails closed: fitting may
    have begun, and nothing is recreated."""
    reg, files = _authenticated()
    with session():
        held, pub = _held(run_id)
        prior = existing_runs()
        require(set(prior) <= {run_id}, f"OPAQUE runs other than the reserved one exist: {prior}")
        folder = K.ROOT / run_id
        if run_id not in prior and pub is not None:
            raise StateError(f"{run_id} was published ({PUBLICATION}) but its run folder is missing: fitting may "
                             "have begun, so its allocation may be consumed; restore the folder, nothing is "
                             "recreated")
        data = load(reg)
        fresh = plan(reg, data, implementation(reg, files))
        announce(run_id)
        if run_id not in prior:
            require(held["registration"] == registration_pin(),
                    f"{run_id} was reserved under {held['registration']}, not this registration")
            store = _publish(run_id, fresh)
        else:
            store = Store(K.ROOT, run_id)
            saved = store.reopen()
            require(records.content_digest(fresh) == saved["content_sha256"], "the inputs differ from the run's plan")
            if pub is None:
                if (folder / "nodes").exists() or any(folder.glob("node_*")) or any(folder.glob("opaque_*")):
                    raise StateError(f"{run_id} holds node evidence but no publication record: inspect it")
                _mark_published(run_id, saved["content_sha256"])
            elif pub["plan_sha256"] != saved["content_sha256"]:
                raise StateError(f"{PUBLICATION} names another plan than {run_id}'s")
        print(json.dumps(dict(run_id=run_id, **execute(store, data, reg)), indent=1, default=str), flush=True)


def _evidence(store: Store, name: str) -> Dict[str, Any]:
    """A node's raw evidence, read without reconciling it (for --status): stored status, attempt, progress, failure
    and estimator files, the receipt, and anything that does not read."""
    e: Dict[str, Any] = {}
    errors = []

    def take(key, fn):
        try:
            e[key] = fn()
        except StateError as exc:
            errors.append(str(exc))
    try:
        stored = store.stored_contract(name)
        e["status"] = store.status(name, stored["digest"])[0] if stored is not None else "no contract"
    except StateError as exc:
        e["status"] = "rejected"
        errors.append(str(exc))
    take("attempts", lambda: store.attempts(name))
    take("progress", lambda: store.progressed(name))
    take("failed", lambda: store.failed_attempts(name))
    if name in fit_nodes():
        take("estimators", lambda: store.counted(name))
    e["receipt"] = store.receipt_path(name).is_file()
    if errors:
        e["errors"] = errors
    return e


def status(run_id: str) -> Dict[str, Any]:
    """Read-only: the reservation and publication records, every node's raw evidence, the shared charges (or why
    they cannot be established) and the records. ``consistent`` is False when anything fails closed."""
    out: Dict[str, Any] = dict(run_id=run_id)
    problems = []
    for key, fn in (("reservation", reservation), ("publication", publication)):
        try:
            v = fn()
            out[key] = None if v is None else dict(run_id=v["run_id"], registration=v["registration"])
        except StateError as exc:
            out[key] = dict(error=str(exc))
            problems.append(str(exc))
    if not (K.ROOT / run_id).is_dir():
        problems.append(f"the run folder {run_id} is missing"
                        + (": it was published, so fitting may have begun; restore it, nothing is recreated"
                           if (out.get("publication") or {}).get("run_id") == run_id else ""))
        out.update(consistent=False, problems=problems)
        print(json.dumps(out, indent=1, default=str))
        return out
    store = Store(K.ROOT, run_id)
    saved = store.plan()
    nodes = {}
    for name in fit_nodes() + tuple(OUTER.values()):
        if store.node_dir(name).is_dir():
            nodes[name] = _evidence(store, name)
            problems += nodes[name].get("errors", [])
    try:
        ledger = dict(_short(Ledger(store, saved["budget"]).totals()), budget=saved["budget"])
    except StateError as exc:
        ledger = dict(error=str(exc))
        problems.append(str(exc))
    recs = {n: (store.read(n) or {}).get("status") for n in LOCKS.values()}
    ev = store.read(EVALUATION)
    recs[EVALUATION] = None if ev is None else {p: v["disposition"] for p, v in ev["prototypes"].items()}
    out.update(nodes=nodes, ledger=ledger, records=recs, consistent=not problems, problems=problems)
    print(json.dumps(out, indent=1, default=str))
    return out


def verify(run_id: str) -> Dict[str, Any]:
    """Locks, outer actions and evaluation re-derived from the run's verified receipts, outputs and serving copies
    (zero fits), per prototype. The recorded code files must be unchanged (HEAD may differ); whether the environment
    is the recorded one is reported."""
    from upstream_regeneration.records import environment
    reg, files = _authenticated(fits=False)
    store = Store(K.ROOT, run_id)
    saved = store.plan()
    code = records.code_identity(code_files=tuple(saved["code"]["files_sha256_lf"]))["files_sha256_lf"]
    require(code == saved["code"]["files_sha256_lf"], "code differs from the files the run recorded")
    data = load(reg)
    fresh = plan(reg, data, implementation(reg, files))
    require(records.content_digest(fresh) == saved["content_sha256"], "the inputs differ from the run's plan")
    s = settings(reg, data["contract"])
    ledger = Ledger(store, saved["budget"])
    out, lrs, ors, oas = {}, {}, {}, {}
    for p in PROTOTYPES:
        lr = store.read(LOCKS[p])
        if lr is None:
            out[p] = dict(locks="absent")
            continue
        require(digest(ledger.totals(upto=p)) == digest(lr["ledger"]), f"{p}: the charges are not the sealed ones")
        for k in FOLDS:
            got = fold_lock(p, prepare(p, data, k), store, saved["content_sha256"], s, k)
            require(digest(jsonable(got)) == digest(lr["folds"][str(k)]),
                    f"{p} fold {k}: the lock is not reproduced from its receipts")
        lrs[p] = lr
        out[p] = dict(locks=lr["status"])
        orc = store.receipt(OUTER[p])
        if orc is not None:
            rows = np.asarray(CV.bind(saved["curves"]["run_id"], content_sha256=saved["curves"]["content_sha256"],
                                      only=("rows",))["arrays"]["rows"])
            arrays, summary = outer_actions(p, data, lr, store, s, rows)
            stored = store.load_arrays(OUTER[p], orc["contract_sha256"])
            require(set(arrays) == set(stored) and all(np.array_equal(arrays[n], stored[n], equal_nan=True)
                                                       if arrays[n].dtype.kind == "f" else
                                                       np.array_equal(arrays[n], stored[n]) for n in arrays)
                    and digest(summary["folds"]) == digest(orc["record"]["folds"]),
                    f"{p}: outer actions are not reproduced")
            ors[p], oas[p] = orc, stored
            out[p]["outer"] = "reproduced"
    ev = store.read(EVALUATION)
    if ev is not None:
        require(set(lrs) == set(PROTOTYPES), "an evaluation exists without both lock records")
        bound = bind_seal(reg, arrays=True)
        if ors:
            data["labels"].release(_release_binding(lrs, ors, bound))
        body = jsonable(evaluate(data, reg, lrs, ors, oas, bound,
                                 {p: ledger.totals(upto=p)["prototypes"][p] for p in PROTOTYPES}))
        require(records.content_digest(body) == ev["content_sha256"], "the evaluation is not reproduced")
        out["evaluation"] = "reproduced"
    result = dict(run_id=run_id, verified=out, environment_matches=environment() == saved["environment"])
    print(json.dumps(result, indent=1))
    return result


def check() -> Dict[str, Any]:
    """Everything before the first fit, written nowhere: registration, code, settings, the seal binding (arrays
    authenticated), inputs, every fold's prepared inputs (the A0 bins and provider included), the existing-run guard,
    and the fit graph reconciled with the registered ceilings."""
    reg, _ = _authenticated(fits=False)
    data = load(reg)
    s = settings(reg, data["contract"])
    bound = bind_seal(reg, arrays=True, only=("rows", "y", "fold", f"{ARM}.native"))
    folds = {}
    for k in FOLDS:
        b0, a0 = prepare_b0(data, k), prepare_a0(data, k)
        z = b0["Z"]
        folds[str(k)] = dict(fitting_rows=int(len(b0["y"])), fitting_positives=int(b0["y"].sum()),
                             inner=[int((b0["inner"] == j).sum()) for j in O.INNER],
                             outer_rows=int(len(data["tables"][k]["outer"])),
                             inputs={c: dict(min=float(z[c].min()), median=float(z[c].median()), max=float(z[c].max()),
                                             distinct=int(z[c].nunique())) for c in O.SCORES},
                             b0_params_winner=s["winners"][k], a0=prep_summary("OPAQUE-A0", a0))
    held, pub = _held()
    g = fit_graph(reg)
    b = reg["budget"]
    recon = {p: dict(nodes=len(FOLDS), per_fold=b["estimators"][p]["per_fold"],
                     base=len(FOLDS) * b["estimators"][p]["per_fold"], ceiling=b["estimators"][p]["ceiling"],
                     retry_headroom=b["estimators"][p]["ceiling"] - len(FOLDS) * b["estimators"][p]["per_fold"])
             for p in PROTOTYPES}
    out = dict(registration=registration_pin(), settings_sha256=s["sha"],
               seal=dict(run_id=bound["run_id"], content_sha256=bound["content_sha256"],
                         rows=int(len(bound["arrays"]["rows"]))),
               existing_runs=existing_runs(), reservation=(held or {}).get("run_id"),
               publication=(pub or {}).get("run_id"),
               session="free" if session_free() else "held by a running session",
               folds=folds, fit_graph=g, reconciliation=recon)
    print(json.dumps(out, indent=1, default=str))
    return out


def main():
    p = argparse.ArgumentParser(prog="python -m selective_cascade.opaque_run")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--resume", metavar="RUN_ID")
    g.add_argument("--status", metavar="RUN_ID")
    g.add_argument("--verify", metavar="RUN_ID")
    args = p.parse_args()
    if args.check:
        check()
    elif args.run:
        start()
    elif args.resume:
        resume(args.resume)
    elif args.status:
        if not status(args.status)["consistent"]:
            sys.exit(1)
    else:
        verify(args.verify)


if __name__ == "__main__":
    main()
