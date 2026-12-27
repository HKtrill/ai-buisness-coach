"""Shared machinery of the Commit 4 correction runs (amendment ``correction_mechanisms.authorization``).

* **Registrations.** Each variant has its own registration under ``research_logs/pr48`` (id, version, the governing
  amendment and decision contract, the sealed hypothesis record it implements, its base registration, settings,
  budget, fit graph and stopping rules), refused unless its canonical digest equals its pin (``pins``).
* **Runs.** A correction run is a PR 47 node store (``corrected_cascade.store.NodeStore``, through the Commit 2 and
  Commit 3 stores, started as a Commit 4 run) under ``research_logs/pr48/step4a_corrections/``. It is never placed in
  the PR 48 root: the Commit 3 duplicate-run guard (``opaque_run.existing_runs``) classifies every run folder there
  and fails closed on a registration it does not know, so a correction run in the root would make
  ``opaque_run --check`` refuse. That guard is historical code (its run's code identity is recorded) and stays as
  it is.
* **Guard.** Here every folder named as a run is classified the same way, fail closed: its plan must authenticate,
  name its folder and Commit 4, and carry a correction registration. Each registration id has one write-once
  reservation and one publication record. Under an OS session lock a run is reserved (new ``c4`` id), its plan is
  staged and renamed into place, the publication is recorded, and only then does anything fit. A run is resumed
  only as the reserved run, with an unchanged plan.
* **Outcomes.** ``record_outcome`` writes the arm's ``iteration_outcome`` (``step4a.outcome_body``) with the
  candidate's row-level arrays (registry arrays, Git-ignored, bound by digest).
* **Reporting helpers** both arms share: gate-rejection arrays (``traces.rejection_report``), descriptive contrasts,
  the changed-decision subset, the fitting-to-outer shift and a Nadeau-Bengio-type corrected interval."""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from math import sqrt
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

import numpy as np

from corrected_cascade.store import StateError
from feature_research import research_records as records
from .. import contract as K

ROOT_NAME = "step4a_corrections"
ARMS = ("glass", "opaque")
FOLDS = tuple(range(5))
COMMIT = 4
PLAN = "plan"
SCOPES = {a: f"{a}.iteration1" for a in ARMS}
REGISTRATIONS = {
    "glass": dict(file="research_logs/pr48/step4a_glass_g1_v1.json", id="pr48-step4a-glass-g1", version="1.0.0",
                  short="g1", hypothesis="G-1"),
    "opaque": dict(file="research_logs/pr48/step4a_opaque_a0l_v1.json", id="pr48-step4a-opaque-a0l",
                   version="1.0.0", short="a0l", hypothesis="A0-L"),
}
SESSION_LOCK, STAGING = ".corrections_session.lock", ".corrections_staging"
RESERVATION_KIND, PUBLICATION_KIND = "pr48_step4a_correction_reservation", "pr48_step4a_correction_publication"
#: the shared files both correction implementations seal (each arm adds its runner and registration); test_repairs
#: covers Run A's implementation revisions r1 and r2 (registry records 4 and 9)
SHARED_FILES = ("selective_cascade/corrections/__init__.py", "selective_cascade/corrections/runs.py",
                "selective_cascade/corrections/pins.py", "selective_cascade/corrections/test_runs.py",
                "selective_cascade/corrections/test_repairs.py")


def require(ok, message: str) -> None:
    K.require(ok, f"corrections: {message}")


def jsonable(obj):
    from corrected_cascade.execution import jsonable as J
    return J(obj)


def root() -> Path:
    return K.ROOT / ROOT_NAME


# =========================================================================== registrations
def registration(arm: str) -> Dict[str, Any]:
    """The arm's variant registration at its pinned canonical digest, bound to amendment 1.1.0, the decision contract
    and the arm's iteration-1 hypothesis."""
    from ..amendment_pin import SHA256 as AMENDMENT
    from .pins import SHA256
    require(arm in ARMS, f"unknown arm {arm!r}")
    s = REGISTRATIONS[arm]
    reg = json.loads((K.BANK / s["file"]).read_text(encoding="utf-8"))
    got = records.content_digest({"registration": reg})
    require(got == SHA256[arm], f"{s['id']}: registration digest {got} is not the pinned {SHA256[arm]}")
    require((reg.get("id"), reg.get("version")) == (s["id"], s["version"]), f"{s['id']}: unexpected identity")
    g = reg["governing"]
    require(g["amendment"]["canonical_sha256"] == AMENDMENT and g["decision_contract"] == K.SHA256,
            f"{s['id']}: bound to another amendment or decision contract")
    h = reg["hypothesis"]
    require(h["id"] == s["hypothesis"] and h["scope"] == SCOPES[arm], f"{s['id']}: bound to another hypothesis")
    return reg


def registration_pin(arm: str) -> Dict[str, str]:
    from .pins import SHA256
    s = REGISTRATIONS[arm]
    return dict(id=s["id"], version=s["version"], canonical_sha256=SHA256[arm])


def bound_records(registry, arm: str, reg: Mapping[str, Any]) -> Dict[str, Any]:
    """The registry records a correction run binds, after the chain and every sealed input verify: the arm's sealed
    hypothesis (the registration's), its correction implementation (naming that hypothesis) and the comparator
    release. No outcome may exist yet."""
    chain = registry.verify(inputs=True)
    scope = SCOPES[arm]
    hyp, impl = chain.find("hypothesis", scope), chain.find("correction_implementation", scope)
    rel = chain.find("comparator_release")
    require(hyp is not None and impl is not None and rel is not None,
            f"{scope}: the hypothesis, correction implementation and comparator release must be registered first")
    h = reg["hypothesis"]
    require(hyp["seq"] == h["seq"] and hyp["content_sha256"] == h["content_sha256"] and hyp["body"]["id"] == h["id"],
            f"{scope}: the sealed hypothesis is not the one the registration implements")
    require(impl["body"]["hypothesis"]["content_sha256"] == hyp["content_sha256"] and impl["seq"] > hyp["seq"],
            f"{scope}: the correction implementation names another hypothesis")
    require(chain.find("iteration_outcome", scope) is None, f"{scope}: an outcome is already recorded")
    return dict(chain=chain, hypothesis=hyp, implementation=impl, release=rel,
                binding=dict(methodology=chain.find("methodology")["content_sha256"],
                             hypothesis=dict(seq=hyp["seq"], content_sha256=hyp["content_sha256"]),
                             correction_implementation=dict(seq=impl["seq"], content_sha256=impl["content_sha256"],
                                                            runner=impl["body"]["runner"]),
                             comparator_release=dict(seq=rel["seq"], content_sha256=rel["content_sha256"])))


# =========================================================================== the duplicate-run guard
def _pin_like(r) -> bool:
    return (isinstance(r, Mapping) and set(r) == {"id", "version", "canonical_sha256"}
            and all(isinstance(r[k], str) and r[k] for k in r) and _hex64(r["canonical_sha256"]))


def _hex64(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _arm_of(r) -> Optional[str]:
    """The arm whose correction registration identity ``r`` is, or None."""
    if not _pin_like(r):
        return None
    return next((a for a, s in REGISTRATIONS.items() if r["id"] == s["id"]), None)


def existing_runs(arm: Optional[str] = None, base: Optional[Path] = None) -> List[str]:
    """Every correction run (of ``arm``, or of either arm), after classifying EVERY folder named as a run
    (``c<commit>_<YYYYMMDD_HHMMSS>``) under the correction root. A run is published with its plan, so a run folder
    without an authenticated plan is never taken for an unused allocation: it fails closed (``StateError``), as does a
    plan that names another folder, another commit or no correction registration."""
    base = Path(base or root())
    out = []
    for d in sorted(base.iterdir()) if base.is_dir() else []:
        if not d.is_dir() or not records.RUN_ID.match(d.name):
            continue
        if not (d / f"{PLAN}.json").is_file():
            raise StateError(f"{d.name}: a correction run folder without a plan; its allocation cannot be established")
        try:
            body = records.read_run_record(d.name, PLAN, root=base)
        except Exception as exc:
            raise StateError(f"{d.name}: its plan does not authenticate ({type(exc).__name__}: {exc}); its "
                             "allocation cannot be established") from None
        run = body.get("run") if isinstance(body.get("run"), Mapping) else {}
        if run.get("run_id") != d.name or run.get("commit") != COMMIT or not d.name.startswith(f"c{COMMIT}_"):
            raise StateError(f"{d.name}: its plan names run {run.get('run_id')!r} of commit {run.get('commit')!r}, not "
                             "this Commit 4 folder")
        a = _arm_of(body.get("registration"))
        if a is None:
            raise StateError(f"{d.name}: its plan names no correction registration ({body.get('registration')!r})")
        if arm is None or a == arm:
            out.append(d.name)
    return out


def _record_name(arm: str, what: str) -> str:
    return f"{REGISTRATIONS[arm]['short']}_{what}.json"


def _root_record(arm: str, what: str, kind: str, extra) -> Optional[Dict[str, Any]]:
    """A write-once record of the correction root, authenticated (content digest, kind, this arm's registration id,
    a Commit 4 run id and ``extra``), or None when absent. One that does not authenticate fails closed."""
    f = root() / _record_name(arm, what)
    if not f.exists():
        return None
    try:
        body = json.loads(f.read_text(encoding="utf-8"))
        sections = {k: v for k, v in body.items() if k != "content_sha256"}
        ok = (records.content_digest(sections) == body.get("content_sha256") and body.get("kind") == kind
              and _arm_of(body.get("registration")) == arm
              and records.check_run_id(body.get("run_id")).startswith(f"c{COMMIT}_") and extra(body))
    except Exception as exc:
        raise StateError(f"{f.name} does not authenticate ({type(exc).__name__}: {exc}): the allocation may be "
                         "spent; inspect it before anything else") from None
    if not ok:
        raise StateError(f"{f.name} does not authenticate: the allocation may be spent; inspect it before anything "
                         "else")
    return body


def reservation(arm: str) -> Optional[Dict[str, Any]]:
    return _root_record(arm, "reservation", RESERVATION_KIND, lambda b: True)


def publication(arm: str) -> Optional[Dict[str, Any]]:
    """The publication record: it exists from the moment the reserved run was in place with its authenticated plan,
    before any fit, so once it exists fitting may have begun."""
    return _root_record(arm, "publication", PUBLICATION_KIND,
                        lambda b: _hex64(b.get("reservation_sha256")) and _hex64(b.get("plan_sha256")))


def _write_once(name: str, sections: Mapping[str, Any], refused: str) -> None:
    from .. import opaque_run as P
    P._write_once(root(), name, sections, refused)


def _reserve(arm: str, run_id: str) -> Dict[str, Any]:
    from feature_research.research_records import _now
    _write_once(_record_name(arm, "reservation"),
                dict(kind=RESERVATION_KIND, registration=registration_pin(arm), run_id=records.check_run_id(run_id),
                     reserved_utc=_now(), pid=os.getpid()),
                f"the {REGISTRATIONS[arm]['hypothesis']} run is already reserved: it is resumed, never started again")
    return reservation(arm)


def _mark_published(arm: str, run_id: str, plan_sha256: str) -> Dict[str, Any]:
    from feature_research.research_records import _now
    held = reservation(arm)
    require(held is not None and held["run_id"] == run_id, f"{run_id} is not the reserved {arm} correction run")
    _write_once(_record_name(arm, "publication"),
                dict(kind=PUBLICATION_KIND, registration=registration_pin(arm), run_id=run_id,
                     reservation_sha256=held["content_sha256"], plan_sha256=plan_sha256, published_utc=_now()),
                f"the {REGISTRATIONS[arm]['hypothesis']} run is already published")
    return publication(arm)


def _held(arm: str):
    held, pub = reservation(arm), publication(arm)
    if pub is not None and (held is None or pub["run_id"] != held["run_id"]
                            or pub["reservation_sha256"] != held["content_sha256"]):
        raise StateError(f"{_record_name(arm, 'publication')} names run {pub['run_id']}, which is not the reserved "
                         f"run ({held and held['run_id']}): inspect both records")
    return held, pub


class session:
    """The correction session lock: an OS lock on ``step4a_corrections/.corrections_session.lock`` held for the whole
    session (``flock``, or ``msvcrt.locking`` on Windows), released by the operating system when the process ends.
    A concurrent session is refused, which closes the race between checking for earlier runs and reserving."""

    def __init__(self, base: Optional[Path] = None):
        self.base = Path(base or root())

    def __enter__(self):
        self.base.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.base / SESSION_LOCK, "a+b")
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
            raise StateError("another correction session is running here: wait for it to end") from None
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


def _publish(arm: str, run_id: str, body: Mapping[str, Any], store_cls, seeds, code_files):
    """Create the reserved run: its plan written in the staging folder, the folder renamed into the correction root
    (the run appears with its authenticated plan or not at all), then the publication record, before any fit. An
    earlier unpublished staging copy is set aside, never reused or deleted; one holding node evidence fails closed."""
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
    _mark_published(arm, run_id, saved["content_sha256"])
    return store


@contextmanager
def opened(arm: str, body: Mapping[str, Any], store_cls, *, seeds: Mapping[str, int],
           code_files: Sequence[str]) -> Iterator[Any]:
    """The arm's correction run under the session lock, yielded with the lock held. Nothing reserved: a new Commit 4
    run id is reserved (announced), published with ``body`` as its plan, and yielded. Already reserved: resumed as
    that run (published now if it stopped before publication without node evidence; a published run whose folder is
    missing fails closed), and its plan must equal ``body`` (the inputs are unchanged)."""
    base = root()
    base.mkdir(parents=True, exist_ok=True)
    with session(base):
        held, pub = _held(arm)
        prior = existing_runs(arm)
        if held is None:
            require(pub is None and not prior, f"{arm}: correction runs {prior} exist without a reservation: inspect "
                                               "them")
            run_id = records.new_run_id(COMMIT)
            _reserve(arm, run_id)
            print(json.dumps(dict(arm=arm, run_id=run_id, reserved=True)), flush=True)
            store = _publish(arm, run_id, body, store_cls, seeds, code_files)
        else:
            run_id = held["run_id"]
            require(prior in ([], [run_id]), f"{arm}: correction runs {prior} besides the reserved {run_id}")
            folder = base / run_id
            if pub is None and not folder.exists():
                store = _publish(arm, run_id, body, store_cls, seeds, code_files)
            elif pub is None:
                if (folder / "nodes").exists() or any(folder.glob("node_*")):
                    raise StateError(f"{run_id}: reserved and unpublished, but its folder holds node evidence: "
                                     "inspect it")
                store = store_cls(base, run_id)
                saved = store.reopen()
                _mark_published(arm, run_id, saved["content_sha256"])
            else:
                require(folder.is_dir(), f"{run_id} was published but its folder is missing: it may hold consumed "
                                         "work; inspect it")
                store = store_cls(base, run_id)
                saved = store.reopen()
                require(pub["plan_sha256"] == saved["content_sha256"], f"{run_id}: its plan is not the published one")
            print(json.dumps(dict(arm=arm, run_id=run_id, resumed=True)), flush=True)
        require(records.content_digest(dict(body)) == store.plan()["content_sha256"],
                f"{run_id}: the inputs differ from the run's plan")
        yield store


# =========================================================================== the iteration outcome
def record_outcome(registry, arm: str, outcome: str, *, fits: int, seconds: float, detail: Mapping[str, Any],
                   disposition: Optional[str] = None,
                   arrays: Optional[Mapping[str, np.ndarray]] = None) -> Dict[str, Any]:
    """The arm's iteration_outcome record (write-once; ``step4a.outcome_body`` checks the outcome's required
    facts), with the candidate's row-level arrays when it reached outer scoring."""
    from .. import step4a as W
    body = W.outcome_body(arm, 1, outcome, fits=fits, seconds=seconds, detail=jsonable(dict(detail)),
                          disposition=disposition)
    return registry.register("iteration_outcome", SCOPES[arm], jsonable(body), arrays=arrays)


# =========================================================================== reporting helpers
def rejection_arrays(prefix: str, candidates: Sequence[Mapping[str, Any]], gates: Sequence[str]):
    """reporting.gate_rejections for one family of candidates: the validated report's aggregate (per gate, pass,
    fold and nested call) and every candidate as arrays (``<prefix>.<field>``), with its gate outcomes and reason."""
    from .. import traces as T
    rep = T.rejection_report(candidates, gates)
    rows = rep["candidates"]
    metric_names = sorted({m for c in rows for m in c["metrics"]})
    arrays = {f"{prefix}.pass": np.array([str(c["pass"]) for c in rows], dtype=str),
              f"{prefix}.fold": np.array([int(c["fold"]) for c in rows], dtype=np.int16),
              f"{prefix}.call": np.array([str(c["call"]) for c in rows], dtype=str),
              f"{prefix}.id": np.array([str(c["id"]) for c in rows], dtype=str),
              f"{prefix}.definition": np.array([str(c["definition"]) for c in rows], dtype=str),
              f"{prefix}.support": np.array([int(c["support"]) for c in rows], dtype=np.int64),
              f"{prefix}.reason": np.array([c["reason"] or "" for c in rows], dtype=str),
              f"{prefix}.eligible": np.array([bool(c["eligible"]) for c in rows], dtype=np.int8)}
    for m in metric_names:
        arrays[f"{prefix}.metric.{m}"] = np.array([float(c["metrics"].get(m, np.nan)) for c in rows], dtype=float)
    for g in gates:
        arrays[f"{prefix}.gate.{g}"] = np.array([bool(c["gates"][g]) for c in rows], dtype=np.int8)
    if not rows:
        arrays = {k: v.reshape(0) for k, v in arrays.items()}
    summary = dict(aggregate=rep["aggregate"], totals=rep["totals"], gates=list(gates), metrics=metric_names,
                   role=rep["role"])
    return summary, arrays


CONTRAST_KEYS = ("coverage", "precision", "npv", "effective_recall", "selective_risk", "retention_positive",
                 "retention_negative")


def contrasts(y, a, comparators: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Candidate minus comparator at the locked points, pooled (reporting.descriptive_panel: precision, NPV and
    effective-recall contrasts against C_ref and C_std, descriptive, no practical margin); every available comparator
    is labelled with its outer status."""
    from .. import comparators as C
    cand = C.action_point(y, a)
    out = {}
    for c, v in comparators.items():
        if v["actions"] is None:
            out[c] = dict(status=v["status"], contrast=None)
            continue
        ref = C.action_point(y, np.asarray(v["actions"]).astype(int))
        out[c] = dict(status=v["status"], candidate={k: cand.get(k) for k in CONTRAST_KEYS},
                      comparator={k: ref.get(k) for k in CONTRAST_KEYS},
                      difference={k: (None if cand.get(k) is None or ref.get(k) is None else
                                      float(cand[k]) - float(ref[k])) for k in CONTRAST_KEYS})
    return dict(comparators=out, role="descriptive: no practical margin and no claim")


def changed_subset(y, a, ref) -> Dict[str, Any]:
    """The changed-decision subset against a comparator: rows whose action differs, by class and by the pair of
    actions, with the candidate's and the comparator's precision and NPV on those rows."""
    y, a, ref = np.asarray(y).astype(int), np.asarray(a).astype(int), np.asarray(ref).astype(int)
    m = a != ref

    def quality(act):
        pos, neg = (act == 1) & m, (act == 0) & m
        return dict(issued_positive=int(pos.sum()), issued_negative=int(neg.sum()),
                    precision=None if not pos.any() else float(y[pos].mean()),
                    npv=None if not neg.any() else float(1 - y[neg].mean()))
    pairs = {f"{u}->{v}": dict(rows=int((m & (ref == u) & (a == v)).sum()),
                               positives=int((m & (ref == u) & (a == v) & (y == 1)).sum()))
             for u in (-1, 0, 1) for v in (-1, 0, 1) if u != v}
    return dict(rows=int(m.sum()), positives=int((m & (y == 1)).sum()), negatives=int((m & (y == 0)).sum()),
                pairs=pairs, candidate=quality(a), comparator=quality(ref),
                rule="rows whose action differs from the comparator's (comparator action -> candidate action)")


def nadeau_bengio(diffs: Sequence[float], test_to_train: float, level: float) -> Dict[str, Any]:
    """A Nadeau-Bengio-type corrected t interval for the mean of fold-level differences (sensitivity check only):
    variance s^2 (ddof 1) inflated by (1/J + n_test/n_train), t with J - 1 degrees of freedom."""
    from scipy import stats
    d = np.asarray([x for x in diffs if x is not None and np.isfinite(x)], float)
    J = len(d)
    if J < 2:
        return dict(folds=J, interval=[None, None], level=level, role="sensitivity check only")
    mean, s2 = float(d.mean()), float(d.var(ddof=1))
    half = float(stats.t.ppf(1 - (1 - level) / 2, J - 1) * sqrt((1 / J + test_to_train) * s2))
    return dict(folds=J, mean=mean, interval=[mean - half, mean + half], level=level, test_to_train=test_to_train,
                role="sensitivity check only: fold-level differences with the corrected variance")


def fold_coverage_differences(a, ref, fold) -> List[Optional[float]]:
    a, ref, fold = np.asarray(a), np.asarray(ref), np.asarray(fold).astype(int)
    return [float((a[fold == k] != -1).mean() - (ref[fold == k] != -1).mean()) for k in FOLDS]


def fitting_to_outer(fitting: Mapping[str, Mapping[str, Any]], outer: Mapping[str, Mapping[str, Any]]
                     ) -> Dict[str, Any]:
    """Per fold, the locked candidate's outer value minus its fitting value (coverage, precision, NPV, effective
    recall)."""
    out = {}
    for k in FOLDS:
        f, o = fitting.get(str(k)), outer.get(str(k))
        if not f or not o:
            out[str(k)] = None
            continue
        out[str(k)] = {m: (None if f.get(m) is None or o.get(m) is None else float(o[m]) - float(f[m]))
                       for m in ("coverage", "precision", "npv", "effective_recall")}
    return out


NOT_COMPUTED = dict(
    matched_axes="precision at matched effective recall, effective recall at matched precision and NPV at matched "
                 "negative issuance are not computed: only coverage matching (comparisons.matching, R1 and R2) has a "
                 "registered rule, so they stay due for the Commit 6 per-arm table as for Commits 2-3 (research_logs/"
                 "pr48/README.md, outstanding reporting requirements); risk at matched coverage is reported through R1 "
                 "and R2",
    ablations="model-removal ablations and A_model are Phase 3 (amendment ablations): not run, not charged",
    economics="no economic quantity is computed in PR 48")


# =========================================================================== read-only command line
RUNNERS = dict(glass="selective_cascade.corrections.glass_g1", opaque="selective_cascade.corrections.opaque_a0l")


def check(registry=None) -> Dict[str, Any]:
    """Read-only pre-flight: both registrations authenticate (pins, amendment, decision contract and the sealed
    hypothesis each implements), the correction run root classifies, and each arm's registry state."""
    import importlib
    from .. import registry as G
    reg = registry or G.Registry()
    chain = reg.verify(inputs=True)
    out: Dict[str, Any] = dict(root=str(root()), runs=existing_runs(), arms={})
    for arm in ARMS:
        r = registration(arm)
        h, scope = r["hypothesis"], SCOPES[arm]
        hyp = chain.find("hypothesis", scope)
        require(hyp is not None and (hyp["seq"], hyp["content_sha256"], hyp["body"]["id"]) ==
                (h["seq"], h["content_sha256"], h["id"]), f"{scope}: the sealed hypothesis is not the registration's")
        impl, outcome = chain.find("correction_implementation", scope), chain.find("iteration_outcome", scope)
        mod = importlib.import_module(RUNNERS[arm])
        out["arms"][arm] = dict(
            registration=registration_pin(arm), hypothesis=dict(id=h["id"], seq=h["seq"],
                                                                content_sha256=h["content_sha256"]),
            runner=f"{RUNNERS[arm]}:run", files=list(mod.IMPLEMENTATION_FILES),
            correction_implementation=None if impl is None else dict(seq=impl["seq"], runner=impl["body"]["runner"],
                                                                      content_sha256=impl["content_sha256"]),
            iteration_outcome=None if outcome is None else dict(seq=outcome["seq"], outcome=outcome["body"]["outcome"]),
            state=("outcome recorded" if outcome else "implementation registered: stage 8 runs it" if impl else
                   "awaiting its correction_implementation record"))
        if impl is not None:
            require(impl["body"]["runner"] == f"{RUNNERS[arm]}:run" and
                    impl["body"]["hypothesis"]["content_sha256"] == hyp["content_sha256"],
                    f"{scope}: the registered implementation is not this runner for this hypothesis")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m selective_cascade.corrections.runs",
                                 description="PR 48 Step 4A correction runs (read-only)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="authenticate both registrations and report each arm's state")
    g.add_argument("--files", choices=ARMS, help="the files an arm's correction_implementation record seals")
    a = ap.parse_args(argv)
    if a.files:
        import importlib
        print("\n".join(importlib.import_module(RUNNERS[a.files]).IMPLEMENTATION_FILES))
        return 0
    print(json.dumps(check(), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
