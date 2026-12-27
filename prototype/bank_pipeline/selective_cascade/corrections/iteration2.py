"""PR 48 Commit 4, Step 4A: the second correction iteration (amendment ``stopping.S4`` and ``timing.iteration_2``).

The sealed workflow (``selective_cascade.step4a``) seals the iteration-1 hypotheses, registers and runs the iteration-1
implementations (stages 5 and 8), and in stage 10 records each arm's S4 decision: "opened: iteration-2 hypothesis
sealed" for an arm whose iteration-2 hypothesis exists, "not opened" for an arm the person closes. It has no command
for iteration 2's own steps. They use the registry kinds the methodology record already defines for them
(``hypothesis``, ``correction_implementation`` and ``iteration_outcome`` with scope ``<arm>.iteration2``) and the rules
iteration 1 follows, in this order:

1. ``seal``: the reviewed draft (``research_logs/pr48/step4a_iteration2_hypotheses.json``) becomes the arm's
   ``hypothesis:<arm>.iteration2`` record with its exposure record (every outer result seen before sealing), only
   after the arm's iteration-1 outcome, only if that outcome did not qualify, only if no S4 record closes the arm,
   and only for the draft whose LF SHA-256 the person passes.
2. ``python -m selective_cascade.step4a run``: stage 10 records S4 for the arm ("opened").
3. ``implement``: the runner and its files, sealed as ``correction_implementation:<arm>.iteration2`` after both.
4. ``run``: the sealed runner records the iteration's single outcome (``iteration_outcome:<arm>.iteration2``).

Iteration-2 correction runs live under ``step4a_corrections/iteration2/``: the iteration-1 guard
(``runs.existing_runs``) only classifies run-named folders of ``step4a_corrections/`` and so never sees them, and this
module's guard classifies every run-named folder here the same way, fail closed. Nothing here changes a sealed file
or replaces a record.

CLI (from ``prototype/bank_pipeline``):
    python -m selective_cascade.corrections.iteration2 status                       read-only
    python -m selective_cascade.corrections.iteration2 digest                       the draft's LF SHA-256
    python -m selective_cascade.corrections.iteration2 seal --arm glass --sha256 X
    python -m selective_cascade.corrections.iteration2 implement --arm glass --runner M:F --files ... --reason R
    python -m selective_cascade.corrections.iteration2 run --arm glass [--evidence DIR ...]"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

from corrected_cascade.store import StateError
from feature_research import research_records as records
from .. import contract as K
from . import runs

ARMS = ("glass", "opaque")
ITERATION = 2
DRAFT = "research_logs/pr48/step4a_iteration2_hypotheses.json"
SELF = "selective_cascade/corrections/iteration2.py"
ROOT_NAME = "iteration2"
COMMIT = runs.COMMIT
PLAN = runs.PLAN
#: the iteration-2 variant registrations (one per arm that opens iteration 2)
REGISTRATIONS = {
    "glass": dict(file="research_logs/pr48/step4a_glass_g2_v1.json", id="pr48-step4a-glass-g2", version="1.0.0",
                  short="g2", hypothesis="G-2"),
}
SESSION_LOCK, STAGING = runs.SESSION_LOCK, runs.STAGING
RESERVATION_KIND, PUBLICATION_KIND = runs.RESERVATION_KIND, runs.PUBLICATION_KIND
#: the draft's own fields beside the amendment's iteration_records contents
DRAFT_FIELDS = ("id", "title", "mechanism", "seen_before_sealing", "exposure_shaping")


def require(ok, message: str) -> None:
    K.require(ok, f"iteration 2: {message}")


def scope(arm: str) -> str:
    require(arm in ARMS, f"unknown arm {arm!r}")
    return f"{arm}.iteration{ITERATION}"


def root() -> Path:
    return runs.root() / ROOT_NAME


def draft_digest() -> str:
    from .. import registry as G
    return G.file_sha256_lf(K.BANK / DRAFT)


def registration_pin(arm: str) -> Dict[str, str]:
    require(arm in REGISTRATIONS, f"{arm}: no iteration-2 registration")
    from .g2_pin import SHA256
    s = REGISTRATIONS[arm]
    return dict(id=s["id"], version=s["version"], canonical_sha256=SHA256)


# =========================================================================== 1. the hypothesis record
def load_draft(spec: Mapping[str, Any], arm: str) -> Dict[str, Any]:
    """The arm's iteration-2 draft, checked against iteration_records and the permitted mechanism families."""
    from .. import registry as G
    from .. import step4a as W
    draft = G.parse((K.BANK / DRAFT).read_bytes())
    require(draft.get("iteration") == ITERATION and arm in (draft.get("arms") or {}),
            f"{arm}: the draft holds no iteration-2 hypothesis for this arm")
    require(len(spec["iteration_records"]["contents"]) == len(W.CONTENTS) + 1, "iteration_records.contents changed")
    h = draft["arms"][arm]
    missing = [c for c in W.CONTENTS + DRAFT_FIELDS if not h.get(c)]
    require(not missing, f"{arm}: the draft lacks {missing}")
    require(h["mechanism"] in spec["correction_mechanisms"]["permitted_families"][arm],
            f"{arm}: the mechanism {h['mechanism']!r} is outside the permitted families "
            "(correction_mechanisms.new_mechanism needs its own amendment first)")
    return draft


def exposure_record(chain, spec: Mapping[str, Any], h: Mapping[str, Any]) -> Dict[str, Any]:
    """Every outer result seen before sealing (exposure_ledger and timing.iteration_2): the registered historical
    entries, the chain's exposing records and the draft's list, with how the exposure shaped the mechanism."""
    return dict(entries_at_registration=[e["id"] for e in spec["exposure_ledger"]["entries_at_registration"]],
                chain=chain.exposures(), seen_before_sealing=list(h["seen_before_sealing"]),
                shaping=h["exposure_shaping"], rule=spec["exposure_ledger"]["rule"],
                timing=spec["timing"]["iteration_2"])


def hypothesis_body(draft: Mapping[str, Any], arm: str, chain, spec: Mapping[str, Any]) -> Dict[str, Any]:
    h = dict(draft["arms"][arm])
    o1 = chain.find("iteration_outcome", f"{arm}.iteration1")
    h1 = chain.find("hypothesis", f"{arm}.iteration1")
    h["iteration"] = ITERATION
    h["exposure"] = exposure_record(chain, spec, h)
    h["bindings"] = dict(methodology=chain.find("methodology")["content_sha256"],
                         comparator_locks={a: chain.find("comparator_locks", a)["content_sha256"] for a in ARMS},
                         comparator_release=chain.find("comparator_release")["content_sha256"],
                         iteration1=dict(hypothesis=dict(seq=h1["seq"], id=h1["body"]["id"],
                                                         content_sha256=h1["content_sha256"]),
                                         outcome=dict(seq=o1["seq"], outcome=o1["body"]["outcome"],
                                                      content_sha256=o1["content_sha256"])))
    h["timing"] = spec["timing"]["iteration_2"]
    h["rule"] = spec["stopping"]["S4"]
    return h


def seal(registry, spec: Mapping[str, Any], arm: str, sha256: str) -> Dict[str, Any]:
    """Seal the arm's iteration-2 hypothesis (registry kind hypothesis, scope ``<arm>.iteration2``) from the reviewed
    draft. Refused unless the arm's iteration-1 outcome is recorded and did not qualify, no S4 record closes the arm,
    no iteration-2 hypothesis exists and ``sha256`` is the draft's LF SHA-256."""
    from .. import step4a as W
    sc = scope(arm)
    chain = registry.verify(inputs=True)
    existing = chain.find("hypothesis", sc)
    if existing is not None:
        return dict(status="verified", seq=existing["seq"], id=existing["body"]["id"],
                    content_sha256=existing["content_sha256"])
    o1 = chain.find("iteration_outcome", f"{arm}.iteration1")
    require(o1 is not None, f"{arm}: the iteration-1 outcome is not recorded")
    require(not W.recorded_qualification(o1["body"], spec), f"{arm}: qualified at iteration 1 (stopping.S4 closes it)")
    s4 = chain.find("second_iteration", arm)
    require(s4 is None, f"{arm}: stopping.S4 already recorded {s4 and s4['body']['decision']!r}; a second iteration "
                        "opens only before that record")
    got = draft_digest()
    require(sha256 == got, f"the draft's LF SHA-256 is {got}, not the reviewed {sha256}")
    draft = load_draft(spec, arm)
    rec = registry.register("hypothesis", sc, hypothesis_body(draft, arm, chain, spec), inputs=[DRAFT, SELF])
    return dict(status="sealed", seq=rec["seq"], id=rec["body"]["id"], content_sha256=rec["content_sha256"])


# =========================================================================== 2. the implementation record
def implement(registry, *, arm: str, runner: str, files: Sequence[str], reason: str,
              modifies: Sequence[str] = ()) -> Dict[str, Any]:
    """Register the arm's iteration-2 correction implementation after its hypothesis and the S4 record that opens the
    iteration. A file sealed earlier is re-sealed only when listed in ``modifies`` (the registry's rule)."""
    sc = scope(arm)
    chain = registry.verify(inputs=True)
    hyp, s4 = chain.find("hypothesis", sc), chain.find("second_iteration", arm)
    require(hyp is not None, f"{sc}: the hypothesis record is not sealed (timing.iteration_2)")
    require(s4 is not None and str(s4["body"]["decision"]).startswith("opened") and s4["seq"] > hyp["seq"],
            f"{arm}: stopping.S4 has not recorded the second iteration as opened (python -m selective_cascade.step4a run)")
    existing = chain.find("correction_implementation", sc)
    if existing is not None:
        require(existing["body"]["runner"] == runner and sorted(existing["inputs"]) == sorted(set(files)),
                f"{sc}: a different implementation is already registered")
        return dict(status="verified", seq=existing["seq"])
    require(chain.find("iteration_outcome", sc) is None, f"{sc}: an outcome is already recorded")
    require(reason.strip(), "an implementation names its reason")
    mod, sep, fn = runner.partition(":")
    require(sep and mod.startswith("selective_cascade.corrections.") and fn.isidentifier(),
            "the runner is 'selective_cascade.corrections.<module>:<function>'")
    files = sorted(set(files))
    require(f"{mod.replace('.', '/')}.py" in files, f"the runner's module {mod} must be among the sealed files")
    require(set(modifies) <= set(files), "every modified file is sealed by this record")
    require(callable(getattr(importlib.import_module(mod), fn, None)), f"{runner} is not callable")
    rec = registry.register("correction_implementation", sc, dict(
        runner=runner, modifies=sorted(modifies), reason=reason, iteration=ITERATION,
        hypothesis=dict(id=hyp["body"]["id"], seq=hyp["seq"], content_sha256=hyp["content_sha256"]),
        second_iteration=dict(seq=s4["seq"], content_sha256=s4["content_sha256"])), inputs=files)
    return dict(status="registered", seq=rec["seq"])


# =========================================================================== 3. the run
def run(registry, spec: Mapping[str, Any], arm: str) -> Dict[str, Any]:
    """Run the arm's sealed iteration-2 runner; it records the iteration's single outcome."""
    from .. import step4a as W
    sc = scope(arm)
    chain = registry.verify(inputs=True)
    done = chain.find("iteration_outcome", sc)
    if done is None:
        impl = chain.find("correction_implementation", sc)
        require(impl is not None, f"{sc}: no correction_implementation record (run 'implement' first)")
        mod, _, fn = impl["body"]["runner"].partition(":")
        require(f"{mod.replace('.', '/')}.py" in impl["inputs"], f"{arm}: the runner is not a sealed input")
        getattr(importlib.import_module(mod), fn)(registry=registry, spec=spec, scope=sc)
        done = registry.verify(inputs=True).find("iteration_outcome", sc)
        require(done is not None, f"{arm}: the runner recorded no outcome")
    qualified = W.recorded_qualification(done["body"], spec)
    return dict(seq=done["seq"], outcome=done["body"]["outcome"], disposition=done["body"].get("disposition"),
                qualified=qualified, cycle="complete: two iterations per arm (continuation.correction_cycle)")


def state(registry=None) -> Dict[str, Any]:
    """Read-only: each arm's iteration-1 outcome, S4 decision and iteration-2 records."""
    from .. import registry as G
    reg = registry or G.Registry()
    chain = reg.verify(inputs=True)
    out = dict(draft=dict(path=DRAFT, sha256_lf=draft_digest()), root=str(root()), runs=existing_runs(), arms={})
    for arm in ARMS:
        o1, s4 = chain.find("iteration_outcome", f"{arm}.iteration1"), chain.find("second_iteration", arm)
        got = {k: chain.find(k, scope(arm)) for k in ("hypothesis", "correction_implementation", "iteration_outcome")}
        out["arms"][arm] = dict(
            iteration1=None if o1 is None else o1["body"]["outcome"],
            s4=None if s4 is None else dict(seq=s4["seq"], decision=s4["body"]["decision"]),
            iteration2={k: None if r is None else dict(seq=r["seq"], content_sha256=r["content_sha256"],
                                                      **({"outcome": r["body"]["outcome"]} if k == "iteration_outcome"
                                                         else {}))
                        for k, r in got.items()},
            state=("closed: no second iteration" if s4 is not None and not str(s4["body"]["decision"]).startswith("opened")
                   else "outcome recorded" if got["iteration_outcome"] else "implementation registered: run it"
                   if got["correction_implementation"] else "opened: implement next" if s4 is not None
                   else "hypothesis sealed: record S4 next (step4a run)" if got["hypothesis"]
                   else "awaiting a sealed hypothesis or the person's S4 decision"))
    return out


# =========================================================================== 4. the iteration-2 run root and guard
def _arm_of(r) -> Optional[str]:
    if not runs._pin_like(r):
        return None
    return next((a for a, s in REGISTRATIONS.items() if r["id"] == s["id"]), None)


def existing_runs(arm: Optional[str] = None, base: Optional[Path] = None) -> List[str]:
    """Every iteration-2 correction run (of ``arm`` or any), after classifying EVERY run-named folder of the
    iteration-2 root, fail closed as ``runs.existing_runs`` does."""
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
            raise StateError(f"{d.name}: its plan does not authenticate ({type(exc).__name__}: {exc})") from None
        r = body.get("run") if isinstance(body.get("run"), Mapping) else {}
        if r.get("run_id") != d.name or r.get("commit") != COMMIT or not d.name.startswith(f"c{COMMIT}_"):
            raise StateError(f"{d.name}: its plan is not this Commit 4 folder's")
        a = _arm_of(body.get("registration"))
        if a is None:
            raise StateError(f"{d.name}: its plan names no iteration-2 registration ({body.get('registration')!r})")
        if arm is None or a == arm:
            out.append(d.name)
    return out


def _record_name(arm: str, what: str) -> str:
    return f"{REGISTRATIONS[arm]['short']}_{what}.json"


def _root_record(arm: str, what: str, kind: str, extra) -> Optional[Dict[str, Any]]:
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
        raise StateError(f"{f.name} does not authenticate ({type(exc).__name__}: {exc}): inspect it") from None
    if not ok:
        raise StateError(f"{f.name} does not authenticate: the allocation may be spent; inspect it")
    return body


def reservation(arm: str) -> Optional[Dict[str, Any]]:
    return _root_record(arm, "reservation", RESERVATION_KIND, lambda b: True)


def publication(arm: str) -> Optional[Dict[str, Any]]:
    return _root_record(arm, "publication", PUBLICATION_KIND,
                        lambda b: runs._hex64(b.get("reservation_sha256")) and runs._hex64(b.get("plan_sha256")))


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
    require(held is not None and held["run_id"] == run_id, f"{run_id} is not the reserved {arm} iteration-2 run")
    _write_once(_record_name(arm, "publication"),
                dict(kind=PUBLICATION_KIND, registration=registration_pin(arm), run_id=run_id,
                     reservation_sha256=held["content_sha256"], plan_sha256=plan_sha256, published_utc=_now()),
                f"the {REGISTRATIONS[arm]['hypothesis']} run is already published")
    return publication(arm)


def _publish(arm: str, run_id: str, body: Mapping[str, Any], store_cls, seeds, code_files):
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
    """``runs.opened`` for the iteration-2 root: under its session lock, a new reserved and published run, or the
    reserved run resumed with an unchanged plan."""
    base = root()
    base.mkdir(parents=True, exist_ok=True)
    with runs.session(base):
        held, pub = reservation(arm), publication(arm)
        if pub is not None and (held is None or pub["run_id"] != held["run_id"]
                                or pub["reservation_sha256"] != held["content_sha256"]):
            raise StateError(f"{_record_name(arm, 'publication')} does not name the reserved run: inspect both")
        prior = existing_runs(arm)
        if held is None:
            require(pub is None and not prior, f"{arm}: iteration-2 runs {prior} exist without a reservation")
            run_id = records.new_run_id(COMMIT)
            _reserve(arm, run_id)
            print(json.dumps(dict(arm=arm, iteration=ITERATION, run_id=run_id, reserved=True)), flush=True)
            store = _publish(arm, run_id, body, store_cls, seeds, code_files)
        else:
            run_id = held["run_id"]
            require(prior in ([], [run_id]), f"{arm}: iteration-2 runs {prior} besides the reserved {run_id}")
            folder = base / run_id
            if pub is None and not folder.exists():
                store = _publish(arm, run_id, body, store_cls, seeds, code_files)
            elif pub is None:
                if (folder / "nodes").exists() or any(folder.glob("node_*")):
                    raise StateError(f"{run_id}: reserved and unpublished, but its folder holds node evidence")
                store = store_cls(base, run_id)
                saved = store.reopen()
                _mark_published(arm, run_id, saved["content_sha256"])
            else:
                require(folder.is_dir(), f"{run_id} was published but its folder is missing: inspect it")
                store = store_cls(base, run_id)
                saved = store.reopen()
                require(pub["plan_sha256"] == saved["content_sha256"], f"{run_id}: its plan is not the published one")
            print(json.dumps(dict(arm=arm, iteration=ITERATION, run_id=run_id, resumed=True)), flush=True)
        require(records.content_digest(dict(body)) == store.plan()["content_sha256"],
                f"{run_id}: the inputs differ from the run's plan")
        yield store


# =========================================================================== CLI
def _spec(evidence: Sequence[Path] = ()) -> Dict[str, Any]:
    """Stage 1's checks (amendment 1.1.0 and 1.0.0 in full, every decision, no contradiction, external evidence)."""
    from .. import amendment as AM
    value, base, spec = AM.read(full=True)
    dec = AM.decisions(value, spec, base)
    require(all(dec.values()), f"decision checks failed: {[k for k, v in dec.items() if not v]}")
    require(not AM.contradictions(spec), "the effective specification keeps a contradicted 1.0.0 passage")
    if evidence:
        summ = AM.summary(value, base, spec, full=True, evidence=list(evidence))
        require(not summ["external_evidence"]["required_missing"],
                f"external evidence missing: {summ['external_evidence']['required_missing']}")
    return spec


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .. import registry as G
    ap = argparse.ArgumentParser(prog="python -m selective_cascade.corrections.iteration2",
                                 description="PR 48 Step 4A: the second correction iteration")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="each arm's iteration-2 state (read-only)")
    sub.add_parser("digest", help="the draft's LF SHA-256 (read-only)")
    s = sub.add_parser("seal", help="seal the arm's iteration-2 hypothesis from the reviewed draft")
    s.add_argument("--arm", required=True, choices=ARMS)
    s.add_argument("--sha256", required=True, help="the reviewed draft's LF SHA-256")
    m = sub.add_parser("implement", help="register the arm's iteration-2 correction implementation")
    m.add_argument("--arm", required=True, choices=ARMS)
    m.add_argument("--runner", required=True)
    m.add_argument("--files", nargs="+", required=True)
    m.add_argument("--modifies", nargs="*", default=[])
    m.add_argument("--reason", required=True)
    r = sub.add_parser("run", help="run the arm's sealed iteration-2 implementation")
    r.add_argument("--arm", required=True, choices=ARMS)
    r.add_argument("--evidence", type=Path, nargs="*", default=[])
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print(json.dumps(state(), indent=1, default=str))
        return 0
    if a.cmd == "digest":
        print(draft_digest())
        return 0
    if a.cmd == "seal":
        print(json.dumps(seal(G.Registry(), _spec(), a.arm, a.sha256), indent=1))
        return 0
    if a.cmd == "implement":
        print(json.dumps(implement(G.Registry(), arm=a.arm, runner=a.runner, files=a.files, reason=a.reason,
                                   modifies=a.modifies), indent=1))
        return 0
    print(json.dumps(run(G.Registry(), _spec(a.evidence), a.arm), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
