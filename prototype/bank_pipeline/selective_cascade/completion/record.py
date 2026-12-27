"""The Commit 6 records: one run folder ``research_logs/pr48/c6_<time>/`` with three records, each written once.

* ``end_to_end_replay``: ``replay.run`` when every link held. A failed replay writes no record; its result file names what
  differed.
* ``final_validation``: eligibility, the completed metrics, both selection tables, the registered comparison amendment, the
  disclosures and the handoff. It binds the Commit 5 record and the replay by content digest and copies neither.
* ``exit_matrix``: written last, after the final audit and the backup, from what the run itself found, and only when every
  requirement holds.

A record that exists is computed again and compared, never rewritten; the replay is not repeated for that (it is bound by its
digest). The records hold no array and bind no file. Wall-clock times stay in the run's evidence folder."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from .. import contract as K
from ..model_evidence import dependencies as D
from . import require

REPLAY, FINAL, EXIT = "end_to_end_replay", "final_validation", "exit_matrix"
COMMIT5 = ("operating_policies", "33679be1f0d480da98f491b5a7d1c48ad8818964576222739bad74769899f701")
CODE = tuple(f"selective_cascade/completion/{n}.py" for n in (
    "__init__", "__main__", "comparison", "eligibility", "exits", "handoff", "notebook", "panel", "reconcile", "record",
    "regression", "replay", "reuse")) + (
    "selective_cascade/closeout/record.py", "selective_cascade/closeout/measures.py", "selective_cascade/a0.py",
    "selective_cascade/opaque_run.py", "selective_cascade/corrections/glass_g1.py",
    "selective_cascade/corrections/glass_g2.py", "selective_cascade/corrections/glass_r1.py",
    "selective_cascade/corrections/opaque_a0l.py", "selective_cascade/corrections/runs.py",
    "selective_cascade/model_evidence/replay.py", "corrected_stage4/inference.py", "corrected_stage4/step4b.py",
    "research_logs/pr48/comparison_amendment_v1_2.json", "research_logs/pr48/decision_contract_v1.json",
    "research_logs/pr48/decision_contract_amendment_v1_1.json", "research_logs/pr48/decision_contract_amendment_v1_2.json")
FAMILY = {"GLASS-A0": "symbolic arbiter: score filter, then two ILP rule passes", "G-1": "GLASS-A0 with a finer positive filter grid",
          "G-2": "GLASS-A0 with calibrated Pass 2 candidate gates", "R-1": "GLASS-A0 with a wider, looser Pass 2 search",
          "OPAQUE-B0": "two one-sided Meta-XGBoost heads", "OPAQUE-A0": "two-pass random forest over scores and router bins",
          "A0-L": "OPAQUE-A0 without the subscriber-leakage cap"}
ROLE = {"GLASS-A0": "initial prototype (Commit 2)", "OPAQUE-B0": "initial prototype (Commit 3)",
        "OPAQUE-A0": "initial prototype (Commit 3)", "G-1": "correction iteration 1", "A0-L": "correction iteration 1",
        "G-2": "correction iteration 2", "R-1": "diagnostic refinement outside the cycle (amendment 1.2.0)"}
SKIPPED = {"glass": ("GLASS-B", "feature-conditioned abstention"), "opaque": ("OPAQUE-C", "feature-conditioned abstention")}
POINT = ("coverage", "precision", "npv", "effective_recall", "selective_risk")


# =========================================================================== reading
def existing(root: Optional[Path] = None) -> List[str]:
    return sorted(p.name for p in Path(root or K.ROOT).glob("c6_*") if p.is_dir())


def run_id(root: Optional[Path] = None) -> Optional[str]:
    prior = existing(root)
    require(len(prior) <= 1, f"more than one Commit 6 run exists: {prior}; move the extra folders out (keep them)")
    return prior[0] if prior else None


def read(name: str, root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """A Commit 6 record, authenticated by its sidecar and content digest; None when it was not written yet."""
    from feature_research import research_records as records
    root = Path(root or K.ROOT)
    run = run_id(root)
    if run is None or not (root / run / f"{name}.json").exists():
        return None
    try:
        return records.read_run_record(run, name, root=root)
    except (OSError, ValueError, records.RecordError) as exc:
        raise K.ContractError(f"completion: {run}/{name} is incomplete or altered ({exc}): move the folder {run} out of {root} "
                              "(keep it) and run again") from None


def commit5(root: Optional[Path] = None) -> Dict[str, Any]:
    """The accepted Commit 5 record, at the content digest the owner's review accepted."""
    from feature_research import research_records as records
    from ..closeout.record import existing as closed
    prior = closed(root)
    require(len(prior) == 1, f"expected one Commit 5 record, found {prior}")
    rec = records.read_run_record(prior[0], COMMIT5[0], root=Path(root or K.ROOT))
    require(rec["content_sha256"] == COMMIT5[1], f"{prior[0]} is not the accepted Commit 5 record")
    return rec


def write(name: str, body: Mapping[str, Any], root: Optional[Path] = None, *, measured: bool = False) -> Dict[str, Any]:
    """Write one record of the run, or compare with the one that is there: by content digest, and for ``measured`` numbers by
    value (counts, text and structure exactly, floats within 1e-12). Only the replay is measured. It states the largest score
    differences it saw, and the last digit of a random forest's score is not the same in two runs: scikit-learn adds the trees
    of a parallel forest in the order they finish (PR 47 Step 4B's recovery found the same). Every score itself is still
    compared with PR 47's registered tolerance."""
    from corrected_cascade.execution import jsonable
    from feature_research import research_records as records
    root, body = Path(root or K.ROOT), jsonable(dict(body))
    saved = read(name, root)
    if saved is not None:
        same = records.content_digest(body) == saved["content_sha256"]
        if not same and measured:
            from ..model_evidence.__main__ import differences
            same = not differences({k: v for k, v in saved.items() if k not in records.VOLATILE_KEYS}, json.loads(json.dumps(body)))
        require(same,
                f"{saved['run']['run_id']}/{name} is not reproduced. If an earlier package or a changed input wrote it, move the "
                f"folder out of {root} (keep it) and run again")
        return dict(run_id=saved["run"]["run_id"], record=name, status="reproduced", content_sha256=saved["content_sha256"])
    prior = run_id(root)
    if prior is None:
        run = records.start_run(commit=6, seeds=dict(bootstrap=4506), root=root, code_files=CODE,
                                notebook="selective_cascade.completion (PR 48 Commit 6)")
    else:                                                    # the run's later records go beside its first one
        from upstream_regeneration.records import environment
        held = sorted(p.stem for p in (root / prior).glob("*.json"))
        run = records.Run(run_id=prior, commit=6, notebook="selective_cascade.completion (PR 48 Commit 6)",
                          seeds=dict(bootstrap=4506), started_utc=records._now(), code=records.code_identity(code_files=CODE),
                          environment=environment(), root=root, written=held)
    records.write_run_record(run, name, body)
    return dict(run_id=run.run_id, record=name, status="written",
                content_sha256=records.read_run_record(run.run_id, name, root=root)["content_sha256"])


# =========================================================================== the selection tables
def _lower_bounds(v: Mapping[str, Any]) -> Dict[str, Any]:
    return {c: None if x["axes"] is None else {a: dict(benefit=y["benefit"], interval=y["interval"], demonstrated=y["demonstrated"])
                                               for a, y in x["axes"].items()} for c, x in v["contrasts"]["comparators"].items()}


def _range(v: Mapping[str, Any]) -> Dict[str, Any]:
    """Coverage of the policy's own nested candidates at their locked cuts, and over its folds. No cut was moved."""
    nested = [x["coverage"] for x in v["frontier"].values()]
    folds = [x["coverage"] for x in v["folds"].values()]
    return dict(nested_candidates=[min(nested), max(nested)], folds=[min(folds), max(folds)])


def _limits(p: str, v: Mapping[str, Any], c5: Mapping[str, Any]) -> List[str]:
    from ..closeout.record import INHERITED
    out = [f"not qualified: {v['qualification']['statement']}"]
    infeasible = [k for k, f in v["fold_choices"].items() if f["status"] == "infeasible"]
    if infeasible:
        out.append(f"no feasible lock in fold {', '.join(infeasible)}" + (": outer values are descriptive" if v["scored"] else ""))
    if v["scored"]:
        out += [f"{'NPV' if n == 'npv' else n.replace('_', ' ')} floor {level}" for n, level in v["floors"].items() if level != "met"]
    if INHERITED.get(p):
        out.append(INHERITED[p])
    return out


def policy_row(p: str, c5: Mapping[str, Any], panel: Mapping[str, Any]) -> Dict[str, Any]:
    from ..closeout.measures import advantages
    v, spent = c5["policies"][p], c5["ledger"]["policies"][p]
    arm, scored = v["arm"], v["scored"]
    x = panel["policies"].get(p)
    row = dict(
        family=FAMILY[p], role=ROLE[p], status=dict(attempted=True, executed=True, scored=scored, locked_in_every_fold=v["locked"]),
        comparators={c: c5["comparators"][arm][c]["status"] for c in ("C_ref", "C_std")},
        compute=dict(fits=spent["fits"], estimators=spent.get("estimators"), seconds=spent["seconds"],
                     seconds_ceiling=spent["seconds_ceiling"], allocation=spent["allocation"]),
        verdict=v["qualification"]["statement"], dispositions=v["dispositions"], limitations=_limits(p, v, c5),
        operating_range=None, metrics=None, stability=None, complementary=None, uncertainty=None, strengths=[],
        decision=dict(fallback=c5["selection"][arm]["kept"], rationale=(
            "the contract keeps the corrected reference unless a policy qualifies; "
            + (c5["designation"]["arms"][arm]["designated"][p]["rationale"] if p in c5["designation"]["arms"][arm]["designated"]
               else c5["designation"]["arms"][arm]["not_designated"][p]))))
    if not scored:
        return row
    changed = x["changed_vs_C_ref"]
    row.update(
        operating_range=_range(v), metrics=dict({k: v["pooled"][k] for k in POINT}, effective_f2=x["of_all_rows"]["effective_f2"],
                                                abstention_rate=x["of_all_rows"]["abstention_rate"]),
        stability=dict(fold_coverage_sd=v["stability"]["fold_coverage_sd"], within_0_05=v["stability"]["met"],
                       folds_locked=sum(f["status"] == "locked" for f in v["fold_choices"].values()), support=v["support"]["supported"]),
        complementary=dict(mantel_haenszel_enrichment=v["enrichment"]["mantel_haenszel"], changed_rows=changed["rows"],
                           on_changed_rows=dict(policy=changed["candidate"], C_ref=changed["comparator"])),
        uncertainty=dict(exact_95=v["intervals"], axis_contrasts=None if v["contrasts"] is None else dict(
            level=v["contrasts"]["level"], comparators=_lower_bounds(v))),
        strengths=advantages(v["contrasts"], demonstrated=True) if v["contrasts"] else [])
    return row


def selection(c5: Mapping[str, Any], panel: Mapping[str, Any]) -> Dict[str, Any]:
    """Per arm: the kept reference and why, the full-coverage and standalone systems, the comparators, every executed policy and
    the architectures that were skipped."""
    from ..closeout.measures import fold_sd
    out = {}
    for arm in ("glass", "opaque"):
        refs, kept = c5["references"][arm], c5["selection"][arm]["kept"]
        own = panel["references"][arm]["kept selective reference"]
        require(all(abs({**own["of_all_rows"], **own["of_issued_rows"]}[k] - refs["kept"][k]) <= 1e-12 for k in POINT),
                f"{arm}: the replayed reference is not the one Commit 5 kept")
        spread = [x["coverage"] for x in own["folds"].values()]
        rows: Dict[str, Any] = {
            kept: dict(family="PR 47 corrected four-stage cascade, class-specific margin cuts", role="corrected reference (kept)",
                       status=dict(attempted=True, executed=True, scored=True, locked_in_every_fold=True),
                       metrics=dict({k: refs["kept"][k] for k in POINT}, effective_f2=own["of_all_rows"]["effective_f2"]),
                       operating_range=dict(folds=[min(spread), max(spread)]), stability=dict(
                           fold_coverage_sd=fold_sd(spread), folds_locked=5), dispositions="always designated; nothing replaced it",
                       limitations=["PR 47 chose it on these outer rows", "no full-population lock of it exists"]),
            "corrected cascade": dict(family="PR 47 corrected four-stage cascade", role="full-coverage reference",
                                      metrics={k: refs["native"]["pooled"][k] for k in POINT}),
            refs["standalone"]["cell"]: dict(family="PR 47 standalone model", role="full-coverage standalone comparator",
                                             metrics={k: refs["standalone"]["pooled"][k] for k in POINT})}
        for c, x in c5["comparators"][arm].items():
            rows[c] = dict(family="fitting-locked comparator", role="comparator", status=x["status"],
                           metrics=None if x["pooled"] is None else {k: x["pooled"][k] for k in POINT})
        rows.update({p: policy_row(p, c5, panel) for p in D.POLICIES if D.POLICIES[p].arm == arm})
        for b in SKIPPED[arm]:
            mine = {p: s for p, s in c5["unopened"][b]["screens"].items() if D.POLICIES[p].arm == arm}
            rows[b] = dict(family="conditional branch", role="skipped", status=dict(attempted=False, executed=False, scored=False),
                           metrics=None, reason="its registered screen was negative, so it never opened",
                           screens=mine, not_assessable=c5["unopened"][b].get("not_assessable", {}) if arm == "glass" else {})
        out[arm] = dict(kept=kept, qualified=c5["selection"][arm]["qualified"], reason=c5["selection"][arm]["reason"],
                        candidates_scored=c5["candidates_scored"][arm], rows=rows, compute={
                            k: c5["ledger"]["arms"][arm][k] for k in ("configurations", "fold_fits", "seconds")})
    return out


# =========================================================================== the final record
def disclosed(spec: Mapping[str, Any]) -> Dict[str, Any]:
    from feature_research import review_reliability as RR
    scenarios = [f"c{cost:g}.{name}" for cost in K.COSTS for name in RR.REVIEWERS]
    return dict(loss=dict(false_positive=1, false_negative=2), floors=spec["constraints"]["floors"],
                tolerance=spec["constraints"]["outer_achievement"]["tolerance"], reviewer_scenarios=scenarios,
                glass_configuration=spec["scope"]["verdict_scope"]["glass_configuration"],
                economic="none: failing a criterion shows neither economic inferiority nor grounds for removal")


def final_body(c5: Mapping[str, Any], replayed: Mapping[str, Any], panel: Mapping[str, Any], spec: Mapping[str, Any]
               ) -> Dict[str, Any]:
    from . import comparison, eligibility, handoff
    from . import panel as P
    require(replayed["passed"] is True, "the end-to-end replay did not pass")
    panel = P.with_kept(panel, replayed["references"], c5["population"])
    return dict(
        kind="pr48.commit6_final_validation/1", contract=dict(id=spec["id"], version=spec["version"]),
        scope="zero estimator fits; no new cut, rule or policy; no label released; development evidence on exposed rows",
        sources=dict(commit5=c5["content_sha256"], replay=replayed["content_sha256"], comparison_amendment=comparison.SHA256),
        population=c5["population"], eligibility=dict(eligibility.dispose(c5, spec), artifacts=eligibility.artifacts()),
        panel=panel, selection=selection(c5, panel), comparison_amendment=comparison.registration(c5), disclosed=disclosed(spec),
        handoff=handoff.body())


def _panel() -> Dict[str, Any]:
    from .. import registry as R
    from ..closeout import record as C
    from . import panel as P
    inp, tr, chain = C.collect(), C.tracked(), R.Registry().verify(inputs=False)
    fitting = {a: chain.find("comparator_locks", a)["body"]["fitting_rows"] for a in ("glass", "opaque")}
    return P.build(inp, tr, P.ratios(fitting, inp["fold"]))


def execute_replay(fitting: Path, out: Path, progress: Optional[Path] = None) -> Dict[str, Any]:
    """Run the replay, write its full result to ``out`` (a new file), and record it when it passed. With a record present the
    replay runs again and must reproduce it. ``progress``: the diagnostics file (``replay.Progress``), by default
    ``replay_progress.jsonl`` beside ``out``. It is on the disk before the next unit starts, so it survives any stop."""
    from corrected_cascade.execution import jsonable
    from ..closeout.backup import write_new
    from . import replay
    progress = Path(progress or Path(out).with_name("replay_progress.jsonl"))
    body = jsonable(replay.run(fitting, progress=progress))
    write_new(Path(out), (json.dumps(body, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    if not body["passed"]:
        found = replay.failed(body)
        raise K.ContractError(f"completion: the replay found {len(found)} differences: "
                              + "; ".join(replay.describe(d) for d in found[:5]) + f"; all of them are in {out}")
    done = write(REPLAY, _recorded(body), measured=True)
    return dict(done, seconds=sum(body["seconds"].values()), fits=body["fits"], progress=str(progress))


def _recorded(body: Any) -> Any:
    """The replay without what belongs to one execution of it: its times, and which scores differed below the tolerance."""
    if isinstance(body, Mapping):
        return {k: _recorded(v) for k, v in body.items() if k not in ("seconds", "within_tolerance")}
    return body


def execute() -> Dict[str, Any]:
    from ..closeout.record import specification
    from . import comparison
    replayed = read(REPLAY)
    require(replayed is not None, "the end-to-end replay is not recorded yet: run the replay first")
    if read(FINAL) is None:
        later = comparison.executed()
        require(not later, f"a later pull request already holds records: {later}")
    return write(FINAL, final_body(commit5(), replayed, _panel(), specification()))


# =========================================================================== the exit matrix
def exit_evidence(run: Mapping[str, Any]) -> Dict[str, Any]:
    """The records and registries, authenticated here, beside what this run found (``run``: audit, backup, dependencies,
    node_store, regression, notebook)."""
    from .. import registry as R
    from ..closeout.record import authority
    from ..corrections import refinement as F
    auth = authority()
    chain, reg = auth["chain"], R.Registry()
    final, replayed = read(FINAL), read(REPLAY)
    require(final is not None and replayed is not None, "the replay and the final validation must be recorded first")
    require(final["sources"]["replay"] == replayed["content_sha256"], "the final validation binds another replay")
    ledger = F.Ledger(registry=reg).verify(inputs=True)
    scopes = {"G-1": "glass.iteration1", "G-2": "glass.iteration2", "A0-L": "opaque.iteration1"}
    return dict(spec=auth["spec"], commit5=commit5(), final=final, replay=replayed, run=run,
                registry=dict(comparators_sealed=all(chain.find("comparator_locks", a) for a in ("glass", "opaque"))
                              and chain.find("comparator_release") is not None),
                hypotheses={p: chain.find("hypothesis", s)["body"] for p, s in scopes.items()},
                refinement=dict(authorized=auth["refinement"]["authorization"]["id"], records=[r["kind"] for r in ledger]),
                later_records=run["later_records"], records_expected=run["records_expected"])


def execute_exit(run: Mapping[str, Any]) -> Dict[str, Any]:
    """The exit matrix of this run. It is always returned in full, and recorded once every requirement holds: a write-once
    record of a run that stopped halfway would outlast the fix.

    With a matrix recorded, it must still follow from the evidence it holds and bind the present records, and this run may
    not find a requirement unmet that the record calls met."""
    from corrected_cascade.execution import jsonable
    from . import exits
    sources = dict(final_validation=read(FINAL)["content_sha256"], replay=read(REPLAY)["content_sha256"], commit5=COMMIT5[1])
    run = jsonable(dict(run))
    m, saved = exits.matrix(exit_evidence(run)), read(EXIT)
    if saved is not None:
        again = jsonable(exits.matrix(exit_evidence(saved["evidence_of_the_run"])))
        require(saved["sources"] == sources and all(saved[k] == v for k, v in again.items()),
                "the recorded exit matrix does not follow from its own evidence and the present records")
        worse = sorted(set(m["not_met"]) - set(saved["not_met"]))
        require(not worse, f"the recorded exit matrix calls {worse} met, but this run does not")
        done = dict(run_id=saved["run"]["run_id"], record=EXIT, status="confirmed", content_sha256=saved["content_sha256"])
    elif m["pr48_closes"]:
        done = write(EXIT, dict(kind="pr48.exit_matrix/1", sources=sources, evidence_of_the_run=run, **m))
    else:
        done = dict(run_id=run_id(), record=EXIT, status="not recorded: a requirement is not met", content_sha256=None)
    return dict(done, pr48_closes=m["pr48_closes"], not_met=m["not_met"], matrix=dict(jsonable(m), evidence_of_the_run=run))
