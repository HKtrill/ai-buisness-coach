"""What experiments did, and what came out of them: the views behind ``Experiments`` and ``Experiment``, each as text and as data.

Nothing here runs a step, writes a file or reads an outer label. The measures shown are those that ``evaluate`` stored, or those that PR 47 and
PR 48 recorded. Showing them again is not another evaluation, so it is not counted.

``standing`` says what a result is worth. It is a fixture result, a labelled diagnostic or accepted experimental evidence, and never more: a
configuration that does well here is neither the reference nor adopted, promoted or qualified for new customers."""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

from . import history as H
from . import manifest as M
from . import planning as PL
from . import procedures as P
from . import reference as R
from . import steps as T
from .experiments import MODES, NAMED, STEP_FITS, Experiment, Experiments, Work, fits, part
from .history import need
from .planning import KEEP
from .views import Report, bullets, counted, duration, listed, short, table

EVIDENCE, DIAGNOSTIC, SYNTHETIC, SEALED = "accepted experimental evidence", "labelled diagnostic", "fixture", "sealed result"
#: What is shown of PR 47 Step 5B's measures. The stored evaluation keeps them all.
MEASURES = dict(coverage="Rows with a call", precision="Positive calls that are right", npv="Negative calls that are right",
                effective_recall="Subscribers found, of all", selective_accuracy="Calls that are right", selective_risk="FP + 2 FN per call")
ACTIONS = {1: "positive", 0: "negative", -1: "abstain"}


def reused(found: Mapping[str, int]) -> str:
    return ", ".join(f"{n:,} {dict(sealed='sealed', experiments='from earlier attempts')[k]}" for k, n in found.items()) or "none"


# =========================================================================== all attempts of a folder
def attempts(lab: Experiments) -> Report:
    rows, data = [], []
    for a in lab.folder.attempts():
        s, end, tally = a.start, a.end, a.tally()
        c = s["configuration"]
        data.append(dict(attempt=a.id, state=a.state, arm=c["arm"], name=c["name"], changed=c["changed"], configuration=c["identity"],
                         experiment=s["specification"]["experiment"], specification=s["specification"]["sha256"], request=s["request"],
                         mode=s["mode"], execution=s["execution"], continues=s["continues"], front_end=s["front_end"], began=s["began"], **tally,
                         seconds=end["seconds"] if end else None, reason=end["reason"] if end else ""))
        rows.append((a.id, a.state, fits(tally["fits"]), duration(end["seconds"]) if end else "-",
                     f"{c['arm'].upper()} {c['name']}, {part(s['request'])}" + (f". Continues {s['continues'][-6:]}" if s["continues"] else "")))
    lost = lab.folder.unreadable()
    lines = [f"Attempts in {lab.folder.path}, oldest first", "", table(rows, ("Attempt", "State", "Fits", "Time", "Experiment"))] if rows else [
        f"No attempt in {lab.folder.path} yet"]
    lines += ["", *bullets([f"Without an authentic start record, so nothing of them is used: {listed(lost)}"])] * bool(lost)
    return Report("\n".join(lines), dict(folder=str(lab.folder.path), kind=lab.folder.kind, attempts=data, unreadable=lost))


def counts(lab: Experiments) -> Report:
    """Section 6 of the planning record, by arm, with what PR 47 and PR 48 had already used beside it."""
    from selective_cascade.model_evidence import dependencies as D
    c = lab.folder.counts()
    shown = (("Configurations", "configurations"), ("Executions", "executions"), ("  resumed", "resumed_executions"), ("Attempts", "attempts"),
             ("  completed", H.COMPLETED), ("  failed", H.FAILED), ("  interrupted", H.INTERRUPTED), ("  running", H.RUNNING),
             ("  repeated", "repeated"), ("Fits made", lambda x: fits(x["fits"])), ("  in steps without a result", lambda x: fits(
                 x["unfinished_fits"])), ("Results reused", lambda x: reused(x["reused_results"])),
             ("Outer scorings", "outer_scorings"), ("K, configurations scored on outer rows", "K"))
    rows = [(what, *((get(c[a]) if callable(get) else c[a][get]) or "none" for a in M.ARMS)) for what, get in shown]
    before = {a: dict(pr48_k=sum(p.outer is not None for p in D.POLICIES.values() if p.arm == a),
                      pr47_policies=len(P.pinned("step5b_evaluation")["arms"][a]["policies"])) for a in M.ARMS}
    glass, opaque = before["glass"], before["opaque"]
    notes = [f"PR 48's own K is closed at {glass['pr48_k']} candidates for GLASS and {opaque['pr48_k']} for OPAQUE. It is not part of these numbers.",
             f"The outer rows were used before. PR 47 scored {glass['pr47_policies']} policies of GLASS and {opaque['pr47_policies']} of OPAQUE on "
             "them, and PR 48 its candidates. So every number made with them is development evidence.",
             "The counts belong to this folder alone. Whoever uses several folders has to add them up."]
    if lab.synthetic:
        notes = ["This folder holds experiments on synthetic rows. Its counts say nothing about the cascades."]
    return Report("\n".join([f"Counts in {lab.folder.path}", "", table(rows, ("", "GLASS", "OPAQUE")), "", *bullets(notes)]),
                  dict(folder=str(lab.folder.path), kind=lab.folder.kind, counts=c, inherited=before))


# =========================================================================== one attempt, from its own records
def attempt(a: H.Attempt) -> Report:
    """What an attempt was asked for, what ran under which settings, what it reused, and how it ended. Its records are enough for this, also when
    the code has changed since."""
    s, end, done, failed, worker = a.start, a.end, {r["node"]: r for r in a.finished().values()}, a.failures(), a.record("worker")
    c, tally = s["configuration"], a.tally()
    changed = ", ".join(f"{k} = {short(v)}" for k, v in c["changed"].items()) or "nothing"
    accepts = PL.accepted_by(s["stage2_contract"]) if s["stage2_contract"]["effective"] else "none. Stage 2 is left out"
    said = s["confirmation"]
    rows = [("State", a.state + (f". {end['reason']}" if end and end["reason"] else "")), ("Changed", changed), ("Experiment", s["specification"][
        "experiment"] + ". Stage 3 choice: " + s["specification"]["stage3_choice"]), ("Part", part(s["request"])),
            ("Mode", f"{s['mode']}: {MODES[s['mode']]}"),
            ("Began", s["began"] + f", from {s['front_end']}" + (f", took {duration(end['seconds'])}" if end else "")),
            ("Fits", fits(tally["fits"]) + (f", of which {fits(tally['unfinished'])} led to no result, because the step did not finish" if tally[
                "unfinished"] else "") + (f". Confirmed with {said['code']}: {s['planned_fits']}" if said else "")),
            ("Reused", reused(tally["reused"])), ("Router contract", accepts),
            ("Continues", s["continues"] or "no earlier attempt"), ("Execution", s["execution"]), ("Configuration", c["identity"]),
            ("Specification", s["specification"]["sha256"]), ("Files", str(a.path))]
    if worker:
        gate, now = worker["gate"], worker["process"]
        rows += [("Worker", f"Python {now['python']}, {now['settings']['native_threads']} native thread, {now['settings']['parallel_jobs']} job, hash "
                            f"seed {'0' if now['settings']['hash_seed_zero'] else 'not 0'}"),
                 ("Gate", f"{gate['state']}" if gate else "not read: the rows are synthetic")]
    steps = [(n, "done" if n in done else "failed" if n in failed else "not reached" if end else "waiting or running",
              fits(done[n]["record"]["fits"]) if n in done else "-", duration(done[n]["record"]["seconds"]) if n in done else "-",
              words(done[n]) if n in done else failed[n]["why"] if n in failed else "") for n in s["todo"]]
    lines = [f"Attempt {a.id}: {c['arm'].upper()} {c['name']}", "", table(rows), "", table(steps, ("Step", "State", "Fits", "Time", "Result"))]
    odd = [f"NOT AS PLANNED: {n} made {made:,} {STEP_FITS[k]} fits, and its plan said {low:,} to {high:,}" for n, r in done.items()
           for k, (low, high, made) in r["record"]["fits_outside_the_plan"].items()]
    lines += ["", *bullets(odd)] * bool(odd)
    scored = next((r["record"] for n, r in done.items() if n == T.EVALUATION), None)
    if scored:
        lines += ["", *_measured(scored)]
    return Report("\n".join(lines), dict(
        attempt=a.id, state=a.state, start=s, end=end, worker=worker, tally=tally, failures={n: f["why"] for n, f in failed.items()},
        folder=str(a.path),
        steps={n: dict(receipt=r["content_sha256"], contract=r["contract_sha256"], outputs=r["outputs"], record={
            k: v for k, v in r["record"].items() if k not in ("evidence", "meter")}) for n, r in done.items()}))


# =========================================================================== what one step learned, in a few words
def facts(receipt: Mapping[str, Any]) -> Dict[str, Any]:
    """The main results of a step, from its receipt."""
    r, kind = receipt["record"], receipt["record"]["kind"]
    if kind == "pool":
        i = r["identity"]
        return dict(rows=i["fitting_rows"], subscribers=i["fitting_positives"], rows_without_history=i["history_only_rows"],
                    first_day=i["first_eligible_day"])
    if kind == "stage3_block":
        return dict(rows=r["rows"])
    if kind in ("lr", "mlp"):
        return dict(cut=r["threshold"], rows=r["rows"], subscribers=r["positives"])
    if r.get("left_out"):
        return dict(router="left out, every row uncertain")
    if "stage2_contract" in r:
        return dict(accepted_by=f"the {r['stage2_contract']['decides']} contract", **judged(r["stage2_contract"]))
    if kind in ("ebm_lock", "xgb_lock"):
        return dict(choice=r["lock"], because=r.get("reason") or r.get("status"))
    if kind in ("ebm_producer", "xgb_producer"):
        return dict(cut=r["identity"].get("cut"), calibration=r["identity"].get("calibration"))
    if kind == "request":
        return dict(rows=r["scored"], refused=r["refused"], stage1_cut=r["cuts"]["stage1"], stage3_cut=r["cuts"]["stage3"])
    if kind == "stage4":
        c = r["classifier"]
        won = dict(proposal=f"{c['winner']} of {len(c['objective']['f2_at_0_5'])}") if "winner" in c and "objective" in c else {}
        return dict(won, cut=r.get("cut"), rows=r["rows"], positive_calls=r.get("issued_positive"), subscribers_found=r.get("effective_recall"))
    if kind == "class_cut":
        return dict(cut=r["cut"], rows=r["rows"], positive_calls=r["issued_positive"], subscribers_found=r["effective_recall"])
    if kind == "reliability":
        return dict(estimate=r["estimate"], rows=r["rows"])
    if kind == "policy":
        return dict(status=r["status"], **(dict(cuts=r["cuts"], **r["actions"]) if r["status"] == "locked" else dict(reason=r["reason"])))
    return dict(scored=r.get("what"))


def judged(verdicts: Mapping[str, Any]) -> Dict[str, Any]:
    """What both Stage 2 contracts say about router fits (``steps.verdicts``), in a few words."""
    registered, missed = verdicts["registered"], [why for f in verdicts["registered"]["fits"] for why in f["reasons"]]
    return dict(status=listed(sorted({f["status"] for f in verdicts["effective"]["fits"]})), meets_registered="not assessed" if registered[
        "accepted"] is None else registered["accepted"], misses=missed[0] if missed else None)


def _words(found: Mapping[str, Any]) -> str:
    return ", ".join(f"{k.replace('_', ' ')} {short(v)}" for k, v in found.items() if v not in (None, {}, ""))


def words(receipt: Mapping[str, Any]) -> str:
    return _words(facts(receipt))


# =========================================================================== the sealed steps an experiment stands on
def stands_on(x: Experiment) -> Set[str]:
    """PR 47's nodes and requests this experiment uses: those its own steps read, those under a sealed Stage 4, and all they were made from. With a
    fixed Stage 3 choice, what only served that choice is not among them."""
    b, p, arm, out = x.blueprint, x.plan, x.config.arm, set()
    if not x.lab.basis.sealed:
        return out
    reads = PL._reads(x.config, b.graph)
    todo = [*p.parents, *p.requests, *(r for k, a in p.folds.items() if a != T.FIT for r in (*b.graph.stage4["folds"][k]["fit"][arm], b.outer(k)))]
    while todo:
        n = todo.pop()
        if n not in out and n not in b.actions:
            out.add(n)
            todo += reads[n]
    return out


def _solver(name: str, record: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The searches behind a router fit or a cross-fit: from its receipt, or for a sealed step from PR 47's seal, which has one largest gap for both phases."""
    from . import rulebook as B
    p = B.sealed_proof(*name.split(".")) if record is None else B.recorded(record["evidence"], record.get("status") or record.get("statuses"))
    return dict(phases=p.phases, proven=p.proven, impossible=p.impossible, optimal=p.optimal, unproved=B.unproved(p), sealed=record is None)


def sealed(x: Experiment, name: str) -> Dict[str, Any]:
    """What PR 47 keeps of a step: its parents and main results from the records in the repository, and what it holds if the store is here.
    ``load`` hashes a result before it hands it out."""
    seal, b, arm = PL.seal(), x.blueprint, x.config.arm
    if name in seal["nodes"]:
        node, stream = seal["nodes"][name], seal["streams"].get(name) or dict(cuts={})
        lock, model, solver = (node.get(k) or {} for k in ("lock", "calibration", "solver"))
        out = dict(receipt=node["receipt_sha256"], holds=[], parents={
            q: seal["nodes"][q]["receipt_sha256"] for q in (b.graph.nodes.get(name) or b.graph.requests[name]).parents}, facts=dict(
            rows=stream.get("rows"), refused=stream.get("refused"), stage1_cut=stream["cuts"].get("stage1"), stage3_cut=stream["cuts"].get("stage3"),
            choice=lock.get("lock"), because=lock.get("reason") or lock.get("status"), cut=model.get("cut"), calibration=model.get("calibration"),
            status=node.get("statuses") or solver.get("statuses")))
        if name.partition(".")[2] in ("glass_router", "glass_crossfit"):
            out.update(solver=_solver(name))
        store = T.sealed_results([name], {name: node["receipt_sha256"]}, x.lab.stores)[name].store
        if store.receipt_path(name).is_file():
            from feature_research import research_records as records
            r = records.read_run_record(store.run_id, store.receipt_path(name).stem, root=store.root)
            out.update(holds=[*(k for k in r["outputs"] if k != "streams"), *r["streams"]], folder=str(store.node_dir(name) / "outputs"))
            if name in b.graph.nodes and b.graph.nodes[name].kind in ("lr", "mlp"):
                out["facts"].update(cut=r["record"]["threshold"], subscribers=r["record"]["positives"])
        return out
    k = int(name[-1])
    if name.startswith("stage4."):
        lock = P.pinned("step4a_locks")["sites"][arm][str(k)]
        made = lock["reference"]
        return dict(parents={r: seal["nodes"][r]["receipt_sha256"] for r in b.graph.stage4["folds"][k]["fit"][arm]}, facts=dict(
            proposal=f"{made['winner']} of {len(made['objective']['f2_at_0_5'])}" if "winner" in made else None, cut=lock["native"]["cut"],
            rows=lock["rows"]["fitting"], positive_calls=made["fitting_local"]["issued_positive"], subscribers_found=made["fitting_local"][
                "effective_recall"]), holds=["classifier", "reliability"], folder=str(x.lab.stores.path(PL.stage4_models()["path"])))
    return dict(parents={f"stage4.fold{k}": PL.stage4_models()["sha256"]}, facts=dict(cuts="none: every row gets its native call"), holds=["actions"])


# =========================================================================== one stage as it stands
def _steps_of(x: Experiment, stage: str) -> List[str]:
    """Every step of a stage in the contexts and folds of this experiment, parents first."""
    b, p, arm = x.blueprint, x.plan, x.config.arm
    scored = {r for k in p.folds for r in (*b.graph.stage4["folds"][k]["fit"][arm], b.outer(k))} if p.folds else set(b.graph.requests)
    every = [n for n in b.graph.order() if n.split(".")[0] in p.contexts and (n in scored and b.graph.requests[n].arm == arm if n in b.graph.requests
                                                                              else b.graph.nodes[n].arm in (None, arm))]
    every += [n for g in ("stage4", "class_cut", "reliability", "policy") for n in (f"{g}.fold{k}" for k in p.folds) if g in ("stage4", "policy") or
              n in b.actions]
    every += [T.EVALUATION]
    return [n for n in every if T.group(n) == stage]


def stage(x: Experiment, stage: Optional[str], context: Optional[str] = None) -> Report:
    """One stage: its settings, its steps with their state, what each read and learned, and where its results are."""
    need(stage and x.plan, "name a stage: 1 to 4, \"features\", \"scores\" or \"policy\"" if x.plan else
         f"{x.config.title}: its stages belong to its own registration. result() shows what is stored")
    b, p, work, used = x.blueprint, x.plan, x.work(), stands_on(x)
    rows, data = [], []
    for name in _steps_of(x, stage):
        if context and not name.startswith(context + "."):
            continue
        entry = dict(step=name, state="to do", parents={}, facts={}, holds=[])
        if name in work.found:
            r = work.found[name].verify(name)
            entry.update(state="done", attempt=work.found[name].source, action=b.actions[name], parents=r["record"]["parents"], facts=facts(r),
                         holds=[*(k for k in r["outputs"] if k != "streams"), *r["streams"]], fits=r["record"]["fits"], seconds=r["record"]["seconds"],
                         receipt=r["content_sha256"], stage2_contract=r["record"].get("stage2_contract"),
                         folder=str(work.found[name].store.node_dir(name) / "outputs"))
            if r["record"]["kind"] in ("glass_router", "glass_crossfit") and r["record"].get("evidence"):
                entry.update(solver=_solver(name, r["record"]))
        elif name in b.actions:
            entry.update(action=b.actions[name], parents={q: None if q in b.actions else b.digests[q] for q in b.reads[name]})
            if name in work.failed:
                verdict = work.failed[name]["record"].get("stage2_contract")
                entry.update(state="failed", facts=dict(reason=work.failed[name]["why"], **(judged(verdict) if verdict else {})), stage2_contract=verdict)
        elif name == T.EVALUATION:
            entry.update(state="recorded by PR 47" if x.lab.basis.sealed and p.folds else "not used")
        elif name in used or (x.lab.basis.sealed and "." in name and name.split(".")[1].startswith("fold")):
            entry.update(sealed(x, name), state="sealed")
        else:
            entry.update(state="not used", facts=dict(reason="nothing in this experiment reads it"))
        data.append(entry)
        rows.append((name, entry["state"], fits(entry.get("fits", {})) if name in work.found else "-", duration(entry["seconds"]) if "seconds" in entry
                     else "-", _words(entry["facts"])))
    need(rows, f"context = {context!r}: {NAMED[stage]} has no step there. This experiment has {listed(p.contexts)}")
    section = stage if stage in ("stage1", "stage2", "stage3", "stage4", "policy") else None
    mine = [v for v in p.changed if v.section == section]
    said = [("Settings", "the reference's" if not mine else "changed: " + ", ".join(f"{v.name} = {short(x.config.values(section)[v.name])}" for v in mine))
            ] if section and not (section == "stage2" and not x.config.values("stage2")) else []
    made = next((e for e in data if e["holds"]), None)
    notes = [f"Read a result with load(\"{made['step']}\"). It holds {listed(made['holds'])}."] if made else []
    if stage == "stage2" and x.config.values("stage2"):
        said.append(("Router fits", "accepted by " + PL.accepted_by(p.contract)))
        notes += ["\"meets registered\" says whether the same fits also meet the registered contract. It does not decide here."] * (
            p.contract["decides"] == "development")
        notes += _proved(data) if x.config.arm == "glass" else []
    chosen = [(e["step"], f"{s['proven']} of {s['phases']}" + f", {s['impossible']} proved impossible" * bool(s["impossible"]), s["unproved"]) for e, s in (
        (e, e["solver"]) for e in data if e.get("solver"))]
    lines = [f"{NAMED[stage]} of {x.config.title}, {part(x.request)}", "", *([table(said), ""] if said else []),
             table(rows, ("Step", "State", "Fits", "Time", "Result")), "", *([table(chosen, ("Step", "Solver phases proved", "Without a proof")), ""] if
                                                                             chosen else []), *bullets(notes)]
    return Report("\n".join(lines).rstrip(), dict(stage=stage, settings=x.config.values(section) if section else {}, contract=p.contract if
                                                  stage == "stage2" else None, steps=data))


def _proved(steps: List[Dict[str, Any]]) -> List[str]:
    """What the statuses of the rule searches mean that stand in this table, and what the gaps of its solver are about. A cross-fit has one status for each of
    its folds."""
    from .rulebook import STATUSES
    met: Set[str] = set()
    for status in (e["facts"].get("status") for e in steps):
        met |= set(status.replace(",", " ").split() if isinstance(status, str) else status or ())
    open_ = [e["solver"] for e in steps if e.get("solver") and not e["solver"]["optimal"]]
    about = ["A search first takes the most rows, and then chooses among the sets that take as many. The solver states a gap to its bound for each of the "
             "two. Without a proof a better set may exist."] * bool(open_)
    about += ["PR 47's seal has one largest gap for each step and does not say which of the two it belongs to."] * any(e["sealed"] for e in open_)
    return about + [f"{s}: {meaning}." for s, meaning in STATUSES.items() if s in met]


# =========================================================================== stored rows and objects
def reader(x: Experiment, work: Optional[Work] = None) -> T.Steps:
    """Reads this experiment's results and the sealed ones it reuses, through the functions its steps read them with."""
    b, places = x.blueprint, dict((work or x.work()).found)
    kept = [n for n in b.plan.parents if b.plan.nodes.get(n) == KEEP]
    places.update(T.sealed_results(kept, b.plan.parents, x.lab.stores) if kept else {})
    return T.Steps(b, x.lab.rows(), T.Results(places), x.lab.stores)


def load(x: Experiment, step: str, key: Optional[str] = None) -> Any:
    """A step's own result, or the sealed one this experiment stands on. Never the reference's result of a step that nothing here uses."""
    b, s = x.blueprint, reader(x)
    every = [n for g in T.GROUPS for n in _steps_of(x, g)]
    need(step in every, f"{step!r}: no step of this experiment. stage(...) lists them, for example {every[0]!r}")
    if step in b.actions:
        need(step in s.results.places, f"{step} did not run yet")
    elif step in stands_on(x):
        s.results.places.update(T.sealed_results([step], {step: PL.seal()["nodes"][step]["receipt_sha256"]}, x.lab.stores))
    else:
        need(x.lab.basis.sealed and ".fold" in step, f"nothing in this experiment reads {step}, so it has none")
        return _sealed_fold(x, s, step, key)
    if ".score_b" in step and key is None:
        return s._table(step)
    held = s.results.places[step].verify(step)
    objects = [k for k in held["outputs"] if k != "streams"]
    if key is None and objects:
        key = objects[0]
    need(key is None or key in objects or key in held["streams"], f"{step} holds {listed([*objects, *held['streams']])}, and no {key!r}")
    if key in objects:
        return s.results.load_object(step, key)
    arrays = s.results.load_arrays(step) if held["streams"] else {}
    return arrays[key] if key is not None else _by_row(arrays) if "rows" in arrays else arrays or held["record"]


def _by_row(arrays: Mapping[str, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame({k: v for k, v in arrays.items() if k != "rows" and len(v) == len(arrays["rows"])}, index=pd.Index(arrays["rows"], name="row"))


def _sealed_fold(x: Experiment, s: T.Steps, step: str, key: Optional[str]) -> Any:
    """The sealed Stage 4 of a fold in the form of an own one, or its native calls."""
    k = int(step[-1])
    if step.startswith("policy."):
        a = s._called(k)
        return _by_row(dict(a, action=a["native"]))
    lock, made = P.pinned("step4a_locks")["sites"][x.config.arm][str(k)], s.sealed_stage4(k)
    held = dict(reliability=made["reliability"], classifier=dict(model=made["reference"]["model"], cut=lock["native"]["cut"], params=lock["reference"].get(
        "params")))
    need(key in (None, *held), f"{step} holds {listed(held)}, and no {key!r}")
    return held[key or "classifier"]


def _design(x: Experiment, fold: int) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """The rows a fold kept out, decided once more by the lock of a PR 48 design, and that lock."""
    held = R.load(x.config.base, "development", fold=fold, stores=x.lab.stores).value
    need(held["outer"], f"{x.config.title} was never scored on outer rows, so there are no actions")
    action = P.decided_again(x.config.base.split(".", 1)[1], held["lock"], held["outer"])
    return pd.DataFrame(dict(action=action), index=pd.Index(held["outer"]["rows"], name="row")), held["lock"]


def table_of(x: Experiment, fold: int, work: Optional[Work] = None) -> pd.DataFrame:
    if x.plan is None:
        return _design(x, fold)[0]
    b, name = x.blueprint, f"policy.fold{fold}"
    need(fold in x.plan.folds, f"fold = {fold!r}: this experiment has {listed(x.plan.folds) or 'no complete fold'}. "
         "load() reads the scores of one context")
    s = reader(x, work)
    need(name not in b.actions or name in s.results.places, f"the policy of fold {fold} did not run yet")
    a = s.results.load_arrays(name) if name in b.actions else s._called(fold)
    a = a if "action" in a or name in b.actions else dict(a, action=a["native"])
    frame, names = s._table(b.outer(fold)), dict(score="stage4_score", native="native_call", margin="margin", reliability="reliability", action="action")
    need(np.array_equal(frame.index.to_numpy(), a["rows"]), f"fold {fold}: the stored calls and scores are of other rows")
    return frame.assign(**{new: a[old] for old, new in names.items() if old in a})


# =========================================================================== the outcome
def standing(x: Experiment, work: Optional[Work] = None) -> Tuple[str, str]:
    """What the results of this experiment may be used for, and why. Being equal to the reference does not make a configuration the reference."""
    from . import gate
    if x.lab.synthetic:
        return SYNTHETIC, "the rows are synthetic, so nothing here says anything about the cascades"
    if x.plan is None:
        return SEALED, "a record of PR 48. It qualified nothing"
    if x.plan.scope == "context":
        return DIAGNOSTIC, "one context supports diagnostics of Stages 1 to 3, and never a result of the system"
    if not x.blueprint.actions:
        return SEALED, "the sealed reference, as PR 47 recorded it" if x.config.sealed else (
            "this experiment computes nothing of its own. Every result it needs is one that PR 47 sealed for the reference")
    found = (work or x.work()).found
    left = [n for n in x.blueprint.actions if n != T.EVALUATION and n not in found]
    if left:
        return DIAGNOSTIC, f"it is not complete: {counted(len(left), 'step')} did not run yet"
    for source in sorted({r.source for r in found.values()}):
        a = x.lab.folder.attempt(source)
        kept, odd = a.record("worker"), sorted(r["node"] for r in a.finished().values() if r["record"]["fits_outside_the_plan"])
        ok, why = (False, f"{listed(odd[:4])} did not make the fits that were planned") if odd else gate.accepted(kept["gate"]) if (
            kept and kept["gate"]) else (False, "it kept no state of the reproduction gate")
        if not ok:
            return DIAGNOSTIC, f"attempt {source}: {why}"
    return EVIDENCE, "every attempt behind it ran under a passed reproduction gate. It is development evidence and qualifies nothing"


def _outcome(x: Experiment, work: Optional[Work] = None) -> Dict[str, Any]:
    """Calls, actions, cuts and measures by fold, as far as they exist."""
    if x.plan is None:
        out = {}
        for k in range(5) if x.request["fold"] is None else (x.request["fold"],):
            table_, lock = _design(x, k)
            out[str(k)] = dict(rows=len(table_), actions={ACTIONS[v]: int((table_.action == v).sum()) for v in ACTIONS}, lock=lock["status"])
        return dict(folds=out, evaluation=None)
    b, work, p, out = x.blueprint, work or x.work(), x.plan, {}
    get = lambda n: work.found[n].verify(n)["record"] if n in work.found else None
    for k in p.folds:
        r = get(f"policy.fold{k}")
        out[str(k)] = dict(state="done", **{n: r.get(n) for n in ("status", "rows", "cuts", "actions", "native", "coverage", "uncertain_at_stage2",
                                                                   "reason", "locked_on")}) if r else dict(
            state="to do" if f"policy.fold{k}" in b.actions else "sealed")
    blocks = {}
    for n in _steps_of(x, "scores") if p.scope == "context" else ():
        r = facts(work.found[n].verify(n)) if n in work.found else sealed(x, n)["facts"] if n not in b.actions else None
        if r:
            blocks[n] = dict({q: r[q] for q in ("rows", "refused", "stage1_cut", "stage3_cut")}, state="done" if n in work.found else "sealed")
    return dict(folds=out, blocks=blocks, evaluation=get(T.EVALUATION), sealed=_recorded(x) if x.lab.basis.sealed and p.folds and not b.actions else None)


def _recorded(x: Experiment, policy: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """What PR 47 Step 5B recorded for the reference of this arm under a policy: pooled, and by fold where it kept that."""
    name = P.policy_name(policy or x.config.values("policy"))
    found = P.pinned("step5b_evaluation")["arms"][x.config.arm]["policies"].get("native" if name == "native full coverage" else name)
    return dict(name=name, pooled=found["pooled"], folds=found.get("folds")) if found and found["status"] in ("native", "locked") else None


def result(x: Experiment) -> Report:
    """The outcome of an experiment, with what it is worth. Measures are there after ``evaluate``."""
    work = x.work() if x.plan else None
    out, (worth, why) = _outcome(x, work), standing(x, work)
    lines, notes = [f"Result of {x.config.title}, {part(x.request)}", "", table([("Standing", f"{worth}. {why[0].upper()}{why[1:]}")]), ""], []
    if x.plan is None:
        lines.append(table([(f"fold {k}", f"{r['rows']:,}", *(f"{r['actions'][a]:,}" for a in ACTIONS.values()), r["lock"]) for k, r in out[
            "folds"].items()], ("", "Rows", *(a.capitalize() for a in ACTIONS.values()), "Its lock")))
        notes.append("Replayed: the lock of each fold decided the stored scores again, and gave the actions that PR 48 stored.")
        if any(r["lock"] != "locked" for r in out["folds"].values()):
            notes.append("An infeasible lock missed PR 48's requirements on the fitting rows. Such a design has no operating point, so PR 48 only "
                         "described it, as the complete system.")
    elif x.plan.scope == "context":
        shown = [(n, f"{r['rows']:,} rows scored{' by PR 47' * (r['state'] == 'sealed')}, {r['refused']:,} without history refused. Cuts: Stage 1 "
                     f"{short(r['stage1_cut'])}, Stage 3 {short(r['stage3_cut'])}") for n, r in out["blocks"].items()]
        lines.append(table(shown) if shown else "  No block has been scored yet.")
    elif out["sealed"]:
        lines += _side_by_side(["PR 47"], [out["sealed"]["pooled"]], "all folds")
        notes.append("PR 47 evaluated the reference, and showing its result again is not counted." + (
            "" if x.config.sealed else " This configuration leads to the same models and stays an experiment."))
    else:
        rows = []
        for k, r in out["folds"].items():
            if r["state"] != "done" or r["status"] != "locked":
                rows.append((f"fold {k}", "-", "-", "-", "-", "-", r.get("reason") or f"policy {r['state']}"))
                continue
            cuts = ", ".join(f"{n.replace('_', ' ')} {short(v)}" for n, v in (r["cuts"] or {}).items() if v is not None and v is not False)
            rows.append((f"fold {k}", f"{r['rows']:,}", *(f"{r['actions'][a]:,}" for a in ACTIONS.values()), f"{r['uncertain_at_stage2']:,}",
                         cuts or "none needed"))
        lines.append(table(rows, ("", "Rows", *(a.capitalize() for a in ACTIONS.values()), "Uncertain at Stage 2", "Cuts of the policy")))
        notes.append("Uncertain is a route of Stage 2, and abstain is a final action. One does not lead to the other.")
    if out["evaluation"]:
        lines += ["", *_measured(out["evaluation"])]
    elif x.plan is not None and T.EVALUATION in x.blueprint.actions and x.plan.folds and all(r["state"] == "done" for r in out["folds"].values()):
        notes.append("Not evaluated. evaluate() scores it with the outer labels, and that is counted.")
    return Report("\n".join([*lines, *([""] + bullets(notes) if notes else [])]), dict(
        configuration=x.config.identity, specification=x.specification if x.plan else None, request=x.request, standing=worth, because=why, **out))


def _side_by_side(names, sets, where: str) -> List[str]:
    rows = [(said, *(f"{m[k]:.4f}" if m and m.get(k) is not None else "-" for m in sets)) for k, said in MEASURES.items()]
    return [table(rows, (f"Outer rows, {where}", *names))]


def _measured(e: Mapping[str, Any]) -> List[str]:
    """A stored evaluation."""
    if "stages" in e:
        s = e["stages"]
        rows = [(f"Stage {n}", f"average precision {s[k]['average_precision']:.4f}, ROC AUC {s[k]['roc_auc']:.4f}, precision {short(s[k]['precision_at_cut'])}"
                               f" and recall {short(s[k]['recall_at_cut'])} at its cut") for n, k in ((1, "stage1"), (3, "stage3"))]
        routes = ", ".join(f"{n} {r['rows']:,} rows with {r['subscribers']:,} subscribers" for n, r in s["stage2"].items())
        return [table([("Outer block", f"{s['rows']:,} rows, {s['subscribers']:,} subscribers"), rows[0], ("Stage 2", routes), rows[1]]),
                "", *bullets(["Diagnostics of single stages, not a result of the cascade."])]
    out = []
    for where, m in [*((f"fold {k}", v) for k, v in e["folds"].items()), *([("all folds", e["pooled"])] if e["pooled"] else [])]:
        out += [*_side_by_side(["Final actions", "Its native calls"], [m["policy"], m["native"]], where), ""]
    if e.get("infeasible"):
        out += [*bullets([f"No cut met the policy on the fitting rows of fold {listed(e['infeasible'])}. So there is no pooled result, and none is "
                          "made up."])]
    return out[:-1] if out and not out[-1] else out


# =========================================================================== two outcomes beside each other
def compare(x: Experiment, other: Union[Experiment, str] = "reference") -> Report:
    """Settings, final actions row by row, and measures if both were evaluated. It names no winner. Rows, labels and folds have to be the same, and
    every row has to stand once and at the same place in both. Otherwise nothing is compared."""
    from . import gate
    from .configuration import WorkbenchConfig
    need(x.plan, f"{x.config.title} has its own rows and rules. result() shows it")
    need(isinstance(other, Experiment) or other == "reference", "compare with another experiment, or with \"reference\"")
    if other == "reference":
        need(x.lab.basis.sealed, "synthetic rows have no sealed reference. Compare with an experiment that has the reference settings")
        other = Experiment(x.lab, WorkbenchConfig.reference(x.config.arm), x.request["scope"], x.request["fold"], x.request["context"], ())
    need(other.plan and other.config.arm == x.config.arm, "the two arms have different settings, and this view compares two experiments of one arm")
    need(other.lab.folder.kind == x.lab.folder.kind and dict(other.plan.folds).keys() == dict(x.plan.folds).keys() and
         other.plan.contexts == x.plan.contexts, "the two experiments cover different parts of the data")
    here, there = x.work(), other.work()
    settings, one, two = x.config.compare(other.config), _outcome(x, here), _outcome(other, there)
    _same_population(x, other)
    lines, notes = [settings.text, ""], []
    moved, ready = {}, [k for k in x.plan.folds if all(o["folds"][str(k)]["state"] != "to do" for o in (one, two))]
    rows, paired = [], []                                            # the folds whose rows were seen to be the same, one by one
    for k in ready:
        without = [e.config.title for e, o in ((x, one), (other, two)) if o["folds"][str(k)].get("status") == "infeasible"]
        if without:
            notes.append(f"Fold {k}: no cut met the policy of {listed(dict.fromkeys(without))}, so there is no action to compare.")
            continue
        try:
            a, b = table_of(x, k, here).action, table_of(other, k, there).action
        except R.MissingArtifact as exc:
            notes.append(f"Fold {k}: its rows cannot be read, so nothing of it is compared. {exc}")
            continue
        _same_rows(k, a.index, b.index)
        paired.append(k)
        changed = Counter(zip(b.to_numpy().tolist(), a.to_numpy().tolist()))
        moved[str(k)] = {f"{ACTIONS[p]} to {ACTIONS[q]}": n for (p, q), n in sorted(changed.items()) if p != q}
        rows.append((f"fold {k}", f"{len(a):,}", f"{sum(moved[str(k)].values()):,}", ", ".join(f"{n:,} {w}" for w, n in moved[str(k)].items()) or "-"))
    lines += [table(rows, ("", "Rows", "Other action", "From the earlier to this one")), ""] if rows else []
    measures = {}
    for k in paired + (["pooled"] if len(paired) == 5 else []):
        a, b = _point(x, one, k), _point(other, two, k)
        if a and b:
            measures[str(k)] = {m: dict(before=b[m], after=a[m], difference=None if None in (a[m], b[m]) else a[m] - b[m]) for m in MEASURES
                                if m in a and m in b}
            shown = [(MEASURES[m], *(f"{v[c]:.4f}" if v[c] is not None else "-" for c in ("before", "after")),
                      f"{v['difference']:+.4f}" if v["difference"] is not None else "-") for m, v in measures[str(k)].items()]
            lines += [table(shown, (f"Outer rows, {'all folds' if k == 'pooled' else f'fold {k}'}", other.config.name, x.config.name, "Difference")), ""]
    if not measures:
        notes.append("No measures: both experiments have to be evaluated on the same rows first." if x.plan.folds and len(paired) == len(ready) else
                     "No measures: they need the rows of both experiments." if x.plan.folds else
                     "One context gives stage diagnostics. stage(...) and result() show those of each experiment.")
    worth, why = standing(x, here)
    reference = other.config.sealed
    allowed = None
    if reference and not x.lab.synthetic:
        now, (beside, reason) = gate.state(x.config.arm, stores=x.lab.stores), standing(other, there)
        allowed = gate.CLAIM in now["permits"] and worth == EVIDENCE and beside in (EVIDENCE, SEALED)
        notes.append(f"The reproduction gate is {now['state']}. " + ("A comparison with the reference may be stated, as development evidence." if allowed
                     else f"So this is a labelled diagnostic and no statement about the reference. This result: {worth}, because {why}. The other one: "
                          f"{beside}, because {reason}."))
    notes += ["Differences are shown as they are, without an interval, so none of them is a finding. They describe a finished choice. Choosing a "
              "configuration by them would use the outer rows for selection."] * bool(measures)
    return Report("\n".join([*lines, *bullets(notes)]).rstrip(), dict(
        settings=settings.data, actions=moved, measures=measures, standing=worth, because=why, reference_claim_permitted=allowed, notes=notes))


def _same_population(x: Experiment, other: Experiment) -> None:
    """Both experiments stand on the same customers, with the same labels, and keep the same ones out in each fold."""
    one, two = ({**e.blueprint.population, **{f"rows of fold {k}": e.blueprint.blocks[k] for k in e.plan.folds}} for e in (x, other))
    differ = [k for k in {**one, **two} if one.get(k) != two.get(k)]
    need(not differ, f"the two experiments cannot be compared: they stand on other rows or labels. Different: {listed(differ[:4])}")


def _same_rows(k: int, a: pd.Index, b: pd.Index) -> None:
    """Every row once in both, at the same place. Only then two actions or two measures are a pair."""
    said = f"Fold {k}: the two experiments cannot be compared. "
    for which, i in (("this", a), ("the other", b)):
        twice = int(i.duplicated().sum())
        need(not twice, f"{said}{which[0].upper()}{which[1:]} one has {counted(twice, 'row')} more than once")
    only = [len(p.difference(q)) for p, q in ((a, b), (b, a))]
    need(not any(only), f"{said}{counted(only[0], 'row')} {'is' if only[0] == 1 else 'are'} only in this one ({len(a):,} rows), and {only[1]:,} only in the "
         f"other one ({len(b):,} rows)")
    need(a.equals(b), f"{said}They hold the same rows in another order")


def _point(x: Experiment, out: Mapping[str, Any], k: Union[int, str]) -> Optional[Dict[str, Any]]:
    """The measures of an experiment on a fold, or pooled: those it stored, or PR 47's record for the reference itself."""
    if out["evaluation"]:
        found = out["evaluation"]["pooled"] if k == "pooled" else out["evaluation"]["folds"].get(str(k))
        return found and found["policy"]
    if out.get("sealed"):
        return out["sealed"]["pooled"] if k == "pooled" else {m: v[int(k)] for m, v in (out["sealed"]["folds"] or {}).items()} or None
    return None
