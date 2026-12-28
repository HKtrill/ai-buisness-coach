"""How close a refit with the reference settings came to PR 47's sealed models, step by step.

    trial = lab.experiment(WorkbenchConfig.reference("opaque"), context="outer_0", again="everything")
    trial.run(confirm="...")
    trial.agreement()

Three questions are kept apart.

* **Did it repeat the same computation?** Rows, labels, feature contracts, settings, packages and folds must be equal. If one differs, the rest of
  the report compares two different computations.
* **Did it learn the same values?** PR 47's procedures are seeded and run on one thread, so the same machine with the same packages is expected to
  repeat them bit by bit. Another processor or library can move the last digits, and a trained model can carry that further. Such differences
  are counted and measured here. No tolerance is registered for them, so none is applied.
* **Did a clock decide anything?** Two registered procedures read one: the Stage 3 weighting rule, where it prefers the faster option between two
  that are equally good, and the CBC solver of the GLASS router, which stops after 300 seconds with the best rules it has found by then. The
  report says what the rule chooses with PR 47's fitting times, and how many solves ended without a proof.

No outer label is read. This is not the reproduction gate, which replays the sealed models without a fit, and its state does not change. One
context says nothing about the cascade as a whole. Its scores are passed through the sealed Stage 4 only as a labelled diagnostic."""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np

from . import contracts as C
from . import manifest as M
from . import planning as PL
from . import procedures as P
from . import results
from . import steps as T
from .configuration import FOUR_STAGE
from .experiments import Experiment, fits, part
from .history import need
from .planning import DECIDE, FIT, SCORE
from .views import Report, bullets, counted, duration, listed, short, table

EXACT, DIFFERS = C.EXACT, "differs"
#: What a receipt says about the run and not about the result.
ABOUT_THE_RUN = frozenset(("seconds", "cpu_seconds", "peak_memory_bytes", "meter", "worker", "warnings", "matched_fit_seconds", "ledger", "kind"))
CLOCK = re.compile(r"(seconds|elapsed|_time|wall)$")
#: The parts of a contract that have to be equal before two fits can be the same computation.
INPUTS = (("rows, labels and history", "context"), ("rows to score", "target"), ("feature contracts", "features"), ("settings", "settings"),
          ("Python and packages", "environment"))
SHOWN = 12
#: The states of a solve that was stopped by its time limit, as PR 47's meter names them.
STOPPED = ("feasible_unproven", "no_solution")


def leaves(value: Any, at: str = "") -> Iterator[Tuple[str, Any]]:
    """Every single value in a record, with its path."""
    if isinstance(value, Mapping):
        for k, v in value.items():
            yield from leaves(v, f"{at}.{k}" if at else str(k))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from leaves(v, f"{at}[{i}]")
    else:
        yield at, value


def _stage(step: str, column: str = "") -> str:
    """The stage a value belongs to. A scored block holds the columns of three."""
    if ".score_b" in step:
        return "stage2" if column.startswith("router") else column[:6] if column.startswith("stage") else "rows"
    return dict(features="rows").get(T.group(step), T.group(step))


def field(step: str, name: str, sealed: Any, here: Any, rows=None) -> Dict[str, Any]:
    """One array or value, compared by ``contracts.field`` for equality. A refit has no registered tolerance, so it is equal or it differs."""
    f = C.field("identity", name, sealed, here, rows)
    return dict(f, step=step, stage=_stage(step, name), status=EXACT if f["status"] in (C.EXACT, C.QUALIFIED) else DIFFERS)


def _arrays(step: str, sealed: Mapping[str, np.ndarray], here: Mapping[str, np.ndarray]) -> List[Dict[str, Any]]:
    out = [field(step, n, v, here[n], sealed.get("rows")) for n, v in sealed.items() if n in here]
    return out + [dict(step=step, stage=_stage(step, n), field=n, status=DIFFERS, reason="only one of the two has it", differing=None, largest=None)
                  for n in sorted(set(sealed) - set(here))]


def _record(step: str, sealed: Mapping[str, Any], here: Mapping[str, Any]) -> Dict[str, Any]:
    """Every value the two receipts state about the result: thresholds, counts, evidence, identities and choices."""
    keep = lambda r: {k: v for k, v in leaves({k: v for k, v in r.items() if k in sealed and k not in ABOUT_THE_RUN}) if not CLOCK.search(k)}
    a, b = keep(sealed), keep(here)
    differ = [dict(value=k, sealed=a.get(k), here=b.get(k)) for k in {**a, **b} if a.get(k, None) != b.get(k, None) or (k in a) != (k in b)]
    gaps = [abs(d["sealed"] - d["here"]) for d in differ if all(isinstance(d[s], (int, float)) and not isinstance(d[s], bool) for s in ("sealed", "here"))]
    return dict(step=step, stage=_stage(step), field="record", rows=len({**a, **b}), differing=len(differ), largest=max(gaps, default=0.),
                status=DIFFERS if differ else EXACT, reason="", examples=differ[:SHOWN])


def _inputs(step: str, sealed: Mapping[str, Any], here: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """What the two contracts say about the inputs of a step. Its parents are named by the steps before it, and compared there."""
    return [dict(step=step, what=what, equal=sealed.get(key) == here.get(key), differing=[
        k for k in {**(sealed.get(key) or {}), **(here.get(key) or {})} if (sealed.get(key) or {}).get(k) != (here.get(key) or {}).get(k)])
        for what, key in INPUTS if key in sealed or key in here]


def report(x: Experiment) -> Report:
    """The agreement of every step this experiment refitted or scored again with its sealed counterpart (module docstring)."""
    need(x.plan and x.lab.basis.sealed, "only a refit on the registered rows has a sealed counterpart")
    early = [v.path for v in x.plan.changed if v.section != "policy"]
    need(x.config.architecture == FOUR_STAGE and not early, "agreement is about refits with the reference settings. This configuration changes "
         f"{listed(early) or 'the architecture'}. Use compare() for it")
    b, work = x.blueprint, x.work()
    done = [n for n in b.actions if n in work.found and b.actions[n] in (FIT, SCORE, DECIDE) and not n.startswith("policy.")]
    need(done, "nothing was refitted or scored again yet. again=\"everything\" fits all of it, and again=\"scores\" only scores")
    seal, mine = PL.seal(), results.reader(x)
    nodes = [n for n in done if n in b.graph.nodes or n in b.graph.requests]
    sealed = T.sealed_results(nodes, {n: seal["nodes"][n]["receipt_sha256"] for n in nodes}, x.lab.stores)
    fields, inputs, runtime, solver = [], [], [], []
    for name in nodes:
        a, c = sealed[name].verify(name), work.found[name].verify(name)
        inputs += _inputs(name, sealed[name].store.stored_contract(name)["contract"], b.contracts[name]["pr47"])
        if a["streams"]:
            fields += _arrays(name, sealed[name].store.load_arrays(name, sealed[name].contract), mine.results.load_arrays(name))
        fields.append(_record(name, a["record"], c["record"]))
        solves = [_solves(r["record"]) for r in (a, c)]
        solver += [dict(step=name, sealed=solves[0], here=solves[1])] * any(solves)
        runtime.append(dict(step=name, fits=c["record"]["fits"], sealed_fits=_fits(b, name, a), seconds=c["record"]["seconds"],
                            sealed_seconds=a["record"]["seconds"]))
    clock = [_lock(n, sealed[n], mine) for n in nodes if n.endswith(PL.CHOICE[x.config.arm][0])]
    for lock in clock:
        fields += lock.pop("fields")
    for k in (int(n[-1]) for n in done if n.startswith("stage4.")):
        r = work.found[f"stage4.fold{k}"].verify(f"stage4.fold{k}")["record"]
        cut = f"class_cut.fold{k}" if f"class_cut.fold{k}" in b.actions else f"stage4.fold{k}"
        if cut not in work.found:
            continue
        more, same = _stage4(mine, k, r, cut, work.found[cut].verify(cut)["record"])
        fields, inputs = fields + more, inputs + [same]
        runtime.append(dict(step=f"stage4.fold{k}", fits=r["fits"], sealed_fits=None, seconds=r["seconds"], sealed_seconds=PL.stage4_seconds(
            x.config.arm)[k]))
    for name in (n for n in done if n.startswith("class_cut.")):
        runtime.append(dict(step=name, fits={}, sealed_fits=None, seconds=work.found[name].verify(name)["record"]["seconds"], sealed_seconds=None))
    for name in (n for n in done if n.startswith("reliability.")):
        r = work.found[name].verify(name)["record"]
        fields.append(field(name, "eta", _inner(mine)[f"{x.config.arm}.{name[-1]}.oof.primary.eta"], mine.results.load_arrays(name)["eta"]))
        runtime.append(dict(step=name, fits=r["fits"], sealed_fits=None, seconds=r["seconds"], sealed_seconds=None))
    downstream = [d for d in (_downstream(mine, n) for n in nodes if n.startswith("outer_") and n in b.graph.requests and "stage4.fold" + n[6] not in
                              b.actions) if d]
    agreed = C.retraining({s: [f for f in fields if f["stage"] == s] for s in C.STAGES if any(f["stage"] == s for f in fields)}, part(x.request))
    first = next((f for f in fields if f["status"] == DIFFERS), None)
    unequal, left = [i for i in inputs if not i["equal"]], [n for n in b.actions if n not in work.found and n != T.EVALUATION]
    verdict = _verdict(unequal, first, clock, solver, len(done)) + f". {counted(len(left), 'step')} of this experiment did not run yet" * bool(left)
    body = dict(agreed, specification=x.specification, attempts=sorted({r.source for r in work.found.values()}), verdict=verdict, inputs=inputs, rows=[
        f for f in fields if f["stage"] == "rows"], first_difference=first and dict(step=first["step"], field=first["field"]), clock=clock,
        solver=solver, compared=done, left=left,
        runtime=runtime, downstream_diagnostic=downstream, standing=results.standing(x)[0])
    return Report("\n".join(_lines(x, body, fields, unequal)), body)


def _fits(b: T.Blueprint, name: str, receipt: Mapping[str, Any]) -> Dict[str, int]:
    from corrected_cascade import graph as G
    if name not in b.graph.nodes:
        return {}
    found = G.measured(b.graph.nodes[name].kind, receipt["record"]["meter"])
    return {c: found[c] for c in PL.FITS if found.get(c)}


def _solves(record: Mapping[str, Any]) -> Dict[str, int]:
    """How the solves of a router step ended, by PR 47's meter."""
    return dict(Counter(s["state"] for s in record.get("meter", {}).get("details", {}).get("cbc", ())))


def _lock(name: str, sealed, mine: T.Steps) -> Dict[str, Any]:
    """The Stage 3 choice: the out-of-fold scores of every option behind it, and what the rule says with PR 47's fitting times."""
    a, b = sealed.store.load_object(name, "lock", sealed.contract), mine.results.load_object(name, "lock")
    out = dict(step=name, sealed=a["lock"], here=b["lock"], fields=[
        field(name, f"{o}.{k}", v, b["streams"][o][k]) for o, s in a["streams"].items() for k, v in s.items() if o in b["streams"] and np.ndim(v)])
    if a["arm"] == "XGB":
        from feature_research import stage3_weighting as W
        r, margin = b["result"], mine.b.settings.policy["rules"]["loss3"]["margin"]
        choice, reason = W.select((r.get("evidence") or {}).get("guards", {}), r.get("loss_benefit"), margin, a["matched_fit_seconds"])
        out.update(benefit=r.get("loss_benefit"), sealed_benefit=a["result"].get("loss_benefit"), margin=margin, reason=b["reason"],
                   seconds=dict(b["matched_fit_seconds"]), sealed_seconds=dict(a["matched_fit_seconds"]), with_sealed_times=choice)
    return out


def _inner(mine: T.Steps) -> Dict[str, Any]:
    """The fitting-side scores, calls and estimates that Step 4A stored, checked array by array."""
    from corrected_stage4 import step4a
    locks = P.pinned("step4a_locks")
    archive = locks["archives"]["inner"]
    folder = mine.stores.path(f"{M.PR47}{locks['run']['run_id']}/{archive['file']}").parent
    return mine._once("inner", lambda: step4a._arrays_read(folder, archive["file"], archive["arrays"]))


def _stage4(mine: T.Steps, k: int, record: Mapping[str, Any], cut: str, issued: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The Stage 4 refit of a fold against Step 4A's lock: its rows and inner folds, then the fitting-side scores and calls, the winner and its cut.
    ``cut`` is the step that chose the cut, and ``issued`` its record."""
    name, arm = f"stage4.fold{k}", mine.arm
    here, site, stored = mine.results.load_arrays(name), P.pinned("step4a_locks")["sites"][arm][str(k)], _inner(mine)
    folds = hashlib.sha256(np.ascontiguousarray(here["inner_fold"]).tobytes()).hexdigest()
    inputs = dict(step=name, what="fitting rows, labels and inner folds", differing=[], equal=(record["rows"], record["positives"], folds) == (
        site["rows"]["fitting"], site["rows"]["fitting_positives"], site["inner"]["digest"]))
    lock = site["reference"]
    calls = dict(cut=issued["cut"], **{q: issued[q] for q in ("effective_recall", "issued_positive")})
    return [*(field(name, n, stored[f"{arm}.{k}.R.inner.{n}"], here[n]) for n in ("score", "u")),
            _record(name, {q: v for q, v in lock.items() if q in record["classifier"]}, record["classifier"]),
            field(cut, "decision", stored[f"{arm}.{k}.R.inner.decision"], mine.results.load_arrays(cut)["decision"]),
            _record(cut, dict(cut=site["native"]["cut"], **{q: lock["fitting_local"][q] for q in calls if q != "cut"}), calls)], inputs


def _downstream(mine: T.Steps, request: str) -> Optional[Dict[str, Any]]:
    """The refitted scores of the outer block through the sealed Stage 4 of that fold, beside the sealed ones. Only a diagnostic: that Stage 4 was
    fitted on the scores of the sealed models."""
    from corrected_stage4 import step4a as S
    k, arm, locks = int(request.split(".")[0][-1]), mine.arm, P.pinned("step4a_locks")
    archive = locks["archives"]["models"]
    folder = mine.stores.path(f"{M.PR47}{locks['run']['run_id']}/{archive['file']}").parent
    if not (folder / archive["file"]).is_file():
        return dict(step=request, status="not measured", reason=f"{archive['file']} is not in the store")
    model = S._models_read(folder, archive["sha256"])[arm][k]["reference"]["model"]
    sealed, here = mine._view(mine._streams().request(request)), mine._view(mine._table(request))
    if arm == "glass":
        one, two = (S.formula_margin(S.pred.formula(model, E, False)) for E in (sealed, here))
        score, calls = [one[2], two[2]], [one[1], two[1]]
    else:
        cut = locks["sites"][arm][str(k)]["native"]["cut"]
        score = [S.n.MetaXGB([]).score(model, E).ranking.to_numpy(dtype=float) for E in (sealed, here)]
        calls = [s >= cut for s in score]
    if not (sealed.index.is_unique and sealed.index.equals(here.index)):
        return dict(step=request, status="not measured", reason="the two scored different rows")
    return dict(step=request, status="measured", rows=len(score[0]), scores_that_differ=int((score[0] != score[1]).sum()),
                largest=float(np.abs(score[0] - score[1]).max()), native_calls_that_differ=int((calls[0] != calls[1]).sum()))


def _verdict(unequal, first, clock, solver, compared: int) -> str:
    if unequal:
        return (f"not a repetition: {listed(sorted({i['what'] for i in unequal}))} differ, first in {unequal[0]['step']}. The values below belong to two "
                "different computations")
    moved = [c for c in clock if c["here"] != c["sealed"]]
    if first is None:
        return f"an exact repetition: every value of the {counted(compared, 'step')} compared is equal to the sealed one"
    timed = [c["step"] for c in moved if c.get("with_sealed_times") == c["sealed"]]
    if timed and first["step"] in timed:
        return (f"the clock decided: in {listed(timed)} the rule prefers the faster of two equally good options, and with PR 47's fitting times it makes "
                "the sealed choice")
    cut_off = next((s for s in solver if s["step"] == first["step"] and any(k in STOPPED for k in {**s["sealed"], **s["here"]})), None)
    return f"not bit by bit: the first difference is {first['field']} in {first['step']}, and later steps read it. " + (
        "The solver was stopped by its time limit there, so the speed of the machine can decide which rules it had found" if cut_off else
        "The inputs, settings and packages are equal, so this is variability of the fit itself")


def _lines(x: Experiment, body, fields, unequal) -> List[str]:
    c = x.config
    rows = [("Verdict", body["verdict"]), ("Inputs", "equal: " + listed(dict.fromkeys(i["what"] for i in body["inputs"])) if not unequal else
                                           "; ".join(f"{i['what']} of {i['step']}: {listed(i['differing'][:4])}" for i in unequal[:4]))]
    out = [f"Agreement of {c.title} with the sealed models, {part(x.request)}", "", table(rows), ""]
    shown = []
    for stage, said in (("rows", "Rows and features"), ("stage1", "Stage 1"), ("stage2", "Stage 2"), ("stage3", "Stage 3"), ("stage4", "Stage 4")):
        mine = [f for f in fields if f["stage"] == stage]
        if not mine:
            continue
        shown.append((said, f"{sum(f['status'] == EXACT for f in mine)} of {len(mine)} equal", "", ""))
        for f in [f for f in mine if f["status"] == DIFFERS][:SHOWN]:
            first = (f.get("examples") or [{}])[0]
            example = f"{first['value']}: {short(first['sealed'])} sealed, {short(first['here'])} here" if first else f.get("reason", "")
            shown.append(("", f"{f['step']}: {f['field']}", f"{f['differing']:,} of {f['rows']:,}, by up to {f['largest']:.3g}" if f["differing"] is not None
                          and f["largest"] is not None else "-", example))
    out += [table(shown, ("Stage", "Compared", "Values that differ", "For example")), ""]
    for k in body["clock"]:
        said = f"{k['here']}, and {k['sealed']} sealed"
        if "with_sealed_times" in k:
            gain = "none measured" if k["benefit"] is None else f"{k['benefit']:.5f} against a margin of {k['margin']}"
            said += f". Reason: {k['reason']}. Gain in log loss: {gain}. With PR 47's fitting times the rule says {k['with_sealed_times']}"
        out += [table([(f"Choice in {k['step']}", said)]), ""]
    for s in body["solver"]:
        ends = [f"{sum(v.values()):,} solves, {sum(v.get(k, 0) for k in STOPPED):,} stopped by the time limit" for v in (s["here"], s["sealed"])]
        out += [table([(f"Solver in {s['step']}", f"{ends[0]}. In PR 47: {ends[1]}")]), ""]
    for d in body["downstream_diagnostic"]:
        said = f"{d['scores_that_differ']:,} of {d['rows']:,} scores differ, by up to {d['largest']:.3g}, and {d['native_calls_that_differ']:,} native calls" \
            if d["status"] == "measured" else f"not measured: {d['reason']}"
        out += [table([("Sealed Stage 4 on both", said + ". A labelled diagnostic")]), ""]
    here, there = sum(r["seconds"] for r in body["runtime"]), sum(r["sealed_seconds"] or 0 for r in body["runtime"])
    out += [table([(r["step"], fits(r["fits"]), "-" if r["sealed_fits"] is None else fits(r["sealed_fits"]), duration(r["seconds"]), "-" if r[
        "sealed_seconds"] is None else duration(r["sealed_seconds"])) for r in body["runtime"]] + [("Together", "", "", duration(here), duration(there))],
        ("Step", "Fits here", "Fits sealed", "Time here", "Time sealed")), ""]
    notes = ["This is not the reproduction gate and does not change its state."]
    notes += ["One context is no result of the cascade. No outer label was read."] * (x.plan.scope == "context")
    notes.append("The code differs from the run of PR 47 by what was changed since. Settings, rows and packages are compared above.")
    return out + bullets(notes)
