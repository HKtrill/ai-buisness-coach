"""How the values of a run are compared: each step with what is stored, and the whole run with PR 47's own path and with the comparisons that the reproduction
gate registered. ``replay`` calls these functions. None of them scores with anything but the models of the run, and none lets a stored value through.

The contracts are the registered ones (``contracts``), and the settled blocks are built and judged by the gate's own functions (``reproduce``). So a tolerance,
a field or a comparison cannot be weaker here than it is there. The gate stays a run of its own: nothing here writes or changes its result."""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from . import contracts as C
from . import reference as R
from . import reproduce as P
from .replay_steps import BESIDE, Fold

HOLDS, NOTHING = (C.EXACT, C.QUALIFIED), "nothing is stored to compare with"
#: The units of ``Replay.verify`` that are not the gate's: the single stages against one call, and the recorded ranking measures.
ONE_CALL, MEASURES = "One call", "Measures"
#: What the operating point of the kept policy is called where the name of the policy does not matter.
SELECTIVE = "selective: operating point"
#: The four comparisons of an outer fold that the gate makes, by the names it gives them (``reproduce.obligations``).
REQUEST, STEP4B, STEP4A, TRACE = ("outer rows against the sealed request", "outer rows against Step 4B", "outer rows against Step 4A, same batch",
                                  "outer trace against Step 4B")
#: A fifth one for GLASS: PR 48's registered trace of the terms of Stages 1 and 3 against the sealed request. The gate calls it by the name of the request.
TERMS = "exact terms of Stages 1 and 3 against the sealed request"


def step(name: str, fold: Fold, fresh: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    """The values of one step in one fold against the stored ones, under the contract of an outer replay. For the accepted reference a value without a stored
    one is an error. For an experiment only the outputs of its stages are stored, and a step without any of them says ``NOTHING``."""
    fields = [c for c in fresh if c in fold.stored or fold.whole and c not in BESIDE[fold.bundle["arm"]]]
    if not fields:
        return dict(block=name, status=NOTHING, note="", rows=len(fold.X), decides=False, fields=[])
    return P.block(name, "outer replay", "outer", {c: fold.stored[c] for c in fields if c in fold.stored}, {c: fresh[c] for c in fields},
                   fold.X.index.to_numpy(np.int64))


def broken(block: Mapping[str, Any]) -> str:
    """What breaks a comparison, in a few words and without a value of a row."""
    said = []
    for f in block["fields"]:
        if f["status"] in HOLDS:
            continue
        if f["differing"] is None:
            said.append(f"{f['field']}: {f['reason']}")
        else:
            size = f" by up to {f['largest']:.3g}, where {f['tolerance']:g} is allowed" if f["largest"] is not None else ""
            said.append(f"{f['field']} differs in {f['differing']:,} of {f['values']:,} values{size}")
    return "; ".join(said[:3]) or str(block["note"]) or str(block["status"])


def facts(blocks: Mapping[str, Sequence[Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    """Every field that breaks a comparison that decides, as names, counts and sizes (``failures``). ``blocks``: by unit, as ``Replay.checked`` has them, or
    the blocks of one step under the empty name."""
    out = []
    for unit, found in blocks.items():
        for b in found:
            if b["status"] in HOLDS or unit and not b["decides"]:
                continue
            name = ONE_CALL if unit == ONE_CALL else b["block"]
            if name.endswith(": operating point") and not name.startswith("native"):
                name = SELECTIVE
            bad = [f for f in b["fields"] if f["status"] not in HOLDS]
            out += [dict(field=f["field"], values=f["values"], differing=f["differing"], largest=f["largest"], limit=f["tolerance"],
                         comparison=name if unit else None) for f in bad]
            if unit and not bad:                                     # every field is right, and the comparison lacks something or covers other rows
                out.append(dict(comparison=name))
    return out


def one_call(k: int, fold: Fold, staged: Mapping[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], Dict[str, Any]]:
    """The rows of a fold through PR 47's ``infer`` and ``trace``, each in one call: what they give, and how the single stages compare with that. Both were
    computed here in the same way, so every bit has to be the same. ``trace`` raises where a rebuilt score, route or call differs."""
    from corrected_stage4 import inference
    out = inference.infer(fold.bundle, fold.X)
    info = inference.trace(fold.bundle, fold.X, out, training=True)
    b = P.block(f"fold {k}: the single stages against PR 47's path in one call", "outer replay", "identity", {c: out[c] for c in staged if c in out}, staged,
                fold.X.index.to_numpy(np.int64))
    return out, info, dict(b, status=C.FAILED, note="the values are equal, and their bytes are not") if b["status"] == C.QUALIFIED else b


def outer(trust, stores, k: int, fold: Fold, staged: Mapping[str, np.ndarray], out: Mapping[str, np.ndarray], info: Mapping[str, Any]) -> List[
        Dict[str, Any]]:
    """The comparisons of an outer fold, settled against what the gate owes for it: a missing comparison, field or row fails here as it does there. The values
    are those of the single stages. Only the controls that no stage shows, such as Stage 3 alone at a matched cut, come from the one call. For GLASS the terms
    of every row are rebuilt too."""
    arm, fresh = fold.bundle["arm"], {**out, **staged, "refused": fold.refused, "refused_rows": fold.refused}
    sealed, four, pairs = _request(trust, stores, arm, k), _step4a(trust, stores), P._same_batch(out)
    at, rows = four[f"{arm}.fold"] == k, fold.X.index.to_numpy(np.int64)
    traced = P.trace_blocks(arm, _in_order(trust.sources.step4b["outer"]["sites"][f"{arm}.fold{k}"]["trace"]), _in_order(info))[0]
    found = [
        P.block(REQUEST, "outer replay", "outer", sealed, {c: fresh[c] for c in sealed if c in fresh}, rows, scheme="stream"),
        P.block(STEP4B, "outer replay", "outer", fold.stored, {c: v for c, v in fresh.items() if c != "refused_rows"}, rows),
        P.block(STEP4A, "outer replay", "same_batch", {c: four[f"{arm}.{theirs}"][at] for c, theirs in pairs.items()}, {c: fresh[c] for c in pairs}, rows),
        dict(traced, block=TRACE, decides=False, note="reported only: no registered comparison repeats the outer traces")]
    owed, names = P.obligations(trust, arm)[f"outer_{k}"], [REQUEST, STEP4B, STEP4A, TRACE]
    if arm == "opaque":
        return P.settle({name: owed[name] for name in names}, found)
    theirs = f"{_name(arm, k)}: trace"
    found.append(dict(_terms(trust, arm, k, fold, sealed), block=theirs))
    return [dict(b, block=TERMS) if b["block"] == theirs else b for b in P.settle({name: owed[name] for name in (*names, theirs)}, found)]


def _in_order(trace: Mapping[str, Any]) -> Dict[str, Any]:
    """A trace of PR 47 with the conditions of every rule of GLASS in one order. PR 47 keeps a rule as a set, and its trace lists them as the process happens
    to read that set, which changes with the hash seed. The order means nothing. Left as it is, the same run would say "the same bits" in one process and
    "another order" in the next. The gate, whose comparison this is, allows for it by a rule of its own."""
    from corrected_stage4.verify4b import canonical
    out = canonical(trace)
    for rule in out.get("rules") or ():
        rule["segment"] = sorted(rule["segment"], key=json.dumps)
    return out


def _terms(trust, arm: str, k: int, fold: Fold, sealed: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    """The terms of the regression and of the EBM for every row of the fold, by PR 48's ``request_trace``, as the gate makes them."""
    from selective_cascade.model_evidence import contributions as T
    stage, _, producer = fold.bundle["upstream"]
    _, record = T.request_trace(_name(arm, k), trust.sources.seal, stage, producer, fold.X, sealed)
    fields = [P._residual(n, record["checks"][n]) for n in P.RESIDUALS]
    return P._finish(TERMS, "traces", "residual", fields, C.verdict(fields), dict(
        reader="selective_cascade.model_evidence.contributions.request_trace", passed=record["passed"], said=""), rows=len(fold.X))


def policies(trust, stores, arm: str, kept: Callable[[int], Mapping[str, np.ndarray]]) -> List[Dict[str, Any]]:
    """The native calls, the kept selective policy, its counts and both operating points, on the values of all five folds, by the gate's own unit."""
    return P.settle(P.obligations(trust, arm)["policies"], P.policies(trust, stores, arm, kept))


def measures(arm: str, folds: Sequence[int], frame, y: np.ndarray) -> List[Dict[str, Any]]:
    """How well each score ranks, against what PR 47 recorded: average precision and ROC AUC of all four channels, in each fold and together."""
    from . import procedures
    from .presentation import measures as D
    from .presentation.evidence import CHANNELS, RECORDED
    systems, out = procedures.pinned("step5b_evaluation")["systems"], []
    parts = {f"fold {k}": (frame.fold == k).to_numpy() for k in folds}
    if len(folds) == 5:
        parts["all folds"] = np.ones(len(frame), bool)
    for name, channel in CHANNELS.items():
        known, expected, observed = systems[f"corrected.{arm}{RECORDED[name]}"]["ranking"], {}, {}
        for part, at in parts.items():
            want = known["pooled"] if part == "all folds" else known["folds"][int(part[-1])]
            found = D.ranking(y[at], frame[channel.column].to_numpy(float)[at])
            expected.update({f"{part}: average precision": want["ap"], f"{part}: ROC AUC": want["roc_auc"]})
            observed.update({f"{part}: average precision": found["average_precision"], f"{part}: ROC AUC": found["roc_auc"]})
        out.append(P.block(f"ranking of the {channel.name}", "operating points", "aggregate", expected, observed))
    return out


def failing(checked: Mapping[str, Sequence[Mapping[str, Any]]]) -> List[str]:
    return [f"{unit}: {b['block']}: {broken(b)}" for unit, blocks in checked.items() for b in blocks if b["decides"] and b["status"] not in HOLDS]


def plain(checked: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
    """The comparisons as counts and digests, for a record that leaves this computer. No row id and no value of a row is in it."""
    keep = ("field", "rule", "tolerance", "values", "differing", "beyond", "largest", "digest_equal", "status")
    return {unit: [dict(block=b["block"], comparison=b["comparison"], decides=b["decides"], status=b["status"], rows=b["rows"], fields=[
        {n: f[n] for n in keep} for f in b["fields"]]) for b in blocks] for unit, blocks in checked.items()}


def _name(arm: str, k: int) -> str:
    return f"outer_{k}.{arm}.score_b{k}"


def _request(trust, stores, arm: str, k: int) -> Dict[str, np.ndarray]:
    """The sealed scoring request of a fold, with every array that its record names."""
    mark = f"request/{_name(arm, k)}/"
    return {n[len(mark):]: v for n, v in R._preserved(trust, stores).streams.arrays.items() if n.startswith(mark)}


def _step4a(trust, stores) -> Mapping[str, np.ndarray]:
    """Step 4A's stored outer scores, after its file and every array were hashed."""
    from corrected_stage4 import step4a as S
    record = P.step4a(trust)

    def read():
        path = R.check_file(record["artifact"], stores)
        return S._arrays_read(path.parent, path.name, record["arrays"])
    return trust.once("step4a arrays", read)
