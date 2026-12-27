"""The finished fitting-side replay of an earlier run, taken over instead of repeated.

``model_evidence replay`` scores the 50 sealed requests in 15 contexts, which takes about eight minutes, and keeps the result
of each context. A run that stopped in a later stage leaves them behind. They stay valid only while everything that made them
is unchanged, and ``adopt`` checks that:

* the result file is the one the earlier run recorded when the stage finished (its SHA-256 is in that run's saved state);
* the result was made by the present code of that command, on the accepted stream seal, in this environment, without a fit and
  without a failed request (the command's own identity rule, ``model_evidence.__main__._identity``);
* each of the 15 contexts is there, was made under the same identity, and its arrays have the digest the result names;
* the contexts give the numbers of the result again, so they are the ones it was computed from.

If one of them does not hold, nothing is copied and the stage runs in full. If all hold, the contexts are copied into the new
run's folder. The result itself is not: ``model_evidence replay`` runs on the copy, checks each context again, scores any that
does not hold, and writes its result anew. The earlier folder is only read. PR 47's stores are not opened here."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

from ..model_evidence import dependencies as D
from . import require

CONTEXTS = (*D.PAIRS, *D.OUTERS)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _totals(requests: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """The per-arm totals ``model_evidence.replay_all`` writes, from the requests of all contexts."""
    out = {}
    for arm in sorted({r["arm"] for r in requests}):
        mine = [r for r in requests if r["arm"] == arm]
        out[arm] = dict(requests=len(mine), rows=sum(r["rows"] for r in mine), passed=sum(r["passed"] for r in mine),
                        max_abs_diff={c: max(r["max_abs_diff"][c] for r in mine) for c in mine[0]["max_abs_diff"]},
                        mismatches={c: sum(r["mismatches"][c] for r in mine) for c in mine[0]["mismatches"]})
    return out


def doubts(old: Path, digest: str) -> Tuple[List[str], Dict[str, Any]]:
    """Why the earlier result cannot be taken over (nothing when it can), and the result."""
    from corrected_stage4 import step4a as S
    from ..model_evidence import __main__ as ME
    path = Path(old) / "replay.json"
    if not path.is_file():
        return [f"{path} is missing"], {}
    if _sha(path) != digest:
        return ["the result is not the file the earlier run recorded"], {}
    body = json.loads(path.read_text(encoding="utf-8"))
    identity = json.loads(json.dumps(ME._identity(dict(content_sha256=S.SEAL["content_sha256"]))))
    out = [f"another {part}" for part in sorted(set(identity) | set(body["identity"]))
           if identity.get(part) != body["identity"].get(part)]
    if not (body["kind"] == "pr48_step4b_replay" and body["passed"] is True and body["failed_requests"] == []):
        out.append("it did not pass")
    if body["fits"] != {}:
        out.append("it recorded an estimator fit")
    if set(body["archives"]) != set(CONTEXTS):
        out.append(f"it holds {len(body['archives'])} of {len(CONTEXTS)} contexts")
    if out:
        return out, body
    found = {c: ME._stored(Path(old), c, identity) for c in CONTEXTS}
    out = [f"context {c} is missing, altered or of another identity" for c, b in found.items()
           if b is None or b["arrays"]["sha256"] != body["archives"][c]["sha256"]]
    if not out:
        requests = [r for b in found.values() for r in b["replay"].values()]
        traces = sorted((r for b in found.values() for r in b["traces"].values()), key=lambda r: r["request"])
        if (_totals(requests) != body["replay"] or traces != body["requests"] or any(b["fits"] for b in found.values())
                or round(sum(b["seconds"] for b in found.values()), 1) != body["seconds"]):
            out.append("its contexts do not give its numbers")
    return out, body


def adopt(old: Path, digest: str, new: Path) -> Dict[str, Any]:
    """Copy the contexts of the replay in ``old`` into the empty folder ``new`` when every check holds."""
    old, new = Path(old), Path(new)
    why, body = doubts(old, digest)
    if why:
        return dict(status="not reusable", reasons=why, source=str(old))
    require(not new.exists() or not any(new.iterdir()), f"{new} is not empty")
    new.mkdir(parents=True, exist_ok=True)
    for c in CONTEXTS:
        for name in (f"{c}.npz", f"{c}.json"):              # the record last: a context without one is scored again
            shutil.copyfile(old / name, new / name)
            require(_sha(new / name) == _sha(old / name), f"{name} was not copied intact")
    return dict(status="reused", reasons=[], source=str(old), contexts=len(CONTEXTS), requests=sum(
        t["requests"] for t in body["replay"].values()), seconds_not_repeated=body["seconds"], result_digest=digest)
