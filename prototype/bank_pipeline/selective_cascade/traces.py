"""PR 48 Commit 4: the evidence that Step 4B ablations and the gate-rejection reports need (amendment 1.1.0
``preservation``, ``reporting.gate_rejections``, ``ablations``). Schemas and checks only; nothing here fits, scores or
ablates.

* ``TRACE_FIELDS``: what every Commit 4 candidate, comparator and screen keeps per row and per fold (identities,
  streams, decisions, reasons, fired rules, selection and rejection evidence, derived evidence with its upstream
  dependencies, resources, seals, replay). The comparator locks and the screens already write theirs.
* ``dependencies`` / ``ablation_columns``: every evidence column declares the upstream models it is derived from; an
  ablation of a model removes every column that depends on it (agreement, disagreement, margin and rank-difference
  terms included), so no proxy of the removed model survives. A column without a declaration is refused.
* ``rejection_report``: per-candidate predicates (or band bounds), support, metrics, gate outcomes and reason, with
  aggregate counts per gate, pass, fold and nested call and the final eligibility (reporting only: selection and
  decisions are unchanged)."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from . import contract as K

TRACE_FIELDS = {
    "identities": ["row id", "outer fold", "fitting block", "population and split digests"],
    "streams": ["fitting-side and outer scores and probabilities of every upstream model and of the final stage"],
    "routing": ["the corrected PR 47 router state of every row (sealed route column)"],
    "decisions": ["action (1 issue positive, 0 issue negative, -1 abstain)", "abstention reason code", "path"],
    "rules": ["fired rules or bands per row (bit masks with the rule records)"],
    "selection": ["candidate operating points, the lock, its tie-break and every candidate's rejection reason"],
    "derived": ["derived voter evidence with the upstream models it depends on"],
    "resources": ["fits, CBC phases, forests, boosters and seconds charged"],
    "seals": ["record content digests, array digests and the registry chain position"],
    "replay": ["the zero-fit command and inputs that rebuild the decisions"],
}
UPSTREAM = dict(glass=("lr", "ebm"), opaque=("mlp", "xgb"))


def require(ok, message: str) -> None:
    K.require(ok, f"traces: {message}")


def dependencies(columns: Mapping[str, Iterable[str]], arm: str) -> Dict[str, frozenset]:
    """Validated column -> upstream models it is derived from (an empty set: model-free evidence, e.g. a router bin)."""
    models = set(UPSTREAM[arm])
    out = {}
    for col, deps in columns.items():
        require(deps is not None, f"{col}: undeclared dependencies")
        d = frozenset(deps)
        require(d <= models | {"router"}, f"{col}: unknown upstream model(s) {sorted(d - models - {'router'})}")
        out[col] = d
    return out


def ablation_columns(columns: Mapping[str, Iterable[str]], arm: str, removed: str) -> Dict[str, List[str]]:
    """Columns kept and removed when one upstream model (or ``router``) is ablated. Every column derived from the
    removed model goes, so no agreement, margin or rank term that would reveal it remains."""
    deps = dependencies(columns, arm)
    require(removed in set(UPSTREAM[arm]) | {"router"}, f"{removed} is not an upstream model of {arm}")
    kept = sorted(c for c, d in deps.items() if removed not in d)
    gone = sorted(c for c, d in deps.items() if removed in d)
    require(not any(removed in deps[c] for c in kept), "a proxy of the removed model survives")
    return dict(kept=kept, removed=gone)


REJECTION_KEYS = ("id", "pass", "fold", "call", "definition", "support", "metrics", "gates", "reason")


def rejection_report(candidates: Sequence[Mapping[str, Any]], gates: Sequence[str]) -> Dict[str, Any]:
    """The reporting.gate_rejections record: every candidate with its gate outcomes and reason, aggregate counts per
    gate, pass, fold and nested call, and the final eligibility. A rejected candidate must name a failed gate."""
    per, agg, eligible = [], {}, 0
    for c in candidates:
        require(set(REJECTION_KEYS) <= set(c), f"candidate {c.get('id')}: missing {sorted(set(REJECTION_KEYS) - set(c))}")
        g = dict(c["gates"])
        require(set(g) == set(gates), f"candidate {c['id']}: gates {sorted(g)} differ from {sorted(gates)}")
        ok = all(bool(v) for v in g.values())
        require(ok == (c["reason"] is None), f"candidate {c['id']}: a rejection needs a reason and an eligible "
                                             "candidate none")
        if not ok:
            require(c["reason"] in [k for k, v in g.items() if not v], f"candidate {c['id']}: reason is not a failed "
                                                                       "gate")
        eligible += ok
        key = f"{c['pass']}|fold{c['fold']}|{c['call']}"
        a = agg.setdefault(key, dict(candidates=0, eligible=0, rejected_by={k: 0 for k in gates}))
        a["candidates"] += 1
        a["eligible"] += ok
        for k, v in g.items():
            a["rejected_by"][k] += int(not v)
        per.append(dict(c, eligible=ok))
    return dict(candidates=per, aggregate=agg, totals=dict(candidates=len(per), eligible=eligible,
                                                           rejected=len(per) - eligible),
                role="reporting only: selection and decisions are unchanged")
