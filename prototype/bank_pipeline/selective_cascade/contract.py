"""PR 48 decision contract (``research_logs/pr48/decision_contract_v1.json``): the registration at its pinned digest,
its authenticated PR 47 parents and the pure rules every PR 48 step applies (floors, outer achievement, recall
concession, whole-system loss). No file is written here and nothing is fitted."""
import hashlib
import json
from math import ceil, sqrt
from pathlib import Path

from feature_research import research_records as records
from feature_research.review_reliability import COST, REVIEWERS
from .pin import SHA256

BANK = records.BANK_ROOT
ROOT = BANK / "research_logs" / "pr48"
REGISTRATION = ROOT / "decision_contract_v1.json"
ARMS = ("glass", "opaque")
RATIOS = ("precision", "npv", "effective_recall")
COSTS = (.10, .25, .50)                      # PR 45/46 review costs; 0.25 primary


class ContractError(RuntimeError):
    """A registered requirement does not hold; the reason is stated."""


def require(ok, message: str) -> None:
    if not ok:
        raise ContractError(message)


def registration() -> dict:
    """The registration, refused unless its canonical digest equals the pin."""
    reg = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    require(records.content_digest({"registration": reg}) == SHA256, "PR 48 registration digest differs from the pin")
    return reg


def read_parent(reg: dict, name: str) -> dict:
    """A registered PR 47 record after checking its sidecar and its recorded content digest."""
    spec = reg["parents"]["records"][name]
    path = BANK / spec["path"]
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == spec["sidecar_sha256"], f"{name}: file digest")
    require(path.with_name(path.name + ".sha256").read_text(encoding="ascii").strip() == spec["sidecar_sha256"],
            f"{name}: sidecar")
    record = json.loads(data.decode("utf-8"))
    sections = {k: v for k, v in record.items() if k not in records.VOLATILE_KEYS}
    require(records.content_digest(sections) == record["content_sha256"] == spec["content_sha256"],
            f"{name}: content digest")
    return record


def read_registered(reg: dict, name: str) -> dict:
    """A governing PR 47 registration at its canonical digest (the registration convention)."""
    spec = reg["governing"][name]
    body = json.loads((BANK / spec["path"]).read_text(encoding="utf-8"))
    require(records.content_digest({"registration": body}) == spec["canonical_sha256"], f"{name}: canonical digest")
    return body


def authenticate(reg: dict) -> dict:
    """Every boundary the contract promises, before anything is computed: comparison specification 1.0.0 and
    amendment 1.1.0 through the existing PR 46 reader (which binds 1.0.0 and protocol 1.0.1), the PR 47
    registrations, every registered PR 47 parent record, the Step 5A records of the designated standalone cells
    and the population (chained to the authenticated Step 5A handoff), and the row-archive digests (cross-bound
    to the authenticated Step 5B and Step 5A manifests; the arrays themselves are local and checked on Windows)."""
    from feature_research import pr46_amendment
    from feature_research.arbiter_baseline import COMPARISON_SHA256
    gov = reg["governing"]
    pr46_amendment.read()
    require((COMPARISON_SHA256, pr46_amendment.AMENDMENT_SHA256) ==
            (gov["comparison_specification"]["canonical_sha256"], gov["amendment"]["canonical_sha256"]),
            "governing comparison specification or amendment differs from the registration")
    regs = {n: read_registered(reg, n) for n in gov if n.startswith("pr47_")}
    parents = {n: read_parent(reg, n) for n in reg["parents"]["records"]}
    cells = reg["parents"]["standalone_cells"]
    units = parents["step5a_handoff"]["body"]["units"]
    folder = BANK / cells["folder"]
    standalone = {}
    for cell in cells["cells"]:
        for k in range(5):
            unit = f"f{k}_{cell}"
            standalone[unit] = _record_at(folder / f"step5a_{unit}.json", units[unit])["archive"]
    population = _record_at(folder / "step5a_population.json", parents["step5a_handoff"]["body"]["population"])
    manifest = parents["step5b_evaluation"]["archive"]
    arch = reg["parents"]["row_archives"]["step5b_arrays"]
    require(arch["sha256"] == manifest["sha256"] and
            all(manifest["arrays"][k]["sha256"] == v for k, v in arch.items() if k != "sha256"),
            "step5b row-archive digests differ from the authenticated manifest")
    return dict(registrations=regs, parents=parents, standalone=standalone, population=population["archive"])


def _record_at(path: Path, content_sha256: str) -> dict:
    """A record whose sidecar matches its bytes and whose content digest equals the authenticated value."""
    data = path.read_bytes()
    require(path.with_name(path.name + ".sha256").read_text(encoding="ascii").strip() ==
            hashlib.sha256(data).hexdigest(), f"{path.name}: sidecar")
    record = json.loads(data.decode("utf-8"))
    sections = {k: v for k, v in record.items() if k not in records.VOLATILE_KEYS}
    require(records.content_digest(sections) == record["content_sha256"] == content_sha256,
            f"{path.name}: content digest")
    return record


# --------------------------------------------------------------------------- pure rules
def round_up(x: float, step: float) -> float:
    """Round up to a multiple of ``step`` (to 1e-9, so exact multiples stay put)."""
    return round(ceil(round(x / step, 9)) * step, 10)


def meets(point: dict, floors: dict) -> bool:
    """Every floor met exactly by the point's precision, NPV and effective recall (undefined ratios fail)."""
    return all(point.get(k) is not None and point[k] >= floors[k] for k in RATIOS)


def achievement(point: dict, floors: dict, tolerance: dict) -> dict:
    """Outer achievement per ratio: "met" (the floor reached exactly; the only level that can support
    qualification), "near-feasible" (precision or NPV short by no more than its registered tolerance; descriptive
    only) or "not met". Effective recall has no tolerance."""
    out = {}
    for k in RATIOS:
        v = point.get(k)
        if v is not None and v >= floors[k]:
            out[k] = "met"
        elif v is not None and k in tolerance and floors[k] - v <= tolerance[k] + 1e-12:
            out[k] = "near-feasible"
        else:
            out[k] = "not met"
    return out


def constraint_disposition(levels: dict) -> str:
    """met only when every floor is met exactly; any near-feasible floor (and none missed) is inconclusive."""
    values = set(levels.values())
    if values == {"met"}:
        return "met"
    return "inconclusive: near-feasible" if "not met" not in values else "not met"


MATCH_WINDOW = .005                      # largest registered coverage discrepancy of a matched comparator set


def match(curves: dict, coverage: float, window: float = MATCH_WINDOW) -> dict:
    """The registered tie-preserving matching safeguard.

    ``curves`` maps an ordering name to its whole-tie retained sets as (achieved coverage, selective risk) pairs.
    For each ordering the two neighbouring attainable sets of the candidate's pooled coverage are taken (the
    largest coverage <= it and the smallest >= it; one set when it is attained exactly). Neighbours farther than
    ``window`` are not attainable matches. The comparator is the lowest-risk attainable neighbour over every
    ordering and side (never interpolated), so the comparison does not depend on whether risk rises or falls with
    coverage. Without an attainable neighbour the match is infeasible: no comparator value exists and the contrast
    is unavailable."""
    candidates = []
    for name, pts in sorted(curves.items()):
        pts = sorted((float(c), float(r)) for c, r in pts)
        below = [p for p in pts if p[0] <= coverage]
        above = [p for p in pts if p[0] >= coverage]
        for side, p in (("below", below[-1] if below else None), ("above", above[0] if above else None)):
            if p is not None:
                candidates.append(dict(ordering=name, side=side, coverage=p[0], risk=p[1],
                                       discrepancy=abs(p[0] - coverage)))
    attainable = [c for c in candidates if c["discrepancy"] <= window + 1e-12]
    if not attainable:
        return dict(status="infeasible_match", coverage=coverage, window=window, neighbours=candidates)
    best = min(attainable, key=lambda c: (c["risk"], c["discrepancy"], c["ordering"], c["side"]))
    return dict(status="matched", coverage=coverage, window=window, comparator=best, neighbours=candidates)


def tolerance(floor: float, issued: int) -> float:
    """One binomial standard error at the floor for ``issued`` calls, rounded up to 0.001."""
    return round_up(sqrt(floor * (1 - floor) / issued), .001)


def concession(native_tp: int, tp: int, positives: int) -> dict:
    """Recall concession against the corrected native calls, in points and subscribers."""
    return dict(points=100. * (native_tp - tp) / positives, subscribers=int(native_tp - tp))


def floor_concession(native_tp: int, floor: float, positives: int) -> dict:
    """The largest concession a recall floor admits."""
    return concession(native_tp, ceil(round(floor * positives, 9)), positives)


def counts_from_rates(point: dict, rows: int, positives: int) -> dict:
    """Issued-call counts from pooled coverage, precision, NPV and effective recall; refused unless integral."""
    tp = point["effective_recall"] * positives
    require(point["precision"] is not None or tp == 0, "undefined precision with issued subscribers")
    issued_pos = tp / point["precision"] if point["precision"] else 0.
    issued_neg = point["coverage"] * rows - issued_pos
    tn = point["npv"] * issued_neg if point["npv"] is not None else 0.
    raw = dict(tp=tp, fp=issued_pos - tp, fn=issued_neg - tn, tn=tn)
    out = {k: int(round(v)) for k, v in raw.items()}
    require(max(abs(raw[k] - out[k]) for k in raw) < 1e-6 and min(out.values()) >= 0,
            "pooled rates do not give integral counts")
    return out


def whole_system_loss(c: dict, abstained_pos: int, abstained_neg: int, rows: int, cost: float, reviewer) -> float:
    """review_reliability.row_loss summed: issued FP 1 and FN 2; a reviewed row costs ``cost`` plus the scenario's
    expected reviewer errors on its true class."""
    s, t = reviewer
    issued = COST["fp"] * c["fp"] + COST["fn"] * c["fn"]
    reviewed = abstained_pos * (cost + COST["fn"] * (1 - s)) + abstained_neg * (cost + COST["fp"] * (1 - t))
    return (issued + reviewed) / rows


def scenarios(c: dict, abstained_pos: int, abstained_neg: int, rows: int) -> dict:
    """Whole-system loss in the nine registered reviewer scenarios."""
    return {f"c{cost:g}.{name}": whole_system_loss(c, abstained_pos, abstained_neg, rows, cost, rv)
            for cost in COSTS for name, rv in REVIEWERS.items()}
