"""What PR 48 spent and what it never opened, read from the authenticated records (roadmap, Commit 5, first item).

* ``charges``: one policy's fit attempts, estimators, CBC phases and seconds, added up again from its lock record, and
  held against the allowance its contract registered for the iteration that ran it.
* ``ledger``: the same per arm and allocation, the unspent reserves, Optuna and why nothing was left to refine.
* ``branches``: the conditional branches, each closed by its own registered screen.

A ceiling here is always the registered one. A record that charged under another ceiling, exceeded one or does not add up
stops the run; nothing is adjusted."""
from __future__ import annotations

from typing import Any, Dict, Mapping

from .. import contract as K
from ..model_evidence import dependencies as D

FIRST, ONE, TWO, REFINEMENT = "first evaluation", "iteration 1", "iteration 2", "amendment 1.2.0, outside the cycle"
KINDS = (FIRST, ONE, TWO, REFINEMENT)
#: Which allocation ran each policy. The iterations are checked against the registry's outcome records.
ALLOCATION = {"GLASS-A0": FIRST, "G-1": ONE, "G-2": TWO, "R-1": REFINEMENT,
              "OPAQUE-B0": FIRST, "OPAQUE-A0": FIRST, "A0-L": ONE}
#: Registered composition of one OPAQUE fold (step3a_opaque_v1 b0.fits and a0.fits).
FOLD_ESTIMATORS = {"OPAQUE-B0": (8, "2 Meta heads x (3 inner fits + 1 deployment fit)"),
                   "OPAQUE-A0": (37, "5 Pass 1 + 25 nested eligibility + 5 Pass 2 + 2 deployment forests"),
                   "A0-L": (37, "5 Pass 1 + 25 nested eligibility + 5 Pass 2 + 2 deployment forests")}


def require(ok, message: str) -> None:
    K.require(ok, f"accounting: {message}")


def allowance(policy: str, spec: Mapping[str, Any]) -> Dict[str, Any]:
    """The registered ceilings that bind a policy: contract 1.1.0 ``budgets`` (unchanged since 1.0.0), or amendment
    1.2.0's own budget for R-1. ``configurations`` is the ceiling of the whole allocation."""
    from ..corrections import refinement as F
    b, kind = spec["budgets"], ALLOCATION[policy]
    if kind == REFINEMENT:
        x = F.amendment()["budget"]
        return dict(configurations=x["configurations"], two_pass_fits=x["two_pass_fits"], seconds=x["seconds"])
    arm = D.POLICIES[policy].arm
    if kind == FIRST:
        x = b["reserved"]["first_evaluation"]
        if arm == "glass":
            g = x["glass_a0"]
            return dict(configurations=g["configurations"], two_pass_fits=g["two_pass_fits"], seconds=g["seconds"])
        o, key, unit = x["opaque"], *dict(zip(("OPAQUE-B0", "OPAQUE-A0"), (("b0", "boosters"), ("a0", "forests"))))[policy]
        return dict(configurations=o["a0"]["configurations"] + o["b0"]["configurations"], estimators=o[key][unit],
                    seconds=o["seconds"])
    x = b["discretionary_per_iteration"][arm]
    if arm == "glass":
        return dict(configurations=x["configurations"], two_pass_fits=x["two_pass_fits_per_configuration"],
                    seconds=x["seconds"])
    return dict(configurations=x["configurations"], estimators=x["forests_per_configuration"], seconds=x["seconds"])


def _cbc(locks: Mapping[str, Any]) -> Dict[str, Any]:
    """The CBC phases of every fold: their number, outcomes and seconds, all inside the charged fit seconds."""
    phases = [x for f in locks["folds"].values() for x in f["cbc"]["phases"]]
    states: Dict[str, int] = {}
    for x in phases:
        states[x["state"]] = states.get(x["state"], 0) + 1
    require(set(states) <= {"proven_optimal", "infeasible"}, f"a CBC phase ended without a proof: {states}")
    return dict(phases=len(phases), states=states, seconds=round(float(sum(x["seconds"] for x in phases)), 1))


def charges(policy: str, locks: Mapping[str, Any], spec: Mapping[str, Any]) -> Dict[str, Any]:
    """One policy's charge, from its attempts up."""
    led, budget, limit = locks["ledger"], locks["ceiling"]["budget"], allowance(policy, spec)
    require(locks["ceiling"]["exceeded"] is None and locks["ceiling"]["stop"] is None, f"{policy}: a ceiling was reached")
    key = "OPAQUE-A0" if policy == "A0-L" else policy                        # A0-L's ledger keeps the A0 node names
    mine = [c for c in led["charges"] if c.get("prototype", policy) in (key, policy)]
    seconds = float(sum(c["seconds"] for c in mine))
    out = dict(allocation=ALLOCATION[policy], fits=len(mine), completed=sum(c["outcome"] == "completed" for c in mine),
               failed=sum(c["outcome"] != "completed" for c in mine), repeated=sum(c["attempt"] > 1 for c in mine))
    if "prototypes" in led:
        per, what = FOLD_ESTIMATORS[policy]
        rec, lim = led["prototypes"][key], budget["estimators"][key]
        used = sum(c["estimators"] for c in mine)
        require((rec["fits"], rec["estimators"]) == (len(mine), used) and abs(rec["seconds"] - seconds) < 1e-6
                and (used == per * len(mine) or out["failed"]), f"{policy}: its attempts do not add up to its ledger")
        require(lim["ceiling"] == limit["estimators"], f"{policy}: charged under a ceiling that is not the registered one")
        out.update(estimators=used, unit=lim["unit"], estimator_ceiling=lim["ceiling"], per_fold=what, cbc=None)
        within = used <= lim["ceiling"]
    else:
        require(led["two_pass_fits"] == len(mine) and abs(led["seconds"] - seconds) < 1e-6,
                f"{policy}: its attempts do not add up to its ledger")
        require(budget["two_pass_fits"] == limit["two_pass_fits"],
                f"{policy}: charged under a ceiling that is not the registered one")
        out.update(fit_ceiling=budget["two_pass_fits"], unit="two-pass fit", cbc=_cbc(locks))
        within = len(mine) <= budget["two_pass_fits"]
    require(budget["seconds"] == limit["seconds"], f"{policy}: charged under a ceiling that is not the registered one")
    require(within and seconds <= budget["seconds"], f"{policy}: its charge exceeds its registered ceiling")
    # one configuration, fitted once per fold: a search trial would be a further configuration (budgets.optuna)
    require(len({c["node"] for c in mine}) == 5 == len(mine) - out["repeated"],
            f"{policy}: its attempts are not one fit of one configuration in each fold")
    return dict(out, seconds=round(seconds, 1), seconds_ceiling=budget["seconds"])


def _agrees(policy: str, t: Mapping[str, Any], c: Mapping[str, Any]) -> None:
    """The lock ledger against the policy's outcome record and the evaluation's own cost, where they exist."""
    if t["outcome"] is not None:
        o = t["outcome"]
        require(o["charged"]["fits"] == c["fits"] and abs(o["charged"]["seconds"] - c["seconds"]) <= .11,
                f"{policy}: the lock ledger and the outcome record charge different amounts")
        ran = {ONE: 1, TWO: 2}.get(c["allocation"])
        require(o.get("iteration") == ran and o["consumes_iteration"] == (ran is not None),
                f"{policy}: its outcome record names another iteration")
    cost = (t["evaluation"] or {}).get("cost")
    if cost:
        require((cost["fits"], cost["estimators"]) == (c["fits"], c["estimators"]) and
                abs(cost["fit_seconds"] - c["seconds"]) <= .06, f"{policy}: the evaluation reports another cost")


def _closed(arm: str, per: Mapping[str, Any], decision: Mapping[str, Any]) -> Dict[str, Any]:
    """Why the arm had nothing left to refine."""
    used = sum(per[p]["allocation"] in (ONE, TWO) for p in per if D.POLICIES[p].arm == arm)
    opened = decision["decision"].startswith("opened")
    require(not decision["qualified"] and opened == (used == 2) and used in (1, 2),
            f"{arm}: the registered decision on a second iteration does not match the iterations that ran")
    return dict(iterations_used=used, iterations_allowed=2, second_iteration=decision["decision"])


def ledger(tr: Mapping[str, Any], spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Compute per policy, per arm and allocation; the untouched reserves; Optuna; why the cycles are closed."""
    from ..corrections import refinement as F
    per = {p: charges(p, t["locks"], spec) for p, t in tr.items()}
    for p, t in tr.items():
        _agrees(p, t, per[p])
    arms, closed = {}, {}
    for arm in ("glass", "opaque"):
        mine = [p for p in tr if D.POLICIES[p].arm == arm]
        allocations = {}
        for kind in KINDS:
            ps = [p for p in mine if ALLOCATION[p] == kind]
            if ps:
                limit, used = allowance(ps[0], spec), sum(per[p]["seconds"] for p in ps)
                require(len(ps) <= limit["configurations"] and used <= limit["seconds"],
                        f"{arm}, {kind}: more than its registered ceiling")
                allocations[kind] = dict(policies=ps, configurations=len(ps), configuration_ceiling=limit["configurations"],
                                         seconds=round(used, 1), seconds_ceiling=limit["seconds"])
        arms[arm] = dict(configurations=len(mine), policies=mine, fold_fits=sum(per[p]["fits"] for p in mine),
                         seconds=round(sum(per[p]["seconds"] for p in mine), 1), allocations=allocations)
        closed[arm] = _closed(arm, per, tr[mine[0]]["second_iteration"])
    reserved = spec["budgets"]["reserved"]
    return dict(policies=per, arms=arms, closed=closed, no_further=F.amendment()["authorization"]["no_further"],
                attempts=dict(total=sum(c["fits"] for c in per.values()), failed=sum(c["failed"] for c in per.values()),
                              repeated=sum(c["repeated"] for c in per.values())),
                unspent=dict(ablations=dict(reserve={a: reserved["ablations"][a]["seconds"] for a in arms}, charged=0),
                             full_training=dict(reserve={a: reserved["full_training"][a]["seconds"] for a in arms},
                                                charged=0),
                             glass_contribution_refits=dict(ceiling=5, used=0)),
                optuna=dict(used=False, trials=0, ceiling_per_arm=50,
                            basis="one trial is one configuration (budgets.optuna), and every attempt charged above is a fold "
                                  "fit of a registered policy's single configuration"),
                commit5=dict(estimator_fits=0, cut_selections=0),
                basis=dict(units=spec["budgets"]["units"], changes=spec["budgets"]["changes_from_starting_limits"],
                           measurement=spec["budgets"]["measurement"]),
                comparability="the arms used the same rows, the same fitting-lock rule and their own registered ceilings, "
                              "but not the same search effort; no result here is either architecture's ceiling")


def branches(tr: Mapping[str, Any]) -> Dict[str, Any]:
    """The conditional branches no screen opened (contract ``prototypes.four_stage_alternatives``, ``feature_abstention``),
    from the registry's screen records."""
    screens = {p: t["screens"] for p, t in tr.items() if t["screens"] is not None}
    require(set(screens) == {"GLASS-A0", "OPAQUE-B0", "OPAQUE-A0"}, "a registered screen record is missing or unexpected")

    def closed(what: str, policies, gate):
        got = {p: gate(screens[p]["body"]) for p in policies}
        require(set(got.values()) == {"negative"}, f"{what}: a screen is not negative, yet the branch never ran: {got}")
        return dict(status="unopened", screens={p: dict(record=screens[p]["seq"], gate=g) for p, g in got.items()})
    out = {"GLASS-B": closed("GLASS-B", ["GLASS-A0"], lambda b: b["e3"]["gate"]),
           "OPAQUE-C": closed("OPAQUE-C", ["OPAQUE-B0", "OPAQUE-A0"], lambda b: b["e3"]["gate"]),
           "feature-conditioned abstention": closed("feature-conditioned abstention", list(screens),
                                                    lambda b: b["feature"]["gate"])}
    limits = {p: x["body"]["feature"]["non_assessable_folds"] for p, x in screens.items()
              if x["body"]["feature"]["non_assessable_folds"]}
    out["feature-conditioned abstention"]["not_assessable"] = {p: sorted(f) for p, f in limits.items()}
    return out
