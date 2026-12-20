"""PR 48 Commit 1: fit-free PR 47 reference comparisons from tracked, authenticated records only.

Every number the decision contract cites is recomputed here from the PR 47 Step 3B, 4A, 5A and 5B records: the
corrected native references, the constraint derivation, the reference operating point under the final floors, the
fitting-side feasibility of the PR 47 lock families, the designated standalone comparators, the error structure and
router evidence behind the prototype authorizations, the referral-cost table and the Windows unit costs behind the
budgets. ``derive`` returns what the registration must state; ``build`` refuses any difference. Zero estimator fits;
no row-level archive is read."""
from statistics import median

import numpy as np

from selective5b import selective as sel
from . import contract as K

STANDALONE_ELIGIBLE = dict(glass=("lr_original", "lr_engineered", "ebm_original", "ebm_engineered"), opaque=None)
LOCK_FAMILIES = ("F.split.reliability.errors", "F.split.margin.errors", "J.errors", "J.native_recall")
REFERRAL_POINTS = dict(glass=("F.shared.reliability@0.80",), opaque=("F.grid.reliability@0.80x1.00",))
NPV_MARGIN = .005                      # protocol 1.0.1 practical margin
RECALL_LIMIT = .10                     # the roadmap's ten-point concession limit
LO, HI = .50, .98                      # eligible lower bound and inspected upper bound of coverage


def _pooled(policies):
    """(id, pooled point) of every PR 47 policy with a defined coverage, in registered order."""
    return [(k, v["pooled"]) for k, v in policies.items() if (v.get("pooled") or {}).get("coverage") is not None]


def _best(points, floors, lo=LO, hi=1.0):
    """The largest-coverage point meeting the floors within [lo, hi]; ties to lower selective risk, then order."""
    ok = [(i, k, p) for i, (k, p) in enumerate(points) if K.meets(p, floors) and lo <= p["coverage"] <= hi]
    if not ok:
        return None
    i, k, p = max(ok, key=lambda t: (t[2]["coverage"], -t[2]["selective_risk"], -t[0]))
    return k


def _f_family_metrics(point, native, rows, positives):
    """Every registered point metric of an F-family policy (native calls fixed) from its pooled rates."""
    c = K.counts_from_rates(point, rows, positives)
    removed = {f"abstained_native_{x}": native[x] - c[x] for x in ("tp", "fp", "fn", "tn")}
    K.require(min(removed.values()) >= 0, "an F-family policy keeps more native calls than exist")
    v = [c["tp"], c["fp"], c["fn"], c["tn"], positives - c["tp"] - c["fn"], rows - positives - c["fp"] - c["tn"],
         *removed.values(), 0, 0, 0, 0]
    out = sel.from_counts(np.asarray(v), rows, positives, native=tuple(native[x] for x in ("tp", "fp", "fn", "tn")))
    for key in ("coverage", "precision", "npv", "effective_recall"):
        a, b = out[key], point[key]
        K.require((a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-12),
                  f"reconstructed {key}")
    return out


def _brief(m):
    keys = ("coverage", "precision", "npv", "effective_recall", "selective_risk", "automatic_loss", "kept",
            "issued_positive", "issued_negative", "tp", "fp", "fn", "tn", "abstained_positive", "abstained_negative",
            "positive_retention", "negative_retention", "f1", "f2", "effective_f2", "supported")
    out = {k: m.get(k) for k in keys}
    if m.get("enrichment"):
        e = m["enrichment"]
        out["enrichment"] = dict(ratio=e["ratio"], deferred_error_rate=e["deferred_error_rate"],
                                 retained_error_rate=e["retained_error_rate"],
                                 removed_incorrect=m["removed_incorrect"], removed_correct=m["removed_correct"],
                                 abstained=m["abstained"], kept=m["kept"])
    return out


# --------------------------------------------------------------------------- constraints
def _constraints(arm, policies, native, positives):
    start = dict(glass=dict(precision=.33, npv=.967, effective_recall=.59),
                 opaque=dict(precision=.45, npv=.963, effective_recall=.52))[arm]
    points = _pooled(policies)
    er = native["tp"] / positives
    recall_floor = max(start["effective_recall"], K.round_up(er - RECALL_LIMIT, .01))
    npv_floor = K.round_up(native["tn"] / (native["tn"] + native["fn"]) + NPV_MARGIN, .001)
    final = dict(precision=start["precision"], npv=npv_floor, effective_recall=recall_floor)
    start_best = _best(points, start, lo=0.)
    start_range = _best(points, start, lo=LO, hi=HI)
    pr_er = [(k, p) for k, p in points if p["precision"] is not None and p["precision"] >= final["precision"]
             and p["effective_recall"] >= final["effective_recall"] and LO <= p["coverage"] <= HI]
    max_npv = max(pr_er, key=lambda t: t[1]["npv"]) if pr_er else None
    precision_high = max(((k, p) for k, p in points if p["precision"] is not None
                          and p["precision"] >= final["precision"]
                          and p["effective_recall"] >= final["effective_recall"]),
                         key=lambda t: t[1]["coverage"])
    precision = native["tp"] / (native["tp"] + native["fp"])
    return dict(
        starting=start, final=final,
        precision=dict(native=precision, gain=start["precision"] - precision,
                       highest_coverage_at_floors=dict(policy=precision_high[0],
                                                       coverage=precision_high[1]["coverage"],
                                                       precision=precision_high[1]["precision"])),
        effective_recall=dict(native=er, ten_point_bound=er - RECALL_LIMIT, floor=recall_floor,
                              starting_concession=K.floor_concession(native["tp"], start["effective_recall"],
                                                                     positives),
                              final_concession=K.floor_concession(native["tp"], recall_floor, positives)),
        npv=dict(native=native["tn"] / (native["tn"] + native["fn"]), margin=NPV_MARGIN, floor=npv_floor,
                 starting_attainment=dict(
                     any_coverage=None if start_best is None else dict(
                         policy=start_best, coverage=dict(points)[start_best]["coverage"]),
                     inspected_range=start_range),
                 max_npv_in_range_at_precision_and_recall_floors=None if max_npv is None else dict(
                     policy=max_npv[0], npv=max_npv[1]["npv"], coverage=max_npv[1]["coverage"])))


def _fitting_side(locks, arm, floors):
    """PR 47 lock families with fitting-side counts: how many requested points meet the floors on every fold's
    fitting rows (and how many meet precision and recall alone)."""
    locks = locks["locks"]
    nat = locks["natives"][arm]
    out = {}
    for fam in LOCK_FAMILIES:
        n = len(locks["arms"][arm]["0"][fam])
        all3 = two = 0
        for i in range(n):
            ok3 = ok2 = True
            for k in map(str, range(5)):
                e = locks["arms"][arm][k][fam][i]
                if e.get("status") != "locked":
                    ok3 = ok2 = False
                    break
                tp, fp, fn = e["fitting_tp"], e["fitting_fp"], e["fitting_fn"]
                tn = e["fitting_kept"] - tp - fp - fn
                p = dict(precision=tp / (tp + fp) if tp + fp else None, npv=tn / (tn + fn) if tn + fn else None,
                         effective_recall=tp / nat[k]["positives"])
                ok3 &= K.meets(p, floors)
                ok2 &= K.meets(p, dict(floors, npv=0.))
            all3 += ok3
            two += ok2
        out[fam] = dict(requests=n, feasible_all_floors=all3, feasible_precision_and_recall=two)
    return out


# --------------------------------------------------------------------------- comparators and evidence
def _standalone(handoff, arm, native, floors):
    cells = handoff["body"]["evaluation"]
    eligible = STANDALONE_ELIGIBLE[arm] or tuple(cells)
    out = {}
    for cell in eligible:
        f, s = cells[cell]["full"], cells[cell]["selective"]
        npv, risk = f["tn"] / (f["tn"] + f["fn"]), (f["fp"] + 2 * f["fn"]) / f["kept"]
        out[cell] = dict(f2=f["f2"], precision=f["precision"], npv=npv, effective_recall=f["effective_recall"],
                         selective_risk=risk, loss=f["loss"],
                         own_selective_coverage=s["coverage"],
                         meets_final_floors_at_full_coverage=K.meets(dict(precision=f["precision"], npv=npv,
                                                                          effective_recall=f["effective_recall"]),
                                                                     floors),
                         paired_with_native=dict(precision=f["precision"] - native["precision"],
                                                 npv=npv - native["npv"],
                                                 effective_recall=f["effective_recall"] - native["effective_recall"],
                                                 selective_risk=risk - native["selective_risk"]))
    designated = max(eligible, key=lambda c: cells[c]["full"]["f2"])
    return dict(eligible=list(eligible), designated=designated, cells=out)


def _structure(stagewise, arm):
    comp, routes = stagewise["complementarity"], stagewise["routes"]
    dis = comp["stage1_stage3_disagree"]
    rows = sum(r["rows"] for r in routes.values())
    errors = sum(r["stage4"]["fp"] + r["stage4"]["fn"] for r in routes.values())
    dis_errors = dis["rows"] * dis["stage4_error_rate_disagree"]
    t34 = stagewise["transitions"]["stage3->stage4"]
    out = dict(
        disagreement=dict(rows=dis["rows"], share_of_rows=dis["rows"] / rows,
                          error_rate_disagree=dis["stage4_error_rate_disagree"],
                          error_rate_agree=dis["stage4_error_rate_agree"], share_of_errors=dis_errors / errors),
        any_stage_correct=comp["any_stage_correct"], stage4_correct=comp["stage4_correct"],
        error_concentration=stagewise["error_concentration"],
        stage3_to_4=dict(negative_regressions=t34["negative"]["regressions"],
                         negative_recoveries=t34["negative"]["recoveries"],
                         positive_recoveries=t34["positive"]["recoveries"],
                         positive_regressions=t34["positive"]["regressions"]),
        routes={})
    for name, r in routes.items():
        s3, s4, rc = r["stage3"], r["stage4"], r.get("router_call", {})
        out["routes"][name] = dict(
            rows=r["rows"], share_of_rows=r["rows"] / rows, stage4_error_rate=r["stage4_error_rate"],
            stage3_negative_subscriber_rate=s3["fn"] / (s3["fn"] + s3["tn"]),
            stage4_issues_positive=(s4["tp"] + s4["fp"]) / r["rows"],
            router_npv=rc["tn"] / (rc["tn"] + rc["fn"]) if rc.get("tn", 0) + rc.get("fn", 0) else None,
            router_precision=rc["tp"] / (rc["tp"] + rc["fp"]) if rc.get("tp", 0) + rc.get("fp", 0) else None)
    return out


def _router_state(step4a_locks, arm):
    sites = step4a_locks["sites"][arm]
    if arm == "glass":
        kappa = [sites[str(k)]["reliability"]["regions"]["kappa"] for k in range(5)]
        return dict(item="router-state reliability regions (kappa inf = no router-state offset)", kappa=kappa,
                    folds_selected=sum(k != "inf" for k in kappa))
    h3 = [sites[str(k)]["h3"] for k in range(5)]
    return dict(item="H3 screen (E3_router_support)", result=[h["result"] for h in h3],
                activated=[h["activated"] for h in h3], folds_same_sign=[h["folds_same_sign"] for h in h3])


def _referral(policies, native, ids, rows, positives, reference_id):
    out = {}
    base = (native["fp"] + 2 * native["fn"]) / rows
    for pid in (*ids, reference_id):
        m = _f_family_metrics(policies[pid]["pooled"], native, rows, positives)
        rec = policies[pid]["pooled"]
        for x in ("tp", "fp", "fn", "tn"):
            K.require(x not in rec or rec[x] == m[x], f"{pid}: recorded {x}")
        c = {x: m[x] for x in ("tp", "fp", "fn", "tn")}
        ap, an = m["abstained_positive"], m["abstained_negative"]
        loss = K.scenarios(c, ap, an, rows)
        out[pid] = dict(coverage=m["coverage"], enrichment=m["enrichment"]["ratio"],
                        abstained_positive=ap, abstained_negative=an,
                        automatic_loss=m["automatic_loss"], native_loss=base, whole_system=loss,
                        below_native=sum(v < base for v in loss.values()),
                        auto_reject=(c["fp"] + 2 * (c["fn"] + ap)) / rows,
                        auto_accept=(c["fp"] + an + 2 * c["fn"]) / rows)
    return out


def _compute(streams):
    nodes = streams["nodes"]
    kinds = {}
    for v in nodes.values():
        k = kinds.setdefault(v["kind"], dict(nodes=0, seconds=0.))
        k["nodes"] += 1
        k["seconds"] += v["seconds"]
    per_fit = {key: [v["seconds"] / v["solver"]["glass_fits"] for v in nodes.values()
                     if v["kind"] == key and v.get("solver", {}).get("glass_fits")]
               for key in ("glass_router", "glass_crossfit")}
    rf = [v["seconds"] for v in nodes.values() if v["kind"] == "rf_router"]
    xgb = [v["seconds"] for v in nodes.values() if v["kind"] == "xgb_lock"]
    ebm = [v["seconds"] for v in nodes.values() if v["kind"] == "ebm_producer"]
    glass_unit, rf_unit = K.round_up(max(per_fit["glass_router"]), 10.), K.round_up(max(rf), 10.)
    return dict(
        by_kind={k: dict(nodes=v["nodes"], seconds=round(v["seconds"], 3)) for k, v in sorted(kinds.items())},
        glass_two_pass_fit_seconds={k: dict(min=min(v), median=median(v), max=max(v)) for k, v in per_fit.items()},
        rf_router_node_seconds=dict(min=min(rf), max=max(rf)),
        xgb_lock_node_seconds=dict(min=min(xgb), max=max(xgb), fits_per_node=25, per_fit_max=max(xgb) / 25),
        ebm_producer_seconds=dict(min=min(ebm), max=max(ebm)),
        units=dict(glass_two_pass_fit=glass_unit, rf_two_pass_fit=rf_unit, cbc_ceiling_per_fit=14 * 300),
        projections=dict(glass_a0_configuration_median=5 * median(per_fit["glass_router"]),
                         glass_a0_configuration=5 * glass_unit, glass_a0_configuration_with_repeats=10 * glass_unit,
                         opaque_a0_configuration=5 * rf_unit,
                         opaque_b0_configuration=60 * max(xgb) / 25))


def _budget_checks(reg, compute):
    b, u, p = reg["budgets"], compute["units"], compute["projections"]
    first, abl, full, disc = (b["reserved"]["first_evaluation"], b["reserved"]["ablations"],
                              b["reserved"]["full_training"], b["discretionary_per_iteration"])
    checks = {
        "first GLASS-A0 configuration with all repeats fits its reserve":
            first["glass_a0"]["seconds"] >= first["glass_a0"]["two_pass_fits"] * u["glass_two_pass_fit"],
        "both first OPAQUE configurations fit their reserve":
            first["opaque"]["seconds"] >= p["opaque_a0_configuration"] + p["opaque_b0_configuration"],
        "two GLASS ablation configurations fit their reserve":
            abl["glass"]["seconds"] >= abl["glass"]["two_pass_fits"] * u["glass_two_pass_fit"],
        "GLASS full-training fit and repeat fit their reserve":
            full["glass"]["seconds"] >= full["glass"]["two_pass_fits"] * u["glass_two_pass_fit"],
        "two GLASS configurations fit one iteration":
            disc["glass"]["seconds"] >= disc["glass"]["configurations"] * p["glass_a0_configuration"],
        "the starting 2 h GLASS limit cannot hold one configuration at the observed maximum":
            7200 < p["glass_a0_configuration"],
        "one A0 configuration needs more forests than the starting 60": 5 * 37 > 60,
        "RF-type configurations hold one A0 configuration": disc["opaque"]["forests_per_configuration"] >= 5 * 37,
        "reserved GLASS ablations hold GLASS-A0 without LR and without EBM":
            abl["glass"]["configurations"] >= 2 and abl["glass"]["two_pass_fits"] >= 2 * 10,
        "reserved OPAQUE ablations hold both initial prototypes' model ablations":
            abl["opaque"]["forests"] >= 2 * 5 * 37 and abl["opaque"]["boosters"] >= 2 * 2 * 5 * 4
            and abl["opaque"]["seconds"] >= 2 * (p["opaque_a0_configuration"] + p["opaque_b0_configuration"]),
        "reserved full training holds one RF-type and one booster-type OPAQUE fit":
            full["opaque"]["forests"] >= 37 and full["opaque"]["boosters"] >= 2 * 4,
    }
    K.require(all(checks.values()), f"budget checks: {[k for k, v in checks.items() if not v]}")
    return checks


# --------------------------------------------------------------------------- assembly
def derive(reg, inputs) -> dict:
    """The analysis body; ``derived`` holds what the registration must state."""
    ev, locks, h5a, s4l, streams = (inputs[k] for k in ("step5b_evaluation", "step5b_locks", "step5a_handoff",
                                                       "step4a_locks", "step3b_streams"))
    pop = ev["population"]
    rows, positives = pop["rows"], pop["positives"]
    K.require((rows, positives, pop["folds"]) == (reg["populations"]["common_rows"]["rows"],
                                                  reg["populations"]["common_rows"]["positives"],
                                                  reg["populations"]["common_rows"]["folds"]), "common rows")
    arms, derived = {}, dict(floors={}, tolerance={}, reference={}, standalone={})
    for arm in K.ARMS:
        policies = ev["arms"][arm]["policies"]
        nat = policies["native"]["pooled"]
        native = {x: nat[x] for x in ("tp", "fp", "fn", "tn")}
        native.update(precision=nat["precision"], npv=nat["npv"], effective_recall=nat["effective_recall"],
                      selective_risk=nat["selective_risk"])
        cons = _constraints(arm, policies, native, positives)
        floors = cons["final"]
        ref_id = _best(_pooled(policies), floors)
        K.require(ref_id is not None and ref_id.startswith("F."), f"{arm}: reference operating point")
        ref = _f_family_metrics(policies[ref_id]["pooled"], native, rows, positives)
        tol = dict(precision=K.tolerance(floors["precision"], ref["issued_positive"]),
                   npv=K.tolerance(floors["npv"], ref["issued_negative"]))
        systems = ev["systems"][f"corrected.{arm}"]["full_coverage"]
        stand = _standalone(h5a, arm, native, floors)
        arms[arm] = dict(
            native=dict(**native, folds={k: systems["folds"][k] for k in ("precision", "npv", "effective_recall",
                                                                          "selective_risk")}),
            constraints=cons,
            reference=dict(policy=ref_id, metrics=_brief(ref),
                           achievement=K.achievement(ref, floors, tol),
                           disposition=K.constraint_disposition(K.achievement(ref, floors, tol)), tolerance=tol,
                           recall_concession=K.concession(native["tp"], ref["tp"], positives),
                           folds="not recorded for F.grid points; pooled only"),
            fitting_side=_fitting_side(locks, arm, floors),
            standalone=stand,
            structure=_structure(ev["arms"][arm]["stagewise"], arm),
            router_state=_router_state(s4l, arm),
            referral_cost=_referral(policies, native, REFERRAL_POINTS[arm], rows, positives, ref_id))
        derived["floors"][arm] = floors
        derived["tolerance"][arm] = tol
        derived["reference"][arm] = ref_id
        derived["standalone"][arm] = stand["designated"]
    compute = _compute(streams)
    return dict(population=pop, arms=arms, compute=compute, budget_checks=_budget_checks(reg, compute),
                derived=derived)


def check_registration(reg, body) -> list:
    """Refuse any difference between what the registration states and what the PR 47 records give."""
    d, c = body["derived"], reg["constraints"]
    claims = []
    for arm in K.ARMS:
        claims += [
            (f"{arm} floors", c["floors"][arm] == d["floors"][arm]),
            (f"{arm} tolerances", c["outer_achievement"]["tolerance"][arm] == d["tolerance"][arm]),
            (f"{arm} reference operating point",
             reg["references"]["corrected_selective"]["operating_point"][arm] == d["reference"][arm]),
            (f"{arm} standalone designation",
             reg["references"]["standalone"][arm].split(" ")[0] == d["standalone"][arm]),
            (f"{arm} corrected cascade does not close at Commit 1",
             reg["commit1_findings"][arm]["closes_at_commit1"] is False
             and not K.meets(dict(precision=body["arms"][arm]["native"]["precision"],
                                  npv=body["arms"][arm]["native"]["npv"],
                                  effective_recall=body["arms"][arm]["native"]["effective_recall"]),
                             d["floors"][arm])),
        ]
    bad = [name for name, ok in claims if not ok]
    K.require(not bad, f"registration claims differ from the PR 47 records: {bad}")
    return [name for name, _ in claims]


def build(reg) -> dict:
    """Authenticate every promised boundary first, then derive and cross-check."""
    auth = K.authenticate(reg)
    body = derive(reg, auth["parents"])
    body["claims"] = check_registration(reg, body)
    return dict(registration=K.SHA256, zero_fits=True,
                parents={n: reg["parents"]["records"][n]["content_sha256"] for n in reg["parents"]["records"]},
                authenticated=dict(
                    governing=sorted(reg["governing"][n]["path"] for n in reg["governing"] if n != "relation"
                                     and isinstance(reg["governing"][n], dict)),
                    standalone_archives={u: a["sha256"] for u, a in sorted(auth["standalone"].items())},
                    population_archive=auth["population"]["sha256"],
                    step5b_archive=reg["parents"]["row_archives"]["step5b_arrays"]["sha256"]),
                **body)
