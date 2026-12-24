"""What each stored array depends on, and what a model-removal ablation must drop, recompute or may reuse.

Two kinds of dependency are kept apart.

* **Carried predictions** (``families``, ``inputs``). A column is declared with every upstream model whose predictions
  it carries, directly or through a derived term (votes, agreement, terciles, margins, filter codes, fired rules, the
  rows a filter leaves). ``traces.ablation_columns`` then drops every column that carries the removed model, so no
  proxy of it survives. An undeclared array is refused, and so is a PR 47 or PR 48 record that binds arrays and is not
  declared at all.
* **Selection-time influence** (``lineage``). Some objects were *selected* with another model's predictions although
  they never read them as inputs: the Stage 3 design locks, OPAQUE-B0's inherited head parameters, and the corrections'
  configurations. Their scores stay evidence of their own model. The influence is residual: it is declared, sized from
  the records, and can be removed only by deciding that selection again.

``STEPS`` lists, per architecture, every fitted or decided object of one outer fold with what it reads: the three
candidate decision stages and the two corrected four-stage references. ``plan`` and ``reference_plan`` derive from it
what removing a model drops, recomputes and leaves reusable. The ablations themselves belong to Phase 3 (amendment
1.1.0 ``ablations``): nothing here runs, scores or evaluates one."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .. import contract as K
from .. import traces as T

PR47_RUN = "c3_20261211_013655"
STAGE4_RUN, REPLAY_RUN, FIXTURE_RUN = "c4_20261213_152316", "c4_20261213_173854", "c4_20261213_181405"
STANDALONE_RUN, EVALUATION_RUN = "c5_20261214_130252", "c5_20261214_164848"
CURVES_RUN = "c2_20261220_004101"
FOLDS = tuple(range(5))
#: the fifteen producing contexts of the registered excluded-block design: ten score the fitting rows, five the outer
PAIRS = tuple(f"pair_{i}_{j}" for i in FOLDS for j in range(i + 1, 5))
OUTERS = tuple(f"outer_{k}" for k in FOLDS)
STAGE1 = dict(glass="lr", opaque="mlp")
STAGE3 = dict(glass="ebm", opaque="xgb")
LOCK_KIND = dict(glass="ebm_lock", opaque="xgb_lock")
#: The final stage of each arm's corrected four-stage reference (C_ref). It is the only stage that reads the PR 47
#: router: no executed selective policy does.
REFERENCE = dict(glass="glass_formula", opaque="opaque_meta")


def require(ok, message: str) -> None:
    K.require(ok, f"model evidence: {message}")


# =========================================================================== executed policies
@dataclass(frozen=True)
class Policy:
    """One executed selective policy: its architecture, run folder (under ``research_logs/pr48``) and records."""
    arm: str
    architecture: str
    run: str
    locks: str
    outer: Optional[str]
    fits: Tuple[str, ...]
    disposition: str


_CORRECTIONS = "step4a_corrections"
_GLASS_FITS = tuple(f"node_fit_f{k}" for k in FOLDS)
_A0_FITS = tuple(f"node_a0_fit_f{k}" for k in FOLDS)
POLICIES = {
    "GLASS-A0": Policy("glass", "glass_arbiter", "c2_20261220_005121", "a0_locks", "node_outer", _GLASS_FITS,
                       "infeasible (fold 3); reference architecture of the GLASS selective evidence"),
    "G-1": Policy("glass", "glass_arbiter", f"{_CORRECTIONS}/c4_20261223_003417", "g1_locks", "node_g1_outer",
                  _GLASS_FITS, "infeasible_S2"),
    "G-2": Policy("glass", "glass_arbiter", f"{_CORRECTIONS}/iteration2/c4_20261223_123922", "g2_locks", None,
                  _GLASS_FITS, "no_op_S3: never scored on outer rows"),
    "R-1": Policy("glass", "glass_arbiter", f"{_CORRECTIONS}/refinement/c4_20261223_213927", "r1_locks",
                  "node_r1_outer", _GLASS_FITS, "scored diagnostic; not qualified"),
    "OPAQUE-B0": Policy("opaque", "opaque_heads", "c3_20261220_132028", "opaque_b0_locks", "node_b0_outer",
                        tuple(f"node_b0_fit_f{k}" for k in FOLDS), "locked; not qualified"),
    "OPAQUE-A0": Policy("opaque", "opaque_forest", "c3_20261220_132028", "opaque_a0_locks", "node_a0_outer", _A0_FITS,
                        "locked; not qualified"),
    "A0-L": Policy("opaque", "opaque_forest", f"{_CORRECTIONS}/c4_20261223_005925", "a0l_locks", "node_a0l_outer",
                   _A0_FITS, "infeasible_S2"),
}


# =========================================================================== what each stored array carries
def _scored(arm: str) -> Dict[str, str]:
    """The columns one scoring pass of an arm's three producers writes (PR 47 ``streams.REQUEST_COLUMNS``)."""
    return {r"rows|refused_rows": "", r"stage1_(proba|flag)": STAGE1[arm],
            r"stage2_(pred|confidence|decision)": "router", r"stage3_(raw|calibrated|flag|margin)": STAGE3[arm]}


def _request(arm: str) -> Dict[str, str]:
    """A sealed request: the scored columns and the two router columns the seal derives (``streams.DERIVED``)."""
    return {**_scored(arm), r"router_(base_rate|score)": "router"}


def _every(arm: str) -> str:
    return f"{STAGE1[arm]} {STAGE3[arm]} router"


def _pr47(arm: str) -> List[Tuple[Tuple[str, str], str, Dict[str, str]]]:
    """(record, name prefix, columns) of the corrected four-stage cascade. The matched cuts of the Stage 3 control
    (B), of the score-only fusion (F) and of the Step 5B member controls reach the four-stage reference's fitting
    recall, so every decision made with them carries all three voters, although their scores carry one model."""
    s1, s3, every = STAGE1[arm], STAGE3[arm], _every(arm)
    crossfit = dict(glass="glass_crossfit", opaque="rf_crossfit")[arm]
    replay = {**_request(arm), r"refused|features[123]|history[123]|fallback[123]": "",
              r"R\..+|action|policy\..+|B\.(decision|confidence)": every, r"B\.score": s3}
    replay.update({r"ebm_terms": "ebm", r"formula_terms": every, r"rule": "router"} if arm == "glass" else
                  {r"meta": every, r"rf_p[12]": "router"})
    return [
        ((PR47_RUN, "step3b_streams"), rf"request/(?:pair_\d_\d|outer_\d)\.{arm}\.score_b\d/", _request(arm)),
        ((PR47_RUN, "step3b_streams"), rf"full/{arm}/", _scored(arm)),
        ((PR47_RUN, "step3b_streams"), rf"oof/\w+\.{s1}/", {r"rows": "", r"oof_(proba|flag)": s1}),
        ((PR47_RUN, "step3b_streams"), rf"oof/\w+\.{crossfit}/", {r"rows|fold": "",
                                                                  r"pred|confidence|decision|deferred": "router"}),
        ((PR47_RUN, "step3b_streams"), rf"oof/\w+\.{LOCK_KIND[arm]}/", {r"rows|tune_fold": "", r"raw": s3}),
        ((STAGE4_RUN, "step4a_locks"), rf"{arm}\.\d\.", {r"(R\.inner|lineage\.inner\d|oof\.\w+)\..+": every}),
        ((REPLAY_RUN, "step4b_locks"), rf"{arm}\.\d\.", {r"(R\.inner|lineage\.inner\d|oof\.\w+)\..+": every}),
        ((STAGE4_RUN, "step4a_scores"), rf"{arm}\.",
         {r"rows|fold": "", r"p1": s1, r"route": "router", r"B\.score|F\.(eta|native)": s3,
          r"B\.(decision|confidence)|F\.(matched|confidence)|(R|C|est|policy)\..+": every}),
        ((REPLAY_RUN, "step4b_outer"), rf"{arm}\.fold\d\.", replay),
        ((FIXTURE_RUN, "step4br_replay"), rf"{arm}\.", replay),
        ((EVALUATION_RUN, "step5b_evaluation"), rf"{arm}\.",
         {r"names\..+": "", r"route": "router", r"(member|control|actions|counts|conf|curve)\..+|native|score": every}),
    ]


def _standalone(arm: str) -> List[Tuple[Tuple[str, str], str, Dict[str, str]]]:
    """The standalone cells of the arm's Stage 1 and Stage 3 families (PR 47 Step 5A), on original and on engineered
    features. Separate fits, never a candidate input; each one is declared as a proxy of its own family."""
    out = []
    for model in (STAGE1[arm], STAGE3[arm]):
        for cell in (f"{model}_original", f"{model}_engineered"):
            for k in FOLDS:
                out += [((STANDALONE_RUN, f"step5a_f{k}_{cell}"), "",
                         {r"rows": "", r"raw|score|probability|confidence|full|review|action": model}),
                        ((STANDALONE_RUN, f"step5a_f{k}_{cell}_lock"), "", {r"rows|inner": "", r"raw": model})]
            out.append(((STANDALONE_RUN, f"step5a_pooled_{cell}"), "", {r"diagnostic_probability": model}))
    return out


def _selective(arm: str, architecture: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """(fit node columns, outer node columns) of an executed selective policy. The rows of a GLASS fit node are the
    rows the EBM filter leaves, so their membership already carries the EBM."""
    s1, s3 = STAGE1[arm], STAGE3[arm]
    both = f"{s1} {s3}"
    if architecture == "glass_arbiter":
        return ({r"rows": "ebm", r"path|gates\.pass[12]\..+": both},
                {r"rows|fold|trace\.router_bits": "", r"action\.filter": "ebm", r"trace\.lr_(p|flag)": "lr",
                 r"trace\.ebm_(p|flag)|trace\.filter_code|trace\.remainder": "ebm",
                 r"action\.(filter\+pass1|filter\+pass1\+pass2|locked)|trace\.(predicate_bits|pass[12]_(hits|first)"
                 r"|path|action|reason)": both})
    fit = {r"rows": "", (r"oof\.(positive|negative)" if architecture == "opaque_heads" else
                         r"p1|p2|path|remainder|bands\.pass[12]\..+"): both}
    outer = {r"rows|fold": "", r"trace\.s1": "mlp", r"trace\.s3": "xgb",
             r"action\..+|trace\.(hp|hn|eligible_(positive|negative)|state|p1|p2|path|action|reason)": both}
    return fit, outer


def _comparators(arm: str) -> Dict[str, str]:
    """Registry arrays of the arm's fitting-locked comparators. The standalone model (C_std) is a separate fit of the
    Stage 3 family on the same features: never a candidate input, and a proxy of the arm's Stage 3 model."""
    return {r"C_(ref|std)\.f\d\.rows": "", r"C_ref\.f\d\.(action|native|conf\.\w+)": _every(arm),
            r"C_std\.f\d\.(action|native|conf\.own)": STAGE3[arm]}


def families() -> List[Dict[str, Any]]:
    """Every array family: arm, the tracked record that binds it, the name prefix it covers and its columns."""
    out = []
    for arm in ("glass", "opaque"):
        for (run, record), prefix, columns in (*_pr47(arm), *_standalone(arm)):
            out.append(dict(name=f"PR 47 {record} [{prefix}]", arm=arm, record=f"pr47/{run}/{record}", prefix=prefix,
                            columns=columns))
        s3, every = STAGE3[arm], _every(arm)
        out.append(dict(name=f"comparator curves [{arm}]", arm=arm, record=f"pr48/{CURVES_RUN}/node_comparator_curves",
                        prefix=rf"{arm}\.", columns={r"native|conf\..+|(margin|reliability)\.(cuts|counts)": every,
                                                     r"standalone\..+": s3}))
        out.append(dict(name=f"comparator locks [{arm}]", arm=arm, record=f"pr48/step4a_registry/"
                        f"{'0003' if arm == 'glass' else '0005'}_comparator_locks__{arm}", prefix="",
                        columns=_comparators(arm)))
        released = {r"C_ref\.action": every, **({r"C_std\.action": s3} if arm == "opaque" else {})}  # GLASS has no C_std
        out.append(dict(name=f"comparator release [{arm}]", arm=arm, record="pr48/step4a_registry/"
                        "0008_comparator_release", prefix=rf"{arm}\.", columns=released))
    shared = {r"rows|fold|y": ""}
    out.append(dict(name="comparator curves [rows]", arm="glass", record=f"pr48/{CURVES_RUN}/node_comparator_curves",
                    prefix=r"(?=(?:rows|fold|y)$)", columns=shared))
    out.append(dict(name="comparator release [rows]", arm="glass", record="pr48/step4a_registry/"
                    "0008_comparator_release", prefix=r"(?=(?:rows|fold)$)", columns=shared))
    out.append(dict(name="PR 47 step5b_evaluation [rows]", arm="glass", record=f"pr47/{EVALUATION_RUN}/step5b_evaluation",
                    prefix=r"(?=(?:rows|fold|y)$)", columns=shared))
    out.append(dict(name="PR 47 step5a_population", arm="glass", record=f"pr47/{STANDALONE_RUN}/step5a_population",
                    prefix="", columns={r"rows|fold|y|day|eligible": ""}))
    for seq, name, arm, architecture in ((10, "screens__glass_a0", "glass", "glass_arbiter"),
                                         (11, "screens__opaque_b0", "opaque", "opaque_heads"),
                                         (12, "screens__opaque_a0", "opaque", "opaque_forest")):
        out.append(dict(name=f"screens [{name}]", arm=arm, record=f"pr48/step4a_registry/{seq:04d}_{name}", prefix="",
                        columns={r"f\d\.rows": "", r"f\d\.(action|band)": f"{STAGE1[arm]} {STAGE3[arm]}"}))
    for name, p in POLICIES.items():
        fit, outer = _selective(p.arm, p.architecture)
        for node in p.fits:
            out.append(dict(name=f"{name} {node}", arm=p.arm, record=f"pr48/{p.run}/{node}", prefix="", columns=fit))
        if p.outer:
            out.append(dict(name=f"{name} {p.outer}", arm=p.arm, record=f"pr48/{p.run}/{p.outer}", prefix="",
                            columns=outer))
    for record, name in (("step4a_registry/0015_iteration_outcome__glass_iteration1", "G-1"),
                         ("step4a_registry/0016_iteration_outcome__opaque_iteration1", "A0-L"),
                         ("step4a_refinement/0003_refinement_outcome", "R-1")):
        p = POLICIES[name]
        out.append(dict(name=f"{name} sealed outcome", arm=p.arm, record=f"pr48/{record}", prefix="",
                        columns=_selective(p.arm, p.architecture)[1]))
    return out


def tracked_arrays(record: str) -> Dict[str, List[int]]:
    """The arrays (name -> shape) a tracked record binds: a node receipt's streams or an archive manifest."""
    path = K.BANK / "research_logs" / f"{record}.json"
    require(path.is_file(), f"{record}: the tracked record is missing")
    body = json.loads(path.read_text(encoding="utf-8"))
    if "streams" in body and "outputs" in body:
        return {k: v["shape"] for k, v in body["streams"].items()}
    found: Dict[str, List[int]] = {}

    def walk(o):
        if isinstance(o, dict):
            a = o.get("arrays")
            if isinstance(a, dict) and "file" in o and all(isinstance(v, dict) and "sha256" in v for v in a.values()):
                for k, v in a.items():
                    require(k not in found, f"{record}: {k} is bound twice")
                    found[k] = v.get("shape")
                return
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(body)
    return found


def visible_records(suffix: str = ".json") -> List[str]:
    """Every PR 47 and PR 48 file with that suffix that Git sees (tracked, or new and not ignored): its path below
    ``research_logs`` without the suffix."""
    import subprocess
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "pr47", "pr48"],
                         cwd=str(K.BANK / "research_logs"), capture_output=True)
    require(out.returncode == 0, "git cannot list the records: " + out.stderr.decode("utf-8", "replace").strip()[:200])
    return sorted({n[:-len(suffix)] for n in out.stdout.decode("utf-8").split("\0") if n.endswith(suffix)})


def declare(names: Iterable[str], columns: Mapping[str, str], where: str) -> Dict[str, Tuple[str, ...]]:
    """The declared dependencies of each name; a name that matches no pattern, or two, is refused."""
    out = {}
    for n in names:
        hit = [v for p, v in columns.items() if re.fullmatch(p, n)]
        require(len(hit) == 1, f"{where}: {n} matches {len(hit)} declarations (an array must match exactly one)")
        out[n] = tuple(hit[0].split())
    return out


def check_arrays() -> Dict[str, Any]:
    """Every array a PR 47 or PR 48 record binds has exactly one declaration, and every declaration covers an array."""
    covered: Dict[str, set] = {}
    summary = []
    for f in families():
        arrays = tracked_arrays(f["record"])
        prefix = re.compile(f["prefix"])
        mine = {n: n[prefix.match(n).end():] for n in arrays if prefix.match(n)}
        require(mine, f"{f['name']}: no array of the record matches the prefix")
        deps = declare(set(mine.values()), f["columns"], f["name"])
        T.dependencies(deps, f["arm"])                                  # the sealed schema check refuses unknown models
        unused = [p for p in f["columns"] if not any(re.fullmatch(p, c) for c in deps)]
        require(not unused, f"{f['name']}: declarations of arrays that do not exist: {unused}")
        seen = covered.setdefault(f["record"], set())
        require(not seen & set(mine), f"{f['name']}: arrays declared twice: {sorted(seen & set(mine))[:3]}")
        seen |= set(mine)
        summary.append(dict(name=f["name"], arm=f["arm"], arrays=len(mine), columns=len(deps)))
    missing = {r: sorted(set(tracked_arrays(r)) - s) for r, s in covered.items()}
    missing = {r: v for r, v in missing.items() if v}
    require(not missing, f"undeclared arrays: { {r: v[:3] for r, v in missing.items()} }")
    listed = visible_records()
    stray = [r for r in listed if r not in covered and tracked_arrays(r)]
    require(not stray, f"records that bind arrays and are not declared: {stray[:5]}")
    require(set(covered) <= set(listed), f"declared records Git does not see: {sorted(set(covered) - set(listed))[:3]}")
    return dict(families=summary, records=len(covered), arrays=sum(len(s) for s in covered.values()), scanned=len(listed))


# =========================================================================== what a refitted candidate reads
def _bins() -> Dict[str, str]:
    from shared.stage2.binning import RF_FEATURES_BINARY
    return {b: "" for b in RF_FEATURES_BINARY}


def inputs(architecture: str) -> Dict[str, Tuple[str, ...]]:
    """Every input column of an architecture's decision stage with the models it carries. The 29 router bins are
    as-of functions of a row's features and its pool's history: they carry no model."""
    if architecture == "glass_arbiter":
        d = {"stage3_proba (certainty filter)": "ebm", **_bins(), **{f"lrprob_{t}": "lr" for t in ("low", "mid", "high")},
             **{f"ebmprob_{t}": "ebm" for t in ("low", "mid", "high")}, "lr_vote": "lr", "disagree": "lr ebm"}
    elif architecture == "opaque_heads":
        d = {"stage1_proba": "mlp", "stage3_proba": "xgb"}
    elif architecture == "opaque_forest":
        d = {**_bins(), **{f"mlp_gt_b{i}": "mlp" for i in range(1, 10)}, **{f"xgb_gt_b{i}": "xgb" for i in range(1, 10)},
             "mlp_vote": "mlp", "xgb_vote": "xgb", "disagree": "mlp xgb"}
    elif architecture == "glass_formula":
        d = {"stage1_proba": "lr", "stage3_proba": "ebm", "router_score": "router", "route": "router",
             "router_base_rate": "router"}
    elif architecture == "opaque_meta":
        d = {"stage1_proba": "mlp", "stage2_proba": "router", "stage2_pass1": "router", "stage2_pass2": "router",
             "stage2_abstain": "router", "stage3_proba": "xgb"}
    else:
        raise K.ContractError(f"model evidence: unknown architecture {architecture!r}")
    return {c: tuple(v.split()) for c, v in d.items()}


def check_inputs() -> Dict[str, int]:
    """The declared inputs are exactly the columns the sealed implementations read."""
    from .. import glass_a0 as A
    from .. import opaque as O
    from feature_research.stage4_nested import STAGE4_FEATURES
    from shared.stage2.binning import RF_FEATURES_BINARY
    want = dict(glass_arbiter=["stage3_proba (certainty filter)", *A.PREDICATES], opaque_heads=list(O.SCORES),
                opaque_forest=[*RF_FEATURES_BINARY, *O.score_predicate_names()], opaque_meta=list(STAGE4_FEATURES))
    for a, cols in want.items():
        require(list(inputs(a)) == cols, f"{a}: declared inputs differ from the implementation's columns")
    return {a: len(c) for a, c in want.items()}


# =========================================================================== fitted and decided objects of one fold
@dataclass(frozen=True)
class Step:
    """One object of an outer fold: ``reads`` the models whose scores enter it directly, ``after`` the objects it is
    built from, ``fits`` the estimators or solver fits it costs."""
    name: str
    kind: str                                            # sealed, derived, population, partition, fit or decision
    reads: Tuple[str, ...] = ()
    after: Tuple[str, ...] = ()
    fits: str = ""


STEPS: Dict[str, Tuple[Step, ...]] = {
    "glass_arbiter": (
        Step("lr_scores", "sealed", ("lr",)),
        Step("ebm_scores", "sealed", ("ebm",)),
        Step("router_bins", "sealed"),
        Step("certainty_filter", "decision", ("ebm",), ("ebm_scores",)),
        Step("remainder", "population", (), ("certainty_filter",)),
        Step("inner_plan", "partition", (), ("remainder",)),
        Step("label_excluded_bins", "derived", (), ("inner_plan", "router_bins")),
        Step("lr_tercile_edges", "derived", ("lr",), ("lr_scores", "remainder")),
        Step("ebm_tercile_edges", "derived", ("ebm",), ("ebm_scores", "remainder")),
        Step("score_predicates", "derived", ("lr", "ebm"), ("lr_scores", "ebm_scores", "lr_tercile_edges",
                                                           "ebm_tercile_edges")),
        Step("rule_search_ordering", "fit", (), ("score_predicates", "router_bins", "remainder"),
             "fold and nested ranking forests (training-time guidance)"),
        Step("pass1_rules", "fit", (), ("score_predicates", "router_bins", "remainder", "rule_search_ordering"),
             "part of the two-pass fit"),
        Step("pass2_population", "population", (), ("score_predicates", "label_excluded_bins", "inner_plan",
                                                    "rule_search_ordering"), "five inner Pass 1 fits"),
        Step("pass2_rules", "fit", (), ("pass2_population", "score_predicates", "router_bins", "rule_search_ordering"),
             "part of the two-pass fit"),
        Step("fold_lock", "decision", (), ("certainty_filter", "pass1_rules", "pass2_rules")),
        Step("outer_actions", "decision", (), ("fold_lock", "score_predicates", "router_bins")),
    ),
    "opaque_heads": (
        Step("mlp_scores", "sealed", ("mlp",)),
        Step("xgb_scores", "sealed", ("xgb",)),
        Step("inner_plan", "partition"),
        Step("head_parameters", "sealed"),
        Step("head_inputs", "derived", ("mlp", "xgb"), ("mlp_scores", "xgb_scores")),
        Step("inner_out_of_fold_heads", "fit", (), ("head_inputs", "head_parameters", "inner_plan"), "6 boosters"),
        Step("deployment_heads", "fit", (), ("head_inputs", "head_parameters"), "2 boosters"),
        Step("joint_lock", "decision", (), ("inner_out_of_fold_heads",)),
        Step("outer_actions", "decision", (), ("deployment_heads", "joint_lock")),
    ),
    "opaque_forest": (
        Step("mlp_scores", "sealed", ("mlp",)),
        Step("xgb_scores", "sealed", ("xgb",)),
        Step("router_bins", "sealed"),
        Step("forest_partitions", "partition"),
        Step("label_excluded_bins", "derived", (), ("forest_partitions", "router_bins")),
        Step("mlp_band_edges", "derived", ("mlp",), ("mlp_scores",)),
        Step("xgb_band_edges", "derived", ("xgb",), ("xgb_scores",)),
        Step("score_predicates", "derived", ("mlp", "xgb"), ("mlp_scores", "xgb_scores", "mlp_band_edges",
                                                            "xgb_band_edges")),
        Step("pass1_forests", "fit", (), ("score_predicates", "label_excluded_bins", "router_bins",
                                          "forest_partitions"), "5 out-of-fold, 25 nested eligibility, 1 deployment"),
        Step("pass2_population", "population", (), ("pass1_forests",)),
        Step("pass2_forests", "fit", (), ("pass2_population", "score_predicates", "label_excluded_bins", "router_bins"),
             "5 out-of-fold, 1 deployment"),
        Step("fold_lock", "decision", (), ("pass1_forests", "pass2_forests")),
        Step("outer_actions", "decision", (), ("fold_lock", "score_predicates", "router_bins")),
    ),
    "glass_formula": (
        Step("lr_scores", "sealed", ("lr",)),
        Step("ebm_scores", "sealed", ("ebm",)),
        Step("router_state", "sealed", ("router",)),
        Step("inner_plan", "partition"),
        Step("voter_weights", "decision", ("lr", "ebm", "router"), ("lr_scores", "ebm_scores", "router_state", "inner_plan")),
        Step("confidence_cuts", "decision", (), ("voter_weights",)),
        Step("outer_actions", "decision", (), ("voter_weights", "confidence_cuts")),
    ),
    "opaque_meta": (
        Step("mlp_scores", "sealed", ("mlp",)),
        Step("xgb_scores", "sealed", ("xgb",)),
        Step("router_state", "sealed", ("router",)),
        Step("inner_plan", "partition"),
        Step("meta_inputs", "derived", ("mlp", "xgb", "router"), ("mlp_scores", "xgb_scores", "router_state")),
        Step("proposal_search", "fit", (), ("meta_inputs", "inner_plan"), "36 boosters"),
        Step("meta_classifier", "fit", (), ("proposal_search", "meta_inputs"), "1 booster"),
        Step("confidence_cuts", "decision", (), ("proposal_search",)),
        Step("outer_actions", "decision", (), ("meta_classifier", "confidence_cuts")),
    ),
}
#: What the removal of a component of the decision stage itself needs: nothing. The nested candidates are stored.
NESTED = {
    "glass_arbiter": dict(symbolic_pass2="action.filter+pass1", symbolic_arbiter="action.filter"),
    "opaque_heads": dict(negative_head="action.positive_head", positive_head="action.negative_head"),
    "opaque_forest": dict(pass2="action.pass1", pass1="action.pass2"),
}


def propagate(architecture: str, removed: str) -> Dict[str, List[str]]:
    """Each object of the fold after one model is removed: ``dropped`` (it only expressed the removed model),
    ``recomputed`` (it read the model, or anything upstream of it changed) or ``reused``."""
    steps = STEPS[architecture]
    models = {m for s in steps for m in s.reads}
    require(removed in models, f"{removed} is not read by {architecture}")
    state: Dict[str, str] = {}
    for s in steps:
        require(all(a in state for a in s.after), f"{architecture}: {s.name} is listed before what it is built from")
        if s.reads and set(s.reads) == {removed}:
            state[s.name] = "dropped"
        elif removed in s.reads or any(state[a] != "reused" for a in s.after):
            state[s.name] = "recomputed"
        else:
            state[s.name] = "reused"
    return {v: [n for n, k in state.items() if k == v] for v in ("dropped", "recomputed", "reused")}


# =========================================================================== selection-time influence
def _seal() -> Dict[str, Any]:
    from corrected_stage4 import step4a as S
    from feature_research import research_records as records
    rec = records.read_run_record(PR47_RUN, "step3b_streams", root=S.default_root())
    require(S.SEAL["run_id"] == PR47_RUN and rec["content_sha256"] == S.SEAL["content_sha256"],
            "the PR 47 stream seal is not the accepted one")
    return rec


def design_locks(seal: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The realized Stage 3 selections of the fifteen producing contexts. Each selection read Stage 1 flags and the
    router's out-of-fit abstentions on the pool (``corrected_cascade.stage3.selection_rows``)."""
    seal = seal or _seal()
    out = {}
    for arm in ("glass", "opaque"):
        locks = {c: seal["nodes"][f"{c}.{LOCK_KIND[arm]}"]["lock"]["lock"] for c in (*PAIRS, *OUTERS)}
        values = sorted(set(locks.values()))
        common = max(values, key=lambda v: sum(x == v for x in locks.values()))
        odd = sorted(c for c, v in locks.items() if v != common)
        rows = {r: s["rows"] for r, s in seal["streams"].items() if s.get("arm") == arm and s["context"] in odd}
        out[arm] = dict(common=common, contexts=len(locks), exceptions={c: locks[c] for c in odd}, affected_rows=rows,
                        reads=[STAGE1[arm], "router"])
    return out


def lineage(seal: Optional[Mapping[str, Any]] = None) -> Dict[str, List[Dict[str, Any]]]:
    """Influence that removing a model's scores does not remove, with its size and what would remove it."""
    locks = design_locks(seal)
    g, o = locks["glass"], locks["opaque"]
    chosen = dict(object="Configurations of the corrections ({})", reach={},
                  realized="registered after the full candidate's results were known",
                  remove="keep the configuration for both sides and disclose that it was chosen for the full candidate, or "
                         "give the reduced candidate the same fitting-side search")
    return dict(
        glass=[dict(
            object="Stage 3 interaction lock of every EBM producer", selected_with=g["reads"],
            realized=f"{g['common']} in {g['contexts'] - len(g['exceptions'])} of {g['contexts']} contexts; "
                     + "; ".join(f"{v} in {c}" for c, v in g["exceptions"].items()),
            reach=g["affected_rows"],
            remove="decide the design without LR or router evidence. The lock nodes keep the out-of-fold streams of all "
                   "three designs, so the decision costs no fit; each context whose design changes needs one EBM fit"),
            dict(chosen, object=chosen["object"].format("G-1, G-2, R-1"), selected_with=["lr", "ebm"],
                 realized=chosen["realized"] + "; R-1's values come from a fitting-side frontier that used both models' "
                                               "predicates")],
        opaque=[dict(
            object="Stage 3 weighting lock of every XGBoost producer", selected_with=o["reads"],
            realized=f"{o['common']} in {o['contexts'] - len(o['exceptions'])} of {o['contexts']} contexts",
            reach=o["affected_rows"],
            remove="nothing to refit while the default (balanced) is kept: every context already holds it"),
            dict(object="OPAQUE-B0 head parameters (the fold's PR 47 Meta-XGBoost proposal, 1 of 12)",
                 selected_with=["mlp", "xgb", "router"], reach={},
                 realized="proposals " + ", ".join(str(w) for w in head_proposals()) + " in folds 0-4",
                 remove="hold them fixed and disclose the choice. Selecting again costs 36 boosters per fold, 180 in all, "
                        "beyond the reserved 120"),
            dict(chosen, object=chosen["object"].format("A0-L"), selected_with=["mlp", "xgb"])])


def head_proposals() -> List[int]:
    """The registered Meta-XGBoost proposal each OPAQUE-B0 fold inherited, from its tracked fit receipts."""
    p = POLICIES["OPAQUE-B0"]
    return [int(json.loads((K.ROOT / p.run / f"{n}.json").read_text(encoding="utf-8"))["record"]["winner"]) for n in p.fits]


#: One as-of rate (weekday x month) that Stage 1 and Stage 3 read under two names.
SAME_RATE = dict(stage1="subscribe_rate_by_dow_month_past", stage3="dow_month_encoded_past")


def shared_features() -> Dict[str, Any]:
    """Information several models read (corrected schemas). Removing a model removes its predictions, never this: the
    seven Stage 2 sources below reach a decision stage through the router bins whether or not Stage 3 is removed."""
    from shared.features.schemas import STAGE1_FEATURES, STAGE2_SOURCES, STAGE3_FEATURES
    require(SAME_RATE["stage1"] in STAGE1_FEATURES and SAME_RATE["stage3"] in STAGE3_FEATURES,
            "the weekday x month rate is not a feature of both stages")
    return dict(stage1_and_stage3=dict(SAME_RATE), stage2_and_stage3=[c for c in STAGE2_SOURCES if c in STAGE3_FEATURES],
                stage2_only=[c for c in STAGE2_SOURCES if c not in STAGE3_FEATURES])


# =========================================================================== the plan of a Phase 3 ablation
#: Estimators of one refitted configuration (five folds; GLASS counts its conditional reproduction repeats).
UNITS = {"glass_arbiter": dict(two_pass_fits=10), "opaque_heads": dict(boosters=40), "opaque_forest": dict(forests=185)}
#: The same for a corrected reference, which no reserve covers (the formula only recomputes voter cuts and weights).
REFERENCE_UNITS = {"glass_formula": dict(estimator_fits=0), "opaque_meta": dict(boosters=185)}


def reserve() -> Dict[str, Any]:
    """The decision contract's unspent ablation reserve. It covers two configurations (one per removed model) of each
    initial prototype and names no correction or refinement."""
    body = K.registration()["budgets"]["reserved"]["ablations"]
    for architecture, unit in UNITS.items():
        for name, count in unit.items():
            held = body["glass" if architecture == "glass_arbiter" else "opaque"][name]
            require(2 * count <= held, f"{architecture}: two configurations exceed the reserved {held} {name}")
    return body


def fold_states(policy: str) -> Dict[str, str]:
    """Each outer fold's fitting lock of an executed policy, from its tracked lock record."""
    p = POLICIES[policy]
    rec = json.loads((K.ROOT / p.run / f"{p.locks}.json").read_text(encoding="utf-8"))
    return {k: v["status"] for k, v in rec["folds"].items()}


def plan(policy: str, removed: str) -> Dict[str, Any]:
    """What an ablation of ``removed`` from an executed policy drops, recomputes and may reuse, and whether the
    registered endpoint (A_model: coverage at the constraint-locked operating point) is defined for the policy."""
    p = POLICIES[policy]
    require(removed in T.UPSTREAM[p.arm], f"{removed} is not an upstream model of {policy}")
    cols = T.ablation_columns(inputs(p.architecture), p.arm, removed)
    objects = propagate(p.architecture, removed)
    states = fold_states(policy)
    unlocked = sorted(k for k, v in states.items() if v != "locked")
    return dict(policy=policy, removed=removed, inputs_dropped=cols["removed"], inputs_kept=len(cols["kept"]), **objects,
                per_configuration=UNITS[p.architecture],
                endpoint=dict(name="A_model", defined=not unlocked, folds_without_lock=unlocked))


def reference_plan(arm: str, removed: str) -> Dict[str, Any]:
    """The same for the arm's corrected four-stage reference, the only system that reads the PR 47 router. The contract
    registers no such contrast (``R_route`` applies to GLASS-B and OPAQUE-C, which were never opened)."""
    architecture = REFERENCE[arm]
    cols = T.ablation_columns(inputs(architecture), arm, removed)
    return dict(policy=f"C_ref [{arm}]", removed=removed, inputs_dropped=cols["removed"], inputs_kept=len(cols["kept"]),
                **propagate(architecture, removed), per_configuration=REFERENCE_UNITS[architecture],
                endpoint=dict(name=None, defined=False, reason="no registered contrast removes a reference's model"))


def rule_models(policy: str) -> Dict[str, Any]:
    """Which models the selected rules of a GLASS policy name in their conditions, per pass (fitting locks; a
    description of the rules, not of their value)."""
    p = POLICIES[policy]
    require(p.architecture == "glass_arbiter", f"{policy} selects no symbolic rule")
    carried = inputs(p.architecture)
    rec = json.loads((K.ROOT / p.run / f"{p.locks}.json").read_text(encoding="utf-8"))
    out = {q: dict(rules=0, lr=0, ebm=0, bins_only=0) for q in ("pass1", "pass2")}
    for fold in rec["folds"].values():
        for q in out:
            for r in fold["rules"][q]:
                deps = {m for f, _ in r["conditions"] for m in carried[f]}
                out[q]["rules"] += 1
                out[q]["lr"] += "lr" in deps
                out[q]["ebm"] += "ebm" in deps
                out[q]["bins_only"] += not deps
    return out


def summary() -> Dict[str, Any]:
    """The whole map, authenticated against the tracked records and the sealed implementations (read-only, no fits)."""
    arrays = check_arrays()
    n_inputs = check_inputs()
    seal = _seal()
    plans = [plan(name, m) for name, p in POLICIES.items() for m in T.UPSTREAM[p.arm]]
    references = [reference_plan(arm, m) for arm in REFERENCE for m in (*T.UPSTREAM[arm], "router")]
    return dict(kind="pr48_step4b_dependency_map", fits=0, arrays=arrays, inputs=n_inputs, plans=plans,
                references=references, reserve=reserve(),
                nested=NESTED, lineage=lineage(seal), design_locks=design_locks(seal), shared_features=shared_features(),
                rules={n: rule_models(n) for n, p in POLICIES.items() if p.architecture == "glass_arbiter"},
                boundary="ablations, routing-evidence contrasts and any contribution claim belong to Phase 3 "
                         "(amendment 1.1.0 ablations); this map runs none")
