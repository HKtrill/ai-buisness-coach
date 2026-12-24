# PR 48 Step 4A — Stage 2 configuration inventory (read-only)

**Role.** Planning evidence for Phase 3. It is a record of which Stage 2 settings have been varied, which have stayed fixed and which do nothing, compiled from code and tracked records at `bd11513`. Nothing was fitted, tuned or evaluated to produce it. It does not claim that any change would help: the existing evidence against several forms of router contribution is listed beside each opportunity. Paths are relative to `prototype/bank_pipeline`. [Back to the PR 48 log](../README.md#commit-4-step-4a--planning-investigation)

## 1. Configuration surfaces

| Surface | Where | Status |
|---|---|---|
| `GlassRouterConfig` (40 fields, including `contract_provenance`) | `glass_pipeline/glass_router/core/config.py` | Experiment parameters of the GLASS Router |
| Frozen GLASS profile `pr37-glass-router-primary` 1.0.0 | `glass_pipeline/glass_router/profiles/glass_router_primary_v1.json` | Arm-internal gates, counts, novelty, complexity, diversity and the RF ranker; frozen before any corrected PR 38 result |
| Shared Stage 2 contract `pr37-stage2-primary` | `shared/stage2/contracts/stage2_primary_v1.json` | Union obligations for both routers (Pass 1 NPV, leakage, supports; Pass 2 precision) |
| PR 47 GLASS amendment `pr47-step2b-glass-pass1-cardinality` 1.0.0 | `research_logs/pr47/step2b_glass_amendment_v1.json`; `corrected_cascade/amendment.py` | One bounded change for every corrected GLASS fit |
| GLASS-A0 arbiter configuration | `selective_cascade/glass_a0.py` (`arbiter_config`) | The amended primary with the A0 union floors |
| Frozen RF router profile `pr37-rf-router-primary` | `blackbox_pipeline/profiles/rf_router_primary_v1.json` | OPAQUE router structure and forest parameters |
| OPAQUE-A0 constraints | PR 48 Step 3A registration (README, *OPAQUE-A0*) | Final-stage RF arbiter floors and inherited constraints |
| Hard-coded constants | `rule_generator/rule_generator.py`, `ilp_rule_selector/*.py`, `core/segment_builder.py` | Not exposed as configuration |
| Notebook presets | `glass_pipeline/glass_cascade.ipynb`, Cell 13 (`legacy`, `recommended`) | Legacy pathway only (`%%legacy_stage2`, `RUN_LEGACY_STAGE2`) |

## 2. GLASS Router parameters by lineage

"Legacy" is the notebook's `legacy` preset behind the historical artifacts. "Primary" is the PR 38 primary (frozen profile plus contract). "PR 47" is the corrected cascade. "A0" is PR 48's arbiter on the EBM filter's remainder.

| Parameter | Legacy | Primary | PR 47 | A0 | Status |
|---|---|---|---|---|---|
| `min_support_pass1` / `min_support_pass2` (per rule) | 120 / 25 | same | same | same | Fixed (hand-set, PRs 33–36) |
| `max_leakage_rate_depth2`, `max_leakage_fraction_depth2` | .90 / .90 | same | same | same | Fixed; documented as effectively off |
| `min_pass1_rules` / `max_pass1_rules` | 2 / 8 | 2 / 8 | **1** / 8 | 1 / 8 | Varied once (PR 47 amendment, for feasibility) |
| `min_precision_not_subscribe` (per-rule NPV) | .93 | same | same | same | Fixed |
| `max_subscriber_leakage_rate` / `_absolute` (per rule) | .05 / 800 | same | same | same | Fixed; the profile notes it can narrow the candidate pool |
| `min_pass2_rules` / `max_pass2_rules` | 2 / 8 | same | same | same | Fixed |
| `min_precision_subscribe` (per rule) | .20 | same | same | same | Fixed |
| `min_recall_subscribe` / `max_recall_subscribe` | .01 / .35 | same | same | same, rescaled to the OOF remainder | Fixed |
| `min_novelty_ratio_pass1` / `_pass2`; `enable_novelty_constraints` | .20 / .25; on | same | same | same | Fixed |
| `max_complexity` (conjunction depth) | 3 | same | same | same | Fixed |
| `diversity_weight` | .35 | same | same | same | Fixed |
| `max_feature_reuse_pass1` / `_pass2` | none | same | same | same | Fixed (off) |
| `lambda_rf_uncertainty` / `lambda_rf_misalignment` | unset (ILP defaults .15 / .08, tie-break only) | same | same | same | Fixed; the unrun `recommended` preset sets 0 |
| `max_union_leakage_rate_pass1` | .14 | .15 (contract) | .15 | .15 | Set by contract |
| `min_union_npv_pass1` / `min_union_support_pass1` | none | .95 / 125 | same | **.957** / 125 | Contract; A0 floor |
| `min_union_precision_pass2` / `min_union_support_pass2` | none | .30 / 75 | same | **.33** / 75 | Contract; A0 floor |
| `pass2_union_objective` | positives | rows (contract) | rows | rows | Changed once (PR 37 Commit 4B) |
| `pass2_population` | full | oof_remainder | same | same (filter remainder) | Varied: PR 38 S1 sensitivity |
| `inner_feature_ranker` | outer_rf | fold_nested_rf | same | same | Changed once (PR 37 F17 correction) |
| `pass1_oof_folds`, `remainder_min_size`, `random_state` | 5, 500, 42 | same | same | same | Fixed |
| `mode` | strict | same | same | same | **Inert**: validated and stored, never read by fitting |
| `max_jaccard_overlap`, `max_high_overlap_rules` | .5, 20 | same | same | same | **Inert**: stored or validated only |

**Hard-coded, not configurable.**
* **Candidate generation:** beam width 100 per depth (`RuleGenerator(beam_width=100)`, not passed by the pipeline). A0's Pass 1 logs read "100 → 63–73 → 1–2" in every fold.
* **Rule evaluation:** evaluator support floor `min(min_support_pass1, min_support_pass2)` = 25 rows.
* **Selector:** `min_novelty_greedy` .15; CBC 2.10.3 (bundled with PuLP < 4), 300 s per phase, `gapRel` 0.
* **Ranker:** the RF feature ranker's parameters: 650 trees, depth 6, leaf 12, `max_features` ≈ .40, minority weight ≈ 1.30, balanced classes.
* **Predicates:** the 29 router bins (`segment_builder`, NSD/ECI thresholds), and A0's eight score predicates (LR and EBM terciles of the remainder, LR vote, LR/EBM disagreement).

## 3. OPAQUE RF router and arbiter

| Parameter | Value | Status |
|---|---|---|
| Forest (`rf_params`) | 650 trees, depth 6, leaf 12, `max_features` ≈ .40, minority weight ≈ 1.30, balanced | Tuned once (Optuna TPE, seed 42, 200 trials, 5-fold ROC-AUC on all training rows; the profile records this exposure) |
| Structure | two-pass; 5 OOF folds; `eligibility = nested_t1` with 5 eligibility folds; remainder ≥ 500 | Fixed |
| Router constraints | contract: Pass 1 NPV ≥ .95, leakage ≤ .15, support ≥ 125; Pass 2 precision ≥ .30, support ≥ 75 | Contract |
| Pass-specific tuning objectives | ROC-AUC retained | **Explored**: PR 35 tested coverage- and recall-specialised objectives under matched budgets; none met the pre-registered rule (evaluated on the previously exposed test split) |
| OPAQUE-A0 floors | Pass 1 NPV ≥ .952; Pass 2 precision ≥ .45; leakage cap .15 and supports kept | Set by the PR 48 registration; A0-L proposes removing the inherited leakage cap |

## 4. What has been explored, and how

| Setting | How | Exposure | Result |
|---|---|---|---|
| Per-rule gates, rule counts, novelty, supports | Set by hand in PRs 33–36 | Historical out-of-fold results visible (profile `exposure`) | Frozen as the legacy profile. Earlier notebook iterations used other hand-set values; none was recorded as a search |
| `pass2_population` | PR 38 Step 3C S1: one alternative, everything else fixed | Corrected outer OOF | Descriptive only; Pass 1 invariance (G6) verified |
| `inner_feature_ranker`, `pass2_union_objective`, union obligations | PR 37 corrections and contract (Step 4D review kept the supports as guards) | Historical OOF for the leakage target | Methodological choices, not tuning |
| `min_pass1_rules` | PR 47 amendment (2 → 1) | Feasibility of corrected fits | Applied to every corrected GLASS fit |
| Binning (NSD/ECI) | PR 39 Commit 3: train-only, fold-level lift evidence | Training folds | No trigger fired; thresholds retained |
| A0 union floors, predicates | PR 48 Commit 2 registration | Designed before the first A0 outer result | Pass 2 empty in all five folds; Pass 1 1–2 rules per fold |
| RF forest parameters; pass objectives | Optuna once; PR 35 | Test split examined in earlier research | ROC-AUC configuration retained |

## 5. Unexplored opportunities, with the evidence against each

None of these is recommended for PR 48. The existing evidence makes large gains unlikely, but it does not exhaust the configuration space.

| Opportunity | What it would test | Evidence so far | Cost and risk |
|---|---|---|---|
| Remainder-calibrated Pass 2 gates (Step 2B hypothesis 2) | Whether the inherited PR 38 gates (precision ≥ .20, recall 1–35%, ≥ 25 rows) block useful positive rules on a filtered, low-prevalence remainder | No candidate survived the gates in any A0 fold; which gate bound is not recorded. G-1 records per-gate rejection counts | Low if limited to reading G-1's counts; otherwise a configuration with its own iteration |
| Rule depth 4; beam width; candidate pool size | Whether interactions beyond depth 3 or a larger pool carry signal | PR 47 Step 4A router-state regions: no incremental reliability value. A0 Pass 2: empty | Candidate count and solve time grow quickly; optimism grows with the search |
| Per-rule Pass 1 precision (.93) and leakage (.05 / 800) | Whether stricter-than-union per-rule gates cost feasible coverage | The profile documents the risk; not measured | Moderate; interacts with the union obligations |
| Novelty and diversity weights | Whether redundant rule sets limit coverage | Not measured | Low; small expected effect |
| ILP objective weights (rows, positives, corrected errors against a baseline) | Whether a residual-correction objective changes selections | Linear residual correction of EBM (PR 47 Step 4A C vs F): no complementary voter value | Low code cost (weights are an input array); needs its own registration |
| Predicate granularity (terciles, bins) | Whether finer score or feature predicates help | Not measured | Grows the candidate space; optimism |
| Conditional model selection; feature-conditioned abstention | Regional competence of LR/router evidence over EBM | E1–E4 negative on PR 45 references; OPAQUE H3 negative 5/5; the EBM-reference band diagnostic is prepared, not run | Governed by the registered screens |
| OPAQUE forest re-tuning; leakage cap | Whether the RF baseline is under-tuned; whether the cap binds | PR 35 noted re-tuning the ROC-AUC baseline as future work; Commit 4 Part C: the cap binds on fitting rows | A0-L tests the cap in PR 48; re-tuning belongs to Phase 3 |
| Inert fields (`mode`, `max_jaccard_overlap`, `max_high_overlap_rules`) | Nothing until code reads them | — | Changing them changes no fit; any study must not count them as explored |

## 6. Guardrails for a Phase 3 configuration study

1. **Inventory first.** Start from this table; record every value tried, including failed and infeasible configurations.
2. **Fitting side only.** Select configurations on nested fitting-side evidence (inner out-of-fold), never on outer rows. PR 48 has no unexposed population; outer results of a configuration study are development evidence.
3. **Bounded and pre-specified.** Fix the grid or search budget, the selection metric and the stopping rule before the first fit. Report the full search distribution, not the best configuration alone.
4. **Matched effort.** Give the OPAQUE router and arbiter a comparable search budget, or report the GLASS search as a one-sided sensitivity analysis. A gap that narrows because only one arm was tuned is effort asymmetry, not evidence for the research question.
5. **Multiplicity.** Count every configuration that reaches outer scoring; carry K into any interval, as PR 48 does.
6. **Scope.** PR 48 findings for GLASS hold under the inherited PR 38 primary gates and configuration. A later study can revise that scope, never the PR 48 dispositions.
