# Roadmap

**Numbering:** PR 46 was inserted during PR 45. Corrected cascade integration then became PR 47, moving selective architecture development to PR 48. The former notebook, consolidation, comparison, standalone, robustness and export PRs are now PRs 49–54, respectively. The PR 48 handoff table maps their original numbers to their current owners. Sealed records, artifact identities and comparison keys retain their historical identifiers.

## Phase 2 — Research Organization, Training Research, and Optimized Cascades

## PR 48 — Selective Cascade Architectures

**Objective.** Where PR 47 demonstrates a remaining limitation, build and evaluate a final stage that can issue a positive call, issue a negative call or abstain after observing complementary model evidence. Determine whether the new decision improves selective risk and coverage while preserving subscription recovery. GLASS decisions must remain mathematically and symbolically traceable. Optimize OPAQUE independently. Where supported by the observed errors, determine whether eligible feature-space evidence improves predictive abstention beyond model-score evidence alone.

**Boundaries.**

- Use the corrected PR 47 four-stage cascades as the primary development references. For each arm, identify the observed limitation, affected rows and evidence that a proposed architecture could address it. Close an arm at Commit 1 if its corrected cascade meets the objective. If an objective remains unmet, execute the applicable initial prototype unless a concrete feasibility, evidence or resource limitation prevents it; document any skipped work as an unresolved disposition, not a successful resolution. Historical rejection or isolated component performance alone does not veto an integrated prototype.
- Inherit the partition design **actually executed** in PR 47, including its excluded-block producer bundles or registered economical split, as-of feature state, eligibility, calibration and score semantics. Authenticate fitting-side OOF, outer-scoring and full-training artifacts by role, row ID and parent digest. Fit new predicates, rules, thresholds and remainder membership inside the appropriate fitting pools. Carry forward any documented within-pool dependence and training-size shift. Historical F39 qualifications remain attached to the historical streams.
- Reuse PR 47’s original-feature and engineered-feature standalone results and verified external descriptive comparisons. Preserve PR 39 and PR 45 four-stage controls, PR 46 raw EBM B and native Meta-XGBoost references, and their original reproduction paths and transfer dispositions. Keep the exposed final test population and all spent transfer allocations closed.
- Limit PR 48 to predictive abstention: uncertainty, disagreement, conflicting eligibility or empirically unreliable feature-space regions. Use only eligible pre-decision features under the corrected PR 47 as-of and fitting-local contracts. Defer economic eligibility, balance-dependent value, customer-specific costs and utility-driven thresholds to Phase 3. A feature value alone does not justify abstention on economic grounds in Phase 2. Preserve predictive abstention separately from any future economic non-contact action.

### Commit 1 — Decision Contract and PR 47 Reference Comparisons

- [x] From each arm’s PR 47 operating table, lock the corrected reference policy, strongest eligible standalone with its own selective policy, common evaluation rows and full-coverage comparator calls. Identify whether errors concentrate in disagreement, whether the final stage discards useful routing evidence, or whether referral cost explains the apparent opportunity. Name which of GLASS-A0, OPAQUE-A0 or OPAQUE-B0 the evidence warrants and the condition for trying a four-stage alternative. [Decision contract](../research_logs/pr48/decision_contract_v1.json) · [Reference comparisons](../research_logs/pr48/README.md)
- [x] Maximize automatic coverage subject to positive precision, NPV (or a precisely defined negative-call leakage bound) and automatic effective recall. Define positive precision and NPV over their respective issued classes. Automatic effective recall is issued true positives divided by **all eligible actual subscribers**, including deferred subscribers. Register tie and conflict handling, class support, margins, multiplicity and infeasibility. Use PR 47 to set the final arm-specific constraints before prototype outcomes. The following values are starting points.

| Arm | Positive precision | NPV | Automatic effective recall | Coverage range to inspect |
|---|---:|---:|---:|---:|
| GLASS | ≥0.33 | ≥0.967 | ≥0.59 | 50–98% |
| OPAQUE | ≥0.45 | ≥0.963 | ≥0.52 | 50–98% |

- [x] Register predictive feature-based abstention as an eligible mechanism. Define permitted feature families, fitting-local predicate construction, minimum region/class support, missing or unsupported evidence handling and action semantics. Distinguish score-derived evidence from direct feature evidence. Before prototype outcomes, register a score-based comparator without direct feature-conditioned abstention, matched upstream streams and rows, incremental endpoint and margin, matching procedure, class-retention safeguards and stability requirement. Reuse existing predicates; no separate architecture or routine upstream refit is required.
- [x] Preserve full coverage as an eligible result. Quantify any recall concession against the corrected arm in percentage points and subscribers lost. A ten-point concession requires explicit business justification. Register the continuation criteria described in Commit 5, the fit and wall-time ledger, and the full-training selection rule here, before prototype outcomes. Reserve first evaluations, ablations and final artifact fitting before allocating discretionary refinement.
- [x] Reuse PR 47’s matched metrics and reviewer scenarios. Report precision at matched effective recall, effective recall at matched precision, selective risk at matched coverage, class retention, F1/F2, and the complete feasible frontier. Report AP and ROC-AUC for defined ranking scores and calibration on probability outputs. For error enrichment, divide the locked full-coverage comparator’s error rate on abstained rows by its error rate on issued rows. Show both counts and denominators and identify undefined ratios. Include random deferral and the D5 oracle as reference curves. Report autonomous abstention separately from whole-system loss under the PR 45/46 reviewer assumptions. Register any new reviewer scenario prospectively.

### Commit 2 — Working GLASS-A0 and First Evaluation

#### Step 2A — Implement the EBM filter and symbolic decision

- [x] Build LR → EBM → symbolic three-action arbiter from corrected PR 47 inputs. Fit the EBM certainty filter locally and construct the remainder from honest out-of-fit filter decisions. Reuse the two-pass ILP predicates, binning and CBC machinery on that remainder. Supply LR and EBM scores, agreement, disagreement and supported conditional evidence. Record the filter result, fired rules in issue order, thresholds and final action. Verify trace reconstruction for filter-issued, rule-issued and abstained rows. Where eligible feature predicates affect abstention, trace their role separately from score disagreement, conflict or failure to qualify; retain fitting-local support. [Step 2A registration](../research_logs/pr48/step2a_glass_a0_v1.json) · [Implementation](../research_logs/pr48/README.md#commit-2-step-2a--glass-a0-implementation)

#### Step 2B — Evaluate the first locked GLASS policy

- [x] Execute the authorized configuration on Windows. Lock rules and cuts before outer scoring. Compare the filter alone and the complete prototype on identical rows. Show coverage, recovered subscribers, newly introduced errors and class support from each pass. Record CBC termination, feasible solutions, runtime and the disposition against the corrected GLASS and standalone references. [Comparator seal](../research_logs/pr48/c2_20261220_004101/node_comparator_curves.json) · [Locks](../research_logs/pr48/c2_20261220_005121/a0_locks.json) · [Evaluation](../research_logs/pr48/c2_20261220_005121/a0_evaluation.json) · [Results: infeasible, descriptive only](../research_logs/pr48/README.md#commit-2-step-2b--glass-a0-first-evaluation)

### Commit 3 — Working OPAQUE-A0 and OPAQUE-B0 and First Evaluations

#### Step 3A — Implement and exercise the authorized decision mechanisms

- [x] **OPAQUE-A0.** Build MLP → XGBoost → RF three-action arbiter. Reuse two-pass RF thresholds, nested eligibility checks and inner OOF remainder construction. Trace the selected band, pass, evidence and final action. [Step 3A registration](../research_logs/pr48/step3a_opaque_v1.json) · [Implementation](../research_logs/pr48/README.md#opaque-a0-secondary-two-pass-rf-three-action-arbiter)
- [x] **OPAQUE-B0.** Build MLP → XGBoost → dual one-sided Meta-XGBoost. Fit positive eligibility under the precision constraint and negative eligibility under the NPV or leakage constraint. Issue the unique eligible action. Abstain when both or neither qualify and report those cases separately. Validate achieved constraints empirically; class weighting alone supplies no formal Neyman–Pearson guarantee. For either OPAQUE prototype, record the role of direct feature evidence in action eligibility where applicable. [Step 3A registration](../research_logs/pr48/step3a_opaque_v1.json) · [Implementation](../research_logs/pr48/README.md#opaque-b0-primary-dual-one-sided-meta-xgboost) · [Direct feature evidence](../research_logs/pr48/README.md#direct-feature-evidence)

#### Step 3B — Evaluate on common corrected evidence

- [x] Run each authorized prototype against the same corrected OPAQUE and standalone references. Share authenticated upstream outputs and matched rows. Record joint eligibility, class-specific constraint failures, coverage, effective recall and scoring cost. If both prototypes ran, compare them at matched operating points. Record the rationale for any unopened branch. [Run plan](../research_logs/pr48/c3_20261220_132028/plan.json) · [B0 locks](../research_logs/pr48/c3_20261220_132028/opaque_b0_locks.json) · [A0 locks](../research_logs/pr48/c3_20261220_132028/opaque_a0_locks.json) · [Evaluation](../research_logs/pr48/c3_20261220_132028/opaque_evaluation.json) · [Results: both locked; failed R1, R2 and enrichment; constraints near-feasible; A0 vs B0 unmatched](../research_logs/pr48/README.md#commit-3-step-3b--opaque-b0-and-opaque-a0-first-evaluation) · [Exact comparators](../research_logs/pr48/README.md#exact-comparator-composition-registered-r1-and-r2-unchanged)

### Commit 4 — Empirical Corrections, Justified Alternatives and Ablations

#### Step 4A — Address an observed architectural limitation

- [x] Allow one correction cycle with at most two written-hypothesis iterations per arm across Commits 4–5. Before each iteration, name the failure, proposed change and expected effect. For GLASS consider negative-first, positive-first or EBM-filter-plus-ILP ordering when the observed error distribution warrants it. Open **GLASS-B** when the corrected upstream router has useful evidence lost by A0. Keep LR → symbolic router → EBM and pass that routing evidence to a symbolic final arbiter. Open **OPAQUE-C** when the corrected MLP → RF router → XGBoost arrangement supplies useful evidence lost by the initial design. Revise only its final selective decision. Treat changes informed by first outer results as development refinements and record that reuse in their interpretation. **Cycle complete:** G-1 and A0-L ran under sealed hypotheses (both `infeasible_S2`). OPAQUE's second iteration was closed by stopping-S4 decision. GLASS's second and last iteration, G-2, ended `no_op_S3` (record 21). GLASS-B and OPAQUE-C stayed unopened (E3 gates negative). The one refinement outside the cycle, R-1 (amendment 1.2.0), recorded `scored` ([Step 4A closure](../research_logs/pr48/step4a/correction_cycle.md#a-step-4a-at-a-glance), [R-1](../research_logs/pr48/step4a/glass_r1.md#16-outcome)).
- [x] If supported fitting-side feature-space regions exhibit elevated conditional error beyond score evidence, consider feature-conditioned abstention through the existing predicates or final decision stage. Register the hypothesis, affected classes, support and expected coverage/recall trade-off before evaluation. Learn predicates and cuts only in fitting pools and lock decisions before outer scoring. Compare against the registered score-based policy at matched operating points, rows and fitting opportunities. Report feature-conditioned abstentions, subscriber recovery/loss, new errors, class retention and fold support. Preserve GLASS symbolic traceability and OPAQUE’s arm-specific decision trace. Charge this work to the existing correction cycle and all existing configuration, fit and time ceilings. **Resolved:** the registered feature-region gate was negative for GLASS-A0 (fold 3 not assessable), OPAQUE-B0 and OPAQUE-A0, so no feature-conditioned configuration was opened ([screens](../research_logs/pr48/README.md#screens-records-1012)).
- [x] Architectural feasibility and failure investigation (zero fits): OPAQUE-B0 score transfer, the OPAQUE-A0 leakage cap and the GLASS-A0 positive filter ([planning investigation](../research_logs/pr48/README.md#commit-4-step-4a--planning-investigation)).
- [x] Targeted literature review and corrected benchmark comparisons ([benchmark](../research_logs/pr48/step4a/literature_benchmark.md)).
- [x] H1 and H2 separated, with the supporting evidence for each ([research framing](../research_logs/pr48/README.md#research-framing-and-economic-scope-planning)).
- [x] Feature-engineering versus architectural-contribution analysis: the EBM–XGBoost parity predates feature engineering ([research framing](../research_logs/pr48/README.md#research-framing-and-economic-scope-planning)).
- [x] LR, EBM and router disagreement and subscriber-recovery analysis, with a descriptive disagreement figure ([disagreement](../research_logs/pr48/step4a/correction_cycle.md#10-lrebm-disagreement-figure)).
- [x] Residual-correction and complementary-evidence investigation, closed for PR 48 as insufficient evidence under the registered procedure, not a universal null ([read-only tools](../research_logs/pr48/README.md#read-only-tools)).
- [x] EBM-reference band diagnostic on fitting rows, negative in both arms ([read-only tools](../research_logs/pr48/README.md#read-only-tools)).
- [x] Artifact preservation audit and reconciliation of its false "missing" reports ([preservation audit](../research_logs/pr48/step4a/preservation_audit.md)).
- [x] Preservation audit revision 3 re-run after Runs A and B, G-2 and R-1 (`preservation.audit.rule`): clean each time (evidence `run_20261223_121913` and `run_20261223_194359`) ([revision 3](../research_logs/pr48/step4a/preservation_audit.md#8-revision-3-re-check-after-runs-a-and-b-and-g-2-step-4a)).
- [x] Stage 2 configuration inventory ([inventory](../research_logs/pr48/step4a/stage2_configuration_inventory.md)).
- [x] Decision-contract revision registered as `pr48-decision-contract` 1.1.0 before any comparator outcome, and amendment 1.2.0 (R-1) before any R-1 computation ([amendment](../research_logs/pr48/README.md#amendment-pr48-decision-contract-110), [1.2.0](../research_logs/pr48/step4a/glass_r1.md#9-amendment-120-and-its-records)).
- [x] Comparator construction, fitting-side locking and feasibility assessment: C_ref and C_std sealed; no exact comparator in either arm ([comparator outcome](../research_logs/pr48/README.md#comparator-outcome-record-8)).
- [x] Conditional-branch (E3) and feature-region screens, all negative ([screens](../research_logs/pr48/README.md#screens-records-1012)).
- [x] G-1 and A0-L implemented, executed and dispositioned: not qualified, experimentally preserved, not designated, not economically assessed and not retired ([dispositions](../research_logs/pr48/step4a/correction_cycle.md#6-dispositions)).
- [x] GLASS Pass 2 diagnosis: G-1's 500 of 500 Pass 2 rejections traced to candidate generation (a beam score that ranks by captured subscribers alone, and no depth-2 quality check); configurations, populations and denominators compared; individual, collective and integrated requirements separated ([G-2 investigation](../research_logs/pr48/step4a/glass_g2.md#2-why-every-pass-2-candidate-failed)).
- [x] GLASS Stage 2 development notebook: zero-fit replay of Pass 2 under the historical and corrected configurations, and fitting-side experiments only on explicit confirmation ([notebook](../research_logs/pr48/glass_stage2_development.ipynb)).
- [x] Correction-cycle stopping decisions (stopping S4): OPAQUE not opened, GLASS opened by G-2's sealed hypothesis (records 17–19) ([correction cycle](../research_logs/pr48/step4a/correction_cycle.md#7-the-correction-cycle-opaque-closed-glass-iteration-2-opened)).
- [x] **G-2 (GLASS iteration 2): Pass 2 candidate-stage gate calibration.** Ran on Windows (records 20–21): `no_op_S3`. Admissible candidates reached the selector, but no selection met the collective obligations. Outcome, disposition and limitations are documented against G-1 and GLASS-A0 ([G-2 outcome](../research_logs/pr48/step4a/glass_g2.md#11-outcome)).
- [x] G-2 verification and the two-pass feasibility investigation (zero fits): the exhaustive Pass 2 frontier with a permutation null, the binding constraints and fold 3's language ceiling, Pass 1 trade-offs, and the missing G-2 run evidence collected ([R-1 refinement](../research_logs/pr48/step4a/glass_r1.md)).
- [x] **R-1: the two-pass feasibility refinement (amendment 1.2.0), a diagnostic outside the cycle.** Registered prospectively, run once on Windows (refinement ledger 1–3): `scored`, every fold locked, both passes in folds 0, 1 and 3. GLASS Pass 2 became an operational symbolic positive decision: 80 outer positive calls, 8 subscribers, precision 0.100 against 0.20 in-sample. Outer coverage 0.695 against GLASS-A0's 0.689. It meets the pooled predictive floors but is inconclusive without an exact comparator: not qualified, preserved, not economically assessed ([R-1 outcome](../research_logs/pr48/step4a/glass_r1.md#16-outcome)).
- [x] Configuration sensitivity findings: the loosened two-pass frontier (per-rule 0.20–0.12, union 0.33–0.15, Pass 1 union NPV 0.957–0.93) with its chance level and integrated effects; out of sample, selections at union precision 0.20 shrank, Pass 1 at 0.95 held its NPV, and score predicates transferred imperfectly to the outer calibrated scores ([R-1](../research_logs/pr48/step4a/glass_r1.md#166-why-pass-2-shrank)).
- [x] Final implementation audit of G-1, A0-L, G-2 and R-1 (configuration, generation, selection, metrics, accounting; 159 label-free checks), with the module-naming review and its PR 50 deferrals ([audit](../research_logs/pr48/step4a/correction_cycle.md#11-final-step-4a-audit), [naming](../research_logs/pr48/step4a/correction_cycle.md#12-module-naming-pr-50)).
- [x] Research visualizations, with scripts and data: LR/EBM disagreement, the R-1 frontier (fitting side), and the Pass 2 progression and R-1 routing (fitting against outer development) ([closure](../research_logs/pr48/step4a/correction_cycle.md#a-step-4a-at-a-glance)).
- [x] Phase 3 research and economic-utility handoffs: preserved outcomes and traces, A0-L's coverage/recall trade-off, R-1's routed rows and rules, the LR/EBM disagreement region and the unexplored router configurations ([conclusions](../research_logs/pr48/step4a/correction_cycle.md#9-scientific-conclusions)).

#### Step 4B — Measure each model’s contribution

- [x] Preserve what each model-removal ablation needs: every upstream model’s evidence with the derived agreement or margin terms that would reveal it, the row-level decision traces, the matched partitions, opportunities and constraints, and the comparators. The ablations themselves belong to Phase 3 (research decision): removing each model’s evidence, refitting, the B/C routing-evidence contrast and any insufficient-complementarity finding. They do not gate Phase 2 qualification, continuation, full training or PR 48 completion, and qualification alone claims no component contribution. For feature-conditioned refinements, the registered score-based comparator still isolates direct feature evidence with the same upstream model evidence ([model evidence](../research_logs/pr48/step4b_model_evidence.md), [verification](../research_logs/pr48/step4b_verification.md)).
- [x] Start GLASS with authenticated probabilities. If the error pattern supports a contribution-based change, reuse PR 47’s aligned LR additive and EBM term/interaction traces under its actual `jed_alone` lock. Check same-input additive reconstruction and whole-fold raw-score reproduction for every required stream. Allow at most five fitting-local EBM refits once, only if the complete needed lineage fits that allowance and the Commit 1 ledger. Report mismatched rows before use. If fidelity or coverage of the required partitions fails, close the contribution variant and retain the probability-based result. PR 53 owns broader numerical sensitivity. Disposition: the review found no single-axis error pattern that supports a change, and interaction terms lack partition coverage, so the variant is closed with zero refits and the probability-based result is retained; combinations of features are not ruled out ([disposition](../research_logs/pr48/step4b_model_evidence.md#4-glass-do-the-errors-call-for-a-contribution-based-change)).

### Commit 5 — Bounded Refinement and Operating-Policy Stability

- [x] Set final ceilings from PR 47’s Windows timings and accepted partition graph before PR 48 outcomes. Starting limits per active arm per iteration are four configurations, up to 30 GLASS two-pass fits per configuration or 60 OPAQUE RF/XGBoost fits per configuration, and two hours total for GLASS or one hour total for OPAQUE. Count both Meta heads, constituent forests and rankers, CBC phases, calibration, ablation and failed fits; record cut selections separately. Reuse identical parents by digest with zero routine upstream refits. Optional Optuna work belongs only here, up to 50 trials per arm across the commit, inside the configuration, fit and time caps. Stop at the first applicable limit. **Closed without a new run:** Commit 1 set the ceilings from PR 47’s timings, with its reasons for each change from the starting limits (`budgets.changes_from_starting_limits`). Both correction cycles ended in Commit 4, and no refinement was left. Every charge is within its registered ceiling, and Optuna was not used ([ledger](../research_logs/pr48/step5_operating_policies.md#11-compute-against-the-ceilings)). The charges come from committed records, so any clone can check them.
- [x] Apply the criteria sealed in Commit 1. Proposed thresholds are both certainty constraints and the recall floor, ≥2× counterfactual error enrichment, and ≥10% relative reduction in selective risk at matched coverage against **each** of the corrected cascade and strongest eligible standalone. Require pooled benefit with consistent direction in at least four of five folds and fold coverage SD ≤0.05; model-removal ablations are Phase 3 and do not gate qualification. Register the treatment of zero reference risk or infeasible matches. Report fold-specific rules, cuts, class support and paired uncertainty using shared draws. Promote feature-conditioned abstention only if both the arm-level criteria and the registered incremental comparison against the score-based policy are satisfied. Otherwise retain the simpler qualifying policy or corrected reference and record the disposition. Preserve full coverage, inconclusive comparisons and failed branches in the final table. **Applied as amended by 1.1.0**, which makes enrichment and the matched-risk comparisons descriptive: no policy qualifies, the corrected reference stays in both arms, and feature-conditioned abstention was never opened. OPAQUE-B0 and OPAQUE-A0 are designated for Phase 3 beside the reference, which is not a qualification; GLASS hands over its reference only ([operating policies](../research_logs/pr48/step5_operating_policies.md), [designation](../research_logs/pr48/step5_operating_policies.md#4-phase-3-designation)). OPAQUE-A0’s forest profile was tuned in PR 37 on all training rows, the outer rows included. Computed from the row-level stores by the authoritative Windows run of 2026-12-25 and committed as [its record](../research_logs/pr48/c5_20261225_225958/operating_policies.json) and the report rendered from it.

### Commit 6 — Validate, Freeze and Hand Off

- [x] Apply the registered full-training procedure once for each qualifying architecture. Bind the trained decision stage, corrected upstream parents, score contracts, policy locks and traces in the artifact manifest. Replay eligible original inputs through ordinary inference after reload and verify each action, including conflicts and abstentions where applicable. For qualifying feature-conditioned policies, bind feature contracts, predicates, support and action logic; verify feature-conditioned abstention traces after reload. Run comprehensive Windows regression, artifact and trace checks, clean-kernel notebook execution and final packaging. Report distinct test counts and preserve historical artifacts. **Closed without a fit:** no PR 48 architecture qualifies, so the procedure applies to an empty set, and there is no new artifact to freeze or reload. The frozen PR 47 artifacts of the two kept references are the ones replayed ([eligibility](../research_logs/pr48/README.md#commit-6--final-validation-and-handoff)).
- [x] Publish a per-arm selection table with the PR 47 reference, architectures tried or skipped, operating range, complementary value, fold stability, compute, fallback and unresolved limitations. For every executed architecture, report complete system-level prediction and abstention metrics under the matched PR 47 comparison contract, including negative results. Authenticate the end-to-end held-out development scoring path from original inputs through the corrected upstream producers and the new final decision stage; reuse compatible sealed upstream streams and require raw-input replay fidelity rather than unnecessary refits. Distinguish development scoring from full-training artifact freeze and deployment validation. Preserve the corrected reference for any arm with no qualifying alternative. Register comparison amendment v1.2.0 against v1.1.0 before any downstream test-side use of new architectures or PR 46 references. Name PR 47 and PR 48 identities, roles, populations, denominators, coverage matching, contrast families, margins and multiplicity, including any qualifying feature-conditioned policy and its matched score-based contrast. Leave independent generalization and deployment claims to evidence for the exact policy. **Outcome:** the corrected PR 47 reference stays selected in both arms ([selection tables and metrics](../research_logs/pr48/step6_final_validation.md)). [Comparison amendment 1.2.0](../research_logs/pr48/comparison_amendment_v1_2.json) is registered and nothing under it has been run; it is not the [decision-contract amendment 1.2.0](../research_logs/pr48/decision_contract_amendment_v1_2.json), which covers R-1. Raw-input fidelity is shown for the corrected producers and the scored PR 48 policies, and not for the standalone comparators: PR 47 stored their raw scores but not their fitted models, so R2 and C_std are replayed from archived scores. This documented limitation does not keep PR 48 open.

**Both Commit 6 boxes rest on the authoritative Windows run,** which alone holds the row-level stores: its records `c6_<run>/` and the report rendered from them. `c6_<run>/exit_matrix.json` is written only if every exit requirement holds. If it is not committed beside this roadmap, Commit 6 is implemented but still open.

**Deliverable.** A reproducible decision for each arm on whether a selective architecture improves on the corrected four-stage cascade, with executable artifacts for qualifying designs, fit-free notebook evidence and explicit dispositions for negative or unresolved results.

**PR 48 exit criteria (`phase2_exit`, registered with `pr48-decision-contract` 1.1.0).** PR 48 closes, and Phase 2 stops adding correction directions, when all of these hold. `python -m selective_cascade.completion exit` checks each one against the records. Closing PR 48 does not complete Phase 2: PR 50 owns that gate.
- the G-1 and A0-L iterations, and any second iteration each justifies, are resolved (evaluated, stopped or consumed as a no-op);
- C_ref and C_std are sealed and every candidate has its comparator statuses and verdicts;
- experimental model-removal ablations are not an exit item: they belong to Phase 3, and the traces, upstream evidence and matched comparison information they need are preserved;
- every executed policy has a recorded disposition: statistical qualification, experimental preservation (uncapped), Phase 3 designation (capped), full training (qualifying architectures only) and deployment eligibility (Phase 3 only) are kept distinct;
- the preservation audit reports every PR 47 and PR 48 binding present and intact, or records each exception;
- no correction mechanism outside the families frozen at registration was opened without its own amendment.

Every PR 48 verdict holds under the registered statistical loss (FP 1, FN 2), floors and reviewer scenarios, and, for GLASS, under the inherited PR 38 primary router configuration. None is an economic finding.

### Downstream Handoffs

| Historical roadmap PR | Current PR | Responsibility |
|---|---:|---|
| 47 | 49 | Comparison-ready notebooks and developer configuration for corrected references and qualifying selective architectures |
| 48 | 50 | Repository and configuration consolidation, historical replay and Phase 2 completion gate |
| 49 | 51 | Controlled cascade comparisons under the applicable registered amendment |
| 50 | 52 | Comprehensive standalone baselines, reusing compatible PR 47 cells |
| 51 | 53 | Chronological and repeated-split robustness, deeper stacking, binning and remaining numerical sensitivity |
| 52 | 54 | Publication-ready research exports and final research freeze |

Preserve sealed identifiers, including `contrasts.pr49`; PR 51 owns execution of that contrast. PR 42’s historical PR 49 temporal handoff now maps by responsibility to PR 53. PR 47 supplies the corrected as-of features and fitting-local baseline. PR 53 tests their sensitivity, including the deferred `past_density` comparison. Report any promising but unstable result with its evidence gap at the PR 50 completion gate.

**Phase 3 economic-utility handoff.** Preserve the frozen Phase 2 architecture and policy identities, predictive abstention reasons, comparison contracts and reproducible scoring paths, including the designated linear-arbiter reference, applicable PR 46 references, corrected four-stage GLASS and OPAQUE cascades, and qualifying alternative architectures. Phase 3 owns common economic evaluation and any subsequent cost-sensitive reoptimization, including customer-dependent value, outreach costs, economic non-contact, business-specific review costs and utility-driven thresholds. Preserve the existing PR 45/46 reviewer scenarios in Phase 2. Establish economic comparisons on the frozen references before changing their architectures or policies; register any revised policies as separate variants. Do not equate predictive abstention with a business decision not to contact a customer, and do not use retrospective contact outcomes or duration as pre-contact predictors. Credible alternatives with meaningful predictive trade-offs are intended to remain available to this evaluation. The rule that selects them is `retention.designation` of `pr48-decision-contract` 1.1.0, applied in PR 48 Commit 5. Under that contract, every executed policy and comparator is preserved, uncapped, with its row-level outer and fitting-side scores, routing, abstention reasons, locks and models; Phase 3 designation is capped and frozen before any economic scenario is computed. Failing a PR 48 predictive criterion does not by itself establish economic inferiority or remove an architecture from preservation.

---

## PR 49 — Comparison-Ready Notebooks and Developer Configuration

**Objective.** Provide GLASS and OPAQUE notebooks that execute the corrected PR 47 four-stage cascades, one configuration layer shared by notebooks and terminal, and a reproducible comparison baseline for PR 51. A developer should be able to follow each stage, change its supported settings, refit only what depends on them and see the effect. No PR 48 architecture qualified, so none is integrated into the baseline. PR 48 hands over its [evidence notebook](../research_logs/pr48/final_evidence.ipynb) and [selection tables](../research_logs/pr48/step6_final_validation.md).

**Principle.** Equal opportunity to perform is more important than identical configuration.

**Boundaries.**

- Use the Bank Marketing training population only. Keep the exposed final test split closed, including in notebook execution and historical checks. PR 51 owns test-side access under [comparison amendment 1.2.0](../research_logs/pr48/comparison_amendment_v1_2.json).
- Keep every file bound by a sealed identity byte-identical. This covers the two PR 39 cascade notebooks, the Training Research notebook, everything under `tests/`, and the Python packages hashed by PR 39 and PR 47. New code, tests, notebooks and acceptance records go in `cascade_workbench/`, outside those identities. Do not create `research_logs/pr49/`, because PR 48's completion check rejects it ([conflicts](pr49_planning.md#2-conflicts-with-the-repository)). PR 50 owns the physical consolidation.
- Reuse the PR 47 stage procedures, graph, store and inference, the G-1 rejection recorder, and the PR 48 replay, frontier and safe-write functions. Do not write a second implementation of any of them.
- A selectable configuration is not a qualified or adopted one. Every experiment is development evidence. PR 49 adopts no configuration, runs no substantive search study, publishes no stage-removal result and computes no economic quantity.

**Terms.** A *context* is one training subset of the PR 47 partition graph: five outer, ten pair and one full. *Replay* scores rows with sealed models, *inference* runs a frozen bundle on new raw rows, and *training* fits a context. The [planning record](pr49_planning.md) holds the contracts, evidence, costs and requirement mapping behind this section.

**What each policy can score.** No selective policy has a full-population cut, so none may be applied to new customers. Do not average the fold cuts or derive a deployment cut from them.

| Policy | Development rows | New raw rows |
|---|---|---|
| Native full coverage, both arms | Yes, each fold with its own models | Yes, frozen full-population bundle |
| Selective reference: GLASS `margin@0.60x0.70`, OPAQUE `margin@0.80x0.70` | Yes, fold locks | No |
| `conservative`, `balanced`, `aggressive` | Yes, fold locks | No |
| Preserved PR 48 selective designs | Yes, replay under their own locks | No |

### Commit 1 — Roadmap Planning and Implementation Specification

#### Step 1A — Independent investigation

- [x] Audit the notebook execution paths, identity restrictions, reusable implementation, compute costs and downstream scope. Reconcile the independent reviews. [Planning record](pr49_planning.md)

#### Step 1B — Adopt the specification

- [x] Record the accepted decisions on notebook placement, reproduction contracts, the Phase 1 source, configuration profiles and artifact distribution, with the repository conflicts found and their corrections. Update this roadmap, the PR 50 handoff, the deferred items and the [developer configuration page](developer_configuration.md). [Decisions](pr49_planning.md#1-decisions) · [Identity evidence](pr49_planning.md#15-evidence-for-this-commit)

### Commit 2 — Authenticated Reference Access and Reproduction Gate

#### Step 2A — Manifest and loaders

- [ ] Publish one comparison manifest covering the PR 39 and PR 45 controls, PR 46 references, corrected PR 47 cascades and preserved PR 48 policies. For each, record role, digest, input schema, score meaning, policy, operating range, population, adoption status, transfer status and test-side eligibility. Derive it from existing records without copying or re-freezing an artifact.
- [ ] Verify each artifact's digest before deserializing it, then its parents, schema, partition and row identities. Refuse stale, mismatched or test-side requests with a clear reason. Wrap the existing PR 47 and PR 48 readers.
- [ ] Label the PR 39 path and pinned PR 38 router as historical in the README and [notebook map](notebook_map.md), including their exposed split and historical encodings. Never combine their results with corrected ones.

#### Step 2B — Reproduction gate and environment

- [ ] Implement the zero-fit reproduction gate for both arms from the [registered comparison contracts](pr49_planning.md#3-reproduction-gate). Stored digests, identities and discrete values must match exactly. So must every float whose contract is exact, including features, history, fallback flags and `R.cut`. Only eligible recomputed scores and trace sums may use their registered tolerances. Keep PR 47's serial fixture exact on every channel.
- [ ] Report each pass as *exact* or *tolerance-qualified*, with the largest difference per field and whether each recomputed digest is equal. Report retraining agreement separately, by stage; it is never a gate.
- [ ] Bind each gate result to its artifacts, records, population, code, environment and contract version, and treat it as stale when any of them changes. A failed, stale or missing gate allows inspection and labelled diagnostics. It blocks accepted experimental evidence, reference-relative claims and comparison-ready status.
- [ ] Publish the recorded reference package versions as a constraints file and show any mismatch at startup. Make store locations configurable, and verify paths and LF/CRLF handling in the new code.
- [ ] Verify the Phase 1 source `3aeb36f571ea1380b6ccb61f37e22b88e0038edd` by identity in a separate worktree. Reuse its [authenticated execution records](pr49_planning.md#4-phase-1-reproduction), which already establish the reproduction. Do not run its `preflight` command, because that step evaluates the exposed test split. Keep the tag `phase1-baseline-2026-11-17` and document why its code differs.

**Acceptance.** Both arms pass the gate on Windows. Tampered files, rows, schemas, parents and exact-contract fields are refused in tests, and each staleness trigger has a test.

### Commit 3 — Configuration and Isolated Experiment Engine

#### Step 3A — Configuration layer

- [ ] Define one validated schema with two dimensions: *decision-policy* settings that act on existing scores, and *architecture and training* settings that need a partial or complete refit. Class every parameter as editable without a fit, editable with a refit, frozen, or unsupported. Refuse settings that no code reads.
- [ ] Before anything runs, show the effective settings, defaults, provenance, dependencies, what must be refitted and the expected computation. Extend the [developer configuration page](developer_configuration.md) with the same classes.
- [ ] Provide the profiles `legacy`, `reference`, `conservative`, `balanced`, `aggressive` and `custom`. Read `reference` from the PR 47 registration; only it reproduces sealed results. `custom` exposes the supported [stage settings of both architectures](pr49_planning.md#5-configuration), not only the decision policy.
- [ ] Define the three presets as zero-fit examples on the existing PR 47 margin policy: 0.60×0.60, 0.80×0.80 and 0.90×0.90. The two values are the requested shares of issued positive and issued negative calls to retain. They are not probability thresholds. The names imply no qualification, superiority, deployment readiness or optimality, and equal values do not make a fair comparison between arms.
- [ ] Record values, provenance, outer exposure, operating range, qualification, adoption and transfer status separately for every profile.
- [ ] Support the four-stage reference, replay of the preserved PR 48 three-stage designs, and an experimental Stage 2 bypass that marks every row uncertain and refits Stages 3 and 4. Trace positive, negative and abstain actions.

#### Step 3B — Execution, isolation and history

- [ ] Execute stages one at a time through the unchanged PR 47 procedures. Run fits in spawned workers under the registered environment, and only after explicit confirmation.
- [ ] Reuse sealed parents through an overlay keyed on effective settings, context, parents, code and environment. A change must refit the affected stage and its dependents, and nothing else. Refuse downstream results whose parents changed.
- [ ] Keep [separate identities](pr49_planning.md#6-execution-identities-and-counting) for the configuration, the effective execution specification, each attempt, each artifact, and parent or resumed work. Equivalent notebook and terminal requests resolve to the same specification. Every attempt keeps its own record, including failed and interrupted ones.
- [ ] Report distinct configurations, repeated, failed and resumed attempts, and outer-scoring events as separate counts. K keeps its registered meaning: distinct candidates of an arm that reached outer scoring. Resumed or repeated work never raises it, and PR 48's recorded K does not change.
- [ ] Write experiments outside the repository, once, to paths resolved before every check. Protect sealed stores, records and accepted artifacts from the [isolation cases](pr49_planning.md#7-artifact-isolation): relative paths and traversal, symbolic links, junctions, hard links, existing files, interrupted writes, concurrent attempts and stores outside the repository.

**Acceptance.** Every row of the [training-path](pr49_planning.md#8-training-path-validation) and isolation tables assigned to this commit passes. In particular:

- both arms train end to end on bounded fixtures, from raw rows through corrected cross-fitting, Stage 3 locks and Stage 4 locks;
- each editable parameter demonstrably reaches its estimator, and an XGBoost-only change refits Stage 3 onward and nothing else;
- one real OPAQUE outer context is refitted, and its agreement with the sealed models is reported by stage.

### Commit 4 — OPAQUE Notebook and Shared Presentation

#### Step 4A — Shared diagnostics and figures

- [ ] Consolidate the existing PR 46–48 plotting and reporting functions behind one style. Add architecture diagrams, stage summaries, calibration and ranking panels, route and action tables, risk–coverage views, configuration comparison, and runtime tables.

#### Step 4B — OPAQUE cascade notebook

- [ ] Execute the corrected MLP, two-pass RF router, XGBoost and Meta-XGBoost stage by stage from raw training rows, using the as-of features. Default to zero-fit replay, and offer the genuine training and cross-fitting path on confirmation. Mark replay, inference and training on every result.
- [ ] Use the [twelve-section structure](pr49_planning.md#9-notebooks). Keep each stage in its own cells, so it can be inspected, configured and executed on its own where supported. Do not hide the cascade behind one orchestration cell.
- [ ] Show feature and voter contributions, router bands, stage-level diagnostics and changes against Stage 3. Keep Stage 2 `uncertain` distinct from final `abstain`. Trace individual customers from features to action. Show calibration only for probability outputs.
- [ ] Give each stage one concise summary, with technical detail optional. Label a one-context refit as a diagnostic: a system-level result for one fold needs five contexts.

**Acceptance.** The zero-fit replay passes the gate. Two clean-kernel executions agree exactly on every scientific output: tables, predictions, routes, actions, metrics and figure data. Only declared metadata, such as timestamps, run IDs and times, may differ, and it is stored separately.

### Commit 5 — GLASS Notebook and Stage 2 Development Environment

#### Step 5A — GLASS cascade notebook

- [ ] Execute the corrected LR, two-pass symbolic router, EBM and weighted formula in the same structure. Show fired rules, EBM terms, formula contributions and the reconstructed decision, with the registered trace tolerance.
- [ ] Report solver status and gap wherever a router is shown. Explain the PR 47 recovery rules before training a context that needed them.

#### Step 5B — Stage 2 development environment

- [ ] Integrate the [PR 48 Stage 2 development notebook](../research_logs/pr48/glass_stage2_development.ipynb) through its existing functions: Pass 1 and Pass 2 controls, zero-fit replay, the exhaustive frontier, optional ILP solving, and fitting-side experiments only on explicit confirmation.
- [ ] Correct its inherited display defect in the new integration. In cell `g2dev-18`, two uses of `dict(fold=k, **d)` raise a `TypeError` because the generation records already contain `fold`. Check that each recorded fold agrees with its enclosing fold and stop on a contradiction. Leave the historical notebook and sealed helpers unchanged.
- [ ] Extract the main cascade's Pass 2 population from the sealed routers. Keep it separate from the GLASS-A0 filter remainder on every output. R-1's frontier describes the latter and does not transfer.
- [ ] Report rejected candidates by gate with G-1's recorder, together with rule coverage, overlap, subscriber leakage and the complete-candidate versus locked-policy result. Check score-predicate edges against outer calibrated scores.
- [ ] Support manual exploration around Pass 2 union precision 0.25–0.33 and Pass 1 union NPV 0.95–0.957, showing the active baseline beside each value. The main cascade uses 0.30 and 0.95, GLASS-A0 0.33 and 0.957, and R-1 0.20 and 0.95. These are examples, not adopted settings ([R-1 outcome](../research_logs/pr48/step4a/glass_r1.md#167-what-r-1-establishes)).

**Acceptance.** The notebook meets the Commit 4 criteria. In addition:

- the G-2 and R-1 summaries render from their tracked records, with a regression test for matching and contradictory fold identifiers;
- the laboratory reproduces PR 48's recorded R-1 replay in a clean kernel with zero fits;
- one real GLASS router context is refitted and its agreement reported;
- every sealed research record is unchanged.

### Commit 6 — Bounded Search, Research Consolidation and Portability

#### Step 6A — Bounded search

- [ ] Require a declared search space, budget, selection metric and stopping rule before the first fit. Select configurations on fitting-side inner out-of-fold evidence only. Record every configuration, including failures, and disclose which outer rows were already exposed.
- [ ] Run outer evaluation as a separate step, after the configuration is locked. Give search code no access to outer labels. Outer results must never feed back into configuration selection.
- [ ] Give each architecture its own search space and an equal, declared opportunity to improve. Label an unmatched search as one-sided sensitivity. No profile may be promoted automatically, or without separate prospective registration and applicable validation.
- [ ] Demonstrate the tool on fixtures and one zero-fit policy grid. PR 53 owns the substantive Stage 2 configuration studies.

#### Step 6B — Research consolidation

- [ ] Publish a consolidated, fit-free Training Research edition that reads authenticated PR 45–48 evidence, organized by research question. Summarize PRs 43–44 in one table with links to their records. Leave the original notebook unchanged.
- [ ] Export reusable tables and figure functions for PR 51. Do not create the Comparative Analysis Notebook or run a registered contrast.

#### Step 6C — Cross-platform compatibility

- [ ] Evaluate Windows, Linux and macOS for paths, line endings, notebook execution, artifact loading and solver availability. Label each finding as an authentic run, a static investigation or a simulation, and claim no platform without its own run.
- [ ] Review the PR 44 paths that PR 49 touches and fix reproducible blockers with focused checks. Those files are sealed, so fix at the workbench boundary and hand PR 50 whatever cannot be fixed there, including solver-process cleanup on POSIX. Document the remaining prerequisites for running the new notebooks from a fresh clone. Defer platform-wide CI and dependency changes.

### Commit 7 — Validation, Freeze and Handoff

#### Step 7A — Validate

- [ ] Run each new notebook in two clean kernels. Repeat the gate, artifact, loader and batch-scoring checks with the recorded tolerances and limitations.
- [ ] Run comprehensive Windows regression with each suite in its own process. Report distinct counts, known failures and skips. Verify that every PR 47 and PR 48 binding is unchanged.
- [ ] Repeat the Phase 1 identity check. Re-executing Phase 1 is not required. It would open the historical test side and needs separate, explicit authorization.

#### Step 7B — Freeze and hand off

- [ ] Freeze the comparison manifest and reference configuration. Register and package the executed notebooks. Prepare the tag for the owner to create.
- [ ] Audit the minimum [reference artifact sets](pr49_planning.md#11-reference-artifact-distribution) for sizes, dependencies, redistribution terms, retained training rows, private paths, serialization risk, package versions and provenance. Then prepare the release assets with their digests. Do not package whole research stores, and publish nothing without explicit authorization.
- [ ] From a fresh clone with no research stores, install the recorded environment, verify the prepared assets, pass the gate and run both notebooks without a fit.
- [ ] Make the new notebooks the primary documented entry points. Reconcile the root README, notebook map, developer configuration page, execution instructions and release navigation. Keep the historical reproduction instructions.
- [ ] Close the integration of qualifying PR 48 architectures as an empty set. Record unresolved limitations and claim boundaries. Hand PR 50 the historical notebooks, identity and test corrections, configuration sources and portability findings. Hand PR 51 the manifest, loaders and tables.

**Deliverable.** Two executable cascade notebooks on the corrected implementations, a consolidated research notebook, one documented configuration and experiment layer, and a frozen, reproducible comparison baseline.

**PR 49 exit criteria.** PR 49 closes when all of these hold:

- both notebooks execute the corrected cascades from raw training rows, pass the reproduction gate and offer a validated training path;
- only `reference` reproduces sealed results, and every other profile states its status;
- experiments cannot write to sealed records, stores or accepted artifacts;
- every configuration, attempt and outer-scoring event is listed, and K is reported with its registered meaning;
- a fresh clone with the prepared assets reproduces the reference without training;
- the new notebooks are the documented entry points, and historical reproduction instructions remain;
- all sealed identities, records and historical notebooks are unchanged;
- the test split stayed closed, and no economic quantity was computed;
- every requirement is complete or carries a recorded disposition and owner.

---

## PR 50 — Repository and Configuration Consolidation

**Objective:** Resolve remaining technical debt, consolidate the repository and its configuration, and establish a clean, reproducible foundation for Phase 3 comparative research.

- [ ] Review and resolve or formally disposition all remaining deferred engineering tasks, excluding the optional lightweight GLASS development utility.
- [ ] Investigate and address the Joblib/Loky shutdown traceback, subject to upstream compatibility and validation.
- [ ] Measure repository size, lines of code, duplication, and artifact inventory before consolidation.
- [ ] Consolidate duplicated code, utilities, tests, documentation, and unnecessary infrastructure.
- [ ] Give the sealed PR 48 modules responsibility-based entry points (`amendment.py`, `amendment_pin.py` and `step4a.py`, with their tests, as decision-contract and correction-workflow names). Use thin re-exporting modules or a documented alias table, without moving sealed files: registry records 1–2 and 13–14 and both Step 4A correction runs bind those paths, so a physical rename needs a superseding registration and replay of every binding ([module naming](../research_logs/pr48/step4a/correction_cycle.md#12-module-naming-pr-50)).
- [ ] Consolidate stage configuration behind the developer configuration surface established in PR 49, preserving historical configurations and replay.
- [ ] Remove obsolete code, dependencies, and redundant computation while preserving required compatibility.
- [ ] Consolidate research-log organization and archive redundant artifacts without destroying historical scientific evidence. This includes the PR 48 Step 4A record folders and registrations, which sealed paths keep at the PR 48 log root ([conditions](../research_logs/pr48/step4a/correction_cycle.md#12-module-naming-pr-50)).
- [ ] Preserve run identities, checksum integrity, artifact compatibility, historical reproduction paths, and frozen comparison contracts.
- [ ] Move or retire the PR 39 cascade notebooks and the original Training Research notebook, which PR 49 leaves unchanged beside their replacements. Change them together with everything that binds them: the PR 39 and PR 47 code identities, the notebook-dependent tests, the packaging manifest, and the PR 48 helper that reads the `legacy` preset from Cell 13 of the GLASS notebook ([bindings](pr49_planning.md#2-conflicts-with-the-repository)). Keep the historical reproduction path.
- [ ] Correct two historical tests together with PR 47's identity check, which pins every file under `tests/` and both PR 39 cascade notebooks (`pr47_validation/history.py`): the notebook-manifest test that allows only two notebooks without an accepted execution, and the recovery fixture in `tests/corrected_cascade/test_step3b_recovery.py` that leaves its hook on `ILPRuleSelector` ([causes](../research_logs/pr48/README.md#commit-6--final-validation-and-handoff)). Then retire the registered exception in `selective_cascade/completion/regression.py` and PR 49's expectation for the same test; the Commit 6 record keeps the definitions it used.
- [ ] Replace the rule in `selective_cascade/completion/comparison.py` that treats any `research_logs/` folder numbered 49 or higher as a test-side comparison. It must be settled before PR 51 writes its records.
- [ ] Resolve the findings PR 49 leaves in sealed or shared files: solver child processes that outlive a timed-out worker on POSIX (`router_r4.py` and `router_outer.py`), the `g2dev-18` display defect in the historical Stage 2 notebook, and the packages used but not declared in `requirements.txt` (`nbclient`, `nbformat` and `threadpoolctl`) ([findings](pr49_planning.md#13-platforms)).
- [ ] Measure and document repository size and complexity reductions.
- [ ] Finalize repository structure, navigation, README, and public-facing documentation.
- [ ] Run comprehensive regression, reproducibility, and artifact-integrity validation to confirm that consolidation preserves accepted scientific behavior.
- [ ] Review Phase 2 deliverables and deferred-task resolutions, and verify readiness for Phase 3.
- [ ] Freeze and tag the finalized Phase 2 repository.

**Deliverable:** A consolidated, validated, publicly presentable research repository with minimal technical debt, preserved scientific provenance, and a reproducible Phase 2 comparison baseline.

**Phase 2 completion gate:** Verify by arm that the corrected PR 47 four-stage cascade executes from eligible original inputs, reproduces its sealed results and has comparable predictive, calibration and selective metrics. Account for every PR 48 branch as qualified, failed, inconclusive or unopened with justification. For each executed alternative, report complementary-model value, abstention quality, operating stability and trace fidelity, including mathematical reconstruction for GLASS. Full coverage and retention of the corrected reference are legitimate outcomes. Separate unresolved scientific objectives from missing required executions or evidence. Confirm that the preservation audit is clean or every exception is recorded, and that each executed PR 48 policy carries its disposition under the five-level taxonomy. Record each gap, owner and claim boundary before tagging. The optional lightweight GLASS utility is outside this gate.

---

## Phase 3 — Comparative Research and Robustness

**Objective:** Compare the finalized cascades and standalone models under the registered protocol, with robust statistical analysis and explicit claim boundaries. Phase 3 is also intended to own the economic evaluation described in the PR 48 economic-utility handoff. It will use documented, research-backed assumptions, registered before use, with sensitivity analysis and contact-all, contact-none and random-targeting baselines, and it will report simulated savings separately from observed outcomes. The economic evaluation complements the interpretability–performance comparison and does not replace it. Phase 3 reports H1 (competitive interpretable models) and H2 (value beyond the strongest component under equivalent selection opportunities) separately, and characterizes the gap at each level of comparison. Economic requirements recorded in PR 48 Step 4A:
- Register the scenario grid (value per subscription, contact and review costs, or EMP-style parameter distributions) and the analysis before computing further economic figures on the exposed rows.
- Compare each policy at its own fitting-locked economic threshold, with paired intervals; treat abstention as a third, costed action; include contact-all, contact-none and random baselines.
- State the causal assumption: every row was contacted, so "missed subscription value" assumes an uncontacted subscriber would not have subscribed; treat it as a sensitivity parameter.
- Instance-dependent value (Correa Bahnsen et al. 2015) needs `balance`, which `bank-additional-full.csv` lacks. Simulated values are reported as scenarios; values derived from features measure the assumed mapping. `bank-full.csv` is a related version of the same campaigns, not an independent replication.
- Report value-weighted recall with its prior art (value detection rate, amount-weighted recall), always beside net value, precision and recall.

## PR 51 — Controlled Cascade Comparisons

### Comparison Infrastructure

- [ ] Establish the Comparative Analysis Notebook.
- [ ] Load frozen artifacts for comparison and reuse authenticated development results. The outstanding historical crossover fit below is the sole training exception within PR 51.
- [ ] Enforce feature, split, model, and provenance compatibility, and reject stale or mismatched artifacts.
- [ ] Add targeted tests for comparison loaders and metric calculations.
- [ ] Implement the questions, metrics and result schemas registered in PR 45 Step 5C under v1.1.0. Authenticate PR 48’s prospective [v1.2.0 amendment](../research_logs/pr48/comparison_amendment_v1_2.json) (`python -m selective_cascade.completion comparison`) before test-side use of PR 46 references or corrected PR 47 cascades. It makes no PR 48 architecture eligible for test rows, because none qualified. Apply each contrast only to its named artifacts, population and policy. Report results on the previously exposed test split as controlled comparisons with that limitation.
- [ ] Before any test-side evaluation, register and fit the one crossover arbiter PR 45 did not freeze: searched Meta-XGBoost on the historical GLASS upstream, on all training rows under the PR 45 full-population procedure. The other three cells are frozen: the GLASS formula and black-box Meta from PR 45 Commit 6, and the formula on the black-box upstream from PR 39.

### Cascade Comparison

- [ ] GLASS versus black-box end-to-end performance.
- [ ] Stage-level performance and complementarity.
- [ ] Registered 2×2 Stage 4 arbiter crossover (four cells).
- [ ] Report the prospectively registered GLASS normalized-margin contrasts separately from the four-cell crossover, carrying forward their PR 45 disposition.
- [ ] Compare the PR 39 and PR 45 historical cascades, PR 46 experimental references, corrected PR 47 four-stage cascades and qualifying PR 48 selective architectures under their registered roles. Keep PR 47’s verified external benchmarks descriptive. Use common eligible rows for paired contrasts and retain each reference’s native denominator.
- [ ] Matched positive-flag-budget comparisons.
- [ ] Matched abstention-coverage comparisons.
- [ ] Coverage-prescription comparison:
  - registered coverage grid (10–100%; coverage below 50% diagnostic)
  - training OOF cutoffs applied to test
  - retained and whole-system metrics per coverage
  - risk–coverage curves / AURC
- [ ] Stage 4 abstention drift, per-class exclusion, and retained base rate.
- [ ] Check each policy’s applicable registered obligations on the test split, including historical Stage 4 coverage and Stage 2 pass constraints, and the positive precision, NPV or leakage, and automatic effective recall requirements of qualifying selective architectures.
- [ ] Prediction agreement, disagreement, and unique-correct analysis.
- [ ] Between-arm OOF score correlation per stage.
- [ ] Paired bootstrap confidence intervals.
- [ ] Calibration-quality comparisons on appropriate probability scales (the GLASS Arbiter's weighted score is not a calibrated probability).
- [ ] Documented differences in model capacity, interpretability, and optimization budgets.
- [ ] Interpretation of performance, complexity, and transparency tradeoffs.

**Deliverable:** Reproducible primary cascade-comparison results and visual evidence.

---

## PR 52 — Standalone Model Baselines

### Glass-Box Candidates

- [ ] Logistic Regression.
- [ ] Classical GAM.
- [ ] EBM.
- [ ] Shallow Decision Tree.
- [ ] Sparse Rule List or RuleFit-style model.

### Black-Box Candidates

- [ ] XGBoost.
- [ ] Random Forest.
- [ ] MLP.
- [ ] RBF SVM.
- [ ] CatBoost or LightGBM.

### Methodology

- [ ] Start from PR 47’s eight original-feature and corrected engineered-feature cells. Reuse results or fitted artifacts when feature access, population, folds, tuning, calibration and scoring contracts match. Fit the additional model families or missing comparison cells under the registered Phase 3 protocol; record the reason for any refit.
- [ ] Specify the shared eligible population and ordered feature contracts, apply the leakage exclusions and fit preprocessing within each partition. Use comparable split, tuning-budget, calibration and evaluation obligations and record each model’s budget.
- [ ] Generate leakage-safe OOF and held-out predictions.
- [ ] Compare at matched coverage: each standalone model abstains on its own confidence under the registered policy, so the cascades' abstention does not confound the comparison.
- [ ] Compare the strongest standalone alternatives against the respective cascades.
- [ ] Evaluate whether cascade complexity delivers measurable additional predictive or decision-making value.
- [ ] Optionally include a compressed-cascade baseline from PR 44.
- [ ] Record the additional dependencies (GAM, rule-list or RuleFit, CatBoost or LightGBM), and use a kernel approximation if an RBF SVM is impractical at about 33,000 training rows.

**Deliverable:** Controlled standalone baselines and evidence of the cascades' incremental value.

---

## PR 53 — Robustness and Further Investigations

### Robustness

- [ ] Five-fold versus ten-fold sensitivity on both arms.
- [ ] Repeated seeds and splits for model-family claims, refitting procedural feature decisions within each split.
- [ ] Whether GLASS/black-box differences persist across protocol changes.
- [ ] Test whether stage-removal effects persist across the registered sensitivity conditions. Reuse the PR 47 stage comparisons as the development reference, together with the PR 48 model-removal ablations deferred from Step 4B, run on the traces PR 48 preserves.
- [ ] Decision-threshold sensitivity.
- [ ] Abstention and coverage sensitivity.
- [ ] Tuning-budget sensitivity.
- [ ] Router-contract and feature-binning sensitivity, including NSD/ECI drift using PR 42 evidence.
- [ ] Stage 2 configuration study, starting from the [PR 48 inventory](../research_logs/pr48/step4a/stage2_configuration_inventory.md) of explored, fixed and inert parameters: bounded, pre-specified and fitting-side only, with matched OPAQUE effort, the full search reported and K counted. Do not assume tuning will help, and do not treat earlier negative findings as exhausting the configuration space. A separate cross-dataset router study may follow, independent of the router's retention in this cascade. Include the questions PR 48 Step 4A identified and left unregistered: a Pass 2 beam score that ranks by precision as well as captured subscribers, depth-4 rules or new predicates, Pass 2 populations other than the EBM-filter band, and whether the corrected four-stage cascade's Stage 2 shares the depth-2 displacement. It also covers R-1's open questions: a registered, slightly tightened two-pass configuration (Pass 2 union precision 0.25–0.33 and per-rule floors towards 0.20 / 25; Pass 1 union NPV 0.95–0.957), and calibration-invariant score predicates for the transfer gap R-1 observed. The zero-fit frontier and replay tools apply unchanged ([R-1 deferred work](../research_logs/pr48/step4a/glass_r1.md#14-completion-of-step-4a), [outcome](../research_logs/pr48/step4a/glass_r1.md#16-outcome)).
- [ ] Temporal robustness using the PR 42 protocol (train on earlier months, test on later), reported as robustness evidence rather than independent validation.
- [ ] Reuse PR 47’s corrected as-of Stage 1–3 constructions, history rules and cold-start accounting in the chronological cascade. Apply the PR 42 Step 6A temporal protocol to NSD, ECI and the day × month rate, including the deferred `past_density` comparison and its past-only fallback. Refit learned bin cuts and any procedurally selected interactions inside each split. Preserve fixed pair definitions where specified.
- [ ] Investigate residual numerical sensitivity identified by PR 46 or the corrected PR 47–48 runs. Distinguish the historical `decay_x_density` EBM bin crossings from the corrected `jed_alone` contract. Assess batch size, row order and downstream effects on calls or abstentions where applicable, reusing existing reproduction evidence.

### Stacking Methodology Sensitivity (F39; includes the PR 36 deferral)

- [ ] Trace historical F39 indirect label dependence for Meta-XGBoost. Use the actual PR 47 partition graph and any PR 48 downstream lineage as the corrected reference, including disjoint-subset support and residual within-pool dependence where applicable.
- [ ] Evaluate the feasibility of fully nested upstream fitting within each meta-fold.
- [ ] Compare historical OOF stacking, the executed corrected procedure and deeper nesting where feasible under matched conditions. Reuse existing predictions for identical partitions and report changes in effective training size.
- [ ] Measure effects on calibration, thresholds, abstention, and predictive performance.
- [ ] Document the methodological trade-offs and implications for the GLASS versus black-box comparison.

### Independent Evaluation and Claim Boundaries

- [ ] Record that no Tier 3 data exists for this dataset: every row has been used for training or in the previously exposed test split, and the other UCI Bank Marketing files come from the same campaigns.
- [ ] Identify any genuinely independent dataset or prospective evaluation, and freeze model selection and evaluation procedures before accessing new labels.
- [ ] Report independent findings separately from development and robustness results.
- [ ] Where independent evaluation is unavailable, explicitly limit generalization claims.

### Interpretability Boundaries

- [ ] Define which components the interpretability claims cover, including calibration maps, training-time guidance such as RF-guided rule search, and the GLASS Arbiter's weighted score.

**Deliverable:** Robustness evidence, quantified methodological sensitivity, and a transparent statement of scientific validity and claim boundaries.

---

## Phase 4 — Paper Readiness and Final Research Freeze

## PR 54 — Publication-Ready Research Exports

- [ ] Finalize the research questions and accepted comparison claims.
- [ ] Export publication-quality figures and tables.
- [ ] Consolidate PR 51 cascade comparisons, PR 52 standalone results and PR 53 robustness evidence alongside the PR 47–48 development findings. Preserve comparison roles, negative results, conditional findings and external benchmark qualifications.
- [ ] Present interpretability/performance tradeoffs.
- [ ] Document statistical uncertainty and limitations.
- [ ] Distinguish development findings, robustness evidence, and independently validated findings.
- [ ] Verify experiment provenance, dependency versions, and artifact identities.
- [ ] Run final end-to-end reproducibility and regression validation.
- [ ] Freeze the research implementation and experiment artifacts.
- [ ] Tag the research release.
- [ ] Prepare paper-ready methods, results, and supplemental evidence.

**Deliverable:** Reproducible, publication-ready research artifacts and a finalized experimental record.

---

## Deferred Engineering and Optional Research

- [ ] **Cross-platform compatibility (PR 49 Steps 2B and 6C)** Evaluate Windows, Linux, and macOS portability, including LF/CRLF, paths, notebook execution, artifact loading and solver availability. Separate authentic runs from static investigation and simulation ([status](pr49_planning.md#13-platforms)). Fix reproducible blockers in touched PR 44 paths with focused checks. Defer platform-wide CI and dependency changes to separate work.
- [ ] **PuLP 4.x migration (planned for PR 50)** PuLP 4.0 removes the bundled CBC binary and `PULP_CBC_CMD`, from which `ilp_builder.py` reads its pinned CBC path (`_BUNDLED_CBC`). CBC then comes from the `pulp[cbc]` extra or a `cbc` executable on `PATH`, possibly a different build from CBC 2.10.3, and PuLP 4.0 changes other modelling and solve APIs (see its 3.x-to-4.0 migration guide). Migrating requires a dependency change, a new solver pin, and solver-parity validation against the accepted Stage 2 selections (objectives, termination statuses, time-limit and feasible-but-not-optimal outcomes, and the CBC log parsing in `parse_cbc_log`), as a separately versioned Stage 2 change. Until then, keep `pulp>=2.8,<4`.
- [ ] **Joblib/Loky shutdown traceback (planned for PR 50)** On Windows (Python 3.14.3, Joblib 1.6.0 with vendored Loky 3.6.0, ipykernel 6.31.0), the Joblib/Loky resource tracker can print a `KeyError` traceback for a `joblib_memmapping_folder_` entry during kernel shutdown, after notebook execution has completed. Local reproduction supports a shutdown-order conflict: ipykernel terminates the tracker, and Joblib's exit-time cleanup restarts it with an empty registry. No effect on notebook results, accepted artifacts, or execution records has been observed, and no repository change is required (`research_logs/pr41/pr41_loky_resource_tracker.md`). [Joblib PR #1829](https://github.com/joblib/joblib/pull/1829) concerns temporary-folder registration and cleanup and may address it; before upgrading Joblib, repeat the isolated reproduction with the candidate release.
- [ ] **Repository consolidation (PR 50)** Execute the consolidation and Phase 2 completion gate specified above after the PR 49 notebook and developer configuration freeze. Preserve historical scientific evidence and all accepted replay paths.
- [ ] **Lightweight GLASS development utility (optional feature)** A small command-driven tool (`run script`, `run notebook`, `run cell`, `apply test`, `scan artifacts`) that reuses existing Python, pytest, notebook, and artifact utilities, protects accepted artifacts, never retrains unexpectedly, and leaves Git operations to Git. Evaluate when its workflow benefit justifies implementation. PR 49 Step 3B provides the command line for running and listing experiments; the rest stays optional.
