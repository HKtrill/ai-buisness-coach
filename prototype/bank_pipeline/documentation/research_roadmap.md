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

- [ ] Allow one correction cycle with at most two written-hypothesis iterations per arm across Commits 4–5. Before each iteration, name the failure, proposed change and expected effect. For GLASS consider negative-first, positive-first or EBM-filter-plus-ILP ordering when the observed error distribution warrants it. Open **GLASS-B** when the corrected upstream router has useful evidence lost by A0. Keep LR → symbolic router → EBM and pass that routing evidence to a symbolic final arbiter. Open **OPAQUE-C** when the corrected MLP → RF router → XGBoost arrangement supplies useful evidence lost by the initial design. Revise only its final selective decision. Treat changes informed by first outer results as development refinements and record that reuse in their interpretation.
- [ ] If supported fitting-side feature-space regions exhibit elevated conditional error beyond score evidence, consider feature-conditioned abstention through the existing predicates or final decision stage. Register the hypothesis, affected classes, support and expected coverage/recall trade-off before evaluation. Learn predicates and cuts only in fitting pools and lock decisions before outer scoring. Compare against the registered score-based policy at matched operating points, rows and fitting opportunities. Report feature-conditioned abstentions, subscriber recovery/loss, new errors, class retention and fold support. Preserve GLASS symbolic traceability and OPAQUE’s arm-specific decision trace. Charge this work to the existing correction cycle and all existing configuration, fit and time ceilings.

#### Step 4B — Measure each model’s contribution

- [ ] Remove each upstream model’s evidence in turn, including derived agreement or margin terms that would reveal the removed model. Refit affected final-stage components under matched partitions, opportunities and constraints. Compare selective risk, coverage and effective recall. For B/C, isolate routing evidence as a separate contrast. Document insufficient complementarity when the ablated system performs as well. For feature-conditioned refinements, reuse the registered score-based comparator to isolate direct feature evidence while retaining the same upstream model evidence; do not duplicate this contrast as a separate ablation.
- [ ] Start GLASS with authenticated probabilities. If the error pattern supports a contribution-based change, reuse PR 47’s aligned LR additive and EBM term/interaction traces under its actual `jed_alone` lock. Check same-input additive reconstruction and whole-fold raw-score reproduction for every required stream. Allow at most five fitting-local EBM refits once, only if the complete needed lineage fits that allowance and the Commit 1 ledger. Report mismatched rows before use. If fidelity or coverage of the required partitions fails, close the contribution variant and retain the probability-based result. PR 53 owns broader numerical sensitivity.

### Commit 5 — Bounded Refinement and Operating-Policy Stability

- [ ] Set final ceilings from PR 47’s Windows timings and accepted partition graph before PR 48 outcomes. Starting limits per active arm per iteration are four configurations, up to 30 GLASS two-pass fits per configuration or 60 OPAQUE RF/XGBoost fits per configuration, and two hours total for GLASS or one hour total for OPAQUE. Count both Meta heads, constituent forests and rankers, CBC phases, calibration, ablation and failed fits; record cut selections separately. Reuse identical parents by digest with zero routine upstream refits. Optional Optuna work belongs only here, up to 50 trials per arm across the commit, inside the configuration, fit and time caps. Stop at the first applicable limit.
- [ ] Apply the criteria sealed in Commit 1. Proposed thresholds are both certainty constraints and the recall floor, ≥2× counterfactual error enrichment, and ≥10% relative reduction in selective risk at matched coverage against **each** of the corrected cascade and strongest eligible standalone. Require pooled benefit with consistent direction in at least four of five folds, fold coverage SD ≤0.05, and measured degradation when either model’s evidence is removed. Register the endpoint and margin for that ablation and the treatment of zero reference risk or infeasible matches. Report fold-specific rules, cuts, class support and paired uncertainty using shared draws. Promote feature-conditioned abstention only if both the arm-level criteria and the registered incremental comparison against the score-based policy are satisfied. Otherwise retain the simpler qualifying policy or corrected reference and record the disposition. Preserve full coverage, inconclusive comparisons and failed branches in the final table.

### Commit 6 — Validate, Freeze and Hand Off

- [ ] Apply the registered full-training procedure once for each qualifying architecture. Bind the trained decision stage, corrected upstream parents, score contracts, policy locks and traces in the artifact manifest. Replay eligible original inputs through ordinary inference after reload and verify each action, including conflicts and abstentions where applicable. For qualifying feature-conditioned policies, bind feature contracts, predicates, support and action logic; verify feature-conditioned abstention traces after reload. Run comprehensive Windows regression, artifact and trace checks, clean-kernel notebook execution and final packaging. Report distinct test counts and preserve historical artifacts.
- [ ] Publish a per-arm selection table with the PR 47 reference, architectures tried or skipped, operating range, complementary value, fold stability, compute, fallback and unresolved limitations. For every executed architecture, report complete system-level prediction and abstention metrics under the matched PR 47 comparison contract, including negative results. Authenticate the end-to-end held-out development scoring path from original inputs through the corrected upstream producers and the new final decision stage; reuse compatible sealed upstream streams and require raw-input replay fidelity rather than unnecessary refits. Distinguish development scoring from full-training artifact freeze and deployment validation. Preserve the corrected reference for any arm with no qualifying alternative. Register comparison amendment v1.2.0 against v1.1.0 before any downstream test-side use of new architectures or PR 46 references. Name PR 47 and PR 48 identities, roles, populations, denominators, coverage matching, contrast families, margins and multiplicity, including any qualifying feature-conditioned policy and its matched score-based contrast. Leave independent generalization and deployment claims to evidence for the exact policy.

**Deliverable.** A reproducible decision for each arm on whether a selective architecture improves on the corrected four-stage cascade, with executable artifacts for qualifying designs, fit-free notebook evidence and explicit dispositions for negative or unresolved results.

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

**Phase 3 economic-utility handoff.** Preserve the frozen Phase 2 architecture and policy identities, predictive abstention reasons, comparison contracts and reproducible scoring paths, including the designated linear-arbiter reference, applicable PR 46 references, corrected four-stage GLASS and OPAQUE cascades, and qualifying alternative architectures. Phase 3 owns common economic evaluation and any subsequent cost-sensitive reoptimization, including customer-dependent value, outreach costs, economic non-contact, business-specific review costs and utility-driven thresholds. Preserve the existing PR 45/46 reviewer scenarios in Phase 2. Establish economic comparisons on the frozen references before changing their architectures or policies; register any revised policies as separate variants. Do not equate predictive abstention with a business decision not to contact a customer, and do not use retrospective contact outcomes or duration as pre-contact predictors.

---

## PR 49 — Comparison-Ready Notebooks and Developer Configuration

**Objective:** Finalize the GLASS and OPAQUE notebooks and developer configuration for the corrected PR 47 four-stage cascades and any qualifying PR 48 selective architectures. Preserve the historical reproduction paths.

- [ ] Consolidate verbose notebook outputs into concise stage summaries.
- [ ] Build or reuse shared plotting and diagnostic utilities.
- [ ] Present architecture diagrams, feature and voter contributions, and performance results.
- [ ] Show Pass 1, Pass 2 and uncertain routing where applicable. Trace the final positive, negative or abstain action separately so an intermediate deferral remains distinguishable from a final abstention.
- [ ] Include coverage, calibration, and stage-level diagnostics.
- [ ] Label the PR 39 and PR 45 historical four-stage controls, PR 46 experimental references, corrected PR 47 cascades and qualifying PR 48 alternatives. Carry forward each configuration’s operating range, score semantics, artifact scope and exact-policy transfer disposition.
- [ ] Consolidate research cells in Training Research and prepare reusable tables and plots for the PR 51 Comparative Analysis Notebook. Read authenticated PR 47–48 results and remove duplicate training and evaluation logic.
- [ ] Reproduce Phase 1 from the Phase 1 tag: its reproduction tooling depends on the PR 39 notebook cell headers.
- [ ] Standardize comparison-ready artifact manifests and loaders.
- [ ] Run both notebooks in clean kernels. Verify reproduction against the frozen artifact and batch-scoring contracts, with the recorded tolerances and limitations.
- [ ] Extend the PR 45 developer configuration to three- or four-stage architectures and positive, negative and abstention traces. Show each preset's operating range, adoption status and transfer status.
- [ ] Freeze and tag the comparison-ready optimized cascade implementations.

**Deliverable:** Two finalized cascade notebooks, a documented developer configuration, and a versioned, reproducible comparison baseline.

---

## PR 50 — Repository and Configuration Consolidation

**Objective:** Resolve remaining technical debt, consolidate the repository and its configuration, and establish a clean, reproducible foundation for Phase 3 comparative research.

- [ ] Review and resolve or formally disposition all remaining deferred engineering tasks, excluding the optional lightweight GLASS development utility.
- [ ] Investigate and address the Joblib/Loky shutdown traceback, subject to upstream compatibility and validation.
- [ ] Measure repository size, lines of code, duplication, and artifact inventory before consolidation.
- [ ] Consolidate duplicated code, utilities, tests, documentation, and unnecessary infrastructure.
- [ ] Consolidate stage configuration behind the developer configuration surface established in PR 49, preserving historical configurations and replay.
- [ ] Remove obsolete code, dependencies, and redundant computation while preserving required compatibility.
- [ ] Consolidate research-log organization and archive redundant artifacts without destroying historical scientific evidence.
- [ ] Preserve run identities, checksum integrity, artifact compatibility, historical reproduction paths, and frozen comparison contracts.
- [ ] Measure and document repository size and complexity reductions.
- [ ] Finalize repository structure, navigation, README, and public-facing documentation.
- [ ] Run comprehensive regression, reproducibility, and artifact-integrity validation to confirm that consolidation preserves accepted scientific behavior.
- [ ] Review Phase 2 deliverables and deferred-task resolutions, and verify readiness for Phase 3.
- [ ] Freeze and tag the finalized Phase 2 repository.

**Deliverable:** A consolidated, validated, publicly presentable research repository with minimal technical debt, preserved scientific provenance, and a reproducible Phase 2 comparison baseline.

**Phase 2 completion gate:** Verify by arm that the corrected PR 47 four-stage cascade executes from eligible original inputs, reproduces its sealed results and has comparable predictive, calibration and selective metrics. Account for every PR 48 branch as qualified, failed, inconclusive or unopened with justification. For each executed alternative, report complementary-model value, abstention quality, operating stability and trace fidelity, including mathematical reconstruction for GLASS. Full coverage and retention of the corrected reference are legitimate outcomes. Separate unresolved scientific objectives from missing required executions or evidence. Record each gap, owner and claim boundary before tagging. The optional lightweight GLASS utility is outside this gate.

---

## Phase 3 — Comparative Research and Robustness

**Objective:** Compare the finalized cascades and standalone models under the registered protocol, with robust statistical analysis and explicit claim boundaries.

## PR 51 — Controlled Cascade Comparisons

### Comparison Infrastructure

- [ ] Establish the Comparative Analysis Notebook.
- [ ] Load frozen artifacts for comparison and reuse authenticated development results. The outstanding historical crossover fit below is the sole training exception within PR 51.
- [ ] Enforce feature, split, model, and provenance compatibility, and reject stale or mismatched artifacts.
- [ ] Add targeted tests for comparison loaders and metric calculations.
- [ ] Implement the questions, metrics and result schemas registered in PR 45 Step 5C under v1.1.0. Authenticate PR 48’s prospective v1.2.0 amendment before test-side use of PR 46 references, corrected PR 47 cascades or qualifying PR 48 architectures. Apply each contrast only to its named artifacts, population and policy. Report results on the previously exposed test split as controlled comparisons with that limitation.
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
- [ ] Test whether stage-removal effects persist across the registered sensitivity conditions. Reuse the PR 47 stage comparisons and any PR 48 matched evidence ablations as the development reference.
- [ ] Decision-threshold sensitivity.
- [ ] Abstention and coverage sensitivity.
- [ ] Tuning-budget sensitivity.
- [ ] Router-contract and feature-binning sensitivity, including NSD/ECI drift using PR 42 evidence.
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

- [ ] **Cross-platform compatibility (planned for PR 49)** Evaluate Windows, Linux, and macOS portability, including LF/CRLF, paths and notebook execution. Fix reproducible blockers in touched PR 44 paths with focused checks. Defer platform-wide CI and dependency changes to separate work.
- [ ] **PuLP 4.x migration (planned for PR 50)** PuLP 4.0 removes the bundled CBC binary and `PULP_CBC_CMD`, from which `ilp_builder.py` reads its pinned CBC path (`_BUNDLED_CBC`). CBC then comes from the `pulp[cbc]` extra or a `cbc` executable on `PATH`, possibly a different build from CBC 2.10.3, and PuLP 4.0 changes other modelling and solve APIs (see its 3.x-to-4.0 migration guide). Migrating requires a dependency change, a new solver pin, and solver-parity validation against the accepted Stage 2 selections (objectives, termination statuses, time-limit and feasible-but-not-optimal outcomes, and the CBC log parsing in `parse_cbc_log`), as a separately versioned Stage 2 change. Until then, keep `pulp>=2.8,<4`.
- [ ] **Joblib/Loky shutdown traceback (planned for PR 50)** On Windows (Python 3.14.3, Joblib 1.6.0 with vendored Loky 3.6.0, ipykernel 6.31.0), the Joblib/Loky resource tracker can print a `KeyError` traceback for a `joblib_memmapping_folder_` entry during kernel shutdown, after notebook execution has completed. Local reproduction supports a shutdown-order conflict: ipykernel terminates the tracker, and Joblib's exit-time cleanup restarts it with an empty registry. No effect on notebook results, accepted artifacts, or execution records has been observed, and no repository change is required (`research_logs/pr41/pr41_loky_resource_tracker.md`). [Joblib PR #1829](https://github.com/joblib/joblib/pull/1829) concerns temporary-folder registration and cleanup and may address it; before upgrading Joblib, repeat the isolated reproduction with the candidate release.
- [ ] **Repository consolidation (PR 50)** Execute the consolidation and Phase 2 completion gate specified above after the PR 49 notebook and developer configuration freeze. Preserve historical scientific evidence and all accepted replay paths.
- [ ] **Lightweight GLASS development utility (optional feature)** A small command-driven tool (`run script`, `run notebook`, `run cell`, `apply test`, `scan artifacts`) that reuses existing Python, pytest, notebook, and artifact utilities, protects accepted artifacts, never retrains unexpectedly, and leaves Git operations to Git. Evaluate when its workflow benefit justifies implementation.
