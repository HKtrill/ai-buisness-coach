# Roadmap

**Numbering:** PR 46 was inserted during PR 45. Corrected cascade integration then became PR 47, moving selective architecture development to PR 48. The notebook, consolidation, comparison, standalone, robustness and export PRs were planned as PRs 47–52 and are now PRs 49–54, in that order. Sealed records, artifact identities and comparison keys keep their historical identifiers: `contrasts.pr49` is executed by PR 51, and PR 42's temporal handoff to PR 49 now belongs to PR 53.

**Completed:** PR 48 closed without a qualifying selective architecture, so the corrected PR 47 cascades remain the references. Its [research log](../research_logs/pr48/README.md), [final validation](../research_logs/pr48/step6_final_validation.md) and [closure of the correction cycle](../research_logs/pr48/step4a/correction_cycle.md) hold the evidence and decisions. Closing PR 48 did not complete Phase 2; PR 50 owns that gate.

## Phase 2 — Research Organization, Training Research, and Optimized Cascades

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

**Developer guide.** The [developer guide](developer_guide.md) teaches the environment by examples; the [configuration reference](developer_configuration.md) lists every setting. Commits 3B to 7 extend the guide in the same commit whenever they add a function for developers. Its examples must run, and it describes nothing that does not work yet. At the end, another developer can use the environment with the guide alone, without help from the owner and without knowing the project's history.

### Commit 1 — Roadmap Planning and Implementation Specification

#### Step 1A — Independent investigation

- [x] Audit the notebook execution paths, identity restrictions, reusable implementation, compute costs and downstream scope. Reconcile the independent reviews. [Planning record](pr49_planning.md)

#### Step 1B — Adopt the specification

- [x] Record the accepted decisions on notebook placement, reproduction contracts, the Phase 1 source, configuration profiles and artifact distribution, with the repository conflicts found and their corrections. Update this roadmap, the PR 50 handoff, the deferred items and the [developer configuration page](developer_configuration.md). [Decisions](pr49_planning.md#1-decisions) · [Identity evidence](pr49_planning.md#15-evidence-for-commit-1)

### Commit 2 — Authenticated Reference Access and Reproduction Gate

#### Step 2A — Manifest and loaders

- [x] Publish one comparison manifest covering the PR 39 and PR 45 controls, PR 46 references, corrected PR 47 cascades and preserved PR 48 policies. For each, record role, digest, input schema, score meaning, policy, operating range, population, adoption status, transfer status and test-side eligibility. Derive it from existing records without copying or re-freezing an artifact. [Manifest and loaders](../cascade_workbench/README.md)
- [x] Verify each artifact's digest before deserializing it, then its parents, schema, partition and row identities. Refuse stale, mismatched or test-side requests with a clear reason. Wrap the existing PR 47 and PR 48 readers. *On Windows, 157 accepted files matched their digests and all 74 offered references loaded (run `step2a_20261226_200830`).*
- [x] Label the PR 39 path and pinned PR 38 router as historical in the README and [notebook map](notebook_map.md), including their exposed split and historical encodings. Never combine their results with corrected ones.

#### Step 2B — Reproduction gate and environment

- [x] Implement the zero-fit reproduction gate for both arms from the [registered comparison contracts](pr49_planning.md#3-reproduction-gate). Stored digests, identities and discrete values must match exactly. So must every float whose contract is exact, including features, history, fallback flags and `R.cut`. Only eligible recomputed scores and trace sums may use their registered tolerances. Keep PR 47's serial fixture exact on every channel. [Gate](../cascade_workbench/README.md#the-reproduction-gate)
- [x] Report each pass as *exact* or *tolerance-qualified*, with the largest difference per field and whether each recomputed digest is equal. Report retraining agreement separately, by stage; it is never a gate.
- [x] Bind each gate result to its artifacts, records, population, code, environment and contract version, and treat it as stale when any of them changes. A failed, stale or missing gate allows inspection and labelled diagnostics. It blocks accepted experimental evidence, reference-relative claims and comparison-ready status.
- [x] Publish the recorded reference package versions as a constraints file and show any mismatch at startup. Make store locations configurable, and verify paths and LF/CRLF handling in the new code. [Environment](../cascade_workbench/README.md#the-environment)
- [x] Verify the Phase 1 source `3aeb36f571ea1380b6ccb61f37e22b88e0038edd` by identity in a separate worktree. Reuse its [authenticated execution records](pr49_planning.md#4-phase-1-reproduction), which already establish the reproduction. Do not run its `preflight` command, because that step evaluates the exposed test split. Keep the tag `phase1-baseline-2026-11-17` and document why its code differs. [Identity check](../cascade_workbench/README.md#phase-1-identity). *Verified on the research machine (run `step2b_20261226_235423`).*
- [x] Pass the gate for both arms on the research machine. *GLASS passed within registered tolerances and OPAQUE passed within registered tolerances (run `step2b_20261226_235423`).* [Acceptance](../cascade_workbench/records/step2b_acceptance.json)

**Acceptance.** Both arms pass the gate on Windows. Tampered files, rows, schemas, parents and exact-contract fields are refused in tests, and each staleness trigger has a test.

### Commit 3 — Configuration and Isolated Experiment Engine

#### Step 3A — Configuration layer

- [x] Define one validated schema with two dimensions: *decision-policy* settings that act on existing scores, and *architecture and training* settings that need a partial or complete refit. Class every parameter as editable without a fit, editable with a refit, frozen, or unsupported. Refuse settings that no code reads. [Classes](developer_configuration.md#classes-of-settings)
- [x] Before anything runs, show the effective settings, defaults, provenance, dependencies, what must be refitted and the expected computation. Extend the [developer configuration page](developer_configuration.md) with the same classes.
- [x] Provide the profiles `legacy`, `reference`, `conservative`, `balanced`, `aggressive` and `custom`. Read `reference` from the PR 47 registration; only it reproduces sealed results. `custom` exposes the supported [stage settings of both architectures](pr49_planning.md#5-configuration), not only the decision policy.
- [x] Define the three presets as zero-fit examples on the existing PR 47 margin policy: 0.60×0.60, 0.80×0.80 and 0.90×0.90. The two values are the requested shares of issued positive and issued negative calls to retain. They are not probability thresholds. The names imply no qualification, superiority, deployment readiness or optimality, and equal values do not make a fair comparison between arms.
- [x] Record values, provenance, outer exposure, operating range, qualification, adoption and transfer status separately for every profile.
- [x] Represent, validate and plan the four-stage reference, replay of the preserved PR 48 three-stage designs, and an experimental Stage 2 bypass that marks every row uncertain and refits Stages 3 and 4.
- [x] Tell experiments apart that could be confused. The Stage 2 bypass lets PR 47's registered procedure choose Stage 3 again; with a [fixed Stage 3 choice](developer_configuration.md#leaving-out-the-router) it is another experiment. With a changed Stage 2 floor, a development contract accepts or refuses the router fits, and not the [registered one](developer_configuration.md#stage-2-contracts).
- [x] Start the practical [developer guide](developer_guide.md), apart from the configuration reference. The tests run its examples and compare their outputs with the page.

#### Step 3B — Execution, isolation and history

*Accepted on the research machine on 28 December 2026 (run `step3b_correction_20261228_142414`).* [Acceptance](../cascade_workbench/records/step3b_acceptance.json) · [How experiments are built](../cascade_workbench/README.md#experiments)

- [x] Execute stages one at a time through the unchanged PR 47 procedures. Run fits in spawned workers under the registered environment, and only after explicit confirmation of the plan that was shown.
- [x] Support the four-stage reference, replay of the preserved PR 48 three-stage designs, and the experimental Stage 2 bypass in execution. Trace positive, negative and abstain actions. Keep the bypass apart from a bypass with a fixed Stage 3 choice in every record and result.
- [x] Keep the identity and the requirements of the registered and of the effective Stage 2 contract in every experiment record. Only the effective one decides whether a router fit is accepted. Where router fits exist, report whether they met the registered requirements beside the experimental ones.
- [x] Reuse sealed parents through an overlay keyed on effective settings, context, parents, code and environment. A change must refit the affected stage and its dependents, and nothing else. Refuse downstream results whose parents changed.
- [x] Keep [separate identities](pr49_planning.md#6-execution-identities-and-counting) for the configuration, the effective execution specification, each attempt, each artifact, and parent or resumed work. Equivalent notebook and terminal requests resolve to the same specification. Every attempt keeps its own record, including failed and interrupted ones.
- [x] Report distinct configurations, repeated, failed and resumed attempts, and outer-scoring events as separate counts. K keeps its registered meaning: distinct candidates of an arm that reached outer scoring. Resumed or repeated work never raises it, and PR 48's recorded K does not change.
- [x] Extend the [developer guide](developer_guide.md) with running a plan, confirming its fits, following and resuming an attempt, finding earlier experiments and reading their results.
- [x] Write experiments outside the repository, once, to paths resolved before every check. Protect sealed stores, records and accepted artifacts from the [isolation cases](pr49_planning.md#7-artifact-isolation): relative paths and traversal, symbolic links, junctions, hard links, existing files, interrupted writes, concurrent attempts and stores outside the repository. *Junctions are tested on Windows. Symbolic links are tested on Linux, because the account of the research machine may not make them.*

**Acceptance.** Every row of the [training-path](pr49_planning.md#8-training-path-validation) and isolation tables assigned to this commit passes. In particular:

- both arms train end to end on bounded fixtures, from raw rows through corrected cross-fitting, Stage 3 locks and Stage 4 locks;
- each editable parameter demonstrably reaches its estimator, and an XGBoost-only change refits Stage 3 onward and nothing else;
- one real OPAQUE outer context is refitted, and its agreement with the sealed models is reported by stage.

*Met: all 118 editable settings reach what they should, and the refit of `outer_0` repeats every compared value of Stages 1 to 3. It is a labelled diagnostic of one context.* [Results](pr49_planning.md#8-training-path-validation)

### Commit 4 — OPAQUE Notebook and Shared Presentation

#### Step 4A — Shared diagnostics and figures

*Accepted on the research machine on 28 December 2026 (run `step4a_20261228_215041`).* [Acceptance](../cascade_workbench/records/step4a_acceptance.json) · [How exhibits are built](../cascade_workbench/README.md#presentation)

- [x] Consolidate the existing PR 46–48 plotting and reporting functions behind one style. Add architecture diagrams, stage summaries, calibration and ranking panels, route and action tables, risk–coverage views, configuration comparison, and runtime tables.

#### Step 4B — OPAQUE cascade notebook

*Accepted on the research machine on 29 December 2026 (run `step4b_20261229_141314`, and `step4b_20261229_151240` for failures).* [Acceptance](../cascade_workbench/records/step4b_acceptance.json) · [Notebook](../cascade_workbench/notebooks/opaque_cascade.ipynb) · [How it is built](../cascade_workbench/README.md#the-notebooks-and-their-stages)

- [x] Execute the corrected MLP, two-pass RF router, XGBoost and Meta-XGBoost stage by stage from raw training rows, using the as-of features. Default to zero-fit replay, and offer the genuine training and cross-fitting path on confirmation. Mark replay, inference and training on every result.
- [x] Use the [twelve-section structure](pr49_planning.md#9-notebooks). Keep each stage in its own cells, so it can be inspected, configured and executed on its own where supported. Do not hide the cascade behind one orchestration cell.
- [x] Show feature and voter contributions, router bands, stage-level diagnostics and changes against Stage 3. Keep Stage 2 `uncertain` distinct from final `abstain`. Trace individual customers from features to action. Show calibration only for probability outputs.
- [x] Give each stage one concise summary, with technical detail optional. Label a one-context refit as a diagnostic: a system-level result for one fold needs five contexts.
- [x] Extend the [developer guide](developer_guide.md) with the OPAQUE notebook: open it, replay it without a fit, change a stage and refit it.

**Acceptance.** The zero-fit replay passes the gate. Two clean-kernel executions agree exactly on every scientific output: tables, predictions, routes, actions, metrics and figure data. Only declared metadata, such as timestamps, run IDs and times, may differ, and it is stored separately.

*Met: without a fit, the single stages repeat all 22 registered comparisons from the raw rows. The largest difference is 3.3 × 10⁻¹⁶, in sums of the network and the forests. Two clean kernels gave the same 4,007,974 values, the same 21 figures, and the same text in all 78 cells but for a time or a path.* [Evidence](pr49_planning.md#9-notebooks)

### Commit 5 — GLASS Notebook and Stage 2 Development Environment

#### Step 5A — GLASS cascade notebook

*Accepted on the research machine on 30 December 2026 (run `step5a_20261230_123811`, and `step5a_20261230_142953` for failures).* [Acceptance](../cascade_workbench/records/step5a_acceptance.json) · [Notebook](../cascade_workbench/notebooks/glass_cascade.ipynb) · [How it is built](../cascade_workbench/README.md#the-notebooks-and-their-stages) · [Guide](developer_guide.md#17-work-in-the-glass-notebook)

- [x] Execute the corrected LR, two-pass symbolic router, EBM and weighted formula in the same structure. Show fired rules, EBM terms, formula contributions and the reconstructed decision, with the registered trace tolerance.
- [x] Report solver status and gap wherever a router is shown. Explain the PR 47 recovery rules before training a context that needed them.

#### Step 5B — Stage 2 development environment

*Accepted on Windows on 1 January 2027.* See the [acceptance record](../cascade_workbench/records/step5b_acceptance.json) and [results by setting](pr49_planning.md#10-glass-stage-2-laboratory). [Notebook](../cascade_workbench/notebooks/glass_stage2.ipynb) · [How it is built](../cascade_workbench/README.md#the-workshop-of-the-glass-router) · [Guide](developer_guide.md#18-work-on-the-rules-of-glass)

- [x] Integrate the [PR 48 Stage 2 development notebook](../research_logs/pr48/glass_stage2_development.ipynb) through its existing functions: Pass 1 and Pass 2 controls, zero-fit replay, the exhaustive frontier, optional ILP solving, and fitting-side experiments only on explicit confirmation.
- [x] Correct its inherited display defect in the new integration. In cell `g2dev-18`, two uses of `dict(fold=k, **d)` raise a `TypeError` because the generation records already contain `fold`. Check that each recorded fold agrees with its enclosing fold and stop on a contradiction. Leave the historical notebook and sealed helpers unchanged.
- [x] Extract the main cascade's Pass 2 population from the sealed routers. Keep it separate from the GLASS-A0 filter remainder on every output. R-1's frontier describes the latter and does not transfer.
- [x] Report rejected candidates by gate with G-1's recorder, together with rule coverage, overlap, subscriber leakage and the complete-candidate versus locked-policy result. Check score-predicate edges against outer calibrated scores.
- [x] Support manual exploration around Pass 2 union precision 0.25–0.33 and Pass 1 union NPV 0.95–0.957, showing the active baseline beside each value. The main cascade uses 0.30 and 0.95, GLASS-A0 0.33 and 0.957, and R-1 0.20 and 0.95. These are examples, not adopted settings ([R-1 outcome](../research_logs/pr48/step4a/glass_r1.md#167-what-r-1-establishes)).
- [x] Extend the [developer guide](developer_guide.md) with the GLASS notebook and the Stage 2 development environment.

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
- [ ] Extend the [developer guide](developer_guide.md) with the bounded search, the reusable tables and figures, and the platforms that were verified.

### Commit 7 — Validation, Freeze and Handoff

#### Step 7A — Validate

- [ ] Run each new notebook in two clean kernels. Repeat the gate, artifact, loader and batch-scoring checks with the recorded tolerances and limitations.
- [ ] Run comprehensive Windows regression with each suite in its own process. Report distinct counts, known failures and skips. Verify that every PR 47 and PR 48 binding is unchanged.
- [ ] Repeat the Phase 1 identity check. Re-executing Phase 1 is not required. It would open the historical test side and needs separate, explicit authorization.

#### Step 7B — Freeze and hand off

- [ ] Freeze the comparison manifest and reference configuration. Register and package the executed notebooks. Prepare the tag for the owner to create.
- [ ] Audit the minimum [reference artifact sets](pr49_planning.md#11-reference-artifact-distribution) for sizes, dependencies, redistribution terms, retained training rows, private paths, serialization risk, package versions and provenance. Then prepare the release assets with their digests. Do not package whole research stores, and publish nothing without explicit authorization.
- [ ] From a fresh clone with no research stores, install the recorded environment, verify the prepared assets, pass the gate and run both notebooks without a fit.
- [ ] Follow the [developer guide](developer_guide.md) from a fresh clone, using nothing else, and correct every gap.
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
- [ ] Clean up the documentation and presentation of the five main notebooks: [Exploratory Feature Research](../feature_research/exploratory_feature_research.ipynb), [Feature Research](../feature_research/feature_research.ipynb), [Training Research](../feature_research/training_research.ipynb), [Black Box Cascade](../blackbox_pipeline/blackbox_cascade.ipynb) and [Glass Box Cascade](../glass_pipeline/glass_cascade.ipynb).
  - Make the Markdown concise and remove redundant explanations.
  - Add the corresponding Markdown cell wherever a code cell has none.
  - Number the cells consistently, and use the same headings and formatting in all five.
  - Check every statement against the code and the accepted results, and correct what is inaccurate or out of date.
  - Preserve scientific behavior, accepted results, visualizations, historical reproduction and the identity bindings that apply. Change a bound notebook only together with its [bindings](pr49_planning.md#2-conflicts-with-the-repository), as in the item above, and never edit an executed copy. A notebook that is retired keeps its bytes, and the cleanup then applies to its replacement.
- [ ] Correct two historical tests together with PR 47's identity check, which pins every file under `tests/` and both PR 39 cascade notebooks (`pr47_validation/history.py`): the notebook-manifest test that allows only two notebooks without an accepted execution, and the recovery fixture in `tests/corrected_cascade/test_step3b_recovery.py` that leaves its hook on `ILPRuleSelector` ([causes](../research_logs/pr48/README.md#commit-6--final-validation-and-handoff)). Then retire the registered exception in `selective_cascade/completion/regression.py` and PR 49's expectation for the same test; the Commit 6 record keeps the definitions it used.
- [ ] Replace the rule in `selective_cascade/completion/comparison.py` that treats any `research_logs/` folder numbered 49 or higher as a test-side comparison. It must be settled before PR 51 writes its records.
- [ ] Resolve the findings PR 49 leaves in sealed or shared files: solver child processes that outlive a timed-out worker on POSIX (`router_r4.py` and `router_outer.py`), the `g2dev-18` display defect in the historical Stage 2 notebook, and the packages used but not declared in `requirements.txt` (`nbclient`, `nbformat` and `threadpoolctl`) ([findings](pr49_planning.md#13-platforms)).
- [ ] Measure and document repository size and complexity reductions.
- [ ] Finalize repository structure, navigation, README, and public-facing documentation.
- [ ] Run comprehensive regression, reproducibility, and artifact-integrity validation to confirm that consolidation preserves accepted scientific behavior.
- [ ] Review Phase 2 deliverables and deferred-task resolutions, and verify readiness for Phase 3.
- [ ] Freeze and tag the finalized Phase 2 repository.

**Deliverable:** A consolidated, validated, publicly presentable research repository with minimal technical debt, preserved scientific provenance, and a reproducible Phase 2 comparison baseline.

**Phase 2 completion gate:** Verify by arm that the corrected PR 47 four-stage cascade executes from eligible original inputs, reproduces its sealed results and has comparable predictive, calibration and selective metrics. Account for every PR 48 branch as qualified, failed, inconclusive or unopened with justification. For each executed alternative, report complementary-model value, abstention quality, operating stability and trace fidelity, including mathematical reconstruction for GLASS. Full coverage and retention of the corrected reference are legitimate outcomes. Separate unresolved scientific objectives from missing required executions or evidence. Confirm that the preservation audit is clean or every exception is recorded, and that each executed PR 48 policy carries its disposition under the five-level taxonomy. Report any promising but unstable result with its evidence gap. Record each gap, owner and claim boundary before tagging. The optional lightweight GLASS utility is outside this gate.

---

## Phase 3 — Comparative Research and Robustness

**Objective:** Compare the finalized cascades and standalone models under the registered protocol, with robust statistical analysis and explicit claim boundaries. Phase 3 is also intended to own the economic evaluation described in the economic-utility handoff below. It will use documented, research-backed assumptions, registered before use, with sensitivity analysis and contact-all, contact-none and random-targeting baselines, and it will report simulated savings separately from observed outcomes. The economic evaluation complements the interpretability–performance comparison and does not replace it. Phase 3 reports H1 (competitive interpretable models) and H2 (value beyond the strongest component under equivalent selection opportunities) separately, and characterizes the gap at each level of comparison. Economic requirements recorded in PR 48 Step 4A:
- Register the scenario grid (value per subscription, contact and review costs, or EMP-style parameter distributions) and the analysis before computing further economic figures on the exposed rows.
- Compare each policy at its own fitting-locked economic threshold, with paired intervals; treat abstention as a third, costed action; include contact-all, contact-none and random baselines.
- State the causal assumption: every row was contacted, so "missed subscription value" assumes an uncontacted subscriber would not have subscribed; treat it as a sensitivity parameter.
- Instance-dependent value (Correa Bahnsen et al. 2015) needs `balance`, which `bank-additional-full.csv` lacks. Simulated values are reported as scenarios; values derived from features measure the assumed mapping. `bank-full.csv` is a related version of the same campaigns, not an independent replication.
- Report value-weighted recall with its prior art (value detection rate, amount-weighted recall), always beside net value, precision and recall.

**Economic-utility handoff (from PR 48).** Preserve the frozen Phase 2 architecture and policy identities, predictive abstention reasons, comparison contracts and reproducible scoring paths, including the designated linear-arbiter reference, applicable PR 46 references, corrected four-stage GLASS and OPAQUE cascades, and qualifying alternative architectures. Phase 3 owns common economic evaluation and any subsequent cost-sensitive reoptimization, including customer-dependent value, outreach costs, economic non-contact, business-specific review costs and utility-driven thresholds. Preserve the existing PR 45/46 reviewer scenarios in Phase 2. Establish economic comparisons on the frozen references before changing their architectures or policies; register any revised policies as separate variants. Do not equate predictive abstention with a business decision not to contact a customer, and do not use retrospective contact outcomes or duration as pre-contact predictors. Credible alternatives with meaningful predictive trade-offs are intended to remain available to this evaluation. The rule that selects them is `retention.designation` of `pr48-decision-contract` 1.1.0, applied in PR 48 Commit 5. Under that contract, every executed policy and comparator is preserved, uncapped, with its row-level outer and fitting-side scores, routing, abstention reasons, locks and models; Phase 3 designation is capped and frozen before any economic scenario is computed. Failing a PR 48 predictive criterion does not by itself establish economic inferiority or remove an architecture from preservation.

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
