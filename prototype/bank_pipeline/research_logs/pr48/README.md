# PR 48 research log

**Start here.** This log keeps every commit's account in order, so earlier sections describe the rules and plans of their time.

| To find | Read |
|---|---|
| The final decision, exit criteria and handoff | [Commit 6](#commit-6--final-validation-and-handoff) |
| The evidence as a notebook, without a fit | [final_evidence.ipynb](final_evidence.ipynb) |
| Results, dispositions and the Phase 3 designation | [Commit 5](#commit-5--operating-policies) |
| How the corrections ended | [Step 4A closure](step4a/correction_cycle.md) |
| What each model's evidence shows | [Step 4B](step4b_model_evidence.md) |
| The rules in force | [Decision contract 1.0.0](decision_contract_v1.json) as amended by [1.1.0](decision_contract_amendment_v1_1.json); [1.2.0](decision_contract_amendment_v1_2.json) covers R-1 alone |
| The rules for later test-side comparisons (PR 51) | [Comparison amendment 1.2.0](comparison_amendment_v1_2.json), a different document from the decision-contract amendment with the same number |
| What is stored, audited and backed up | [Preservation audit](step4a/preservation_audit.md) |
| How to run everything again | [Reproducing PR 48](#reproducing-pr-48) |

## Commit 1 — Decision contract and PR 47 reference comparisons

**Status.** Registered before any PR 48 prototype is implemented, fitted, locked or scored. Zero estimator fits. The [decision contract](decision_contract_v1.json) (canonical SHA-256 `87130350…`, pinned in `selective_cascade/pin.py`) fixes the references, constraints, decision semantics, prototype authorizations, feature-conditioned abstention, comparison and continuation rules, budgets and the full-training procedure. The [reference record](c1_20261219_171459/reference_comparisons.json) (content `899affb6…`) recomputes every PR 47 number the contract cites from the tracked PR 47 records. `contract.authenticate` runs first in every command: it checks comparison specification 1.0.0 and amendment 1.1.0 through the existing PR 46 reader, the PR 47 registrations and parent records, the designated standalone cells' Step 5A records (chained to the authenticated handoff), and it cross-binds every row-archive digest to the tracked manifests. The record was written in the Linux sandbox and becomes authoritative after a Windows `--verify` receipt.

All PR 48 evidence is training-side development evidence on the 32,033 common outer rows (3,697 subscribers) of PR 47. The 917 cold-start rows (15 subscribers) stay outside the population. The contract uses PR 47 outcomes that are already sealed, and says so. The exposed final test population and every spent transfer allocation stay closed.

### Corrected references

| Arm | Native precision | Native NPV | Native effective recall | Native risk (FP + 2 FN per row) | Standalone comparator |
|---|---:|---:|---:|---:|---|
| GLASS | .2405 | .9519 | .7290 | .3283 | `ebm_engineered` (F2 .5556) |
| OPAQUE | .4124 | .9462 | .6137 | .1901 | `xgb_engineered` (F2 .5594) |

* **Full-coverage comparator calls** are the PR 47 native calls (`step5b_arrays` `glass.native` / `opaque.native`, digests in the contract). They anchor the recall concession and error enrichment, and they are the fallback for any arm without a qualifying alternative.
* **Selective reference curve.** The native calls abstain under PR 47's reliability and margin orderings, with whole ties. At matched coverage, the lower of the two risks is used, which is conservative for PR 48.
* **Standalone.** The comparator is the PR 47 Commit 6 designation, the strongest cell by full-coverage F2. GLASS can use only the interpretable cells. Both designated cells kept full coverage under their own Step 5A policy. Their matched-coverage curve is their own confidence ordering, computed with zero fits from the Step 5A archives. The F2 margins between cells are small, and AP was never recorded for the standalones.

### Constraints

Coverage is maximized subject to all three floors. Coverage below 0.50 is diagnostic only. Full coverage is an eligible result.

| Arm | Precision | NPV | Automatic effective recall | Largest recall concession | PR 47 reference at these floors |
|---|---:|---:|---:|---|---|
| GLASS | ≥ .33 | ≥ .957 | ≥ .63 | 9.87 points, 365 subscribers | `F.grid.margin@0.60x0.70`: coverage .6559, precision .3361, NPV .9577, recall .6411, risk .2789 |
| OPAQUE | ≥ .45 | ≥ .952 | ≥ .52 | 9.36 points, 346 subscribers | `F.grid.margin@0.80x0.70`: coverage .7335, precision .4517, NPV .9531, recall .5375, risk .1789 |

* **Precision.** The starting values are kept.
* **GLASS recall.** The floor rises from .59 to .63. The starting value would concede 13.88 points (513 subscribers), above the ten-point limit. Phase 2 has no business justification to offer for a larger concession.
* **NPV.** The starting NPV values cannot be reached by any PR 47 locked policy in the 50–98% range when the other floors are also met. GLASS reaches .967 only at 37.6% coverage, and OPAQUE never reaches .963. The floor is therefore native NPV plus the 0.005 protocol margin, rounded up.
* **Achievement.** Only exact achievement of all three floors counts as "met". A precision or NPV shortfall within one binomial standard error (.006/.002 for GLASS, .008/.002 for OPAQUE) is classified "near-feasible", which is descriptive: the disposition is "inconclusive: near-feasible", never qualified. Recall has no tolerance.
* **Floors are minimums, not ceilings.** Attainment of the starting NPV values (.967, .963) is still reported for every executed policy.
* **Reference operating point.** Each reference point was selected on the outer rows it describes, which flatters the reference. None of PR 47's fitting-side lock families (F.split, J) meets even the precision and recall floors in every fold.

### Remaining limitations and what Commit 2–3 will test

**GLASS.** Stage 4 errs on 87.65% of the 3,442 Stage 1/3 disagreements (10.7% of rows, 31.7% of errors). The formula calls every router Pass 2 row positive and overrides EBM rejections. From Stage 3 to Stage 4 it adds 5,079 false positives and recovers 417 subscribers. Router Pass 1 negatives have NPV .9447, below the native value. Router-state reliability regions were selected in only 2 of 5 folds.

On referral cost, deferring positive calls is a genuine opportunity: at 80% coverage enrichment is 5.92, and loss falls below native in all nine reviewer scenarios. But auto-rejecting the same band (.190) beats review at costs 0.25 and 0.50, so most of this opportunity is over-calling. The negative-side abstention that the NPV floor requires is weakly ordered (enrichment 1.54). Its review value is gone at cost 0.50.

**OPAQUE.** Disagreement barely concentrates errors (16.15% vs 14.37%). 71.1% of Stage 4 errors fall in router Pass 2. Independent class thresholds reach the precision floor at 96.4% coverage, but negative-side abstention barely moves NPV (enrichment 1.13). It loses to the native calls at review cost 0.25 even with a perfect reviewer. H3 was negative in all five folds.

Neither arm closes at Commit 1.

| Prototype | Disposition | Reason |
|---|---|---|
| GLASS-A0 (LR → EBM filter → symbolic three-action ILP arbiter) | authorized | Strong disagreement concentration, and the final stage discards EBM evidence. The router's residual evidence beyond EBM is small: 6.9% subscribers among Pass 2 EBM negatives vs 5.1–5.3% elsewhere. |
| OPAQUE-B0 (MLP → XGBoost → dual one-sided Meta) | authorized, primary | The limitation is asymmetric: precision is reachable, NPV is not under one shared ranking. |
| OPAQUE-A0 (MLP → XGBoost → RF three-action arbiter) | authorized, secondary | The weak disagreement signal does not veto it. The two-pass RF bands gave OPAQUE's largest stratum above the NPV floor (Pass 1 NPV .9594 on 41.6% of rows), and a configuration costs about 1,050 s. |
| GLASS-B, OPAQUE-C | conditional (Commit 4) | Opened only after the initial prototype fails a criterion and the E3 router screen is supported in ≥ 4 of 5 folds. |

### Comparison, continuation and feature-conditioned abstention

**Matched coverage.** For each comparator ordering, the two whole-tie retained sets on either side of the candidate's coverage are taken. A set within 0.005 coverage (about 160 rows) is attainable, and the comparator is the lowest-risk attainable set, so the comparison stays conservative whether risk rises or falls with coverage. With no attainable set the match is infeasible and the contrast is inconclusive; it is never widened or interpolated. Both systems' actions stay fixed on the shared rows for the paired bootstrap (12,000 replicates, seed 4506, stratified by fold × class). The reference and standalone curves are authenticated against their registered digests and sealed, with zero fits, as the first Windows step of Commit 2, before any prototype outer row is scored.

**Multiplicity.** Each evaluated candidate has its own family: R1 (risk vs the corrected reference), R2 (vs the standalone), one ablation per upstream model, plus a routing contrast for GLASS-B / OPAQUE-C and F1 for a feature-conditioned variant (m = 4 or 5, +1). Candidate verdicts use Bonferroni intervals at 1 − 0.05/m. No arm-wide familywise claim is made: the number of candidates K that reached outer scoring is reported, with a descriptive selection-adjusted interval at 1 − 0.05/(mK) for the selected one. Candidates opened after first outer results are development refinements.

**Ablations.** A feasible ablated lock gives the coverage-loss endpoint. Only proven infeasibility (complete evaluation, CBC infeasibility proofs) counts as degradation. A timeout without proof, resource exhaustion, numerical failure, missing evidence or a budget ceiling makes the ablation incomplete, so the candidate is "inconclusive: ablation incomplete" and complementarity is not established.

**An architecture qualifies only if all of these hold:**

* its fitting locks are feasible in every fold and every outer floor is met exactly;
* enrichment is at least 2;
* R1 and R2 each have a matched comparator and show a relative risk reduction of at least 10%, with the candidate-level lower bound above zero, in at least 4 of 5 folds;
* every ablation loses at least 0.01 coverage or is proven infeasible;
* fold coverage SD is at most 0.05;
* the support flag holds.

Otherwise the simpler qualifying policy or the corrected reference is kept, with a named disposition.

**Feature-conditioned abstention.** Permitted features may already be issuing evidence from Commit 2: GLASS-A0's ILP rules use the existing router-bin predicates, as PR 47's router does, and a row no rule qualifies for abstains as a failure to qualify. The Commit 4 mechanism is different: explicit supported predicates that turn a would-be issued call into an abstention. Against a frozen base policy that can only lower coverage, so a feature-conditioned candidate jointly re-locks the base policy's parameters and the predicate set on fitting rows. Its comparator is the identical architecture, inputs and joint re-lock with the predicate set empty, so the contrast isolates the abstention mechanism alone and must gain at least 0.01 coverage. It opens only after the fitting-side D6/S9 screen, and stays unopened if that evidence or the paired re-lock cannot be completed within the iteration's ceilings.

### Budgets

Budgets are the summed Windows node seconds, using PR 47 unit costs. One two-pass ILP fit observed 844–1,508 s (median 1,145 s). An RF two-pass fit took 132–206 s, and a booster about 4 s.

| | GLASS | OPAQUE |
|---|---|---|
| First evaluation (reserved) | 1 configuration, ≤ 10 two-pass fits, 4.5 h | A0 ≤ 200 forests + B0 ≤ 60 boosters, 1 h |
| Ablations (reserved) | 2 configurations, ≤ 20 fits, 9 h | ≤ 400 forests, ≤ 120 boosters, 1 h |
| Full training (reserved) | ≤ 2 fits, 1.5 h | ≤ 40 forests, ≤ 8 boosters, 0.25 h |
| Each discretionary iteration (≤ 2) | 2 configurations × ≤ 10 fits, 4.5 h | 4 configurations × ≤ 200 forests or ≤ 60 boosters, 1 h |

Reserved ablations cover the initial prototypes' required model ablations (GLASS-A0: 2 configurations; OPAQUE: 2 × 185 forests and 2 × 40 boosters). Reserved full training covers one GLASS and one RF-type plus one booster-type OPAQUE architecture. Ablations become required only once a candidate meets every other criterion. GLASS-B, OPAQUE-C, feature-conditioned variants, their comparators and routing ablations draw first on unspent reserve, then on the iteration that opened them, and never raise a ceiling. Priority: curve seal, first evaluations, required initial ablations, full training of the selected architecture, correction-cycle candidates, further full training, optional ablations. A stopped item is never partly scored; its disposition names the item and ceiling ("unresolved: first evaluation incomplete", "inconclusive: ablation incomplete", "qualified, not frozen (budget)", "unopened: budget"). No ceiling was raised by these corrections.

The starting GLASS limits (30 fits, 2 h) could not reliably hold even one five-fold configuration: 7,550 s at the observed maximum. One A0 configuration needs 185 constituent forests, so the starting OPAQUE limit of 60 fits cannot hold it. Each Optuna trial counts as one configuration.

### Files

| Path | Role |
|---|---|
| `documentation/research_roadmap.md` | The updated PR 48 section, with the Commit 1 items ticked |
| `research_logs/pr48/decision_contract_v1.json` | The registration |
| `selective_cascade/contract.py` | Registration pin, authenticated parent reads, floors, achievement, concession, whole-system loss |
| `selective_cascade/references.py` | The fit-free reference comparisons and the registration cross-check |
| `selective_cascade/__main__.py`, `pin.py` | `--check`, `--run`, `--verify`; the pin |
| `research_logs/pr48/c1_20261219_171459/` | The reference record and its sidecar |
| `selective_cascade/test_commit1.py` | Pin, rules, reproduction and record tests (beside the package, outside the hashed `tests/` root, as in `selective5b` and `standalone5a`, so the PR 47 executed trees stay reconstructible) |

### Commands (from `prototype/bank_pipeline`)

```
python -m selective_cascade --check
python -m selective_cascade --verify c1_20261219_171459
python -m pytest selective_cascade/test_commit1.py -q -p no:cacheprovider
```

### Limitations

* The reference operating points and the standalone designation come from PR 47 outer results. They are descriptive and favour the comparators.
* F.grid points carry no fold values, and no tracked record has fitting-side class metrics for them.
* The standalone and reference curves at whole-tie resolution need the Git-ignored Step 5A and 5B archives. Commit 1 authenticates their digests against the tracked manifests; the arrays are checked and the curves sealed as Commit 2's first step.
* Tolerances are approximate binomial standard errors that ignore within-pool dependence.
* All PR 47 limits carry forward: random folds, conditional OPAQUE configuration selection, and no transfer or chronological claim.

### Commit 2 prerequisites

* A Windows `--verify` receipt for this record.
* The comparator-curve seal (zero fits) before any prototype outer row is scored.
* The Step 3B stream, Step 4A and Step 5A/5B archives present with their registered digests.
* The PR 47 environment pin.
* The GLASS-A0 implementation must reuse `glass_pipeline/glass_router/ilp_rule_selector` and `corrected_cascade.stage2` (Step 2B amendment profile), with the EBM filter cut on sealed streams and zero upstream refits.

## Commit 2, Step 2A — GLASS-A0 implementation

**Status.** Implemented and registered before any GLASS-A0 fit, lock or outer score. The [Step 2A registration](step2a_glass_a0_v1.json), version 1.1.1, has canonical SHA-256 `07ea4b34…` and is pinned in `selective_cascade/a0_pin.py`. It binds the Commit 1 contract, the procedure, the arbiter settings digest, the fit graph, the budget and the LF SHA-256 of every Step 2A file. Version 1.1.1 supersedes 1.0.0 and 1.1.0, neither of which was executed, after the independent reviews.

No real-data fit, lock, outer score or curve seal exists yet: the PR 47 stream, Step 5A and Step 5B archives are Git-ignored and exist only on the accepted Windows machine. Step 2B runs the commands below there.

### Decision procedure (per outer fold k)

1. **EBM certainty filter** (`glass_a0.fit_filter`, zero fits). On the Stage 3 calibrated EBM probability:
   * The positive side issues the largest whole-tie prefix {p ≥ t+} whose precision reaches a certainty level q+.
   * The negative side issues the largest suffix {p ≤ t−} whose NPV reaches q−.
   * Levels run in thousandths from the floor to 1 and are compared exactly.
   * The level-and-cut procedure on a pool decides each of the pool's blocks with cuts fitted on its other blocks at every level. It picks the level whose pooled decisions issue the most rows while meeting the floor (ties to the lower level), then takes that level's cut on the whole pool. If no level meets the floor, that side issues nothing.
   * **Fitting block j is decided by the procedure run on the other three fitting blocks**, so neither the level nor the cut that decides block j depends on block j's labels. The outer block is decided by the procedure run on the whole fitting pool.
   * A row both sides claim is unresolved.
2. **Remainder.** The fitting rows whose nested honest decision is unresolved. Cuts fitted on the pool and applied back to the same rows never define it.
3. **Symbolic arbiter** (`ArbiterPipeline`, one two-pass fit).
   * This is PR 47's `GlassRouterPipeline` on the remainder: generation, evaluation, two-pass ILP with CBC at 300 s per phase and gapRel 0, the OOF Pass 1 remainder, and deployment order.
   * It uses the Step 2B amended PR 38 primary profile, with only the two union obligations set to the GLASS floors (Pass 1 union NPV ≥ .957, Pass 2 union precision ≥ .33).
   * Its predicates are the pool's 29 router bins plus eight score predicates: LR and EBM terciles of the remainder, the LR vote, and LR/EBM disagreement (level 0 is agreement).
   * Inner folds get label-excluded bins from the pool's PR 47 provider (`RemainderInnerBins`).
4. **Actions.** Filter cuts, then Pass 1 negative rules in deployment order, then Pass 2 positive rules on what Pass 1 leaves, then abstention with reason `filter_uncertain_no_rule`.
   * `feature_region` is never set.
   * The predicates are issuing evidence only; the Commit 4 feature-conditioned abstention is not implemented.

**Selection outcomes.** A fold is complete only when all seven selections are determinate:

* **proven:** CBC proved the optimum.
* **unproven_documented:** CBC's gap is recorded and the M3 repeat selected identical rules and union.
* **proven_infeasible:** the proxy caught `SelectorInfeasibleError(proven=True)` and the selector's report supports it. That means a `require_min_rules` stage with fewer candidates than the minimum, a `require_nonempty_union` stage, or Phase 1 state `infeasible`.
* **population_refused:** Pass 2 only. The recounted refusal (rows < 500 or a single class) must agree with the fit's own OOF remainder evidence and the profile minimum.

The selector reports `empty (min_rules = 0)` only when `min_rules` is 0 and the pass has no set-level obligation. The A0 profile has `min_pass1_rules` 1, `min_pass2_rules` 2 and a union obligation on every pass, so such a report is `unexpected` and leaves the fold unresolved. So does an unsupported infeasibility or refusal, a greedy fallback, a missing report, a stop or an exception.

**Integrated constraints.** Write the filter's issued counts as (TP_f, FP_f, FN_f, TN_f) and the arbiter's as (TP_a, …).

* Integrated precision is (TP_f + TP_a) / (TP_f + FP_f + TP_a + FP_a). It reaches q whenever both parts do (mediant inequality); NPV works the same way.
* Effective recall is (TP_f + TP_a) / P over all fitting positives. Coverage counts all fitting rows.
* The nested filter part is an honest estimate and need not reach q, and the Pass 2 obligation holds on its selection population rather than its deployment rows. So the lock checks the integrated metrics exactly.
* The arbiter's full floors are sufficient, not necessary. A slack-aware residual floor would need a change inside the fingerprinted selector.

**Lock** (`lock_fold`). There are three nested candidates: filter; filter + Pass 1; filter + Pass 1 + Pass 2.

* The rule is Commit 1 `fitting_lock`: the largest fitting coverage meeting all three floors exactly, with coverage ≥ .50 and ≥ 20 retained rows of each class. Ties go to fewer FP + 2 FN, then more TP, then the simpler candidate.
* If every fold locks, the result is locked.
* If any fold is unresolved, or any ceiling was exceeded, the result is unresolved and never scored.
* Otherwise, if any fold has no feasible candidate, the result is infeasible: descriptive outer values only, with no matched comparison.

### Leakage prevention

The excluded-block design and its within-pool dependence are inherited unchanged.

* The labels of fitting block j reach neither the level nor the cut that decides it. A regression test reruns the whole filter after changing those labels and finds the block's levels, cuts, decisions and remainder membership unchanged.
* Other blocks' labels reach block j only through the nested procedure. Tercile edges are label-free remainder statistics.
* The arbiter's inner folds exclude their own labels from their bins.
* `a0_locks` is sealed before any outer row is decided. Outer labels are released through Step 4A's guard only against the sealed locks, the outer receipt and the comparator-curve seal.

### Store, ceilings and recovery

**Store.** Every run, the curve seal included, is PR 47's node store (`corrected_cascade.store.NodeStore`, commit 2):

* Contract and attempt files are written once.
* Outputs are written, fsynced and renamed into place before the node's receipt.
* Every read verifies the receipt, the contract, each output file's SHA-256 and size, and each array's digest; anything else raises `StateError`.
* The nodes are `fit_f<k>`, `repeat_f<k>` (M3) and `outer`. The tracked records are `plan`, the node receipts with their `.sha256` sidecars, `a0_locks` and `a0_evaluation`. `*/nodes/` is Git-ignored.
* The tracked receipts and records preserve the research evidence. Accounting, recovery, `--resume`, `--verify` and artifact replay need the run's local node store (`nodes/`); without it they fail closed.

**Ledger.** It is derived only from write-once evidence (attempt files, receipts, failure records) plus one atomically replaced progress file per fit attempt. The progress file is written before the attempt file and every 30 s after it.

* Completed and failed attempts are charged their recorded seconds. An attempt that never ended is charged its last progress plus 30 s, and it counts as a fit.
* A node's receipt and failure records are reconciled before the node can count as unused. Each must name an attempt that left its attempt file and its progress; a progress file alone never authenticates one. A receipt must also match the node's stored contract and close its last attempt.
* Gaps in the attempt numbers, an attempt without progress, unreadable evidence, or a receipt or failure record without its recorded attempt make every command fail closed. A node with no receipt, failure, attempt or progress is unused. No separate journal exists to lose or reset.

**Ceilings** (10 fits, 16,200 s):

* **Admission:** a fit starts only while fewer than 10 are charged and charged seconds + max(1,510, longest ended fit) ≤ 16,200.
* **During a fit:** it may use only the seconds the ledger leaves, checked after every metered estimator call and CBC phase. CBC's 300 s limit is never shortened. Reaching them stops the fit with failure cause `ceiling`.
* **After every fit, and before the locks, outer actions and evaluation:** more than 10 charged fits or more than 16,200 charged seconds make the configuration unresolved. Every charge and completed receipt is kept.

**Recovery.**

* A completed node is verified, including the serving copy's digest and rules, and reused, never refitted. A failed node is never rerun.
* An interrupted fit gets one retry under the next attempt number, inside the ceilings. Its earlier outputs are set aside, never read.
* The zero-fit outer node is recomputed if it was interrupted before its receipt.
* The run id and its resume command are printed and flushed before any expensive step.

### Comparator-curve seal (zero fits; first Windows step)

`--seal-curves` first authenticates the Step 2A registration and every registered file. `curves.seal` then:

1. reads the Step 5B row archive and the designated cells' Step 5A archives against their authenticated manifests;
2. aligns them by row id to the 32,033 common rows, checking labels, folds and eligibility;
3. rebuilds every curve with per-fold counts (`tie_curve`, whole ties). The corrected_selective curves must reproduce the archived Step 5B curves exactly.

The seal is the `comparator_curves` node of its own run. Its contract binds the Commit 1 registration, the implementation identity (Step 2A pin and registered file digests) and the input archives.

* An A0 plan binds only a seal made by its own implementation.
* `curves.bind` refuses another decision contract, digest or implementation, or an incomplete or altered seal. It returns the implementation identity, so an OPAQUE evaluation can bind the same seal under its own registration.

### Validation in Step 2A

`selective_cascade/test_glass_a0.py` has 28 tests and runs in about 5 minutes. Together with the 11 Commit 1 tests, all 39 pass. Their CBC calls are bounded-depth arbiter fits on the PR 47 synthetic world. The tests cover:

* whole ties and exact floors;
* the reviewer's label-change reproduction;
* the decided block's levels, cuts, decisions and remainder invariant to any change of its labels;
* sides that issue nothing;
* predicates;
* issue order, traces and reconstruction;
* rule replay against PR 47 `predict`;
* the lock rule;
* selection outcomes with and without their evidence;
* the reviewer's overrun (nine 1,600 s fits, then a 1,900 s fit admitted at a projected 16,000 s);
* interrupted charges and fail-closed evidence, including a completed receipt or failure record whose attempt and progress are missing, and a receipt whose only remaining evidence is its progress file;
* scoring and label guards;
* the registration pin;
* seal rebuild, alignment, binding and refusals;
* seal authentication order;
* matched comparators and paired endpoints;
* partition integrity;
* proven fits with determinate empty passes;
* the Pass 2 refusal;
* the runner. It covers the M3 repeat node read back into the lock, an interrupted fit retried once with its charge kept, an interruption before the outer receipt recovered without a refit, resume without refits, verification from receipts, a tampered serving copy refused, an admitted fit stopped at the actual ceiling and never scored, an admission refusal, and the run id announced before execution.

On the real training population in the sandbox (zero fits), all five outer pools reproduce the PR 47 Step 2A reference digests, and the eligible block-0 outer rows (6,406) get their router bins. Real remainder sizes and CBC times are unknown until Step 2B.

### Step 2B commands (PowerShell, from `prototype\bank_pipeline`, PR 47 environment)

```
$env:PYTHONHASHSEED = "0"
python -m selective_cascade --verify c1_20261219_171459
python -m pytest selective_cascade -q -p no:cacheprovider
python -m selective_cascade.a0 --check
python -m selective_cascade.a0 --seal-curves                  # note the printed run id
python -m selective_cascade.a0 --run --curves <seal run id>   # the run id is printed first
python -m selective_cascade.a0 --status <run id>              # read-only, at any time
python -m selective_cascade.a0 --resume <run id>              # only after an interruption
python -m selective_cascade.a0 --verify <run id>
```

**After an interruption**, run `--status` and then `--resume` with the printed run id, in the same environment and at the same commit. Never delete, move or edit anything in a run folder. If any command reports `StateError`, stop and report it: the run is unresolved. Starting a new run would repeat its fits.

### Files

| Path | Role |
|---|---|
| `selective_cascade/glass_a0.py` | Nested filter, predicates, `ArbiterPipeline` (proxy selector, population refusal), evidence-backed selection classes, lock, decisions, traces and reconstruction |
| `selective_cascade/curves.py` | The comparator-curve seal as a node, and its binding |
| `selective_cascade/a0.py` | Registration and code checks, authenticated inputs, the store, ledger and ceilings, fit nodes, locks, the outer node, evaluation, CLI |
| `selective_cascade/a0_pin.py`, `research_logs/pr48/step2a_glass_a0_v1.json` | The Step 2A pin and registration |
| `research_logs/pr48/.gitignore` | Node stores (`*/nodes/`) |
| `selective_cascade/test_glass_a0.py` | The Step 2A tests (beside the package, outside the hashed `tests/` root) |

### Limitations

* Each fitting block's level is chosen without its labels, so the honest filter metrics are honest but noisier than a pooled selection. The arbiter's fitting metrics are in-sample, as the PR 47 router obligations are. Outer rows are the evaluation of record.
* The arbiter's per-component floors are conservative.
* Within a fit, the ceiling is checked at metered call boundaries. An actual overrun is bounded by one call, at most one 300 s CBC phase, and is then an unresolved disposition.
* The remainder is smaller than PR 47's router pool and carries 37 predicates instead of 29, so the fit time per fold is unmeasured.
* Every PR 47 and Commit 1 limitation carries forward.

## Commit 2, Step 2B — GLASS-A0 first evaluation

**Disposition: infeasible, so every outer value is descriptive.** GLASS-A0 ran once on Windows, under the single registered configuration. It used 5 two-pass fits and 1,363.4 charged seconds (the limits are 10 fits and 16,200 s). There were no M3 repeats, interruptions, retries or ceiling stops.
* Folds 0, 1, 2 and 4 locked `filter+pass1`.
* Fold 3 has no candidate that meets the fitting floors. Every candidate there issues 1,845 true positives, and the recall floor needs 1,860, so it is 15 subscribers short.
* Pass 2 issued no rule in any fold. In all five folds no candidate rule survived the inherited quality gates, and the selector proved Pass 2 infeasible.

Because one fold has no feasible lock, the pooled status is infeasible. The outer actions were scored only as a descriptive trace, and, as registered, no matched comparison exists.

GLASS-A0 does not qualify, so the corrected GLASS reference stays in place. A negative first evaluation is a legitimate result. Nothing was changed in response to it: not the floors, the certainty grid, the symbolic configuration or the procedure.

These are training-side development results on the 32,033 PR 47 common outer rows (3,697 subscribers). Fitting-side values come from each fold's fitting pool: the filter's are honest (leave-one-block-out), the arbiter's are in-sample. Outer values are the development evaluation. Neither is evidence of independent generalization.

### Records

| Record | Role | File SHA-256 | Content SHA-256 |
|---|---|---|---|
| [`c2_20261220_004101/plan.json`](c2_20261220_004101/plan.json) | Seal plan | `594ace99…` | `2185fda5…` |
| [`c2_20261220_004101/node_comparator_curves.json`](c2_20261220_004101/node_comparator_curves.json) | Comparator-curve seal (contract `236c5a9d…`) | `2de40c89…` | `f53555d9…` |
| [`c2_20261220_005121/plan.json`](c2_20261220_005121/plan.json) | A0 run plan (binds the seal) | `377a9911…` | `f79dde63…` |
| [`node_fit_f0.json`](c2_20261220_005121/node_fit_f0.json) … [`node_fit_f4.json`](c2_20261220_005121/node_fit_f4.json) | Fit receipts | `a1abfa66…`, `e7236ee4…`, `e1f2af6b…`, `02a8d95f…`, `995fd8e6…` | `97a624b6…`, `6c18b5be…`, `0851c03c…`, `1eb8cd5e…`, `e432e327…` |
| [`node_outer.json`](c2_20261220_005121/node_outer.json) | Outer actions and traces | `bb709c30…` | `b3545ab6…` |
| [`a0_locks.json`](c2_20261220_005121/a0_locks.json) | Fitting locks and ledger | `a29082ed…` | `3d1d1349…` |
| [`a0_evaluation.json`](c2_20261220_005121/a0_evaluation.json) | Evaluation | `981787db…` | `fe6dad40…` |

Every record has its `.sha256` sidecar beside it. The `nodes/` stores of both runs are Git-ignored and stay on the Windows machine. `--resume`, `--verify` and a later seal binding need them.

**Environment.**
* Windows 11 (10.0.26300), Python 3.14.3, with the PR 47 package pins (interpret 0.7.8, pulp 3.3.2, scikit-learn 1.9.1, numpy 2.5.4).
* Code at `1f5cb42` plus the uncommitted Step 2A files, whose LF digests equal the Step 2A registration (v1.1.1, `07ea4b34…`).

**Verification.**
* **Windows.** Commit 1 `--verify` passed, the 39 package tests passed, and `--check` ran with zero fits. The seal's 21 checks passed, including the exact rebuild of all four archived Step 5B curves. `--verify c2_20261220_005121` gave: locks infeasible, outer and evaluation reproduced, environment matches.
* **Records only (zero fits, no labels or archives).** 140 checks passed. These cover every sidecar and content digest and the chain of bindings (plan → seal, locks → plan and fit receipts, evaluation → locks, outer and seal). They also cover charges of at least the receipt seconds, implementation files equal to the accepted Step 2A files, and every derived ratio equal to the record's.

### Preflight and fitting side (fitting pools, no outer rows)

| Fold | Fitting rows / subscribers | Filter coverage | Filter precision | Filter NPV | Filter recall | + Pass 1 coverage | + Pass 1 NPV | Lock |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 0 | 25,219 / 2,955 | .6568 | .3403 | .9580 | .6545 | .6728 | .9582 | `filter+pass1` |
| 1 | 25,423 / 2,950 | .7338 | .3536 | .9574 | .6380 | .7456 | .9575 | `filter+pass1` |
| 2 | 25,498 / 2,953 | .6026 | .3652 | .9573 | .6339 | .6437 | .9574 | `filter+pass1` |
| 3 | 25,487 / 2,951 | .6492 | .3583 | .9580 | **.6252** | .6642 | .9580 | **infeasible** (recall: 1,845 of 1,860 needed) |
| 4 | 25,296 / 2,949 | .6144 | .3670 | .9578 | .6348 | .6344 | .9578 | `filter+pass1` |

* **Filter levels.** The deployment levels are 957 (negative) and 330 (positive) in every fold. Per-block levels stay within 957–958 and 330–343.
* **Cuts.** The deployment cuts on the calibrated EBM probability fall at 0.051–0.063 (negative) and 0.075–0.091 (positive).
* **Conflicts.** None.
* **Effect of each pass.** Pass 1 issues only negatives, so it cannot change recall. The complete candidate equals `filter+pass1` because Pass 2 issued nothing.
* **Margins.** Fitting NPV sits 0.0003–0.0012 above its floor in every fold.

### Stagewise outer results (pooled; descriptive)

| Policy | Issued + | Issued − | Abstained | Coverage | TP | FP | TN | FN | Precision | NPV | Effective recall | Selective risk | Automatic loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Filter alone | 7,153 | 14,278 | 10,602 | .6690 | 2,424 | 4,729 | 13,689 | 589 | .3389 | .9587 | .6557 | .2756 | .1844 |
| + Pass 1 | 7,153 | 14,911 | 9,969 | .6888 | 2,424 | 4,729 | 14,287 | 624 | .3389 | .9582 | .6557 | .2709 | .1866 |
| + Passes 1–2 | 7,153 | 14,911 | 9,969 | .6888 | 2,424 | 4,729 | 14,287 | 624 | .3389 | .9582 | .6557 | .2709 | .1866 |
| Fold-traced policy† | 7,153 | 14,911 | 9,969 | .6888 | 2,424 | 4,729 | 14,287 | 624 | .3389 | .9582 | .6557 | .2709 | .1866 |
| GLASS native | 11,207 | 20,826 | 0 | 1 | 2,695 | 8,512 | 19,824 | 1,002 | .2405 | .9519 | .7290 | .3283 | .3283 |

† The fold-traced policy follows each fold's lock in folds 0, 1, 2 and 4 and the complete candidate in fold 3, which has no lock. No pooled locked policy exists. The traced policy coincides with `filter+pass1` because Pass 2 is empty.

| Policy | Subscribers kept (retention) | Non-subscribers kept (retention) | F1 | F2 | Effective F1 | Effective F2 | Enrichment | Recovered subscribers | Recovered non-subscribers | New errors (FN + FP) | Native errors abstained | Native-correct abstained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Filter alone | 3,013 (.8150) | 18,418 (.6500) | .4769 | .6311 | .4468 | .5524 | 1.305 | 11 | 667 | 214 (42 + 172) | 3,732 | 6,870 |
| + Pass 1 | 3,048 (.8245) | 19,016 (.6711) | .4752 | .6265 | .4468 | .5524 | 1.289 | 11 | 874 | 226 (54 + 172) | 3,502 | 6,467 |

"Recovered" and "new errors" are calls on kept rows that differ from the native calls and are now correct, or now wrong.

**Incremental contribution, by issue path (fold-traced policy).**
* **Filter positives:** 7,153 rows, 2,424 TP. They recover 11 native false negatives and introduce 172 new false positives.
* **Filter negatives:** 14,278 rows, 13,689 TN and 589 FN. They recover 667 native false positives and introduce 42 new false negatives.
* **Pass 1:** 633 rows, 598 TN and 35 FN, an NPV of .9447. It adds .0198 coverage, recovers 207 native false positives, introduces 12 new false negatives, lowers selective risk by .0047 and lowers pooled NPV by .0005.
* **Pass 2:** 0 rows.
* **Abstained:** 9,969 rows, 649 of them subscribers. They hold 3,502 of the 9,514 native errors (36.8% of the errors in 31.1% of the rows).
* **Abstention reasons.** Every abstention has the reason `filter_uncertain_no_rule`. A0 has no feature-conditioned abstention.

### Outer per fold (descriptive)

| Fold | Fitting lock | Filter alone: coverage / precision / NPV / recall | Traced policy: coverage / precision / NPV / recall / risk | Pass 1 outer: rows (FN), NPV | Enrichment | Floors below |
|---|---|---|---|---|---:|---|
| 0 | `filter+pass1` | .6466 / .3674 / .9599 / .6336 | .6648 / .3674 / .9585 / .6336 / .2470 | 117 (9), .9231 | 1.046 | — |
| 1 | `filter+pass1` | .7450 / .3033 / .9550 / .6824 | .7561 / .3033 / .9554 / .6824 / .2978 | 71 (2), .9718 | 1.007 | precision, NPV |
| 2 | `filter+pass1` | .6399 / .3422 / .9595 / .6595 | .6726 / .3422 / .9590 / .6595 / .2728 | 209 (10), .9522 | 1.183 | — |
| 3 | infeasible (traced: complete) | .6290 / .3750 / .9587 / .6429 | .6424 / .3750 / .9582 / .6429 / .2508 | 86 (5), .9419 | 1.901 | — |
| 4 | `filter+pass1` | .6845 / .3206 / .9609 / .6599 | .7079 / .3206 / .9599 / .6599 / .2810 | 150 (9), .9400 | 1.343 | precision |

* **Support.** Every candidate passes the support flag in every fold and pooled. Class retention is .79–.87 for subscribers and .61–.74 for non-subscribers.
* **Stability.** Fold coverage SD (ddof 1) is .0474 for the filter and .0444 for the traced policy.
* **Fold 3.** Its traced outer values meet all three floors. That does not change its fitting-side infeasibility, because the lock rule is decided on fitting rows.

### Registered comparisons and continuation criteria

**No R1/R2 contrast was evaluated.** The registered rule gives an infeasible configuration no matched comparator, no paired bootstrap and no multiplicity family. One configuration reached outer scoring, as a descriptive trace, and it has no candidate verdict.

| Criterion (Commit 1) | GLASS-A0 |
|---|---|
| Feasible fitting lock in every fold | **No.** Fold 3 misses the recall floor by 15 subscribers. |
| Pooled outer floors met exactly | Precision .3389, NPV .9582 and recall .6557: all met, but descriptive only. Folds 1 and 4 are below the precision floor and fold 1 is below the NPV floor (descriptive). |
| Error enrichment ≥ 2 | **No:** 1.289 from (3,502 / 9,969) ÷ (6,012 / 22,064). Filter alone gives 1.305 from (3,732 / 10,602) ÷ (5,782 / 21,431). |
| R1 and R2 ≥ 10% risk reduction, lower bound > 0, ≥ 4 of 5 folds | Not evaluated (no matched comparison) |
| Ablations (Commit 4B; since moved to [Phase 3](#scope-decision-ablations-move-to-phase-3-2026-12-22-before-registration)) | Not required: ablations become required only once every other criterion is met |
| Fold coverage SD ≤ .05 | .0444 |
| Support flag | Holds |

**Starting NPV 0.967.** Not attained by any candidate, pooled (.9582–.9587) or in any fold (at most .9609).

**Recall concession.** Against native GLASS it is 7.33 points (271 subscribers). The floor permits up to 9.87 points (365 subscribers).

**Descriptive context.** These rows are not matched comparisons.

| Reference | Coverage | Precision | NPV | Effective recall | Selective risk |
|---|---:|---:|---:|---:|---:|
| GLASS-A0 traced policy | .6888 | .3389 | .9582 | .6557 | .2709 |
| PR 47 selective reference `F.grid.margin@0.60x0.70` | .6559 | .3361 | .9577 | .6411 | .2789 |
| `ebm_engineered` standalone, full coverage | 1 | .3987 | .9461 | .6162 | .1959 |
| Random deferral at .6888 (analytic expectation) | .6888 | .2405 | .9519 | .5021 | .3283 |
| D5 oracle at .6888 (risk only) | .6888 | — | — | — | 0 |

* **PR 47 reference.** Its coverage differs from A0's by .033, more than the .005 matching window. A0 is descriptively ahead of it on every metric in this table, though not on enrichment (1.289 against 1.535). The sealed curves were not matched at A0's coverage, so no R1 statement follows.
* **Standalone.** At full coverage it has lower selective risk but misses the recall floor. Its matched-coverage R2 point was not evaluated.

**Whole-system loss under the registered reviewer scenarios.** These are kept apart from the autonomous results above.

| Policy | c .10, perfect | c .10, 90/90 | c .10, 80/95 | c .25, perfect | c .25, 90/90 | c .25, 80/95 | c .50, perfect | c .50, 90/90 | c .50, 80/95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GLASS-A0 traced | .2177 | .2509 | .2404 | .2644 | .2975 | .2870 | .3422 | .3753 | .3648 |
| Filter alone | .2175 | .2527 | .2415 | .2671 | .3024 | .2912 | .3499 | .3851 | .3739 |
| PR 47 reference | .2174 | .2541 | .2426 | .2690 | .3057 | .2942 | .3550 | .3917 | .3802 |

### Symbolic and computational evidence

| Fold | Remainder rows / subscribers | Pass 2 population (OOF) rows / subscribers | Pass 1 candidates: gated → merged → selected | Pass 1 fitting union: rows / subscribers | Inner-OOF Pass 1 NPV | Pass 2 candidates after quality gates | Selection classes | CBC phases (states) | CBC s (longest) | Fit s |
|---|---|---|---|---|---:|---:|---|---|---:|---:|
| 0 | 8,656 / 564 | 7,870 / 517 (6.6%) | 100 → 63 → 1 | 404 / 15 | .9402 | 0 | proven 6, proven-infeasible 1 | 12 (optimal) | 28.5 (6.3) | 197.9 |
| 1 | 6,768 / 500 | 6,574 / 487 (7.4%) | 100 → 71 → 1 | 300 / 12 | .9330 | 0 | proven 3, proven-infeasible 4 | 9 (optimal, infeasible) | 45.3 (23.0) | 202.6 |
| 2 | 10,132 / 644 | 9,174 / 591 (6.4%) | 100 → 71 → 2 | 1,048 / 44 | .9447 | 0 | proven 6, proven-infeasible 1 | 12 (optimal) | 127.9 (50.7) | 298.2 |
| 3 | 8,940 / 627 | 8,522 / 604 (7.1%) | 100 → 69 → 1 | 381 / 16 | .9450 | 0 | proven 5, proven-infeasible 2 | 11 (optimal, infeasible) | 10.8 (4.4) | 175.2 |
| 4 | 9,753 / 636 | 8,970 / 597 (6.7%) | 100 → 73 → 2 | 504 / 21 | .9502 | 0 | proven 6, proven-infeasible 1 | 12 (optimal) | 324.2 (89.8) | 489.4 |

**Selected rules.** All are Pass 1 (NOT_SUBSCRIBE), depth 3. Precision here is the fitting NPV of each rule's rows.
* Fold 0: `behav_hot=1 ∧ disagree=0 ∧ jed_hot=0` (404 rows, 15 subscribers, .9629)
* Fold 1: `behav_warm=0 ∧ campaign_heavy=1 ∧ dow_mid=0` (300 / 12, .9600)
* Fold 2: `behav_warm=0 ∧ campaign_heavy=0 ∧ dow_mid=1` (547 / 24, .9561) and `behav_warm=0 ∧ campaign_heavy=1 ∧ dow_hot=0` (501 / 20, .9601)
* Fold 3: `campaign_heavy=1 ∧ dow_low=0 ∧ jed_hot=0` (381 / 16, .9580)
* Fold 4: `campaign_heavy=1 ∧ dow_low=0 ∧ jed_hot=0` (401 / 16, .9601) and `campaign_heavy=1 ∧ dow_hot=0 ∧ lr_vote=0` (407 / 18, .9558)

Router bins dominate: `campaign_heavy` appears in 6 of the 7 rules. Score-derived predicates appear twice (`disagree=0` and `lr_vote=0`). No EBM- or LR-probability tercile was selected.

**Solver and budget.**
* **CBC.** All 56 phases ended proven optimal (zero gap) or proven infeasible. None reached the 300 s limit, the longest took 89.8 s, and no incumbent went unproven, so no M3 repeat was needed.
* **Proven-infeasible selections.** Pass 2 in all five folds, plus inner-OOF Pass 1 fits that could not satisfy the hard selector constraints: three in fold 1 and one in fold 3.
* **Fit time.** Fits took 175–489 s, against the 1,510 s unit estimated from full PR 47 router fits.
* **Budget.** The first evaluation used 5 of 10 fits and 8.4% of its 16,200 s. The unspent allocation stays with this one registered configuration: it funds no other configuration and raises no other ceiling. The other reserves are unchanged.

### The Pass 2 quality-gate outcome (all five folds)

**Population.** Pass 2 fits on the out-of-fold Pass 1 remainder: 6,574–9,174 rows with a 6.4–7.4% subscriber rate. The filter's cuts put the remainder in a narrow calibrated-EBM band, about 0.05–0.09, and its subscriber rate matches that band.

**Inherited gates.** The rule generator applies the PR 38 primary profile's per-rule gates, unchanged:
* precision ≥ 0.20;
* recall between 1% and 35% of the filter remainder's subscribers (the arbiter's training population), rescaled to the out-of-fold population;
* at least 25 rows.

The selector then needs at least 2 rules with union precision ≥ .33 (the A0 amendment) and union support ≥ 75 rows.

**Result.** In every fold no candidate remained after the quality gates. The selector's own evidence reads "min_rules = 2 but only 0 candidate rule(s) remain after quality gates". The selections are classified proven-infeasible with selector evidence, which is a determinate outcome, not an error. Fold 3 therefore had no path to the 15 missing subscribers.

**What the records do not show.** The selection report keeps only the surviving count. It does not record how many rules were generated before the gates or which gate rejected them; the selector prints its rejection reasons but does not record them. So nothing here says whether precision, recall or support was binding.

### Commit 4 hypotheses (recorded only)

The three hypotheses below are recorded only. None is implemented, registered or evaluated. Each was prompted by these outer results, so under Step 4A it is a development refinement. Before any iteration it must name the failure, the change and the expected effect. It is charged to the single correction cycle (at most two written-hypothesis iterations per arm across Commits 4–5) and to the existing configuration, fit and time ceilings.

1. **Less aggressive EBM filtering.** Both deployment levels sit at their floors, so the filter issues every row it can and leaves a remainder that is a narrow probability band at a low base rate. Stricter certainty levels would pass a larger, more heterogeneous remainder to the arbiter, where Pass 2 might find supported positive regions. The expected cost is lower filter coverage, which Pass 1 and Pass 2 would have to recover.
2. **Inherited rule-quality constraints.** The Pass 2 gates were calibrated for PR 38's full-population router, not for a filtered remainder. Remainder-calibrated gates might admit candidates. Testing this first needs per-gate rejection counts, a diagnostic that does not exist yet.
3. **Integrated constraint allocation.** The filter now meets the precision and NPV floors on its own, and each pass must then meet its own union floor. Choosing the filter levels and the pass obligations jointly against the integrated fitting floors could leave room for Pass 2 positives below .33 while the system as a whole holds .33, and for recall to be met jointly. This interacts with hypothesis 1.

### Outstanding reporting requirements

* **Matched metrics.** Precision at matched effective recall, effective recall at matched precision and selective risk at matched coverage are undefined for an infeasible configuration. They are recorded as such for the Commit 6 table.
* **Feasible frontier.** A0's frontier is its three nested candidates (above).
* **AP, ROC-AUC and calibration.** Not applicable: A0 issues actions, not a ranking score or a probability.
* **Final table.** The Commit 6 per-arm table must carry GLASS-A0 as an executed, infeasible architecture with these values.
* **Commit 4B ablations.** Not required for GLASS-A0. All model-removal ablations have since moved to [Phase 3](#scope-decision-ablations-move-to-phase-3-2026-12-22-before-registration).

### Limitations

* **Pass 2 rejections.** No gate-level counts were recorded (see above).
* **In-sample Pass 1.** The arbiter's fitting metrics are in-sample. Pass 1 met its .957 union NPV on fitting rows in every fold, but its outer NPV was .9447 pooled. The fitting-side inner-OOF estimate (.933–.950) had anticipated that shortfall.
* **Precision margins.** The filter targets .33 precision in every deployment fold. Honest fitting precision ranges from .3403 to .3670. Outer precision falls below .33 in folds 1 and 4.
* **References.** The random reference is an analytic expectation. The D5 oracle is reported as risk only, because its recall depends on the row order among correct calls.
* **Carried forward.** Every PR 47, Commit 1 and Step 2A limitation still applies.

### Commit 3 readiness

* **Independence.** Commit 3 does not depend on the GLASS-A0 outcome.
* **Prerequisites.** Commit 2 must be accepted and committed, with the Step 2A code and the Step 2B records. A Commit 3 registration, with its OPAQUE-A0 and OPAQUE-B0 implementation identity, must be pinned before any OPAQUE fit. It uses the Commit 1 OPAQUE floors (.45 / .952 / .52) and its first-evaluation budget (A0 ≤ 200 forests, B0 ≤ 60 boosters, 1 h).
* **Seal.** The seal `c2_20261220_004101` already holds the OPAQUE reliability and margin curves and the `xgb_engineered` standalone. Its local `nodes/` store must be kept for binding (`curves.bind` by run id and content digest).

## Commit 3, Step 3A — OPAQUE-B0 and OPAQUE-A0 implementation

**Status.** Both prototypes are implemented and registered together, before any OPAQUE fit, lock or outer score. The [Step 3A registration](step3a_opaque_v1.json) (`pr48-step3a-opaque`, version 1.2.0) has canonical SHA-256 `ef2903c2…` and is pinned in `selective_cascade/opaque_pin.py`. It binds:

* the Commit 1 contract and reference record;
* the accepted comparator-curve seal `c2_20261220_004101` (content `f53555d9…`) together with its Step 2A implementation identity — the seal is reused, not regenerated;
* both prototypes' settings (digest `d10e37f2…`);
* the fit graph and the shared budget;
* the LF SHA-256 of every Step 3A file.

The Commit 1 and Commit 2 files are reused unchanged. No real-data OPAQUE fit, lock or outer score exists. Step 3B runs the commands below on the accepted Windows machine.

### Review corrections (registration 1.1.0)

Version 1.1.0 supersedes 1.0.0 (canonical `9e1f6131…`), which was never executed. The architectures, floors, estimator configurations, feature representations, ceilings and comparator seal are unchanged. The independent review found six problems:

1. **Estimator counts could be lost.** A failed write of the durable estimator count was ignored. In the review's case, the count was written as 0, 20 forests ran, every later write failed, the attempt was interrupted, and the ledger charged 1 forest. Each estimator is now reserved durably *before* it starts, and an estimator whose reservation cannot be written never starts.
   * Reproduced on v1.0.0: 20 forests ran and 1 was charged. Under v1.1.0, 0 ran and 0 were charged; with writes failing from forest 21, 20 ran and 20 were charged.
   * With late interruptions after failed writes, v1.0.0 admitted fits until **220 forests had run against the 200 ceiling** (186 charged) and **62 boosters against 60** (57 charged). Under the same schedules, v1.1.0 ran 185 forests (the fifth fold was refused at the ceiling) and 56 boosters, each charged exactly.
2. **Estimator files were not reconciled.** A count of −30 was charged −29, and a count file without attempt or progress evidence dropped out of the accounting. Estimator evidence is now reconciled fail closed, and a recorded overrun is charged as recorded, never clamped.
3. **The duplicate-run guard could be fooled.** A Commit 3 run folder with a node store and the plan `{}` was taken for an unused allocation, and nothing stopped two sessions from both starting. Every run folder's plan is now authenticated, and sessions are serialized by an OS lock and an exclusive tracked reservation, with atomic publication of the run.
4. **K counted unresolved prototypes.** K is now literal: the prototypes that reached outer scoring.
5. **Scoring time mixed costs together.** The single scoring time included fitting-side replay and model loading. Scoring is now split into phases.
6. **Leakage claims were unconditional.** They now state their conditioning. In particular, the v1.0.0 A0 test used unstratified partitions and so did not show invariance under the registered configuration.

### Final recovery corrections (registration 1.2.0)

Version 1.2.0 supersedes 1.1.0 (canonical `6b2607d3…`), which was never executed. Only recovery changes; everything statistical and architectural is unchanged. The final review found two recovery gaps.

1. **A nonzero estimator count without its attempt file.**
   * *The case:* an A0 node holds `estimators_1.json` (20 of 37 forests) and `progress_1.json` (90 s), with no `attempt_1.json`, receipt or failure record.
   * *What v1.1.0 did:*
     * `NodeStore.status` reads that node as *absent*.
     * The Commit 2 ledger counts the surviving progress as an interrupted attempt, so 20 forests and 120 s were charged.
     * `run_fit_node` and `R.attempt` take the next attempt number from attempt files alone. They re-initialized `estimators_1` at zero and rewrote `progress_1`.
     * Reproduced: after the resumed attempt, 0 forests and 30 s were charged.
     * A genuine pre-attempt stop (zero reservation, 90 s of progress) likewise lost its progress charge: 120 s fell to 30 s.
   * *Why a nonzero count proves a lost attempt file:* v1.1.0 writes the zero reservation, then the progress, then the attempt file, and estimators start only inside the attempt. So a nonzero count without its attempt file means the attempt file was lost.
   * *The fix:*
     * The ledger now requires attempt files to be 1..m.
     * A count without its attempt file must be zero, belong to attempt m+1, and be on a node that can still start an attempt: no receipt, and the last attempt not failed. Anything else fails closed (`StateError`).
     * `run_fit_node` reconciles before it writes anything, so the evidence is never overwritten, and `--resume` refuses before any fit.
     * A zero-count pre-attempt stop is recovered under its own number, and its charge (progress plus a heartbeat) carries into the attempt that reuses the number. Reproduced: 120 s stays charged, then grows. Admission still sees that charge.
     * `--status` now lists every node's raw evidence and the reason the ledger fails, and it exits 1 when anything is inconsistent.
2. **A missing run folder after publication.**
   * *The case:* v1.1.0 republished any reserved run whose folder was absent. It could not tell a session that stopped before publication (nothing fitted) from a published run whose folder was later lost.
   * *Reproduced:* a published run that had consumed 30 forests was moved away, and `--resume` republished it fresh, charging 0.
   * *The fix:* a tracked, write-once **publication record**, `research_logs/pr48/opaque_publication.json`, lives outside the run folder. It holds the run id, the reservation's digest and the plan's digest, with its own content digest, and is published by an exclusive hard link. It is written once the run folder is in place and **before any fit**, so it exists whenever fitting may have begun.

### Inputs (both prototypes)

* Each outer fold k reads the PR 47 corrected OPAQUE site tables from the accepted stream seal (`corrected_stage4.step4a.assemble`):
  * the Stage 1 MLP calibrated probability and its vote;
  * the Stage 3 XGBoost calibrated probability (isotonic or identity) and its vote;
  * the block.
* **Fitting rows** are the fold's Stage 4 fitting rows: the four other blocks, each scored by its excluded-block pair producers. **Outer rows** are block k's eligible rows, scored by the outer_k producers.
* The PR 47 RF router's route, confidence, score and base rate are never read. They are routing evidence, reserved for OPAQUE-C.
* Every row gets one action: issue positive, issue negative, or abstain with a reason.

### OPAQUE-B0 (primary): dual one-sided Meta-XGBoost

**Heads.** Each fold fits two `MetaXGBEstimator` heads. Both use that fold's PR 47 Step 4A OPAQUE Meta winner (folds 0–4: proposals 6, 4, 4, 4, 1), with no search. Both read only the two calibrated probabilities, i.e. the PR 45/47 Meta feature contract without its router channels.

| | Positive head | Negative head |
|---|---|---|
| Target | y | 1 − y |
| Class weights (normalized to mean 1) | .55 subscriber, .45 non-subscriber | .048 non-subscriber, .952 subscriber (about 1 : 19.8) |
| Weighted posterior crosses 1/2 where | P(y = 1) = .45, the precision floor | P(y = 0) = .952, the NPV floor |
| A row is eligible when | its score ≥ the locked positive cut | its score ≥ the locked negative cut |

The head scores are weighted posteriors. They rank rows; no calibration is claimed.

**Fits: 8 boosters per fold.** Each head is fitted three times on the PR 47 inner plan (3 stratified folds, seed 42), each fit leaving one inner fold out, which gives an inner-OOF score for every fitting row. Each head is then fitted once on all fitting rows for deployment.

**Candidates.** For each head and each certainty level q from its floor to 1.000, in thousandths, the candidate is the largest whole-tie top set of the inner-OOF score whose share of the head's target class reaches q. Shares are compared in exact integers, so every candidate meets its own head's floor.

**Joint table** (`decide_b0`). No conflict is resolved by priority, default class or a comparison of the two scores.

| Positive eligible | Negative eligible | Action | Abstention reason |
|---|---|---|---|
| yes | no | issue positive | — |
| no | yes | issue negative | — |
| yes | yes | abstain | `eligibility_both` |
| no | no | abstain | `eligibility_neither` |

**Lock** (`lock_b0`, the Commit 1 `fitting_lock`).
* Every pair of candidate sets is scored on its joint actions, after conflicts are removed (`joint_grid`, from two 2D histograms).
* The lock takes the largest fitting coverage that meets precision ≥ .45, NPV ≥ .952 and effective recall ≥ .52 exactly, with coverage ≥ 1/2 and at least 20 retained rows of each class. Effective recall counts every fitting subscriber in its denominator.
* Ties go to fewer FP + 2 FN, then more TP, then the higher positive cut, then the higher negative cut.
* If no pair qualifies, the fold is infeasible. It is then traced descriptively, with each head at its floor-level cut.

**Deployment.** The locked cuts are applied to the deployment heads' outer scores, as in PR 47's Meta stage.

**Recorded per fold.** Each head alone and the joint policy; rows and subscribers in each joint state; how many candidate pairs fail each requirement; the largest-coverage pair that misses only one requirement; the differentiation measures below.

**Collapse to two thresholds.** In the population limit both weighted posteriors are increasing functions of P(y = 1 | inputs). With two inputs and shared hyperparameters, the joint policy can therefore approach two cuts on a single ranking: negatives below, positives above, abstention between, and few `eligibility_both` rows. Only finite-sample differences between the two fits under their asymmetric weights separate the heads. Two label-free measures report this for each fold:
* the Spearman correlation of the positive score with the negated negative score;
* the Jaccard overlap of each head's eligible set with the equal-size whole-tie set from the other head's ranking.

Values near 1 mean near-collapse. The measures are descriptive: no decision uses them, and no variant or search addresses them. On the end-to-end synthetic fixture, fold 0 gave a Spearman correlation of .976 and Jaccard overlaps of .986 (negative set) and .945 (positive set): near-collapse, with 1 of 1,204 fitting rows eligible for both. A unit test shows that equal class weights make the negative head the exact mirror of the positive head (inner-OOF scores summing to 1), and that the registered weights do not.

**Attainment is empirical.** Class weighting gives no Neyman–Pearson guarantee. Fitting-side metrics select cuts using every fitting label, so they are in-sample diagnostics. The outer rows are the evaluation of record.

### OPAQUE-A0 (secondary): two-pass RF three-action arbiter

**Machinery.** PR 37–47's `RFRouter`, unchanged, is fitted as the final stage on the fold's Stage 4 fitting rows. It keeps:
* two_pass mode with `eligibility = "nested_t1"`;
* 5 OOF folds and 5 eligibility folds;
* a remainder of at least 500 rows;
* the whole-tie `ThresholdSolver` and `ForestTrainer`;
* the PR 37 frozen forest profile (650 trees, depth 6, minimum leaf 12).

The passes:
* **Pass 1** issues negatives: the largest t1 with {p1 < t1} meeting NPV ≥ .952, a subscriber leakage rate ≤ .15 and support ≥ 125.
* **Remainder.** The honest nested remainder: each eligibility fold's rows are cut by a t1_j solved without that fold.
* **Pass 2** is fitted on the remainder and issues positives: the smallest t2 with {p2 > t2} meeting precision ≥ .45 and support ≥ 75.
* Every other row abstains (`band_uncertain`).

Only the two floors differ from the inherited PR 37 constraints, where they were .95 and .30. The leakage cap, supports, global recall denominator and remainder rules are kept.

**Inputs: 50 binary columns.**
* **Direct feature evidence:** the 29 ordered router bins (`RF_FEATURES_BINARY`) from the outer_k pool engineer, as for the PR 47 router of that fold.
* **Score evidence:** for each upstream probability, nine cumulative indicators `score > e_i` over ten equal-count, tie-preserving bands. Each e_i is the ⌈i·n/10⌉-th smallest fitting-row value, so the edges are label-free and fold-local, and they are applied unchanged to outer rows.
* **Agreement evidence:** the two native votes and their disagreement.

The RF machinery accepts binary inputs only; its PR 36 F36 guard is kept. Inner folds get label-excluded bins through `glass_a0.RemainderInnerBins`, reused unchanged: each inner fold's bins are rebuilt without that fold's labels, and the other pool rows' labels stay permitted history. The provider's pathway label names its Commit 2 origin; here its population is every Stage 4 fitting row.

**Fits: 37 forests per fold.** That is 5 Pass 1 OOF, 25 nested eligibility (5 × 5), 5 Pass 2 OOF and 2 deployment refits. A fit that stops at a proven infeasible cut or a refused remainder uses fewer.

**Outcomes** are classified from the fit's own evidence. `RecordingSolver` records every solve with its rejected-band counts, and `ArbiterRF` records the remainder check.
* `fitted`: both cuts are feasible.
* `proven_infeasible`: the last solve, an exhaustive whole-tie scan, found no feasible band.
* `population_refused`: the nested remainder has fewer than 500 rows or one class, after feasible cuts.
* `failed`: anything else, including a failed evidence recount. The fold is incomplete and the prototype unresolved.

**Lock** (`lock_a0`). Each fold has one candidate, both bands, because moving a cut would need a new Pass 2 fit. The fold locks when its fitting actions meet every floor exactly, with coverage ≥ 1/2 and at least 20 retained rows of each class. Otherwise it is infeasible.

The fitting actions are the inner-OOF Pass 1 scores and the nested-remainder Pass 2 scores, cut at the deployed t1 and t2. This is the inherited `predict_train_oof` convention (PR 37 F31, W3), and it differs from deployment in two ways:
* a row with t1_j ≤ p1 < t1 counts as a Pass 1 negative, although it was in the Pass 2 remainder;
* a row with t1 ≤ p1 < t1_j has no Pass 2 score and abstains, whereas every outer row with p1 ≥ t1 is scored by Pass 2.

**Differences from the PR 47 router.**
* It is the final stage: its abstentions are final, and nothing downstream re-decides them.
* It sits after XGBoost and consumes the MLP and XGBoost probabilities.
* Its floors are the OPAQUE floors.
* It is fitted on the Stage 4 fitting rows, a subset of the eligible rows on which the router was fitted.
* Outer scoring is single-threaded, so a replay reproduces every score exactly.

**Consumption of upstream evidence.** Each fold records the impurity importances of both deployed forests: the share carried by the score predicates, the share of each model's family, and the top bins. These figures are descriptive, not causal. On the A0 unit fixture the score share exceeds .2, and shuffling the score predicates changes p1. On the end-to-end fixture the score share was about .98 in Pass 1 and .93 in Pass 2.

### Direct feature evidence

| Prototype | Stage | Score evidence | Direct feature evidence | Agreement and disagreement |
|---|---|---|---|---|
| B0 | both heads | the MLP and XGBoost probabilities | none | none |
| A0 | both passes | 18 band indicators | 29 router bins | the two votes and `disagree` |

Upstream, the MLP and XGBoost read the PR 47 corrected features, and neither prototype changes them. B0 and A0 therefore differ in direct feature evidence as well as in arbiter family. None of the following is implemented: feature-conditioned abstention, veto regions, balance exclusions, economic thresholds or new contact exclusions. The reason code `feature_region` is reserved for Commit 4.

### Leakage and nesting

Four kinds of evidence are kept apart:

| Kind | B0 | A0 |
|---|---|---|
| Honest out-of-fit, conditionally (see the lineage below) | each row's inner-OOF head scores, from boosters fitted without its inner fold | each row's Pass 1 OOF score and its nested remainder membership |
| In-sample diagnostics | the certainty levels, joint grid and lock, which read every fitting label | t1, t2, Pass 2, the refits and the lock, which read every fitting label |
| Deployment models | heads fitted on all fitting rows | forests refitted on all fitting rows (Pass 2 on the nested remainder) |
| Locked outer evidence | block k's outer rows | block k's outer rows |

**Lineage** (registration `leakage.lineage`). "Honest" above holds only given the fixed historical selections, which themselves read labels:

| | OPAQUE-B0 | OPAQUE-A0 |
|---|---|---|
| Fixed historical selections | the PR 47 inner plan (3 folds **stratified by the fitting labels**, seed 42); each fold's Meta-XGBoost parameters, the PR 47 Step 4A winner **chosen by mean inner F2 over all three inner folds of the same fitting rows** (with router channels and balanced weights); the upstream probabilities | the PR 37 forest profile, **tuned on all training rows, outer rows included** (the disclosed PR 37 profile exposure, shared by the native comparator's router); the router's **stratified** partitions (Pass 1, each nested eligibility, Pass 2); the label-dependent pool bins (PR 37 F17 L1); the upstream probabilities |
| Newly fitted out of fold | inner-OOF head scores: given the plan and parameters, no booster that scores a row was fitted on its label | Pass 1 OOF scores and nested remainder membership: given the realized partitions and the other rows' bins, no label of the row's fold reaches them |
| In-sample selection | levels, joint grid, lock, fitting-side metrics; deployment heads | t1, Pass 2, t2, refits, lock, fitting-side metrics (inherited `predict_train_oof`) |
| Label-free | head targets and floor-anchored weights; differentiation measures | score-predicate edges; votes and disagreement |
| Introduced here | the choice to reuse each fold's PR 47 winner for both heads (it carries that selection's label exposure into B0) and the in-sample lock | fitting on the Stage 4 fitting rows with the reused GLASS-A0 provider; the label-free predicates; the in-sample lock |

So neither prototype's fitting-side quantities are label-independent unconditionally. A B0 row's own label can reach its inner-OOF score through the choice of proposal (one of 12) and through its stratified inner fold. An A0 row's own label can reach its scores through the stratified partitions and the forest profile. This implementation adds no selection that reads a label, apart from the in-sample locks. Nothing is refitted or searched to remove the inherited dependence.

* **Upstream.** The PR 47 excluded-block design is inherited unchanged. A fitting row is scored by pair producers fitted without its block and without the outer block, but on the other fitting blocks. That within-pool dependence remains, and the streams are not presented as more independent than they are.
* **B0 test.** Flipping every label of one inner fold leaves that fold's inner-OOF scores unchanged *given the fixed plan and parameters*, while the other folds' scores change.
* **A0 tests.** These use the registered configuration (stratified partitions):
  * Exchanging six subscribers' and six non-subscribers' labels inside a decided fold re-draws the partitions. On the fixture, 161 of 1,204 rows changed fold, the decided fold's Pass 1 scores moved by up to .224, and 1 remainder membership changed.
  * With the realized Pass 1 and nested eligibility partitions replayed (frozen), the decided fold's Pass 1 scores (to 1e-12), its t1_j and its remainder membership are unchanged. The other folds' t1_e and scores do change.
  * The v1.0.0 test (unstratified partitions, no freezing) is kept, but only as a diagnostic for a label-independent partition.
* **Outer.** Outer labels stay behind the Step 4A guard until both prototypes' lock records and outer receipts are sealed. No outer outcome guides a fit, cut, configuration or lock.
  * Fold k's inputs and A0's pool hold no block-k row, and both prototypes' fold preparations ignore the outer labels (tested).
  * The PR 47 Meta winners were selected on fold k's fitting rows only.
  * Outer labels touched A0 only through the inherited forest-profile tuning, which was fixed before PR 38.
* **Between prototypes.** Both configurations are fixed in one registration before either is fitted. Outer actions are computed only after both lock records exist, so neither prototype's outer results can shape the other.

### Shared budget and fit graph

One run holds both prototypes' first-evaluation allocation: one configuration each, B0 ≤ 60 boosters, A0 ≤ 200 forests, and 3,600 charged seconds shared between them. No other allocation is borrowed.

| Nodes | Estimators | Expected time |
|---|---|---|
| `b0_fit_f0` … `b0_fit_f4` | 8 boosters each (2 heads × (3 inner + 1 deployment)): 40 | about 3–4 s per booster: 150–250 s |
| `a0_fit_f0` … `a0_fit_f4` | 37 forests each: 185 | PR 47 router nodes took 134–206 s with 29 columns; up to about 350 s here: 1,050–1,750 s |
| locks, `b0_outer`, `a0_outer`, evaluation | none | seconds |

* **Order.** The B0 fits, the B0 locks, the A0 fits, the A0 locks, both outer nodes, then the evaluation. B0 has priority, and nothing upstream is refitted.
* **Reconciliation.** 40 of 60 boosters (20 spare, enough for two node retries); 185 of 200 forests (15 spare); about 1,200–2,000 of 3,600 s.
* **Estimator reservations.** Each fit attempt has one durable file, `nodes/<node>/estimators_<n>.json`, holding exactly its node, attempt, category, allowance and count.
  * The file is written with count 0 *before* the attempt's progress and attempt files.
  * Before estimator j starts, the count is raised to j (temporary file, fsync, atomic replace). The runner does this by wrapping the estimator's fit inside the Meter.
  * If that write fails, estimator j is not started: `AccountingStop`, a BaseException that no estimator code or Meter can swallow. The attempt is left interrupted.
  * An estimator beyond the attempt's allowance — the smaller of the node's registered count and the ceiling left — is never started (`CeilingStop`).
  * After each call, the Meter's count must not exceed the reservations.
  * So the count is never below the estimators that ran. It is at most one above, for an attempt interrupted between a reservation and its estimator's start.
  * The estimators that run can never exceed 200 forests or 60 boosters, interrupted attempts and retries included.
* **Charges.**
  * Seconds: every attempt's elapsed time counts, fold preparation included.
  * Estimators: every attempt is charged its durable count. Its receipt or failure record must equal that count wherever it states one.
* **Reconciliation of the evidence.** Every command rebuilds the ledger and fails closed (`StateError`) on any of the following:
  * a count file without exactly its fields, or naming another node or attempt;
  * the wrong category;
  * a negative, non-integer or boolean count or allowance;
  * an allowance above the registered per-fold count;
  * an attempt (attempt or progress evidence) without a count;
  * a count without attempt or progress evidence, other than the next attempt's zero reservation;
  * attempt files that are not 1..m, or a nonzero count without its attempt file (estimators start only inside an attempt, after its attempt file exists), even when its progress survives;
  * a zero count without an attempt file anywhere except attempt m+1 of a node that can still start one;
  * a receipt or failure record contradicting the count;
  * an estimator file outside every fit node.

  A count above its allowance is a recorded overrun. It is charged as recorded, never clamped, and `exceeded` reports it, which stops the prototype.
* **Admission.** A fit of prototype p starts only if all three hold:
  * no overrun is recorded;
  * p's charged estimators plus its per-fold count fit within p's ceiling;
  * the shared charged seconds plus max(p's unit, p's longest ended fit) fit within 3,600 s. The units are 40 s for B0 and 210 s for A0.
* **Pre-attempt stops.** A session that stopped after attempt m+1's zero reservation and progress, before its attempt file, fitted nothing. Its charge (the progress plus a heartbeat) stays in the ledger. The attempt that reuses the number starts with that charge, so the charge survives the rewrite of the progress file. In-fit deadlines then count it once more, which is conservative.
* **Retries.** An interrupted node gets one retry, inside the ceilings. All five A0 folds can still be admitted only if the interrupted A0 attempts were charged 15 forests or fewer in total.
* **During a fit.** The shared seconds remaining are checked after every metered call (the Commit 2 deadline listener, overrunning by at most one call). The estimator allowance is checked before every estimator.
* **Ledger order.** Each prototype's ledger covers the work through it in registered order: B0 alone, then B0 and A0. A ceiling that A0 exceeds never changes B0's accounting or disposition.

### Execution, authentication and recovery

`selective_cascade/opaque_run.py` reuses the Commit 2 node store, attempt, ledger reconciliation and evaluation helpers unchanged. It adds:
* the estimator reservations;
* the shared OPAQUE ledger and per-prototype admission;
* the duplicate-run guard;
* the seal binding.

* **Authentication.** Every command authenticates:
  * the pinned registration, the registered code and the settings digest (the PR 47 Meta winners are read from the authenticated Step 4A lock record);
  * the stream seal and the PR 47 pool references;
  * the comparator-curve seal: `curves.bind` takes it at its content digest and requires its node contract and Step 2A implementation.
* **Run identity.** `existing_runs` classifies every folder named as a run (`c<commit>_<date>_<time>`).
  * A folder without a plan passes only as a Commit 1 record folder: not Commit 3, and holding no node store, node receipt, OPAQUE record or plan file.
  * Any other folder's plan must authenticate (sidecar and content digest) and name its folder's run id and commit. It must also belong to a known registration:
    * this one (Commit 3, with a complete id, version and digest; any version counts);
    * the Step 2A GLASS-A0 registration (Commit 2);
    * the comparator seal (Commit 2, its plan naming the decision contract digest as a string).
  * Anything else fails closed.
* **Sessions.** `--run` and `--resume` hold an OS lock on `research_logs/pr48/.opaque_session.lock` for the whole session (`flock`, or `msvcrt.locking` on Windows). The operating system releases it when the process ends, so an interrupted session leaves no stale lock, and a concurrent session is refused.
* **Reservation and publication.** Under the lock, `--run`:
  * refuses if any run of this registration, the reservation `research_logs/pr48/opaque_reservation.json` or the publication record `research_logs/pr48/opaque_publication.json` exists;
  * reserves the new run id (complete record, fsync, exclusive hard link; an exclusive create where hard links are unavailable);
  * announces the id;
  * stages the run's plan and renames the staged folder into place, so the run appears with its authenticated plan or not at all;
  * writes the publication record (run id, reservation digest, plan digest);
  * only then fits.
* **Resume.** `--resume` accepts only the reserved run id, and reads the run's state from the two records outside the run folder:

  | Records and folder | Meaning | `--resume` |
  |---|---|---|
  | reserved, not published, no run folder | stopped before publication: nothing fitted | publishes the run now (an unpublished staging copy is set aside; one holding node evidence fails closed), then runs |
  | reserved, not published, run folder without node evidence | stopped between the rename and the record | writes the record now, then runs |
  | reserved, not published, run folder with node evidence | inconsistent | fails closed |
  | published, run folder present with the recorded plan | normal | reopens the run and runs |
  | published, run folder missing | fitting may have begun | fails closed; nothing is recreated (restore the folder) |
  | a publication not naming the reservation, a torn or forged record, a lost reservation | inconsistent | fails closed |
* **Recovery.** A completed node is verified and reused, never refitted. A failed node is never rerun. An interrupted node gets one retry. An outer node interrupted before its receipt is recomputed from the sealed locks.
* **Dispositions.**
  * `locked` (every fold locked): evaluated against every criterion.
  * `infeasible` (a fold without a feasible lock): descriptive only.
  * `unresolved` (an incomplete fold, a ceiling stop, an exceeded ceiling or a recorded overrun): never scored.
  * A prototype that completed stays verifiable when the other ends unresolved.

### Step 3B evaluation (implemented, not executed)

The evaluation uses the 32,033 common outer rows of the bound seal (3,697 subscribers). For each prototype it records, pooled and per fold:
* coverage, precision, NPV, effective recall over all subscribers, selective risk, F1/F2 on issued calls and effective F1/F2 over all subscribers, class retention, support, counts, and calls changed against the native corrected OPAQUE calls;
* error enrichment with its numerators and denominators, the recall concession, and whether the original NPV .963 is reached (reported separately from the .952 floor);
* every component policy on identical rows (B0: each head alone and the joint policy; A0: Pass 1 alone, Pass 2 alone and the joint policy), with the rows and subscribers in each joint state or path;
* analytic random deferral and the D5 oracle at the prototype's coverage, the PR 47 selective reference point, and whole-system loss under the nine reviewer scenarios (reported apart from the autonomous values);
* AP and ROC-AUC of every traced ranking score against the class it ranks (B0: each head; A0: p1 over every outer row and p2 over the rows Pass 2 scored), pooled and per fold. No score is a calibrated probability, so no calibration is reported;
* costs (below).

**Locked prototypes** are evaluated further:
* R1 and R2 at matched coverage: window .005, never widened; paired bootstrap; Bonferroni at m = 4 (the candidate families are unchanged);
* outer tolerances: precision .008, NPV .002, none for recall;
* enrichment ≥ 2.0, fold coverage SD ≤ .05, and class support;
* selection-adjusted intervals at 1 − .05/(mK).
  * K follows the contract's literal definition: the prototypes that reached outer scoring. It is 2 when both are scored and 1 when one is. At 0, no interval is computed.
  * A prototype scored descriptively because it was infeasible counts; one left unresolved, never scored, does not.
  * When K < 2, a K = 2 interval is added as a labelled sensitivity, never the registered quantity.
  * No arm-wide familywise claim is made.

The evaluation reports the numbers of prototypes authorized, attempted (at least one fit attempt), completed (every fold locked or infeasible) and scored (= K) separately. A_model stays pending until the ablations, which have since moved from Commit 4B to [Phase 3](#scope-decision-ablations-move-to-phase-3-2026-12-22-before-registration).

**Costs.** The outer receipt records wall-clock seconds per fold and phase, on one thread:
* replay preparation: rebuilding the fold's fitting-side state and node identity — for A0, the pool engineer, edges and inner-bin provider;
* model loading;
* outer feature transformation;
* estimator prediction;
* decisions and traces;
* the reconstruction check, which re-derives every action from its trace;
* the total outer time and the rows.

Serving = features + prediction + decisions, also given per row. Replay = preparation + reconstruction check, which is research overhead. Loading is reported apart. These are single measurements and descriptive. They are recorded once and never recomputed or compared by `--verify`, which reproduces everything else exactly. The evaluation also lists each scored prototype's fit seconds and estimators next to these costs. No monetary utility is computed.

**A0 against B0.** This comparison is exploratory, at 95%. It shows both locked policies side by side, with a paired selective-risk contrast only when their pooled outer coverages differ by at most .005. Otherwise it is reported as `unmatched`, with no contrast and no interpolation. It is `unavailable` unless both prototypes are locked.

### Traceability

The records answer, without refitting:

| Question | Where it is recorded |
|---|---|
| Rows qualifying for each action | B0: each row's eligibility flags and joint state. A0: each row's p1, p2 and path |
| Subscribers and non-subscribers issued or abstained | each component's counts and the counts per joint state or path, on fitting and outer rows |
| Failed constraints | B0: pairs failing each requirement, and near misses. A0: the missed floors and each solve's rejected-band counts. Outer rows: achievement levels |
| Feasible candidates | B0: pairs evaluated and pairs feasible. A0: feasible bands per solve |
| Both and neither counts; the effect of removing conflicts | B0: the joint states, and each head alone against the joint policy |
| Where each head or pass added correct decisions or errors | the component policies' TP, FP, FN and TN |
| Resources | node receipts (seconds, estimators, meter), the estimator reservations, the lock records' ledgers, the outer receipts' phase timings, the evaluation's costs and candidate counts |
| Why something failed or did not qualify | lock reasons, A0 outcomes with their errors, ceiling and accounting stops, recorded overruns, disposition criteria |

Every outer action is rebuilt from its trace fields and the fold's cuts before the outer receipt is written. `--verify` recomputes every outer array from the serving copies and compares it exactly.

### Validation in Step 3A

`selective_cascade/test_opaque.py` has 67 tests (41 functions, some parametrized) and runs in about 100 seconds. It uses small fixtures and real lightweight fits: Meta-XGBoost boosters, 10-tree forests, and 1- or 2-tree estimators in the accounting simulations. With the 11 Commit 1 and 28 Step 2A tests, all 106 package tests pass. The 127 tests of the reused RF router, PR 38 evidence and Meta estimator also pass. The new tests cover:
* **B0 decisions:**
  * the joint table, whole ties and exact level boundaries, and the joint grid against direct counting;
  * the lock after conflicts: one conflict changing joint precision, NPV and recall, and conflicts breaking recall;
  * support, coverage and tie-breaks;
  * one-sided weights, conditional inner-OOF label invariance, and the equal-weight mirror.
* **A0 decisions:**
  * bands and components;
  * binary, label-free and tie-preserving score predicates;
  * 37 forests fitted on upstream evidence, and that evidence's consumption;
  * label exchange under the registered stratified partitions, unfrozen (the partitions are re-drawn) and frozen (invariant), plus the unstratified diagnostic;
  * outcome classification from evidence.
* **Estimator accounting:**
  * the review's case: writes failing from the first forest leave 0 run and 0 charged, and from forest 21 leave 20 and 20, with the retry charged on top;
  * five late-interruption schedules with real fits through the runner's node logic (deaths after the last estimator, deaths after failed writes): what ran never exceeds 200 forests or 60 boosters and is charged exactly;
  * interruptions just before and just after a reservation write, charged 4 and 5 for 4 that ran;
  * an attempt trying a ninth booster, stopped before it starts;
  * eight impossible counts (−30, a float, a boolean, a string, a negative allowance, the wrong category, an allowance above the registered count, an extra field);
  * orphaned, misplaced, missing and conflicting evidence;
  * a recorded overrun charged unclamped and stopping the prototype;
  * the shared ledger in registered order;
  * seconds ceilings.
* **Run identity and sessions:**
  * every legitimate folder recognized (Commit 1 records, the seal's string registration, a GLASS-A0 run, non-run folders), and any OPAQUE version counted;
  * ten damaged, incomplete or foreign cases failing closed, including the review's `{}` plan beside a node store, a plan without its identity fields, a copied run folder and a tampered plan;
  * one reservation, with a second `--run`, a wrong `--resume`, a second reservation, a lost reservation and a forged reservation all refused;
  * two concurrent starts (threads): exactly one runs;
  * a second process holding the session lock: refused, then free once that process dies;
  * an interrupted reservation published by `--resume` exactly once, with its staging copy set aside;
  * the lock released after a failed session.
* **Recovery (1.2.0), with the real store and `run_fit_node`:**
  * the review's evidence (20 forests, 90 s, no attempt file): refused by the ledger, the fit path and `--resume` before anything is written or fitted, with every file byte-identical. `--status` shows the raw evidence and exits inconsistent;
  * six cases of missing attempt evidence after earlier attempts, all failing closed: after an interrupted attempt, a lost first attempt file, lost files below a later attempt, after a completed attempt, after a failed attempt, and an orphaned nonzero count beside progress;
  * genuine pre-attempt stops, first attempt and retry: recovered under the same number with the earlier charge kept;
  * a retry still refused at the estimator ceiling, with nothing written;
  * the publication states:
    * stopped right after the reservation: published once by `--resume`;
    * stopped before the rename and before the record (staging copy set aside, record written later);
    * node evidence without the record, and torn or forged records: fail closed;
    * a published run whose folder, with consumed work, was moved away: fails closed, and resumes again once restored;
    * normal resume of the intact run;
    * duplicate starts refused after every recovery.
* **Runner:**
  * both prototypes end to end, with resume and verify run while fits are forbidden, a tampered outer archive refused, and the phase timings recorded, consistent and not reproduced;
  * a node interrupted twice: B0 is left unresolved and unscored, while A0 is scored with K = 1 and a labelled K = 2 sensitivity;
  * one interruption recovered by a single retry, while an A0 ceiling too small for one fold leaves A0 refused and unscored;
  * an admitted fit stopped at the actual seconds ceiling: K = 0, no interval, candidate counts 2 authorized / 1 attempted / 0 completed / 0 scored;
  * `--check` with fits forbidden: zero fits, and no run, reservation or staging created;
  * seal-binding refusals;
  * both prototypes' fold preparations ignoring outer labels;
  * Commit 1 and Commit 2 code untouched;
  * the registration pin and its binding to the contract's reservation.

Against v1.1.0, the final review's cases reproduce:
* 20 forests and 120 s charged before resume, 0 and 30 s after, with `estimators_1` overwritten;
* a pre-attempt stop's 120 s falling to 30 s;
* a moved run folder that had consumed 30 forests republished fresh and charged 0.

Against v1.0.0, the same scenarios reproduce the first review's findings:
* 1 forest charged for 20 run;
* 220 forests run against the 200 ceiling, and 62 boosters against 60;
* the `{}` plan and a plan without identity fields taken for unused allocations or for valid runs;
* no protection against concurrent starts.

Each fold's registered Meta parameters were also fitted once on synthetic rows, giving 8 metered boosters per fold. Every fixture result checks a mechanism on synthetic data; none is research evidence.

### Step 3B commands (PowerShell, from `prototype\bank_pipeline`, PR 47 environment)

Zero fits, as a preflight:
```
$env:PYTHONHASHSEED = "0"
python -m selective_cascade --verify c1_20261219_171459
python -m selective_cascade.a0 --verify c2_20261220_005121
python -m pytest selective_cascade -q -p no:cacheprovider
python -m selective_cascade.opaque_run --check
```

`--check` writes nothing except the session lock file, which is empty and Git-ignored. It:
* authenticates everything and binds the seal with its arrays;
* builds every fold's inputs, including the A0 bins and provider;
* classifies every run folder;
* reports the reservation (expected: none) and whether the session lock is free;
* prints the fit graph with its reconciliation.

The run, which spends the allocation once:
```
python -u -m selective_cascade.opaque_run --run              # reserves, prints the run id first, then runs
python -m selective_cascade.opaque_run --status <run id>     # read-only, at any time
python -m selective_cascade.opaque_run --resume <run id>     # only after an interruption: the reserved id
python -m selective_cascade.opaque_run --verify <run id>     # zero fits
```

**After an interruption,** run `--status` and then `--resume` with the printed run id (also in `research_logs\pr48\opaque_reservation.json`), in the same environment and at the same commit. Only one session may run at a time.
* `--status` exits 1 and lists the problems when any evidence is inconsistent. Do not resume then; report it.
* Never delete, move or edit anything in a run folder, either record or `.opaque_staging`. A published run whose folder is missing cannot be resumed until the folder is restored.
* If any command reports `StateError` or `ContractError`, stop and report it.
* Starting a new run is refused.

### Files and artifacts

| Path | Role |
|---|---|
| `selective_cascade/opaque.py` | Both decision procedures: heads, levels, joint grid, the B0 lock and diagnostics; A0 predicates, configuration, recording solver, outcomes, lock, serving copy, importances and scoring |
| `selective_cascade/opaque_run.py` | Registration, code and settings checks, inputs, seal binding, store, estimator reservations, shared ledger and ceilings, run identity, session lock, reservation and publication, the fit, lock, outer and evaluation nodes, CLI |
| `selective_cascade/opaque_pin.py`, `research_logs/pr48/step3a_opaque_v1.json` | The Step 3A pin and registration (version 1.2.0) |
| `selective_cascade/test_opaque.py` | The Step 3A tests (beside the package, outside the hashed `tests/` root) |

**Tracked.**
* `research_logs/pr48/opaque_reservation.json` and `research_logs/pr48/opaque_publication.json`, which carry their content digests inside.
* Per run: `plan`; the node receipts `node_b0_fit_f<k>`, `node_a0_fit_f<k>`, `node_b0_outer` and `node_a0_outer`; `opaque_b0_locks`, `opaque_a0_locks` and `opaque_evaluation`. Each has its `.sha256` sidecar.

**Git-ignored.**
* Under `*/nodes/` (the existing rule): contracts, attempts, progress, estimator reservations, failure records, deployment heads, serving copies, inner-OOF and nested arrays, and outer traces.
* `.opaque_session.lock` and `.opaque_staging/`, which are local session state (new rules).

Nothing is moved or consolidated.

### Decisions for review

1. B0's heads read only the two probabilities, while A0 also reads router bins. The prototypes therefore differ in direct feature evidence, not only in arbiter family.
2. B0's one-sidedness comes from its targets and floor-anchored class weights. Its hyperparameters are each fold's PR 47 Meta winner, which was selected with the router channels present and with every fitting label (lineage above).
3. Each B0 head's candidates must meet that head's own floor. The lock searches every pair on joint actions, and the final tie-break is the higher cuts.
4. A0 keeps the inherited leakage-rate cap (.15) and supports. PR 47's router Pass 1 band (NPV .9594, 41.6% of rows) sat near that cap.
5. A0 has one candidate per fold, because moving a cut would need a new Pass 2 fit.
6. A0 sees each probability at ten-band resolution (nine cumulative indicators), because its machinery accepts binary inputs only.
7. An estimator is charged from its reservation: never below what ran, and one above only if an interruption falls between a reservation and its estimator's start. With 15 forests spare, all five A0 folds fit only if interrupted A0 attempts were charged 15 forests or fewer.
8. A0 is contrasted with B0 only within the .005 coverage window.
9. A0's fitting-side lock uses the inherited `predict_train_oof` decisions (above), so both prototypes lock on inner out-of-fold scores cut in-sample.
10. K is literal (prototypes scored). A labelled K = 2 sensitivity interval is added when K < 2.
11. Any run of this registration id, of any version, spends the allocation. A Commit 4 run folder in the PR 48 root would make the guard fail closed until that runner is registered with it.

### Limitations

* B0's heads are complementary weighted estimates of one probability, so its policy can approach two cuts on one ranking. The differentiation measures report this; nothing corrects it.
* Both prototypes' fitting-side metrics select cuts using every fitting label (in-sample). The outer rows are the evaluation of record.
* Both prototypes' out-of-fit quantities are honest only given selections that read every fitting label: B0's parameters and inner plan, and A0's stratified partitions. A0's forest profile also saw outer labels when it was tuned (PR 37). No search or refit removes this.
* Cuts chosen on inner-OOF or nested scores are applied to deployment models fitted on all fitting rows, so the score scale can shift, as in PR 47.
* Neither class weighting nor fitting-side attainment gives a population-level Neyman–Pearson guarantee.
* A0's bins and Pass 2 read label-dependent pool features (PR 37 F17 L1).
* Isotonic plateaus in the XGBoost probability create ties that neither prototype can split.
* The session lock serializes sessions on one machine and file system, not machines sharing a network folder; the tracked reservation and publication records still refuse a second run there.
* Where hard links are unavailable, a crash while either record is being written leaves one that fails closed and must be inspected by hand.
* Recovery cannot tell a lost attempt file from a tampered one, or a lost publication record beside node evidence from a deleted one. Both fail closed and need manual inspection. A published run whose folder is lost cannot be resumed until it is restored; this is by design.
* An attempt that carries a pre-attempt stop's charge has its in-fit deadline shortened by that charge, which is conservative.
* Scoring times are single wall-clock measurements, so they are descriptive, not a benchmark. Real fit times are unknown until Step 3B.
* Every PR 47, Commit 1 and Commit 2 limitation carries forward.

## Commit 3, Step 3B — OPAQUE-B0 and OPAQUE-A0 first evaluation

**Disposition: both prototypes `failed`, and neither qualifies.** Both locked in every fold under the single registered configuration of registration 1.2.0. The registered criteria they fail are R1, R2 and error enrichment. Their constraint criterion is `inconclusive: near-feasible`. The exploratory A0-against-B0 comparison is `unmatched`, because their coverages differ by .2270. The corrected OPAQUE reference therefore stays in place. Nothing was changed in response to these results: not the floors, tolerances, margins, certainty grids, estimator configurations, locks or dispositions. Nothing was refitted.

**Evidence roles.** These are training-side development results on the 32,033 PR 47 common outer rows (3,697 subscribers):
* **Fitting-side diagnostics** come from each fold's fitting pool. Both prototypes choose their cuts on inner out-of-fold scores using every fitting label, so their fitting attainment is in-sample.
* **Development evaluation** is the outer scoring. It is the evaluation of record.
* **Independent generalization:** none. PR 48 has no unexposed population (`evidence_roles`).

Every "descriptive" row below is outside the registered criteria.

### Execution and records

The run `c3_20261220_132028` ran once on Windows. It started at 21:20:28 UTC and its evaluation was written at 21:40:25 UTC (19 min 57 s).
* **Charges.** 1,121.3 of the 3,600 shared seconds. B0: 5 fits, 40 of 60 boosters. A0: 5 fits, 185 of 200 forests.
* **Clean run.** Every node completed on attempt 1, with no interruption, retry, overrun, accounting stop or ceiling stop.
* **Budget.** The unspent allocation stays with these two registered configurations. It funds no other configuration and raises no other ceiling.

| Record | Role | File SHA-256 | Content SHA-256 |
|---|---|---|---|
| [`opaque_reservation.json`](opaque_reservation.json) | Write-once reservation (v1.2.0, pid 30472) | `73053561…` | `8e396804…` |
| [`opaque_publication.json`](opaque_publication.json) | Publication; binds the reservation and the plan | `017df08b…` | `efe0d89e…` |
| [`c3_20261220_132028/plan.json`](c3_20261220_132028/plan.json) | Run plan; binds the seal `c2_20261220_004101` (`f53555d9…`) | `ded6b923…` | `a4b024af…` |
| [`node_b0_fit_f0.json`](c3_20261220_132028/node_b0_fit_f0.json) … [`node_b0_fit_f4.json`](c3_20261220_132028/node_b0_fit_f4.json) | B0 fit receipts | `e5b0c5a1…`, `c774e24f…`, `5ea554b7…`, `fbfca022…`, `ffaf5582…` | `6abbb4dd…`, `74c71d86…`, `d29576c2…`, `d1d29be7…`, `f0c472ed…` |
| [`node_a0_fit_f0.json`](c3_20261220_132028/node_a0_fit_f0.json) … [`node_a0_fit_f4.json`](c3_20261220_132028/node_a0_fit_f4.json) | A0 fit receipts | `6c38a111…`, `269675b6…`, `4a298efc…`, `9f503c17…`, `b94171f7…` | `e47a04f7…`, `8c4aaf4b…`, `64688cea…`, `3624ccc5…`, `84185905…` |
| [`opaque_b0_locks.json`](c3_20261220_132028/opaque_b0_locks.json), [`opaque_a0_locks.json`](c3_20261220_132028/opaque_a0_locks.json) | Fitting locks, diagnostics and shared ledger | `47d8936a…`, `f535d0cf…` | `d037ab55…`, `2b720dec…` |
| [`node_b0_outer.json`](c3_20261220_132028/node_b0_outer.json), [`node_a0_outer.json`](c3_20261220_132028/node_a0_outer.json) | Outer actions, traces and timings | `2477ecc0…`, `4f2b7d82…` | `b4b80bd6…`, `082565e5…` |
| [`opaque_evaluation.json`](c3_20261220_132028/opaque_evaluation.json) | Evaluation | `c3f9d954…` | `fcf320a6…` |

Every run record has its `.sha256` sidecar beside it. The two root records carry their digests inside. The run's `nodes/` store is Git-ignored and stays on the Windows machine, together with the Step 2B stores and the seal's store. `--verify`, `--resume`, the diagnostic below and any later zero-fit reading need them.

**Environment.** Windows, Python 3.14.3, scikit-learn 1.9.1, XGBoost 3.4.1, numpy 2.5.4. The code was at `773e36f` plus the uncommitted Step 3A files. All nine registered files' LF digests equal registration 1.2.0 in every record.

**Verification on Windows.**
* Preflight: Commit 1 and Commit 2 `--verify` passed, and `--check` ran with zero fits.
* Package tests: 105 passed and 1 failed in the full package run. The failure was `test_concurrent_sessions_cannot_both_start`, a test-timing problem in the Windows lock test. After the reviewer's test-only correction to that test, one targeted corrective retest passed (9.50 s). No second full run was made. The correction changes no registered file.
* `--status` after the run: consistent, with no problems.
* `--verify c3_20261220_132028`: both locks `locked`, outer actions and evaluation reproduced, environment matches.
* Post-run Commit 1 `--verify`: verified (`899affb6…`). Post-run Commit 2 `--verify`: locks infeasible, outer and evaluation reproduced.
* Git status before and after the run differs only by the run folder's 32 files and the two root records.

**Independent authentication (Linux, zero fits, records only).** The evidence ZIP's SHA-256 is `4a560161…`. Windows paths were normalized without changing any contents. Then:
* all 16 run records authenticate (file SHA-256 against its sidecar, content digest and run identity through `research_records.read_run_record`);
* the reservation and publication identify the run and registration 1.2.0, and the publication binds the reservation digest and the plan digest;
* the plan's registration, settings (`d10e37f2…`), budget, decision contract (`87130350…`), implementation digests and curve binding (`c2_20261220_004101`, `f53555d9…`) equal registration 1.2.0;
* each fit receipt's contract digest equals `node_contract` recomputed from the plan digest, fold, settings and its own preparation summary;
* each outer receipt's contract binds its sealed locks' content digest and the plan's curves;
* the evaluation binding equals both locks' and both outer receipts' content digests and the seal's content digest;
* every lock-ledger charge equals its receipt's estimator count and covers its receipt seconds (by 0.04–0.07 s for B0 and 0.42 s for A0, the charge including the node's work outside the fit meter);
* the reviewer's preliminary numbers were reproduced from the records (below).

### Fitting side (fitting pools; cuts chosen in-sample)

**OPAQUE-B0.** Every fold locked at exactly the floor levels for both heads: positive 450 and negative 952, the first certainty levels the candidate sets allow. The lock maximizes coverage, so it took the least strict feasible pair, and that pair sat at the floors.

| Fold | Rows / subscribers | Meta winner | Pairs feasible / evaluated | Cuts + / − | Coverage | Precision | NPV | Effective recall | Risk | Positive / negative / neither (both) | Spearman | Jaccard + / − |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---|
| 0 | 25,219 / 2,955 | 6 | 32 / 2,709 | .3359 / .4190 | .7746 | .4502 | .9520 | .5350 | .1776 | 3,512 / 16,022 / 5,685 (0) | .9811 | .9554 / .9301 |
| 1 | 25,423 / 2,950 | 4 | 16 / 3,726 | .3510 / .3993 | .7955 | .4500 | .9520 | .5247 | .1732 | 3,440 / 16,784 / 5,199 (0) | .9929 | .9632 / .9629 |
| 2 | 25,498 / 2,953 | 4 | 136 / 4,389 | .3032 / .4106 | .8099 | .4501 | .9521 | .5588 | .1765 | 3,666 / 16,985 / 4,847 (0) | .9918 | .9870 / .9656 |
| 3 | 25,487 / 2,951 | 4 | 91 / 5,025 | .3367 / .4054 | .7572 | .4502 | .9521 | .5483 | .1803 | 3,594 / 15,705 / 6,188 (0) | .9919 | .9623 / .9709 |
| 4 | 25,296 / 2,949 | 1 | 77 / 3,960 | .3178 / .4139 | .7553 | .4501 | .9520 | .5371 | .1796 | 3,519 / 15,588 / 6,189 (0) | .9600 | .9426 / .8935 |

* **Why pairs failed.** Infeasible pairs failed on effective recall (2,625–4,800 per fold) and coverage (1,943–3,431); 0–3 failed on support. None failed on precision or NPV, because every candidate set starts at its head's floor.
* **Slack.** The fitting precision and NPV slack is at most .0002 above the floors.
* **Differentiation (descriptive; no decision depends on it).**
  * Spearman correlation is between the positive score and the negated negative score.
  * Jaccard compares each head's eligible set with the equal-size whole-tie set of the other head's ranking.

**OPAQUE-A0.** One candidate per fold (Step 3A decision 5). The Pass 1 band, the largest NPV-feasible band and the rejected bands come from the deployment solve. The nested solves gave the same picture.

| Fold | t1 / t2 | Pass 1 band rows (share) | Pass 1 NPV | Pass 1 leakage | Largest NPV ≥ .952 band (leakage) | Bands rejected: leakage / NPV / support (of all) | Pass 2 band | Pass 2 precision (best supported) | Pass 2 recall | Joint coverage | Remainder rows / subscribers |
|---|---|---:|---:|---:|---|---|---:|---|---:|---:|---|
| 0 | .2982 / .6507 | 11,088 (.4397) | .9600 | .1499 | 16,763 (.2721) | 5,912 / 3,622 / 47 (9,140) | 3,524 | .4501 (.6465) | .5367 | .5794 | 14,454 / 2,529 |
| 1 | .2867 / .6637 | 11,340 (.4461) | .9611 | .1495 | 17,336 (.2820) | 5,712 / 3,492 / 54 (8,647) | 3,420 | .4503 (.7300) | .5220 | .5806 | 14,006 / 2,503 |
| 2 | .3023 / .6690 | 10,945 (.4292) | .9596 | .1497 | 16,660 (.2706) | 5,986 / 3,677 / 27 (8,842) | 3,552 | .4502 (.6818) | .5415 | .5686 | 14,945 / 2,529 |
| 3 | .2979 / .6137 | 11,224 (.4404) | .9607 | .1494 | 16,565 (.2694) | 5,763 / 3,548 / 53 (8,720) | 3,610 | .4507 (.6842) | .5513 | .5820 | 14,451 / 2,518 |
| 4 | .2948 / .6299 | 10,987 (.4343) | .9598 | .1499 | 16,201 (.2635) | 5,866 / 3,670 / 65 (8,819) | 3,648 | .4501 (.6584) | .5568 | .5785 | 14,603 / 2,525 |

* **Binding constraints.** In every fold the inherited Pass 1 leakage cap (.15) binds (selected leakage .1494–.1499), and leakage rejects more bands than NPV does. The largest band meeting NPV ≥ .952 would have been 47–53% larger, with leakage .26–.28. Pass 2 binds at the precision floor.
* **Impurity importances (descriptive, non-causal).**
  * Upstream-score columns carry .875–.943 of Pass 1 importance and .807–.901 of Pass 2's. XGBoost-derived columns carry .70–.81.
  * The two votes plus the disagreement flag carry .39–.45.
  * The 29 router bins share .06–.19. `eci_cold` is the largest single bin in 7 of the 10 forests, reaching .115 in fold 2 Pass 2 (.069 in its Pass 1). Every other bin carries at most .025.

### Outer results (development evaluation; pooled)

| Policy | Issued + | Issued − | Abstained | Coverage | TP | FP | TN | FN | Precision | NPV | Effective recall | Selective accuracy | Selective risk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **OPAQUE-B0** | 4,457 | 21,782 | 5,794 | .8191 | 2,003 | 2,454 | 20,717 | 1,065 | .4494 | .9511 | .5418 | .8659 | .17470 |
| B0 positive head alone | 4,457 | 0 | 27,576 | .1391 | 2,003 | 2,454 | 0 | 0 | .4494 | — | .5418 | .4494 | .5506 |
| B0 negative head alone | 0 | 21,782 | 10,251 | .6800 | 0 | 0 | 20,717 | 1,065 | — | .9511 | 0 | .9511 | .0978 |
| **OPAQUE-A0** | 4,503 | 14,464 | 13,066 | .5921 | 2,005 | 2,498 | 13,885 | 579 | .4453 | .9600 | .5423 | .8378 | .19276 |
| A0 Pass 1 alone | 0 | 14,464 | 17,569 | .4515 | 0 | 0 | 13,885 | 579 | — | .9600 | 0 | .9600 | .0801 |
| A0 Pass 2 alone | 4,503 | 0 | 27,530 | .1406 | 2,005 | 2,498 | 0 | 0 | .4453 | — | .5423 | .4453 | .5547 |
| Corrected native OPAQUE (descriptive) | 5,502 | 26,531 | 0 | 1 | 2,269 | 3,233 | 25,103 | 1,428 | .4124 | .9462 | .6137 | .8545 | .19009 |

The B0 states partition the outer rows as positive 4,457 (2,003 subscribers), negative 21,782 (1,065), both 0 and neither 5,794 (629). B0 changes no native call: it only abstains. A0 changes 11 native negative calls to positive (3 subscribers recovered, 8 new false positives) and changes no native positive to negative. Every A0 abstention is `band_uncertain` (13,066 rows, 1,113 subscribers).

**Floors and tolerances (registered).**

| Criterion | OPAQUE-B0 | OPAQUE-A0 |
|---|---|---|
| Precision ≥ .450 (tolerance .008) | .4494: **0.06 points short**, inside tolerance → near-feasible | .4453: **0.47 points short**, inside tolerance → near-feasible |
| NPV ≥ .952 (tolerance .002) | .9511: **0.09 points short**, inside tolerance → near-feasible | .9600: met, 0.80 points above |
| Effective recall ≥ .520 (no tolerance) | .5418: met, 2.18 points above | .5423: met, 2.23 points above |
| Starting NPV .963 (descriptive) | not reached (1.19 points short; best fold .9529) | not reached (0.30 points short; best fold .9617) |
| Constraint disposition | `inconclusive: near-feasible` | `inconclusive: near-feasible` |

**What near-feasible means.** A near-feasible candidate misses one or more exact pooled metric floors (precision or NPV), and each miss lies within the registered outer tolerance (`constraints.outer_achievement`). That tolerance is one binomial standard error at the floor, a descriptive allowance for sampling-level shortfall. Near-feasible is not attainment: it can never qualify or promote a candidate, and the effective-recall floor has no tolerance. B0 misses two exact floors and A0 misses one.

**Other measures.**
* **Fitting to outer, B0.** Coverage rose in every fold, from .7553–.8099 to .7780–.8536, and pooled precision and NPV fell just below floors that the fitting locks met with no slack.
* **Fitting to outer, A0.** Coverage moved from .5686–.5820 to .5463–.6183. Pooled precision fell .0047 below the floor, while NPV held.
* **Retention.** B0 keeps 3,068 subscribers (.8299) and 23,171 non-subscribers (.8177). A0 keeps 2,584 (.6989) and 16,383 (.5782).
* **Where subscribers go.**
  * B0 issues 28.8% of subscribers as negatives (1,065) and defers 17.0% (629).
  * A0 issues 15.7% as negatives (579) and defers 30.1% (1,113).
  * A0's outer Pass 1 leakage is .1566 pooled and .1355–.1737 by fold, against the .15 fitting cap.
* **Recall concession against the native calls.** B0 7.20 points (266 subscribers), A0 7.14 points (264). The floor permits 9.36 points (346).
* **F1 / F2 (issued) and effective F1 / F2.** B0 .5324 / .5987 and .4913 / .5204. A0 .5658 / .6756 and .4890 / .5197.
* **Ranking quality, pooled.**
  * B0: positive head AP .4188 and ROC-AUC .7844 for subscribers; negative head AP .9508 and ROC-AUC .7843 for non-subscribers.
  * A0: p1 AP .4151 and ROC-AUC .7913 over every row; p2 AP .4658 and ROC-AUC .7817 over the 17,569 rows Pass 2 scored.
  * Calibration is not reported, because neither score is a calibrated probability.
* **Support and stability.** The support flag holds pooled and in every fold. Fold coverage SD is .0307 (B0) and .0285 (A0), both within .05.

### Outer per fold (descriptive)

| Fold | Rows / subscribers | B0 coverage / precision / NPV / recall / risk | B0 enrichment | B0 below a floor | A0 coverage / precision / NPV / recall / risk | A0 enrichment | A0 below a floor |
|---|---|---|---:|---|---|---:|---|
| 0 | 6,406 / 737 | .7780 / .4667 / .9509 / .5142 / .1691 | 1.461 | NPV, recall | .6183 / .4411 / .9581 / .5441 / .1929 | .697 | precision |
| 1 | 6,413 / 740 | .8210 / .4479 / .9506 / .5514 / .1772 | 1.750 | precision, NPV | .5840 / .4478 / .9608 / .5392 / .1912 | .902 | precision |
| 2 | 6,399 / 740 | .8425 / .4447 / .9529 / .5595 / .1738 | 1.442 | precision | .6043 / .4397 / .9594 / .5568 / .1973 | .672 | precision |
| 3 | 6,410 / 742 | .8006 / .4412 / .9523 / .5566 / .1799 | 1.083 | precision | .6076 / .4506 / .9602 / .5350 / .1859 | .805 | — |
| 4 | 6,405 / 738 | .8536 / .4487 / .9489 / .5271 / .1734 | 1.725 | precision, NPV | .5463 / .4475 / .9617 / .5366 / .1969 | .678 | precision |

The floors are pooled criteria, so the per-fold flags are descriptive.

### Error enrichment: pooled and within issued class

The registered enrichment is the native calls' error rate on abstained rows divided by their error rate on issued rows, pooled. The within-class split below is derived from the record's counts and checked against its recorded rates to 1e-12. It is diagnostic, not a registered criterion.

| | B0: deferred | B0: retained | B0: ratio | A0: deferred | A0: retained | A0: ratio |
|---|---|---|---:|---|---|---:|
| **Pooled (registered)** | 1,142 / 5,794 (.1971) | 3,519 / 26,239 (.1341) | **1.470** | 1,589 / 13,066 (.1216) | 3,072 / 18,967 (.1620) | **.751** |
| Native positive calls (FP rate) | 779 / 1,045 (.7455) | 2,454 / 4,457 (.5506) | 1.354 | 743 / 1,010 (.7356) | 2,490 / 4,492 (.5543) | 1.327 |
| Native negative calls (FN rate) | 363 / 4,749 (.0764) | 1,065 / 21,782 (.0489) | 1.563 | 846 / 12,056 (.0702) | 582 / 14,475 (.0402) | 1.745 |
| Share of positive calls | .180 of deferred | .170 of retained | | .077 of deferred | .237 of retained | |

* **B0.** It defers both kinds of call in proportion: it keeps 81.0% of native positive calls and 82.1% of native negative calls. Its pooled enrichment of 1.470 lies between its within-class ratios of 1.35 and 1.56, and stays below 2.0.
* **A0.** Within each class its deferred calls err more often than its retained ones: 1.33× for positive calls and 1.75× for negative calls. Pooled, the ratio is .751.
  * This is a composition (Simpson-type) effect. A0 keeps 81.6% of native positive calls, which err 55–59% of the time, but only 54.6% of native negative calls, which err 4–7% of the time.
  * Its deferred rows are therefore 92.3% low-error negative calls, while its retained rows hold more of the high-error positive calls.
  * The same mix puts A0's selective risk (.19276) above the native full-coverage risk (.19009) and above analytic random deferral at its coverage (.19003). B0 (.17470) is below both.

### Registered matched comparisons

R1 compares against the corrected OPAQUE reliability and margin curves, R2 against the `xgb_engineered` standalone curve. Both match at the candidate's pooled outer coverage within the .005 window. The bootstrap is paired, stratified by fold and true class, with 12,000 replicates (seed 4506). Bonferroni intervals are at m = 4 (level .9875). Selection-adjusted intervals use K = 2, the literal number of prototypes scored (level .99375). Benefit is positive when it favours the candidate.

| | B0 R1 | B0 R2 | A0 R1 | A0 R2 |
|---|---|---|---|---|
| Comparator (ordering, side, coverage) | reliability, above, .81922 | standalone, exact, .81912 | reliability, exact, .59211 | standalone, exact, .59211 |
| Reference / candidate risk | .10662 / .17470 | .17908 / .17470 | .09448 / .19276 | .17372 / .19276 |
| Absolute benefit | −.06808 | **+.00438** | −.09828 | −.01903 |
| Relative reduction (margin .10) | −63.9% | **+2.45%** | −104.0% | −10.96% |
| Bonferroni absolute (.9875) | [−.07314, −.06335] | **[.00116, .00762]** | [−.10548, −.09143] | [−.02385, −.01438] |
| Bonferroni relative (.9875) | [−70.2%, −58.2%] | [+0.65%, +4.25%] | [−116.5%, −92.8%] | [−14.0%, −8.2%] |
| 95% absolute | [−.07203, −.06431] | [.00184, .00690] | [−.10384, −.09278] | [−.02279, −.01534] |
| Selection-adjusted absolute (.99375, K = 2) | [−.07360, −.06298] | [.00083, .00792] | [−.10628, −.09066] | [−.02422, −.01386] |
| Folds positive | 0 of 5 | 4 of 5 | 0 of 5 | 1 of 5 |
| Fold benefits | −.0631, −.0700, −.0669, −.0787, −.0618 | +.0125, +.0129, +.0037, −.0066, +.0001 | −.1029, −.1012, −.1070, −.0979, −.0876 | −.0322, +.0048, −.0140, −.0190, −.0313 |
| Verdict | not met | not met | not met | not met |

Each match took the lowest-risk attainable neighbour over every ordering and side, as registered. The margin-ordering neighbours had higher risk: B0 .18940 (.81753) and .18970 (.82019), and A0 .20511 (.59192) and .20494 (.59239). Their compositions are given below.

**B0's R2, requirement by requirement.**
1. Matched comparator: **met** (discrepancy 0).
2. Bonferroni lower bound of the absolute benefit above 0: **met** (.00116, and .00083 after selection adjustment).
3. Positive in at least 4 of 5 folds: **met**, though narrowly. Fold 3 is negative (−.0066) and fold 4 is +.0001.
4. Relative reduction of at least .10: **missed** (.0245).

So R2 is not met. B0's benefit over the standalone is statistically supported but practically small. The registered 10% threshold is not merely unestablished: the upper Bonferroni bound of the relative reduction (4.25%) excludes it.

**A0 against B0 (exploratory).** `unmatched`: the coverages are .5921 and .8191, a gap of .2270 against the .005 window. No contrast and no interpolation were computed.

### Comparator diagnostic (zero fits; external evidence)

The evaluation records each comparator's ordering, coverage, cut and risk, but not its confusion counts. A read-only diagnostic recovered them afterwards from the sealed curves. It ran once on Windows against the local seal store, fitted nothing and wrote nothing itself.

**Provenance.**
* **Script.** `pr48_step3b_comparator_diagnostic.py`, SHA-256 `8a49b0a33d244a40e17b799ebd7087bdc4c8c7b5f30862924c8433b641a41e95`. It is kept with the external Step 3B evidence, not in the repository.
* **Command.** Run from `prototype\bank_pipeline` in the PR 47 environment, on the run's code state: `python -B <path>\pr48_step3b_comparator_diagnostic.py > $evidence\pr48_step3b_comparator_diagnostic.json`.
* **Output.** `pr48_step3b_comparator_diagnostic.json`, SHA-256 `2e2b553b7d686edad109e609e173be79b23c140f8d7c8d4572a1b7a375e7ef22` as written by the PowerShell redirection (UTF-16LE with BOM, CRLF). It is external evidence and is not tracked.
* **Authentication block.** It names evaluation content `fcf320a6…`, seal `c2_20261220_004101` with content `f53555d9…` and contract `236c5a9d…`. All three equal the tracked records.

**Method.**
1. Read the evaluation through `research_records.read_run_record` and require its binding to the seal content.
2. Bind the seal with `curves.bind` at that content digest. This verifies the seal receipt, its output file and every array. Only sealed arrays are read.
3. Treat each sealed curve as the whole-tie retained sets {c ≥ cut} of fixed calls ranked by one confidence, with TP, FP, FN and TN per set and fold. The curves are:
   * `opaque.reliability` and `opaque.margin`: the corrected native calls under PR 47's two orderings;
   * `opaque.standalone`: the `xgb_engineered` calls under their own confidence.
4. Locate each registered comparator and each listed neighbour by its kept count (coverage × 32,033; the kept count rises strictly along a curve). Require the recorded cut and risk, to 1e-12.
5. Report pooled and per-fold counts and the contract's metrics:
   * precision = TP / issued positives, undefined when there are none;
   * NPV;
   * effective recall over all 3,697 subscribers;
   * risk = (FP + 2FN) / kept.

   Each pooled metric floor is checked exactly, with no tolerance.
6. Separately, scan every set of each curve for the three pooled metric floors. Report:
   * the number of qualifying sets and their coverage range;
   * the highest-coverage qualifying set;
   * the lowest-risk qualifying set (ties go to more kept rows);
   * the qualifying set nearest each prototype's coverage (ties go to fewer kept rows).

**Reconciliation.** The reviewer reconciled the four comparators against the evaluation records: coverage, risk, cuts and fold totals. Independently, against the authenticated evaluation (Linux, records only):
* each comparator's kept count, coverage, ordering, cut and risk equal the record's;
* fold counts sum to the pooled counts;
* all 20 per-fold R1 and R2 benefits, recomputed from the diagnostic's fold counts, equal the evaluation's to 1e-12;
* every neighbour's coverage and risk equal the recorded neighbours';
* the margin curve's highest-coverage floor-meeting set equals, count for count, the tracked PR 47 Step 5B `matched_targets` point (precision .45, margin abstention).

### Exact comparator composition (registered R1 and R2 unchanged)

| Policy | Kept (coverage) | Issued + / − | TP | FP | FN | TN | Precision | NPV | Effective recall | Subscriber / non-subscriber retention | Selective risk | Precision ≥ .45 | NPV ≥ .952 | Recall ≥ .52 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|
| **OPAQUE-B0** | 26,239 (.8191) | 4,457 / 21,782 | 2,003 | 2,454 | 1,065 | 20,717 | .4494 | .9511 | .5418 | .8299 / .8177 | .17470 | no (near-feasible) | no (near-feasible) | yes |
| B0's R1 comparator: reliability, set 2,393, cut .90792 | 26,242 (.8192) | 0 / 26,242 | 0 | 0 | 1,399 | 24,843 | undefined | .9467 | 0 | .3784 / .8767 | .10662 | no (undefined) | no | no |
| B0's R2 comparator: standalone, set 23,063, cut .15134 | 26,239 (.8191) | 4,688 / 21,551 | 2,075 | 2,613 | 1,043 | 20,508 | .4426 | .9516 | .5613 | .8434 / .8160 | .17908 | no | no | yes |
| **OPAQUE-A0** | 18,967 (.5921) | 4,503 / 14,464 | 2,005 | 2,498 | 579 | 13,885 | .4453 | .9600 | .5423 | .6989 / .5782 | .19276 | no (near-feasible) | yes | yes |
| A0's R1 comparator: reliability, set 1,771, cut .93789 | 18,967 (.5921) | 0 / 18,967 | 0 | 0 | 896 | 18,071 | undefined | .9528 | 0 | .2424 / .6377 | .09448 | no (undefined) | yes | no |
| A0's R2 comparator: standalone, set 16,909, cut .23499 | 18,967 (.5921) | 3,838 / 15,129 | 1,821 | 2,017 | 639 | 14,490 | .4745 | .9578 | .4926 | .6654 / .5825 | .17372 | yes | yes | no |

* **R1 comparators.**
  * Both issue no positive call and recover no subscriber, in every fold. Their precision is undefined, and their effective recall is 0.
  * B0's comparator keeps 3 more rows than B0 (discrepancy .00009). It meets none of the three floors.
  * A0's comparator keeps exactly A0's count. It meets the NPV floor only.
  * The tracked PR 47 Step 5B decile points of the same reliability arrays corroborate this: no positive call through the 0.80 decile.
* **R2 comparators.**
  * Both keep exactly the candidate's number of rows.
  * At B0's coverage the standalone misses precision by .74 points and NPV by .04, and meets recall. It misses precision in every fold.
  * At A0's coverage it meets precision and NPV, and misses recall by 2.74 points. It meets all three floors in folds 1 and 2 and misses recall in folds 0, 3 and 4.
  * These attainments are descriptive. The registered floors and tolerances apply to the candidates.
* **Margin neighbours (not selected; higher risk).** Both B0 neighbours issue 5,081 positive calls (2,179 TP); A0's issue 4,813 (2,112 TP).

| Margin neighbour | Kept (coverage) | TP / FP / FN / TN | Precision | NPV | Effective recall | Risk | Floors met |
|---|---|---|---:|---:|---:|---:|---|
| B0, below | 26,188 (.81753) | 2,179 / 2,902 / 1,029 / 20,078 | .4289 | .9512 | .5894 | .18940 | recall |
| B0, above | 26,273 (.82019) | 2,179 / 2,902 / 1,041 / 20,151 | .4289 | .9509 | .5894 | .18970 | recall |
| A0, below | 18,961 (.59192) | 2,112 / 2,701 / 594 / 13,554 | .4388 | .9580 | .5713 | .20511 | NPV, recall |
| A0, above | 18,976 (.59239) | 2,112 / 2,701 / 594 / 13,569 | .4388 | .9581 | .5713 | .20494 | NPV, recall |

The reliability neighbours are the comparator itself or, below B0, a set of 26,230 rows (FN 1,399, TN 24,831; risk .10667).

**Implications for matched-coverage selective risk.**
* **What R1 measured.** Selective risk at matched coverage (FP 1, FN 2 per kept row) admits any retained set, whatever it recovers. On these calls the lowest-risk set at a given coverage is reached by deferring positive calls. The native positive calls are wrong 58.8% of the time (3,233 of 5,502); the native negative calls 5.4% (1,428 of 26,531). At both prototypes' coverages, R1's lowest-risk comparator was therefore a set with no positive call.
* **What it cannot separate.** Subscriber recovery is also an architectural objective here: it is the .52 effective-recall floor that the candidates must meet. Matched-coverage risk alone does not distinguish a policy that recovers none of the subscribers from one that recovers 54% of them. Of the observed risk, B0's 2,454 false positives contribute .0935 and A0's 2,498 contribute .1317; the R1 comparators carry no false positive at all.
* **Registered outcomes unchanged.** R1 is not met for either prototype, and the deterioration is statistically supported, exactly as registered.
  * The finding is correctly read as follows: at equal coverage, deferring every positive call of the corrected cascade gives lower selective risk than either prototype.
  * It does not show that a corrected policy that also recovers at least .52 of subscribers is less risky than either prototype at matched coverage.
  * Whether a matched comparison should also condition on recovery is a question of comparator suitability for Commit 4 planning. It does not alter R1.
* **Context (descriptive, not R1).** The margin neighbours issue both classes and recover .589 (B0's) and .571 (A0's) of subscribers. Their risks (.1894–.1897 and .2049–.2051) are higher than the prototype's at the same coverage.

### Matched-coverage trade-offs against the standalone

Both R2 comparators keep exactly the candidate's number of rows, so their counts compare directly. The differences below are net differences of counts, not row-level transitions.

| Candidate − standalone | OPAQUE-B0 (26,239 kept) | OPAQUE-A0 (18,967 kept) |
|---|---|---|
| Positive calls | −231 (4,457 vs 4,688) | +665 (4,503 vs 3,838) |
| Subscribers recovered (TP) | **−72** (2,003 vs 2,075) | **+184** (2,005 vs 1,821) |
| False positives | **−159** (2,454 vs 2,613) | **+481** (2,498 vs 2,017) |
| Subscribers issued as negatives (FN) | +22 (1,065 vs 1,043) | −60 (579 vs 639) |
| True negatives | +209 (20,717 vs 20,508) | −605 (13,885 vs 14,490) |
| Subscribers deferred | +50 (629 vs 579) | −124 (1,113 vs 1,237) |
| Precision | +.0068 (.4494 vs .4426) | −.0292 (.4453 vs .4745) |
| NPV | −.0005 (.9511 vs .9516) | +.0022 (.9600 vs .9578) |
| Effective recall | −1.95 points (.5418 vs .5613) | **+4.98 points** (.5423 vs .4926; 184 of 3,697) |
| Selective accuracy | +.0052 (.8659 vs .8607) | −.0222 (.8378 vs .8600) |
| Weighted errors FP + 2FN | −115 (4,584 vs 4,699) | +361 (3,656 vs 3,295) |
| Selective risk | **−.00438** (.17470 vs .17908) | **+.01903** (.19276 vs .17372) |
| Exact pooled floors met | both: recall only | candidate: NPV, recall; standalone: precision, NPV |

* **OPAQUE-B0.**
  * At the same coverage B0 issues 231 fewer positive calls than the standalone: 159 fewer false positives and 72 fewer recovered subscribers. The ratio of the net change in true positives to the net change in positive calls is .312. This does not establish the precision of a distinct subset of calls.
  * Its selective-risk improvement (.00438; Bonferroni interval [.00116, .00762]; 4 of 5 folds) is statistically supported. It falls below the registered 10% practical margin: the reduction is 2.45%, and the interval's upper bound is 4.25%.
* **OPAQUE-A0.**
  * At the same coverage A0 issues 665 more positive calls: 184 more recovered subscribers (+4.98 points of effective recall) for 481 more false positives. The ratio of the net change in true positives to the net change in positive calls is .277. This does not establish the precision of a distinct subset of calls.
  * It also issues 60 fewer subscribers as negatives, for 605 fewer true negatives.
  * Its selective risk is higher by .01903 (benefit interval [−.02385, −.01438]).
* **Reading.**
  * These are predictive trade-offs between recovering subscribers and avoiding false positives at fixed automation.
  * Under the registered loss (FP 1, FN 2), B0's trade lowers selective risk and A0's raises it. The nine registered reviewer scenarios point the same way (below).
  * Whether 159 fewer false positives are worth 72 fewer recovered subscribers (B0), or 184 more recovered subscribers are worth 481 more false positives (A0), depends on values these records do not contain. That judgement is Phase 3 economic work. No economic superiority is claimed for either side.

### Floor-meeting sets of the sealed curves (descriptive)

The diagnostic scanned every retained set of the three sealed curves for the three pooled metric floors (precision ≥ .45, NPV ≥ .952, effective recall ≥ .52), exactly and without tolerance. The sets are chosen on the outer rows, with their labels. They describe what the sealed curves contain. They are not fitting-locked policies, not matched comparisons and not R1 or R2.

| Curve | Sets on the curve (seal, with the empty set) | Sets meeting the three metric floors | Their coverage range | Highest-coverage set: coverage / precision / NPV / recall / risk | Lowest-risk set: coverage / precision / NPV / recall / risk |
|---|---:|---:|---|---|---|
| Corrected reliability ordering | 3,712 | 0 | — | — | — |
| Corrected margin ordering | 3,712 | 268 | .3795–.4468 | .4468 / .4506 / .9589 / .5407 / .2270 | .4467 / .4506 / .9590 / .5407 / .2269 |
| `xgb_engineered` standalone | 27,833 | 2,211 | .6671–.7482 | .7482 / .4501 / .9536 / .5423 / .1778 | .6733 / .4596 / .9557 / .5218 / .1765 |

Nearest qualifying sets to the prototypes' coverage:
* standalone: .7482 (risk .1778) for B0 and .6671 (risk .1768) for A0;
* margin: .4468 (risk .2270) for both.

**The three metric floors are not every registered requirement.** The registered requirements also include:
* coverage ≥ .50 (the contract treats lower coverage as diagnostic, never an operating point);
* the support flag, pooled and in every fold: coverage ≥ .50, each class retained ≥ .50, at least 20 retained rows of each class;
* fold coverage SD ≤ .05;
* a fitting-local lock.

Against those:
* **Margin.** All 268 qualifying sets have coverage of at most .4468, so none meets the coverage requirement. The reported sets also keep only .42 of non-subscribers. On this curve the three metric floors are met only below the eligible coverage range.
* **Standalone.** The 2,211 qualifying sets lie at coverage .6671–.7482, above .50. The three reported sets keep .73–.79 of subscribers and .66–.74 of non-subscribers. The diagnostic did not compute per-fold support or fold stability, and none of these sets was locked on fitting rows. Whether any of them satisfies every registered requirement is therefore not established.
* **Reliability.** No set meets the three metric floors.

**What these observations are not.**
* **Not universal limits.** They are observed properties of three single-ordering curves on these rows. Each curve admits only sets {c ≥ cut} on one confidence, with whole ties, so they are not feasibility limits for other policies.
* **Not evidence against class-specific policies.** They do not show that independently selected, class-specific policies cannot satisfy the constraints. The PR 47 selective reference, a two-cut policy, meets all three floors at .7335 coverage on the same calls. Both prototypes come within the tolerances at .5921 and .8191.
* **Not comparable with locked policies.** A set chosen on the evaluation rows is flattered relative to one locked on fitting rows.

**Observed points of note (descriptive).**
* The margin curve's highest-coverage qualifying set issues the same 4,436 positive calls (1,999 TP) as the PR 47 re-cut at precision .4506.
* The standalone's highest-coverage qualifying set issues 4,455 positive calls with 2,005 TP, close to both prototypes' positive issuance (B0 4,457 / 2,003; A0 4,503 / 2,005).

### Failure types (kept distinct)

| Type | OPAQUE-B0 | OPAQUE-A0 |
|---|---|---|
| Fitting feasibility | Locked in every fold | Locked in every fold |
| Predictive floor (pooled outer) | **Not a failure:** near-feasible (precision −0.06, NPV −0.09 points, inside the registered tolerances; recall met) | **Not a failure:** near-feasible (precision −0.47 points, inside tolerance; NPV and recall met) |
| Minimum practical improvement | R2: 2.45% against the 10% margin; the interval excludes 10% | R2: no improvement at all |
| Statistical improvement | R2: **established** (Bonferroni and selection-adjusted lower bounds > 0; 4 of 5 folds) | R2: not established |
| Statistically supported deterioration | R1, against a comparator that issues no positive call, recovers no subscriber and meets none of the three floors | R1 (comparator issues no positive call and meets the NPV floor only) and **R2 against the standalone** (−.0190, interval below 0, 1 of 5 folds positive) |
| Error enrichment (architecture-retention criterion) | 1.470 < 2.0 | .751 < 2.0, and below 1 pooled despite > 1 within each class |
| Unmatched or inconclusive | A0 vs B0 unmatched; constraints inconclusive; A_model pending (ablations are required only once every other criterion is met) | Same |
| Architectural limitations (diagnostic) | Heads nearly mirror one ranking; the conflict state never occurs; locks carry no fitting slack | The inherited leakage cap binds Pass 1; deferral is concentrated in low-error negative calls; selective risk above native and random deferral |
| Potentially valuable trade-offs (descriptive) | Against the standalone at equal coverage: 159 fewer false positives for 72 fewer recovered subscribers. Against the PR 47 selective reference (unmatched): more coverage, slightly more recall, lower risk, slightly lower precision and NPV | Against the standalone at equal coverage: 184 more recovered subscribers (+4.98 points) for 481 more false positives. Highest NPV of the executed policies; about half as many subscribers issued as negatives as B0, deferred instead |

### OPAQUE-A0: strong NPV, low coverage and enrichment below 1

The A0 and B0 positive sides are nearly identical:
* A0 issues 4,503 positive calls (2,005 TP) against B0's 4,457 (2,003 TP).
* The PR 47 corrected OPAQUE score, re-cut at full coverage to precision .4506, issues 4,436 positive calls with 1,999 TP (Step 5B `matched_targets`).
* So, in these runs, both prototypes' positive issuance coincided with the corrected score's observed point at precision .45. This is an observation about this evidence, not a ceiling on either architecture.

In these runs the .2270 coverage gap lies on the negative side: A0 issues 7,318 fewer negatives and 46 more positives. A0's negatives are purer (NPV .9600 against .9511), and A0 issues 486 fewer subscribers as negatives. In exchange it defers 12,056 native negative calls (B0: 4,749), which hold 846 subscribers (B0: 363).

**Hypothesis (not a causal claim).** The fitting-side solves point to the inherited Pass 1 leakage cap, not the NPV floor, as what limits negative coverage. The cap binds in every fold, and an NPV-only band would have been about half again as large. The cap protects the remainder's subscribers that Pass 2 needs to meet the recall floor. So A0 appears to exchange negative coverage for fewer subscribers issued as negatives and for Pass 2 feasibility. The outer data are consistent with this: its leakage is .1566 and its NPV holds. Fitting rows alone cannot separate this from other explanations.

### OPAQUE-B0: head differentiation

On fitting rows:
* The heads' rankings are close to mirror images: Spearman .9600–.9929.
* Each head's eligible set overlaps the equal-size set of the other head's ranking with Jaccard .8935–.9870. For equal-size sets, Jaccard .8935 means about 5.6% of the rows differ.
* The `both` state is empty in every fold.

On outer rows the regions are positive 4,457, negative 21,782, both 0 and neither 5,794. The heads' ROC-AUCs for their own classes agree to .0002.

This shows a near-redundant pair that acts approximately as two cuts on one ranking (Step 3A limitation). It does not show equivalence:
* the Jaccard values are below 1;
* no single-score policy was fitted or compared;
* differentiation was measured only on fitting rows.

B0's within-class enrichment (1.35 and 1.56) and its small R2 benefit fit this picture, but do not establish its cause.

### Descriptive comparative context (not matched comparisons)

| System | Coverage | Precision | NPV | Effective recall | Selective risk | Exact floors met |
|---|---:|---:|---:|---:|---:|---|
| OPAQUE-B0 | .8191 | .4494 | .9511 | .5418 | .1747 | recall (near-feasible) |
| OPAQUE-A0 | .5921 | .4453 | .9600 | .5423 | .1928 | NPV, recall (near-feasible) |
| PR 47 selective reference `F.grid.margin@0.80x0.70` | .7335 | .4517 | .9531 | .5375 | .1789 | all three |
| Corrected native OPAQUE, full coverage | 1 | .4124 | .9462 | .6137 | .1901 | recall only |
| `xgb_engineered` standalone, full coverage | 1 | .4082 | .9464 | .6164 | .1917 | recall only |
| Standalone at B0's / A0's coverage (R2 comparators) | .8191 / .5921 | .4426 / .4745 | .9516 / .9578 | .5613 / .4926 | .1791 / .1737 | recall only / precision and NPV |
| Corrected reliability curve at B0's / A0's coverage (R1 comparators) | .8192 / .5921 | undefined (no positive call) | .9467 / .9528 | 0 / 0 | .1066 / .0945 | none / NPV only |
| Margin curve, highest-coverage floor-meeting set (chosen on outer rows) | .4468 | .4506 | .9589 | .5407 | .2270 | three metric floors; coverage below .50 |
| Standalone curve, highest-coverage floor-meeting set (chosen on outer rows) | .7482 | .4501 | .9536 | .5423 | .1778 | three metric floors |
| Random deferral at B0's / A0's coverage | .8191 / .5920 | .4123 | .9462 | .5026 / .3633 | .1900 | — |
| D5 oracle at B0's / A0's coverage (risk only) | .8191 / .5921 | — | — | — | 0 | — |

**Trade-offs.**
* **B0 against the PR 47 reference.** Coverage .0856 higher (2,742 more automated decisions); 16 more subscribers found; risk .0042 lower. Against that: 42 more false positives and 169 more subscribers issued as negatives, giving precision .0023 lower and NPV .0020 lower. B0 misses the precision and NPV floors narrowly, where the reference meets them.
* **B0 against the native calls.** Precision .0370 higher, NPV .0049 higher and risk .0154 lower, at 18.1% of rows deferred and 266 fewer subscribers found.
* **A0 against the native calls.** It improves precision (+.0329) and NPV (+.0138) but raises selective risk (+.0027), with 40.8% of rows deferred.

Whether more coverage or effective recall justifies lower precision, or whether fewer subscribers issued as negatives justify more deferral, is a question for the Phase 3 economic evaluation. These records support no monetary assumption or economic rule.

**Whole-system loss under the registered reviewer scenarios** (review cost c, reviewer sensitivity/specificity; FP 1, FN 2; per row). These are kept apart from the autonomous results. A full-coverage system has no review, so its loss equals its risk.

| Policy | c .10, perfect | c .10, 90/90 | c .10, 80/95 | c .25, perfect | c .25, 90/90 | c .25, 80/95 | c .50, perfect | c .50, 90/90 | c .50, 80/95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OPAQUE-B0 | .1612 | .1812 | .1771 | .1883 | .2084 | .2042 | .2335 | .2536 | .2495 |
| OPAQUE-A0 | .1549 | .1992 | .1875 | .2161 | .2604 | .2487 | .3181 | .3623 | .3506 |
| PR 47 selective reference | .1579 | .1871 | .1801 | .1979 | .2270 | .2201 | .2645 | .2937 | .2867 |
| Standalone at B0's coverage (R2 comparator) | .1648 | .1847 | .1802 | .1919 | .2118 | .2073 | .2371 | .2570 | .2525 |
| Standalone at A0's coverage (R2 comparator) | .1437 | .1883 | .1776 | .2048 | .2495 | .2387 | .3068 | .3515 | .3407 |
| B0's R1 comparator (no positive call) | .1054 | .1307 | .1396 | .1325 | .1578 | .1667 | .1777 | .2030 | .2119 |
| A0's R1 comparator (no positive call) | .0967 | .1463 | .1477 | .1579 | .2074 | .2089 | .2599 | .3094 | .3109 |
| Corrected native, full coverage | .1901 | .1901 | .1901 | .1901 | .1901 | .1901 | .1901 | .1901 | .1901 |
| Standalone, full coverage | .1917 | .1917 | .1917 | .1917 | .1917 | .1917 | .1917 | .1917 | .1917 |

* **Source of the values.** The B0 and A0 rows are the evaluation's. The others apply the same registered formula (`contract.scenarios`) to exact counts from authenticated records and the comparator diagnostic.
* **B0.** Below the PR 47 reference in 8 of 9 scenarios, but not at c .10 with a perfect reviewer. Below the native calls at c .10 and at c .25 with a perfect reviewer.
* **A0.** Below the reference only at c .10 with a perfect reviewer.
* **Against the standalone at equal coverage.** B0 is below its R2 comparator in all nine scenarios, and A0 is above its R2 comparator in all nine.
* **R1 comparators.** They look favourable whenever review is cheap, because they send every positive call to review. None of these scenarios values recovered subscribers beyond the registered FN weight.

### Computational consumption

| | OPAQUE-B0 | OPAQUE-A0 |
|---|---:|---:|
| Fits / estimators (ceiling) | 5 / 40 boosters (60) | 5 / 185 forests (200) |
| Fit seconds (per fold) | 31.4 (1.0, 6.9, 7.3, 7.2, 8.9) | 1,089.9 (221.3, 219.8, 218.1, 215.0, 215.7) |
| Outer total, all folds | 0.558 s | 29.209 s |
| Serving (features + prediction + decisions) | 0.283 s, 8.8 µs per row | 5.548 s, 173.2 µs per row |
| of which features / prediction / decisions | .004 / .276 / .003 s | 4.120 / 1.425 / .003 s |
| Model loading | 0.210 s | 1.090 s |
| Replay (preparation + reconstruction check; research overhead) | 0.060 s | 22.566 s |

* **Shared ledger.** 1,121.3 s charged: B0 31.4 s and A0 1,089.9 s. Shared-time admission used the largest ended fits: B0 8.9 s and A0 221.3 s.
* **Comparison.** A0 cost about 35 times B0's fit time and 20 times its serving time per row.
* **Measurement caveat.** Timings are single wall-clock measurements on one thread, recorded once and never reproduced by `--verify`. No monetary cost is computed.

### Commit 4 hypotheses (recorded only)

These hypotheses are recorded only. None is implemented, registered or evaluated, and none changes Commit 3. Each was prompted by these outer results, so under Step 4A any test would be a development refinement. Before any iteration it must:
* name the failed criterion, the change and the expected effect;
* be charged to the single correction cycle (at most two written-hypothesis iterations per arm across Commits 4–5) and to the existing ceilings.

The three GLASS-A0 hypotheses of Step 2B stand unchanged. The planning investigation below comes before any of these iterations.

1. **B0 head differentiation.** The heads read the same two probabilities and differ only in target and class weight. They behave almost as two cuts on one ranking, so B0 may not use one-sided eligibility as intended.
   * A zero-fit first step: measure outer-row differentiation from the local outer traces.
   * Then test whether eligible evidence that separates positive-eligibility errors from negative-eligibility errors creates a real conflict region and raises enrichment.
   * If it does not, test whether B0 matches a simpler single-score two-cut band, as a parsimony check.
2. **B0 cut transfer.** The locks sit exactly at the floors on inner out-of-fold scores, and they are applied to deployment heads refitted on all fitting rows. Outer coverage rose in every fold while precision and NPV fell just below the floors.
   * A zero-fit comparison of inner out-of-fold and deployment-head score distributions at the locked cuts, from the local nodes, would show whether a score-scale shift explains the near-feasibility.
3. **A0 integrated negative-side allocation.** The inherited .15 leakage cap, not the NPV floor, appears to limit Pass 1 coverage.
   * Allocating Pass 1 leakage jointly with Pass 2's recall obligation might raise negative coverage while keeping both feasible.
   * Expected costs: more subscribers issued as negatives, lower NPV and a harder Pass 2.
   * This parallels GLASS hypothesis 3.
4. **Deferral composition.** Both prototypes keep about 81% of native positive calls, with the precision and recall floors binding at fitting. In these runs their differences from each other were mainly on the negative side. The pooled enrichment and pooled risk respond to which class's calls are deferred, as much as to within-class reliability (A0).
   * Any refinement aimed at enrichment should report within-class and pooled enrichment together.
   * This is a reporting observation, not a criterion change.

### Commit 4 planning consideration (recorded only; no new thresholds)

**Start with investigation.** Before any optimization, and before deciding whether the existing performance requirements suit continued development, Commit 4 should investigate four things.
* **Empirical feasibility.** Which registered requirements the available evidence can meet jointly, and at what coverage. The floor-meeting sets above are a descriptive starting point, not an answer, because they come from single-ordering curves chosen on outer rows.
* **Attainable operating ranges.**
  * On these upstream streams, precision near .45 has gone with effective recall near .54 in every observed setting:
    * the PR 47 re-cut (.4506 / .5407);
    * the margin and standalone floor-meeting sets (.4506 / .5407 and .4501 / .5423);
    * both prototypes (.4494 / .5418 and .4453 / .5423).
  * These are observed operating points, not ceilings. Other evidence, policy forms or architectures could move them, on the positive side or the negative side.
* **Comparator suitability.**
  * R1's lowest-risk comparator issued no positive call at both prototypes' coverages.
  * Under FP 1 / FN 2 selective risk, a policy operating near precision .45 while holding effective recall ≥ .52 carries roughly 1.22 false positives per true positive: about 2,350 at the recall floor's 1,923 true positives. At 82% coverage that alone would add about .09 to selective risk, close to the whole .1066 of B0's R1 comparator.
  * That figure holds only for a policy operating near precision .45. The precision floor bounds false positives from above, not below, and a more precise policy carries fewer.
  * Two questions should be settled before optimization effort is spent: whether a recovery-conditioned or constraint-aware comparison should accompany R1, and whether R1's practical margin is attainable against a comparator that need not recover subscribers.
* **Predictive trade-offs.**
  * The matched trade-offs against the standalone. B0 has fewer false positives and fewer recovered subscribers; A0 has more recovered subscribers and more false positives.
  * Coverage against NPV, and against subscribers issued as negatives or deferred (A0 against B0).
  * The reviewer scenarios.

**Requirement categories.** The registered requirements should be kept in distinct categories, so that a failure in one is not read as a failure in another.

| Category | What belongs there now |
|---|---|
| Research integrity and leakage safeguards | Fitting-local locks before outer scoring; honest inner out-of-fold and nested streams; fixed partitions and matched rows; authenticated inputs and seal; the as-of contract; outer labels released only against sealed records |
| Computational and reproducibility safeguards | Reservations, ledgers, and estimator and time ceilings; single registered configurations; write-once records with digests; zero-fit `--verify` reproduction; environment identity |
| Policy-fitting constraints | The floors applied at the fitting lock (precision .45, NPV .952, effective recall .52), class support, coverage ≥ .50 and the procedure constraints (B0 head levels; A0 leakage, support, precision and remainder size). Also the pooled outer floors, tolerances and fold stability that check them on outer rows |
| Statistical superiority requirements | R1/R2: Bonferroni lower bound above 0 and at least 4 of 5 folds positive; the same structure for A_model |
| Practical improvement requirements | R1/R2: relative risk reduction ≥ .10; A_model: coverage loss ≥ .01 |
| Architectural retention and future economic evaluation | Error enrichment ≥ 2.0, model complementarity, and parsimony among qualifying policies. The economic value of predictive trade-offs is Phase 3 work |

**Continued investigation.** An architecture that fails its original promotion criteria may still warrant continued investigation because of useful predictive trade-offs. Two examples:
* B0's statistically supported, if small, risk reduction against the standalone at equal coverage;
* A0's higher subscriber recovery against the standalone at equal coverage.

Any such continuation goes through the registered correction cycle. It does not change these dispositions.

**No change here.** This step proposes no new threshold, margin or criterion, and modifies no registered outcome. A change to any registered requirement would need a registered amendment before evaluation, and would not apply to Commit 3.

### Outstanding reporting requirements

* **Matched-point metrics.** The contract's reporting list includes precision at matched effective recall, effective recall at matched precision, and the complete feasible frontier on 0.50–1.00. The registered Step 3B evaluation does not compute them, and neither does the Step 3A plan above. They remain due for the Commit 6 per-arm table. They need zero-fit reads of the local outer traces and sealed curves, and a registered matching rule for recall and precision targets.
* **Ablations.** A_model is pending. Commit 4B ablations are required only once every other criterion is met. They have since moved to [Phase 3](#scope-decision-ablations-move-to-phase-3-2026-12-22-before-registration) and gate nothing in PR 48.
* **Unopened branches.** None in Commit 3: both authorized prototypes ran. OPAQUE-C and feature-conditioned abstention belong to Commit 4.

### Limitations

* **Development evidence only.** All outer values are development evidence on exposed training-side rows. The bootstrap is conditional on the locks, the upstream producers and the fixed splits. No result here is evidence of independent generalization.
* **In-sample cuts.** Both prototypes chose cuts with every fitting label and locked with no fitting slack (B0 exactly at the floors, A0's Pass 2 at the precision floor). The outer shortfalls are within tolerance, but no slack protected them.
* **Comparator compositions.** They come from the read-only diagnostic, which is external evidence reconciled above, not from a tracked record. The diagnostic computed no per-fold support or fold stability for the floor-meeting curve sets.
* **Fitting-only diagnostics.** B0's differentiation was measured on fitting rows only, and A0's band analysis comes from fitting-side solves. The mechanisms named above are hypotheses.
* **Observed, not limiting.** Operating points observed here, including where precision .45 met effective recall near .54, describe this evidence. They are not architectural ceilings.
* **Derived enrichment split.** The within-class enrichment split is derived from recorded counts and is not a registered criterion.
* **Timings.** They are single measurements.
* **Carried forward.** Every PR 47, Commit 1, Commit 2 and Step 3A limitation still applies, including A0's PR 37 forest profile having seen outer labels when it was tuned, and its label-dependent pool features.

### Commit 3 completion

Step 3B is complete. Commit 3 consists of:
* the Step 3A implementation and registration 1.2.0, with the Windows lock-test correction to `selective_cascade/test_opaque.py`;
* the run `c3_20261220_132028` (32 files);
* `opaque_reservation.json` and `opaque_publication.json`;
* this research log.

The run's `nodes/`, `.opaque_session.lock` and `.opaque_staging/` stay ignored. The comparator diagnostic script and its output stay with the external evidence.

Commit 4 may open its correction cycle for the OPAQUE arm with the named failed criteria (R1, R2 and enrichment) and written hypotheses from those above, after the planning investigation.

## Commit 4, Step 4A — planning investigation

**Status.** [pr48-decision-contract 1.1.0](#amendment-pr48-decision-contract-110) governs Commits 4–6 from the methodology record (registry record 1, Run A; see [Step 4A implementation](#commit-4-step-4a--implementation-registration-comparators-screens-and-workflow)). The original contract and dispositions for Commits 1–3 remain unchanged. Development decisions reflect outer results already exposed in Steps 2B and 3B. This section records the planning investigation; the iterations, their outcomes and the correction cycle are in [Run A](#commit-4-step-4a--run-a-results-and-the-g-1-and-a0-l-corrections) and [Run B](#commit-4-step-4a--run-b-results-opaque-closure-and-glass-g-2).

**Research direction.** The central question and the Phase 2 / Phase 3 roles are stated in the [root README](../../../../README.md#research-question-application-context-and-phase-roles). For PR 48 this means two things:
* the floors, safeguards and registered dispositions stay as they are;
* the proposed amendment aims to keep credible predictive trade-offs available for Phase 3 without treating them as demonstrated improvements and without introducing economic assumptions.

### Evidence and provenance

| Item | Identity | Role |
|---|---|---|
| Preliminary planning report | `pr48_step4a_planning_report.md` (external) | Records-only analysis of the Commit 1–3 evidence and PR 47 locked policies |
| Methodology supplement | `pr48_step4a_methodology_supplement_r6a.md` (external, revision 6a) | Proposed amendment, ranked first-iteration plans, diagnostic interpretation, disposition taxonomy, economic scope and Phase 2 exit criteria |
| Literature benchmark | [`step4a/literature_benchmark.md`](step4a/literature_benchmark.md) (tracked); fuller report `pr48_step4a_literature_benchmark.md` (external) | Published Bank Marketing results, comparability and the external basis of the numerical requirements |
| Read-only diagnostic | `pr48_step4a_feasibility_diagnostic.py`, SHA-256 `df3252d94e0e4d622a6fd589ebae1bf2f220fd9825d7b24bab71b0cc36c1dbe2` | Zero fits; writes nothing; reads the Commit 3 node stores, the Commit 2 GLASS tables and the seal's row array |
| Diagnostic output | `pr48_step4a_feasibility_diagnostic.json`, SHA-256 `fc49f31ce101de57e8dceff3243c5f299fae993c164555f1ad3d8e35c7905ca2` (UTF-8 with BOM, CRLF) | External evidence; not tracked |
| EBM-reference band diagnostic | `pr48_ebm_reference_band_diagnostic.py` 1.1.0, SHA-256 `627fdb0eb7f2b9a9fa27294fb2ea00ae8663c7ed62404a77e4e0c7fb4775cfa2` (external; supersedes 1.0.0, `e439b265…4d75`, never run) | Run once on Windows at `bd11513`; self-test passed (8 cases); stderr empty. Zero fits; the screen uses fitting tables and fitting labels only |
| Band diagnostic output | `pr48_ebm_reference_band_diagnostic.json`, SHA-256 `deeda2953b0304c08855b541b325a25b26db638d53ae3e9b25e98169e4ff73a5` (UTF-8, LF; equal to the digest the run printed) | External evidence; not tracked |
| Preservation audit, first run | `pr48_preservation_audit.py` 1.0.0, SHA-256 `2c93a8f56660cb41605fa43de6223810220710b51ae115999c01d055223c992d`; output `pr48_preservation_audit.json`, SHA-256 `b8af5c313da036c939a2e7dbccee071a89cca3180312f708e93826d0e8da652c` (external) | Run on Windows at `bd11513`; stderr empty. No digest mismatch; the reported "missing" items and the CSV mismatch were audit-script limitations, reconciled below |
| Preservation audit, revision 2 | `pr48_preservation_audit.py` 1.1.0, SHA-256 `e9f2ca3b12d1aa67c6e9e808598bc1badd2d78ae03c2c7f1b1396937c4dd1be3`; output `pr48_preservation_audit_r2.json`, SHA-256 `8b0a776a6cbe5d5efd8a1379cb7f11a7e5132aaf68968b7f01bf9fc536e3ab94` (external) | Run on Windows at `bd11513`; stderr empty; Git status identical before and after. **Clean**: every binding and array authenticated |
| Stage 2 configuration inventory | [`step4a/stage2_configuration_inventory.md`](step4a/stage2_configuration_inventory.md) (tracked) | Explored, fixed and inert router parameters, with the evidence against each unexplored opportunity |
| Preservation plan | [`step4a/preservation_audit.md`](step4a/preservation_audit.md) (tracked) | What Phase 3 needs, where it lives, what binds it, and what no store holds |

* **Run.** On Windows at `bd11513` (recorded `head.txt`), Parts B, C and D. Part A (outer-selected envelopes) was deliberately not requested. `diagnostic_stderr.txt` is empty.
* **Authentication block.** It names evaluation contents `fcf320a6…` (OPAQUE) and `fe6dad40…` (GLASS), lock contents `d037ab55…`, `2b720dec…` and `3d1d1349…`, and the seal `c2_20261220_004101` with content `f53555d9…` and contract `236c5a9d…`. All equal the tracked records.
* **Not returned.** The `git status` captures were not part of the returned archive; the repository was reported clean.

### Part B — OPAQUE-B0 score transfer and head differentiation (label-free on outer rows)

| Fold | Negative eligibility share: inner-OOF heads on fitting rows | Deployment heads on the same fitting rows | Deployment heads on outer rows | Outer Spearman (positive vs negated negative head) | Outer Jaccard (negative set / positive set vs other head's ranking) |
|---|---:|---:|---:|---:|---|
| 0 | .6353 | .6275 | .6513 | .965 | .924 / .923 |
| 1 | .6602 | .6523 | .6789 | .979 | .979 / .951 |
| 2 | .6661 | .6861 | .6970 | .993 | .997 / .994 |
| 3 | .6162 | .6124 | .6546 | .992 | .990 / .996 |
| 4 | .6162 | .6318 | .7182 | .925 | .875 / .936 |
| Mean | .6388 | .6420 | .6800 | | |

* **Refit shift is small and mixed.** Evaluating the deployment heads on the fitting rows moves the negative share by −.008 to +.020 (mean +.003). The fitting-to-outer change is +.011 to +.086 for the same deployment heads, positive in every fold.
* **The deployment-on-fitting comparison is in-sample.** Those heads were trained on those rows, which is why their fitting points are better (precision .449–.461, NPV .953–.962). It cannot by itself separate refit scale from population or stream differences.
* **A similar drift appears without any B0 refit.** PR 47 Step 5B locked single-score OPAQUE policies on the same Stage 4 fitting rows. Among those with fitting coverage .50–.95, their outer coverage exceeds their fitting coverage on average in every OPAQUE family: by +.008 to +.021 per family, in 71–100% of policies. At a fitting coverage of .80 the excess is about +.037 to +.039 (`F.shared.margin@0.80`, `J.native_recall@0.80`). GLASS families show no consistent drift. This is evidence against B0's deployment refit as the main source of its outer over-issuance, and it is consistent with a difference between the OPAQUE fitting-side and outer streams. It does not show that the refit contributes nothing, and it does not identify the source of the shift.
* **Differentiation.** On outer rows the heads stay close to one ranking. High correlation is not equivalence. Whether the heads add anything over a single-score two-cut policy is a parsimony question for a constraint-aware comparator, not for another B0 configuration.

### Part C — OPAQUE-A0 leakage cap (fitting rows, in-sample, no refit)

| Fold | Registered: coverage / NPV / FN | Largest NPV-feasible Pass 1 band with the locked Pass 2: coverage / NPV / FN | Pass 2 positives displaced | All three floors (in-sample) |
|---|---|---|---:|---|
| 0 | .5794 / .9600 / 443 | .8044 / .9520 / 804 | 0 | met |
| 1 | .5806 / .9611 / 441 | .8164 / .9520 / 832 | 0 | met |
| 2 | .5686 / .9596 / 442 | .7927 / .9520 / 799 | 0 | met |
| 3 | .5820 / .9607 / 441 | .7916 / .9520 / 795 | 0 | met |
| 4 | .5785 / .9598 / 442 | .7847 / .9520 / 777 | 0 | met |

* **The cap binds, the NPV floor does not.** Precision and effective recall are unchanged in every fold, because no Pass 2 positive call lies inside the enlarged band. Mean fitting coverage rises from .5778 to .7980. Mean NPV falls from .9603 to the floor (.9520). The added negative calls include subscribers who were previously deferred: fitting FN rises from about 440 to 777–832 per fold.
* **These points are not a deployable policy.** Pass 2 was not refitted and `t2` was not re-solved. The router refuses a `t1` re-solve that moves rows across the Pass 2 remainder, and refuses any re-solve under `eligibility = "nested_t1"` (`blackbox_pipeline/models/rf_router/router/two_pass.py`, `resolve_at`): Pass 2's forest, out-of-fold scores and threshold belong to the remainder it was fitted on. A correction that removes the cap therefore needs the nested refit. The nested eligibility scores are not stored in the node, so the refit cannot be partial: all 37 forests per fold.

### Part D — GLASS-A0 positive filter (fitting rows, descriptive)

| Fold | Honest positive filter: issued / TP / recall-floor TP | Precision / effective recall | Adding every block's next calibrated plateau: precision / recall | Blocks at the floor level (330) |
|---|---|---|---|---:|
| 0 | 5,683 / 1,934 / 1,862 | .3403 / .6545 | .3143 / .6745 | 3 of 4 |
| 1 | 5,322 / 1,882 / 1,859 | .3536 / .6380 | .2604 / .7108 | 4 of 4 |
| 2 | 5,126 / 1,872 / 1,861 | .3652 / .6339 | .3278 / .6526 | 2 of 4 |
| 3 | 5,149 / 1,845 / 1,860 | .3583 / .6252 | .3052 / .6645 | 2 of 4 |
| 4 | 5,101 / 1,872 / 1,858 | .3670 / .6348 | .2661 / .7006 | 4 of 4 |

* **Honest precision is unused.** In every fold the honest filter precision exceeds .33 while recall slack is small (+11 to +72 subscribers) or negative (fold 3: −15). The nested level grid starts at the floor (`glass_a0.select_level`), and 15 of the 20 nested block levels sit at that lower bound.
* **Whole plateaus are too coarse.** Adding a full next plateau in every block breaks the precision floor in every fold.
* **Each fitting block has its own calibration.** The calibrated score is monotone in the raw EBM score within every fitting block (0 decreasing steps in all 20 blocks), but not pooled (8,050–8,218 decreasing steps per fold). Each block's Stage 3 stream comes from a different excluded-block producer (PR 47 `step3a_execution_v1` populations). None of the 20 transferred block cuts equals a calibrated value present in its own block.
* **Consequence.** The raw-to-calibrated maps differ across blocks, so a raw-score boundary chosen on other blocks would not carry the same calibrated meaning in the application block, and the existing evidence gives no basis for transferring one. The Step 2B raw-score tie-breaking idea is therefore withdrawn. Feasible subsets identified with a block's own labels exist in fold 3, but they are not a deployable selection procedure and are not used.

### Implications for the recorded hypotheses

| Hypothesis | Recorded at | Status after the diagnostic |
|---|---|---|
| A0 integrated negative-side allocation | Step 3B, 3 | **Supported** as the leading OPAQUE correction, in its refit form (Part C) |
| B0 cut transfer | Step 3B, 2 | **Not supported**: a similar drift appears without a B0 refit, and a fitting-row quantile transfer would correct only the small inner-to-deployment change measured on those rows |
| B0 head differentiation | Step 3B, 1 | **No correction justified**; the parsimony question goes to a constraint-aware comparator |
| Deferral composition | Step 3B, 4 | Adopted as a reporting proposal (within-class and stratified enrichment) |
| Less aggressive EBM filtering | Step 2B, 1 | Weakened: the binding constraint is recall, and stricter levels shrink the filter's honest positive set |
| Remainder-calibrated Pass 2 gates | Step 2B, 2 | Unchanged; per-gate rejection counts are still needed and should be recorded by the next GLASS fit |
| Integrated constraint allocation (GLASS) | Step 2B, 3 | Unchanged; ranked behind an honest extension of the filter's level grid below the floor |

### Comparator streams for proposed constraint-aware comparators (records and code only)

* **Corrected native calls.** PR 47 Step 4A's fitting-side archive (`step4a_inner.npz`, per-array digests in `pr47/c4_20261213_152316/step4a_locks.json`) holds `R.inner.score`, `R.inner.u` and `R.inner.decision` for both arms and every fold. Their lengths equal the PR 48 Stage 4 fitting rows, which are built by the same `corrected_stage4.step4a.assemble`. PR 47 Step 5B already locked policies on them with zero fits.
* **Designated standalones.** Their Step 5A inner archives hold inner out-of-fold raw scores for the outer pools' fitting rows (25,627 rows in fold 0), and the lock records hold the frozen isotonic map and cut. The PR 48 Stage 4 fitting rows (25,219) should be a subset, because eligibility is a contact-day prefix and no pair pool starts before its outer pool (day 3), but that subset is not verified here.
* **Differences.** The standalone used its own inner plan and its isotonic map was fitted on its own out-of-fold scores. Both are fitting-opportunity differences to be reported, not leakage.

### Literature benchmarking (planning evidence)

Details, the study table and references are in [`step4a/literature_benchmark.md`](step4a/literature_benchmark.md). Cross-study figures are descriptive context, not paired tests or independent validation.

* **Dataset identity.** The project uses `bank-additional-full.csv`: 41,188 contacts, 4,640 subscribers (11.27%), 20 inputs. It does not use the older 45,211-row `bank-full.csv`. The PR 48 population is 32,033 development rows with 3,697 subscribers (11.54%).
* **No closely comparable study was found** among the 14 dataset-specific sources reviewed (a targeted, not a systematic, review). Reviewed studies that exclude `duration` and keep or do not state prior-campaign variables, on random or unstated splits, report ROC-AUC of about .79–.81. The best are XGBoost .8025 and LightGBM .805 on this file, and stacking .8102 on the older `bank-full.csv`.
* **Ranking.** The corrected cascades' pooled ROC-AUC (.7857 GLASS, .7848 OPAQUE) and the Stage 3 scores (.7910 EBM, .7915 XGBoost) are .011–.020 below the two same-file results (.8025, .805), and .011–.025 below once the older-file stacking result (.8102) is included, under a stricter feature contract and past-only encodings. A complete-case study (.7931) is .002–.008 above. The gap is modest and cannot be attributed reliably. *(Corrected in revision 5: the earlier ".011–.020" was stated against .798–.8102, which gives up to .0254.)*
* **Chronological evaluation.** Published chronological results are lower: .742–.757 on the 2010 tail of the same file (an unreviewed thesis) and .715–.794 on Moro et al.'s 2012–2013 data. So are PR 42's: for LR on its five chronological windows, pooled ROC-AUC fell .056–.089.
* **Interpretable against black-box.** Published gaps without `duration` are about .01 (LR .794 against LightGBM .805 in one study). Internally, GLASS and OPAQUE rank almost identically.
* **Selective trade-offs.** None of the reviewed studies evaluates selective decisions under subscriber-recall and class-retention constraints, so the project's selective trade-offs have no external benchmark in this review.
* **Expectations.** The floors keep their internal derivation; the reviewed literature neither supports nor contradicts their values. The statistical methodology is established practice. The .01, .005 and .02 values are project-specific practical margins or safeguards. Fold SD ≤ .05 and four of five folds are engineering safeguards. The 10% relative-risk and 2.0 enrichment gates have no external or internal basis. No source supplies practical margins for precision, NPV or effective recall.

* **Correction (revision 4).** The designated standalones (`ebm_engineered`, `xgb_engineered`) are the corrected Stage 3 producers: their fold-0 score digests equal PR 47 Step 4B's `B.score` arrays, and their pooled counts are identical. Their ranking metrics are therefore recorded (Step 5B `stage3_raw`), and PR 47's P3/P4 already compare each cascade with its own best component.

### Research framing and economic scope (planning)

* **H1 and H2.** The central question is unchanged. Reported separately: H1, whether carefully engineered interpretable models are competitive; H2, whether cascade construction and complementary components add value beyond the strongest component under equivalent selection opportunities.
* **H1 so far.** EBM and XGBoost differ by .0005 ROC-AUC and .011 AP. The parity predates engineering: in Step 5A, EBM against XGBoost was .2102 / .2091 in loss with original features and .1959 / .1917 with engineered features. No baseline gap was ever established with an interval, so "closing" it cannot yet be shown; the gap is measured and characterized instead.
* **H2 so far (corrected producers).** Each cascade is worse than or comparable to its own Stage 3 (P3/P4); static averaging lowers AP; PR 47 Step 4A's anchored fusion records no complementary voter value in either arm; router-state regions add no reliability value; A0's Pass 2, whose predicates include the LR vote and LR/EBM disagreement, found no candidate in any fold. At the native cuts, the extra subscribers LR, the router and Stage 4 add over EBM arrive at 7–8% precision, the rate EBM reaches by lowering its own cut. The band screen with EBM (and, for OPAQUE, XGBoost) as the screened model, the one combination not tested before Step 4A, was negative in both arms (below).
* **Economic scope.** Every PR 48 verdict holds under the registered statistical loss (FP 1, FN 2), floors and reviewer scenarios, and, for GLASS, under the inherited PR 38 primary router configuration. None is an economic finding, and failing a criterion does not remove an architecture from preservation. Phase 3 sources are listed in the [benchmark](step4a/literature_benchmark.md#sources-preserved-for-phase-3-economic-evaluation).

### Read-only tools

**EBM-reference band diagnostic (run; negative in both arms).** It tests the necessary condition for any correction of the Stage 3 model to beat a threshold policy on its own score: whether LR/MLP and router evidence change the Stage 3 model's error rate within its score band and issued class.
* **Inputs and data access.** The accepted PR 47 stream seal (`c3_20261211_013655`; record and archive digests authenticated) through PR 47's own loaders; the tracked GLASS-A0 locks (evaluation `fe6dad40…`) for the filter cuts; `stage_value.band_screen` unchanged; the eight pinned module digests equal to the repository's. PR 47's `assemble()` loaded every site's fitting and outer tables (label-free score streams) for its structural checks, all 73 of which passed, and fitting labels through the seal's authenticated accessor. The screen used fitting tables and fitting labels only. Outer labels read: 0; the guard was never released.
* **Computation.** d = the Stage 3 native call; s = its calibrated probability; ten equal-count tie-preserving bands per fold; folds = the four upstream blocks; items E1–E4 decide, E5 is reported only. A descriptive profile adds subscriber rates by band, class, upstream call and route.
* **Decision rule, fixed in the script before the run.** An item is positive in an outer fold with ≥ 3 strong cells and the same sign in all four blocks, and positive for an arm in ≥ 4 of 5 folds.
* **Result.** Every item, E1–E5, was negative in every one of the five outer folds for both arms, and every decision item was determinate. No item reached the three strong cells a positive fold needs: the most in any fold was two. So both arm outcomes are negative.
* **GLASS disposition (E, under the rule fixed before the run).** No localized conditional competence was detected under the evaluated procedure, so the residual-correction and conditional-competence direction **closes for PR 48**: no residual-correction amendment is proposed in PR 48. G-1 and A0-L proceed unchanged, and the registered conditional gates (the E3 gate for GLASS-B and OPAQUE-C) stay exactly as registered.
* **OPAQUE.** Negative; informational only. No PR 48 action follows from it.
* **What the negative does not establish.** It is insufficient evidence for H2's localized form under this procedure (these strata, ten bands, these producers, fitting pools of about 25,000 rows), not a universal absence of complementarity. Its power is limited: of the 20 band × issued-class cells, only 11–12 hold rows, because the issued class nearly follows the band, and 7–11 met the support rule for E1–E4 (2–3 for E5). One cell recurred: for GLASS, the same cell was strong in four of five folds (0, 1, 3 and 4) for E1 (disagreement) and E2 (opposition). Band 0 contains the highest EBM scores. All calls in that band were positive under both EBM and the A0 filter. In the four folds with strong cells, EBM error rates were .644–.740 where LR disagreed (E1) and .619–.724 where LR or the router opposed EBM (E2), versus about .51 in each comparison group. It falls short of the fixed rule, the fitting pools overlap across folds, and it was noticed after the run, so it opens nothing in PR 48. It is recorded for Phase 3 hypothesis generation only.
* **Role.** Diagnostic only, separate from the registered E3 gate. Fitting pools overlap across outer folds, so fold agreement is not independent replication.

**Preservation audit (complete; clean).** It hashes every local file and archive array that tracked PR 43–48 records bind and reports present, missing or altered items; see the [preservation plan and findings](step4a/preservation_audit.md#6-findings-of-the-first-run).
* **First run (1.0.0).** All 291 file bindings present and intact; no array digest mismatch; no unreadable record. All 1,038 Step 3B stream arrays authenticated.
* **Reconciled false reports.** The CSV "mismatch" is a CRLF checkout: converting the LF file to CRLF gives exactly the Windows digest. The 445 "missing" PR 46 arrays are cross-run references whose PR 45 source records and archives authenticate, aliases included. The 536 "missing" PR 47 arrays are in the nested `step4b_local` and `step4br_local` archives, whose whole-file digests match.
* **Revision 2 (1.1.0)** reports raw and LF-normalised CSV digests, resolves cross-run references through their source records and source array names, finds nested archives and verifies each archive's arrays in its own file only, with strict digests.
* **Revision 2 run: clean.** 291 / 291 file bindings and 5,885 / 5,885 archive arrays authenticated, including the 981 the first run could not resolve; no mismatch, nothing missing, no unreadable record. The CSV authenticates through its LF-normalised digest (raw digest kept). The PR 46 references resolved through their PR 45 sources (21 aliases); the PR 47 Step 4B archives were verified in `step4b_local` and `step4br_local`.

### Registered requirements and proposals

| Item | Status |
|---|---|
| Floors, tolerances, fitting lock, support, coverage range, populations, budgets and ceilings, matching, bootstrap, integrity and reproducibility safeguards | In force, unchanged; carried into the registered 1.1.0 unchanged |
| R1/R2 at 10% and pooled enrichment ≥ 2.0 as continuation criteria | In force for Commits 1–3, whose dispositions stand. Descriptive for Commits 4–6; implemented in the registered 1.1.0 |
| Improved constrained coverage as the only formal primary claim (margin .01; exact candidate floors; at least one exact fitting-locked comparator; improved against every exact comparator; the .02 / .02 / .005 safeguards); C_ref, C_std and descriptive-only C_env; the status rule | **Approved**; implemented in the registered 1.1.0 (specifications only: comparator code is a later step) |
| Selective-call definitions for the E3 and feature-abstention screens; deterministic feature-construction accounting | **Approved**; implemented in the registered 1.1.0. Opening conditions unchanged |
| Permitted correction-mechanism families; G-1 (GLASS) and A0-L (OPAQUE) recommended first; no OPAQUE-B0 correction; per-candidate rejection reasons with aggregate gate counts; S0 no-op stop consuming its iteration | **Approved**; implemented in the registered 1.1.0. Neither iteration is authorized by it |
| Ablations only after every other qualification condition; reserve-first charging; degradation or proven infeasibility still required | **Approved**; implemented in the registered 1.1.0. Ceilings and outcome classes unchanged **Superseded on 2026-12-22**: ablations move to Phase 3 (Scope decision, below). |
| Five disposition levels; uncapped experimental preservation; Phase 3 designation capped at two non-reference policies per arm; full-training qualification unchanged; Phase 2 exit criteria; economic scope clauses; exposure ledger | **Approved**; implemented in the registered 1.1.0 |
| Economic evaluation and qualification, architectural retirement, the broad Stage 2 configuration study, the developer experimentation environment | Deferred (Phase 3; PR 49 for the environment); recorded in the registered 1.1.0 |
| EBM-reference band diagnostic | **Complete**: negative in both arms; the residual-correction direction closes for PR 48 under the rule fixed before the run; OPAQUE informational; not a registered gate, and the registered conditional gates are unchanged |
| Preservation audit | **Complete and clean** (revision 2): every binding and array authenticated |

### Amendment `pr48-decision-contract` 1.1.0

**Status.** Registered (registry record 1, Run A). It governs Commits 4–6 from its authoritative local registration: the write-once methodology record that the Step 4A workflow writes after Windows authentication (amendment section `registration`). Commit 4 stays one Git commit with Steps 4A and 4B; no registration requires an intermediate commit. Registering it uses no estimator fit and no new outer label and locks no policy.

| File | Role |
|---|---|
| [`decision_contract_amendment_v1_1.json`](decision_contract_amendment_v1_1.json) | The amendment record. Canonical SHA-256 `e4621b3c9a5c1684ae7c50a60aa1af101ed167585f1b9455b9c1931fec7c4308` (`content_digest({'registration': file})`, the 1.0.0 convention) |
| `selective_cascade/amendment.py` | Loading, validation and authentication; the effective specification; the registered decision rules; a read-only CLI |
| `selective_cascade/amendment_pin.py` | The pin, one line as in `pin.py` |
| `selective_cascade/test_amendment.py` | 101 regression and negative tests |

**Identity and binding.** Id `pr48-decision-contract`, version 1.1.0. It binds 1.0.0 by its canonical digest `87130350…c8df` (the `pin.py` value) and its LF file digest `294e257a…55b7`. `decision_contract_v1.json`, `pin.py`, `contract.py`, the GLASS-A0 and OPAQUE registrations and their pins, and every historical record are unchanged.

**What the reader checks.**
* 1.0.0 on its own: file digest, canonical digest against its pin and against the binding, and agreement with `contract.registration()`; with `--full`, `contract.authenticate` too.
* The amendment's canonical digest against `amendment_pin.SHA256`; duplicate JSON keys and non-finite values are refused.
* Every one of the 10 changes records the exact 1.0.0 value at its path, and changes it. Paths must equal the authorized list, in order: a missing, duplicate, overlapping or unauthorized path is refused, and no addition may overwrite a 1.0.0 value.
* The section accounting: 14 sections unchanged, 6 amended, 2 extended, 15 added.
* 53 machine-readable checks, one per approved decision, plus a scan showing that no 1.0.0 wording contradicting the reclassification survives (it finds exactly the 8 passages the changes replace).
* The tracked evidence: 3 registrations by canonical digest and pin, and 8 run records through their sidecars and content digests.

**What changes.**

| 1.0.0 path | Change |
|---|---|
| `version`, `status`, `roadmap` | 1.1.0 identity; the 1.0.0 status kept verbatim inside the new one |
| `continuation.qualifies` | Enrichment and R1/R2 items replaced by the primary claim and the safeguards; constraints, A_model, stability and support items verbatim |
| `continuation.full_coverage_policy` | Judged by the same primary claim; R1/R2 at coverage 1.0 descriptive; A_model's equal-coverage endpoint kept |
| `continuation.otherwise` | "No exact comparator" added as an inconclusive route; "infeasible match" no longer sets a disposition |
| `comparisons.zero_reference_risk`, `comparisons.matching.infeasible` | Consequences restated for now-descriptive R1/R2; matching rule and window unchanged |
| `comparisons.multiplicity.candidate` | The two constrained-coverage contrasts take R1/R2's slots: m stays 4 / 5 / +1 and never falls with a comparator's status |
| `budgets.required_ablations` | No ablation is required, run or charged in PR 48 (Phase 3) |

**What is added** (25 paths): the primary claim; the comparators and status rule; the Phase 3 deferral of ablations, with the keyed predictive qualification conditions; the screen definitions and feature-construction accounting; the mechanism families, first iterations, timing, iteration records and stopping rules; retention labels, the five dispositions, Phase 2 exit criteria and preservation; the scope clauses and deferrals; the completed diagnostic and the exposure ledger; the local registration mechanism (`registration`). Historical facts (Commit 2–3 dispositions, both iterations unspent per arm, the clean audit) sit in the record's `history` and `exposure_ledger`, never as requirements.

**Resolved inconsistencies and ambiguity.**
* 1.0.0 judged a full-coverage policy on R1/R2 at coverage 1.0. Once R1/R2 are descriptive, such a policy qualifies only through the primary claim, which cannot be "improved" when it and every exact comparator lock at full coverage. No equal-coverage substitute is introduced.
* Router-bin construction for the feature screen (the as-of engineer fitted on a fold's fitting pool, its 29 locked bins and the label-free predicate edges) is feature construction, not an estimator fit, as in Commit 2. It charges no fit, configuration, iteration, K or reserve; its seconds count only inside a candidate's trainer node.
* The four-stage alternatives' "fails a continuation criterion" clause is read on the Commit 2–3 dispositions decided under 1.0.0, which stand.

**Historical compatibility.** `contract.registration()` still returns 1.0.0, and no Commit 1–3 module imports the amendment (only the Commit 4 modules it governs do). `amendment.governing(commit)` gives 1.0.0 to Commits 1–3 and the effective 1.1.0 to Commits 4–6. The recorded code identities of the Commit 1–3 runs (`c1_20261219_171459`, `c2_20261220_004101`, `c2_20261220_005121`, `c3_20261220_132028`; 6, 21, 21 and 32 files) still match the tree, and none includes the new files. The new modules sit outside every PR 47 code root.

**Review clarifications.** Precision and NPV lack registered margins. PR 48 cannot label a policy dominated when any required margin or paired evidence is missing. Preservation and designation rules remain unchanged.

The exposure ledger records the illustrative $100 subscription value at $5 and $4 per contact from previously exposed aggregate counts. Neither illustration can select or qualify a policy. No new outer labels were released.

**Windows validation (before the registration-timing correction, canonical `b3e2ebaa…5369`).** Python 3.14.3 and PuLP 3.3.2 passed 190 tests in 413.86 seconds, including 84 amendment tests. All 51 decision checks passed with no contradictions. The follow-up authentication across the Commit 3 and 4 evidence folders verified all 17 external files. The complete validation ZIP has SHA-256 `9a00457d19af39f21972f20d52901377430962b38dd7f7eab9ffb3fd98db1267`.

**Registration-timing correction (Step 4A, before the first registration).** The 1.1.0 file named the commit that adds it as the moment it comes into force and listed “code committed with results excluded” as a comparator step. Commit 4 is one Git commit, so neither could be honoured. The corrected file:
* puts the amendment in force from its methodology record, the first record of the local registry, and says that Commit 4 (Steps 4A and 4B) is one commit made after Step 4B;
* replaces the commit step of `comparators.order` with a local registration and names the record kinds of the lock, hypothesis and release steps;
* keeps `timing.iteration_1` (no code change or fit of an iteration before its sealed hypothesis record) and names the records that implement it;
* adds the section `registration`: record kinds, contents, rules and limits (a local timestamp proves order and integrity in the repository, not chronology to a third party);
* adds two decision checks (`registration_local_write_once`, `no_intermediate_commit_requirement`) and eight tests.

Every other provision, the 1.0.0 contract, every pin of Commits 1–3, every record and every disposition are unchanged. The canonical digest changes from `b3e2ebaa…5369` to `754c5aeb…65fb`, then, with the scope decision below, to `e4621b3c9a5c1684ae7c50a60aa1af101ed167585f1b9455b9c1931fec7c4308`.

**Commands** (from `prototype/bank_pipeline`; every one is read-only):
```
python -m selective_cascade.amendment --authenticate --full
python -m selective_cascade.amendment --authenticate --evidence <evidence folder> [<more folders>]
python -m selective_cascade.amendment --digest
python -m selective_cascade.amendment --effective
python -m pytest selective_cascade -q -p no:cacheprovider
```

**What followed.** The Step 4A workflow (next section) registered the amendment, locked and sealed C_ref and C_std with zero fits, sealed both arms’ first hypothesis records before the comparators’ outer results were released and their statuses fixed, and computed the screens. G-1 and A0-L followed under the registered conditions. Step 4A is complete ([closure](step4a/correction_cycle.md)).


### Limitations

* **In-sample fitting points.** Every Part C and Part D point uses fitting labels in-sample. Part C holds Pass 2 fixed.
* **Partial source attribution.** Part B cannot by itself attribute the drift; the PR 47 cross-check is descriptive and uses PR 47 locks.
* **Development evidence only.** No value here is outer performance of a correction, and no correction has been evaluated.

## Commit 4, Step 4A — implementation: registration, comparators, screens and workflow

**Status.** Implemented and tested in R3, then executed through workflow stage 7 in Run A (see *Run A results* below). Commit 4 remains one Git commit with Steps 4A and 4B.

**Local registration** (`selective_cascade/registry.py`, amendment section `registration`). Registrations are write-once records in `research_logs/pr48/step4a_registry/` (tracked, committed with Commit 4), with Git-ignored arrays bound by SHA-256.
* Each record holds:
  * kind, scope, a random identity, a sequence number and a UTC timestamp;
  * the previous record's digest, the base HEAD and branch, and digests of the staged and unstaged differences and of the status listing;
  * the sealed inputs (LF SHA-256), the 1.0.0 and 1.1.0 pins, its dependencies and the exposure ledger;
  * its body, a content digest and a `.sha256` sidecar.
* Kinds: `methodology`, `comparator_implementation`, `implementation_revision`, `comparator_locks` (per arm), `hypothesis` (per arm and iteration), `exposure`, `comparator_release`, `screens` (per prototype), `correction_implementation`, `iteration_outcome` and `second_iteration`.
* Files are created exclusively and never replaced. A second record of a once-only kind is refused.
* Before any dependent step, every sidecar, digest, link, identity, timestamp, dependency and sealed input is verified.
* A sealed file may change only through a record that lists it. That is a `correction_implementation`, or for implementation code an `implementation_revision`, which is refused unless the self-checks pass and every sealed result replays identically under the revised code. Methodology files are never revisable. New files and documentation edits invalidate nothing.
* A missing sidecar is completed only for a self-verifying record (`--repair`).
* **Limitation.** The timestamp is the local clock's. The chain proves order and integrity inside the repository, not chronology to a third party.

**Comparators** (`selective_cascade/comparators.py`; amendment `comparators`). C_ref and C_std are class-specific two-cut policies on fixed native calls with whole ties (`selective5b.selective.apply_class`).
* C_ref reads the PR 47 Step 4A inner archive (native calls, `u`, the primary reliability estimate). It orders by reliability or margin, and the lock chooses between them.
* C_std scores the designated standalone through its frozen Step 5A lock on its inner out-of-fold scores, by row id.
* The lock is the candidates' rule on each fold's fitting rows: the largest coverage meeting every floor exactly (integer arithmetic), with coverage ≥ ½ and ≥ 20 retained rows per class. Ties go to fewer FP + 2 FN, then more TP, then the first-listed ordering. The optimum is exact: the largest NPV-feasible negative prefix with the largest positive prefix feasible with it. A brute-force check confirms it.
* Every fold records its rejection report: prefixes, precision, recall and NPV failures, coupling failures, near-misses and the reason it cannot lock.
* Alignment fails closed. A missing row, non-finite score, outer-block row, mismatched count or broken native rule makes the comparator unavailable before any candidate runs.
* The release is refused until both arms' iteration-1 hypothesis records exist. It then applies each fold's sealed cuts to its own outer block and fixes `exact` / `near_feasible` / `materially_infeasible` / `unavailable` from the sealed lock alone (`comparators.status_rule`).
* `assess` is the registered decision for a later candidate:
  * pairings and protocol 1.0.1 verdicts: 12,000 stratified replicates, seed 4506, two-sided 1 − 0.05/m, fold SD, ≥ 4 of 5 positive folds;
  * the intersection–union rule over exact comparators;
  * the safeguards.

**Screens** (`selective_cascade/screens.py`; amendment `screens`). Fitting rows of each outer fold only, from the authenticated Commit 2–3 decisions; zero fits; no outer row.
* Bands are ten equal-count tie-preserving groups per issued class of its own decision score.
* **E3** (GLASS-B, OPAQUE-C) applies the PR 46 D6 rule:
  * a fold is positive with ≥ 3 strong cells and the consistency count read on its four fitting blocks;
  * the gate needs the same sign in ≥ 4 of 5 folds.
* **Feature regions** are the 29 locked router bins and the levels of the nine permitted categorical fields. Wilson intervals are at 1 − 0.05/R, and support is required in every fold.
* Results are dispositions only: `unopened: gate negative` or `eligible: hypothesis required`. Nothing opens automatically.
* Only honest out-of-fit decisions at the locks are screened (`screens.decisions`).
  * GLASS-A0's are the leave-one-block-out filter decisions plus, on the filter's remainder, the arbiter's out-of-fold Pass 1 decisions, rebuilt with zero fits from each fold's serving copy (below).
  * OPAQUE-B0's and OPAQUE-A0's are their registered out-of-fold scores at the locked cuts.
  * A fold without a lock, or whose locked candidate issues calls without out-of-fold lineage, is *not assessable* and has no statistic.
* A gate is positive only on ≥ 4 same-sign positive folds of assessable evidence. It is negative only when the non-assessable folds could not change that; otherwise it is `not assessable`, recorded as `unopened: screen not assessable` (an evidence limitation, not a negative finding).

**Iteration-1 hypotheses** ([`step4a_iteration1_hypotheses.json`](step4a_iteration1_hypotheses.json)). G-1 and A0-L drafts with the eleven fixed contents of `iteration_records`. The workflow adds the twelfth, the exposure record, when it seals them.
* Each draft quotes its registered change verbatim and states numeric expectations drawn from Parts C and D, with the condition that would falsify them.
* **Review this file before running the workflow.** Sealing is write-once.

**Step 4B preparation** (`selective_cascade/traces.py`).
* The per-row trace contents that ablations need.
* Declared upstream dependencies for every evidence column, so an ablation removes every derived term of the removed model.
* The gate-rejection report (`reporting.gate_rejections`).
* The comparator locks already keep their fitting-side calls, confidences and actions by row id. The screens keep their actions and bands.
* No ablation runs and no reserve is spent.

**The workflow** (`python -m selective_cascade.step4a run`). Ten stages, each its own write-once record, verified before the next stage runs. It is resumable: a completed stage is verified and skipped, and an interrupted stage completes only what is missing.

| Stage | Record | Needs |
|---|---|---|
| 1 amendment | — (read-only) | full authentication, 53 checks, no contradiction, evidence; every Git-ignored input of stages 4–7 present |
| 2 methodology | `methodology` | stage 1 |
| 3 implementation | `comparator_implementation` | synthetic self-checks |
| 4 locks | `comparator_locks` × 2 | PR 47 Step 4A and Step 5A archives (Windows) |
| 5 hypotheses | `hypothesis` × 2 | both locks and their arrays; `--seal-hypotheses` with the reviewed draft's digest |
| 6 release | `comparator_release` | both hypotheses and both locks' arrays; the Commit 2 curve seal (outer labels) |
| 7 screens | `screens` × 3 | the Commit 2–3 node stores (Windows) |
| 8 corrections | `iteration_outcome` × 2 | each arm's `correction_implementation` |
| 9 dispositions | — | stage 8 |
| 10 second iteration | `second_iteration` × 2 | qualification, or the person's S4 decision |

* **Dependency (stage 8).** The amendment bars any code change of an iteration before its hypothesis record is sealed (`timing.iteration_1`). So the G-1 and A0-L code is written after stage 5, as a GLASS-A0 variant and a Step 3A revision, with gate-rejection reporting and the S0 precondition. It is sealed as `correction_implementation` with `python -m selective_cascade.step4a implement --arm <arm> --runner <module:function> --files <files> --reason <text>`, which is refused before the arm's hypothesis record exists; until then the workflow stops at stage 8.
* **After a stage failure.** A defect in sealed implementation code is corrected with `python -m selective_cascade.step4a revise --files … --reason … --failure …`. That registers an `implementation_revision` only after the self-checks pass and `replay` reproduces every sealed result. Then rerun `run`.
* **Review before sealing.** Stage 5 waits until it is rerun with `--seal-hypotheses <LF SHA-256 of the draft>`, printed when it waits, so it seals exactly the file that was reviewed.
* **Exit status.** 0 complete, 3 waiting at a registered dependency, 1 failed. The report is written atomically with `outcome` and `report_complete`.
* `iteration_outcome` keeps distinct a zero-fit S0 no-op (which consumes the iteration), an S3 no-op, a ceiling, an exhausted allowance, a computational failure (one infrastructure retry), an infeasible candidate and a scored candidate. A scored or descriptive outcome must name what it exposed (`exposure_ledger`).

**Tests** (synthetic; no archive, fit or outer label):
* `test_registry.py` (17): chain, write-once, order, tampering, sealed inputs, re-sealing and revisions, interruption, clock, identities, arrays, byte-exact records in Git;
* `test_evaluation.py` (13): candidate status, primary claim, safeguards, stability, support, predictive qualification, the five disposition levels and their precedence, the binding to the release's rows and the arm's own comparators, the K count and the verified release inputs;
* `test_comparators.py` (54): exact locks against brute force, floor equality, reasons, ties, alignment, unavailable inputs, statuses, the release gate, verdicts, safeguards, the intersection–union decision, the wording of all 16 candidate/comparator status pairs and the consistency of sealed lock arrays;
* `test_screens.py` (26): the screens, conclusions with non-assessable folds, the GLASS-A0 structural limit, the GLASS-A0 out-of-fold lineage and its authentication failures;
* `test_step4a.py` (28): drafts and the review gate, outcomes, stage order, resumption, interrupted records and arrays, missing and corrupted arrays, replay of reordered rows with unchanged summaries, failure, tamper stops, revisions, the preflight, the stage-8 dependency and `implement`, stopping S4, re-derived qualification and packaging.


### Audit corrections (independent code review of the implementation)

An independent review verified the delivery's identities, its application, both contracts' authentication, 53 of 53 decision checks and 169 targeted tests. It reported six findings. All six are corrected; no methodology, scope or milestone changed.

1. **GLASS-A0 screening provenance.** The screen had replayed GLASS-A0's deployment rules on the filter remainder, which are in-sample decisions.
   * **Lineage.** The investigation found authenticated out-of-fold lineage in each fold's stored serving copy:
     * the inner-fold Pass 1 rules (`inner_pass1_rules_`), each remainder row's inner fold (`inner_fold_id_`) and the out-of-fold remainder mask (`fit_report_`);
     * the serving copy drops only fit-time machinery (`GLASS_FIT_ONLY`).
   * **Reconstruction.** Honest Pass 1 decisions are rebuilt with zero fits: each row is decided by the rules fitted without its inner fold, on its fold's label-excluded inner bins. Four checks authenticate them:
     * the inner plan equals the fit's own stratified split;
     * the rebuilt bins carry the fit's recorded fingerprints;
     * the routing reproduces the recorded out-of-fold remainder exactly;
     * the serving rules equal the tracked lock's.
   * **Pass 2.** It has no out-of-fold lineage. The tracked locks show it selected no rules in any fold, and folds 0, 1, 2 and 4 locked `filter+pass1`. So those four folds have complete honest decisions.
   * **Fold 3** has no lock and is not assessable. It previously stood in for the full design.
   * **Consequence.** The GLASS-B gate can be positive only if all four assessable folds are positive. In-sample decisions are never substituted.
2. **Replay integrity.** Replay now compares every rebuilt array with the sealed identities and the verified local arrays: names, digest (which covers dtype, shape, row order and values), dtype and element-wise values. This applies to comparator locks, the release and the screens. Reordered rows, or swapped decisions with unchanged counts, no longer pass, and absent arrays fail.
3. **Missing sealed arrays.** Stages 4–8, the release itself and replays load and verify the sealed arrays they depend on. Lock arrays are also checked against their record, label-free: rows, calls, actions and counts. Absent, corrupted or inconsistent arrays stop execution, with a message to restore them from the evidence package. `registry --verify`, `--list`, `status` and `package` still work without local arrays.
4. **Comparator wording.** The registered pairing wording describes an exact candidate. A non-exact candidate is now reported with its own status, and its verdicts are labelled with its shortfall. An unavailable candidate gets no verdict. All 16 status pairs are tested.
5. **Windows procedure.**
   * Stage 5 waits for the reviewed draft's digest (`--seal-hypotheses`).
   * The Commit 2–3 evaluation replays (`a0 --verify`, `opaque_run --verify`), which release already-exposed outer labels in memory, are no longer part of validation. They form a separate, opt-in step that refuses to run before both iteration-1 hypotheses are sealed.
   * A failed process, a missing or malformed report, or an exit status that disagrees with the report counts as a failure. The evidence is packaged on any failure.
6. **Roadmap.** The temporary Step 4A status paragraph is removed from the roadmap by a checked edit, not a patch hunk. The edit supports a roadmap from which the paragraph was already removed, and keeps the two Step 4A and two Step 4B checkboxes. Progress and validation are recorded here.

**Outer access.** The comparators and screens use fitting rows and fitting labels only. The authenticated loaders still hold some outer data in memory:
* `corrected_stage4.step4a.assemble`, through `a0.load` and `opaque_run.load`, builds outer-row tables;
* the training population holds every training label.

This structural access is recorded in each record's `outer_access` (with outer rows and labels used: 0; outer labels released: no). It replaces the earlier `outer_rows_read: 0`, which overstated the separation. `fitting_inputs` drops the outer tables and the population after taking the fitting rows and labels, and the outer-label guard must still be closed.


### Scope decision: ablations move to Phase 3 (2026-12-22, before registration)

**Decision.** Phase 2 constructs, corrects, evaluates and preserves the selective architectures under the predictive criteria. Comparative architectural contribution, economic viability, model-removal experiments, robustness and configuration sensitivity are Phase 3. The amendment was still unregistered, so it is corrected before its first registration (canonical `e4621b3c…c4308`; 1.0.0 and every historical record unchanged):

* **Not a prerequisite.** Model-removal ablations no longer gate anything in Phase 2:
  * `continuation.qualifies` loses its A_model / R_route item;
  * `continuation.otherwise` loses "ablation incomplete";
  * `budgets.required_ablations` requires none in PR 48;
  * `phase2_exit` no longer lists them;
  * `retention` qualifies on the predictive conditions only.
* **Predictive qualification.** It is checked by seven keyed conditions (`ablations.qualification_conditions`) and establishes no component contribution or complementarity.
* **Kept for Phase 3.** The A_model and R_route definitions, outcome classes and margins stay registered. The traces, upstream evidence and matched comparison information they need are preserved. The comparators and the feature-conditioned score-based comparator are unchanged.
* **Multiplicity.** m is unchanged (4, 5, +1 with F1): the deferred slots stay counted, so the deferral never loosens the primary contrast.
* **Budgets.** No ablation is run or charged in PR 48. The 1.0.0 ablation budget wording stays registered but has nothing to apply to.
* **Qualification identity defect.** An independent audit supplied `{"unrelated": "degradation_shown"}` and was returned `qualified: true`. `amendment.qualification` now takes only the seven registered conditions, by key, as booleans. An unregistered key (an ablation result included) or a missing key is refused.
* **Roadmap.** The Step 4B ablation checkbox now preserves what Phase 3 ablations need. Commit 5's criteria and the PR 48 exit criteria drop the ablation requirement. The Phase 3 stage-removal item names the deferred ablations. Headings and checkbox counts are unchanged.

### Step 4A completion state

* **GLASS feature-conditioned screen.** GLASS-A0's fold 3 has no lock, so support on every fold cannot be established. The feature gate for GLASS-A0 is therefore recorded as structurally unable to pass: `positive_possible: false`, with the reason, and the gate is only ever negative or `not assessable`. This is non-assessability, not a negative finding. The requirement is not relaxed. GLASS-A0's E3 screen can still pass on its four assessable folds.
* **Kept apart.** Fold results separate positive, negative, insufficient evidence (assessable, no supported cell) and not assessable (no honest decisions at a lock).
* **Candidate evaluation** (`selective_cascade/evaluation.py`). This is the registered evaluation every correction runner uses. It is sealed with the implementation before any candidate exists. It computes:
  * the outer status and the primary claim against the sealed comparators;
  * the safeguards, the descriptive selection-adjusted interval at 1 − 0.05/(mK), stability and support;
  * the keyed predictive qualification and the five disposition levels.

  The candidate must carry the release's row ids in the release's order, and it is compared only with its own arm's comparators. K follows `comparisons.multiplicity.k_count`: the arm's count at registration (GLASS 1, OPAQUE 2), plus every Commit 4–5 candidate already scored or scored descriptively, plus the one being scored. In the statistical disposition, the candidate's own floors decide first: near-feasible is `inconclusive: near-feasible`, materially infeasible is `failed`. A failed named criterion outweighs an inconclusive one. An inconclusive protocol verdict is insufficient evidence, reported as `inconclusive: primary_claim_improved`, never as failed.
* **Second iteration** (stopping.S4). Qualification closes it automatically. Otherwise it opens only on a sealed iteration-2 hypothesis, or is closed by the person's decision (`--close-second-iteration`). Nothing is assumed either way. A recorded qualification is re-derived from the outcome's recorded conditions by `amendment.qualification`, both when the runner records it and at S4, so a flag in a record cannot establish it.
* **Correction code.** The G-1 and A0-L runners were written after both iteration-1 hypothesis records were sealed (`timing.iteration_1`). They ran through stage 8 in Run B; see [Run B results, OPAQUE closure and GLASS G-2](#commit-4-step-4a--run-b-results-opaque-closure-and-glass-g-2).
* **Windows newline fix.** `test_registry.py` uses byte writes for its LF and CRLF fixtures (blob `0abb1b2a…c9f3`). `write_text("…\r\n")` becomes CR CR LF on Windows.
* **Registry records in Git.** The registration records and their sidecars are verified as raw bytes. `research_logs/.gitattributes` now marks `pr48/step4a_registry/*.json` and `*.json.sha256` `-text`, so a Windows checkout of Commit 4 cannot convert their line endings and break every sidecar.

The real-data stages (4, 6 and 7) need the Git-ignored PR 47 and Commit 2–3 stores and run on the accepted Windows machine.

## Commit 4, Step 4A — Run A results and the G-1 and A0-L corrections

**Status.** Run A executed workflow stages 1–7 on the accepted Windows machine (2026-12-22, evidence `step4a_final/run_20261222_204118`). The registry holds 12 records and verifies with every sealed input unchanged. The G-1 and A0-L correction runners were written after both hypothesis records were sealed (`timing.iteration_1`). Run B registered their implementations and ran them (records 13–16); see [Run B results, OPAQUE closure and GLASS G-2](#commit-4-step-4a--run-b-results-opaque-closure-and-glass-g-2). Commit 4 remains one Git commit with Steps 4A and 4B.

### Run A: registry records 1–12

| Seq | Kind | Scope |
|---|---|---|
| 1 | methodology | |
| 2 | comparator_implementation | |
| 3 | comparator_locks | glass |
| 4 | implementation_revision | r1 |
| 5 | comparator_locks | opaque |
| 6 | hypothesis | glass.iteration1 (G-1, content `1d3b03fa…76fc`) |
| 7 | hypothesis | opaque.iteration1 (A0-L, content `348949cd…939e`) |
| 8 | comparator_release | |
| 9 | implementation_revision | r2 |
| 10–12 | screens | GLASS-A0, OPAQUE-B0, OPAQUE-A0 |

* **Order.** Both hypotheses were sealed (records 6 and 7) before the comparator release (record 8).
* **Implementation revision r1** (record 4, `selective_cascade/comparators.py`). The failure was "C_std unavailable after fold evaluation with sealed fitting arrays". `check_lock_arrays` now accepts a comparator that cannot lock in some fold:
  * it keeps its fitting inputs (rows, native calls, confidences) for every fold;
  * it has an action array only for its locked folds;
  * an infeasible fold records no ordering, point or cuts.
  A comparator that is unavailable before fold evaluation still has no arrays, and no unavailable comparator can be released.
* **Implementation revision r2** (record 9, `selective_cascade/screens.py`). The failure was "Run A stage 7 KeyError route": Commit 3's model tables deliberately exclude the RF router's route column. The OPAQUE E3 screens now read the fitting routes from the authenticated PR 47 OPAQUE stream (`_opaque_screen_routes`). The stream's seal must equal the accepted one, and its row ids and fitting evidence must equal the Commit 3 tables.
* **Coverage of both revisions.** `selective_cascade/corrections/test_repairs.py` is new; the sealed test files are unchanged. It tests:
  * both repaired paths and every refusal;
  * Run A's records 3 and 5 against their sealed arrays, where the registry is present.

### Comparator outcome (record 8)

| Arm | Comparator | Status | Coverage | Precision | NPV | Effective recall | Floor not met |
|---|---|---|---|---|---|---|---|
| GLASS | C_ref | near-feasible | 0.6447 | 0.32991 | 0.9582 | 0.6438 | precision 0.33 |
| GLASS | C_std | unavailable | — | — | — | — | no lock in any fold (record 3) |
| OPAQUE | C_ref | near-feasible | 0.7858 | 0.4588 | 0.95147 | 0.5256 | NPV 0.952 |
| OPAQUE | C_std | near-feasible | 0.8038 | 0.4438 | 0.9522 | 0.5618 | precision 0.45 |

* **No exact comparator** exists for either arm. `primary_claim.no_exact_comparator` therefore applies to every Commit 4 candidate:
  * the primary claim is not assessable;
  * there is no qualification route;
  * the best attainable disposition is `inconclusive: no exact comparator`, which stays designation-eligible.
  Contrasts against the near-feasible comparators and floor attainment are still reported.
* **Not a stop.** This is not a futility stop: `stopping.coverage_futility_rule` is false. The comparators are not relaxed, re-locked or replaced, and no registered rule changes.
* **G-1 and A0-L still run.** They run under their sealed hypotheses for their empirical results and for the Phase 3 preservation, without any qualification claim (the person's decision, 2026-12-22).

### Screens (records 10–12)

* Every gate is negative. GLASS-B, OPAQUE-C and the three feature-conditioned variants are `unopened: gate negative`, and no conditional branch is opened.
* **GLASS fold 3 limitation.** GLASS-A0's fold 3 has no lock: under 1.0.0 it reached 1,845 of the 1,860 subscribers its recall floor needs. Support on every fold therefore cannot be established. GLASS-A0's feature-conditioned gate can only be negative or not assessable, and not assessable is not a negative finding. G-1 is the registered correction aimed at this fold; whether fold 3 locks is its falsifiable expectation.

### The G-1 and A0-L correction runners (`selective_cascade/corrections/`)

* **Placement.** The runners are a subpackage because the sealed isolation test (record 1) enumerates the top-level `selective_cascade` modules. They import the Commit 2–3 machinery and change none of it. Nothing modifies a Commit 1–3 module, a PR 47 code root (`corrected_cascade.graph.CODE_ROOTS`) or a sealed Step 4A file.
* **Registrations.** Each arm has its own variant registration, pinned by canonical digest in `corrections/pins.py`:
  * `research_logs/pr48/step4a_glass_g1_v1.json` (`pr48-step4a-glass-g1`, `1441d801…0f35`);
  * `research_logs/pr48/step4a_opaque_a0l_v1.json` (`pr48-step4a-opaque-a0l`, `1bd63fcb…8f`).
  Each one restates its sealed hypothesis's change verbatim. It binds that hypothesis record by sequence and content digest, together with amendment 1.1.0, the decision contract, its base registration (Step 2A GLASS-A0 or Step 3A OPAQUE) and the arbiter or settings digest.
* **Runs.** Correction runs live in `research_logs/pr48/step4a_corrections/`:
  * Each registration has write-once reservation and publication records, written under an OS session lock before any fit.
  * The guard classifies every run folder there and fails closed on an unknown one.
  * A run resumes from its node store without refits.
  The Commit 3 guard (`opaque_run.existing_runs`) scans only the PR 48 root, where an unknown registration would make `opaque_run --check` refuse. That guard and the Commit 2–3 runs are untouched.
* **Registration before fitting.** `python -m selective_cascade.step4a implement` registers each arm's `correction_implementation` record. The record seals:
  * the runner and its tests;
  * the shared files, `test_repairs.py` included;
  * the arm's registration.
  Stage 8 then runs the sealed runner. Before starting, the runner checks:
  * the hypothesis, the implementation naming it and the comparator release all verify;
  * no outcome exists yet;
  * the code identity, the PR 47 environment (`PYTHONHASHSEED=0`) and the arbiter or settings digest are the registration's.
  `python -m selective_cascade.corrections.runs --check` reports each arm's state read-only.
* **G-1** (record 6; GLASS-A0 variant):
  * The change: the positive filter's internal level grid becomes 1…1000 thousandths instead of 330…1000. Its constraint is unchanged: pooled leave-one-block-out precision must meet 0.33 exactly, then the most issued rows win, with ties going to the lower level.
  * S0 runs first, with zero fits. In every fold the runner rebuilds GLASS-A0's filter, which must equal the Commit 2 lock record, and then runs the extended filter. If no positive cut changes in any fold (nested or deployment), the outcome is `no_op_S0`, no ILP fit runs and the iteration is consumed.
  * Otherwise GLASS-A0's fit graph runs: at most 5 base two-pass ILP fits and 5 conditional M3 repeats (10 fits, 16,200 s).
  * The negative side, the ILP passes, the gates, the CBC settings, the nested structure and the fold lock are unchanged.
* **A0-L** (record 7; OPAQUE-A0 variant):
  * The change: `max_subscriber_leakage_rate` moves from 0.15 to 1.0, which can never bind, for the global t1 and every nested t1_j, with a full nested refit.
  * The cost is 5 × 37 = 185 forests and no booster (ceiling 200 forests, 3,600 s), charged in Step 3A's ledger.
  * Unchanged: Pass 1 NPV ≥ 0.952, Pass 2 precision ≥ 0.45, band supports 125 and 75, the remainder rule, nested_t1, the OOF and eligibility folds, the PR 37 forest profile and the system-level recall floor at the fold lock.
* **Outcomes.** Each runner records exactly one `iteration_outcome`, which consumes the iteration:
  * `no_op_S0` (G-1 only);
  * `ceiling_S1`, never scored;
  * `computational_failure`, after at most one infrastructure retry;
  * `no_op_S3`: every fold's lock equals its Commit 2 or Commit 3 lock, so there is no outer scoring;
  * `infeasible_S2`: a descriptive frontier only;
  * `scored`.
  Stage 8 re-derives a scored outcome's qualification from its recorded conditions. Stage 10 (S4) then waits for the person's decision; a second iteration is never opened automatically.
* **Evaluation.** A locked candidate is evaluated by `selective_cascade.evaluation` (sealed in record 2), on the release's 32,033 common rows, against its own arm's released comparators. m = 4, and K follows `comparisons.multiplicity.k_count`. The evaluation record is bound to the outer node, the comparator release and the Commit 1 seal.
* **Reporting, per arm.** Each outcome reports:
  * the evaluation panel;
  * R1 and R2 at matched coverage;
  * error enrichment with counts and denominators;
  * precision, NPV and effective-recall contrasts against C_ref and C_std;
  * the changed-decision subset against C_ref;
  * fold coverage SD and per-fold attainment;
  * the fitting-to-outer shift;
  * the nested candidates (G-1) or ranking and cost (A0-L);
  * a Nadeau-Bengio-type corrected interval, as a sensitivity check;
  * attainment of the roadmap's starting NPV (GLASS 0.967, OPAQUE 0.963).
  GLASS has only C_ref, because its C_std is unavailable.
* **Gate rejections** (`reporting.gate_rejections`). These are reporting only:
  * G-1 records every base fit's Pass 1 and Pass 2 quality-gate calls. A class-level recorder wraps `QualityGateFilter` during the fit and restores it afterwards.
  * A0-L keeps every band sweep: the global t1, each t1_j and t2.
  Each candidate's predicates or band bounds, support, metrics, gate outcomes and first rejection reason are stored as arrays and aggregated per gate, pass, fold and call. Tests show identical decisions with and without the recorders: a real CBC fit, and the A0 fit inside the PR 47 worker environment. S0 reproduces the Commit 2 filter exactly before any fit.
* **Row-level preservation.** The candidate's outer actions and traces on the common rows are kept in the run's outer node. G-1 keeps all three nested candidates; A0-L keeps Pass 1, Pass 2 and the joint decision. The same actions are sealed in the `iteration_outcome` record's registry arrays. The fitting-side decisions, gate and band arrays stay in the node store, for the Phase 3 ablations.
* **Not computed.**
  * Precision at matched effective recall, effective recall at matched precision and NPV at matched negative issuance have no registered matching rule. They stay due for the Commit 6 per-arm table, as for Commits 2–3.
  * Model-removal ablations and A_model are Phase 3.
  * No economic quantity is computed.

### Audit observations (R4)

* **The G-1 positive grid can issue a whole nested block.** On synthetic pools a level near 0.2 can pass the pooled leave-one-block-out precision through a mix of block cuts while a block's own cut is 0.0. This is the sealed procedure: the grid starts at 0.001 and the constraint is pooled. It is the hypothesis's registered adverse effect ("levels chosen below the plateau boundaries may not transfer across blocks"). The code is unchanged, and the fold lock still requires the integrated system to meet every floor on the fitting rows. The test `test_a_low_level_can_issue_a_whole_block_as_registered` documents it.
* **r1 and r2 had no sealed test of their new paths.** `test_repairs.py` adds that coverage without changing a sealed test.
* **Bit-reproducibility.** Synthetic OPAQUE-A0 fits are bit-reproducible only inside the PR 47 worker environment. Outside it, some out-of-fold probabilities differ in the last bit (2.2e-16), and a nested threshold with them. Production fits always run there, and the identical-decision tests use it.
* **Stream digests.** A0-L's lock binds the fitting streams by the PR 47 receipts' digests (`corrected_cascade.store.array_digest`), which differ from the Commit 2 `a0.array_digest`. This was corrected during implementation.

### Run B (Windows)

The Run B script (`pr48_step4a_corrections.ps1`) runs these stages in order:

1. **check:** HEAD, branch, the 10 staged blobs, the repaired working tree (R3 with r1 and r2) and the 12 registry records.
2. **apply:** the R4 patch, to the working tree only.
3. **validate:** the whitespace checks, the full suite, amendment authentication, the self-checks, Commit 1 integrity, the registry verification and the correction pre-flight.
4. **implement:** both `correction_implementation` records, skipped if present.
5. **run:** stages 1–10, resumable.
6. **package.**

Stage 10 waits for the S4 decision, which `-CloseSecondIteration` records only when the person passes it. Real-data execution happens only on the Windows machine.

## Commit 4, Step 4A — Run B results, OPAQUE closure and GLASS G-2

**Status.** Run B (2026-12-23, evidence `step4a_final/run_20261223_003239`) registered both correction implementations (records 13–14) and ran G-1 and A0-L (records 15–16). OPAQUE's correction cycle closed by your stopping-S4 decision. GLASS's second and last iteration, G-2, ran on the limitation Run B newly recorded (every Pass 2 candidate failed its gates) and ended `no_op_S3` (records 17–21, evidence `step4a_final/run_20261223_121913`). Amendment 1.2.0 then authorized one final refinement, R-1, which recorded `scored` ([next section](#commit-4-step-4a--the-final-two-pass-feasibility-refinement-r-1-a-diagnostic)). The records are [Step 4A correction cycle](step4a/correction_cycle.md) and [G-2 investigation](step4a/glass_g2.md).

* **G-1 (GLASS): `infeasible_S2`.** Folds 0, 1 and 3 have no fitting lock.
  * The extended filter grid chose levels below 330 that did not transfer across blocks. Fitting precision fell to 0.3212 and 0.2878 in folds 0 and 1.
  * Fold 3 keeps exactly its 1,845 of the 1,860 subscribers its recall floor needs.
  * On the outer rows G-1 issues the same positive calls as GLASS-A0.
  * Cost: 5 fits and 1,416 s.
* **A0-L (OPAQUE): `infeasible_S2`.** Fold 1 has no fitting lock: its effective recall is 0.5122 against 0.52.
  * Removing the leakage cap raised pooled outer coverage from 0.5921 to 0.7937 at NPV 0.9523, with precision 0.4471 and effective recall 0.5399.
  * Subscriber leakage rose from 15.7% to 27.0%.
  * Cost: 185 forests and 1,147 s.
* **Dispositions.** Both are not qualified (S2; neither arm has an exact comparator) and experimentally preserved. Both carry the retention label `unproductive`, so neither is designated by PR 48. Neither is economically assessed nor retired. Failing a criterion establishes neither economic inferiority nor removal from preservation (`scope.verdict_scope`).
* **Gate evidence (reporting only).**
  * G-1: every Pass 2 candidate failed its precision and recall gates (500 of 500), and Pass 1's rule leakage-rate gate rejected exactly half of every call (3,000 of 5,986).
  * A0-L: the leakage gate never bound.
* **G-2 (GLASS iteration 2).** The diagnosis traced the Pass 2 rejections to candidate generation:
  * the Pass 2 beam score `recall³ × precision × coverage` equals TP⁴ / (P³ N), so it ranks rules by captured subscribers alone;
  * depth-2 Pass 2 rules meet only structural checks;
  * so the width-100 beam kept the 100 rules capturing the most subscribers, all too broad and too imprecise for the gates.

  G-2 ("Pass 2 gate calibration and instrumentation") applies the existing per-rule Pass 2 constraints at depth 2, before beam pruning. Nothing else changes:
  * no threshold value;
  * GLASS-A0's filter (not G-1's grid), Pass 1, the selector and its union obligations;
  * the floors and the comparators.

  Its zero-fit S0 records a no-op if no fold holds an admissible rule. Out-of-family options (the beam score, Pass 2 cardinality, integrated allocation) are identified and not used.
* **LR/EBM disagreement figure.** It is generated with zero fits from authenticated records ([figure and caveats](step4a/correction_cycle.md#10-lrebm-disagreement-figure)). The previously reported region is EBM's highest-score band, not a low-confidence band. Its E1 cell recurred in four folds but stayed below the fixed screen rule.
* **Audit.**
  * `test_opaque.py`'s decided-fold cut comparison now uses the scores' `1e-12` tolerance. Two Windows fits differed by about 2.22e-16.
  * Preservation audit revision 3 also reads the untracked Step 4A records and the registry's nested arrays.
  * The module renames stay deferred to PR 50, because the files are sealed paths.
* **Development notebook.** [`glass_stage2_development.ipynb`](glass_stage2_development.ipynb) replays Pass 2 under the legacy, recommended, corrected, GLASS-A0, G-2 and custom configurations from the zero-fit extraction. Fitting-side experiments run only on explicit confirmation, with a ledger.
* **Commands.** `pr48_step4a_g2.ps1` (outside the repository) runs, in order:
  1. check;
  2. apply;
  3. test;
  4. seal (record 17: `python -m selective_cascade.corrections.iteration2 seal --arm glass --sha256 …`);
  5. decide (records 18–19: `python -m selective_cascade.step4a run --close-second-iteration opaque`);
  6. implement (record 20);
  7. extract (zero fits);
  8. run (record 21: `python -m selective_cascade.corrections.iteration2 run --arm glass`);
  9. verify;
  10. audit;
  11. figure;
  12. package.

## Commit 4, Step 4A — the final two-pass feasibility refinement (R-1, a diagnostic)

**Status: R-1 ran once and recorded `scored`. Step 4A is complete.** The evidence is `step4a_final/run_20261223_194359`: refinement-ledger records 1–3, run `c4_20261223_213927`, 5 fits and 2,356.1 s. The R-1 document holds the investigation and the outcome ([R-1 refinement](step4a/glass_r1.md), [outcome](step4a/glass_r1.md#16-outcome)). The Step 4A closure is in [Step 4A closure](step4a/correction_cycle.md), and the [Step 4A index](step4a/README.md) lists every document and record. Step 4B is [below](#commit-4-step-4b--model-evidence).

* **Outcome.** Every fold locked: folds 0, 1 and 3 with both passes (fold 3 for the first time, through Pass 2), and folds 2 and 4 with the filter alone, as expected.
* **Pass 2 operational.** For the first time in GLASS, Pass 2 issued traceable positive calls on outer rows: 80 calls (locked folds), 8 subscribers and 72 false positives, for a precision of 0.100. Its in-sample precision was 0.200–0.208.
* **Pass 1.** It issued 752 negative calls (41 subscribers leaked, NPV 0.945), 19% more than GLASS-A0 at the same outer NPV.
* **Outer development values** (descriptive): coverage 0.695 (GLASS-A0 0.689), precision 0.336, NPV 0.958, effective recall 0.658. Coverage was +0.050 against the near-feasible GLASS C_ref.
* **Disposition.** R-1 meets all three pooled GLASS floors (0.33 / 0.957 / 0.63) without any tolerance, but no exact comparator exists, so its primary claim cannot be assessed: `inconclusive: no exact comparator`, not qualified. Experimentally preserved; no economic quantity was computed.
* **Why Pass 2 shrank.** The in-sample selection sat at its 0.20 floor, which the permutation null had shown to be partly chance. Score predicates also transfer imperfectly to the outer calibrated EBM scores: fold 4's Pass 2 reached no outer row.

The pre-run investigation:



* **Binding constraints (exhaustive frontier, zero fits).** Over every admissible rule of the router's depth-3 language on the Commit 2 Pass 2 populations, CBC proves that no Pass 2 union of ≥ 75 rows reaches precision 0.33 in any fold. The best attainable at 75 rows is 0.21–0.31.
  * With a 25-row union support and a one-rule minimum, folds 0, 1, 2 and 4 become feasible at 0.33 (25/9, 45/15, 63/21, 32/11 rows/subscribers), and label permutations admit no such selection (0 of 40).
  * Fold 3 has no union at 0.33 at the registered per-rule floors.
  * G-2's depth-2 gate could not reach the optimum in folds 1 and 4.
* **Your direction.** Loosen the constraints as far as needed for both passes to participate, keep the GLASS floors as evaluation references, and map the precision–coverage frontier.
* **The loosened frontier (zero fits, fitting rows).**
  * Pass 2 at per-rule floors 0.15 / 15 issues 36–70 rows per fold at union precision 0.33 (none in fold 3), 78–127 at 0.25 and 94–258 at 0.20. Deployed after the Commit 2 Pass 1 it meets every floor in-sample in every fold, fold 3 included, for 0.4–1.0 points of coverage at 0.20.
  * Pass 1 at union NPV 0.95 routes 1.1–3.4 times GLASS-A0's rows, with an integrated NPV of 0.9568–0.9573. Below 0.95 every fold's integrated NPV falls below 0.957.
  * Label permutations put the chance boundary near union precision 0.25. At 0.20 they reach comparable subscriber counts in folds 0, 1 and 3; at 0.15 they dominate.
* **R-1.** GLASS-A0 with an unpruned depth-2 Pass 2 search (search breadth, registered separately), Pass 2 rules ≥ 0.15 precision and ≥ 15 rows, a Pass 2 union ≥ 0.20 precision and ≥ 50 rows from one rule, and a Pass 1 union NPV of 0.95. Everything else is unchanged: the filter, the OOF remainder procedure, the recall bounds, novelty, the Pass 1 per-rule gates, the fold lock, the floors (as references) and the comparators.
  * Zero-fit replay: Pass 2 selects 4, 4, 3, 1 and 4 rules on the Commit 2 Pass 2 populations (160/32, 205/41, 158/32, 72/15, 208/42).
  * In-sample with both passes: floors met in folds 0, 1 and 3; folds 2 and 4 fall just below the NPV reference, so their locks would fall back to the filter alone.
  * Expected outcome: `scored` (or `infeasible_S2`), with a descriptive outer evaluation of every nested candidate. It cannot qualify (no exact comparator). *Recorded: `scored`, with exactly the expected locks.*
* **Amendment 1.2.0** ([`decision_contract_amendment_v1_2.json`](decision_contract_amendment_v1_2.json)) authorizes this one evaluation outside the completed correction cycle. Its three records form the write-once refinement ledger (`step4a_refinement/`), anchored to registry record 21: amendment, implementation, outcome.
* **Missing evidence.** G-2's run folder was not in the delivered package. The procedure collects its authenticated records (zero fits) before R-1 is registered. The local-evidence rules now also ignore iteration-2 and refinement node stores.
* **Four-stage cascade.** The Pass 2 generator is shared with the frozen PR 47 cascade, but its Stage 2 population differs. The finding is not transferred; testing it belongs to PR 53 ([implications](step4a/glass_r1.md#13-implications-for-the-corrected-four-stage-cascade)).
* **Commands.** `pr48_step4a_r1.ps1` (outside the repository) runs check, apply, test, collect, frontier, register, implement, run, report, verify, audit, figure and package. The ledger commands are `python -m selective_cascade.corrections.refinement status | digest | verify | register | implement | run | report | collect`.

## Commit 4, Step 4B — model evidence

**Status: complete, with zero estimator fits.** Both Step 4B requirements are closed. [Model evidence](step4b_model_evidence.md) holds the method, the dependency map, the findings and the Phase 3 handoff. The [verification record](step4b_verification.md) holds the numbers of the Windows run.

* **Scope.** No model was removed or refitted, no branch or iteration was opened, no configuration was tried and no new outer label was released. The ablations, the routing contrasts and any claim of incremental value belong to Phase 3.
* **Evidence preserved.** Row-level scores, routes, decisions, reasons, partitions, constraints, comparators and models are kept for LR, the symbolic router, the EBM, the MLP, the RF router and XGBoost, and for every executed policy.
  * Every one of the 3,543 arrays that the PR 47 and PR 48 records bind is declared with the models it carries.
  * All 242 nodes of the PR 47 run match its stream seal. The preservation audit had reached only 48 of the producer files, and none from the ten contexts that scored the fitting rows ([§9](step4a/preservation_audit.md#9-step-4b-the-pr-47-node-store-and-the-known-gaps)).
  * All 50 scoring requests replay in full from the stored producers.
* **Dependency map.** For each model and architecture it lists what an ablation drops, recomputes and may reuse. It also names what a removal leaves behind: design choices made with another model's predictions, and features that several models share.
* **GLASS contribution variant: closed, zero of five refits.** The probability-based result stands.
  * On the 32,033 outer rows the error totals are close to what the calibrated EBM probability implies: 4,729 against 4,713.4 among issued positives, and 624 against 593.4 among issued negatives. None of the 36 axis tests passes, so the review gives no error pattern to act on. Those tests are marginal: they do not show that combinations of features hold no complementary information ([what each kind of evidence shows](step4b_model_evidence.md#54-five-different-statements)).
  * EBM interaction terms exist for one of the fifteen producers, so they could not support a rule.
* **Additive traces.** The LR and EBM main-effect traces are verified on every row of the 25 requests the GLASS decision stages read. They describe fitted scores. They do not show that a model or a feature adds value.
* **Phase 3 handoff.** The registered endpoint is defined for R-1, OPAQUE-B0 and OPAQUE-A0. R-1 has no reserved budget. The points to decide before any fit are [listed](step4b_model_evidence.md#10-phase-3-handoff).
* **Fix.** `research_logs/.gitattributes` now also protects the refinement ledger's records from line-ending conversion. Without it, a Windows checkout of Commit 4 would have broken their sidecars.
* **Commands.** `pr48_step4b.ps1` (outside the repository) runs check, apply, test, dependencies, store, replay, errors, policies, audit, document and package, and resumes after an interruption.

## Commit 5 — Operating policies

**Zero estimator fits, no new cut, rule or policy, and no newly released label.** Both correction cycles closed in Commit 4, so no refinement was left to run. [Operating policies](step5_operating_policies.md) holds every number; it is rendered from one write-once record, [`c5_20261225_225958/operating_policies.json`](c5_20261225_225958/operating_policies.json), computed from the sealed stores on the Windows research machine, the only one that holds them.

* **No policy qualifies, and the corrected PR 47 reference stays in both arms.** The dispositions decided in Commits 2–4 are unchanged.
* **Phase 3 designation** (`retention.designation`; decided by the repository owner on 2026-12-24, before any Phase 3 economic scenario):
  * OPAQUE: the reference, OPAQUE-B0 and OPAQUE-A0. Both are near-feasible, meet the recall floor and offer different trade-offs. Neither qualified, and neither is shown to be better than the reference. Failing the predictive criteria does not establish economic inferiority, which is why they are kept.
  * **OPAQUE-A0 carries an inherited exposure:** PR 37 tuned its forest profile on all training rows, the outer rows included. Part of its result may come from that.
  * GLASS: the reference only. Amendment 1.2.0 leaves R-1 undesignated, and the other GLASS policies have a fold without a lock. Phase 3 can add R-1 by its own registration.
* **What the record adds:**
  * retention labels, with paired intervals on the five registered axes for the three locked policies;
  * the matched points left open since Commit 2, by the rule below;
  * the feasible frontiers, the Mantel-Haenszel error enrichment and exact intervals of the pooled shares;
  * the full-coverage calls, the kept reference and the recall each policy gives up, beside every policy;
  * per-fold locks, cuts, rules and support;
  * every fit attempt, forest, booster and CBC phase against the registered ceiling of its iteration. Optuna was not used.
* **Matched-point rule (descriptive).** The policy stays at its own locked point, and only the comparator is read along its curve.
  * Precision at matched effective recall uses the comparator's smallest set of positive calls that finds as many subscribers.
  * Effective recall at matched precision uses its largest recall at the policy's precision.
  * NPV at matched negative issuance uses its smallest set of negative calls with as many rows.
  * The first two are PR 47's `selective5b.selective.best_at` applied to one issued class. Ties stay whole, nothing is interpolated, and an unreachable target is unavailable. The comparator's sets are chosen on outer rows, which flatters the comparator, and none becomes a policy.
* **Reading GLASS beside OPAQUE.** Equal opportunity to perform is more important than identical configuration. That is an interpretation, not a criterion ([limits](step5_operating_policies.md#12-reading-glass-beside-opaque)).
  * Different architectures may work at different thresholds and settings. Objectives are matched, thresholds are not.
  * The chance to select must be comparable: the same rows, the same lock rule, registered ceilings, and choices made on fitting rows only.
  * The arms worked under comparable rules with unequal effort, and some inherited settings were not chosen on fitting rows alone. Neither architecture's ceiling is established.
  * Predictive qualification and business utility are different questions. Phase 3 answers the second.
* **Store backup.** `python -m selective_cascade.closeout backup` makes the second copy that `preservation.manifest` asks for ([preservation audit, §10](step4a/preservation_audit.md#10-commit-5-the-second-copy)).
* **Code.** `selective_cascade/closeout/` is a new subpackage. No sealed file, PR 47 code root or earlier record changed.
* **What the record authenticates.** Each conclusion is derived from the policy's own committed records, read through the verified registry chain and refinement ledger. A missing or contradictory one stops the record. Every array must describe the same rows, folds and labels. Every field of R-1's committed coverage contrast is recomputed, the five fold benefits included.
* **Reproducing it.**
  * **Any clone:** `python -m pytest selective_cascade/closeout` from `prototype/bank_pipeline` checks the calculations, the conclusions and the charges against the committed records.
  * **The research machine:** `python -m selective_cascade.closeout run` recomputes the record from the stores and compares it. `pr48_commit5_r3.ps1` (outside the repository) runs everything: check, apply, originals, backup, test, run, report, confirm, audit and package.
  * **Resuming.** A finished stage is kept only while what it read and what it wrote are unchanged; otherwise it runs again with every stage that relies on it.
  * **The audit.** An audit that completes with exceptions is recorded with them. One that fails, or whose output is stale or incomplete, is not a completed stage.
  * **The module's commands** are `run`, `report`, `backup-plan`, `backup`, `backup-check`, `inventory` and `audit-check`.

## Commit 6 — Final validation and handoff

**Zero estimator fits, no new policy, no released label and no test-side comparison.** [Final validation](step6_final_validation.md) holds the numbers and the tables. It is rendered from the records of one Windows run, `c6_<run>/`: `end_to_end_replay.json`, `final_validation.json` and `exit_matrix.json`.

**What verifies it.** The run writes `exit_matrix.json` only if every exit requirement holds. Until that file is in this folder, this section describes an implementation, not a verified result.

**Two verdicts.** The exit matrix is the research record. It cannot hold the tests and the audit of itself, so the run's `final_validation_summary.json` gives the final acceptance: the recorded matrix closes, the tests of the written records passed, and the audit that covers them is clean. The script then checks the evidence package.

* **Decision.** The corrected PR 47 cascade stays selected in GLASS and in OPAQUE. No selective architecture met the registered criteria, so none replaces it.
* **Full training: nothing to train.** The registered procedure applies to qualifying architectures, and there are none. No fit was run to fill the slot, and no PR 48 artifact covers the full population.
* **Replay.** It starts at the tracked CSV for the corrected cascade and for the six scored PR 48 policies, and ends at every recorded call and abstention.
  * It rebuilds the rows, folds, labels and as-of features, scores them with the stored PR 47 producers and recomputes the calibrated probabilities, routes and Stage 4 outputs.
  * It derives each PR 48 lock again from the fitting rows and compares every outer action, reason, count and cut with the committed record, for all six scored policies, the native cascades, the Step 5B policies, the kept references and C_ref. G-2 has no actions: it was never scored.
  * It also reloads the two frozen PR 47 bundles and scores their fixtures.
  * **Each producer has its own fitting reference.** Every corrected producer builds its as-of features from a stored set of training rows. For the logistic regression, both routers and both Stage 3 models that set is the fold's whole pool. For the MLP it leaves out the rows it stops early on, so their labels never reach its features. The replay rebuilds both sets from the CSV and the registered split, and compares them with the stored producers and with the digests PR 47 recorded.
  * **Values decide, storage types do not.** The stored route column is text in a table (`object`), and the inference returns it as fixed-width text (`<U9`). Equal text passes and the two types are reported. Different text, a missing value on one side only, or anything that is not text does not pass. Scores keep PR 47's tolerance of 1e-9; features, histories, fallback flags and the native cut must be equal.
  * **A stopped replay keeps what it found.** `replay_progress.jsonl` gets one line per fold, table, reference and policy before the next one starts. A difference is given with its boundary, column, types, shapes, number of rows, largest difference, tolerance and example rows.
  * **Raw-input fidelity is not shown for the standalone comparators.** PR 47 stored their raw scores, not their fitted models, so R2 and C_std are replayed from the archived scores onward. The record's `scope` states for each path where it starts.
  * **Membership, not only a count.** The rows have to be the registered training population by row id. The CSV holds the test rows too. As in PR 47, their labels only take part in redrawing the split, and none is scored.
* **Metrics completed.** Every executed policy has the same prediction and abstention metrics on the same 32,033 rows, negative results included. Values that Step 4A left out and committed counts determine are computed; a value that cannot be defined says why.
* **Reading the tables.** An advantage on one axis is not qualification. OPAQUE-B0 and OPAQUE-A0 stay available to Phase 3 because failing a predictive criterion does not show that a policy is economically worse. Nothing here assesses utility or readiness for deployment.
* **Downstream comparisons.** [Comparison amendment 1.2.0](comparison_amendment_v1_2.json) names the PR 46, PR 47 and PR 48 systems, their roles, populations, margins and multiplicity for test rows. It amends the [PR 45 comparison specification](../pr45/stage4_comparison_v1.json) as amended by [1.1.0](../pr46/comparison_amendment_v1_1.json). The [decision-contract amendment](decision_contract_amendment_v1_2.json) with the same number is another document and covers R-1. PR 51 executes the comparisons, `contrasts.pr49` included. The repository holds no record of a test-side comparison of a PR 46, PR 47 or PR 48 system. That is a scan of its records, not a statement about work elsewhere.
* **Notebook.** [final_evidence.ipynb](final_evidence.ipynb) reads the committed records and fits nothing. The tracked file holds no outputs; the run executes it in two clean kernels and requires the same result from both.
* **Backup and audit.** The backup of Commit 5 is extended by whatever Git ignores since then, and its manifest is compared with the Commit 5 one. The preservation audit runs again after the last record ([preservation audit, §11](step4a/preservation_audit.md#11-commit-6-the-last-check)).
* **Regression.** `completion/regression.py` defines the required suites. Each runs in its own process and keeps the list of tests it collected, so a test without an outcome is found. A test that ran twice counts once: a failure anywhere is a failure, and otherwise a pass anywhere is a pass.
* **Two historical tests are not green, at Commit 5 or now.** Neither touches a result, and PR 50 owns both corrections. The run repeats them at the unmodified Commit 5 tree and reports them apart from the regression.
  * `test_the_repository_manifest_lists_every_tracked_notebook` allows two notebooks without an accepted execution, and PR 48 has two more. Both are now listed in `accepted_executions.json`, which the packaging tool needs. PR 47's identity check pins every file under `tests/`, so the test cannot change here. `completion/test_packaging.py` checks the manifest and the tool instead.
  * `test_explicit_none_arguments_equal_the_historical_call` passes in its own process and fails after `test_step3b_recovery.py`. That file's fixture removes PR 47's recovery hook before the monkeypatch that saved it is undone, so the hook stays. It adds a fingerprint to each router report and changes no selection.
* **PR 48 closing does not complete Phase 2.** PR 49 finishes the notebooks and the developer configuration; PR 50 owns the completion gate.
* **Code.** `selective_cascade/completion/` is a new subpackage. In `closeout/`, only the inventory changed: it now leaves out the outputs of Commit 6, as it did those of Commit 5. No sealed file, PR 47 code root or earlier record changed.

### Reproducing PR 48

From `prototype/bank_pipeline`, with the repository's Python 3.14.3 environment.

**In any clone** (nothing here needs the stores):

| Command | Checks |
|---|---|
| `python -m selective_cascade --check` | the decision contract, its parents and the PR 47 reference numbers it cites |
| `python -m selective_cascade.registry --verify` | the 21 registry records and the files they seal |
| `python -m selective_cascade.corrections.refinement status` | the refinement ledger |
| `python -m selective_cascade.completion comparison` | comparison amendment 1.2.0 against 1.0.0, 1.1.0 and the records it cites |
| `python -m pytest selective_cascade` | the implementation. Tests that need a store or symbolic links skip and say so |
| `python -m selective_cascade.completion suite NAME --out DIR` | one suite of the regression, with its inventory. Without the stores, the suites that need them say which checks are missing |
| `python -m selective_cascade.completion diagnose --out DIR` | both historical test failures, at Commit 5 and now |
| `python -m selective_cascade.completion notebook --out DIR` | the notebook, executed twice in clean kernels |
| `python -m selective_cascade.completion report` | writes the final report again from the records |

**On the research machine** (needs the Git-ignored PR 47 and PR 48 stores):

| Command | Checks |
|---|---|
| `python -m selective_cascade.registry --verify --arrays` and `python -m selective_cascade.corrections.refinement verify` | the row-level arrays too |
| `python -m selective_cascade.model_evidence replay --out DIR` | all 50 scoring requests, fitting rows included |
| `python -m selective_cascade.completion replay --fitting DIR/replay.json --out FILE` | the corrected cascade and the PR 48 policies from the raw rows, the standalone comparators from archived scores. The diagnostics are written beside `FILE` as it runs |
| `python -m selective_cascade.completion reuse --from DIR --digest SHA --out NEW` | takes over the finished contexts of an earlier `model_evidence replay` if its result, code, seal and environment are unchanged; anything else is refused and the replay runs in full |
| `python -m selective_cascade.closeout run` and `python -m selective_cascade.completion run` | recompute the Commit 5 and Commit 6 records; each must answer `reproduced` |

`pr48_commit6.ps1` (outside the repository) runs all of it, with the backup, the audit, the exit matrix and the packaging, and resumes after an interruption.

**Runners of earlier commits are history.** Each expects its own base commit and stops on any other. Their commands above still work.
