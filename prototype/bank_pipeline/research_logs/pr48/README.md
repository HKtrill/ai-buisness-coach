# PR 48 research log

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
| Ablations (Commit 4B) | Not required: ablations become required only once every other criterion is met |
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
* **Commit 4B ablations.** Not required for GLASS-A0.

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
