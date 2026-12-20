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
