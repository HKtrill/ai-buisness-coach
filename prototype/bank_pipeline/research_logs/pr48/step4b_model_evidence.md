# PR 48 Commit 4, Step 4B — model evidence: preservation, dependencies and the GLASS contribution traces

**Status: complete, with zero estimator fits.** Both Step 4B requirements are closed. The numbers of the Windows run are in the [verification record](step4b_verification.md). This page holds the method, the findings and the Phase 3 handoff. [Back to the PR 48 log](README.md#commit-4-step-4b--model-evidence)

Nothing here removes a model, opens a branch or shows that a component adds predictive value. That needs the Phase 3 ablations.

* [1. Summary](#1-summary)
* [2. What is preserved](#2-what-is-preserved)
* [3. Dependency map](#3-dependency-map)
* [4. GLASS: do the errors call for a contribution-based change?](#4-glass-do-the-errors-call-for-a-contribution-based-change)
* [5. The GLASS contribution traces](#5-the-glass-contribution-traces)
* [6. Gaps and limitations](#6-gaps-and-limitations)
* [7. Cost](#7-cost)
* [8. Utilities](#8-utilities)
* [9. Audit](#9-audit)
* [10. Phase 3 handoff](#10-phase-3-handoff)

## 1. Summary

| Requirement | Outcome |
|---|---|
| Preserve what each model-removal ablation needs | **Preserved and verified.** Each of the 3,543 arrays that the PR 47 and PR 48 records bind is declared with the models it carries. All 242 nodes of the PR 47 run match its stream seal. All 50 scoring requests (158,956 rows per arm) were replayed in full from the stored producers. |
| GLASS contribution-based change | **Closed with zero of five refits.** The error totals are close to what the calibrated EBM probability implies, and no single feature axis or registered pair shows a leftover pattern. So the review gives no error pattern to act on. It does not show that combinations of features hold no complementary information. EBM interaction terms exist for one of the fifteen producers, so they could not support a rule. The probability-based result stands. |
| LR and EBM additive traces | **Verified for later use**, for every row of the 25 requests that the GLASS decision stages read. |

## 2. What is preserved

### 2.1 Upstream models

Each fitting-side row was scored by a producer that never saw its block (the ten `pair_i_j` contexts). Each outer row was scored by the producer fitted on the other four blocks (the five `outer_k` contexts). Both arms cover 126,923 fitting-side rows over the five folds and the 32,033 common outer rows.

| Model | Evidence kept, fitting side and outer | Meaning of the scores | Outer rows only |
|---|---|---|---|
| LR (GLASS Stage 1) | probability, flag | Sigmoid-calibrated probability. Flag: probability at or above the stage's F2 cut. | features |
| MLP (OPAQUE Stage 1) | probability, flag | As LR. | features |
| Symbolic router (GLASS Stage 2) | route (`pass1`, `pass2`, `uncertain`), prediction, confidence, score, base rate | Confidence: the precision of the rule that fired. Score: that precision blended with the base rate; it is not calibrated. | features (bins), rule that fired |
| RF router (OPAQUE Stage 2) | the same columns | Confidence: the fitted value of the row's band. | features (bins), both pass probabilities |
| EBM (GLASS Stage 3) | raw score, calibrated value, flag, margin | Raw: class-balanced score, a ranking only. Calibrated: an isotonic map fitted per producer. The flag and the margin use the raw score. | features, 13 additive terms |
| XGBoost (OPAQUE Stage 3) | the same columns | As the EBM. | features |

* **Where.** `pr47/c3_20261211_013655/step3b_streams.npz` (1,038 arrays), with row ids in order, the refused rows, each pool's out-of-fold streams and the router's cross-fit routes. The outer-only columns are in `pr47/c4_20261213_173854/step4b_local/outer.npz`.
* **Models.** Each arm has 16 fitted producers of each stage: the 15 contexts and the full fit. They are in the PR 47 node store, 17 nodes of it under `recovery/`.
* **Contracts.** `stage1-features` 3.0.0 (three features), the 29 router bins of the eight Stage 2 sources, and `stage3-features` 2.0.0 (the 13 ordered `jed_alone` columns, without `decay_x_density`).

### 2.2 Decision stages and references

| System | Role | Decision evidence per row | Selection evidence and models |
|---|---|---|---|
| Corrected four-stage cascades (PR 47) | C_ref of each arm: near-feasible comparators | Fitting: inner out-of-fold calls, scores and reliability. Outer: calls, confidence, the formula's voter terms (GLASS) or the six Meta inputs (OPAQUE). | `step4a_locks.json`, `step4a_models.joblib`, the frozen Step 4B artifacts |
| Standalone LR, EBM, MLP and XGBoost (PR 47 Step 5A), on original and engineered features | Comparators. The engineered XGBoost is the C_std of OPAQUE (near-feasible). GLASS has no C_std. | Fitting: inner out-of-fold scores. Outer: scores, probabilities, calls and review flags. C_std's calls and confidence are also in records 5 and 8. | the Step 5A locks and archives |
| GLASS-A0 | Reference selective architecture; infeasible in fold 3 | Fitting: issue path of the rows the filter leaves. Outer: three nested actions, path, reason, every rule hit of both passes, the first rule that fired, predicate and router bits. | cuts, tercile edges and rules in `a0_locks.json`; serving copies |
| G-1, G-2, R-1 | Corrections (`infeasible_S2`, `no_op_S3`) and the scored diagnostic | As GLASS-A0. G-2 was never scored on outer rows. | also every candidate rule with its gate outcomes |
| OPAQUE-B0 | Locked; not qualified | Both heads' scores and eligibility, the joint state, action and reason. | both heads of every fold |
| OPAQUE-A0, A0-L | Locked, and `infeasible_S2`; neither qualified | Both passes' probabilities, path, action and reason. | the forests; A0-L also every band it swept |
| GLASS-B, OPAQUE-C and the feature-conditioned variants | Never opened (records 10–12) | — | the screens' rows, calls and bands |

### 2.3 Populations, partitions, opportunities and constraints

| Item | Where it is fixed |
|---|---|
| Row ids and order | `rows` in every archive; the population identity in the stream seal; the CSV digest |
| Outer folds and fitting blocks | the seal's `sites`: four fitting requests and one outer request per fold and arm |
| Inner plans | Stage 4: `inner.digest` in `step4a_locks.json` (3 stratified folds, seed 42). GLASS arbiter: the fit receipts (`inner_feature_pathway`, `train_label_fingerprint`). OPAQUE-A0: 5 out-of-fold and 5 eligibility folds in its fit receipts |
| Opportunities | one configuration per prototype and correction, with the solver and time ceilings of each registration |
| Constraints | the floors and margins of the decision contract; each registration's rule and band gates |
| Operating policies | the fold locks and their nested candidate order |
| Comparators | records 3, 5 and 8, with the comparator curves of `c2_20261220_004101` |

### 2.4 How it was verified

* **Declarations.** `dependencies` reads every PR 47 and PR 48 record that Git sees; 147 of them bind arrays. It refuses a record that is not declared, an array with no declaration or with two, and a declaration that covers no array. It also checks that the declared inputs are the columns the implementations read.
* **PR 47 node store.** `store` checks every node's receipt against the digest the stream seal binds, then every output file against its receipt. This closes a gap: the preservation audit never reads ignored files, PR 47's node receipts are ignored, and the tracked records name only 48 of the producer files, none of them from the ten contexts that scored the fitting rows ([preservation audit, §9](step4a/preservation_audit.md#9-step-4b-the-pr-47-node-store-and-the-known-gaps)).
* **Full replays.** `replay` scores every row of the 50 requests again. The seal itself had rescored at most 200 rows per request.
* **Policies.** The existing `--verify` commands of GLASS-A0 and OPAQUE rebuild their locks, outer actions and evaluations from the stored receipts. The registry and the refinement ledger verify the sealed arrays of G-1, A0-L and R-1.
* **Everything the tracked records bind**: preservation audit revision 3.

## 3. Dependency map

The machine-readable map is `python -m selective_cascade.model_evidence dependencies --out FILE`.

### 3.1 Which columns reveal a model

An ablation drops every column that carries the removed model, so no proxy of it stays (`traces.ablation_columns`).

| Decision stage | Inputs | LR or MLP is carried by | EBM or XGBoost is carried by | PR 47 router |
|---|---:|---|---|---|
| GLASS filter and symbolic arbiter | 38 | `lr_vote`, `lrprob_low/mid/high`, `disagree` | the certainty filter, `ebmprob_low/mid/high`, `disagree` | not read |
| OPAQUE-B0 heads | 2 | `stage1_proba` | `stage3_proba` | not read |
| OPAQUE-A0 forests | 50 | `mlp_gt_b1` … `b9`, `mlp_vote`, `disagree` | `xgb_gt_b1` … `b9`, `xgb_vote`, `disagree` | not read |
| Corrected GLASS formula (C_ref) | 5 | `stage1_proba` | `stage3_proba` | route, score, base rate |
| Corrected OPAQUE Meta (C_ref) | 6 | `stage1_proba` | `stage3_proba` | score and the three route flags |

The 29 router bins are functions of a row's features and its pool's history. They carry no model.

Some carriers are easy to miss:

* **The rows of a GLASS fit node.** They are the rows the EBM filter leaves, so their membership already carries the EBM.
* **Paths, reasons, rule hits and predicate bits.** They carry both models.
* **PR 47's matched controls.** The Stage 3-only control, the score-only fusion and the single-model controls of Step 5B have cuts matched to the four-stage reference's fitting recall. Their scores carry one model, but their decisions carry all three voters.
* **The standalone models.** They are separate fits of the same families, so each is declared as a proxy of its family. They are comparators, never candidate inputs.

### 3.2 What removing a model requires, per outer fold

| Decision stage | Removed | Dropped | Recomputed | Reused as stored |
|---|---|---|---|---|
| GLASS arbiter | LR | LR scores and tercile edges | score predicates, the ranking forests that order the rule search, Pass 1, the Pass 2 population (five inner Pass 1 fits), Pass 2, fold lock, outer actions | EBM scores and edges, the certainty filter, the remainder, the inner plan, the bins |
| GLASS arbiter | EBM | EBM scores and edges, the certainty filter | everything after the filter: the remainder, the inner plan, label-excluded bins, LR edges, then the same list as above | LR scores, router bins |
| OPAQUE-B0 | MLP or XGBoost | its scores | both heads (6 inner and 2 deployment boosters), the joint lock, outer actions | the other scores, the inner plan, the head parameters |
| OPAQUE-A0 | MLP or XGBoost | its scores and band edges | score predicates, 37 forests, the Pass 2 population, fold lock, outer actions | the other scores and edges, the partitions, the bins |
| Corrected references | any of the three | its columns | voter weights (GLASS) or the 12-proposal search and refit (OPAQUE, 37 boosters), confidence cuts, outer actions | the other two models' streams, the inner plan |

* **Training-time guidance is included.** The GLASS rule search is ordered by forests trained on the same predicates, so they are refitted too.
* **Column sampling changes.** The forests try a fixed share (0.3999) of the columns at each split. Removing a model lowers the number tried: 19 to 15 for OPAQUE-A0, 14 to 12 (LR) or 13 (EBM) for the GLASS ranking forests. The registered comparison keeps the share.
* **Removing a decision component needs no refit.** The nested candidates are stored: `action.filter` is GLASS without the symbolic arbiter, and `action.filter+pass1` is GLASS without Pass 2. The OPAQUE policies store each head and each pass alone.

### 3.3 Influence that removing a model does not remove

Some objects were *selected* with another model's predictions, although they never read them as inputs.

| Object | Selected with | Realized | What would remove it |
|---|---|---|---|
| EBM interaction design of each producer | LR flags and router abstentions | `zero` in 14 of 15 contexts; `fixed_two` in `pair_2_3`, which scored 12,809 fitting rows (one block of folds 2 and 3) | Decide the design without them. The locks keep the out-of-fold streams of all three designs, so deciding costs no fit. Each design that changes costs one EBM fit |
| XGBoost weighting of each producer | MLP flags and router abstentions | `balanced`, the default, in all 15 contexts | Nothing to refit while the default is kept |
| OPAQUE-B0 head parameters | MLP, XGBoost and router (the PR 47 Meta winners) | proposals 6, 4, 4, 4, 1 | Hold them fixed and disclose it. A new selection costs 180 boosters, beyond the reserve of 120 |
| Configurations of G-1, G-2, R-1 and A0-L | the full candidate's results | registered values | Keep them for both sides and disclose that they were chosen for the full candidate, or give the reduced candidate the same fitting-side search |

### 3.4 Information the models share

Removing a model removes its predictions, not the information it read.

* LR's weekday × month rate and the EBM's `dow_month_encoded_past` are the same number on every outer row.
* Seven of the eight Stage 2 sources are also EBM and XGBoost inputs. They reach the arbiter through the router bins whether or not Stage 3 is removed.

An ablation therefore measures what a model adds beyond that shared information.

## 4. GLASS: do the errors call for a contribution-based change?

The roadmap starts GLASS with authenticated probabilities, and opens a contribution-based change only if the error pattern supports one. The review looks for such a pattern.

**Method.** The sealed calibrated EBM probability implies how many errors each group of issued rows should contain. The review compares that number with the observed errors on the 32,033 outer rows: by issued class and fold, along both scores, by issue path, and along every additive term's own feature. Zero fits. The labels are the ones the Commit 2 and 3 evaluations already used.

**Result for GLASS-A0.** In total, and along either score alone, the errors are close to the number the probability implies.

| Issued class | Rows | Observed errors | Expected | Ratio | z | Folds above expectation |
|---|---:|---:|---:|---:|---:|---:|
| Positive | 7,153 | 4,729 | 4,713.4 | 1.003 | +0.42 | 3 of 5 |
| Negative | 14,911 | 624 | 593.4 | 1.052 | +1.29 | 4 of 5 |

Along each score, in five equal-count groups inside every fold, from the lowest scores up (observed / expected errors):

| Score | Issued class | Group 1 | Group 2 | Group 3 | Group 4 | Group 5 |
|---|---|---:|---:|---:|---:|---:|
| EBM probability | Positive | 1,100 / 1,108.0 | 981 / 992.0 | 918 / 894.7 | 940 / 939.1 | 790 / 779.6 |
| EBM probability | Negative | 34 / 34.9 | 95 / 91.1 | 92 / 89.8 | 158 / 134.2 | 245 / 243.4 |
| LR probability | Positive | 1,040 / 1,053.1 | 1,166 / 1,133.1 | 935 / 921.9 | 889 / 904.1 | 699 / 701.2 |
| LR probability | Negative | 96 / 94.2 | 96 / 111.7 | 131 / 120.7 | 138 / 125.5 | 163 / 141.2 |

Subscribers by issue path:

| Path | Rows | Observed subscribers | Expected | z |
|---|---:|---:|---:|---:|
| Filter, positive | 7,153 | 2,424 | 2,439.6 | −0.42 |
| Filter, negative | 14,278 | 589 | 551.6 | +1.63 |
| Pass 1 (GLASS-A0) | 633 | 35 | 41.8 | −1.09 |
| Abstained | 9,969 | 649 | 679.5 | −1.21 |
| Pass 1 (R-1) | 752 | 41 | 51.2 | −1.48 |
| Pass 2 (R-1) | 80 | 8 | 5.9 | +0.88 |

**Along the contribution axes.** Every additive term is a function of one feature, or of two for an interaction. The review looks for leftover error along each of those axes. It tests 18 axes (three LR features, 13 EBM features, two registered EBM pairs) in both issued classes. That is 36 tests at 0.05 / 36 = 0.0014, and an axis must also depart in the same direction in at least four folds. **None passes.** The smallest p-value is 0.0104 (LR `cellular_downturn` among issued positives: 768 errors against 733.3 expected in 1,020 rows).

**What this does not show.** These are marginal checks.

* Agreement within a group means that the group's error count is about right. It does not mean that nothing further separates the errors from the correct calls inside the group.
* Two or more features together can mark an error-prone region that leaves each feature's own axis balanced. The review would miss it. Only the two registered EBM pairs were examined jointly, on a coarse three-by-three grid.
* An axis that does not pass is an axis without a detected departure, not one shown to have none.

So the absence of significant residual patterns along individual axes does not establish that combinations of features contain no complementary predictive information.

**How to read this.** The review is descriptive. Its reading rule was written after an exploratory look at the same rows, so it is not a registered test. It opens nothing. A rule could only be learned on fitting rows, and there the registered screens (records 10–12) and the EBM-reference band diagnostic were already negative.

**One pattern for later.** Among the filter's negatives, the 300 rows where LR votes positive hold 22 subscribers against 13.0 expected (z +2.53, above expectation in all five folds). It is a future hypothesis, not a finding: it was noticed after the fact among several strata, without a multiplicity correction, on 22 subscribers in development rows whose labels were already exposed. Testing it needs a rule fixed on fitting rows and scored on rows that did not suggest it. It is a signal in LR's vote, which is probability-level evidence, not a decomposition.

**Disposition: the contribution variant is closed, and the probability-based result is retained.**

1. The review found no error pattern that supports a contribution-based change, which is the roadmap's condition for opening one.
2. The fitting-side screens and the band diagnostic gave no rule to learn.
3. Interaction terms lack coverage. They exist for the producer of `pair_2_3` only, and for no outer producer, so no fold could both learn and apply a rule on them.
4. Giving every producer the interaction design would take 14 EBM refits. The allowance is five, once, and only for a complete lineage. None was used.
5. Both arms' correction cycles are closed, so no GLASS change could be registered in Step 4B.

The closure rests on the current evidence and lineage. It is not a finding that contributions, or combinations of features, have no value.

PR 53 keeps the broader numerical sensitivity work.

## 5. The GLASS contribution traces

The traces reuse PR 47's 15 fitted LR stages and 15 fitted EBM producers under the corrected `jed_alone` contract. PR 47 stored the EBM terms and both models' features for the outer rows only. It stored no LR terms and nothing for the fitting rows, so those are rebuilt. Traces from before PR 47 belong to other feature contracts and are not used.

### 5.1 Reconstruction

Every quantity comes from the row's own engineered features and the producer that scored it.

* **LR.** With the stage's scaler (mean *m*, scale *s*), coefficients *w* and intercept *b*₀:
  * contribution *c*ⱼ = *w*ⱼ (*x*ⱼ − *m*ⱼ) / *s*ⱼ, and score *S* = *b*₀ + Σ *c*ⱼ, the model's decision function;
  * probability = expit(−(*A* *S* + *B*)), with the stage's sigmoid parameters *A* and *B*.
  * So logit(probability) = −(*A* *b*₀ + *B*) + Σ (−*A*) *c*ⱼ. The decomposition stays additive on the calibrated log-odds.
* **EBM.** Score *S* = intercept + Σ term(*x*), the model's decision function, with 13 main effects and the producer's own interactions.
  * raw score = expit(*S*);
  * calibrated value = isotonic map of the raw score. The map is monotone but not additive.

**Score domains.** The certainty filter and the terciles read the *calibrated* EBM value. The EBM contributions explain the *raw* score only. Producers also differ in intercept and map, so a contribution learned on one block's scale is not automatically on another's. The verification record lists the intercepts.

### 5.2 Checks

| Check, on every row | Tolerance |
|---|---|
| Feature names and order equal the corrected contract's | exact |
| The training-row and serving feature frames are the same | exact |
| Additive score = the model's decision function on the same input | 1e-9 (`stage3.TRACE_TOLERANCE`) |
| Rebuilt LR probability and EBM raw score = the sealed stream | 1e-9 (`streams.TOLERANCE`) |
| Flags follow from the rebuilt scores | exact away from the cut |
| Cuts and row blocks equal the seal's; the fitted terms are the locked design's | exact |

* **Mismatches.** One row beyond a tolerance fails its request, and the row ids are listed. A failed request's traces are not used, and nothing is substituted for them.
* **The calibrated EBM value** rebuilt from the additive score is reported apart and decides nothing. An isotonic step can turn a last-bit difference into a visible one. The sealed value stays the value of record.
* **Outer rows.** The rebuilt terms and features must also equal those PR 47 Step 4B stored, within 1e-9.

### 5.3 Coverage

* **Main effects: complete.** Each fold's decision stage reads four fitting requests and one outer request. All 25 requests, from 15 producers, have the same 13 EBM terms and three LR terms. No refit was needed.
* **Interactions: not covered** (§4).

Errors, distributions, mismatch counts and affected rows are in the [verification record](step4b_verification.md#glass-additive-traces). The rebuilt arrays stay with the run's evidence, outside the repository, bound by SHA-256.

### 5.4 Five different statements

| Statement | What it rests on | Status |
|---|---|---|
| **Numerical reconstruction fidelity**: the feature terms add up to the fitted score | the rebuilt terms against the sealed scores (§5.2) | verified for LR and the EBM's main effects. It says how a score is composed, not whether it is right |
| **Individual feature-axis residuals**: whether errors depart from the EBM probability along one feature | the marginal tests of §4, on outer development rows | no axis passes. Descriptive; it says nothing about combinations |
| **Joint feature interactions**: whether several features together separate errors that the scores do not | two registered EBM pairs on a coarse grid (§4), and the registered fitting-side screens (records 10–12) | no tested pair or registered region passes. Every other combination is **untested and open** |
| **Stage-level contribution**: which rows a component issued, and how they turned out | stored actions and traces | recorded and descriptive; for example R-1's Pass 2: 80 outer calls, 8 subscribers |
| **Incremental predictive value**: what a model adds when everything else is refitted without it | the `A_model` ablation | **not established**; Phase 3 |

None of the first four implies the fifth.

The corrected GLASS reference has one related result. In PR 47, a model that added voter evidence to the EBM score was *comparable* to the score alone: benefit −0.0001 in AP (interval −0.0008 to 0.0007) and +0.0012 in loss (−0.0002 to 0.0025). It concerns the four-stage reference, not a selective candidate.

## 6. Gaps and limitations

| Evidence | State | Disposition |
|---|---|---|
| LR and EBM terms on fitting rows | PR 47 did not store them | **Closed.** Rebuilt with zero fits (§5) |
| GLASS-A0's rejected candidates | not stored in Commit 2 | **Closed by reconstruction.** Pass 1: G-2 recorded the same pools, since its Pass 1 selection reports are identical in all five folds. Pass 2: `stage2_dev.replay_pass2(fold, "glass_a0")` rebuilds the 100 candidates of each fold with zero fits. None is eligible, as recorded. In folds 2–4 they are exactly the pools G-1 stored |
| Installed package list | 12 packages recorded | **Closed.** The Step 4B run saves the full list with its evidence |
| The rule that fired (PR 47 symbolic router) and the RF pass probabilities, on fitting rows | not stored; routes and confidences are | Reconstructible with zero fits from the stored routers |
| GLASS-A0's rule membership on fitting rows | not stored; paths are | Reconstructible with zero fits from its serving copies |
| EBM interaction terms for 14 producers | never fitted | Not pursued (§4) |
| Calibrated probabilities of the corrected cascades | need a calibration fit | Open. Phase 3 can fit it on the preserved fitting-side scores |
| Contact period of each row | the CSV holds month and weekday only | Kept as before: the CSV digest, the row ids and PR 42's period mapping |
| Second copy of the PR 47 and PR 48 stores | outside this run's reach | Open at Step 4B; Commit 5 adds the command that makes it ([preservation audit, §10](step4a/preservation_audit.md#10-commit-5-the-second-copy)) |

**Limits of the map.**

* It covers this repository's records. Hyperparameters, bins and router profiles fixed before PR 47 came from earlier work on the same data, and an ablation keeps them.
* It names what carries a model. It does not measure how much a model matters.
* The error review uses development rows. Earlier evaluations had already used them.

## 7. Cost

* **Estimator, solver and calibration fits: 0.** The replays ran under PR 47's fit counter, and any fit would have failed the run.
* EBM refit allowance: 0 of 5 used. The ablation reserves of the contract are unspent.
* No correction iteration was used, no configuration was tried and no new outer label was released.
* Replay time is in the verification record.

## 8. Utilities

`selective_cascade/model_evidence/` is a new subpackage, because the registered isolation test lists the top-level modules. No sealed file changed. Outside the subpackage and the documentation, only `research_logs/.gitattributes` changed (§9).

| Module | Responsibility |
|---|---|
| `dependencies.py` | the declarations, the per-fold objects, and what each removal drops, recomputes and reuses |
| `replay.py` | the PR 47 node store against its seal; full replays of the scoring requests |
| `contributions.py` | the additive traces, their checks and the coverage |
| `error_review.py` | the GLASS error review |
| `report.py` | the verification record |

It reuses PR 47's own readers, scoring path and comparison (`streams`, `recovery`, `store`) and the sealed evidence schemas of `selective_cascade.traces`.

```
python -m selective_cascade.model_evidence dependencies --out FILE
python -m selective_cascade.model_evidence store --out FILE
python -m selective_cascade.model_evidence replay --out DIR
python -m selective_cascade.model_evidence errors --out FILE --traces DIR
python -m selective_cascade.model_evidence report --evidence DIR --out FILE.md
```

`replay` works one context at a time. It reuses a finished context only if the code, the seal, the environment and the stored arrays are unchanged.

## 9. Audit

* **Completeness and provenance.** Every array has one declaration (§2.4). A later record that binds arrays is refused until it is declared.
* **The declarations are tested, not only stated.** Changing one model's scores moves exactly the score predicates declared to carry it, and no trace declared free of it.
* **Leakage.** Every replayed request comes from a producer whose fitting context excludes the scored block. The replays read no label. The error review reads only labels that earlier evaluations had already used.
* **Partitions.** Each request's rows are checked against its block, and the population against the seal's identity.
* **Arithmetic.** On the outer rows, LR's sealed probabilities lie on one affine function of its three rebuilt features in every fold (largest log-odds residual 3e-14). GLASS-A0's 20 sealed outer arrays were rebuilt exactly from its lock record and R-1's stored inputs.
* **Failure handling.** An altered file, a changed row, a swapped producer, a wrong feature order, an interaction design that was never fitted and a stray fit each fail in the tests.
* **Platform.** The EBM features use an exponential whose last bit differs between numerical libraries. The review gives the same numbers under either, and comparisons across machines use a relative tolerance of 1e-9.
* **Defect found and fixed: line endings of the refinement ledger.** Its three records are verified as raw bytes, but `research_logs/.gitattributes` did not mark them `-text`. After Commit 4, a Windows checkout would have converted them and every one would have failed its own check. The rule is added, and a test now covers every record that has a sidecar. No record changed.
* **No defect was found that changes a result.** The preservation audit's blind spot (§2.4) was a gap in coverage, and it is closed.

## 10. Phase 3 handoff

**Subjects.** `A_model` compares a full candidate with the same candidate without one model. The full candidate must have a lock in every fold.

| Policy | Endpoint defined | Reserve in the contract |
|---|---|---|
| R-1 | yes | none: Phase 3 must register it. R-1's five fits took 2,356 s |
| OPAQUE-B0 | yes | 120 boosters for two configurations of 40 |
| OPAQUE-A0 | yes | 400 forests for two configurations of 185 |
| GLASS-A0 | no (fold 3) | 20 two-pass fits, 32,400 s |
| G-1, G-2, A0-L | no (folds 0, 1, 3; fold 3; fold 1) | none |

The two OPAQUE prototypes share a ceiling of 3,600 s.

**Matched** means the same rows, outer folds and blocks, the same partition rule and seed, the same registered profile, floors and solver limits, and the same number of configurations. If the population changes, the partition is redrawn by the same rule.

**To decide before any fit:**

1. **GLASS without the EBM.** The certainty filter has nothing to cut on, so the arbiter would receive every fitting row. A filter on LR instead would be another architecture.
2. **Inherited selections** (§3.3): held fixed and disclosed, or decided again.
3. **R-1's configuration** was chosen from a frontier that used both models' predicates.
4. **Outcome classes** (contract 1.0.0): a proven infeasible ablation counts as degradation. An incomplete one is inconclusive and never shows complementarity.

**Routing contrasts.** `R_route` applies to GLASS-B and OPAQUE-C, which were never opened. No executed selective policy reads the PR 47 router. The router's evidence is preserved for every row, so a later registration could use it.

**Feature-conditioned refinements.** None was opened, so no score-based counterpart is duplicated here. If one is registered, its counterpart must read the same upstream evidence, and the declared inputs of §3.1 are that list.

**Hypotheses carried forward, untested:** LR-positive rows among the filter's negatives (§4), and the region where LR and the EBM disagree ([Step 4A](step4a/correction_cycle.md#10-lrebm-disagreement-figure)).
