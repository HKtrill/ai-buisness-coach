# PR 48 Commit 6 — Final validation, selection and handoff

Rendered by `python -m selective_cascade.completion report` from [`end_to_end_replay`](c6_20261226_134034/end_to_end_replay.json), [`final_validation`](c6_20261226_134034/final_validation.json), [`exit_matrix`](c6_20261226_134034/exit_matrix.json). Zero estimator fits, no new policy, no released label. Every value is development evidence on 32,033 exposed outer rows. [Back to the PR 48 log](README.md#commit-6--final-validation-and-handoff). The Commit 5 details are in [operating policies](step5_operating_policies.md).

## 1. Outcome

* **No selective architecture improves on the corrected four-stage cascade under the registered criteria, in either arm.** The corrected references stay: `F.grid.margin@0.60x0.70` (GLASS) and `F.grid.margin@0.80x0.70` (OPAQUE).
* **Nothing qualifies for full training,** so none ran.
* **Phase 3 designation:** OPAQUE-A0 and OPAQUE-B0. R-1 is preserved, not designated.
* **Replay:** the corrected cascade and the six scored PR 48 policies are replayed from the raw rows to every recorded action. The standalone comparators are replayed from archived scores only, because PR 47 did not keep their models (section 3).

A designation or an advantage on one axis keeps a trade-off open for the economic evaluation. Neither replaces a reference, and failing these criteria does not show that a policy is worth less.

## 2. Full-training eligibility

The rule applies once per qualifying architecture, and the qualifying set is empty. So the procedure is closed: no fit ran, and nothing stands in for the missing artifact. OPAQUE-A0 and OPAQUE-B0 are designated for Phase 3, which is not a qualification, and were not trained.

| Arm | Qualifies | Full-training fits | Reserve | PR 47 bundle kept |
|---|---|---|---|---|
| GLASS | none | 0 | 5,400 s, unspent | `4ab7907cd166…` |
| OPAQUE | none | 0 | 900 s, unspent | `047f9a6b6873…` |

Requirements that do not apply:

* an artifact manifest binding decision stage, upstream parents, score contracts, locks and traces: there is no full-training artifact to bind; the development stores keep each fold's models, locks and traces.
* an operating point re-locked on the full-training population: the re-lock belongs to that fit.
* feature contracts and predicates of a feature-conditioned policy: feature-conditioned abstention was never opened.
* one full-training fit of the decision stage: only a qualifying architecture is fitted on the full-training population.
* reload and raw-input replay of a PR 48 artifact: no PR 48 artifact exists; the development scoring path is replayed from the raw rows instead, and the PR 47 artifacts are reloaded.

Four things that are easy to confuse:

* **artifact freeze:** a full-population fit bound in a manifest; it has no outer evaluation (none was made in PR 48).
* **deployment validation:** evidence on unexposed or forward-in-time rows for the exact policy; none exists for any system.
* **development scoring:** each outer block scored by models fitted on the other four; the source of every PR 48 number.
* **ordinary inference:** a reloaded artifact scoring new rows; checked here for the two PR 47 bundles on their fixture rows.

## 3. What is replayed, and from where

"Reproduced" means from the path's own starting point. Only the first two paths start at the raw rows.

| Path | Starts from | Ends at | Raw-input fidelity | Reproduced |
|---|---|---|---|---|
| corrected cascade producers | raw rows | PR 47 Stage 4 calls, the kept selective references and C_ref | **shown** | yes |
| PR 48 decisions | raw rows, through the corrected producers | actions, reasons and traces | **shown** | yes |
| standalone comparators | archived raw scores | full-coverage calls (R2) and C_std | **not shown** | yes |
| unscored policies | stored fitting-side tables | locks only: no outer action exists | does not apply | yes |
| full-training artifacts | fixture rows from the CSV | scores of the two PR 47 bundles after reload | does not apply | yes |
| deployment validation | — | — | does not apply | — |

| Link | What was scored again | Largest score difference | Result |
|---|---|---:|---|
| Raw rows | 32,033 eligible rows, 3,697 subscribers; each one a member of the registered training population of 32,950 | exact | reproduced |
| GLASS fitting and outer requests | 25 requests, 158,956 rows | 0.0e+00 | reproduced |
| GLASS producers and PR 47 Stage 4 | 32,033 outer rows, features to calls | 0.0e+00 | reproduced |
| GLASS selective policies of PR 47 | 761 locked policies, the kept reference and C_ref | exact | reproduced |
| GLASS standalone `ebm_engineered` and C_std | archived raw scores to calls; **not from raw rows** | exact | reproduced |
| GLASS full-population bundle | 160 fixture rows after reload | 0.0e+00 | reproduced |
| OPAQUE fitting and outer requests | 25 requests, 158,956 rows | 0.0e+00 | reproduced |
| OPAQUE producers and PR 47 Stage 4 | 32,033 outer rows, features to calls | 3.3e-16 | reproduced |
| OPAQUE selective policies of PR 47 | 761 locked policies, the kept reference and C_ref | exact | reproduced |
| OPAQUE standalone `xgb_engineered` and C_std | archived raw scores to calls; **not from raw rows** | exact | reproduced |
| OPAQUE full-population bundle | 160 fixture rows after reload | 0.0e+00 | reproduced |
| **GLASS-A0** | 5 locks; 7,153 positive, 14,911 negative, 9,969 abstained; reasons and traces | 0.0e+00 | reproduced |
| **G-1** | 5 locks; 7,153 positive, 14,950 negative, 9,930 abstained; reasons and traces | 0.0e+00 | reproduced |
| **G-2** | 5 locks; no outer actions exist | exact | reproduced |
| **R-1** | 5 locks; 7,233 positive, 15,030 negative, 9,770 abstained; reasons and traces | 0.0e+00 | reproduced |
| **OPAQUE-B0** | 5 locks; 4,457 positive, 21,782 negative, 5,794 abstained; reasons and traces | 0.0e+00 | reproduced |
| **OPAQUE-A0** | 5 locks; 4,503 positive, 14,464 negative, 13,066 abstained; reasons and traces | 0.0e+00 | reproduced |
| **A0-L** | 5 locks; 4,464 positive, 20,960 negative, 6,609 abstained; reasons and traces | 0.0e+00 | reproduced |

Discrete values had to be equal and scores to agree within 1e-09. Estimator fits: 0.

**What cannot be replayed**

* **G-2: outer actions.** Never scored: its locks equal GLASS-A0's in every fold (no_op_S3), so the registered workflow stopped before outer scoring. Population: none. Evidence instead: its five locks are re-derived here and equal the Commit 2 locks. Consequence: none: its decision function is GLASS-A0's, which is replayed.
* **standalone: raw rows to raw scores of ebm_engineered and xgb_engineered.** PR 47 Step 5A kept each cell's raw scores, locks and fit journal, but never the fitted models. Scoring the raw rows again would need refits, which this commit may not run. Population: the 32,033 common outer rows, and the fitting rows behind C_std. Evidence instead: the row ids, folds, labels, eligibility, archived raw scores (record and archive digests), frozen locks, issued calls and C_std's outer actions are verified. Consequence: R2 and C_std rest on authenticated stored scores, not on a raw replay. OPAQUE-B0 and OPAQUE-A0 each also fail R1 and the enrichment criterion, whose comparator is replayed from the raw rows. For GLASS, C_std has no feasible lock in any fold, which is one of the two reasons R-1 has no exact comparator; the other, C_ref, is replayed.

## 4. Selection tables

Coverage, effective recall and F2 divide by all rows; precision, NPV and selective risk by answered rows. For risk, lower is better. Each policy keeps the point its own fitting rows locked.

### GLASS

| System | Architecture | Role | Status | Comparators | Registered verdict |
|---|---|---|---|---|---|
| C_ref | fitting-locked comparator | comparator | near-feasible | — | — |
| C_std | fitting-locked comparator | comparator | unavailable | — | — |
| `F.grid.margin@0.60x0.70` | PR 47 corrected four-stage cascade, class-specific margin cuts | corrected reference (kept) | reference | — | **kept** |
| **G-1** | GLASS-A0 with a finer positive filter grid | correction iteration 1 | scored, a fold without a lock | C_ref near-feasible; C_std unavailable | infeasible (stopping.S2): descriptive frontier only; no claim |
| **G-2** | GLASS-A0 with calibrated Pass 2 candidate gates | correction iteration 2 | executed, not scored | C_ref near-feasible; C_std unavailable | no-op (stopping.S3): every fold's lock equals its Commit 2 lock; no outer scoring |
| **GLASS-A0** | symbolic arbiter: score filter, then two ILP rule passes | initial prototype (Commit 2) | scored, a fold without a lock | C_ref near-feasible; C_std unavailable | infeasible |
| GLASS-B | conditional branch | skipped | skipped | — | never opened: negative screen (record 10) |
| **R-1** | GLASS-A0 with a wider, looser Pass 2 search | diagnostic refinement outside the cycle (amendment 1.2.0) | scored | C_ref near-feasible; C_std unavailable | inconclusive: no exact comparator (primary claim not assessable) |
| corrected cascade | PR 47 corrected four-stage cascade | full-coverage reference | reference | — | — |
| ebm_engineered | PR 47 standalone model | full-coverage standalone comparator | reference | — | — |
| feature-conditioned abstention | conditional branch | skipped | skipped | — | never opened: negative screen (record 10) |

| System | Coverage | Precision | NPV | Eff. recall | Selective risk | Eff. F2 | Coverage over folds | Fold SD | Folds locked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_ref | 0.6447 | 0.3299 | 0.9582 | 0.6438 | 0.2885 | — | — | — | — |
| C_std | — | — | — | — | — | — | — | — | — |
| `F.grid.margin@0.60x0.70` | 0.6559 | 0.3361 | 0.9577 | 0.6411 | 0.2789 | 0.5426 | [0.600, 0.695] | 0.040 | 5 of 5 |
| **G-1** | 0.6900 | 0.3389 | 0.9580 | 0.6557 | 0.2708 | 0.5524 | [0.642, 0.745] | 0.039 | 2 of 5 |
| **G-2** | not scored | — | — | — | — | — | — | — | — |
| **GLASS-A0** | 0.6888 | 0.3389 | 0.9582 | 0.6557 | 0.2709 | 0.5524 | [0.642, 0.756] | 0.044 | 4 of 5 |
| **R-1** | 0.6950 | 0.3362 | 0.9581 | 0.6578 | 0.2722 | 0.5522 | [0.640, 0.762] | 0.045 | 5 of 5 |
| corrected cascade | 1.0000 | 0.2405 | 0.9519 | 0.7290 | 0.3283 | — | — | — | — |
| ebm_engineered | 1.0000 | 0.3987 | 0.9461 | 0.6162 | 0.1959 | — | — | — | — |

| Policy | Enrichment (Mantel-Haenszel) | Rows decided unlike C_ref | NPV there: policy / C_ref | Precision there: policy / C_ref | Compute |
|---|---:|---:|---:|---:|---|
| **GLASS-A0** | 1.373 | 4,829 | 0.9514 / 0.9413 | 0.1086 / 0.0505 | 5 fits, 1,363 s |
| **G-1** | 1.370 | 4,914 | 0.9507 / 0.9422 | 0.1086 / 0.0505 | 5 fits, 1,416 s |
| **G-2** | — | — | — | — | 5 fits, 1,365 s |
| **R-1** | 1.360 | 4,685 | 0.9512 / 0.9399 | 0.1091 / 0.0505 | 5 fits, 2,356 s |

| Policy | Retention label | Statistical qualification | Experimental preservation | Phase 3 designation | Full training | Deployment eligibility |
|---|---|---|---|---|---|---|
| **GLASS-A0** | unproductive | not qualified | preserved | not designated | not eligible | not conferred |
| **G-1** | unproductive | not qualified | preserved | not designated | not eligible | not conferred |
| **G-2** | unproductive | not qualified | preserved | not designated | not eligible | not conferred |
| **R-1** | demonstrated axis advantage | not qualified | preserved | not designated | not eligible | not conferred |

**Why `F.grid.margin@0.60x0.70` stays.** No executed policy qualifies, so the corrected PR 47 reference stays (continuation.otherwise). 3 candidates reached outer scoring, from 4 configurations and 20 fold fits.

* **GLASS-A0.** Demonstrated single-axis advantages: none demonstrated. Limits: not qualified: infeasible; no feasible lock in fold 3: outer values are descriptive; the inherited rule gates were set by hand in PRs 33-36 with historical out-of-fold results visible.
* **G-1.** Demonstrated single-axis advantages: none demonstrated. Limits: not qualified: infeasible (stopping.S2): descriptive frontier only; no claim; no feasible lock in fold 0, 1, 3: outer values are descriptive; the inherited rule gates were set by hand in PRs 33-36 with historical out-of-fold results visible.
* **G-2.** Demonstrated single-axis advantages: none demonstrated. Limits: not qualified: no-op (stopping.S3): every fold's lock equals its Commit 2 lock; no outer scoring; no feasible lock in fold 3; the inherited rule gates were set by hand in PRs 33-36 with historical out-of-fold results visible.
* **R-1.** Demonstrated single-axis advantages: coverage against C_ref, effective recall against C_ref, precision against C_ref, selective risk against C_ref. Limits: not qualified: inconclusive: no exact comparator (primary claim not assessable); the inherited rule gates were set by hand in PRs 33-36 with historical out-of-fold results visible.

### OPAQUE

| System | Architecture | Role | Status | Comparators | Registered verdict |
|---|---|---|---|---|---|
| **A0-L** | OPAQUE-A0 without the subscriber-leakage cap | correction iteration 1 | scored, a fold without a lock | C_ref near-feasible; C_std near-feasible | infeasible (stopping.S2): descriptive frontier only; no claim |
| C_ref | fitting-locked comparator | comparator | near-feasible | — | — |
| C_std | fitting-locked comparator | comparator | near-feasible | — | — |
| `F.grid.margin@0.80x0.70` | PR 47 corrected four-stage cascade, class-specific margin cuts | corrected reference (kept) | reference | — | **kept** |
| **OPAQUE-A0** | two-pass random forest over scores and router bins | initial prototype (Commit 3) | scored | C_ref near-feasible; C_std near-feasible | failed: R1, R2, enrichment; constraints: near-feasible |
| **OPAQUE-B0** | two one-sided Meta-XGBoost heads | initial prototype (Commit 3) | scored | C_ref near-feasible; C_std near-feasible | failed: R1, R2, enrichment; constraints: near-feasible |
| OPAQUE-C | conditional branch | skipped | skipped | — | never opened: negative screen (record 12, record 11) |
| corrected cascade | PR 47 corrected four-stage cascade | full-coverage reference | reference | — | — |
| feature-conditioned abstention | conditional branch | skipped | skipped | — | never opened: negative screen (record 12, record 11) |
| xgb_engineered | PR 47 standalone model | full-coverage standalone comparator | reference | — | — |

| System | Coverage | Precision | NPV | Eff. recall | Selective risk | Eff. F2 | Coverage over folds | Fold SD | Folds locked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A0-L** | 0.7937 | 0.4471 | 0.9523 | 0.5399 | 0.1757 | 0.5184 | [0.723, 0.837] | 0.046 | 4 of 5 |
| C_ref | 0.7858 | 0.4588 | 0.9515 | 0.5256 | 0.1718 | — | — | — | — |
| C_std | 0.8038 | 0.4438 | 0.9522 | 0.5618 | 0.1794 | — | — | — | — |
| `F.grid.margin@0.80x0.70` | 0.7335 | 0.4517 | 0.9531 | 0.5375 | 0.1789 | 0.5178 | [0.690, 0.793] | 0.039 | 5 of 5 |
| **OPAQUE-A0** | 0.5921 | 0.4453 | 0.9600 | 0.5423 | 0.1928 | 0.5197 | [0.546, 0.618] | 0.028 | 5 of 5 |
| **OPAQUE-B0** | 0.8191 | 0.4494 | 0.9511 | 0.5418 | 0.1747 | 0.5204 | [0.778, 0.854] | 0.031 | 5 of 5 |
| corrected cascade | 1.0000 | 0.4124 | 0.9462 | 0.6137 | 0.1901 | — | — | — | — |
| xgb_engineered | 1.0000 | 0.4082 | 0.9464 | 0.6164 | 0.1917 | — | — | — | — |

| Policy | Enrichment (Mantel-Haenszel) | Rows decided unlike C_ref | NPV there: policy / C_ref | Precision there: policy / C_ref | Compute |
|---|---:|---:|---:|---:|---|
| **OPAQUE-B0** | 1.415 | 2,257 | 0.9388 / 0.9340 | 0.2573 / 0.1053 | 5 fits, 40 estimators, 31 s |
| **OPAQUE-A0** | 1.480 | 8,009 | 0.9658 / 0.9345 | 0.2657 / 0.3067 | 5 fits, 185 estimators, 1,090 s |
| **A0-L** | 1.417 | 4,994 | 0.9315 / 0.9229 | 0.2690 / 0.3060 | 5 fits, 185 estimators, 1,147 s |

| Policy | Retention label | Statistical qualification | Experimental preservation | Phase 3 designation | Full training | Deployment eligibility |
|---|---|---|---|---|---|---|
| **OPAQUE-B0** | demonstrated axis advantage | not qualified | preserved | designated | not eligible | not conferred |
| **OPAQUE-A0** | demonstrated axis advantage | not qualified | preserved | designated | not eligible | not conferred |
| **A0-L** | unproductive | not qualified | preserved | not designated | not eligible | not conferred |

**Why `F.grid.margin@0.80x0.70` stays.** No executed policy qualifies, so the corrected PR 47 reference stays (continuation.otherwise). 3 candidates reached outer scoring, from 3 configurations and 15 fold fits.

* **OPAQUE-B0.** Demonstrated single-axis advantages: coverage against C_ref, effective recall against C_ref, coverage against C_std, selective risk against C_std. Limits: not qualified: failed: R1, R2, enrichment; constraints: near-feasible; NPV floor near-feasible; precision floor near-feasible.
* **OPAQUE-A0.** Demonstrated single-axis advantages: effective recall against C_ref, NPV against C_ref, NPV against C_std. Limits: not qualified: failed: R1, R2, enrichment; constraints: near-feasible; precision floor near-feasible; the PR 37 forest profile was tuned on all training rows, the outer rows included.
* **A0-L.** Demonstrated single-axis advantages: none demonstrated. Limits: not qualified: infeasible (stopping.S2): descriptive frontier only; no claim; no feasible lock in fold 1: outer values are descriptive; precision floor near-feasible; the PR 37 forest profile was tuned on all training rows, the outer rows included.

Contrasts, matched points, frontiers, exact intervals and every fold's locks are in the Commit 5 report, sections 5 to 10.

## 5. System-level metrics

Population: 32,033 rows, 3,697 subscribers (11.54%).

**Counts.** An abstained subscriber is neither a true positive nor a false negative.

| System | Positive calls | Negative calls | Abstained | TP | FP | FN | TN | Subscribers abstained on |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GLASS C_ref | 7,214 | 13,438 | 11,381 | 2,380 | 4,834 | 562 | 12,876 | 755 |
| GLASS corrected cascade, every row answered | 11,207 | 20,826 | 0 | 2,695 | 8,512 | 1,002 | 19,824 | 0 |
| GLASS kept selective reference | 7,051 | 13,961 | 11,021 | 2,370 | 4,681 | 590 | 13,371 | 737 |
| GLASS standalone, every row answered | 5,714 | 26,319 | 0 | 2,278 | 3,436 | 1,419 | 24,900 | 0 |
| OPAQUE C_ref | 4,235 | 20,937 | 6,861 | 1,943 | 2,292 | 1,016 | 19,921 | 738 |
| OPAQUE C_std | 4,680 | 21,069 | 6,284 | 2,077 | 2,603 | 1,008 | 20,061 | 612 |
| OPAQUE corrected cascade, every row answered | 5,502 | 26,531 | 0 | 2,269 | 3,233 | 1,428 | 25,103 | 0 |
| OPAQUE kept selective reference | 4,399 | 19,098 | 8,536 | 1,987 | 2,412 | 896 | 18,202 | 814 |
| OPAQUE standalone, every row answered | 5,583 | 26,450 | 0 | 2,279 | 3,304 | 1,418 | 25,032 | 0 |
| **GLASS-A0** | 7,153 | 14,911 | 9,969 | 2,424 | 4,729 | 624 | 14,287 | 649 |
| **G-1** | 7,153 | 14,950 | 9,930 | 2,424 | 4,729 | 628 | 14,322 | 645 |
| **R-1** | 7,233 | 15,030 | 9,770 | 2,432 | 4,801 | 630 | 14,400 | 635 |
| **OPAQUE-B0** | 4,457 | 21,782 | 5,794 | 2,003 | 2,454 | 1,065 | 20,717 | 629 |
| **OPAQUE-A0** | 4,503 | 14,464 | 13,066 | 2,005 | 2,498 | 579 | 13,885 | 1,113 |
| **A0-L** | 4,464 | 20,960 | 6,609 | 1,996 | 2,468 | 999 | 19,961 | 702 |

**Of all rows.** Denominators: every common row, or every row of a class. These compare across systems. Automatic loss is (FP + 2 FN) over all rows: it charges nothing for an abstention.

| System | Coverage | Eff. recall | Eff. F1 | Eff. F2 | Subscribers answered | Others answered | Automatic loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| GLASS C_ref | 0.6447 | 0.6438 | 0.4363 | 0.5409 | 0.7958 | 0.6250 | 0.1860 |
| GLASS corrected cascade, every row answered | 1.0000 | 0.7290 | 0.3616 | 0.5184 | 1.0000 | 1.0000 | 0.3283 |
| GLASS kept selective reference | 0.6559 | 0.6411 | 0.4410 | 0.5426 | 0.8006 | 0.6371 | 0.1830 |
| GLASS standalone, every row answered | 1.0000 | 0.6162 | 0.4841 | 0.5556 | 1.0000 | 1.0000 | 0.1959 |
| OPAQUE C_ref | 0.7858 | 0.5256 | 0.4899 | 0.5107 | 0.8004 | 0.7839 | 0.1350 |
| OPAQUE C_std | 0.8038 | 0.5618 | 0.4959 | 0.5334 | 0.8345 | 0.7998 | 0.1442 |
| OPAQUE corrected cascade, every row answered | 1.0000 | 0.6137 | 0.4933 | 0.5591 | 1.0000 | 1.0000 | 0.1901 |
| OPAQUE kept selective reference | 0.7335 | 0.5375 | 0.4909 | 0.5178 | 0.7798 | 0.7275 | 0.1312 |
| OPAQUE standalone, every row answered | 1.0000 | 0.6164 | 0.4912 | 0.5594 | 1.0000 | 1.0000 | 0.1917 |
| **GLASS-A0** | 0.6888 | 0.6557 | 0.4468 | 0.5524 | 0.8245 | 0.6711 | 0.1866 |
| **G-1** | 0.6900 | 0.6557 | 0.4468 | 0.5524 | 0.8255 | 0.6723 | 0.1868 |
| **R-1** | 0.6950 | 0.6578 | 0.4450 | 0.5522 | 0.8282 | 0.6776 | 0.1892 |
| **OPAQUE-B0** | 0.8191 | 0.5418 | 0.4913 | 0.5204 | 0.8299 | 0.8177 | 0.1431 |
| **OPAQUE-A0** | 0.5921 | 0.5423 | 0.4890 | 0.5197 | 0.6989 | 0.5782 | 0.1141 |
| **A0-L** | 0.7937 | 0.5399 | 0.4892 | 0.5184 | 0.8101 | 0.7915 | 0.1394 |

**Of answered rows only.** Denominators: the rows with an automatic call, which differ by system. Read them with coverage; they are not population performance.

| System | Precision | NPV | Recall among answered | F1 | F2 | Accuracy | Balanced accuracy | Selective risk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GLASS C_ref | 0.3299 | 0.9582 | 0.8090 | 0.4687 | 0.6269 | 0.7387 | 0.7680 | 0.2885 |
| GLASS corrected cascade, every row answered | 0.2405 | 0.9519 | 0.7290 | 0.3616 | 0.5184 | 0.7030 | 0.7143 | 0.3283 |
| GLASS kept selective reference | 0.3361 | 0.9577 | 0.8007 | 0.4735 | 0.6273 | 0.7491 | 0.7707 | 0.2789 |
| GLASS standalone, every row answered | 0.3987 | 0.9461 | 0.6162 | 0.4841 | 0.5556 | 0.8484 | 0.7475 | 0.1959 |
| OPAQUE C_ref | 0.4588 | 0.9515 | 0.6566 | 0.5402 | 0.6045 | 0.8686 | 0.7767 | 0.1718 |
| OPAQUE C_std | 0.4438 | 0.9522 | 0.6733 | 0.5350 | 0.6102 | 0.8598 | 0.7792 | 0.1794 |
| OPAQUE corrected cascade, every row answered | 0.4124 | 0.9462 | 0.6137 | 0.4933 | 0.5591 | 0.8545 | 0.7498 | 0.1901 |
| OPAQUE kept selective reference | 0.4517 | 0.9531 | 0.6892 | 0.5457 | 0.6236 | 0.8592 | 0.7861 | 0.1789 |
| OPAQUE standalone, every row answered | 0.4082 | 0.9464 | 0.6164 | 0.4912 | 0.5594 | 0.8526 | 0.7499 | 0.1917 |
| **GLASS-A0** | 0.3389 | 0.9582 | 0.7953 | 0.4752 | 0.6265 | 0.7574 | 0.7733 | 0.2709 |
| **G-1** | 0.3389 | 0.9580 | 0.7942 | 0.4751 | 0.6260 | 0.7576 | 0.7730 | 0.2708 |
| **R-1** | 0.3362 | 0.9581 | 0.7943 | 0.4725 | 0.6242 | 0.7561 | 0.7721 | 0.2722 |
| **OPAQUE-B0** | 0.4494 | 0.9511 | 0.6529 | 0.5324 | 0.5987 | 0.8659 | 0.7735 | 0.1747 |
| **OPAQUE-A0** | 0.4453 | 0.9600 | 0.7759 | 0.5658 | 0.6756 | 0.8378 | 0.8117 | 0.1928 |
| **A0-L** | 0.4471 | 0.9523 | 0.6664 | 0.5352 | 0.6069 | 0.8636 | 0.7782 | 0.1757 |

### Deferral references and reviewer scenarios

At each policy's own coverage: random deferral of the corrected cascade's calls, and the oracle that defers its errors first. The oracle keeps correct calls in row order, so its recall is one possible value.

| Policy | Coverage | Risk | Risk, random | Risk, oracle | Eff. recall | Eff. recall, random | Eff. recall, oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GLASS-A0** | 0.6888 | 0.2709 | 0.3283 | 0.0000 | 0.6557 | 0.5020 | 0.7146 |
| **G-1** | 0.6900 | 0.2708 | 0.3283 | 0.0000 | 0.6557 | 0.5028 | 0.7157 |
| **R-1** | 0.6950 | 0.2722 | 0.3282 | 0.0000 | 0.6578 | 0.5066 | 0.7206 |
| **OPAQUE-B0** | 0.8191 | 0.1747 | 0.1900 | 0.0000 | 0.5418 | 0.5026 | 0.5902 |
| **OPAQUE-A0** | 0.5921 | 0.1928 | 0.1900 | 0.0000 | 0.5423 | 0.3633 | 0.4293 |
| **A0-L** | 0.7937 | 0.1757 | 0.1900 | 0.0000 | 0.5399 | 0.4869 | 0.5702 |

Whole-system loss per row in the nine registered reviewer scenarios (review cost; reviewer sensitivity / specificity). They are statistical scenarios, not business costs.

| Policy | cost 0.10, perfect | cost 0.10, 0.90 / 0.90 | cost 0.10, 0.80 / 0.95 | cost 0.25, perfect | cost 0.25, 0.90 / 0.90 | cost 0.25, 0.80 / 0.95 | cost 0.50, perfect | cost 0.50, 0.90 / 0.90 | cost 0.50, 0.80 / 0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GLASS-A0** | 0.2177 | 0.2509 | 0.2404 | 0.2644 | 0.2975 | 0.2870 | 0.3422 | 0.3753 | 0.3648 |
| **G-1** | 0.2178 | 0.2509 | 0.2404 | 0.2643 | 0.2973 | 0.2869 | 0.3418 | 0.3748 | 0.3644 |
| **R-1** | 0.2197 | 0.2522 | 0.2419 | 0.2655 | 0.2979 | 0.2876 | 0.3417 | 0.3742 | 0.3639 |
| **OPAQUE-B0** | 0.1612 | 0.1812 | 0.1771 | 0.1883 | 0.2084 | 0.2042 | 0.2335 | 0.2536 | 0.2495 |
| **OPAQUE-A0** | 0.1549 | 0.1992 | 0.1875 | 0.2161 | 0.2604 | 0.2487 | 0.3181 | 0.3623 | 0.3506 |
| **A0-L** | 0.1601 | 0.1829 | 0.1780 | 0.1910 | 0.2138 | 0.2090 | 0.2426 | 0.2654 | 0.2606 |

### Shifts, changed decisions and sensitivity

For GLASS-A0, OPAQUE-B0 and OPAQUE-A0 these values, and GLASS-A0's F1, F2, deferral and reviewer values, were still outstanding after Commit 5. They were registered after those policies were evaluated: descriptive only. For the other policies the committed values were computed again and are equal.

**Fitting to outer rows.** The locked candidate's outer value minus its value on the fold's fitting rows.

| Policy | Metric | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---:|---:|---:|---:|---:|
| **GLASS-A0** | coverage | -0.0079 | +0.0105 | +0.0289 | no lock | +0.0735 |
|  | precision | +0.0271 | -0.0503 | -0.0230 | no lock | -0.0464 |
|  | NPV | +0.0003 | -0.0021 | +0.0016 | no lock | +0.0021 |
|  | effective recall | -0.0208 | +0.0445 | +0.0255 | no lock | +0.0251 |
| **G-1** | coverage | no lock | no lock | +0.0289 | no lock | +0.0735 |
|  | precision | no lock | no lock | -0.0230 | no lock | -0.0464 |
|  | NPV | no lock | no lock | +0.0016 | no lock | +0.0021 |
|  | effective recall | no lock | no lock | +0.0255 | no lock | +0.0251 |
| **R-1** | coverage | -0.0107 | +0.0063 | +0.0373 | -0.0163 | +0.0700 |
|  | precision | +0.0220 | -0.0491 | -0.0230 | +0.0174 | -0.0464 |
|  | NPV | +0.0003 | -0.0020 | +0.0022 | +0.0006 | +0.0031 |
|  | effective recall | -0.0262 | +0.0302 | +0.0255 | +0.0193 | +0.0251 |
| **OPAQUE-B0** | coverage | +0.0034 | +0.0255 | +0.0326 | +0.0434 | +0.0982 |
|  | precision | +0.0166 | -0.0021 | -0.0054 | -0.0090 | -0.0015 |
|  | NPV | -0.0011 | -0.0014 | +0.0008 | +0.0002 | -0.0031 |
|  | effective recall | -0.0208 | +0.0266 | +0.0007 | +0.0083 | -0.0100 |
| **OPAQUE-A0** | coverage | +0.0389 | +0.0034 | +0.0358 | +0.0256 | -0.0323 |
|  | precision | -0.0089 | -0.0025 | -0.0105 | -0.0001 | -0.0027 |
|  | NPV | -0.0020 | -0.0004 | -0.0002 | -0.0005 | +0.0020 |
|  | effective recall | +0.0074 | +0.0172 | +0.0153 | -0.0163 | -0.0202 |
| **A0-L** | coverage | +0.0337 | +0.0178 | -0.0069 | -0.0026 | -0.0596 |
|  | precision | -0.0035 | +0.0030 | -0.0096 | -0.0002 | -0.0039 |
|  | NPV | -0.0029 | -0.0028 | +0.0038 | +0.0013 | +0.0030 |
|  | effective recall | +0.0006 | +0.0297 | +0.0139 | -0.0163 | -0.0212 |

**Rows decided unlike C_ref**, by C_ref's action → the policy's, as rows (subscribers).

| Policy | Rows | Subscribers | negative → abstain | positive → abstain | abstain → negative | abstain → positive | negative → positive | positive → negative |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GLASS-A0** | 4,829 | 288 | 952 (56) | 640 (26) | 2,196 (100) | 808 (88) | 2 (0) | 231 (18) |
| **G-1** | 4,914 | 294 | 1,002 (58) | 586 (24) | 2,231 (104) | 808 (88) | 2 (0) | 285 (20) |
| **R-1** | 4,685 | 283 | 846 (51) | 528 (18) | 2,116 (94) | 869 (95) | 2 (0) | 324 (25) |
| **OPAQUE-B0** | 2,257 | 189 | 576 (38) | 19 (2) | 1,421 (87) | 241 (62) | 0 (0) | 0 (0) |
| **OPAQUE-A0** | 8,009 | 665 | 6,882 (451) | 225 (69) | 409 (14) | 493 (131) | 0 (0) | 0 (0) |
| **A0-L** | 4,994 | 508 | 2,139 (165) | 232 (71) | 2,162 (148) | 461 (124) | 0 (0) | 0 (0) |

**Nadeau-Bengio sensitivity interval** for the mean fold difference in coverage (level 0.9875, m = 4). It is wider than the paired bootstrap because it charges the folds' shared fitting rows. It decides nothing.

| Policy | Against | Mean difference | Interval |
|---|---|---:|---:|
| **GLASS-A0** | C_ref | +0.0441 | [-0.0824, +0.1706] |
| **G-1** | C_ref | +0.0453 | [-0.0831, +0.1737] |
| **R-1** | C_ref | +0.0503 | [-0.0441, +0.1447] |
| **OPAQUE-B0** | C_ref | +0.0333 | [-0.0622, +0.1288] |
| **OPAQUE-B0** | C_std | +0.0153 | [-0.1417, +0.1723] |
| **OPAQUE-A0** | C_ref | -0.1937 | [-0.3358, -0.0516] |
| **OPAQUE-A0** | C_std | -0.2117 | [-0.2834, -0.1400] |
| **A0-L** | C_ref | +0.0078 | [-0.1591, +0.1748] |
| **A0-L** | C_std | -0.0102 | [-0.0942, +0.0739] |

## 6. Downstream comparison amendment 1.2.0

[`comparison_amendment_v1_2.json`](comparison_amendment_v1_2.json) is version 1.2.0 of `pr45.stage4.comparison`, the PR 45 comparison specification (digest `868abc748be1…`). It is a different document from `pr48-decision-contract 1.2.0`, which concerns R-1 only.

* The final cascades of `contrasts.pr49` are the corrected PR 47 cascades, because no PR 48 architecture qualified.
* The primary family has 6 slots: T1.ap, T1.loss, T2.ap, T2.loss, T3.ap, T3.loss.
* Not available on test rows: linear_arbiter on test rows; pr47_selective_reference on test rows; every pr48 policy on test rows; historical_crossover: searched Meta on the GLASS upstream, until PR 51 fits it.
* PR 51 runs it. PR 48 ran none of it and opened no label.

## 7. Exit criteria

**The research exit matrix closes: every requirement holds.** Two things come after this record and are not in it: the tests and the audit of the record itself, and the check of the evidence package. The run's `final_validation_summary.json` decides the first, its package check the second, and the repository owner decides on closing.

| Requirement | Status | Facts checked |
|---|---|---|
| **phase2_exit 1.** G-1 and A0-L, and any second iteration each justifies under timing, are resolved: evaluated, stopped or consumed as a no-op | met | G-1 is resolved: evaluated descriptively and infeasible (S2)<br>A0-L is resolved: evaluated descriptively and infeasible (S2)<br>G-2, the one second iteration, is resolved: a no-op (S3)<br>OPAQUE's second iteration was considered and not opened<br>each arm's stopping decision matches the iterations that ran |
| **phase2_exit 2.** C_ref and C_std are sealed and every candidate has comparator statuses and verdicts | met | the comparator locks and their release are sealed in the verified registry<br>each arm has a registered status for C_ref and C_std<br>every locked candidate was compared with both, or its comparator is recorded as unavailable<br>every candidate has a verdict |
| **phase2_exit 3.** experimental model-removal ablations are not a Phase 2 exit item: they belong to Phase 3 (ablations), and the traces they need are preserved (preservation) | met | no model-removal ablation ran in PR 48<br>the contract assigns them to Phase 3<br>every stored array names the upstream models it carries<br>the PR 47 producers they need are intact, node by node |
| **phase2_exit 4.** every executed policy has its disposition at each of the five levels (dispositions) | met | A0-L: all five levels are recorded and no level is inferred from another<br>G-1: all five levels are recorded and no level is inferred from another<br>G-2: all five levels are recorded and no level is inferred from another<br>GLASS-A0: all five levels are recorded and no level is inferred from another<br>OPAQUE-A0: all five levels are recorded and no level is inferred from another<br>OPAQUE-B0: all five levels are recorded and no level is inferred from another<br>R-1: all five levels are recorded and no level is inferred from another |
| **phase2_exit 5.** the preservation audit reports every PR 47 and PR 48 binding present and intact, or records each exception (preservation.audit) | met | the preservation audit completed and covers every record<br>its exceptions are recorded, or there are none<br>every Git-ignored store file has a verified second copy<br>nothing the Commit 5 manifest held was lost or altered |
| **phase2_exit 6.** no correction mechanism outside correction_mechanisms.permitted_families was opened without its own amendment | met | G-1, G-2 and A0-L used permitted mechanism families<br>R-1 had its own amendment, 1.2.0, registered before it ran<br>GLASS-B, OPAQUE-C and feature-conditioned abstention stayed unopened |
| **full training.** the registered full-training procedure is applied once per qualifying architecture | met | the qualifying set is empty in both arms<br>no full-training fit ran and the reserves are unspent<br>both PR 47 bundles reload and reproduce their fixture rows<br>*Reach:* artifact reload is not development scoring and not deployment validation. |
| **raw-input replay of the corrected cascade.** the development scoring path is replayed from the raw rows through the corrected producers and PR 47 Stage 4 | met | rows, folds, labels and as-of eligibility come from the CSV<br>the corrected producers and PR 47 Stage 4 reproduce every outer row<br>every fitting-side request is replayed<br>the full-coverage calls, every selective policy of PR 47, the kept references and C_ref are reproduced from those scores<br>no estimator was fitted |
| **raw-input replay of the PR 48 decisions.** the replayed scores reach the recorded actions of every scored policy | met | all seven policies' locks are derived again<br>six policies' actions, reasons and traces are reproduced row by row<br>G-2 has no outer actions to replay, and the record says so<br>each path states where it starts, and none claims more |
| **archived-score replay of the standalone comparators.** R2 and C_std are reproduced from the archived raw scores of their cells | met with a documented limitation | the archived scores give the recorded calls, curves and C_std actions<br>the limitation is recorded: the step from raw rows to those scores is not verified<br>*Reach:* raw-input fidelity is not shown for the standalone scores. PR 47 Step 5A kept each cell's raw scores, locks and fit journal, but never the fitted models. Scoring the raw rows again would need refits, which this commit may not run. |
| **system metrics.** complete prediction and abstention metrics are reported for every executed architecture | met | every scored policy has the full panel<br>G-2 is reported as unscored, not as zero<br>the outstanding Commit 5 items are computed and marked post-registration |
| **selection tables.** a per-arm selection table with reference, tried and skipped architectures and fallback | met | glass: the corrected reference is kept and every executed policy is listed<br>opaque: the corrected reference is kept and every executed policy is listed |
| **comparison amendment.** comparison amendment 1.2.0 is registered before any downstream test-side use | met | its digest, bindings and identities hold<br>it is distinct from the decision-contract amendment 1.2.0<br>contrasts.pr49 keeps its name and belongs to PR 51 |
| **no test-side comparison is recorded.** PR 48 ran no downstream test-side comparison, as far as the repository can show | met | the amendment is registered as not executed<br>no pull request after PR 48 has a record in this repository<br>every row the replay scored is a member of the registered training population, by row id<br>*Reach:* a scan of the repository's records; it says nothing about work outside the repository. |
| **notebook.** fit-free notebook evidence executes in a clean kernel | met | it ran from start to end without an error<br>two executions gave the same outputs<br>it fitted nothing |
| **regression.** comprehensive Windows regression with distinct counts | met with a documented historical exception | every required suite ran to its end, with an outcome for each test it collects: commit6, upstream, stage2, packaging, realdata, selective_cascade<br>the checks that need the local stores ran and passed<br>nothing failed but a registered historical failure, which the unmodified Commit 5 tree has too<br>no skip stands for a missing research check<br>the diagnostics ran, and no historical failure got worse |
| **bindings since Commit 5.** nothing that the accepted Commit 5 audit found intact is missing or altered now | met | this audit is clean, as the Commit 5 audit of 2026-12-25 was |
| **disclosure.** the statistical loss, floors, reviewer scenarios and inherited GLASS router configuration are disclosed | met | loss FP 1 and FN 2, both floors and the nine scenarios are in the record<br>the inherited PR 38 router configuration is stated |
| **limitations.** every unresolved limitation has a reading and an owner | met | each one has both<br>the temporal handoff and past_density stay with PR 53 |

PR 48 closing does not complete Phase 2: that gate belongs to PR 50.

**Required regression.** 2,558 distinct tests in 2,558 invocations: 2,551 passed, 1 failed, 0 errors, 6 skipped. A test that ran twice counts once: a failure or an error anywhere is one, and otherwise a pass anywhere is a pass.

| Suite, each in its own process | Tests | Left out by a marker | Evidence |
|---|---:|---:|---|
| `commit6`: the Commit 6 code | 295 | 0 | complete |
| `packaging`: the notebook manifest and its packaging tool | 75 | 0 | complete |
| `realdata`: PR 47's checks on the real training rows | 8 | 24 | complete |
| `selective_cascade`: PR 48 Commits 1 to 5, and the replay of their seven policies | 755 | 0 | complete |
| `stage2`: the Stage 2 routers | 1,374 | 8 | complete |
| `upstream`: the PR 46 and PR 47 code that the replay and the comparison amendment rest on | 51 | 2 | complete |

* **Checks that need the local stores:** 6 of 6 ran and passed.
* **Skipped:** 6, platform (*this Windows account may not create symbolic links*): the account may not create symbolic links; no research value depends on it.
* **Failed, as expected at Commit 5 too:** `tests.notebook_packaging.test_notebook_packaging::test_the_repository_manifest_lists_every_tracked_notebook`. The pinned test allows exactly two notebooks without an accepted execution, and PR 48 has two more. PR 47's identity check pins every file under tests/, so the test and that check have to change together. Owner: PR 50.

**Historical diagnostics,** not part of the regression above:

| Test | Tree | In the same process before it | Outcome |
|---|---|---|---|
| `test_the_repository_manifest_lists_every_tracked_notebook` | Commit 5, unmodified | nothing | failed |
| `test_explicit_none_arguments_equal_the_historical_call` | Commit 5, unmodified | PR 47's recovery hook left on the class | failed |
| `test_explicit_none_arguments_equal_the_historical_call` | Commit 5, unmodified | nothing | passed |
| `test_explicit_none_arguments_equal_the_historical_call` | this tree | `test_a_real_cbc_proof_omits_exactly_phase_2_in_the_fit_and_its_repeat` | failed |
| `test_explicit_none_arguments_equal_the_historical_call` | this tree | PR 47's recovery hook left on the class | failed |

tests/corrected_cascade/test_step3b_recovery.py removes PR 47's recovery hook before the monkeypatch that saved the hooked method is undone, so the hook returns to ILPRuleSelector and stays. It adds a fingerprint of the call to each report and changes no selection. The Stage 2 test compares two reports whose calls differ on purpose. It is a teardown order in test code, and no suite here runs both files in one process. Owner: PR 50.

* **Audit:** clean, 523 records.
* **Backup:** 1,626 store files, 0 new since Commit 5, 0 changed, 0 missing.

## 8. Limitations and who owns them

| Limitation | How to read it | Owner |
|---|---|---|
| Every PR 47 and PR 48 number describes 32,033 training-side outer rows that earlier work had already used. | Development evidence. It supports no claim of independent or chronological generalization. | PR 53 |
| No comparator met every floor exactly on the outer rows, and GLASS C_std has no feasible lock in any fold. | The registered primary claim could not be assessed for any policy. R-1 is inconclusive for this reason, not because it lost. | PR 50 |
| PR 47 chose each arm's kept selective reference on the outer rows it describes. | Its values are flattered, which makes the PR 48 comparison conservative. No full-population lock of it exists. | PR 51 (not eligible on test rows); Phase 3 registers a lock before using it |
| The arms used different numbers of configurations, fits and seconds. | No result is either architecture's ceiling. | PR 53 |
| The PR 37 forest profile was tuned on all training rows. The GLASS rule gates and router configuration come from PRs 33-38, set with historical out-of-fold results visible. | OPAQUE-A0, A0-L and every GLASS policy carry that exposure. GLASS verdicts hold under the inherited PR 38 router configuration only. | PR 53 (Stage 2 configuration study) |
| Three policies per arm reached outer scoring, and the axis intervals are not adjusted for that. | Each axis advantage had three chances to appear. | PR 50 |
| GLASS-A0, G-1 and A0-L each have a fold with no feasible lock. | Their outer values are descriptive traces. Meeting a floor on the outer rows does not repair the missing lock. | PR 50 |
| GLASS-A0's fold 3 could not be screened for feature regions. | The screen is negative where it could be read. Feature-conditioned abstention stays unopened, not refuted. | PR 53 |
| PR 47 kept the standalone cells' raw scores but not their fitted models. | R2 and C_std rest on authenticated stored scores. The step from raw rows to those scores is not replayed. | PR 52 |
| No PR 48 architecture has a full-population fit. | New rows cannot be scored with any of them. The designated policies exist as five fold models each. | Phase 3, by its own registration |
| Every interval takes the fitted upstream models and the fixed folds as given. | Refit and temporal variability are not covered. | PR 53 |
| Searched Meta-XGBoost on the historical GLASS upstream has no full-population fit. | The 2 x 2 crossover is incomplete on test rows until PR 51 registers and fits it. | PR 51 |
| PR 42's temporal handoff and the deferred past_density comparison are open. | As-of features remove leakage. They do not show stability over time. | PR 53 |
| An abstention says the evidence did not support an automatic call. | It is not a decision not to contact a customer, and no policy used contact outcomes or duration. | Phase 3 |
| GLASS-A0's pre-gate candidate pools and per-candidate rejection reasons were never stored, nor was a full package lock. | They cannot be recovered. Every value a decision used is preserved. | disclosed; nothing is owed |
| Two tests older than Commit 6 are not green: the pinned notebook-manifest test allows two notebooks without an accepted execution and PR 48 has two more, and one Stage 2 test fails after PR 47's recovery tests in the same process. | Neither touches a result. The first is a registered exception of the regression and fails at Commit 5 too. The second passes in its own process; a test fixture leaves a recording hook behind. | PR 50, which may change the pinned tests together with PR 47's identity check |
| The second copy of the stores is on the drive that holds the originals. | It protects against deletion and corruption, not against losing the drive. | repository owner |

**Promising but not stable enough to claim** (to be disclosed at the PR 50 gate):

* **R-1:** more coverage than C_ref with better precision, recall and selective risk, each with a paired lower bound above zero. Gap: no exact comparator exists, most of Pass 2's few outer positive calls were wrong, and folds 2 and 4 issued through the filter only.
* **OPAQUE-B0:** the most automatic coverage of any OPAQUE policy. Gap: precision and NPV stop just under their floors, and it failed R1, R2 and enrichment.
* **OPAQUE-A0:** the highest NPV of any executed policy. Gap: precision stops just under its floor, coverage is much lower, it failed R1, R2 and enrichment, and its forest profile saw every training row.
* **GLASS-A0 and G-1:** every pooled floor met on the outer rows. Gap: one and three folds have no feasible lock, so there is no locked policy to claim anything for.
* **A0-L:** more coverage than OPAQUE-A0 with recall and NPV above their floors. Gap: fold 1 has no feasible lock and precision stops just under its floor.

## 9. Handoff

| Next | Owns | Receives |
|---|---|---|
| PR 49 | Comparison-ready notebooks and developer configuration for the corrected references | the corrected PR 47 bundles, the corrected execution paths replayed here, the evidence notebook as a record reader, and the GLASS Stage 2 development notebook. No qualifying PR 48 architecture exists |
| PR 50 | Repository and configuration consolidation, historical replay and the Phase 2 completion gate | the exit matrix, the limitations and the unstable findings below, the sealed module names it may alias but not move, and the two historical tests with their causes: each correction has to change the pinned test and PR 47's identity check together |
| PR 51 | Controlled cascade comparisons, contrasts.pr49 included, under comparison amendment 1.2.0 | the registered amendment, the two eligible corrected artifacts and the missing crossover fit |
| PR 52 | Comprehensive standalone baselines, reusing compatible PR 47 cells | the eight Step 5A cells' scores and locks, and the fact that their fitted models were not kept |
| PR 53 | Chronological and repeated-split robustness, deeper stacking, binning and remaining numerical sensitivity | PR 42's temporal handoff, the deferred past_density comparison and the Stage 2 configuration study |
| PR 54 | Publication-ready research exports and the final research freeze | the rendered tables, the figures and their records |
| Phase 3 | Economic evaluation, model-removal ablations and any cost-sensitive policy, each under its own registration | the designated linear-arbiter reference (global Linear Arbiter L0), both PR 46 references, both corrected four-stage cascades, both arms' kept selective references, OPAQUE-A0 and OPAQUE-B0 as designated policies, and every other executed policy, each with its scores, routes, traces, reasons, locks and fold models. The PR 45 and PR 46 reviewer scenarios stay as they are. No contact outcome and no duration may enter as a pre-contact predictor |

**Equal opportunity to perform is more important than identical configuration.** What that does and does not mean here:

* **architecture-specific operating points:** each policy keeps the point its own fitting rows locked; no common threshold was imposed and none was matched on outer rows.
* **comparable selection opportunities:** both arms used the same rows, folds, fitting-lock rule and tie rules, and their own registered floors and ceilings.
* **deployment readiness:** conferred on no system: no evidence on unexposed or later rows exists.
* **economic utility:** not assessed: no value, cost or business threshold was computed.
* **individual-axis advantages:** a paired lower bound above zero on one axis against one comparator; it supports a retention label, not a replacement.
* **statistical qualification:** the contract's criteria, met by no executed policy.
* **unequal realized search effort:** the arms ran different numbers of configurations and fits; the ledger states them.

Every verdict holds under the registered loss (FP 1, FN 2), floors and reviewer scenarios. GLASS verdicts hold under the inherited PR 38 primary router configuration (amended min_pass1_rules = 1) and the A0 union floors. None is an economic finding.
