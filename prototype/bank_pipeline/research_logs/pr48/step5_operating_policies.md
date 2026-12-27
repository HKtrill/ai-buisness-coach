# PR 48 Commit 5 — Operating policies: criteria, stability and dispositions

Rendered by `python -m selective_cascade.closeout report` from [`c5_20261225_225958/operating_policies.json`](c5_20261225_225958/operating_policies.json) (content `33679be1f0d4…`). Zero estimator fits, no new cut, rule or policy, and no newly released label. Every value is development evidence on 32,033 exposed outer rows with 3,697 subscribers. [Back to the PR 48 log](README.md#commit-5--operating-policies)

## 1. Outcome

* **No executed policy qualifies in either arm.** Both correction cycles are closed, so no refinement was left to run.
* **The corrected PR 47 reference stays in both arms:** `F.grid.margin@0.60x0.70` (GLASS) and `F.grid.margin@0.80x0.70` (OPAQUE).
* **Phase 3 designation:** GLASS: the reference; OPAQUE: the reference, OPAQUE-A0, OPAQUE-B0.
* **Never opened:** GLASS-B, OPAQUE-C and feature-conditioned abstention. Their registered screens were negative (registry records 10, 11, 12); GLASS-A0's fold 3 could not be assessed. So the comparison of feature-conditioned with score-based abstention was not run, and nothing is promoted.

## 2. Every executed policy

| Policy | Coverage | Precision | NPV | Eff. recall | Selective risk | Fold cov. SD | Disposition | Retention label |
|---|---:|---:|---:|---:|---:|---:|---|---|
| GLASS corrected cascade, every row answered | 1.0000 | 0.2405 | 0.9519 | 0.7290 | 0.3283 | — | full-coverage reference | — |
| GLASS standalone `ebm_engineered`, every row answered | 1.0000 | 0.3987 | 0.9461 | 0.6162 | 0.1959 | — | full-coverage reference | — |
| GLASS corrected reference `F.grid.margin@0.60x0.70` | 0.6559 | 0.3361 | 0.9577 | 0.6411 | 0.2789 | — | **kept** | — |
| GLASS C_ref (comparator) | 0.6447 | 0.3299 | 0.9582 | 0.6438 | 0.2885 | — | near-feasible | — |
| GLASS C_std (comparator) | — | — | — | — | — | — | unavailable | — |
| **GLASS-A0** (traced) | 0.6888 | 0.3389 | 0.9582 | 0.6557 | 0.2709 | 0.044 | not qualified: infeasible | unproductive |
| **G-1** (traced) | 0.6900 | 0.3389 | 0.9580 | 0.6557 | 0.2708 | 0.039 | not qualified: infeasible (stopping.S2): descriptive frontier only; no claim | unproductive |
| **G-2** | not scored | — | — | — | — | — | not qualified: no-op (stopping.S3): every fold's lock equals its Commit 2 lock; no outer scoring | unproductive |
| **R-1** | 0.6950 | 0.3362 | 0.9581 | 0.6578 | 0.2722 | 0.045 | not qualified: inconclusive: no exact comparator (primary claim not assessable) | demonstrated axis advantage |
| OPAQUE corrected cascade, every row answered | 1.0000 | 0.4124 | 0.9462 | 0.6137 | 0.1901 | — | full-coverage reference | — |
| OPAQUE standalone `xgb_engineered`, every row answered | 1.0000 | 0.4082 | 0.9464 | 0.6164 | 0.1917 | — | full-coverage reference | — |
| OPAQUE corrected reference `F.grid.margin@0.80x0.70` | 0.7335 | 0.4517 | 0.9531 | 0.5375 | 0.1789 | — | **kept** | — |
| OPAQUE C_ref (comparator) | 0.7858 | 0.4588 | 0.9515 | 0.5256 | 0.1718 | — | near-feasible | — |
| OPAQUE C_std (comparator) | 0.8038 | 0.4438 | 0.9522 | 0.5618 | 0.1794 | — | near-feasible | — |
| **OPAQUE-B0** | 0.8191 | 0.4494 | 0.9511 | 0.5418 | 0.1747 | 0.031 | not qualified: failed: R1, R2, enrichment; constraints: near-feasible | demonstrated axis advantage |
| **OPAQUE-A0** | 0.5921 | 0.4453 | 0.9600 | 0.5423 | 0.1928 | 0.028 | not qualified: failed: R1, R2, enrichment; constraints: near-feasible | demonstrated axis advantage |
| **A0-L** (traced) | 0.7937 | 0.4471 | 0.9523 | 0.5399 | 0.1757 | 0.046 | not qualified: infeasible (stopping.S2): descriptive frontier only; no claim | unproductive |

"Traced" marks a policy with a fold that has no lock: its outer values are descriptive. The corrected reference was chosen in PR 47 on these outer rows, which flatters it. Its fold spread belongs to PR 47's record.

**K** counts every candidate that reached outer scoring, infeasible ones included: 3 for GLASS (GLASS-A0, G-1, R-1); 3 for OPAQUE (OPAQUE-B0, OPAQUE-A0, A0-L). G-2 was never scored, and comparators are not candidates. No interval below is adjusted for K, so K says how many chances an arm had to look good by luck.

The floors for precision, NPV and effective recall are 0.33 / 0.957 / 0.63 (GLASS) and 0.45 / 0.952 / 0.52 (OPAQUE).

## 3. The sealed criteria

Contract 1.1.0 governs the policies registered after it (G-1, A0-L, G-2, R-1). GLASS-A0, OPAQUE-B0 and OPAQUE-A0 keep the dispositions decided under 1.0.0. Error enrichment, R1 and R2 are descriptive under 1.1.0, and model-removal ablations gate nothing.

| Policy | Folds locked | Precision floor | NPV floor | Recall floor | Fold coverage SD ≤ .05 | Class support, pooled and every fold | Recall given up against the native calls |
|---|---|---|---|---|---|---|---|
| GLASS-A0 | 4 of 5 | met | met | met | met | met | 7.33 points, 271 subscribers |
| G-1 | 2 of 5 | met | met | met | met | met | 7.33 points, 271 subscribers |
| G-2 | no lock beyond Commit 2's | not scored | not scored | not scored | not scored | not scored | not scored |
| R-1 | 5 of 5 | met | met | met | met | met | 7.11 points, 263 subscribers |
| OPAQUE-B0 | 5 of 5 | near-feasible | near-feasible | met | met | met | 7.20 points, 266 subscribers |
| OPAQUE-A0 | 5 of 5 | near-feasible | met | met | met | met | 7.14 points, 264 subscribers |
| A0-L | 4 of 5 | near-feasible | met | met | met | met | 7.38 points, 273 subscribers |

Starting NPV values (0.967 GLASS, 0.963 OPAQUE; descriptive): attained by no policy.

**Where each conclusion comes from.** Every source must exist and agree, or the record is not written:

* GLASS-A0: `infeasible`, from the evaluation disposition (derived again); fold locks; contract 1.1.0 history.
* G-1: `infeasible_S2`, from the registry outcome; run records it binds; fold locks; arm stopping decision.
* G-2: `no_op_S3`, from the registry outcome; run records it binds; fold locks; arm stopping decision.
* R-1: `scored`, from the ledger outcome; evaluation qualification and level (derived again); fold locks; amendment 1.2.0.
* OPAQUE-B0: `failed`, from the evaluation disposition (derived again); fold locks; contract 1.1.0 history.
* OPAQUE-A0: `failed`, from the evaluation disposition (derived again); fold locks; contract 1.1.0 history.
* A0-L: `infeasible_S2`, from the registry outcome; run records it binds; fold locks; arm stopping decision.

The primary claim, improved constrained coverage against an exact comparator, cannot be assessed for any policy: no comparator met every floor exactly on the outer rows, and GLASS C_std never locked.

## 4. Phase 3 designation

Designation keeps a predictive trade-off available to the economic evaluation. It is not a qualification: neither OPAQUE policy improved on its reference under the registered criteria, and failing them does not establish economic inferiority. The cap is the reference plus 2 policies per arm. Decided by the repository owner on 2026-12-24, before any Phase 3 economic scenario. Every executed policy stays preserved, designated or not.

**GLASS.** Reference `F.grid.margin@0.60x0.70` (always designated; PR 47 locked it per outer fold, and no full-population lock of it exists).
* G-1: not eligible: retention label unproductive.
* G-2: not eligible: retention label unproductive.
* GLASS-A0: not eligible: retention label unproductive.
* R-1: not designated by PR 48 (decision-contract amendment 1.2.0, dispositions.designation); Phase 3 can add it by its own registration.

**OPAQUE.** Reference `F.grid.margin@0.80x0.70` (always designated; PR 47 locked it per outer fold, and no full-population lock of it exists).
* **OPAQUE-A0: designated** (demonstrated axis advantage, after K = 3 candidates). Two-pass forest that defers more: the highest NPV of the executed policies and about half as many subscribers issued as negatives as OPAQUE-B0, at much lower coverage. Advantages: NPV against C_ref, effective recall against C_ref, NPV against C_std. Inherited exposure: the PR 37 forest profile was tuned on all training rows, the outer rows included.
* **OPAQUE-B0: designated** (demonstrated axis advantage, after K = 3 candidates). Dual one-sided heads that answer more rows: the largest automatic coverage of the executed OPAQUE policies, at an NPV just under its floor. Advantages: coverage against C_ref, effective recall against C_ref, coverage against C_std, selective risk against C_std.
* A0-L: not eligible: retention label unproductive.

## 5. Paired contrasts at the locked points

Each policy and each comparator keeps its own fitting-locked operating point. The intervals share one set of 12,000 paired draws, stratified by fold and class, and are adjusted for the ten registered axis tests per policy. They are not adjusted for K. A lower bound above 0 supports a retention label only; it is not a qualification.

### R-1

| Comparator | Axis | Policy | Comparator value | Benefit | 99.5% interval | Positive folds | Lower bound above 0 |
|---|---|---:|---:|---:|---:|---:|---:|
| C_ref (near-feasible) | Coverage | 0.6950 | 0.6447 | +0.0503 | [+0.0443, +0.0560] | 5 of 5 | **yes** |
| C_ref (near-feasible) | Effective recall | 0.6578 | 0.6438 | +0.0141 | [+0.0051, +0.0230] | 4 of 5 | **yes** |
| C_ref (near-feasible) | NPV | 0.9581 | 0.9582 | -0.0001 | [-0.0027, +0.0025] | 2 of 5 | no |
| C_ref (near-feasible) | Precision | 0.3362 | 0.3299 | +0.0063 | [+0.0001, +0.0123] | 4 of 5 | **yes** |
| C_ref (near-feasible) | Selective risk (benefit = lower) | 0.2722 | 0.2885 | +0.0162 | [+0.0108, +0.0217] | 4 of 5 | **yes** |
| C_std (unavailable) | every axis | — | — | — | — | — | no |

### OPAQUE-B0

| Comparator | Axis | Policy | Comparator value | Benefit | 99.5% interval | Positive folds | Lower bound above 0 |
|---|---|---:|---:|---:|---:|---:|---:|
| C_ref (near-feasible) | Coverage | 0.8191 | 0.7858 | +0.0333 | [+0.0293, +0.0375] | 5 of 5 | **yes** |
| C_ref (near-feasible) | Effective recall | 0.5418 | 0.5256 | +0.0162 | [+0.0105, +0.0225] | 5 of 5 | **yes** |
| C_ref (near-feasible) | NPV | 0.9511 | 0.9515 | -0.0004 | [-0.0018, +0.0011] | 3 of 5 | no |
| C_ref (near-feasible) | Precision | 0.4494 | 0.4588 | -0.0094 | [-0.0143, -0.0043] | 0 of 5 | no |
| C_ref (near-feasible) | Selective risk (benefit = lower) | 0.1747 | 0.1718 | -0.0029 | [-0.0056, -0.0002] | 1 of 5 | no |
| C_std (near-feasible) | Coverage | 0.8191 | 0.8038 | +0.0153 | [+0.0097, +0.0211] | 4 of 5 | **yes** |
| C_std (near-feasible) | Effective recall | 0.5418 | 0.5618 | -0.0200 | [-0.0284, -0.0122] | 0 of 5 | no |
| C_std (near-feasible) | NPV | 0.9511 | 0.9522 | -0.0011 | [-0.0030, +0.0010] | 1 of 5 | no |
| C_std (near-feasible) | Precision | 0.4494 | 0.4438 | +0.0056 | [-0.0002, +0.0114] | 3 of 5 | no |
| C_std (near-feasible) | Selective risk (benefit = lower) | 0.1747 | 0.1794 | +0.0047 | [+0.0010, +0.0084] | 5 of 5 | **yes** |

### OPAQUE-A0

| Comparator | Axis | Policy | Comparator value | Benefit | 99.5% interval | Positive folds | Lower bound above 0 |
|---|---|---:|---:|---:|---:|---:|---:|
| C_ref (near-feasible) | Coverage | 0.5921 | 0.7858 | -0.1937 | [-0.2008, -0.1866] | 0 of 5 | no |
| C_ref (near-feasible) | Effective recall | 0.5423 | 0.5256 | +0.0168 | [+0.0060, +0.0273] | 4 of 5 | **yes** |
| C_ref (near-feasible) | NPV | 0.9600 | 0.9515 | +0.0085 | [+0.0055, +0.0117] | 5 of 5 | **yes** |
| C_ref (near-feasible) | Precision | 0.4453 | 0.4588 | -0.0135 | [-0.0220, -0.0053] | 1 of 5 | no |
| C_ref (near-feasible) | Selective risk (benefit = lower) | 0.1928 | 0.1718 | -0.0210 | [-0.0268, -0.0153] | 0 of 5 | no |
| C_std (near-feasible) | Coverage | 0.5921 | 0.8038 | -0.2117 | [-0.2184, -0.2048] | 0 of 5 | no |
| C_std (near-feasible) | Effective recall | 0.5423 | 0.5618 | -0.0195 | [-0.0300, -0.0087] | 0 of 5 | no |
| C_std (near-feasible) | NPV | 0.9600 | 0.9522 | +0.0078 | [+0.0047, +0.0110] | 5 of 5 | **yes** |
| C_std (near-feasible) | Precision | 0.4453 | 0.4438 | +0.0015 | [-0.0060, +0.0090] | 2 of 5 | no |
| C_std (near-feasible) | Selective risk (benefit = lower) | 0.1928 | 0.1794 | -0.0134 | [-0.0187, -0.0079] | 0 of 5 | no |

## 6. Matched points (descriptive)

The policy stays at its own locked point; only the comparator is read along its curve, at the policy's own achieved recall, precision or number of negative calls. The two classes are matched separately, ties stay whole, nothing is interpolated, and an unreachable target is unavailable. The comparator's sets are chosen on the outer rows they describe, which flatters the comparator. None of them is a policy, a lock or a verdict. For selective risk, lower is better.

### R-1

| Metric | Comparator curve | Policy | Comparator | Policy − comparator |
|---|---|---:|---:|---:|
| Precision at matched effective recall | corrected cascade, reliability | 0.3362 | 0.3082 | +0.0281 |
| Precision at matched effective recall | corrected cascade, margin (C_env) | 0.3362 | 0.3116 | +0.0246 |
| Precision at matched effective recall | standalone | 0.3362 | unavailable: the comparator's positive calls reach an effective recall of at most 0.6162 | — |
| Effective recall at matched precision | corrected cascade, reliability | 0.6578 | 0.6394 | +0.0184 |
| Effective recall at matched precision | corrected cascade, margin (C_env) | 0.6578 | 0.6405 | +0.0173 |
| Effective recall at matched precision | standalone | 0.6578 | 0.6162 | +0.0417 |
| NPV at matched negative issuance | corrected cascade, reliability (C_env) | 0.9581 | 0.9575 | +0.0006 |
| NPV at matched negative issuance | corrected cascade, margin | 0.9581 | 0.9562 | +0.0019 |
| NPV at matched negative issuance | standalone | 0.9581 | 0.9585 | -0.0004 |
| Selective risk at matched coverage (R1, registered) | reliability, effective recall 0.2226 | 0.2722 | 0.1177 | +0.1546 |
| Selective risk at matched coverage (R2, registered) | standalone, effective recall 0.5326 | 0.2722 | 0.1798 | +0.0925 |

### OPAQUE-B0

| Metric | Comparator curve | Policy | Comparator | Policy − comparator |
|---|---|---:|---:|---:|
| Precision at matched effective recall | corrected cascade, reliability | 0.4494 | 0.4486 | +0.0008 |
| Precision at matched effective recall | corrected cascade, margin (C_env) | 0.4494 | 0.4496 | -0.0002 |
| Precision at matched effective recall | standalone | 0.4494 | 0.4503 | -0.0009 |
| Effective recall at matched precision | corrected cascade, reliability | 0.5418 | 0.5415 | +0.0003 |
| Effective recall at matched precision | corrected cascade, margin (C_env) | 0.5418 | 0.5418 | +0.0000 |
| Effective recall at matched precision | standalone | 0.5418 | 0.5434 | -0.0016 |
| NPV at matched negative issuance | corrected cascade, reliability | 0.9511 | 0.9506 | +0.0005 |
| NPV at matched negative issuance | corrected cascade, margin (C_env) | 0.9511 | 0.9510 | +0.0001 |
| NPV at matched negative issuance | standalone | 0.9511 | 0.9515 | -0.0004 |
| Selective risk at matched coverage (R1, registered) | reliability, effective recall 0.0000 | 0.1747 | 0.1066 | +0.0681 |
| Selective risk at matched coverage (R2, registered) | standalone, effective recall 0.5613 | 0.1747 | 0.1791 | -0.0044 |

### OPAQUE-A0

| Metric | Comparator curve | Policy | Comparator | Policy − comparator |
|---|---|---:|---:|---:|
| Precision at matched effective recall | corrected cascade, reliability (C_env) | 0.4453 | 0.4486 | -0.0034 |
| Precision at matched effective recall | corrected cascade, margin | 0.4453 | 0.4486 | -0.0033 |
| Precision at matched effective recall | standalone | 0.4453 | 0.4503 | -0.0050 |
| Effective recall at matched precision | corrected cascade, reliability | 0.5423 | 0.5515 | -0.0092 |
| Effective recall at matched precision | corrected cascade, margin (C_env) | 0.5423 | 0.5529 | -0.0105 |
| Effective recall at matched precision | standalone | 0.5423 | 0.5559 | -0.0135 |
| NPV at matched negative issuance | corrected cascade, reliability (C_env) | 0.9600 | 0.9583 | +0.0017 |
| NPV at matched negative issuance | corrected cascade, margin | 0.9600 | 0.9580 | +0.0020 |
| NPV at matched negative issuance | standalone | 0.9600 | 0.9584 | +0.0015 |
| Selective risk at matched coverage (R1, registered) | reliability, effective recall 0.0000 | 0.1928 | 0.0945 | +0.0983 |
| Selective risk at matched coverage (R2, registered) | standalone, effective recall 0.4926 | 0.1928 | 0.1737 | +0.0190 |

Undefined: GLASS-A0 (no locked operating point in every fold); G-1 (no locked operating point in every fold); G-2 (never scored on outer rows); A0-L (no locked operating point in every fold).

## 7. Feasible frontier on coverage .50–1.00 (descriptive)

No cut of an executed policy was moved. The first table reads the sealed comparator curves; the record also holds their values at every .05 of coverage.

| Curve (one shared threshold) | Sets | Meet all three floors | … at coverage ≥ .50 | Coverage range | Largest: coverage / precision / NPV / recall |
|---|---:|---:|---:|---:|---|
| GLASS corrected cascade, reliability | 8,033 | 0 | 0 | — | — |
| GLASS corrected cascade, margin | 8,033 | 279 | 0 | — | — |
| GLASS standalone | 27,844 | 0 | 0 | — | — |
| OPAQUE corrected cascade, reliability | 3,712 | 0 | 0 | — | — |
| OPAQUE corrected cascade, margin | 3,712 | 268 | 0 | — | — |
| OPAQUE standalone | 27,833 | 2,211 | 2,211 | [0.6671, 0.7482] | 0.7482 / 0.4501 / 0.9536 / 0.5423 |

The executed policies' own nested candidates, at their locked cuts:

| Policy | Candidate | Coverage | Precision | NPV | Eff. recall | Selective risk | Meets every floor at ≥ .50 |
|---|---|---:|---:|---:|---:|---:|---|
| GLASS-A0 | filter | 0.6690 | 0.3389 | 0.9587 | 0.6557 | 0.2756 | yes |
| GLASS-A0 | filter+pass1 | 0.6888 | 0.3389 | 0.9582 | 0.6557 | 0.2709 | yes |
| GLASS-A0 | filter+pass1+pass2 | 0.6888 | 0.3389 | 0.9582 | 0.6557 | 0.2709 | yes |
| G-1 | filter | 0.6690 | 0.3389 | 0.9587 | 0.6557 | 0.2756 | yes |
| G-1 | filter+pass1 | 0.6900 | 0.3389 | 0.9580 | 0.6557 | 0.2708 | yes |
| G-1 | filter+pass1+pass2 | 0.6900 | 0.3389 | 0.9580 | 0.6557 | 0.2708 | yes |
| R-1 | as locked | 0.6950 | 0.3362 | 0.9581 | 0.6578 | 0.2722 | yes |
| R-1 | filter | 0.6690 | 0.3389 | 0.9587 | 0.6557 | 0.2756 | yes |
| R-1 | filter+pass1 | 0.7102 | 0.3389 | 0.9576 | 0.6557 | 0.2660 | yes |
| R-1 | filter+pass1+pass2 | 0.7136 | 0.3353 | 0.9576 | 0.6584 | 0.2690 | yes |
| OPAQUE-B0 | joint | 0.8191 | 0.4494 | 0.9511 | 0.5418 | 0.1747 | no |
| OPAQUE-B0 | negative_head | 0.6800 | — | 0.9511 | 0.0000 | 0.0978 | no |
| OPAQUE-B0 | positive_head | 0.1391 | 0.4494 | — | 0.5418 | 0.5506 | no |
| OPAQUE-A0 | joint | 0.5921 | 0.4453 | 0.9600 | 0.5423 | 0.1928 | no |
| OPAQUE-A0 | pass1 | 0.4515 | — | 0.9600 | 0.0000 | 0.0801 | no |
| OPAQUE-A0 | pass2 | 0.1406 | 0.4453 | — | 0.5423 | 0.5547 | no |
| A0-L | joint | 0.7937 | 0.4471 | 0.9523 | 0.5399 | 0.1757 | no |
| A0-L | pass1 | 0.6543 | — | 0.9523 | 0.0000 | 0.0953 | no |
| A0-L | pass2 | 0.1394 | 0.4471 | — | 0.5399 | 0.5529 | no |

## 8. Error enrichment (descriptive)

The native calls' error rate on abstained rows over that on issued rows. The registered 2.0 is reported, not applied. The Mantel-Haenszel ratio compares like with like inside each native call class.

| Policy | Pooled | Native positive calls | Native negative calls | Mantel-Haenszel |
|---|---:|---:|---:|---:|
| GLASS-A0 | 3,502/9,969 ÷ 6,012/22,064 = 1.289 | 3,081/3,309 ÷ 5,431/7,898 = 1.354 | 421/6,660 ÷ 581/14,166 = 1.541 | 1.373 |
| G-1 | 3,467/9,930 ÷ 6,047/22,103 = 1.276 | 3,048/3,274 ÷ 5,464/7,933 = 1.352 | 419/6,656 ÷ 583/14,170 = 1.530 | 1.370 |
| R-1 | 3,276/9,770 ÷ 6,238/22,263 = 1.197 | 2,854/3,067 ÷ 5,658/8,140 = 1.339 | 422/6,703 ÷ 580/14,123 = 1.533 | 1.360 |
| OPAQUE-B0 | 1,142/5,794 ÷ 3,519/26,239 = 1.470 | 779/1,045 ÷ 2,454/4,457 = 1.354 | 363/4,749 ÷ 1,065/21,782 = 1.563 | 1.415 |
| OPAQUE-A0 | 1,589/13,066 ÷ 3,072/18,967 = 0.751 | 743/1,010 ÷ 2,490/4,492 = 1.327 | 846/12,056 ÷ 582/14,475 = 1.745 | 1.480 |
| A0-L | 1,199/6,609 ÷ 3,462/25,424 = 1.332 | 773/1,049 ÷ 2,460/4,453 = 1.334 | 426/5,560 ÷ 1,002/20,971 = 1.604 | 1.417 |

## 9. Exact 95% intervals of the pooled shares

Clopper-Pearson, for row sampling only: they take the locks and the upstream models as given.

| Policy | Coverage | Precision | NPV | Eff. recall |
|---|---:|---:|---:|---:|
| GLASS C_ref | 0.6447 [0.6394, 0.6500] | 0.3299 [0.3191, 0.3409] | 0.9582 [0.9547, 0.9615] | 0.6438 [0.6281, 0.6592] |
| GLASS-A0 | 0.6888 [0.6837, 0.6939] | 0.3389 [0.3279, 0.3500] | 0.9582 [0.9548, 0.9613] | 0.6557 [0.6401, 0.6710] |
| G-1 | 0.6900 [0.6849, 0.6951] | 0.3389 [0.3279, 0.3500] | 0.9580 [0.9547, 0.9612] | 0.6557 [0.6401, 0.6710] |
| R-1 | 0.6950 [0.6899, 0.7000] | 0.3362 [0.3253, 0.3473] | 0.9581 [0.9548, 0.9612] | 0.6578 [0.6423, 0.6731] |
| OPAQUE C_ref | 0.7858 [0.7813, 0.7903] | 0.4588 [0.4437, 0.4739] | 0.9515 [0.9485, 0.9543] | 0.5256 [0.5093, 0.5418] |
| OPAQUE C_std | 0.8038 [0.7994, 0.8082] | 0.4438 [0.4295, 0.4582] | 0.9522 [0.9492, 0.9550] | 0.5618 [0.5456, 0.5779] |
| OPAQUE-B0 | 0.8191 [0.8149, 0.8233] | 0.4494 [0.4347, 0.4642] | 0.9511 [0.9482, 0.9539] | 0.5418 [0.5256, 0.5579] |
| OPAQUE-A0 | 0.5921 [0.5867, 0.5975] | 0.4453 [0.4307, 0.4599] | 0.9600 [0.9566, 0.9631] | 0.5423 [0.5261, 0.5585] |
| A0-L | 0.7937 [0.7892, 0.7981] | 0.4471 [0.4325, 0.4619] | 0.9523 [0.9494, 0.9552] | 0.5399 [0.5237, 0.5561] |

## 10. Folds: locks, cuts, rules and support

Cuts and rules were chosen on fitting rows. Outer values are descriptive. For GLASS, "issues through" names the last stage the fold's lock lets issue calls: rules can be selected and still not be used.

### GLASS-A0

| Fold | Lock | Cuts | Issues through | Pass 1 rules (rows/subscribers) | Pass 2 rules (rows/subscribers) | Outer coverage / precision / NPV / recall | Retained subscribers / others |
|---|---|---|---|---|---|---:|---:|
| 0 | locked | negative 0.0522, positive 0.0902 | filter+pass1 | behav_hot=1 & disagree=0 & jed_hot=0 (404/15) | none | 0.665 / 0.367 / 0.959 / 0.634 | 591 / 3,668 |
| 1 | locked | negative 0.0625, positive 0.0746 | filter+pass1 | behav_warm=0 & campaign_heavy=1 & dow_mid=0 (300/12) | none | 0.756 / 0.303 / 0.955 / 0.682 | 647 / 4,202 |
| 2 | locked | negative 0.0544, positive 0.0906 | filter+pass1 | behav_warm=0 & campaign_heavy=0 & dow_mid=1 (547/24); behav_warm=0 & campaign_heavy=1 & dow_hot=0 (501/20) | none | 0.673 / 0.342 / 0.959 / 0.659 | 606 / 3,698 |
| 3 | infeasible | negative 0.0519, positive 0.0906 | — | campaign_heavy=1 & dow_low=0 & jed_hot=0 (381/16) | none | 0.642 / 0.375 / 0.958 / 0.643 | 596 / 3,522 |
| 4 | locked | negative 0.0510, positive 0.0903 | filter+pass1 | campaign_heavy=1 & dow_low=0 & jed_hot=0 (401/16); campaign_heavy=1 & dow_hot=0 & lr_vote=0 (407/18) | none | 0.708 / 0.321 / 0.960 / 0.660 | 608 / 3,926 |

### G-1

| Fold | Lock | Cuts | Issues through | Pass 1 rules (rows/subscribers) | Pass 2 rules (rows/subscribers) | Outer coverage / precision / NPV / recall | Retained subscribers / others |
|---|---|---|---|---|---|---:|---:|
| 0 | infeasible | negative 0.0522, positive 0.0902 | — | behav_warm=0 & dow_mid=1 & jed_hot=0 (403/21); behav_hot=1 & dow_mid=0 & lr_vote=0 (350/11); behav_hot=0 & dow_mid=1 & nsd_elevated=0 (405/23) | none | 0.682 / 0.367 / 0.958 / 0.634 | 597 / 3,772 |
| 1 | infeasible | negative 0.0625, positive 0.0742 | — | none | none | 0.745 / 0.303 / 0.955 / 0.682 | 645 / 4,133 |
| 2 | locked | negative 0.0544, positive 0.0906 | filter+pass1 | behav_warm=0 & campaign_heavy=0 & dow_mid=1 (547/24); behav_warm=0 & campaign_heavy=1 & dow_hot=0 (501/20) | none | 0.673 / 0.342 / 0.959 / 0.659 | 606 / 3,698 |
| 3 | infeasible | negative 0.0519, positive 0.0896 | — | campaign_heavy=1 & dow_low=0 & jed_hot=0 (381/16) | none | 0.642 / 0.375 / 0.958 / 0.643 | 596 / 3,522 |
| 4 | locked | negative 0.0510, positive 0.0896 | filter+pass1 | campaign_heavy=1 & dow_low=0 & jed_hot=0 (401/16); campaign_heavy=1 & dow_hot=0 & lr_vote=0 (407/18) | none | 0.708 / 0.321 / 0.960 / 0.660 | 608 / 3,926 |

### G-2

| Fold | Lock | Cuts | Issues through | Pass 1 rules (rows/subscribers) | Pass 2 rules (rows/subscribers) | Outer coverage / precision / NPV / recall | Retained subscribers / others |
|---|---|---|---|---|---|---:|---:|
| 0 | locked | negative 0.0522, positive 0.0902 | filter+pass1 | behav_hot=1 & disagree=0 & jed_hot=0 (404/15) | none | not scored | — |
| 1 | locked | negative 0.0625, positive 0.0746 | filter+pass1 | behav_warm=0 & campaign_heavy=1 & dow_mid=0 (300/12) | none | not scored | — |
| 2 | locked | negative 0.0544, positive 0.0906 | filter+pass1 | behav_warm=0 & campaign_heavy=0 & dow_mid=1 (547/24); behav_warm=0 & campaign_heavy=1 & dow_hot=0 (501/20) | none | not scored | — |
| 3 | infeasible | negative 0.0519, positive 0.0906 | — | campaign_heavy=1 & dow_low=0 & jed_hot=0 (381/16) | none | not scored | — |
| 4 | locked | negative 0.0510, positive 0.0903 | filter+pass1 | campaign_heavy=1 & dow_low=0 & jed_hot=0 (401/16); campaign_heavy=1 & dow_hot=0 & lr_vote=0 (407/18) | none | not scored | — |

### R-1

| Fold | Lock | Cuts | Issues through | Pass 1 rules (rows/subscribers) | Pass 2 rules (rows/subscribers) | Outer coverage / precision / NPV / recall | Retained subscribers / others |
|---|---|---|---|---|---|---:|---:|
| 0 | locked | negative 0.0522, positive 0.0902 | filter+pass1+pass2 | behav_hot=1 & dow_cold=1 & nsd_elevated=0 (491/28); behav_hot=1 & disagree=0 & dow_mid=0 (391/15); behav_warm=0 & campaign_heavy=0 & dow_mid=1 (420/21); behav_hot=0 & dow_mid=1 & nsd_elevated=0 (414/23); campaign_heavy=1 & dow_low=0 & jed_transition=0 (317/16) | behav_warm=1 & ebmprob_mid=0 & jed_warm=1 (127/19); behav_hot=0 & jed_transition=0 & nsd_hot=1 (43/11); ebmprob_low=0 & lrprob_high=0 & nsd_hot=1 (19/9) | 0.706 / 0.360 / 0.957 / 0.638 | 607 / 3,914 |
| 1 | locked | negative 0.0625, positive 0.0746 | filter+pass1+pass2 | campaign_heavy=1 & dow_mid=0 & nsd_elevated=0 (349/17) | jed_cold=1 & nsd_hot=1 (20/10); behav_hot=0 & ebmprob_mid=1 & nsd_hot=1 (89/18); dow_cold=1 & ebmprob_low=0 & nsd_hot=1 (47/15); dow_mid=1 & ebmprob_high=0 & jed_cold=1 (93/15) | 0.762 / 0.298 / 0.955 / 0.682 | 648 / 4,240 |
| 2 | locked | negative 0.0544, positive 0.0906 | filter | campaign_heavy=1 & dow_mid=0 & nsd_hot=0 (533/24); campaign_moderate=0 & cci_hot2=0 & dow_mid=1 (530/27); behav_hot=0 & dow_mid=1 & lr_vote=0 (525/27) | disagree=0 & ebmprob_low=0 & nsd_hot=1 (47/18); cci_dead_mid=0 & ebmprob_high=1 & lrprob_mid=1 (82/13); ebmprob_high=0 & lrprob_mid=0 & nsd_hot=1 (54/12); behav_cold=1 & ebmprob_high=0 & nsd_hot=1 (47/11) | 0.640 / 0.342 / 0.960 / 0.659 | 596 / 3,499 |
| 3 | locked | negative 0.0519, positive 0.0906 | filter+pass1+pass2 | behav_hot=1 & disagree=0 & dow_hot=0 (488/26); campaign_heavy=1 & dow_low=0 & jed_hot=0 (381/16); dow_low=0 & jed_transition=1 & nsd_hot=0 (400/20) | ebmprob_low=0 & jed_transition=0 & nsd_hot=1 (72/15) | 0.683 / 0.374 / 0.958 / 0.650 | 612 / 3,763 |
| 4 | locked | negative 0.0510, positive 0.0903 | filter | behav_hot=1 & ebmprob_high=0 & nsd_elevated=0 (605/31); dow_low=0 & eci_warm=0 & jed_transition=1 (511/28); behav_hot=1 & campaign_heavy=0 & disagree=0 (450/24); campaign_heavy=1 & dow_low=0 & eci_warm=0 (401/16); campaign_heavy=1 & disagree=0 & dow_hot=0 (407/18) | behav_warm=1 & disagree=0 & lrprob_high=1 (98/17); dow_low=0 & ebmprob_high=1 & nsd_hot=1 (95/15); ebmprob_low=0 & lrprob_high=0 & nsd_hot=1 (22/9) | 0.684 / 0.321 / 0.961 / 0.660 | 599 / 3,785 |

### OPAQUE-B0

| Fold | Lock | Cuts | Outer coverage / precision / NPV / recall | Retained subscribers / others |
|---|---|---|---:|---:|
| 0 | locked | negative 0.4190, positive 0.3359 | 0.778 / 0.467 / 0.951 / 0.514 | 584 / 4,400 |
| 1 | locked | negative 0.3993, positive 0.3510 | 0.821 / 0.448 / 0.951 / 0.551 | 623 / 4,642 |
| 2 | locked | negative 0.4106, positive 0.3032 | 0.842 / 0.445 / 0.953 / 0.559 | 624 / 4,767 |
| 3 | locked | negative 0.4054, positive 0.3367 | 0.801 / 0.441 / 0.952 / 0.557 | 613 / 4,519 |
| 4 | locked | negative 0.4139, positive 0.3178 | 0.854 / 0.449 / 0.949 / 0.527 | 624 / 4,843 |

### OPAQUE-A0

| Fold | Lock | Cuts | Outer coverage / precision / NPV / recall | Retained subscribers / others |
|---|---|---|---:|---:|
| 0 | locked | pass1 0.2982, pass2 0.6507 | 0.618 / 0.441 / 0.958 / 0.544 | 529 / 3,432 |
| 1 | locked | pass1 0.2867, pass2 0.6637 | 0.584 / 0.448 / 0.961 / 0.539 | 511 / 3,234 |
| 2 | locked | pass1 0.3023, pass2 0.6690 | 0.604 / 0.440 / 0.959 / 0.557 | 531 / 3,336 |
| 3 | locked | pass1 0.2979, pass2 0.6137 | 0.608 / 0.451 / 0.960 / 0.535 | 517 / 3,378 |
| 4 | locked | pass1 0.2948, pass2 0.6299 | 0.546 / 0.447 / 0.962 / 0.537 | 496 / 3,003 |

### A0-L

| Fold | Lock | Cuts | Outer coverage / precision / NPV / recall | Retained subscribers / others |
|---|---|---|---:|---:|
| 0 | locked | pass1 0.3559, pass2 0.5477 | 0.837 / 0.447 / 0.949 / 0.533 | 621 / 4,741 |
| 1 | infeasible | pass1 0.3704, pass2 0.5639 | 0.832 / 0.453 / 0.949 / 0.542 | 627 / 4,707 |
| 2 | locked | pass1 0.3541, pass2 0.5757 | 0.787 / 0.440 / 0.956 / 0.559 | 595 / 4,440 |
| 3 | locked | pass1 0.3696, pass2 0.5221 | 0.790 / 0.450 / 0.953 / 0.538 | 594 / 4,469 |
| 4 | locked | pass1 0.3546, pass2 0.5272 | 0.723 / 0.446 / 0.955 / 0.527 | 558 / 4,072 |

## 11. Compute against the ceilings

Read from the lock records, added up again from every fit attempt, and held against the registered ceiling of the allocation that ran it.

| Policy | Run in | Allocation | Work against its ceiling | Made of | Seconds | Seconds ceiling |
|---|---|---|---|---|---:|---:|
| GLASS-A0 | Commit 2 | first evaluation | 5 of 10 two-pass fits | 56 CBC phases, 536.7 s of the seconds | 1,363.4 | 16,200 |
| G-1 | Commit 4 | iteration 1 | 5 of 10 two-pass fits | 58 CBC phases, 551.7 s of the seconds | 1,416.1 | 16,200 |
| G-2 | Commit 4 | iteration 2 | 5 of 10 two-pass fits | 59 CBC phases, 550.6 s of the seconds | 1,364.9 | 16,200 |
| R-1 | Commit 4 | amendment 1.2.0, outside the cycle | 5 of 10 two-pass fits | 70 CBC phases, 995.6 s of the seconds | 2,356.1 | 16,200 |
| OPAQUE-B0 | Commit 3 | first evaluation | 40 of 60 boosters in 5 fold fits | per fold: 2 Meta heads x (3 inner fits + 1 deployment fit) | 31.4 | 3,600 |
| OPAQUE-A0 | Commit 3 | first evaluation | 185 of 200 forests in 5 fold fits | per fold: 5 Pass 1 + 25 nested eligibility + 5 Pass 2 + 2 deployment forests | 1,089.9 | 3,600 |
| A0-L | Commit 4 | iteration 1 | 185 of 200 forests in 5 fold fits | per fold: 5 Pass 1 + 25 nested eligibility + 5 Pass 2 + 2 deployment forests | 1,147.1 | 3,600 |

| Arm | Allocation | Configurations | Policies | Seconds | Seconds ceiling |
|---|---|---|---|---:|---:|
| GLASS | first evaluation | 1 of 1 | GLASS-A0 | 1,363.4 | 16,200 |
| GLASS | iteration 1 | 1 of 2 | G-1 | 1,416.1 | 16,200 |
| GLASS | iteration 2 | 1 of 2 | G-2 | 1,364.9 | 16,200 |
| GLASS | amendment 1.2.0, outside the cycle | 1 of 1 | R-1 | 2,356.1 | 16,200 |
| OPAQUE | first evaluation | 2 of 2 | OPAQUE-B0, OPAQUE-A0 | 1,121.3 | 3,600 |
| OPAQUE | iteration 1 | 1 of 4 | A0-L | 1,147.1 | 3,600 |

* **Totals.** GLASS 4 configurations, 20 fold fits, 6,500.5 s; OPAQUE 3 configurations, 15 fold fits, 2,268.4 s.
* **Attempts.** 35 fit attempts, 0 failed or interrupted, 0 repeated. A failed one would have counted.
* **Where the ceilings come from.** Contract 1.0.0 set them in Commit 1, from PR 47's Windows timings and before any PR 48 outcome. A GLASS two-pass fit had taken 844–1,508 s there, so the roadmap's starting two hours could not be relied on for five folds. The contract allows 10 fits per configuration, instead of 30, and 16,200 s per allocation. An OPAQUE forest configuration needs 185 forests, so it allows 200. Neither amendment raised a ceiling; 1.2.0 gave R-1 one configuration under the same limits.
* **What counts.** Every fold fit with its preparation, both Meta heads, every forest, every inner fit and every CBC phase. No probability calibration was fitted in PR 48: calibrated inputs are PR 47's. Choosing a cut is not a fit: each fold's lock record keeps its own cut selections, and none is charged.
* **Parents.** Every upstream score came from PR 47's stores by digest, with no upstream refit.
* **Why nothing was left to refine.** GLASS used 2 of its 2 iterations. OPAQUE used 1, and its second was not opened: no newly observed, named limitation (the person's decision). Amendment 1.2.0 allowed R-1 as one evaluation outside the cycle and nothing after it.
* **Unspent reserves.** Ablations 32,400 s (GLASS) and 3,600 s (OPAQUE), which belong to Phase 3; full training 5,400 s and 900 s, with no qualifying policy to spend them on; 0 of 5 GLASS contribution refits.
* **Optuna** was not used: 0 trials in either arm. A trial would be a configuration of its own, and every attempt above is a fold fit of a registered policy's only configuration.
* **Commit 5** fitted nothing and selected no cut.

## 12. Reading GLASS beside OPAQUE

**Equal opportunity to perform matters more than identical configuration.** Each policy was locked by the same rule on its own fitting rows, under its arm's own floors, so the two arms' cuts and settings are not meant to match. Performance objectives are matched, not numerical thresholds, and only within an arm. A direct GLASS–OPAQUE contrast belongs to PR 51.

**Predictive qualification and business utility are different questions.** A policy can fail these criteria and still be worth more, or less, once costs and customer values enter. Phase 3 answers that.

This is an interpretation, not a criterion, and it has three limits:
* **The effort was not equal.** Both arms worked under comparable registered rules. GLASS evaluated 4 configurations in 6,500 s and OPAQUE evaluated 3 configurations in 2,268 s. A gap here can reflect that difference.
* **Not every inherited setting came from fitting rows.** PR 48's own cuts, rules and locks did. OPAQUE-A0's and A0-L's forest profile was tuned in PR 37 on all training rows, the outer rows included, so part of OPAQUE-A0's result may come from that exposure. GLASS's inherited rule gates were set by hand in PRs 33–36 with historical out-of-fold results visible.
* **No ceiling is established** for either architecture.

## 13. Limits

* The outer rows were exposed before these results, and PR 48 has no unexposed population. Nothing here is evidence of generalization.
* The intervals take the locks, the upstream models and the fixed splits as given.
* Every verdict holds under the registered loss (FP 1, FN 2), floors and reviewer scenarios. None is an economic finding.
* The run recomputed 29 quantities of the committed records, and all agree.
