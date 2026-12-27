# PR 48 Commit 4, Step 4A — closure: the correction cycle, R-1 and the final dispositions

**Status: Step 4A is complete.**

* Iteration 1 is complete for both arms: neither correction qualified, and both are preserved.
* OPAQUE's cycle closed by your decision (stopping S4, not opened).
* GLASS's iteration 2, G-2, recorded `no_op_S3` (record 21; [G-2 outcome](glass_g2.md#11-outcome)).
* R-1, the one refinement amendment 1.2.0 authorized outside the cycle, recorded `scored` (refinement-ledger record 3; [R-1 outcome](glass_r1.md#16-outcome)). With it, GLASS's Pass 2 became an operational symbolic positive decision mechanism, with modest held-out value.

No registered criterion, threshold, comparator or sealed record was changed. No fit, configuration, outer evaluation or economic computation was added beyond the registered runs. Commit 4 remains one Git commit with Steps 4A and 4B.

Sections A–L close Step 4A as a whole. Sections 1–13 keep the Run B record of the correction cycle, with its final audit and requirements updated.

Contents:

* [A. Step 4A at a glance](#a-step-4a-at-a-glance)
* [B. GLASS: from an inactive Pass 2 to an operational symbolic positive decision](#b-glass-from-an-inactive-pass-2-to-an-operational-symbolic-positive-decision)
* [C. Inherited and revised configuration parameters](#c-inherited-and-revised-configuration-parameters)
* [D. Why the inherited configuration restricted Pass 2](#d-why-the-inherited-configuration-restricted-pass-2)
* [E. Rule, union and integrated requirements](#e-rule-union-and-integrated-requirements)
* [F. Pass 1 and Pass 2 contributions](#f-pass-1-and-pass-2-contributions)
* [G. Fitting feasibility against held-out development performance](#g-fitting-feasibility-against-held-out-development-performance)
* [H. Subscriber recovery, false positives, coverage and abstention](#h-subscriber-recovery-false-positives-coverage-and-abstention)
* [I. OPAQUE: dispositions](#i-opaque-dispositions)
* [J. Qualification, preservation and economic viability kept apart](#j-qualification-preservation-and-economic-viability-kept-apart)
* [K. Remaining limitations and comparator restrictions](#k-remaining-limitations-and-comparator-restrictions)
* [L. Computational expenditure and reproducibility](#l-computational-expenditure-and-reproducibility)

1. [Records](#1-records)
2. [G-1 results (GLASS)](#2-g-1-results-glass)
3. [A0-L results (OPAQUE)](#3-a0-l-results-opaque)
4. [Pooled outer descriptive results](#4-pooled-outer-descriptive-results)
5. [Expectations against results](#5-expectations-against-results)
6. [Dispositions](#6-dispositions)
7. [The correction cycle: OPAQUE closed, GLASS iteration 2 opened](#7-the-correction-cycle-opaque-closed-glass-iteration-2-opened)
8. [Methodological limitations](#8-methodological-limitations)
9. [Scientific conclusions](#9-scientific-conclusions)
10. [LR/EBM disagreement (figure)](#10-lrebm-disagreement-figure)
11. [Final Step 4A audit](#11-final-step-4a-audit)
12. [Module naming (PR 50)](#12-module-naming-pr-50)
13. [Step 4A requirements](#13-step-4a-requirements)

## A. Step 4A at a glance

| Arm | Configuration | Records | Outcome | Charged | Qualification |
|---|---|---|---|---|---|
| GLASS | GLASS-A0 (Commit 2) | Commit 2 run | infeasible (fold 3, 15 subscribers short) | 5 fits, 1,363.4 s | not qualified |
| GLASS | G-1, iteration 1 (extended positive filter grid) | registry 6, 13, 15 | `infeasible_S2` (folds 0, 1, 3) | 5 fits, 1,416.1 s | not qualified |
| GLASS | G-2, iteration 2 (Pass 2 candidate-stage gates) | registry 17, 18, 20, 21 | `no_op_S3` | 5 fits, 1,364.9 s | not qualified |
| GLASS | R-1, refinement (amendment 1.2.0; diagnostic) | refinement ledger 1–3 | `scored` (every fold locked; pooled floors met) | 5 fits, 2,356.1 s | inconclusive, not qualified (no exact comparator) |
| OPAQUE | OPAQUE-B0, OPAQUE-A0 (Commit 3) | Commit 3 run | `failed` (R1, R2, enrichment); constraints near-feasible | 10 fits, 1,121.3 s | not qualified |
| OPAQUE | A0-L, iteration 1 (leakage cap non-binding) | registry 7, 14, 16 | `infeasible_S2` (fold 1) | 5 fits (185 forests), 1,147.1 s | not qualified |
| OPAQUE | second iteration | registry 19 | closed (stopping S4, your decision) | none | |
| both | GLASS-B, OPAQUE-C, feature-conditioned abstention | registry 10–12 | unopened (E3 and feature-region screens negative) | none | |

* **Step 4A is complete.** Every registered iteration and the one refinement are resolved, recorded and documented. No configuration change, fit or evaluation follows in Step 4A.
* **No registered criterion moved.** No criterion, threshold, comparator, sealed record or historical disposition was changed retrospectively. Amendment 1.2.0 added one prospectively registered evaluation outside the cycle.
* **Commit 4 stays one commit** with Steps 4A and 4B.

![GLASS Pass 2 progression](../../figures/pr48_step4a_progression.png)

*Figure. GLASS Pass 2 from inactive (GLASS-A0, G-1, G-2) to operational (R-1) ([data](../../figures/pr48_step4a_progression.json), [table](../../figures/pr48_step4a_progression.md), [script](../../figures/pr48_step4a_closure.py)). A is fitting-side; B and C are the descriptive outer development evaluation.*

## B. GLASS: from an inactive Pass 2 to an operational symbolic positive decision

GLASS-A0's symbolic arbiter has two passes over the EBM filter's uncertain band. Pass 1 issues NOT SUBSCRIBE, and Pass 2 SUBSCRIBE. Until R-1, Pass 2 never issued a call.

| Step | What changed | What happened | Why |
|---|---|---|---|
| GLASS-A0 (Commit 2) | — | Pass 2 empty in every fold; fold 3 infeasible | no Pass 2 rule survived the inherited gates |
| G-1 (iteration 1) | positive filter grid below the precision floor | no outer positive call changed; folds 0, 1 infeasible | levels below the plateau did not transfer across blocks. The first gate record showed all 500 Pass 2 candidates failing precision and the recall cap. |
| G-2 (iteration 2) | the per-rule Pass 2 constraints applied at depth 2 before pruning | admissible candidates reached the selector (40, 42, 66 in folds 0–2), but no selection met the union obligations; every lock equalled Commit 2's | no union of ≥ 75 rows reaches precision 0.33 in any fold (proven, zero fits) |
| R-1 (refinement) | unpruned depth-2 search; looser rule, union and Pass 1 obligations | Pass 2 selected 1–4 rules in every fold; locked with both passes in folds 0, 1, 3; 80 outer positive calls, 8 subscribers | the obligations were set where the frontier showed both passes participate |

**The transition.** Pass 2 is now an operational symbolic positive decision mechanism: in R-1 it selects named rules in every fold and issues traceable positive calls on outer rows. Its held-out precision, though, is 0.100 (8 subscribers, 72 false positives), against 0.200–0.208 in-sample. The improvement it brings is modest, and it is reported as such ([R-1 outcome](glass_r1.md#16-outcome)).

## C. Inherited and revised configuration parameters

| Parameter | Inherited (PR 47 / GLASS-A0) | G-1 | G-2 | R-1 |
|---|---|---|---|---|
| EBM positive filter grid | certainty levels from the floor (330) | extended below 330 | inherited | inherited |
| Depth-2 Pass 2 search | structural checks only; beam 100 by TP⁴ / (P³ N) | inherited | per-rule constraints before pruning | every structurally valid rule with support ≥ 15 kept |
| Depth-3 beam | 100 | 100 | 100 | 100 |
| Pass 2 rule precision / support | ≥ 0.20 / ≥ 25 | inherited | inherited | ≥ 0.15 / ≥ 15 |
| Pass 2 recall bounds | 0.01–0.35 (rescaled) | inherited | inherited | inherited |
| Pass 2 union precision / support | ≥ 0.33 / ≥ 75 rows | inherited | inherited | ≥ 0.20 / ≥ 50 rows |
| Minimum Pass 2 rules | 2 | 2 | 2 | 1 |
| Novelty | 0.25 | inherited | inherited | inherited |
| Pass 1 union NPV | ≥ 0.957 | inherited | inherited | ≥ 0.95 |
| Pass 1 per-rule gates (precision, leakage) | inherited | inherited | inherited | inherited |
| Fold lock floors (precision / NPV / effective recall) | 0.33 / 0.957 / 0.63 | requirements | requirements | evaluation references |

## D. Why the inherited configuration restricted Pass 2

1. **Candidate generation.** The beam score recall³ × precision × coverage equals TP⁴ / (P³ N), so rules are ranked by the subscribers they capture. Depth-2 rules met no quality check, so the beam of 100 filled with broad, imprecise rules. G-1's gate record shows the result: 500 of 500 candidates failed the precision floor and the recall cap. (Audit findings 7–8, §11.)
2. **Union obligations.** Over every admissible rule of the depth-3 language, CBC proves that no union of ≥ 75 rows reaches precision 0.33 in any fold. The best attainable at 75 rows is 0.21–0.31 ([R-1 §4](glass_r1.md#4-pass-2-under-the-registered-obligations)).
3. **Cardinality and reachability.** The two-rule minimum bound folds 0 and 4. G-2's depth-2 gate could not reach the optimum in folds 1 and 4.
4. **Fold 3's language ceiling.** No union at precision 0.33 exists there at the registered per-rule floors.
5. **The population.** The EBM-filter band holds about 6–7% subscribers and no large precise segment.
6. **Pass 1.** It sits at the integrated NPV floor, and removing it changes the Pass 2 bound by 0–2 subscribers, so Pass 1 did not restrict Pass 2.

## E. Rule, union and integrated requirements

| Level | Requirement | Registered | R-1 | Evaluated on |
|---|---|---|---|---|
| Individual rule | precision, support, recall bounds, coverage cap | Pass 2 ≥ 0.20, ≥ 25 rows | ≥ 0.15, ≥ 15 rows | the rule's own rows of the selector's population (the OOF Pass 1 remainder) |
| Union (collective) | union precision, union support, rule count, novelty | ≥ 0.33, ≥ 75 rows, ≥ 2 rules; Pass 1 NPV ≥ 0.957 | ≥ 0.20, ≥ 50 rows, ≥ 1 rule; Pass 1 NPV ≥ 0.95 | the union of the selected rules on the same population |
| Integrated system | the fold lock's floors over filter + passes | precision 0.33, NPV 0.957, effective recall 0.63 | the same, as references | the fold's fitting rows, nested candidates (filter, + Pass 1, + Pass 2) |

* **Different numbers for the same rules.** The selector's population and the lock's fitting rows differ. R-1's fold 1 union has precision 0.200 on the selector's population (210 rows) and 0.197 on the lock's fitting path (213 rows). That gap is a difference of population, not an error.
* **A rule can pass and a union fail.** G-2 showed it: every rule eligible, no union feasible.
* **A union can pass and the system fail.** R-1 showed it: folds 2 and 4 met both passes' obligations, yet their integrated NPV (0.9569, 0.9568) fell below 0.957, so their locks fell back to the filter alone.

## F. Pass 1 and Pass 2 contributions

![R-1 symbolic routing](../../figures/pr48_step4a_r1_routing.png)

*Figure. R-1's symbolic passes, fitting side (hollow) against outer development (filled, Wilson 95%), by fold ([table](../../figures/pr48_step4a_r1_routing.md)).*

| Pass | Fitting side (R-1) | Outer, locked policy | Outer, every fold (descriptive) | GLASS-A0 outer |
|---|---|---|---|---|
| Pass 1 (NOT SUBSCRIBE) | union NPV 0.950–0.953; 349–1,629 rows per fold | 752 rows, 41 leaked, NPV 0.945 | 1,320 rows, 72 leaked, NPV 0.945 | 633 rows, 35 leaked, NPV 0.945 |
| Pass 2 (SUBSCRIBE) | union precision 0.200–0.208; 72–210 rows per fold | 80 rows, 8 TP, 72 FP, precision 0.100 | 107 rows, 10 TP, 97 FP, precision 0.093 | none |

* **Pass 1 held out of sample.** It kept GLASS-A0's pooled outer NPV of 0.945 while routing 19% more rows.
* **Pass 2 did not.** Its outer precision is about 1.4–1.5 times the band's subscriber rate, half its 0.20 obligation, and below the registered loss's 1/3 break-even. Fold 4's Pass 2 issued no outer call: its score-predicate edges fell between the outer EBM's calibration steps ([R-1 §16.6](glass_r1.md#166-why-pass-2-shrank)).

## G. Fitting feasibility against held-out development performance

| | Fitting side | Outer development |
|---|---|---|
| What it is | in-sample: cuts, rules and locks are chosen on these rows | the 32,033 common outer rows, never used to fit, but labels released at the comparator release (record 8) |
| What it decides | the fold lock (registered) | nothing: descriptive, plus the registered comparator contrasts |
| GLASS-A0 | 4 of 5 folds feasible | coverage 0.689, precision 0.339 |
| G-1 | 2 of 5 folds feasible | 0.690 / 0.339 |
| G-2 | as GLASS-A0 | not scored (`no_op_S3`) |
| R-1 | 5 of 5 folds feasible | 0.695 / 0.336; NPV 0.958; effective recall 0.658 |

Feasibility on fitting rows is necessary for a lock, but it does not forecast out-of-sample precision. R-1's Pass 2 is the clearest case: feasible in-sample in every fold, at 0.100 outer. Neither side is independent generalization evidence: PR 48 has no unexposed population.

## H. Subscriber recovery, false positives, coverage and abstention

Pooled over the 32,033 outer rows (3,697 subscribers):

| | GLASS-A0 | G-1 | A0-L | R-1 |
|---|---|---|---|---|
| Coverage / abstained rows | 0.689 / 9,969 | 0.690 / 9,930 | 0.794 / 6,609 | 0.695 / 9,770 |
| Subscribers called (TP) / effective recall | 2,424 / 0.656 | 2,424 / 0.656 | 1,996 / 0.540 | 2,432 / 0.658 |
| False positives | 4,729 | 4,729 | 2,468 | 4,801 |
| Missed subscribers among issued negatives (FN) | 624 | 628 | 999 | 630 |
| Subscribers abstained | 649 | 645 | 702 | 635 |

* **R-1 against GLASS-A0:** +8 subscribers called, +72 false positives, +6 missed subscribers, 199 fewer abstentions.
* **Against the native PR 47 cascade** (every row called; effective recall 0.729): R-1's Pass 2 recovered 3 subscribers the native cascade missed, and introduced 4 false positives it did not make. Pass 1 corrected 366 native false positives and lost 22 subscribers the native cascade had found.
* **A0-L** is OPAQUE's arm, shown for scale: its cap removal bought +0.20 coverage at the cost of 420 more missed subscribers than OPAQUE-A0 (§3–§4).

## I. OPAQUE: dispositions

* **OPAQUE-B0 and OPAQUE-A0 (Commit 3).** Both `failed`, and neither qualifies: they miss R1, R2 and error enrichment, and their constraint criterion is `inconclusive: near-feasible`. The corrected OPAQUE reference stays in place.
* **A0-L (iteration 1).** `infeasible_S2` (fold 1's effective recall 0.5122 < 0.52). It realised +0.20 outer coverage at the NPV floor; that trade-off is preserved for Phase 3 (§3, §4, §6).
* **Second iteration.** Closed by your decision (stopping S4, record 19). OPAQUE-C stayed unopened (E3 negative).

## J. Qualification, preservation and economic viability kept apart

| Policy | Predictive qualification | Experimental preservation | Phase 3 designation | Economic viability |
|---|---|---|---|---|
| GLASS-A0, OPAQUE-B0, OPAQUE-A0 | not qualified | preserved | none recorded at Commits 2–3; decided in [Commit 5](../step5_operating_policies.md#4-phase-3-designation) | not assessed |
| G-1, A0-L | not qualified (`infeasible_S2`) | preserved | not designated (`unproductive`) | not assessed |
| G-2 | not qualified (`no_op_S3`; no outer scoring) | preserved | not designated | not assessed |
| R-1 | not qualified (`inconclusive: no exact comparator`), although it meets the pooled floors | preserved | not designated by PR 48 (amendment 1.2.0, `dispositions.designation`) | not assessed |

* **Every PR 48 verdict is predictive.** It holds under the registered statistical loss (FP 1, FN 2), the floors and the reviewer scenarios, and is not an economic finding.
* **R-1 meets all three pooled GLASS floors**, without any tolerance (precision 0.336, NPV 0.958 and effective recall 0.658 against 0.33, 0.957 and 0.63). Its verdict is inconclusive, not failed: qualification also needs an improvement over an exact comparator, and none exists.
* **R-1's Pass 2 precision of 0.100, below 1/3,** means its Pass 2 calls lose under that loss. That is not evidence about business value, which Phase 3 owns.
* **No architecture is retired**, and failing a criterion removes nothing from preservation (`scope.verdict_scope.consequence`).

## K. Remaining limitations and comparator restrictions

* **No exact comparator.** Every comparator was locked at a floor boundary and landed just below one floor on the outer rows (§8). The primary claim is therefore not assessable for any Commit 4 candidate. R-1's coverage +0.050 against GLASS C_ref is a contrast against a near-feasible comparator, not a qualifying one.
* **In-sample selection.** Pass 2 rules are chosen and scored on the same rows. At union precision 0.20 the permutation null reached comparable counts in three folds, and the outer result confirmed the shrinkage.
* **Score-predicate transfer.** Score predicates are cut on cross-fitted fitting scores and applied to the outer fold model's calibrated scores. This is the inherited PR 47 construction, which no Step 4A configuration changed.
* **Development evidence only.** Outer labels were exposed at the comparator release. No result is independent or chronological generalization.
* **One router configuration.** Every GLASS verdict holds under the inherited PR 38 router configuration, with G-2's and R-1's changes only.
* **Not computed.** Model-removal ablations (Phase 3), matched-axis metrics (Commit 6) and any economic quantity (Phase 3).

## L. Computational expenditure and reproducibility

| Stage | Estimator fits | Charged seconds |
|---|---|---|
| Registration, comparators, screens, diagnostics, frontiers and figures | 0 | — |
| G-1 | 5 two-pass fits | 1,416.1 |
| A0-L | 5 fold fits (185 forests) | 1,147.1 |
| G-2 | 5 two-pass fits | 1,364.9 |
| R-1 | 5 two-pass fits | 2,356.1 |
| **Step 4A total** | **20 fold fits** | **6,284.2** |

Every fit completed on its first attempt within its ceilings; none was retried or interrupted. All registered limits were respected (GLASS: 10 fits and 16,200 s per configuration; OPAQUE: 3,600 s and 200 forests).

**Reproducibility evidence.**

* **Records.** The registry verifies (21 records, 47 sealed inputs unchanged, 8 array files) and so does the refinement ledger (3 records, sealed inputs and arrays). Every run record authenticates against its sidecar and its outcome.
* **Zero-fit replays.** The Step 4A comparison report rebuilt from the records here equals the Windows report exactly. The independent closing audit's 159 label-free checks all pass (§11): lock-rule choices, selection obligations, point arithmetic, ledger sums, and outer action and path counts against the sealed arrays.
* **The R-1 frontier** reproduced on Windows: identical proven statuses, permutation shares and replays, with differences only among alternative optima and time-limited incumbents.
* **Suite and audit.** The full suite passed on Windows (477 tests), and preservation audit revision 3 was clean after R-1.

## 1. Records

| Seq | Kind | Scope | Content SHA-256 | When (UTC) |
|---|---|---|---|---|
| 13 | correction_implementation | glass.iteration1 | `df353399…eb42` | 2026-12-23 08:33 |
| 14 | correction_implementation | opaque.iteration1 | `a91c6208…5a87` | 2026-12-23 08:33 |
| 15 | iteration_outcome | glass.iteration1 | `344f9970…5e79` | 2026-12-23 08:58 |
| 16 | iteration_outcome | opaque.iteration1 | `e93e2b96…e957` | 2026-12-23 09:19 |
| 17 | hypothesis | glass.iteration2 | `ab8d40e2…d794` | 2026-12-23 20:35 |
| 18 | second_iteration | glass | `89473239…4b35` (opened: iteration-2 hypothesis sealed) | 2026-12-23 20:36 |
| 19 | second_iteration | opaque | `34859e7f…28e5` (not opened: your decision) | 2026-12-23 20:36 |
| 20 | correction_implementation | glass.iteration2 | `f6a7840c…b038` | 2026-12-23 20:36 |
| 21 | iteration_outcome | glass.iteration2 | `ac5cb0d6…e61e` (`no_op_S3`) | 2026-12-23 21:02 |

**Refinement ledger** (`step4a_refinement/`, anchored to record 21): 1 amendment `ae3b8dd8…fc9c`, 2 refinement_implementation `cda03e7c…1fed`, 3 refinement_outcome `040962b9…fe1d` (`scored`), written 2026-12-24 05:34–06:19 UTC.

* **Run B.** Windows evidence `step4a_final/run_20261223_003239`, from 00:32 to 01:20 local time on 2026-12-23. Records 1–16 verify with all 40 sealed inputs unchanged and all 8 array files authenticated.
* **Correction runs.** `step4a_corrections/c4_20261223_003417` (G-1), `c4_20261223_005925` (A0-L), `iteration2/c4_20261223_123922` (G-2) and `refinement/c4_20261223_213927` (R-1) authenticate through their reservation and publication records. Their tracked records are the plan, locks, outer node, evaluation and five node receipts each.
* **Exposure.** The descriptive frontiers used the outer labels of the 32,033 common rows. Those labels were released at the comparator release (record 8), and both outcome records state the exposure. No other outer access occurred.

## 2. G-1 results (GLASS)

**Outcome: `infeasible_S2`.** Folds 0, 1 and 3 have no fitting lock. The disposition is `infeasible (stopping.S2): descriptive frontier only; no claim`.

* **S0 (zero fits).** The run reproduced GLASS-A0's Commit 2 filter exactly in every fold. Positive cuts changed in all five folds, so S0 was not a no-op, as the hypothesis expected.
* **Fits.** 5 two-pass ILP fits and no conditional repeat: 1,416 s of the 16,200 s ceiling. The longest fit took 520 s. No ceiling was reached.

**Fitting rows: honest nested decisions of the complete candidate (`filter+pass1+pass2`).**

Floors: precision 0.33, NPV 0.957, effective recall 0.63.

| Fold | G-1 status | Precision | NPV | Effective recall | TP / positives | Issued positives | GLASS-A0 (Commit 2) |
|---|---|---|---|---|---|---|---|
| 0 | infeasible | **0.3212** | 0.9579 | 0.6680 | 1,974 / 2,955 | 6,146 | locked: 0.3403, 1,934 TP, 5,683 issued |
| 1 | infeasible | **0.2878** | 0.9574 | 0.6769 | 1,997 / 2,950 | 6,938 | locked: 0.3536, 1,882 TP, 5,322 issued |
| 2 | locked | 0.3652 | 0.9574 | 0.6339 | 1,872 / 2,953 | 5,126 | identical lock |
| 3 | infeasible | 0.3583 | 0.9580 | **0.6252** | 1,845 / 2,951 | 5,149 | infeasible, identical point |
| 4 | locked | 0.3670 | 0.9578 | 0.6348 | 1,872 / 2,949 | 5,101 | identical lock |

**Mechanism.** The extended grid let the nested positive filter choose levels below 330 in most nested blocks: 315, 324 and 315 in fold 0, and 256–291 in fold 1. That lowered the block cuts slightly: in fold 0 from 0.0921 and 0.0909 to 0.0893 and 0.0877; in fold 1 from 0.0746–0.0854 to 0.0737–0.0742.

* **Folds 0 and 1.** A level is admitted on the pooled leave-one-block-out precision of the other blocks, so a held-out block's issued positives can fall below that pooled precision. In folds 0 and 1 the extra calls were mostly non-subscribers:
  * fold 0 added 463 calls holding 40 subscribers (8.6%);
  * fold 1 added 1,616 calls holding 115 subscribers (7.1%).

  Each fold's fitting precision fell below 0.33. This is the hypothesis's registered adverse effect: "levels chosen below the plateau boundaries may not transfer across blocks".
* **Fold 3.** The fold keeps exactly its 1,845 subscribers. Its nested cut moved from 0.0906 to 0.0896 in two blocks, but no fitting row's EBM score lies in that interval, so no honest decision changed. The shortfall of 15 subscribers against the 1,860 the recall floor needs is unchanged.
* **Folds 2 and 4.** Their lower nested levels changed no decision, so their locks equal Commit 2's.

**Gate rejections (`reporting.gate_rejections`; reporting only).** The recorder agreed with the solver's verdicts in every fold, with 0 problems.

| Pass | Candidates | Eligible | Rejections by gate (a candidate can fail several) |
|---|---|---|---|
| Pass 1 | 5,986 | 2,986 | rule leakage rate 3,000 (exactly 100 of the 200 candidates in every call); precision low 966 |
| Pass 2 | 500 | 0 | precision low 500 and recall high 500 (every candidate) |

**What the gates show.** Pass 2 never had an eligible rule in any fold. The remainder therefore adds no positive call, and GLASS's positive side is the filter alone. The rule-level leakage-rate gate is GLASS's own Pass 1 gate, which G-1 left unchanged as registered. It rejected exactly half of every Pass 1 call's candidates.

* These counts are the first record of GLASS's per-gate rejections. They close, for G-1's fits, the preservation gap the amendment lists first ("GLASS-A0's pre-gate candidate pools and per-candidate rejection reasons").
* They are descriptive and open nothing by themselves. Read with PR 47's generator code, they are the newly observed limitation behind G-2: the 100 candidates per fold were the beam's 100 rules capturing the most subscribers, so no admissible rule reached the gates ([G-2 investigation, §2](glass_g2.md#2-why-every-pass-2-candidate-failed)).

## 3. A0-L results (OPAQUE)

**Outcome: `infeasible_S2`.** Fold 1 has no fitting lock. The disposition is `infeasible (stopping.S2): descriptive frontier only; no claim`.

* **Fits.** 5 fold fits of 37 forests each, 185 forests in all, and no booster: 1,147 s of the 3,600 s ceiling. Each fold took 223–239 s. No ceiling was reached and no node was retried.

**Fitting rows (joint lock point).**

Floors: precision 0.45, NPV 0.952, effective recall 0.52.

| Fold | A0-L status | Coverage | NPV | Effective recall | Pass 1 FN | OPAQUE-A0 (Commit 3): coverage / NPV / ER / FN |
|---|---|---|---|---|---|---|
| 0 | locked | 0.8034 | 0.95204 | 0.5327 | 804 | 0.5794 / 0.9600 / 0.5367 / 443 |
| 1 | infeasible | 0.8139 | 0.95201 | **0.5122** | 832 | 0.5806 / 0.9611 / 0.5220 / 441 |
| 2 | locked | 0.7938 | 0.95204 | 0.5455 | 799 | 0.5686 / 0.9596 / 0.5415 / 442 |
| 3 | locked | 0.7925 | 0.95201 | 0.5540 | 795 | 0.5820 / 0.9607 / 0.5513 / 441 |
| 4 | locked | 0.7825 | 0.95204 | 0.5483 | 777 | 0.5785 / 0.9598 / 0.5568 / 442 |

* **The lifted cap.** With the leakage cap made non-binding, every Pass 1 band grew to the largest band meeting NPV 0.952: about 65% of rows, with 26–28% subscriber leakage against the old 15% cap.
* **Exact replication.** The refit reproduced the Step 4A Part C in-sample evidence exactly: the same Pass 1 false negatives per fold (804, 832, 799, 795, 777).
* **Fold 1.** Effective recall fell 0.0098 below its Commit 3 value. That took it under the 0.52 floor.
* **Band rejections (reporting only).**
  * Pass 1: 239,528 band candidates, 139,867 eligible; NPV rejected 98,618 and support rejected 1,578. The leakage-rate cap rejected none, as registered.
  * Pass 2: 19,355 candidates, 7,286 eligible; precision rejected 11,986 and support rejected 85.

## 4. Pooled outer descriptive results

All rows are the same 32,033 common outer rows with 3,697 subscribers. Every value is descriptive: an infeasible candidate has no locked operating point, so infeasible folds are traced with the complete candidate, and nothing here is a verdict.

| Policy | Coverage | Precision | NPV | Effective recall | Selective risk | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|
| GLASS-A0, Commit 2 (traced) | 0.6888 | 0.3389 | 0.9582 | 0.6557 | 0.2709 | 2,424 | 4,729 | 624 | 14,287 |
| **G-1** (traced) | 0.6900 | 0.3389 | 0.9580 | 0.6557 | 0.2708 | 2,424 | 4,729 | 628 | 14,322 |
| GLASS C_ref (near-feasible) | 0.6447 | 0.3299 | 0.9582 | 0.6438 | 0.2885 | | | | |
| OPAQUE-A0, Commit 3 | 0.5921 | 0.4453 | 0.9600 | 0.5423 | 0.1928 | 2,005 | 2,498 | 579 | 13,885 |
| **A0-L** (traced) | 0.7937 | 0.4471 | 0.9523 | 0.5399 | 0.1757 | 1,996 | 2,468 | 999 | 19,961 |
| OPAQUE C_ref (near-feasible) | 0.7858 | 0.4588 | 0.9515 | 0.5256 | 0.1718 | | | | |
| OPAQUE C_std (near-feasible) | 0.8038 | 0.4438 | 0.9522 | 0.5618 | 0.1794 | | | | |

**G-1 changed no outer positive decision.** Its issued positives equal GLASS-A0's (2,424 TP and 4,729 FP): the new deployment cuts fall between adjacent EBM score values on the outer rows. Its only outer change is 39 more Pass 1 negative calls, 35 of them correct.

* Against GLASS C_ref, G-1 has coverage +0.045 and precision +0.009.
* Its registered R1 and R2 benefits are −0.155 and −0.091.
* Its error enrichment is 1.28.
* Fold coverage SD is 0.039.
* It does not attain the 0.967 starting NPV.

**A0-L adds 0.2016 coverage.** Against OPAQUE-A0 it issues 6,457 more rows: 6,076 correct negatives and 420 more false negatives, with 9 fewer true positives and 30 fewer false positives. Pooled NPV falls from 0.9600 to 0.9523, and subscriber leakage rises from 579/3,697 (15.7%) to 999/3,697 (27.0%).

* Against C_ref: coverage +0.008, precision −0.012, NPV +0.0009, effective recall +0.014.
* Its registered R1 and R2 benefits are −0.070 and +0.003.
* Its error enrichment is 1.33.
* Fold coverage SD is 0.046.
* Outer precision is 0.4471 against the 0.45 floor. It does not attain the 0.963 starting NPV.

**Not computed** (unchanged from Commits 2–3):

* Precision at matched effective recall, effective recall at matched precision and NPV at matched negative issuance have no registered matching rule. They stay due for the Commit 6 per-arm table.
* Model-removal ablations are Phase 3.
* No economic quantity is computed.

**K in the R1/R2 panels.** The top-level `K: 1` is the historical `a0.endpoints` label for its unadjusted per-candidate intervals. The selection-adjusted block carries the registered K: 2 for GLASS (1 at registration plus G-1) and 3 for OPAQUE (2 plus A0-L).

## 5. Expectations against results

| Sealed expectation (records 6 and 7) | Result |
|---|---|
| G-1 S0: not a no-op | **Met.** Positive cuts changed in all 5 folds. |
| G-1 locks: all five folds lock (primary; falsified if any fold stays infeasible) | **Falsified.** Folds 0, 1 and 3 are infeasible. |
| G-1 fitting: more positive calls where levels sat at 330; close the fold-3 shortfall of 15 | **Partly.** There are more calls in folds 0 and 1, at 7–9% precision. The fold-3 shortfall is unchanged. |
| G-1 outer: effective recall +0.5 to 3 points; precision toward 0.33; coverage within ±0.02 | **Falsified** for recall (+0.00) and precision (unchanged). Coverage moved by +0.0012. |
| G-1 adverse effect: levels below the plateau may not transfer across blocks | **Observed**, in folds 0 and 1. |
| A0-L fitting: mean coverage toward, not above, about 0.7980; NPV at or just above 0.952; effective recall within about 0.02 | **Met.** Mean coverage is 0.7972, NPV 0.95201–0.95204, and the largest effective-recall change is −0.0098. |
| A0-L locks: all five folds lock | **Falsified.** Fold 1's effective recall is 0.5122 < 0.52. |
| A0-L outer: coverage +0.08 to 0.20 from 0.5921; NPV close to the floor | **Met.** Coverage rose +0.2016, at the top of the range, and NPV is 0.9523. |
| A0-L adverse effect: fitting FN from about 440 to 777–832 per fold | **Observed exactly**: 777–832. |

## 6. Dispositions

These are the amendment's five disposition levels (`dispositions`), with fitting feasibility, descriptive performance and architectural retirement kept apart. No level is inferred from another (`dispositions.rule`).

| Distinction | G-1 | A0-L | Rule |
|---|---|---|---|
| **Fitting feasibility** | infeasible: folds 0, 1, 3 (precision, precision, recall) | infeasible: fold 1 (effective recall) | `constraints.fitting_lock`; stopping.S2 |
| **Statistical qualification** | not qualified: `infeasible (stopping.S2): descriptive frontier only; no claim`. Even a feasible candidate could not have qualified, because neither arm has an exact comparator. | same | `continuation.qualifies`; `primary_claim.no_exact_comparator` |
| **Descriptive predictive performance** | §4: identical outer positives to GLASS-A0; coverage +0.045 against C_ref; R1/R2 negative | §4: coverage +0.20 against OPAQUE-A0 at the NPV floor; precision −0.012 and recall +0.014 against C_ref; R1 negative, R2 +0.003 | `reporting`; descriptive only |
| **Experimental preservation** | **granted** (automatic, uncapped): records, seals, fold locks, node stores, row-level outer and fitting-side scores, routing, abstention reasons, models and gate arrays | **granted**: same, with band arrays | `dispositions.experimental_preservation`; verified by preservation audit r3 |
| **Phase 3 designation** | not designated by PR 48: retention label `unproductive` ("no feasible fitting-locked policy"), which is outside the designation tiers. It stays preserved and listed; Phase 3 may add it only by its own registration. | same | `retention.labels.unproductive`; `retention.designation.excluded` |
| **Full training** | not eligible (qualifying architectures only) | not eligible | `full_training.rule` |
| **Phase 3 economic viability** | **not assessed.** No economic quantity was computed. | **not assessed.** A0-L's trade-off (about 6,500 more automatic negative calls against 420 more missed subscribers) can only be valued in Phase 3. | `scope.deferred_to_phase3`; `scope.verdict_scope` |
| **Deployment eligibility** | not conferred (Phase 3 only) | not conferred | `dispositions.deployment_eligibility` |
| **Architectural retirement** | **not retired.** Retirement is outside PR 48. | **not retired** | `scope.outside_pr48.phase3` |

**Eligibility for later research.** Both experimental outcomes, their row-level traces and their descriptive trade-offs remain eligible under the existing rules. Failing a criterion "keeps its registered disposition but establishes neither economic inferiority nor removal from preservation" (`scope.verdict_scope.consequence`).

## 7. The correction cycle: OPAQUE closed, GLASS iteration 2 opened

**OPAQUE: closed.** You authorized closing OPAQUE's second iteration. The registered stopping procedure records it:

```
python -m selective_cascade.step4a run --close-second-iteration opaque
```

It writes `second_iteration` for OPAQUE with `iterations_remaining: 0` and `qualified: false`. A rerun reports the existing record and registers nothing new.

* **Wording of the record.** The workflow's fixed text is "not opened: no newly observed, named limitation (the person's decision)". Read it as: no iteration-2 hypothesis was written for OPAQUE. Run B did observe a new OPAQUE limitation (A0-L's recall shortfall in fold 1); you chose not to write it as a hypothesis. The text is sealed workflow code (record 2) and is not edited.

**GLASS: iteration 2 opened (G-2).** Run B newly recorded, for the first time in this architecture, why Pass 2 never contributes: all 500 G-1 Pass 2 candidates failed both the precision gate and the recall cap (§2). G-2 writes this as the named limitation of a sealed iteration-2 hypothesis, under stopping S4 and the permitted family "Pass 2 gate calibration and instrumentation". The same workflow run records GLASS's S4 decision as "opened: iteration-2 hypothesis sealed" once the hypothesis exists. Design, procedure and expectations: [G-2 investigation](glass_g2.md).

**Why closing OPAQUE does not exhaust the configuration space:**

* **A0-L tested one parameter.** It made one cap of one configuration non-binding; the remaining OPAQUE-A0 profile (Pass 1 NPV, Pass 2 precision, band supports, remainder size, forests) was registered as unchanged.
* **The space is still open.** The [Stage 2 configuration inventory](stage2_configuration_inventory.md) lists the dimensions no PR 48 run varied. Their exploration is the broad Stage 2 configuration study of PR 53, outside PR 48 (`scope.outside_pr48`).
* **The correction-family restriction is bounded.** PR 48 may open only the correction families frozen at registration. That restriction does not cover the configurations a later registration may study.

**Why closing does not establish economic inferiority.** Every PR 48 verdict holds under the registered statistical loss (FP 1, FN 2), the floors and the reviewer scenarios, and is not an economic finding (`scope.verdict_scope`). Economic eligibility, balance-dependent value and utility-driven thresholds are deferred to Phase 3. A0-L's descriptive trade-off is exactly the kind of result whose value depends on those costs: many more confident negative calls against more missed subscribers.

## 8. Methodological limitations

**No exact comparator.** The primary claim needs at least one fitting-locked comparator (C_ref or C_std) that meets every pooled outer floor exactly.

* Each comparator was locked on fitting rows at the largest coverage meeting the floors exactly, so each operates at a floor boundary. On the outer rows each landed just below one floor:
  * GLASS C_ref: precision 0.32991;
  * OPAQUE C_ref: NPV 0.95147;
  * OPAQUE C_std: precision 0.4438.

  All three are within the registered near-feasible tolerances.
* GLASS C_std could not lock in any fold.
* So `primary_claim.no_exact_comparator` applies to every Commit 4 candidate: the primary claim is not assessable, and the best attainable disposition is `inconclusive: no exact comparator`. The candidates' own infeasibility (S2) decided first.
* **Not a futility stop.** `stopping.coverage_futility_rule` is false, and no rule was relaxed.
* **A structural property.** A comparator locked at the boundary of a floor it must meet exactly has no margin against outer sampling variation. That property is recorded here for future registrations and changes nothing retrospectively.

**The GLASS fold 3 assessability limitation.** GLASS-A0's fold 3 has no lock: it reaches 1,845 of the 1,860 subscribers the recall floor needs.

* Support on every fold's fitting rows therefore cannot be established. GLASS-A0's feature-conditioned gate can only be negative or not assessable, and not assessable is not a negative finding.
* E3 was assessed on four folds.
* G-1 was the registered correction aimed at fold 3 and left it unchanged (§2). The shortfall is not set by the filter's level floor: no fitting row lies between the old and new cuts. Every Pass 2 rule failed its gates, so the remainder added no subscriber. G-2 is the remaining registered path: with 15 more subscribers from Pass 2, fold 3 locks.

**Implications of the negative screens:**

* **E3 router-evidence gates.** These were negative for GLASS-A0 (four assessable folds), OPAQUE-B0 and OPAQUE-A0. So GLASS-B and OPAQUE-C, the registered alternatives that need useful routing evidence lost by A0, stay unopened.
* **Feature-region screens.** 79 regions per fold were screened; GLASS-A0's screen was structurally limited by fold 3. Feature-conditioned abstention stays unopened.
* **EBM-reference band diagnostic.** E1–E5 were negative in every fold of both arms, so the residual-correction and conditional-competence direction closed for PR 48.
* **What the negatives are.** Each is insufficient evidence under its registered procedure:
  * these producers and strata;
  * ten bands;
  * fitting pools of about 25,000 rows that overlap across folds;
  * 7–11 supported cells per item.

  None is a universal null.
* **What follows.** No conditional architecture was justified inside PR 48. Neither complementary evidence nor localized competence has been ruled out.

**Further limits:**

* OPAQUE had one iteration; GLASS has two, both inside the registered families.
* Outer results are development evidence: the outer labels were already exposed, so no result here is independent or chronological generalization.
* Every PR 48 verdict holds only under the inherited PR 38 router configuration for GLASS, with G-2's Pass 2 candidate-stage gates as its one calibration.

## 9. Scientific conclusions

1. **G-1.** Extending GLASS-A0's positive filter grid below the precision floor neither closes the fold-3 recall shortfall nor moves any outer positive decision. Its lower levels do not transfer across blocks, and they break the precision floor in two folds. The positive filter's level floor is not the binding limitation of GLASS-A0.
2. **A0-L.** Removing OPAQUE-A0's leakage cap is the coverage lever the Step 4A diagnostics identified. It realises the predicted +0.20 outer coverage at the NPV floor, with precision and effective recall essentially unchanged. One fold then misses the recall floor by 0.0078. The trade-off is real, quantified and preserved, and its value is economic, which makes it a Phase 3 question.
3. **Neither arm qualifies.** No exact comparator exists, so no Commit 4 candidate could have qualified. Both corrections are infeasible under the registered fitting lock.
4. **The cycle.** OPAQUE's cycle is closed by your decision. GLASS's ended with G-2, its last iteration (`no_op_S3`). G-2 removed the configuration limitation (candidates displaced before the gates) and exposed the collective one: over every admissible rule of the depth-3 language, no Pass 2 union of ≥ 75 rows reaches 0.33 precision in the filtered population. R-1 (amendment 1.2.0) is a diagnostic: it measures both passes' participation at a loosened configuration (Pass 2 union precision 0.20 and per-rule floors 0.15 / 15, one rule; Pass 1 union NPV 0.95), with the GLASS floors as references. Every outcome is preserved for Phase 3, and no architecture is retired.
5. **R-1.** At the loosened obligations, both symbolic passes participate in every fold, every fold locks (fold 3 for the first time, through Pass 2), and Pass 2 issues traceable positive calls on outer rows. The held-out value is modest: outer coverage +0.6 points and effective recall +0.2 points over GLASS-A0. Pass 2's outer precision is 0.100 against 0.20 in-sample, so the selections at the union floor were partly chance, as the permutation null predicted, and score predicates transfer imperfectly to the outer calibrated scores. Pass 1's looser NPV held (0.945 outer, as GLASS-A0). A slightly tighter configuration and calibration-invariant score predicates are the next questions (PR 49 developer environment; PR 53 registered study).

## 10. LR/EBM disagreement (figure)

![LR/EBM disagreement](../../figures/pr48_step4a_lr_ebm_disagreement.png)

The figure is generated on the accepted machine by [`research_logs/figures/pr48_step4a_lr_ebm_disagreement.py`](../../figures/pr48_step4a_lr_ebm_disagreement.py). It uses zero fits and authenticated records only. The exact subscriber counts are in `pr48_step4a_lr_ebm_disagreement.json` and `.md` beside the image.

**The panels use different populations.**

* **A: outer common rows (32,033).** PR 47's corrected GLASS Stage 1 (LR) by Stage 3 (EBM) binary calls, each at its PR 47 fitting-locked cut per outer fold.
  * The calls come from the sealed G-1 outcome record (registry record 15: `trace.lr_flag`, `trace.ebm_flag`).
  * The labels come from the Commit 2 comparator-curve seal, already released at record 8.
  * Authenticated cell sizes: LR positive / EBM negative 2,981; LR negative / EBM positive 461; both positive 5,253; both negative 23,338.
  * The disagreements total 3,442, which equals Commit 1's recorded Stage 1/3 disagreement count. The LR call is a clean threshold per fold. The EBM call matches a threshold on its trace probability up to ties at one boundary value.
* **B: fitting pools per outer fold.** This is the E1 (LR ≠ EBM) cell of the registered band screen with EBM as the screened model. It covers band 0 of ten equal-count bands of the fitting-side EBM score, restricted to EBM positive calls.
  * The source is the registered EBM-reference band diagnostic (`deeda295…`), which read 0 outer labels.
  * EBM error where LR disagrees:

    | Fold | Errors / rows | Rate | Strong cell |
    |---|---|---|---|
    | 0 | 46/63 | 0.730 | yes |
    | 1 | 42/61 | 0.689 | yes |
    | 2 | 39/74 | 0.527 | no |
    | 3 | 37/50 | 0.740 | yes |
    | 4 | 58/90 | 0.644 | yes |

  * EBM error where LR agrees is 0.507–0.514 (2,497–2,607 rows per fold).

**Two corrections to the previously reported description:**

* **Band 0 holds EBM's highest scores**, for example 0.37–0.80 in fold 0, not its least confident ones. In those positive calls, about half of the agreeing rows are subscribers. The cell was strong in folds 0, 1, 3 and 4.
* **The approximate rates for panel A** (about 7.9% and 31.9% subscribers) have no source in the tracked records or delivered evidence. The generator computes the exact counts from the sealed labels and reports whether they round to the earlier rates. Only those exact counts are cited.

**Why this motivates Phase 3 work on selective classification and the router configuration space:**

* **Disagreement is not random noise.** Rows where the two models disagree carry very different subscription rates from each other and from the base rate (panel A).
* **The fitting-side signal recurs.** In EBM's most confident positive band, LR disagreement went with higher EBM error in four of five folds (panel B).
* **A0 cannot use it.** These rows are filter-issued positives that GLASS-A0's arbiter never sees, because it acts only on the remainder. Only a different filter or routing configuration could act on them.
* **It frames Phase 3 hypotheses.** It names a concrete region for selective-classification and router-configuration hypotheses (PR 53 and Phase 3) to register before testing.

**What it does not show.** Disagreement alone establishes no incremental predictive or economic value.

* **The recurring cell is below the fixed rule.** It falls short of the band screen's rule (≥ 3 strong cells per fold; at most 2 occurred), was noticed after the run, and its fitting pools overlap across folds, so it is not independent replication. E1 was negative in every fold.
* **The existing re-cut evidence.** At the native cuts, the extra subscribers that LR, the router and Stage 4 add over EBM arrive at 7–8% precision, the rate EBM reaches by lowering its own cut ([research framing, H2](../README.md#research-framing-and-economic-scope-planning)). LR-positive / EBM-negative rows add subscribers no better than a cheaper EBM re-cut.
* **The negative complementarity findings.**
  * Each corrected cascade is worse than or comparable to its own Stage 3.
  * PR 47's anchored fusion found no complementary voter value.
  * A0's Pass 2, whose predicates include the LR vote and the disagreement flag, found no eligible rule in any fold, in GLASS-A0 or in G-1 (500 of 500 rejected). Those candidates were the beam's 100 rules capturing the most subscribers (G-2 tests whether admissible rules exist).
  * The band diagnostic was negative.
* **Its role.** The figure is a descriptive record and a source of Phase 3 hypotheses only. It opens no hypothesis, branch or evaluation.

## 11. Final Step 4A audit

| # | Finding | Action |
|---|---|---|
| 1 | **Exact float comparison.** `test_opaque.py::test_a0_decided_fold_is_label_invariant_given_its_realized_partitions` compared the decided fold's cut t1_j exactly. On Windows two fits differed by about 2.22e-16, consistent with parallel forest probability accumulation, so the suite could not pass there. | **Fixed.** The decided fold's cut uses the same `1e-12` tolerance as the scores beside it. The other-fold movement requirement is stricter: some other fold must move by more than `1e-12`; here they move 0.03–0.05. The file is not sealed: it is in no registry record and no run's code identity, and the isolation test checks only its name and imports. |
| 2 | **The preservation audit could not see Step 4A.** Revision 2 reads only `git ls-files`, so it skipped the untracked Step 4A records. It also never walked into an `arrays` key, so the registry's nested array declarations were invisible. | **Revision 3** (external tool, read-only, zero fits) adds both. It looks up external JSON evidence in the evidence folders only for `.json` bindings absent from the repository. PR 43–47 coverage is identical to revision 2 (same records, bindings and arrays). It also satisfies `preservation.audit.rule` ("re-run after each Commit 4–6 run") for Runs A and B. |
| 3 | **The close record's wording** ("no newly observed, named limitation") is sealed text that does not describe Run B (§7). | Documented. Not edited, because it is sealed. |
| 4 | **The `K: 1` label** in the descriptive R1/R2 panels is the historical unadjusted-interval label. | Documented (§4). The selection-adjusted K is the registered one. |
| 5 | **The r1 and r2 repairs** remain covered: 25 tests in `corrections/test_repairs.py`, and Run A's records 3 and 5 verify against their sealed arrays. | No change. |
| 6 | **Correction runners.** Both runs completed in one pass, with no retry, overrun, ceiling or recorder inconsistency. The outcome bodies, evaluation bindings and row-level arrays verify. | No defect found. |
| 7 | **The Pass 2 beam score ignores precision.** PR 47's `RuleScorer.compute_base_score` states "Prioritize recall, then precision and coverage", but recall³ × precision × coverage equals TP⁴ / (P³ N): rules are ranked by captured subscribers alone. | Recorded; PR 47 code is not changed. A scoring change is outside the permitted families and would need its own amendment. G-2 neutralizes its effect within the family (finding 8). |
| 8 | **Depth-2 Pass 2 rules meet no quality constraint.** `RuleConstraints` has a depth-2 Pass 2 precision floor and coverage cap, but `RuleGenerator` never sets them, and `min_support_pass2` is checked only at depth 3. A depth-2 Pass 2 rule therefore enters the width-100 beam at any support, coverage and precision. The evaluator's later support floor is 12 rows (`min(120, 25) // 2`). | G-2's change: the per-rule Pass 2 constraints apply at depth 2 as at depth 3, through a subclass in `selective_cascade/corrections` (no PR 47 file touched). |
| 9 | **The sealed workflow has no iteration-2 commands.** `step4a.py` (record 2) seals, implements and runs iteration 1 only; stage 10 already recognizes a sealed iteration-2 hypothesis. | `corrections/iteration2.py` adds `seal`, `implement`, `run` and `status` on the registry kinds the methodology defines for `<arm>.iteration2`, with the same ordering checks. No sealed file changes. |
| 10 | **The G-1 gate recorder sees only the selector.** Generation-stage rejections (the depth-2 and depth-3 constraints) were invisible. | G-2 adds a generation recorder (reporting only). |

**Closing audit (after R-1; label-free, zero fits).** G-1, A0-L, G-2 and R-1 were re-audited from their sealed records: configuration changes, candidate generation, rule selection, metric calculations and execution accounting. 159 independent checks pass; the procedure is in the closing delivery's audit report.

| # | Finding | Action |
|---|---|---|
| 11 | **Configuration.** Each run's effective configuration equals its registration. R-1 changed exactly its six registered thresholds plus the depth-2 search (settings `f3e1bfba…`); GLASS-A0's settings digest `bfc73c7d…` reproduces from the same code. | No defect. |
| 12 | **Candidate generation.** R-1 kept every structurally valid depth-2 SUBSCRIBE rule with support ≥ 15 (1,755–1,884 per fold, minimum support 15) and a depth-3 beam of 100, as registered. G-2's generation was verified at its closure ([R-1 §2](glass_r1.md#2-g-2-verified)). | No defect. |
| 13 | **Rule selection.** In every R-1 fold the selected Pass 2 rules meet the per-rule floors (precision ≥ 0.15, support ≥ 15) and the union meets precision ≥ 1/5 exactly, ≥ 50 rows and ≥ 1 rule. Both CBC phases are proven optimal. Pass 1's fitting union NPV is ≥ 0.95 in every fold. | No defect. |
| 14 | **Lock rule and metrics.** Every G-1, G-2 and R-1 fold's recorded lock is the Commit 1 lock rule's choice over its recorded nested points. Every point's coverage, precision and NPV follows from its counts. Each evaluation's pooled counts equal the sums over folds and over issue paths. R-1's kept rows, path counts and candidate actions equal the sealed outer arrays. | No defect. |
| 15 | **Execution accounting.** Each ledger's seconds equal the sum of its charges, and each equals the outcome's charge (G-1 5 / 1,416.1 s; A0-L 5 / 1,147.1 s; G-2 5 / 1,364.9 s; R-1 5 / 2,356.1 s). Every fit completed on attempt 1, within its ceilings. | No defect. |
| 16 | **The comparison report's labels.** `r1_report` prints the R-1 outer status as a raw dictionary, and its "Pass 2 recovered" column shows Pass 2's true positives (8), while the evaluation's `recovered` counts calls correcting a native error (3). The numbers are right; two labels are not. | Documented. The file is sealed (refinement-ledger record 2) and stays unchanged; the closure documents carry both quantities with their definitions (§H, R-1 §16.4). |
| 17 | **Score-predicate transfer.** Fold 4's Pass 2 issued no outer call: its `ebmprob_high` edge (0.0737) falls between the outer EBM's calibration steps (0.0714, 0.0917), and fold 1's band likewise has no outer row above its edge. This is the inherited PR 47 predicate construction, identical in GLASS-A0, G-1, G-2 and R-1. | Recorded as a limitation for PR 49 and PR 53. Not an R-1 defect; PR 47 code is not changed. |
| 18 | **The R-1 document's expected-outcome wording** repeated a clause. | Corrected (documentation only). |

**Validation** (the Step 4A scripts, §13): the full suite (444 tests at G-2: the 417 earlier plus 27 for G-2, iteration 2 and the notebook helpers; 477 at R-1, with 33 for R-1, the ledger and the frontier; none weakened); amendment authentication with its 53 decision checks; the self-checks and Commit 1 integrity; the registry with arrays; both correction guards; preservation audit r3.

## 12. Module naming (PR 50)

The proposed responsibility-based renames are reviewed below. **Decision: the existing files stay intact.**

| Current | Proposed | Bound by |
|---|---|---|
| `selective_cascade/amendment.py` | `decision_contract.py` | sealed input of registry record 1; in both Run B runs' code identity; imported by the sealed runners (records 13–14) |
| `selective_cascade/amendment_pin.py` | `decision_contract_pin.py` | record 1; both runs' code identity; `corrections/runs.py` and `opaque_a0l.py` import it |
| `selective_cascade/test_amendment.py` | `test_decision_contract.py` | record 1; its isolation test names the module set |
| `selective_cascade/step4a.py` | `correction_workflow.py` | record 2; both runs' code identity; the CLI in every record and command |
| `selective_cascade/test_step4a.py` | `test_correction_workflow.py` | record 2 |

**Why they stay:**

* A rename would make `registry --verify` fail on a missing sealed input. It would also break both correction runs' recorded code identity, and it would require editing sealed runner files.
* `decision_contract.py` would also sit beside the 1.0.0 `contract.py` and the two `decision_contract_*.json` registrations, which is ambiguous.
* `correction_workflow.py` has no collision. A rename would usefully separate it from PR 47's `corrected_stage4/step4a.py`.

**The Step 4A correction modules.** Every module added in Step 4A is now sealed or bound: by registry records 1–2, 13–14 and 20; by refinement-ledger record 2; or by a correction run's code identity. Those modules are `corrections/runs.py`, `pins.py`, `glass_g1.py`, `opaque_a0l.py`, `iteration2.py`, `glass_g2.py`, `g2_pin.py`, `stage2_dev.py`, `glass_r1.py`, `refinement.py`, `pass2_frontier.py`, `r1_report.py` and `r1_pin.py`, with their tests. So no module rename is safe in Step 4A.

* **Applied** (safe, unsealed). Display names in the documents: the closure document's title, and the figure files' `pr48_step4a_<topic>` names. The closing figures follow it (`pr48_step4a_progression`, `pr48_step4a_r1_routing`), generated by one unsealed script, `pr48_step4a_closure.py`.
* **Deferred to PR 50.** Candidates are `stage2_dev.py` → `stage2_development.py`; `r1_report.py` → a configuration-comparison report name; and the three `*_pin.py` modules gathered into one pin namespace. Configuration identifiers (`glass_g1`, `glass_g2`, `glass_r1`, `opaque_a0l`) name registered configurations and stay.
* **The Windows floating-point regression correction is retained** (finding 1): `test_opaque.py`'s `1e-12` tolerance, unsealed and unchanged.

**Recorded for PR 50 (repository consolidation).** Responsibility-based entry points should be introduced without moving sealed files. For example, thin modules `decision_contract.py` and `correction_workflow.py` that re-export the historical ones, plus an alias table in the documentation. Any physical rename needs a superseding registration and replay of every binding. It is not a Step 4A change.

**Research-log folders (PR 50).** The six Step 4A documents are in `step4a/` ([index](README.md)); no sealed code or record depends on where they are. Everything else of Step 4A stays at the PR 48 log root: the folders `step4a_registry/`, `step4a_refinement/` and `step4a_corrections/`, the four `step4a_*_v1.json` registrations and the two hypothesis files. Sealed modules hold those paths, and registry or ledger records seal the JSON files by path, so a move would break `registry --verify`, the ledger check and the runs' replay. PR 50's log consolidation owns any such move, under the same conditions as a module rename.

## 13. Step 4A requirements

| Step 4A requirement (roadmap) | State | Evidence |
|---|---|---|
| One correction cycle, at most two written-hypothesis iterations per arm; name failure, change and expected effect; GLASS-B / OPAQUE-C when warranted | **Complete for both arms; R-1 (amendment 1.2.0) ran once outside it (`scored`)** | hypotheses (records 6–7); implementations (13–14); outcomes (15–16, both S2); OPAQUE S4 closure (19); GLASS G-2 (records 17, 18, 20, 21: `no_op_S3`); R-1 (refinement ledger records 1–3); GLASS-B and OPAQUE-C unopened because the E3 gates are negative (records 10–12) |
| Feature-conditioned abstention if supported fitting-side regions show elevated conditional error | **Complete (condition not met)** | feature-region gates negative for all three prototypes (records 10–12); GLASS-A0's fold-3 limit recorded; not opened |

**Step 4A is complete.** G-2's outcome (record 21) and R-1's (refinement-ledger record 3) are recorded and documented. No further refinement of either arm happens in PR 48 (amendment 1.2.0).

**Step 4B: what remained when Step 4A closed** (the accepted roadmap and the registered methodology). It is complete: [Step 4B](../step4b_model_evidence.md).

* **Preserve what each model-removal ablation needs:**
  * every upstream model's evidence, with its agreement or margin terms;
  * the row-level decision traces;
  * the matched partitions, opportunities, constraints and comparators.

  The ablations themselves, and any contribution claim, are Phase 3 (`not_computed.ablations`; `contribution: not established in PR 48`). They gate neither PR 48 completion nor qualification.
* **GLASS: start from authenticated probabilities.** If the error pattern supports a contribution-based change, reuse PR 47's aligned LR additive and EBM term or interaction traces under its `jed_alone` lock. Two checks come first: same-input additive reconstruction, and whole-fold raw-score reproduction. At most five fitting-local EBM refits are allowed, once, within the Commit 1 ledger. If fidelity or coverage fails, close the contribution variant and keep the probability-based result.
* **Hand over to Phase 3** what Step 4A preserved: the outcomes, traces, locks and gate records of every executed policy (R-1's routed rows and rules included). Designation stays capped and is decided before any economic scenario.
* **Not Step 4B.** Further configuration (PR 49 developer environment; PR 53 study), economic evaluation (Phase 3), and Commits 5–6.
