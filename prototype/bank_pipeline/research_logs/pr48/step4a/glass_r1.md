# PR 48 Commit 4, Step 4A — the final two-pass feasibility refinement: R-1 (amendment 1.2.0), a diagnostic

**Status: complete. R-1 ran once and recorded `scored`** (refinement-ledger record 3, run `c4_20261223_213927`): every fold locked, both symbolic passes issued decisions in every fold on the fitting side, and Pass 2 issued positive calls on outer rows for the first time in GLASS. Outer Pass 2 precision was 0.100 (8 subscribers, 72 false positives), well below its in-sample 0.20. R-1 meets the pooled GLASS floors but does not qualify: without an exact comparator its verdict is inconclusive. The outcome is in §16, and Step 4A is complete (§14).

Amendment 1.2.0 ([`decision_contract_amendment_v1_2.json`](../decision_contract_amendment_v1_2.json)) and R-1's registration ([`step4a_glass_r1_v1.json`](../step4a_glass_r1_v1.json)) were fixed from fitting-side evidence and your direction alone, before any R-1 computation:

* loosen the constraints as far as needed for functional feasibility and meaningful participation of both passes;
* keep the GLASS floors as evaluation references, not requirements;
* map the precision–coverage frontier.

The Step 4A script registered R-1, ran it once and reported it against GLASS-A0, G-1 and G-2 (evidence `step4a_final/run_20261223_194359`).

Contents:

1. [Summary](#1-summary)
2. [G-2 verified](#2-g-2-verified)
3. [Missing evidence and its zero-fit collection](#3-missing-evidence-and-its-zero-fit-collection)
4. [Pass 2 under the registered obligations](#4-pass-2-under-the-registered-obligations)
5. [Pass 1 under the registered obligations](#5-pass-1-under-the-registered-obligations)
6. [The loosened frontier: where both passes participate](#6-the-loosened-frontier-where-both-passes-participate)
7. [Observed, bounded and proven](#7-observed-bounded-and-proven)
8. [R-1: the diagnostic configuration](#8-r-1-the-diagnostic-configuration)
9. [Amendment 1.2.0 and its records](#9-amendment-120-and-its-records)
10. [Expected outcome and how it is read](#10-expected-outcome-and-how-it-is-read)
11. [Procedure](#11-procedure)
12. [GLASS-A0, G-1, G-2 and R-1 compared](#12-glass-a0-g-1-g-2-and-r-1-compared)
13. [Implications for the corrected four-stage cascade](#13-implications-for-the-corrected-four-stage-cascade)
14. [Completion of Step 4A](#14-completion-of-step-4a)
15. [Limitations](#15-limitations)
16. [Outcome](#16-outcome)

## 1. Summary

* **Outcome (§16).** `scored`: folds 0, 1 and 3 locked with both passes, folds 2 and 4 with the filter alone, as expected. Outer (descriptive development evaluation): coverage 0.695 against GLASS-A0's 0.689, precision 0.336, NPV 0.958, effective recall 0.658. Pass 1 issued 752 negative calls (41 subscribers leaked, NPV 0.945) and Pass 2 80 positive calls (8 subscribers, 72 false positives, precision 0.100). In-sample selections at the 0.20 floor did not hold out of sample. Not qualified; experimentally preserved.

The rest of this summary is the pre-run investigation.

* **G-2 did what it was registered to do, and no more.** Admissible Pass 2 candidates reached the selector: 40, 42 and 66 in folds 0–2, against 0 for G-1. No selection met the collective obligations, so every fold reproduced its Commit 2 lock (`no_op_S3`, registry record 21).
* **The registered obligations were unattainable.** Over every admissible rule of the router's depth-3 language, CBC proves that no Pass 2 union of ≥ 75 rows reaches precision 0.33 in any fold (§4).
* **Loosened, both passes participate.** The loosened frontier (§6) is computed on fitting rows at zero fits:
  * **Pass 2.** At per-rule floors 0.15 / 15 it issues 36–70 rows per fold at union precision 0.33 (≥ 25 rows; no selection in fold 3), 78–127 at 0.25 and 94–258 at 0.20 (≥ 50 rows).
  * **Pass 1.** At union NPV 0.95 it routes 1,381, 349, 1,169, 1,191, 1,629 rows in folds 0–4, against GLASS-A0's 404, 300, 1,048, 381, 504.
  * **Fold 3.** Its recall shortfall (15 subscribers) closes at union precision 0.20–0.25.
* **The frontier has a chance boundary.** Label permutations show the in-sample selection is beyond chance at union precision 0.33 and mostly at 0.25. At 0.20, permuted labels already admit selections in 3–12 of 20 permutations per fold: the real selection stays above every permutation in folds 2 and 4, is matched or narrowly passed in folds 0 and 1, and is clearly passed in fold 3. At 0.15, chance dominates. Participation is bought with reliability below about 0.25.
* **R-1**, a diagnostic within the ranges you suggested, takes the middle of your union-precision range, where both passes participate in every fold. It is GLASS-A0 with:
  * an unpruned depth-2 Pass 2 search (search breadth, registered separately);
  * Pass 2 rules of precision ≥ 0.15 and support ≥ 15;
  * a Pass 2 union of precision ≥ 0.20 and ≥ 50 rows, from one rule up;
  * a Pass 1 union NPV of 0.95.

  Everything else is unchanged. In-sample, both passes then issue decisions in every fold. The integrated floors are met in folds 0, 1 and 3. In folds 2 and 4 the looser Pass 1 takes the integrated NPV just below 0.957 (0.9569 and 0.9568), so their locks would fall back to the filter alone (§10).
* **Expected outcome:** `scored` if the fitted values match these in-sample stand-ins (every fold locked: folds 0, 1 and 3 with both passes, folds 2 and 4 on the filter alone, whose NPV the looser Pass 1 takes just below 0.957), or `infeasible_S2` if any fold's floors fail, with a descriptive outer evaluation of every nested candidate. R-1 is not a correction iteration and cannot qualify (no exact comparator). Its outer results show how much of each pass's in-sample contribution survives.

## 2. G-2 verified

**Authentication.** The delivered run package (`run_20261223_121913`) was checked file by file:

* All 105 files match their SHA256SUMS.
* The working tree rebuilt from the G-2 patch, with registry records 17–21 from the package, verifies: 21 records, 47 sealed inputs unchanged, arrays verified. So the Windows sources are the delivered ones.
* The suite passed (444) and preservation audit revision 3 was clean.

The registry records written by G-2:

| Record | Kind | Content SHA-256 |
|---|---|---|
| 17 | hypothesis `glass.iteration2` (G-2) | `ab8d40e2…d794` |
| 18 | second_iteration `glass`: opened | `89473239…4b35` |
| 19 | second_iteration `opaque`: not opened | `34859e7f…28e5` |
| 20 | correction_implementation `glass.iteration2` | `f6a7840c…b038` |
| 21 | iteration_outcome `glass.iteration2`: `no_op_S3` | `ac5cb0d6…e61e` |

Record 21 charged 5 two-pass fits and 1,364.9 s to run `c4_20261223_123922` (plan `be7f67d0…0a84`, locks `c3708964…384b`).

**Generation at depth 2** (G-2's S0, recorded in the zero-fit extraction; the Pass 2 generator's own counts):

| Fold | Considered | Precision outside [0.20, 1] | Support < 25 | No rule feature | Coverage > 0.99 | Recall < min | Admissible (distinct) |
|---|---|---|---|---|---|---|---|
| 0 | 4,606 | 3,560 | 254 | 160 | 42 | 2 | 2 |
| 1 | 4,674 | 3,758 | 260 | 160 | 26 | 2 | 2 |
| 2 | 4,740 | 3,538 | 510 | 162 | 58 | 0 | 3 |
| 3 | 4,804 | 3,572 | 570 | 160 | 42 | 2 | 0 |
| 4 | 4,608 | 3,696 | 192 | 160 | 38 | 0 | 0 |

An exhaustive float-for-float enumeration (`pass2_frontier`) reproduces every admissible count. It also shows one fold-1 rule (`behav_warm=1 & nsd_elevated=1`, 25 rows, 5 subscribers) excluded only at the floating-point edge of the rescaled recall minimum.

**Candidates at the selector** (zero-fit replay with the real generator, gates and selector; `pass2_frontier --replay`):

| Fold | Depth 2 / depth 3 | Eligible | Union of all candidates (rows / subscribers / precision) | Selection |
|---|---|---|---|---|
| 0 | 2 / 38 | 40 | 67 / 12 / 0.179 | proven infeasible |
| 1 | 2 / 40 | 42 | 50 / 10 / 0.200 | proven infeasible |
| 2 | 3 / 63 | 66 | 147 / 26 / 0.177 | proven infeasible |
| 3 | 0 / 0 | 0 | — | proven infeasible (no candidate) |
| 4 | 0 / 0 | 0 | — | proven infeasible (no candidate) |

**The individual rules G-2 admitted at depth 2** (Pass 2 population; recall of the arbiter population's subscribers):

| Fold | Rule | Rows | Subscribers | Precision | Recall |
|---|---|---|---|---|---|
| 0 | `jed_transition=0 & nsd_hot=1` | 42 | 10 | 0.238 | 0.018 |
| 0 | `behav_cold=1 & nsd_hot=1` | 45 | 9 | 0.200 | 0.016 |
| 1 | `cci_dead_mid=1 & nsd_hot=1` | 49 | 10 | 0.204 | 0.020 |
| 1 | `cci_low=0 & nsd_hot=1` | 50 | 10 | 0.200 | 0.020 |
| 2 | `behav_cold=1 & nsd_hot=1` | 97 | 20 | 0.206 | 0.031 |
| 2 | `dow_cold=1 & nsd_hot=1` | 65 | 13 | 0.200 | 0.020 |
| 2 | `ebmprob_mid=1 & nsd_hot=1` | 45 | 11 | 0.244 | 0.017 |

**Overlap and redundancy.** Every admitted rule is a refinement of `nsd_hot = 1`, the strongest single predicate level, at 1.43–1.53 times the population's rate.

* Fold 0's two rules share 20 rows.
* Fold 1's two rules share 49 of their 49 and 50 rows: they are nearly the same rule.
* Fold 2's three rules share 18–30 rows pairwise.

Each depth-3 candidate is a subset of its depth-2 parent, so the union of *all* G-2 candidates is the union of the depth-2 rules: 67, 50 and 147 rows at 0.18–0.20 precision.

**Why Pass 2 stayed inactive.** The registered selection needs at least two rules, a union of at least 75 rows and union precision of at least 0.33.

* In folds 0 and 1, all G-2 candidates together covered fewer than 75 rows.
* In fold 2 they covered 147 rows, but at 0.177.
* Folds 3 and 4 had no admissible depth-2 rule, so the depth-3 search had nothing to expand.

**Was any combination feasible under the registered constraints?** No. A superset of every G-2 candidate is the exhaustive admissible set (46, 104, 86, 24 and 15 rules). Over that set CBC proves the registered obligations infeasible in every fold (§4).

**Were useful depth-3 rules excluded by G-2's depth-2 restriction?** Yes. G-2 expands only admissible depth-2 parents, but a precise depth-3 rule can have imprecise parents. Of the 44, 102, 83, 24 and 15 admissible depth-3 rules, G-2 could reach 38, 40, 63, 0 and 0. Under a 25-row, one-rule selection, the exact optimum in folds 1 and 4 consists only of rules G-2 could not reach:

* fold 1: `behav_cold=1 & dow_cold=1 & nsd_hot=1` (31 rows, 9 subscribers) and `dow_cold=1 & ebmprob_high=1 & nsd_hot=1` (28 rows, 8 subscribers);
* fold 4: `behav_cold=1 & lrprob_high=0 & nsd_hot=1` (32 rows, 11 subscribers).

## 3. Missing evidence and its zero-fit collection

The run package holds G-2's registry records, the extraction, the logs and the audit. It does **not** hold G-2's run folder (`research_logs/pr48/step4a_corrections/iteration2/c4_20261223_123922/`), whose lock record (`g2_locks`) carries, per fold:

* the recorded generation depths;
* the selector's gate records and per-candidate gate arrays;
* the CBC phases and node receipts.

The tables above are therefore reproduced at zero fits (S0 and replay). The fold forest's feature order can change ties in the replay's beam, never which rules are admissible.

**Collection (zero fits).** `python -m selective_cascade.corrections.refinement collect --out <run folder> --only G-2` authenticates G-2's plan and lock record against the digests record 21 names. It then copies into the evidence folder:

* the run's records and sidecars;
* every node's contract, attempts, receipts and array outputs (never the pickled models);
* a per-fold summary of the generation and gate records.

The R-1 procedure runs it before R-1 is registered, and runs it again for R-1's own run afterwards.

**Ignored files.** The local-evidence rule ignored iteration-1 node stores only. Iteration-2 and refinement node stores (`serving.joblib`, `streams.npz`), session locks and staging folders were not ignored. `research_logs/pr48/.gitignore` now covers them, and the refinement ledger's local arrays too.

## 4. Pass 2 under the registered obligations

**Method.** The frontier and its null run at zero estimator fits, on the Commit 2 Pass 2 populations of G-2's extraction (`selective_cascade/corrections/pass2_frontier.py`):

* **Enumeration.** Every Pass 2 conjunction the router's language allows is enumerated: depth 1–3, one bin per base family, at least one rule-eligible feature, each predicate at either level. That is 51,214 rules, 48,776 of them at depth 3.
* **Per-rule check.** Each rule is checked float for float against the generator's per-rule constraints: support ≥ 25, coverage ≤ 0.99, precision 0.20–1.00, recall 0.01–0.35 rescaled.
* **Collective obligations.** An exact ILP on coverage atoms, with the selector's own set-level novelty formulation and integer precision coefficients, solves the collective obligations under each departure (CBC, gapRel 0).
* **Reading the results.** The admissible set contains whatever any beam, ranking or generator could offer the selector. So an infeasible answer is a proof for the whole depth-3 language on that population, and an optimal answer is an upper bound on what any Pass 2 selection could reach there.

**One change at a time** (union precision 0.33; rows / subscribers of the exact optimum):

| Departure from the registered obligations | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| none (≥ 2 rules, ≥ 75 rows, novelty 0.25) | infeasible | infeasible | infeasible | infeasible | infeasible |
| one rule allowed | infeasible | infeasible | infeasible | infeasible | infeasible |
| novelty 0 | infeasible | infeasible | infeasible | infeasible | infeasible |
| per-rule precision 0.15 | infeasible | infeasible | infeasible | infeasible | infeasible |
| union support 50 | infeasible | infeasible | 63 / 21 | infeasible | infeasible |
| union support 25 | infeasible | 45 / 15 | 63 / 21 | infeasible | infeasible |
| union support 50, one rule | infeasible | infeasible | 63 / 21 | infeasible | infeasible |
| union support 25, one rule | 25 / 9 | 45 / 15 | 63 / 21 | infeasible | 32 / 11 |
| union support 25, one rule, novelty 0 | 27 / 10 | 45 / 15 | 63 / 21 | infeasible | 32 / 11 |

The restrictions, one by one:

* **Union support 75: binding everywhere.** No departure at 75 rows helps. The best union precision a union of ≥ 75 rows of ≥ 2 rules reaches is below 0.20 in fold 0, 0.305 in fold 1 (82 rows), 0.280 in fold 2 (82), 0.208 in fold 3 (96) and 0.264 in fold 4 (91). All are below the 0.33 break-even.
* **Union support 50.** Feasible in fold 2 only.
* **Two-rule minimum: binding in folds 0 and 4 at 25 rows.** There the only admissible union at 0.33 is a single rule.
* **Union precision 0.33: binding, and kept.** It is the registered loss's break-even: a positive call beats a negative one only above FP 1 / (FP 1 + FN 2) = 1/3. A floor low enough to admit 75 rows (0.21–0.31) would issue loss-making positives by the registered loss.
* **Per-rule precision 0.20 and the recall bounds: not binding.** Lowering the per-rule precision adds no feasible union. The recall cap of 0.35 is far above what 25–100-row rules capture. The minimum of 0.01 (5–6 subscribers) is about what support 25 at precision 0.20 already implies.
* **Novelty 0.25: not binding** (fold 0 would add one 2-row rule).
* **Cardinality maximum 8: not binding.**
* **Ranking and beam pruning.** Under G-2, the depth-2 search binds in folds 1 and 4 (§2). With the depth-2 search unpruned (R-1's search) at the registered per-rule floors, the depth-3 beam of 100 leaves out 2 of fold 1's 102 admissible depth-3 rules, with no effect on its optimum. The beam score (recall³ × precision × coverage) needs no correction once every admissible rule is reachable.

**The attainable precision/support frontier.** The best single-rule precision at each minimum support:

| Fold | ≥ 25 rows | ≥ 50 | ≥ 75 | ≥ 100 | Rules at ≥ 0.33 (≥ 25 / ≥ 50 / ≥ 75 rows) |
|---|---|---|---|---|---|
| 0 | 0.400 | 0.197 | 0.186 | 0.157 | 4 / 0 / 0 |
| 1 | 0.319 | 0.263 | 0.218 | 0.178 | 0 / 0 / 0 |
| 2 | 0.520 | 0.346 | 0.244 | 0.184 | 13 / 2 / 0 |
| 3 | 0.296 | 0.232 | 0.198 | 0.191 | 0 / 0 / 0 |
| 4 | 0.344 | 0.220 | 0.181 | 0.162 | 1 / 0 / 0 |

Fold 1's union of two rules reaches 0.333 (45 rows, 15 subscribers) although neither rule does alone. The rows they share are subscriber-rich.

**Is it chance?** The same enumeration was repeated with labels permuted within each Pass 2 population, 40 times per fold (seed 20261223):

* No permuted population admits any selection at union precision 0.33 with 25 rows and one rule, in any fold (0 of 40), against four of five real folds.
* The permuted best precision at 25 rows has a 95th percentile of 0.24–0.28.
* The real admissible counts exceed the permuted means (11, 15, 7, 1 and 4).

The signal is genuine in-sample, but it lives in pockets of 25–65 rows. Selection from about 50,000 rules also means the in-sample precision of the chosen rules is optimistic: the permuted maxima reach 0.27–0.32 at 25 rows.

**The population.** The Pass 2 population is the band the EBM certainty filter leaves: calibrated EBM probability 0.05–0.09 everywhere, and a subscriber rate of 6.4–7.4%. No predicate level reaches twice that rate. The best, `nsd_hot = 1`, is at 1.43–1.53 times it on 175–346 rows. A union at 0.33 needs about five times the rate.

## 5. Pass 1 under the registered obligations

**Pass 1 as locked in Commit 2** (fitting rows). Integrated NPV slack is the number of further false negatives the fold could absorb at NPV 0.957.

| Fold | Rules | Routed rows / subscribers (in-sample) | In-sample NPV | Coverage added | Integrated NPV slack after Pass 1 | OOF-routed rows / subscribers (NPV) | Remainder NPV |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 404 / 15 | 0.963 | +1.6 pts | 13.8 | 786 / 47 (0.940) | 0.935 |
| 1 | 1 | 300 / 12 | 0.960 | +1.2 pts | 6.5 | 194 / 13 (0.933) | 0.926 |
| 2 | 2 | 1,048 / 44 | 0.958 | +4.1 pts | 4.6 | 958 / 53 (0.945) | 0.936 |
| 3 | 1 | 381 / 16 | 0.958 | +1.5 pts | 12.0 | 418 / 23 (0.945) | 0.930 |
| 4 | 2 | 504 / 21 | 0.958 | +2.0 pts | 9.1 | 783 / 39 (0.950) | 0.935 |

**What this shows:**

* **Pass 1's own quality is marginal.** Its in-sample union NPV meets 0.957 by at most 0.006. Its honest out-of-fold NPV is 0.5–1.5 points above the remainder's base NPV and below 0.957. Its outer NPV was 0.945 for GLASS-A0 (633 rows, 35 subscribers) and 0.942 for G-1.
* **Loosening Pass 1 spends the NPV reference.** The integrated NPV slack is 4.6–13.8 false negatives per fold. A Pass 1 routing more rows at its honest NPV (about 0.94) consumes it within a few hundred rows and then breaks the integrated NPV floor. §6 measures this at R-1's diagnostic level.
* **Tightening Pass 1** (a higher NPV floor, or more support) would reduce its 1.2–4.1-point coverage gain towards zero. It would not concentrate subscribers for Pass 2: the rows Pass 1 routes out of fold are at 5.0–6.7%, close to the base rate. The Pass 2 population's rate is only 0.02–0.13 points above the arbiter population's.
* **Removing Pass 1 entirely** (Pass 2 on the whole arbiter population) changes the exact optimum at union precision 0.33 with 25 rows and one rule from 25/9, 45/15, 63/21, infeasible and 32/11 to 30/10, 45/15, 69/23, infeasible and 33/12. That is 0–2 subscribers per fold, at the cost of all of Pass 1's coverage. The admissible set is larger without Pass 1 in folds 1 and 4 and smaller in folds 0, 2 and 3: the recall bounds rescale with the population.
* **Ranking and selection.** Pass 1's full-population selection is proven optimal in every fold, and its rule count (1–2) is set by the union NPV floor, not by its candidates. Some inner Pass 1 fits are proven infeasible (three of five in fold 1, one in fold 3). Their inner folds route nothing, which is why fold 1 routes 194 rows out of fold against 300 in-sample.

**Conclusion under the registered obligations.** No Pass 1 adjustment improves Pass 2: changing Pass 1 changes neither Pass 2's candidates, nor the subscribers left for Pass 2, nor their concentration. Pass 1's own participation is a separate question, answered by its loosened levels (§6).

## 6. The loosened frontier: where both passes participate

**Your direction** (2026-12-23): loosen the constraints as needed for functional feasibility and meaningful participation of both passes, and establish the precision–coverage frontier rather than restrict it. The ranges you suggested to investigate:

* individual precision 0.12–0.18 and support 10–20;
* union precision 0.15–0.25 and support 25–50;
* one rule;
* relaxed novelty and recall where justified;
* the Pass 1 constraints.

The GLASS floors stay evaluation references.

**Method.** Everything runs at zero estimator fits, on fitting rows, on G-2's extraction (`pass2_frontier --null 40 --replay --pass1`; the chance level by union level adds `--null-levels 20`, which the Windows frontier stage does not repeat):

* **Pass 2.** The exact optimum (CBC, gapRel 0) over every admissible rule of the depth-3 language, for each per-rule level crossed with each collective level, with one rule allowed and novelty 0.25. Above 300 admissible rules, the model keeps the 300 strongest. Such a result is marked `feasible`: a lower bound, never a proof.
* **Integrated effect.** Each optimum is deployed after the Commit 2 Pass 1 on the fold's arbiter population and added to the fold lock's filter-only counts. That is the lock's own arithmetic.
* **Pass 1.** Its levels are replayed in-sample with the real generator and selector.
* **Pass 2 after a loosened Pass 1.** The Pass 2 optimum under R-1's obligations is solved on the rows Pass 1 leaves. This is an in-sample stand-in for the OOF remainder.
* **Chance level.** The same optima on label-permuted populations.

**Recall and novelty.** The recall minimum (0.01 of the arbiter population's subscribers, 5–6 subscribers) is kept: at support 10–15 it is the guard against single-digit rules, so relaxing it is not justified. Novelty 0.25 is kept because it does not bind (§4).

**Admissible Pass 2 rules by per-rule level** (Commit 2 Pass 2 population):

| Per-rule floors (precision / support; recall ≥ 0.01) | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| 0.2 / 25 | 46 | 104 | 86 | 24 | 15 |
| 0.18 / 20 | 58 | 179 | 103 | 55 | 28 |
| 0.15 / 15 | 116 | 424 | 171 | 395 | 123 |
| 0.12 / 10 | 460 | 1066 | 366 | 889 | 306 |

**The Pass 2 precision–coverage frontier.** Each cell gives Pass 2's fitting rows / subscribers, deployed after the Commit 2 Pass 1. The selection is made on the Commit 2 Pass 2 population (the OOF remainder) and counted here on the rows the in-sample Pass 1 leaves, so its rows and precision differ somewhat from the selector's own (the chance-level and replay tables give those). `*` marks a time-limited or restricted incumbent (a lower bound), `none` a proven infeasibility and `unresolved` a time limit without an incumbent.

**Per-rule floors 0.2 / 25** (Pass 2 fitting rows / subscribers, issued after the Commit 2 Pass 1):

| Union precision / support | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| 0.33 / 25 | 30 / 10 | 45 / 15 | 64 / 21 | none | 31 / 11 |
| 0.25 / 50 | none | 155 / 38 | 98 / 24 | 64 / 16 | 90 / 24 |
| 0.20 / 50 | 86 / 16 | 241 / 48 | 139 / 28 | 96 / 20 | 133 / 25 |
| 0.15 / 50 | 122 / 16 | 310 / 49 | 199 / 30 | 114 / 20 | 147 / 23 |

**Per-rule floors 0.15 / 15** (Pass 2 fitting rows / subscribers, issued after the Commit 2 Pass 1):

| Union precision / support | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| 0.33 / 25 | 38 / 12 | 66 / 22* | 70 / 21 | unresolved | 36 / 13 |
| 0.25 / 50 | 78 / 19 | 127 / 32* | 99 / 25 | unresolved | 94 / 24 |
| 0.20 / 50 | 171 / 33 | unresolved | 178 / 32 | 94 / 19* | 235 / 44 |
| 0.15 / 50 | 298 / 40 | 434 / 66* | 252 / 37 | 169 / 27* | 460 / 64 |

**Per-rule floors 0.12 / 10** (Pass 2 fitting rows / subscribers, issued after the Commit 2 Pass 1):

| Union precision / support | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| 0.33 / 25 | 30 / 11* | unresolved | 64 / 21* | unresolved | 36 / 13* |
| 0.25 / 50 | unresolved | unresolved | 112 / 28* | unresolved | 139 / 31* |
| 0.20 / 50 | 176 / 34* | unresolved | 190 / 37* | 94 / 19* | 203 / 39* |
| 0.15 / 50 | 350 / 51* | 306 / 46* | 354 / 52* | 350 / 53* | 535 / 77* |

**Integrated fitting effect of R-1's Pass 2 point alone** (after the Commit 2 Pass 1; GLASS-A0's lock point → with Pass 2):

| Fold | Precision | NPV | Effective recall | Coverage | Floors met (0.33 / 0.957 / 0.63) |
|---|---|---|---|---|---|
| 0 | 0.340 → 0.336 | 0.9582 | 0.6545 → 0.6657 | 0.673 → 0.680 | yes/yes/yes |
| 1 | 0.354 → 0.347 | 0.9575 | 0.6380 → 0.6556 | 0.746 → 0.756 | yes/yes/yes† |
| 2 | 0.365 → 0.359 | 0.9574 | 0.6339 → 0.6448 | 0.644 → 0.651 | yes/yes/yes |
| 3 | 0.358 → 0.356 | 0.9580 | 0.6252 → 0.6317 | 0.664 → 0.668 | yes/yes/yes |
| 4 | 0.367 → 0.359 | 0.9578 | 0.6348 → 0.6497 | 0.634 → 0.644 | yes/yes/yes |

† Fold 1: the loosened run's 60-second limit found no incumbent at this level; the point is the 120-second frontier grid's incumbent (6 rules, 260 / 52 on the Pass 2 population, 258 rows after the Commit 2 Pass 1).

Pass 2 alone (after the Commit 2 Pass 1) meets every integrated floor at every resolved level in every fold, with one exception: fold 0 at per-rule floors 0.12 / 10 and union precision 0.15, where combined precision falls below 0.33. In fold 3, a union at 0.25 (per-rule floors 0.20 / 25 or 0.18 / 20) already adds the subscribers its recall floor needs. Pass 2's coverage gain stays small, 0.1–2.1 points per fold (0.4–1.0 at R-1's point): the EBM-filter band holds no large precise segment.

**Pass 1 levels** (in-sample on the arbiter population: rows routed / subscribers, then the integrated NPV and coverage of filter + Pass 1):

| Pass 1 level | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| GLASS-A0 | 404 / 15 (NPV 0.9582, cov 0.673) | 300 / 12 (NPV 0.9575, cov 0.746) | 1,048 / 44 (NPV 0.9574, cov 0.644) | 381 / 16 (NPV 0.9580, cov 0.664) | 504 / 21 (NPV 0.9578, cov 0.634) |
| union NPV 0.95 (R-1) | 1,381 / 69 (NPV 0.9571, cov 0.712) | 349 / 17 (NPV 0.9572, cov 0.748) | 1,169 / 55 (NPV 0.9569, cov 0.648) | 1,191 / 59 (NPV 0.9573, cov 0.696) | 1,629 / 81 (NPV 0.9568, cov 0.679) |
| union NPV 0.94 | 1,554 / 84 (NPV 0.9565, cov 0.718) | 958 / 56 (NPV 0.9563, cov 0.771) | 1,169 / 55 (NPV 0.9569, cov 0.648) | 1,302 / 69 (NPV 0.9569, cov 0.700) | 1,629 / 81 (NPV 0.9568, cov 0.679) |
| union NPV 0.94, rule precision 0.90, rule leakage 0.08 | 1,545 / 80 (NPV 0.9568, cov 0.718) | 1,429 / 74 (NPV 0.9565, cov 0.790) | 1,471 / 87 (NPV 0.9553, cov 0.660) | 1,802 / 94 (NPV 0.9566, cov 0.720) | 1,860 / 95 (NPV 0.9564, cov 0.688) |
| union NPV 0.93, rule precision 0.90, rule leakage 0.10, union leakage 0.25, support 60 | 2,451 / 141 (NPV 0.9551, cov 0.754) | 2,096 / 125 (NPV 0.9551, cov 0.816) | 2,606 / 161 (NPV 0.9534, cov 0.705) | 2,859 / 156 (NPV 0.9555, cov 0.761) | 3,211 / 158 (NPV 0.9561, cov 0.741) |

Loosening Pass 1's union NPV to 0.95 multiplies its routed rows by 3.1–3.4 in folds 0, 3 and 4. The integrated fitting NPV stays at 0.957 in folds 0 and 3 (0.9571, 0.9573) and falls just below it in fold 4 (0.9568). Fold 1 barely changes (300 → 349 rows; NPV 0.9572). Fold 2 gains 121 rows, and its integrated NPV falls to 0.9569. Below 0.95, every fold's integrated NPV falls below 0.957. Pass 1 then adds coverage (+6–11 points at the loosest level) at the NPV reference's expense.

**Both passes at R-1** (in-sample: Pass 1 at union NPV 0.95, then the exact Pass 2 optimum under R-1's obligations on the rows it leaves):

| Fold | Pass 1 rows / subscribers | Pass 2 rows / subscribers | Precision | NPV | Effective recall | Coverage | Floors met |
|---|---|---|---|---|---|---|---|
| 0 | 1,381 / 69 | 190 / 38 | 0.336 | 0.9571 | 0.6673 | 0.719 | yes/yes/yes |
| 1 | 349 / 17 | 260 / 52 | 0.346 | 0.9572 | 0.6556 | 0.758 | yes/yes/yes |
| 2 | 1,169 / 55 | 175 / 35 | 0.360 | 0.9569 | 0.6458 | 0.655 | yes/no/yes |
| 3 | 1,191 / 59 | 130 / 26 | 0.354 | 0.9573 | 0.6340 | 0.701 | yes/yes/yes |
| 4 | 1,629 / 81 | 170 / 34 | 0.362 | 0.9568 | 0.6463 | 0.686 | yes/no/yes |

**Chance level** (40 label permutations per fold, R-1's Pass 2 obligations on the Commit 2 Pass 2 population):

| Fold | Real optimum (rows / subscribers) | Permutations admitting a selection | Permuted subscribers (mean / 95th percentile / max) |
|---|---|---|---|
| 0 | 160 / 32 (optimal) | 19 of 40 | 9.4 / 31.0 / 33 |
| 1 | 260 / 52 (feasible) | 24 of 40 | 14.6 / 40.0 / 54 |
| 2 | 160 / 32 (optimal) | 3 of 40 | 1.3 / 14.1 / 20 |
| 3 | 94 / 19 (feasible) | 5 of 40 | 2.3 / 16.2 / 30 |
| 4 | 220 / 44 (optimal) | 9 of 40 | 4.5 / 23.0 / 33 |

**Chance level by union level** (rule floors 0.15 / 15; real optimum subscribers, then permutations admitting a selection of 20 and their maximum subscribers):

| Union precision / support | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| 0.33 / 25 | 11; 0/20, max 0 | 22; 0/20, max 0 | 21; 0/20, max 0 | unresolved; 0/20, max 0 | 13; 0/20, max 0 |
| 0.25 / 50 | 18; 1/20, max 23 | 33; 0/20, max 0 | 24; 1/20, max 14 | unresolved; 1/20, max 15 | 24; 0/20, max 0 |
| 0.2 / 50 | 32; 8/20, max 30 | unresolved; 12/20, max 49 | 32; 3/20, max 28 | 19; 8/20, max 35 | 44; 4/20, max 23 |
| 0.15 / 50 | 40; 17/20, max 52 | 66; 20/20, max 84 | 37; 12/20, max 42 | 27; 18/20, max 63 | 64; 14/20, max 49 |

Fold 1's real optimum at 0.20 / 50 is unresolved at this run's 60-second limit; the 120-second frontier grid finds 260 / 52 (the chance-level table above).

**Reading the chance level.**

* **Union precision 0.33 and 0.25.** At 0.33 no permutation admits a selection in any fold. At 0.25, at most 1 of 20 does, and the real selection exceeds every permuted one in folds 1, 2 and 4.
* **Union precision 0.20.** 3–12 of 20 permutations admit a selection. The real optimum exceeds every permuted one in folds 2 and 4, in both null runs. In folds 0 and 1 the permuted maximum comes within a few subscribers of it or passes it (30–33 against 32; 49–54 against 52). In fold 3 it passes it (30–35 against 19).
* **Union precision 0.15.** Chance matches or exceeds the real selection in folds 0–3.

So Pass 2's in-sample participation is reliable down to about 0.25. Below that, a growing share of it is what selecting from hundreds of rules finds in noise.

![Two-pass frontier](../../figures/pr48_step4a_r1_frontier.png)

*Figure: every Pass 2 rule admissible at R-1's per-rule floors per fold, with the R-1 optimum ringed (top). Pass 2's fitting rows as its union precision floor falls (bottom left), and Pass 1's rows routed as its union NPV floor falls (bottom right). In-sample, fitting-side bounds, not outcomes ([data](../../figures/pr48_step4a_r1_frontier.json), [script](../../figures/pr48_step4a_r1_frontier.py)).*

## 7. Observed, bounded and proven

| Kind | What it is | Statement |
|---|---|---|
| **Observed** (sealed records) | Outer descriptive results of executed candidates | GLASS-A0: coverage 0.689, precision 0.339, NPV 0.958, effective recall 0.656; Pass 2 issued nothing. G-1: coverage 0.690, precision 0.339, NPV 0.958, effective recall 0.656; Pass 2 issued nothing. G-2: fitting side only, every lock equal to Commit 2's. |
| **Fitting-side feasibility bound** (in-sample; exhaustive within the language, or a marked lower bound) | The most a pass can issue on the fitting rows at a given level | Pass 2: §6's frontier, from 30–70 rows at 0.33 (none in fold 3) to 170–540 rows at 0.15 per fold. Pass 1: §6's levels, 349–1,629 rows at union NPV 0.95 and 2,096–3,211 at the loosest level. Outer results will be lower: the chance level shows how much in-sample selection optimism to expect. |
| **Proven ceiling** (CBC proofs over the exhaustive admissible set; arithmetic identities) | Cannot be exceeded within the depth-≤ 3 language, the per-rule gates and these populations | No Pass 2 union of ≥ 75 rows reaches 0.33 in any fold (registered per-rule floors; any cardinality, novelty 0 or 0.25, per-rule precision down to 0.15). Fold 3 has no union at 0.33 of any size ≥ 25 at the registered per-rule floors. The beam score is TP⁴ / (P³ N). |

The ceilings hold within the router's current language and gates on these populations. They are not ceilings of symbolic routing in general.

## 8. R-1: the diagnostic configuration

**The point.** R-1 takes union precision 0.20 with ≥ 50 rows, per-rule floors 0.15 / 15, one rule and a Pass 1 union NPV of 0.95. Every value lies within the ranges you suggested. Union precision 0.20 is the middle of your range: Pass 2 selects about twice its rows at 0.25 (1.5–2.3 times by fold), and both passes issue a material share of the fitting decisions in every fold. It stops short of 0.15, where permutations reach the real subscriber counts in four of the five folds.

The chance analysis (§6) puts the reliable boundary near 0.25, so R-1 sits deliberately one step beyond it. Its outer evaluation measures what that step costs. A tightened configuration (0.25, or the 0.33 levels) is the natural later registration once the outer results are known.

**The changes, registered separately:**

| Change | GLASS-A0 → R-1 | Kind |
|---|---|---|
| Pass 2 depth-2 search | beam of 100 after structural checks → every structurally valid rule with support ≥ 15, unpruned | search breadth (not ranking; the beam score is unchanged) |
| Pass 2 per-rule precision / support | 0.20 / 25 → 0.15 / 15 | threshold (generation and gate) |
| Pass 2 union precision / support | 0.33 / 75 → 0.20 / 50 | threshold (selector) |
| Pass 2 minimum rules | 2 → 1 | threshold (selector) |
| Pass 1 union NPV | 0.957 → 0.95 | threshold (selector) |

**Unchanged:**

* the EBM certainty filter (the Commit 2 locks);
* the OOF remainder procedure;
* the Pass 2 recall bounds (0.01–0.35), coverage cap, novelty 0.25 and at most 8 rules;
* the Pass 1 per-rule precision (0.93), leakage (0.05 / 800) and support (120), union support (125) and leakage (0.15);
* the rows objective; CBC 300 s per phase with gapRel 0;
* the fold lock rule;
* the GLASS floors, as references;
* the comparators;
* every PR 47 module. R-1 subclasses the Pass 2 generator's constraints and beam in `selective_cascade/corrections/glass_r1.py`.

**Targets as references.** The fold lock still chooses, per fold, the largest-coverage nested candidate that meets the floors, and the outcome rules still read the locks:

* if a fold is infeasible, the outcome is S2 with a descriptive evaluation;
* if every fold locks, it is a descriptive evaluation without qualification.

The descriptive evaluation reports every nested candidate (filter, filter + Pass 1, filter + Pass 1 + Pass 2) in every fold, whatever its lock. So both passes' outer contributions are measured even where the floors fail.

**R-1's Pass 2 replayed** (real generator and selector on the Commit 2 Pass 2 population):

| Fold | Candidates (depth 2 / 3) | Eligible | Selection | Rows / subscribers |
|---|---|---|---|---|
| 0 | 1,811 / 100 | 103 | 4 rule(s) (selected) | 160 / 32 |
| 1 | 1,903 / 100 | 113 | 4 rule(s) (selected) | 205 / 41 |
| 2 | 1,816 / 100 | 105 | 3 rule(s) (selected) | 158 / 32 |
| 3 | 1,830 / 100 | 117 | 1 rule(s) (selected) | 72 / 15 |
| 4 | 1,884 / 100 | 104 | 4 rule(s) (selected) | 208 / 42 |

**Considered and not used:**

| Option | Why not |
|---|---|
| Union precision 0.15 | Chance matches the selection in folds 0–3 (§6) |
| Per-rule floors 0.12 / 10 | 306–1,066 admissible rules. The gain over 0.15 / 15 is small or none at 0.20, and the selection becomes a search through noise. |
| Relaxing the recall minimum | It guards against single-digit rules at support 10–15 |
| Relaxing novelty | It does not bind |
| Pass 1 union NPV 0.94–0.93 | Every fold's integrated NPV falls below 0.957 (0.9534–0.9569) |
| Correcting the beam score | Unnecessary once the depth-2 search is unpruned; a separate mechanism |

## 9. Amendment 1.2.0 and its records

**What it authorizes.** Amendment 1.2.0 authorizes **one** registered configuration evaluation of GLASS, R-1, outside the correction cycle. The cycle stays complete: two iterations per arm, closed with record 21. The amendment:

* states the anchor (registry record 21) and the rationale, including your direction;
* states the role: a diagnostic, with the floors as references;
* states the selection basis: G-2's extraction, the exhaustive and loosened frontiers with the chance level, the Pass 1 levels and the zero-fit replays, never an outer result;
* lists the search change separately from the six thresholds;
* lists everything unchanged;
* sets the budget: 10 two-pass fits within 16,200 s;
* sets the stopping rules;
* records the dispositions;
* sets the multiplicity: K becomes 3 if R-1 is outer-scored; m = 4;
* states the exposure;
* sets the completion rule.

Further fitting-side points stay development evidence (the notebook's ledgered experiments). A tightened configuration chosen from them needs its own registration.

**Stopping:**

| Rule | Condition | Result |
|---|---|---|
| S0 (zero fits, a screen) | No fold of the Commit 2 Pass 2 population admits a selection under R-1's Pass 2 obligations | No-op |
| S1 | Any ceiling | Failed; never scored |
| S3 | Every lock equals Commit 2's | No outer scoring |
| S2 | Any fold infeasible | Descriptive outer evaluation of every candidate |
| Scored | Every fold locked | Descriptive evaluation; not qualifying |

**Records.** The registry's record kinds are fixed by its sealed module. Amendment 1.2.0's records are kept in a write-once **refinement ledger** (`selective_cascade/corrections/refinement.py`, format `pr48.refinement/1`, folder `research_logs/pr48/step4a_refinement/`). It holds exactly three records, in order, each with a SHA-256 sidecar:

1. `0001_amendment.json`: amendment 1.2.0 (LF SHA-256 `58c8dabe0a7f06dcd47e40ee554d1a9e02696887f694d4760d06f296e9baa00c`) and R-1's registration (canonical `0fb0af08964ea0d33d461ee3ad7712f48711e8396e17d25ee233c56a72634f85`). It is anchored to registry record 21 and written only when record 21 is the registry's head.
2. `0002_refinement_implementation.json`: the runner `selective_cascade.corrections.glass_r1:run` and the LF digests of every file its results depend on.
3. `0003_refinement_outcome.json`: R-1's single outcome. It never qualifies and records `consumes_iteration: false`. Its local arrays use the registry's own format and write-once rule.

**Verification.** Verifying the ledger re-verifies the registry and checks that the anchor is unchanged in it, every sealed file and array, the sequence, the kinds and the digest chain.

**Runs.** R-1's runs live under `step4a_corrections/refinement/`, with their own reservation and publication records. The iteration guards never see them.

## 10. Expected outcome and how it is read

**Expected** (in-sample, from §6's "both passes at R-1"; the real fit orders features by its fold forest and selects Pass 1 out of fold, so the values will differ somewhat):

* **Both passes issue decisions in every fold.** Pass 1 routes 1,381, 349, 1,169, 1,191, 1,629 rows and Pass 2 issues 190, 260, 175, 130, 170 rows.
* **The floors.** They are met in folds 0, 1 and 3; Pass 2 closes fold 3's effective recall (0.6252 → 0.6340), which Pass 1 alone leaves below 0.63. In folds 2 and 4 the integrated NPV (0.9569, 0.9568) falls just below 0.957. Their locks fall back to the filter alone, which meets every floor there but covers less than GLASS-A0's lock (0.603 and 0.614 against 0.644 and 0.634). The descriptive evaluation still reports Pass 1 and Pass 2 there.
* **The outcome.** `scored` if the fitted values match these in-sample stand-ins (every fold locked: folds 0, 1 and 3 with both passes, folds 2 and 4 on the filter alone, whose NPV the looser Pass 1 takes just below 0.957), or `infeasible_S2` if any fold's floors fail. *Recorded: `scored`, with exactly these locks (§16).*
* **Outer.** Pass 2's outer precision is expected well below its in-sample 0.20–0.25 in folds where chance matches the selection (§6). Pass 1's outer NPV is expected near or below GLASS-A0's and G-1's outer 0.945 and 0.942.

**Reading the outcome.** In every case, the outer descriptive evaluation by nested candidate is the frontier's out-of-sample check:

| R-1 outcome | What it establishes |
|---|---|
| `infeasible_S2` or `scored` | It shows each pass's outer contribution (rows, subscribers, precision, NPV) against the floors as references. |
| `no_op_S3` | Impossible unless both passes reproduce Commit 2's rules |
| `no_op_S0` | Impossible on G-2's extraction |
| `ceiling_S1` or computational failure | Unresolved; never scored |

Whatever the outcome, Step 4A concludes with it (§14).

## 11. Procedure

The script `pr48_step4a_r1.ps1` (outside the repository; Windows) runs these stages in order. Each can be rerun safely.

1. **check** (read-only). Verifies:
   * HEAD, branch, the 10 staged blobs;
   * the working tree (post-G-2, or with the R-1 patch);
   * the patch and audit-script digests;
   * the registry: records 1–21 exactly;
   * the refinement ledger (0–3 records, in order);
   * the G-2 extraction (pinned).
2. **apply**: `git apply` of the R-1 patch to the working tree only.
3. **test**: whitespace checks; the full suite; amendment 1.1.0 authentication; self-checks; Commit 1 integrity; the registry with arrays; both correction guards; the refinement status.
4. **collect** (zero fits): G-2's run records into the evidence folder (§3).
5. **frontier** (zero fits; about 1–2 hours): `python -m selective_cascade.corrections.pass2_frontier --extract <G-2 extraction> --out <run>\pass2_frontier.json --null 40 --replay --pass1`. It must agree with the registered basis before anything is registered.
6. **register** (ledger record 1): `python -m selective_cascade.corrections.refinement register --sha256 58c8dabe0a7f06dcd47e40ee554d1a9e02696887f694d4760d06f296e9baa00c`.
7. **implement** (ledger record 2).
8. **run** (ledger record 3). It runs S0, then at most 10 two-pass fits within 16,200 s, the locks, and the outer actions and evaluation. It is resumable.
9. **report** (zero fits): the comparison of §12 from the sealed records, with outer results by nested candidate, then collects R-1's run records.
10. **verify**: the registry (21 records, arrays), the refinement ledger (`refinement verify`), amendment authentication, self-checks, Commit 1 integrity and both guards.
11. **audit**: preservation audit revision 3.
12. **figure** (zero fits): the frontier figure into `research_logs/figures`.
13. **package**: everything, with SHA256SUMS, in one zip.

The script never commits, pushes, stages, unstages, resets, checks out, stashes or deletes anything, and never uses `git add`.

## 12. GLASS-A0, G-1, G-2 and R-1 compared

**Effective configuration** (every other value as GLASS-A0):

| | Filter | Depth-2 Pass 2 search | Pass 2 rule precision / support | Pass 2 union precision / support | Min Pass 2 rules | Pass 1 union NPV |
|---|---|---|---|---|---|---|
| GLASS-A0 | Commit 2 | PR 47 structural checks; beam 100 | 0.20 / 25 | 0.33 / 75 | 2 | 0.957 |
| G-1 | extended positive cuts | as GLASS-A0 | 0.20 / 25 | 0.33 / 75 | 2 | 0.957 |
| G-2 | Commit 2 | per-rule constraints before pruning; beam 100 | 0.20 / 25 | 0.33 / 75 | 2 | 0.957 |
| R-1 | Commit 2 | every structurally valid rule with support ≥ 15; no depth-2 pruning | 0.15 / 15 | 0.20 / 50 | 1 | 0.95 |

**Recorded results.** The fitting side comes from in-sample lock records, the outer side from descriptive evaluations (development evidence on the 32,033 common outer rows).

| | GLASS-A0 | G-1 | G-2 | R-1 |
|---|---|---|---|---|
| Outcome | Commit 2: infeasible (fold 3) | `infeasible_S2` (folds 0, 1, 3) | `no_op_S3` | `scored` (every fold locked) |
| Fits / seconds | Commit 2 | 5 / 1,416.1 | 5 / 1,364.9 | 5 / 2,356.1 |
| Pass 2 candidates at the selector (eligible) | 100 (0) per fold | 100 (0) per fold | 40, 42, 66, 0, 0 (all) | 1,855 (103), 1,984 (112), 1,900 (104), 1,897 (118), 1,958 (104) |
| Pass 2 rules selected | none | none | none | 3, 4, 4, 1, 3 |
| Pass 2 union on the selector's population (rows / subscribers) | none | none | none | 145/29, 210/42, 159/33, 72/15, 185/37 (precision 0.200–0.208) |
| Pass 1 routed rows / subscribers (fitting) | 404/15, 300/12, 1,048/44, 381/16, 504/21 | 838/36, 0/0, 1,048/44, 381/16, 504/21 | as GLASS-A0 | 1,381/69, 349/17, 1,169/55, 1,191/59, 1,629/81 |
| Locks (fitting floors met) | folds 0, 1, 2, 4 | folds 2, 4 | as GLASS-A0 | every fold: folds 0, 1, 3 with both passes; folds 2, 4 on the filter alone |
| Outer coverage / precision / NPV / effective recall | 0.689 / 0.339 / 0.958 / 0.656 | 0.690 / 0.339 / 0.958 / 0.656 | not scored | 0.695 / 0.336 / 0.958 / 0.658 |
| Outer Pass 1 rows / subscribers leaked (NPV) | 633 / 35 (0.945) | 672 / 39 (0.942) | not scored | 752 / 41 (0.945) |
| Outer Pass 2 rows / subscribers / false positives | 0 / 0 / 0 | 0 / 0 / 0 | not scored | 80 / 8 / 72 (precision 0.100) |
| Fold stability (fitting coverage SD) | 0.044 | 0.067 | as GLASS-A0 | 0.067 (outer 0.045) |
| Remaining binding constraints | displacement; union support; cardinality | as GLASS-A0 | union support; cardinality; depth-2 reachability | in-sample selection at the union floor; score-predicate transfer to outer scores; the NPV reference for Pass 1 at 0.95 (folds 2 and 4) |

`refinement report` writes this comparison per fold from the sealed records (`pr48_step4a_r1_comparison.{md,json}`). It includes outer results by nested candidate, the Pass 2 generation and gate records of G-2 and R-1, and the feasibility bounds. It never estimates a missing value.

## 13. Implications for the corrected four-stage cascade

This section concerns the frozen PR 47 corrected four-stage GLASS cascade (LR → symbolic router → EBM → ILP). It is kept apart from the selective architecture, and no PR 47 implementation was changed.

* **Shared code.** The router's Pass 2 generator is shared: the beam score TP⁴ / (P³ N), the structural-only depth-2 checks and the beam of 100. The displacement mechanism of §2 can therefore arise in the four-stage cascade's Stage 2.
* **Different population.** The four-stage Stage 2 fits Pass 2 on the OOF Pass 1 remainder of the whole fitting pool (no EBM filter), at a subscriber rate of about 11–12%. Its union obligations are PR 47's (precision ≥ 0.30, ≥ 75 rows). So the frontier, the binding constraints and the null of §4 do **not** transfer: per-rule precision 0.20 is a lift of about 1.7 there, against 2.7–3.1 here, and the population is not a homogeneous low-propensity band.
* **What would establish it.** The same zero-fit tools (`pass2_frontier`, `stage2_dev.replay_pass2`) apply unchanged to an extraction of that population. That belongs to the Stage 2 configuration study (PR 53) or the developer environment (PR 49). It is a separately registered question, not a Step 4A outcome.
* **The loosened frontier does not transfer either.** The four-stage Stage 2 population is at an 11–12% rate without an EBM filter, so union precision 0.20 is a lift below 2 there. Any loosening of the frozen cascade's Stage 2 would be a separately registered study (PR 53).
* **Score-predicate transfer (§16.6).** Wherever a router rule uses predicates cut on upstream calibrated scores, edges learned on cross-fitted scores may fall between the outer model's calibration steps. That check belongs to the same PR 53 study, and to the PR 49 developer environment's diagnostics.

## 14. Completion of Step 4A

**Step 4A is complete.** R-1's outcome is recorded (refinement-ledger record 3) and documented (§16). No further registered refinement of either arm happens in PR 48 (amendment 1.2.0), and no further configuration change, fit or evaluation follows in Step 4A. [Step 4B](../step4b_model_evidence.md) is complete too.

* **Both passes fired.** The configuration, its selected rules, firing counts and each pass's in-sample and outer contribution, with the floors as references, are in §16.

**Tightening later** follows the frontier and the outer results:

* union precision 0.25 or 0.33 where the chance level and outer precision support it;
* per-rule floors back towards 0.20 / 25;
* a Pass 1 union NPV between 0.95 and 0.957.

Each needs its own registration. Manual exploration belongs to the PR 49 developer environment; any registered study, including a slight tightening of both passes, to PR 53. §16 adds what the outer results imply for it.

**Deferred**, each needing its own registration:

* a Pass 2 beam-score correction;
* depth-4 rules or new predicates;
* populations other than the EBM-filter band;
* integrated positive-side allocation;
* the four-stage cascade question;
* broader Stage 2 optimisation (PR 53; the developer environment, PR 49);
* economic evaluation (Phase 3).

## 15. Limitations

* **In-sample selection and chance.** Pass 2 rules are chosen and measured on the same rows. At R-1's union precision 0.20, label permutations admit comparable selections in some folds (§6). The outer evaluation, the honest check, confirmed the shrinkage (§16.6); it is descriptive.
* **Pass 1 levels are in-sample.** The fit selects Pass 1 out of fold for the Pass 2 population, with fold-nested features; the frontier's Pass 1 levels and the remainder they leave are in-sample stand-ins.
* **Restricted solves.** Above 300 admissible rules, results are lower bounds (`feasible`), never proofs.
* **The registered loss.** Positive calls at precision below 1/3 lose by the registered loss (FP 1 : FN 2). R-1 is a diagnostic of participation, not a proposal to deploy those calls.
* **No exact comparator.** No exact comparator exists for GLASS, so no GLASS candidate can qualify in PR 48.
* **Development evidence.** Every outer result is development evidence: the outer labels were exposed at the comparator release (record 8).

## 16. Outcome

![R-1 symbolic routing](../../figures/pr48_step4a_r1_routing.png)

*Figure. R-1's symbolic routing, fitting side against outer development, by fold ([data](../../figures/pr48_step4a_r1_routing.json), [table](../../figures/pr48_step4a_r1_routing.md), [script](../../figures/pr48_step4a_closure.py)). Hollow points: the in-sample selection; filled points: the outer development evaluation, with Wilson 95% intervals.*

### 16.1 Records

| Ledger record | Kind | Content SHA-256 | Written (local) |
|---|---|---|---|
| 1 | amendment (1.2.0; anchored to registry record 21) | `ae3b8dd8…fc9c` | 2026-12-23 21:34 |
| 2 | refinement_implementation (19 sealed files) | `cda03e7c…1fed` | 2026-12-23 21:34 |
| 3 | refinement_outcome | `040962b9…fe1d` | 2026-12-23 22:19 |

* **Run.** `step4a_corrections/refinement/c4_20261223_213927`, Windows, 21:39–22:19 local. Its plan (`5950d657…`), locks (`6b3aeeb0…`), outer node and evaluation authenticate against their sidecars and against record 3.
* **Evidence.** `research_evidence/pr48/commit4/step4a_final/run_20261223_194359`: 185 files, every one matching its checksum. It holds the suite (477 passed), the frontier, the registry (21 records, 47 inputs unchanged, arrays verified), the ledger verification, preservation audit r3 (clean) and the figure.
* **The frontier reproduced.** The Windows frontier agreed with the registered basis in every fold before registration. Against the workspace computation, 119 of its 130 cells are identical. The other 11 are 2 alternative optima (equal rows: 25 rows with 10 against 9 subscribers, fold 0) and 9 time-limited incumbents. Every proven status, every R-1 permutation-null share and every replayed selection is identical.

### 16.2 Outcome and disposition

**`scored`: every fold locked, exactly as expected (§10).**

| Distinction | R-1 |
|---|---|
| Fitting feasibility | locked in every fold: folds 0, 1, 3 `filter+pass1+pass2`; folds 2, 4 `filter` |
| Pooled predictive floors | all met, without any tolerance: precision 0.336, NPV 0.958 and effective recall 0.658 against 0.33, 0.957 and 0.63 |
| Statistical qualification | not qualified: `inconclusive: no exact comparator (primary claim not assessable)`. The record's two open conditions, the primary claim and its safeguards, both need an exact comparator; neither was tested and failed. R-1 is descriptive under amendment 1.2.0 and consumes no correction iteration. |
| Descriptive predictive performance | §16.4–§16.6 |
| Experimental preservation | granted (automatic, uncapped): records, locks, node stores, row-level outer actions and traces, the frontier and its figure |
| Phase 3 designation | not designated by PR 48 (amendment 1.2.0, `dispositions.designation`); Phase 3 can add it by its own registration |
| Full training | not eligible |
| Economic viability | not assessed: no economic quantity was computed |
| Deployment eligibility | not conferred (Phase 3 only) |
| Architectural retirement | none |

**Execution.** 5 two-pass fits, 2,356.1 s of the 10-fit, 16,200 s ceiling (410.8, 488.2, 589.4, 426.9 and 440.9 s). Every fit completed on its first attempt, every CBC phase was proven optimal, and no ceiling, retry or recorder inconsistency occurred.

### 16.3 Fitting side

**Generation and gates.** The unpruned depth-2 search kept every structurally valid SUBSCRIBE rule with support ≥ 15 (1,755–1,884 per fold). The depth-3 beam kept 100 of 112–449 distinct rules. The selector received 1,855–1,984 candidates; 103–118 were eligible, the rest rejected mainly by the per-rule precision floor and the recall bounds.

| Fold | Lock | Pass 1 rules; union rows (subscribers leaked), NPV | Pass 2 rules; union on the selector's population, precision | Locked candidate: precision / NPV / effective recall / coverage |
|---|---|---|---|---|
| 0 | both passes | 5; 1,381 (69), 0.950 | 3; 145 rows, 29 subscribers, 0.200 | 0.338 / 0.957 / 0.664 / 0.716 |
| 1 | both passes | 1; 349 (17), 0.951 | 4; 210 rows, 42 subscribers, 0.200 | 0.348 / 0.957 / 0.652 / 0.756 |
| 2 | filter | 3; 1,169 (55), 0.953 | 4; 159 rows, 33 subscribers, 0.208 | 0.365 / 0.957 / 0.634 / 0.603 |
| 3 | both passes | 3; 1,191 (59), 0.950 | 1; 72 rows, 15 subscribers, 0.208 | 0.356 / 0.957 / 0.630 / 0.699 |
| 4 | filter | 5; 1,629 (81), 0.950 | 3; 185 rows, 37 subscribers, 0.200 | 0.367 / 0.958 / 0.635 / 0.614 |

* **Fold 3 locks for the first time.** Pass 2 closes its recall shortfall (0.6303 against 0.6252 with Pass 1 alone).
* **Folds 2 and 4** lock the filter alone. Their complete candidates reach integrated NPV 0.9569 and 0.9568, just below 0.957, as §10 expected. The filter alone covers less there than GLASS-A0's lock did (0.603 and 0.614 against 0.644 and 0.634).
* **Selections sat on the floor.** The union objective maximises rows subject to precision ≥ 0.20, so the optimum lands at the floor: exactly 0.200 in folds 0, 1 and 4. Any shrinkage out of sample takes it below.

**Selected Pass 2 rules** (rows / subscribers on the remainder):

| Fold | Rules |
|---|---|
| 0 | `behav_warm=1 & ebmprob_mid=0 & jed_warm=1` (127/19); `behav_hot=0 & jed_transition=0 & nsd_hot=1` (43/11); `ebmprob_low=0 & lrprob_high=0 & nsd_hot=1` (19/9) |
| 1 | `jed_cold=1 & nsd_hot=1` (20/10); `behav_hot=0 & ebmprob_mid=1 & nsd_hot=1` (89/18); `dow_cold=1 & ebmprob_low=0 & nsd_hot=1` (47/15); `dow_mid=1 & ebmprob_high=0 & jed_cold=1` (93/15) |
| 2 | `disagree=0 & ebmprob_low=0 & nsd_hot=1` (47/18); `cci_dead_mid=0 & ebmprob_high=1 & lrprob_mid=1` (82/13); `ebmprob_high=0 & lrprob_mid=0 & nsd_hot=1` (54/12); `behav_cold=1 & ebmprob_high=0 & nsd_hot=1` (47/11) |
| 3 | `ebmprob_low=0 & jed_transition=0 & nsd_hot=1` (72/15) |
| 4 | `behav_warm=1 & disagree=0 & lrprob_high=1` (98/17); `dow_low=0 & ebmprob_high=1 & nsd_hot=1` (95/15); `ebmprob_low=0 & lrprob_high=0 & nsd_hot=1` (22/9) |

`nsd_hot` appears in 11 of the 15 rules, and an LR or EBM score predicate in 13.

### 16.4 Outer development evaluation

The 32,033 common outer rows (3,697 subscribers) are development evidence: their labels were released at the comparator release (registry record 8). Nothing here is a test result.

| | GLASS-A0 (Commit 2) | G-1 | R-1 locked | R-1 complete candidate, every fold |
|---|---|---|---|---|
| Issued / abstained | 22,064 / 9,969 | 22,103 / 9,930 | 22,263 / 9,770 | 22,858 / 9,175 |
| Coverage | 0.689 | 0.690 | **0.695** | 0.714 |
| Precision | 0.339 | 0.339 | 0.336 | 0.335 |
| NPV | 0.958 | 0.958 | 0.958 | 0.958 |
| Effective recall | 0.656 | 0.656 | 0.658 | 0.658 |
| TP / FP | 2,424 / 4,729 | 2,424 / 4,729 | 2,432 / 4,801 | 2,434 / 4,826 |
| TN / FN | 14,287 / 624 | 14,322 / 628 | 14,400 / 630 | 14,937 / 661 |
| Pass 1 rows (leaked), NPV | 633 (35), 0.945 | 672 (39), 0.942 | 752 (41), 0.945 | 1,320 (72), 0.945 |
| Pass 2 rows (TP / FP), precision | 0 | 0 | **80 (8 / 72), 0.100** | 107 (10 / 97), 0.093 |

* **Against GLASS-A0** the locked policy issues 199 more decisions: Pass 1 adds 119 negative calls (113 correct, 6 leaked) and Pass 2 adds 80 positive calls (8 correct, 72 false). Coverage rises 0.6 points, effective recall 0.2 points, and precision falls 0.003.
* **Fold coverage** is 0.706, 0.762, 0.640, 0.683 and 0.684 (SD 0.045). Fold 1's outer precision is 0.298, below the 0.33 reference; the pooled floors are met exactly.
* **Against the native PR 47 cascade**, which calls every row (precision 0.240, effective recall 0.729): Pass 2's 8 subscribers include 3 the native cascade missed, and its 72 false positives include 4 the native cascade did not make. Pass 1's 711 correct negative calls include 366 that correct a native false positive, and its 41 leaked subscribers include 22 the native cascade had found.
* **Comparators.** Against GLASS C_ref (near-feasible), coverage +0.050 (Bonferroni 98.75% interval 0.045–0.055; selection-adjusted 99.6% interval 0.044–0.056), positive in all 5 folds. That is the registered wording "improved" against a near-feasible comparator: a scope-limited contrast, not a comparison under identical achieved constraints, and not a qualifying one. C_std is unavailable (fixed before any candidate result). The registered R1 and R2 risk endpoints are not met (absolute benefits −0.155 and −0.092). Error enrichment is 1.20.

### 16.5 Each pass, fitting side against outer

| Fold | Pass 1 fitting rows (leaked), NPV | Pass 1 outer rows (leaked), NPV | Pass 2 fitting union, precision | Pass 2 outer rows (TP), precision | Fitting remainder subscriber rate |
|---|---|---|---|---|---|
| 0 | 1,381 (69), 0.950 | 344 (22), 0.936 | 145 (29), 0.200 | 35 (3), 0.086 | 0.065 |
| 1 | 349 (17), 0.951 | 83 (3), 0.964 | 210 (42), 0.200 | 27 (0), 0.000 | 0.074 |
| 2 | 1,169 (55), 0.953 | 254 (12), 0.953 | 159 (33), 0.208 | 27 (2), 0.074 | 0.064 |
| 3 | 1,191 (59), 0.950 | 325 (16), 0.951 | 72 (15), 0.208 | 18 (5), 0.278 | 0.070 |
| 4 | 1,629 (81), 0.950 | 314 (19), 0.939 | 185 (37), 0.200 | 0 (0), — | 0.065 |

Outer values are the complete candidate in every fold (descriptive in folds 2 and 4, whose locks are the filter alone).

* **Pass 1 held.** Its outer NPV (0.945 pooled, 0.936–0.964 by fold) equals GLASS-A0's 0.945 while it routes 19% more rows. The looser union NPV (0.95 against 0.957) cost no pooled outer NPV.
* **Pass 2 did not hold its in-sample precision.** It reached 0.100 on the locked folds and 0.093 over every fold. That is about 1.4–1.5 times the remainder's 6.4–7.4% subscriber rate, half the 0.20 obligation, and below the registered loss's 1/3 break-even. Only fold 3 came near its in-sample value (5 of 18), on a single rule; fold 1's 27 calls found no subscriber.
* **Fold 4's Pass 2 issued nothing outer** (§16.6).

### 16.6 Why Pass 2 shrank

1. **Selection at the floor.** The union optimum sits exactly at precision 0.20 (§16.3), so regression to the mean takes it below the floor. The permutation null (§6) already showed that at union precision 0.20, permuted labels reach comparable subscriber counts in folds 0, 1 and 3. The outer result confirms that part of the in-sample precision was selection.
2. **Score-predicate transfer.** 13 of the 15 rules use LR or EBM score predicates (`ebmprob_*`, `lrprob_*`). Their tercile edges come from the fitting remainder's cross-fitted scores, but outer rows carry the outer fold model's isotonic-calibrated EBM scores, a step function with its own steps.
   * In fold 4 the outer EBM steps jump from 0.0714 to 0.0917, past both the `ebmprob_high` edge (0.0737) and the positive cut (0.0903). So no outer row of the band satisfies `ebmprob_high=1`, and the rule that needs it cannot fire. `behav_warm=1 & disagree=0 & lrprob_high=1` matches no band row, and the third rule's 2 matches are taken by Pass 1 first.
   * Fold 1's band likewise has no outer row above its `ebmprob_high` edge.
   * This is the inherited PR 47 predicate construction, identical in GLASS-A0, G-1, G-2 and R-1. It is not an R-1 defect; it limits any score-predicate rule's transfer (PR 49, PR 53).
3. **A small, diffuse segment.** The EBM-filter band holds about 6–7% subscribers, and no large precise segment exists in the router's language (§6). An operational Pass 2 at this level trades many false positives for few subscribers.

### 16.7 What R-1 establishes

* **Pass 2 is operational.** For the first time in GLASS, the symbolic positive decision mechanism selects rules in every fold, issues positive calls on outer rows (80 locked; 107 in every fold), and every call is traceable to a named rule.
* **The improvement is modest.** Outer coverage +0.6 points and effective recall +0.2 points over GLASS-A0, with precision −0.003. Most of the added coverage comes from Pass 1, the rest from Pass 2's 80 calls at precision 0.100.
* **The precision–coverage frontier is mapped.** Union precision 0.20 buys participation at the cost of reliability, as the permutation null predicted. A tighter configuration (union precision 0.25–0.33, per-rule floors back towards 0.20 / 25, Pass 1 union NPV 0.95–0.957) is the natural next registration. Rank-based or calibration-invariant score predicates would address the transfer gap. Both are deferred: manual exploration to the PR 49 developer environment, registered studies to PR 53.
* **No claim beyond the evidence.** R-1 does not qualify, establishes no model contribution (Phase 3 ablations) and computes no economic quantity. The outer precision of its Pass 2 is below the registered loss's break-even, which is a statement about predictive calls under that loss, not about business value.
