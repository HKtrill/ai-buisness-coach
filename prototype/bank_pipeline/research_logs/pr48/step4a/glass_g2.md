# PR 48 Commit 4, Step 4A — GLASS iteration 2: G-2, Pass 2 candidate-stage gate calibration

**Status.** Run and recorded: `no_op_S3` (registry record 21; §11). The hypothesis draft ([`step4a_iteration2_hypotheses.json`](../step4a_iteration2_hypotheses.json)) and registration ([`step4a_glass_g2_v1.json`](../step4a_glass_g2_v1.json)) were fixed before any G-2 computation and sealed in order (records 17–20). G-2 was GLASS's last correction iteration. The final refinement that followed under amendment 1.2.0 is [R-1](glass_r1.md).

Contents:

1. [The limitation](#1-the-limitation)
2. [Why every Pass 2 candidate failed](#2-why-every-pass-2-candidate-failed)
3. [The configurations compared](#3-the-configurations-compared)
4. [The filtered population](#4-the-filtered-population)
5. [Individual, collective and integrated requirements](#5-individual-collective-and-integrated-requirements)
6. [G-2: the change](#6-g-2-the-change)
7. [Configuration or architecture: reading the outcome](#7-configuration-or-architecture-reading-the-outcome)
8. [Procedure and records](#8-procedure-and-records)
9. [The development notebook](#9-the-development-notebook)
10. [Remaining limitations](#10-remaining-limitations)
11. [Outcome](#11-outcome)

## 1. The limitation

Run B recorded, for the first time in this architecture, why GLASS's Pass 2 never issues a positive decision (registry record 15, `reporting.gate_rejections`):

| Fold | Pass 2 population (rows / subscribers) | Candidates at the selector | Eligible | Failing precision ≥ 0.20 | Failing recall ≤ 0.35 |
|---|---|---|---|---|---|
| 0 | 7,295 / 479 | 100 | 0 | 100 | 100 |
| 1 | 4,783 / 356 | 100 | 0 | 100 | 100 |
| 2 | 9,174 / 591 | 100 | 0 | 100 | 100 |
| 3 | 8,522 / 604 | 100 | 0 | 100 | 100 |
| 4 | 8,970 / 597 | 100 | 0 | 100 | 100 |

Every candidate failed both gates; no other gate rejected any. The selector then proved Pass 2 infeasible ("min_rules = 2 but only 0 candidate rule(s) remain after quality gates"; report `source: infeasible`, `stage: quality gates`), a determinate outcome. GLASS-A0's Pass 2 (Commit 2) failed at the same stage in every fold. Its records hold only the surviving count, which is why the cause was not visible before G-1's recorder.

**The pattern is genuine.** The recorder restated every gate with the selector's own thresholds and agreed with every verdict (`consistent: true`, 0 problems). The metrics follow their documented denominators (§5). No implementation defect in the gates or metrics explains it. The cause is upstream, in candidate generation.

## 2. Why every Pass 2 candidate failed

The Pass 2 path of GLASS-A0's arbiter is PR 47's `GlassRouterPipeline._fit_oof_remainder`, unchanged:

1. **Population.** The arbiter is fitted on the EBM-filter remainder. Pass 1 is selected on all of it, and five inner Pass-1-only fits route each inner fold out of fold. The Pass 2 population is the remainder rows that no inner Pass 1 rule routed.
2. **Generation.** `RuleGenerator.generate_candidates` runs on the Pass 2 population. Depth 1 builds every seed: each of the 37 predicates (29 router bins and 8 score predicates) at both levels. Depth 2 expands every seed by every feature and checks each Pass 2 rule for **structure only**: no duplicate base feature and at least one rule-eligible feature. No support, coverage or precision check applies at depth 2. The beam keeps the **100 highest-scoring** depth-2 rules. Depth 3 expands only those 100 and applies the **quality constraints**: support ≥ 25, coverage ≤ 0.99, precision in [0.20, 1.00], recall in [0.01, 0.35] rescaled. The candidates are the two pruned beams.
3. **Scoring.** The Pass 2 beam score is `recall³ × precision × coverage`. Precision × coverage = TP / N, so the score is **TP⁴ / (P³ N)**: it ranks rules by captured subscribers alone. A rule covering 4,000 rows at 5% precision scores the same as one covering 400 rows at 50%. The scorer's docstring says "Prioritize recall, then precision and coverage"; the formula does not do that. The diversity penalty starts only at depth 3.
4. **Evaluation and gates.** The evaluator recomputes the metrics on the Pass 2 population and rescales recall to the arbiter population's subscribers. The selector's per-rule gates use the depth-3 precision and recall thresholds; their support floor is 12 rows.
5. **Selection.** The ILP needs 2–8 rules, novelty ≥ 0.25 per rule, union precision ≥ 0.33 and union ≥ 75 rows. It maximizes union rows.

**What happened in every fold.**

* The depth-2 beam kept the 100 rules that capture the most subscribers. Each held more than 35% of the arbiter population's subscribers at under 20% precision: too broad for the recall cap and too imprecise for the precision gate.
* All their depth-3 extensions failed the depth-3 constraints, which are at least as strict as the gates, so the depth-3 beam was empty. (Exactly 100 candidates per fold reached the selector, and the depth-2 beam alone holds 100.)
* The 100 depth-2 rules reached the gates and failed both precision and recall.

So the narrower, admissible rules the gates were written to let through were pruned before any gate saw them. The original notebook's `recommended` profile anticipated part of this: its comment says the 0.30 precision floor "blocks the near-universal rules the recall-first score otherwise favours". But a gate after the beam can only reject, not replace, what the beam kept.

**Code facts** (PR 47, read, not changed):

* `rule_scorer.py` (`compute_base_score`).
* `rule_constraints.py`: `min_precision_subscribe_depth2` and `max_coverage_subscribe_depth2` exist but `RuleGenerator` never sets them.
* `rule_generator.py`: beam width 100; candidates only from depth ≥ 2.
* `beam_search.py`.
* `quality_gate_filter.py`.

**The remaining PR 47 settings in the trace:**

* **Feature ordering.** The fold forest's importances order the features. It changes only ties in the beam ranking, since every seed is expanded by every feature.
* **Novelty and cardinality.** These act in the ILP, after the gates; they never ran.
* **Diversity.** 0.35, at depth 3 only.
* **Complexity.** Max 3.

## 3. The configurations compared

The router fields that differ between the configurations, as the development notebook prints them (`stage2_dev.parameter_table()`). Every other field is the same in all six: depth-2 leakage 0.90 / 0.90, Jaccard 0.50 with 20 high-overlap rules, precision subscribe up to 1.00, recall from 0.01, Pass 1 novelty 0.20, complexity 3, diversity 0.35, 5 inner folds, remainder ≥ 500 rows.

| Setting | Legacy (original notebook) | Recommended (context only) | PR 47 corrected Stage 2 | GLASS-A0 | G-1 | G-2 |
|---|---|---|---|---|---|---|
| Router population | full training population | full training population | outer fold's fitting pool | EBM-filter remainder | EBM-filter remainder (extended filter grid) | EBM-filter remainder (GLASS-A0's filter) |
| Pass 2 population | full | OOF Pass 1 remainder | OOF Pass 1 remainder | OOF Pass 1 remainder | OOF Pass 1 remainder | OOF Pass 1 remainder |
| Recall denominator | the population's subscribers | router population | router population | arbiter population | arbiter population | arbiter population |
| Support pass 1 / pass 2 | 120 / 25 | 150 / 50 | 120 / 25 | 120 / 25 | 120 / 25 | 120 / 25 |
| Pass 1 rules; precision not-subscribe | 2–8; ≥ 0.93 | 2–6; ≥ 0.92 | 1–8; ≥ 0.93 | 1–8; ≥ 0.93 | 1–8; ≥ 0.93 | 1–8; ≥ 0.93 |
| Rule leakage rate / absolute | 0.05 / 800 | 0.10 / 500 | 0.05 / 800 | 0.05 / 800 | 0.05 / 800 | 0.05 / 800 |
| Pass 2 rules; Pass 2 novelty | 2–8; 0.25 | 3–10; 0.20 | 2–8; 0.25 | 2–8; 0.25 | 2–8; 0.25 | 2–8; 0.25 |
| Per-rule precision subscribe | 0.20 | 0.30 | 0.20 | 0.20 | 0.20 | 0.20 |
| Recall subscribe | 0.01–0.35 | 0.01–0.25 | 0.01–0.35 | 0.01–0.35 | 0.01–0.35 | 0.01–0.35 |
| Pass 1 union obligations | leakage ≤ 0.14 | leakage ≤ 0.14 | NPV ≥ 0.95, ≥ 125 rows, leakage ≤ 0.15 | NPV ≥ 0.957, ≥ 125 rows, leakage ≤ 0.15 | as GLASS-A0 | as GLASS-A0 |
| Pass 2 union obligations; objective | none; positives | none; positives | precision ≥ 0.30, ≥ 75 rows; rows | precision ≥ 0.33, ≥ 75 rows; rows | as GLASS-A0 | as GLASS-A0 |
| Depth-2 Pass 2 checks | structure only | structure only | structure only | structure only | structure only | **per-rule quality constraints** |
| Inner Pass 1 ranker | (no inner fits) | outer RF | fold-nested RF | fold-nested RF | fold-nested RF | fold-nested RF |
| ILP RF-confidence penalties (tie-break only) | defaults 0.15 / 0.08 | 0 / 0 | defaults | defaults | defaults | defaults |

Sources: `glass_pipeline/glass_cascade.ipynb` Cell 13 (`_SHARED`, `_PROFILES`); `stage2_crossfit.runner.primary_settings` with the PR 47 amendment (`min_pass1_rules` 2 → 1); `glass_a0.arbiter_config`; the G-1 and G-2 registrations. The notebook's table also gives, for every field, where it applies and what a change needs (§9). The only other field that differs, `contract_provenance` (set in PR 47's corrected profile), records provenance and has no effect on decisions.

The corrected profiles kept the legacy per-rule values while the population changed under them: OOF remainder training (PR 37), corrected features (PR 47), and for GLASS-A0 / G-1 the EBM certainty filter upstream.

## 4. The filtered population

**GLASS-A0's arbiter population and Pass 2 population** (Commit 2, fitting rows):

| Fold | Filter remainder (rows / subscribers) | Pass 2 population (rows / subscribers / rate) | Calibrated EBM band of the remainder | 0.20 as lift | 0.33 as lift |
|---|---|---|---|---|---|
| 0 | 8,656 / 564 | 7,870 / 517 / 6.57% | 0.0522–0.0902 | 3.04 | 5.02 |
| 1 | 6,768 / 500 | 6,574 / 487 / 7.41% | 0.0625–0.0746 | 2.70 | 4.45 |
| 2 | 10,132 / 644 | 9,174 / 591 / 6.44% | 0.0544–0.0906 | 3.10 | 5.12 |
| 3 | 8,940 / 627 | 8,522 / 604 / 7.09% | 0.0519–0.0906 | 2.82 | 4.66 |
| 4 | 9,753 / 636 | 8,970 / 597 / 6.66% | 0.0510–0.0903 | 3.01 | 4.96 |

The EBM certainty filter issues every row it can at its floors, so the remainder is the band between its two cuts. There, the calibrated EBM puts every row at about 5–9% subscription probability (the nested block cuts vary slightly), and the observed rate agrees. It is a homogeneous, low-propensity population: Pass 2 needs symbolic segments that beat the EBM's own calibrated estimate several times over. The zero-fit extraction (§8) records, per fold, every predicate level's lift there.

**Integrated slack.** The filter's honest positives exceed the 0.33 precision floor by 58.6, 125.7, 180.4, 145.8 and 188.7 subscriber equivalents (tp − 0.33 × issued).

**Fold 3.** Fold 3's effective recall is 0.6252, 15 subscribers short of the floor.

## 5. Individual, collective and integrated requirements

| Level | Requirement | Population and denominator | Verified effective value |
|---|---|---|---|
| **Individual rule quality** | precision ≥ 0.20; recall 0.01–0.35; support ≥ 25 | precision on the Pass 2 population; recall of the arbiter population's subscribers (rescaled by the Pass 2 population's share at depth 3 and in the evaluator); support in Pass 2 rows | precision 0.20 = 2.70–3.10 × the Pass 2 rate (in the legacy profile it was about 1.7 × the 11–12% rate of a whole training population); the recall cap is 175–225 subscribers; support 25 is checked at depth 3 only: a depth-2 rule meets no support check in generation, and the evaluator's floor is 12 rows (`min(120, 25) // 2`) |
| **Collective Pass 2 obligations** | 2–8 rules; novelty ≥ 0.25; union precision ≥ 0.33; union ≥ 75 rows; objective union rows | the Pass 2 population, each row once | 0.33 = 4.45–5.12 × the Pass 2 rate; GLASS-A0 raised PR 47's 0.30 to the integrated floor so that filter and Pass 2 each meet it (mediant inequality) |
| **Integrated system** | precision 0.33, NPV 0.957, effective recall 0.63 exactly; coverage ≥ 1/2; ≥ 20 retained per class | all fitting rows of the fold (the lock); pooled outer rows (qualification) | registered floors and qualification criteria: unchanged by G-2 |

The legacy reference value **0.20 was verified in place before anything was decided**. It is the effective individual threshold at depth 3 and at the selector. It was never what rejected the candidates' replacements, because the beam had already removed them.

## 6. G-2: the change

**One change, in the permitted family "Pass 2 gate calibration and instrumentation".** G-2 is GLASS-A0 with the Pass 2 generator applying its existing per-rule Pass 2 constraints to depth-2 rules, as it already does at depth 3, before beam pruning.

* The constraints are support ≥ 25, coverage ≤ 0.99, precision in [0.20, 1.00] and recall in the rescaled [0.01, 0.35].
* Every beam slot then holds a rule the gates can admit, and the beam's subscriber ranking is applied among admissible rules only. That is the "recall first" the scorer intends.
* No threshold value changes.
* **Instrumentation.** The selector's per-rule gates are recorded as in G-1, plus every Pass 2 generation depth: considered, accepted, rejected by reason, distinct and kept rules, and how many meet the union precision alone and the union obligations alone.

**Unchanged:**

* GLASS-A0's filter (the Commit 2 locks, reproduced at zero fits; not G-1's extended grid, whose lower levels did not transfer);
* the Pass 1 generators, selector and union obligations, and the OOF remainder procedure;
* the evaluator, the selector's gates, cardinality, novelty, union precision 0.33 and support 75, and the objective;
* the beam score and width, complexity and diversity;
* CBC 300 s per phase with gapRel 0;
* the nested structure, the fold lock, the floors and the comparators.

**Implementation.** `selective_cascade/corrections/glass_g2.py` subclasses GLASS-A0's arbiter so that only the generator built for Pass 2 (`_new_generator(recall_scale=…)`) gets the G-2 constraints. Pass 1 is therefore GLASS-A0's, rule ids included. No PR 47 file and no sealed file is modified.

**Considered and not used** (each recorded in the hypothesis):

| Option | Why not |
|---|---|
| Lower the per-rule precision to the legacy lift (about 0.12) | It admits rules that cannot meet the 0.33 union and refills a subscriber-ranked beam with them: displacement again, one level down. "Lowering precision alone" does not address the cause. |
| Relax the union precision by the filter's slack | That is the "integrated positive-side allocation" family. Because the ILP maximizes union rows, a floor that keeps the integrated 0.33 for any union size is 0.33 − S / N₂ = 0.309–0.323 per fold, a negligible relaxation. G-1's outer positives exceed 0.33 by only about 64 subscriber equivalents in all, so the outer floor has little room either. |
| Rank Pass 2 rules by precision as well (fix the score) | That is candidate-generation scoring, outside the permitted families: it needs its own amendment (`correction_mechanisms.new_mechanism`). |
| `min_pass2_rules` 2 → 1 | It would let one strong segment form Pass 2; PR 47 amended Pass 1 this way. Cardinality is not a named family, so it needs an amendment. G-2 records how many single rules meet the union obligations alone, which is the evidence such an amendment would need. |
| Relax the recall cap | It admits none of G-1's candidates, which all failed precision as well. A rule above the cap needs more than a third of the Pass 2 population's subscribers (175–225) at three times its rate. |

**Expected effects** (sealed in the hypothesis):

1. Every Pass 2 candidate at the selector meets the per-rule gates. G-1's 100-of-100 rejections per fold fall to 0.
2. The S0 enumeration finds admissible depth-2 Pass 2 rules in at least 3 of 5 folds: about 0–60 per fold, mostly of 25–100 rows.
3. The Pass 2 selection stays proven infeasible at the collective obligations in at least 3 of 5 folds.
4. Where Pass 2 selects rules, it issues 75–300 fitting rows with 25–100 subscribers at in-sample union precision ≥ 0.33. Fold 3 locks only if Pass 2 adds ≥ 15 subscribers there.
5. Every fold whose Pass 2 stays empty reproduces its Commit 2 lock exactly. NPV is unchanged by construction.
6. If scored, Pass 2's outer precision falls below its in-sample value and pooled outer precision falls by at most 0.01. The most likely outcome is `no_op_S3`.

## 7. Configuration or architecture: reading the outcome

G-2 removes the configuration cause (displacement) and keeps the obligations that protect the registered floors. What it returns separates the two kinds of limitation:

| G-2 outcome | What it shows |
|---|---|
| **S0 no-op** (no admissible depth-2 Pass 2 rule in any fold; zero fits) | Architectural: the filtered population holds no symbolic segment meeting even the per-rule requirements. |
| **No-op S3** (admissible candidates, but the selection stays proven infeasible in every fold) | Architectural at the collective level: admissible rules exist but cannot form a union meeting the collective obligations. The generation record says whether single rules meet them alone, which would make cardinality the binding constraint. That needs an amendment. |
| **Pass 2 selects rules in some folds** | The configuration was a binding limitation and G-2 corrects it there. Scored (all folds lock) or descriptive (S2) as registered; no exact comparator exists, so it cannot qualify. |
| **S1 or computational failure** | Unresolved; never scored. |

In every case the outcome is GLASS's last iteration. G-2 remains scientifically useful as a developmental investigation even though formal qualification is unavailable.

**What the outcome documentation reports.** It reports G-2 against G-1 and GLASS-A0, per fold and pooled, from the sealed records only, with no new computation:

| Quantity | Source |
|---|---|
| Candidates before and after each generation constraint, by rejection reason | `g2_locks` folds *k* `generation.depths` (considered, accepted, rejected by reason, distinct, beam) |
| Candidates at the selector, eligible, rejections by gate and their overlaps | `g2_locks` folds *k* `gate_rejections`, and the `gates.*` arrays of each base-fit node (G-1's: record 15's run) |
| Single admissible rules meeting the union precision, or the union obligations, alone | `generation.depths` (`meets_union_precision`, `meets_union_obligations_alone`); S0 (record 21 `detail.s0`) |
| Selected Pass 2 rules (predicates, rows, subscribers) or the proof that none exists | `g2_locks` folds *k* `rules.pass2` and `pass2_selection` |
| Pass 2 recovery and false positives on fitting rows | `fitting_paths` of `filter+pass1+pass2`, path `pass2` (rows, positives) |
| Contribution beyond the EBM filter and Pass 1 | `points` of `filter+pass1` against `filter+pass1+pass2` (coverage, precision, NPV, effective recall, TP, FP) |
| Fold feasibility and stability | each fold's `status` and `candidate`; with outer scoring, the evaluation's fold coverage SD |
| Outer coverage, precision, NPV and effective recall (descriptive) | `g2_evaluation` and record 21's arrays, only when the outcome is S2 or scored |
| Compute | record 21 `charged` (fits, seconds) and each node's meter and CBC record |

The comparator dispositions stay as recorded. No exact comparator exists for GLASS, so the statistical disposition is at best `inconclusive: no exact comparator`.

## 8. Procedure and records

The Step 4A script (`pr48_step4a_g2.ps1`, outside the repository) runs, in order:

1. **Check** (read-only): HEAD, branch, your staged blobs, the working tree, and the registry (Run B's 16 records, then only the allowed iteration-2 records, in order).
2. **Apply** the delivered patch to the working tree.
3. **Test** before anything is sealed: the full suite, amendment authentication, the workflow self-checks, Commit 1 integrity, the registry with arrays and the correction guard.
4. **Seal** (record 17): `python -m selective_cascade.corrections.iteration2 seal --arm glass --sha256 f3484c6d…1a94`. The hypothesis record also seals `iteration2.py` and carries the exposure record: every outer result seen before sealing, and how it shaped the mechanism.
5. **S4** (records 18 and 19): `python -m selective_cascade.step4a run --close-second-iteration opaque`. GLASS is recorded as opened and OPAQUE as not opened.
6. **Implement** (record 20): `python -m selective_cascade.corrections.iteration2 implement --arm glass --runner selective_cascade.corrections.glass_g2:run --files …`.
7. **Extract** (zero fits): `python -m selective_cascade.corrections.glass_g2 extract --out <run folder>`. It packages, outside the repository and on fitting rows only:
   * per fold, the arbiter frame, labels, scores and the Commit 2 and G-1 Pass 2 populations;
   * G-2's admissible depth-2 rules;
   * the population's predicate lifts;
   * G-1's per-candidate gate arrays, from the local node stores.

   It runs after records 17–20 and before the fits, as the hypothesis states ("S0 and the extraction first, with zero fits"). It contains G-2's S0 enumeration, so it never runs before the hypothesis is sealed. It is the input for the development notebook and for documenting G-2's outcome.
8. **Run** (record 21): `python -m selective_cascade.corrections.iteration2 run --arm glass`. This runs:
   * G-2's S0;
   * the fits (at most 5 base and 5 M3 repeats, within 10 fits and 16,200 s);
   * the locks;
   * the outer actions and evaluation when not a no-op.

   The run is resumable: a completed node is reused, and an interrupted one gets one retry.
9. **Verify, audit, figure and package**: the registry with 21 records and arrays, both guards, preservation audit r3, the LR/EBM figure and the evidence zip.

**Order and timing.** The registry enforces hypothesis → S4 → implementation → outcome. The G-2 code is delivered with its hypothesis, but it is sealed only by record 20, after the hypothesis and S4 records. Nothing of G-2 is computed before records 17–20 exist, including the zero-fit S0 enumeration. The configuration is fixed in the registration, so no fitting-side selection among configurations happens after sealing.

**Runs** live under `step4a_corrections/iteration2/` with their own reservation and publication records. The iteration-1 guard (`corrections.runs --check`) never sees them.

## 9. The development notebook

[`glass_stage2_development.ipynb`](../glass_stage2_development.ipynb) inspects the corrected symbolic router (helpers: `selective_cascade/corrections/stage2_dev.py`). It reuses the generator, gates and ILP; nothing is re-implemented.

* **Configuration.** One editable cell selects the mode, the extraction, the fold, the profiles and `custom` overrides. The profiles are `legacy`, `recommended`, `pr47_corrected`, `glass_a0`, `g2` and `custom`, each labelled historical or corrected.
* **Parameters.** A table gives every field's effective value per profile, where it applies, and what a change needs:
  * a re-solved selection;
  * regenerated candidates;
  * a router refit (Pass 1 and the remainder);
  * or nothing.
* **Replay** (default, zero estimator fits):
  * populations: fitting pool, filter remainder, Pass 2 population;
  * G-1's recorded candidates, with gate overlays;
  * Pass 2 regenerated under each profile, on the OOF Pass 1 remainder or, for `legacy`, the whole arbiter population (the full-population vs OOF-remainder comparison), with rejection summaries, precision–recall scatter with the gate lines, and support and coverage distributions;
  * optionally the re-solved Pass 2 ILP: selected predicates and their subscribers;
  * the frozen references' fitting lock points: Pass 1 and Pass 2 routing, subscribers recovered, false positives and abstentions; and G-2's generation record once it has run.
* **Experiment** (explicit). Arbiter fits on fitting rows run only with `MODE = "experiment"`, `RUN_EXPERIMENT = True` and the confirmation string. Each fit is logged to an append-only ledger outside the repository. The results are development evidence outside the registered iterations and are never registry records.

The comprehensive developer environment remains PR 49.

## 10. Remaining limitations

* **In-sample.** Pass 2 rules are selected and measured on the same rows, as in GLASS-A0. G-2 keeps that registered design, and the fold lock judges the integrated system.
* **Reachability.** A precise depth-3 rule whose depth-2 parent is inadmissible is no longer reachable. Under PR 47's generator it was reachable only if that broad parent survived the beam, and in Run B none of their extensions passed.
* **Not tested here.** Cardinality, the beam score and integrated allocation are identified and not used (§6). Each needs its own registration.
* **No exact comparator.** No exact comparator exists for GLASS (C_ref is near-feasible and C_std cannot lock), so no GLASS candidate can qualify in PR 48 (`primary_claim.no_exact_comparator`).
* **Development evidence.** Every outer result is development evidence: the outer labels were exposed at the comparator release.

## 11. Outcome

**Recorded.** G-2 ran on 2026-12-23 (evidence `step4a_final/run_20261223_121913`; run `c4_20261223_123922`):

* record 17: the hypothesis;
* records 18–19: S4, GLASS opened and OPAQUE not opened;
* record 20: the implementation;
* record 21: the outcome, `no_op_S3`, charging 5 two-pass fits and 1,364.9 s.

Every fold's lock equals its Commit 2 lock, so there was no outer scoring. The suite passed (444) and preservation audit revision 3 was clean.

**Against the expectations** (§6):

| Expectation | Result |
|---|---|
| 1. G-1's 100-of-100 rejections fall to 0 | Met: every candidate at the selector met the per-rule gates. That was 40, 42 and 66 in folds 0–2; folds 3–4 had none (zero-fit replay). |
| 2. Admissible depth-2 rules in ≥ 3 of 5 folds, about 0–60 per fold | Met at the low end: 2, 2, 3, 0 and 0 (S0) |
| 3. The selection stays proven infeasible in ≥ 3 of 5 folds | Met: proven infeasible in all five |
| 4. Where Pass 2 selects, 75–300 rows at ≥ 0.33 | Not applicable: no fold selected |
| 5. Folds without Pass 2 reproduce their Commit 2 lock | Met in all five |
| 6. The most likely outcome is `no_op_S3` | Met |

**Reading** (§7): admissible candidates existed but could not form a union meeting the collective obligations, an architectural limit at the collective level under those obligations. The exhaustive frontier made this precise ([R-1 refinement](glass_r1.md#4-pass-2-under-the-registered-obligations)):

* no union of ≥ 75 rows reaches 0.33 in any fold over every admissible rule;
* with 25 rows and one rule, four folds become feasible;
* G-2's depth-2 gate could not reach the optimal rules in folds 1 and 4.

**Disposition:** not qualified (no-op), experimentally preserved, not designated, not economically assessed and not retired.
