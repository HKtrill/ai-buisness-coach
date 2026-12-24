# PR 48 Step 4A — Literature benchmarking (planning evidence)

**Status.** Planning evidence only. Nothing here changes a registration, record, floor, margin or disposition. No estimator was fitted, no policy locked, no outer candidate evaluated and no held-out row read.

**How to read the numbers.**
* Project figures come from tracked records.
* Published figures were read from each source's methods and results sections where accessible; the limitations below list what was not.
* Cross-study comparisons are descriptive context. They are not paired tests and not independent validation.
* Summary and planning context: [PR 48 log, Step 4A](../README.md#literature-benchmarking-planning-evidence).

## Dataset identity

The project reads `data/raw/bank-additional-full.csv` (`data/bank_database.py`): 41,188 contacts, 4,640 subscribers (11.27%) and 20 inputs, including five social and economic indicators. It does not use the older `bank-full.csv` (45,211 contacts, 5,289 subscribers, 11.70%, 16 inputs with `balance` and day of month). PR 47 already lists that file as an external study's dataset (`step5a_execution_v1.json`, `external`).

The PR 47–48 evaluation population is the 32,033 eligible training rows (3,697 subscribers, 11.54%), split into five stratified random development blocks (`make_folds(y, 5, 42)`).

| Version | Rows | Inputs | Notes |
|---|---:|---:|---|
| `bank-additional-full.csv` | 41,188 | 20 | May 2008 – Nov 2010; described by UCI as very close to the data of Moro et al. (2014). Used here |
| `bank-full.csv` | 45,211 | 16 | Older release; origin of Moro et al. (2011); OpenML 1461 / task 14965 |
| `bank-additional.csv`, `bank.csv` | 4,119; 4,521 | 20; 16 | Random 10% subsets |
| Moro et al. (2014) data | 52,944 | 150 → 22 | Proprietary, May 2008 – Jun 2013 |

## The project's prediction setting

* **Pre-contact inputs only.** `duration` is excluded because it is post-call. The UCI documentation says it should be discarded for a realistic predictive model.
* **Prior-campaign regime excluded by design.** `pdays` and `poutcome` are excluded; `previous` is not in the excluded list (`data/preprocessing/bank_preprocessing.py`). Studies that keep `pdays` and `poutcome` are not leaking post-call information. They answer a broader question, so they are treated as partially comparable rather than invalid.
* **Past-only target encodings** on a contact-day timeline (PR 47 as-of contract).
* **Fitting-side selection** of every lock and cut.
* **Development evaluation** on exposed rows. The final test population is closed.

## Studies and comparability

Classes:
* **A**: closely comparable;
* **B**: partially comparable, with identifiable differences;
* **C**: contextual only (`duration`, altered prevalence, a different population or incompatible metrics).

No class-A study was found among the 14 dataset-specific sources reviewed here (the table below). The review was targeted rather than systematic, so a closely comparable study outside it cannot be ruled out.

| Source | Data; `duration` / `pdays` / `poutcome` | Evaluation | Reported (ROC-AUC unless stated) | Class |
|---|---|---|---|---|
| Moro, Laureano & Cortez (2011) | 45,211; kept / kept / kept | random 2/3–1/3, 20 runs | SVM .938, NB .870, DT .868 (Table 3) | C |
| Moro, Cortez & Rita (2014) | 52,944 proprietary; pre-call features only | rolling window on 1,293 contacts, Jul 2012 – Jun 2013 | NN .794, SVM .767, DT .757, LR .715 (Table 5) | C (different population) |
| Chlebus & Osika (2020), working paper | 41,188; excluded / kept / kept | 70/30 (randomness not stated) | XGBoost .8025, GBM .7955, CatBoost .7952, RF .7907 (Table 5) | B |
| Lertvipada & Laohakiat (2025) | 41,188; excluded / binarized / not stated | split not stated; best of nine preprocessing combinations per model | LightGBM .805, XGBoost .798, LR .794, RF .787; with `duration` .948 / .941 / .937 / .914 (Tables 2–3) | B |
| Guo et al. (2023) | 30,488 complete-case rows; excluded / not stated / not stated | random 80/20, single split | MLP trained by EFO .7931; other metaheuristics .716–.771 (Table 1) | B |
| Abd Elmoneam et al. (2026), as recorded in PR 47 | 45,211; excluded / pdays-derived / prior success used | stratified random 80/20 | stacking .8102; precision .358 and recall .653 at 0.5 (Table 7) | B |
| van der Leije (2020), BSc thesis | 41,176; excluded / kept / kept | chronological: rolling test Aug – Nov 2010 (868 contacts) | ANN .757, RF .745, LR .742 (Table 4) | B |
| Feng et al. (2022) | 41,188 → 2,000 balanced; all inputs | 33/33/33, 20 repeats | balanced test: AUC .894 (Table 5) | C |
| Grinsztajn et al. (2022) | OpenML 1461 → 10,578 balanced rows, 7 numeric inputs | benchmark splits | accuracy only | C |
| Coors et al. (2021) | OpenML 14965; inputs as provided | 10-fold outer CV | interpretable componentwise boosting .854–.898; RF .931; AutoML .937 (Table 2) | C |
| Dash et al. (2018); Wei et al. (2019) | "bank-mkt" (version and inputs not stated) | 10-fold CV | rule sets about as accurate as RF and boosting; rule-based logistic Brier .0779 against boosted trees .0798 | C |
| Wei & Zhu (2024/2026) | 45,211; rules use `duration` | 5-fold CV | F1 (averaging not stated): rule network 77.62, LightGBM 75.28 (Table 1) | C |
| Pugnana et al. (2024) | UCI bank (16 inputs, 11.7%) | bootstrap over a fixed split | selective error .012–.056 at coverage .70; most methods reject the minority class disproportionately (Table B3; Sec. 5.2) | C |

## Project figures (development evidence)

| System | ROC-AUC | AP | Coverage | Precision | NPV | Effective recall |
|---|---:|---:|---:|---:|---:|---:|
| Corrected GLASS / OPAQUE (native calls) | .7857 / .7848 | .3981 / .4166 | 1 / 1 | .2405 / .4124 | .9519 / .9462 | .7290 / .6137 |
| Stage 3 EBM / XGBoost = `ebm_engineered` / `xgb_engineered` standalones (raw scores; own cuts) | .7910 / .7915 | .4158 / .4268 | 1 / 1 | .3987 / .4082 | .9461 / .9464 | .6162 / .6164 |
| PR 45 GLASS / OPAQUE; PR 46 GLASS B | .7847 / .7888; .7904 | .3947 / .4084; .4182 | — | — | — | — |
| GLASS-A0 (traced; infeasible) | — | — | .6888 | .3389 | .9582 | .6557 |
| OPAQUE-B0 / OPAQUE-A0 (near-feasible; failed) | — | — | .8191 / .5921 | .4494 / .4453 | .9511 / .9600 | .5418 / .5423 |

Sources: PR 47 `c5_20261214_164848/step5b_evaluation.json`; `c5_20261214_130252/step5a_handoff.json` (the `xgb_engineered` NPV is derived from its counts); PR 48 Steps 2B and 3B. **Correction (Step 4A revision 4):** the designated standalones are the corrected Stage 3 producers. Their fold-0 outer raw-score and probability array digests in Step 5A equal `glass.fold0.B.score` and `opaque.fold0.B.score` in PR 47 Step 4B (`c4_20261213_173854/step4b_outer.json`), and their pooled confusion counts are identical. Step 5B's `stage3_raw` metrics are therefore their ranking metrics, and PR 47's P3/P4 already compare each cascade with its own best component (GLASS AP −.0176 [−.0292, −.0056], worse; OPAQUE AP inconclusive, loss comparable). The historical PR 39 values (ROC-AUC .8051–.8134 and AP .4308–.4462 on the previously exposed test split, with look-ahead encodings) are not comparable with these.

## Findings

* **Ranking quality is in line with the reviewed studies.** Our pooled ROC-AUC is .7848–.7915 (corrected OPAQUE to the XGBoost Stage 3 score). The gap depends on which studies are compared (**corrected in Step 4A revision 5**; the earlier ".011–.020 below .798–.8102" mixed two comparison sets):
  * against the best results of the two same-file studies on full-size random or unstated splits (`bank-additional-full`, 41,188 rows: Chlebus & Osika XGBoost .8025; Lertvipada & Laohakiat LightGBM .805): .011–.020 lower (.8025 − .7915 = .0110 to .805 − .7848 = .0202);
  * adding the stacking result on the older `bank-full.csv` (Abd Elmoneam et al. .8102): .011–.025 lower (.8102 − .7848 = .0254);
  * Guo et al.'s complete-case MLP (.7931; 30,488 rows, version not named) is .002–.008 above ours.

  These studies use random or unstated splits, keep or do not state prior-campaign variables and report single holdouts, whose ROC-AUC standard error is about .007 for 12,356 rows (Hanley–McNeil). One reports the best of nine preprocessing combinations. The differences are modest and cannot be attributed reliably to models rather than to protocol.
* **Chronological evaluation is lower.** Published chronological results are .742–.757 on the 2010 tail of the same file (an unreviewed thesis) and .715–.794 on Moro et al.'s 2012–2013 data. PR 42 measured .056–.089 lower pooled ROC-AUC under chronological splits (LR, on the 13,771 rows of its five chronological windows), and within-period Stage 1 discrimination of only .49–.67: on these data, pooled ROC-AUC largely ranks calendar periods.
* **The interpretable–black-box ranking gap is small.**
  * Published, without `duration`: LR .794 against LightGBM .805 in one study.
  * Internal: GLASS .7857 against OPAQUE .7848; EBM .7910 against XGBoost .7915.
  * The parity predates feature engineering. In Step 5A (same rows, folds and protocol; own cuts; no intervals), EBM against XGBoost differs by loss .2102 / .2091 with original features and .1959 / .1917 with engineered features (F2 .5466 / .5580 and .5556 / .5594). The only large internal gap is LR against XGBoost (about .089 in loss at both levels).
  * None of the reviewed studies evaluates selective decisions under subscriber-recall and class-retention constraints, so the project's operating trade-offs have no external counterpart in this review.
* **Common evaluation practices** on this dataset that the project's design avoids:
  * including `duration`, which adds .127–.143 ROC-AUC within one study;
  * reporting accuracy near the 88.3–88.7% majority baseline;
  * balanced test sets;
  * best-of-grid reporting;
  * accuracy-oriented abstention that lowers selective error by rejecting subscribers.

## Predictive expectations

* **Floors.** The floors come from the contract's own derivation: native calls, the ten-point recall-concession limit and the protocol margin. The reviewed literature supports none of them numerically and contradicts none.
  * GLASS's floors are reasonable and attainable.
  * OPAQUE's lie at the edge of the attainable region: both prototypes ended near-feasible.
  * The starting NPV values (.967, .963) remain descriptive reporting targets.
* **Established statistical methodology:** paired bootstrap intervals, Bonferroni and intersection–union decisions (Berger 1982), corrected cross-validation inference (Nadeau & Bengio 2003).
* **A common convention:** a ±.01 practical-equivalence region, stated as an analyst's default for accuracy (Corani et al. 2017).
* **Project-specific practical margins or safeguards:** .01 coverage, .005 selective risk, .02 retention and effective recall. Non-inferiority methodology requires such margins to be pre-specified and justified by domain judgement (FDA 2016). Their domain justification is a Phase 3 question.
* **Engineering safeguards, not tests:** fold coverage SD ≤ .05 (no unbiased estimator of K-fold variance exists; Bengio & Grandvalet 2004), and positive benefit in ≥ 4 of 5 folds (6/32 = .1875 under a symmetric, independent null).
* **No external or internal basis as gates:** the 10% relative risk reduction and the 2.0 pooled enrichment.
* **Precision, NPV and effective recall:** no source supplies a practical margin.

## Limitations

* Abd Elmoneam et al. (2026) could not be re-inspected here. Its values are those authenticated in PR 47.
* Moro et al. (2014) Figure 2 could not be read reliably, so no metrics are derived from it.
* Several sources omit the file version, feature set or split.
* Values were read from fetched text, not the original layout.
* AP and ROC-AUC of the original-feature standalones were not recorded; they can be computed without fits from the Step 5A archives, which would be a new outer metric computation.
* A publication-level claim would need:
  * a common-protocol re-implementation of strong published baselines on these rows and folds;
  * forward-in-time or independent-population evaluation;
  * multi-seed training-variability evidence.

## Sources preserved for Phase 3 economic evaluation

Verified for Step 4A revision 4; not used in any PR 48 criterion.

* **Correa Bahnsen, Aouada & Ottersten (2015)**, *Example-dependent cost-sensitive decision trees*, Expert Systems with Applications 42(19), 6609–6619. In the direct-marketing experiment (UCI bank marketing data with `balance`), a missed subscriber costs (balance × 20%) × 2.463333%, the average 2008–2010 Portuguese retail interest-rate spread; a contact costs an administrative C_a for every predicted positive. Savings are measured against the cheaper of predicting all positive or all negative. Discrepancies to keep: the text cites about 45,000 clients while its table lists 37,931 observations (12.62% positives); the authors' `costcla` loader, as ported in `empulse`, defaults to a 25% deposit fraction. Checked against a preprint copy. The formula needs `balance`, which `bank-additional-full.csv` lacks.
* **Profit-based model evaluation:** Verbeke et al. (2012), maximum profit (European Journal of Operational Research 218(1), 211–229); Verbraken, Verbeke & Baesens (2013), expected maximum profit, IEEE TKDE 25(5), 961–973, which treats cost and benefit parameters as distributions.
* **Value-weighted recall has prior art:** Value Detection Rate (Dervovic, Amiri & Cashmore, JP Morgan AI Research, ICAPS 2023 FinPlan workshop) and amount-weighted recall (*Cost-dependent decision thresholds for blocking suspicious transactions with machine learning*, arXiv:2612.04292). Novelty should not be claimed.
* **Dataset independence:** UCI describes `bank-full.csv` as an older version of the same dataset with fewer inputs. It is related, not an independent replication, and its rows cannot be linked to `bank-additional-full.csv`.

## References

1. Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306
2. Moro, S., Laureano, R., & Cortez, P. (2011). Using data mining for bank direct marketing: An application of the CRISP-DM methodology. *ESM 2011*, 117–121. https://hdl.handle.net/1822/14838
3. Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22–31. https://doi.org/10.1016/j.dss.2014.03.001
4. Chlebus, M., & Osika, Z. (2020). University of Warsaw, Faculty of Economic Sciences, Working Paper 15/2020 (321). https://www.wne.uw.edu.pl/files/6115/9104/4221/WNE_WP321.pdf
5. Lertvipada, C., & Laohakiat, S. (2025). *Science Essence Journal*, 41(2), 180–201. https://ejournals.swu.ac.th/index.php/sej/article/download/16722/13380/66739
6. Guo, W., Yao, Y., Liu, L., & Shen, T. (2023). *Scientific Reports*, 13. https://doi.org/10.1038/s41598-023-47177-7
7. Abd Elmoneam, G. A., Khalid, H., Taha, M., & Salah, H. (2026). *Computational Discovery and Intelligent Systems*, 5, 1–55. https://doi.org/10.66279/016z8w59
8. van der Leije, P. (2020). *Speedy success* (BSc thesis), Erasmus University Rotterdam. https://thesis.eur.nl/pub/53388/Final_Version_Thesis_455987.pdf
9. Feng, Y., Yin, Y., Wang, D., & Dhamotharan, L. (2022). *Journal of Business Research*, 139, 368–382. https://doi.org/10.1016/j.jbusres.2021.09.067
10. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). NeurIPS Datasets and Benchmarks. https://arxiv.org/abs/2207.08815
11. Coors, S., Schalk, D., Bischl, B., & Rügamer, D. (2021). arXiv:2109.05583. https://arxiv.org/abs/2109.05583
12. Dash, S., Günlük, O., & Wei, D. (2018). NeurIPS 31. https://arxiv.org/abs/1805.09901
13. Wei, D., Dash, S., Gao, T., & Günlük, O. (2019). ICML, PMLR 97. https://proceedings.mlr.press/v97/wei19a.html
14. Wei, B., & Zhu, Z. (2024; v2 2026). arXiv:2408.11918. https://arxiv.org/abs/2408.11918
15. Pugnana, A., Perini, L., Davis, J., & Ruggieri, S. (2024). *DMLR*. https://arxiv.org/abs/2401.12708
16. Corani, G., Benavoli, A., Demšar, J., Mangili, F., & Zaffalon, M. (2017). *Machine Learning*. https://arxiv.org/abs/1609.08905
17. U.S. FDA (2016). *Non-Inferiority Clinical Trials to Establish Effectiveness*. https://www.fda.gov/regulatory-information/search-fda-guidance-documents/non-inferiority-clinical-trials
18. Nadeau, C., & Bengio, Y. (2003). *Machine Learning*, 52, 239–281. https://doi.org/10.1023/A:1024068626366
19. Bengio, Y., & Grandvalet, Y. (2004). *JMLR*, 5, 1089–1105. https://jmlr.org/papers/v5/grandvalet04a.html
20. Berger, R. L. (1982). *Technometrics*, 24(4), 295–300. https://doi.org/10.2307/1267823
21. Hanley, J. A., & McNeil, B. J. (1982). *Radiology*, 143(1), 29–36. https://doi.org/10.1148/radiology.143.1.7063747
