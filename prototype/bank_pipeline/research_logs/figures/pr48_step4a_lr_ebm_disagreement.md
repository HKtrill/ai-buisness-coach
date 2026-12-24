![LR/EBM disagreement](prototype/bank_pipeline/research_logs/figures/pr48_step4a_lr_ebm_disagreement.png)

**Figure. LR/EBM prediction disagreement in the GLASS arm (descriptive; different populations per panel).** A: outer common rows (n = 32,033), PR 47 Stage 1 (LR) by Stage 3 (EBM) calls at their fitting-locked cuts. B: fitting pools, band 0 (highest EBM scores) of EBM positive calls, EBM error with and without LR disagreement. E1 was negative in every fold under the registered band screen.

| LR call | EBM call | Rows | Subscribers | Rate [Wilson 95%] |
|---|---|---:|---:|---|
| positive | positive | 5,253 | 2,131 | 40.6% [39.2, 41.9] |
| positive | negative | 2,981 | 236 | 7.9% [7.0, 8.9] |
| negative | positive | 461 | 147 | 31.9% [27.8, 36.3] |
| negative | negative | 23,338 | 1,183 | 5.1% [4.8, 5.4] |

| Fold | LR disagrees: errors / rows | LR agrees: errors / rows | Strong cell |
|---|---:|---:|---|
| 0 | 46 / 63 (73.0%) | 1,284 / 2,497 (51.4%) | yes |
| 1 | 42 / 61 (68.9%) | 1,317 / 2,572 (51.2%) | yes |
| 2 | 39 / 74 (52.7%) | 1,290 / 2,523 (51.1%) | no |
| 3 | 37 / 50 (74.0%) | 1,326 / 2,607 (50.9%) | yes |
| 4 | 58 / 90 (64.4%) | 1,275 / 2,516 (50.7%) | yes |
