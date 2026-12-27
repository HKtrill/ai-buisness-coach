# PR 48 Commit 4, Step 4B — verification record

Rendered by `python -m selective_cascade.model_evidence report` from the evidence folder `run_20261224_025334`. Method, findings and dispositions are in [Step 4B](step4b_model_evidence.md); this file holds the run's numbers. Zero estimator fits. Windows, Python 3.14.3, numpy 2.5.4, interpret 0.7.8, scikit-learn 1.9.1, xgboost 3.4.1.

**Outcome: every check passed.**

| Check | Result | Passed |
|---|---|---|
| Dependency map: every array the PR 47 and PR 48 records bind has exactly one declaration | 3,543 arrays in 147 records | yes |
| PR 47 node store: every receipt is the one the stream seal binds and every output file matches it | 242 of 242 nodes, 306 files, 378 MB | yes |
| Full replay: every scored row of every request, from the preserved producers | GLASS 25 of 25 requests, 158,956 rows; OPAQUE 25 of 25 requests, 158,956 rows | yes |
| GLASS additive traces: same-input reconstruction and sealed-score reproduction within 1e-9 | 25 of 25 requests, 15 producers, 0 mismatched rows | yes |
| GLASS main-effect terms: the same terms in every fitting and outer stream of every fold | covered | yes |
| Outer terms and features: equal to those PR 47 Step 4B stored, within 1e-9 | 5 folds, largest difference 0 | yes |
| Estimator, solver and calibration fits during the replays (metered) | 0 | yes |
| GLASS error review: no single feature axis or registered pair meets the reading for leftover error | 36 tests, smallest p 0.0104 against 0.0014 | yes |
| GLASS-A0: locks, outer actions and evaluation re-derived from the preserved stores | reproduced in the recorded environment | yes |
| OPAQUE-B0 and OPAQUE-A0: locks, outer actions and evaluation re-derived from the preserved stores | reproduced in the recorded environment | yes |

## PR 47 node store

Run `c3_20261211_013655`, stream seal `6680f4f32bb6a3b1…`.

| Node kind | Nodes | Output files | MB |
|---|---:|---:|---:|
| ebm_lock | 16 | 16 | 60.8 |
| ebm_producer | 16 | 16 | 9.2 |
| glass_crossfit | 16 | 16 | 1.8 |
| glass_router | 16 | 16 | 10.4 |
| lr | 16 | 32 | 34.7 |
| mlp | 16 | 32 | 34.8 |
| pool | 16 | 32 | 15.6 |
| request | 50 | 50 | 6.1 |
| rf_crossfit | 16 | 16 | 1.6 |
| rf_router | 16 | 16 | 69.8 |
| stage3_block | 16 | 32 | 96.5 |
| xgb_lock | 16 | 16 | 12.2 |
| xgb_producer | 16 | 16 | 24.7 |

## Full replay of the scoring requests

Largest absolute difference from the sealed column over every scored row, and rows whose route, prediction or flag differs.

| Arm | Requests | Rows | Stage 1 probability | Router confidence | Stage 3 raw | Stage 3 calibrated | Routes | Flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GLASS | 25 | 158,956 | 0 | 0 | 0 | 0 | 0 | 0 |
| OPAQUE | 25 | 158,956 | 0 | 0 | 0 | 0 | 0 | 0 |

## GLASS additive traces

Every row of the 25 requests the GLASS decision stages use.

| Check | Rows | Largest error | Rows with any difference | Rows above 1e-12 | Mismatched rows |
|---|---:|---:|---:|---:|---:|
| LR: additive score = decision function | 158,956 | 0 | 0 | 0 | 0 |
| LR: rebuilt = sealed probability | 158,956 | 0 | 0 | 0 | 0 |
| LR: flag | 158,956 | exact | — | — | 0 |
| EBM: additive score = decision function | 158,956 | 1.8e-15 | 89,316 | 0 | 0 |
| EBM: rebuilt = sealed raw score | 158,956 | 3.3e-16 | 84,527 | 0 | 0 |
| EBM: flag | 158,956 | exact | — | — | 0 |
| EBM: calibrated value rebuilt from the additive score (reported only) | 158,956 | 4.3e-13 | 147 | 0 | 0 |

Distribution of the raw-score error in the request with the largest one (`outer_4.glass.score_b4`): median 2.8e-17, 90% 1.1e-16, 99% 1.1e-16, 99.9% 2.2e-16, maximum 3.3e-16.

Affected rows: none.

| Request | Rows | LR error | EBM additive error | EBM raw error | Interaction terms | Distinct raw / calibrated scores |
|---|---:|---:|---:|---:|---:|---:|
| `outer_0.glass.score_b0` | 6,406 | 0 | 8.9e-16 | 2.2e-16 | 0 | 5,595 / 42 |
| `outer_1.glass.score_b1` | 6,413 | 0 | 8.9e-16 | 2.2e-16 | 0 | 5,604 / 56 |
| `outer_2.glass.score_b2` | 6,399 | 0 | 1.3e-15 | 2.2e-16 | 0 | 5,534 / 60 |
| `outer_3.glass.score_b3` | 6,410 | 0 | 1.8e-15 | 2.2e-16 | 0 | 5,544 / 46 |
| `outer_4.glass.score_b4` | 6,405 | 0 | 8.9e-16 | 3.3e-16 | 0 | 5,566 / 57 |
| `pair_0_1.glass.score_b0` | 6,277 | 0 | 8.9e-16 | 2.2e-16 | 0 | 5,487 / 56 |
| `pair_0_1.glass.score_b1` | 6,282 | 0 | 1.8e-15 | 2.2e-16 | 0 | 5,493 / 46 |
| `pair_0_2.glass.score_b0` | 6,338 | 0 | 1.8e-15 | 2.2e-16 | 0 | 5,537 / 61 |
| `pair_0_2.glass.score_b2` | 6,339 | 0 | 8.9e-16 | 2.2e-16 | 0 | 5,484 / 54 |
| `pair_0_3.glass.score_b0` | 6,338 | 0 | 1.3e-15 | 2.2e-16 | 0 | 5,537 / 45 |
| `pair_0_3.glass.score_b3` | 6,330 | 0 | 8.9e-16 | 2.2e-16 | 0 | 5,480 / 47 |
| `pair_0_4.glass.score_b0` | 6,277 | 0 | 1.3e-15 | 2.2e-16 | 0 | 5,487 / 50 |
| `pair_0_4.glass.score_b4` | 6,268 | 0 | 1.3e-15 | 2.2e-16 | 0 | 5,453 / 52 |
| `pair_1_2.glass.score_b1` | 6,413 | 0 | 8.9e-16 | 2.2e-16 | 0 | 5,604 / 47 |
| `pair_1_2.glass.score_b2` | 6,399 | 0 | 8.9e-16 | 2.2e-16 | 0 | 5,534 / 48 |
| `pair_1_3.glass.score_b1` | 6,413 | 0 | 8.9e-16 | 2.2e-16 | 0 | 5,604 / 44 |
| `pair_1_3.glass.score_b3` | 6,410 | 0 | 8.9e-16 | 2.2e-16 | 0 | 5,544 / 51 |
| `pair_1_4.glass.score_b1` | 6,350 | 0 | 8.9e-16 | 2.2e-16 | 0 | 5,550 / 43 |
| `pair_1_4.glass.score_b4` | 6,337 | 0 | 1.8e-15 | 2.2e-16 | 0 | 5,510 / 44 |
| `pair_2_3.glass.score_b2` | 6,399 | 0 | 8.9e-16 | 2.2e-16 | 2 | 5,534 / 50 |
| `pair_2_3.glass.score_b3` | 6,410 | 0 | 1.8e-15 | 2.2e-16 | 2 | 5,544 / 46 |
| `pair_2_4.glass.score_b2` | 6,339 | 0 | 8.9e-16 | 2.2e-16 | 0 | 5,485 / 49 |
| `pair_2_4.glass.score_b4` | 6,337 | 0 | 8.9e-16 | 2.2e-16 | 0 | 5,510 / 51 |
| `pair_3_4.glass.score_b3` | 6,330 | 0 | 8.9e-16 | 3.3e-16 | 0 | 5,480 / 41 |
| `pair_3_4.glass.score_b4` | 6,337 | 0 | 8.9e-16 | 2.2e-16 | 0 | 5,510 / 36 |

| Outer fold | Requests traced | Rows | Main effects shared | Interaction terms | EBM intercepts, fitting producers | Outer producer |
|---|---:|---:|---|---|---|---:|
| 0 | 5 of 5 | 31,625 | yes | none | 0.0830, 0.0715, 0.0846, 0.0795 | 0.0810 |
| 1 | 5 of 5 | 31,836 | yes | none | 0.0830, 0.0923, 0.0998, 0.0916 | 0.0944 |
| 2 | 5 of 5 | 31,897 | yes | 2 in `pair_2_3.glass.score_b3` | 0.0715, 0.0923, 0.0881, 0.0696 | 0.0875 |
| 3 | 5 of 5 | 31,897 | yes | 2 in `pair_2_3.glass.score_b2` | 0.0846, 0.0998, 0.0881, 0.0904 | 0.0922 |
| 4 | 5 of 5 | 31,701 | yes | none | 0.0795, 0.0916, 0.0696, 0.0904 | 0.0910 |

Against the outer-row terms and features PR 47 Step 4B stored: largest difference 0, 0 differing rows in the five outer requests.

## GLASS error review

GLASS-A0 on the 32,033 common outer rows; expected errors are those the calibrated EBM probability implies.

| Issued class | Rows | Observed errors | Expected | Ratio | z | Folds above expectation |
|---|---:|---:|---:|---:|---:|---:|
| issued negative | 14,911 | 624 | 593.4 | 1.052 | +1.29 | 4 of 5 |
| issued positive | 7,153 | 4,729 | 4,713.4 | 1.003 | +0.42 | 3 of 5 |

Errors along the EBM probability, five equal-count groups inside each fold (observed / expected):

| Issued class | Group 1 | Group 2 | Group 3 | Group 4 | Group 5 |
|---|---:|---:|---:|---:|---:|
| issued negative | 34 / 34.9 | 95 / 91.1 | 92 / 89.8 | 158 / 134.2 | 245 / 243.4 |
| issued positive | 1,100 / 1,108.0 | 981 / 992.0 | 918 / 894.7 | 940 / 939.1 | 790 / 779.6 |

Errors along the LR probability, five equal-count groups inside each fold (observed / expected):

| Issued class | Group 1 | Group 2 | Group 3 | Group 4 | Group 5 |
|---|---:|---:|---:|---:|---:|
| issued negative | 96 / 94.2 | 96 / 111.7 | 131 / 120.7 | 138 / 125.5 | 163 / 141.2 |
| issued positive | 1,040 / 1,053.1 | 1,166 / 1,133.1 | 935 / 921.9 | 889 / 904.1 | 699 / 701.2 |

## Cost and evidence

Replays and traces: 479 s over 15 producing contexts. Fits: 0.

| Evidence file | SHA-256 |
|---|---|
| `dependencies.json` | `e4d19db3bb3465cc93c868b65f22414a1e42d2a4dec6e902ca6d1dbaa09d31a0` |
| `node_store.json` | `529c296602481f755506d1372935798ad9eaf1ee98ddcd6dd7ac6a7cbf4bc769` |
| `replay/replay.json` | `0163bf1e11e4ac3c63f76bc28ed4575732ff4cc63f32bc41b28da56cb9b53037` |
| `errors.json` | `cb89a5502ee4dd64b8c35559e3f6c642b89fb9415b45438f1bdcfb300e078de7` |
| `glass_a0_verify.json` | `4bb23a52e2d2457ee219b33ec054289d7a52ef2d6f479197681fa47455448dc1` |
| `opaque_verify.json` | `17aae3afb1282c7f9e3aa31232bda7a77a0a11697278a2bb4807a3f970049bbc` |
