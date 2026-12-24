![R-1 symbolic routing](prototype/bank_pipeline/research_logs/figures/pr48_step4a_r1_routing.png)

**Figure. R-1's symbolic routing, fitting side against outer development.** Pass 1 union NPV (A) and Pass 2 union precision (B) by fold: hollow = fitting (in-sample selection), filled = outer development (complete candidate in every fold; Wilson 95%). Locks: both passes in folds 0, 1 and 3; the filter alone in folds 2 and 4.

| Fold | Lock | Pass 1 fitting rows (leaked), NPV | Pass 1 outer rows (leaked), NPV | Pass 2 fitting rows (TP), precision | Pass 2 outer rows (TP), precision | Remainder rate (fitting) |
|---|---|---|---|---|---|---:|
| 0 | filter+pass1+pass2 | 1,381 (69), 0.950 | 344 (22), 0.936 | 145 (29), 0.200 | 35 (3), 0.086 | 0.065 |
| 1 | filter+pass1+pass2 | 349 (17), 0.951 | 83 (3), 0.964 | 210 (42), 0.200 | 27 (0), 0.000 | 0.074 |
| 2 | filter | 1,169 (55), 0.953 | 254 (12), 0.953 | 159 (33), 0.208 | 27 (2), 0.074 | 0.064 |
| 3 | filter+pass1+pass2 | 1,191 (59), 0.950 | 325 (16), 0.951 | 72 (15), 0.208 | 18 (5), 0.278 | 0.070 |
| 4 | filter | 1,629 (81), 0.950 | 314 (19), 0.939 | 185 (37), 0.200 | 0 (0), - | 0.065 |

Locked policy, pooled: Pass 1 752 rows (41 leaked subscribers); Pass 2 80 rows, 8 subscribers, 72 false positives (precision 0.100); 3 of the Pass 2 subscribers were missed by the native PR 47 cascade, and Pass 2 introduced 4 errors the native cascade did not make. Complete candidate in every fold: Pass 1 1,320 rows (72 leaked); Pass 2 107 rows, 10 subscribers.
