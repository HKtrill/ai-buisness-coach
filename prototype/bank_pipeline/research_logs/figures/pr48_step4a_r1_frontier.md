# pr48_step4a_r1_frontier (zero fits; fitting-side bounds)

Pass 2 (Commit 2 Pass 2 population; rows issued after the Commit 2 Pass 1, rows / subscribers):

| fold | admissible at 0.15 / 15 | union 0.33 | 0.25 | 0.20 (R-1) | 0.15 | R-1 optimum on the population |
|---|---|---|---|---|---|---|
| 0 | 116 | 38 / 12 | 78 / 19 | 171 / 33 | 297 / 42 | 160 / 32 |
| 1 | 424 | 66 / 22 | 131 / 33 | 233 / 47 | 451 / 68 | 260 / 52 |
| 2 | 171 | 68 / 22 | 99 / 25 | 148 / 32 | 252 / 37 | 160 / 32 |
| 3 | 395 | unresolved | unresolved | 94 / 19 | 168 / 27 | 94 / 19 |
| 4 | 123 | 36 / 13 | 94 / 24 | 234 / 44 | 460 / 64 | 220 / 44 |

Pass 1 (in-sample, real generator and selector): rows routed / integrated NPV

| fold | GLASS-A0 | union NPV 0.95 (R-1) | union NPV 0.94 | union NPV 0.94, rule precision 0.90, rule leakage 0.08 | union NPV 0.93, rule precision 0.90, rule leakage 0.10, union leakage 0.25, support 60 |
|---|---|---|---|---|---|
| 0 | 404 / 0.9582 | 1381 / 0.9571 | 1554 / 0.9565 | 1545 / 0.9568 | 2451 / 0.9551 |
| 1 | 300 / 0.9575 | 349 / 0.9572 | 958 / 0.9563 | 1429 / 0.9565 | 2096 / 0.9551 |
| 2 | 1048 / 0.9574 | 1169 / 0.9569 | 1169 / 0.9569 | 1471 / 0.9553 | 2606 / 0.9534 |
| 3 | 381 / 0.9580 | 1191 / 0.9573 | 1302 / 0.9569 | 1802 / 0.9566 | 2859 / 0.9555 |
| 4 | 504 / 0.9578 | 1629 / 0.9568 | 1629 / 0.9568 | 1860 / 0.9564 | 3211 / 0.9561 |

These are fitting-side bounds, not outcomes. R-1's outer development result is in [pr48_step4a_r1_routing](pr48_step4a_r1_routing.md).
