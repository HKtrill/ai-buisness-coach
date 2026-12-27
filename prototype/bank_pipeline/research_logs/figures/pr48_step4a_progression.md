![GLASS Pass 2 progression](prototype/bank_pipeline/research_logs/figures/pr48_step4a_progression.png)

**Figure. GLASS Pass 2 from inactive to operational.** A (fitting side): eligible / offered Pass 2 candidates at the selector and the rules selected, by fold. B, C (outer development, descriptive): the symbolic passes' issued rows and the locked policy's coverage. Outer values are development evidence on the 32,033 common outer rows, not test results; none is an economic finding.

| Configuration | Outcome | Folds with a Pass 2 selection | Outer coverage | Outer precision | Outer NPV | Outer eff. recall | Pass 1 rows (leaked) | Pass 2 rows (TP / FP) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GLASS-A0 | Commit 2 evaluation | 0 | 68.9% | 0.339 | 0.958 | 0.656 | 633 (35) | 0 (0 / 0) |
| G-1 | infeasible_S2 | 0 | 69.0% | 0.339 | 0.958 | 0.656 | 672 (39) | 0 (0 / 0) |
| G-2 | no_op_S3 | 0 | not outer-scored | | | | | |
| R-1 | scored | 5 | 69.5% | 0.336 | 0.958 | 0.658 | 752 (41) | 80 (8 / 72) |
