# PR 48 Commit 4, Step 4A — index

Step 4A is complete. Its documents are in this folder. Its records and registrations stay one level up, because sealed code and records bind their paths. [Back to the PR 48 log](../README.md)

## Documents

| Document | Holds | Earlier name (in `research_logs/pr48/`) |
|---|---|---|
| [correction_cycle.md](correction_cycle.md) | Closure: the correction cycle, R-1, the dispositions, the final audit and the PR 50 naming review. Start here | `step4a_correction_cycle.md` |
| [glass_g2.md](glass_g2.md) | GLASS iteration 2 (G-2): diagnosis, change and outcome | `step4a_glass_g2.md` |
| [glass_r1.md](glass_r1.md) | R-1, the two-pass feasibility refinement: frontier, configuration and outcome | `step4a_glass_r1.md` |
| [literature_benchmark.md](literature_benchmark.md) | Published Bank Marketing results and their comparability | `step4a_literature_benchmark.md` |
| [preservation_audit.md](preservation_audit.md) | What Phase 3 needs, where it lives and the audit results | `step4a_preservation_audit.md` |
| [stage2_configuration_inventory.md](stage2_configuration_inventory.md) | Stage 2 settings: varied, fixed and inert | `step4a_stage2_configuration_inventory.md` |

A sealed record or registration may still name a document by its earlier name. In these documents, `step4a_…/` paths without a link are relative to `research_logs/pr48/`.

## Kept at the PR 48 root

| Path | Holds | Why it stays |
|---|---|---|
| [step4a_registry/](../step4a_registry/) | The 21 registry records | Path fixed in the sealed `registry.py` |
| [step4a_refinement/](../step4a_refinement/) | The 3 refinement-ledger records | Path fixed in the sealed `corrections/refinement.py` |
| [step4a_corrections/](../step4a_corrections/) | The G-1, A0-L, G-2 and R-1 runs | Path fixed in the sealed `corrections/runs.py`; the runs' replay reads it |
| [G-1](../step4a_glass_g1_v1.json), [A0-L](../step4a_opaque_a0l_v1.json), [G-2](../step4a_glass_g2_v1.json), [R-1](../step4a_glass_r1_v1.json) registrations | The registered configurations | Sealed by path in registry records 13, 14 and 20 and ledger records 1–2 |
| Hypotheses, [iteration 1](../step4a_iteration1_hypotheses.json) and [iteration 2](../step4a_iteration2_hypotheses.json) | The written hypotheses | Sealed by path in registry records 6, 7, 17 and 20 |
| [glass_stage2_development.ipynb](../glass_stage2_development.ipynb) | The Stage 2 development notebook | Named by the sealed `corrections/stage2_dev.py` |
| Decision contract and amendments, [Step 4B](../step4b_model_evidence.md) | PR-wide contracts; the next step's evidence | Not Step 4A documents |

The figures and their scripts are in [`research_logs/figures/`](../../figures/) as `pr48_step4a_*`. Their caption files give the image path from the repository root. The data file of the R-1 frontier records the digest of the script that computed it; the script's labels and caption were reworded afterwards, and it still renders the same table from the same data.

Moving the paths in the second table belongs to PR 50 ([conditions](correction_cycle.md#12-module-naming-pr-50)).

## Verification

From `prototype/bank_pipeline`, in any clone: `python -m selective_cascade.registry --verify` and `python -m selective_cascade.corrections.refinement status`. The arrays that the records bind (`step4a_registry/arrays/`, `step4a_refinement/arrays/`) and the runs' `nodes/` stores are Git-ignored and stay on the research machine. `registry --verify --arrays` and `refinement verify` need them.
