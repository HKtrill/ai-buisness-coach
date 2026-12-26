# PR 48 Step 4A — Artifact preservation audit (plan and static findings)

**Role.** Planning evidence. It lists what Phase 3 will need, where each item lives, what binds it, and what no store holds. It was compiled from code, `.gitignore` rules and tracked records at `bd11513`. The local stores live on the Windows research machine, so their presence is checked by the read-only audit script `pr48_preservation_audit.py` (external; zero fits; hashes only), not by this document. Its first run, the reconciliation of what it reported, and the clean revision 2 run are in [§6](#6-findings-of-the-first-run) and [§7](#7-revision-2-run-clean). Paths are relative to `prototype/bank_pipeline`. [Back to the PR 48 log](../README.md#commit-4-step-4a--planning-investigation)

## 1. Why preservation matters now

Phase 3 will set economic thresholds, fit calibration maps, re-analyse by period and study router configurations. Each needs row-level scores on fitting rows and on outer rows, not just the tracked summaries. Most of that evidence is Git-ignored and exists only in the local stores, bound to tracked records by SHA-256. A lost archive cannot be rebuilt without refitting, and a refit is a new result, not a recovery.

## 2. What Phase 3 needs and where it lives

| Phase 3 use | Information | Local artifact (Git-ignored) | Bound by (tracked) |
|---|---|---|---|
| Full-coverage and economic re-thresholding; calibration diagnostics | Row-level outer scores of every PR 47 system (cascades, Stage 1 and Stage 3 raw and calibrated scores, fusions, historical controls), labels, folds | `pr47/c5_20261214_164848/step5b_arrays.npz` | `step5b_evaluation.json` (233 arrays) |
| | Standalone original and engineered scores and actions (8 cells × 5 folds) | `pr47/c5_20261214_130252/step5a_*.npz` | `step5a_f{k}_{cell}.json` and `_lock.json` |
| Fitting-locked thresholds and calibration maps without refits | Honest fitting-side Stage 1–3 streams, routes, flags and blocks; context OOF streams | `pr47/c3_20261211_013655/step3b_streams.npz` | `step3b_streams.json` (1,038 arrays) |
| | Stage 4 fitting-side (inner) scores and decisions: R, lineage, fusion | `pr47/c4_20261213_152316/step4a_inner.npz` | `step4a_locks.json` (110 arrays) |
| | Stage 4 outer scores (B, C, F, R) | `step4a_outer.npz`; `pr47/c4_20261213_173854` outer archive | `step4a_scores.json` (62); `step4b_outer.json` (430) |
| | Standalone inner OOF scores, isotonic maps and cuts | Step 5A lock archives | `step5a_*_lock.json` (3 arrays each) |
| | GLASS-A0 fitting-side issue path | `pr48/c2_20261220_005121/nodes/fit_f{k}/outputs/streams.npz` (`path`, `rows`) | `node_fit_f{k}.json` |
| | OPAQUE-A0 fitting-side p1, p2, path, remainder; OPAQUE-B0 inner-OOF heads | `pr48/c3_20261220_132028/nodes/*/outputs/streams.npz` | `node_a0_fit_f{k}.json`, `node_b0_fit_f{k}.json` |
| Abstention economics; reason codes | Outer actions, issue path, reason, Pass 1 and Pass 2 hits, router and predicate bits | A0 and OPAQUE outer node streams | `node_outer.json`, `node_a0_outer.json`, `node_b0_outer.json` |
| Comparator definitions | Sealed comparator curves (per fold, whole ties) | `pr48/c2_20261220_004101/nodes/comparator_curves/outputs/` | `node_comparator_curves.json` |
| Model replay and new-row scoring | Fitted estimators: PR 47 Step 4A models, Step 4B frozen artifacts (38 files), A0 serving copies, OPAQUE heads and forests, PR 45–46 models | `step4a_models.joblib`; Step 4B artifacts; `serving.joblib`; `negative.joblib`, `positive.joblib`; `models/` | Step 4A/4B records, node receipts, PR 45–46 records |
| Temporal re-analysis | Row ids in source order, `contact_day`, the CSV | Stream seal; `data/raw/bank-additional-full.csv` | `step3b_streams.json`; CSV SHA-256 `233e260d…30df` |
| Configuration studies | Profiles, contracts, amendment, registrations, locks | Tracked | — |
| Exposed test split (closed) | PR 39 and PR 43 holdout caches | `pr43` archives | 18 file bindings, 95 arrays |

**What the tracked records bind** (counted from the records at `bd11513`; [§6](#6-findings-of-the-first-run) gives what the first run found present and intact):

| PR | Tracked JSON records | File bindings | Archive arrays (declarations) |
|---|---:|---:|---:|
| 43 | 21 | 18 | 95 (4) |
| 44 | 164 | 1 | 0 |
| 45 | 31 | 26 | 1,456 (8) |
| 46 | 43 | 35 | 1,902 (9; 2 cross-run, 445 arrays) |
| 47 | 153 | 148 | 2,432 (96; 3 in nested `step4b_local` / `step4br_local` folders, 536 arrays) |
| 48 | 33 | 63 | 0 (node outputs are whole-file bindings) |

PR 47's own node stores and node receipts are local too (`pr47/.gitignore`: `*/nodes/`, `*/node_*.json`); the tracked plan and session records bind them.

## 3. Gaps no store holds

Hashing cannot find these, because nothing was ever written.

| Gap | Where it shows | Consequence | Remedy |
|---|---|---|---|
| GLASS-A0 candidate pools before the quality gates, and the gate that rejected each candidate | Step 2B: "only the surviving count" is recorded | Phase 3 cannot tell which gate blocked Pass 2 or re-select from the same pool | G-1 records per-gate counts; record each candidate's predicates and rejection reason with them (reporting only, no selection change) |
| GLASS-A0 per-row rule membership on fitting rows | Fit nodes store `path` and `rows` only | Fitting-side rule hits must be recomputed | Zero-fit recomputation from `serving.joblib` and the stream seal, while both are intact |
| Calibrated probabilities for the corrected cascades | PR 47: GLASS ranks by formula margin, OPAQUE by class-balanced Meta score | Economic thresholds need a calibration map | Fit later on preserved fitting-side scores; no Phase 2 refit |
| Full package environment | Records list 12 packages and Python 3.14.3 | Exact replay may depend on unlisted packages | Save `pip freeze` once, outside the repository, with the evidence |
| Contact period per row | The CSV has month and weekday only; periods come from source order | Temporal analysis depends on that mapping | Keep the CSV hash, row ids and PR 42 period mapping together |

## 4. Audit procedure

1. Run the revised audit (1.1.0) from `prototype\bank_pipeline` with `--out <evidence>\pr48_preservation_audit_r2.json`, a new name, so the first run's output stays as recorded. It reads tracked records, hashes the local files they bind, and checks archive arrays by name and digest (three digest conventions) in the file each declaration names. It writes one JSON outside the repository.
2. For every missing or mismatched item, read the binding record first: failed or superseded attempts can be deliberately absent. Record each with a disposition (lost, superseded, never kept).
3. Keep a hashed manifest of the PR 47 and PR 48 stores and a second copy. Your existing backup (1,860 files verified) covers the stores as they stood before Commit 4; extend it after each Commit 4–6 run.

## 5. Preservation as a Phase 2 exit requirement (proposed)

**Since registered** in contract 1.1.0, as `preservation` and `phase2_exit`. The list below is the proposal as written.

PR 48 is not complete until:
* the audit reports every PR 47 and PR 48 binding present and intact, or each exception has a recorded disposition;
* the CSV hash matches (raw, or LF-normalised on a CRLF checkout);
* G-1 and A0-L runs record per-gate (and, for GLASS, per-candidate) rejection evidence;
* a manifest and second copy of every store exist, including runs made in Commits 4–6.

Preservation is uncapped: every executed policy and comparator is kept, whatever its disposition. The cap applies only to Phase 3 designation.

## 6. Findings of the first run

**Run.** `pr48_preservation_audit.py` 1.0.0 (SHA-256 `2c93a8f5…992d`) on Windows at `bd11513`; output `pr48_preservation_audit.json` (SHA-256 `b8af5c31…652c`, equal to the digest the run printed); stderr empty. Each finding below was re-derived from the returned JSON and the tracked records.

| PR | File bindings present and intact | Archive arrays authenticated by the run | Reported missing | Reconciliation |
|---|---:|---:|---:|---|
| 43 | 18 / 18 | 95 / 95 | 0 | — |
| 44 | 1 / 1 | — | 0 | — |
| 45 | 26 / 26 | 1,456 / 1,456 | 0 | — |
| 46 | 35 / 35 | 1,457 / 1,902 | 445 | Cross-run references, authenticated through their PR 45 sources |
| 47 | 148 / 148 | 1,896 / 2,432 | 536 | Nested archives, authenticated by whole-file digest |
| 48 | 63 / 63 | — | 0 | — |

* **No mismatch anywhere.** 291 of 291 file bindings matched, no array digest differed and no record was unreadable. All 1,038 Step 3B stream arrays (`step3b_streams.npz`) authenticated.
* **The CSV is intact; the checkout has CRLF line endings.** The raw Windows digest was `74adfc57…b4d8`. The tracked file has LF endings and digest `233e260d…30df`; converting it to CRLF gives exactly `74adfc57…b4d8`. The repository has no `.gitattributes` rule for the CSV, so Git's line-ending conversion explains the difference.
* **PR 46 (445 arrays): cross-run references, not losses.** `input_boundary.json` declares `bound.landscape` (257 arrays) and `bound.seal` (188 arrays, 21 under aliased names) by reference to PR 45 records `c4_20261202_130211/operating_landscape` and `c3_20261202_013515/predictive_seal`. Each reference's content digest equals its source record's, every per-array digest equals the source record's digest for the named source array, and the run authenticated both source archives in full (311 / 311 and 647 / 647). The first audit looked for the arrays under their PR 46 names in PR 46's folder, so it could not find them.
* **PR 47 (536 arrays): nested archives, not losses.** `step4b_locks.json` (22 arrays, `inner.npz`), `step4b_outer.json` (430, `outer.npz`) and `step4br_replay.json` (84, `fixture.npz`) bind files in the `step4b_local` and `step4br_local` subfolders. The run matched all three whole-file digests there, together with `glass.joblib` and `opaque.joblib`. The first audit searched only the run folder and node outputs for array names.
* **Conclusion.** Every bound PR 43–48 artifact the first run could locate is intact, and every reported absence is an audit-script limitation. The revised audit verifies the 981 reconciled arrays directly.

**Revised audit (1.1.0; SHA-256 `e9f2ca3b…1be3`).**
* Reports the raw and the LF-normalised CSV digest, and accepts the LF-normalised digest, saying so.
* Resolves a cross-run declaration through its source record: the source's content digest must equal the declared one, the source must declare each source array with the same digest, and the array is verified under its source name in the source run's archive.
* Locates each archive by the file its declaration names (otherwise `<record stem>.npz`) anywhere inside its run folder, nested folders included, skipping the store's `tmp_` and `partial_` scratch folders. It verifies a declared whole-file digest and checks each archive's arrays in that file only.
* Keeps strict verification: an item is `ok` only when its digest equals the bound digest.
* Tested here on synthetic records (cross-run with an alias and with a wrong content digest, a nested archive with a whole-file digest, a stem-named archive with one altered array, and a CRLF copy of the CSV) and on a clean clone at `bd11513`: the same 291 bindings and 5,885 arrays, both cross-run references resolving with 21 aliases.

## 7. Revision 2 run: clean

**Run.** `pr48_preservation_audit.py` 1.1.0 on Windows at `bd11513`; output `pr48_preservation_audit_r2.json` (SHA-256 `8b0a776a…ab94`, equal to the digest the run printed), written beside the first run's output, which is kept; stderr empty; `git status` identical before and after (the documentation revision 2 state only). Re-derived here from the returned JSON.

| PR | Records | File bindings | Archive declarations (cross-run) | Archive arrays |
|---|---:|---:|---:|---:|
| 43 | 21 | 18 / 18 | 4 | 95 / 95 |
| 44 | 164 | 1 / 1 | 0 | — |
| 45 | 31 | 26 / 26 | 8 | 1,456 / 1,456 |
| 46 | 43 | 35 / 35 | 9 (2) | 1,902 / 1,902 |
| 47 | 153 | 148 / 148 | 96 | 2,432 / 2,432 |
| 48 | 33 | 63 / 63 | 0 | — |
| **Total** | **445** | **291 / 291** | **117 (2)** | **5,885 / 5,885** |

* **No mismatch, nothing missing, no unreadable record**; `clean` is true.
* **CSV.** `ok (LF-normalised; this checkout has CRLF line endings)`: raw `74adfc57…b4d8` (41,189 CRLF line endings: the header and 41,188 rows), LF-normalised `233e260d…30df`, the expected digest.
* **The 981 reconciled arrays, now verified directly.** PR 46 `bound.landscape` (257) and `bound.seal` (188, 21 aliases) resolved through `pr45/c4_20261202_130211/operating_landscape` and `pr45/c3_20261202_013515/predictive_seal` to `operating_landscape.npz` and `nested_predictions.npz`. PR 47 `step4b_locks` (22), `step4b_outer` (430) and `step4br_replay` (84) verified in `step4b_local/inner.npz`, `step4b_local/outer.npz` and `step4br_local/fixture.npz`, each with its whole-file digest.
* **Digest conventions.** 1,038 arrays (the Step 3B streams) matched the `dtype|shape` convention and 4,847 the convention without a separator.
* **Status.** Every artifact that tracked PR 43–48 records bind is present and intact on the Windows machine. The Phase 2 exit item for preservation (§5) is met as of `bd11513`. It must be re-checked after each Commit 4–6 run, with the manifest and second copy extended as §4 requires.

## 8. Revision 3: re-check after Runs A and B and G-2 (Step 4A)

**Why a revision.** Runs A and B wrote the Step 4A registry and the G-1 and A0-L correction runs before Commit 4 is committed, so revision 2 could not see them:

* it reads only `git ls-files`;
* it never walked into an `arrays` key, so the registry's nested `arrays: {file, sha256, arrays}` declarations were invisible.

**What revision 3 adds** (`pr48_preservation_audit_r3.py`, an external tool; read-only; zero fits):

* **Untracked records.** It also reads the untracked, non-ignored JSON records under `research_logs/pr48`: the registry records, the correction runs' plans, locks, outer nodes, evaluations, node receipts, reservations and publications. It verifies every local file and archive array they bind, including both correction runs' node stores and the registry's sealed arrays.
* **Nested declarations.** It walks into an `arrays` key that is not itself an archive declaration.
* **External evidence.** A binding to a `.json` file that exists nowhere in the repository is looked up in the `--evidence` folders and reported with its location. These are the diagnostic outputs the amendment binds as external evidence. No other binding can ever be satisfied from an evidence folder.

**Check on the scratch reconstruction.** Coverage of PR 43–47 is identical to revision 2: the same records, bindings, archive declarations and arrays. PR 48 grows from 33 to 75 records and from 0 to 165 verified registry arrays (8 records).

**The run.** The Step 4A G-2 script runs it on the accepted machine after G-2's run, writing `pr48_preservation_audit_r3.json` into that run's evidence. That satisfies `preservation.audit.rule` ("re-run after each Commit 4–6 run") for Runs A and B and for G-2. Any exception it reports is recorded rather than treated as a stop, as the rule requires.

* **G-2's records.** Its registry records (17–21) and its run under `step4a_corrections/iteration2/` are untracked JSON records under `research_logs/pr48`, so revision 3 reads them like Run B's, with no change to the tool.
* **After R-1** (the R-1 script's audit stage, evidence `step4a_final/run_20261223_194359`): clean. PR 48 has 107 records (73 untracked), 131 file bindings and 186 archive arrays, all present and intact. PR 43–47 are unchanged and intact. The refinement ledger and R-1's run records are untracked JSON records under `research_logs/pr48`, read with no change to the tool. That satisfies `preservation.audit.rule` for R-1, the last Step 4A run.
* **G-2's diagnostics.** The zero-fit extraction (per-fold arbiter frames, populations, admissible rules and G-1's gate arrays) is written to the run's evidence folder with its own SHA256SUMS, outside the repository. It binds nothing, so the audit does not read it.

## 9. Step 4B: the PR 47 node store and the known gaps

**The gap.** PR 47's node receipts are Git-ignored (§2), and no revision of the audit reads ignored files. So it reaches only the producer files that a tracked record names. There are 48, all from the `outer_k` and `full` contexts, through PR 47 Step 4B's plan. The ten `pair_i_j` contexts scored every fitting row. Their models, pools, blocks and design locks had not been authenticated since the stream seal was written.

**The check.** `python -m selective_cascade.model_evidence store` follows the seal itself:

* the accepted stream seal binds the receipt of each node by content digest;
* each receipt binds its output files by SHA-256.

It covers all 242 nodes, including the 17 in the `recovery/` store, and writes a manifest of the verified files. The counts are in the [verification record](../step4b_verification.md#pr-47-node-store).

**The audit** was run again after the Step 4B run, unchanged (revision 3), as `preservation.audit.rule` asks.

**The known gaps of §3.** Their current state is in [Step 4B, §6](../step4b_model_evidence.md#6-gaps-and-limitations). In short, GLASS-A0's rejected candidates can be rebuilt with zero fits, the package list is saved with the run's evidence, and calibrated probabilities for the corrected cascades still need a fit in Phase 3.

**Second copy.** §4 and §5 ask for a second copy of every PR 47 and PR 48 store. No script in Step 4B makes or checks it; Commit 5 adds one (§10). The manifest above and the audit's output list the files and digests to compare it with.

## 10. Commit 5: the second copy

`python -m selective_cascade.closeout backup --dest DIR [--search DIR ...]` makes the copy. `backup-plan` with the same arguments first reports the size and the free space, and writes nothing.

* **Copied:** the files under `research_logs/pr47` and `research_logs/pr48` that Git ignores. Tracked records are on GitHub and are not duplicated. Session locks and Python caches are left out.
* **Not copied again:** a run folder that an earlier backup already holds in full, byte for byte. The backup made before Commit 4 (§4) is reused where `--search` finds it.
* **Never counted as a copy:** the original itself, whether it is reached by its own path or through a symbolic link, a junction or a hard link. A search folder inside the repository is refused, and so is a destination that leads back to the originals.
* **Checked:** each copy is read back and compared with its original by SHA-256. The originals are only read, and their sizes and times are compared before and after. A destination file that differs from its original stops the run.
* **Never written to:** a name that already exists. Each copy starts as a new file under a random name and takes its own name only when that name is free. An earlier manifest is kept beside the new one, and a manifest or checksum list from another program is refused.
* **Manifest:** `MANIFEST.json` in the destination lists every file with its size, digest and the place of its copy, earlier backups included. `backup-check` tells later whether the backup still stands. It hashes a copy again only when that copy's size or time changed.
* **Limits.** It covers PR 47 and PR 48, as `preservation.manifest` asks. The PR 43–46 archives and the `models/` folders, which the audit also checks, are not copied. A destination on the same drive does not protect against losing the drive.

**The audit in Commit 5.** The tool is unchanged (revision 3, version 1.2.0, SHA-256 `fdef88d22c192bf1c52dad97d8eb135b0f83313718b9920c887602f78e3ff63e`). It exits 0 whenever it completes, clean or not, and never overwrites an output. `python -m selective_cascade.closeout audit-check` therefore accepts a run only when its output is complete, comes from that tool, commit and repository, is the file the run printed, and covers every current record. Exceptions are reported and recorded, as `preservation.audit.rule` asks; they do not fail the run.

## 11. Commit 6: the last check

* **Backup.** The same command runs again on the same destination. Verified copies are kept, files that appeared since are added, and the Commit 5 manifest stays beside the new one. The exit matrix then compares the two manifests: every original of Commit 5 must still be listed with the same size and digest.
* **Audit.** The tool of §10 runs twice: before the exit matrix, which binds that result, and once more after it, so the last record is audited too. The Commit 5 audit was clean, so any exception now is a new loss: the exit matrix records it and stays open.
* **Bindings.** The Commit 6 records hold digests of records, not of new arrays. The number of audited files and arrays therefore stays as it was.
* **Not in Git and not in the evidence archive:** the traces of the fitting-side replay. They can be computed again from the stores.
