# PR 49 — Planning record

The decisions, contracts and evidence behind the [PR 49 roadmap section](research_roadmap.md#pr-49--comparison-ready-notebooks-and-developer-configuration). The roadmap says what to do and what is done; this page says why, and how each item is accepted.

**Base.** Branch HEAD `44c8fb9b297194db5822e97203e0743e933f9238`, the PR 48 merge. Its tree equals `2ec821f`. Code paths without a link are relative to `prototype/bank_pipeline/`.

| To find | Read |
|---|---|
| What was decided, and what had to change | [1](#1-decisions), [2](#2-conflicts-with-the-repository) |
| What counts as reproduced | [3](#3-reproduction-gate), [4](#4-phase-1-reproduction) |
| How a developer configures and runs an experiment | [5](#5-configuration), [6](#6-execution-identities-and-counting), [7](#7-artifact-isolation), [8](#8-training-path-validation) |
| Notebooks, artifacts and platforms | [9](#9-notebooks), [10](#10-glass-stage-2-laboratory), [11](#11-reference-artifact-distribution), [13](#13-platforms) |
| Order, cost and traceability | [14](#14-dependencies-and-cost), [16](#16-requirement-traceability) |
| What is still open | [17](#17-known-limitations-and-open-decisions) |

## 1. Decisions

| # | Accepted decision | Where |
|---|---|---|
| D1 | New main notebooks live in `cascade_workbench/notebooks/`. The PR 39 cascade notebooks and the Training Research notebook stay byte-identical until PR 50. The new notebooks become the documented entry points when PR 49 closes | Commits 4–7 |
| D2 | The reproduction gate reuses each registered comparison contract instead of one tolerance | Step 2B |
| D3 | Phase 1 is reproduced from `3aeb36f571ea1380b6ccb61f37e22b88e0038edd`, verified by identity. The existing tag stays | Steps 2B, 7A |
| D4 | `conservative`, `balanced` and `aggressive` are zero-fit examples on PR 47's margin policy. `custom` reaches the training settings of every stage | Step 3A |
| D5 | Reference artifacts become downloadable after a distribution audit. Assets are prepared in Commit 7 and published only on explicit authorization | Step 7B |

The seven commits run in this order because each consumes the previous one: reference access, experiment engine, OPAQUE notebook as the cheaper pilot, GLASS notebook, search and consolidation, then the freeze.

## 2. Conflicts with the repository

Each row is a point where the plan and the code disagree, with the smallest correction.

| Finding | Correction |
|---|---|
| **The historical notebooks are part of sealed identities.** One changed line in either PR 39 cascade notebook fails `pr47_validation.history.restored()`, and replacing their cells breaks 35 more tests. `pr47_validation/notebooks.py` pins the Training Research notebook. New files in `shared/` or `tests/` also break an identity; a new top-level package does not (all tested) | All new work goes in `cascade_workbench/` (D1). PR 50 changes the notebooks and their bindings together |
| **The Phase 1 `preflight` reads the test split.** `phase1_reproduction` calls `stage4_regeneration.crossover.check`, which rebuilds the full split and recomputes results on test labels | Verify by identity only ([section 4](#4-phase-1-reproduction)) |
| **One tolerance would relax sealed contracts.** `selective_cascade/completion/replay.py` requires exact equality for `features`, `history`, `fallback` and `R.cut`, and PR 47's serial fixture is exact on every channel | Field-level contracts ([section 3](#3-reproduction-gate)) |
| **K counts candidates, not scoring runs.** The [decision-contract amendment](../research_logs/pr48/decision_contract_amendment_v1_1.json) defines it as the arm's candidates that reached outer scoring | A separate ledger records scoring events ([section 6](#6-execution-identities-and-counting)) |
| **An OPAQUE refit can also change its decision.** The XGBoost weighting rule (`feature_research/stage3_weighting.py`) breaks near-ties by measured fitting time. All 16 sealed locks chose `balanced`, but a refit under other load can differ | Report the lock under measured times and under the sealed times. `xgb_training_lock` already accepts `fit_times` |
| **GLASS Stage 4 settings are not an argument.** `corrected_stage4.step4a.fit_formula` reads the constant `stage4_nested.FORMULA` | Pass custom values to `Formula.fit` directly, and require the reference values to reproduce the sealed locks |
| **A `research_logs/pr49/` folder fails PR 48's completion check.** `selective_cascade/completion/comparison.py` takes any research-log folder numbered 49 or higher as a possible test-side comparison. With one present, the `comparison` command stops and 36 PR 48 tests fail or cannot start (tested) | This page lives in `documentation/`. PR 49 tracks its later records in `cascade_workbench/records/`. PR 50 replaces the folder-name rule before PR 51 needs its own folder |
| **New notebooks change a known test failure.** PR 48's regression tool recognises the manifest test's failure by its exact message. A listed notebook without an accepted execution changes that message, and the tool then reports an unknown failure. Registering the execution restores it (both simulated) | PR 49 states its own expected message until Step 7B registers the executions. PR 48's file stays unchanged. For the OPAQUE notebook it is, before Git tracks the file: one item, *manifest notebook … `opaque_cascade.ipynb` is not a tracked notebook*. After that: three notebooks without an accepted execution instead of none, this one and the two of PR 48. With the GLASS notebook it is the same message about `cascade_workbench/notebooks/glass_cascade.ipynb` before Git tracks it, and four notebooks after that. With the workshop of Step 5B it is that message twice, about `glass_cascade.ipynb` and `glass_stage2.ipynb`, and five notebooks after that. Any other message is a real failure |
| **Two notebooks are called `glass_cascade.ipynb`**, the historical one of PR 39 and the new one. The archive of the latest executions puts every notebook at its root by its file name, so `notebook_packaging` refuses to build it once both have an accepted execution (tested) | Nothing to do now: the new one has none. Step 7B decides, before it registers one: a folder or another name in the archive, or no historical copy in it |
| **The touched PR 44 files are sealed.** PR 47's Stage 3 calls five PR 44 modules (`stage3_r5`, `stage3_r6`, `stage3_weighting`, `stage3_optimization` and `stage3_simplification`). All of `feature_research/` is part of the PR 47 code identity, so a fix inside it breaks that identity | Fix a reproducible blocker at the workbench boundary with a focused check. Hand PR 50 whatever cannot be fixed there |
| **The developer page forbade moving Stage 2 thresholds**, while the roadmap asks for exactly that experiment | The rule still binds registered policies and presets. A `custom` experiment gets a new identity and development status |
| **The roadmap asks for voter contributions, and the models of OPAQUE have no terms of their own.** The accepted customer trace therefore states none | Step 4B uses XGBoost's own TreeSHAP values for the two boosted stages, and only there ([section 9](#9-notebooks)). The network and the router show inputs, scores, cuts and bands |
| **An evaluation keeps measures and no curves**, and `steps.py` belongs to the identity of every stored experiment | `curves.py` enters one more outer scoring through the same function of the history, for a finished evaluation of the present results. No identity changes, and K stays |
| **PR 47 keeps a rule as a set of conditions.** The order in which a set is read depends on the hash seed, so the sealed trace of a GLASS router lists them in another order from process to process | The conditions are sorted wherever a rule is shown, counted, digested or compared. The comparison of the outer traces sorts both sides first. Without that, two clean kernels gave another text (found with two hash seeds) |
| **The seal and the stored router count the solver differently.** A router that was not proved was fitted twice, so the seal has 28 phases for it. The stored router has the 14 phases of its first fit | Each is shown for what it is. The bound and the rows come from the stored router, and the numbers over all contexts from the seal |
| **The seal does not say whose gap it has.** It keeps one largest solver gap for each step, over the two phases of every search. The stored router has the gap of each phase | Where the router is open, both phases are shown with their own gaps. Where only the seal is at hand, its gap is shown and it is said that the phase is not on record |
| **The recovery rules of PR 47 were not all used.** Rule R1 was registered for the router of `outer_1`. The seal shows that it was not needed: the new fit repeated itself and has the ordinary status `valid_unproven_documented`. Rule R2 was used in one fold each of the cross-fits of `pair_1_2`, `pair_1_3` and `pair_1_4` | The notebook, the guide and the review of an experiment say what the seal and the registered supplement say |
| **The workbench cannot repeat those three cross-fits with the registered settings.** It is proved that no allowed inner Pass 1 exists there, and rule R2 is registered for named steps of PR 47's run | The engine keeps to the registered runners. A preview and a review say it before a code is given. A whole fold with a new search under the registered settings is possible for fold 0 alone, or with a fixed Stage 3 design, which is another experiment |
| **The search of PR 47 asks a rule with two conditions for less than one with three.** It asks neither for the fewest rows nor for the share, and in Pass 2 not for the largest share of the rows either. The gates ask for the share later, and nobody asks for the rest | A rule counts as allowed if nothing refuses a rule of its length: the search, the evaluator and the gates. Every table of refusals says which question was not asked at a length |
| **Settings of one pass reach the other.** The evaluator takes the smaller of the two supports for both passes, and the longest rule and the weight of the diversity are one setting. `stage2_dev.REQUIRES` of PR 48, written for its arbiter, does not say so | The workshop has a table of its own of what hangs on what. Two tests hold it against the router's code: each setting is changed once, and the three makers of the router say which settings they read |
| **The forests that order the bins were not kept.** Without them a search cannot be made again with its own order | The bins are tried in one fixed order. That can only change which of several equally ranked rules is cut. Every search that is repeated is compared with its record, and a rule of the router that is not among the candidates is named |
| **The rows of PR 48's arbiter lie outside the repository, under a name with a date** | They are looked for by the digest of their list of files, and then held against the tracked records row by row. Without them the workshop still runs, and says what is missing |
| **The repository has two digests for arrays that look the same.** PR 47's store of nodes, in which PR 48 kept its runs, hashes the type and the shape with a stroke between them. PR 47's Stage 4 and the fits of PR 48 hash them without one. The first Windows run of Step 5B compared the outer streams of R-1 with the wrong one, and the fixture had the same mistake | Each record is compared by the function that wrote it. The fold of each outer row follows from tracked counts, so a test decides on the genuine record which digest and which order it has |
| **The outer rows of PR 47 and PR 48 stand fold after fold, and not in the order of the population.** The manifest says so. Step 5B had put them into the other order, and the wrong digest had hidden it | The replay keeps the registered order, and holds the ids against PR 47's registration before it compares a stream |
| **A generation record of PR 48 names only the reasons for which a rule was refused.** So made-up rows and PR 48's rows gave tables with other columns | The columns follow from the code of each search. A reason that this code does not know is an error |
| **An experiment could fit all of Stage 2 or nothing.** The router that scores new rows took 39 minutes for `outer_0` in PR 47, and the cross-fit beside it 2 hours and 45 minutes | `stage="router"` limits a run to the one router. The code of the experiments (`steps.py`, `procedures.py`) is unchanged, so earlier results count as before |
| **PR 47 added up its forests in several threads.** The last digit of such a sum depends on the order. Two runs that have to agree in every bit cannot work that way | The notebook uses one job, as the gate does. Its values differ from the stored ones by rounding, within the registered tolerance |

## 3. Reproduction gate

The gate runs without a fit, separately for each arm and scope. The contract belongs to the comparison being repeated, so one field can be exact in one check and tolerance-based in another.

| Evidence | Requirement | Registered in |
|---|---|---|
| Stored artifacts, archives, receipts and research records | Equal digests | Stream seal, node receipts, record sidecars |
| Rows, order, eligibility, folds, partition, schema, parents | Equal | Stream seal, `corrected_cascade.graph` |
| Routes, predictions, calls, actions, text, integers | Equal | `completion.replay.compare` |
| Flags | Equal. Where `corrected_cascade.streams` exempts a score within 1e-9 of its cut, list the row | `streams` |
| `features…`, `history…`, `fallback…`, `R.cut` | Exactly equal floats; NaN only where the other is NaN | `replay.EXACT_FLOATS`, `step4b.check_stream` |
| Recomputed scores in `REQUEST_COLUMNS` and `DERIVED` | Within 1e-9 | `streams.TOLERANCE` |
| Other floats in the outer-fold replay, such as router votes and Stage 4 scores | Within 1e-9 | `replay._tolerance` |
| The same columns when Step 4B's own check repeats a batch | Equal | `step4b.check_stream` |
| The same rows scored in another batch | Within 1e-9. The exact fields above, EBM terms, RF votes, Stage 2 confidence, router rate and score, routes, calls and flags stay equal | `recovery4b.channels(batch=True)`, the contract of the accepted recovery. It is stricter than `step4b.check_stream(batch=True)` |
| GLASS traces | Equal, except additive error within 1e-9 and the order of conditions inside a rule | `verify4b.check_trace` |
| Aggregate operating points | Within 1e-12 | `completion.replay` |
| PR 47 serial fixture (160 rows) | Every channel equal, with OPAQUE forests set to one job in memory only | `recovery4b` |

**Results.**

- *Exact:* every field is equal and every recomputed digest matches.
- *Tolerance-qualified:* every contract holds, but at least one eligible score differs. The report names the fields, rows and largest difference.
- *Failed:* any contract is broken. A difference in an exact field fails however small it is.

PR 48's replay on the research machine suggests what to expect. All 50 sealed scoring requests replayed with a difference of 0. The stored OPAQUE Step 4B columns differed by up to 3.3e-16 in every fold, so OPAQUE should pass as tolerance-qualified there.

**Always reported, never a gate:** recomputed digest equality, and retraining agreement by stage.

**Staleness.** A result is bound to the items below and becomes stale when any changes. It also never transfers to another machine.

| Bound item | Example of a change |
|---|---|
| Gate contract version, arm and scope | A field moves to another contract |
| Artifact, record and manifest digests | A file is replaced or edited |
| Population, partition and row digests | Another raw file |
| Code on the scoring path | The engine, a PR 47 package or the replay code |
| Environment | Python, a recorded package, the operating system, thread caps or hash seed |

Documentation, figures, new experiments and the passage of time do not make it stale. Each load rehashes its artifact, so a file altered after a pass is still refused.

**Consequences.** With a failed, stale or missing gate, sessions open for inspection and labelled diagnostics. Accepted experimental evidence, comparisons with the reference and comparison-ready status are refused. An experiment keeps the gate state it ran under; a later pass does not upgrade it.

## 4. Phase 1 reproduction

**The existing evidence is sufficient, so no re-execution is needed.** Run `c6_20261116_194111` executed both notebooks completely, and all five of its records passed. At `3aeb36f`, the production code identity (437 files) and the analysis code identity equal the ones in all five records.

| Recorded evidence | Result |
|---|---|
| Class of reproduction | Deterministic; largest difference 0.0 |
| Decisions, abstentions, routes and thresholds | Identical |
| Notebook executions | GLASS 25 code cells in 3.5 h; OPAQUE 40 code cells in 1.4 h |
| Test suites | 3,390 fast, 110 real-data and 11 slow tests, 0 failures |

- **Discrepancy.** Tag `phase1-baseline-2026-11-17` points at `a9aa0b5`. PR 40 had changed `mlp/estimator.py` and six tests by then, so the tag's code is not the code that ran. The records name Git head `830a244` because the reproduction tooling was not yet committed. `3aeb36f` is the commit that holds the tree they identify.
- **Remaining check, minutes on Windows (Steps 2B and 7A).** In a separate worktree at `3aeb36f`, compare the two code identities, the record sidecars, and the digests of the pinned artifacts and executed notebook copies. Deserialize nothing and read no label.
- **Test access.** The historical evidence covers the exposed test split. Reading its records and digests opens nothing new. `preflight`, `execute` or `compare` would evaluate that split again. PR 49 does not run them, and doing so later needs separate, explicit authorization (about 5 hours plus the suites).

## 5. Configuration

### Two dimensions

1. **Decision policy.** Acts on existing scores with no estimator fit. It covers native full coverage, a cell of the registered margin grid, or a new margin target locked on fitting-side scores.
2. **Architecture and training.** Changes a stage and refits everything that depends on it.

| Class | Behaviour |
|---|---|
| Editable, zero-fit | Applies to existing scores after a fitting-side lock |
| Editable, fit-requiring | Shows the refit plan and recorded cost, then needs confirmation |
| Frozen | Visible, not changeable |
| Unsupported | Refused with the reason: no code reads it, or it is hard-coded in sealed code |

Before execution the engine shows the effective settings, which of them differ from the default, their source, what is reused and refitted, and the expected fits and time.

### Supported settings by stage

This is the starting inventory. A setting stays editable only if a test shows that it reaches its estimator ([section 8](#8-training-path-validation)). The complete inventory, with the class, range and reader of every setting, is the [configuration reference](developer_configuration.md#glass-settings). It is written from the schema and replaces this table where they differ.

| Stage | GLASS, fit-requiring | OPAQUE, fit-requiring | Frozen or unsupported |
|---|---|---|---|
| 1 | LR `C`, `l1_ratio`; cut objective and grid; calibration | MLP layers, width, activation, `alpha`, learning rate, batch size, positive ratio, epochs, patience; cut and calibration | As-of feature contract, fold plan, seeds, isolated early stopping |
| 2 | Active `GlassRouterConfig` gates, rule counts, novelty, complexity and diversity; ranker forest; union NPV, leakage, precision and support floors | Forest trees, depth, leaf size, `max_features`, minority weight; the same union floors | Router bins and honest remainder are frozen. `mode`, `max_jaccard_overlap` and `max_high_overlap_rules` are read by no code. Beam width 100, the 300 s solver limit and the predicates are hard-coded |
| 3 | EBM learning rate, bins, interaction bins, rounds; interaction options; calibration and cut | XGBoost learning rate, depth, trees, child weight, column and row sampling, L2; weighting; calibration and cut | The 13 features and the three-fold out-of-fold plan |
| 4 | Formula `target_recall` and `alpha` | Meta-XGBoost proposals and class-cut options | Training streams and inner folds |

Population, outer partition, cold-start eligibility, feature timing and fitting-side selection are frozen everywhere.

### Profiles

The [developer configuration page](developer_configuration.md#pr-49-configuration-layer) defines the six profiles. `reference` is read from the PR 47 registration and never copied. The three presets are zero-fit development examples:

| Preset | Requested share of issued positives × issued negatives to keep |
|---|---|
| `conservative` | 0.60 × 0.60 |
| `balanced` | 0.80 × 0.80 |
| `aggressive` | 0.90 × 0.90 |

- These are retention targets, not probability thresholds. Each fold's cut is locked on fitting rows, so the share kept on outer rows can differ.
- PR 47 Step 5B already locked all three in every fold of both arms and scored them, with the rest of the 100-cell grid. Their outer results are exposed.
- The names claim nothing about quality. Equal values are convenient examples, not a fair comparison, because the arms order their errors differently. Equal opportunity to perform is more important than identical configuration.
- PR 45's "Balanced, 2%" is a different policy. Output gives the full definition beside either name.

### Policy and population

| Policy | 32,033 common development rows | New raw rows |
|---|---|---|
| Native full coverage | Yes, outer-fold models | Yes, `glass.joblib` and `opaque.joblib` |
| Selective references `F.grid.margin@0.60x0.70` (GLASS) and `@0.80x0.70` (OPAQUE); the presets; any other grid cell | Yes, fold locks | Refused: no full-population lock exists |
| Preserved PR 48 designs | Yes, replay under their own fold locks | Refused: no design qualified for full training |
| `custom` after a refit | Yes, on the contexts it fitted | Refused in PR 49 |

The refusal explains the reason and names the native policy as the available one. The engine never averages fold cuts.

## 6. Execution identities and counting

| Identity | Covers | Leaves out |
|---|---|---|
| Configuration | Arm, architecture and every effective setting after inheritance | Profile name, notes |
| Execution specification | Configuration, kind of experiment, registered and effective Stage 2 contract, mode, contexts, population, partition, required parents, code, environment, seeds | Notebook or terminal, output location, time |
| Attempt | One start of a specification, with a unique ID, machine, front end, times and end state | — |
| Artifact | The content digest of one output | Its path |
| Parent and resume | The artifacts an attempt read, and the attempt it continues | — |

Two profiles with the same effective settings share one configuration identity. The same request from a notebook and from the terminal gives the same specification and two attempts. `research_records.new_run_id` has one-second resolution, so attempts add a random part and create their folder exclusively.

Built in Step 3B: `steps.Blueprint` makes the specification and the contract of every step, and `history.py` keeps attempts and counts. Four rules were settled there:

- **A result is found by its contract, never by its name.** The contract also names the results it was made from. An accepted parent is known by the receipt PR 47 sealed, a parent of an experiment by its contract, and a stored result is used only if it was made from the very receipts that are used now.
- **An execution is a chain of attempts.** The first attempt starts it. An attempt that goes on belongs to the same one, and `fresh` starts another. The history enters a scoring once for each execution, before a label is read, so an interrupted evaluation is counted and its continuation is not counted again.
- **A confirmation belongs to a specification, its fits and the finished results they read.** After an interruption it covers the steps that never finished, and each fit only once. What they read has to be what was reviewed, or what runs under the same code have made.
- **The state of the gate is taken when the worker starts**, and stays with the results of that attempt.

| Count | Rule |
|---|---|
| Distinct configurations | Distinct configuration identities per arm |
| Repeated attempts | Attempts after the first with the same specification that resume nothing |
| Failed and interrupted attempts | Kept and listed. An attempt without an end record is interrupted |
| Resumed executions | A resume chain is one execution. Fits are charged to the attempt that ran them, and verified results are reused at no charge |
| Outer-scoring events | One entry each time outer labels are used to evaluate a configuration, with its folds and policy. Displaying a sealed result adds none |
| K | Distinct candidates of an arm that reached outer scoring, including failed, infeasible and unresolved ones. In PR 49 a candidate is one configuration identity; comparator locks are not candidates |
| Fits | Every fit that was finished, by model, also those of steps that failed or were interrupted. The second group is shown apart |

- A second scoring of the same configuration adds an event and leaves K unchanged. A resumed evaluation adds neither.
- Curves of an experiment are such a second use of the outer labels: one event for each evaluation they belong to, with its folds and its policy. An event says that labels were about to be read, and not that anything came of it. So one of an evaluation that broke off stays counted and allows no curve. Only the finished evaluation of the present results does, for the rows that it has scored.
- A configuration enters K when its outer labels are about to be read. One whose policy finds no cut in some folds is scored in the others and enters K. One without a cut in any fold has nothing to score and is refused first. The accepted reference is not scored again. Its refit is a configuration like any other once `evaluate` scores it.
- The counts are derived from the history and the attempts together. If one of them is missing or altered, the count is refused instead of shown too low.
- A changed Stage 2 floor gives a configuration a development contract, which alone accepts or refuses its router fits. The record of an experiment keeps the identity and the requirements of both contracts, and reports whether each router fit met the registered requirements, beside the experimental ones. The registered contract and its historical acceptance stay as they are.
- PR 48's recorded count is closed at three candidates per arm. PR 49 reports its own development count beside it, together with inherited exposure such as the Step 5B grid. It never merges the two.
- The ledger is append-only. No command resets it. Each event is a new file that carries the digest of the one before, so a missing or altered entry is noticed.
- Each folder of experiments counts for itself. Experiments on synthetic rows are marked as such and never share a folder with others.

## 7. Artifact isolation

Experiments write to a configured root outside the repository. Protected locations are the whole repository, every configured sealed store, the backups and the accepted executed notebooks, wherever they are. A PR 49 acceptance record enters `cascade_workbench/records/` only through a deliberate commit, never from an experiment. That folder gets its own `.gitattributes`, so its records stay byte-exact on Windows.

| Case | Required behaviour | Reuse |
|---|---|---|
| Absolute, relative and `..` paths | Resolve fully, then compare by path component. A string prefix is not enough | `closeout.backup._resolved`, `_inside` |
| Symbolic links and Windows junctions at any level | Follow to the real location and refuse a protected one | `_real`, `_is_link` |
| Hard links to a sealed file | Never open an existing file for writing, so an alias cannot be written through | `_identity`, `independent` |
| Existing destination | Refuse; there is no overwrite option | `write_new`, `_publish` |
| Interrupted or partial write | Write under an attempt-owned temporary name, publish, then write the receipt last. An output without a receipt is never read | `_temporary`, `NodeStore` |
| Concurrent attempts | Separate exclusive folders, and one lock per shared ledger | `corrections.runs.session` |
| Sealed stores outside the repository | Registered as protected when a session opens, and read-only | `Stores` |

Acceptance (Step 3B) needs a test for every row, plus digests of the sealed files a test could reach, taken before and after. Junction tests must run on Windows; elsewhere they are reported as skipped. The PR 48 modules that hold these functions are imported, not edited.

Built in `history.py`, with a test for every row in `tests/test_history.py`. A place that nobody configured is recognised by what it holds: node receipts, a checkout of the project, or the manifest or checksum list of a package together with files that it names. A file that only has such a name protects nothing, because many projects have a `MANIFEST.json`. A PR 48 backup states its folder as the destination in its manifest, so that folder is protected as a whole whatever else lies in it.

**Links on Windows.** Any account can create a junction, so the junction tests run on the research machine, and pass there. Creating a symbolic link needs a privilege, or Developer Mode, which an administrator switches on once under *Settings, System, For developers*. Without it the symbolic-link tests cannot run on Windows and are reported as not run. On the research machine these are nine tests. They run on Linux, where every account may create one. The code has one path for both kinds: it asks the operating system for the real location and compares that. The environment itself never needs a privilege.

## 8. Training-path validation

A successful replay says nothing about whether configurable training works, so training has its own checks.

| Check | Accepted when | Step |
|---|---|---|
| Reference replay, both arms | The gate passes | 2B |
| End-to-end training on bounded fixtures, both arms | Raw rows go through cross-fitting, Stage 3 locks, Stage 4 locks and outer scoring. Extends `tests/support/graph_world.py` and the Step 4A fixture | 3B |
| Real solver | One small rule selection runs CBC, because the GLASS fixture scripts its rule search | 3B |
| Corrected cross-fitting and parents | Changing the labels of excluded blocks changes no fitted value | 3B |
| Settings reach their estimator | For every editable setting, a changed value shows in what was fitted, locked or decided, and changes the identity. Reference values reproduce the sealed settings | 3B |
| Invalidation | The refit set equals the table below, by fit count | 3B |
| Stale results | After a change, each dependent stage refuses its old parent and names what to rerun | 3B |
| Real OPAQUE context | `outer_0` refitted (about 0.5 h); agreement reported by stage | 3B |
| Real GLASS router | `outer_0` router refitted (about 40 min); rules, solver status and gap reported | 5B |

**Accepted.** Every row of Step 3B was met on the research machine on 28 December 2026 (run `step3b_correction_20261228_142414`, [record](../cascade_workbench/records/step3b_acceptance.json)).

| What | Result |
|---|---|
| Both arms from raw synthetic rows | Each repeats PR 47's own run exactly. GLASS does so with its scripted rule search, and other tests run the real solver |
| Settings | All 118 editable settings reach what they should |
| OPAQUE `outer_0` from the real raw rows | 111 MLP fits, 222 forests and 25 XGBoost fits in 30 minutes. All 30 inputs and all 39 compared fields equal the sealed ones, in 8 steps. The sealed Stage 4 gives all 6,406 rows the same score and call. No outer label was read |
| Gate and accepted files | Both gate results stand, and all 1,868 files are unchanged |
| Not run there | The nine symbolic-link tests ([section 7](#7-artifact-isolation)) |

The refit is a labelled diagnostic of one context. It does not decide the gate, and it says nothing about GLASS, a whole cascade or another machine.

| Change | Refitted | Reused |
|---|---|---|
| Decision policy | Nothing | Everything |
| Stage 4 | Stage 4 | Stages 1–3 and their streams |
| Stage 3 | Stage 3 lock and producer, Stage 4 | Stages 1 and 2 |
| Stage 2 | Router and its cross-fit, Stage 3, Stage 4 | Stage 1 |
| Stage 1 | Stage 1, Stage 3, Stage 4 | Router: it does not read Stage 1 |

Stage 3 follows every upstream change because its lock reads Stage 1's out-of-fold flags and Stage 2's cross-fitted abstentions.

Step 4A fits its classifier, chooses the class cut of OPAQUE and fits a reliability estimate in one go. In an experiment these are three steps: `stage4.fold0`, `class_cut.fold0` and `reliability.fold0`. So another class cut or policy finds a Stage 4 of your own again, as it finds the accepted one, and never fits a stage. Only a policy that orders calls by reliability needs a fit: the estimate for calls that PR 47 never made.

**Stage 4 inputs.** For outer fold *k*, Stage 4 trains on each other block *j*, scored by the pair context that excluded both *j* and *k*. It then scores block *k* from `outer_k`. Stage 3's internal out-of-fold scores are never Stage 4 inputs, and the 917 cold-start rows are excluded.

| Refitted contexts | Supports | Does not support |
|---|---|---|
| One `outer_k` | Stage 1–3 diagnostics on block *k* | Any system-level result. Passing changed scores to the sealed Stage 4 is a labelled diagnostic |
| `outer_k` and its four pairs | A system-level development result for fold *k* | A pooled result |
| All 15 development contexts | A pooled development result | Generalization or deployment claims |

PR 49 validates the path with the bounded fixtures and the two real refits. It does not retrain all 15 contexts.

**Where each check is.** All of it is below `cascade_workbench/tests/`.

| Check | Test |
|---|---|
| End to end, both arms, and against PR 47's own code | `test_training.py`: PR 47's `run_graph`, Step 4A and Step 5B make a small sealed run (`sealed.py`), and the workbench repeats it bit by bit from raw rows |
| Real solver | `test_training.py`: CBC against a search over every allowed set of rules, and a GLASS fold with the genuine search |
| Corrected cross-fitting | `test_training.py`: labels turned round in excluded blocks, in the outer block, and in a fitted one |
| Settings reach their estimator | `test_parameters.py`: one changed run for each setting, with the same run without the change beside it. The difference is read from what was fitted, locked, refused or decided |
| Invalidation and stale results | `test_training.py`: every row of the table and the fixed choices, by the fits that were made |
| Results on the accepted run | `test_sealed_results.py`: scores, final actions and cuts without a fit, and sealed stages to look at. Needs the store |
| Real OPAQUE context | `experiment run opaque --context outer_0 --again everything`, then `experiment agreement` |

A trained model is compared bit by bit, because PR 47's procedures are seeded and run on one thread. Two of them read a clock: the Stage 3 weighting rule, where it prefers the faster of two equally good options, and CBC, which stops after 300 seconds. The agreement report keeps both apart from the fits, and says what the rule would choose with PR 47's own fitting times.

## 9. Notebooks

**Structure.** Both notebooks use twelve sections: identity and status, architecture, configuration, population and features, Stages 1 to 4 (one section each), decisions, one customer, experiment, and cost and limits. Each stage has its own cells, a short explanation, a summary and optional detail. The shared engine holds the logic; the cells keep the steps visible.

**Stage by stage.** `replay.Replay` calls the functions that PR 47's `infer` itself calls, one stage in one cell, from the raw rows on. The features are built once and handed on, where `infer` builds them for every stage. `Replay.verify` runs `infer` as well and requires the same bits. Each step is compared with the stored values under the gate's contract before anything reads it, and a value that breaks it stops the notebook. The router gives both passes and the route in one call, because Pass 2 scores only what Pass 1 leaves.

**Two rules for two questions.** Whether a run repeats the accepted cascade is decided by the registered tolerances. Whether two clean kernels agree has no tolerance.

**A step that fails has no result.** As soon as a step runs again, its earlier result no longer counts. If it fails, it and everything made from it are refused, and independent steps stay. After opening the models anew, a step stays valid only if the receipts and cuts of the models that it uses, the rows and the stored values are the same.

**Completeness.** The inventory beside each notebook (`opaque_cascade.outputs.json`, `glass_cascade.outputs.json`) lists every output with its tables, columns and arrays, and for every cell the figures and texts that it shows, in their order. An output that is not listed is refused. One that is missing, or a figure that is missing, too many or in another place, fails the run before the comparison. So nothing passes because both runs left it out.

**Deterministic equality.** Two clean-kernel executions must agree exactly on:

- predictions, scores, routes, flags and actions;
- metrics and every table value;
- the data behind each figure, compared as data and not as pixels.

Timestamps, attempt IDs, durations, host paths and memory readings go to a separate metadata block, which is the only thing excluded. The list is closed. Rounding, reordering or masking a scientific value to make two runs agree is not allowed. The displayed text of every cell is compared as well. Where it shows such an element, a word stands in the place of that element alone, and the rest of the cell, table or sentence has to be the same. An explanation that names an attempt counts as text: only the ID in it is left out.

**Contributions of OPAQUE.** The values are XGBoost's `pred_contribs` for the stored Stage 3 and Stage 4 models. They have to add up to the raw margin, and its logistic function has to give the score. The gap may be up to trees × 2⁻²⁴ × the sum of the absolute parts. That is an acceptance criterion: its form follows the growth of rounding in 32-bit sums, and its size rests on trials with made-up rows, where the largest gap was 19% of it. It is no proven bound of the error. The gap that was found is reported beside it. On the accepted models it was at most 3.2% of the criterion in Stage 3 and 18.9% in Stage 4, for 400 rows of every fold. No comparison with the accepted cascade uses it, and two clean runs have to agree on contributions exactly. For Stage 4 the parts are also added up by the stage an input comes from. The four router inputs are one route in four forms, so only their sum is read as the router's part. None of it is a cause, an independent value or a reason to remove a stage.

**Terms of GLASS.** Stages 1, 3 and 4 are sums, so what an input adds is a number of the model, and no method of attribution is used. The terms of the regression and the EBM come from PR 48's registered functions (`selective_cascade.model_evidence.contributions`), and those of the formula from the sealed formula. PR 48's limit of 1e-9 has this scope: the terms with the intercept against the model's own sum, in log-odds, and what is rebuilt from that sum, the probability of Stage 1 and the raw score of Stage 3, against the score of the stage. A call has to be the same unless its score lies within 1e-9 of the cut. The calibrated probability of the EBM is reported and decides nothing, because its map has steps. The margin of the formula is held to the same limit, and its call has none: positive only above 0. `Replay.verify` rebuilds the terms of Stages 1 and 3 for every row through `request_trace`, under the obligation that the gate has registered for it.

**Rules and their solver.** Three groups of rows are kept apart: the fitting rows of Pass 1, those of Pass 2, which were left by a Pass 1 of another inner fold, and the outer rows. What the rules reached on the first two comes from the evidence that PR 47 stored with the router, and the counts are made again from the stored bins and have to agree. Leakage and recall are shares of all fitting subscribers, as PR 37 registered them. Which rows Pass 2 was chosen on is decided by one function from the records of the fit, for every exhibit. Contradicting records are refused, and missing ones are reported as missing. Wherever a router is shown, its solver is too, for each of its two objectives by itself: proved, or stopped with the gap that CBC recorded, or without a recorded gap. For the first objective, most rows, the bound and the open share stand beside it. The open share is (bound − rows) / bound, the measure of PR 47's rule R1, and it says nothing about the second objective, the best among equal sets. The seal has one largest gap for both. For the five routers of the accepted run it is between 0.25 and 0.91, and none of them is proved optimal.

**Privacy.** Executed copies, all outputs, the comparison and every error message stay on the machine that made them, outside the repository. What may leave it is chosen by name: digests, counts, outcomes of comparisons, and the tables and pictures of sums that the inventory marks. After a failure these are the cell, the step, the fold, the kind of error, registered field names, and how many values differ by which order of magnitude. No kind of error is trusted to have a harmless message.

**Accepted run of the OPAQUE notebook** (`step4b_20261229_141314`, Windows, [record](../cascade_workbench/records/step4b_acceptance.json)).

| Question | Result |
|---|---|
| Do the single stages repeat PR 47? | 22 of 22 registered comparisons hold. Features, routes, calls, actions, and the scores of Stages 3 and 4 have the same bits. The probability of Stage 1, also as an input of Stage 4, and the two forest scores differ in their last digits, by at most 3.3 × 10⁻¹⁶ |
| Are the single stages PR 47's own path? | The same bits as `infer` and `trace` in one call, in all five folds |
| Do two clean kernels agree? | 68 outputs with 4,007,974 values, 21 figures and the text of 78 cells. None differs. One kernel had the settings of a worker, the other free threads and another hash seed |
| Was anything fitted or scored? | No fit, no attempt, no outer scoring, K stays 0 |
| Do calls and counts fit PR 47's own record? | 5,502 positive and 26,531 negative calls. Under the kept policy 4,399 positive, 19,098 negative and 8,536 withheld, with the coverage, precision, recall and NPV that Step 5B recorded |
| What does a failure say outside? | Cell, kind of error, stage, fold and field. Eight kinds of errors named a made-up customer, and no entry of the package did (`step4b_20261229_151240`) |

**Accepted run of the GLASS notebook** (`step5a_20261230_123811`, Windows, [record](../cascade_workbench/records/step5a_acceptance.json)).

| Question | Answer |
|---|---|
| Do the single stages repeat PR 47? | 27 of 27 registered comparisons hold. The largest difference is 1.8 × 10⁻¹⁵. The terms of Stages 1 and 3 add up to the scores without any difference |
| Do two clean kernels agree? | 79 outputs with 4,783,158 values, 29 figures and the text of 89 cells. None differs |
| Is the solver reported as it ended? | 62 of 70 phases of the five routers are proved, and none of the five routers in both phases of all its searches. The largest gap of each equals the sealed one |
| What about OPAQUE on the changed code? | The same 68 digests as in Step 4B, with 4,007,974 values |
| Was anything fitted or scored? | No fit, no attempt, no outer scoring, K stays 0 |
| What does a failure say outside? | Nine kinds of errors named a made-up customer, and no entry of the package did (`step5a_20261230_142953`) |

**Inherited defect.** `research_logs/pr48/glass_stage2_development.ipynb`, cell `g2dev-18`, calls `dict(fold=k, **d)` twice. Each generation record already holds `fold`, so both calls raise a `TypeError`. The error was reproduced from the tracked G-2 and R-1 locks, and all 20 records (10 each) agree with their enclosing fold. The integration (`stage2/archive.py`) reads both, and stops with both folds in its message where they differ. Tests cover all 20 tracked records, a contradictory one, and missing and malformed entries. The notebook and the sealed helpers are unchanged.

## 10. GLASS Stage 2 laboratory

`cascade_workbench/stage2/` and [`glass_stage2.ipynb`](../cascade_workbench/notebooks/glass_stage2.ipynb), accepted on Windows in Step 5B ([acceptance record](../cascade_workbench/records/step5b_acceptance.json)). [How it is built](../cascade_workbench/README.md#the-workshop-of-the-glass-router).

- **Two populations.** The main cascade's router sees the whole fitting pool. R-1 sees only what an EBM filter leaves unresolved, and its frontier does not transfer. Every output names its system, baseline, fold and rows, and a comparison across them is refused.
- **Rows of Pass 2.** The sealed routers hold them as a mask. It is checked as Step 5A does, and then made again: the features of the inner folds from the raw rows, the stored inner rules, and what these leave. No fit is needed for it. If the evidence were missing, one fit of the router of that context would make it again.
- **PR 48's rows.** The replay of R-1 needs PR 48's zero-fit extraction, which lies in the evidence folder outside Git. It is found by its digest and only read.
- **What runs without a fit.** The candidates of both passes, by PR 37's generator. Every set of up to three of them, counted in full. R-1's rows, rules, routes, measures, lock, candidates and outer decisions, each against its record.
- **What needs a confirmation.** PR 47's solver, one search at a time and at most 10 minutes for each. The analysis of both passes, which makes 40 to 75 lists of candidates. A fit, which is an experiment.
- **Solver.** All 32 sealed GLASS router nodes contain time-limited phases (248 of 2,682 unproven), so a refit may select other rules. The report of a refit counts what differs and applies no tolerance, because none is registered.

**Does a more careful Pass 1 help Pass 2?** Three answers are there without a new search. They follow from the accepted run by arithmetic:

- The final Pass 1 takes 2,121 to 5,252 rows in the five folds, and at least 95 of 100 have to be non-subscribers. So it loses at most 106 to 262 of about 2,960 subscribers, 3.6% to 8.9%. No inner Pass 1 loses more than 9.0%. All 30 searches are proved in both phases, and the limit does not touch the candidates. So under a limit of 10% or 12.5% no allowed set is better than the recorded one, and the workbench uses it again. That is no promise about a new fit: nobody has counted whether other sets are as good, an inner one of those could take other rows of the fold that it had not seen, and the search of Pass 2 ended by the clock in every fold. In `outer_1` the same fit once more gave other rules for Pass 2.
- A limit of 7.5% can matter in fold 0 alone. One of 5% can matter in every fold, in fold 1 only for the inner Pass 1. A larger share of non-subscribers can matter everywhere. The fitting counts below measure the effect of each change separately.
- PR 48 answered it for its own rows with the solver. With no Pass 1 at all, the best Pass 2 found 3 to 6 subscribers more, in the three folds where both answers are proved. That is about other rows and does not transfer.

**Windows evidence, 1 January 2027.** Two clean executions of each notebook agreed exactly on the scientific outputs. The workshop reused the completed kernels after the validator authenticated the extraction remark and its contents. Both cascade notebooks also matched the Step 5A outputs. Runtime and paths are separate.

| Notebook | Cells | Figures | Values compared | Differences |
|---|---:|---:|---:|---:|
| GLASS | 89 | 29 | 4,783,158 | 0 |
| OPAQUE | 78 | 21 | 4,007,974 | 0 |
| Stage 2 workshop | 52 | 13 | 63,877 | 0 |

The workshop matched 192 of 192 R-1 comparisons with one fold’s searches. The full command matched 232 of 232 across all five folds, with zero fits and zero solver starts. All 25 recorded rules were regenerated. The enumeration up to three rules recovered six of ten recorded sets. It does not reproduce every choice of a time-limited solver.

**Main GLASS, fitting rows only.** The separate interaction run changed one control at a time. It counted 15 settings including reference rows and the diagnostic without Pass 1, across five overlapping fitting pools. It used recorded solutions where justified and otherwise counted sets of up to three rules. All 30 applicable proved searches matched. No fit or solver ran. These are mean counts per fold, with changes relative to the reference. Precision is the mean observed share among rows taken by Pass 2.

| Single change | Net subscribers found by Pass 2 | Range by fold | Precision | Rows uncertain |
|---|---:|---:|---:|---:|
| Reference (15% leakage cap, 95% NPV floor, 30% precision floor) | 0 | 0 to 0 | 30.3% | 34.3% |
| Pass 1 leakage cap 7.5% | +0.8 | 0 to +4 | 30.4% | 34.2% |
| Pass 1 leakage cap 5% | +26.6 | −5 to +75 | 30.2% | 34.5% |
| Pass 2 precision floor 27.5% | +52.8 | +13 to +103 | 28.3% | 30.4% |
| Pass 2 precision floor 25% | +115.0 | +13 to +217 | 26.1% | 28.2% |
| Without Pass 1 | −27.4 | −68 to +16 | 30.1% | 39.7% |

At 5%, the Pass 2 pool gained 1,917 rows including 97 subscribers and lost 18.4 rows including 2.6 subscribers on average. Pass 2 took 33.2 of the newly available subscribers. Changes among retained rows brought the net gain to 26.6. The five net changes were +54, +2, −5, +75 and +7. Tightening Pass 1 can help, but the effect varied by fold.

The 95.5% NPV floor left fold 1 without a router in this enumeration. At 95.7% this happened in folds 1–4. These five missing results are undefined. A larger set might work. The diagnostic without Pass 1 separately counts the full pool. The [record](../cascade_workbench/records/step5b_acceptance.json) lists every setting in fold order. These observations establish neither a joint optimum nor a gain in final decisions. Keep the reference unchanged. PR 53 can test the trade-off under a registered selection procedure.

**Separate diagnostic refit.** For `outer_0`, the stored refit matched all seven ordered rule sets, their solver states and gaps, all 25,627 fitting routes and the 20,946 rows used to choose Pass 2. Both fits stopped four of 28 phases at the time limit. Native calls and margins agreed on all 6,406 outer rows without reading outer labels. The original comparison collapsed lowercase routes into `uncertain`. Discard that outer table. The closeout compares the models again, checks sealed routes against the stored stream and records the corrected cross-tabulation separately. This single refit does not establish repeatability across folds.

## 11. Reference artifact distribution

**Goal.** A developer with a fresh clone runs the corrected reference without training. Each set adds to the ones above it.

| Purpose | Minimum files | Recorded size |
|---|---|---|
| Native full-coverage inference | The two frozen bundles, and the replay fixture to verify them | Not recorded. Their Stage 1–3 parts are 3.9 MiB (GLASS) and 8.7 MiB (OPAQUE) as separate files |
| Development-fold replay | Outer-context Stage 1–3 models; `step3b_streams.npz`; Step 4A models and outer arrays; Step 4B outer arrays | Models 16.9 and 40.2 MiB; streams 19.4 MiB; the rest not recorded |
| Selective development policies | Step 5B arrays; the locks are already in Git | Not recorded |
| Diagnostics and traces | Nothing further | — |
| Fit-free experimentation | Step 4A inner arrays; the main-cascade extraction (Commit 5); PR 48's R-1 extraction | Not recorded |

The known parts come to about 90 MiB. Pair-context models are not needed: Stage 4 refits read the stream archive. The full PR 47 node store (378 MB) and the 585 MB PR 47–48 backup are not packaged.

**Audit before publication (Step 7B).**

| Question | Known now | Still to do |
|---|---|---|
| Sizes and dependencies | Table above | Measure on Windows; confirm that each set runs alone |
| Redistribution | The [UCI page](https://archive.ics.uci.edu/dataset/222/bank) lists the dataset under CC BY 4.0 (checked 2026-12-26). The raw CSV is already tracked here | Add attribution to the assets. The repository has no licence file, so the owner must choose terms for the code and models |
| Retained training rows | Yes. Each Stage 1–3 serving object stores its context's history: row ID, contact day, three economic indicators, weekday, month and the subscription label (`shared/features/asof.py`) | Disclose it. Confirm that no held-out row ID appears in any asset |
| Customer information | The dataset has no names or account numbers, and the retained rows come from the public file | Check the row-level archives' columns |
| Private paths | Tracked records contain a Windows user path | Scan the binary files as well |
| Serialization | Loading a joblib file can run code | Verify each digest against a manifest tracked in Git before loading; refuse unknown files |
| Versions and provenance | Recorded: Python 3.14.3, numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, interpret 0.7.8 | Ship the constraints file, parents and source commit with the assets |

**Fresh-clone acceptance.** Work in a new clone with no access to the research stores. Install the recorded versions, take the assets from a local folder, and verify them. Then pass the gate for both arms, score new rows with both bundles and run both notebooks with zero fits. Nothing is published for this test.

## 12. Search and scientific safeguards

- **Before the first fit:** a search declares its space, budget, selection metric and stopping rule. Failures stay in the record.
- **Selection:** configuration selection uses fitting-side inner out-of-fold evidence only.
- **Separation:** outer evaluation occurs separately, after the configuration is locked. Search code cannot read outer labels, and outer results must never feed back into configuration selection.
- **Promotion:** no profile may be promoted automatically, or without separate prospective registration and applicable validation.
- **Exposure:** every report states that PRs 47 and 48 already used the 32,033 outer rows.
- **Fairness:** each architecture gets its own space and an equal declared opportunity. Node-hours are reported beside configuration counts, because PR 47 spent 61.3 on GLASS and 6.9 on OPAQUE. An unmatched search is one-sided sensitivity.
- **Ownership:** PR 49 demonstrates the tool on fixtures and one zero-fit policy grid. PR 53 owns substantive Stage 2 studies, PR 51 the registered comparisons, and Phase 3 the economic evaluation. PR 48's qualification stays closed.

## 13. Platforms

| Evidence | Windows | Linux x86-64 | macOS |
|---|---|---|---|
| Identity and fit-free checks | Authentic, recorded | Authentic. CRLF checkouts are a simulation | None |
| PR 44 tests | Authentic, recorded | Authentic with fits blocked: 57 pass, 26 need a fit and were not assessed | None |
| Replay, notebooks, artifact loading | Authentic, recorded: PR 47, PR 48, and the OPAQUE notebook in two clean kernels (Step 4B) | Needs the artifacts. Both notebooks agreed with themselves on made-up rows | Needs the artifacts |
| GLASS fits | Authentic, recorded | Other solver binary; parity not expected | Static: PuLP 3.3.2 bundles CBC for Intel only |
| Experiments (Step 3B) | Authentic, recorded: synthetic rows for both arms, one real OPAQUE context | Authentic on synthetic rows. OPAQUE models differ from Windows | None |

- **Environment.** A fresh `requirements.txt` install gave newer numpy, pandas, scikit-learn and xgboost than the records used, so Step 2B publishes constraints.
- **Undeclared packages.** `nbclient`, `nbformat` and `threadpoolctl` are used but missing from `requirements.txt`. PR 50 declares them. Until then the constraints file lists them.
- **XGBoost across platforms.** With the same seed its Windows and Linux builds draw other rows and features for their trees, so Stages 3 and 4 of OPAQUE differ. The same synthetic rows show it on both systems. That sampling is the reason was found with the Windows build under Wine, a simulation: without sampling both builds gave the same model. The exact refit of Step 3B is a Windows result.
- **PR 44 on POSIX** (static investigation). A timed-out worker in `router_r4.py` or `router_outer.py` is stopped without its solver child process. Both files are sealed and PR 49 does not run them, so PR 50 owns the fix.
- **Fresh-clone prerequisites still open:** the artifacts, the recorded versions and a working CBC binary for GLASS fits.

## 14. Dependencies and cost

Recorded Windows node times, Stages 1–3 only.

| Refit | GLASS | OPAQUE |
|---|---:|---:|
| One outer context (`outer_0`) | 3.6 h | 0.5 h |
| System-level result for one fold (5 contexts) | 18–20 h | about 2.1 h |
| Stage 1 change, 15 contexts | 2.9 h | 3.0 h |
| Stage 2 change, 15 contexts | 54.7 h | 3.6 h |
| Stage 3 change, 15 contexts | 65 min | 22 min |
| Decision policy | No fit | No fit |

| Commit | Depends on | Required Windows run |
|---|---|---|
| 2 | 1 | Gate for both arms (the 50 scoring requests took 9 minutes of node time); Phase 1 identity check |
| 3 | 2 | Fixture training; isolation cases, including junctions; XGBoost-only change; OPAQUE `outer_0` refit |
| 4 | 3 | OPAQUE notebook in two clean kernels |
| 5 | 3, 4 | GLASS notebook twice, and OPAQUE twice again on the changed shared code; Stage 2 extraction and R-1 replay; one GLASS router refit |
| 6 | 4, 5 | One zero-fit policy grid; the research edition twice |
| 7 | 6 | Full regression; artifact audit; fresh-clone acceptance |

One run of the OPAQUE notebook on the accepted results took 289 and 281 seconds and at most 1.0 GB of memory, and one of the GLASS notebook 295 and 297 seconds and at most 0.9 GB.

## 15. Evidence for Commit 1

Commit 1 changed three documentation files. The checks ran on Linux with Python 3.13, before and after the change, without a fit or a stored model. The code identities, reconciliation and commands were also checked on a simulated CRLF checkout.

| Check | Before | After |
|---|---|---|
| PR 39 code identity, 595 files | `2c433b65…` | Same digest |
| PR 47 code identity | `4f301e9b…` | Same digest |
| PR 47 reconciliation: restored history, Step 3B code, Step 4A code, Training Research pins | 4 of 4 pass | 4 of 4 pass |
| PR 47 and PR 48 fit-free commands | 6 of 6 pass | 6 of 6 pass |
| PR 48 completion and comparison records | 90 pass | 90 pass |
| First 532 PR 48 package tests with fits blocked (closeout, completion, some corrections) | 498 pass, 34 fail | Same outcome test by test |
| SHA-256 sidecars of tracked records | 536 match | 536 match |
| Tests that read a historical notebook | 123 pass | 123 pass |
| Documentation, notebook-manifest and registry tests | 374 pass, 1 known failure | 374 pass, 1 known failure |

The same 34 tests fail on the unmodified branch; 33 of them stop at the fit guard. The other PR 48 package tests were not run here.

Windows confirmation was part of the application instructions of that commit.

## 16. Requirement traceability

The 25 items of the earlier PR 49 section, in its order, then the deferred items and the requirements added at adoption.

*State* follows Step 5B. *Done* rests on the acceptance records of Steps [2B](../cascade_workbench/records/step2b_acceptance.json), [3B](../cascade_workbench/records/step3b_acceptance.json), [4A](../cascade_workbench/records/step4a_acceptance.json), [4B](../cascade_workbench/records/step4b_acceptance.json) [5A](../cascade_workbench/records/step5a_acceptance.json) and [5B](../cascade_workbench/records/step5b_acceptance.json), and for Step 2A on the run that the roadmap names. A cell with two halves names what is still missing.

| # | Requirement | Step | State |
|---|---|---|---|
| 1 | Concise stage summaries | 4B, 5A | Done |
| 2 | Shared plotting and diagnostics | 4A | Done |
| 3 | Architecture diagrams, contributions, performance | 4A, 4B, 5A | Done |
| 4 | Routing shown separately from the final action | 4B, 5A | Done |
| 5 | Coverage, calibration and stage diagnostics | 4B, 5A | Done |
| 6 | Labelled controls with their dispositions | 2A | Done |
| 7 | Consolidated Training Research; tables for PR 51 | 6B | Open |
| 8 | Phase 1 reproduction | 2B, 7A | Identity verified. Step 7A repeats it |
| 9 | Artifact manifests and loaders | 2A | Done |
| 10 | Clean-kernel executions and verified reproduction | 4B, 5A, 5B, 7A | Done for all three notebooks. Step 7A repeats them |
| 11 | Three- and four-stage configuration, traces, preset status | 3A | Done |
| 12 | Freeze and tag | 7B | Open |
| 13 | Corrected execution for both arms | 4B, 5A | Done |
| 14 | Stage 2 development notebook integrated | 5B | Done |
| 15 | Direct parameters and rejection reporting | 3A, 5B | Done |
| 16, 23 | Isolated experimental artifacts | 3B | Done |
| 17 | Reproduction gate | 2B | Done |
| 18 | Historical path kept and labelled | 2A, 7B | Kept and labelled. Step 7B reconciles the entry points |
| 19 | Qualifying PR 48 architectures | 7B, closed as an empty set | Open until then |
| 20 | One configuration layer for notebook and terminal | 3A, 3B | Done |
| 21 | Six named profiles | 3A | Done |
| 22 | Experiment tracking | 3B | Done |
| 24 | Bounded searches, with selection on fitting-side inner out-of-fold evidence only | 6A | Open |
| 25 | Safeguards against overfitting and multiplicity: no outer feedback, matched effort, no promotion without registration | 3B, 6A | Counting and isolation done, search open |
| Deferred | Cross-platform compatibility | 2B, 6C | Paths and line endings of the new code checked, evaluation open |
| Deferred | Lightweight GLASS utility | Optional. Step 3B covers running and history | Not planned here |
| Added | `g2dev-18` correction | 5B | Done on tracked records with matching and contradictory fold tests |
| Added | Training-path validation | 3B, 5B | Done on fixtures for both cascades and on one real OPAQUE context and one real GLASS router |
| Added | Separate identities and counts | 3B | Done |
| Added | Isolation through aliases, interruptions and concurrency | 3B | Done |
| Added | Deterministic equality | 4B, 5A, 5B, 7A | Done for all three notebooks. Final repetition in Step 7A |
| Added | Solver status wherever a router is shown, and PR 47's recovery explained before a code is given | 5A | Done |
| Added | Whether a more careful Pass 1 helps Pass 2, answered without a search for settings | 5B | Done on fitting rows. See [section 10](#10-glass-stage-2-laboratory) |
| Added | Artifact audit and fresh-clone acceptance | 7B | Open |
| Added | New notebooks as the primary entry points | 7B | Open |

## 17. Known limitations and open decisions

**Limitations**

- Bitwise retraining is not promised. One OPAQUE context was repeated exactly on the research machine ([section 8](#8-training-path-validation)). GLASS depends on time-limited solves, OPAQUE's weighting rule can depend on fitting time, and XGBoost depends on the platform ([section 13](#13-platforms)).
- Everything PR 49 produces is development evidence on rows already used by earlier PRs.
- No selective policy covers new customers.
- Sealed contracts bind code, environment and solver, so a sealed node can be read but not matched as a cache entry under today's code. The reuse overlay handles this without relaxing the seal.
- Two sets of cascade notebooks exist until PR 50.

**Decisions for the owner, none blocking the start of Commit 5**

| Decision | Needed by |
|---|---|
| Explicit authorization of the one real refit of a GLASS router context | End of Step 5B |
| Licence terms for the code and the fitted models | Step 7B |
| Whether to publish the prepared assets, and where | After Step 7B |
| Whether a macOS machine is available. Without one, macOS stays unvalidated | Step 6C |
