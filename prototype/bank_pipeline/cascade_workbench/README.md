# Cascade Workbench

The layer PR 49 builds on. It lists every system PR 49 compares or explains, opens the ones that may be opened after authenticating them, decides whether the corrected references can be reproduced on this machine, and lets a developer configure them and run experiments.

**Start with the [developer guide](../documentation/developer_guide.md).** The [configuration reference](../documentation/developer_configuration.md) lists every setting. This page describes the parts below that. The [roadmap](../documentation/research_roadmap.md) says what follows; the [specification](../documentation/pr49_planning.md) says why.

| File | What it does |
|---|---|
| `manifest.py`, `records/comparison_manifest.json` | One entry per system: identity, provenance, role, score meaning, policy, population, status and what it may be used for |
| `reference.py` | `load`, `verify` and `Stores`: authenticated access |
| `gate.py`, `reproduce.py`, `contracts.py` | The [reproduction gate](#the-reproduction-gate): its result, what is recomputed, and how equal each field must be |
| `environment.py`, `records/reference_*` | The recorded [environment](#the-environment), this one, and the worker process |
| `phase1.py` | The [identity check](#phase-1-identity) of the accepted Phase 1 reproduction |
| `configuration.py` | `WorkbenchConfig`: the [configurations](#configurations), their profiles, changes, identity and files |
| `schema.py` | Every setting: its class, range, reader and the place its reference value is read from |
| `planning.py` | What a configuration would reuse and refit, on PR 47's graph |
| `procedures.py` | What a configuration hands to the sealed procedures |
| `inspection.py`, `views.py`, `tables.py` | How configurations and the documentation tables are shown |
| `experiments.py` | `Experiments`: review, confirm, run, resume and look at [experiments](#experiments), and the process that runs them |
| `steps.py` | The steps of an experiment, what each one depends on, and the worker that computes them with the sealed procedures |
| `history.py` | The folder of the experiments: what may be written where, attempts, receipts, history and counts |
| `results.py`, `agreement.py` | What came out, what it is worth, and how close a refit came to the accepted models |
| `presentation/` | [Diagrams, figures and tables](#presentation) of configurations, stages, results and single customers |
| `notebooks/` | The [notebooks](#the-notebook-and-its-stages), without outputs, and beside each the inventory of what it has to give |
| `replay.py`, `replay_steps.py`, `replay_checks.py` | `Replay`: the stages of OPAQUE one after another on stored models, what each of them computes, and how it is compared |
| `attribution.py` | What each input adds to the raw margin of a boosted-tree model, checked for every row |
| `outputs.py`, `kernels.py` | The outputs and pages of a notebook against its inventory, two clean runs of it, and their exact comparison |
| `failures.py` | What a failure may say outside this computer: names from closed lists, counts and sizes, and never a message |
| `curves.py` | The counted way to ranking and calibration curves of an experiment, once its evaluation has finished |
| `local/` | Gate results of this machine. Ignored by Git |
| `__main__.py` | The commands below |
| `tests/` | [Tests](#tests) on the sealed records, on synthetic stores and with small models on synthetic rows |

Everything runs from `prototype/bank_pipeline`.

```text
python -m cascade_workbench list                       every system and what it offers
python -m cascade_workbench show corrected_opaque      one entry
python -m cascade_workbench manifest                   check the published manifest against the sealed records
python -m cascade_workbench verify                     hash every file
python -m cascade_workbench verify --load --out FILE   also open every offered reference, and keep the result
python -m cascade_workbench gate run                   reproduce both corrected references, with zero fits
python -m cascade_workbench gate status                what the gate says now, and what it permits
python -m cascade_workbench environment                this environment against the recorded one
python -m cascade_workbench phase1                     identity of the accepted Phase 1 reproduction
python -m cascade_workbench config --help              describe, change, check, compare, preview and export configurations
python -m cascade_workbench experiment --help          review, confirm, run, compare and list experiments
python -m cascade_workbench.kernels --help             run a notebook twice in clean kernels, and compare every value
```

Exit codes: 0 everything holds, 1 a check failed, a request was refused or a gate result is stale, 2 nothing failed but something is missing.

```python
from cascade_workbench import reference
ref = reference.load("corrected_opaque", "development", fold=0)
ref.value["bundle"], ref.value["X"], ref.value["sealed"], ref.value["stored"]
ref.provenance, ref.restrictions
```

## What can be loaded

| Scope | Meaning | Offered by |
|---|---|---|
| `inference` | The frozen full-population cascade, for genuinely new raw rows. Native full coverage only | `corrected_glass`, `corrected_opaque` |
| `fixture` | The 160 training rows PR 47 scored with that cascade, and every output it recorded. For reproduction; it evaluates nothing | `corrected_glass`, `corrected_opaque` |
| `development` | One outer fold of the 32,033 common training rows, with that fold's own models, locks and stored values | the corrected cascades, both kept selective references, the seven executed PR 48 policies and both standalone comparators |
| `stage4` | The fourth stage alone. The caller aligns the upstream outputs | the PR 45 baselines, the normalized formula and both PR 46 references |

A development fold and the full-population cascade hold different models. Replaying a fold is not scoring a new customer.

`load` returns a `Reference`: `id`, `scope`, `fold`, `value`, `provenance` (the digest of every file hashed for this call, the records behind them, the population identity and the manifest digest), `restrictions` and the manifest `entry`.

| Request | `ref.value` |
|---|---|
| corrected, `inference` | An object with `schema`, `infer(X)`, which runs PR 47's `corrected_stage4.inference.infer` on the authenticated bundle, and `bundle`, an independent copy of it |
| corrected, `fixture` | `X`, `stored` |
| corrected, `development` | `bundle` and `X` for the fold, `refused` row ids, `sealed` Stage 1 to 3 scores, and every `stored` Step 4B channel |
| selective reference | `rows`, the two `cuts`, and the `native` calls and `margin` they apply to |
| PR 48 policy | `lock`, its `status`, and the stored `outer` actions and traces (`None` for G-2, which was never scored) |
| standalone comparator | `lock`, `scores` |
| `stage4` | PR 45: the frozen artifact. PR 46: `policy` and `model` (`None` for GLASS) |

A reference belongs to its caller. Its models and arrays are read for that call, and its entry, provenance, locks and cuts are copies. Editing one, for example to build an experimental configuration, changes no trusted record, no other reference and no later load. An edited reference is no longer evidence: load it again.

**Listed, but never opened:**

- **PR 39 cascades, with the pinned PR 38 routers.** Historical. Their files also hold held-out labels, predictions or metrics, so they are verified by their bytes only. The PR 46 GLASS model file is the same case: its frozen policy loads, and the EBM stays closed.
- **`linear_arbiter`.** Its fits were never stored. Only its records exist.
- **`historical_crossover`.** One of its four cells was never fitted: the searched Meta-XGBoost on the historical GLASS stages. PR 51 has to register and fit it.

**Always refused:**

- any request to score, evaluate or return held-out rows. The registered PR 51 status is shown in the message and gives no access;
- a selective policy for new rows. Its cuts were locked per outer fold, and no full-population lock exists. Fold cuts are never averaged;
- a development request without one fold from 0 to 4.

## How a load is authenticated

1. **Expected identity.** The sealed records are read and authenticated again, and the manifest is derived from them. Constants in sealed code pin the registrations, the registrations pin the run records, and the run records name every artifact and node receipt.
2. **Permission**, from the derived manifest entry. No artifact is touched before this.
3. **Bytes.** Every file the request needs is hashed as it is now, and its node receipt is checked, before anything is deserialized.
4. **The existing reader** of PR 45, 46, 47 or 48 opens the file with its own checks.
5. **What only the opened object shows:** parents, schema and column order, fitting references, cuts, population, rows and their order.

The published manifest, a local receipt and a sidecar are each checked and never trusted. Changing an artifact together with its receipt, or with the manifest as well, still fails at step 1 or 3.

Nothing is remembered between calls. Every `load` and `verify` authenticates the records and hashes the files again, so a record, manifest or artifact that changes in a running notebook is refused by the next call. An object loaded earlier states what was authenticated when it was loaded. Authenticating the records takes a second or two per call. One `verify` command authenticates them at its start for all its references, and again at its end.

| Refusal | Meaning |
|---|---|
| `Unauthorized` | The request is not permitted, whatever the files are |
| `MissingArtifact` | A file is not in the store. Nothing is known to be wrong |
| `AuthenticationError` | A file or object is there and is not the registered one |
| `ManifestError` | The published manifest or a sealed record is stale or altered |

No refusal falls back to another system, fold or policy.

## The manifest

`build()` derives it from the sealed records, and the same records always give the same content and digest. The published copy is for readers, reviews and notebooks. `current()` derives the manifest again and refuses a copy that differs, naming the first differences. After a deliberate change, review it and run `python -m cascade_workbench manifest --write`.

This is not the final comparison freeze, which belongs to PR 49 Commit 7.

## Where the artifacts are

The artifacts are not in Git. By default they are expected at their usual places in the repository. To use another folder with the same layout as `prototype/bank_pipeline`, pass `--store DIR` or `Stores.find(DIR)`, or set `CASCADE_WORKBENCH_STORE`. It must hold the PR 47 and PR 48 run records beside their artifacts. An argument comes before the variable, and the variable before the repository.

Artifacts are compared as bytes. A file that was converted to other line endings is another file. Code is compared with its line endings normalised, so an LF and a CRLF checkout have the same code identity.

## The reproduction gate

```text
python -m cascade_workbench gate run [glass] [opaque] [--fresh] [--store DIR] [--state DIR]
python -m cascade_workbench gate status
```

`gate run` starts a new Python process with the registered settings: one thread per numerical library, one joblib job and hash seed 0. It scores the sealed rows again with the sealed models, compares every field and fits nothing. Results stay on this machine, in `cascade_workbench/local/`, or in the folder given by `--state` or `CASCADE_WORKBENCH_STATE`.

**Zero fits** means that the accepted fit meter of PR 47 and PR 48 counts no model, solver, calibration, scaler or rule-selection fit; a single one fails the result. The registered as-of features also standardise their own history rows with scikit-learn's `StandardScaler`, as in every accepted replay. These calls are metered apart, as `state_scalers`.

Every finished unit is kept. After an interruption or a failure, the same command goes on with what is missing. It uses a kept unit only if nothing that unit depends on has changed. `--fresh` runs everything again.

**What is reproduced, for each arm.** The records state what is owed: 163 comparisons for GLASS and 137 for OPAQUE. A comparison that was not made is reported as missing.

| Scope | Content |
|---|---|
| Population | The 32,950 training rows, their schema, and the 32,033 common development rows with their folds and labels |
| Partition | The graph, its 15 fitting contexts and the sealed request inventory |
| Stored identities | Producers, receipts, cuts, base rates and fitting references, each rebuilt from the raw rows |
| Scoring requests | The arm's 25 sealed requests, 158,956 rows, through Stages 1 to 3 |
| Outer replay | The five outer folds from raw rows through Stages 1 to 4, against the seal, PR 47 Step 4B and Step 4A |
| Policies, operating points | Native calls, the kept selective policy, their counts and their recorded operating points |
| Traces | The GLASS additive traces of all 25 requests, and the fixture trace of both arms |
| Serial fixture, batches | The frozen bundle on PR 47's 160 rows: serial, in other batches and under new row ids |

PR 48 policies, standalone comparators and the historical references are not part of the gate. `reproduce.OUTSIDE` gives the reason for each.

**How equal.** The rule belongs to the comparison, not to the field. `R.score` may differ by 1e-9 in the outer replay, and not at all against Step 4A or in the serial fixture. `contracts.py` reads tolerances and exact fields from the sealed functions, runs those functions on the same arrays, and fails a comparison if the two disagree.

| Result | Meaning |
|---|---|
| *exact* | Every value and every recomputed digest is equal |
| *tolerance-qualified* | The contract holds, and something it permits differs. The result names the field, the rows and the largest difference |
| *failed* | The contract is broken. In an exact field one rounding step is enough |
| *missing* | The comparison was owed and not made |

Values can be equal while their bytes differ, for example `0.0` and `-0.0`. That is reported as tolerance-qualified, with the reason. The additive residuals of the GLASS traces are listed apart: they compare a model with the sum of its own terms, so a residual within 1e-9 does not make a reproduction inexact.

**The state**, derived again on every call:

| State | Inspect and diagnose | Accepted evidence, claims against the reference, comparison-ready status |
|---|---|---|
| passed exactly, or passed within registered tolerances | yes | yes |
| failed, stale, or missing or incomplete | yes, labelled as diagnostics | no |

A result becomes stale when any of these changes: the contract, the obligations, the manifest, a record or registration, an artifact or receipt, the population, the raw table, a code file the run had loaded, Python, a recorded package, the operating system, the processor, a registered execution setting or the machine. Documents, figures, new experiments, the Git HEAD and time are not part of it. A passed gate replaces no check: every `load` still hashes its files.

A record that was edited, that lacks a comparison or whose numbers do not support its verdict is not used. Someone who rewrites every number and digest consistently on this machine is not stopped by that.

### For experiments

```python
from cascade_workbench import gate
receipt = gate.receipt("opaque")            # before the experiment, in its process. Store it with the results
gate.require("opaque", gate.EVIDENCE)       # GateError unless the gate has passed and this process has the registered settings
gate.accepted(receipt)                      # (True or False, reason): was that experiment run under a passed gate?
gate.require("opaque", gate.CLAIM)          # also gate.COMPARISON
```

A receipt keeps the state it was issued with. A later pass does not turn an earlier diagnostic run into evidence, and a later change does not take back evidence made under a pass. `contracts.retraining` is the separate report for refits, by stage. It never decides a gate. An experiment shows it with `agreement()`.

## The environment

`records/reference_environment.json` states the environment that made the accepted PR 47 artifacts, as their own records give it: Python 3.14.3 and twelve package versions on Windows 11. `records/reference_constraints.txt` is the same list for pip, with its instructions. It is not a list of what happens to be installed today, and `requirements.txt` is unchanged; PR 50 owns it.

`environment` shows Python, the packages, the operating system, the threads, joblib jobs and hash seed in effect, every difference from the reference and what follows from it. It installs and changes nothing. A thread cap or hash seed that was set after Python or NumPy had started is reported as too late, not as applied. This is why the gate runs in its own process.

Another environment is not refused in advance. The gate measures whether the contracts hold there, and its result counts for that environment only.

## Configurations

```python
from cascade_workbench.configuration import WorkbenchConfig
trial = WorkbenchConfig.reference("opaque").override(stage3={"max_depth": 4})
trial.preview()
```

A configuration states the settings of a cascade and is checked when it is made. The layer describes, compares, saves and plans configurations. It fits nothing, starts no solver, opens no model and reads no customer row, and it needs neither the gate nor a store.

- **One schema** serves both arms, Python, the terminal and the later notebooks and search. It holds no reference value: each is read from the PR 47 registrations, against their pinned digests, whenever a reference is made.
- **Reference and experiment stay apart.** Only `WorkbenchConfig.reference` returns the reference. Equal settings give an equal identity and no status. A file, a change taken back or an object made with `dataclasses.replace` is an experiment.
- **Everything shared is read-only.** The schema, the profiles and the configurations cannot be edited, and what they hand out is a copy. The profile table adds nothing to the reference.
- **The checks do not depend on the architecture.** Bypassing Stage 2 takes away its settings. Every other section keeps all its rules.
- **The planner walks PR 47's own graph.** For changes in Stages 1 to 3 its tests require the refitted nodes to be exactly those whose PR 47 contract digest changes.
- **Not part of the gate.** The gate process loads none of these modules, so a change to them makes no gate result stale.

## Experiments

```python
from cascade_workbench.experiments import Experiments
lab = Experiments("D:/cascade_experiments")
x = lab.experiment(trial, context="outer_0")
x.review()                                  # the plan, the fits, and the code that confirms them
```

The [guide](../documentation/developer_guide.md#9-run-an-experiment) shows how to work with them, and the [reference](../documentation/developer_configuration.md#experiments) gives the exact behaviour. This is how they are built:

| Part | What does it | Whose code |
|---|---|---|
| The plan | `planning.resolve`. The same function serves the preview, the review and the worker | PR 47's partition graph |
| What each result depends on | `steps.Blueprint` binds the plan to rows, settings, code and environment, and gives every step a contract | PR 47's `node_contract` and `request_contract` |
| Stages 1 to 3 and the scoring of blocks | `steps.Steps` hands each step to PR 47's node runners with `procedures.settings` | `corrected_cascade.execution` |
| Stage 4 | Step 4A's fits, with the settings of the configuration | `corrected_stage4.step4a` |
| Decision policy and measures | Step 5B's locks, actions and measures | `selective5b.selective` |
| Router acceptance | `steps.verdicts` asks PR 38's procedure once for each contract. Only the effective one decides | `stage2_crossfit.runner` |
| Replay of a PR 48 design | `procedures.decided_again` applies its lock to its stored scores. The actions have to be the stored ones | `selective_cascade` |
| The worker | A new Python process, started by its own command line and not through `multiprocessing`, so that no script or notebook is imported again. If its caller is killed it ends too, on Windows only with `psutil` | `environment.worker_env` |
| Files | One new folder for each attempt, with PR 47's node store in it. Outputs first, receipt last | `corrected_cascade.store`, `selective_cascade` |
| Counts | `history`: one new file for every event, chained by digests, under a lock | `selective_cascade` |

- **The worker trusts nobody.** It loads configuration, rows, code, settings and packages itself, makes its own blueprint, and stops unless every contract in it is the confirmed one. The contract of a rule search names the solver by its digest. The worker also checks its hash seed and thread limits, as the gate does.
- **Nothing falls back.** A step gets the estimator, the settings and the solver of its contract, or it fails and says why. A fit that PR 47's rules refuse is kept as evidence and never scored.
- **Results that are used belong together.** A result counts only with everything it was made from. An experiment keeps to its own results first, and a new one takes the most complete set there is (`Experiment._found`).
- **Three things no sealed run needed** are added in `steps.py`: a Stage 3 choice made by the configuration, a Stage 2 that is left out, and settings that are constants elsewhere.
- **The gate decides about the standing, not about the run.** Its state is read when a run starts and kept with the results. Without a passed gate they are labelled diagnostics, and a later pass does not change that.
- **Not part of the gate.** The gate process loads none of these modules, so its accepted results do not depend on them.

## Presentation

```python
from cascade_workbench import presentation as show
show.routes("opaque")                       # the accepted reference, from PR 47's record
show.stage(x, 3)                            # one stage of an experiment
```

The [guide](../documentation/developer_guide.md#15-see-it-as-diagrams-figures-and-tables) shows what there is. This is how it is built:

| Module | What it does | Whose definitions |
|---|---|---|
| `evidence.py` | Reads an experiment or the record of an arm. States how the numbers came about, what they are worth and whether labels may be used | `Experiment.table`, `load`, `stage`, `result`, and PR 47's `step5b_evaluation` |
| `measures.py` | Turns rows or counts into frames, and checks that the counts add up | scikit-learn, `shared.metrics`, `shared.stage2.diagnostics`, `selective5b` |
| `exhibits.py`, `stages.py`, `customers.py`, `diagrams.py` | One function for each exhibit | PR 47's graph, seal, `infer` and `trace`, and the planner |
| `running.py`, `inputs.py`, `inside.py`, `explained.py`, `walkthrough.py` | The same for a run of the [stages](#the-notebook-and-its-stages): its steps, what goes in, the inside of a stage, contributions, and one customer in words | the stored models and rows of the run |
| `panels.py`, `style.py` | Draw frames, and nothing else | Colours, inks and grid of `selective5b.figures` |
| `exhibit.py` | The returned object: tables, text, HTML, figure, and the comparison of two runs | |

- **Data, presentation and drawing are apart.** A panel gets the frames of its exhibit and nothing else, so what two runs compare is what the figure shows.
- **Labels are not a shortcut.** Curves and calibration use the labels of the outer rows for the accepted reference alone, whose evaluation is on record. For every other experiment there are the measures that `evaluate` stored, and it counts. `curves` allows more after that, and counts too.
- **No side effects.** Figures are made without pyplot. No backend is chosen, no setting stays, no file is written unless `save` is called. This is why the sealed plotting modules are not called: they switch the backend and the settings of the whole process. Their calculations and conventions are used.
- **What comes in is checked before it is converted**: labels, calls, routes, actions, folds and counts. A message says how many values are wrong and repeats none of them, because they can belong to a customer.
- **A share names its denominator.** Where a setting decides about it, as `stage2.recall_denominator` does, the exhibit follows the setting and counts again.
- **An undefined measure stays undefined**, and the exhibit says why. Calibration exists only for the two outputs that PR 47 registered as probabilities.
- **No final action is not an abstention.** If no cut met a policy in a fold, its rows are counted apart.
- **Two runs of a notebook** are compared with `collect` and `differences`: every scientific value, without a tolerance. Times of day, attempt names, durations, paths and memory are metadata, and that list is closed ([specification](../documentation/pr49_planning.md#9-notebooks)).
- **Not part of the gate or of an experiment's code identity.** A change here makes no gate result stale and no stored result unusable.

## The notebook and its stages

[`notebooks/opaque_cascade.ipynb`](notebooks/opaque_cascade.ipynb) runs the corrected OPAQUE cascade from the raw rows to the final action. The [guide](../documentation/developer_guide.md#16-work-in-the-opaque-notebook) shows how to work with it. This is how it is built:

| Part | What does it | Whose code |
|---|---|---|
| Rows and models of a fold | `replay_steps.accepted_fold`, for an experiment `experiment_fold` | `reference.load`, or the experiment's own store. Every file is hashed before it is opened |
| One stage | One call of `Replay`, which hands its rows to `replay_steps` | What PR 47's `infer` itself calls: the serving builders, the network, the router, the boosted trees and their maps |
| The comparison of a step | `replay_checks.step`, right after the values are made | The gate's contract for an outer fold, field by field |
| The comparison of the whole run | `Replay.verify` | PR 47's `infer` and `trace` in one call, bit by bit, then the gate's own comparisons for the outer folds, the policies and the operating points, and Step 5B's ranking measures |
| Contributions | `attribution.explain` | XGBoost's own TreeSHAP values (`pred_contribs`) for the stored model |
| Outputs | `outputs.Keeper` and `opaque_cascade.outputs.json` | the records of `presentation/exhibit.py` and its `differences`, extended by the arrays of every step |
| Two clean kernels | `kernels` | `nbclient`, and the worker settings of `environment` |

- **Computed, and then compared.** The notebook shows the values of its own run. A stored value is only ever the other side of a comparison. If one breaks its contract, the step stops with the stage, the fold and the field, and nothing takes its place.
- **No fit can hide.** Every step runs under the fit meter of PR 47 and PR 48, and a step that fits anything is refused. The as-of features standardise their history rows, as in every accepted replay ([zero fits](#the-reproduction-gate)).
- **State has one owner.** A run belongs to one experiment. Every step keeps the digests of what it made and of what it read: earlier values, and of the opened folds the rows, the receipts and cuts of the models that it uses, and the stored values that it was compared with. All of it is checked again before anything reads the step. A step that is missing, changed or older than its inputs is refused with the call that puts it right. If one model is another one after `open()`, the steps that use it are refused, and the others stay.
- **A step that fails has no result.** It loses its earlier one as soon as it starts, and what was made from it is refused with it. `Replay.failed` keeps the error, the values so far and the earlier result, for looking and for nothing else. After a failed `verify`, exhibits say *NOT VERIFIED*, and no label comes along.
- **One boundary is the router's.** Pass 2 scores only what Pass 1 leaves, so both passes, the route and its confidence come from one call.
- **The training cells use the engine.** Their code is empty in the file, and `Experiment.run` refuses an empty one. No other cell calls `run`, `evaluate` or `enter`. Only cell 1.2 reads the configuration, the folds and the folder. The others ask the run.
- **Contributions have a rule of their own.** They are shown if they meet the margin within trees × 2⁻²⁴ × the sum of their sizes. This is a criterion for accepting them that rests on trials with made-up rows. It is no proven bound of the error, and no comparison with the accepted cascade uses it.
- **Two comparisons, two rules.** Against the accepted cascade the registered tolerances hold. Between two clean kernels nothing may differ, and the first thing checked is that no output of the inventory is missing. Times of day, attempt names, durations, paths and memory are kept apart, and that list is closed.
- **Pages are compared too**, and strictly. An output that shows a time or a path is kept a second time with a word in its place. The comparison uses that, so everything around the time has to be the same. The inventory names the figures and texts of every cell in their order, and each run is checked against it. The bytes of a picture are only reported.
- **No message of an error leaves the computer**, whatever kind of error it is. The code that fails hangs facts on the error, and `failures.safe` lets through what is on its lists.
- **Curves are a counted use of labels.** `curves.evidence` puts one more scoring into the history, through the function that enters an evaluation, before a label is read. An entry alone allows nothing, because it is written before an evaluation starts. What counts is a finished evaluation of the present results, authenticated again, and only its rows get labels. K stays.
- **Not part of the gate or of an experiment's code identity**, like the presentation.

## Tests

```powershell
python -m pytest cascade_workbench\tests -q --ignore=cascade_workbench\tests\test_training.py --ignore=cascade_workbench\tests\test_parameters.py
python -m pytest cascade_workbench\tests\test_training.py cascade_workbench\tests\test_parameters.py -q
```

The first line takes about an hour. It authenticates the real records many times, runs the whole gate on a small synthetic run, runs experiments whose fits take seconds, and executes the notebook several times on a small accepted run of made-up rows. The second line trains both cascades on synthetic rows from raw rows to final actions, with a real solver, and gives every editable setting a fit of its own. That takes about three quarters of an hour. No test fits a model on real rows.

Tests that make a symbolic link are skipped on Windows unless the account may create one. Junctions need no privilege and are always tested there. Some tests need the accepted results and are skipped where the store does not have them, with the reason. On the machine that has them they are acceptance tests: they repeat PR 47's cuts, scores and final actions. `bench.py` says which parts of the synthetic runs are genuine. In short, everything is, except the GLASS rule search in tests that say *scripted*.

**The notebook.** `test_replay`, `test_presentation_runs`, `test_kernels`, `test_opaque_notebook`, `test_attribution`, `test_outputs` and `test_curves` belong to it. Four of them stand on a small accepted run: all five folds and the full population, made by PR 47's own code from made-up rows (`accepted.py`). Making it takes about ten minutes, once for each session, or once for all sessions that name the same folder in `CASCADE_WORKBENCH_SMALL_RUNS`. `test_real_rows` builds the features of a real outer fold from the raw table and compares them with PR 47's digests. The tests show that the notebook works. Whether it repeats the accepted cascade is shown by running it where the accepted results are.

The three `test_presentation` files of figures and measures are part of the first line. On the research machine they took 18 minutes, with the small runs that they make. Where the accepted results are, they also compare the figures' numbers, made from the stored rows, with what PR 47 recorded about these rows.

After a change to the schema or the views, `python -m cascade_workbench.tables --write` and `python -m cascade_workbench.tests.examples --write` bring the documentation up to date. A notebook that keeps another output needs it in its inventory first: the kernel check and the tests refuse one that is not listed, and one that is missing.

## Phase 1 identity

`phase1` checks that the evidence of the accepted Phase 1 reproduction still belongs together: the source commit `3aeb36f`, the five execution records and their sidecars, the production and analysis code identities, the fitted files the run pinned or produced, and the four notebook copies. It computes the code identities in a temporary worktree, which it removes. It runs no notebook and none of `preflight`, `execute` or `compare`, and it opens no fitted file.

The notebook copies are outside the repository. They are looked for in `pr39_c6_notebooks`, beside the repository or in `~/projects`, and on Windows also at the path that their record states. `--notebooks DIR` or `CASCADE_WORKBENCH_PHASE1_NOTEBOOKS` names another folder, and then only that folder is searched. Missing files are listed with their digests, and the check is then incomplete, not passed.

The tag `phase1-baseline-2026-11-17` stays on `a9aa0b5`, which is not the code that ran. PR 40 had by then changed `blackbox_pipeline/models/mlp/estimator.py`, to clip the MLP's batch size without a warning, and six tests. The records identify the code before that change.

## Held-out rows

| What happens | Where |
|---|---|
| **The registered partition is redrawn.** PR 47's reader loads the whole table, all 41,188 rows with their target, and checks it. The stratified draw uses the complete target column, so held-out labels take part in it | `training_side.draw_training_side(indices_only=True)`, unchanged. Needed for every corrected load |
| **Training rows are selected.** Only their values continue. Held-out rows leave their row ids, which are used to refuse them | `reference.load` |
| **Published Phase 1 results are parsed.** The PR 39 crossover record contains them. Only its artifact identities and training-side configuration are used | `manifest.sources` |
| **Historical files with held-out content are hashed**, never deserialized | `reference.verify` |

Nothing here scores, evaluates or returns a held-out row, and no held-out metric is computed.

## Limits

- **Loading proves identity, not reproduction.** Only a passed gate shows that the scores can be made again here.
- **The gate has passed on one machine**, for the accepted artifacts of both arms ([acceptance](records/step2b_acceptance.json)). That record documents Step 2B and authorizes nothing: another machine or environment needs its own run.
- **The stages can be replayed one by one for OPAQUE only.** GLASS follows with its notebook.
- **Experiments were accepted on the same machine** ([acceptance](records/step3b_acceptance.json)). One real OPAQUE context was learned again there, and every compared value was the sealed one. It is a diagnostic of one context, and no refit of GLASS on real rows has been made here.
- **The OPAQUE notebook was accepted on the same machine** ([acceptance](records/step4b_acceptance.json)). Its single stages repeated PR 47 from the raw rows within the registered tolerances, and two clean kernels agreed in every value. That says nothing about GLASS or about another machine. The figures and tables were accepted one step before ([acceptance](records/step4a_acceptance.json)).
- **A gate result belongs to one machine and environment.** An operating system update makes it stale.
- **Standalone comparators cannot be scored again.** PR 47 never stored their models.
- **Held-out rows are recognised by their row id.** The same rows under new ids cannot be recognised.
- **The PR 47 and PR 48 readers hash a file and then open it again by its path.** A file replaced between those two moments would not be noticed. The layer assumes nobody writes to the store while it reads.
- **Code is read once per process.** The pins are constants in sealed modules, so a changed module needs a new process, as in any Python session. Changed records do not.
- **The digests prove that a file is the registered one.** They do not make an unregistered joblib file safe, and this layer never opens one. The files of an experiment are your own: a stored model is a joblib file, so open only folders of people you trust.
- **A stored neural network of Stage 1 cannot print itself.** Its sealed class fails in `repr` after loading. Give it a name, as in `m = x.load("outer_0.mlp")`, and use its attributes.
