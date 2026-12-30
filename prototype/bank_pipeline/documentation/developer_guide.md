# Developer Guide

How to use the cascade research environment, step by step. You need no knowledge of the project's history. The [configuration reference](developer_configuration.md) explains every single setting; this page shows how to work with them.

**What works today:** choose a cascade, look at its settings, change them, compare, save, see what a change would cost, run it stage by stage in a folder of your own, look at the results as text, diagrams and figures, and go through the whole OPAQUE cascade in a [notebook](#16-work-in-the-opaque-notebook). This guide grows with the environment, and it shows only what works.

**Nothing is trained by accident.** Only two calls in this guide do any work: `run` and `evaluate`. A `run` that would train a model first needs a code, and you get the code by looking at the plan. Examples that train something say so in their first line.

1. [Start](#1-start)
2. [Choose a cascade](#2-choose-a-cascade)
3. [See what can be changed](#3-see-what-can-be-changed)
4. [Use a profile](#4-use-a-profile)
5. [Change a configuration](#5-change-a-configuration)
6. [Compare two configurations](#6-compare-two-configurations)
7. [Save and load](#7-save-and-load)
8. [Preview the work](#8-preview-the-work)
9. [Run an experiment](#9-run-an-experiment)
10. [Look at the results](#10-look-at-the-results)
11. [What is used again, and what is not](#11-what-is-used-again-and-what-is-not)
12. [Earlier experiments, and what is counted](#12-earlier-experiments-and-what-is-counted)
13. [Read a refusal](#13-read-a-refusal)
14. [Special configurations](#14-special-configurations)
15. [See it as diagrams, figures and tables](#15-see-it-as-diagrams-figures-and-tables)
16. [Work in the OPAQUE notebook](#16-work-in-the-opaque-notebook)
17. [Troubleshooting](#17-troubleshooting)
18. [Words used here](#18-words-used-here)

## 1. Start

You need Git and Python. The accepted results were made with Python 3.14.3 on Windows 11, and the [constraints file](../cascade_workbench/records/reference_constraints.txt) lists the package versions. For chapters 2 to 8 and most of chapter 15 a fresh clone is enough: no trained models, no other files. Running an experiment needs the accepted results as well ([chapter 9](#9-run-an-experiment)).

Install once, from the root of the repository:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -c prototype\bank_pipeline\cascade_workbench\records\reference_constraints.txt
python -m pip install nbclient nbformat threadpoolctl -c prototype\bank_pipeline\cascade_workbench\records\reference_constraints.txt
```

The last line adds three packages that the repository uses and `requirements.txt` does not list yet.

Then work from the bank folder. Every example on this page is run from there:

```powershell
cd prototype\bank_pipeline
python -m cascade_workbench environment
```

The second command compares your environment with the recorded one. A difference does not stop you here. It matters when results are meant to count as evidence, and administrator rights are never needed.

In Python or a notebook, one import is enough:

```python
from cascade_workbench.configuration import WorkbenchConfig
```

In a notebook, the last line of a cell shows itself. In a script, use `print(...)`.

## 2. Choose a cascade

There are two cascades with four stages each. **GLASS** is the interpretable one, **OPAQUE** the black box. `reference` gives you the accepted configuration of either:

```python
glass = WorkbenchConfig.reference("glass")
opaque = WorkbenchConfig.reference("opaque")
opaque.describe()
```

```text
OPAQUE reference

  Status        sealed reference
  Architecture  four_stage: the corrected PR 47 cascade
  Identity      1b59c9584b8985f8e2345df20e78c743d3f63e054178e9502b0f946298bafd6e

This is the reference itself.

           Model                 Settings you can change             A change refits
  Stage 1  Neural network        13 with a refit                     Stages 1, 3 and 4
  Stage 2  Random forest router  21 with a refit                     Stages 2, 3 and 4
  Stage 3  XGBoost               16 with a refit                     Stages 3 and 4
  Stage 4  Meta-XGBoost          1 with a refit and 1 without a fit  Stage 4
  Policy   Decision policy       7 without a fit                     nothing

describe(stage=2) lists the settings of a stage.
preview() shows what this configuration needs.
```

Read the table from left to right: the model of each stage, how many of its settings you can change, and which stages have to be fitted again when you do.

GLASS has the same form and other models:

```python
glass.describe()
```

```text
GLASS reference

  Status        sealed reference
  Architecture  four_stage: the corrected PR 47 cascade
  Identity      7231145172d63a7bdff0f8ca5369f20421f3a9a1bb72bf75c29051b243b325c2

This is the reference itself.

           Model                         Settings you can change  A change refits
  Stage 1  Logistic regression           6 with a refit           Stages 1, 3 and 4
  Stage 2  Symbolic router               31 with a refit          Stages 2, 3 and 4
  Stage 3  Explainable boosting machine  13 with a refit          Stages 3 and 4
  Stage 4  Weighted formula              2 with a refit           Stage 4
  Policy   Decision policy               7 without a fit          nothing

describe(stage=2) lists the settings of a stage.
preview() shows what this configuration needs.
```

In the terminal, a configuration is just its name:

```powershell
python -m cascade_workbench config describe opaque
python -m cascade_workbench config describe glass
```

## 3. See what can be changed

Ask for one stage, 1 to 4, or for `"policy"`, which decides which calls are issued:

```python
opaque.describe(stage=3)
```

```text
OPAQUE reference, Stage 3: XGBoost

Scores every row again, from 13 as-of features.

  Setting             Value      Allowed                         Meaning

  Model
  weighting           selected   selected, balanced, unweighted  Class weights: chosen on fitting rows by PR 47's rule,
                                                                 or one choice for every context
  n_estimators        1600       whole number, 1 or more         Trees
  learning_rate       ~0.006623  number, above 0                 Step size of the boosting
  max_depth           5          whole number, 0 or more         Deepest split. 0 is no limit
  min_child_weight    ~7.062     number, 0 or more               Least weight in a leaf
  subsample           ~0.7975    number, above 0 and at most 1   Share of rows per tree
  colsample_bytree    ~0.6596    number, above 0 and at most 1   Share of features per tree
  reg_lambda          ~0.004825  number, 0 or more               L2 regularisation

  Probability and cut
  calibration_method  isotonic   isotonic, sigmoid               How scores become probabilities, where calibration is
                                                                 applied
  force_calibration   false      true, false                     Calibrate always, not only above the error limit
  ece_threshold       0.05       number, 0 to 1                  Calibration error above which scores are calibrated
  ece_bins            10         whole number, 2 or more         Bins of that error
  threshold_beta      2.0        number, above 0                 Weight of recall in the F-score that places the Stage 3
                                                                 cut
  threshold_low       0.1        number, above 0 and below 1     Lowest cut that is tried
  threshold_high      0.9        number, above 0 and below 1     Highest cut that is tried
  threshold_steps     81         whole number, 2 or more         Number of cuts tried

Changing one of these needs a refit of Stages 3 and 4.

Frozen: features, folds, random_state, margin, cut.
Unsupported: n_jobs, objective, tree_method, gamma, reg_alpha, max_bin, max_delta_step, colsample_bylevel,
colsample_bynode, scale_pos_weight, early_stopping_rounds.

describe(stage=3, detail=True) says why, where each value comes from, and what reads it.
```

- **Value** is what the cascade uses now. A value that starts with `~` is shortened.
- **Allowed** is what you may set.
- Below the table you see what a change costs, and which settings are fixed. Add `detail=True` for the reasons, the origin of each value and the code that reads it.

```powershell
python -m cascade_workbench config describe opaque --stage 3
python -m cascade_workbench config describe opaque --stage 3 --detail
```

To work with the numbers themselves, take a copy:

```python
opaque.values("stage3")["max_depth"]
```

```text
5
```

## 4. Use a profile

A profile is a ready-made configuration:

```python
from cascade_workbench.configuration import profiles
profiles("glass")
```

```text
Profiles of GLASS

  Profile       Fits needed            GLASS kept  What it is
  legacy        cannot be run here     -           The historical PR 39 cascade. Shown for comparison, never run here
  reference     nothing                100.0%      The corrected PR 47 cascade. The only profile that reproduces sealed
                                                   results
  conservative  nothing                58.5%       The reference, keeping the surest 60% of its positive and of its
                                                   negative calls
  balanced      nothing                77.8%       The reference, keeping the surest 80% of its positive and of its
                                                   negative calls
  aggressive    nothing                90.3%       The reference, keeping the surest 90% of its positive and of its
                                                   negative calls
  custom        depends on the change  -           Any of these with your own changes, except legacy

  - Kept: the share of the development rows that got a call when PR 47 scored the policy.
  - The shares are asked of the calls on each fold's fitting rows. They are not probability thresholds, and the share
    kept on other rows differs. The names promise nothing, and equal shares do not make the two arms comparable.
  - None of these is qualified or adopted by being chosen. status() shows what is known about a configuration.
```

The three presets keep the models and the scores as they are. They only leave out the calls the cascade is least sure of, so they need no fit:

```python
balanced = WorkbenchConfig.profile("glass", "balanced")
balanced.values("policy")
```

```text
{'family': 'class_retention', 'ordering': 'margin', 'positive_retention': 0.8, 'negative_retention': 0.8}
```

What is known about a configuration is a question of its own. Being able to choose one says nothing about its quality:

```python
balanced.status()
```

```text
GLASS balanced

  Status           development example
  Starts from      balanced
  Values from      step2b_procedures 4cb9a60a25a7, step2b_glass_amendment 742fe669478b, step4a_decision_stages
                   51514c6c2d4a, stage2_contract 0817825b9eec
  Operating range  keep the surest 80% of the positive and 80% of the negative calls. It kept 77.8% of the development
                   rows
  Outer results    known: PR 47 scored this policy on the development rows
  Qualification    none: a development example
  Adoption         not adopted
  Transfer         not evaluated: nothing was fitted or locked on the full population
  Can be used for  planning: preview, comparison and export
                   experiments: one context, one fold or all five folds, in a folder of your own (experiments.py).
                   Nothing is fitted before its plan is confirmed

  - Development evidence only. Being selectable is not being qualified or adopted.
  - The rows, folds, seeds, feature timing and the 917 rows without history stay as PR 47 registered them.
  - The shares are asked of the calls on each fold's fitting rows. They are not probability thresholds, and the share
    kept on other rows differs. The names promise nothing, and equal shares do not make the two arms comparable.
  - New rows cannot get this policy. Its cuts belong to development folds and are never averaged.
```

```powershell
python -m cascade_workbench config profiles glass
python -m cascade_workbench config status glass:balanced
```

## 5. Change a configuration

`override` takes the changes by stage and returns a new configuration. The one you started from stays as it is. You cannot damage the reference or a profile by accident: they are read-only, and every value you take out of a configuration is a copy.

```python
trial = opaque.override(stage3={"max_depth": 4, "learning_rate": 0.01}, name="shallow trees", note="Do simpler trees do as well?")
trial
```

```text
<WorkbenchConfig OPAQUE shallow trees, four_stage, experiment, identity e26496b1da2c, from reference: stage3.max_depth=4; stage3.learning_rate=0.01>
```

Change several stages at once, or one after another:

```python
both = trial.override(stage1={"width": 32}, policy={"family": "coverage", "coverage": 0.9}, name="wide and shallow")
both.declared()
```

```text
{'stage3': {'max_depth': 4, 'learning_rate': 0.01}, 'stage1': {'width': 32}, 'policy': {'family': 'coverage', 'coverage': 0.9}}
```

You can also start from a profile. This keeps more of the negative calls than `balanced` does:

```python
custom = balanced.override(policy={"negative_retention": 0.9}, name="keep more negatives")
custom.values("policy")
```

```text
{'family': 'class_retention', 'ordering': 'margin', 'positive_retention': 0.8, 'negative_retention': 0.9}
```

`validate` checks the whole configuration again, against the registered records and with the cascade's own configuration classes:

```python
trial.validate()
```

```text
OPAQUE shallow trees: valid

  - the PR 47 registrations authenticate, and the reference values are theirs
  - 52 effective settings are allowed, used and consistent
  - the sealed configuration classes accept them

Not checked: whether the fits will succeed.
```

In the terminal, change a configuration on the way. Quote a value that contains a comma or a space:

```powershell
python -m cascade_workbench config validate opaque --set stage3.max_depth=4 --set stage3.learning_rate=0.01
python -m cascade_workbench config validate opaque --set "stage4.class_cuts=[0.3, 0.4, 0.5]"
```

## 6. Compare two configurations

Ask the new one, and give it the old one:

```python
both.compare(trial)
```

```text
OPAQUE wide and shallow compared with OPAQUE shallow trees

  Setting          Before    After     Needs
  stage1.width     16        32        refit of Stages 1, 3 and 4
  policy.family    native    coverage  no fit: other cuts
  policy.ordering  not used  margin    no fit: other cuts
  policy.coverage  not used  0.9       no fit: other cuts

Together: refit of Stages 1, 3 and 4, and other policy cuts. preview() gives the exact plan against the sealed run.
```

```powershell
python -m cascade_workbench config compare opaque:aggressive opaque:balanced
```

```text
OPAQUE aggressive compared with OPAQUE balanced

  Setting                    Before  After  Needs
  policy.positive_retention  0.8     0.9    no fit: other cuts
  policy.negative_retention  0.8     0.9    no fit: other cuts

Together: no fit, and other policy cuts. config preview opaque:aggressive gives the exact plan against the sealed run.
```

Without a second name, the terminal compares with the reference. GLASS and OPAQUE cannot be compared setting by setting: they have different settings, and equal values would not make them comparable.

## 7. Save and load

Keep your configurations in a folder of your own, outside the repository:

```python
from pathlib import Path
folder = Path.home() / "cascade_configurations"
folder.mkdir(exist_ok=True)
path = trial.export(folder / "shallow-trees.json")
again = WorkbenchConfig.load(path)
again.identity == trial.identity
```

```text
True
```

The file is plain JSON. It holds your changes, every effective value and a few digests. Loading builds the configuration again from the changes and refuses the file if anything in it no longer fits, for example after an edit. To change a saved configuration, load it and use `override`.

The **identity** names the effective settings. Two configurations with the same identity compute the same thing, however they were made or named.

A saved file works wherever the terminal takes a configuration:

```powershell
python -m cascade_workbench config export opaque $HOME\cascade_configurations\deep.json --set stage3.max_depth=7 --name "deep trees"
python -m cascade_workbench config compare $HOME\cascade_configurations\deep.json $HOME\cascade_configurations\shallow-trees.json
```

```text
written: $HOME\cascade_configurations\deep.json, identity 096491476b129dee44d146bdb39369770508dde49ce4eb0412ba37b879af93ca
OPAQUE deep trees compared with OPAQUE shallow trees

  Setting               Before  After      Needs
  stage3.learning_rate  0.01    ~0.006623  refit of Stages 3 and 4
  stage3.max_depth      4       7          refit of Stages 3 and 4

Together: refit of Stages 3 and 4. config preview $HOME\cascade_configurations\deep.json gives the exact plan against the sealed run.
```

For long values, such as the parameter sets of Meta-XGBoost, write the changes into a file and pass it with `--changes`:

```python
_ = (folder / "changes.json").write_text('{"stage3": {"max_depth": 4}, "stage4": {"class_cuts": [0.3, 0.4, 0.5]}}')
```

```powershell
python -m cascade_workbench config compare opaque --changes $HOME\cascade_configurations\changes.json
```

```text
OPAQUE custom compared with OPAQUE reference

  Setting            Before                    After            Needs
  stage3.max_depth   5                         4                refit of Stages 3 and 4
  stage4.class_cuts  [0.1, 0.2, ~0.3333, 0.5]  [0.3, 0.4, 0.5]  no fit: the class cut is chosen again

Together: refit of Stages 3 and 4. config preview opaque --changes $HOME\cascade_configurations\changes.json gives the exact plan against the sealed run.
```

## 8. Preview the work

Before anything is fitted, look at the plan:

```python
trial.preview()
```

```text
Plan for OPAQUE shallow trees, complete development evaluation: 15 contexts, 5 folds

  Architecture  four_stage
  Starts from   reference
  Changed       stage3.learning_rate = 0.01 (reference: ~0.006623), stage3.max_depth = 4 (reference: 5)

  Stage 1        reuse
  Stage 2        reuse
  Stage 3        refit in all 15 contexts: weighting choice and model
  Stage 4        refit in all 5 folds
  Policy         native full coverage. Nothing to lock
  Final actions  positive or negative. No row abstains

  Fits               375 XGBoost fits and 185 Meta-XGBoost fits
  Recorded time      28 min: 22 min for Stage 3, 99 s for Stage 4 and 5 min to score 25 blocks again
  Expected time      unknown. stage3.max_depth can change how long a fit takes, and no such fit was ever timed
  Not included       opening and checking reused files, policy locks and evaluation
  Fit authorization  required

  - Recorded time is the sum of PR 47's own times for these steps, with the reference settings, on Windows with one
    thread each. Up to two steps ran at once.

This is a plan. Nothing was run, and nothing was written. check=True looks whether the files are here.
```

Only Stage 3 and what follows it are fitted again. The network and the router keep their accepted results. *Expected time* is open here, because nobody has timed a fit with these settings, and the planner does not guess.

A policy needs no fit at all:

```python
custom.preview()
```

```text
Plan for GLASS keep more negatives, complete development evaluation: 15 contexts, 5 folds

  Architecture  four_stage
  Starts from   balanced
  Changed       policy.family = class_retention (reference: native), policy.ordering = margin, policy.positive_retention
                = 0.8, policy.negative_retention = 0.9

  Stage 1        reuse
  Stage 2        reuse
  Stage 3        reuse
  Stage 4        reuse
  Policy         keep the surest 80% of the positive and 90% of the negative calls. The cuts are those PR 47 locked, as
                 F.grid.margin@0.80x0.90, on the fitting rows of 5 folds
  Final actions  positive, negative or abstain

  Fits               none. Cuts come from stored scores, which takes seconds
  Fit authorization  not required

  - PR 47 already scored this policy: it kept 85.3% of the development rows. Its outer result is known.
  - Each fold keeps its own cuts. They are never averaged, and no cut for new customers follows from them.

This is a plan. Nothing was run, and nothing was written. check=True looks whether the files are here.
```

A full plan covers 15 *contexts*, the training subsets the cascade is evaluated on. Often one fold is enough to begin with. It needs five contexts:

```python
plan = trial.preview(fold=0)
plan.data["contexts"], plan.data["fit_authorization"]
```

```text
(['outer_0', 'pair_0_1', 'pair_0_2', 'pair_0_3', 'pair_0_4'], 'required')
```

A single context is smaller still, but it shows only the behaviour of Stages 1 to 3 and never a result of the whole cascade:

```powershell
python -m cascade_workbench config preview opaque --set stage3.max_depth=4 --fold 0
python -m cascade_workbench config preview opaque --set stage3.max_depth=4 --context outer_0
```

A plan says what *can* be reused. Whether the files are on your machine is another question. `check=True`, or `--check`, looks at every one of them. On a fresh clone they are missing, and that is fine for planning.

**Tip.** Stage 3 normally chooses its class weights (OPAQUE) or feature pairs (GLASS) from what Stages 1 and 2 did. If you fix that choice, fewer fits are needed. The plan then says that the choice is yours and not PR 47's:

```python
trial.override(stage3={"weighting": "balanced"}).preview().data["work"]["xgb_fits"], trial.preview().data["work"]["xgb_fits"]
```

```text
(195, 375)
```

## 9. Run an experiment

An *experiment* is a configuration on a part of the data. Its results go into a folder of your own, outside the repository:

```python
from cascade_workbench.experiments import Experiments
lab = Experiments(Path.home() / "cascade_experiments")
lab
```

```text
<Experiments in $HOME\cascade_experiments, 0 attempts>
```

The folder is made for you. A folder inside the repository or inside a store of accepted results is refused, also behind a link. Nothing in this environment can overwrite or delete accepted results.

Two settings save typing. Set them once in the terminal, or in your PowerShell profile:

```powershell
$env:CASCADE_WORKBENCH_EXPERIMENTS = "$HOME\cascade_experiments"    # then Experiments() is enough
$env:CASCADE_WORKBENCH_STORE = "D:\accepted_results"                # only if the accepted results are not in the repository folder
```

**You need the accepted results from here on**, because experiments reuse them. They are on the research machine and not in Git. Without them you can still look at every plan, or learn a cascade from the raw rows with `again="everything"`.

The outputs of runs and results on this page come from a small synthetic data set, so that the tests can repeat them. Read their form, not their numbers.

### A first run without a fit

A policy only decides which calls are issued, so it needs no training. Look at the plan first:

```python
policy = lab.experiment(WorkbenchConfig.profile("opaque", "balanced"), fold=0)
policy.review()
```

```text
Review of OPAQUE balanced, fold 0: its outer context and four pair contexts

  Architecture  four_stage
  Starts from   balanced
  Changed       policy.family = class_retention (reference: native), policy.ordering = margin, policy.positive_retention
                = 0.8, policy.negative_retention = 0.8

  Stage 1        reuse
  Stage 2        reuse
  Stage 3        reuse
  Stage 4        reuse
  Policy         keep the surest 80% of the positive and 80% of the negative calls. The cuts are those PR 47 locked, as
                 F.grid.margin@0.80x0.80, on the fitting rows of 1 fold
  Final actions  positive, negative or abstain

  Mode            replay: stored scores are used again, and no model runs. Cuts may be locked on fitting rows
  Specification   a57b037c51843bd3319399aa212428fbb0b20f1d7939847dd83769a9c8449335
  Destination     $HOME\cascade_experiments
  Already done    nothing
  To do now       1 step: Policy 1
  Sealed parents  1: stored calls

Their effective settings. A star marks a change from the reference

  Policy  family* class_retention, ordering* margin, positive_retention* 0.8, negative_retention* 0.8

  - One fold is a system result for that fold. A pooled result needs all five.
  - PR 47 already scored this policy: it kept 83.2% of the development rows. Its outer result is known.
  - Each fold keeps its own cuts. They are never averaged, and no cut for new customers follows from them.
  - The reproduction gate is read when the run starts, and its state stays with the results. Without a passed gate they
    are labelled diagnostics.
  - Development evidence only: earlier work has used these outer rows. A run reads no outer label. An evaluation does,
    and each one is counted.

Nothing was run. To start: run()
```

The upper part is the plan you know from `preview`. The lower part says what a run would do *now*: its mode, what is already done, what is left, what it reads, and how to start it. Here nothing is fitted, so no code is needed:

```python
# Reads the accepted results. Fits nothing
_ = policy.run()
```

```text
attempt 20261227-225117-39006a
[1/1] policy.fold0: started
[1/1] policy.fold0: done in under 0.1 s
attempt 20261227-225117-39006a: completed
```

```powershell
# Reads the accepted results. Fits nothing
python -m cascade_workbench experiment run opaque:balanced --fold 0
```

### A run that trains models

One context is the cheapest training run. It shows what Stages 1 to 3 do and never how good the whole cascade is:

```python
trees = lab.experiment(trial, context="outer_0")
trees.review()
```

```text
Review of OPAQUE shallow trees, one diagnostic context: outer_0

  Architecture  four_stage
  Starts from   reference
  Changed       stage3.learning_rate = 0.01 (reference: ~0.006623), stage3.max_depth = 4 (reference: 5)

  Stage 1  reuse
  Stage 2  reuse
  Stage 3  refit in outer_0: weighting choice and model
  Stage 4  not part of one context
  Policy   not part of one context

  Mode            training: models are fitted
  Specification   35ea43fc62c729cea1123998fd5749ef53bd6b73b6839294cccb7b9194600974
  Destination     $HOME\cascade_experiments
  Already done    nothing
  To do now       3 steps: Stage 3 2, Scores 1
  Sealed parents  5: outer_0.mlp, outer_0.pool, outer_0.rf_crossfit, outer_0.rf_router and others
  Fits now        25 XGBoost fits
  Time            PR 47 recorded 109 s for these steps. stage3.max_depth can change that, and no such fit was ever
                  timed. One step runs at a time
  Environment     the recorded one

Their effective settings. A star marks a change from the reference

  Stage 3  weighting selected, n_estimators 1600, learning_rate* 0.01, max_depth* 4, min_child_weight ~7.062, subsample
           ~0.7975, colsample_bytree ~0.6596, reg_lambda ~0.004825, calibration_method isotonic, force_calibration
           false, ece_threshold 0.05, ece_bins 10, threshold_beta 2.0, threshold_low 0.1, threshold_high 0.9,
           threshold_steps 81

  - Fits start only with the code below. It stands for this specification, these fits and the results they read.
  - One context gives Stage 1 to 3 diagnostics. Passing its scores to the sealed Stage 4 would be a labelled diagnostic,
    because that Stage 4 was fitted on other scores.
  - The reproduction gate is read when the run starts, and its state stays with the results. Without a passed gate they
    are labelled diagnostics.
  - Development evidence only: earlier work has used these outer rows. A run reads no outer label. An evaluation does,
    and each one is counted.

Nothing was run. To start: run(confirm='3aace45e52ec')
```

*Fits now* counts every model that would be trained. The code in the last line stands for exactly this plan, and for the finished results it reuses. If a setting, the code or a package changes, or if another result takes the place of a reused one, it is worth nothing any more, and you have to look again. Without it, `run()` refuses:

```python
trees.run()
```

```text
Unconfirmed: this would make 25 XGBoost fits. Nothing was run. review() shows the plan and the code that confirms it
```

```python
# Fits models: 25 XGBoost fits
_ = trees.run(confirm="3f9a1c2b7d10")          # the code from your own review
```

```text
attempt 20261227-225118-9ab9d5
[1/3] outer_0.xgb_lock: started, 24 fits, 1.6 s in the small sealed run
[1/3] outer_0.xgb_lock: done in 5.3 s
[2/3] outer_0.xgb_producer: started, 1 fit, 0.3 s in the small sealed run
[2/3] outer_0.xgb_producer: done in 0.4 s
[3/3] outer_0.opaque.score_b0: started, 1.0 s in the small sealed run
[3/3] outer_0.opaque.score_b0: done in 0.6 s
attempt 20261227-225118-9ab9d5: completed
```

The same in the terminal:

```powershell
python -m cascade_workbench experiment review opaque --set stage3.max_depth=4 --set stage3.learning_rate=0.01 --context outer_0
```

```powershell
# Fits models: 25 XGBoost fits
python -m cascade_workbench experiment run opaque --set stage3.max_depth=4 --set stage3.learning_rate=0.01 --context outer_0 --confirm 3f9a1c2b7d10
```

### One stage at a time

Every stage can be run and looked at on its own, for example in separate cells of a notebook. Each stage that trains has its own code:

```python
trees.review(3).data["todo"]
```

```text
['outer_0.xgb_lock', 'outer_0.xgb_producer']
```

| To run | Write | Trains models |
|---|---|---|
| the tables of features | `run("features")` | no |
| Stage 1, 2 or 3 | `run(1, confirm=...)`, `run(2, ...)`, `run(3, ...)` | yes |
| the scores of the first three stages | `run("scores")` | no |
| Stage 4 | `run(4, confirm=...)` | yes |
| the policy and the final actions | `run("policy")` | no |
| everything that is left | `run(confirm=...)`, or `run()` if no stage that trains is left | see its review |

A stage that needs another one first says which. In the terminal it is `--stage 3`.

### Stop and go on

Press Ctrl+C, or the stop button of the notebook. Every finished step stays. The same `run` with the same code goes on from there, today or next week. In the terminal, repeat the same command.

The code stays good as long as the rest reads the results you reviewed, or results that runs with this code have made. If one of them was lost, or you ran a stage with another code in between, `run` names the result and asks for another look at `review()`.

The step that was running starts again from its beginning. Most steps take minutes. The cross-fit of the GLASS router takes about three hours.

If a step fails for a reason of its own, it is not tried again by itself. `review()` shows the reason:

* The cause is gone, for example a full disk: `review(retry=True)` gives the code, and `run(retry=True, confirm=...)` tries that step again. Everything that was finished stays. In the terminal it is `--retry`.
* No router meets its requirements: the same fit is refused again, so change the configuration.

`fresh=True` (`--fresh`) is something else. It starts a repeated attempt, which computes everything you ask for once more. If you interrupt that, go on *without* `fresh`.

### What happens during a run

The work is done by a new Python process with the registered execution settings, among them one thread and a fixed hash seed. Before it computes anything, it loads the configuration, the rows, the code and the packages itself, and stops if one of them is not what you confirmed. Nothing is replaced silently. If your notebook or terminal is closed or killed, the process notices it within seconds and ends too, and you can go on later. On Windows it needs `psutil` for that, which `requirements.txt` brings along with `ipykernel`. Without `psutil`, Ctrl+C and the stop button still end it. But after a closed window or a killed kernel it goes on until its last step is done, and `review()` warns you about that. End it in the Task Manager before you go on.

*Environment* in the review says whether Python, the packages and the solver of the rule search are those of the accepted run. Others are allowed, and then a fit can come out differently.

Two procedures read a clock: the rule search of GLASS has a time limit, and the class weights of XGBoost follow the faster fit where both options are equally good. So do not run other heavy work beside them. The review tells you if another experiment is running.

How long does it take? The review shows PR 47's recorded time for the same steps. Expect about as much on a similar machine, and more or less if you change a setting that makes models larger or smaller. One OPAQUE fold learned from the raw rows took PR 47 about two hours of computing, and one GLASS fold about eighteen.

## 10. Look at the results

```python
# Goes on from the run above
policy.result()
```

```text
Result of OPAQUE balanced, fold 0

  Standing  fixture. The rows are synthetic, so nothing here says anything about the cascades

          Rows  Positive  Negative  Abstain  Uncertain at Stage 2  Cuts of the policy
  fold 0  278   66        153       59       0                     negative ~0.3118, positive ~0.1183

  - Uncertain is a route of Stage 2, and abstain is a final action. One does not lead to the other.
  - Not evaluated. evaluate() scores it with the outer labels, and that is counted.
```

**Standing** says what the numbers may be used for:

| Standing | Meaning |
|---|---|
| fixture | Synthetic rows, as on this page |
| labelled diagnostic | A single context, or a run without a passed [reproduction gate](../cascade_workbench/README.md#the-reproduction-gate). Good for finding out what happens, not for a claim |
| accepted experimental evidence | A complete fold or all five, run while the gate had passed. Development evidence, and never a qualification |
| sealed result | The accepted reference itself, a design of PR 48, or a configuration for which PR 47 has every result already |

An experiment that is not finished is a labelled diagnostic too.

Look at one stage, or open what a step made:

```python
# Goes on from the run above
trees.stage(3)
```

```text
Stage 3 of OPAQUE shallow trees, outer_0

  Settings  changed: learning_rate = 0.01, max_depth = 4

  Step                  State  Fits        Time   Result
  outer_0.xgb_lock      done   24 XGBoost  5.3 s  choice balanced, because inconclusive support
  outer_0.xgb_producer  done   1 XGBoost   0.4 s  cut 0.27, calibration isotonic

  - Read a result with load("outer_0.xgb_lock"). It holds lock.
```

```python
# Goes on from the run above
model = trees.load("outer_0.xgb_producer")
model.cut, type(model).__name__
```

```text
(0.27, 'Stage3Producer')
```

`table(fold)` has one line for each row that the fold kept out, with what every stage said about it and the final action:

```python
# Goes on from the run above
policy.table(0)[["stage1_proba", "stage2_decision", "stage3_calibrated", "native_call", "action"]].head(4)
```

```text
      stage1_proba stage2_decision  stage3_calibrated  native_call  action
row
4633      0.168699           pass2           0.686567            1       1
3601      0.142594           pass1           0.033333            0       0
2332      0.142594           pass1           0.019417            0       0
5518      0.195757           pass1           0.019417            0       0
```

*uncertain* in `stage2_decision` is a route of the router. A final `action` of -1 is an abstention. One does not lead to the other.

**Measures need `evaluate`.** So far no label of the scored rows was read. `evaluate` reads them, and every use is counted ([chapter 12](#12-earlier-experiments-and-what-is-counted)). Decide on a configuration first and evaluate it afterwards. Choosing one by these numbers would turn the scored rows into training data:

```python
# Goes on from the run above
_ = policy.evaluate()
policy.compare()
```

```text
attempt 20261227-225126-d82885, continues 20261227-225117-39006a
outer labels: entered in the history as number 6
[1/1] evaluation: started
[1/1] evaluation: done in under 0.1 s
attempt 20261227-225126-d82885: completed
OPAQUE balanced compared with OPAQUE reference

  Setting                    Before    After            Needs
  policy.family              native    class_retention  no fit: other cuts
  policy.ordering            not used  margin           no fit: other cuts
  policy.positive_retention  not used  0.8              no fit: other cuts
  policy.negative_retention  not used  0.8              no fit: other cuts

Together: no fit, and other policy cuts. preview() gives the exact plan against the sealed run.

          Rows  Other action  From the earlier to this one
  fold 0  278   59            53 negative to abstain, 6 positive to abstain

  Outer rows, fold 0             reference  balanced  Difference
  Rows with a call               1.0000     0.7878    -0.2122
  Positive calls that are right  0.5000     0.5303    +0.0303
  Negative calls that are right  0.9320     0.9412    +0.0091
  Subscribers found, of all      0.7200     0.7000    -0.0200
  Calls that are right           0.8201     0.8174    -0.0028
  FP + 2 FN per call             0.2302     0.2237    -0.0065

  - Differences are shown as they are, without an interval, so none of them is a finding. They describe a finished
    choice. Choosing a configuration by them would use the outer rows for selection.
```

`compare()` sets it beside the reference: the settings, the actions row by row, and the measures. Rows, labels and folds have to be the same in both, and every row has to stand once and at the same place. Otherwise it refuses and says why. With another experiment in the brackets, it compares with that one. It names no winner.

[Chapter 15](#15-see-it-as-diagrams-figures-and-tables) shows the same results as figures.

```powershell
# Goes on from the run above
python -m cascade_workbench experiment result opaque:balanced --fold 0
python -m cascade_workbench experiment result opaque:balanced --fold 0 --stage policy
python -m cascade_workbench experiment evaluate opaque:balanced --fold 0
python -m cascade_workbench experiment compare opaque:balanced --fold 0
```

## 11. What is used again, and what is not

Results are used again whenever nothing they depend on has changed: settings, rows, code, packages, seeds and the results they were made from. That holds for the accepted results and for your own earlier attempts. Names and files do not matter.

The whole fold needs `outer_0` too, and that part is done already:

```python
# Goes on from the run above
whole = lab.experiment(trial, fold=0)
whole.review()
```

```text
Review of OPAQUE shallow trees, fold 0: its outer context and four pair contexts

  Architecture  four_stage
  Starts from   reference
  Changed       stage3.learning_rate = 0.01 (reference: ~0.006623), stage3.max_depth = 4 (reference: 5)

  Stage 1        reuse
  Stage 2        reuse
  Stage 3        refit in all 5 contexts: weighting choice and model
  Stage 4        refit in fold 0
  Policy         native full coverage. Nothing to lock
  Final actions  positive or negative. No row abstains

  Mode            training: models are fitted
  Specification   77e0ee64bce203eabfdd310fd674423dfe856cdd76fb88f453017f456a0ee273
  Destination     $HOME\cascade_experiments
  Already done    3 steps in attempt 20261227-225118-9ab9d5
  To do now       15 steps: Stage 3 8, Scores 4, Stage 4 2, Policy 1
  Sealed parents  20: pair_0_1.mlp, pair_0_1.pool, pair_0_1.rf_crossfit, pair_0_1.rf_router and others
  Fits now        100 XGBoost fits and 37 Stage 4 fits
  Time            The small sealed run recorded 12 s for these steps. stage3.max_depth can change that, and no such fit
                  was ever timed. One step runs at a time
  Environment     the recorded one

Their effective settings. A star marks a change from the reference

  Stage 3  weighting selected, n_estimators 1600, learning_rate* 0.01, max_depth* 4, min_child_weight ~7.062, subsample
           ~0.7975, colsample_bytree ~0.6596, reg_lambda ~0.004825, calibration_method isotonic, force_calibration
           false, ece_threshold 0.05, ece_bins 10, threshold_beta 2.0, threshold_low 0.1, threshold_high 0.9,
           threshold_steps 81
  Stage 4  proposals 12 parameter sets, class_cuts [0.1, 0.2, ~0.3333, 0.5]
  Policy   family native

  - Fits start only with the code below. It stands for this specification, these fits and the results they read.
  - One fold is a system result for that fold. A pooled result needs all five.
  - Policy: earlier results do not count here, because they are for another policy. Affected: 1 step
  - The rows are synthetic. Nothing here is a result.

Nothing was run. To start: run(confirm='e51a2f4e0783')
```

**Why does Stage 4 have to be fitted again when only XGBoost changed?** Because Stage 4 learns from the scores of the first three stages, and those are new. Ask for Stage 4 alone, and the review says what is missing:

```python
lab.experiment(trial, fold=0).review(4).data["notes"][0]
```

```text
'Stage 4 reads results of Scores that nobody has made yet: pair_0_1.opaque.score_b1, pair_0_2.opaque.score_b2, pair_0_3.opaque.score_b3 and pair_0_4.opaque.score_b4. Run Scores first, or everything with run()'
```

| You change | What is fitted again |
|---|---|
| the policy | nothing |
| Stage 4 | Stage 4 |
| Stage 3 | Stages 3 and 4 |
| Stage 2 | Stages 2, 3 and 4. Stage 1 does not read the router |
| Stage 1 | Stages 1, 3 and 4. The router does not read Stage 1 |

The [configuration reference](developer_configuration.md#what-a-change-leads-to) has the exact table, with the exceptions. When an earlier result of yours cannot be used, `review()` says why, for example *Stage 3: earlier results do not count here, because what they read differs*.

To compute something again although a result exists, use `again` for accepted results and `fresh=True` for your own. `again="scores"` scores the rows again with the accepted models and fits none of the Stages 1 to 3:

```python
lab.experiment(opaque, context="outer_0", again="scores").review().data["mode"]
```

```text
'inference'
```

After a refit of the reference, `agreement()` compares every stage with its accepted model: rows, scores, routes, cuts, choices and time. It is no reproduction gate, and one context says nothing about the whole cascade.

On the research machine the refit of OPAQUE's `outer_0` took 30 minutes and repeated every compared value ([record](../cascade_workbench/records/step3b_acceptance.json)). On Linux expect other values from Stage 3 on, because XGBoost draws other rows and features there with the same seed.

Without the accepted results, learn the reference once with `again="everything"` and use the same words for your changes. They then build on your own refit, by the same rules: a change of XGBoost still keeps Stages 1 and 2.

```powershell
python -m cascade_workbench experiment review opaque --context outer_0 --again everything
```

## 12. Earlier experiments, and what is counted

```python
# Goes on from the run above
lab.list()
```

```text
Attempts in $HOME\cascade_experiments, oldest first

  Attempt                 State      Fits        Time   Experiment
  20261227-225117-39006a  completed  none        0.4 s  OPAQUE balanced, fold 0
  20261227-225118-9ab9d5  completed  25 XGBoost  6.7 s  OPAQUE shallow trees, outer_0
  20261227-225126-d82885  completed  none        0.4 s  OPAQUE balanced, fold 0, Evaluation alone. Continues 39006a
```

`lab.open("...")` gives you an earlier experiment back, with its settings, and goes on where it stopped. The last characters of the name are enough. `lab.attempt("...")` shows one attempt in full: its settings, what ran, what was used again, how long it took, why it failed, and where its files are.

```powershell
# Goes on from the run above
python -m cascade_workbench experiment list
```

Five names appear in the records:

| Name | Changes when |
|---|---|
| Configuration | an effective setting changes. Its name and note do not count |
| Specification | the configuration, the part of the data, the rows, the code or a package changes. Not with the time, the folder, or whether you use Python, a notebook or the terminal |
| Execution | you start the same specification anew with `fresh=True` |
| Attempt | every time something runs, also when it goes on after an interruption |
| Receipt | the content of one stored result changes. It also names the results this one was made from |

```python
# Goes on from the run above
lab.counts()
```

```text
Counts in $HOME\cascade_experiments

                                          GLASS  OPAQUE
  Configurations                          none   2
  Executions                              none   2
    resumed                               none   none
  Attempts                                none   3
    completed                             none   3
    failed                                none   none
    interrupted                           none   none
    running                               none   none
    repeated                              none   none
  Fits made                               none   25 XGBoost
    in steps without a result             none   none
  Results reused                          none   1 from earlier attempts, 6 sealed
  Outer scorings                          none   1
  K, configurations scored on outer rows  none   1

  - This folder holds experiments on synthetic rows. Its counts say nothing about the cascades.
```

**K** is the number of configurations that were scored with the labels of the outer rows. The more you try, the more likely one of them looks good by chance, so K belongs beside every result you report. Scoring the same configuration twice adds an outer scoring and leaves K as it is. Looking at a stored result adds nothing. Whatever was scored stays counted, also if the result was bad or the scoring was interrupted, and there is no reset. A policy that finds no cut in any fold is refused before a label is read, so it is not scored.

*In steps without a result* are fits of steps that failed or were interrupted. They were made, so they count, and nothing of them is used.

The files of an attempt are in `attempts\<name>` in your folder: `configuration.json`, `worker.log`, and a folder `c3_<date>_<time>` with the records and, under `nodes`, one folder for each step. Read them as you like. If you change one, it is not used any more.

## 13. Read a refusal

A request that cannot be carried out is refused, and nothing is changed. The message names the setting, your value and the reason. All problems of a request come together:

```python
glass.override(stage1={"solver": "lbfgs"}, stage2={"pass2_min_precision": 0.25, "min_union_npv_pass1": 95, "random_state": 7})
```

```text
ConfigurationError: 4 problems:
  - stage1.solver = lbfgs: unsupported. Optimiser: written into sealed code, which offers no argument for it
  - stage2.pass2_min_precision = 0.25: GLASS Stage 2 has no such setting. Did you mean min_union_precision_pass2? describe(stage=2) lists them
  - stage2.min_union_npv_pass1 = 95: must be a number, above 0 and at most 1
  - stage2.random_state = 7: frozen. Seed of folds and forests: a registered scientific choice. Changing it needs its own registration
```

| The message says | It means | What to do |
|---|---|---|
| no such setting | The name is not known in this stage | Take the suggested name, or look at `describe(stage=...)` |
| must be a ... | Wrong type or outside the range | Use a value from the *Allowed* column |
| frozen | A registered scientific choice, or a value every fit learns for itself | Leave it. Changing it would be another experiment design |
| unsupported | The cascade's code has no way to change it, or the setting has no effect | `describe(stage=..., detail=True)` gives the reason |
| nothing reads it unless ... | Another setting switches it off | Set the other one as well |
| needs a value | Another setting switched it on | Give it a value in the same `override` |

Some settings only make sense together with another one. Alone, this one is refused:

```python
glass.override(policy={"positive_retention": 0.7})
```

```text
ConfigurationError: policy.positive_retention = 0.7: nothing reads it unless family is class_retention
```

With the policy family it belongs to, and the second share that family needs, it is accepted:

```python
glass.override(policy={"family": "class_retention", "positive_retention": 0.7, "negative_retention": 0.8})
```

```text
<WorkbenchConfig GLASS custom, four_stage, experiment, identity 57ce7a962559, from reference: policy.family=class_retention; policy.positive_retention=0.7; policy.negative_retention=0.8>
```

The rules are the same for every configuration, with and without a router. A value that a later change switches off is not kept: state it again when you switch it back on.

In Python, catch `ConfigurationError` from the same module. Its `problems` is the list of reasons. In the terminal, a refusal ends with exit code 1.

## 14. Special configurations

**Other requirements for the router.** A router is used only if it meets a contract, for example a lowest share of subscribers among the rows it flags. If you change one of these requirements, your configuration gets a contract of its own, and that one decides:

```python
loose = glass.override(stage2={"min_union_precision_pass2": 0.25}, name="looser router")
loose.preview(fold=0).data["stages"]["Router fits"]
```

```text
'accepted by a development contract with min_pass2_precision 0.25 instead of 0.3. The registered contract, pr37-stage2-primary 1.0.0, does not decide here'
```

A router that is accepted this way may miss the registered requirements. `loose.describe(stage=2)` shows both contracts side by side, and the [configuration reference](developer_configuration.md#stage-2-contracts) lists the settings that belong to them. After a run, `stage(2)` shows what each contract says about the same router.

The GLASS router is the slowest part of both cascades. Look at the time before you start one:

```python
round(lab.experiment(loose, context="outer_0").review().data["seconds"] / 3600, 1)      # hours that PR 47 recorded for these steps
```

```text
3.5
```

**Without a router.** Stage 2 is left out, every row counts as uncertain, and Stages 3 and 4 are fitted again:

```python
glass.bypass_stage2(name="no router").preview().data["stages"]
```

```text
{'Stage 1': 'reuse', 'Stage 2': 'not used. Every eligible row is marked uncertain', 'Stage 3': 'refit in all 15 contexts: interaction choice and model', 'Stage 4': 'refit in all 5 folds', 'Policy': 'native full coverage. Nothing to lock', 'Final actions': 'positive or negative. No row abstains'}
```

If you fix the choice of Stage 3 as well, that is another experiment, and it is labelled as one. Stage 3 then no longer depends on the router, so accepted models with the same choice are reused:

```python
glass.bypass_stage2().override(stage3={"interactions": "zero"}, name="no router, no pairs").preview().data["experiment"]
```

```text
{'name': 'stage2_bypass_with_fixed_stage3', 'stage3_choice': 'fixed by the configuration: zero'}
```

The [configuration reference](developer_configuration.md#leaving-out-the-router) compares the two.

**Designs from PR 48.** Seven selective designs with three stages were tested earlier. None qualified. They can be looked at and replayed, not changed. With the accepted results, `lab.experiment(WorkbenchConfig.preserved("R-1")).result()` lets the locks of a design decide its stored scores again, and shows the actions:

```python
WorkbenchConfig.preserved("R-1").describe()
```

```text
GLASS pr48.R-1

  Status         executed PR 48 design
  Architecture   pr48_design: a preserved PR 48 design. Its stored development results can be replayed, nothing more
  What it is     PR 48 R-1: three-stage selective policy (glass_arbiter)
  Lock           locked: scored diagnostic; not qualified
  Qualification  not qualified: inconclusive: no exact comparator (primary claim not assessable)
  Adoption       not adopted
  Identity       5416095f29f41cc196ef8c44c6e6e1674fc93ea38525025178f403fa6345be4d

  - Development evidence only. Being selectable is not being qualified or adopted.

Nothing in it can be changed. preview() says what may still be done with it.
```

**The historical cascade.** `WorkbenchConfig.profile("glass", "legacy")` shows the settings of the first published version. It is a record. Its features look ahead in time, so its results are never combined with the corrected ones.

```powershell
python -m cascade_workbench config describe glass --set stage2.min_union_precision_pass2=0.25 --stage 2
python -m cascade_workbench experiment review glass --set stage2.min_union_precision_pass2=0.25 --context outer_0
python -m cascade_workbench config preview glass --bypass-stage2
python -m cascade_workbench config preview glass --bypass-stage2 --set stage3.interactions=zero
python -m cascade_workbench config describe pr48.R-1
python -m cascade_workbench config compare glass glass:legacy
```

## 15. See it as diagrams, figures and tables

One module draws everything, in one style for both cascades:

```python
from cascade_workbench import presentation as show
```

Every function returns an *exhibit*: the numbers, what they are about, and usually a figure drawn from them. In a notebook, name it in the last line of a cell and you see the figure with its table. In a terminal you see the text, as on this page. `figure()` gives you the Matplotlib figure, and `save("name.png")` writes it. Nothing else writes a file.

**Looking is safe.** No function here fits a model, starts a run, reads a held-out row or scores an experiment with outer labels.

| You want to see | Function | From an arm's name | From an experiment |
|---|---|---|---|
| How the cascade is put together | `show.architecture` | yes | yes, also from a configuration |
| One stage in a few lines | `show.stage(..., 3)` | yes | yes |
| How well the scores rank | `show.ranking` | table | curves, for the accepted reference |
| Whether a probability holds | `show.calibration` | no | for the accepted reference |
| How a score is distributed | `show.scores` | no | yes |
| Where Stage 2 sends the rows | `show.routes` | yes | yes |
| How the router of a fold decides | `show.router` | no | yes |
| Native calls and final actions | `show.decisions` | yes | yes |
| What Stage 4 changes after Stage 3 | `show.changes` | yes | yes |
| What abstaining gives and costs | `show.risk_coverage` | yes | after `evaluate` |
| What a configuration changes | `show.settings` | no | yes, also from a configuration |
| Fits, time and memory | `show.cost` | yes | yes |
| One customer from the raw row to the action | `show.customer` | no | yes |

With `"glass"` or `"opaque"` you see the accepted reference over all five folds, as PR 47 recorded it. A fresh clone is enough for that. An experiment needs the accepted results or its own.

[Chapter 16](#16-work-in-the-opaque-notebook) runs the stages of OPAQUE one by one. Such a `run` has the rows, the features and the models at hand, so more can be shown. `e` is `run.evidence()`, its fresh rows:

| You want to see | Call |
|---|---|
| What the run stands on: rows, files, gate and standing | `show.status(run)` |
| From the source table to the rows that are scored | `show.population(run)` |
| What was known on each contact day | `show.history(run, 0)` |
| The forms in which the stages read a row, and every feature | `show.representations(run, 0)` |
| How features are distributed | `show.distributions(run)` |
| The network of Stage 1 and its training | `show.network(run, 0)` |
| Who is on which route | `show.route_profiles(run)` |
| What the fitting rows decided in Stage 3 or 4 | `show.choices(run, 3)` |
| The inputs of Stage 4 and where they come from | `show.meta_features(run)` |
| What each input adds, for one customer | `show.contributions(run, 3, row)` |
| The same as a mean over a fixed sample | `show.mean_contributions(run, 3)` |
| Every measure of the decisions with its counts | `show.tally(e)` |
| Uncertain, negative, positive, abstain, no final action | `show.states(e)` |
| One customer: what is known before the first stage | `show.customer_inputs(run, row)` |
| One customer in words | `show.in_words(run, row)` |
| One customer: what happened in the end | `show.outcome(run, row)` |
| One example for each way through the cascade | `show.examples(run, config)` |
| A new customer, from words to a raw row | `show.new_row(lab, {...})` |
| What the frozen cascade says about it | `show.inference(frozen, new, found)` |
| Steps, fits and accounts of the run | `show.spent(run)` |
| The one real refit that was accepted | `show.refit("opaque")` |

### How the cascade is put together

```python
show.architecture("opaque")
```

```text
OPAQUE: how the cascade is put together

  OPAQUE reference, every row takes this way.
  Numbers: drawn from the description of the implementation, and no model was opened.

  - Stages 1, 2 and 3 score every row, each from features of its own. No row leaves early, whatever its route. Dashed:
    read only while Stage 3 is fitted, to choose its class weights, on fitting rows and out of fold.
  - Uncertain is a route of Stage 2. Only the decision policy can make a row abstain.
```

The diagram is drawn from the code's own description of the cascade: solid arrows are read whenever a row is scored, and dashed ones only while Stage 3 is fitted. It follows your configuration, so `show.architecture(glass.bypass_stage2())` shows a cascade without a router. `.frame("flows")` lists the arrows.

### Inspect a stage

```python
show.stage("opaque", 3)
```

```text
OPAQUE, Stage 3: XGBoost

  OPAQUE reference, outer rows of all 5 folds, 32,033 rows, 3,697 subscribers.
  Numbers: read from stored results, and no model ran. Standing: sealed result.

  Purpose   A second score for every row, and a probability made from it
  Reads     13 features as of the contact day
  Settings  16, all as in the reference
  Cut       0.51 to 0.55, one for each fold
  Ranking   Average precision 0.4268, ROC AUC 0.7915
  Calls     5,583 positive, 40.8% of them right. 61.6% of all subscribers found

  - Diagnostics of one stage are no result of the cascade.
```

The summary stays short on purpose. The rest is in the same exhibit:

| You want | Ask for |
|---|---|
| The features by name, the fitting rows, how the cut was chosen, what was fitted | `.only("details")` |
| Every setting with its meaning | `.only("settings")` |
| Every step with its state, fits and time | `.only("steps")` |

### Routes, calls and actions

```python
show.routes("opaque")
```

```text
OPAQUE: where Stage 2 sends the rows

  OPAQUE reference, outer rows of all 5 folds, 32,033 rows, 3,697 subscribers.
  Numbers: read from stored results, and no model ran. Standing: sealed result.

Routes

  Route                   Rows    Of all rows  Subscribers  Subscribed  Of all subscribers
  Pass 1, leans negative  13,323  41.6%        541          4.1%        14.6%
  Pass 2, leans positive  7,516   23.5%        2,417        32.2%       65.4%
  Uncertain               11,194  34.9%        739          6.6%        20.0%

Measures of the router

  Measure                                      Value  Rows    Of      Which are
  Routed at all                                65.1%  20,839  32,033  all rows
  Pass 1: rows that are right (NPV)            95.9%  12,782  13,323  Pass 1 rows
  Pass 1: subscribers it catches (leakage)     14.6%  541     3,697   all subscribers
  Pass 2: rows that are right (precision)      32.2%  2,417   7,516   Pass 2 rows
  Pass 2: subscribers found, of those it sees  76.6%  2,417   3,156   subscribers not routed by Pass 1 (eligible after
                                                                      Pass 1 precedence)
  Pass 2: subscribers found, of all            65.4%  2,417   3,697   all subscribers
  Uncertain rows: subscriber rate              6.6%   739     11,194  uncertain rows

  - A route is evidence for Stage 4 and removes no row: every row is scored by Stages 3 and 4, whatever its route.
    Uncertain is a route of Stage 2, and abstain is a final action. One does not lead to the other.
```

Every share names what it is a share of. *Uncertain* is a route of Stage 2 and *abstain* a final action, and they have different colours in every figure. If counts do not add up, you get an error and no figure. If a pass took no row, its precision is undefined, and the exhibit says so.

```python
show.changes("opaque")
```

```text
OPAQUE: what Stage 4 changes after Stage 3

  OPAQUE reference, outer rows of all 5 folds, 32,033 rows, 3,697 subscribers.
  Numbers: read from stored results, and no model ran. Standing: sealed result.

Calls that Stage 4 changed

  Route                   Rows    Same call  Now positive  of them right  Now negative  of them right
  Pass 1, leans negative  13,323  13,322     0             0              1             1
  Pass 2, leans positive  7,516   7,412      44            5              60            50
  Uncertain               11,194  11,082     24            2              88            81

Measures

  Measure               Stage 3  Stage 4  Difference
  Precision at its cut  0.4082   0.4124   +0.0042
  Recall at its cut     0.6164   0.6137   -0.0027
  Average precision     0.4268   0.4166   -0.0102
  ROC AUC               0.7915   0.7848   -0.0067

Counts

           TP     FP     FN     TN      Positive calls
  Stage 3  2,279  3,304  1,418  25,032  5,583
  Stage 4  2,269  3,233  1,428  25,103  5,502
  Change   -10    -71    10     71      -81

  - Every stage is shown at its own cut. So a changed call can come from the cut alone and is no sign of more
    information. Average precision and ROC AUC do not depend on a cut. Shown as it is, without an interval, so no
    difference here is a finding.
```

Each stage has a cut of its own. A changed call can come from the cut alone, so this is no evidence that a stage adds or lacks information.

### Curves and calibration

These need the labels of the rows that the fold kept out. For the accepted reference the evaluation is on record, so they can be drawn:

```python
# Reads the accepted results. Fits nothing
accepted = show.read(lab.experiment(opaque, fold=0))
show.ranking(accepted).only("summary")
```

```text
OPAQUE: how the scores rank

  OPAQUE reference, outer rows of fold 0, 278 rows, 50 subscribers.
  Numbers: read from stored results, and no model ran. Standing: synthetic fixture, made-up rows.

  Score                ROC AUC  Average precision  Precision  Recall  Positive calls  Base rate
  Stage 1 probability  0.6575   0.2723             0.1799     1.0000  278             0.1799
  Stage 3 raw score    0.8521   0.6500             0.4333     0.7800  90              0.1799
  Stage 4 score        0.8344   0.6066             0.5000     0.7200  72              0.1799

  - Average precision is the step-wise sum over the curve, not a trapezoidal area. Precision, recall and the dots are
    the calls of a stage at its own cut.
```

For any other experiment, using the labels is an evaluation. Only `evaluate` does that, and it is counted ([chapter 12](#12-earlier-experiments-and-what-is-counted)). So a figure refuses:

```python
# Goes on from the run above
show.ranking(policy)
```

```text
PresentationError: A ranking needs the labels of the outer rows. The labels of these rows are not used here. For an experiment that is an evaluation, which evaluate() makes and counts. It stores measures and no curve.
```

What needs no label is still shown: routes, calls, actions, scores. After `evaluate`, `show.decisions` and `show.risk_coverage` also give the measures it stored.

A policy can fail to find a cut in a fold, for example if Stage 4 calls no fitting row positive. The rows of that fold then have a native call and *no final action*. `show.decisions` counts them apart, and `show.customer` ends with the native call and says why. This is no abstention: nothing was decided about these rows.

`show.read(x, folds=[0, 3])` looks at some folds of an experiment that has several. Name each fold once.

`show.calibration` accepts `"stage1"` and `"stage3"`, the two outputs that are probabilities. Raw scores, the Stage 4 score and margins rank rows and claim no probability, so it refuses them.

### How the router chose its cuts

```python
# Goes on from the run above
show.router(accepted).only("subscribers")
```

```text
OPAQUE: how the router of fold 0 decides

  OPAQUE reference, router of outer_0, on its fitting rows.
  Numbers: read from stored results, and no model ran. Standing: synthetic fixture, made-up rows.

Subscribers in the two bands

  Pass    Measure  Subscribers taken  Of   Which are                               Share  Asked for
  Pass 1  leakage  32                 219  all subscribers among the fitting rows  14.6%  at most 15.0%
  Pass 2  recall   188                219  all subscribers among the fitting rows  85.8%  no floor

  - Out-of-fold scores of the fitting rows. Right: did not subscribe in Pass 1, subscribed in Pass 2. Each cut takes the
    largest band that keeps its requirements, so what is reached here is optimistic for other rows.
  - Pass 2 has fitting rows of its own. Each was let through by a Pass 1 that was learned without its label, and not by
    the Pass 1 shown here. So these rows and the rows that Pass 1 takes need not add up to all fitting rows.
  - Leakage and recall are both shares of all subscribers among the fitting rows.
```

The two passes of the forest router have a cut each, chosen on fitting rows. Whose subscribers count for the recall of Pass 2 is a setting, `stage2.recall_denominator`, and the exhibit follows it: `global` counts all subscribers among the fitting rows, and `remainder` those among the rows that Pass 2 learned on. The leakage of Pass 1 is a share of all of them in both cases. `.only("populations")` shows the rows that each pass learned on. In the reference they need not add up to all fitting rows, and the exhibit says why.

### What abstaining gives and costs

```python
show.risk_coverage("opaque")
```

```text
OPAQUE: risk and coverage

  OPAQUE reference, outer rows of all 5 folds, 32,033 rows, 3,697 subscribers.
  Numbers: read from stored results, and no model ran. Standing: sealed result.

Operating points

  Operating point                Coverage  Selective risk  Calls that are right  Precision  NPV     Effective recall
  native calls, every row        100.0%    0.1901          0.8545                0.4124     0.9462  0.6137
  selective reference 0.80x0.70  73.4%     0.1789          0.8592                0.4517     0.9531  0.5375
  preset conservative            60.0%     0.1518          0.8855                0.5091     0.9557  0.4157
  preset balanced                83.2%     0.1741          0.8677                0.4517     0.9500  0.5375
  preset aggressive              91.3%     0.1796          0.8640                0.4368     0.9479  0.5669

  - Locked: cuts chosen on the fitting rows of each fold and applied once to its outer rows.
  - Selective risk is (FP + 2 FN) / rows with a call, by registration a count of errors and no cost. Effective recall
    counts every subscriber without a call as not found, so a low risk can come from answering few subscribers. The cuts
    of the folds are never averaged, and none of these policies has a cut for new customers. Shaded: a coverage below
    one half, which PR 47 registered as diagnostic only.
```

*Locked* points used cuts from the fitting rows. `exploratory=True` adds a curve whose cuts were chosen on the rows that are shown. It describes these rows, and nobody could use it as a policy.

### Compare configurations, and see what they take

```python
trial = opaque.override(stage3={"max_depth": 4}, name="shallow trees")
show.settings(trial)
```

```text
OPAQUE shallow trees: what changes and what follows

  OPAQUE shallow trees, compared with OPAQUE reference. Plan for the complete development evaluation: 15 contexts, 5
  folds.
  Numbers: read from the configurations and the plan, and nothing was run.

Changed settings

  Setting           Before  Now  Needs
  stage3.max_depth  5       4    refit of Stages 3 and 4

What follows

  Stage    What happens    Accepted results reused  Fits needed  PR 47's time for them
  Stage 1  reuse           15                       0            -
  Stage 2  reuse           30                       0            -
  Stage 3  refit           0                        375          22 min
  Stage 4  refit           0                        185          99 s
  Policy   native, no cut  0                        0            -

  - Refit and reuse are stated against the sealed run of PR 47. Expected time is unknown: stage3.max_depth can change
    how long a fit takes.
  - Fits start only after review() and run(confirm=...). This view authorizes none.
```

A second configuration in the brackets compares with that one. `fold=0` or `context="outer_0"` plans a part of the data, and `.only("all")` lists every effective setting.

```python
show.cost("opaque")
```

```text
OPAQUE: fits and time

  OPAQUE reference, learning the whole cascade from the raw rows.
  Numbers: read from stored records, and no model ran. Standing: sealed result.

By stage

  Step      Models                Fits planned  Recorded time  Peak memory, MB
  Features  none                  0             13 min         299
  Stage 1   1,665 neural network  1,665         2.7 h          299
  Stage 2   3,330 random forest   3,330         3.2 h          325
  Stage 3   375 XGBoost           375           22 min         299
  Scoring   none                  0             5 min          304
  Stage 4   185 Stage 4           185           99 s           -

What a complete refit of the reference takes

  Part of the data         Contexts  Fits   Recorded time  What it can show
  one context              1         358    29 min         diagnostics of Stages 1 to 3, and never a result of the
                                                           cascade
  one fold, five contexts  5         1,827  2.1 h          a development result for that fold
  all 15 contexts          15        5,555  6.5 h          a pooled development result

  - Recorded by PR 47 on Windows with one thread for each step. Nothing was fitted for this view.
  - Computing only. No cost of a wrong or a missing call is part of it.
```

**One context or one fold?** A stage is learned in one context. A result of the whole cascade needs the five contexts of a fold, because Stage 4 learns from rows that the earlier stages did not see. For an experiment, `show.cost(x)` puts planned and made fits, recorded and measured time side by side, also before it has run.

### Follow one customer

```python
# Goes on from the run above
row = int(accepted.frame["row"][0])
show.customer(accepted, row)
```

```text
OPAQUE, one customer: positive

  OPAQUE reference, row 4633, kept out by fold 0.
  Numbers: replay: stored models scored these rows again, and none was fitted. Standing: synthetic fixture, made-up
  rows.

  Step             What it gives  Value   Rule                             So
  Stage 1          probability    0.1687  positive at 0.05 or more         own call: positive
  Stage 2, Pass 1  forest score   0.8287  takes the row below ~0.4218      goes on to Pass 2
  Stage 2, Pass 2  forest score   0.6143  takes the row above -5e-324      leans positive
  Stage 3          raw score      0.8518  positive at ~0.43 or more        own call: positive
  Stage 3          probability    0.6866  read by Stage 4
  Stage 4          score          0.8478  positive at 0.5 or more          native call: positive
  Policy           no condition   -       every row keeps its native call  final action: positive

  - The mark under a scale is the cut of the step.
  - Policy: every row gets its native call. Uncertain is a route of Stage 2, and abstain is a final action. One does not
    lead to the other.
  - The forests, the network and the boosted trees are shown by what they read and give. No contribution of a single
    input is stated, because these models have no terms of their own that add up to the score.
```

The stored models score this row again, and the result has to agree with the stored scores. Otherwise nothing is shown. `.frame("features")` gives its features as of the contact day, and `outcome=True` adds what the customer did, where labels may be used. For GLASS there are also the exact terms of the EBM and of the formula, which add up to the score. The models of OPAQUE have no such terms of their own, so this exhibit shows their inputs and outputs and claims no contribution. For its boosted trees, [chapter 16](#choose-a-customer-and-see-what-each-input-added) divides the raw margin among the inputs by a named method.

Such an exhibit holds the raw row of a customer. Keep it, and any notebook that shows it, out of what you share.

### The numbers behind a figure

```python
routes = show.routes("opaque")
routes.frame("routes")[["route", "rows", "subscribers", "subscriber_rate"]]
```

```text
       route   rows  subscribers  subscriber_rate
0      pass1  13323          541         0.040606
1      pass2   7516         2417         0.321581
2  uncertain  11194          739         0.066018
```

`frame` gives you a copy at full precision, and rounding happens only in what is shown. `routes.tables` names all tables of an exhibit.

To check that two runs of a notebook agree, collect its exhibits and compare. Every number and every text has to be the same, with no tolerance. Times, attempt names, durations, paths and memory are kept apart as `metadata`:

```python
one, two = (show.collect([show.routes("opaque"), show.changes("opaque")]) for _ in range(2))
show.differences(one, two)
```

```text
[]
```

**How the numbers came about** is the second line of every exhibit. The words are those of the [roadmap](research_roadmap.md):

| Exhibits say | What happened | `review` calls it |
|---|---|---|
| read from stored results | No model ran | replay, inspection, features or evaluation |
| replay | The stored models scored the rows again. Nothing was fitted | inference |
| inference | A frozen cascade scored new raw rows, as in cell 10.9 of the notebook | nothing: no experiment does this |
| training | Fitted in this experiment | training |

## 16. Work in the OPAQUE notebook

[`opaque_cascade.ipynb`](../cascade_workbench/notebooks/opaque_cascade.ipynb) runs the corrected OPAQUE cascade from the raw rows to the final action, one stage at a time, with the models that are stored. *Run All* fits nothing. On the research machine it took five minutes and 1 GB of memory. Everything in it also works from Python, as this chapter shows.

### Open and run it

* **What it needs:** the accepted results ([chapter 9](#9-run-an-experiment)) and the recorded packages. `python -m cascade_workbench gate status` says whether this computer has already repeated the accepted results. If it has not, the notebook still runs, and cell 1.3 says so.
* **Open it** in VS Code, choose the `.venv` of the repository as its kernel, and use *Run All*.
* **Keep its outputs to yourself.** They hold rows of customers, so the notebook in Git has none. Save your copy beside it as `opaque_cascade_executed.ipynb`: Git ignores that name.

| You want to | Go to cell |
|---|---|
| choose the configuration, its folds and your folder for experiments | 1.2 |
| see whether files, gate and packages are as recorded | 1.3 |
| change a setting and see what follows from it | 3.5 to 3.7 |
| look at one stage and run it again | Sections 05 to 08 |
| check the whole run against the accepted results | 8.10 |
| see what each input added to a score | 7.8 and 8.9 on average, 10.4 and 10.5 for one customer |
| apply a decision policy | 9.1 |
| follow another customer | 10.1, then the cells after it |
| train a changed configuration | 11.2 to 11.4 |

A cell that reads something missing or outdated stops and names the cell to run first. After a change in cell 1.2, run it and everything below it again. No other cell reads `ACTIVE`, `ONLY` or `FOLDER`, so a line that was changed and not run changes nothing.

### The same from Python

```python
# Runs the stored models. Fits nothing
from cascade_workbench import replay
run = replay.Replay(lab.experiment(opaque, fold=0))      # without fold=0 all five folds
_ = run.open(), run.features()                           # rows and models, then the features as of each contact day
run.stage1()
```

```text
OPAQUE: Stage 1 computed, no fit

  OPAQUE reference, outer rows of fold 0, 668 rows.
  Numbers: replay: stored models scored these rows again, and none was fitted. Standing: synthetic fixture, made-up
  rows.

Against the stored result

  Fold  Rows  Fields  Values compared  Not bit-equal  Largest difference  Result
  0     668   2       1,336            0              0.0                 the same bits

  - Every value was made in this run, from the raw rows and the stored models. only("fields") lists the fields with
    their rules.
  - Not stored by PR 47, and so not compared: network.
```

Each call computes one step for every row of the chosen folds and compares it with the stored values. A value that breaks the registered rule stops the step with a `Mismatch`, and no stored value takes its place. The others follow in the same way, and `verify` makes the comparisons of the reproduction gate on this run:

```python
# Goes on from the stages above
_ = run.stage2(), run.stage3(), run.meta_features(), run.stage4()
run.verify()
```

```text
OPAQUE: does this run repeat the accepted cascade?

  OPAQUE reference, outer rows of fold 0, 668 rows.
  Numbers: replay: stored models scored these rows again, and none was fitted. Standing: synthetic fixture, made-up
  rows.

  Folds in which the single stages and PR 47's path in one call give the same bits  1 of 1
  Registered comparisons that hold on the values of this run                        3 of 3
  Values in them                                                                    95,772
  Largest difference in them                                                        2.22e-16
  Scores whose recorded ranking measures come out again                             4 of 4

  - The first line compares two ways of computing the same thing here, so nothing may differ. The others compare this
    run with what PR 47 stored, under the rules that the reproduction gate registered.
  - The gate is a run of its own. This neither replaces it nor changes its result.
  - only("comparisons") lists every comparison, and only("fields") every field.
```

### Look inside a stage, and run it again

| You want | Ask for |
|---|---|
| the raw rows of a fold | `run.rows(0)` |
| what a stage reads | `run.frame(3, 0)` |
| what a stage gave, with the values on the way | `run.output(3, 0)` |
| the stored models and their cuts | `run.models(0)`, `run.cuts(0)` |
| all rows with everything that was said about them | `run.table()` |
| any exhibit of chapter 15, made of these values | `show.stage(run.evidence(), 3)`, `show.ranking(run.evidence(), 1)` |

`run.stage3()` computes Stage 3 again. If it gives the same values, what follows from it stays valid. If it gives others, the next step refuses and names the call that puts it right.

**When a step fails**, for whatever reason, it has no result until it has been run again. Stage 4 and everything else that was made from it are refused with it. Neither the earlier values nor the stored ones stand in, while Stages 1 and 2 stay as they are. `run.failed` has the error, the values computed so far and their comparison. Under `earlier` it keeps what the step had given before, to compare with. The same holds for `run.open()` and for `run.verify()`: after a failed verification no exhibit calls the values a repeated result, and no curve gets labels.

A run belongs to one experiment. Another configuration, other folds or another folder need another run. If you run the experiment again while the notebook has it open, `run` notices and asks for `open()`.

### Choose a customer, and see what each input added

```python
# Goes on from the stages above
row = run.choose(0, route="uncertain")                   # the first one, in an order that depends on the ids alone
show.contributions(run, 4, row).only("inputs", "stages")  # without .only(...) also a figure, and the way to the call
```

```text
OPAQUE, Stage 4: how customer 9709 got a margin of -0.108

  OPAQUE reference, outer rows of fold 0, 668 rows.
  Numbers: replay: stored models scored these rows again, and none was fitted. Standing: synthetic fixture, made-up
  rows.

What each input adds

  Input           From     Its value  Adds to the margin
  stage2_proba    Stage 2  -          +0.2737
  stage3_proba    Stage 3  0.1116     -0.2553
  stage1_proba    Stage 1  0.2349     -0.1749
  stage2_abstain  Stage 2  1.0        +0
  stage2_pass1    Stage 2  0.0        +0
  stage2_pass2    Stage 2  0.0        +0

Added up by stage. The same total

  From     Adds to the margin
  Stage 1  -0.1749
  Stage 2  +0.2737
  Stage 3  -0.2553
  Bias     +0.0483

  - The parts add up to the raw margin, on the log-odds scale. They do not add up to a score or a probability, and they
    are no cause: they say how this model came to this number.
  - The four router inputs are one route in four forms. They cannot vary on their own, so how their effect is split
    among them says little, and their sum says more. No stage is judged by it.
```

The parts are XGBoost's own TreeSHAP values. Together with the bias they add up to the raw margin, and not to the score or a probability. They say how this model came to this number. They are no cause, and no proof that an input or a stage is needed: inputs that say the same share their effect, and the four router inputs are one route in four forms.

XGBoost adds in 32-bit numbers, so the parts and the margin meet only up to rounding. They are shown if they meet within a rule of the workbench. It is one of four things that are easily mixed up:

| Question | Answered by | Seen in |
|---|---|---|
| Do the parts meet the margin of the model? | **a rule for contributions**: the gap may be up to trees × 2⁻²⁴ × the sum of the sizes of the parts. It rests on trials with made-up rows and is no proven bound of the error | 7.8 and 8.9, *Accepted there* |
| How far apart are they here? | **the gap that was found**, a measurement of this run | 7.8 and 8.9, *Largest gap found* |
| Does this run repeat the accepted cascade? | **the registered tolerances** of the reproduction gate, field by field. Routes, calls and counts have none | every cell that runs a stage, and 8.10 |
| Do two clean runs agree? | **equality**, without any tolerance, also for the parts and the gaps | [the check of two runs](#check-that-it-is-reproducible) |

`show.contributions(run, 3, row)` does the same for the features of Stage 3, and `show.in_words(run, row)` tells the whole way in sentences. The network and the forests have no such parts, so their inputs, scores and cuts are shown.

### Change it, review it, train it

The cells of Section 11 are the steps of chapters 5, 8 and 9:

| Step | Cell | More |
|---|---|---|
| change a setting | 3.5: `TRIAL = run.config.override(...)` | [Chapter 5](#5-change-a-configuration) |
| see what has to learn again | 3.7: `TRIAL.preview(fold=FOLD)` | [Chapter 8](#8-preview-the-work) |
| review one stage and get its code | 11.2 | [Chapter 9](#9-run-an-experiment) |
| train this stage | 11.3: put the code between the quotes | |
| train the rest | 11.4, with a code of its own from another review | |
| go on after a stop | run the same cell again with the same code | [Stop and go on](#stop-and-go-on) |
| see the whole notebook with your cascade | 1.2, as the next heading says | |

Both training cells come with an empty code. *Run All* is refused there and fits nothing. Give `FOLDER` a folder of your own in 1.2 before you train, and run 1.2, 3.5, 11.1 and 11.2 again. Without one the results go to a temporary folder.

### From one fold to the whole notebook

The trial of Section 11 is an experiment on **one fold**. What cell 1.2 runs by default is the accepted reference on **all five**:

| | The trial, one fold | The default, five folds |
|---|---|---|
| Models | of this fold alone | of every fold |
| Rows | the outer rows of this fold, about a fifth of all | every development row, once |
| What it can say | a diagnostic of one fold, without a pooled result | the measures of each fold and of all together |
| Compared with | its own stored results, and PR 47's path in one call | the accepted results, by the registered comparisons |

When the trial is complete, change three lines of cell 1.2 and run everything from there on:

1. **`ACTIVE`**: the settings of the trial. `TRIAL.export(Path.home() / "shallow-trees.json")` saves them, and `WorkbenchConfig.load(Path.home() / "shallow-trees.json")` reads them again. The folder of the notebook is refused, because it holds code.
2. **`ONLY`**: the number of its fold. With `None`, all five folds of the experiment have to be run first. `lab.experiment(TRIAL).review()` shows what that takes.
3. **`FOLDER`**: the folder of the trial.

Nothing is fitted for that. A trial that is not complete is refused, and no model of the reference stands in for it. The cells with curves and counts of subscribers also need `evaluate()` of the trial, and then `curves.enter(trial)`. Both are counted.

**Curves of your own experiment.** `evaluate()` stores measures and no curves. A curve needs the outcome of every outer row once more, so this use is entered in the history too, as another outer scoring. K stays, because the configuration was scored already.

* **Only a finished evaluation allows it.** One that broke off or failed is in the history and stays counted, and it allows nothing. `evaluate()` goes on with it.
* **Only its rows have labels here.** Rows of other folds, rows without enough history and ids that are named twice are refused. A fold in which no cut met the policy is no part of an evaluation, so it has no curve either.
* **It is about the present results.** After they were made again, they need an evaluation of their own.

Here for the experiment of [chapter 10](#10-look-at-the-results):

```python
# Goes on from the run above
from cascade_workbench import curves
show.ranking(curves.evidence(policy), 4)                 # enters this use of the outcomes first
```

```text
OPAQUE: how the scores rank

  OPAQUE balanced, outer rows of fold 0, 278 rows, 50 subscribers.
  Numbers: read from stored results, and no model ran. Standing: synthetic fixture, made-up rows.

  Score          ROC AUC  Average precision  Precision  Recall  Positive calls  Base rate
  Stage 4 score  0.8344   0.6066             0.5000     0.7200  72              0.1799

  - Average precision is the step-wise sum over the curve, not a trapezoidal area. Precision, recall and the dots are
    the calls of a stage at its own cut.
```

### Check that it is reproducible

```powershell
python -m cascade_workbench.kernels opaque_cascade --folder $HOME\notebook_check
```

This runs the notebook twice, each time in a new Python process, and then compares every value: rows, features, scores, routes, actions, measures, contributions, every table and the data of every figure. No difference is tolerated. The two processes are set up differently on purpose, with other thread limits and another order of hashing. The last lines say whether the runs agree, and the exit code is 0 if they do. A finished run is used again as long as the notebook, the code, the packages and the gate result stay the same.

The pages are compared as well. On them only times of day, names of attempts, durations, paths and memory readings may be others, and each of them alone: a changed count beside a time is a difference. Every cell also has to show the figures and texts that the inventory of the notebook names for it, in their order. The bytes of a picture may differ, its data and its place may not.

| In the folder | What it is |
|---|---|
| `first`, `second` | One folder for each run: the executed notebook, every output with its values, and `run.json` with the state |
| `first\problem.txt` | Only if a run did not finish: the whole text of the error, or what is missing |
| `comparison.json` | What was compared, and where something differs |

**These files hold rows of customers. Keep them on your computer.** With `--outside FOLDER` the command also writes what may be shared: digests, counts, the outcome of every comparison, and a few tables of sums. After a failure it has the cell, the step, the fold, the kind of error, and how many values of which field differ. The message of an error is never part of it, because it can repeat a value of a customer.

Agreement of two runs and agreement with the accepted cascade are two questions. The first allows no difference. The second is answered by cell 8.10 and by the [reproduction gate](../cascade_workbench/README.md#the-reproduction-gate), under the tolerances that were registered.

### What the numbers may be used for

*Standing* on every exhibit says it:

| Standing | Means |
|---|---|
| sealed result, repeated here from the raw rows | The accepted cascade. Each step was compared with PR 47's stored values |
| accepted experimental evidence | An experiment of yours that ran under a passed gate. It qualifies nothing |
| labelled diagnostic | One context, an incomplete experiment, or one without a passed gate |
| synthetic fixture | Made-up rows. It shows that the code works, and nothing else |

All of it is about development rows that earlier work has used many times. None of it is a promise for new customers.

## 17. Troubleshooting

| Problem | Reason and remedy |
|---|---|
| `No module named cascade_workbench` | You are in another folder. Go to `prototype\bank_pipeline`. In a notebook elsewhere, add that folder to `sys.path` first |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Windows blocks scripts by default. Allow them in this window with `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| `No module named interpret`, `pulp` or another package | The virtual environment is not active, or not installed. See [Start](#1-start) |
| My change does not show up | `override` returns a new configuration. Keep it: `trial = opaque.override(...)` |
| *Asked for, and the same as in the reference* | Your value is the current one already. Nothing changes |
| *Switched off by a later change, and not kept* | A setting you changed later makes this one idle, so its value is gone. State it again if you need it |
| *Needs: refit of Stages 1, 3 and 4* for a small change | Later stages are fitted on what this stage gives them. The [table of consequences](developer_configuration.md#what-a-change-leads-to) shows every case |
| PowerShell splits my list | Quote the whole argument: `--set "stage4.class_cuts=[0.3, 0.5]"` |
| *exists already* when saving | Files are never replaced. Choose another name |
| *that folder holds records, artifacts or code* when saving | Save outside the repository |
| *Files: 25 missing* with `--check`, or *is missing* when a run starts | The accepted models are kept on the research machine, not in Git. Planning works without them. To use a copy, set `CASCADE_WORKBENCH_STORE` or pass `--store` |
| *was refused* when a run starts | An accepted file is not the registered one any more. Restore it from a backup. Nothing was run |
| *Gate: missing or incomplete* with `--check` | The [reproduction gate](../cascade_workbench/README.md#the-reproduction-gate) has not passed on this machine. Configuring and planning do not need it |
| *Standing: labelled diagnostic* because of the gate | The gate had not passed when the experiment ran, and a later pass does not change that. Run the gate, then the experiment anew with `fresh=True` |
| *is inside the repository*, *is inside an artifact store* | Experiments are kept elsewhere. Name a folder of your own |
| *is inside a backup or an evidence package* | A folder above holds the list of a package, together with the files it names. The message gives the folder and the list. Name a folder elsewhere |
| *does not confirm this run* | Something changed since your review: a setting, the code, a package or a result to be used again. Look at `review()` again |
| *reads results of ... that nobody has made yet* | An earlier stage changed or never ran. Run the stage it names, or everything with `run()` |
| *earlier results do not count here, because ...* | The reason follows. The steps are made again, and nothing is wrong |
| *failed before. It is not tried again on its own* | The step failed for a reason of its own, which the message gives. Change the configuration, or use `fresh=True` |
| *runs this experiment now* | Another window or notebook is at it. Wait, or start a repeated one with `fresh=True` |
| *the worker runs in another environment* | A package was installed or changed since the plan was made. Restart the notebook kernel and look at `review()` again |
| *the worker ended with code ... and gave no reason* | The process was killed, for example by a full memory. `worker.log` in the folder of the attempt has its last words. `run` goes on from the last finished step |
| *a sealed record or registration does not authenticate* | A tracked research record was changed. `git status` shows which one. Restore it |
| `plt.show()` shows nothing in a notebook | Loading a cascade switches Matplotlib to a mode without a display. Run `%matplotlib inline` again after that cell. The figures of [chapter 15](#15-see-it-as-diagrams-figures-and-tables) do not depend on it |
| *needs the labels of the outer rows* | Curves and calibration exist for the accepted reference. For your own experiment, `evaluate()` stores the measures, and after it `curves.evidence(x)` allows [curves](#from-one-fold-to-the-whole-notebook) |
| *is entered in the history and has no valid result* | The evaluation broke off or failed. `evaluate()` goes on with it, and after a failure `evaluate(retry=True)`. It is not counted again |
| *were not evaluated, so they have no label here* | You asked for rows that no evaluation of this experiment has scored. The message counts them by the reason |
| *reads Stage 2, and this run has none yet* | The cells ran in another order. Run the one that the message names, and what follows it |
| *has no valid result: its last run ended with* ... | This step failed when it was run last, so neither it nor what hangs on it counts. `run.failed` says why. Run it again |
| *somebody has changed it*, *was made from other values* | A value of this run was changed or is older than what it was made from. Run the named step again |
| *not complete* in cell 12.3 | An output was not made, or a step failed or gave other values after it was made. `keep.missing()` names it with the reason. Run its cell again |
| *are no scored rows of fold* ... | `FOLD` was changed, and the rows are still those of the fold before. Run cell 4.3 again |
| *that are no longer its present ones* | The experiment was run again while the notebook had it open. Run cell 4.1 and what follows it |
| *does not repeat the stored result* | A step gave other values than PR 47 stored. `run.failed` has them, with the comparison. Look at `gate status`: the models, the code or the packages are not those of the accepted run |
| *Its calls would come from other models* | This configuration differs from the one of the run in a stage, and not only in its policy. Set it in cell 1.2, and run that cell and what follows it |
| *has no complete set of models* | The configuration in cell 1.2 is an experiment that has not finished, or not in all folds. `review()` shows what is left. If a fold is complete, the message names it: set `ONLY` to it |
| *PR 47 has locked no cut for this policy* | A policy needs cuts that were chosen on fitting rows. An experiment with this policy chooses them without a fit |
| *the table ... has the columns ...*, *is not in the inventory of ...* | You changed what a cell of the notebook keeps. `keep` allows only what `opaque_cascade.outputs.json` lists. In your own copy, look at the exhibit without `keep` |
| *and the inventory has* ..., *is kept and not shown as it is* | A cell shows another figure or text than the inventory says, or one too few. `problem.txt` names the cell |
| *The two runs do NOT agree* | `comparison.json` names every output that differs, with the tables, columns and folds, and every cell that shows something else. Two runs on one computer have to agree bit by bit, so this is a real finding |
| *made from other registrations* or *written for schema ...* when loading | The file belongs to another version of the repository. Make the configuration again from its changes, which are listed under `steps` |

## 18. Words used here

| Word | Meaning |
|---|---|
| Arm | One of the two cascades, GLASS or OPAQUE |
| Stage | One of the four models of a cascade. Each reads the results of earlier ones |
| Router | Stage 2. It sends clear cases to a decision and leaves the others *uncertain* |
| Abstain | The final action for a row that gets no call. Only the policy makes a row abstain |
| Contract | The requirements a router has to meet before it is used. The registered one belongs to the reference |
| Policy | The rule that decides which Stage 4 calls are issued |
| Fitting rows | The rows a model or a cut may learn from |
| Fold, context | A fold is one of five parts of the data that is kept for scoring. A context is one training subset. A complete fold needs five contexts |
| Reference | The accepted cascade of PR 47. Everything is compared with it |
| Sealed | Protected by a recorded digest. Sealed results are read and never changed |
| Refit | Training a stage again |
| Gate | The check that the accepted results can be made again on this machine |
| Store | The folder with the accepted results. It is only read |
| Experiment | A configuration on a part of the data |
| Attempt | One run of an experiment, with a folder and records of its own |
| Step | The smallest piece of work with a stored result, such as the Stage 1 model of one context |
| Outer rows | The rows a fold keeps out. For an experiment, their labels are read by `evaluate`, and after it by `curves`. Both are counted |
| Replay | Stored models score development rows again. Nothing is fitted |
| Raw margin | What a boosted model adds up, on the log-odds scale, before it makes a score of it |
| Contribution | What one input adds to the raw margin of one row, by TreeSHAP. It explains the model and no customer |
| K | How many configurations were scored with those labels |
| Exhibit | What a function of chapter 15 returns: numbers, their description, and a figure drawn from them |

---

**Maintaining this page.** The examples are run by the tests, and their outputs are compared with this page. After a change, run `python -m cascade_workbench.tests.examples --write` and read the difference before you commit it. That fits nothing: an example whose first line says *Fits models*, *Reads the accepted results* or *Goes on from the run above* is left out. With `--small` added, these run too, on synthetic rows with small models, which takes some minutes. The examples of [chapter 16](#16-work-in-the-opaque-notebook) that run the stages need `--stages` and a whole accepted run of made-up rows, which takes about ten minutes to make. New functions for developers are added here in the same commit, and nothing is described before it works.
