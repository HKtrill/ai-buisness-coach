# Developer Guide

How to use the cascade research environment, step by step. You need no knowledge of the project's history. The [configuration reference](developer_configuration.md) explains every single setting; this page shows how to work with them.

**What works today:** choose a cascade, look at its settings, change them, compare, save, see what a change would cost, run it stage by stage in a folder of your own, look at the results as text, diagrams and figures, and go through a whole cascade in a notebook, [OPAQUE](#16-work-in-the-opaque-notebook) or [GLASS](#17-work-in-the-glass-notebook). The rules of GLASS have [a workshop of their own](#18-work-on-the-rules-of-glass). This guide grows with the environment, and it shows only what works.

**Nothing is trained by accident.** Only two calls in this guide do any work: `run` and `evaluate`. A `run` that would train a model or start a solver first needs a code, and you get the code by looking at the plan. Examples that train something say so in their first line.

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
17. [Work in the GLASS notebook](#17-work-in-the-glass-notebook)
18. [Work on the rules of GLASS](#18-work-on-the-rules-of-glass)
19. [Troubleshooting](#19-troubleshooting)
20. [Words used here](#20-words-used-here)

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

[Chapter 16](#16-work-in-the-opaque-notebook) runs the stages of a cascade one by one. Such a `run` has the rows, the features and the models at hand, so more can be shown. `e` is `run.evidence()`, its fresh rows:

| You want to see | Call |
|---|---|
| What the run stands on: rows, files, gate and standing | `show.status(run)` |
| From the source table to the rows that are scored | `show.population(run)` |
| What was known on each contact day | `show.history(run, 0)` |
| The forms in which the stages read a row, and every feature | `show.representations(run, 0)` |
| How features are distributed | `show.distributions(run)` |
| The network of Stage 1 and its training, OPAQUE | `show.network(run, 0)` |
| Who is on which route | `show.route_profiles(run)` |
| What the fitting rows decided in Stage 3 or 4 | `show.choices(run, 3)` |
| The inputs of Stage 4 and where they come from, OPAQUE | `show.meta_features(run)` |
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
| The real OPAQUE context accepted in Step 3B | `show.refit("opaque")` |

The models of GLASS can be taken apart, so a `run` of GLASS has some more ([chapter 17](#17-work-in-the-glass-notebook)):

| You want to see | Call |
|---|---|
| The coefficients, the intercept, the map and the cut of Stage 1 | `show.regression(run, 0)` |
| The rules of Stage 2 on the rows they were chosen on, with their requirements | `show.rulebook(run, 0)` |
| The same rules on the rows they have not seen | `show.rules_outer(run, 0)` |
| The rules of all folds beside each other | `show.rule_sets(run)` |
| What the solver has proved about the choice of the rules | `show.searches(run)` |
| What PR 47 had to recover in Stage 2, also without a run | `show.recovery()` |
| How large the terms of the EBM are | `show.importance(run)` |
| The curves and surfaces that the EBM has learned | `show.shapes(run, 0)` |
| The cuts and weights of the formula, and what it reads | `show.formula(run, 0)` |
| Every combination of votes and what came of it | `show.ballots(run)` |
| Whom the native call overrules | `show.overruled(run)` |
| What happens at a margin of 0 | `show.boundary(run)` |
| Every rule for one customer | `show.fired(run, row)` |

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

The stored models score this row again, and the result has to agree with the stored scores. Otherwise nothing is shown. `.frame("features")` gives its features as of the contact day, and `outcome=True` adds what the customer did, where labels may be used. For GLASS there are also the exact terms of the EBM and of the formula, which add up to the score ([chapter 17](#take-one-decision-apart)). The models of OPAQUE have no such terms of their own, so this exhibit shows their inputs and outputs and claims no contribution. For its boosted trees, [chapter 16](#choose-a-customer-and-see-what-each-input-added) divides the raw margin among the inputs by a named method.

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

## 17. Work in the GLASS notebook

[`glass_cascade.ipynb`](../cascade_workbench/notebooks/glass_cascade.ipynb) does the same for GLASS, in the same twelve sections. *Run All* fits nothing and searches for no rules. [Chapter 16](#16-work-in-the-opaque-notebook) holds for it too: how to open it, what a failed step means, how a finished trial becomes the configuration of the whole notebook, and how two clean kernels are compared (`python -m cascade_workbench.kernels glass_cascade --folder ...`). This chapter has what is different. The models of GLASS can be taken apart, and its rules come from a solver.

| You want to | Go to cell |
|---|---|
| choose the configuration, its folds and your folder | 1.2 |
| see the coefficients of Stage 1, and its terms | 5.1 and 5.8 |
| read the rules, and see what they reached where they were chosen | 6.1 |
| know whether the rules are the best ones | 6.2 |
| know what was special about PR 47's run | 6.3 |
| see how the rules do on rows they have not seen | 6.8 |
| see the learned curves of Stage 3 | 7.7 |
| see the votes of Stage 4, and whom they overrule | 8.2, 8.6 and 8.8 |
| check the whole run against the accepted results | 8.12 |
| take the decision about one customer apart | 10.1 to 10.8 |
| train a changed configuration | 11.2 to 11.4 |
| see what a change of the rules would take | 11.8 |

### The stages from Python

```python
# Runs the stored models of GLASS. Fits nothing
from cascade_workbench import replay
clear = replay.Replay(lab.experiment(glass, fold=0))     # without fold=0 all five folds
_ = clear.open(), clear.features(), clear.stage1(), clear.stage2(), clear.stage3()
clear.votes()                                            # where OPAQUE has meta_features()
```

```text
GLASS: the votes of Stage 4 computed, no fit

  GLASS reference, outer rows of fold 0, 310 rows.
  Numbers: replay: stored models scored these rows again, and none was fitted. Standing: synthetic fixture, made-up
  rows.

The votes

  Fold  Rows  Stage 1 votes yes  Stage 3 votes yes  Router votes yes  Router has a vote  Router has none
  0     310   163                78                 77                261                49

  - Every vote was made in this run, from the outputs of Stages 1 to 3 and the cuts and weights of the formula. PR 47
    did not store the single votes. So the next step compares: the sealed formula has to give each vote the part that is
    shown here for it.
  - The router of fold 0. Its rules are proved optimal, in all 14 solver phases.
```

Stage 4 of GLASS is a vote of three: Stage 1, Stage 3 and the router. `votes()` makes them from the outputs of the stages, and `stage4()` puts these outputs through the sealed formula, which has to give each vote the same part. Then the whole run can be checked:

```python
# Goes on from the stages of GLASS
_ = clear.stage4()
clear.verify()
```

```text
GLASS: does this run repeat the accepted cascade?

  GLASS reference, outer rows of fold 0, 310 rows.
  Numbers: replay: stored models scored these rows again, and none was fitted. Standing: synthetic fixture, made-up
  rows.

  Folds in which the single stages and PR 47's path in one call give the same bits  1 of 1
  Registered comparisons that hold on the values of this run                        4 of 4
  Values in them                                                                    49,844
  Largest difference in them                                                        4.44e-16
  Scores whose recorded ranking measures come out again                             4 of 4

  - The first line compares two ways of computing the same thing here, so nothing may differ. The others compare this
    run with what PR 47 stored, under the rules that the reproduction gate registered.
  - The gate is a run of its own. This neither replaces it nor changes its result.
  - only("comparisons") lists every comparison, and only("fields") every field.
```

Beside the comparisons that OPAQUE has, the terms of Stages 1 and 3 are rebuilt for every row by the function that PR 48 registered for them, and compared with the sealed scores.

### Read the rules

A rule names one to three yes-or-no bins and says what each has to be. The second table has the limits of these bins. All conditions of a rule have to hold, in whatever order you read them. The rules are tried one after another, and the first one that matches takes the row: those of Pass 1 lean negative, those of Pass 2 positive. A row that no rule matches is *uncertain*.

```python
# Goes on from the stages of GLASS
show.rulebook(clear, 0).only("rules", "bins", "passes")  # without .only(...) also a figure, and what the solver has proved
```

```text
GLASS, Stage 2: the rules of fold 0 where they were chosen

  GLASS reference, router of outer_0, on its fitting rows.
  Numbers: read from stored results, and no model ran. Standing: synthetic fixture, made-up rows.

The rules, in the order in which they are tried

  Rule  Pass    Matches where                              Leans     Matches  Of its rows  Takes  Alone  Subscribers matched  Of all of them  Right  Rule needs
  1     Pass 1  behav_cold = 1 and campaign_heavy = 0      negative  331      27.8%        331    331    4                    3.4%            98.8%  95.0%
  2     Pass 1  behav_hot = 0 and campaign_heavy = 1       negative  269      22.6%        269    269    3                    2.6%            98.9%  95.0%
  3     Pass 1  behav_baseline = 1 and campaign_heavy = 0  negative  147      12.4%        147    147    6                    5.2%            95.9%  95.0%
  4     Pass 2  behav_hot = 1 and campaign_heavy = 0       positive  244      55.7%        244    125    80                   69.0%           32.8%  20.0%
  5     Pass 2  behav_baseline = 0 and campaign_fresh = 1  positive  162      37.0%        43     43     57                   49.1%           35.2%  20.0%

The bins in these rules

  Bin             Is 1 for                                         The feature says
  behav_cold      behavioral_favorability up to 0.3                weighted share of five good signs: mobile phone, a
                                                                   good month, an earlier contact, no default, age 50 or
                                                                   more
  behav_baseline  behavioral_favorability above 0.3 and up to 0.4
  behav_hot       behavioral_favorability above 0.5
  campaign_fresh  campaign up to 2                                 contacts in this campaign, this one included
  campaign_heavy  campaign above 5

The two passes

  Pass    Chosen on                           Rows   Subscribers  Taken together  Of its rows  By two rules or more  Right  Of its subscribers  Of all subscribers  Asked of the pass
  Pass 1  all fitting rows                    1,190  116          747             62.8%        0                     98.3%  11.2%               11.2%               right in 95% or more, 125 rows
                                                                                                                                                                    or more, 17 subscribers at
                                                                                                                                                                    most
  Pass 2  rows that an inner Pass 1 has left  438    101          287             65.5%        119                   30.3%  86.1%               75.0%               right in 30% or more, 75 rows
                                                                                                                                                                    or more

  - Its rules are proved optimal, in all 14 solver phases.
  - The first rule that matches takes the row, and Pass 2 is asked only about rows that Pass 1 leaves. A row that no
    rule matches is uncertain. The conditions of a rule have no order. They are sorted here.
  - Matches: rows on which all conditions hold. Takes: rows that no earlier rule of the pass matches. Alone: rows that
    no other rule of the pass matches. Only what the rules take adds up. Right: did not subscribe in Pass 1 (NPV),
    subscribed in Pass 2 (precision).
  - The share of all subscribers that a rule or a pass has is leakage in Pass 1, and recall in Pass 2. The requirements
    count it against all fitting subscribers, in both passes.
  - Pass 2 has fitting rows of its own. Each was let through by a Pass 1 that was learned without its label, and not by
    the Pass 1 shown here. So these rows and the rows that Pass 1 takes need not add up to all fitting rows.
  - These rows chose the rules, so what is reached here is optimistic for other rows.
```

| Column | Counts |
|---|---|
| Matches | every row on which the rule holds. Rules overlap, so these do not add up |
| Takes | the rows that no earlier rule of the pass has. These add up |
| Alone | the rows that no other rule of the pass matches: what would be lost without it |
| Right | the share that did not subscribe (Pass 1, its NPV) or did (Pass 2, its precision), of the rows that match |
| Of all of them | the share of all fitting subscribers that match: leakage in Pass 1, recall in Pass 2 |

**Three groups of rows, and they never mix.** Pass 1 was chosen on all fitting rows. Pass 2 was chosen on rows that some Pass 1 had left without knowing their labels. `rulebook` is about these two, and it is optimistic, because these rows chose the rules. `rules_outer` is about the rows that the fold kept out.

**Which rows Pass 2 was chosen on** is read in one place, `cascade_workbench.rulebook.pass2_population`, and it is never assumed. PR 37 knows two populations: `oof_remainder`, the registered one, and `full`, where both passes learn on all fitting rows. The configuration, the router, the report of the fit and its evidence have to name the same one. For rows of its own the record has one truth value for each fitting row, and its length, its counts, its shares and the row numbers have to agree.

| It says | It means |
|---|---|
| *rows that an inner Pass 1 has left*, *all fitting rows* | The record names them, and everything that is stored about them agrees |
| *not recorded* | No record says which rows they were. The rules of Pass 2 are listed, and nothing is counted on rows that somebody would have to guess |
| `EvidenceError` | The record contradicts itself, its settings or its rows. `run.open()` stops, so no later step uses this router |

`run.rules(0)` gives the rules as data, with their conditions in one fixed order. `show.rule_sets(run)` has a digest of the rules of every fold: two routers with the same digest have the same rules.

### Are they the best rules?

An integer programme chooses the rules, with two objectives one after the other: take as many rows as the requirements allow (**most rows**), and among the sets that take as many, one with little overlap and good rules (**best among equal sets**). The solver gets 300 seconds for each. Every view of the router says how both ended, also the summary of Stage 2 and the view of a customer.

| It says | It means |
|---|---|
| *proved optimal* | Both objectives have a proof: no allowed set is better, among the candidate rules and on the fitting rows |
| *stopped at the time limit with 5,899 rows, and at most 6,352 are possible (7.1% open, solver gap 7.7%)* | The rules are allowed. Between them and the bound of the solver a better set may lie, or none |
| *is proved to take the most rows. The choice among sets that take as many is not proved (solver gap 90.6%)* | The first objective has a proof, the second has none. Nothing is open, and still nobody may call these rules the best |
| *no gap recorded* | The solver stated none, for example because it had no set in time. None is estimated |
| *was accepted because it was repeated and gave the same rules* | The search can be repeated. It proves no optimum |
| *not recorded* | Nobody can say |

**Two measures, and they are not the same.** *Open* is (bound − rows) / bound. It belongs to the first objective alone, and it is 0 where that one is proved. The *solver gap* is what the solver states for each objective: the distance to the bound, divided by the objective. For the first one that is a little more than the open share. In the second one it is about overlap and quality, so 90% there does not mean that 90% of the rows could be won.

**Where only the seal of PR 47 speaks**, for instance in a clone without the models, there is one largest gap for each router. The seal does not say to which objective it belongs, and the workbench says so.

**In the accepted run no router of the five folds is proved optimal.** So write *the rules of the reference*, and not *the best rules*.

### What PR 47 had to recover

Four rule searches of PR 47's authoritative run had stopped. A registered supplement completed them:

```python
show.recovery().only("stopped", "folds")
```

```text
GLASS, Stage 2: what PR 47 had to recover

  GLASS reference, Stage 2 of PR 47's authoritative run.
  Numbers: read from stored results, and no model ran. Standing: a registered exception of that run, and no result.

What had stopped

  Fit                      Why it stopped                                                                                                            Rule for it  How it ended                                                                             Without a proof
  outer_1.glass_router     Pass 2 ended at the time limit, and the same fit once more gave other rules: 5,899 rows and 5,871, both within 7.6% of    R1           The new fit repeated itself, so it was accepted by the ordinary rule. R1 was not needed  4 of 28 solver phases, solver
                           the bound                                                                                                                                                                                                                       gap up to 25.1%, its phase not
                                                                                                                                                                                                                                                           recorded
  pair_1_2.glass_crossfit  In fold 0 of its cross-fit an inner Pass 1 is impossible, and that is proved: 95% right are required, and the best rule   R2           R2 used in fold 0. The other 4 folds accepted by the ordinary rule                       18 of 138 solver phases,
                           has 94.90%                                                                                                                                                                                                                      solver gap up to 82.1%, its
                                                                                                                                                                                                                                                           phase not recorded
  pair_1_3.glass_crossfit  In fold 3 of its cross-fit an inner Pass 1 is impossible, and that is proved: 95% right are required, and the best rule   R2           R2 used in fold 3. The other 4 folds accepted by the ordinary rule                       14 of 138 solver phases,
                           has 94.91%                                                                                                                                                                                                                      solver gap up to 86.6%, its
                                                                                                                                                                                                                                                           phase not recorded
  pair_1_4.glass_crossfit  In fold 0 of its cross-fit an inner Pass 1 is impossible, and that is proved: 95% right are required, and the best rule   R2           R2 used in fold 0. The other 4 folds accepted by the ordinary rule                       18 of 138 solver phases,
                           has 94.92%                                                                                                                                                                                                                      solver gap up to 81.4%, its
                                                                                                                                                                                                                                                           phase not recorded

Which folds it reaches

  Fold  Its own router   Stage 4 learned from recovered scores of
  0     as first fitted  none
  1     made again       block 2, block 3 and block 4
  2     as first fitted  block 1
  3     as first fitted  block 1
  4     as first fitted  block 1

  - Reading it: a recovered fit is a new fit under the same requirements. Its rules are used like any others, and their
    status says that no optimum was proved. Where a Pass 1 takes no row, more rows go to Pass 2. That happened in cross-
    fits only, whose routes help to choose the design of Stage 3.
  - Repeating it: these rules belong to that run. The workbench does not use them. With the registered settings a new
    fit of the three cross-fits stops again, because it is proved that no allowed Pass 1 exists there. The router of
    outer_1 can stop or not: its search reads a clock.
  - Registered as pr47-step3b-recovery 1.0.3, 91b29d7961d5a9ef.
```

`show.recovery()` has the two rules in full, and what they left alone. For your own work, this counts:

- **The supplement belongs to that run.** The workbench does not use it. With the registered settings the three cross-fits stop again, because it is proved that no allowed Pass 1 exists there.
- **You are told before you confirm.** If your plan runs one of these searches again, `preview` and `review` name it, say why it stopped, and say what will happen here. The code of a review comes after that.
- **Fold 0 has none of them.** Folds 1 to 4 have.

### Look at the terms

| Stage | Adds up | In | To |
|---|---|---|---|
| 1 | the intercept, and coefficient × scaled feature for each of 3 features | log-odds | the linear predictor. A sigmoid map makes the probability of it |
| 3 | the intercept, and the value on the curve of each of 13 features, with a surface for each pair if the design has any | log-odds | the log-odds of the raw score. An isotonic map makes the probability |
| 4 | weight × confidence for each vote, plus for yes and minus for no | units of the margin | the margin. Above 0 the call is positive, and at 0 it is negative |

These are numbers of the models themselves, so they are exact. No method of attribution is used, as OPAQUE needs one. `run.terms(3, 0)` has them for all rows of a fold, and `run.explain(3, 0, rows)` for some, with the intercept, the total and the checks. A sum that misses the score of the model by more than 1e-9 is an error, and then nothing is shown. That limit is the one PR 48 registered for these terms.

Terms of Stages 1 and 3 do not add up to a probability. And no term is a cause: it says how the model came to its number.

**How much a feature matters** has two answers. `show.importance` gives the mean size of a term over all customers, and `show.shapes` what the model has learned for every value. `show.contributions` gives the term of one customer. A large term moves many scores. Whether the model would be worse without it is another question.

### Take one decision apart

```python
# Goes on from the stages of GLASS
row = clear.choose(0, route="pass2")                     # the first one, in an order that depends on the ids alone
show.contributions(clear, 4, row).only("inputs", "chain")
```

```text
GLASS, Stage 4: how customer 4903 got a weighted margin of +0.121

  GLASS reference, outer rows of fold 0, 310 rows.
  Numbers: replay: stored models scored these rows again, and none was fitted. Standing: synthetic fixture, made-up
  rows.

What each vote adds

  Voter                         Its estimate  Its cut or base rate  Votes  Confidence  Weight here  Adds, in units of the margin
  Stage 1, logistic regression  0.131         0.0749                yes    0.05611     0.2691       +0.0151
  Stage 3, EBM                  0.2121        0.1552                yes    0.05695     0.3623       +0.0206
  Stage 2, router               0.3279        0.09748               yes    0.2304      0.3686       +0.0849

From the sum to the call

                      Value
  All terms together  0.1206  the bars
  Weighted margin     0.1206  their sum, in units of the margin
  Boundary            0.0000  above it: native call positive. A margin of exactly 0 is a negative call

  - Exact: these are the terms of the formula, and they add up to the margin. Each is the weight of the voter times its
    confidence, positive for a vote of yes.
  - A term says how the model came to its number. It is no cause, and no proof that the input is useful.
  - The router of fold 0. Its rules are proved optimal, in all 14 solver phases.
```

The same call with stage 1 or 3 has the terms of the regression or the EBM, `show.fired(clear, row)` goes through the rules, and `show.in_words(clear, row)` tells the whole way in sentences. You can also add up the votes yourself:

```python
# Goes on from the stages of GLASS
parts = clear.terms(4, 0, [row])                         # one column for each voter
parts.assign(margin=parts.sum(axis=1), call=parts.sum(axis=1) > 0)
```

```text
            lr       ebm    router    margin  call
4903  0.015098  0.020634  0.084918  0.120649  True
```

`clear.choose(0, overruled=3)` finds a customer for whom the call is not the one of Stage 3. With `overruled=2` it goes against the route.

### Change a stage of GLASS

| You change | What learns again | What PR 47 needed for one fold |
|---|---|---|
| the formula, `stage4` | Stage 4 | under a second |
| the EBM, `stage3` | Stages 3 and 4 | 20 to 23 minutes |
| the regression, `stage1` | Stages 1, 3 and 4 | about an hour |
| the rules, `stage2` | Stages 2, 3 and 4 | 17 to 20 hours |
| the policy | nothing | nothing |

`preview(fold=...)` says it for your change. What is not touched is used again, as in every experiment ([chapter 11](#11-what-is-used-again-and-what-is-not)). Here a change of the rules on fold 1, one of the folds that PR 47 had to recover:

```python
glass.override(stage2={"max_pass2_rules": 12}, name="more rules").preview(fold=1)
```

```text
Plan for GLASS more rules, fold 1: its outer context and four pair contexts

  Architecture  four_stage
  Starts from   reference
  Changed       stage2.max_pass2_rules = 12 (reference: 8)

  Stage 1        reuse
  Stage 2        refit in all 5 contexts: cross-fit and router
  Router fits    accepted by the registered Stage 2 contract, pr37-stage2-primary 1.0.0
  Stage 3        refit in all 5 contexts: interaction choice and model
  Stage 4        refit in fold 1
  Policy         native full coverage. Nothing to lock
  Final actions  positive or negative. No row abstains

  Fits               30 rule router fits, 180 ranking forest fits, 185 EBM fits and 4 formula fits, which train no
                     estimator
  Recorded time      19.5 h: 19.2 h for Stage 2, 21 min for Stage 3, under 0.1 s for Stage 4 and 54 s to score 5 blocks
                     again
  Expected time      unknown. stage2.max_pass2_rules can change how long a fit takes, and no such fit was ever timed
  Not included       opening and checking reused files, policy locks and evaluation
  Fit authorization  required

  - Recorded time is the sum of PR 47's own times for these steps, with the reference settings, on Windows with one
    thread each. Up to two steps ran at once.
  - One fold is a system result for that fold. A pooled result needs all five.
  - A router fit has to meet the registered contract and PR 38's other rules for a fit. One that does not stops its
    context and is never scored.
  - Recovery: 4 of the rule searches in this plan had stopped in PR 47's own run. pair_1_2, pair_1_3 and pair_1_4: in
    one fold of each cross-fit no allowed inner Pass 1 exists, and that is proved. 95% right are required, and the best
    rule has 94.90% to 94.92%. outer_1: Pass 2 ended at the time limit, and the same fit once more gave other rules:
    5,899 rows and 5,871, both within 7.6% of the bound.
  - PR 47 completed them under a registered supplement (pr47-step3b-recovery 1.0.3). Rule R2: such a Pass 1 takes no
    row, and Pass 2 gets all of them. Rule R1 accepts a search that stopped near its bound. It was not needed, because
    the new fit repeated itself. The requirements, the solver, its time limit and the folds stayed as they were.
  - That supplement covers PR 47's run alone, and this workbench does not use it. The proof is about the registered
    settings of Stage 2. Where yours leave Pass 1 as it is, pair_1_2, pair_1_3 and pair_1_4 will stop again. The router
    of outer_1 can go through or stop. Its search ends by the clock, and PR 38 refuses a fit that does not repeat
    itself.

This is a plan. Nothing was run, and nothing was written. check=True looks whether the files are here.
```

**A search for rules can end without rules.** Each of these is recorded as a failed step with its evidence, and the steps that need it do not run:

| What happened | What you can do |
|---|---|
| The set of rules does not meet the contract | Change the requirements. They then form a development contract of your own ([chapter 14](#14-special-configurations)) |
| The solver stopped, and the same fit gave other rules or none | PR 38 refuses such a router. `fresh=True` tries once more, and the clock decides again |
| It is proved that no allowed set exists | The same settings end in the same way. Change them |

Stopping and going on works as for every experiment ([Stop and go on](#stop-and-go-on)): finished steps count, and a search that was cut off starts from its beginning. Two finished experiments are compared with `compare` ([chapter 10](#10-look-at-the-results)). If both have models of their own, open each in a `Replay` and put `show.rule_sets` or `show.importance` of both side by side.

## 18. Work on the rules of GLASS

The [fitting counts](pr49_planning.md#10-glass-stage-2-laboratory) and [acceptance record](../cascade_workbench/records/step5b_acceptance.json) come from the Windows run. When comparing a stored refit, read the outer table by row for the sealed route and by column for the refit. The checker requires one of `pass1`, `pass2` or `uncertain` per row and checks the sealed routes against the stored decisions before counting changes. These routes precede the final action. A single context measures agreement only.

[`glass_stage2.ipynb`](../cascade_workbench/notebooks/glass_stage2.ipynb) is the workshop of the router. The [GLASS notebook](#17-work-in-the-glass-notebook) shows what the rules do. The workshop shows where they come from, what was refused and why, what was possible at all, and what another setting would do. *Run All* replays. It fits nothing, starts no solver and tries no other setting.

| You want to | Go to cell |
|---|---|
| choose the fold, your folder and the place of PR 48's rows | 1.2 |
| see every setting by what it is a requirement for | 3.1 |
| know on which rows each pass has learned | 4.1 to 4.3 |
| see the rules and candidates of a pass, and what holds it back | 5.2 to 5.5, 6.1 to 6.3 |
| know why a rule was refused | 7.1 to 7.4 |
| see what was possible at all | 8.1 to 8.3 |
| try another setting | 11.2 to 11.5 |
| ask what a more careful Pass 1 does for Pass 2 | 11.6 and 11.7 |
| repeat R-1 of PR 48 | 12.1 |
| see what a refit of one router takes | 12.3 |

### Two systems, never mixed

Two systems have a router with two passes, and they stand on different rows:

| | Corrected cascade | Arbiter of PR 48 |
|---|---|---|
| Which | the GLASS reference, PR 47 | GLASS-A0, G-2 and R-1 |
| Pass 1 learned on | all fitting rows of a fold, about 25,600 | the rows that an EBM left open, 6,800 to 10,100 |
| Subscribers there | about 12 in 100 | about 7 in 100 |
| Pass 2 learned on | what five inner Pass 1 have left | the same, among the open rows |
| A rule can ask for | bins of raw features | the same, and thirds of two scores |
| Open it with | `desk.study(0)` | `kept.study("R-1", 0)`, once PR 48's rows are found |

A requirement, a candidate, a result of the solver or a proof belongs to the rows it was made on. `populations.same_rows` decides whether two results may stand side by side, and the workshop asks it before it compares anything.

### Open a router with its rows

```python
# Runs the stored models of GLASS in the workshop. Fits nothing
from cascade_workbench import replay
from cascade_workbench.stage2 import exhibits
from cascade_workbench.stage2.desk import Desk
run = replay.Replay(lab.experiment(glass))               # all five folds, because PR 48 needs them
_ = run.open()
desk = Desk(run)
one = desk.study(0)                                      # the router of fold 0 with its rows
exhibits.populations([one])
```

```text
The rows of both passes

  GLASS reference (corrected cascade), fitting rows of fold 0.
  Numbers: made again here from rows and stored rules. No fit and no solver. Standing: synthetic fixture, made-up rows.

  Fold  Rows of Pass 1  Subscribers  Share  Taken away  Subscribers lost  Right  Rows of Pass 2  Subscribers  Share
  0     1,190           116          9.7%   752         15                98.0%  438             101          23.1%

  - Taken away and left add up to the rows of Pass 1. Right is the share of non-subscribers among the rows that were
    taken away.
```

Nothing of this is taken on trust. `one.checks` lists what was looked at: the bins are made again from the raw rows, and the stored inner rules are asked once more. What they leave has to be the stored rows of Pass 2, row for row.

**Do not filter the rows by the final rules of Pass 1.** Pass 2 did not learn on what these leave. It learned on what five other Pass 1 left, each fitted without one inner fold. `exhibits.other_way([one])` counts how many rows would be wrong.

```python
# Goes on from the stages of GLASS in the workshop
exhibits.rules(one, "pass2")
```

```text
Pass 2 as it is

  GLASS reference (corrected cascade), rows of Pass 2 in fold 0, 438 rows, 101 subscribers.
  Numbers: made again here from rows and stored rules. No fit and no solver. Standing: synthetic fixture, made-up rows.

Each rule

  Rule  Conditions                                 Matches  Subscribers  Finds  Takes in its turn  Subscribers there  Matches alone
  4     behav_hot = 1 and campaign_heavy = 0       244      32.8%        69.0%  244                32.8%              125
  5     behav_baseline = 0 and campaign_fresh = 1  162      35.2%        49.1%  43                 16.3%              43

All its rules together

  Rules  Rows of the pass  Its set takes  Matched twice  Subscribers  Asked  Finds  Subscribers before  Subscribers after
  2      438               287            119            30.3%        30.0%  75.0%  23.1%               9.3%

Rows that two rules share

  Rule  Rule   Rows of both
  4     5      119

  - Finds is a share of all 116 subscribers among the fitting rows, for both passes.
  - Matches overlap and do not add up. What the rules take in their turn does.
  - Both passes were chosen on these rows. On new rows they do less well.
```

### See why a rule was refused

A list of candidates is made in seconds, by the generator that the router was fitted with. The forests that ordered the bins in the real fit are not kept, so the bins are tried in a fixed order. That can only change which of several equally good rules is cut.

```python
# Goes on from the stages of GLASS in the workshop
made = desk.generated(one, "pass2")
exhibits.funnel(one, "pass2", made)
```

```text
Pass 2: how its candidates came about

  GLASS reference (corrected cascade), rows of Pass 2 in fold 0, 438 rows, 101 subscribers.
  Numbers: made again here from rows and stored rules. No fit and no solver. Standing: synthetic fixture, made-up rows.

In the search, one check after the other: the reasons add up

  Conditions  Check                                    Asked at this length  Asked of  Refused  Passed
  2           Each feature is used once                yes                   48        0        48
  2           At least one bin that rules are made of  yes                   48        0        48
  2           Fewest rows                              no                    -         -        -
  2           Largest share of the rows                no                    -         -        -
  2           Share of the right class                 no                    -         -        -
  2           Smallest share of the subscribers        no                    -         -        -
  2           Largest share of the subscribers         no                    -         -        -

At the gates of the selector: one rule can fail several

  Conditions  Gate            Asks  Asked of  Refused  First reason  Only reason
  2           precision_low   0.2   24        16       16            14
  2           precision_high  1.0   24        0        0             0
  2           recall_low      0.01  24        2        0             0
  2           recall_high     1.0   24        0        0             0

  - Rules without a single row are looked at and counted nowhere else. A rule that is reached from two shorter ones is
    looked at twice, and different counts it once.
  - Where Asked at this length is no, the search did not look at the requirement, so nothing is known from it. The gates
    ask it later. The gates coverage_high and coverage_low have no threshold in any configuration, and are never asked.
```

| It says | It means |
|---|---|
| *Refused* in the search | The first question that the rule failed. Each rule is counted once, so these add up |
| *Asked at this length*: no, and dashes | The search did not ask this question of a rule of this length. So nothing is known from it. A gate may ask it later. *0* is another thing: the question was asked, and refused nobody |
| *Refused* at the gates | All gates are asked, so one rule can fail several. *Only reason* counts those that would get through without this gate |
| *cut by the beam* | The rule was allowed, and 100 others of its length were ranked higher |
| *never made* | No shorter rule of it was in the beam, so nobody looked at it |

One rule on its way:

```python
# Goes on from the stages of GLASS in the workshop
exhibits.follow(one, "pass2", made, made.candidates.rule.iloc[-1])
```

```text
The way of a rule: behav_baseline = 1 and campaign_heavy = 0

  GLASS reference (corrected cascade), rows of Pass 2 in fold 0, 438 rows, 101 subscribers.
  Numbers: made again here from rows and stored rules. No fit and no solver. Standing: synthetic fixture, made-up rows.

  Station                                          Asks                       The rule has
  search: each feature is used once                                                           passed
  search: at least one bin that rules are made of                                             passed
  search: fewest rows                              20                         15              not asked at this length
  search: largest share of the rows                0.99                       0.03425         not asked at this length
  search: share of the right class                 0.2 to 1                   0               not asked at this length
  search: smallest share of the subscribers        0.01149                    0               not asked at this length
  search: largest share of the subscribers         1                          0               not asked at this length
  beam                                             every accepted rule stays  place 24 of 24  kept
  gate: precision_low                              0.2                        0               refused
  gate: precision_high                             1                          0               passed
  gate: recall_low                                 0.01                       0               refused
  gate: recall_high                                1                          0               passed
  gate: coverage_low                                                          0.01261         no threshold
  gate: coverage_high                                                         0.01261         no threshold

  - Pass 2. A station that was not asked says nothing about the rule. Recall and coverage are shares of the rows that
    the search had, and at the gates shares of all fitting rows.
```

### Know what was possible

```python
# Goes on from the stages of GLASS in the workshop
exhibits.limits(desk, [one])
```

```text
What keeps Pass 2 from more rows

  GLASS reference (corrected cascade), rows of Pass 2 of fold 0.
  Numbers: made here: the best of all sets of up to three rules. No fit and no solver. Standing: synthetic fixture,
  made-up rows.

  Fold  Rows taken  Subscribers  Asked  What holds it back    How the search ended                          Bound  Allowed rules  For the solver  Cut by the beam  Never made  Subscribers in reach  So at most
  0     287         30.3%        30.0%  share of subscribers  proved: these candidates allow no larger set  287    14             8               0                0           101                   336

  - What holds it back: without this requirement alone, another set of up to three rules of the same candidates takes
    more rows.
  - Bound: no set of the candidates that this search had takes more rows. It says nothing about rules outside of them.
    What the rules would change that were cut or never made is unknown, and only another search can tell.
  - Subscribers in reach are matched by some allowed rule of the whole language. A set that keeps its share cannot take
    more rows than So at most, whichever rules it has. That holds without a solver, and no set has to come near it.
```

| The solver ended with | It means | It does not mean |
|---|---|---|
| *proved* | Its candidates allow no larger set | that no other rule could help |
| *time limit*, with a gap | The set is allowed. At most so much more is possible | that a larger set exists |
| *time limit*, without a set | Nobody knows | that no set exists |
| *proved: no set* | These candidates cannot meet the requirements | that others could not |

The solver works in two phases, first the most rows and then the least overlap, and each has a gap of its own. Where a record has only one number for both, the workbench says so and does not divide it.

### Try another setting

```python
# Goes on from the stages of GLASS in the workshop
change = desk.trial(one, glass.override(stage2={"min_union_precision_pass2": 0.275}))
change.review()
```

```text
Trial on GLASS reference, fold 0

  Setting                    Now  Trial
  min_union_precision_pass2  0.3  0.275

  Part                      Is     Because it
  The candidates of Pass 1  kept
  The set of Pass 1         kept
  The rows of Pass 2        kept
  The candidates of Pass 2  kept
  The set of Pass 2         again  reads min_union_precision_pass2

  Search                       What is known
  Pass 1                       settled
  Pass 1 without inner fold 0  settled
  Pass 1 without inner fold 1  settled
  Pass 1 without inner fold 2  settled
  Pass 1 without inner fold 3  settled
  Pass 1 without inner fold 4  settled
  Pass 2                       at least so many rows

  Rows             1,190 fitting rows of the corrected cascade, 438 of them for Pass 2 today
  Baseline         GLASS reference, fold 0
  Candidates       6 bins and predicates, tried in one fixed order
  Pass 2 asks      0.275 subscribers at least, 75 rows at least, 1 to 8 rules, 0.05 of the rows of a rule are its own
  Objective        phase 1: the most rows. Phase 2: the least overlap among as many rows, then the best rules
  Solver           CBC 2e17077752aa, two phases of at most 300 s for each search, until a proof or the limit
  Settled already  Pass 1, Pass 1 without inner fold 0, Pass 1 without inner fold 1, Pass 1 without inner fold 2, Pass 1
                   without inner fold 3 and Pass 1 without inner fold 4
  To solve         Pass 2
  Time             at most 10 min for the solver, and some seconds for each list of candidates. One fit of this router
                   with all 7 searches took 3.1 s

  - No model is fitted, and no outer label is read. The solver starts only with the code below.
  - What comes out is a trial on fitting rows. A fit orders the bins by a forest, and can find other rules (experiments,
    stage="router").
  - Settled: no allowed set is better than the recorded one, so it is used again. A new search could return another one
    that is as good.
  - An interrupted run keeps every search that was finished, and the next run goes on from there. PR 47's recovery rules
    are registered for its own run, and are not used here.

Nothing was run. To look without the solver: look(). To solve: run(confirm='1bb61ae5e96e')
```

The review starts nothing. It says what follows from a change, because the parts of the router hang on one another:

| You change | It is made again | It is used again |
|---|---|---|
| a requirement for the set of Pass 2 | the choice of Pass 2 | its rows, all candidates, Pass 1 |
| a requirement for a single rule of Pass 2 | its candidates and its choice | its rows, Pass 1 |
| a requirement for the set of Pass 1 | six choices of Pass 1, the rows of Pass 2, all of Pass 2 | the candidates of Pass 1 |
| a requirement for a single rule of Pass 1, or `min_support_pass2` | everything. The smaller of both supports counts for both passes | nothing |
| the forest that orders the bins | everything, by a fit | nothing. A trial cannot show it |

Often a finished search has the answer already. A set that is proved to be the largest one, and that meets a stricter requirement too, is the largest one there as well.

`look()` answers without the solver. It counts every set of up to three rules and takes the one with the most rows. A larger set may take more rows. Those are not always more subscribers, so this is no bound for what the solver would find.

```python
# Goes on from the stages of GLASS in the workshop
exhibits.outcome(change.look())
```

```text
Trial: min_union_precision_pass2 = 0.275 instead of 0.3

  GLASS reference (corrected cascade), all fitting rows of fold 0, 1,190 rows, 116 subscribers.
  Numbers: made here: the best of all sets of up to three rules. No fit and no solver. Standing: synthetic fixture,
  made-up rows.

The searches

  Search                       Answered by        Ended with                        Rules  Rows before  Rows now  Subscribers  Right  What is known
  Pass 1                       settled            proved set                        3      747          747       13           98.3%  the requirement is the same
  Pass 2                       up to three rules  allowed set of up to three rules  2      287          302       87           28.8%  a larger set can take more
                                                                                                                                      rows
  Pass 1 without inner fold 0  settled            proved set                        3      594          594       10           98.3%  the requirement is the same
  Pass 1 without inner fold 1  settled            proved set                        3      591          591       11           98.1%  the requirement is the same
  Pass 1 without inner fold 2  settled            proved set                        3      600          600       11           98.2%  the requirement is the same
  Pass 1 without inner fold 3  settled            proved set                        3      603          603       10           98.3%  the requirement is the same
  Pass 1 without inner fold 4  settled            proved set                        3      610          610       13           97.9%  the requirement is the same

The rows of Pass 2, against those before

  Rows that  Rows  Subscribers  Share
  stay       438   101          23.1%
  added      0     0            -
  removed    0     0            -

Pass 2, one change after the other

  Pass 2 with          Its rows  Subscribers  Share  Takes  Subscribers there  Share   Of all subscribers
  old rules, old rows  438       101          23.1%  287    87                 30.3%   75.0%
  old rules, new rows  438       101          23.1%  287    87                 30.3%   75.0%
  new rules, new rows  438       101          23.1%  302    87                 28.8%   75.0%

All fitting rows, through both passes

  Route      Rows before  Rows now  Subscribers before  Subscribers now
  Pass 1     747          747       13                  13
  Pass 2     287          287       87                  87
  Uncertain  156          156       16                  16

The rules now

  Pass    Rule                                       Right on its rows
  Pass 1  behav_cold = 1 and campaign_heavy = 0      98.8%
  Pass 1  behav_hot = 0 and campaign_heavy = 1       98.9%
  Pass 1  behav_baseline = 1 and campaign_heavy = 0  95.9%
  Pass 2  behav_warm = 0 and campaign_heavy = 0      30.9%
  Pass 2  behav_baseline = 0 and campaign_fresh = 1  35.2%

  - Pass 2 has the same rows as before, so the difference comes from the setting alone.
  - Both passes were chosen on these rows. On new rows they do less well. A trial is no fitted router and no result of
    the cascade.
```

The second table says which rows of Pass 2 stay, are added and are removed. They are counted row by row, because another Pass 1 can also take rows that the old one left. The third counts Pass 2 in three steps: the old rules on the old rows, the old rules on the new rows, and the new rules on the new rows. So a change of the rows is not taken for a merit of the setting.

**Without a set there is no router.** The table of the searches says how each one ended:

| *Ended with* | A router can go on | What it means |
|---|---|---|
| *proved set* | yes | No allowed set is better. Another one can be as good |
| *time limit with an allowed set*, *time limit with the set of the greedy search* | yes | A better one may exist |
| *allowed set of up to three rules* | yes | The solver was not asked |
| *no rule, by recovery R2 of PR 47* | yes | The record of an accepted router has it. PR 47 registered it for that very step |
| *proved: no allowed set* | no | PR 37's fit stops here |
| *no allowed set of up to three rules*, *time limit without an allowed set* | no | Nobody knows whether one exists |

If Pass 1 or one of its five inner searches has none, Pass 2 has no rows, and the trial stops there with a dash in every number behind it. The rows of that inner fold are not handed to Pass 2 as if the setting had left them.

`run` starts PR 47's solver for what is still open, one search after the other, with 300 seconds for each of its two phases. It needs the code of the review.

```python
# Goes on from the stages of GLASS in the workshop, and starts the solver
exhibits.outcome(change.run(confirm="3f9a1c2b7d10"))
```

```text
GLASS reference, fold 0: Pass 2: started
GLASS reference, fold 0: Pass 2: done in 2 s
Trial: min_union_precision_pass2 = 0.275 instead of 0.3

  GLASS reference (corrected cascade), all fitting rows of fold 0, 1,190 rows, 116 subscribers.
  Numbers: PR 47's solver ran here. No model was fitted. Standing: synthetic fixture, made-up rows.

The searches

  Search                       Answered by  Ended with  Rules  Rows before  Rows now  Subscribers  Right  What is known
  Pass 1                       settled      proved set  3      747          747       13           98.3%  the requirement is the same
  Pass 2                       solver       proved set  2      287          302       87           28.8%  Pass 2 is proved optimal
  Pass 1 without inner fold 0  settled      proved set  3      594          594       10           98.3%  the requirement is the same
  Pass 1 without inner fold 1  settled      proved set  3      591          591       11           98.1%  the requirement is the same
  Pass 1 without inner fold 2  settled      proved set  3      600          600       11           98.2%  the requirement is the same
  Pass 1 without inner fold 3  settled      proved set  3      603          603       10           98.3%  the requirement is the same
  Pass 1 without inner fold 4  settled      proved set  3      610          610       13           97.9%  the requirement is the same

The rows of Pass 2, against those before

  Rows that  Rows  Subscribers  Share
  stay       438   101          23.1%
  added      0     0            -
  removed    0     0            -

Pass 2, one change after the other

  Pass 2 with          Its rows  Subscribers  Share  Takes  Subscribers there  Share   Of all subscribers
  old rules, old rows  438       101          23.1%  287    87                 30.3%   75.0%
  old rules, new rows  438       101          23.1%  287    87                 30.3%   75.0%
  new rules, new rows  438       101          23.1%  302    87                 28.8%   75.0%

All fitting rows, through both passes

  Route      Rows before  Rows now  Subscribers before  Subscribers now
  Pass 1     747          747       13                  13
  Pass 2     287          287       87                  87
  Uncertain  156          156       16                  16

The rules now

  Pass    Rule                                       Right on its rows
  Pass 1  behav_cold = 1 and campaign_heavy = 0      98.8%
  Pass 1  behav_hot = 0 and campaign_heavy = 1       98.9%
  Pass 1  behav_baseline = 1 and campaign_heavy = 0  95.9%
  Pass 2  behav_warm = 0 and campaign_heavy = 0      30.9%
  Pass 2  behav_baseline = 0 and campaign_fresh = 1  35.2%

  - Pass 2 has the same rows as before, so the difference comes from the setting alone.
  - Both passes were chosen on these rows. On new rows they do less well. A trial is no fitted router and no result of
    the cascade.
```

What the solver has found is kept in your folder for experiments. The same search is not solved twice, and a trial that was stopped goes on with the next one. If a run fails, the trial has no `outcome`, and an earlier one does not take its place. `exhibits.compare(a.outcome, b.outcome)` puts two trials side by side and says which columns can be compared.

**A trial is no fitted router and no result.** Everything is counted on rows on which the rules were chosen too. Whether a setting is better on new rows needs a fit and an evaluation ([chapter 9](#9-run-an-experiment)).

### Would a more careful Pass 1 help Pass 2?

Pass 1 takes some subscribers away, and they are lost for Pass 2. If more is asked of Pass 1, it leaves some of them, and many other rows with them. This command tries the examples of the planning record one by one, each beside the reference. First it only says what that takes:

```powershell
# Goes on from the stages of GLASS in the workshop
python -m cascade_workbench stage2 interaction --fold 0
```

```text
Other requirements for Pass 1 and Pass 2, one at a time

  Rows        GLASS reference, fold 0, each with its own fitting rows, about 1,190
  Settings    max_union_leakage_rate_pass1 at 0.05, 0.075, 0.1, 0.125 and 0.15; min_union_npv_pass1 at 0.95, 0.9525,
              0.955 and 0.957; min_union_precision_pass2 at 0.25, 0.275, 0.3, 0.325 and 0.33
  Candidates  7 lists for the reference settings that nobody has made here yet, and at most 5 more on other rows of Pass
              2
  Time        up to 3 min on one core for rows like PR 47's, and less with several
  Solver      does not run
  Fits        none

  - Every value is tried by itself, beside the reference. Nothing is combined, ranked or adopted.
  - Everything is counted on fitting rows. No outer label is read.

Nothing was run. To start: the same command with --confirm 58158bd7492e
```

With `--confirm` and the code it counts, for every value: which rows are added to Pass 2 and which are removed, how many of the added ones are subscribers, how many of these Pass 2 takes, and how many subscribers it finds in all, more or fewer. Where a setting gives no router in some fold, there is no mean over the folds. No solver runs and nothing is fitted. No value is combined with another one, ranked or adopted. `interplay.settled(desk, desk.studies())` shows which recorded sets no allowed set can beat under another requirement, without any counting. They are used again. That is no promise that a new fit would choose the very same rules.

### Repeat R-1 of PR 48

The fitting rows of PR 48's arbiter are in an extraction outside the repository. It is known by its digest, and never by its name or its date. If it is not below `$HOME\projects\research_evidence`, set `$env:CASCADE_WORKBENCH_PR48_EXTRACTION` to its folder.

```powershell
# Goes on from the stages of GLASS in the workshop
python -m cascade_workbench stage2 find
python -m cascade_workbench stage2 replay R-1
```

```text
PR 48's extraction, as registered: pr48_g2_extract_20270101_000000, digest of its list of files 3b9676be9950

/home/claude/small_runs/arbiter_e0799cb5853405d8/pr48_g2_extract_20270101_000000
All 34 checks hold: its files, and its rows against the records that PR 48 tracks. Nothing was written there.
R-1 of PR 48 once more, from pr48_g2_extract_20270101_000000 and PR 47's sealed scores

  Part               Compared  Agree  Differ by ties  Contradict
  rows               10        10     0               0
  rules              28        28     0               0
  sets               20        20     0               0
  routes             15        15     0               0
  points             30        30     0               0
  lock               5         5      0               0
  searches           40        40     0               0
  gates              10        10     0               0
  PR 48's replay     5         5      0               0
  frontier           20        20     0               0
  outer              24        24     0               0
  outer, row by row  20        20     0               0

  - No model was fitted and no solver ran, counted here and in every process of the searches.
  - No outer label was read.
  - That the sets of R-1 are the best ones was proved by the solver in its own run. That is recorded, and was not
    repeated.
  - The rows are made up. Nothing here is a result.

R-1 is reproduced: nothing contradicts its record.
```

Every number is made again and held against its record: rows, rules, what they take, routes, measures on fitting rows, the lock, the candidates, and the decisions on all outer rows by their digests, with their ids, their order, their types and shapes beside them. No model is fitted, and no solver runs. The command counts both while it works, also in the processes of its searches, and says NOT VERIFIED if one of them has not counted. Whether R-1 agrees and what was fitted are two answers. That a set of rules was the best one is a proof of PR 48's own run, and it stays recorded. The search on both groups of rows in all five folds takes some minutes.

### Fit one router again

A trial has no forests. Only a fit gives the router itself. This is an experiment for one context and only its router, without the cross-fit that Stage 4 learns from:

```powershell
# Goes on from the stages of GLASS in the workshop
python -m cascade_workbench experiment review glass --context outer_0 --again stage2 --stage router
```

```text
Review of GLASS reference, one diagnostic context: outer_0: The router alone

  Architecture  four_stage
  Starts from   reference
  Changed       nothing
  Again         Stage 2 is fitted again, and everything after it

  Stage 1      reuse
  Stage 2      refit in outer_0: cross-fit and router
  Router fits  accepted by the registered Stage 2 contract, pr37-stage2-primary 1.0.0
  Stage 3      refit in outer_0: interaction choice and model
  Stage 4      not part of one context
  Policy       not part of one context

  Mode            training: models are fitted
  Specification   156d8d73cc3f7cb0f95f12e39b3ee23038e09f90c3828a35eff99c082b8a8426
  Destination     $HOME\cascade_experiments
  Already done    nothing
  To do now       1 step: Stage 2 1
  Sealed parents  1: outer_0.pool
  Fits now        1 to 2 rule router fits and 6 to 12 ranking forest fits
  Time            The small sealed run recorded 3.1 s for these steps. Expect about as much on a machine like that one.
                  One step runs at a time
  Environment     not the recorded one, so the fits can differ from PR 47's: os Linux instead of Windows, platform
                  Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39 instead of Windows-11-10.0.26300-SP0 and another CBC
                  solver

Their effective settings. A star marks a change from the reference

  Stage 2  min_union_npv_pass1 0.95, max_union_leakage_rate_pass1 0.15, min_union_support_pass1 125, min_pass1_rules 1,
           max_pass1_rules 8, min_union_precision_pass2 0.3, min_union_support_pass2 75, min_pass2_rules 2,
           max_pass2_rules 8, min_precision_not_subscribe 0.93, max_precision_not_subscribe 1.0,
           max_subscriber_leakage_rate 0.05, max_subscriber_leakage_absolute 800, min_support_pass1 120,
           min_precision_subscribe 0.2, max_precision_subscribe 1.0, min_recall_subscribe 0.01, max_recall_subscribe
           0.35, min_support_pass2 25, max_complexity 3, max_leakage_rate_depth2 0.9, max_leakage_fraction_depth2 0.9,
           diversity_weight 0.35, enable_novelty_constraints true, min_novelty_ratio_pass1 0.2, min_novelty_ratio_pass2
           0.25, ranker_n_estimators 650, ranker_max_depth 6, ranker_min_samples_leaf 12, ranker_max_features ~0.3999,
           ranker_minority_weight ~1.3

  - Fits start only with the code below. It stands for this specification, these fits and the results they read.
  - One context gives Stage 1 to 3 diagnostics. Passing its scores to the sealed Stage 4 would be a labelled diagnostic,
    because that Stage 4 was fitted on other scores.
  - A router fit has to meet the registered contract and PR 38's other rules for a fit. One that does not stops its
    context and is never scored.
  - The rows are synthetic. Nothing here is a result.

Nothing was run. To start: experiment run glass --context outer_0 --again stage2 --stage router --confirm df82ba616a29
```

On the accepted rows it takes about 40 minutes, because PR 47 repeats a fit that is not proved. The same command with `run` and `--confirm CODE` starts it. Then `python -m cascade_workbench stage2 agreement --context outer_0` puts the new router beside the sealed one: every rule with its place, the rows that both sets take, how each phase of the solver ended, the routes of all rows, and how many calls would change with the sealed Stage 4 behind it.

**Other rules are no failure.** A search that is stopped by the clock ends with the best set it has by then, and another computer is faster or slower. The report names the first cause that the records allow, and says so where they do not show one. PR 47 has registered no tolerance for a refit, so the report applies none.

## 19. Troubleshooting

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
| *the terms do not lead to what the stage gave* | The terms of a stage of GLASS do not add up to its score, so nothing is shown. A model or a value was changed after it was computed. Run the stage again, and `run.verify()` |
| *The record of the rows that Pass 2 was chosen on cannot be used* | What is stored with a router about its fitting rows contradicts itself, its settings or its rows. The message says where. The stored model is not the one that PR 37 fitted, so look at `gate status` |
| *this router has rules and no forests*, *has two forests and no rules* | The call belongs to the other cascade. `run.rules(fold)` is for GLASS, `run.forests(fold)` for OPAQUE |
| *lets the stages vote*, *reads these six numbers* | The step before Stage 4 is `run.votes()` in GLASS and `run.meta_features()` in OPAQUE |
| *is about one group of rows* ..., *was chosen on other rows* | You compared two routers, or two passes, that stand on different rows. Nothing of one holds for the other ([chapter 18](#two-systems-never-mixed)) |
| *is not the code of this trial as it is now* | Since the review the rows, a setting, the solver or the code has changed. Look at `review()` again |
| *this trial has no outcome* | Nothing was run yet, or the last run failed or was stopped. An earlier outcome does not take its place. The message says which one it was. Run it again: what was solved is kept |
| *ended without a result (exit code* ... | The process of a search was killed, for example by a full memory. Set `Desk(run, at_once=1)`, so that one search runs at a time, and start it again |
| *this configuration gives no router on these rows* | A search of Pass 1, of one of its inner folds or of Pass 2 has no allowed set. The message names it and says whether that is proved. Ask for less, or let the solver look for a larger set |
| *does not hold them. Only a fit of that arbiter could say it* | You changed Pass 1 of PR 48's arbiter. Its extraction has no features of the inner folds, so nobody can find its new rows of Pass 2. A change of Pass 2 can be tried |
| *a trial cannot show what it changes. A fit can* | The setting belongs to the forest that orders the bins, and a trial has none. Use an experiment ([Fit one router again](#fit-one-router-again)) |
| *the extraction* ... *of PR 48 is not below* ... | The rows of PR 48's arbiter are not where they were looked for. The message has the command that finds them. Then set `CASCADE_WORKBENCH_PR48_EXTRACTION` to their folder |
| *does not say on which rows Pass 2 was chosen* | A router was stored without that evidence. The message names the review of the one fit that would make it again |
| *PR 47 has locked no cut for this policy* | A policy needs cuts that were chosen on fitting rows. An experiment with this policy chooses them without a fit |
| *the table ... has the columns ...*, *is not in the inventory of ...* | You changed what a cell of the notebook keeps. `keep` allows only what the inventory beside the notebook lists (`opaque_cascade.outputs.json`, `glass_cascade.outputs.json`, `glass_stage2.outputs.json`). In your own copy, look at the exhibit without `keep` |
| *and the inventory has* ..., *is kept and not shown as it is* | A cell shows another figure or text than the inventory says, or one too few. `problem.txt` names the cell |
| *The two runs do NOT agree* | `comparison.json` names every output that differs, with the tables, columns and folds, and every cell that shows something else. Two runs on one computer have to agree bit by bit, so this is a real finding |
| *made from other registrations* or *written for schema ...* when loading | The file belongs to another version of the repository. Make the configuration again from its changes, which are listed under `steps` |

## 20. Words used here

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
| Term | The same in GLASS, as a number of the model itself. No method stands in between |
| Rule | One to three conditions of the GLASS router that all have to hold, and the direction in which such a row leans |
| Vote, weighted margin | What Stage 1, Stage 3 and the router of GLASS say in Stage 4, and what their votes add up to |
| Bound, open | The most rows that the solver still holds possible, and the part of it that the chosen rules do not reach |
| K | How many configurations were scored with those labels |
| Exhibit | What a function of chapter 15 returns: numbers, their description, and a figure drawn from them |

---

**Maintaining this page.** The examples are run by the tests, and their outputs are compared with this page. After a change, run `python -m cascade_workbench.tests.examples --write` and read the difference before you commit it. That fits nothing: an example whose first line says *Fits models*, *Reads the accepted results* or *Goes on from the run above* is left out. With `--small` added, these run too, on synthetic rows with small models, which takes some minutes. The examples of chapters [16](#16-work-in-the-opaque-notebook) and [17](#17-work-in-the-glass-notebook) that run the stages need `--stages opaque` or `--stages glass`, and a whole accepted run of made-up rows, which takes about ten minutes to make. New functions for developers are added here in the same commit, and nothing is described before it works.
