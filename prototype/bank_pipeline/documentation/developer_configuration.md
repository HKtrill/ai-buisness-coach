# Developer Configuration

The reference for every setting of the corrected cascades: what it means, what it may be, who reads it and what a change costs. New here? The [developer guide](developer_guide.md) teaches the same things by example.

This page has two parts. The first is the [PR 49 configuration layer](#pr-49-configuration-layer) for the corrected PR 47 cascades. The second is the [PR 45 baseline surface](#pr-45-baseline-surface), kept as the historical reference.

## PR 49 configuration layer

**What it does:** describe, change, check, compare, save, plan and [run](#experiments) a configuration, in Python, in the terminal and in the notebooks of [OPAQUE](developer_guide.md#16-work-in-the-opaque-notebook) and [GLASS](developer_guide.md#17-work-in-the-glass-notebook). A change of the GLASS rules can be tried first in their [workshop](developer_guide.md#18-work-on-the-rules-of-glass), without a fit.

[Architectures](#architectures) · [Profiles](#profiles) · [Classes](#classes-of-settings) · [Consequences](#what-a-change-leads-to) · [No router](#leaving-out-the-router) · [Stage 2 contracts](#stage-2-contracts) · [Decision policy](#decision-policy) · [GLASS settings](#glass-settings) · [OPAQUE settings](#opaque-settings) · [Commands](#commands) · [Experiments](#experiments) · [Files and identity](#files-and-identity) · [Limits](#limits)

### Architectures

| Architecture | What it is | Can be changed |
|---|---|---|
| `four_stage` | The corrected PR 47 cascade, GLASS or OPAQUE | Yes |
| `stage2_bypass` | The same cascade [without a router](#leaving-out-the-router). Every eligible row is marked uncertain, and what reads Stage 2 is learned again | Yes, except Stage 2 |
| `pr48_design` | A preserved PR 48 design with three stages. None qualified. Its stored development results can be replayed under their own locks | No |
| `pr39_historical` | A PR 39 cascade of Phase 1, on features that look ahead | No |

*Uncertain* is a Stage 2 route. The final action of a row is positive, negative or *abstain*, with the codes 1, 0 and -1 of PR 48's decision contract. Only the decision policy makes a row abstain, and an abstention is never turned into a call.

### Profiles

| Profile | What it is | Fits needed | GLASS kept | OPAQUE kept |
|---|---|---|---:|---:|
| `legacy` | The historical PR 39 cascade. A record of its settings | Cannot be run here | – | – |
| `reference` | The corrected PR 47 cascade. The only profile that reproduces sealed results | None | 100.0% | 100.0% |
| `conservative` | The reference, keeping the surest 60% of its positive and of its negative calls | None | 58.5% | 60.0% |
| `balanced` | The same with 80% | None | 77.8% | 83.2% |
| `aggressive` | The same with 90% | None | 90.3% | 91.3% |
| `custom` | Any of these with your own changes, except `legacy` | Depends on the change | – | – |

- *Kept* is the share of the 32,033 development rows that got a call when PR 47 Step 5B scored the policy. These outer results are known.
- The shares are asked of the calls on each fold's fitting rows. They are not probability thresholds, and the share kept on other rows differs.
- The names imply no qualification, superiority, deployment readiness or optimality. Equal shares do not make the two arms comparable. What matters is an equal opportunity to perform.
- `balanced` is unrelated to PR 45's "Balanced, 2%" policy below, which targets effective recall.
- `reference` is read from the PR 47 registrations each time, and the profile table adds nothing to it. Whatever you change becomes an experiment, even if every value ends up equal to the reference.

`status()` states provenance, operating range, outer exposure, qualification, adoption, transfer and uses of a configuration, each on its own.

### Classes of settings

| Class | Meaning | GLASS | OPAQUE |
|---|---|---:|---:|
| Editable, no fit | Acts on scores that exist. New cuts are locked on fitting rows | 7 | 8 |
| Editable, needs a refit | Changes a stage, which is fitted again with everything that depends on it | 52 | 51 |
| Frozen | A registered scientific choice, or a value every fit derives for itself | 25 | 27 |
| Unsupported | The corrected procedures offer no way to change it, or nothing would come of changing it | 41 | 31 |

The class follows from the code that reads a setting, not from its name. The cut of Stage 1 needs a refit, because Stage 3 is chosen with it. The calibration and cut of Stage 3 need one, because PR 47's procedure learns them together with the model and has no step for them alone. The class cut of the OPAQUE Stage 4 needs none, because the fitting-side scores it is chosen on are stored.

The library estimators have more arguments than this page lists. The corrected procedures offer no way to set any of them, and a request for one is refused as unsupported.

A request is refused, with the reason, if it names an unknown, frozen or unsupported setting, gives a wrong type or range, contradicts another value, changes something that nothing would read, or switches something on without a value it needs. Nothing is ignored silently. These rules are the same with and without Stage 2.

Some settings are read only while another one has a certain value. If a later change switches such a setting off, its value is not kept, and `describe()` says so. If you switch it on again, state it again.

### What a change leads to

| Change | Fitted again | Reused | Recorded time, GLASS | Recorded time, OPAQUE |
|---|---|---|---:|---:|
| Decision policy | Nothing | Everything | – | – |
| Stage 4 | Stage 4 | Stages 1 to 3 and their scores | 0.2 s | 99 s |
| Stage 3 | Stages 3 and 4 | Stages 1 and 2 | 70 min | 28 min |
| Stage 2 | Stages 2, 3 and 4 | Stage 1 | 54.8 h | 3.7 h |
| Stage 1 | Stages 1, 3 and 4 | Stage 2, which does not read Stage 1 | 3.0 h | 3.1 h |

- **Recorded time** is the sum of PR 47's own times for these steps in all 15 contexts, with the reference settings, on Windows with one thread each. It leaves out opening and checking files, policy locks and evaluation. A setting that changes how long a fit takes makes the time unknown, and the preview says so.
- **Stage 3 depends on Stages 1 and 2** only through the choice of its feature pairs (GLASS) or class weights (OPAQUE). Fix that choice, and a change in Stage 1 or 2 no longer reaches Stage 3. It then also needs only a third (GLASS) or half (OPAQUE) of the fits behind the choice.
- **One policy can need fits.** A reliability estimate belongs to the calls it was made for. If a configuration also changes something before the policy, `ordering = reliability` needs an estimate of its own in each fold, which is 1 to 14 small fits. The plan counts them, and Stage 4 itself is not fitted again.
- The planner follows PR 47's own partition graph. Its tests compare it with PR 47's contract digests.

| Scope | Contexts | Supports |
|---|---|---|
| `context="outer_0"` | 1 | Stage 1 to 3 diagnostics. No statement about the system |
| `fold=0` | 5: the outer context and four pair contexts | A development result for that fold |
| default | 15 | A pooled development result |
| `"full_population"` | 6 | What a bundle for new rows would need. PR 49 fits none |

### Leaving out the router

`bypass_stage2()` fits no router and marks every eligible row uncertain. That gives one of two experiments, and every view and every plan says which:

| | Stage 2 bypass | Stage 2 bypass with a fixed Stage 3 choice |
|---|---|---|
| How to get it | `config.bypass_stage2()` | The same, with `stage3.interactions` (GLASS) or `stage3.weighting` (OPAQUE) set |
| Name in a plan | `stage2_bypass` | `stage2_bypass_with_fixed_stage3` |
| What it asks | What is the cascade without a router, when PR 47's procedure learns everything after it again? | What does Stage 4 make of a missing router, when Stage 3 is held to one design? |
| Stage 3 choice | PR 47's registered procedure chooses again in each context, on rows that are all uncertain | None. The configuration sets it |
| Stage 3 models | All fitted again: 555 EBM fits or 375 XGBoost fits | Reused where PR 47 had chosen the same, fitted elsewhere |
| Stage 4 | Fitted again in all five folds | Fitted again in all five folds |

| Fixed choice | GLASS `zero` | GLASS `campaign` | GLASS `fixed_two` | OPAQUE `balanced` | OPAQUE `unweighted` |
|---|---:|---:|---:|---:|---:|
| Stage 3 models reused, of 15 | 14 | 0 | 1 | 15 | 0 |

**Why a sealed Stage 3 model may be reused in the second one.** Stage 3 fits and scores every option on its own features. Only then does the choice between the options read Stages 1 and 2: the Stage 1 flags, and which rows the router left uncertain. Without that choice, a Stage 3 model depends on the fitting rows of its context, the Stage 3 settings and the fixed option, and on nothing else. A sealed model that agrees in all three is the same model. If one of them differs, it is fitted again. The tests check this on PR 47's graph, for every context, and on its own Stage 3 functions, with four different results of Stages 1 and 2.

With `balanced`, the whole Stage 3 of OPAQUE is the sealed one. The experiment then says something about Stage 4 and nothing about the choice of Stage 3.

A fixed choice with a router in place is a third kind, `fixed_stage3`. It does not follow PR 47's registered procedure either, and its views say so.

### Stage 2 contracts

A router fit is accepted or refused by a contract with six requirements. In a configuration with a router exactly one contract decides, and the views name it. Without a router there is nothing to accept.

| | Registered contract | Development contract |
|---|---|---|
| Identity | `pr37-stage2-primary` 1.0.0, frozen, fingerprint `0817825b9eecbd11` | `pr49-development`, working, with a fingerprint of its own |
| Decides | When none of the settings below is changed | When at least one of them is changed |
| Requirements | Those PR 37 froze before any corrected router existed | The same, with your values |

| Requirement | Registered | GLASS setting | OPAQUE setting |
|---|---:|---|---|
| `min_pass1_npv` | 0.95 | `min_union_npv_pass1` | `min_precision_not_subscribe` |
| `max_pass1_leakage_rate` | 0.15 | `max_union_leakage_rate_pass1` | `max_subscriber_leakage_rate` |
| `max_pass1_leakage_count` | none | – | `max_subscriber_leakage_absolute` |
| `min_pass1_support` | 125 | `min_union_support_pass1` | `min_band_support_pass1` |
| `min_pass2_precision` | 0.3 | `min_union_precision_pass2` | `min_precision_subscribe` |
| `min_pass2_support` | 75 | `min_union_support_pass2` | `min_band_support_pass2` |

- The registered contract itself never changes. A development contract is a copy with your values, for one configuration.
- PR 38's other rules for a fit hold in both cases: every selection is there, and each is proven optimal, or documented and repeated identically. A fit that is not accepted stops its context and is never scored.
- **Meeting a development contract is not meeting the registered one.** A plan states both, with identity and requirements, so that the record of an experiment can keep both and report the registered requirements beside the experimental ones.
- Every other Stage 2 setting, such as the number of rules, leaves the contract alone.
- These are requirements for all rules of a pass together. Others hold for a single rule, or decide what the search looks at. The [workshop](developer_guide.md#18-work-on-the-rules-of-glass) of the GLASS router sorts all of them, shows which one holds a pass back, and says what a change makes necessary.

### Decision policy

The same for both arms. A policy acts on the Stage 4 calls of a fold, with cuts locked on that fold's fitting rows.

| `family` | Needs | What it does | PR 47 name |
|---|---|---|---|
| `native` | – | Every eligible row gets the Stage 4 call. Nothing abstains | native full coverage |
| `class_retention` | `positive_retention`, `negative_retention` | Keep a share of the positive calls and a share of the negative calls, the surest first | `F.grid` |
| `coverage` | `coverage` | Keep a share of all calls, the surest first | `F.shared` |
| `coverage_split` | `coverage` | Keep a share of all calls, split between the classes for the fewest fitting errors | `F.split` |
| `joint` | `coverage` | Decide both calls anew: positive above one cut, negative below another, for the fewest fitting errors | `J` |
| `recall_target` | `effective_recall` | Move the class cut to a recall on fitting rows. Nothing abstains | `C.er` |

<!-- settings: glass policy -->

| Setting | Reference | Type and range | Meaning |
|---|---|---|---|
| `family` | native | native, class_retention, coverage, coverage_split, joint, recall_target | Which kind of policy. |
| `ordering` | margin | margin, reliability | What makes a call sure: its distance from the class cut, or PR 47's reliability estimate. Read only when family is class_retention or coverage or coverage_split. |
| `positive_retention` | - | number, above 0 and at most 1 | Share of the positive calls to keep. Read only when family is class_retention. |
| `negative_retention` | - | number, above 0 and at most 1 | Share of the negative calls to keep. Read only when family is class_retention. |
| `coverage` | - | number, above 0 and at most 1 | Share of all calls to keep. Read only when family is coverage or coverage_split or joint. |
| `keep_native_recall` | false | true, false | Find at least as many subscribers on fitting rows as the native calls do. Read only when family is joint. |
| `effective_recall` | - | number, above 0 and at most 1 | Share of all subscribers to find on fitting rows. Read only when family is recall_target. |

A change needs no fit. Reference values: PR 47 Step 4B lock. Read by: lock, confidence, class_lock, joint_lock, recut_er.

<details><summary>What cannot be changed here (5), and why</summary>

**Frozen:** a registered scientific choice. Changing it needs its own registration.

| Setting | Value | What it is |
|---|---|---|
| `lock_rows` | - | Every cut is locked on the fitting rows of its own fold, then applied to that fold's other rows. |
| `reliability_estimate` | - | The PR 47 Step 4A model that estimates how likely a call is wrong. Only the reliability ordering reads it. |
| `population` | 32033 | The 32,033 common development rows. |

**Frozen:** every fit derives it from its own fitting rows, so it is never set.

| Setting | Value | What it is |
|---|---|---|
| `cuts` | learned | The locked cuts of each fold. They are never averaged. |

**Unsupported:** a registered scientific choice. Changing it needs its own registration.

| Setting | Value | What it is |
|---|---|---|
| `full_population_cut` | - | One cut for new customers. No selective policy was ever locked on the full population. New rows can use the native calls of the reference only. |

</details>

<!-- end -->

### GLASS settings

#### Stage 1: Logistic regression

<!-- settings: glass stage1 -->

| Setting | Reference | Type and range | Meaning |
|---|---|---|---|
| **Model** |  |  |  |
| `C` | ~0.001757 | number, above 0 | Inverse strength of the regularisation. Smaller is stronger. |
| `penalty` | elasticnet | elasticnet, l1, l2 | Form of the regularisation. l1 and l2 are the two ends of l1_ratio. |
| `l1_ratio` | ~0.03058 | number, 0 to 1 | Share of the L1 part. Read only when penalty is elasticnet. |
| **Probability and cut** |  |  |  |
| `calibration_method` | sigmoid | sigmoid, isotonic | How scores become probabilities. PR 39 also had 'auto', for diagnostics only. |
| `threshold_beta` | 2.0 | number, above 0 | Weight of recall in the F-score that places the Stage 1 cut. Stage 3 is chosen with the resulting flags, so this cut is not a policy setting. |
| `threshold_grid` | [0.05, 0.5, 0.01] | [start, stop, step] between 0 and 1 | Cuts that are tried. |

A change needs a refit of Stages 1, 3 and 4. Reference values: PR 47 Step 2B registration. Read by: LogisticRegression, calibration map, optimize_threshold_cv.

<details><summary>What cannot be changed here (11), and why</summary>

**Frozen:** a registered scientific choice. Changing it needs its own registration.

| Setting | Value | What it is |
|---|---|---|
| `features` | cellular_downturn, subscribe_rate_by_euribor_bin_past, subscribe_rate_by_dow_month_past | The three as-of features (stage1-features 3.0.0). |
| `cv_folds` | 10 | Folds of the nested out-of-fold scores. |
| `random_state` | 42 | Seed of folds and learner. |
| `saga_guard` | true | Refit rule for a solver that reaches its iteration limit. |

**Frozen:** every fit derives it from its own fitting rows, so it is never set.

| Setting | Value | What it is |
|---|---|---|
| `cut` | learned | The learned cut. |

**Unsupported:** written into sealed code, which offers no argument for it.

| Setting | Value | What it is |
|---|---|---|
| `solver` | saga | Optimiser. |
| `max_iter` | 5000 | Iteration limit. |
| `class_weight` | balanced | Weight of the two classes. |
| `optimize_threshold` | true (default of CalibratedLRStage.optimize_threshold) | Learn the cut instead of using 0.5. |
| `tuning` | - | Search for parameters inside the stage. PR 47 passes the registered ones and never searches. |

**Unsupported:** an estimator default that the corrected procedures never pass, so no setting reaches it.

| Setting | Value | What it is |
|---|---|---|
| `tol` | library default | Convergence tolerance. |

</details>

<!-- end -->

#### Stage 2: Symbolic router

Two passes of readable rules. Pass 1 routes likely non-subscribers, Pass 2 likely subscribers. The rest stay uncertain.

<!-- settings: glass stage2 -->

| Setting | Reference | Type and range | Meaning |
|---|---|---|---|
| **Pass 1, all its rules together** |  |  |  |
| `min_union_npv_pass1` | 0.95 | number, above 0 and at most 1 | Lowest share of non-subscribers among the rows it routes. |
| `max_union_leakage_rate_pass1` | 0.15 | number, 0 or more and below 1 | Largest share of all subscribers it may route away. |
| `min_union_support_pass1` | 125 | whole number, 1 or more | Fewest rows it routes. |
| `min_pass1_rules` | 1 | whole number, 1 or more | Fewest rules. |
| `max_pass1_rules` | 8 | whole number, 1 or more | Most rules. |
| **Pass 2, all its rules together** |  |  |  |
| `min_union_precision_pass2` | 0.3 | number, above 0 and at most 1 | Lowest share of subscribers among the rows it flags. |
| `min_union_support_pass2` | 75 | whole number, 1 or more | Fewest rows it flags. |
| `min_pass2_rules` | 2 | whole number, 1 or more | Fewest rules. |
| `max_pass2_rules` | 8 | whole number, 1 or more | Most rules. |
| **One Pass 1 rule** |  |  |  |
| `min_precision_not_subscribe` | 0.93 | number, 0 to 1 | Lowest share of non-subscribers among its rows. |
| `max_precision_not_subscribe` | 1.0 | number, 0 to 1 | Highest share of non-subscribers among its rows. |
| `max_subscriber_leakage_rate` | 0.05 | number, 0 to 1 | Largest share of all subscribers it may route away. |
| `max_subscriber_leakage_absolute` | 800 | whole number, 0 or more | Most subscribers it may route away. |
| `min_support_pass1` | 120 | whole number, 1 or more | Fewest rows it covers. Full strength at depth 3. A shorter rule needs half of the smaller of the two supports. |
| **One Pass 2 rule** |  |  |  |
| `min_precision_subscribe` | 0.2 | number, 0 to 1 | Lowest share of subscribers among its rows. |
| `max_precision_subscribe` | 1.0 | number, 0 to 1 | Highest share of subscribers among its rows. |
| `min_recall_subscribe` | 0.01 | number, 0 to 1 | Smallest share of all subscribers it finds. |
| `max_recall_subscribe` | 0.35 | number, 0 to 1 | Largest share of all subscribers it finds. |
| `min_support_pass2` | 25 | whole number, 1 or more | Fewest rows it covers. Full strength at depth 3. A shorter rule needs half of the smaller of the two supports. |
| **Search for rules** |  |  |  |
| `max_complexity` | 3 | whole number, 2 to 8 | Longest rule, in conditions. The predicates come from eight features, and a rule uses each once. Precision, recall and leakage hold at every length. The search makes no candidate from a single condition, so a limit of 1 would find no rule at all. |
| `max_leakage_rate_depth2` | 0.9 | number, 0 to 1 | Two-condition Pass 1 rules holding a larger share of all subscribers are dropped. The rate and the fraction limit the same share, so the smaller of the two decides. |
| `max_leakage_fraction_depth2` | 0.9 | number, 0 to 1 | Two-condition Pass 1 rules holding a larger share of all subscribers are dropped. The rate and the fraction limit the same share, so the smaller of the two decides. |
| `diversity_weight` | 0.35 | number, 0 to 1 | How strongly the search spreads over different features. The penalty grows with every rule that shares a feature and is capped at 90%, so larger weights soon act alike. |
| `enable_novelty_constraints` | true | true, false | Whether each selected rule must cover rows of its own. |
| `min_novelty_ratio_pass1` | 0.2 | number, 0 to 1 | Pass 1: smallest share of a rule's rows that no other selected rule covers. Read only when enable_novelty_constraints is true. |
| `min_novelty_ratio_pass2` | 0.25 | number, 0 to 1 | Pass 2: smallest share of a rule's rows that no other selected rule covers. Read only when enable_novelty_constraints is true. |
| **Forest that orders the features for the search** |  |  |  |
| `ranker_n_estimators` | 650 | whole number, 1 or more | Trees. The forest only orders the features the search tries. It takes no decision. |
| `ranker_max_depth` | 6 | whole number, 1 or more, or none (no limit) | Deepest split. The forest only orders the features the search tries. It takes no decision. |
| `ranker_min_samples_leaf` | 12 | whole number, 1 or more | Fewest rows in a leaf. The forest only orders the features the search tries. It takes no decision. |
| `ranker_max_features` | ~0.3999 | number, above 0 and at most 1, or sqrt, log2, or none (all) | Features tried per split: a share, or a rule. The forest only orders the features the search tries. It takes no decision. |
| `ranker_minority_weight` | ~1.3 | number, above 0 | Extra weight of a subscriber. The forest only orders the features the search tries. It takes no decision. |

A change needs a refit of Stages 2, 3 and 4. Reference values: PR 37 profile and contract, PR 47 GLASS amendment, PR 37 router profile. Read by: GlassRouterConfig, RandomForestClassifier.

<details><summary>What cannot be changed here (27), and why</summary>

**Frozen:** a registered scientific choice. Changing it needs its own registration.

| Setting | Value | What it is |
|---|---|---|
| `predicates` | nsd_cold, nsd_warm, nsd_elevated, nsd_hot, jed_cold, jed_transition, jed_warm, jed_hot, cci_low, cci_dead_mid, cci_hot1, cci_valley, cci_hot2, eci_cold, eci_mid, eci_warm, eci_hot, dow_cold, dow_low, dow_mid, dow_hot, behav_cold, behav_baseline, behav_warm, behav_hot, campaign_fresh, campaign_moderate, campaign_heavy, cpi_cellular | The 29 ordered bins rules are made of (stage2-router-bins 2.0.0). |
| `pass2_population` | oof_remainder | Pass 2 learns on the rows Pass 1 leaves, decided out of fold. |
| `pass1_oof_folds` | 5 | Folds of those out-of-fold decisions. PR 38's fit status expects five. |
| `inner_feature_ranker` | fold_nested_rf | Each fold ranks features with its own forest. |
| `remainder_min_size` | 500 | Fewest rows Pass 2 may learn on. |
| `pass2_union_objective` | rows | Pass 2 flags as many rows as its floors allow. The Stage 2 contract admits no other objective. |
| `random_state` | 42 | Seed of folds and forests. |
| `recovery` | pr47-step3b-recovery 1.0.3 | PR 47's proof rule for solver runs that stop unproven. Registered for 17 named nodes of its own run. |

**Unsupported:** written into sealed code, which offers no argument for it.

| Setting | Value | What it is |
|---|---|---|
| `beam_width` | 100 (default of RuleGenerator.beam_width) | Rules kept per depth of the search. |
| `rule_ranking` | - | How the beam orders rules of equal depth. |
| `min_complexity` | 1 (default of RuleGenerator.min_complexity) | Shortest rule, in conditions. |
| `max_coverage_not_subscribe` | 1.0 (default of RuleGenerator.max_coverage_not_subscribe) | Largest share of all rows one Pass 1 rule may cover. |
| `max_coverage_subscribe` | 0.99 (default of RuleGenerator.max_coverage_subscribe) | Largest share of all rows one Pass 2 rule may cover. |
| `feature_importance_threshold` | 0.0 (default of RuleGenerator.feature_importance_threshold) | Least forest importance of a feature the search uses. 0 uses all of them. |
| `max_feature_usage` | 40 (default of ILPRuleSelector.max_feature_usage) | Most selected rules that share a feature. |
| `solver_seconds` | 300 (constant ILPRuleSelector.TIME_LIMIT_PER_SOLVE) | Time limit of one solve. |
| `solver_gap` | - | The solver stops only at a proven optimum or at its time limit. |
| `greedy_novelty_weight` | 0.5 (default of ILPRuleSelector.greedy_novelty_weight) | Weight of new rows in the greedy choice that stands in for a solver without a result. The selector's other greedy arguments are superseded. No code reads them. |

**Unsupported:** it is stored, and no code reads it.

| Setting | Value | What it is |
|---|---|---|
| `mode` | strict | Router mode. |
| `max_jaccard_overlap` | 0.5 | Overlap of two rules. |
| `max_high_overlap_rules` | 20 | Rules with a high overlap. |
| `max_feature_reuse_pass1` | none | Pass 1 rules that share a feature. |
| `max_feature_reuse_pass2` | none | Pass 2 rules that share a feature. |
| `ranker_class_weight` | balanced | Ranking forest: weight of the two classes. The forest's builder writes 'balanced' itself. |

**Unsupported:** it is read, but it cannot do what its name promises.

| Setting | Value | What it is |
|---|---|---|
| `lambda_rf_uncertainty` | none | Penalty for rules the forest is unsure of. The corrected router gives its rules no forest confidence, so this adds the same constant to every rule. |
| `lambda_rf_misalignment` | none | Penalty for rules the forest disagrees with. The corrected router gives its rules no forest confidence, so this adds the same constant to every rule. |

**Unsupported:** it changes how a fit runs, not what it computes.

| Setting | Value | What it is |
|---|---|---|
| `ranker_n_jobs` | -1 (default of make_rf_feature_ranker_factory.n_jobs) | Threads of the forest. PR 47's workers cap it at one. |

</details>

<!-- end -->

- `min_union_*` and `max_union_*` are floors of the frozen Stage 2 contract. PR 38 recounts every router fit against that contract, so a fit under another floor is recounted against a *development contract* with your value. The frozen contract stays as it is.
- A router fit that PR 38's rules do not accept stops its context and is never scored.

#### Stage 3: Explainable boosting machine

<!-- settings: glass stage3 -->

| Setting | Reference | Type and range | Meaning |
|---|---|---|---|
| **Model** |  |  |  |
| `interactions` | selected | selected, zero, campaign, fixed_two | Feature pairs: chosen on fitting rows by PR 47's rule, or one design for every context. A fixed design needs no choice, so Stage 3 then stops depending on Stages 1 and 2. |
| `learning_rate` | ~0.04994 | number, above 0 | Step size of the boosting. |
| `max_rounds` | 2100 | whole number, 1 or more | Most boosting rounds. |
| `max_bins` | 480 | whole number, 2 or more | Bins per feature. |
| `max_interaction_bins` | 80 | whole number, 2 or more | Bins per feature inside a pair. Read only when interactions is selected or campaign or fixed_two. |
| **Probability and cut** |  |  |  |
| `calibration_method` | isotonic | isotonic, sigmoid | How scores become probabilities, where calibration is applied. |
| `force_calibration` | false | true, false | Calibrate always, not only above the error limit. |
| `ece_threshold` | 0.05 | number, 0 to 1 | Calibration error above which scores are calibrated. Read only when force_calibration is false. |
| `ece_bins` | 10 | whole number, 2 or more | Bins of that error. Read only when force_calibration is false. |
| `threshold_beta` | 2.0 | number, above 0 | Weight of recall in the F-score that places the Stage 3 cut. |
| `threshold_low` | 0.1 | number, above 0 and below 1 | Lowest cut that is tried. |
| `threshold_high` | 0.9 | number, above 0 and below 1 | Highest cut that is tried. |
| `threshold_steps` | 81 | whole number, 2 or more | Number of cuts tried. |

A change needs a refit of Stages 3 and 4. Reference values: PR 47 Step 2B rule, PR 47 Step 2B registration. Read by: EBMFactory, ExplainableBoostingClassifier, Stage3Calibrator, F2ThresholdSelector.

<details><summary>What cannot be changed here (18), and why</summary>

**Frozen:** a registered scientific choice. Changing it needs its own registration.

| Setting | Value | What it is |
|---|---|---|
| `features` | joint_economic_decay, euribor3m_sigmoid_slope, economic_curvature_intensity_past, cons.conf.idx, age, dow_month_encoded_past, default, prior_x_stress, campaign, overlap_default_clean, cpi_high_cellular, behavioral_favorability, emp_var_rate_sigmoid_slope | The 13 as-of features (stage3-features 2.0.0). |
| `folds` | 3 | Three tuning folds with three inner folds each. |
| `random_state` | 42 | Seed of folds and learner. |
| `margin` | 0.002 | Loss difference that counts as a tie in the fitting-side choice. |

**Frozen:** every fit derives it from its own fitting rows, so it is never set.

| Setting | Value | What it is |
|---|---|---|
| `cut` | learned | The learned cut on raw scores. |

**Unsupported:** it changes how a fit runs, not what it computes.

| Setting | Value | What it is |
|---|---|---|
| `n_jobs` | 1 | Threads of one fit. |

**Unsupported:** written into sealed code, which offers no argument for it.

| Setting | Value | What it is |
|---|---|---|
| `weighting` | - | Weight of the two classes: balanced. |

**Unsupported:** an estimator default that the corrected procedures never pass, so no setting reaches it.

| Setting | Value | What it is |
|---|---|---|
| `outer_bags` | library default | Models averaged into one. |
| `inner_bags` | library default | Bags inside a model. |
| `validation_size` | library default | Share kept to stop. |
| `early_stopping_rounds` | library default | Rounds without progress. |
| `early_stopping_tolerance` | library default | Least progress. |
| `smoothing_rounds` | library default | Smoothing rounds. |
| `interaction_smoothing_rounds` | library default | Smoothing rounds of pairs. |
| `max_leaves` | library default | Leaves per tree. |
| `min_samples_leaf` | library default | Fewest rows in a leaf. |
| `greedy_ratio` | library default | Greedy rounds. |
| `reg_lambda` | library default | L2 regularisation. |

</details>

<!-- end -->

#### Stage 4: Weighted formula

<!-- settings: glass stage4 -->

| Setting | Reference | Type and range | Meaning |
|---|---|---|---|
| `target_recall` | 0.7 | number, above 0 and at most 1 | Recall the LR vote and the EBM vote are each cut at. No estimator is trained: cuts and weights are computed again on fitting rows. PR 47 counts that as a fit. |
| `alpha` | 0.5 | number, 0 to 1 | Voter weights: 1 follows the Brier score only, 0 follows accuracy only. No estimator is trained: cuts and weights are computed again on fitting rows. PR 47 counts that as a fit. |

A change needs a refit of Stage 4. Reference values: PR 45 formula, in PR 47 Step 4A. Read by: find_recall_threshold, compute_hybrid_weights.

<details><summary>What cannot be changed here (5), and why</summary>

**Frozen:** a registered scientific choice. Changing it needs its own registration.

| Setting | Value | What it is |
|---|---|---|
| `inner_folds` | 3 (constant INNER_FOLDS) | Three inner folds for the fitting-side calls, seed 42. |
| `voters` | - | LR, router and EBM. A row the router leaves uncertain has two voters. |

**Frozen:** every fit derives it from its own fitting rows, so it is never set.

| Setting | Value | What it is |
|---|---|---|
| `weights` | learned | The learned voter weights and cuts. |

**Unsupported:** written into sealed code, which offers no argument for it.

| Setting | Value | What it is |
|---|---|---|
| `class_cut` | - | A row is called positive when its positive votes outweigh the others. Use policy.family = recall_target to move the class cut. |
| `min_weighted_confidence` | - | The formula's own abstention. PR 47 switches it off. Use the policy section to abstain. |

</details>

<!-- end -->

### OPAQUE settings

#### Stage 1: Neural network

<!-- settings: opaque stage1 -->

| Setting | Reference | Type and range | Meaning |
|---|---|---|---|
| **Network** |  |  |  |
| `n_layers` | 2 | whole number, 1 to 2 | Hidden layers. A second layer has half the width. |
| `width` | 16 | whole number, 1 or more | Units of the first hidden layer. |
| `activation` | relu | relu, tanh, logistic, identity | Activation function. |
| **Training** |  |  |  |
| `alpha` | ~2.268e-05 | number, 0 or more | L2 regularisation. |
| `learning_rate_init` | ~0.007814 | number, above 0 | Step size of Adam. |
| `batch_size` | 128 | whole number, 1 or more | Rows per gradient step. The estimator clips it to the rows of a fit, so a value above the smallest fit is refused. |
| `pos_ratio` | ~0.9964 | number, 0 or more | Subscribers are repeated until they reach this share of the non-subscribers. 0 switches it off. A ratio the rows already have would change nothing and is refused. |
| `max_epochs` | 200 | whole number, 1 or more | Most passes over the rows. |
| `patience` | 15 | whole number, 1 or more | Passes without a better validation AUC before a fit stops. |
| `val_fraction` | 0.15 | number, above 0 and below 0.5 | Share of a fit's rows kept to decide when to stop. |
| **Probability and cut** |  |  |  |
| `calibration_method` | sigmoid | sigmoid, isotonic | How scores become probabilities. PR 39 also had 'auto', for diagnostics only. |
| `threshold_beta` | 2.0 | number, above 0 | Weight of recall in the F-score that places the Stage 1 cut. Stage 3 is chosen with the resulting flags, so this cut is not a policy setting. |
| `threshold_grid` | [0.05, 0.5, 0.01] | [start, stop, step] between 0 and 1 | Cuts that are tried. |

A change needs a refit of Stages 1, 3 and 4. Reference values: PR 47 Step 2B registration. Read by: MLPClassifier, oversample_positives, Stage1MLPClassifier, early_stopping_split, calibration map, optimize_threshold_cv.

<details><summary>What cannot be changed here (10), and why</summary>

**Frozen:** a registered scientific choice. Changing it needs its own registration.

| Setting | Value | What it is |
|---|---|---|
| `features` | cellular_downturn, subscribe_rate_by_euribor_bin_past, subscribe_rate_by_dow_month_past | The three as-of features (stage1-features 3.0.0). |
| `cv_folds` | 10 | Folds of the nested out-of-fold scores. |
| `random_state` | 42 | Seed of folds and learner. |
| `stopping_isolation` | encoder-isolated (PR 44 R2) at every level: full fit, outer folds, inner folds; the learner's own stopping rows are checked equal to the excluded rows; best-epoch weights retained (unchanged) | The stopping rows never reach the encoder or the scaler of their own fit. |

**Frozen:** every fit derives it from its own fitting rows, so it is never set.

| Setting | Value | What it is |
|---|---|---|
| `cut` | learned | The learned cut. |

**Unsupported:** it is read, but it cannot do what its name promises.

| Setting | Value | What it is |
|---|---|---|
| `split_seed` | none | Own seed for the stopping rows. It moves the encoder's stopping rows and not the network's, so the isolation check then fails every fit. |

**Unsupported:** an estimator default that the corrected procedures never pass, so no setting reaches it.

| Setting | Value | What it is |
|---|---|---|
| `imbalance` | oversample (default of Stage1MLPClassifier.imbalance) | Handling of the rare class: oversampling. |

**Unsupported:** written into sealed code, which offers no argument for it.

| Setting | Value | What it is |
|---|---|---|
| `solver` | - | Optimiser: Adam, with scikit-learn's own moments. |
| `tuning` | - | Search for parameters inside the stage. PR 47 passes the registered ones and never searches. |

**Unsupported:** it changes how a fit runs, not what it computes.

| Setting | Value | What it is |
|---|---|---|
| `n_jobs` | -1 | Parallel folds. |

</details>

<!-- end -->

#### Stage 2: Random forest router

Two forests. Pass 1 routes likely non-subscribers, Pass 2 likely subscribers. The rest stay uncertain. The six floors are recounted as in GLASS.

<!-- settings: opaque stage2 -->

| Setting | Reference | Type and range | Meaning |
|---|---|---|---|
| **Pass 1, the rows it routes** |  |  |  |
| `min_precision_not_subscribe` | 0.95 | number, above 0 and at most 1 | Lowest share of non-subscribers among them. |
| `max_subscriber_leakage_rate` | 0.15 | number, 0 or more and below 1 | Largest share of all subscribers among them. |
| `max_subscriber_leakage_absolute` | none | whole number, 0 or more, or none (no limit) | Most subscribers among them. |
| `min_pass1_coverage` | none | number, above 0 and at most 1, or none (no floor) | Smallest share of all rows it must route. |
| `min_band_support_pass1` | 125 | whole number, 1 or more | Fewest rows. |
| **Pass 2, the rows it flags** |  |  |  |
| `min_precision_subscribe` | 0.3 | number, above 0 and at most 1 | Lowest share of subscribers among them. |
| `min_recall_subscribe` | none | number, above 0 and at most 1, or none (no floor) | Smallest share of the subscribers it must find. |
| `recall_denominator` | global | global, remainder | Which subscribers that share counts: all, or those Pass 1 leaves. Read only when min_recall_subscribe is set. |
| `min_band_support_pass2` | 75 | whole number, 1 or more | Fewest rows. |
| **Pass 1 forest** |  |  |  |
| `n_estimators` | 650 | whole number, 1 or more | Trees. |
| `max_depth` | 6 | whole number, 1 or more, or none (no limit) | Deepest split. |
| `min_samples_leaf` | 12 | whole number, 1 or more | Fewest rows in a leaf. |
| `max_features` | ~0.3999 | number, above 0 and at most 1, or sqrt, log2, or none (all) | Features tried per split: a share, or a rule. |
| `minority_weight` | ~1.3 | number, above 0 | Extra weight of a subscriber. |
| `class_weight` | balanced | balanced, balanced_subsample, or none (equal) | Weight of the two classes. |
| **Pass 2 forest** |  |  |  |
| `pass2_n_estimators` | same | whole number, 1 or more, or same | Trees. 'same' follows the Pass 1 forest. |
| `pass2_max_depth` | same | whole number, 1 or more, or same, or none (no limit) | Deepest split. 'same' follows the Pass 1 forest. |
| `pass2_min_samples_leaf` | same | whole number, 1 or more, or same | Fewest rows in a leaf. 'same' follows the Pass 1 forest. |
| `pass2_max_features` | same | number, above 0 and at most 1, or same, sqrt, log2, or none (all) | Features tried per split: a share, or a rule. 'same' follows the Pass 1 forest. |
| `pass2_minority_weight` | same | number, above 0, or same | Extra weight of a subscriber. 'same' follows the Pass 1 forest. |
| `pass2_class_weight` | same | same, balanced, balanced_subsample, or none (equal) | Weight of the two classes. 'same' follows the Pass 1 forest. |

A change needs a refit of Stages 2, 3 and 4. Reference values: PR 37 profile and contract. Read by: OperatingConstraints, RandomForestClassifier.pass1, RandomForestClassifier.pass2.

<details><summary>What cannot be changed here (19), and why</summary>

**Frozen:** a registered scientific choice. Changing it needs its own registration.

| Setting | Value | What it is |
|---|---|---|
| `predicates` | nsd_cold, nsd_warm, nsd_elevated, nsd_hot, jed_cold, jed_transition, jed_warm, jed_hot, cci_low, cci_dead_mid, cci_hot1, cci_valley, cci_hot2, eci_cold, eci_mid, eci_warm, eci_hot, dow_cold, dow_low, dow_mid, dow_hot, behav_cold, behav_baseline, behav_warm, behav_hot, campaign_fresh, campaign_moderate, campaign_heavy, cpi_cellular | The 29 ordered bins the forests read (stage2-router-bins 2.0.0). |
| `mode` | two_pass | Two passes. |
| `n_oof_folds` | 5 | Folds of the out-of-fold scores both cuts are solved on. PR 38's fit status expects five. |
| `eligibility` | nested_t1 | Pass 2 learns on the rows Pass 1 leaves, each row judged without its own label. |
| `eligibility_folds` | 5 | Folds of that judgement. |
| `stratify_oof` | true | Folds keep the subscriber rate. |
| `remainder_min_size` | 500 | Fewest rows Pass 2 may learn on. |
| `random_state` | 42 | Seed of folds and forests. |

**Frozen:** every fit derives it from its own fitting rows, so it is never set.

| Setting | Value | What it is |
|---|---|---|
| `cuts` | learned | The two learned cuts, one per forest. |

**Unsupported:** it is read, but it cannot do what its name promises.

| Setting | Value | What it is |
|---|---|---|
| `validate_nested` | false | Extra nested check. The router refuses it together with the corrected inner-fold features. |

**Unsupported:** it is stored, and no code reads it.

| Setting | Value | What it is |
|---|---|---|
| `n_inner_folds` | 5 | Folds of that extra check. |
| `require_band_ordering` | true | Order of the two cuts. It belongs to the single-forest router. The two cuts here belong to different scores. |

**Unsupported:** an estimator default that the corrected procedures never pass, so no setting reaches it.

| Setting | Value | What it is |
|---|---|---|
| `criterion` | library default | Split criterion. |
| `min_samples_split` | library default | Fewest rows to split. |
| `bootstrap` | library default | Sampling of rows. |
| `max_samples` | library default | Rows per tree. |
| `max_leaf_nodes` | library default | Most leaves. |

**Unsupported:** it changes how a fit runs, not what it computes.

| Setting | Value | What it is |
|---|---|---|
| `n_jobs` | -1 (default of ForestTrainer.n_jobs) | Threads of a forest. PR 47's workers cap it at one. |
| `verbose` | false | Printed progress. |

</details>

<!-- end -->

#### Stage 3: XGBoost

<!-- settings: opaque stage3 -->

| Setting | Reference | Type and range | Meaning |
|---|---|---|---|
| **Model** |  |  |  |
| `weighting` | selected | selected, balanced, unweighted | Class weights: chosen on fitting rows by PR 47's rule, or one choice for every context. A fixed weighting needs no choice, so Stage 3 then stops depending on Stages 1 and 2. |
| `n_estimators` | 1600 | whole number, 1 or more | Trees. |
| `learning_rate` | ~0.006623 | number, above 0 | Step size of the boosting. |
| `max_depth` | 5 | whole number, 0 or more | Deepest split. 0 is no limit. |
| `min_child_weight` | ~7.062 | number, 0 or more | Least weight in a leaf. |
| `subsample` | ~0.7975 | number, above 0 and at most 1 | Share of rows per tree. |
| `colsample_bytree` | ~0.6596 | number, above 0 and at most 1 | Share of features per tree. |
| `reg_lambda` | ~0.004825 | number, 0 or more | L2 regularisation. |
| **Probability and cut** |  |  |  |
| `calibration_method` | isotonic | isotonic, sigmoid | How scores become probabilities, where calibration is applied. |
| `force_calibration` | false | true, false | Calibrate always, not only above the error limit. |
| `ece_threshold` | 0.05 | number, 0 to 1 | Calibration error above which scores are calibrated. Read only when force_calibration is false. |
| `ece_bins` | 10 | whole number, 2 or more | Bins of that error. Read only when force_calibration is false. |
| `threshold_beta` | 2.0 | number, above 0 | Weight of recall in the F-score that places the Stage 3 cut. |
| `threshold_low` | 0.1 | number, above 0 and below 1 | Lowest cut that is tried. |
| `threshold_high` | 0.9 | number, above 0 and below 1 | Highest cut that is tried. |
| `threshold_steps` | 81 | whole number, 2 or more | Number of cuts tried. |

A change needs a refit of Stages 3 and 4. Reference values: PR 47 Step 2B rule, PR 47 Step 2B registration. Read by: XGBClassifier, Stage3Calibrator, F2ThresholdSelector.

<details><summary>What cannot be changed here (16), and why</summary>

**Frozen:** a registered scientific choice. Changing it needs its own registration.

| Setting | Value | What it is |
|---|---|---|
| `features` | joint_economic_decay, euribor3m_sigmoid_slope, economic_curvature_intensity_past, cons.conf.idx, age, dow_month_encoded_past, default, prior_x_stress, campaign, overlap_default_clean, cpi_high_cellular, behavioral_favorability, emp_var_rate_sigmoid_slope | The 13 as-of features (stage3-features 2.0.0). |
| `folds` | 3 | Three tuning folds with three inner folds each. |
| `random_state` | 42 | Seed of folds and learner. |
| `margin` | 0.002 | Loss difference that counts as a tie in the fitting-side choice. |

**Frozen:** every fit derives it from its own fitting rows, so it is never set.

| Setting | Value | What it is |
|---|---|---|
| `cut` | learned | The learned cut on raw scores. |

**Unsupported:** it changes how a fit runs, not what it computes.

| Setting | Value | What it is |
|---|---|---|
| `n_jobs` | 1 | Threads of one fit. |

**Unsupported:** written into sealed code, which offers no argument for it.

| Setting | Value | What it is |
|---|---|---|
| `objective` | binary:logistic | Loss. |
| `tree_method` | - | Tree construction: histograms. |

**Unsupported:** an estimator default that the corrected procedures never pass, so no setting reaches it.

| Setting | Value | What it is |
|---|---|---|
| `gamma` | library default | Least gain of a split. |
| `reg_alpha` | library default | L1 regularisation. |
| `max_bin` | library default | Histogram bins. |
| `max_delta_step` | library default | Largest step of a leaf. |
| `colsample_bylevel` | library default | Share of features per level. |
| `colsample_bynode` | library default | Share of features per split. |
| `scale_pos_weight` | library default | Weight of a subscriber. |
| `early_stopping_rounds` | library default | Rounds without progress. |

</details>

<!-- end -->

#### Stage 4: Meta-XGBoost

<!-- settings: opaque stage4 -->

| Setting | Reference | Type and range | Meaning |
|---|---|---|---|
| `proposals` | 12 parameter sets | list of parameter sets, each with all seven names | Parameter sets that compete on the inner folds. The best mean F2 at 0.5 wins. One set means no search. PR 47 uses the twelve sets PR 43 drew. |
| `class_cuts` | [0.1, 0.2, ~0.3333, 0.5] | list of cuts between 0 and 1 | Cuts the class decision is chosen from: fewest FP + 2 FN on fitting rows. The fitting-side scores of the winning set are stored, so no model is fitted. |

`proposals` needs a refit of Stage 4. `class_cuts` needs no fit. Reference values: PR 47 Step 4A registration. Read by: MetaXGBEstimator, full_cut.

<details><summary>What cannot be changed here (8), and why</summary>

**Frozen:** a registered scientific choice. Changing it needs its own registration.

| Setting | Value | What it is |
|---|---|---|
| `inner_folds` | 3 (constant INNER_FOLDS) | Three inner folds, seed 42. |
| `features` | stage1_proba, stage2_proba, stage2_pass1, stage2_pass2, stage2_abstain, stage3_proba | The six Stage 4 channels. |
| `random_state` | 42 (constant SEEDS.meta) | Seed of the learner. |

**Frozen:** every fit derives it from its own fitting rows, so it is never set.

| Setting | Value | What it is |
|---|---|---|
| `winner` | learned | The winning set and its cut. |

**Unsupported:** written into sealed code, which offers no argument for it.

| Setting | Value | What it is |
|---|---|---|
| `weighting` | - | Weight of the two classes: balanced. |
| `colsample_bytree` | 1.0 (default of MetaXGBSearchSpace.colsample_bytree) | Share of features per tree. |
| `selection_score` | - | What the sets compete on: mean F2 at 0.5. |

**Unsupported:** it changes how a fit runs, not what it computes.

| Setting | Value | What it is |
|---|---|---|
| `n_jobs` | 1 (default of MetaXGBEstimator.n_jobs) | Threads of one fit. |

</details>

<!-- end -->

### Commands

Python: `from cascade_workbench.configuration import WorkbenchConfig`. Terminal: `python -m cascade_workbench config ...`, from `prototype/bank_pipeline`. Both use the same code and give the same identities.

| Purpose | Python | Terminal |
|---|---|---|
| What there is | `architectures()`, `profiles("glass")` | `config architectures`, `config profiles glass` |
| Get a configuration | `WorkbenchConfig.reference("opaque")` | `opaque` |
| | `WorkbenchConfig.profile("opaque", "balanced")` | `opaque:balanced` |
| | `WorkbenchConfig.preserved("R-1")` | `pr48.R-1` |
| | `WorkbenchConfig.load("trial.json")` | `trial.json` |
| Change it | `config.override(stage3={"max_depth": 4})` | `--set stage3.max_depth=4`, `--changes FILE` |
| Leave the router out | `config.bypass_stage2()` | `--bypass-stage2` |
| Look at it | `config.describe()`, `config.describe(stage=2)`, `config.describe(stage=2, detail=True)` | `config describe opaque --stage 2 --detail` |
| Every effective value | `config.values()`, `config.describe(detail=True)` | `config show opaque` |
| What it is worth | `config.status()` | `config status opaque` |
| Check it | `config.validate()` | `config validate opaque` |
| Compare | `new.compare(old)` | `config compare trial.json opaque` |
| Plan | `config.preview()`, `config.preview(fold=0)`, `config.preview(check=True, detail=True)` | `config preview opaque --fold 0 --check --detail` |
| Save | `config.export("trial.json")` | `config export opaque trial.json` |

- Every view is text with the same content as plain data: `.data` in Python, `--json` or `--out FILE` in the terminal.
- Exit codes: 0 fine, 1 refused, 2 `--check` found files missing.
- Nothing that is shared can be edited. `override` returns a new configuration, the schema and the profiles are read-only, and what any of them hands out is a copy.

### Experiments

`cascade_workbench/experiments.py` runs a configuration. The [guide](developer_guide.md#9-run-an-experiment) shows it by example. `lab` is a folder of experiments, `x` one of them, and PART is `--fold 0`, `--context outer_0` or nothing for all five folds.

| Purpose | Python | Terminal: `python -m cascade_workbench experiment ...` |
|---|---|---|
| Open a folder | `lab = Experiments(folder, store=...)` | `--folder DIR`, `--store DIR` with any command |
| Name an experiment | `x = lab.experiment(config, fold=0)`, `context="outer_0"`, `again="scores"` | `opaque --fold 0`, `--context outer_0`, `--again scores` |
| See what a run would do | `x.review()`, `x.review(3)` | `review opaque PART --stage 3` |
| Run it | `x.run(confirm=code)`, `x.run(3, confirm=code)` | `run opaque PART --confirm CODE` |
| Fit only the router that scores new rows, without the cross-fit that Stage 4 learns from | `x.run("router", confirm=code)` | `run glass --context outer_0 --again stage2 --stage router --confirm CODE` |
| Do it once more, as a repeated attempt | `x.run(fresh=True, confirm=code)` | `--fresh` |
| Try a step that failed again, and keep the rest | `x.run(retry=True, confirm=code)` | `--retry` |
| Look at it, also at the accepted results it uses | `x.result()`, `x.stage(3)`, `x.table(0)`, `x.load("outer_0.mlp")` | `result opaque PART --stage 3` |
| Score it with the outer labels | `x.evaluate()` | `evaluate opaque PART` |
| Once that has finished, the rows that it scored with their labels, for ranking and calibration curves. This counts as another outer scoring | `curves.evidence(x)` | – |
| Compare | `x.compare()`, `x.compare(other)` | `compare opaque PART --with other.json` |
| Refit of the reference against the accepted models | `x.agreement()` | `agreement opaque PART` |
| Earlier attempts | `lab.list()`, `lab.attempt(id)`, `lab.open(id)`, `lab.counts()` | `list`, `show ID`, `counts`. An ID also stands for its experiment |

Exit codes: 0 fine, 1 refused or failed, 2 accepted results are missing, 130 interrupted. `--json` prints the data alone and `--out FILE` saves it, in a new file outside the places that experiments have to stay out of. `review`, `run` and `evaluate` take `fresh` and `retry` alike.

**Modes.** `review()` names the mode of a run, and every attempt records it:

| Mode | What it does | Trains | Reads outer labels |
|---|---|---|---|
| inspection | Nothing is left to run. Every view is inspection too | no | no |
| features | Builds the rows and feature states of a context | no | no |
| replay | Uses stored scores again. Cuts are locked on fitting rows, and no model runs | no | no |
| inference | Stored models score development rows again | no | no |
| training | Fits models. Needs the code of its review | yes | no |
| evaluation | Scores locked actions. Every use is counted | no | yes |

New customer rows are not part of an experiment. `reference.load("corrected_opaque", "inference")` gives the frozen reference for them, with its native calls.

**Steps.** Every result belongs to a step, and `load(step)` opens it. `x.load("outer_0.mlp", "oof_proba")` takes one of several:

| Step | What it is | What it holds |
|---|---|---|
| `outer_0.pool` | The rows of a context, with their history and first eligible day | `pool`, `fit_rows`, `history_rows` |
| `outer_0.stage3_block` | The Stage 3 features by inner fold | `block`, `rows`, `tune_fold` |
| `outer_0.lr`, `outer_0.mlp` | Stage 1 with its calibration and cut | `stage`, `oof_proba`, `oof_flag`, `rows` |
| `outer_0.glass_crossfit`, `outer_0.rf_crossfit` | The router's out-of-fold decisions, which only the Stage 3 choice reads | `decision`, `pred`, `confidence`, `rows` |
| `outer_0.glass_router`, `outer_0.rf_router` | The router that scores | `router` |
| `outer_0.ebm_lock`, `outer_0.xgb_lock` | The Stage 3 choice, with the out-of-fold scores of every option | `lock` |
| `outer_0.ebm_producer`, `outer_0.xgb_producer` | Stage 3 with its calibration and cut | `producer` |
| `pair_0_1.opaque.score_b1` | A block that the context left out, scored by its three stages | a table |
| `stage4.fold0` | The Stage 4 model of a fold and its fitting-side scores, for GLASS with its calls and cut | `classifier`, `score`, `u`, and for GLASS `decision` |
| `class_cut.fold0` | The class cut of OPAQUE, and its calls on the fitting rows | `cut`, `decision`, `score`, `u` |
| `reliability.fold0` | How reliable its calls are. Only there if Stage 4 is your own and the policy orders calls by reliability | `reliability`, `eta` |
| `policy.fold0` | The cuts of the policy, and the final actions of the rows the fold kept out | a table |
| `evaluation` | The measures | the record |

**When a result is used again.** Each step has a contract: the settings it reads, the rows, the code, Python and the packages, the seeds, and the results it was made from. A stored result is used if its contract is the same, if its files still have their recorded digests, and if everything it was made from is used as well. An accepted result is known by the receipt that PR 47 sealed. Names, folders and dates play no part. After a parent has changed, everything made from it is refused, and the review names the stage and the reason. An experiment stays on the results it was built on, also if another one computes a shared step again.

**A confirmation** stands for the execution specification, the stage that was asked for, the steps and fits that were shown, each fit once, and the receipt of every finished result they read. The specification covers the configuration, the part of the data, the plan, both Stage 2 contracts, the rows, the code, the environment and the seeds. A receipt names the receipts it was made from, so nothing further up can be exchanged unnoticed. After an interruption the same code covers the steps that never finished, if they read the results that were reviewed or those that runs under this code have made. A result that was finished and then lost needs a new review, and so does one that another code or another experiment has made in its place.

**A comparison** takes two experiments on the same rows, labels and folds. In each fold every row has to stand once and at the same place in both. Other rows, a missing or a repeated one, or another order stop the whole comparison, the measures included. A fold whose rows cannot be read is left out of it, with its measures.

**When a worker ends.** Ctrl+C, a stop button and an ordinary end stop it with everything it has started. If the calling process is killed or its window is closed, the worker has to notice that itself. On Linux it can. On Windows it needs `psutil`, a dependency of `ipykernel` in `requirements.txt`. Without it a worker cannot see that its caller was killed: it goes on until its last step is done, and the attempt already counts as interrupted. `review()` says so. A solver that runs when the worker ends that way is also only found with `psutil`.

**Where results go.** Into the folder of the lab, and nowhere else. A folder is refused if it is in the repository, in a store, among the accepted notebook copies, in the folder of the gate results or in a place named in `CASCADE_WORKBENCH_PROTECTED`. A backup or an evidence package that nobody configured is recognised by its `MANIFEST.json` or `SHA256SUMS.txt` together with the files that the list names. The name of the list alone protects nothing. A PR 48 backup also states in its manifest which folder it is, and that folder stays protected whatever else lies in it. Links, junctions and `..` are followed first, and a protected folder is recognised under another name too. Every attempt has a new folder, every file is new, and the receipt of a step is written last. There is no option to overwrite and no command to delete or reset. Two attempts can run at the same time, and share only the history, which is locked for each entry. The same experiment never runs twice at once, unless a repeated attempt is asked for.

**What a step fitted** is counted in any case. Fits of a step that failed are in its failure record, and a stopped worker has reported every fit it finished.

### Files and identity

- **Identity.** A digest of the arm, the architecture, the registrations and every effective setting, after inherited values are filled in. Names, notes and the way a configuration was made are left out. Two configurations with one identity can share computations, and nothing else follows from it: only `reference()` returns the reference.
- **File.** Plain JSON: the profile it started from, each change with its name and note, the effective values and digests. Loading builds the configuration again and refuses the file unless everything it states comes out the same. Another schema version, other registrations, an unknown field or an edited value is refused. A file cannot state its own status, so a loaded configuration is always an experiment.
- **Saving** never replaces a file and refuses folders that hold records, artifacts or code.
- **Schema.** Version 1.0.0, in `cascade_workbench/schema.py`. It holds no reference value, only where to read each one.
- **Plan.** A preview also gives the part of an [execution specification](pr49_planning.md#6-execution-identities-and-counting) that is known before anything runs. It names the experiment and states both Stage 2 contracts. Rows, code and environment come with an experiment, and time with an attempt. Looking at, checking, saving or planning a configuration creates no attempt and no outer-scoring event, and leaves K as it is.

### Limits

- **No plan promises that its fits will succeed.** A router can find no rules that meet its floors, and then the run stops with that reason.
- **Settings are proven to work, not to be good.** For every editable setting a test changes one value and runs the stage that reads it on synthetic rows. It then finds the change in what came out: trees, layers, rules, maps, cuts, weights, refusals or actions. That says nothing about which value is better.
- **A refit of the reference need not repeat the accepted models.** OPAQUE's `outer_0` did on the research machine, in every compared value ([record](../cascade_workbench/records/step3b_acceptance.json)). Elsewhere XGBoost can draw other rows and features with the same seed. GLASS depends on time-limited solves, and OPAQUE's choice of class weights can depend on fitting times. `agreement()` shows what differs.
- **PR 49 fits no model on the full population.** A plan for it can be looked at and not run.
- **A setting can be read and still change no call.** Stage 4 reads the scores of Stages 1 and 3, not their flags. The cuts that make those flags reach a call only through the Stage 3 choice. Once that choice is fixed, they change what Stages 1 and 3 report about themselves and nothing after them, although the plan still fits those stages again.
- **Development evidence only.** Every row was used by earlier results. No experiment is qualified, adopted or cleared for new customers by being configured.
- **No selective policy covers new rows.** Its cuts belong to development folds and are never averaged.
- **The reproduction gate is not needed** to look at, compare or plan configurations. `--check` reports its state. Without a [passed gate](../cascade_workbench/README.md#the-reproduction-gate), results are labelled diagnostics.
- **Some meaningful settings are written into sealed code.** The table says where, and why no adapter gets around it.

| Setting | Where it is fixed | What it would take |
|---|---|---|
| GLASS rule search: beam of 100 rules, order and coverage limits of the rules | The router builds its generator without passing them | An argument in the sealed router |
| GLASS solver: 300 seconds per solve, optimality gap 0 | A constant and a literal of the rule selector. The rules that accept a fit without a proven optimum (PR 38 and PR 47) were made for this limit | An argument, and a new acceptance rule |
| Logistic regression: solver, iteration limit, class weight | Literals of its training function | An argument in the sealed trainer |
| Class weights of the EBM and of Meta-XGBoost, tree method of XGBoost | Literals of their training functions | An argument in the sealed trainers |
| Library defaults, such as EBM bags or XGBoost `gamma` | The estimators are built without them | An argument in the sealed builders |
| Predicates, bins and features | Registered feature contracts | A new contract version |

An adapter could only replace sealed code while it runs. The run would then record the identity of code it did not use, so none is offered. Each of these needs a change of the sealed file with its own registration. Four limits had a sound adapter, which calls sealed code with other arguments, and they are supported: changed Stage 2 floors, a fixed Stage 3 choice, other class cuts in Stage 4, and the GLASS formula without a router.

## PR 45 baseline surface

The authoritative values are in the PR 45 `baseline_specification` record (`feature_research.arbiter_baseline`). This part names the settings, their class and where their values come from; it does not copy values that a record already holds.

### Configuration classes

| Class | Meaning | How it changes |
|---|---|---|
| Frozen scientific reference | The PR 45 baseline: the values every later comparison is measured against | Only by a new registered version and evaluation; the baseline itself is never edited |
| Experimental research configuration | Registered research settings: Step 5A operating profiles, research comparators, coverage prescriptions | Reported with their registered role; never adopted by being selected in a notebook |
| Adjustable developer control | Settings a developer may vary to explore or report: review-cost sensitivity, coverage prescription from the registered grid, choice among documented policies | Results carry the status of the policy chosen; adjustment alone never validates anything and never uses test outcomes |
| Candidate production preset | A named policy with a documented operating range, adoption status and transfer status | Becomes deployable only when adopted under registered criteria and its own transfer is cleared |
| Deployment-validated policy | Adopted and its own transfer cleared | **None**, through PR 48 |

### Stage settings

| Stage | Setting | GLASS | Black-box (OPAQUE) | Class |
|---|---|---|---|---|
| 1 | Model and hyperparameters | Calibrated logistic regression | MLP | Frozen (pinned artifact and sidecars) |
| 1 | Feature contract | `stage1-features` 2.0.0 | same | Frozen |
| 1 | Calibration and output | Calibrated probability to Stage 4 | as recorded in the MLP sidecar | Frozen |
| 1 | Fold plan | Ten folds, seed 42 | same | Frozen |
| 2 | Router | Symbolic GLASS Router (PR 37 profile) | Random-forest router (PR 37 profile) | Frozen |
| 2 | Routing constraints | Stage 2 contract `pr37-stage2-primary` 1.0.0; evaluation protocol `pr38-stage2-evaluation` 1.0.0 (Pass 1 leakage and Pass 2 precision obligations) | same | Frozen |
| 2 | Route states and Stage 4 inputs | Pass 1, Pass 2, uncertain; router score and route base rate | same | Frozen |
| 2 | Binning | `stage2-binning` | same | Frozen |
| 3 | Model | EBM with three interaction pairs | XGBoost | Frozen |
| 3 | Feature contract | 13 ordered features | same | Frozen |
| 1–3 | Folds and producers | Shared five-fold Stage 2/3 plan; six producers reused unchanged in Commit 2 | same | Frozen for PR 46 |
| 4 | Arbiter | Original formula (recall 0.70, alpha 0.50) | Searched Meta-XGBoost (twelve proposals, F2 at 0.5) | Frozen reference |
| 4 | Evidence representation | Stage 1 and Stage 3 votes at learned cuts, router vote, routing gate | Six channels: Stage 1 and Stage 3 probabilities, router probability and Pass 1, Pass 2 and abstain flags | Frozen reference |
| 4 | Class decision | Native vote: positive when positive weighted votes outweigh negative ones | Raw score ≥ class cut chosen on training-side predictions from {0.10, 0.20, 1/3, 0.50} (sealed nested cuts 0.50) | Frozen reference |
| 4 | Confidence | Distance from the implied class threshold (two-cut policies); winning vote retired | Distance from the implied class threshold | Experimental |
| 4 | Call and auto-reject cuts | Two-cut profiles, locked per training partition | same | Experimental |
| 4 | Review budget | 0, 2% or 5% per class (Step 5A); coverage grid 10–100% for PR 46 and PR 51 research | same | Experimental; budgets are not permanent limits |
| 4 | Review cost | 0.25 primary; 0.10 and 0.50 sensitivity | same | Adjustable for reporting |

### Operating policies and presets

The policy definitions below come from supplement 1.1.0. Effective recall (ER) and coverage are pooled over the Step 5A outer folds at a 2% budget. Transfer status comes from the Step 5B pool on the PR 43 simulated holdout.

| Policy | Definition | GLASS: ER / coverage | GLASS: status | OPAQUE: ER / coverage | OPAQUE: status | Deployment-validated |
|---|---|---|---|---|---|---|
| Native full coverage | No review band | 0.694 / 1.000 | Adopted baseline; transfer **failed** | 0.616 / 1.000 | Adopted baseline; transfer **inconclusive** | No |
| Recall-oriented, 2% | Target R_ref − 0.02 | 0.673 / 0.998 | Registered primary, not adopted: below the native-recall floor (0.6730 vs 0.6740); transfer failed | 0.594 / 0.987 | Not adopted (0.5943 vs 0.5958); transfer inconclusive | No |
| Balanced, 2% | Target R_ref − 0.10 | 0.594 / 0.992 | Candidate preset, not adopted by design; transfer failed | 0.546 / 0.996 | Candidate preset, not adopted by design; transfer inconclusive | No |
| Precision-oriented, 2% | Target R_ref − 0.20 | 0.506 / 0.993 | Candidate preset, not adopted by design; transfer inconclusive | 0.465 / 0.998 | Candidate preset, not adopted by design; transfer inconclusive | No |

These historical preset ranges cover the 2% budget only. The PR 46 operating landscape and full-coverage selections are documented separately in the [research handoff](../research_logs/pr46/README.md#commit-6--selection-and-limitations).

### Full-population artifacts (PR 45 Commit 6)

`feature_research.arbiter_freeze` fits each selected procedure once on all training rows and locks every policy above on full-population inner predictions. The artifacts are `models/pr45/<run>/{glass,blackbox}_stage4_baseline.joblib`, identified by SHA-256 in that run's `artifact_freeze` record. GLASS reuses the PR 39 GLASS Arbiter's cuts and weights, which PR 43 reproduced exactly; black-box carries its own full-population Meta-XGBoost choice. Both are loadable and executable through the production scorers. New rows must carry the full-population producers' outputs, scored at the full-population router base rate recorded in each artifact, never a training fold's rate (`arbiter_freeze.score(..., new_rows=True)`). Neither is deployment-validated, and the full-population locks inherit each policy's transfer status.

## Rules

- No configuration is described as production-ready unless it is deployment-validated. No PR 45 baseline, PR 46 research reference, PR 47 corrected cascade or PR 48 candidate has deployment validation.
- Changing a frozen setting creates a new configuration identity, which needs registered evaluation; it never replaces the baseline silently.
- A preset keeps its own adoption and transfer status. Clearing one policy never extends to another.
- Developer controls never use test outcomes. Training-side cuts are applied unchanged to evaluation rows.
- A coverage prescription uses the reference confidence cut or a selection procedure registered before evaluation (for example an exact two-cut policy or an independent reliability estimator). Either way it selects on fitting-local predictions only.
- Matching coverage on evaluation rows is descriptive. It never produces a lock, adoption evidence or transfer clearance.
- The baseline, `reference` and every preset run Stage 2 under its frozen routing contract. A prescription it cannot meet is reported as unavailable; its thresholds are never moved to meet it. A PR 49 `custom` experiment may vary the supported routing floors, as a new development configuration.
- Research comparators keep their roles: the Linear Arbiter (rejected), normalized GLASS (comparable), the routing variants (not advanced), the operating profiles and the historical abstention mechanisms. They stay available for PR 46 and PR 51.
