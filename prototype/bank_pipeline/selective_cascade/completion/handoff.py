"""What PR 48 hands on: the unresolved limitations with their readings and owners, the findings that look promising but are
not stable enough to claim, and what each later pull request receives. Statements only; every number in the report comes
from a record. The numbering of historical identifiers is kept (``contrasts.pr49`` is executed by PR 51)."""
from __future__ import annotations

from typing import Any, Dict, List

PRINCIPLE = "Equal opportunity to perform is more important than identical configuration."
#: the seven things the roadmap and the owner's instructions ask to keep apart
FRAMING = {
    "comparable selection opportunities": "both arms used the same rows, folds, fitting-lock rule and tie rules, and their own "
                                          "registered floors and ceilings",
    "architecture-specific operating points": "each policy keeps the point its own fitting rows locked; no common threshold "
                                              "was imposed and none was matched on outer rows",
    "unequal realized search effort": "the arms ran different numbers of configurations and fits; the ledger states them",
    "statistical qualification": "the contract's criteria, met by no executed policy",
    "individual-axis advantages": "a paired lower bound above zero on one axis against one comparator; it supports a "
                                  "retention label, not a replacement",
    "economic utility": "not assessed: no value, cost or business threshold was computed",
    "deployment readiness": "conferred on no system: no evidence on unexposed or later rows exists"}
LIMITATIONS: List[Dict[str, str]] = [
    dict(id="exposed rows", what="Every PR 47 and PR 48 number describes 32,033 training-side outer rows that earlier work had "
         "already used.", reading="Development evidence. It supports no claim of independent or chronological generalization.",
         owner="PR 53"),
    dict(id="no exact comparator", what="No comparator met every floor exactly on the outer rows, and GLASS C_std has no "
         "feasible lock in any fold.", reading="The registered primary claim could not be assessed for any policy. R-1 is "
         "inconclusive for this reason, not because it lost.", owner="PR 50"),
    dict(id="reference chosen on outer rows", what="PR 47 chose each arm's kept selective reference on the outer rows it "
         "describes.", reading="Its values are flattered, which makes the PR 48 comparison conservative. No full-population "
         "lock of it exists.", owner="PR 51 (not eligible on test rows); Phase 3 registers a lock before using it"),
    dict(id="search effort", what="The arms used different numbers of configurations, fits and seconds.",
         reading="No result is either architecture's ceiling.", owner="PR 53"),
    dict(id="inherited tuning", what="The PR 37 forest profile was tuned on all training rows. The GLASS rule gates and router "
         "configuration come from PRs 33-38, set with historical out-of-fold results visible.", reading="OPAQUE-A0, A0-L and "
         "every GLASS policy carry that exposure. GLASS verdicts hold under the inherited PR 38 router configuration only.",
         owner="PR 53 (Stage 2 configuration study)"),
    dict(id="three candidates per arm", what="Three policies per arm reached outer scoring, and the axis intervals are not "
         "adjusted for that.", reading="Each axis advantage had three chances to appear.", owner="PR 50"),
    dict(id="folds without a lock", what="GLASS-A0, G-1 and A0-L each have a fold with no feasible lock.", reading="Their outer "
         "values are descriptive traces. Meeting a floor on the outer rows does not repair the missing lock.", owner="PR 50"),
    dict(id="unassessable screen", what="GLASS-A0's fold 3 could not be screened for feature regions.", reading="The screen is "
         "negative where it could be read. Feature-conditioned abstention stays unopened, not refuted.", owner="PR 53"),
    dict(id="standalone models not stored", what="PR 47 kept the standalone cells' raw scores but not their fitted models.",
         reading="R2 and C_std rest on authenticated stored scores. The step from raw rows to those scores is not replayed.",
         owner="PR 52"),
    dict(id="no PR 48 artifact", what="No PR 48 architecture has a full-population fit.", reading="New rows cannot be scored with any of them. The "
         "designated policies exist as five fold models each.", owner="Phase 3, by its own registration"),
    dict(id="conditional intervals", what="Every interval takes the fitted upstream models and the fixed folds as given.",
         reading="Refit and temporal variability are not covered.", owner="PR 53"),
    dict(id="missing crossover cell", what="Searched Meta-XGBoost on the historical GLASS upstream has no full-population fit.",
         reading="The 2 x 2 crossover is incomplete on test rows until PR 51 registers and fits it.", owner="PR 51"),
    dict(id="temporal validity", what="PR 42's temporal handoff and the deferred past_density comparison are open.",
         reading="As-of features remove leakage. They do not show stability over time.", owner="PR 53"),
    dict(id="abstention is predictive", what="An abstention says the evidence did not support an automatic call.",
         reading="It is not a decision not to contact a customer, and no policy used contact outcomes or duration.",
         owner="Phase 3"),
    dict(id="never-written evidence", what="GLASS-A0's pre-gate candidate pools and per-candidate rejection reasons were never "
         "stored, nor was a full package lock.", reading="They cannot be recovered. Every value a decision used is preserved.",
         owner="disclosed; nothing is owed"),
    dict(id="two historical tests", what="Two tests older than Commit 6 are not green: the pinned notebook-manifest test allows two "
         "notebooks without an accepted execution and PR 48 has two more, and one Stage 2 test fails after PR 47's recovery tests in "
         "the same process.", reading="Neither touches a result. The first is a registered exception of the regression and fails at "
         "Commit 5 too. The second passes in its own process; a test fixture leaves a recording hook behind.",
         owner="PR 50, which may change the pinned tests together with PR 47's identity check"),
    dict(id="backup on the same drive", what="The second copy of the stores is on the drive that holds the originals.",
         reading="It protects against deletion and corruption, not against losing the drive.", owner="repository owner")]
UNSTABLE: List[Dict[str, str]] = [
    dict(policy="R-1", finding="more coverage than C_ref with better precision, recall and selective risk, each with a paired "
         "lower bound above zero", gap="no exact comparator exists, most of Pass 2's few outer positive calls were wrong, "
         "and folds 2 and 4 issued through the filter only"),
    dict(policy="OPAQUE-B0", finding="the most automatic coverage of any OPAQUE policy", gap="precision and NPV stop just under "
         "their floors, and it failed R1, R2 and enrichment"),
    dict(policy="OPAQUE-A0", finding="the highest NPV of any executed policy", gap="precision stops just under its floor, coverage "
         "is much lower, it failed R1, R2 and enrichment, and its forest profile saw every training row"),
    dict(policy="GLASS-A0 and G-1", finding="every pooled floor met on the outer rows", gap="one and three folds have no feasible "
         "lock, so there is no locked policy to claim anything for"),
    dict(policy="A0-L", finding="more coverage than OPAQUE-A0 with recall and NPV above their floors", gap="fold 1 has no feasible "
         "lock and precision stops just under its floor")]
OWNERS: Dict[str, Dict[str, Any]] = {
    "PR 49": dict(owns="Comparison-ready notebooks and developer configuration for the corrected references",
                  receives="the corrected PR 47 bundles, the corrected execution paths replayed here, the evidence notebook as a "
                           "record reader, and the GLASS Stage 2 development notebook. No qualifying PR 48 architecture exists"),
    "PR 50": dict(owns="Repository and configuration consolidation, historical replay and the Phase 2 completion gate",
                  receives="the exit matrix, the limitations and the unstable findings below, the sealed module names it may "
                           "alias but not move, and the two historical tests with their causes: each correction has to change the "
                           "pinned test and PR 47's identity check together"),
    "PR 51": dict(owns="Controlled cascade comparisons, contrasts.pr49 included, under comparison amendment 1.2.0",
                  receives="the registered amendment, the two eligible corrected artifacts and the missing crossover fit"),
    "PR 52": dict(owns="Comprehensive standalone baselines, reusing compatible PR 47 cells",
                  receives="the eight Step 5A cells' scores and locks, and the fact that their fitted models were not kept"),
    "PR 53": dict(owns="Chronological and repeated-split robustness, deeper stacking, binning and remaining numerical sensitivity",
                  receives="PR 42's temporal handoff, the deferred past_density comparison and the Stage 2 configuration study"),
    "PR 54": dict(owns="Publication-ready research exports and the final research freeze",
                  receives="the rendered tables, the figures and their records"),
    "Phase 3": dict(owns="Economic evaluation, model-removal ablations and any cost-sensitive policy, each under its own "
                         "registration",
                    receives="the designated linear-arbiter reference (global Linear Arbiter L0), both PR 46 references, both "
                             "corrected four-stage cascades, both arms' kept selective references, OPAQUE-A0 and OPAQUE-B0 as "
                             "designated policies, and every other executed policy, each with its scores, routes, traces, reasons, "
                             "locks and fold models. The PR 45 and PR 46 reviewer scenarios stay as they are. No contact outcome "
                             "and no duration may enter as a pre-contact predictor")}


def body() -> Dict[str, Any]:
    return dict(principle=PRINCIPLE, framing=FRAMING, limitations=LIMITATIONS, promising_but_unstable=UNSTABLE, owners=OWNERS,
                phase2="PR 48 closing does not complete Phase 2: that gate belongs to PR 50")
