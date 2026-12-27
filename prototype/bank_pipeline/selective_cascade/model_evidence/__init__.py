"""PR 48 Commit 4, Step 4B: the preserved evidence of each upstream model, what depends on it, and whether it
reproduces. Zero estimator fits; nothing here removes a model, refits one, opens a branch or changes a decision.

* ``dependencies``: which upstream models every stored array carries, what a Phase 3 model-removal ablation must drop,
  recompute or may reuse, and the training-time influence that removing a model's scores does not remove.
* ``contributions``: the additive traces of the corrected GLASS models (LR feature contributions; EBM term and
  interaction contributions) rebuilt from the preserved PR 47 producers and compared with every sealed score.
* ``replay``: the preserved PR 47 node store against its stream seal, and every scoring request replayed in full.
* ``error_review``: whether the observed GLASS errors depart from what the calibrated probabilities already predict.

The package is a subpackage because the methodology record (Step 4A registry record 1) seals the test that lists the
top-level ``selective_cascade`` modules. No sealed file, PR 47 code root or earlier record is modified; the sealed
schemas and checks of ``selective_cascade.traces`` are reused as they are."""
